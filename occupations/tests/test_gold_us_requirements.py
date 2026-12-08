"""Tests for gold.us_requirements: the six US requirement tasks built from O*NET 31.0.

Run from the project folder: python3 -m unittest tests.test_gold_us_requirements

Three parts. Rules: every rule on small made-up sources (fake), with the
cases an audit of the first build found (a test's docstring says "the audit's
case" where it would have caught one). Built: the
rows as build() gives them, with every answer recomputed from the CSV files
by the code of this file (csv, hashlib and decimal; the module under test is
not asked). Files: the files under out/gold, skipped when they are absent;
they must hold exactly the rows build() gives, so every check on the built
rows is a check on the files. The checks against the 20 older tasks read
out/gold of HALO_OUT or, when those tasks are not there, of the project.

HALO_TEST_REBUILD=1 also runs the builder twice in fresh interpreters into
two temporary folders and compares every file byte for byte.
"""
import csv
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal
from functools import lru_cache
from unittest import mock

from gold import us_requirements as R
from gold import us_titles
from lib.io import dumps
from lib.paths import ONET_DIR, OUT, PROJECT
from lib.split import EVAL_A, EVAL_B, SPLITS, TRAIN

SALT = "halo-v1:pick:"
SOC = re.compile(r"\d\d-\d{4}\.\d\d")
SLOT = re.compile(r"\{([a-z_]+)\}")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n")
OLDER = "us-describe-occupation"

# The slots of each task's templates: name -> must it stand exactly once.
SLOTS = {
    R.T_PREPARATION: {"input": True, "ask": True, "classes": True, "key": True, "value": True},
    R.T_SOFTWARE: {"input": True, "n": False, "general": True},
    R.T_CATEGORY: {"input": True, "occupation": True, "options": True},
    R.T_CHOICE: {"input": True, "options": True},
    R.T_FROM_TASKS: {"input": True},
    R.T_TASKS: {"input": True, "n": False},
}
# What every template of a task says about the output.
FORMAT = {
    R.T_PREPARATION: ('JSON', '{"{key}": {value}}'),
    R.T_SOFTWARE: ('JSON', '"software"', 'more than one occupation in ten', 'in demand', 'hot technolog',
                   'fewest occupations', 'alphabetical', 'spell', '{general}'),
    R.T_CATEGORY: ('JSON', '"choice"', '"a"', '"b"', '"c"', '"d"', '"e"', '"f"'),
    R.T_CHOICE: ('JSON', '"choice"', '"a"', '"b"', '"c"', '"d"', '"e"', '"f"'),
    R.T_FROM_TASKS: ('JSON', '"occupation"', '"soc"', '00-0000.00'),
    R.T_TASKS: ('JSON', '"tasks"', 'core', 'order', 'verb', 'other'),
}
ROWS = {  # task -> rows in train, eval_a, eval_b on O*NET 31.0
    R.T_PREPARATION: (997, 59, 248),
    R.T_SOFTWARE: (492, 29, 119),
    R.T_CATEGORY: (1365, 49, 340),
    R.T_CHOICE: (2164, 103, 537),
    R.T_FROM_TASKS: (2145, 72, 530),
    R.T_TASKS: (540, 20, 137),
}
SEEN_ROWS, UNSEEN_ROWS = 1756, 487   # eval rows on seen codes, and on eval_a or eval_b codes
# The classes a wrong statement of us-task-choice may come from, by the class of the target.
POOLS = {TRAIN: (TRAIN,), "seen": ("seen", EVAL_B), EVAL_B: ("seen", EVAL_B), EVAL_A: ("seen", EVAL_B, EVAL_A)}

DIGEST_SCRIPT = """
import hashlib, importlib.util, json, sys
spec = importlib.util.spec_from_file_location("us_requirements_fresh", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tasks, tally = module.build()
text = json.dumps([tasks, sorted(tally.items())], ensure_ascii=False)
print(hashlib.sha256(text.encode()).hexdigest())
"""


# ---------------------------------------------------------------------------
# The sources and the rules, written again here
# ---------------------------------------------------------------------------


def sha_pick(k, n):
    return int(hashlib.sha256((SALT + k).encode()).hexdigest(), 16) % n


def order(k):
    return sha_pick(k, 1 << 32)


def fold(text):
    return " ".join(text.split()).casefold()


@lru_cache(maxsize=None)
def table(name):
    with open(ONET_DIR / name, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def titles():
    return {r["O*NET-SOC Code"]: r["Title"] for r in table("occupation_data.csv")}


@lru_cache(maxsize=None)
def code_of_title():
    out = {title: code for code, title in titles().items()}
    assert len(out) == len(titles())
    return out


@lru_cache(maxsize=None)
def data_codes():
    return [r["O*NET-SOC Code"] for r in table("job_zones.csv")]


@lru_cache(maxsize=None)
def expected_class(code):
    """The requirement class of a code; the twin and held-out classes are gold.us_titles' own."""
    if code in us_titles.twin_codes():
        return "twin"
    if us_titles.code_class(code) in (EVAL_A, EVAL_B):
        return us_titles.code_class(code)
    return "seen" if sha_pick("us-requirements|held|" + code[:7], 100) < 18 else TRAIN


def expected_split(code):
    return {TRAIN: TRAIN, EVAL_A: EVAL_A, EVAL_B: EVAL_B, "seen": EVAL_B}[expected_class(code)]


@lru_cache(maxsize=None)
def all_statements():
    """code -> [(Task ID, text, Task Type)] in file order."""
    out = defaultdict(list)
    for r in table("task_statements.csv"):
        out[r["O*NET-SOC Code"]].append((r["Task ID"], r["Task"], r["Task Type"]))
    return dict(out)


@lru_cache(maxsize=None)
def statement_owners():
    out = defaultdict(set)
    for code, found in all_statements().items():
        for _, text, _ in found:
            out[fold(text)].add(code)
    return dict(out)


@lru_cache(maxsize=None)
def described():
    return "\x00".join(fold(r["Description"]) for r in table("occupation_data.csv"))


def word_set(text):
    return frozenset(w.casefold() for w in re.findall(r"[^\W\d_]+", text))


def one_text(a, b):
    """True when two word sets share nine words in ten of all they hold: one text, by the first statement rule."""
    return bool(a | b) and 10 * len(a & b) >= 9 * len(a | b)


@lru_cache(maxsize=None)
def near_texts():
    """(code, folded text) of the statements that another code lists in nearly the same words.

    This file's own search: a text that is near another lacks at most a tenth
    of its words, so it holds one of any len // 10 + 1 of them; the words held
    by the fewest statements are tried.
    """
    rows = [(code, fold(text), word_set(text)) for code, found in all_statements().items() for _, text, _ in found]
    holders = defaultdict(set)
    for n, (_, _, mine) in enumerate(rows):
        for w in mine:
            holders[w].add(n)
    out = set()
    for code, k, mine in rows:
        tried = sorted(mine, key=lambda w: (len(holders[w]), w))[:len(mine) // 10 + 1]
        if any(rows[n][0] != code and one_text(mine, rows[n][2]) for w in tried for n in holders[w]):
            out.add((code, k))
    return frozenset(out)


@lru_cache(maxsize=None)
def broken(code, text):
    """The numbers of the statement rules (1, 2, 3) a statement of a code breaks."""
    k = fold(text)
    out = set()
    if len(statement_owners()[k]) != 1 or (code, k) in near_texts():
        out.add(1)
    if (k[:-1] if k.endswith(".") else k) in described():
        out.add(2)
    if fold(titles()[code]) in k:
        out.add(3)
    return frozenset(out)


def own_statements(code, rules=(1, 2, 3), core=False):
    return [(i, text) for i, text, kind in all_statements().get(code, ())
            if not broken(code, text).intersection(rules) and (kind == "Core" or not core)]


@lru_cache(maxsize=None)
def expected_preparation():
    """(code, field) -> the value of the answer, for every code with requirement data."""
    names = defaultdict(dict)
    for r in table("education_categories.csv"):
        names[r["Scale ID"]][int(r["Category"])] = r["Category Description"]
    names["RL"][10] = "First Professional Degree"
    groups = defaultdict(list)
    for r in table("education.csv"):
        if r["Element ID"] == "2.D.1" and r["Scale ID"] in ("RL", "RQ"):
            groups[(r["O*NET-SOC Code"], r["Scale ID"])].append(
                (Decimal(r["Data Value"]), int(r["Category"]), r["Recommend Suppress"], int(r["N"])))
    out = {(r["O*NET-SOC Code"], "job_zone"): int(r["Job Zone"]) for r in table("job_zones.csv")}
    assert len({code for code, _ in groups}) == len(groups), "a code answers on two scales"
    for (code, scale), rows in groups.items():
        if any(flag == "Y" for _, _, flag, _ in rows):
            continue
        rows.sort(key=lambda r: (-r[0], r[1]))
        # one respondent of N holds 100 / N percent: a lead smaller than that (a tie too) is no answer
        if len(rows) > 1 and (rows[0][0] - rows[1][0]) * rows[0][3] < 100:
            continue
        out[(code, "education")] = names[scale][rows[0][1]]
    return out


def product(name):
    """What the spellings of one software product share."""
    found = [w for w in re.findall(r"[\w+#]+", html.unescape(name).casefold())
             if w not in ("software", "system", "systems", "suite")]
    return " ".join(found) or fold(name)


@lru_cache(maxsize=None)
def software_rows():
    out = defaultdict(list)
    for r in table("software_skills.csv"):
        out[r["O*NET-SOC Code"]].append(r)
    return dict(out)


@lru_cache(maxsize=None)
def software_count():
    return Counter(r["Workplace Example"] for r in table("software_skills.csv"))


@lru_cache(maxsize=None)
def general_purpose():
    """Names listed for more than one occupation in ten."""
    return frozenset(name for name, n in software_count().items() if n * 10 > len(software_rows()))


@lru_cache(maxsize=None)
def general_products():
    return frozenset(product(name) for name in general_purpose())


def expected_software(code):
    """The answer list of a code, or None when it has fewer than three names under the cut."""
    count = software_count()

    def step(r):
        return 0 if r["In Demand"] == "Y" else 1 if r["Hot Technology"] == "Y" else 2 if count[
            r["Workplace Example"]] >= 2 else 3

    left = [r for r in software_rows()[code] if product(r["Workplace Example"]) not in general_products()]
    left.sort(key=lambda r: (step(r), count[r["Workplace Example"]], r["Workplace Example"].casefold()))
    names = []
    for r in left:
        if product(r["Workplace Example"]) not in {product(n) for n in names}:   # one spelling of a product
            names.append(r["Workplace Example"])
    return names[:8] if len(names) >= 3 else None


@lru_cache(maxsize=None)
def product_facts():
    """product -> (the codes that list a spelling of it, the categories its spellings are filed under)."""
    codes, cats = defaultdict(set), defaultdict(set)
    for r in table("software_skills.csv"):
        codes[product(r["Workplace Example"])].add(r["O*NET-SOC Code"])
        cats[product(r["Workplace Example"])].add(r["Element Name"])
    return {k: (codes[k], sorted(cats[k])) for k in codes}


@lru_cache(maxsize=None)
def asked_products():
    return frozenset(k for k, (codes, cats) in product_facts().items() if len(codes) >= 2 and len(cats) == 1)


@lru_cache(maxsize=None)
def expected_categories():
    """name -> (code, options in their places, letter), by this file's own walk of the pairs."""
    facts = product_facts()
    every = {c for _, cats in facts.values() for c in cats}
    weight = Counter(facts[k][1][0] for k in asked_products())
    task = "us-software-category"
    pairs = [(r["O*NET-SOC Code"], r["Workplace Example"]) for r in table("software_skills.csv")
             if expected_class(r["O*NET-SOC Code"]) != "twin" and product(r["Workplace Example"]) in asked_products()]
    pairs.sort(key=lambda p: (order("%s|pair|%s|%s" % (task, p[0], p[1])), p))
    used, done, out = Counter(), set(), {}
    for code, name in pairs:
        if product(name) in done or used[code] >= 8:
            continue
        done.add(product(name))
        used[code] += 1
        right = facts[product(name)][1][0]
        own = {r["Element Name"] for r in software_rows()[code]} - {right}

        def drawn(c):
            """A weighted draw without replacement: the smallest -ln(u) / weight first, no weight last."""
            n = order("%s|option|%s|%s" % (task, name, c))
            return (0, -math.log((n + 1) / (2 ** 32 + 1)) / weight[c], c) if weight[c] else (1, n, c)

        wrong = sorted(own, key=drawn)[:3]
        wrong += [c for c in sorted(every - {right}, key=drawn) if c not in wrong][:5 - len(wrong)]
        placed = sorted(wrong + [right], key=lambda c: (order("%s|place|%s|%s" % (task, name, c)), c))
        out[name] = (code, placed, "abcdef"[placed.index(right)])
    return out


def expected_targets(code):
    """The (Task ID, text) us-task-choice asks for a code."""
    barred = us_titles.stems(titles()[code])
    found = [(i, text) for i, text in own_statements(code) if not us_titles.stems(text) & barred]
    found.sort(key=lambda s: (order("us-task-choice|target|%s|%s" % (code, s[0])), s[0]))
    return found[:4]


def expected_wrong(code, target_id):
    """[(code, Task ID, text)]: the five wrong options of a target, by this file's own reading of the rule."""
    barred = us_titles.stems(titles()[code])
    own = [word_set(text) for _, text, _ in all_statements()[code]]
    pool = [x for x in data_codes() if expected_class(x) in POOLS[expected_class(code)] and x[:4] != code[:4]]
    out = []
    for part in ([x for x in pool if x[:2] == code[:2]], [x for x in pool if x[:2] != code[:2]]):
        part.sort(key=lambda x: (order("us-task-choice|code|%s|%s|%s" % (code, target_id, x)), x))
        for x in part:
            found = sorted(own_statements(x), key=lambda s: (
                order("us-task-choice|statement|%s|%s|%s" % (code, target_id, s[0])), s[0]))
            for i, text in found:
                mine = word_set(text)
                if not us_titles.stems(text) & barred and all(
                        len(mine & w) / len(mine | w) < 0.4 for w in own):
                    out.append((x, i, text))
                    break
            if len(out) == 5:
                return out
    return out


def expected_bundles(code):
    """The inputs of us-occupation-from-tasks for a code: lists of three statements."""
    found = sorted(own_statements(code), key=lambda s: (
        order("us-occupation-from-tasks|order|%s|%s" % (code, s[0])), s[0]))
    return [found[i:i + 3] for i in range(0, len(found) - len(found) % 3, 3)][:4]


def expected_tasks(code):
    """The first eight core statements of a code that are its own; None when one stands in a description."""
    found = [text for _, text in own_statements(code, rules=(1,), core=True)][:8]
    return found if len(found) >= 3 and not any(2 in broken(code, text) for text in found) else None


# ---------------------------------------------------------------------------
# Reading the rows
# ---------------------------------------------------------------------------


def pattern(template):
    """mix.build.pattern, written again: slots as lazy named groups, a repeated slot as a back-reference."""
    parts, at, seen = [], 0, set()
    for found in SLOT.finditer(template):
        name = found.group(1)
        parts.append(re.escape(template[at:found.start()]))
        parts.append("(?P=%s)" % name if name in seen else "(?P<%s>.+?)" % name)
        seen.add(name)
        at = found.end()
    parts.append(re.escape(template[at:]))
    return re.compile("".join(parts), re.DOTALL)


@lru_cache(maxsize=None)
def patterns(task):
    return [pattern(t) for t in R.TEMPLATES[task]]


def parse(row):
    """(wording index, {slot: text}) of a row; exactly one wording of its task must match."""
    user = row["messages"][0]["content"]
    hits = [(i, found.groupdict()) for i, found in ((i, p.fullmatch(user)) for i, p in enumerate(patterns(row["task"])))
            if found]
    assert len(hits) == 1, (row["id"], [i for i, _ in hits])
    return hits[0]


def option_texts(block):
    lines = block.split("\n")
    assert [line[:3] for line in lines] == ["%s) " % x for x in "abcdef"[:len(lines)]], block
    return [line[3:] for line in lines]


def subject(row, slots):
    """The code a row is about."""
    if row["task"] == R.T_CATEGORY:
        return code_of_title()[slots["occupation"]]
    if row["task"] == R.T_FROM_TASKS:
        return row["answer"]["soc"]
    return code_of_title()[slots["input"]]


def texts_of(row):
    return [m["content"] for m in row["messages"]]


def sentences(text):
    """The sentences and lines of a text, folded, a final '.' removed."""
    out = set()
    for part in SENTENCE_END.split(text):
        part = fold(part)
        if part:
            out.add(part[:-1] if part.endswith(".") else part)
    return out


def bare(text):
    k = fold(text)
    return k[:-1] if k.endswith(".") else k


@lru_cache(maxsize=None)
def built():
    """(tasks, tally, all rows, row id -> (wording, slots, subject code)), built once for the whole run."""
    tasks, tally = R.build()
    rows = [r for task in R.TASKS for r in tasks[task]]
    read = {}
    for r in rows:
        index, slots = parse(r)
        read[r["id"]] = (index, slots, subject(r, slots))
    return tasks, tally, rows, read


def digest(tasks, tally):
    text = json.dumps([tasks, sorted(tally.items())], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def gold_dir_with(task):
    """The out/gold folder that holds a task: HALO_OUT's, else the project's; None when neither does."""
    for folder in (OUT / "gold", PROJECT / "out" / "gold"):
        if (folder / task / "train.jsonl").exists():
            return folder
    return None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------------------
# Rules, on made-up sources
# ---------------------------------------------------------------------------

CACHED = [f for f in vars(R).values() if hasattr(f, "cache_clear") and getattr(f, "__module__", "") == R.__name__]


def clear():
    for f in CACHED:
        f.cache_clear()


@contextmanager
def fake(**parts):
    """The module with some of its sources and constants replaced, its caches emptied before and after."""
    clear()
    try:
        with mock.patch.multiple(R, **parts):
            yield
    finally:
        clear()


A, B, C, D, E, F, G, T = ("11-1000.00", "11-2000.00", "13-1000.00", "13-2000.00", "15-1000.00", "17-1000.00",
                          "19-1000.00", "21-1000.00")
WORLD_CLASS = {A: TRAIN, B: TRAIN, C: TRAIN, D: "seen", E: EVAL_A, F: EVAL_B, G: TRAIN, T: "twin"}
WORLD_ONET = {
    A: ("Alpha Managers", "Plan the alpha. Sign every form"),
    B: ("Beta Clerks", "File the beta."),
    C: ("Gamma Welders", "Weld the gamma."),
    D: ("Delta Bakers", "Bake the delta."),
    E: ("Epsilon Pilots", "Fly the epsilon."),
    F: ("Zeta Divers", "Dive the zeta."),
    G: ("Eta Tailors", "Sew the eta."),
    T: ("Theta Twins", "Mirror the theta."),
}


def st(i, text, kind="Core"):
    return R.Statement(str(i), text, kind, us_titles.key(text))


def world(statements=None, software=None, **more):
    parts = dict(
        req_class=WORLD_CLASS.__getitem__,
        onet=lambda: WORLD_ONET,
        heldout_strings=lambda: frozenset(),
        job_zones=lambda: {code: 2 for code in WORLD_ONET},
        statements=lambda: statements or {},
        software=lambda: software or {},
    )
    parts.update(more)
    return fake(**parts)


class Split(unittest.TestCase):
    def test_req_split(self):
        with world():
            self.assertEqual(R.req_split([A]), TRAIN)
            self.assertEqual(R.req_split([A, B, C]), TRAIN)
            self.assertEqual(R.req_split([D]), EVAL_B)
            self.assertEqual(R.req_split([F]), EVAL_B)
            self.assertEqual(R.req_split([D, F]), EVAL_B)
            self.assertEqual(R.req_split([E]), EVAL_A)
            self.assertEqual(R.req_split([E, D]), EVAL_A)
            self.assertIsNone(R.req_split([A, D]))
            self.assertIsNone(R.req_split([A, E]))
            self.assertIsNone(R.req_split([T]))
            self.assertIsNone(R.req_split([E, T]))
            self.assertIsNone(R.req_split([]))
            self.assertEqual([R.kind_of(c) for c in (A, D, E, F)],
                             [TRAIN, "seen-occupation", "unseen-esco-family", "unseen-esco-occupation"])

    def test_a_twin_code_or_a_held_out_title_carries_no_row(self):
        with world(heldout_strings=lambda: frozenset(["beta clerks", "epsilon pilots"])):
            self.assertEqual(R.code_drop(T), "twin code")
            self.assertEqual(R.code_drop(B), "title is a held-out title or label")
            self.assertIsNone(R.code_drop(E))  # an eval code may show its own title
            self.assertIsNone(R.code_drop(A))
            tally = Counter()
            self.assertEqual(R.data_codes(tally, "x"), [A, C, D, E, F, G])
            self.assertEqual(tally, {("x", "left out", "twin code"): 1,
                                     ("x", "left out", "title is a held-out title or label"): 1})

    def test_the_hold_out_is_a_hash_of_the_six_digit_code(self):
        self.assertEqual((R.SHARE, R.HELD_KEY), (18, "us-requirements|held|"))
        for code in data_codes():
            self.assertEqual(R.req_class(code), expected_class(code), code)
        siblings = defaultdict(set)
        for code in data_codes():
            if expected_class(code) in (TRAIN, "seen"):
                siblings[code[:7]].add(expected_class(code))
        self.assertTrue(any(len(v) == 1 for v in siblings.values()))
        self.assertFalse([k for k, v in siblings.items() if len(v) > 1])

    def test_class_counts(self):
        count = Counter(expected_class(c) for c in data_codes())
        self.assertEqual(count, Counter({TRAIN: 568, "seen": 127, EVAL_A: 33, EVAL_B: 12, "twin": 183}))
        inside = Counter((expected_class(c), us_titles.code_class(c)) for c in data_codes())
        self.assertEqual((inside[("seen", TRAIN)], inside[("seen", "mixed")], inside[("seen", "unmapped")]),
                         (103, 21, 3))
        self.assertEqual((inside[(TRAIN, TRAIN)], inside[(TRAIN, "mixed")], inside[(TRAIN, "unmapped")]),
                         (471, 81, 16))
        self.assertEqual(R.measures.__defaults__, (None, None))


class StatementRules(unittest.TestCase):
    def test_s1_s2_s3(self):
        statements = {
            A: [st(1, "Plan budgets."), st(2, "Greet  Visitors."), st(3, "Sign every form."),
                st(4, "Train new alpha managers each year."), st(5, "Count stock.", "Supplemental")],
            B: [st(6, "greet visitors."), st(7, "File papers.", "")],
            T: [st(8, "Plan Budgets.")],
        }
        with world(statements=statements):
            flaws = R.flaws()
            self.assertEqual(flaws["1"], (R.SHARED,))       # shared with a twin code
            self.assertEqual(flaws["8"], (R.SHARED,))
            self.assertEqual(flaws["2"], (R.SHARED,))       # shared up to case and spacing
            self.assertEqual(flaws["6"], (R.SHARED,))
            self.assertEqual(flaws["3"], (R.DESCRIBED,))    # stands in a description without its period
            self.assertEqual(flaws["4"], (R.NAMES_TITLE,))
            self.assertEqual(flaws["5"], ())
            self.assertEqual([s.id for s in R.usable(A)], ["5"])
            self.assertEqual([s.id for s in R.usable(A, rules=(R.SHARED,))], ["3", "4", "5"])
            self.assertEqual([s.id for s in R.usable(B)], ["7"])
            self.assertEqual(R.usable("99-9999.00"), [])

    def test_a_text_that_differs_by_punctuation_or_one_word_in_ten_is_shared(self):
        """The audit's case: 'Wet concrete surface, and rub ...' under one code, the same without the comma under another."""
        long = "Inspect the three large boilers, valves, pumps and gauges twice a week."
        statements = {
            A: [st(1, "Wet concrete surface and rub with stone to smooth surface and obtain specified finish."),
                st(2, long), st(3, "Count the stock."), st(4, "Mend nets; dry nets."), st(5, "Mend nets, dry nets!")],
            B: [st(6, "Wet concrete surface, and rub with stone to smooth surface and obtain specified finish."),
                st(7, long.replace("three", "3").replace("pumps and", "pumps, and")),   # 11 of 12 words
                st(8, "Count the stock twice."),                                        # 3 of 4 words
                st(9, "Mend nets.")],                                                   # 2 of 3 words
            T: [st(10, "Advise students on academic and vocational curricula, and on career issues.")],
            C: [st(11, "Advise students on academic and vocational curricula and on career issues.")],
        }
        with world(statements=statements):
            flaws = R.flaws()
            for i in ("1", "6", "2", "7", "10", "11"):
                self.assertEqual(flaws[i], (R.NEARLY,), i)
            for i in ("3", "8", "9"):
                self.assertEqual(flaws[i], (), i)
            self.assertEqual((flaws["4"], flaws["5"]), ((), ()))   # near each other, but under one code
            self.assertEqual(R.nearly_shared(), frozenset(["1", "6", "2", "7", "10", "11"]))
            self.assertEqual([s.id for s in R.usable(A)], ["3", "4", "5"])
            self.assertEqual([s.id for s in R.usable(A, rules=(R.DESCRIBED,))], ["1", "2", "3", "4", "5"])
            self.assertEqual((R.OWN_TEXT, R.USABLE), ((R.SHARED, R.NEARLY),
                                                      (R.SHARED, R.NEARLY, R.DESCRIBED, R.NAMES_TITLE)))

    def test_near(self):
        ten = frozenset("abcdefghij")
        self.assertTrue(R.near(ten, ten))
        self.assertTrue(R.near(ten, ten - {"a"}))                    # 9 of 10
        self.assertFalse(R.near(ten, ten - {"a"} | {"z"}))           # 9 of 11
        self.assertFalse(R.near(ten - {"a"}, ten - {"b"}))           # 8 of 10
        self.assertTrue(R.near(frozenset("abcdefghijklmnopqrs"), frozenset("abcdefghijklmnopqr")))   # 18 of 19
        self.assertFalse(R.near(frozenset(), frozenset()))
        self.assertEqual(R.NEAR_PERCENT, 90)

    def test_the_search_for_near_texts_misses_none(self):
        """On a hashed sample of the real statements, the search agrees with comparing every pair."""
        rows = [(code, s.id, R.words(s.text)) for code, found in R.statements().items() for s in found]
        flagged, checked = R.nearly_shared(), 0
        for code, i, mine in rows:
            if sha_pick("near-sample|" + i, 40):
                continue
            checked += 1
            slow = any(other != code and one_text(mine, theirs) for other, _, theirs in rows
                       if 9 * len(mine) <= 10 * len(theirs) and 9 * len(theirs) <= 10 * len(mine))
            self.assertEqual(i in flagged, slow, i)
        self.assertGreater(checked, 300)
        mine = {(code, fold(text)) for code, found in all_statements().items() for i, text, _ in found if i in flagged}
        self.assertEqual(mine, set(near_texts()))                    # and this file's own search agrees
        self.assertGreater(len(flagged), 1500)

    def test_jaccard_and_words(self):
        self.assertEqual(R.words("Repair 2 engines, or Engines!"), {"repair", "engines", "or"})
        self.assertEqual(R.jaccard(frozenset("abc"), frozenset("bcd")), 0.5)
        self.assertEqual(R.jaccard(frozenset(), frozenset()), 0.0)
        self.assertEqual(R.bare("monitor gauges."), "monitor gauges")
        self.assertEqual(R.bare("monitor gauges"), "monitor gauges")


class PreparationRules(unittest.TestCase):
    def test_hundredths_are_exact(self):
        self.assertEqual(R.hundredths("63.38"), 6338)
        self.assertEqual(R.hundredths("0.07"), 7)
        self.assertEqual(R.hundredths("100.00"), 10000)
        self.assertEqual(sum(R.hundredths(x) for x in ("33.33", "66.67")), R.hundredths(R.WHOLE))

    def test_modal_category(self):
        self.assertEqual(R.modal_category({1: 2000, 2: 5000, 3: 3000}), 2)
        self.assertIsNone(R.modal_category({1: 4000, 2: 4000, 3: 2000}))
        self.assertEqual(R.modal_category({1: 4000, 2: 3000, 3: 3000}), 1)
        self.assertEqual(R.modal_category({7: 10000}), 7)

    def test_a_lead_of_less_than_one_respondent_is_no_answer(self):
        shares = {1: 4000, 2: 3600, 3: 2400}                              # a lead of 4 points
        self.assertEqual(R.modal_category(shares, 25), 1)                 # 25 respondents: one holds 4 points
        self.assertIsNone(R.modal_category(shares, 24))                   # 24: one holds 4.17 points
        self.assertEqual(R.modal_category(shares), 1)                     # respondents not given: only a tie counts
        self.assertIsNone(R.modal_category({1: 5000, 2: 5000}, 1000))
        self.assertEqual(R.modal_category({7: 10000}, 15), 7)

    def test_field_value(self):
        surveys = {
            R.EDUCATION: {A: {"RL": [(1, 2000, False, 20), (2, 8000, False, 20)]},
                          B: {"RQ": [(1, 2000, True, 20), (2, 8000, False, 20)]},
                          C: {"RL": [(1, 5000, False, 20), (2, 5000, False, 20)]},
                          D: {"RL": [(1, 10000, False, 20)], "RQ": [(1, 10000, False, 20)]},
                          G: {"RL": [(1, 4800, False, 20), (2, 5200, False, 20)]}},
        }
        with world(survey=lambda field: surveys[field], job_zones=lambda: {A: 4}):
            self.assertEqual(R.field_value(A, R.JOB_ZONE), (4, None, None))
            self.assertEqual(R.field_value(A, R.EDUCATION), (2, "RL", {1: 2000, 2: 8000}))
            self.assertEqual(R.field_value(B, R.EDUCATION), "a survey row is marked Recommend Suppress")
            self.assertEqual(R.field_value(C, R.EDUCATION), "the two largest shares are equal")
            self.assertEqual(R.field_value(D, R.EDUCATION), "survey rows on two scales")
            self.assertEqual(R.field_value(E, R.EDUCATION), "no survey rows")
            self.assertEqual(R.field_value(G, R.EDUCATION),
                             "the two largest shares are less than one respondent apart")

    def test_the_fields_are_the_job_zone_and_the_level_of_education(self):
        """Related experience and on-the-job training are not asked: nothing but a constant tells their medians."""
        self.assertEqual(R.FIELDS, ("job_zone", "education"))
        self.assertEqual(set(R.ASKS), set(R.FIELDS))
        self.assertEqual(set(R.SURVEYS), {"education"})
        self.assertEqual(R.CATEGORY_FILES, ("education_categories.csv",))

    def test_a_blank_suppress_flag_is_no_suppression(self):
        blank = [r for r in table("education.csv") if r["Recommend Suppress"] == "" and r["Element ID"] == "2.D.1"]
        self.assertTrue(blank)
        code, scale = blank[0]["O*NET-SOC Code"], blank[0]["Scale ID"]
        self.assertFalse(any(flag for _, _, flag, _ in R.survey(R.EDUCATION)[code][scale]))

    def test_the_survey_reads_the_respondents(self):
        rows = [r for r in table("education.csv") if r["Element ID"] == "2.D.1"]
        code = rows[0]["O*NET-SOC Code"]
        self.assertEqual({n for _, _, _, n in R.survey(R.EDUCATION)[code][rows[0]["Scale ID"]]}, {int(rows[0]["N"])})
        per_code = defaultdict(set)
        for r in rows:
            per_code[r["O*NET-SOC Code"]].add(r["N"])
        self.assertEqual({len(v) for v in per_code.values()}, {1})   # one N per code, whatever the category

    def test_category_names(self):
        names = R.category_names()
        self.assertEqual(sorted(names), ["RL", "RQ"])
        self.assertEqual([len(names[s]) for s in ("RL", "RQ")], [12, 12])
        self.assertEqual(names["RL"][10], "First Professional Degree")
        self.assertEqual(names["RQ"][10],
                         "Doctor's Degree - Professional Practice (such as a J.D. for Law or an M.D. for Medicine)")
        self.assertEqual(names["RQ"][11], "Doctor's Degree - Research/Scholarship (such as a Ph.D.)")
        for scale in ("RL", "RQ"):
            self.assertEqual(len(set(names[scale].values())), len(names[scale]), scale)
            self.assertEqual(list(names[scale]), sorted(names[scale]), scale)

    def test_the_asks_count_the_classes_and_name_the_respondents(self):
        self.assertIn("twelve levels", R.ASKS[R.EDUCATION])
        self.assertIn("has four", R.ASKS[R.JOB_ZONE])
        self.assertEqual(sorted(R.zone_names()), [2, 3, 4, 5])
        self.assertEqual(R.class_lines(R.JOB_ZONE, None).split("\n")[0],
                         "2 = Job Zone 1-2: Very Little to Some Preparation Needed")
        self.assertEqual(R.class_lines(R.EDUCATION, "RL").split("\n")[0], "- Less than a High School Diploma")
        # a third of the survey rows come from occupational experts, not from workers
        sources = Counter(r["Domain Source"] for r in table("education.csv") if r["Element ID"] == "2.D.1")
        self.assertGreater(sources["Occupational Expert"], 0)
        self.assertEqual(set(sources), {"Incumbent", "Occupational Expert"})
        for text in R.ASKS.values():
            self.assertNotIn("the workers O*NET surveyed", text)
        self.assertIn("respondents", R.ASKS[R.EDUCATION])
        self.assertIn("occupational experts", R.ASKS[R.EDUCATION])

    def test_lenient_credit_counts_the_two_doctorates_of_scale_rl_as_one_level(self):
        """Optometrists: 95.2% 'Doctoral Degree', 4.8% 'First Professional Degree', and an O.D. is both."""
        def item(scale, gold, shares):
            return R.Item(None, A, TRAIN, {"field": R.EDUCATION, "gold": gold, "scale": scale, "shares": shares})

        shares = {6: 0, 10: 480, 11: 9520}
        self.assertEqual(R.class_scores(item("RL", 11, shares), 11), (1.0, 1.0))
        self.assertEqual(R.class_scores(item("RL", 11, shares), 10), (0.0, 1.0))
        self.assertEqual(R.class_scores(item("RL", 11, shares), 6), (0.0, 0.0))
        self.assertEqual(R.class_scores(item("RQ", 11, shares), 10), (0.0, 480 / 9520))    # RQ names them apart
        mixed = {6: 5000, 10: 2000, 11: 3000}
        self.assertEqual(R.class_scores(item("RL", 6, mixed), 10), (0.0, 1.0))             # at most 1
        self.assertEqual(R.class_scores(item("RL", 6, mixed), 8), (0.0, 0.0))
        self.assertEqual(R.class_scores(item("RL", 6, {6: 5000, 5: 2500}), 5), (0.0, 0.5))
        zone = R.Item(None, A, TRAIN, {"field": R.JOB_ZONE, "gold": 4, "scale": None, "shares": None})
        self.assertEqual((R.class_scores(zone, 4), R.class_scores(zone, 3)), ((1.0, 1.0), (0.0, 0.0)))
        self.assertEqual(R.ONE_LEVEL, {"RL": (10, 11)})


class SoftwareRules(unittest.TestCase):
    SOFTWARE = {
        A: [("Sheets", "Spreadsheet software", True, True), ("Niche A", "Analytical software", False, False),
            ("Pair", "Analytical software", False, False), ("Trio", "Map software", False, False),
            ("Hot one", "Map software", True, False), ("Wanted", "Word software", False, True),
            ("aardvark", "Word software", False, False)],
        B: [("Sheets", "Spreadsheet software", False, False), ("Pair", "Analytical software", False, False),
            ("Trio", "Map software", False, False), ("Both", "Map software", False, False)],
        C: [("Sheets", "Spreadsheet software", False, False), ("Trio", "Map software", False, False),
            ("Both", "Word software", False, False)],
        T: [("Sheets", "Spreadsheet software", False, False), ("Twin only", "Map software", False, False),
            ("Hot one", "Map software", False, False)],
        D: [("Twin only", "Map software", False, False), ("Sheets", "Spreadsheet software", False, False)],
    }

    def test_cut_and_order(self):
        with world(software=self.SOFTWARE, OVER_LISTED=3):
            self.assertEqual(R.listers()["Sheets"], 5)
            self.assertEqual(R.over_listed(), ("Sheets",))  # 'Trio', listed for exactly 3, stays
            self.assertEqual([name for _, _, name in R.software_order(A)],
                             ["Wanted", "Hot one", "Pair", "Trio", "aardvark", "Niche A"])
            self.assertEqual([step for step, _, _ in R.software_order(A)], [0, 1, 2, 2, 3, 3])

    def test_rows_number_and_minimum(self):
        with world(software=self.SOFTWARE, OVER_LISTED=3, MAX_SOFTWARE=4):
            tally = Counter()
            items = R.software_items(tally)
            self.assertEqual([it.code for it in items], [A, B])
            self.assertEqual(items[0].row["answer"], {"software": ["Wanted", "Hot one", "Pair", "Trio"]})
            self.assertEqual(items[1].row["answer"], {"software": ["Both", "Pair", "Trio"]})
            self.assertEqual(tally[(R.T_SOFTWARE, "left out", "fewer than MIN_ITEMS names under the cut")], 5)
            self.assertEqual(tally[(R.T_SOFTWARE, "left out", "names over the cap MAX_SOFTWARE")], 2)
            for it in items:
                index, slots = parse(it.row)
                self.assertEqual(slots, {"input": R.title(it.code), "n": str(len(it.row["answer"]["software"])),
                                         "general": "Sheets"})

    def test_product_key(self):
        same = [("Bentley Systems InRoads Suite", "Bentley InRoads Suite"),
                ("Contact management software", "Contact management systems"),
                ("Tradesman&apos;s Software Master Estimator", "Tradesman's Software Master Estimator"),
                ("CNC Mastercam", "CNC Software Mastercam"), ("ESRI ArcGIS software", "Esri ArcGIS"),
                ("Epic Systems", "Epic Systems software")]
        for a, b in same:
            self.assertEqual(R.product_key(a), R.product_key(b), (a, b))
            self.assertEqual(product(a), product(b), (a, b))
        self.assertEqual(len({R.product_key(n) for n in ("C", "C++", "C#", "R", "SAS", "SAP software")}), 6)
        self.assertEqual(R.product_key("Software"), "software")      # never empty
        self.assertEqual(R.product_key("Microsoft  Excel"), "microsoft excel")
        for name in software_count():
            self.assertEqual(R.product_key(name), product(name), name)

    SPELLED = {
        A: [("Sheets", "Spreadsheet software", False, False), ("Mapper software", "Map software", False, False),
            ("Mapper Systems", "Map software", False, False), ("Ledger", "Word software", False, False),
            ("Grid Suite", "Map software", False, False), ("Zeta tool", "Word software", False, False)],
        B: [("Sheets software", "Spreadsheet software", False, False), ("Mapper", "Map software", False, False),
            ("Ledger software", "Analytical software", False, False), ("Solo", "Map software", False, False)],
        C: [("SHEETS", "Spreadsheet software", False, False), ("Grid", "Map software", False, False)],
    }

    def test_a_product_is_cut_and_listed_once_whatever_its_spelling(self):
        """The audit's cases: 'Esri ArcGIS' beside the cut 'ESRI ArcGIS software'; 'Epic Systems' twice in a list."""
        software = dict(self.SPELLED)
        software[D] = software[E] = [("Sheets", "Spreadsheet software", False, False)]
        with world(software=software, OVER_LISTED=2):
            self.assertEqual(R.over_listed(), ("Sheets",))                 # listed for 3; its spellings for 1 each
            self.assertEqual(R.general_text(), "Sheets")
            self.assertEqual([name for _, _, name in R.software_order(A)],
                             ["Grid Suite", "Ledger", "Mapper software", "Zeta tool"])
            self.assertEqual([name for _, _, name in R.software_order(B)], ["Ledger software", "Mapper", "Solo"])
            self.assertEqual(R.software_order(C), [(3, 1, "Grid")])        # 'SHEETS' is a spelling of the cut name
            tally = Counter()
            R.software_items(tally)
            self.assertEqual(tally[(R.T_SOFTWARE, "left out", "names of an over-listed product")], 5)
            self.assertEqual(tally[(R.T_SOFTWARE, "left out", "second spellings of a product")], 1)

    def test_a_product_spelled_twice_has_one_category_and_one_row(self):
        """The audit's case: one spelling in train under one category, another in eval under a second."""
        with world(software=self.SPELLED, CATEGORY_OPTIONS=2):
            facts = R.products()
            self.assertEqual(facts["mapper"], (2, ("Map software",)))
            self.assertEqual(facts["ledger"], (2, ("Analytical software", "Word software")))
            self.assertEqual(R.product_drop("ledger"), "product filed under several categories")
            self.assertEqual(R.product_drop("solo"), "product listed for one occupation")
            self.assertIsNone(R.product_drop("grid"))                      # one occupation per spelling, two in all
            self.assertEqual(R.category_weights(), {"Analytical software": 0, "Map software": 2,
                                                    "Spreadsheet software": 1, "Word software": 0})
            self.assertEqual(R.spellings()["mapper"], ("Mapper", "Mapper Systems", "Mapper software"))
            tally = Counter()
            items = R.category_items(tally)
            keys = [R.product_key(it.facts["name"]) for it in items]
            self.assertEqual(sorted(keys), ["grid", "mapper", "sheets"])   # one row per product, none for 'ledger'
            self.assertEqual(tally[(R.T_CATEGORY, "left out", "product filed under several categories")], 1)
            self.assertEqual(tally[(R.T_CATEGORY, "left out", "product listed for one occupation")], 2)
            for it in items:
                self.assertIn(it.facts["name"], [name for name, _, _, _ in self.SPELLED[it.code]])

    def test_one_category_row_per_product(self):
        with world(software=self.SOFTWARE, CATEGORY_ROWS_PER_CODE=1, CATEGORY_OPTIONS=3):
            tally = Counter()
            items = R.category_items(tally)
            names = [it.facts["name"] for it in items]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(Counter(it.code for it in items).most_common(1)[0][1], 1)
            self.assertLessEqual(set(names), {"Sheets", "Pair", "Trio", "Hot one", "Twin only"})
            self.assertNotIn("Both", names)  # filed under two categories
            self.assertEqual(tally[(R.T_CATEGORY, "left out", "product filed under several categories")], 1)
            self.assertEqual(tally[(R.T_CATEGORY, "left out", "product listed for one occupation")], 3)
            self.assertEqual(len(names) + tally[(R.T_CATEGORY, "left out",
                                                 "product without room (its codes are full)")], 5)
            for it in items:
                options = it.facts["options"]
                self.assertEqual(len(set(options)), 3)
                self.assertEqual(options[ALPHABET.index(it.row["answer"]["choice"])], self.category(it))
                self.assertEqual(it.row["split"], EVAL_B if it.code == D else TRAIN)

    def category(self, it):
        return [c for name, c, _, _ in self.SOFTWARE[it.code] if name == it.facts["name"]][0]

    def test_options_are_drawn_by_weight_and_some_from_the_occupations_own_categories(self):
        # products asked: Sheets (Spreadsheet), Pair (Analytical), Trio, Hot one, Twin only (Map); none under Word
        with world(software=self.SOFTWARE, CATEGORY_OPTIONS=3, OWN_OPTIONS=2):
            self.assertEqual(R.category_weights(), {"Analytical software": 1, "Map software": 3,
                                                    "Spreadsheet software": 1, "Word software": 0})
            options, right, own = R.category_options(A, "Pair")
            self.assertEqual((right, own), ("Analytical software", 2))
            self.assertEqual(set(options), {"Analytical software", "Spreadsheet software", "Map software"})
        with world(software=self.SOFTWARE, CATEGORY_OPTIONS=3, OWN_OPTIONS=3):
            options, right, own = R.category_options(D, "Twin only")
            self.assertEqual((right, own), ("Map software", 1))   # one own category, one drawn from the rest
            self.assertEqual(set(options), {"Map software", "Spreadsheet software", "Analytical software"})
            self.assertEqual(len(R.category_options(A, "Pair")[0]), 3)   # never more own options than there is room
        with world(software=self.SOFTWARE, CATEGORY_OPTIONS=4, OWN_OPTIONS=0):
            options, right, own = R.category_options(B, "Trio")
            self.assertEqual(set(options), {"Map software", "Spreadsheet software", "Analytical software",
                                            "Word software"})        # a category without weight only when none is left

    def test_a_heavier_category_is_drawn_more_often(self):
        """The audit's case: generic categories were offered in a third of the rows and right in under 1%."""
        software = {A: [("p%d" % i, "Big software", False, False) for i in range(30)]
                    + [("q%d" % i, "Small %d software" % i, False, False) for i in range(6)]
                    + [("Probe %d" % i, "Probe software", False, False) for i in range(200)]}
        software[B] = software[A]
        with world(software=software, CATEGORY_OPTIONS=2, OWN_OPTIONS=1):
            self.assertEqual(R.category_weights()["Big software"], 30)
            self.assertEqual(R.category_weights()["Small 0 software"], 1)
            drawn = Counter()
            for i in range(200):
                options, right, _ = R.category_options(A, "Probe %d" % i)
                drawn.update(set(options) - {right})
            self.assertEqual(sum(drawn.values()), 200)
            self.assertGreater(drawn["Big software"], 140)   # 30 of 36 by weight; 1 of 7 if every category were equal
            self.assertLess(drawn["Big software"], 190)


ALPHABET = "abcdefghijklmnopqrstuvwxyz"


class StatementTasks(unittest.TestCase):
    def statements(self):
        out = {
            A: [st(10, "Approve the yearly plans."), st(11, "Lead alpha teams."), st(12, "Review the monthly ledgers."),
                st(13, "Hire staff.", "Supplemental"), st(14, "Chair meetings."), st(15, "Set targets."),
                st(16, "Write reports."), st(17, "Visit sites.", "")],
            B: [st(20, "Sort the incoming mail."), st(21, "Answer the telephone.")],
            C: [st(30, "Join steel plates."), st(31, "Review the monthly ledgers now.")],
            G: [st(40, "Cut cloth for managers."), st(41, "Hem trousers.")],
            D: [st(50, "Knead dough."), st(51, "Glaze buns."), st(52, "Clean ovens.")],
            T: [st(60, "Mirror things.")],
        }
        return out

    def test_targets_share_no_word_with_the_title(self):
        with world(statements=self.statements(), TARGETS_PER_CODE=3):
            tally = Counter()
            targets = R.choice_targets(tally, A)
            self.assertEqual(len(targets), 3)
            self.assertNotIn("11", [s.id for s in targets])  # 'alpha' is a word of the title
            self.assertEqual(tally[(R.T_CHOICE, "left out", "target shares a title word")], 1)
            self.assertEqual(tally[(R.T_CHOICE, "left out", "targets over the cap TARGETS_PER_CODE")], 4)
            ranked = sorted((s for s in R.usable(A) if s.id != "11"),
                            key=lambda s: (order("us-task-choice|target|%s|%s" % (A, s.id)), s.id))
            self.assertEqual(targets, ranked[:3])

    def test_wrong_statements(self):
        with world(statements=self.statements(), OPTIONS=3):
            target = R.statements()[A][0]
            wrong = R.wrong_statements(A, target, [A, B, C, G])
            self.assertEqual(len(wrong), 2)
            self.assertEqual(wrong[0][0], B)                         # the target's major group first
            self.assertIn(wrong[1][0], (C, G))
        with world(statements=self.statements(), OPTIONS=5):
            target = R.statements()[A][0]
            wrong = R.wrong_statements(A, target, [A, B, C, G])
            self.assertEqual(len(wrong), 3)                          # fewer than OPTIONS - 1: the row is not built
            given = {code: s.text for code, s in wrong}
            self.assertEqual(given[C], "Join steel plates.")         # the other is too close to a statement of A
            self.assertEqual(given[G], "Hem trousers.")              # the other names a word of A's title
            self.assertGreaterEqual(R.jaccard(R.words("Review the monthly ledgers."),
                                              R.words("Review the monthly ledgers now.")), R.MAX_JACCARD)

    def test_minor_group_is_the_first_four_characters(self):
        statements = self.statements()
        statements["11-1900.00"] = [st(70, "Polish brass.")]
        onet = dict(WORLD_ONET, **{"11-1900.00": ("Iota Buglers", "Blow the iota.")})
        classes = dict(WORLD_CLASS, **{"11-1900.00": TRAIN})
        with world(statements=statements, OPTIONS=3, onet=lambda: onet, req_class=classes.__getitem__):
            target = R.statements()[A][0]
            wrong = R.wrong_statements(A, target, [A, "11-1900.00", B, C, G])
            self.assertNotIn("11-1900.00", [code for code, _ in wrong])
            self.assertEqual(wrong[0][0], B)   # same major group, other minor group: first

    def test_choice_rows_of_train_targets_name_train_codes_only(self):
        with world(statements=self.statements(), OPTIONS=2):
            tally = Counter()
            items = R.choice_items(tally)
            self.assertTrue(items)
            for it in items:
                self.assertEqual({WORLD_CLASS[c] for c in it.row["concepts"]}, {TRAIN})
                self.assertEqual(len(it.facts["options"]), 2)
            self.assertFalse([it for it in items if it.code == D])   # the one seen code has no held-out peer
            self.assertEqual(tally[(R.T_CHOICE, "left out", "fewer than OPTIONS - 1 wrong statements")], 3)

    def test_a_held_out_target_takes_wrong_statements_from_every_held_out_code_of_its_split(self):
        """The audit's case: with its own class only, an unseen code found under one wrong option in its major group."""
        codes = [A, B, C, D, E, F, G]
        with world():
            peers = R.choice_peers(codes)
            self.assertEqual(peers[TRAIN], [A, B, C, G])
            self.assertEqual(peers["seen"], [D, F])
            self.assertEqual(peers[EVAL_B], [D, F])
            self.assertEqual(peers[EVAL_A], [D, E, F])
            for klass, pool in peers.items():
                for target in (c for c in codes if WORLD_CLASS[c] == klass):
                    for other in pool:
                        self.assertEqual(R.req_split([target, other]), R.req_split([target]), (target, other))
        statements = self.statements()
        statements[E] = [st(80, "Steer the craft."), st(81, "Check the weather.")]
        statements[F] = [st(90, "Fill the tanks."), st(91, "Read the depth.")]
        with world(statements=statements, OPTIONS=3):
            items = {it.code: it for it in R.choice_items(Counter())}
            self.assertEqual(items[E].row["concepts"], [D, E, F])
            self.assertEqual((items[E].row["split"], items[E].kind), (EVAL_A, "unseen-esco-family"))
            self.assertFalse({D, F}.intersection(items))                 # each has one held-out peer, and needs two
        with world(statements=statements, OPTIONS=2):
            items = {it.code: it for it in R.choice_items(Counter())}
            self.assertEqual(items[D].row["concepts"], [D, F])
            self.assertEqual(items[F].row["concepts"], [D, F])           # never the eval_a code: the row stays eval_b
            self.assertEqual((items[F].row["split"], items[F].kind), (EVAL_B, "unseen-esco-occupation"))
            self.assertEqual((items[D].row["split"], items[D].kind), (EVAL_B, "seen-occupation"))

    def test_bundles(self):
        with world(statements=self.statements(), BUNDLES_PER_CODE=1):
            tally = Counter()
            items = R.from_tasks_items(tally)
            self.assertEqual([it.code for it in items], [A, D])
            self.assertEqual(tally[(R.T_FROM_TASKS, "left out", "fewer than BUNDLE usable statements")], 5)
            self.assertEqual(tally[(R.T_FROM_TASKS, "left out", "bundles over the cap BUNDLES_PER_CODE")], 1)
            self.assertEqual(tally[(R.T_FROM_TASKS, "left out", "statements in a last group under BUNDLE")], 2)
            ranked = sorted((s for s in R.usable(A)),
                            key=lambda s: (order("us-occupation-from-tasks|order|%s|%s" % (A, s.id)), s.id))
            self.assertEqual(items[0].facts["ids"], [s.id for s in ranked[:3]])
            self.assertEqual(items[0].row["answer"], {"occupation": "Alpha Managers", "soc": A})
            self.assertEqual(parse(items[0].row)[1]["input"], "\n".join("- " + s.text for s in ranked[:3]))
            self.assertEqual(items[1].row["split"], EVAL_B)
            self.assertEqual(items[0].facts["title_word"], "11" in items[0].facts["ids"])

    def test_role_tasks_are_core_statements_in_file_order(self):
        statements = self.statements()
        statements[B] = [st(20, "Sort the incoming mail."), st(21, "Answer the telephone."), st(22, "Hire staff."),
                         st(23, "File the beta."), st(24, "Stamp forms."), st(25, "Train beta clerks.")]
        with world(statements=statements, MAX_TASKS=4):
            tally = Counter()
            items = {it.code: it for it in R.tasks_items(tally)}
            self.assertEqual(items[A].row["answer"], {"tasks": [
                "Approve the yearly plans.", "Lead alpha teams.", "Review the monthly ledgers.", "Chair meetings."]})
            # B: 'Hire staff.' is shared with A and skipped, as the prompt says; 'File the beta.' is B's own
            # description and would be the third of four: no row, never a list that skips it unannounced.
            self.assertEqual(sorted(items), [A, D])
            self.assertEqual(tally[(R.T_TASKS, "left out",
                                    "the list would hold a statement standing in a description")], 1)
            self.assertEqual(tally[(R.T_TASKS, "left out", "fewer than MIN_ITEMS core statements of its own")], 4)
            self.assertEqual(parse(items[A].row)[1], {"input": "Alpha Managers", "n": "4"})
        statements[B] = statements[B][:2] + statements[B][4:] + statements[B][2:4]   # the described one comes fifth
        with world(statements=statements, MAX_TASKS=4):
            items = {it.code: it for it in R.tasks_items(Counter())}
            self.assertEqual(items[B].row["answer"], {"tasks": [
                "Sort the incoming mail.", "Answer the telephone.", "Stamp forms.", "Train beta clerks."]})


class Helpers(unittest.TestCase):
    def test_fill_reads_a_filled_text_once(self):
        self.assertEqual(R.fill('{input} has {n}, {n}: {"{key}": {value}}', input="{n}", n="3", key="k", value="{v}"),
                         '{n} has 3, 3: {"k": {v}}')

    def test_letters(self):
        self.assertEqual(R.letter_list(3), '"a", "b", "c"')
        self.assertEqual(R.letter_list(3, " or "), '"a", "b" or "c"')
        self.assertEqual(R.lettered(["x", "y"]), "a) x\nb) y")

    def test_named_constants(self):
        self.assertEqual((R.OVER_LISTED, R.MAX_SOFTWARE, R.MAX_TASKS, R.MIN_ITEMS, R.CATEGORY_ROWS_PER_CODE,
                          R.TARGETS_PER_CODE, R.BUNDLES_PER_CODE, R.OPTIONS, R.CATEGORY_OPTIONS, R.BUNDLE,
                          R.MAX_JACCARD, R.NEAR_PERCENT, R.OWN_OPTIONS, R.WHOLE),
                         (92, 8, 8, 3, 8, 4, 4, 6, 6, 3, 0.4, 90, 3, 100.0))
        self.assertEqual(R.GENERIC_WORDS, {"software", "system", "systems", "suite"})
        self.assertEqual(R.OVER_LISTED, len(data_codes()) // 10)   # 'more than one occupation in ten'

    def test_floor_metrics(self):
        self.assertEqual(R.code_credit("53-5031.00", "53-5031.00"), 1.0)
        self.assertEqual(R.code_credit("53-5031.00", "53-5021.00"), 0.4)
        self.assertEqual(R.code_credit("53-5031.00", "11-1011.00"), 0.0)
        self.assertEqual(R.mode([3, 2, 2, 3, 5]), 2)
        self.assertIsNone(R.mode([]))


class Templates(unittest.TestCase):
    def test_six_wordings_with_the_slots_of_the_task(self):
        self.assertEqual(set(R.TEMPLATES), set(R.TASKS))
        for task, templates in R.TEMPLATES.items():
            self.assertEqual(len(templates), 6, task)
            self.assertEqual(len(set(templates)), 6, task)
            for template in templates:
                found = Counter(SLOT.findall(template))
                self.assertEqual(set(found), set(SLOTS[task]), (task, template[:40]))
                for name, once in SLOTS[task].items():
                    if once:
                        self.assertEqual(found[name], 1, (task, name, template[:40]))

    def test_every_template_states_the_format_and_the_rules(self):
        for task, templates in R.TEMPLATES.items():
            for template in templates:
                for needle in FORMAT[task]:
                    self.assertIn(needle.casefold(), template.casefold(), (task, needle, template[:40]))

    def test_fixed_text_between_any_two_slots(self):
        for task, templates in R.TEMPLATES.items():
            for template in templates:
                self.assertNotRegex(template, r"\}\{[a-z_]+\}", (task, template[:40]))
                self.assertNotRegex(template, r"\{[a-z_]+\}\{", (task, template[:40]))

    def test_every_general_purpose_name_is_in_the_prompt(self):
        """The audit's case: the cut needs O*NET's counts, so the prompt must give the names it leaves out."""
        ranked = sorted(general_purpose(), key=lambda name: (-software_count()[name], name.casefold()))
        self.assertEqual(R.general_text(), "; ".join(ranked))
        self.assertEqual(len(ranked), 35)
        self.assertFalse([name for name in ranked if ";" in name])   # the separator is in no name of the list
        for name in ("Microsoft Excel", "Python", "Structured query language SQL", "Autodesk AutoCAD", "R"):
            self.assertIn(name, ranked)
        for template in R.TEMPLATES[R.T_SOFTWARE]:
            self.assertNotIn("such as", template)
            self.assertNotIn("for instance", template)
            self.assertNotIn("for example", template)

    def test_the_role_tasks_wordings_say_that_a_nearly_shared_statement_is_left_out(self):
        for template in R.TEMPLATES[R.T_TASKS]:
            self.assertRegex(template, r"nearly|almost", template[:40])

    def test_the_scoring_notes_cover_every_task(self):
        self.assertEqual(set(R.SCORING), set(R.TASKS))
        self.assertIn("product_key", R.SCORING[R.T_SOFTWARE])
        self.assertIn("never on an alias", R.SCORING[R.T_SOFTWARE])
        self.assertIn("categories 10 and 11", R.SCORING[R.T_PREPARATION])
        self.assertNotIn("experience", R.SCORING[R.T_PREPARATION])
        # Audit: the notes gave other rules than the scorer's.
        self.assertIn("each statement used once", R.SCORING[R.T_TASKS])
        self.assertNotIn("best chrF against every statement", R.SCORING[R.T_TASKS])
        self.assertIn("vendor\'s name alone earns none", R.SCORING[R.T_SOFTWARE])
        self.assertIn('" or "', R.SCORING[R.T_PREPARATION])
        self.assertFalse(hasattr(R, "CHANGES_NEEDED"))

    def test_same_pattern_as_the_mix(self):
        try:
            from mix.build import pattern as mix_pattern
        except Exception as error:  # the mix is another agent's file and may not import here
            self.skipTest("mix.build does not import: %r" % (error,))
        for templates in R.TEMPLATES.values():
            for template in templates:
                self.assertEqual(mix_pattern(template).pattern, pattern(template).pattern)


# ---------------------------------------------------------------------------
# The rows as built
# ---------------------------------------------------------------------------


class Built(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks, cls.tally, cls.rows, cls.read = built()

    def slots(self, row):
        return self.read[row["id"]][1]

    def code(self, row):
        return self.read[row["id"]][2]

    def by_code(self, task):
        out = defaultdict(list)
        for r in self.tasks[task]:
            out[self.code(r)].append(r)
        return out


class Rows(Built):
    def test_counts(self):
        for task in R.TASKS:
            count = Counter(r["split"] for r in self.tasks[task])
            self.assertEqual(tuple(count[s] for s in SPLITS), ROWS[task], task)
        kinds = Counter(expected_class(self.code(r)) for r in self.rows if r["split"] != TRAIN)
        self.assertEqual(kinds["seen"], SEEN_ROWS)
        self.assertEqual(kinds[EVAL_A] + kinds[EVAL_B], UNSEEN_ROWS)

    def test_row_shape(self):
        for r in self.rows:
            self.assertEqual(set(r), {"id", "task", "lang", "split", "messages", "concepts", "source", "answer"})
            self.assertEqual((r["lang"], r["source"]), ("en", "onet-31.0"))
            self.assertIn(r["split"], SPLITS)
            self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"])
            self.assertEqual(r["concepts"], sorted(set(r["concepts"])))
            self.assertTrue(all(SOC.fullmatch(c) for c in r["concepts"]), r["id"])
            user = r["messages"][0]["content"]
            self.assertEqual(r["id"], hashlib.sha1(f"{r['task']}|en|{user}".encode()).hexdigest()[:16])

    def test_target_is_the_answer(self):
        for r in self.rows:
            self.assertEqual(r["messages"][1]["content"], dumps(r["answer"]))
            self.assertEqual(json.loads(r["messages"][1]["content"]), r["answer"])

    def test_ids_are_distinct_within_and_across_the_tasks(self):
        ids = [r["id"] for r in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        users = [(r["task"], r["messages"][0]["content"]) for r in self.rows]
        self.assertEqual(len(users), len(set(users)))

    def test_concepts(self):
        for r in self.rows:
            if r["task"] == R.T_CHOICE:
                self.assertEqual(len(r["concepts"]), 6, r["id"])
                self.assertIn(self.code(r), r["concepts"])
            else:
                self.assertEqual(r["concepts"], [self.code(r)], r["id"])

    def test_split_follows_the_class_of_every_code(self):
        for r in self.rows:
            classes = {expected_class(c) for c in r["concepts"]}
            self.assertNotIn("twin", classes, r["id"])
            self.assertEqual(r["split"], expected_split(self.code(r)), r["id"])
            if r["split"] == TRAIN:
                self.assertEqual(classes, {TRAIN}, r["id"])
            else:
                # a held-out row names held-out codes only, and none that would move it to another split
                self.assertLessEqual(classes, set(POOLS[expected_class(self.code(r))]), r["id"])
                if r["task"] != R.T_CHOICE:
                    self.assertEqual(len(classes), 1, r["id"])

    def test_tally_of_kinds_matches_the_rows(self):
        kinds = {EVAL_A: "unseen-esco-family", EVAL_B: "unseen-esco-occupation", "seen": "seen-occupation"}
        for task in R.TASKS:
            count = Counter(kinds[expected_class(self.code(r))] for r in self.tasks[task] if r["split"] != TRAIN)
            self.assertEqual({k: self.tally[(task, "eval row kind", k)] for k in kinds.values()},
                             {k: count[k] for k in kinds.values()}, task)

    def test_no_title_of_a_train_or_seen_row_is_a_held_out_string(self):
        self.assertEqual(self.tally[(R.T_PREPARATION, "left out", "title is a held-out title or label")], 0)
        held = us_titles.heldout_strings()
        for r in self.rows:
            if expected_class(self.code(r)) in (TRAIN, "seen"):
                self.assertNotIn(fold(titles()[self.code(r)]), held, r["id"])


class Prompts(Built):
    def test_every_wording_is_used_and_picked_by_the_stated_key(self):
        for task in R.TASKS:
            self.assertEqual({self.read[r["id"]][0] for r in self.tasks[task]}, set(range(6)), task)
        for r in self.rows:
            index, slots, code = self.read[r["id"]]
            k = {
                R.T_PREPARATION: lambda: "%s|%s" % (code, next(iter(r["answer"]))),
                R.T_SOFTWARE: lambda: code,
                R.T_CATEGORY: lambda: slots["input"],
                R.T_CHOICE: lambda: "%s|%s" % (code, self.target(r)[0]),
                R.T_FROM_TASKS: lambda: "%s|%s" % (code, self.bundle_ids(r)[0]),
                R.T_TASKS: lambda: code,
            }[r["task"]]()
            self.assertEqual(index, sha_pick("%s|%s" % (r["task"], k), 6), r["id"])

    def target(self, row):
        """(Task ID, text) of the right option of a us-task-choice row."""
        text = option_texts(self.slots(row)["options"])[ALPHABET.index(row["answer"]["choice"])]
        return [(i, t) for i, t, _ in all_statements()[self.code(row)] if t == text][0]

    def bundle_ids(self, row):
        lines = [line[2:] for line in self.slots(row)["input"].split("\n")]
        ids = {t: i for i, t, _ in all_statements()[self.code(row)]}
        return [ids[line] for line in lines]

    def test_every_prompt_names_its_output_format(self):
        keys = {R.T_SOFTWARE: ('"software"',), R.T_CATEGORY: ('"choice"',), R.T_CHOICE: ('"choice"',),
                R.T_FROM_TASKS: ('"occupation"', '"soc"', "00-0000.00"), R.T_TASKS: ('"tasks"',)}
        for r in self.rows:
            user = r["messages"][0]["content"]
            self.assertIn("JSON", user, r["id"])
            if r["task"] == R.T_PREPARATION:
                field = next(iter(r["answer"]))
                self.assertIn('{"%s": ' % field, user, r["id"])
                self.assertEqual(self.slots(r)["key"], field)
            else:
                for needle in keys[r["task"]]:
                    self.assertIn(needle, user, r["id"])
            self.assertFalse(SLOT.search(user.replace(self.slots(r)["input"], "")), r["id"])

    def test_a_capped_list_says_how_many(self):
        for task, name in ((R.T_SOFTWARE, "software"), (R.T_TASKS, "tasks")):
            for r in self.tasks[task]:
                n = len(r["answer"][name])
                self.assertEqual(self.slots(r)["n"], str(n), r["id"])
                self.assertTrue(3 <= n <= 8, r["id"])

    def test_a_class_answer_is_one_of_the_classes_listed(self):
        for r in self.tasks[R.T_PREPARATION]:
            (field, value), = r["answer"].items()
            lines = self.slots(r)["classes"].split("\n")
            self.assertEqual(self.slots(r)["ask"], R.ASKS[field])
            if field == "job_zone":
                self.assertEqual([line.split(" = ")[0] for line in lines], ["2", "3", "4", "5"])
                self.assertIn(value, (2, 3, 4, 5))
                self.assertIsInstance(value, int)
                self.assertIn("as a number", self.slots(r)["value"])
            else:
                self.assertTrue(all(line.startswith("- ") for line in lines))
                self.assertEqual(sum(line[2:] == value for line in lines), 1, r["id"])
                self.assertEqual((field, len(lines)), ("education", 12))
                self.assertIn("without the dash", self.slots(r)["value"])

    def test_no_prompt_quotes_the_job_zone_examples(self):
        reference = table("job_zone_reference.csv")
        for r in self.tasks[R.T_PREPARATION]:
            user = r["messages"][0]["content"]
            for line in reference:
                for column in ("Experience", "Examples", "Education", "Job Training"):
                    self.assertNotIn(line[column], user)


class Preparation(Built):
    def test_answers_recomputed_from_the_files(self):
        expected = {k: v for k, v in expected_preparation().items() if expected_class(k[0]) != "twin"}
        found = {}
        for r in self.tasks[R.T_PREPARATION]:
            (field, value), = r["answer"].items()
            found[(self.code(r), field)] = value
        self.assertEqual(len(found), len(self.tasks[R.T_PREPARATION]))
        self.assertEqual(found, expected)

    def test_rows_per_field(self):
        count = Counter((next(iter(r["answer"])), expected_class(self.code(r))) for r in self.tasks[R.T_PREPARATION])
        self.assertEqual([count[("job_zone", c)] for c in (TRAIN, "seen", EVAL_A, EVAL_B)], [568, 127, 33, 12])
        self.assertEqual([count[("education", c)] for c in (TRAIN, "seen", EVAL_A, EVAL_B)], [429, 99, 26, 10])
        self.assertEqual({field for field, _ in count}, {"job_zone", "education"})

    def test_no_education_answer_turns_on_one_respondent(self):
        """The audit's case: 47 rows whose two largest shares were less than 100 / N apart."""
        survey = defaultdict(list)
        for r in table("education.csv"):
            if r["Element ID"] == "2.D.1":
                survey[r["O*NET-SOC Code"]].append((Decimal(r["Data Value"]), int(r["N"]), r["Recommend Suppress"]))
        rows = [r for r in self.tasks[R.T_PREPARATION] if "education" in r["answer"]]
        for r in rows:
            found = sorted(survey[self.code(r)], reverse=True)
            self.assertGreaterEqual((found[0][0] - found[1][0]) * found[0][1], 100, r["id"])
            self.assertNotIn("Y", {flag for _, _, flag in found}, r["id"])
        close = [code for code, found in survey.items() if expected_class(code) != "twin"
                 and "Y" not in {flag for _, _, flag in found}
                 and (sorted(found, reverse=True)[0][0] - sorted(found, reverse=True)[1][0]) * found[0][1] < 100]
        self.assertEqual(len(close), 52)   # 5 ties and 47 leads of less than one respondent
        self.assertEqual(self.tally[(R.T_PREPARATION, "left out", "education: the two largest shares are less than "
                                     "one respondent apart")], 47)
        self.assertEqual(self.tally[(R.T_PREPARATION, "left out", "education: the two largest shares are equal")], 5)

    def test_the_prompt_does_not_call_every_respondent_a_worker(self):
        for r in self.tasks[R.T_PREPARATION]:
            user = r["messages"][0]["content"]
            self.assertNotIn("workers O*NET surveyed", user)
            if "education" in r["answer"]:
                self.assertIn("occupational experts", user)

    def test_the_classes_listed_are_those_of_the_codes_own_scale(self):
        scales = {r["O*NET-SOC Code"]: r["Scale ID"] for r in table("education.csv") if r["Element ID"] == "2.D.1"}
        seen = Counter()
        for r in self.tasks[R.T_PREPARATION]:
            if "education" in r["answer"]:
                scale = scales[self.code(r)]
                seen[scale] += 1
                research = "- Doctor's Degree - Research/Scholarship (such as a Ph.D.)"
                self.assertEqual(research in self.slots(r)["classes"].split("\n"), scale == "RQ", r["id"])
                self.assertEqual("- First Professional Degree" in self.slots(r)["classes"].split("\n"), scale == "RL")
        self.assertEqual(seen, Counter(RL=485, RQ=79))

    def test_known_answers(self):
        found = {next(iter(r["answer"])): r for r in self.by_code(R.T_PREPARATION)["11-9199.02"]}
        self.assertEqual({k: r["answer"][k] for k, r in found.items()}, {
            "job_zone": 4, "education": "Bachelor's Degree"})
        ship = {next(iter(r["answer"])): r["answer"] for r in self.by_code(R.T_PREPARATION)["53-5031.00"]}
        self.assertEqual(ship, {
            "job_zone": {"job_zone": 3},
            "education": {"education": "High School Diploma or the equivalent (such as a GED)"}})


class Software(Built):
    def test_answers_recomputed_from_the_files(self):
        expected = {code: expected_software(code) for code in data_codes() if expected_class(code) != "twin"}
        found = {self.code(r): r["answer"]["software"] for r in self.tasks[R.T_SOFTWARE]}
        self.assertEqual(found, {code: names for code, names in expected.items() if names})
        self.assertEqual(sum(1 for names in expected.values() if not names), 100)

    def test_the_cut(self):
        self.assertEqual(len(general_purpose()), 35)
        self.assertEqual(set(R.over_listed()), set(general_purpose()))
        self.assertEqual(R.over_listed()[:3], ("Microsoft Excel", "Microsoft Office software", "Microsoft Word"))
        self.assertEqual(sum(software_count()[name] for name in general_purpose()), 8477)
        for r in self.tasks[R.T_SOFTWARE]:
            self.assertFalse(general_purpose().intersection(r["answer"]["software"]), r["id"])
            self.assertEqual(len(set(r["answer"]["software"])), len(r["answer"]["software"]))

    def test_every_prompt_names_the_software_it_leaves_out(self):
        """The audit's case: 17 of the 35 names are specialist tools (Python, SQL, AutoCAD) nobody could guess."""
        general = "; ".join(sorted(general_purpose(), key=lambda name: (-software_count()[name], name.casefold())))
        for r in self.tasks[R.T_SOFTWARE]:
            self.assertEqual(self.slots(r)["general"], general, r["id"])
            user = r["messages"][0]["content"]
            listed = {x["Workplace Example"] for x in software_rows()[self.code(r)]}
            for name in listed & general_purpose():       # whatever the occupation loses is named in its own prompt
                self.assertIn(name, user, (r["id"], name))

    def test_no_answer_holds_a_product_twice_or_a_spelling_of_a_name_left_out(self):
        """The audit's cases: 'Epic Systems' with 'Epic Systems software'; 'Esri ArcGIS' beside 'ESRI ArcGIS software'."""
        twice = 0
        for r in self.tasks[R.T_SOFTWARE]:
            names = r["answer"]["software"]
            self.assertEqual(len({product(n) for n in names}), len(names), r["id"])
            self.assertFalse(general_products().intersection(product(n) for n in names), r["id"])
            listed = [x["Workplace Example"] for x in software_rows()[self.code(r)]
                      if product(x["Workplace Example"]) not in general_products()]
            twice += len({product(n) for n in listed}) < len(listed)
        self.assertGreater(twice, 5)   # codes whose list spells a product twice: the rule is at work

    def test_no_pair_is_listed_twice_and_no_name_twice_spelled(self):
        pairs = Counter((r["O*NET-SOC Code"], r["Workplace Example"]) for r in table("software_skills.csv"))
        self.assertEqual(max(pairs.values()), 1)
        self.assertEqual(len({fold(n) for n in software_count()}), len(software_count()))

    def test_ship_engineers(self):
        row, = self.by_code(R.T_SOFTWARE)["53-5031.00"]
        self.assertEqual(row["answer"], {"software": [
            "Apple macOS", "Oracle Database", "Salesforce software", "Wonderware software",
            "Electronic data interchange EDI software", "Computer aided dispatch software",
            "Computerized maintenance management system CMMS", "Damen DAMOS"]})
        self.assertEqual(row["split"], TRAIN)


class Categories(Built):
    def test_rows_recomputed_from_the_files(self):
        expected = expected_categories()
        found = {}
        for r in self.tasks[R.T_CATEGORY]:
            slots = self.slots(r)
            found[slots["input"]] = (self.code(r), option_texts(slots["options"]), r["answer"]["choice"])
        self.assertEqual(len(found), len(self.tasks[R.T_CATEGORY]))   # one row per product
        self.assertEqual(found, expected)

    def test_one_right_option_among_six(self):
        per_code = Counter()
        for r in self.tasks[R.T_CATEGORY]:
            slots = self.slots(r)
            options = option_texts(slots["options"])
            self.assertEqual(len(options), 6)
            self.assertEqual(len(set(options)), 6)
            codes, cats = product_facts()[product(slots["input"])]
            self.assertEqual(cats, [options[ALPHABET.index(r["answer"]["choice"])]])
            self.assertGreaterEqual(len(codes), 2)
            self.assertIn(slots["input"], [x["Workplace Example"] for x in software_rows()[self.code(r)]])
            per_code[self.code(r)] += 1
        self.assertEqual(max(per_code.values()), 8)

    def test_one_row_per_product_whatever_its_spelling(self):
        """The audit's cases: 'Bentley Systems InRoads Suite' in train under one category and 'Bentley InRoads Suite'
        in eval under another; 'CNC Mastercam' in train stating the answer of 'CNC Software Mastercam' in eval."""
        rows = {self.slots(r)["input"]: r for r in self.tasks[R.T_CATEGORY]}
        self.assertEqual(len({product(name) for name in rows}), len(rows))
        for name in ("Bentley Systems InRoads Suite", "Bentley InRoads Suite", "Contact management software",
                     "Contact management systems", "Tradesman's Software Master Estimator",
                     "Tradesman&apos;s Software Master Estimator"):
            self.assertNotIn(name, rows)
            self.assertGreater(len(product_facts()[product(name)][1]), 1, name)
        self.assertEqual(sum(name in rows for name in ("CNC Mastercam", "CNC Software Mastercam")), 1)
        several = [k for k, (_, cats) in product_facts().items() if len(cats) > 1]
        self.assertEqual(self.tally[(R.T_CATEGORY, "left out", "product filed under several categories")],
                         sum(len(product_facts()[k][0]) >= 2 for k in several))

    def picker(self, score, rows):
        """Expected accuracy of taking the option with the highest score, ties split."""
        total = 0.0
        for r in rows:
            options = option_texts(self.slots(r)["options"])
            scores = [score(o) for o in options]
            best = [i for i, x in enumerate(scores) if x == max(scores)]
            total += (ALPHABET.index(r["answer"]["choice"]) in best) / len(best)
        return total / len(rows)

    def test_an_answer_that_never_reads_the_product_stays_near_chance(self):
        """The audit's case: the option most often right in train scored 0.41 on the eval rows, and the option
        with the best rate of being right when offered 0.45, against a chance of 0.167."""
        train = [r for r in self.tasks[R.T_CATEGORY] if r["split"] == TRAIN]
        held = [r for r in self.tasks[R.T_CATEGORY] if r["split"] != TRAIN]
        right, shown = Counter(), Counter()
        for r in train:
            options = option_texts(self.slots(r)["options"])
            shown.update(options)
            right[options[ALPHABET.index(r["answer"]["choice"])]] += 1
        weight = Counter(product_facts()[k][1][0] for k in asked_products())
        pickers = {
            "most often right in train": lambda o: right[o],
            "rate of being right when offered in train": lambda o: right[o] / shown[o] if shown[o] else 0.0,
            "most products": lambda o: weight[o],
        }
        for name, score in pickers.items():
            self.assertLess(self.picker(score, held), 0.25, name)
        self.assertLess(self.picker(pickers["rate of being right when offered in train"], train), 0.33)
        # no category is offered in a fifth of the train rows and right in under one row in twenty of those
        self.assertFalse([c for c in shown if shown[c] >= len(train) / 5 and right[c] < shown[c] / 20])

    def test_three_wrong_options_are_categories_of_the_occupations_software(self):
        own_total = 0
        for r in self.tasks[R.T_CATEGORY]:
            options = option_texts(self.slots(r)["options"])
            right = options[ALPHABET.index(r["answer"]["choice"])]
            own = {x["Element Name"] for x in software_rows()[self.code(r)]} - {right}
            wrong = [o for o in options if o != right]
            self.assertGreaterEqual(len(own.intersection(wrong)), min(3, len(own)), r["id"])
            own_total += len(own.intersection(wrong))
        self.assertGreater(own_total / len(self.tasks[R.T_CATEGORY]), 3.0)
        self.assertLess(own_total / len(self.tasks[R.T_CATEGORY]), 3.5)

    def test_amazon_kinesis(self):
        row, = [r for r in self.tasks[R.T_CATEGORY] if self.slots(r)["input"] == "Amazon Kinesis"]
        self.assertEqual(self.code(row), "15-1252.00")
        self.assertEqual(option_texts(self.slots(row)["options"]), [
            "Financial analysis software", "Geographic information system", "Data base management system software",
            "Web platform development software", "Clustering software", "Analytical or scientific software"])
        self.assertEqual((row["answer"], row["split"]), ({"choice": "c"}, TRAIN))


class Choices(Built):
    def test_one_statement_of_the_occupation_among_six(self):
        owners = statement_owners()
        for r in self.tasks[R.T_CHOICE]:
            code = self.code(r)
            options = option_texts(self.slots(r)["options"])
            self.assertEqual(len(options), 6)
            self.assertEqual(len({fold(o) for o in options}), 6)
            belongs = [owners[fold(o)] for o in options]
            self.assertTrue(all(len(found) == 1 for found in belongs), r["id"])   # S1
            mine = [i for i, found in enumerate(belongs) if found == {code}]
            self.assertEqual([ALPHABET[i] for i in mine], [r["answer"]["choice"]], r["id"])
            others = sorted(next(iter(found)) for i, found in enumerate(belongs) if i not in mine)
            self.assertEqual(sorted(set(others)), others, r["id"])
            self.assertEqual(sorted(others + [code]), r["concepts"], r["id"])
            barred = us_titles.stems(titles()[code])
            own = [word_set(t) for _, t, _ in all_statements()[code]]
            for i, option in enumerate(options):
                owner = next(iter(belongs[i]))
                self.assertFalse(broken(owner, option), (r["id"], option))          # S1, S2, S3
                self.assertFalse(us_titles.stems(option) & barred, (r["id"], option))
                if i not in mine:
                    self.assertNotEqual(owner[:4], code[:4], r["id"])
                    self.assertIn(expected_class(owner), POOLS[expected_class(code)], r["id"])
                    words = word_set(option)
                    # the audit's case: 47 wrong options shared 0.4 or more of their words with a task of the target
                    self.assertTrue(all(len(words & w) / len(words | w) < 0.4 for w in own), (r["id"], option))

    def test_targets_recomputed_from_the_files(self):
        found = defaultdict(set)
        for r in self.tasks[R.T_CHOICE]:
            text = option_texts(self.slots(r)["options"])[ALPHABET.index(r["answer"]["choice"])]
            found[self.code(r)].add(text)
        expected = {}
        for code in data_codes():
            if expected_class(code) != "twin" and expected_targets(code):
                expected[code] = {text for _, text in expected_targets(code)}
        self.assertEqual(dict(found), expected)
        self.assertEqual(max(len(v) for v in found.values()), 4)

    def test_wrong_options_and_places_recomputed_on_a_hashed_sample(self):
        checked = 0
        for r in self.tasks[R.T_CHOICE]:
            if sha_pick("test-sample|" + r["id"], 6):
                continue
            code = self.code(r)
            options = option_texts(self.slots(r)["options"])
            target = [(i, t) for i, t in expected_targets(code) if t in options]
            self.assertEqual(len(target), 1, r["id"])
            target_id = target[0][0]
            wrong = expected_wrong(code, target_id)
            self.assertEqual(len(wrong), 5, r["id"])
            placed = sorted([(target_id, target[0][1])] + [(i, t) for _, i, t in wrong], key=lambda s: (
                order("us-task-choice|place|%s|%s|%s" % (code, target_id, s[0])), s[0]))
            self.assertEqual(options, [t for _, t in placed], r["id"])
            self.assertEqual(sorted([code] + [x for x, _, _ in wrong]), r["concepts"], r["id"])
            checked += 1
        self.assertGreater(checked, 300)

    def test_ship_engineers(self):
        rows = [r for r in self.by_code(R.T_CHOICE)["53-5031.00"]
                if "Order and receive engine room stores" in r["messages"][0]["content"]]
        self.assertEqual(len(rows), 1)
        options = option_texts(self.slots(rows[0])["options"])
        self.assertEqual(rows[0]["answer"], {"choice": "f"})
        self.assertEqual(options[0], "Call out train signals to assistants to verify meanings.")
        self.assertEqual(options[3], "Make minor repairs to vehicles.")
        self.assertEqual(rows[0]["concepts"], ["53-2012.00", "53-3051.00", "53-4011.00", "53-5031.00", "53-7062.00",
                                               "53-7121.00"])

    def test_same_major_tally(self):
        same, rows = Counter(), Counter()
        for r in self.tasks[R.T_CHOICE]:
            code = self.code(r)
            kind = R.KINDS.get(expected_class(code), TRAIN)
            same[kind] += sum(c[:2] == code[:2] for c in r["concepts"]) - 1
            rows[kind] += 1
        for kind, n in same.items():
            self.assertEqual(self.tally[(R.T_CHOICE, "wrong options from the target's major group", kind)], n)
        # the audit's case: 1.3 and 0.7 wrong options of the target's major group on the two unseen kinds,
        # against 4.8 in train, because an unseen target could only draw on the few codes of its own class
        for kind in R.KINDS.values():
            self.assertGreater(same[kind] / rows[kind], 3.0, kind)
        self.assertGreater(same[TRAIN] / rows[TRAIN], 4.5)

    def test_an_unseen_target_draws_on_seen_codes(self):
        seen = 0
        for r in self.tasks[R.T_CHOICE]:
            klass = expected_class(self.code(r))
            others = {expected_class(c) for c in r["concepts"] if c != self.code(r)}
            if klass in (EVAL_A, EVAL_B):
                seen += "seen" in others
            if klass != EVAL_A:
                self.assertNotIn(EVAL_A, others, r["id"])   # it would move the row to eval_a
        self.assertGreater(seen, 100)


class FromTasks(Built):
    def test_bundles_recomputed_from_the_files(self):
        found = defaultdict(list)
        for r in self.tasks[R.T_FROM_TASKS]:
            found[r["answer"]["soc"]].append(self.slots(r)["input"])
            self.assertEqual(r["answer"], {"occupation": titles()[r["answer"]["soc"]], "soc": r["answer"]["soc"]})
        expected = {}
        for code in data_codes():
            bundles = expected_bundles(code) if expected_class(code) != "twin" else []
            if bundles:
                expected[code] = ["\n".join("- " + text for _, text in bundle) for bundle in bundles]
        self.assertEqual(dict(found), expected)

    def test_every_statement_shown_belongs_to_one_code(self):
        shown = Counter()
        for r in self.tasks[R.T_FROM_TASKS]:
            lines = self.slots(r)["input"].split("\n")
            self.assertEqual(len(lines), 3, r["id"])
            for line in lines:
                self.assertTrue(line.startswith("- "))
                self.assertEqual(statement_owners()[fold(line[2:])], {r["answer"]["soc"]}, r["id"])
                self.assertFalse(broken(r["answer"]["soc"], line[2:]), r["id"])
                shown[fold(line[2:])] += 1
        self.assertEqual(max(shown.values()), 1)   # no statement in two bundles
        self.assertEqual(max(Counter(r["answer"]["soc"] for r in self.tasks[R.T_FROM_TASKS]).values()), 4)

    def test_ship_engineers(self):
        inputs = [self.slots(r)["input"] for r in self.by_code(R.T_FROM_TASKS)["53-5031.00"]]
        self.assertIn(
            "- Monitor engine, machinery, or equipment indicators when vessels are underway, and report "
            "abnormalities to appropriate shipboard staff.\n"
            "- Record orders for changes in ship speed or direction, and note gauge readings or test data, such as "
            "revolutions per minute or voltage output, in engineering logs or bellbooks.\n"
            "- Operate or maintain off-loading liquid pumps or valves.", inputs)
        self.assertEqual(len(inputs), 4)


class RoleTasks(Built):
    def test_answers_recomputed_from_the_files(self):
        expected = {code: expected_tasks(code) for code in data_codes() if expected_class(code) != "twin"}
        found = {self.code(r): r["answer"]["tasks"] for r in self.tasks[R.T_TASKS]}
        self.assertEqual(found, {code: tasks for code, tasks in expected.items() if tasks})

    def test_only_core_statements_in_file_order(self):
        for r in self.tasks[R.T_TASKS]:
            code = self.code(r)
            kinds = {t: (n, kind) for n, (_, t, kind) in enumerate(all_statements()[code])}
            places = [kinds[t][0] for t in r["answer"]["tasks"]]
            self.assertEqual(places, sorted(places), r["id"])
            self.assertEqual({kinds[t][1] for t in r["answer"]["tasks"]}, {"Core"}, r["id"])
            for t in r["answer"]["tasks"]:
                self.assertFalse(broken(code, t) & {1, 2}, (r["id"], t))

    def test_ship_engineers(self):
        row, = self.by_code(R.T_TASKS)["53-5031.00"]
        tasks = row["answer"]["tasks"]
        self.assertEqual(len(tasks), 8)
        self.assertTrue(tasks[0].startswith("Monitor engine, machinery, or equipment indicators"))
        self.assertEqual(tasks[7], "Maintain complete records of engineering department activities, including "
                                   "machine operations.")


class Leaks(Built):
    def test_no_code_is_the_subject_of_train_and_eval_rows(self):
        train = {c for r in self.rows if r["split"] == TRAIN for c in r["concepts"]}
        held = {c for r in self.rows if r["split"] != TRAIN for c in r["concepts"]}
        self.assertTrue(train and held)
        self.assertFalse(train & held)

    def test_no_train_row_names_a_held_out_code_or_title(self):
        outside = {c: fold(t) for c, t in titles().items() if c in data_codes() and expected_class(c) != TRAIN}
        for r in self.rows:
            if r["split"] != TRAIN:
                continue
            index, slots, code = self.read[r["id"]]
            self.assertNotIn(code, outside, r["id"])
            for text in texts_of(r):
                found = set(SOC.findall(text)) - {"00-0000.00"}   # the format the prompt shows
                self.assertLessEqual(found, set(r["concepts"]), r["id"])
            if r["task"] == R.T_FROM_TASKS:
                self.assertNotIn(fold(r["answer"]["occupation"]), set(outside.values()))

    def test_statements_of_train_rows_belong_to_train_codes(self):
        """A statement is a fact about its one code: train rows show those of train codes only."""
        shown = self.statements_shown(train=True)
        self.assertGreater(len(shown), 9000)
        for text in shown:
            owner, = statement_owners()[text]
            self.assertEqual(expected_class(owner), TRAIN, text)

    def statements_shown(self, train):
        out = set()
        for r in self.rows:
            if (r["split"] == TRAIN) != train:
                continue
            slots = self.slots(r)
            if r["task"] == R.T_CHOICE:
                out |= {fold(o) for o in option_texts(slots["options"])}
            elif r["task"] == R.T_FROM_TASKS:
                out |= {fold(line[2:]) for line in slots["input"].split("\n")}
            elif r["task"] == R.T_TASKS:
                out |= {fold(t) for t in r["answer"]["tasks"]}
        return out

    def test_no_eval_statement_is_in_a_train_row(self):
        train, held = self.statements_shown(train=True), self.statements_shown(train=False)
        self.assertTrue(held)
        self.assertFalse(train & held)
        text = "\n".join(fold(t) for r in self.rows if r["split"] == TRAIN for t in texts_of(r))
        for statement in sorted(held):
            self.assertNotIn(statement, text)

    def test_no_statement_shown_is_another_codes_statement_up_to_punctuation(self):
        """The audit's case: 'Wet concrete surface, and rub with stone ...' under a seen code and the same text
        without its comma under a train code; 49 rows carried such a statement across the split."""
        loose = defaultdict(set)
        for code, found in all_statements().items():
            for _, text, _ in found:
                loose[" ".join(re.findall(r"\w+", fold(text)))].add(code)
        self.assertGreater(sum(len(codes) > 1 for codes in loose.values()), 400)
        shown = self.statements_shown(train=True) | self.statements_shown(train=False)
        self.assertGreater(len(shown), 11000)
        for text in shown:
            self.assertEqual(len(loose[" ".join(re.findall(r"\w+", text))]), 1, text)

    def test_no_statement_shown_is_nearly_another_codes_statement(self):
        """Every statement shown, against every statement of the file: none of another code within one word in ten."""
        rows = [(code, word_set(text)) for code, found in all_statements().items() for _, text, _ in found]
        by_size = defaultdict(list)
        for code, mine in rows:
            by_size[len(mine)].append((code, mine))
        shown = sorted(self.statements_shown(train=True) | self.statements_shown(train=False))
        checked = 0
        for text in shown:
            if sha_pick("near-shown|" + text, 12):
                continue
            checked += 1
            owner, = statement_owners()[text]
            mine = word_set(text)
            for size in range(len(mine) * 9 // 10, len(mine) * 10 // 9 + 1):
                for code, theirs in by_size.get(size, ()):
                    self.assertFalse(code != owner and one_text(mine, theirs), text)
        self.assertGreater(checked, 800)

    def test_no_eval_statement_is_nearly_a_train_statement(self):
        """The audit's case: 'Dislodge and clear jammed materials ... machinery or equipment' against '... and equipment'."""
        train = [(text, word_set(text)) for text in sorted(self.statements_shown(train=True))]
        by_size = defaultdict(list)
        for text, mine in train:
            by_size[len(mine)].append(mine)
        for text in sorted(self.statements_shown(train=False)):
            mine = word_set(text)
            for size in range(len(mine) * 9 // 10, len(mine) * 10 // 9 + 1):
                for theirs in by_size.get(size, ()):
                    self.assertFalse(one_text(mine, theirs), text)

    def test_no_statement_shown_stands_in_a_description(self):
        for statement in self.statements_shown(train=True) | self.statements_shown(train=False):
            self.assertNotIn(statement[:-1] if statement.endswith(".") else statement, described())

    def test_a_software_product_has_one_category_row(self):
        names = Counter(product(self.slots(r)["input"]) for r in self.tasks[R.T_CATEGORY])
        self.assertEqual(max(names.values()), 1)
        train = {product(self.slots(r)["input"]) for r in self.tasks[R.T_CATEGORY] if r["split"] == TRAIN}
        held = {product(self.slots(r)["input"]) for r in self.tasks[R.T_CATEGORY] if r["split"] != TRAIN}
        self.assertTrue(train and held)
        self.assertFalse(train & held)

    def test_no_train_row_states_the_category_of_an_eval_product(self):
        """Category names stand in train rows only as options of other products; software lists hold names only."""
        categories = {c.casefold() for _, cats in product_facts().values() for c in cats}
        for r in self.tasks[R.T_SOFTWARE]:
            self.assertFalse(categories.intersection(n.casefold() for n in r["answer"]["software"])
                             - {n.casefold() for n in software_count()}, r["id"])
            self.assertNotIn("category", r["messages"][0]["content"])

    def test_no_eval_preparation_answer_is_stated_by_a_train_row(self):
        """The only rows that state a Job Zone, a level or an amount are us-preparation rows of the same code."""
        held = {(self.code(r), next(iter(r["answer"]))) for r in self.tasks[R.T_PREPARATION] if r["split"] != TRAIN}
        train = {(self.code(r), next(iter(r["answer"]))) for r in self.tasks[R.T_PREPARATION] if r["split"] == TRAIN}
        self.assertFalse({c for c, _ in held} & {c for c, _ in train})
        for task in R.TASKS:
            if task != R.T_PREPARATION:
                for r in self.tasks[task]:
                    self.assertNotIn("job zone", r["messages"][0]["content"].casefold())

    def test_eval_software_lists_that_equal_a_train_list_are_counted(self):
        train = {tuple(r["answer"]["software"]) for r in self.tasks[R.T_SOFTWARE] if r["split"] == TRAIN}
        same = sum(tuple(r["answer"]["software"]) in train for r in self.tasks[R.T_SOFTWARE] if r["split"] != TRAIN)
        self.assertLessEqual(same, 5)


class Measures(Built):
    def test_floors_and_measures_run_on_the_built_items(self):
        items, tally = R.build_items()
        facts = R.measures(items, tally)
        self.assertEqual(facts["codes by requirement class"],
                         {TRAIN: 568, "seen": 127, EVAL_A: 33, EVAL_B: 12, "twin": 183})
        self.assertEqual(len(facts["software names listed for more than OVER_LISTED occupations"]), 35)
        self.assertEqual(facts["longest answer in characters"][R.T_TASKS],
                         max(len(r["messages"][1]["content"]) for r in self.tasks[R.T_TASKS]))
        floors = R.floors(items)
        zone = floors[R.T_PREPARATION]["job_zone"]["best constant"]
        self.assertEqual((zone["all"]["class"], zone["all"]["rows"]), (2, 172))
        self.assertEqual(zone["unseen-esco-family"]["class"], 5)
        self.assertEqual(floors[R.T_SOFTWARE]["all"]["the five most listed names of the file"], 0.0)
        for task in (R.T_CATEGORY, R.T_CHOICE):
            self.assertAlmostEqual(sum(floors[task]["all"]["letter shares"].values()), 1.0, places=2)
        # the floors a tuned model has for nothing are printed beside the constants
        for field in R.FIELDS:
            guess = floors[R.T_PREPARATION][field]["guess from the family or the title"]
            for kind in ("all",) + tuple(R.KINDS.values()):
                self.assertEqual(set(guess[kind]), {"train's most common class", "nearest train title",
                                                    "train majority of the SOC major group"})
            self.assertGreater(guess["seen-occupation"]["train majority of the SOC major group"]["primary"], 0.6)
            self.assertLess(floors[R.T_PREPARATION][field]["best constant"]["all"]["primary"], 0.45)
        category = floors[R.T_CATEGORY]["all"]
        for name in ("the option most often right in train", "the option with the most products",
                     "the option with the highest rate of being right when offered in train"):
            self.assertLess(category[name], 0.25, name)
        self.assertIn("the category of the nearest train product by name, else the rate pick", category)
        self.assertGreater(floors[R.T_CHOICE]["seen-occupation"][
            "option sharing most words with the occupation's O*NET description"], 0.3)
        self.assertGreater(floors[R.T_FROM_TASKS]["seen-occupation"][
            "retrieval over titles and descriptions, exact code"], 0.2)
        self.assertEqual(facts["held-out codes with a train code of the same six-digit SOC"],
                         ["17-2051.01", "31-9099.01"])
        by_same = facts["us-task-choice: rows by wrong options from the target's major group, by kind"]
        self.assertEqual({kind: sum(found) for kind, found in by_same.items()},
                         {kind: sum(1 for r in self.tasks[R.T_CHOICE]
                                    if R.KINDS.get(expected_class(self.code(r)), TRAIN) == kind)
                          for kind in by_same})
        json.dumps(floors)
        json.dumps(facts)

    def test_constant_zone_floor_by_hand(self):
        held = [r for r in self.tasks[R.T_PREPARATION] if r["split"] != TRAIN and "job_zone" in r["answer"]]
        count = Counter(r["answer"]["job_zone"] for r in held)
        self.assertEqual(count.most_common(1)[0][0], 2)
        self.assertEqual(round(count[2] / len(held), 2), 0.36)


class Determinism(Built):
    def test_second_build_is_identical(self):
        self.assertEqual(digest(*R.build()), digest(self.tasks, self.tally))

    def test_a_fresh_interpreter_with_another_hash_seed_agrees(self):
        env = dict(os.environ, PYTHONHASHSEED="7", PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-c", DIGEST_SCRIPT, R.__file__], cwd=str(PROJECT), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), digest(self.tasks, self.tally))


# ---------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------


def files_built():
    return all((OUT / "gold" / task / (name + ".jsonl")).exists() for task in R.TASKS for name in SPLITS)


@unittest.skipUnless(files_built(), "out/gold holds no us-requirements files: run python3 -m gold.us_requirements")
class Files(Built):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.files = {task: {s: read_jsonl(OUT / "gold" / task / (s + ".jsonl")) for s in SPLITS} for task in R.TASKS}

    def test_the_files_hold_the_rows_as_built(self):
        for task in R.TASKS:
            for s in SPLITS:
                self.assertEqual(self.files[task][s], [r for r in self.tasks[task] if r["split"] == s], (task, s))
            stats = json.loads((OUT / "gold" / task / "stats.json").read_text())
            self.assertEqual(stats, {s: {"en": len(self.files[task][s])} for s in SPLITS}, task)

    def test_assistant_is_the_dumped_answer(self):
        for task in R.TASKS:
            for s in SPLITS:
                for r in self.files[task][s]:
                    self.assertEqual(r["messages"][1]["content"], dumps(r["answer"]))
                    self.assertEqual((r["split"], r["task"]), (s, task))

    def test_ids_are_distinct_within_and_across_the_tasks(self):
        ids = [r["id"] for task in R.TASKS for s in SPLITS for r in self.files[task][s]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), sum(sum(v) for v in ROWS.values()))

    def test_the_report(self):
        path = OUT / "reports" / "gold-us-requirements.json"
        if not path.exists():
            self.skipTest("no report")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["rows"], {task: {s: {"en": len(self.files[task][s])} for s in SPLITS}
                                          for task in R.TASKS})
        classes = report["codes by requirement class"]
        self.assertEqual({name: len(codes) for name, codes in classes.items()},
                         {TRAIN: 568, "seen": 127, EVAL_A: 33, EVAL_B: 12, "twin": 183})
        for name, codes in classes.items():
            self.assertTrue(all(expected_class(c) == name for c in codes), name)
        self.assertEqual(sum(report["eval rows by kind"][task]["seen-occupation"] for task in R.TASKS), SEEN_ROWS)
        self.assertEqual(report["scoring"], dict(R.SCORING))
        # Audit: the report listed finished work and a headline the registry does not have.
        self.assertFalse([name for name in report if "changes" in name])
        self.assertNotIn("taken on the seen", json.dumps(report))

    def test_an_argument_stops_the_builder_before_it_writes(self):
        """Audit: --help and a mistyped argument rebuilt and overwrote out/gold."""
        with tempfile.TemporaryDirectory(prefix="halo-usreq-") as folder:
            env = dict(os.environ, HALO_OUT=folder, PYTHONDONTWRITEBYTECODE="1")
            for argument, status in (("--help", 0), ("--no-such-flag", 2)):
                done = subprocess.run([sys.executable, "-m", "gold.us_requirements", argument], cwd=str(PROJECT),
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      universal_newlines=True)
                self.assertEqual(done.returncode, status, done.stderr)
                self.assertEqual(os.listdir(folder), [], argument)

    @unittest.skipUnless(os.environ.get("HALO_TEST_REBUILD"), "set HALO_TEST_REBUILD=1 to build twice and compare")
    def test_two_builds_write_the_same_bytes(self):
        digests = []
        for seed in ("1", "2"):
            folder = tempfile.mkdtemp(prefix="halo-usreq-")
            try:
                env = dict(os.environ, HALO_OUT=folder, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
                done = subprocess.run([sys.executable, "-m", "gold.us_requirements"], cwd=str(PROJECT), env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                found = {}
                for root, _, names in sorted(os.walk(folder)):
                    for name in sorted(names):
                        path = os.path.join(root, name)
                        with open(path, "rb") as f:
                            found[os.path.relpath(path, folder)] = hashlib.sha256(f.read()).hexdigest()
                digests.append(found)
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        self.assertEqual(digests[0], digests[1])
        self.assertEqual(len(digests[0]), 6 * 4 + 1)
        for name, value in digests[0].items():
            with open(OUT / name, "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), value, name)


@unittest.skipUnless(gold_dir_with(OLDER), "the 20 older gold tasks are not built")
class OlderTasks(Built):
    """Against the train rows of the tasks that were there before: no id shared, no eval answer already stated."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = gold_dir_with(OLDER)
        cls.older = sorted(d.name for d in folder.iterdir() if d.is_dir() and d.name not in R.TASKS
                           and (d / "train.jsonl").exists())
        cls.ids, cls.sentences, cls.held_sentences, cls.zone_rows, cls.train_rows = set(), set(), set(), 0, 0
        for task in cls.older:
            for s in SPLITS:
                path = folder / task / (s + ".jsonl")
                if not path.exists():
                    continue
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        cls.ids.add(line[8:24])
                        if '"lang": "en"' not in line:
                            continue
                        cls.train_rows += s == TRAIN
                        for message in json.loads(line)["messages"]:
                            text = message["content"]
                            if s == TRAIN:
                                cls.zone_rows += "job zone" in text.casefold()
                                cls.sentences |= sentences(text)
                            else:
                                cls.held_sentences |= sentences(text)

    def test_the_older_tasks_are_there(self):
        self.assertEqual(len(self.older), 20)
        self.assertGreater(self.train_rows, 50000)
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{16}", i) for i in self.ids))

    def test_no_id_of_an_older_task(self):
        self.assertFalse(self.ids.intersection(r["id"] for r in self.rows))

    def test_no_eval_statement_is_a_sentence_of_an_older_train_row(self):
        checked = 0
        for r in self.rows:
            if r["split"] == TRAIN:
                continue
            slots = self.slots(r)
            if r["task"] == R.T_CHOICE:
                shown = option_texts(slots["options"])
            elif r["task"] == R.T_FROM_TASKS:
                shown = [line[2:] for line in slots["input"].split("\n")]
            elif r["task"] == R.T_TASKS:
                shown = r["answer"]["tasks"]
            else:
                continue
            for text in shown:
                self.assertNotIn(bare(text), self.sentences, (r["id"], text))
                checked += 1
        self.assertGreater(checked, 5000)

    def test_no_train_statement_is_a_sentence_of_an_older_eval_row(self):
        """ESCO took a few skill descriptions from O*NET task statements: none may cross the split."""
        checked = 0
        for r in self.rows:
            if r["split"] != TRAIN:
                continue
            slots = self.slots(r)
            if r["task"] == R.T_CHOICE:
                shown = option_texts(slots["options"])
            elif r["task"] == R.T_FROM_TASKS:
                shown = [line[2:] for line in slots["input"].split("\n")]
            elif r["task"] == R.T_TASKS:
                shown = r["answer"]["tasks"]
            else:
                continue
            for text in shown:
                self.assertNotIn(bare(text), self.held_sentences, (r["id"], text))
                checked += 1
        self.assertGreater(checked, 20000)

    def test_no_older_train_row_speaks_of_job_zones(self):
        self.assertEqual(self.zone_rows, 0)


if __name__ == "__main__":
    unittest.main()
