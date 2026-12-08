"""Independent leakage and correctness audit of the gold tasks under out/gold.

Reads every out/gold/<task>/{train,eval_a,eval_b}.jsonl and stats.json, the
ESCO v1.2.1 CSVs (en, es, pt), the O*NET 31.0 CSVs and the ESCO-O*NET
crosswalk, and recomputes with its own code what the builders claim: the split
of every row, shared inputs within and across tasks, the row format, the
answers of a sample, what a masked description still gives away, held-out
labels in train text, the O*NET split rule, caps and class balance. It imports
lib.paths and lib.split only, never a builder; the builders' source is read as
text for the source-folder check, and --rebuild runs them as subprocesses.

The six US requirement tasks (us-preparation, us-role-software,
us-software-category, us-task-choice, us-occupation-from-tasks,
us-role-tasks) hold out more than the title tasks do: besides the held-out
codes, the requirements of the 'seen' codes, a hashed share of the codes
whose titles and descriptions the title tasks train on. The audit works out
that class itself (req_class) and reads the rows of the six by it: an eval
row on a seen code is right, a train row that names any code whose class is
not 'train' is a problem, and the counts of codes on a train side and an eval
side are kept apart for the two families, so that a seen code (train in the
title tasks, eval in the requirement tasks, by design) is counted as what it
is. Their answers are recomputed from job_zones.csv, education.csv,
software_skills.csv and task_statements.csv, and every train row of every
task is searched for a task statement, and every train row on a seen code for
a software name, that an eval row of the six shows or asks for.

A train title of the three US title tasks is also compared with the labels of
the held-out ESCO occupations with punctuation read as a space ('Ice Cream
Maker', 'ice-cream maker'), as gold.us_titles.title_drop does since that row
was found in the mix.

  python3 -m tests.audit_gold              print the report as JSON
  python3 -m tests.audit_gold --rebuild    also run every builder twice in a
                                           temporary folder and compare bytes
  python3 -m unittest tests.audit_gold     the zero-tolerance measures as tests

HALO_AUDIT_SAMPLE sets how many rows per task have their answer recomputed
(default 300, 0 for all). The audit prints its report and writes no file under
the project (--rebuild builds into temporary folders that it removes).
"""
import csv
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from collections import Counter, defaultdict, namedtuple
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from lib.paths import CROSSWALK_CSV, LANGS, ONET_DIR, OUT, esco_csv
from lib.split import item_split, occupation_split, pick, skill_split

ROOT = Path(__file__).parent.parent
GOLD = OUT / "gold"
SPLITS = ("train", "eval_a", "eval_b")
HELD_OUT = ("eval_a", "eval_b")
FIELDS = ("id", "task", "lang", "split", "messages", "concepts", "source", "answer")
SAMPLE = int(os.environ.get("HALO_AUDIT_SAMPLE", "300"))
TOP = 15  # labels listed per kind in the held-out label scan
OCC, SKILL, ONET = "occupations", "skills", "O*NET titles"
ENUM_FIELDS = ("choice", "relation", "type", "reuse", "match")  # values the prompt lists as allowed
CAPS = {"essential_skills": 12, "essential_knowledge": 8, "optional_skills": 12, "optional_knowledge": 8}
BUCKET = {"skill/competence": "skills", "knowledge": "knowledge"}
KIND = {"skill/competence": "skill", "knowledge": "knowledge"}
MIN_KEPT = 0.5  # share of a true capped list a train answer must still show
OCCUPATION_CAP = 8
PRIVATE = ("cofferdam-import", "cv-bench", "jobs-bench", "CV_BENCH", "JOBS_BENCH")
UNSTABLE = re.compile(r"^\s*(?:import|from)\s+(random|time|datetime|urllib|socket|http|requests)\b", re.M)

INVISIBLE_CHARS = "".join(map(chr, (0x200B, 0x200C, 0x200D, 0xAD, 0xFEFF)))  # zero-width, soft hyphen, BOM
INVISIBLE = dict.fromkeys(map(ord, INVISIBLE_CHARS))
ITALIC = re.compile(r"</?i>")
WORD = re.compile(r"[^\W_]+")
SOC = re.compile(r"\d\d-\d{4}\.\d\d")
OPTION = re.compile(r"^([a-e])\) (.*)\n?", re.M)

# The six tasks about what a US occupation requires, and the rules their builder states.
REQ_TASKS = ("us-preparation", "us-role-software", "us-software-category", "us-task-choice",
             "us-occupation-from-tasks", "us-role-tasks")
REQ_STATEMENT_TASKS = REQ_TASKS[3:]
REQ_SOFTWARE_TASKS = REQ_TASKS[1:3]
REQ_HELD_KEY, REQ_SHARE = "us-requirements|held|", 18  # the hold-out of these tasks alone, keyed on the six-digit SOC
SEEN, TWIN = "seen", "twin"
REQ_REPORT = OUT / "reports" / "gold-us-requirements.json"
OPTION6 = re.compile(r"^([a-f])\) (.*)\n?", re.M)
OPTION_LINES = {"title-siblings": OPTION, "us-software-category": OPTION6, "us-task-choice": OPTION6}
SIX_LETTERS = list("abcdef")
LETTER_WORD = re.compile(r"[^\W\d_]+")  # letters only: punctuation and numbers do not tell two statements apart
PRODUCT_WORD = re.compile(r"[\w+#]+")
GENERIC_WORDS = ("software", "system", "systems", "suite")  # words that do not tell two spellings of a product apart
OVER_LISTED = 92  # a software example listed for more occupations is general-purpose
MAX_LISTED, MIN_LISTED = 8, 3  # names of us-role-software and statements of us-role-tasks
NEAR_PERCENT = 90  # word Jaccard from which two statements are one text
MAX_JACCARD_PERCENT = 40  # a wrong statement this close to one of the target's occupation is not offered
BUNDLE = 3
EDUCATION, CUT = "2.D.1", ("RL", 10, " - ")
SOURCE_NAMES = ("O*NET 31.0", "O*NET-SOC 2019")  # the digits of a prompt that are no number asked for
ROWS_PER_CODE = {"us-preparation": 2, "us-role-software": 1, "us-software-category": 8, "us-task-choice": 4,
                 "us-occupation-from-tasks": 4, "us-role-tasks": 1}
UNCLEAN = (
    ("invisible character", re.compile("[" + INVISIBLE_CHARS + "]")),
    ("markup tag", re.compile(r"</?(?:i|b|em|strong|p|br|ul|li)>")),
    ("backslash", re.compile(r"\\")),
)


# ------------------------------------------------------------------ text tools


def norm(text):
    """One line, no invisible characters, no <i> tags."""
    return " ".join(ITALIC.sub("", (text or "").translate(INVISIBLE)).split())


def fold(text):
    return norm(text).casefold()


def words(text):
    return WORD.findall(text.casefold())


def spaced(tokens):
    return " " + " ".join(tokens) + " "


def has_phrase(haystack, phrase):
    """True when the words of `phrase` stand together in `haystack` (from spaced())."""
    tokens = words(phrase)
    return bool(tokens) and spaced(tokens) in haystack


def unique(items):
    return list(dict.fromkeys(items))


def canon(value):
    """A target with every string normalised, for comparing substance."""
    if isinstance(value, str):
        return norm(value)
    if isinstance(value, list):
        return [canon(v) for v in value]
    if isinstance(value, dict):
        return {k: canon(v) for k, v in value.items()}
    return value


def dump(obj):
    """The canonical JSON text the shared format promises for a target."""
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def leaves(value, field="text"):
    """(field name, string) for every string inside a target."""
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v, field)
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, k)


def same_word(a, b):
    """Equal up to a plural ending."""
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def loose_phrase(tokens, phrase):
    """True when `phrase` (a word list) stands in `tokens`, plural endings ignored."""
    n = len(phrase)
    return bool(n) and any(
        all(same_word(tokens[i + k], phrase[k]) for k in range(n)) for i in range(len(tokens) - n + 1))


# ----------------------------------------------------------------- ESCO tables


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def concepts(kind, lang):
    """conceptUri -> CSV row; the first of duplicated rows wins."""
    out = {}
    for row in read_csv(esco_csv(kind, lang)):
        out.setdefault(row["conceptUri"], row)
    return out


def cell(text):
    return [norm(x) for x in (text or "").split("\n") if norm(x)]


def sides(label):
    """The two forms of a 'masculine/feminine' label, when each stands alone (same number of words)."""
    parts = [norm(p) for p in label.split("/")]
    paired = len(parts) == 2 and all(parts) and len(parts[0].split()) == len(parts[1].split())
    return parts if paired else []


@lru_cache(maxsize=None)
def names(kind, lang):
    """uri -> every string that names the concept: the preferred label first,
    the two sides of a 'masculine/feminine' occupation label, the alternative and hidden labels."""
    out = {}
    for uri, row in concepts(kind, lang).items():
        label = norm(row["preferredLabel"])
        found = [label] + (sides(label) if kind == OCC else []) + cell(row["altLabels"]) + cell(row["hiddenLabels"])
        out[uri] = unique(x for x in found if x)
    return out


@lru_cache(maxsize=None)
def owners(kind, lang):
    """casefolded naming string -> the concepts it names in `lang`."""
    out = defaultdict(set)
    for uri, labels in names(kind, lang).items():
        for label in labels:
            out[label.casefold()].add(uri)
    return dict(out)


def pref(kind, lang, uri):
    return names(kind, lang)[uri][0]


def description(kind, lang, uri):
    return norm(concepts(kind, lang)[uri]["description"]).rstrip("\\ ")


def isco(uri):
    return concepts(OCC, "en")[uri]["iscoGroup"]


@lru_cache(maxsize=None)
def groups(lang):
    return {r["code"]: norm(r["preferredLabel"]) for r in read_csv(esco_csv("ISCOGroups", lang))}


@lru_cache(maxsize=None)
def parents():
    rows = read_csv(esco_csv("broaderRelationsOccPillar", "en"))
    return {r["conceptUri"]: r["broaderUri"] for r in rows
            if r["conceptType"] == "Occupation" and r["broaderType"] == "Occupation"}


@lru_cache(maxsize=None)
def links():
    """occupation -> {skill: (relation, skill type)}, every row of the relations file."""
    out = defaultdict(dict)
    for r in read_csv(esco_csv("occupationSkillRelations", "en")):
        out[r["occupationUri"]][r["skillUri"]] = (r["relationType"], r["skillType"])
    return dict(out)


@lru_cache(maxsize=None)
def spread():
    """skill -> number of occupations ESCO links it to."""
    return Counter(s for linked in links().values() for s, (_, kind) in linked.items() if kind)


@lru_cache(maxsize=None)
def needing():
    """skill -> occupations for which it is essential."""
    out = defaultdict(list)
    for occ, linked in links().items():
        for skill, (relation, kind) in linked.items():
            if relation == "essential" and kind:
                out[skill].append(occ)
    return dict(out)


def held(kind, uri):
    if kind == OCC:
        return occupation_split()[uri] != "train"
    return skill_split()[uri] == "eval"


# ---------------------------------------------------------------- O*NET tables


@lru_cache(maxsize=None)
def onet():
    """O*NET-SOC code -> (title, description)."""
    return {r["O*NET-SOC Code"]: (r["Title"], r["Description"]) for r in read_csv(ONET_DIR / "occupation_data.csv")}


def title_forms(job, short):
    """A job_titles.csv title as written and, when it has a short title, its two halves."""
    if not short:
        return [job]
    if job.endswith(" (%s)" % short):
        return [job, job[: -len(short) - 3], short]
    return [job, job[len(short) + 2: -1], short]


@lru_cache(maxsize=None)
def us_titles():
    """casefolded title -> {'written': spellings, 'codes': codes listing it, 'reported': codes it was reported under}."""
    reported = {(r["O*NET-SOC Code"], fold(r["Reported Job Title"]))
                for r in read_csv(ONET_DIR / "sample_of_reported_titles.csv")}
    out = {}
    for r in read_csv(ONET_DIR / "job_titles.csv"):
        code = r["O*NET-SOC Code"]
        for form in title_forms(r["Job Title"], r["Short Title"]):
            entry = out.setdefault(fold(form), {"written": set(), "codes": set(), "reported": set()})
            entry["written"].add(form)
            entry["codes"].add(code)
            if (code, fold(r["Job Title"])) in reported:
                entry["reported"].add(code)
    return out


@lru_cache(maxsize=None)
def codes_with_reported():
    return frozenset(c for e in us_titles().values() for c in e["reported"])


@lru_cache(maxsize=None)
def forms_by_first_word(code):
    """first word -> [(offset of that word, spelling)] for every title listed under a code."""
    out = defaultdict(list)
    for entry in us_titles().values():
        if code in entry["codes"]:
            for form in entry["written"]:
                first = WORD.search(form)
                if first:
                    out[first.group().casefold()].append((first.start(), form))
    return dict(out)


@lru_cache(maxsize=None)
def crosswalk():
    """O*NET-SOC code -> [(ESCO or ISCO URI, type of match)]."""
    with open(CROSSWALK_CSV, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    start = next(i for i, r in enumerate(rows) if r and r[0] == "O*NET Id")
    out = defaultdict(list)
    for r in rows[start + 1:]:
        d = dict(zip(rows[start], r))
        if d["O*NET Id"]:
            out[d["O*NET Id"]].append((d["ESCO or ISCO URI"], d["Type of Match"]))
    return dict(out)


def mapped(code):
    """[(ESCO occupation, type of match)] of a code, for occupations that exist in v1.2.1."""
    return [(u, m) for u, m in crosswalk().get(code, ()) if m != "exactISCO" and u in concepts(OCC, "en")]


def code_uris(code):
    """Every ESCO occupation that decides the split of a code (an ISCO row counts as its whole group)."""
    out = [u for u, _ in mapped(code)]
    for uri, match in crosswalk().get(code, ()):
        if match == "exactISCO":
            group = uri.rsplit("/C", 1)[1]
            out += [u for u, r in concepts(OCC, "en").items() if r["iscoGroup"].startswith(group)]
    return out


@lru_cache(maxsize=None)
def code_class(code):
    parts = {occupation_split()[u] for u in code_uris(code)}
    if not parts:
        return "unmapped"
    if "train" in parts:
        return "train" if len(parts) == 1 else "mixed"
    return "eval_a" if "eval_a" in parts else "eval_b"


@lru_cache(maxsize=None)
def heldout_english_labels():
    return frozenset(k for k, uris in owners(OCC, "en").items() if any(held(OCC, u) for u in uris))


@lru_cache(maxsize=None)
def twin_codes():
    """Codes outside the held-out classes that name a held-out ESCO occupation:
    its exactMatch, or an O*NET-SOC title that is one of its English labels."""
    return frozenset(
        code for code, (title, _) in onet().items() if code_class(code) not in HELD_OUT and (
            fold(title) in heldout_english_labels()
            or any(m == "exactMatch" and held(OCC, u) for u, m in mapped(code))))


@lru_cache(maxsize=None)
def heldout_us_strings():
    """Every string the stated rule keeps out of train inputs."""
    blocked = {c for c in onet() if code_class(c) in HELD_OUT} | twin_codes()
    out = {k for k, e in us_titles().items() if blocked & e["codes"]}
    return frozenset(out | {fold(onet()[c][0]) for c in blocked} | heldout_english_labels())


@lru_cache(maxsize=None)
def close_twins():
    """Held-out ESCO occupations that are the closeMatch of a code train rows may use (mixed, not left out)."""
    usable = [c for c in onet() if code_class(c) == "mixed" and c not in twin_codes()]
    return frozenset(u for c in usable for u, m in mapped(c) if m == "closeMatch" and held(OCC, u))


def unpunctuated(text):
    """fold(), with every punctuation mark read as a space ('#', '&', '%', '@' and '*' stay)."""
    marks = "".join(" " if unicodedata.category(c).startswith("P") and c not in "#&%@*" else c for c in fold(text))
    return " ".join(marks.split())


@lru_cache(maxsize=None)
def heldout_labels_unpunctuated():
    """Every label (en, es, pt) of a held-out ESCO occupation, punctuation read as a space."""
    return frozenset(unpunctuated(label) for lang in LANGS for label, uris in owners(OCC, lang).items()
                     if any(held(OCC, u) for u in uris))


def near_heldout(code, matches):
    """True when the crosswalk ties the code to a held-out ESCO occupation by one of `matches`."""
    return any(m in matches and held(OCC, u) for u, m in mapped(code))


# ------------------------------------------------- O*NET requirement tables
#
# The class of a code in the six requirement tasks, and their source tables,
# worked out here from the rules their builder states. Nothing of the builder
# is imported.


@lru_cache(maxsize=None)
def left_out_codes():
    """Codes the stated rule leaves out of every row as the US name of a held-out ESCO occupation:
    twin_codes(), and the codes outside the held-out classes that are the closeMatch of one."""
    close = (c for c in onet() if code_class(c) not in HELD_OUT and near_heldout(c, ("closeMatch",)))
    return twin_codes() | frozenset(close)


@lru_cache(maxsize=None)
def req_class(code):
    """'twin' | 'eval_a' | 'eval_b' | 'seen' | 'train': the class of a code in the six requirement tasks.

    A held-out code keeps its class. Of the others, those whose six-digit SOC
    code falls in a hashed share have their requirements held out although
    the title tasks train on their titles and descriptions: 'seen'.
    """
    if code in left_out_codes():
        return TWIN
    if code_class(code) in HELD_OUT:
        return code_class(code)
    return SEEN if pick(REQ_HELD_KEY + code[:7], 100) < REQ_SHARE else "train"


def req_rule_split(codes):
    """The split the stated rule gives a row of the six tasks that names these codes, or None when it may not exist."""
    classes = {req_class(c) for c in codes}
    if not classes or TWIN in classes:
        return None
    if "train" in classes:
        return "train" if len(classes) == 1 else None
    return "eval_a" if "eval_a" in classes else "eval_b"


@lru_cache(maxsize=None)
def reported_req_classes():
    """code -> the class out/reports/gold-us-requirements.json lists it under; None when the report is not there."""
    if not REQ_REPORT.is_file():
        return None
    listed = json.loads(REQ_REPORT.read_text(encoding="utf-8"))["codes by requirement class"]
    return {code: name for name, codes in listed.items() for code in codes}


@lru_cache(maxsize=None)
def job_zones():
    return {r["O*NET-SOC Code"]: int(r["Job Zone"]) for r in read_csv(ONET_DIR / "job_zones.csv")}


@lru_cache(maxsize=None)
def zone_lines():
    """'<zone> = <name>' for every Job Zone of the reference file, ascending."""
    rows = sorted(read_csv(ONET_DIR / "job_zone_reference.csv"), key=lambda r: int(r["Job Zone"]))
    return ["%d = %s" % (int(r["Job Zone"]), r["Name"]) for r in rows]


@lru_cache(maxsize=None)
def education_levels():
    """scale -> {category number: description}; one category is cut before ' - ' (CUT)."""
    out = defaultdict(dict)
    for r in read_csv(ONET_DIR / "education_categories.csv"):
        text = r["Category Description"]
        if (r["Scale ID"], int(r["Category"])) == CUT[:2]:
            text = text.split(CUT[2])[0]
        out[r["Scale ID"]][int(r["Category"])] = text
    return dict(out)


@lru_cache(maxsize=None)
def education_survey():
    """code -> {scale: [(category, share of respondents in hundredths of a percent, suppressed, respondents)]}."""
    out = defaultdict(lambda: defaultdict(list))
    for r in read_csv(ONET_DIR / "education.csv"):
        if r["Element ID"] == EDUCATION:
            out[r["O*NET-SOC Code"]][r["Scale ID"]].append(
                (int(r["Category"]), round(float(r["Data Value"]) * 100), r["Recommend Suppress"] == "Y", int(r["N"])))
    return {code: dict(found) for code, found in out.items()}


def modal_education(code):
    """(scale, category with the largest share of respondents), or (None, why the stated rule gives the code no row):
    no rows, rows on two scales, a suppressed row, or two largest shares less than one respondent apart."""
    by_scale = education_survey().get(code, {})
    if len(by_scale) != 1:
        return None, "no survey rows, or rows on two scales"
    (scale, rows), = by_scale.items()
    if any(suppressed for _, _, suppressed, _ in rows):
        return None, "a survey row is marked Recommend Suppress"
    ranked = sorted(rows, key=lambda r: (-r[1], r[0]))
    if len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) * min(n for _, _, _, n in rows) < 100 * 100:
        return None, "the two largest shares are less than one respondent apart"
    return scale, ranked[0][0]


@lru_cache(maxsize=None)
def software_rows():
    """code -> [(name, category, hot technology, in demand)], in file order."""
    out = defaultdict(list)
    for r in read_csv(ONET_DIR / "software_skills.csv"):
        out[r["O*NET-SOC Code"]].append(
            (r["Workplace Example"], r["Element Name"], r["Hot Technology"] == "Y", r["In Demand"] == "Y"))
    return dict(out)


@lru_cache(maxsize=None)
def product(name):
    """What two spellings of one software product share: HTML entities read, case and punctuation set
    aside ('+' and '#' kept), the words of GENERIC_WORDS left out."""
    kept = [w for w in PRODUCT_WORD.findall(html.unescape(name).casefold()) if w not in GENERIC_WORDS]
    return " ".join(kept) or fold(name)


@lru_cache(maxsize=None)
def software_facts():
    """(name -> occupations that list it, product -> occupations that list a spelling of it,
    product -> the categories its spellings are filed under)."""
    names, codes, filed = defaultdict(set), defaultdict(set), defaultdict(set)
    for code, rows in software_rows().items():
        for name, category, _, _ in rows:
            names[name].add(code)
            codes[product(name)].add(code)
            filed[product(name)].add(category)
    return {name: len(found) for name, found in names.items()}, dict(codes), dict(filed)


@lru_cache(maxsize=None)
def general_names():
    """The names listed for more than OVER_LISTED occupations, most listed first."""
    count = software_facts()[0]
    return tuple(sorted((n for n, k in count.items() if k > OVER_LISTED), key=lambda n: (-count[n], fold(n))))


def software_order(code):
    """The names of a code in the order the task states, general-purpose products left out in any spelling:
    in demand, hot technology, listed for two occupations or more, listed for this one alone; inside a
    step the fewest occupations first, then by name; a product once."""
    count = software_facts()[0]
    general = {product(name) for name in general_names()}
    ranked = sorted((0 if demand else 1 if hot else 2 if count[name] > 1 else 3, count[name], fold(name), name)
                    for name, _, hot, demand in software_rows().get(code, ()) if product(name) not in general)
    out, taken = [], set()
    for _, _, _, name in ranked:
        if product(name) not in taken:
            taken.add(product(name))
            out.append(name)
    return out


@lru_cache(maxsize=None)
def task_rows():
    """code -> [(statement, task type)], in file order."""
    out = defaultdict(list)
    for r in read_csv(ONET_DIR / "task_statements.csv"):
        out[r["O*NET-SOC Code"]].append((r["Task"], r["Task Type"]))
    return dict(out)


@lru_cache(maxsize=None)
def statement_owners():
    """folded statement -> the codes that list it."""
    out = defaultdict(set)
    for code, found in task_rows().items():
        for text, _ in found:
            out[fold(text)].add(code)
    return dict(out)


@lru_cache(maxsize=None)
def letter_words(text):
    return frozenset(w.casefold() for w in LETTER_WORD.findall(text))


@lru_cache(maxsize=None)
def statement_words():
    """([(code, letter words of one statement)], word -> the places of the statements that hold it)."""
    rows = [(code, letter_words(text)) for code, found in task_rows().items() for text, _ in found]
    holders = defaultdict(list)
    for at, (_, found) in enumerate(rows):
        for word in found:
            holders[word].append(at)
    return rows, dict(holders)


@lru_cache(maxsize=None)
def near_twin(code, text):
    """True when another code lists a statement whose words have a Jaccard index of NEAR_PERCENT in a
    hundred or more with this one's.

    Such a statement lacks at most a tenth of this one's words, so it holds at
    least one of any `spare` of them: only the holders of the rarest are compared.
    """
    rows, holders = statement_words()
    mine = letter_words(text)
    spare = len(mine) * (100 - NEAR_PERCENT) // 100 + 1
    rarest = sorted(mine, key=lambda w: (len(holders.get(w, ())), w))[:spare]
    for at in {at for word in rarest for at in holders.get(word, ())}:
        other, theirs = rows[at]
        if other != code and 100 * len(mine & theirs) >= NEAR_PERCENT * len(mine | theirs):
            return True
    return False


@lru_cache(maxsize=None)
def descriptions_folded():
    return "\n".join(fold(description) for _, description in onet().values())


@lru_cache(maxsize=None)
def statement_flaws(code, text):
    """The rules a statement of a code breaks: 'S1' another code lists its text or nearly its text,
    'S2' its text, a final '.' removed, stands in an O*NET description, 'S3' its code's title stands in it."""
    key, out = fold(text), []
    if len(statement_owners().get(key, ())) > 1 or near_twin(code, text):
        out.append("S1")
    if (key[:-1] if key.endswith(".") else key) in descriptions_folded():
        out.append("S2")
    if fold(onet()[code][0]) in key:
        out.append("S3")
    return tuple(out)


def titled_code(row, title):
    """The code among a row's concepts that O*NET titles `title` (the first concept when none is)."""
    named = [c for c in codes_of(row) if onet()[c][0] == title]
    return named[0] if named else codes_of(row)[0]


# ------------------------------------------------------------------------ rows


def task_names():
    return sorted(p.name for p in GOLD.iterdir() if p.is_dir())


def load(task):
    """[(split of the file, row)] of one task, in file order."""
    out = []
    for split in SPLITS:
        with open(GOLD / task / (split + ".jsonl"), encoding="utf-8") as f:
            out += [(split, json.loads(line)) for line in f]
    return out


def occs_of(row):
    return [c for c in row["concepts"] if "/esco/occupation/" in c]


def skills_of(row):
    return [c for c in row["concepts"] if "/esco/skill/" in c]


def codes_of(row):
    return [c for c in row["concepts"] if SOC.fullmatch(c)]


def user(row):
    return row["messages"][0]["content"]


def question(row):
    """The user text; for the tasks with lettered options without their option lines."""
    lines = OPTION_LINES.get(row["task"])
    return lines.sub("", user(row)) if lines else user(row)


class Tally:
    """Counts per section and name, with up to two row ids as evidence."""

    def __init__(self):
        self.counts = defaultdict(Counter)
        self.ids = defaultdict(list)

    def add(self, section, name, row=None, n=1):
        self.counts[section][name] += n
        if row is not None and len(self.ids[(section, name)]) < 2:
            self.ids[(section, name)].append(row["id"])

    def total(self, section):
        return sum(self.counts[section].values())

    def report(self):
        return {section: {name: {"n": n, "ids": self.ids[(section, name)]} if self.ids.get((section, name)) else n
                          for name, n in sorted(found.items(), key=lambda kv: str(kv[0]))}
                for section, found in sorted(self.counts.items())}


# ---------------------------------------------------------------------- format


def message_problems(row):
    messages = row.get("messages")
    shaped = (isinstance(messages, list) and len(messages) == 2
              and all(isinstance(m, dict) and set(m) == {"role", "content"} for m in messages))
    if not shaped or [m["role"] for m in messages] != ["user", "assistant"]:
        return ["messages are not one user turn then one assistant turn"]
    texts = [m["content"] for m in messages]
    if not all(isinstance(t, str) and t and t == t.strip() for t in texts):
        return ["a message is empty or has outer white space"]
    return []


def answer_kind(row):
    """'json', 'prose' (answer is the text), 'prose in a dict', or None when they disagree."""
    text, answer = row["messages"][1]["content"], row["answer"]
    if isinstance(answer, str):
        return "prose" if text == answer else None
    if text == dump(answer):
        return "json" if json.loads(text) == answer else None
    if isinstance(answer, dict) and list(answer.values()) == [text]:
        return "prose in a dict"
    return None


def format_problems(task, file_split, row):
    if tuple(row) != FIELDS:
        return ["fields differ from the shared format"]
    out = message_problems(row)
    if out:
        return out
    key = "%s|%s|%s" % (row["task"], row["lang"], user(row))
    if row["id"] != hashlib.sha1(key.encode()).hexdigest()[:16]:
        out.append("id is not sha1(task|lang|user text)")
    if row["task"] != task or row["split"] != file_split or row["lang"] not in LANGS:
        out.append("task, split or lang does not match the file")
    if not row["concepts"] or row["concepts"] != sorted(set(row["concepts"])):
        out.append("concepts empty, unsorted or repeated")
    if answer_kind(row) is None:
        out.append("assistant text is not the canonical form of answer")
    return out


def unclean(row):
    """Names of the cleaning problems in the user text and the target strings."""
    texts = [user(row)] + [value for _, value in leaves(row["answer"])]
    found = [name for name, pattern in UNCLEAN if any(pattern.search(t) for t in texts)]
    if any(v != " ".join(v.split()) for _, v in leaves(row["answer"])):
        found.append("target string with a tab, line break or double space")
    return found


# ----------------------------------------------------------------------- split


def code_rule_split(codes):
    """The split the stated O*NET rule gives a row with these codes, or None when they straddle."""
    classes = {code_class(c) for c in codes}
    if classes <= set(HELD_OUT):
        return "eval_a" if "eval_a" in classes else "eval_b"
    return None if classes & set(HELD_OUT) else "train"


def split_problems(row):
    occupations, skill_uris, codes = occs_of(row), skills_of(row), codes_of(row)
    if len(occupations) + len(skill_uris) + len(codes) != len(row["concepts"]):
        return ["a concept is neither an ESCO URI nor an O*NET-SOC code"]
    known = (all(u in occupation_split() for u in occupations) and all(u in skill_split() for u in skill_uris)
             and all(c in onet() for c in codes))
    if not known:
        return ["a concept is not in ESCO v1.2.1 or O*NET 31.0"]
    out = []
    if (occupations or skill_uris) and item_split(occupations, skill_uris) != row["split"]:
        out.append("split differs from item_split of its ESCO concepts")
    rule = req_rule_split if row["task"] in REQ_TASKS else code_rule_split
    if codes and rule(codes) != row["split"]:
        out.append("split differs from the class of its O*NET codes")
    return out


# ---------------------------------------------------------------------- inputs


def found(strings, text):
    return sorted({s for s in strings if s and s in text})


def title_pieces(row, text):
    return [(t,) for t in found((n for u in occs_of(row) for n in names(OCC, row["lang"])[u]), text)]


def skill_pieces(row, text):
    return [(t,) for t in found((n for u in skills_of(row) for n in names(SKILL, row["lang"])[u]), text)]


def pair_pieces(row, text):
    return [t + s for t in title_pieces(row, text) for s in skill_pieces(row, text)]


def us_title_pieces(row, text):
    out = set()
    for m in WORD.finditer(text):
        for code in codes_of(row):
            for offset, form in forms_by_first_word(code).get(m.group().casefold(), ()):
                if m.start() >= offset and text.startswith(form, m.start() - offset):
                    out.add((form,))
    return sorted(out)


def us_code_pieces(row, text):
    return [(t,) for t in found((onet()[c][0] for c in codes_of(row)), text)]


def us_software_pieces(row, text):
    """(O*NET-SOC title, software name) pairs: a title of the row's codes and a name O*NET lists for one of them."""
    titles = found((onet()[c][0] for c in codes_of(row)), text)
    listed = found((name for c in codes_of(row) for name, _, _, _ in software_rows().get(c, ())), text)
    return [(title, name) for title in titles for name in listed]


def us_bundle_pieces(row, text):
    """The '- ' lines of the prompt, when each is a task statement O*NET lists for the row's code."""
    own = {statement for statement, _ in task_rows().get(codes_of(row)[0], ())}
    lines = [line[2:] for line in text.split("\n") if line.startswith("- ")]
    if not lines or any(line not in own for line in lines):
        return []
    return [("\n".join("- " + line for line in lines),)]


def masked(text, label, mask):
    return re.sub(r"(?<!\w)" + re.escape(label) + r"(?!\w)", mask, text, flags=re.IGNORECASE)


def skill_description_pieces(row, text):
    uri = skills_of(row)[0]
    plain = description(SKILL, row["lang"], uri)
    return [(t,) for t in found([masked(plain, pref(SKILL, row["lang"], uri), "____"), plain], text)]


def us_description_pieces(row, text):
    title, plain = onet()[codes_of(row)[0]]
    return [(t,) for t in found([re.sub(re.escape(title), "[occupation]", plain, flags=re.IGNORECASE), plain], text)]


def occupation_description_pieces(row, text):
    """The stretch of the prompt that follows the ESCO description of the row's occupation."""
    theirs, ours = words(description(OCC, row["lang"], occs_of(row)[0])), list(WORD.finditer(text))
    matcher = SequenceMatcher(None, theirs, [m.group().casefold() for m in ours], autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size >= 3]
    if not blocks:
        return []
    return [(text[ours[blocks[0].b].start(): ours[blocks[-1].b + blocks[-1].size - 1].end()],)]


def residual(text, pieces):
    for piece in sorted(pieces, key=len, reverse=True):
        text = text.replace(piece, "\x00")
    return text


def choose_inputs(rows, pieces_of):
    """For each row the input strings found in its prompt, or None.

    Several strings of a row's concepts can occur in a prompt; the input is
    the one whose removal leaves the wording most rows of the task share.
    """
    options = []
    for _, row in rows:
        text = question(row).translate(INVISIBLE)
        options.append([(residual(text, p), p) for p in pieces_of(row, text)])
    votes = Counter(r for cands in options for r in {r for r, _ in cands})
    best = [max(c, key=lambda rp: (votes[rp[0]], sum(map(len, rp[1])), rp[1])) if c else None for c in options]
    wordings = Counter((row["lang"], b[0]) for (_, row), b in zip(rows, best) if b)
    return [b[1] if b else None for b in best], wordings


# ------------------------------------------------- answers, recomputed (sample)


def differs(row, expected):
    return [] if canon(row["answer"]) == canon(expected) else ["answer differs from the source data"]


def named(kind, row, text, out):
    """The row's concept that `text` names; notes when the string names several concepts."""
    own = owners(kind, row["lang"]).get(fold(text), set())
    if len(own) != 1:
        out.append("input names %d %s in its language" % (len(own), kind))
    mine = sorted(own & set(row["concepts"]))
    if not mine:
        out.append("input is not a label of the row's concepts")
    return mine[0] if mine else None


def entry(lang, uri):
    return {"occupation": pref(OCC, lang, uri), "english": pref(OCC, "en", uri), "isco": isco(uri)}


def check_title_normalise(row, pieces):
    out, lang = [], row["lang"]
    uri = named(OCC, row, pieces[0], out)
    if uri:
        out += differs(row, dict(entry(lang, uri), isco_title=groups(lang)[isco(uri)]))
    return out


def check_title_candidates(row, pieces):
    own = owners(OCC, row["lang"]).get(fold(pieces[0]), set())
    out = [] if own == set(row["concepts"]) else ["concepts are not the occupations the title names"]
    entries = sorted((entry(row["lang"], u) for u in own), key=lambda e: (e["english"].casefold(), e["english"]))
    return out + differs(row, {"occupations": entries})


def check_title_pivot(row, pieces):
    out = []
    uri = named(OCC, row, pieces[0], out)
    if not uri:
        return out
    if row["lang"] == "en":
        return out + differs(row, {"es": pref(OCC, "es", uri), "pt": pref(OCC, "pt", uri)})
    return out + differs(row, {"english": pref(OCC, "en", uri)})


def check_title_from_description(row, pieces):
    uri = occs_of(row)[0]
    return differs(row, {"occupation": pref(OCC, row["lang"], uri), "isco": isco(uri)})


def check_describe_occupation(row, pieces):
    out = []
    uri = named(OCC, row, pieces[0], out)
    if not uri:
        return out
    if fold(pieces[0]) != fold(pref(OCC, row["lang"], uri)):
        out.append("input is not the preferred label")
    return out + differs(row, description(OCC, row["lang"], uri))


def isco_path(lang, uri):
    code = isco(uri)
    return [{"code": code[:n], "title": groups(lang)[code[:n]]} for n in (1, 2, 3, 4)]


def check_occupation_hierarchy(row, pieces):
    out, lang = [], row["lang"]
    uri = named(OCC, row, pieces[0], out)
    if not uri:
        return out
    broader = parents().get(uri)
    if set(row["concepts"]) != {uri} | ({broader} if broader else set()):
        out.append("concepts are not the occupation and its broader occupation")
    expected = {"broader": pref(OCC, lang, broader) if broader else None, "isco_path": isco_path(lang, uri)}
    return out + differs(row, expected)


def check_title_siblings(row, pieces):
    out, lang = [], row["lang"]
    own = owners(OCC, lang).get(fold(pieces[0]), set())
    options = dict(OPTION.findall(user(row)))
    listed = {pref(OCC, lang, u): u for u in occs_of(row)}
    right = [letter for letter, label in options.items() if listed.get(label) in own]
    if len(own) != 1 or len(right) > 1 or not 4 <= len(options) <= 5 or len(set(options.values())) != len(options):
        out.append("title or options ambiguous, or the options are not 4 or 5 distinct labels")
    family = {isco(u)[:3] for u in own}
    if any(not {isco(u)[:3] for u in owners(OCC, lang).get(fold(label), ())} & family for label in options.values()):
        out.append("an option is outside the title's ISCO minor group")
    return out + differs(row, {"choice": right[0] if len(right) == 1 else "none"})


@lru_cache(maxsize=None)
def requirement_lists(occ):
    """bucket -> the occupation's skills, the ones linked to fewest occupations first."""
    out = defaultdict(list)
    for skill, (relation, kind) in links()[occ].items():
        if kind:
            out[relation + "_" + BUCKET[kind]].append(skill)
    order = lambda s: (spread()[s], pref(SKILL, "en", s).casefold(), s)
    return {key: sorted(skills, key=order) for key, skills in out.items()}


def kept_share(true, keep):
    return sum(1 for x in true if keep(x)) / len(true) if true else 1.0


def check_requirements(row, pieces):
    out, lang = [], row["lang"]
    occ = named(OCC, row, pieces[0], out)
    if not occ:
        return out
    full = {key: requirement_lists(occ).get(key, []) for key in row["answer"]}
    seen = lambda s: not held(SKILL, s)
    keeps = all(kept_share(full[key][:CAPS[key]], seen) >= MIN_KEPT for key in full)
    if (row["split"] == "train") != (keeps and not held(OCC, occ)):
        out.append("train or eval against the rule that a train answer keeps half of every true list")
    shown = {key: ([s for s in found if seen(s)] if row["split"] == "train" else found)[:CAPS[key]]
             for key, found in full.items()}
    if set(row["concepts"]) != {occ} | {s for found in shown.values() for s in found}:
        out.append("concepts are not the occupation and the listed skills")
    return out + differs(row, {key: unique(pref(SKILL, lang, s) for s in found) for key, found in shown.items()})


def check_skill_relevance(row, pieces):
    out = []
    occ, skill = named(OCC, row, pieces[0], out), named(SKILL, row, pieces[1], out)
    if not occ or not skill:
        return out
    relation = links().get(occ, {}).get(skill, ("unrelated", ""))[0]
    return out + differs(row, {"relation": relation})


def check_skill_normalise(row, pieces):
    out, lang = [], row["lang"]
    uri = named(SKILL, row, pieces[0], out)
    if not uri:
        return out
    source = concepts(SKILL, "en")[uri]
    if fold(pieces[0]) == fold(pref(SKILL, lang, uri)):
        out.append("input is the preferred label itself")
    expected = {"skill": pref(SKILL, lang, uri), "english": pref(SKILL, "en", uri),
                "type": KIND.get(source["skillType"]), "reuse": source["reuseLevel"]}
    return out + differs(row, expected)


def occupation_order(occ):
    """Most specific first: deepest ESCO code, then fewest essential links."""
    essential = sum(1 for relation, kind in links()[occ].values() if relation == "essential" and kind)
    return (-concepts(OCC, "en")[occ]["code"].count("."), essential, pref(OCC, "en", occ).casefold(), occ)


def check_skill_occupations(row, pieces):
    out, lang = [], row["lang"]
    skill = named(SKILL, row, pieces[0], out)
    if not skill:
        return out
    ranked = sorted(needing().get(skill, ()), key=occupation_order)
    true = ranked[:OCCUPATION_CAP]
    keeps = kept_share(true, lambda o: not held(OCC, o)) >= MIN_KEPT
    if (row["split"] == "train") != (keeps and not held(SKILL, skill)):
        out.append("train or eval against the rule that a train answer keeps half of the true list")
    shown = [o for o in ranked if not held(OCC, o)][:OCCUPATION_CAP] if row["split"] == "train" else true
    if set(row["concepts"]) != {skill} | set(shown):
        out.append("concepts are not the skill and the listed occupations")
    return out + differs(row, {"occupations": unique(pref(OCC, lang, o) for o in shown)})


def check_skill_describe(row, pieces):
    out = []
    uri = named(SKILL, row, pieces[0], out)
    if not uri:
        return out
    return out + differs(row, description(SKILL, row["lang"], uri))


def check_skill_from_description(row, pieces):
    uri = skills_of(row)[0]
    kind = KIND.get(concepts(SKILL, "en")[uri]["skillType"])
    return differs(row, {"skill": pref(SKILL, row["lang"], uri), "type": kind})


def soc_entry(code):
    return {"occupation": onet()[code][0], "soc": code}


def check_us_title(row, pieces):
    codes = sorted(us_titles()[fold(pieces[0])]["codes"])
    out = [] if codes == sorted(row["concepts"]) else ["concepts are not the codes that list the title"]
    if row["task"] == "us-title-normalise":
        return out + differs(row, soc_entry(codes[0]))
    return out + differs(row, {"occupations": [soc_entry(c) for c in codes]})


def check_us_title_to_esco(row, pieces):
    code, uri = codes_of(row)[0], occs_of(row)[0]
    exact = [u for u, m in mapped(code) if m == "exactMatch"]
    out = [] if exact == [uri] else ["the ESCO occupation is not the code's only exactMatch"]
    if us_titles()[fold(pieces[0])]["codes"] != {code}:
        out.append("title is listed under other codes too")
    if owners(OCC, "en").get(fold(pieces[0]), set()) - {uri}:
        out.append("title is an English label of another ESCO occupation")
    return out + differs(row, {"occupation": pref(OCC, "en", uri), "isco": isco(uri)})


def check_us_describe(row, pieces):
    return differs(row, onet()[codes_of(row)[0]][1])


def check_us_from_description(row, pieces):
    return differs(row, soc_entry(codes_of(row)[0]))


def check_us_crosswalk(row, pieces):
    code = codes_of(row)[0]
    out = [] if set(occs_of(row)) == {u for u, _ in mapped(code)} else ["concepts are not the code's ESCO occupations"]
    items = sorted((pref(OCC, "en", u).casefold(), pref(OCC, "en", u), m) for u, m in mapped(code))
    return out + differs(row, {"esco": [{"occupation": label, "match": match} for _, label, match in items]})


# The six requirement tasks. `pieces` is the O*NET-SOC title found in the prompt (us-software-category:
# the title and the software name; us-occupation-from-tasks: the three '- ' lines).


def asked_number(row, title):
    """The one number a list prompt asks for (None when it has none or several): its digits outside the
    title, the names of the sources, the list of general-purpose software and the marks '(1)' to '(4)'
    one wording numbers its four groups with."""
    text = user(row).replace(title, "").replace("; ".join(general_names()), "")
    for name in SOURCE_NAMES:
        text = text.replace(name, "")
    numbers = set(re.findall(r"\d+", re.sub(r"\(\d\)", "", text)))
    return int(numbers.pop()) if len(numbers) == 1 else None


def six_options(row, out):
    """[(letter, text)] of a six-option prompt; notes when they are not six distinct lines lettered a to f."""
    options = OPTION6.findall(user(row))
    if [letter for letter, _ in options] != SIX_LETTERS or len({text for _, text in options}) != len(SIX_LETTERS):
        out.append("the options are not six distinct lines lettered a to f")
    return options


def check_us_preparation(row, pieces):
    out, code = [], titled_code(row, pieces[0])
    field = list(row["answer"])[0] if len(row["answer"]) == 1 else None
    if field == "job_zone":
        if any(line not in user(row) for line in zone_lines()):
            out.append("the prompt does not list every Job Zone")
        return out + differs(row, {"job_zone": job_zones().get(code)})
    if field != "education":
        return ["the answer is not one of the two fields"]
    scale, level = modal_education(code)
    if scale is None:
        return ["education row for a code the rule gives none: " + level]
    if any("- " + text not in user(row) for text in education_levels()[scale].values()):
        out.append("the prompt does not list every level of the code's scale")
    return out + differs(row, {"education": education_levels()[scale][level]})


def check_us_role_software(row, pieces):
    out, code = [], titled_code(row, pieces[0])
    ordered = software_order(code)
    if len(ordered) < MIN_LISTED:
        out.append("fewer names under the cut than a row needs")
    if "; ".join(general_names()) not in user(row):
        out.append("the prompt does not name the general-purpose software it leaves out")
    if asked_number(row, pieces[0]) != len(ordered[:MAX_LISTED]):
        out.append("the number asked is not the number of names in the list")
    return out + differs(row, {"software": ordered[:MAX_LISTED]})


def check_us_software_category(row, pieces):
    out, (title, name) = [], pieces
    code = titled_code(row, title)
    count, codes, filed = software_facts()
    categories = {category for found in filed.values() for category in found}
    own = {category for listed, category, _, _ in software_rows().get(code, ()) if listed == name}
    if not own:
        out.append("the software is not listed for the occupation")
    if len(filed.get(product(name), ())) != 1:
        out.append("the product's spellings are filed under several categories")
    if len(codes.get(product(name), ())) < 2:
        out.append("the product is listed for one occupation only")
    options = six_options(row, out)
    if any(text not in categories for _, text in options):
        out.append("an option is no software category of O*NET")
    right = [letter for letter, text in options if {text} == own]
    return out + differs(row, {"choice": right[0] if len(right) == 1 else None})


def check_us_task_choice(row, pieces):
    out, code = [], titled_code(row, pieces[0])
    options = six_options(row, out)
    own = {fold(statement) for statement, _ in task_rows().get(code, ())}
    right = [letter for letter, text in options if fold(text) in own]
    named = set()
    for _, text in options:
        owners_ = statement_owners().get(fold(text), set())
        if len(owners_) != 1:
            out.append("an option is the statement of several occupations, or of none")
        elif statement_flaws(next(iter(owners_)), text):
            out.append("an option breaks a statement rule (S1, S2 or S3)")
        named |= owners_
    if set(codes_of(row)) != named:
        out.append("concepts are not the occupations of the six statements")
    if any(other != code and other[:4] == code[:4] for other in named):
        out.append("a wrong statement comes from the target's SOC minor group")
    theirs = [letter_words(statement) for statement, _ in task_rows().get(code, ())]
    for _, text in options:
        mine = letter_words(text)
        if fold(text) not in own and any(
                100 * len(mine & t) >= MAX_JACCARD_PERCENT * len(mine | t) for t in theirs if mine | t):
            out.append("a wrong statement is close to a statement of the target occupation")
    return out + differs(row, {"choice": right[0] if len(right) == 1 else None})


def check_us_from_tasks(row, pieces):
    out, code = [], codes_of(row)[0]
    lines = [line[2:] for line in pieces[0].split("\n")]
    if len(lines) != BUNDLE or len(set(lines)) != BUNDLE:
        out.append("the input is not three distinct statements")
    if any(statement_flaws(code, line) for line in lines):
        out.append("a statement breaks a statement rule (S1, S2 or S3)")
    return out + differs(row, soc_entry(code))


def check_us_role_tasks(row, pieces):
    out, code = [], titled_code(row, pieces[0])
    core = [statement for statement, kind in task_rows().get(code, ()) if kind == "Core"]
    listed = [statement for statement in core if "S1" not in statement_flaws(code, statement)][:MAX_LISTED]
    if len(listed) < MIN_LISTED:
        out.append("fewer core statements of its own than a row needs")
    if any("S2" in statement_flaws(code, statement) for statement in listed):
        out.append("the list holds a statement that stands in a description")
    if asked_number(row, pieces[0]) != len(listed):
        out.append("the number asked is not the number of statements in the list")
    return out + differs(row, {"tasks": listed})


# family: what the input is ('title', 'skill', 'pair' of both, 'description');
# taxonomy: whose concept the input names.
# target: the kind of concept the target strings name, when they name one.
Spec = namedtuple("Spec", "family taxonomy pieces check target")
SPECS = {
    "title-normalise": Spec("title", "esco", title_pieces, check_title_normalise, OCC),
    "title-candidates": Spec("title", "esco", title_pieces, check_title_candidates, OCC),
    "title-pivot": Spec("title", "esco", title_pieces, check_title_pivot, OCC),
    "title-from-description": Spec("description", "esco", occupation_description_pieces, check_title_from_description, OCC),
    "describe-occupation": Spec("title", "esco", title_pieces, check_describe_occupation, None),
    "occupation-hierarchy": Spec("title", "esco", title_pieces, check_occupation_hierarchy, OCC),
    "title-siblings": Spec("title", "esco", title_pieces, check_title_siblings, None),
    "role-requirements": Spec("title", "esco", title_pieces, check_requirements, SKILL),
    "role-requirements-bucket": Spec("title", "esco", title_pieces, check_requirements, SKILL),
    "skill-relevance": Spec("pair", "esco", pair_pieces, check_skill_relevance, None),
    "skill-normalise": Spec("skill", "esco", skill_pieces, check_skill_normalise, SKILL),
    "skill-occupations": Spec("skill", "esco", skill_pieces, check_skill_occupations, OCC),
    "skill-describe": Spec("skill", "esco", skill_pieces, check_skill_describe, None),
    "skill-from-description": Spec("description", "esco", skill_description_pieces, check_skill_from_description, SKILL),
    "us-title-normalise": Spec("title", "onet", us_title_pieces, check_us_title, ONET),
    "us-title-candidates": Spec("title", "onet", us_title_pieces, check_us_title, ONET),
    "us-title-to-esco": Spec("title", "onet", us_title_pieces, check_us_title_to_esco, OCC),
    "us-describe-occupation": Spec("title", "onet", us_code_pieces, check_us_describe, None),
    "us-title-from-description": Spec("description", "onet", us_description_pieces, check_us_from_description, ONET),
    "us-esco-crosswalk": Spec("title", "onet", us_code_pieces, check_us_crosswalk, OCC),
    "us-preparation": Spec("title", "onet", us_code_pieces, check_us_preparation, None),
    "us-role-software": Spec("title", "onet", us_code_pieces, check_us_role_software, None),
    "us-software-category": Spec("pair", "onet", us_software_pieces, check_us_software_category, None),
    "us-task-choice": Spec("title", "onet", us_code_pieces, check_us_task_choice, None),
    "us-occupation-from-tasks": Spec("description", "onet", us_bundle_pieces, check_us_from_tasks, ONET),
    "us-role-tasks": Spec("title", "onet", us_code_pieces, check_us_role_tasks, None),
}
LIST_TASKS = ("role-requirements", "role-requirements-bucket", "skill-occupations")
US_RAW_TITLE_TASKS = ("us-title-normalise", "us-title-candidates", "us-title-to-esco")
US_ESCO_TARGET_TASKS = ("us-title-to-esco", "us-esco-crosswalk")


def sample_ids(rows):
    ranked = sorted((pick("audit|" + row["id"], 1 << 32), row["id"]) for _, row in rows)
    return {i for _, i in (ranked[:SAMPLE] if SAMPLE else ranked)}


# ------------------------------------------------- the answer inside the prompt


def answer_fields_in_prompt(row):
    """Fields of the target whose value stands, as whole words, in the row's own prompt."""
    hay = spaced(words(user(row)))
    return sorted({field for field, value in leaves(row["answer"])
                   if field not in ENUM_FIELDS and len(value) >= 4 and has_phrase(hay, value)})


def subject_labels(row):
    """Every string that names the concept a description row asks for."""
    if codes_of(row):
        return [onet()[codes_of(row)[0]][0]]
    kind = OCC if occs_of(row) else SKILL
    return names(kind, row["lang"])[(occs_of(row) or skills_of(row))[0]]


def giveaways(row, text):
    """How the (masked) description `text` still names its concept."""
    tokens, labels = words(text), subject_labels(row)
    hay, out = spaced(tokens), []
    if any(has_phrase(hay, label) for label in labels):
        out.append("a label of the concept, verbatim")
    elif any(loose_phrase(tokens, words(label)) for label in labels):
        out.append("a label of the concept, in the plural or singular")
    content = [w for w in words(labels[0].split("/")[0]) if len(w) >= 4]
    if content and all(any(same_word(w, t) for t in tokens) for w in content):
        out.append("every long word of the preferred label")
    return out


# ------------------------------------------------ held-out labels in train text


@lru_cache(maxsize=None)
def heldout_phrases(lang):
    """words of a label of a held-out concept -> (kind, label, also a label of a train concept)."""
    out = {}
    for kind in (OCC, SKILL):
        for uri, labels in names(kind, lang).items():
            if held(kind, uri):
                for label in labels:
                    shared = any(not held(kind, u) for u in owners(kind, lang)[label.casefold()])
                    out.setdefault(tuple(words(label)), (kind, label, shared))
    if lang == "en":
        for code, (title, _) in onet().items():
            if code_class(code) in HELD_OUT:
                out.setdefault(tuple(words(title)), (ONET, title, False))
    out.pop((), None)
    return out


@lru_cache(maxsize=None)
def heldout_only_labels(kind, lang):
    """Casefolded labels that name held-out concepts of one kind and no train concept of that kind."""
    if kind == ONET:
        return frozenset(fold(title) for code, (title, _) in onet().items() if code_class(code) in HELD_OUT)
    return frozenset(label for label, uris in owners(kind, lang).items() if all(held(kind, u) for u in uris))


@lru_cache(maxsize=None)
def phrase_index(lang):
    """(phrases of `lang` and of English, first word -> the phrase lengths to try)."""
    phrases = dict(heldout_phrases("en"))
    phrases.update(heldout_phrases(lang))
    lengths = defaultdict(set)
    for phrase in phrases:
        lengths[phrase[0]].add(len(phrase))
    return phrases, {first: sorted(found) for first, found in lengths.items()}


def written_as(text, start, label):
    """True when the text spells the label where its first word starts (capitals kept for an acronym)."""
    begin = start - WORD.search(label).start()
    piece = text[max(begin, 0): begin + len(label)]
    return piece == label if label.isupper() else piece.casefold() == label.casefold()


def heldout_hits(lang, text):
    """The (kind, label, shared) of every held-out label written in `text` as whole words."""
    phrases, lengths = phrase_index(lang)
    found = list(WORD.finditer(text))
    tokens, hits = [m.group().casefold() for m in found], set()
    for i, token in enumerate(tokens):
        for n in lengths.get(token, ()):
            hit = phrases.get(tuple(tokens[i:i + n]))
            if hit and written_as(text, found[i].start(), hit[1]):
                hits.add(hit)
    return hits


def scan_train_row(row, tally, labels):
    """Count the held-out labels written in the two messages of a train row,
    and the target strings that are exactly such a label."""
    for where, message in zip(("user", "assistant"), row["messages"]):
        hits = heldout_hits(row["lang"], message["content"])
        for kind, label, shared in hits:
            labels[(kind, where, "shared with a train concept" if shared else "held-out only")][label] += 1
        for kind in {k for k, label, shared in hits if not shared and len(words(label)) > 1}:
            tally.add("train rows with a held-out label of two words or more", "%s, %s text" % (kind, where), row)
    target = SPECS[row["task"]].target
    for field, value in leaves(row["answer"]):
        lang = field if field in LANGS else "en" if field == "english" else row["lang"]
        if target and fold(value) in heldout_only_labels(target, lang):
            tally.add("train target string is a held-out label", "field %s" % field, row)


# ------------------------------------- held-out requirement facts in train text


@lru_cache(maxsize=None)
def held_statements():
    """words of a task statement -> (its code, its text), for every statement of a code of an eval row of
    the three statement tasks that the row shows or asks for."""
    out = {}
    for task in REQ_STATEMENT_TASKS:
        if not (GOLD / task).is_dir():
            continue
        for split, row in load(task):
            if split == "train":
                continue
            shown = "\n".join([user(row)] + [value for _, value in leaves(row["answer"])])
            for code in codes_of(row):
                for statement, _ in task_rows().get(code, ()):
                    if statement in shown and words(statement):
                        out.setdefault(tuple(words(statement)), (code, statement))
    return out


@lru_cache(maxsize=None)
def held_statement_lengths():
    """first word -> the lengths, in words, of the held statements that start with it."""
    lengths = defaultdict(set)
    for phrase in held_statements():
        lengths[phrase[0]].add(len(phrase))
    return {first: sorted(found) for first, found in lengths.items()}


def held_statement_hits(text):
    """The (code, statement) of every held statement whose words stand together in `text`."""
    phrases, lengths = held_statements(), held_statement_lengths()
    tokens, hits = words(text), set()
    for i, token in enumerate(tokens):
        for n in lengths.get(token, ()):
            hit = phrases.get(tuple(tokens[i:i + n]))
            if hit:
                hits.add(hit)
    return hits


def statement_units(row):
    """The folded texts a row of a statement task gives as whole statements: option lines, '- ' lines, list items."""
    lines = [text for _, text in OPTION6.findall(user(row))]
    lines += [line[2:] for line in user(row).split("\n") if line.startswith("- ")]
    return {fold(text) for text in lines + [value for _, value in leaves(row["answer"])]}


@lru_cache(maxsize=None)
def held_software():
    """code -> the software names an eval row of the two software tasks asks of it or shows for it."""
    out = defaultdict(set)
    for task in REQ_SOFTWARE_TASKS:
        if not (GOLD / task).is_dir():
            continue
        for split, row in load(task):
            if split == "train":
                continue
            if task == "us-role-software":
                out[codes_of(row)[0]].update(row["answer"]["software"])
                continue
            text = question(row)
            listed = [name for name, _, _, _ in software_rows().get(codes_of(row)[0], ()) if name in text]
            if listed:
                out[codes_of(row)[0]].add(max(listed, key=len))
    return dict(out)


def names_software(text, name):
    """True when `text` writes the software name as whole words (as written for an acronym or a short name).
    A name of one or two characters ('C', 'R') is not looked for: in a job title it is an initial."""
    if len(name) < 3:
        return False
    flags = 0 if name.isupper() or len(name) < 4 else re.IGNORECASE
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, flags) is not None


def scan_requirement_facts(row, tally):
    """Count what a train row says of a requirement an eval row asks for.

    Zero is wanted for three of them: a held statement that is a whole
    statement of a train row of a statement task; a held statement written in
    a train row about its own occupation; and a software name of a seen
    occupation's eval rows in a train row about that occupation (a job title
    such as 'SAP analyst' filed under it). A held statement whose words merely
    stand inside a longer text of another occupation is counted apart: it
    states nothing of the held-out occupation, though a long one there shows
    two occupations with nearly one task ('the words of a held statement
    stand inside ...'; read the ids).
    """
    section = "held-out requirement facts in train rows"
    if row["lang"] != "en":
        return
    texts = [m["content"] for m in row["messages"]]
    units = statement_units(row) if row["task"] in REQ_STATEMENT_TASKS else ()
    for code, statement in {hit for text in texts for hit in held_statement_hits(text)}:
        if fold(statement) in units:
            tally.add(section, "a held statement is a whole statement of a train row", row)
        elif code in row["concepts"]:
            tally.add(section, "a held statement stands in a train row about its own occupation", row)
        else:
            tally.add(section, "the words of a held statement stand inside a train row of another occupation", row)
    for code in codes_of(row):
        for name in sorted(held_software().get(code, ())):
            if any(names_software(text, name) for text in texts):
                tally.add(section, "a software name asked of a held-out occupation stands in a train row about it", row)


# ------------------------------------------------------------ caps and balance


def variant_kind(row, pieces):
    """How close a title input is to the preferred label of the occupation it names."""
    lang = row["lang"]
    own = sorted(owners(OCC, lang).get(fold(pieces[0]), set()) & set(row["concepts"]))
    if not own:
        return "not a label"
    label = pref(OCC, lang, own[0])
    if fold(pieces[0]) == label.casefold():
        return "the preferred label"
    return "one side of the preferred label" if pieces[0] in sides(label) else "another label"


def subject_of(row, pieces):
    """The concept a row is about: the one its input names (the first, for a shared title)."""
    spec = SPECS[row["task"]]
    if row["task"] in REQ_TASKS and spec.family != "description":
        return titled_code(row, pieces[0])  # us-task-choice also names the codes of its wrong statements
    if spec.taxonomy == "onet":
        return codes_of(row)[0]
    if spec.family == "description":
        return (occs_of(row) or skills_of(row))[0]
    kind = SKILL if spec.family == "skill" else OCC
    own = sorted(owners(kind, row["lang"]).get(fold(pieces[0]), set()) & set(row["concepts"]))
    return own[0] if own else row["concepts"][0]


def narrow(skill):
    """True for a skill the 'unrelated' class could draw: specific in reuse level, linked to three occupations or fewer."""
    return concepts(SKILL, "en")[skill]["reuseLevel"] in ("sector-specific", "occupation-specific") and spread()[skill] <= 3


def sibling_measures(row, title, tally):
    """title-siblings, every row: options that also name the right occupation, and two shortcuts."""
    lang, kind = row["lang"], "train" if row["split"] == "train" else "eval"
    options = dict(OPTION.findall(user(row)))
    own = owners(OCC, lang).get(fold(title), set())
    choice = row["answer"]["choice"]
    wrong = [label for letter, label in options.items() if letter != choice]
    if any(own & owners(OCC, lang).get(fold(label), set()) for label in wrong):
        answer = "the answer is none" if choice == "none" else "the answer is a letter"
        tally.add("title-siblings items", "%s rows: another option is also a label of the title's occupation, %s"
                  % (kind, answer), row)
    right = shortcut_choice(row, title) == choice
    tally.add("title-siblings items", "%s rows: word-overlap rule %s" % (kind, "right" if right else "wrong or undecided"))
    listed = [u for label in options.values() for u in owners(OCC, lang).get(fold(label), ())]
    if choice != "none" and kind == "eval":
        alone = sum(1 for u in set(listed) & set(row["concepts"]) if held(OCC, u)) == 1
        tally.add("title-siblings items", "%s: right option is %s" % (
            row["split"], "the only held-out occupation listed" if alone else "one of several held-out occupations"))


def true_lists(row, pieces):
    """list name -> ESCO's own capped list of labels for a role or skill-occupations row."""
    subject, lang = subject_of(row, pieces), row["lang"]
    if row["task"] == "skill-occupations":
        ranked = sorted(needing().get(subject, ()), key=occupation_order)[:OCCUPATION_CAP]
        return {"occupations": unique(pref(OCC, lang, o) for o in ranked)}
    return {key: unique(pref(SKILL, lang, s) for s in requirement_lists(subject).get(key, [])[:CAPS[key]])
            for key in row["answer"]}


def list_measures(row, pieces, tally):
    """How far train lists are from ESCO's own (held-out members are removed from
    them), and how much of an eval list no train target can contain."""
    if row["split"] == "train":
        wrong = sum(1 for key, labels in true_lists(row, pieces).items() if labels != row["answer"][key])
        tally.add("lists against ESCO", "train rows")
        tally.add("lists against ESCO", "train rows with a list that is not ESCO's own", n=int(wrong > 0))
        tally.add("lists against ESCO", "train lists", n=len(row["answer"]))
        tally.add("lists against ESCO", "train lists that are not ESCO's own", n=wrong)
        return
    listed = [c for c in row["concepts"] if c != subject_of(row, pieces)]
    kind = OCC if row["task"] == "skill-occupations" else SKILL
    tally.add("lists against ESCO", "eval rows: concepts listed", n=len(listed))
    tally.add("lists against ESCO", "eval rows: listed concepts that are held out", n=sum(held(kind, c) for c in listed))


def shape(row, pieces, tally, groups_seen):
    """Counts for class balance and caps: enumerated answers, list lengths, rows per input concept."""
    where = "%s %s" % (row["split"], row["lang"])
    for field, value in leaves(row["answer"]):
        if field in ENUM_FIELDS:
            tally.add("answer classes", "%s | %s=%s" % (where, field, value))
    if isinstance(row["answer"], dict):
        for field, value in row["answer"].items():
            if isinstance(value, list):
                tally.add("list lengths", "%s: %02d" % (field, len(value)))
    if row["task"] == "title-siblings":
        tally.add("options per item", "%d options" % len(OPTION.findall(user(row))))
    if row["task"] in ("us-software-category", "us-task-choice"):
        tally.add("options per item", "%d options" % len(OPTION6.findall(user(row))))
    if row["task"] == "us-preparation":
        for field, value in row["answer"].items():
            tally.add("answer classes", "%s | %s=%s" % (where, field, value))
    if row["task"] in ("title-normalise", "title-pivot") and pieces:
        tally.add("title inputs", "%s | %s" % (where, variant_kind(row, pieces)))
    relation = row["answer"].get("relation", "") if isinstance(row["answer"], dict) else ""
    groups_seen[(row["lang"], row["split"] == "train", subject_of(row, pieces), relation)] += 1


def long_words(text):
    return {w for w in words(text) if len(w) >= 4}


def shortcut_choice(row, title):
    """The answer a word-overlap rule gives a title-siblings item: the only
    option sharing a long word with the title, "none" when no option does."""
    sharing = [letter for letter, label in OPTION.findall(user(row)) if long_words(label) & long_words(title)]
    return sharing[0] if len(sharing) == 1 else "none" if not sharing else None


def group_sizes(groups_seen):
    """'train'/'eval' and class -> the largest number of rows one concept has in one language."""
    out = Counter()
    for (lang, is_train, _, relation), n in groups_seen.items():
        name = "%s %s%s" % ("train" if is_train else "eval", lang, " " + relation if relation else "")
        out[name] = max(out[name], n)
    return dict(sorted(out.items()))


# ------------------------------------------------------------- O*NET split rule


def onet_problems(row, pieces):
    codes, task, out = codes_of(row), row["task"], []
    classes = {code_class(c) for c in codes}
    if row["split"] == "train" and classes & set(HELD_OUT):
        out.append("train row on a held-out code")
    if row["split"] != "train" and classes - set(HELD_OUT):
        out.append("eval row on a code that is not held out")
    if set(codes) & twin_codes():
        out.append("row on a code that names a held-out ESCO occupation")
    if task in US_ESCO_TARGET_TASKS and classes & {"mixed", "unmapped"}:
        out.append("ESCO target for a mixed or unmapped code")
    if pieces and SPECS[task].family == "title":
        key = fold(pieces[0])
        if row["split"] == "train" and key in heldout_us_strings():
            out.append("train input is a held-out title or label")
        elif (row["split"] == "train" and task in US_RAW_TITLE_TASKS
              and unpunctuated(pieces[0]) in heldout_labels_unpunctuated()):
            out.append("train title is a held-out label a punctuation mark apart")
        entry = us_titles().get(key)
        if task in US_RAW_TITLE_TASKS and row["split"] != "train" and not any(
                c in entry["reported"] or c not in codes_with_reported() for c in entry["codes"]):
            out.append("eval title was not reported by workers")
    return out


def req_problems(row, pieces):
    """The split rule of the six requirement tasks: an eval row on a 'seen' code is right; a train row
    that names any code whose requirements are held out is not, and no row names a code that is left out."""
    codes, out = codes_of(row), []
    classes = {req_class(c) for c in codes}
    if TWIN in classes:
        out.append("row on a code that names a held-out ESCO occupation")
    if row["split"] == "train" and classes - {"train"}:
        out.append("train row of a requirement task on a code whose requirements are held out")
    if row["split"] != "train" and "train" in classes:
        out.append("eval row of a requirement task names a train code")
    if any(req_class(c) in ("train", SEEN) and fold(onet()[c][0]) in heldout_us_strings() for c in codes):
        out.append("row on a code whose title is a held-out title or label")
    stated = reported_req_classes()
    if stated is not None and any(stated.get(c) != req_class(c) for c in codes):
        out.append("class of a code differs from the builder's report")
    return out


def onet_exposure(row, tally, shared):
    """Which side every code is on, per family of tasks, and the train rows whose code the crosswalk ties
    to a held-out ESCO occupation (allowed by the rule; measured)."""
    family = "requirement code sides" if row["task"] in REQ_TASKS else "code sides"
    for code in codes_of(row):
        shared[family][code].add(row["split"] == "train")
        if row["task"] in REQ_TASKS:
            tally.add("O*NET requirement classes", "%s: %s" % (row["split"], req_class(code)))
        tally.add("O*NET code classes", "%s: %s" % (row["split"], code_class(code)))
        section = "O*NET train rows near held-out ESCO"
        if row["split"] == "train" and near_heldout(code, ("exactMatch", "closeMatch")):
            tally.add(section, "code is the exact or close match of a held-out occupation", row)
        elif row["split"] == "train" and near_heldout(code, ("broadMatch", "narrowMatch")):
            tally.add(section, "code is a broad or narrow match of a held-out occupation")


# ------------------------------------------------------------- one task, whole


Use = namedtuple("Use", "task lang split held taxonomy")


def input_uses(row, pieces):
    """(family, string, concept held out?) for each input string of a row."""
    spec = SPECS[row["task"]]
    if spec.family == "description":
        return [("description", pieces[0], row["split"] != "train")]
    if row["task"] in REQ_TASKS:
        # The title of the occupation asked about. A 'seen' title is no held-out title: the title tasks
        # train on it by design, and its eval rows are eval for another reason (its requirements).
        out = [("title", pieces[0], code_class(titled_code(row, pieces[0])) in HELD_OUT)]
        if row["task"] == "us-software-category":
            out.append(("software", product(pieces[1]), row["split"] != "train"))
        return out
    if spec.taxonomy == "onet":
        return [("title", pieces[0], any(code_class(c) in HELD_OUT for c in codes_of(row)))]
    kinds = (OCC, SKILL) if spec.family == "pair" else (OCC,) if spec.family == "title" else (SKILL,)
    out = []
    for kind, piece in zip(kinds, pieces):
        own = owners(kind, row["lang"]).get(fold(piece), set()) & set(row["concepts"])
        out.append(("title" if kind == OCC else "skill", piece, any(held(kind, u) for u in own)))
    return out


def record_inputs(row, pieces, shared):
    spec = SPECS[row["task"]]
    extra = tuple(row["answer"]) if row["task"] == "role-requirements-bucket" else ()
    key = (row["task"], row["lang"]) + tuple(fold(p) for p in pieces) + extra
    shared["within"][key].add(row["split"] == "train")
    for family, text, is_held in input_uses(row, pieces):
        use = Use(row["task"], row["lang"], row["split"], is_held, spec.taxonomy)
        shared["uses"][(family, fold(text))].add(use)


def taught_lists(row, shared):
    """Remember the requirement labels train rows give for an occupation, per bucket."""
    for key, labels in row["answer"].items():
        shared["taught"][(row["lang"], occs_of(row)[0], key)].update(labels)


def audit_text(row, pieces, state):
    """The measures of one row that do not need its input string."""
    tally, kind = state["tally"], "train" if row["split"] == "train" else "eval"
    for problem in split_problems(row):
        tally.add("split", problem, row)
    for problem in unclean(row):
        tally.add("cleaning", problem, row)
    tally.add("answer kinds", answer_kind(row) or "inconsistent")
    for field in answer_fields_in_prompt(row):
        tally.add("answer inside its own prompt", "%s rows: %s" % (kind, field), row)
    if row["split"] == "train":
        scan_train_row(row, tally, state["shared"]["labels"])
        scan_requirement_facts(row, tally)
    if codes_of(row):
        onet_exposure(row, tally, state["shared"])
        for problem in (req_problems if row["task"] in REQ_TASKS else onet_problems)(row, pieces):
            tally.add("O*NET rule", problem, row)


def audit_input(row, pieces, in_sample, state):
    """The measures of one row that start from its input string."""
    tally, shared, task = state["tally"], state["shared"], row["task"]
    record_inputs(row, pieces, shared)
    shape(row, pieces, tally, state["groups"])
    if task == "us-software-category":
        shared["products"][product(pieces[1])] += 1
    if SPECS[task].family == "description":
        kind = "train" if row["split"] == "train" else "eval"
        for name in giveaways(row, pieces[0]):
            tally.add("masked description still names its concept", "%s rows: %s" % (kind, name), row)
    if task == "title-siblings":
        sibling_measures(row, pieces[0], tally)
    if task in LIST_TASKS:
        list_measures(row, pieces, tally)
    if task == "skill-relevance":
        width = "narrow skill" if narrow(skills_of(row)[0]) else "wider skill"
        tally.add("skill-relevance classes by skill", "%s | %s" % (row["answer"]["relation"], width))
    if task in LIST_TASKS[:2] and row["split"] == "train":
        taught_lists(row, shared)
    if in_sample:
        tally.add("answers", "rows recomputed")
        for problem in SPECS[task].check(row, pieces):
            tally.add("answers", problem, row)


def stats_problem(task, rows):
    counted = Counter((split, row["lang"]) for split, row in rows)
    stats = json.loads((GOLD / task / "stats.json").read_text(encoding="utf-8"))
    stated = {(s, lang): n for s, by_lang in stats.items() for lang, n in by_lang.items() if n}
    return 0 if stated == dict(counted) else 1


def requirement_overlap(rows, shared, tally):
    """Eval rows of the two role tasks whose true lists the train rows of either task mostly give away."""
    for _, row in rows:
        if row["split"] == "train" or held(OCC, occs_of(row)[0]):
            continue
        name = "%s, eval rows on a train occupation" % row["task"]
        taught = {key: set(labels) & shared["taught"].get((row["lang"], occs_of(row)[0], key), set())
                  for key, labels in row["answer"].items() if labels}
        shares = [len(taught[key]) / len(row["answer"][key]) for key in taught]
        tally.add(name, "rows")
        tally.add(name, "labels in their answers", n=sum(len(row["answer"][key]) for key in taught))
        tally.add(name, "labels also in a train answer for the same occupation and list",
                  n=sum(map(len, taught.values())))
        if shares and max(shares) >= MIN_KEPT:
            tally.add(name, "rows with a list that is half or more in train answers", row)


def audit_task(task, shared):
    """Every measure of one task, as a plain dict."""
    rows = load(task)
    state = {"tally": Tally(), "shared": shared, "groups": Counter()}
    tally = state["tally"]
    for split, row in rows:
        tally.add("rows", "%s %s" % (split, row.get("lang")))
        for problem in format_problems(task, split, row):
            tally.add("format", problem, row)
    if tally.total("format"):
        return tally.report()
    tally.add("format", "stats.json differs from the files", n=stats_problem(task, rows))
    ids = Counter(row["id"] for _, row in rows)
    tally.add("format", "id used by more than one row", n=sum(1 for n in ids.values() if n > 1))
    tally.add("format", "id already used by another task", n=len(set(ids) & shared["ids"]))
    shared["ids"].update(ids)
    chosen, wordings = choose_inputs(rows, SPECS[task].pieces)
    for lang in LANGS:
        tally.add("prompt wordings", lang, n=sum(1 for (l, _) in wordings if l == lang))
    sample = sample_ids(rows)
    for (_, row), pieces in zip(rows, chosen):
        audit_text(row, pieces, state)
        if pieces is None:
            tally.add("inputs", "input not found in the prompt", row)
        else:
            audit_input(row, pieces, row["id"] in sample, state)
    if task in LIST_TASKS[:2]:
        shared["role rows"] += [(split, row) for split, row in rows if split != "train"]
    if task in REQ_TASKS:
        tally.add("requirement rules", "occupations with more rows than the builder's cap",
                  n=sum(n > ROWS_PER_CODE[task] for n in state["groups"].values()))
    if task == "us-software-category":
        tally.add("requirement rules", "software products asked in more than one row",
                  n=sum(n > 1 for n in shared["products"].values()))
    out = tally.report()
    out["most rows for one concept"] = group_sizes(state["groups"])
    return out


# ------------------------------------------------------------------ cross-task


def within_task_overlap(shared):
    """task -> inputs (same language) that a train row and an eval row both have."""
    out = Counter()
    for key, sides in shared["within"].items():
        out[key[0]] += len(sides) == 2
    return {task: n for task, n in sorted(out.items())}


def cross_task_overlap(shared):
    """Input strings a train row shares with an eval row, by family and pair of tasks.

    'names a held-out concept' counts strings whose eval row asks about a
    held-out concept under that string; 'eval for another reason' counts the
    rest (the string names a train concept; the row is eval because of
    another concept it mentions).
    """
    out = defaultdict(lambda: defaultdict(list))
    for (family, text), uses in sorted(shared["uses"].items()):
        pairs = {(t, e) for t in uses if t.split == "train" for e in uses if e.split != "train"}
        for label in {pair_label(family, t, e) for t, e in pairs}:
            out[label[0]][label[1]].append(text)
    return {name: {"distinct strings": len({t for texts in found.values() for t in texts}),
                   "by pair of tasks": {pair: {"n": len(texts), "examples": [t[:80] for t in texts[:3]]}
                                        for pair, texts in sorted(found.items())}}
            for name, found in sorted(out.items())}


def pair_label(family, train, evaluated):
    why = "names a held-out concept" if evaluated.held else "eval for another reason"
    scope = "same language" if train.lang == evaluated.lang else "other language"
    if train.taxonomy != evaluated.taxonomy:
        scope += ", ESCO against O*NET"
    return ("%s inputs, %s, %s" % (family, why, scope), "train %s / eval %s" % (train.task, evaluated.task))


def label_report(labels):
    """kind, message and exclusivity -> rows hit, distinct labels and the labels that hit most rows."""
    out = {}
    for (kind, where, exclusive), found in sorted(labels.items()):
        ranked = sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))
        longer = [(label, n) for label, n in ranked if len(words(label)) > 1]
        out["%s, %s text, %s" % (kind, where, exclusive)] = {
            "label occurrences": sum(found.values()), "distinct labels": len(found),
            "occurrences of labels of two words or more": sum(n for _, n in longer),
            "distinct labels of two words or more": len(longer),
            "top": dict(ranked[:TOP]), "top of two words or more": dict(longer[:TOP]),
        }
    return out


# --------------------------------------------------------- sources and rebuild


def builder_sources():
    return sorted(p for p in (ROOT / "gold").glob("*.py") if p.name != "__init__.py")


def source_report():
    """Per builder file: mentions of private or import folders, and imports that break determinism."""
    out = {}
    for path in builder_sources():
        text = path.read_text(encoding="utf-8")
        out[path.name] = {"private or import folders named": sum(text.count(word) for word in PRIVATE),
                          "random, time or network imports": len(UNSTABLE.findall(text))}
    return out


def digests(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def build_once(seed):
    """Digests of everything the builders write, built in a temporary folder."""
    with tempfile.TemporaryDirectory() as folder:
        env = dict(os.environ, HALO_OUT=folder, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        for path in builder_sources():
            subprocess.run([sys.executable, "-m", "gold." + path.stem], cwd=str(ROOT), env=env, check=True,
                           stdout=subprocess.DEVNULL)
        return digests(folder)


def rebuild_report():
    """Two builds under different hash seeds, compared with each other and with out/."""
    first, second, current = build_once("1"), build_once("4242"), digests(OUT)
    return {
        "files built": len(first),
        "files that differ between two builds": sum(1 for k in set(first) | set(second) if first.get(k) != second.get(k)),
        "files that differ from out/": sum(1 for k in first if current.get(k) != first[k]),
        "files under out/gold no builder writes": sum(1 for k in current if k.startswith("gold") and k not in first),
    }


# ---------------------------------------------------------------------- report


def source_counts():
    classes = Counter(code_class(c) for c in onet())
    return {
        "ESCO occupations by split": dict(sorted(Counter(occupation_split().values()).items())),
        "ESCO skills by split": dict(sorted(Counter(skill_split().values()).items())),
        "O*NET-SOC codes by class": dict(sorted(classes.items())),
        "O*NET codes that name a held-out ESCO occupation (left out)": len(twin_codes()),
        "distinct US title strings": len(us_titles()),
        "held-out ESCO occupations that are the close match of an O*NET code used for train rows": dict(sorted(
            Counter(occupation_split()[u] for u in close_twins()).items())),
    }


def requirement_codes(shared):
    """The codes of the six requirement tasks by side, beside those of the title tasks.

    A code on the train side of the title tasks and on the eval side of the
    requirement tasks is a 'seen' code, by design: its title and description
    are trained on and its requirements are held out. Any other class there,
    a code on both sides inside the six tasks, or a 'seen' code in a train row
    of the six is a fault.
    """
    titles, mine = shared["code sides"], shared["requirement code sides"]
    crossing = [code for code, sides in mine.items() if sides == {False} and True in titles.get(code, ())]
    return {
        "codes with a row, by recomputed class": dict(sorted(Counter(req_class(c) for c in mine).items())),
        "codes in a train row and in an eval row of the requirement tasks": sum(len(s) == 2 for s in mine.values()),
        "codes in a train row of the requirement tasks whose class is not train": sum(
            True in sides and req_class(code) != "train" for code, sides in mine.items()),
        "codes in train rows of the title tasks and eval rows of the requirement tasks (seen, by design)": len(crossing),
        "of those, codes whose class is not seen": sum(req_class(code) != SEEN for code in crossing),
        "seen codes with an eval row that no train row of a title task names": sum(
            req_class(code) == SEEN and True not in titles.get(code, ()) for code in mine),
        "builder's report of the classes": "read" if reported_req_classes() is not None else "not found",
        "codes the builder's report lists": len(reported_req_classes() or ()),
        "codes whose class in the builder's report is not the recomputed one": sum(
            name != req_class(code) for code, name in (reported_req_classes() or {}).items()),
    }


def audit(rebuild=False):
    shared = {"ids": set(), "within": defaultdict(set), "uses": defaultdict(set), "taught": defaultdict(set),
              "labels": defaultdict(Counter), "role rows": [], "code sides": defaultdict(set),
              "requirement code sides": defaultdict(set), "products": Counter()}
    tasks = {task: audit_task(task, shared) for task in task_names() if task in SPECS}
    roles = Tally()
    requirement_overlap(shared["role rows"], shared, roles)
    report = {
        "sample per task": SAMPLE or "all rows",
        "sources": source_counts(),
        "task folders without an audit": [task for task in task_names() if task not in SPECS],
        "tasks": tasks,
        "inputs shared by train and eval, within a task": within_task_overlap(shared),
        "inputs shared by train and eval, all tasks": cross_task_overlap(shared),
        "role tasks": roles.report(),
        "O*NET codes used by a train row and by an eval row": sum(len(s) == 2 for s in shared["code sides"].values()),
        "O*NET codes of the requirement tasks": requirement_codes(shared),
        "held-out labels in train rows": label_report(shared["labels"]),
        "builder sources": source_report(),
    }
    if rebuild:
        report["rebuild"] = rebuild_report()
    return report


def total(report, section, names=None):
    """Sum of a section over every task; `names` keeps only those entries."""
    out = 0
    for found in report["tasks"].values():
        for name, value in found.get(section, {}).items():
            if names is None or name in names:
                out += value["n"] if isinstance(value, dict) else value
    return out


def leaks(report, scope):
    """Strings that name a held-out concept and are a train input too, for one scope of the cross-task table."""
    return sum(found["distinct strings"] for name, found in report["inputs shared by train and eval, all tasks"].items()
               if "names a held-out concept" in name and scope in name)


class GoldAudit(unittest.TestCase):
    """The measures that must be zero. The rates (labels, answers inside prompts) are in the printed report."""

    @classmethod
    def setUpClass(cls):
        cls.report = audit()

    def test_every_task_is_audited(self):
        self.assertEqual(sorted(self.report["tasks"]), sorted(SPECS))
        self.assertEqual(self.report["task folders without an audit"], [])

    def test_format_ids_and_stats(self):
        self.assertEqual(total(self.report, "format"), 0)

    def test_split_equals_the_recomputed_split(self):
        self.assertEqual(total(self.report, "split"), 0)

    def test_every_input_is_found_in_its_prompt(self):
        self.assertEqual(total(self.report, "inputs"), 0)

    def test_no_input_in_train_and_eval_of_one_task(self):
        self.assertEqual(sum(self.report["inputs shared by train and eval, within a task"].values()), 0)

    def test_no_train_input_names_a_held_out_concept(self):
        self.assertEqual(leaks(self.report, "same language"), 0)

    def test_sampled_answers_equal_the_source_data(self):
        self.assertEqual(total(self.report, "answers") - total(self.report, "answers", ("rows recomputed",)), 0)

    def test_onet_split_rule(self):
        self.assertEqual(total(self.report, "O*NET rule"), 0)
        self.assertEqual(self.report["O*NET codes used by a train row and by an eval row"], 0)

    def test_requirement_split_rule(self):
        """The six requirement tasks: an eval row on a seen code is right, a train row on any code whose
        requirements are held out is not, and only seen codes cross from train (titles) to eval (requirements)."""
        found = self.report["O*NET codes of the requirement tasks"]
        self.assertEqual(found["codes in a train row and in an eval row of the requirement tasks"], 0)
        self.assertEqual(found["codes in a train row of the requirement tasks whose class is not train"], 0)
        self.assertEqual(found["of those, codes whose class is not seen"], 0)
        self.assertEqual(found["builder's report of the classes"], "read")
        self.assertGreater(found["codes the builder's report lists"], 900)  # with the codes that are left out
        self.assertEqual(found["codes whose class in the builder's report is not the recomputed one"], 0)
        self.assertGreater(found["codes in train rows of the title tasks and eval rows of the requirement tasks "
                                 "(seen, by design)"], 0)
        self.assertEqual(set(found["codes with a row, by recomputed class"]), {"train", SEEN, "eval_a", "eval_b"})
        self.assertEqual(total(self.report, "requirement rules"), 0)
        for task in REQ_TASKS:  # every split of every task has rows, and its eval_b holds seen codes
            classes = self.report["tasks"][task]["O*NET requirement classes"]
            self.assertGreater(classes["eval_b: " + SEEN], 0, task)
            self.assertFalse([name for name in classes if name.startswith("train: ") and name != "train: train"], task)

    def test_no_held_out_requirement_fact_in_train_rows(self):
        """No train row of any task gives, as a statement of its own, a task statement an eval row of the
        six shows or asks for, nor writes one, or a software name asked of it, in a row about that occupation."""
        names_ = ("a held statement is a whole statement of a train row",
                  "a held statement stands in a train row about its own occupation",
                  "a software name asked of a held-out occupation stands in a train row about it")
        self.assertEqual(total(self.report, "held-out requirement facts in train rows", names_), 0)
        self.assertGreater(len(held_statements()), 0)

    def test_no_train_target_is_a_held_out_label(self):
        self.assertEqual(total(self.report, "train target string is a held-out label"), 0)

    def test_no_none_item_lists_a_label_of_its_occupation(self):
        names_ = ["%s rows: another option is also a label of the title's occupation, the answer is none" % kind
                  for kind in ("train", "eval")]
        self.assertEqual(total(self.report, "title-siblings items", names_), 0)

    def test_masked_descriptions_do_not_spell_a_label(self):
        names_ = ("eval rows: a label of the concept, verbatim", "train rows: a label of the concept, verbatim")
        self.assertEqual(total(self.report, "masked description still names its concept", names_), 0)

    def test_target_strings_are_clean(self):
        self.assertEqual(total(self.report, "cleaning"), 0)

    def test_builders_read_no_private_folder_and_nothing_unstable(self):
        self.assertEqual(sum(n for found in self.report["builder sources"].values() for n in found.values()), 0)

    @unittest.skipUnless(os.environ.get("HALO_AUDIT_REBUILD"), "set HALO_AUDIT_REBUILD=1 to rebuild twice")
    def test_rebuild_is_byte_identical(self):
        result = rebuild_report()
        self.assertEqual(sum(v for k, v in result.items() if k != "files built"), 0)


def main():
    import argparse
    parser = argparse.ArgumentParser(prog="python3 -m tests.audit_gold", description="Print the full audit of out/gold as JSON.")
    parser.add_argument("--rebuild", action="store_true", help="also rebuild every task and compare the bytes")
    args = parser.parse_args()
    print(json.dumps(audit(rebuild=args.rebuild), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
