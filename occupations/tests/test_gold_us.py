"""Tests for gold.us_titles: the US job title tasks built from O*NET 31.0 and the ESCO-O*NET crosswalk.

Run from the project folder: python3 -m unittest tests.test_gold_us
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import unittest
from collections import Counter, defaultdict
from functools import lru_cache

from gold import us_titles
from lib import esco
from lib.io import dumps
from lib.paths import CROSSWALK_CSV, LANGS, ONET_DIR, PROJECT
from lib.split import EVAL_A, EVAL_B, SPLITS, TRAIN, item_split, occupation_split, pick

TEXT_TASKS = (us_titles.T_DESCRIBE,)
TITLE_INPUT_TASKS = tuple(t for t in us_titles.TASKS if t != us_titles.T_FROM_DESCRIPTION)
SOURCES = {
    us_titles.T_NORMALISE: "onet-31.0",
    us_titles.T_CANDIDATES: "onet-31.0",
    us_titles.T_DESCRIBE: "onet-31.0",
    us_titles.T_FROM_DESCRIPTION: "onet-31.0",
    us_titles.T_TO_ESCO: "esco-onet-crosswalk-1",
    us_titles.T_CROSSWALK: "esco-onet-crosswalk-1",
}
JSON_KEYS = {
    us_titles.T_NORMALISE: ('"occupation"', '"soc"'),
    us_titles.T_CANDIDATES: ('"occupations"', '"occupation"', '"soc"'),
    us_titles.T_TO_ESCO: ('"occupation"', '"isco"'),
    us_titles.T_FROM_DESCRIPTION: ('"occupation"', '"soc"'),
    us_titles.T_CROSSWALK: ('"esco"', '"occupation"', '"match"', "exactMatch", "closeMatch", "broadMatch", "narrowMatch"),
}

# Builds the tasks in a fresh interpreter from the module file and prints a digest of everything built.
DIGEST_SCRIPT = """
import hashlib, importlib.util, json, sys
spec = importlib.util.spec_from_file_location("us_titles_fresh", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tasks, tally = module.build()
text = json.dumps([tasks, sorted(tally.items())], ensure_ascii=False)
print(hashlib.sha256(text.encode()).hexdigest())
"""


def digest(tasks, tally):
    text = json.dumps([tasks, sorted(tally.items())], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def crosswalk_table():
    """The crosswalk's data rows as dicts, read without the module under test."""
    with open(CROSSWALK_CSV, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    start = [r[:1] for r in rows].index(["O*NET Id"])
    return [dict(zip(rows[start], r)) for r in rows[start + 1:] if r and r[0]]


def expected_classes():
    """O*NET-SOC code -> class, recomputed here from the CSVs and lib.split."""
    occ = esco.occupations("en")
    uris = defaultdict(list)
    for d in crosswalk_table():
        uri = d["ESCO or ISCO URI"]
        if d["Type of Match"] == "exactISCO":
            group = uri.rsplit("/C", 1)[1]
            uris[d["O*NET Id"]] += [u for u, r in occ.items() if r["iscoGroup"].startswith(group)]
        elif uri in occ:
            uris[d["O*NET Id"]].append(uri)
    out = {}
    for r in esco.read_csv(ONET_DIR / "occupation_data.csv"):
        mapped = uris.get(r["O*NET-SOC Code"], [])
        parts = {occupation_split()[u] for u in mapped}
        mixed = TRAIN in parts and len(parts) > 1
        out[r["O*NET-SOC Code"]] = "unmapped" if not parts else "mixed" if mixed else item_split(mapped)
    return out


def heldout_match_codes(match):
    """Codes the crosswalk gives a match of this type to a held-out ESCO occupation."""
    occ = occupation_split()
    return {d["O*NET Id"] for d in crosswalk_table()
            if d["Type of Match"] == match and occ.get(d["ESCO or ISCO URI"], TRAIN) != TRAIN}


def esco_labels(train):
    """Casefolded labels, in en, es and pt, of the train ESCO occupations (or of the held-out ones)."""
    out = set()
    for lang in LANGS:
        for uri, row in esco.occupations(lang).items():
            if (occupation_split()[uri] == TRAIN) == train:
                out |= {x.casefold() for x in [esco.pref(row)] + esco.other_labels(row)}
    return out


def residual_codes():
    """Codes O*NET describes only as 'All ... not listed separately', read from the CSV."""
    return {r["O*NET-SOC Code"] for r in esco.read_csv(ONET_DIR / "occupation_data.csv")
            if r["Description"].startswith("All ") and "not listed separately" in r["Description"]}


@lru_cache(maxsize=None)
def english_labels():
    """(stems of an English ESCO label, occupation URI, is the preferred label) for every label."""
    out = []
    for uri, row in esco.occupations("en").items():
        for i, label in enumerate([esco.pref(row)] + esco.other_labels(row)):
            out.append((us_titles.stems(label), uri, i == 0))
    return out


@lru_cache(maxsize=None)
def preferred_word_owners():
    """word stem -> the occupations whose English preferred label holds it."""
    out = defaultdict(set)
    for label, uri, preferred in english_labels():
        if preferred:
            for word in label:
                out[word].add(uri)
    return out


def longest_labels(title, uri):
    """(own, other) lengths in words of the longest label inside a title, recomputed here from every label.

    A one-word label of `uri` counts only when no other occupation's preferred label holds the word.
    """
    words = us_titles.stems(title)
    inside = [(label, owner) for label, owner, _ in english_labels() if label and label <= words]
    own = [len(label) for label, owner in inside if owner == uri and (
        len(label) > 1 or not preferred_word_owners().get(min(label), set()) - {uri})]
    other = [len(label) for label, owner in inside if owner != uri]
    return max(own, default=0), max(other, default=0)


def parse_prompt(row):
    """(template index, input text) of a row, recovered from its user message."""
    text = row["messages"][0]["content"]
    for i, template in enumerate(us_titles.TEMPLATES[row["task"]]):
        head, tail = template.split("{input}")
        if text.startswith(head) and text.endswith(tail) and len(text) >= len(head) + len(tail):
            return i, text[len(head): len(text) - len(tail)]
    raise AssertionError(f"no template matches row {row['id']}")


def split_concepts(row):
    """(O*NET-SOC codes, ESCO occupation URIs) among a row's concepts."""
    uris = [c for c in row["concepts"] if c.startswith("http")]
    return [c for c in row["concepts"] if not c.startswith("http")], uris


@lru_cache(maxsize=None)
def built():
    """(tasks, tally, all rows, row id -> (template index, input text)), built once for the whole run."""
    tasks, tally = us_titles.build()
    rows = [r for task in us_titles.TASKS for r in tasks[task]]
    return tasks, tally, rows, {r["id"]: parse_prompt(r) for r in rows}


class Built(unittest.TestCase):
    """Gives every test class below the tasks as built."""

    @classmethod
    def setUpClass(cls):
        cls.tasks, cls.tally, cls.rows, cls.inputs = built()

    def find(self, task, text):
        """The one row of a task whose input is exactly `text`."""
        hits = [r for r in self.tasks[task] if self.inputs[r["id"]][1] == text]
        self.assertEqual(len(hits), 1, (task, text))
        return hits[0]

    def input_keys(self, task, train):
        return {us_titles.key(self.inputs[r["id"]][1]) for r in self.tasks[task] if (r["split"] == TRAIN) == train}


class Sources(Built):
    def test_file_sizes(self):
        self.assertEqual(len(us_titles.onet()), 1016)
        self.assertEqual(len(esco.read_csv(ONET_DIR / "job_titles.csv")), 54269)
        self.assertEqual(len(crosswalk_table()), 4253)

    def test_every_reported_title_is_an_alternate_title(self):
        listed = {(r["O*NET-SOC Code"], r["Job Title"]) for r in esco.read_csv(ONET_DIR / "job_titles.csv")}
        reported = esco.read_csv(ONET_DIR / "sample_of_reported_titles.csv")
        self.assertEqual(len(reported), 8189)
        self.assertTrue(all((r["O*NET-SOC Code"], r["Reported Job Title"]) in listed for r in reported))

    def test_crosswalk_against_esco_1_2_1(self):
        occ = esco.occupations("en")
        table = crosswalk_table()
        self.assertEqual(Counter(d["Type of Match"] for d in table), Counter(
            broadMatch=2053, closeMatch=1432, exactMatch=498, narrowMatch=227, exactISCO=43))
        gone = [d for d in table if d["Type of Match"] != "exactISCO" and d["ESCO or ISCO URI"] not in occ]
        self.assertEqual(len(gone), 3)

    def test_code_classes(self):
        expected = expected_classes()
        self.assertEqual({c: us_titles.code_class(c) for c in us_titles.onet()}, expected)
        self.assertEqual(Counter(expected.values()),
                         Counter(train=597, mixed=294, unmapped=76, eval_a=34, eval_b=15))

    def test_short_and_long_forms(self):
        self.assertEqual(us_titles.title_forms("CEO (Chief Executive Officer)", "CEO"),
                         ["CEO (Chief Executive Officer)", "Chief Executive Officer", "CEO"])
        self.assertEqual(us_titles.title_forms("Chief Financial Officer (CFO)", "CFO"),
                         ["Chief Financial Officer (CFO)", "Chief Financial Officer", "CFO"])
        self.assertEqual(us_titles.title_forms("Agency Owner", ""), ["Agency Owner"])
        for r in esco.read_csv(ONET_DIR / "job_titles.csv"):
            job, short = r["Job Title"], r["Short Title"]
            forms = us_titles.title_forms(job, short)
            self.assertTrue(all(f and f == f.strip() for f in forms), r)
            if short:
                self.assertIn(job, (f"{forms[1]} ({short})", f"{short} ({forms[1]})"), r)


    def test_residual_codes(self):
        self.assertEqual({c for c in us_titles.onet() if us_titles.residual(c)}, residual_codes())
        self.assertEqual(len(residual_codes()), 76)
        self.assertTrue(us_titles.residual("11-9039.00"))  # 'All education administrators not listed separately.'
        self.assertTrue(us_titles.residual("33-1099.00"))  # '... not listed separately above.'
        self.assertFalse(us_titles.residual("55-2013.00"))  # '... All Other Tactical ...', with a real description
        self.assertFalse(us_titles.residual("11-1011.00"))

    def test_stems(self):
        self.assertEqual(us_titles.stems("Nurses and Technicians"), {"nurse", "technician"})
        self.assertEqual(us_titles.stems("Glass Boxes of the Technicians"), {"glass", "box", "technician"})
        self.assertEqual(us_titles.stems("Secretaries"), us_titles.stems("secretary"))
        self.assertEqual(us_titles.stems("Bus Analysis"), {"bus", "analysis"})
        self.assertEqual(us_titles.stems("CNC 3 Operator (Level 2)"), {"cnc", "operator", "level"})


class Rows(Built):
    def test_every_task_has_rows_in_train_and_eval(self):
        for task in us_titles.TASKS:
            splits = Counter(r["split"] for r in self.tasks[task])
            self.assertGreater(splits[TRAIN], 0, task)
            self.assertGreater(splits[EVAL_A] + splits[EVAL_B], 0, task)

    def test_row_shape(self):
        for r in self.rows:
            self.assertEqual(set(r), {"id", "task", "lang", "split", "messages", "concepts", "source", "answer"})
            self.assertEqual(r["lang"], "en")
            self.assertIn(r["split"], SPLITS)
            self.assertEqual(r["source"], SOURCES[r["task"]])
            self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"])
            self.assertTrue(all(isinstance(m["content"], str) and m["content"].strip() for m in r["messages"]))
            self.assertEqual(r["concepts"], sorted(set(r["concepts"])))
            user = r["messages"][0]["content"]
            self.assertEqual(r["id"], hashlib.sha1(f"{r['task']}|en|{user}".encode()).hexdigest()[:16])

    def test_target_is_the_answer(self):
        for r in self.rows:
            target = r["messages"][1]["content"]
            if r["task"] in TEXT_TASKS:
                self.assertEqual(target, r["answer"])
            else:
                self.assertEqual(target, dumps(r["answer"]))
                self.assertEqual(json.loads(target), r["answer"])

    def test_ids_are_unique_within_a_task(self):
        for task in us_titles.TASKS:
            ids = [r["id"] for r in self.tasks[task]]
            self.assertEqual(len(ids), len(set(ids)), task)

    def test_split_matches_the_concepts(self):
        classes = expected_classes()
        for r in self.rows:
            codes, uris = split_concepts(r)
            self.assertTrue(codes, r["id"])
            found = {classes[c] for c in codes}
            if r["split"] == TRAIN:
                self.assertLessEqual(found, {TRAIN} if uris else {TRAIN, "mixed", "unmapped"}, r["id"])
                self.assertEqual(item_split(uris), TRAIN, r["id"])
            elif uris:
                self.assertLessEqual(found, {EVAL_A, EVAL_B}, r["id"])
                self.assertEqual(r["split"], item_split(uris), r["id"])
            else:
                self.assertLessEqual(found, {EVAL_A, EVAL_B}, r["id"])
                self.assertEqual(r["split"], EVAL_A if EVAL_A in found else EVAL_B, r["id"])

    def test_answers_name_the_concepts(self):
        occ = esco.occupations("en")
        for r in self.rows:
            codes, uris = split_concepts(r)
            if r["task"] in (us_titles.T_NORMALISE, us_titles.T_FROM_DESCRIPTION):
                self.assertEqual(r["answer"], {"occupation": us_titles.onet()[codes[0]][0], "soc": codes[0]})
            elif r["task"] == us_titles.T_CANDIDATES:
                self.assertEqual([a["soc"] for a in r["answer"]["occupations"]], codes)
            elif r["task"] == us_titles.T_TO_ESCO:
                row = occ[uris[0]]
                self.assertEqual(r["answer"], {"occupation": esco.pref(row), "isco": row["iscoGroup"]})
            elif r["task"] == us_titles.T_CROSSWALK:
                labels = [a["occupation"] for a in r["answer"]["esco"]]
                self.assertEqual(labels, sorted(labels, key=str.casefold))
                self.assertEqual(sorted(labels), sorted(esco.pref(occ[u]) for u in uris))
                self.assertLessEqual(len(labels), us_titles.MAX_CROSSWALK)

    def test_crosswalk_answers_match_the_file(self):
        occ = esco.occupations("en")
        pairs = defaultdict(set)
        for d in crosswalk_table():
            if d["ESCO or ISCO URI"] in occ:
                pairs[d["O*NET Id"]].add((esco.pref(occ[d["ESCO or ISCO URI"]]), d["Type of Match"]))
        for r in self.tasks[us_titles.T_CROSSWALK]:
            code = split_concepts(r)[0][0]
            self.assertEqual({(a["occupation"], a["match"]) for a in r["answer"]["esco"]}, pairs[code], code)


class Prompts(Built):
    def test_six_templates_that_state_the_format(self):
        for task, templates in us_titles.TEMPLATES.items():
            self.assertGreaterEqual(len(templates), 6, task)
            self.assertEqual(len(set(templates)), len(templates), task)
            for template in templates:
                self.assertEqual(template.count("{input}"), 1, task)
                for needle in JSON_KEYS.get(task, ("plain text",)):
                    self.assertIn(needle.casefold(), template.casefold(), (task, template[:40]))

    def test_description_templates_explain_the_mask(self):
        for template in us_titles.TEMPLATES[us_titles.T_FROM_DESCRIPTION]:
            self.assertIn(us_titles.MASK, template)
            self.assertIn("title", template)

    def test_template_is_picked_from_the_item_key(self):
        codes_by_text = {v[0]: k for k, v in us_titles.onet().items()}
        for r in self.rows:
            index, text = self.inputs[r["id"]]
            if r["task"] == us_titles.T_FROM_DESCRIPTION:
                item = split_concepts(r)[0][0]
            else:
                item = codes_by_text[text] if r["task"] in (us_titles.T_DESCRIBE, us_titles.T_CROSSWALK) \
                    else us_titles.key(text)
            self.assertEqual(index, pick(f"{r['task']}|{item}", len(us_titles.TEMPLATES[r["task"]])), r["id"])

    def test_every_template_is_used(self):
        for task in us_titles.TASKS:
            used = {self.inputs[r["id"]][0] for r in self.tasks[task]}
            self.assertEqual(used, set(range(len(us_titles.TEMPLATES[task]))), task)

    def test_descriptions_do_not_show_their_title(self):
        masked = 0
        for r in self.tasks[us_titles.T_FROM_DESCRIPTION]:
            text = self.inputs[r["id"]][1]
            self.assertNotIn(r["answer"]["occupation"].casefold(), text.casefold(), r["id"])
            masked += us_titles.MASK in text
        self.assertEqual(masked, self.tally[(us_titles.T_FROM_DESCRIPTION, "kept", "title masked in the description")])
        self.assertGreater(masked, 0)


class Leaks(Built):
    def test_single_answer_titles_are_listed_under_one_code(self):
        codes = defaultdict(set)
        for r in esco.read_csv(ONET_DIR / "job_titles.csv"):
            for form in us_titles.title_forms(r["Job Title"], r["Short Title"]):
                codes[form.casefold()].add(r["O*NET-SOC Code"])
        for task in (us_titles.T_NORMALISE, us_titles.T_TO_ESCO):
            for r in self.tasks[task]:
                title = self.inputs[r["id"]][1]
                self.assertEqual(codes[title.casefold()], {split_concepts(r)[0][0]}, (task, title))

    def test_candidates_list_every_code_of_the_title(self):
        codes = defaultdict(set)
        for r in esco.read_csv(ONET_DIR / "job_titles.csv"):
            for form in us_titles.title_forms(r["Job Title"], r["Short Title"]):
                codes[form.casefold()].add(r["O*NET-SOC Code"])
        for r in self.tasks[us_titles.T_CANDIDATES]:
            listed = [a["soc"] for a in r["answer"]["occupations"]]
            self.assertEqual(listed, sorted(codes[self.inputs[r["id"]][1].casefold()]), r["id"])
            self.assertTrue(2 <= len(listed) <= us_titles.MAX_CANDIDATES, r["id"])

    def test_to_esco_titles_are_no_label_of_another_occupation(self):
        owners = defaultdict(set)
        for uri, row in esco.occupations("en").items():
            for label in [esco.pref(row)] + esco.other_labels(row):
                owners[label.casefold()].add(uri)
        for r in self.tasks[us_titles.T_TO_ESCO]:
            title = self.inputs[r["id"]][1].casefold()
            self.assertLessEqual(owners.get(title, set()), set(split_concepts(r)[1]), title)

    def test_to_esco_codes_have_one_exact_match(self):
        exact = Counter(d["O*NET Id"] for d in crosswalk_table() if d["Type of Match"] == "exactMatch")
        for r in self.tasks[us_titles.T_TO_ESCO]:
            self.assertEqual(exact[split_concepts(r)[0][0]], 1, r["id"])

    def test_no_eval_input_is_a_train_input_of_the_same_task(self):
        for task in us_titles.TASKS:
            self.assertFalse(self.input_keys(task, train=True) & self.input_keys(task, train=False), task)

    def test_no_eval_title_is_a_train_title_of_any_task(self):
        train = set().union(*(self.input_keys(t, train=True) for t in TITLE_INPUT_TASKS))
        held = set().union(*(self.input_keys(t, train=False) for t in TITLE_INPUT_TASKS))
        self.assertTrue(train and held)
        self.assertFalse(train & held)

    def test_no_train_title_is_listed_under_a_held_out_code(self):
        classes = expected_classes()
        held = set()
        for r in esco.read_csv(ONET_DIR / "job_titles.csv"):
            if classes[r["O*NET-SOC Code"]] in (EVAL_A, EVAL_B):
                held |= {f.casefold() for f in us_titles.title_forms(r["Job Title"], r["Short Title"])}
        for task in TITLE_INPUT_TASKS:
            self.assertFalse(self.input_keys(task, train=True) & held, task)

    def test_no_train_title_is_a_label_of_a_held_out_esco_occupation(self):
        labels = esco_labels(train=False)
        self.assertIn("sniper", labels)  # a Portuguese label of a held-out occupation, and a US job title
        for task in TITLE_INPUT_TASKS:
            self.assertFalse(self.input_keys(task, train=True) & labels, task)

    def test_no_eval_title_is_a_label_of_a_train_esco_occupation(self):
        labels = esco_labels(train=True)
        self.assertIn("bridge operator", labels)  # a reported title of the held-out code 53-6011.00
        self.assertEqual(us_titles.title_index()["bridge operator"]["reported"], {"53-6011.00"})
        for task in (us_titles.T_NORMALISE, us_titles.T_CANDIDATES, us_titles.T_TO_ESCO):
            self.assertFalse(self.input_keys(task, train=False) & labels, task)

    def test_no_row_names_the_exact_or_close_match_of_a_held_out_occupation(self):
        classes = expected_classes()
        barred = {c for match in ("exactMatch", "closeMatch") for c in heldout_match_codes(match)
                  if classes[c] not in (EVAL_A, EVAL_B)}
        labels = esco_labels(train=False)
        self.assertIn("19-2043.00", barred)  # Hydrologists, exactMatch of 'hydrologist'
        self.assertIn("11-1031.00", barred)  # Legislators, a closeMatch only
        self.assertNotIn("11-1031.00", heldout_match_codes("exactMatch"))
        self.assertEqual(barred, set(us_titles.twin_codes()))
        for r in self.rows:
            for code in split_concepts(r)[0]:
                self.assertNotIn(code, barred, r["id"])
                if r["split"] == TRAIN:
                    self.assertNotIn(us_titles.onet()[code][0].casefold(), labels, r["id"])

    def test_eval_titles_are_reported_titles_where_the_code_has_any(self):
        sampled = {(r["O*NET-SOC Code"], r["Reported Job Title"])
                   for r in esco.read_csv(ONET_DIR / "sample_of_reported_titles.csv")}
        reported = defaultdict(set)
        for r in esco.read_csv(ONET_DIR / "job_titles.csv"):
            if (r["O*NET-SOC Code"], r["Job Title"]) in sampled:
                reported[r["O*NET-SOC Code"]] |= {
                    f.casefold() for f in us_titles.title_forms(r["Job Title"], r["Short Title"])}
        for task in (us_titles.T_NORMALISE, us_titles.T_TO_ESCO):
            for r in self.tasks[task]:
                code = split_concepts(r)[0][0]
                if r["split"] != TRAIN and reported[code]:
                    self.assertIn(self.inputs[r["id"]][1].casefold(), reported[code], r["id"])


class Caps(Built):
    def titles_per_code(self, task):
        count = Counter()
        for r in self.tasks[task]:
            count.update(split_concepts(r)[0])
        return count

    def test_titles_per_code(self):
        residual = residual_codes()
        for task in (us_titles.T_NORMALISE, us_titles.T_CANDIDATES):
            count = self.titles_per_code(task)
            for code, n in count.items():
                cap = us_titles.MAX_RESIDUAL_TITLES if code in residual else us_titles.MAX_TITLES_PER_CODE
                self.assertLessEqual(n, cap, (task, code))
            self.assertEqual(max(count.values()), us_titles.MAX_TITLES_PER_CODE, task)

    def test_normalise_size_and_residual_share(self):
        train = [r for r in self.tasks[us_titles.T_NORMALISE] if r["split"] == TRAIN]
        self.assertTrue(5000 <= len(train) <= 6500, len(train))
        all_other = sum("All Other" in r["answer"]["occupation"] for r in train)
        self.assertLessEqual(all_other, 0.05 * len(train))
        on_residual = sum(split_concepts(r)[0][0] in residual_codes() for r in train)
        self.assertEqual(on_residual, self.tally[(us_titles.T_NORMALISE, "kept", "train rows on a residual code")])
        self.assertGreater(on_residual, 0)

    def test_reported_titles_come_first(self):
        for task in (us_titles.T_NORMALISE, us_titles.T_TO_ESCO):
            reported, others = Counter(), Counter()
            for r in self.tasks[task]:
                group = split_concepts(r)[task == us_titles.T_TO_ESCO][0]
                entry = us_titles.title_index()[us_titles.key(self.inputs[r["id"]][1])]
                (reported if entry["reported"] else others)[group] += 1
            limit = us_titles.MAX_TITLES_PER_ESCO if task == us_titles.T_TO_ESCO else us_titles.MAX_TITLES_PER_CODE
            self.assertTrue(others, task)
            for group in others:
                self.assertLess(reported[group], limit, (task, group))

    def test_titles_per_esco_occupation(self):
        count = Counter(split_concepts(r)[1][0] for r in self.tasks[us_titles.T_TO_ESCO])
        self.assertEqual(max(count.values()), us_titles.MAX_TITLES_PER_ESCO)

    def test_to_esco_titles_hold_a_label_of_their_occupation(self):
        for r in self.tasks[us_titles.T_TO_ESCO]:
            title = self.inputs[r["id"]][1]
            own, other = longest_labels(title, split_concepts(r)[1][0])
            self.assertGreater(own, other, title)

    def test_one_word_labels_that_tell_nothing(self):
        technician = "http://data.europa.eu/esco/occupation/"
        owners = [uri for label, uri, _ in english_labels() if label == {"technician"}]
        self.assertEqual(len(owners), 1)  # ESCO gives one occupation the bare label 'technician'
        self.assertTrue(owners[0].startswith(technician))
        self.assertEqual(longest_labels("Control Technician", owners[0])[0], 0)
        self.assertFalse(us_titles.tells(frozenset(["technician"]), owners[0]))
        self.assertFalse([r for r in self.tasks[us_titles.T_TO_ESCO] if self.inputs[r["id"]][1] == "Control Technician"])


class KnownFacts(Built):
    """Facts read by hand in the source CSVs."""

    def test_reported_title_of_chief_executives(self):
        row = self.find(us_titles.T_NORMALISE, "Executive Director")
        self.assertEqual(row["answer"], {"occupation": "Chief Executives", "soc": "11-1011.00"})
        self.assertEqual(row["split"], TRAIN)

    def test_alternate_title_gives_way_to_reported_titles(self):
        # job_titles.csv lists it under 11-1011.00 only; it is not among the code's ten reported titles.
        entry = us_titles.title_index()["aeronautics commission director"]
        self.assertEqual((entry["codes"], entry["reported"]), (["11-1011.00"], set()))
        self.assertFalse([r for r in self.tasks[us_titles.T_NORMALISE]
                          if self.inputs[r["id"]][1] == "Aeronautics Commission Director"])
        kept = [r for r in self.tasks[us_titles.T_NORMALISE] if r["answer"]["soc"] == "11-1011.00"]
        self.assertEqual(len(kept), us_titles.MAX_TITLES_PER_CODE)

    def test_title_listed_under_two_codes(self):
        row = self.find(us_titles.T_CANDIDATES, "Business Development Executive")
        self.assertEqual(row["answer"], {"occupations": [
            {"occupation": "Chief Executives", "soc": "11-1011.00"},
            {"occupation": "Sales Managers", "soc": "11-2022.00"}]})

    def test_reported_title_of_a_held_out_code_maps_to_esco(self):
        row = self.find(us_titles.T_TO_ESCO, "Research Astrophysicist")
        self.assertEqual(row["answer"], {"occupation": "astronomer", "isco": "2111"})
        self.assertEqual(row["split"], EVAL_A)
        self.assertEqual(self.find(us_titles.T_NORMALISE, "Research Astrophysicist")["answer"],
                         {"occupation": "Astronomers", "soc": "19-2011.00"})

    def test_short_form_maps_to_the_exact_match(self):
        row = self.find(us_titles.T_TO_ESCO, "CEO")
        self.assertEqual(row["answer"], {"occupation": "chief executive officer", "isco": "1120"})
        self.assertIn("11-1011.00", us_titles.title_index()["chief executive officer"]["reported"])

    def test_crosswalk_of_chief_executives(self):
        row = self.find(us_titles.T_CROSSWALK, "Chief Executives")
        self.assertEqual(row["answer"], {"esco": [
            {"occupation": "airport chief executive", "match": "broadMatch"},
            {"occupation": "chief executive officer", "match": "exactMatch"},
            {"occupation": "chief operating officer", "match": "broadMatch"},
            {"occupation": "secretary general", "match": "closeMatch"},
            {"occupation": "social entrepreneur", "match": "broadMatch"}]})

    def test_description_of_chief_executives(self):
        row = self.find(us_titles.T_DESCRIBE, "Chief Executives")
        self.assertTrue(row["answer"].startswith("Determine and formulate policies and provide overall direction"))
        self.assertTrue(row["answer"].endswith("subordinate executives and staff managers."))

    def test_statisticians_description_is_masked(self):
        row = [r for r in self.tasks[us_titles.T_FROM_DESCRIPTION] if r["answer"]["soc"] == "15-2041.00"][0]
        self.assertTrue(self.inputs[row["id"]][1].endswith("Includes mathematical and survey [occupation]."))
        self.assertEqual(row["answer"]["occupation"], "Statisticians")

    def test_hydrologists_is_left_out(self):
        # 19-2043.00 is the exactMatch of ESCO 'hydrologist' (held out) and also maps to the train
        # occupation 'soil scientist': a mixed code that is no train concept.
        self.assertEqual(us_titles.code_class("19-2043.00"), "mixed")
        self.assertIn("19-2043.00", us_titles.twin_codes())
        self.assertFalse([r for r in self.rows if "19-2043.00" in r["concepts"]])

    def test_residual_codes_are_in_no_description_task(self):
        for task in (us_titles.T_DESCRIBE, us_titles.T_FROM_DESCRIPTION):
            described = {split_concepts(r)[0][0] for r in self.tasks[task]}
            self.assertFalse(described & residual_codes(), task)
            self.assertNotIn("11-9039.00", described)  # Education Administrators, All Other
            self.assertIn("11-1011.00", described)

    def test_parking_cashier_does_not_map_to_parking_valet(self):
        # 53-6021.00 Parking Attendants is the exactMatch of 'parking valet'; no label of it stands in the title.
        self.assertEqual(us_titles.title_index()["parking cashier"]["codes"], ["53-6021.00"])
        self.assertFalse([r for r in self.tasks[us_titles.T_TO_ESCO] if self.inputs[r["id"]][1] == "Parking Cashier"])


class Determinism(Built):
    def fresh_digest(self, seed):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-c", DIGEST_SCRIPT, us_titles.__file__], cwd=str(PROJECT),
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def test_second_build_is_identical(self):
        self.assertEqual(digest(*us_titles.build()), digest(self.tasks, self.tally))

    def test_fresh_interpreters_with_other_hash_seeds_agree(self):
        here = digest(self.tasks, self.tally)
        self.assertEqual(self.fresh_digest("1"), here)
        self.assertEqual(self.fresh_digest("2"), here)


if __name__ == "__main__":
    unittest.main()
