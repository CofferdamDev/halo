"""Tests for gold/occupations.py, on the rows it builds from the real ESCO CSVs.

Covers: two builds are identical (in this process and under another hash
seed), every row is well formed and in the split of its concepts, no
single-answer input names two occupations or is a generic title, no eval input
is a train input (in any language), the trivial-variant, near-copy and
word-overlap shares hold, a wrong option of title-siblings can never be right,
every prompt template states its output format, and a handful of facts checked
by hand against the CSVs.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache

from gold import occupations as occ
from lib import esco
from lib.io import dumps
from lib.paths import LANGS
from lib.split import SPLITS, TRAIN, item_split, occ_split

BASE = "http://data.europa.eu/esco/occupation/"
TECHNICAL_DIRECTOR = BASE + "00030d09-2b3a-4efd-87cc-c4ea39d27c34"
ART_DIRECTOR = BASE + "cb93fd23-1f51-4495-867a-936c1967066b"
METAL_DRAWING = BASE + "000e93a3-d956-4e45-aacb-f12c83fedf84"
HEARSE_DRIVER = BASE + "af513bd8-4340-4452-aa30-05a073ecc49a"
PROJECT_MANAGER = BASE + "bea99fea-0383-4c63-b944-70d4799de2c5"
RAIL_OPERATIONS_MANAGER = BASE + "98ad0008-13d9-4e9b-94bf-4f4a5faae764"
MERCHANT_NAVY_PILOT = BASE + "1ff5cf0d-e81f-4287-ba00-096816b16777"
HELMSMAN = BASE + "6474e4d4-e3a6-4e88-83ee-971ebbf954e9"
PASTA_OPERATOR = BASE + "0090dd54-057a-4f65-bbe8-f74c4999e8e8"
PHILOSOPHY_LECTURER = BASE + "ae2c1bf4-669e-4fec-a7d7-698753699083"

ROW_KEYS = {"id", "task", "lang", "split", "messages", "concepts", "source", "answer"}
SINGLE_TITLE_TASKS = ("title-normalise", "title-pivot", "describe-occupation", "occupation-hierarchy", "title-siblings")
RAW_TITLE_TASKS = ("title-normalise", "title-pivot", "title-siblings")
GENERIC_WORDS = ("driver", "teacher", "supervisor", "technician", "machinist", "inspector", "assembler", "installer")
HELD_OUT = ("eval_a", "eval_b")
INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u00ad\ufeff"))
OPTION = re.compile(r"^([a-e])\) (.+)$", re.MULTILINE)
WORD = re.compile(r"[^\W_]+")
SAYS_REPEATED = re.compile(r"same|repeat|identical|equal")

# What a template must name: its slots, and the JSON keys or values of the answer.
TEMPLATE_MUST_NAME = {
    "title-normalise": ("{title}", '"occupation"', '"english"', '"isco"', '"isco_title"'),
    "title-candidates": ("{title}", '"occupations"', '"occupation"', '"english"', '"isco"'),
    "title-from-description": ("{description}", '"occupation"', '"isco"'),
    "describe-occupation": ("{title}", "{length}"),
    "occupation-hierarchy": ("{title}", '"broader"', '"isco_path"', '"code"', '"title"', "null"),
    "title-siblings": ("{title}", "{options}", "{letters}", '"choice"', "none"),
}
PIVOT_MUST_NAME = {"en": ("{title}", '"es"', '"pt"'), "es": ("{title}", '"english"'), "pt": ("{title}", '"english"')}

BUILT = {}


def setUpModule():
    BUILT.update(occ.build())


def items(task, lang=None, splits=SPLITS):
    return [it for it in BUILT[task][0] if lang in (None, it.lang) and it.row["split"] in splits]


def digest(built):
    """One hash over every row of every task, in order."""
    h = hashlib.sha256()
    for task in occ.TASKS:
        for it in built[task][0]:
            h.update(json.dumps(it.row, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def tidy(text):
    return " ".join(text.translate(INVISIBLE).split())


@lru_cache(maxsize=None)
def labels_of(lang, uri):
    """The preferred, alternative and hidden labels of an occupation, read straight from lib.esco."""
    row = esco.occupations(lang)[uri]
    return tuple(tidy(label) for label in [esco.pref(row)] + esco.other_labels(row))


@lru_cache(maxsize=None)
def title_owners(lang):
    """casefolded label -> occupations carrying it, read straight from lib.esco."""
    index = defaultdict(set)
    for uri in esco.occupations(lang):
        for label in labels_of(lang, uri):
            index[label.casefold()].add(uri)
    return index


def pref(lang, uri):
    return labels_of(lang, uri)[0]


def sides(label):
    """A preferred label and each side of its slash, casefolded."""
    return {label.casefold()} | {side.strip().casefold() for side in label.split("/") if side.strip()}


def share(rows, wanted):
    return Fraction(sum(1 for it in rows if wanted(it)), len(rows))


def find_item(task, lang, key):
    hits = [it for it in items(task, lang) if it.key == key.casefold()]
    assert len(hits) == 1, (task, lang, key, len(hits))
    return hits[0]


def find(task, lang, key):
    return find_item(task, lang, key).row


def absent(task, lang, key):
    return not [it for it in items(task, lang) if it.key == key.casefold()]


def shown_options(it):
    """The occupations listed in a title-siblings prompt, in letter order."""
    by_label = {pref(it.lang, u): u for u in it.row["concepts"]}
    return [by_label[label] for _, label in OPTION.findall(it.row["messages"][0]["content"])]


def sibling_truth(it):
    (truth,) = title_owners(it.lang)[it.key]
    return truth


def same_word(a, b):
    """Equal up to an -s or -es ending."""
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def loose_phrase(tokens, phrase):
    """True when the words of `phrase` stand together in `tokens`, plural endings ignored."""
    n = len(phrase)
    return bool(n) and any(all(same_word(tokens[i + k], phrase[k]) for k in range(n))
                           for i in range(len(tokens) - n + 1))


def template_of(task, lang, user):
    """Index of the template whose fixed text is all in `user`, in order."""
    for i, template in enumerate(occ.TEMPLATES[task][lang]):
        position = 0
        for piece in re.split(r"\{(?:title|description|length|options|letters)\}", template):
            position = user.find(piece, position)
            if position < 0:
                break
            position += len(piece)
        else:
            return i
    return None


class Determinism(unittest.TestCase):
    def test_second_build_is_identical(self):
        again = occ.build()
        for task in occ.TASKS:
            self.assertEqual([it.row for it in items(task)], [it.row for it in again[task][0]], task)
            self.assertEqual(BUILT[task][1], again[task][1], task)

    def test_build_does_not_depend_on_the_hash_seed(self):
        code = "from gold import occupations as o; from tests.test_gold_occupations import digest; print(digest(o.build()))"
        env = dict(os.environ, PYTHONHASHSEED="12345", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), digest(BUILT))


class Rows(unittest.TestCase):
    def test_every_task_has_rows_in_every_split_and_language(self):
        self.assertEqual(set(BUILT), set(occ.TASKS))
        for task in occ.TASKS:
            seen = Counter((it.row["split"], it.lang) for it in items(task))
            for split in SPLITS:
                for lang in LANGS:
                    self.assertGreater(seen[(split, lang)], 0, (task, split, lang))

    def test_rows_are_well_formed(self):
        uris = set(esco.occupations("en"))
        for task in occ.TASKS:
            ids = Counter(it.row["id"] for it in items(task))
            self.assertEqual(max(ids.values()), 1, task)
            for it in items(task):
                row = it.row
                self.assertEqual(set(row), ROW_KEYS)
                self.assertEqual((row["task"], row["lang"], row["source"]), (task, it.lang, "esco-1.2.1"))
                self.assertIn(row["lang"], LANGS)
                self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
                self.assertTrue(row["concepts"] and set(row["concepts"]) <= uris, row["id"])
                self.assertEqual(row["split"], item_split(row["concepts"]), row["id"])
                self.assertIn(it.key, row["messages"][0]["content"].casefold(), row["id"])

    def test_target_text_is_the_answer(self):
        for task in occ.TASKS:
            for it in items(task):
                answer, text = it.row["answer"], it.row["messages"][1]["content"]
                if task == "describe-occupation":
                    self.assertEqual(answer, text)
                else:
                    self.assertEqual(text, dumps(answer))
                    self.assertEqual(json.loads(text), answer)

    def test_no_machine_specific_text(self):
        home = os.path.expanduser("~")
        for task in occ.TASKS:
            for it in items(task):
                self.assertNotIn(home, json.dumps(it.row, ensure_ascii=False))

    def test_bands_belong_to_their_tasks(self):
        allowed = {"title-normalise": {occ.PLAIN, occ.NEAR, occ.TRIVIAL}, "title-pivot": {occ.PLAIN, occ.TRIVIAL},
                   "title-siblings": {occ.PLAIN, occ.EASY}}
        for task in occ.TASKS:
            self.assertLessEqual({it.band for it in items(task)}, allowed.get(task, {occ.PLAIN}), task)
        table = occ.band_table(BUILT)
        self.assertEqual(set(table), set(allowed))
        for task, by_split in table.items():
            for split in SPLITS:
                total = sum(n for by_lang in by_split[split].values() for n in by_lang.values())
                self.assertEqual(total, len(items(task, splits=(split,))), (task, split))


class Inputs(unittest.TestCase):
    def test_single_answer_titles_name_one_occupation(self):
        for lang in LANGS:
            owners = title_owners(lang)
            for task in SINGLE_TITLE_TASKS:
                for it in items(task, lang):
                    named = owners.get(it.key, set())
                    self.assertLessEqual(len(named), 1, (task, lang, it.key))
                    self.assertLessEqual(named, set(it.row["concepts"]), (task, lang, it.key))

    def test_no_generic_title_is_a_single_answer_input(self):
        for task in RAW_TITLE_TASKS:
            for it in items(task):
                uri = sibling_truth(it) if task == "title-siblings" else it.row["concepts"][0]
                self.assertFalse(occ.is_generic(it.lang, uri, it.key), (task, it.lang, it.key))
            for word in GENERIC_WORDS:
                self.assertTrue(absent(task, "en", word), (task, word))
        for lang, word in (("es", "maquinista"), ("es", "auxiliar"), ("pt", "Agente"), ("pt", "Vendedor")):
            self.assertEqual(len(title_owners(lang)[word.casefold()]), 1)
            self.assertTrue(absent("title-normalise", lang, word), (lang, word))

    def test_candidates_list_every_owner_in_one_split(self):
        for lang in LANGS:
            owners = title_owners(lang)
            for it in items("title-candidates", lang):
                listed = it.row["answer"]["occupations"]
                self.assertGreaterEqual(len(listed), 2)
                self.assertLessEqual(owners[it.key], set(it.row["concepts"]), it.key)
                self.assertEqual(len(listed), len(it.row["concepts"]))
                self.assertEqual(len({occ_split(u) for u in it.row["concepts"]}), 1, it.key)
                english = [e["english"] for e in listed]
                self.assertEqual(english, sorted(english, key=str.casefold))
                self.assertEqual(sorted(english), sorted(pref("en", u) for u in it.row["concepts"]))

    def test_candidates_eval_asks_each_set_of_occupations_once(self):
        for lang in LANGS:
            asked = Counter(tuple(it.row["concepts"]) for it in items("title-candidates", lang, HELD_OUT))
            self.assertEqual(max(asked.values()), 1, lang)

    def test_no_input_twice_and_no_eval_input_in_train(self):
        for task in occ.TASKS:
            for lang in LANGS:
                rows = items(task, lang)
                self.assertEqual(len({it.key for it in rows}), len(rows), (task, lang))
                train = {it.key for it in rows if it.row["split"] == TRAIN}
                held = {it.key for it in rows if it.row["split"] != TRAIN}
                self.assertFalse(train & held, (task, lang))

    def test_a_title_is_never_train_in_one_task_and_eval_in_another(self):
        seen = defaultdict(set)
        for task in SINGLE_TITLE_TASKS + ("title-candidates",):
            for it in items(task):
                seen[(it.lang, it.key)].add(it.row["split"] == TRAIN)
        self.assertFalse([k for k, v in seen.items() if len(v) > 1][:5])

    def test_no_train_title_names_a_held_out_occupation_in_any_language(self):
        for task in SINGLE_TITLE_TASKS + ("title-candidates",):
            for it in items(task, splits=(TRAIN,)):
                named = set().union(*(title_owners(lang).get(it.key, set()) for lang in LANGS))
                self.assertFalse([u for u in named if occ_split(u) != TRAIN], (task, it.lang, it.key))

    def test_trivial_variants_stay_out_of_eval_and_under_the_cap(self):
        for task in ("title-normalise", "title-pivot"):
            for lang in LANGS:
                self.assertFalse([it.key for it in items(task, lang, HELD_OUT) if it.band == occ.TRIVIAL])
                trivial = share(items(task, lang, (TRAIN,)), lambda it: it.band == occ.TRIVIAL)
                self.assertLessEqual(trivial, occ.TRIVIAL_TRAIN_SHARE, (task, lang))

    def test_near_copies_are_under_their_train_share(self):
        for lang in LANGS:
            close = share(items("title-normalise", lang, (TRAIN,)), lambda it: it.band in (occ.TRIVIAL, occ.NEAR))
            self.assertLessEqual(close, occ.CLOSE_TRAIN_SHARE, lang)
            self.assertGreater(close, occ.CLOSE_TRAIN_SHARE - Fraction(1, 100), lang)
            for it in items("title-normalise", lang):
                if it.band != occ.TRIVIAL:
                    near = occ.is_near_copy(lang, it.row["concepts"][0], it.key)
                    self.assertEqual(it.band, occ.NEAR if near else occ.PLAIN, it.key)
        self.assertEqual(find_item("title-normalise", "en", "wire drawer").band, occ.PLAIN)
        self.assertEqual(find_item("title-normalise", "en", "metal drawing machine operator").band, occ.TRIVIAL)

    def test_eval_titles_are_not_the_preferred_label_in_disguise(self):
        for task in ("title-normalise", "title-siblings"):
            for it in items(task, splits=HELD_OUT):
                for uri in it.row["concepts"]:
                    self.assertNotIn(it.key, sides(pref(it.lang, uri)), (task, it.key))

    def test_no_eval_target_is_a_malformed_label(self):
        broken = set().union(*(occ.malformed_labels(lang) for lang in LANGS))
        self.assertEqual({lang: len(occ.malformed_labels(lang)) for lang in LANGS}, {"en": 0, "es": 22, "pt": 36})
        for task in occ.TASKS:
            for it in items(task, splits=HELD_OUT):
                self.assertFalse(broken & set(occ.strings(it.row["answer"])), (task, it.key))
        # Labels stay as published where they are kept: a train input and target, an eval input.
        self.assertEqual(find("occupation-hierarchy", "es", "tornero/ tornera")["split"], TRAIN)
        self.assertTrue([it for it in items("title-normalise", "es", (TRAIN,))
                         if it.row["answer"]["occupation"] in occ.malformed_labels("es")])
        doubled = "Professor de Filosofia/Professor de Filosofia"
        self.assertEqual(find("describe-occupation", "pt", doubled)["concepts"], [PHILOSOPHY_LECTURER])
        self.assertFalse([it for it in items("title-normalise", "pt") if it.row["concepts"] == [PHILOSOPHY_LECTURER]])


class Answers(unittest.TestCase):
    def test_title_normalise(self):
        for it in items("title-normalise"):
            (uri,), lang = it.row["concepts"], it.lang
            code = esco.occupations("en")[uri]["iscoGroup"]
            self.assertEqual(it.row["answer"], {
                "occupation": pref(lang, uri), "english": pref("en", uri),
                "isco": code, "isco_title": esco.isco_groups(lang)[code],
            })

    def test_title_pivot(self):
        for it in items("title-pivot"):
            (uri,) = it.row["concepts"]
            expected = {"es": pref("es", uri), "pt": pref("pt", uri)} if it.lang == "en" else {"english": pref("en", uri)}
            self.assertEqual(it.row["answer"], expected)
            self.assertNotIn(it.key, [v.casefold() for v in expected.values()])

    def test_title_pivot_eval_takes_one_form_of_each_preferred_label(self):
        for lang in ("es", "pt"):
            rows = items("title-pivot", lang, HELD_OUT)
            asked = Counter(it.row["concepts"][0] for it in rows if it.key in sides(pref(lang, it.row["concepts"][0])))
            self.assertEqual(max(asked.values()), 1, lang)
            held = sum(1 for u in esco.occupations("en") if occ_split(u) != TRAIN)
            self.assertGreater(len(asked), 0.95 * held, lang)
            one_form = [it for it in rows if "/" not in it.key and "/" in pref(lang, it.row["concepts"][0])
                        and it.key in sides(pref(lang, it.row["concepts"][0]))]
            self.assertGreater(len(one_form), 200, lang)
            self.assertLess(share(rows, lambda it: "/" in it.key), 0.15, lang)

    def test_title_from_description_hides_every_label(self):
        for it in items("title-from-description"):
            (uri,), lang = it.row["concepts"], it.lang
            self.assertEqual(it.row["answer"], {"occupation": pref(lang, uri), "isco": esco.occupations("en")[uri]["iscoGroup"]})
            tokens = WORD.findall(it.key)
            for label in labels_of(lang, uri) + tuple(pref(lang, uri).split("/")):
                phrase = WORD.findall(label.casefold())
                self.assertFalse(loose_phrase(tokens, phrase), (it.key[:80], label))

    def test_describe_occupation_is_the_esco_description(self):
        for it in items("describe-occupation"):
            (uri,), lang = it.row["concepts"], it.lang
            source = tidy(esco.occupations(lang)[uri]["description"]).rstrip("\\ ")
            text = it.row["answer"]
            self.assertEqual(text, source)
            self.assertNotIn("<", text)
            sentences = occ.sentence_count(text)
            self.assertTrue(1 <= sentences <= occ.MAX_SENTENCES, text)
            one, several = occ.DESCRIBE_LENGTHS[lang]
            self.assertIn(one if sentences == 1 else several, it.row["messages"][0]["content"])

    def test_occupation_hierarchy(self):
        parent = esco.occupation_parent()
        for it in items("occupation-hierarchy"):
            lang, answer = it.lang, it.row["answer"]
            (uri,) = [u for u in it.row["concepts"] if pref(lang, u).casefold() == it.key][:1]
            broader = parent.get(uri)
            self.assertEqual(answer["broader"], pref(lang, broader) if broader else None)
            self.assertEqual(set(it.row["concepts"]), {uri, broader} - {None})
            code = esco.occupations("en")[uri]["iscoGroup"]
            self.assertEqual([g["code"] for g in answer["isco_path"]], [code[:1], code[:2], code[:3], code])
            self.assertEqual([g["title"] for g in answer["isco_path"]],
                             [esco.isco_groups(lang)[g["code"]] for g in answer["isco_path"]])


class Siblings(unittest.TestCase):
    def test_options_and_answer(self):
        for lang in LANGS:
            for it in items("title-siblings", lang):
                truth, shown = sibling_truth(it), shown_options(it)
                letters = [letter for letter, _ in OPTION.findall(it.row["messages"][0]["content"])]
                self.assertEqual("".join(letters), "abcde"[: len(shown)])
                self.assertIn(len(shown), (4, 5))
                self.assertEqual(len(set(shown)), len(shown))
                self.assertEqual(set(shown) | {truth}, set(it.row["concepts"]))
                minor = {esco.occupations("en")[u]["iscoGroup"][:3] for u in it.row["concepts"]}
                self.assertEqual(len(minor), 1, it.key)
                self.assertEqual(it.row["answer"]["choice"], "abcde"[shown.index(truth)] if truth in shown else "none")
            none = share(items("title-siblings", lang), lambda it: it.row["answer"]["choice"] == "none")
            self.assertTrue(0.10 <= none <= 0.20, (lang, float(none)))

    def test_a_wrong_option_can_never_be_right(self):
        """No wrong option carries a label of the title's occupation, and the
        title is never contained, word for word, in a label of a wrong option."""
        for it in items("title-siblings"):
            lang, truth, title = it.lang, sibling_truth(it), set(WORD.findall(it.key))
            for other in shown_options(it):
                if other == truth:
                    continue
                for form in sides(pref(lang, other)):
                    self.assertNotIn(truth, title_owners(lang).get(form, ()), (it.key, form))
                for label in labels_of(lang, other):
                    self.assertFalse(title <= set(WORD.findall(label.casefold())), (it.key, label))

    def test_word_overlap_share_and_train_cap(self):
        for lang in LANGS:
            for split in SPLITS:
                rows = items("title-siblings", lang, (split,))
                self.assertLessEqual(share(rows, lambda it: it.band == occ.EASY), occ.SIBLING_EASY_SHARE, (lang, split))
                for it in rows:
                    shown = shown_options(it)
                    guess = occ.overlap_choice(lang, it.key, [pref(lang, u) for u in shown])
                    right = guess == "none" if it.row["answer"]["choice"] == "none" else (
                        guess is not None and guess != "none" and shown[guess] == sibling_truth(it))
                    self.assertEqual(it.band == occ.EASY, right, it.key)
            self.assertEqual(len(items("title-siblings", lang, (TRAIN,))), occ.SIBLING_TRAIN_ROWS, lang)

    def test_a_held_out_target_stands_beside_held_out_options(self):
        """In eval_b the right option is the only held-out one listed only
        when its minor group offers no other held-out occupation."""
        for lang in LANGS:
            rows = [it for it in items("title-siblings", lang, ("eval_b",)) if it.row["answer"]["choice"] != "none"]
            alone = []
            for it in rows:
                truth = sibling_truth(it)
                if [u for u in shown_options(it) if occ_split(u) != TRAIN] == [truth]:
                    alone.append(it)
                    self.assertFalse([u for u in occ.sibling_pool(lang, truth, it.key) if occ_split(u) != TRAIN], it.key)
            self.assertLess(len(alone) / len(rows), 0.15, lang)

    def test_overlap_choice(self):
        nurses = ["midwife", "nurse responsible for general care", "advanced nurse practitioner", "specialist nurse"]
        self.assertIsNone(occ.overlap_choice("en", "adult nurse", nurses))
        self.assertEqual(occ.overlap_choice("en", "abrasive blasting operatives", ["coating machine operator", "abrasive blasting operator"]), 1)
        self.assertEqual(occ.overlap_choice("en", "3d digital matte painter", ["graphic designer", "urban planner"]), "none")

    def test_another_label_of_the_occupation_is_no_wrong_option(self):
        # es 'timonel' is the preferred label of one occupation and an alternative
        # label of 'piloto de la marina mercante', whose label 'piloto marítimo' is too.
        self.assertEqual(title_owners("es")["timonel"], {MERCHANT_NAVY_PILOT, HELMSMAN})
        self.assertIn("piloto marítimo", labels_of("es", MERCHANT_NAVY_PILOT))
        self.assertNotIn(HELMSMAN, occ.sibling_pool("es", MERCHANT_NAVY_PILOT, "piloto marítimo"))
        self.assertTrue(occ.names_the_target("es", MERCHANT_NAVY_PILOT, "timonel"))


class Templates(unittest.TestCase):
    def test_six_templates_per_task_and_language_state_the_format(self):
        self.assertEqual(set(occ.TEMPLATES), set(occ.TASKS))
        for task, by_lang in occ.TEMPLATES.items():
            self.assertEqual(set(by_lang), set(LANGS))
            for lang, templates in by_lang.items():
                self.assertGreaterEqual(len(set(templates)), 6, (task, lang))
                must = PIVOT_MUST_NAME[lang] if task == "title-pivot" else TEMPLATE_MUST_NAME[task]
                for template in templates:
                    for piece in must:
                        self.assertIn(piece, template, (task, lang, piece))

    def test_every_template_is_used_and_fully_filled(self):
        for task in occ.TASKS:
            used = Counter()
            for it in items(task):
                user = it.row["messages"][0]["content"]
                index = template_of(task, it.lang, user)
                self.assertIsNotNone(index, user[:120])
                used[(it.lang, index)] += 1
                self.assertIsNone(re.search(r"\{(title|description|length|options|letters)\}", user))
            for lang in LANGS:
                for index in range(len(occ.TEMPLATES[task][lang])):
                    self.assertGreater(used[(lang, index)], 0, (task, lang, index))

    def test_english_templates_say_that_english_repeats_occupation(self):
        for task in ("title-normalise", "title-candidates"):
            for template in occ.TEMPLATES[task]["en"]:
                self.assertIsNotNone(SAYS_REPEATED.search(template), template[:80])
            for it in items(task, "en"):
                for entry in it.row["answer"].get("occupations", [it.row["answer"]]):
                    self.assertEqual(entry["english"], entry["occupation"])

    def test_spanish_and_portuguese_length_wording(self):
        self.assertEqual(occ.DESCRIBE_LENGTHS["es"], ("una sola frase", "entre 2 y 4 frases"))
        unwanted = {"es": ("prosa sencilla", " en entre ", "2 a 4 frases"), "pt": ("prosa simples",)}
        for lang, phrases in unwanted.items():
            for it in items("describe-occupation", lang):
                for phrase in phrases:
                    self.assertNotIn(phrase, it.row["messages"][0]["content"], it.key)


class Helpers(unittest.TestCase):
    def test_trivial_variants(self):
        self.assertTrue(occ.is_trivial_variant("es", "directora técnica", "director técnico/directora técnica"))
        self.assertTrue(occ.is_trivial_variant("en", "Technical Directors", "technical director"))
        self.assertTrue(occ.is_trivial_variant("en", "wire-drawer", "wire drawer"))
        self.assertTrue(occ.is_trivial_variant("pt", "tecelões", "Tecelão/Tecelã"))
        self.assertFalse(occ.is_trivial_variant("en", "wire drawer", "metal drawing machine operator"))
        self.assertFalse(occ.is_trivial_variant("es", "trefiladora", "operador de máquina perfiladora de metal"))

    def test_gender_halves(self):
        self.assertEqual(occ.gender_halves("director técnico/directora técnica"), ["director técnico", "directora técnica"])
        self.assertEqual(occ.gender_halves("comprador/compradora de café verde"), [])
        self.assertEqual(occ.gender_halves("tramoyista"), [])

    def test_malformed(self):
        self.assertEqual(occ.malformed("tornero/ tornera"), "space beside the slash")
        self.assertEqual(occ.malformed("Professor de Filosofia/Professor de Filosofia"), "identical sides")
        self.assertEqual(occ.malformed("director de desarrollo/directora de desarrollo/"), "empty side")
        self.assertIsNone(occ.malformed("director técnico/directora técnica"))
        self.assertIsNone(occ.malformed("comprador/compradora de café verde"))
        self.assertIsNone(occ.malformed("tramoyista"))
        table = occ.malformed_table()
        self.assertIn("tornero/ tornera", table["es"]["space beside the slash"])
        self.assertEqual(sum(map(len, table["pt"].values())), 36)

    def test_words_in_common(self):
        self.assertEqual(occ.word_forms("en", "machines"), {"machines", "machine", "machin"})
        self.assertEqual(occ.word_forms("en", "gas"), {"gas"})
        self.assertIn("tecelao", occ.word_forms("pt", "teceloes"))
        self.assertEqual(occ.common_words("en", "Sewing machines operator", "sewing machine operators"), 3)
        self.assertEqual(occ.common_words("es", "directores de ventas", "director de marketing", occ.LONG_WORD), 1)
        self.assertEqual(occ.common_words("en", "wire drawer", "metal drawing machine operator"), 0)

    def test_near_copy(self):
        self.assertFalse(occ.is_near_copy("en", METAL_DRAWING, "wire drawer"))
        self.assertTrue(occ.is_near_copy("en", METAL_DRAWING, "metal drawing machine operative"))
        self.assertTrue(occ.is_near_copy("en", METAL_DRAWING, "drawing machine operator"))
        self.assertFalse(occ.is_near_copy("en", METAL_DRAWING, "wire machine worker"))
        self.assertTrue(occ.is_near_copy("es", TECHNICAL_DIRECTOR, "directora técnica de escena"))

    def test_generic_titles(self):
        # 'driver' is an alternative label of 'hearse driver' alone, and a word of dozens of other labels.
        self.assertEqual(title_owners("en")["driver"], {HEARSE_DRIVER})
        self.assertGreater(len(occ.carriers("en", "driver")), 40)
        self.assertTrue(occ.is_generic("en", HEARSE_DRIVER, "driver"))
        self.assertFalse(occ.is_generic("en", HEARSE_DRIVER, "hearse driver"))
        self.assertFalse(occ.is_generic("en", METAL_DRAWING, "wire drawer"))
        # 'project director' stands in labels of other occupations, but each carries 'project manager' whole.
        self.assertEqual(title_owners("en")["project director"], {PROJECT_MANAGER})
        self.assertGreaterEqual(len(occ.carriers("en", "project director") - {PROJECT_MANAGER}), occ.GENERIC_MIN_OTHERS)
        self.assertFalse(occ.is_generic("en", PROJECT_MANAGER, "project director"))

    def test_close_room(self):
        self.assertEqual(occ.close_room(700, 1000, 1000), (200, 100))
        self.assertEqual(occ.close_room(800, 1000, 0), (200, 0))
        self.assertEqual(occ.close_room(700, 50, 1000), (50, 250))
        self.assertEqual(occ.close_room(700, 50, 10), (50, 10))

    def test_sentence_count(self):
        self.assertEqual(occ.sentence_count("They weld. They also cut, e.g. steel. Done."), 3)
        self.assertEqual(occ.sentence_count("Os diretores gerem a loja."), 1)

    def test_masking_rules(self):
        masked, why = occ.mask_description("en", TECHNICAL_DIRECTOR)
        self.assertIsNone(why)
        self.assertTrue(masked.startswith("These workers realise the artistic visions of the creators within technical constraints."))
        masked, _ = occ.mask_description("es", TECHNICAL_DIRECTOR)
        self.assertTrue(masked.startswith("Estos profesionales elaboran las visiones artísticas"))
        masked, _ = occ.mask_description("pt", TECHNICAL_DIRECTOR)
        self.assertTrue(masked.startswith("Estes profissionais realizam as visões artísticas"))

    def test_masking_finds_a_plural_label_word_written_in_the_singular(self):
        # The description writes 'Rail operation managers' for the label 'rail operations manager'.
        self.assertIn("Rail operation managers may work", esco.occupations("en")[RAIL_OPERATIONS_MANAGER]["description"])
        masked, why = occ.mask_description("en", RAIL_OPERATIONS_MANAGER)
        self.assertIsNone(why)
        self.assertTrue(masked.startswith("These workers are concerned with overseeing"))
        self.assertIn("These workers may work for rail operators", masked)
        self.assertNotIn("managers", masked.casefold())


class KnownFacts(unittest.TestCase):
    """Checked by hand against occupations_*.csv, ISCOGroups_*.csv and broaderRelationsOccPillar_en.csv."""

    def test_wire_drawer_is_a_metal_drawing_machine_operator(self):
        row = find("title-normalise", "en", "wire drawer")
        self.assertEqual(row["concepts"], [METAL_DRAWING])
        self.assertEqual(row["answer"], {
            "occupation": "metal drawing machine operator", "english": "metal drawing machine operator",
            "isco": "8121", "isco_title": "Metal processing plant operators",
        })

    def test_metal_drawing_machine_operator_in_three_languages(self):
        es = "operador de máquina perfiladora de metal/operadora de máquina perfiladora de metal"
        pt = "Operador de máquinas de trefilagem/Operadora de máquinas de trefilagem"
        self.assertEqual(find("title-pivot", "en", "metal drawing machine operator")["answer"], {"es": es, "pt": pt})
        self.assertEqual(find("title-pivot", "es", es)["answer"], {"english": "metal drawing machine operator"})
        self.assertEqual(find("title-pivot", "pt", pt)["answer"], {"english": "metal drawing machine operator"})

    def test_a_held_out_spanish_label_is_pivoted_from_one_gender_form(self):
        # 'pasta operator' (held out) is 'operario de fabricación de pasta/operaria de fabricación de pasta'.
        self.assertNotEqual(occ_split(PASTA_OPERATOR), TRAIN)
        self.assertEqual(pref("es", PASTA_OPERATOR), "operario de fabricación de pasta/operaria de fabricación de pasta")
        row = find("title-pivot", "es", "operario de fabricación de pasta")
        self.assertEqual((row["concepts"], row["answer"]), ([PASTA_OPERATOR], {"english": "pasta operator"}))
        for other in ("operaria de fabricación de pasta", pref("es", PASTA_OPERATOR)):
            self.assertTrue(absent("title-pivot", "es", other), other)

    def test_technical_director_sits_under_art_director_in_isco_2654(self):
        row = find("occupation-hierarchy", "en", "technical director")
        self.assertEqual(row["concepts"], sorted([TECHNICAL_DIRECTOR, ART_DIRECTOR]))
        self.assertEqual(row["answer"], {"broader": "art director", "isco_path": [
            {"code": "2", "title": "Professionals"},
            {"code": "26", "title": "Legal, social and cultural professionals"},
            {"code": "265", "title": "Creative and performing artists"},
            {"code": "2654", "title": "Film, stage and related directors and producers"},
        ]})
        row = find("occupation-hierarchy", "pt", "Diretor técnico/Diretora técnica")
        self.assertEqual(row["answer"]["broader"], "Diretor de arte/Diretora de arte")
        self.assertEqual(row["answer"]["isco_path"][3],
                         {"code": "2654", "title": "Encenadores, realizadores e directores e produtores similares"})
        row = find("occupation-hierarchy", "es", "director técnico/directora técnica")
        self.assertEqual(row["answer"]["isco_path"][0], {"code": "2", "title": "Profesionales científicos e intelectuales"})

    def test_occupation_directly_under_isco_has_no_broader_occupation(self):
        row = find("occupation-hierarchy", "en", "metal drawing machine operator")
        self.assertIsNone(row["answer"]["broader"])
        self.assertEqual(row["answer"]["isco_path"][3], {"code": "8121", "title": "Metal processing plant operators"})

    def test_art_director_is_ambiguous_so_it_is_no_single_answer_input(self):
        # 'art director' is also an alternative label of 'artistic director' (ISCO 1349).
        for task in ("occupation-hierarchy", "describe-occupation", "title-normalise"):
            self.assertTrue(absent(task, "en", "art director"), task)

    def test_political_advisor_names_two_occupations(self):
        row = find("title-candidates", "en", "political advisor")
        self.assertEqual(row["answer"], {"occupations": [
            {"occupation": "political affairs officer", "english": "political affairs officer", "isco": "2422"},
            {"occupation": "political campaign officer", "english": "political campaign officer", "isco": "2432"},
        ]})
        self.assertTrue(absent("title-normalise", "en", "political advisor"))

    def test_vidente_names_a_held_out_occupation_in_portuguese_only(self):
        # es 'vidente' is an alternative label of a train occupation; pt 'Vidente' is a held-out preferred label.
        (spanish,), (portuguese,) = title_owners("es")["vidente"], title_owners("pt")["vidente"]
        self.assertEqual((occ_split(spanish), pref("pt", portuguese)), (TRAIN, "Vidente"))
        self.assertNotEqual(occ_split(portuguese), TRAIN)
        for task in ("title-normalise", "title-pivot"):
            self.assertTrue(absent(task, "es", "vidente"), task)
        self.assertEqual(find("describe-occupation", "pt", "Vidente")["concepts"], [portuguese])

    def test_technical_director_description(self):
        row = find("describe-occupation", "en", "technical director")
        self.assertTrue(row["messages"][1]["content"].startswith(
            "Technical directors realise the artistic visions of the creators within technical constraints."))
        self.assertTrue(row["messages"][1]["content"].endswith("stage equipment and technical equipment."))


if __name__ == "__main__":
    unittest.main()
