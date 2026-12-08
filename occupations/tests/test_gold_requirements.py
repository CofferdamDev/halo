"""Tests for gold/requirements.py: the role-requirement and skill tasks.

Builds every task once in memory (nothing is written) and checks determinism,
the row format, the cleaning, the split of every row, input ambiguity,
eval/train overlap within a task and between the two role tasks, the caps,
the safety and the breadth of 'unrelated' pairs, the scoring records and a few
facts read by hand from the ESCO CSVs. The lookups used to check the module
are rebuilt here from lib.esco, not taken from the module.
"""
import json
import re
import unittest
from collections import Counter, defaultdict
from functools import lru_cache

from gold import requirements as R
from lib import esco
from lib.io import dumps
from lib.paths import LANGS
from lib.split import SPLITS, TRAIN, item_split, occupation_split, skill_split

OCCUPATION_TASKS = (R.ROLE, R.BUCKET, R.RELEVANCE)
LIST_TASKS = (R.ROLE, R.BUCKET, R.OCCUPATIONS)
JSON_TASKS = tuple(t for t in R.TASKS if t != R.DESCRIBE)
ROW_KEYS = {"id", "task", "lang", "split", "messages", "concepts", "source", "answer"}
UNCLEAN = re.compile(r"[​‌‍­﻿\\]|</?\w+>")
FORMAL_PORTUGUESE = re.compile(r"\b(Responda|Devolva|Indique|Enumere|Escreva|Apresente|Use|designaç\w+)\b")
BANDS = ((1, 3), (4, 10), (11, 30), (31, 100))

# Read by hand from occupations_en.csv, skills_*.csv and occupationSkillRelations_en.csv.
METAL_DRAWER = "http://data.europa.eu/esco/occupation/000e93a3-d956-4e45-aacb-f12c83fedf84"
HEAD_SOMMELIER = "http://data.europa.eu/esco/occupation/a20e4b15-a128-49b9-a06a-e790e3bd5c68"
BEER_INGREDIENTS = "http://data.europa.eu/esco/skill/fc9ebe74-22e8-49c9-8402-59afdabd3321"
HAIR = "http://data.europa.eu/esco/skill/c76d86b3-9860-4bc0-996d-cc724c669bcf"
METAL_DRAWER_ESSENTIAL_KNOWLEDGE = (  # label, occupations linked to it
    ("cold drawing processes", 1), ("dies", 16), ("quality and cycle time optimisation", 53),
    ("types of metal", 99), ("quality standards", 313),
)

ITEMS, REPORT = {}, {}


def setUpModule():
    items, report = R.build_items()
    ITEMS.update(items)
    REPORT.update(report)


def plain(text):
    return " ".join(re.sub(r"</?i>|[​‌‍­﻿]", "", text).split())


def is_occupation(uri):
    return "/occupation/" in uri


def occupations_of(row):
    return [c for c in row["concepts"] if is_occupation(c)]


def skills_of(row):
    return [c for c in row["concepts"] if not is_occupation(c)]


def occupation_names(lang):
    """casefolded label, or either half of an 'a/b' label -> occupations it names."""
    names = defaultdict(set)
    for uri, row in esco.occupations(lang).items():
        for label in [esco.pref(row)] + esco.other_labels(row):
            for form in [label] + label.split("/"):
                names[plain(form).casefold()].add(uri)
    return names


def skill_labels(lang, uri):
    row = esco.skills(lang)[uri]
    return [plain(label) for label in [esco.pref(row)] + esco.other_labels(row)]


def skill_names(lang):
    names = defaultdict(set)
    for uri in esco.skills(lang):
        for label in skill_labels(lang, uri):
            names[label.casefold()].add(uri)
    return names


@lru_cache(maxsize=None)
def typed_links():
    """(occupation, skill) -> relation, without the untyped DigComp rows."""
    by_occ, _ = esco.relations()
    return {(occ, s): rel for occ, rows in by_occ.items() for s, rel, kind in rows if kind}


@lru_cache(maxsize=None)
def breadth_of():
    """skill -> number of occupations linked to it."""
    return Counter(skill for _, skill in typed_links())


def band(skill):
    return next(f"{low}-{high}" for low, high in BANDS if low <= breadth_of()[skill] <= high)


@lru_cache(maxsize=None)
def relatives(occ):
    """An occupation with its broader and narrower ESCO occupations."""
    parent = esco.occupation_parent()
    out, up = {occ}, occ
    while up in parent:
        up = parent[up]
        out.add(up)
    for other in parent:
        chain, up = [other], other
        while up in parent:
            up = parent[up]
            chain.append(up)
        if occ in chain:
            out.update(chain[:chain.index(occ)])
    return out


def stem_set(text):
    return {w[:5] for w in re.findall(r"[^\W\d_]+", text.casefold()) if len(w) >= 4}


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def stands_in(phrase, text):
    """True when the words of `phrase` stand together in `text`."""
    return bool(phrase) and " " + " ".join(phrase) + " " in " " + " ".join(text) + " "


class Determinism(unittest.TestCase):
    def test_two_builds_are_identical(self):
        items, report = R.build_items()
        self.assertEqual(json.dumps(items, ensure_ascii=False), json.dumps(ITEMS, ensure_ascii=False))
        self.assertEqual(json.dumps(report), json.dumps(REPORT))


class RowFormat(unittest.TestCase):
    def test_every_task_is_built_in_every_language(self):
        self.assertEqual(set(ITEMS), set(R.TASKS))
        for task, items in ITEMS.items():
            seen = {(i.row["lang"], i.row["split"]) for i in items}
            for lang in LANGS:
                self.assertIn((lang, TRAIN), seen, task)
                self.assertIn((lang, "eval_b"), seen, task)

    def test_rows_have_the_shared_shape(self):
        for task, items in ITEMS.items():
            ids = Counter(i.row["id"] for i in items)
            self.assertEqual(max(ids.values()), 1, task)
            for item in items:
                row = item.row
                self.assertEqual(set(row), ROW_KEYS)
                self.assertEqual((row["task"], row["source"]), (task, "esco-1.2.1"))
                self.assertIn(row["lang"], LANGS)
                self.assertIn(row["split"], SPLITS)
                self.assertRegex(row["id"], r"^[0-9a-f]{16}$")
                self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
                self.assertEqual(row["concepts"], sorted(set(row["concepts"])))
                self.assertTrue(row["concepts"])

    def test_json_targets_are_the_canonical_text_of_the_answer(self):
        for task in JSON_TASKS:
            for item in ITEMS[task]:
                self.assertEqual(item.row["messages"][1]["content"], dumps(item.row["answer"]))

    def test_descriptions_are_plain_prose(self):
        for item in ITEMS[R.DESCRIBE]:
            text = item.row["answer"]
            self.assertEqual(item.row["messages"][1]["content"], text)
            self.assertTrue(text)
            self.assertNotRegex(text, r"[<>\n]")

    def test_no_invisible_character_backslash_or_tag(self):
        for items in ITEMS.values():
            for item in items:
                for message in item.row["messages"]:
                    self.assertIsNone(UNCLEAN.search(message["content"]), item.row["id"])

    def test_prompts_are_filled_and_name_the_answer_keys(self):
        for task, items in ITEMS.items():
            for item in items:
                user = item.row["messages"][0]["content"]
                self.assertIsNone(R.PLACEHOLDER.search(user), user)
                if task in JSON_TASKS:
                    for key in item.row["answer"]:
                        self.assertIn(f'"{key}"', user)

    def test_input_keys_are_the_text_shown(self):
        for items in ITEMS.values():
            for item in items:
                user = item.row["messages"][0]["content"].casefold()
                self.assertEqual(item.key[0], item.row["lang"])
                self.assertIn(item.key[1], user)


class Templates(unittest.TestCase):
    def test_six_asks_and_six_formats_per_task_and_language(self):
        for task in R.TASKS:
            for lang in LANGS:
                asks, formats = R.ASKS[task][lang], R.FORMATS[task][lang]
                self.assertGreaterEqual(len(set(asks)), 6, (task, lang))
                self.assertGreaterEqual(len(set(formats)), 6, (task, lang))

    def test_languages_do_not_share_wordings(self):
        for task in R.TASKS:
            texts = [t for lang in LANGS for t in R.ASKS[task][lang] + R.FORMATS[task][lang]]
            self.assertEqual(len(texts), len(set(texts)), task)

    def test_every_ask_is_used(self):
        for task, items in ITEMS.items():
            for lang in LANGS:
                heads = {i.row["messages"][0]["content"][:12] for i in items if i.row["lang"] == lang}
                self.assertGreaterEqual(len(heads), 6, (task, lang))

    def test_every_format_is_used(self):
        for task, items in ITEMS.items():
            for lang in LANGS:
                prompts = [i.row["messages"][0]["content"] for i in items if i.row["lang"] == lang]
                for wording in R.FORMATS[task][lang]:
                    fixed = max(R.PLACEHOLDER.split(wording)[::2], key=len)
                    self.assertTrue(any(fixed in p for p in prompts), (task, lang, fixed))

    def test_register_and_terms_match_the_occupation_tasks(self):
        for task in R.TASKS:
            for wording in R.ASKS[task]["pt"] + R.FORMATS[task]["pt"]:
                self.assertIsNone(FORMAL_PORTUGUESE.search(wording), wording)
            for wording in R.ASKS[task]["es"] + R.FORMATS[task]["es"]:
                self.assertNotIn("etiqueta", wording)


class Splits(unittest.TestCase):
    def test_split_is_item_split_of_the_concepts(self):
        for items in ITEMS.values():
            for item in items:
                row = item.row
                self.assertEqual(row["split"], item_split(occupations_of(row), skills_of(row)), row["id"])

    def test_train_rows_name_no_held_out_concept(self):
        occ, sk = occupation_split(), skill_split()
        for items in ITEMS.values():
            for item in items:
                if item.row["split"] == TRAIN:
                    self.assertTrue(all(occ[o] == TRAIN for o in occupations_of(item.row)))
                    self.assertTrue(all(sk[s] == "train" for s in skills_of(item.row)))

    def test_no_eval_input_is_a_train_input(self):
        for task, items in ITEMS.items():
            train = {i.key for i in items if i.row["split"] == TRAIN}
            held = {i.key for i in items if i.row["split"] != TRAIN}
            self.assertFalse(train & held, task)

    def test_concepts_are_exactly_what_the_row_names(self):
        for lang in LANGS:
            label = {u: plain(esco.pref(r)) for u, r in esco.skills(lang).items()}
            title = {u: plain(esco.pref(r)) for u, r in esco.occupations(lang).items()}
            for item in ITEMS[R.ROLE] + ITEMS[R.BUCKET]:
                if item.row["lang"] == lang:
                    named = {x for found in item.row["answer"].values() for x in found}
                    self.assertEqual(named, {label[s] for s in skills_of(item.row)})
            for item in ITEMS[R.OCCUPATIONS]:
                if item.row["lang"] == lang:
                    listed = {title[o] for o in occupations_of(item.row)}
                    self.assertEqual(set(item.row["answer"]["occupations"]), listed)


class Ambiguity(unittest.TestCase):
    def test_a_title_names_one_occupation(self):
        for lang in LANGS:
            names = occupation_names(lang)
            for task in OCCUPATION_TASKS:
                for item in ITEMS[task]:
                    if item.row["lang"] == lang:
                        self.assertEqual(names[item.key[1]], set(occupations_of(item.row)), item.key)

    def test_a_skill_input_names_one_skill(self):
        position = {R.RELEVANCE: 2, R.NORMALISE: 1, R.OCCUPATIONS: 1, R.DESCRIBE: 1}
        for lang in LANGS:
            names = skill_names(lang)
            for task, at in position.items():
                for item in ITEMS[task]:
                    if item.row["lang"] == lang:
                        self.assertEqual(names[item.key[at]], set(skills_of(item.row)), item.key)

    def test_a_masked_description_belongs_to_one_skill(self):
        seen = Counter(i.key for i in ITEMS[R.FROM_DESCRIPTION])
        self.assertEqual(max(seen.values()), 1)


class Requirements(unittest.TestCase):
    def test_lists_are_capped_and_most_distinctive_first(self):
        links, spread = typed_links(), breadth_of()
        for lang in LANGS:
            label = {u: plain(esco.pref(r)) for u, r in esco.skills(lang).items()}
            for item in ITEMS[R.ROLE] + ITEMS[R.BUCKET]:
                if item.row["lang"] != lang:
                    continue
                occ, listed = occupations_of(item.row)[0], skills_of(item.row)
                for key, found in item.row["answer"].items():
                    self.assertLessEqual(len(found), R.BUCKET_CAP[key])
                    relation = key.split("_")[0]
                    counts = [min(spread[u] for u in listed if label[u] == x and links[(occ, u)] == relation)
                              for x in found]
                    self.assertEqual(counts, sorted(counts), item.row["id"])

    def test_lists_hold_the_right_relation_and_type(self):
        links, kind = typed_links(), {u: r["skillType"] for u, r in esco.skills("en").items()}
        wanted = {"skills": "skill/competence", "knowledge": "knowledge"}
        for item in ITEMS[R.ROLE] + ITEMS[R.BUCKET]:
            if item.row["lang"] != "en":
                continue
            occ = occupations_of(item.row)[0]
            label = {plain(esco.skills("en")[s]["preferredLabel"]): s for s in skills_of(item.row)}
            for key, found in item.row["answer"].items():
                relation, what = key.split("_")
                for x in found:
                    self.assertEqual(links[(occ, label[x])], relation)
                    self.assertEqual(kind[label[x]], wanted[what])

    def test_role_rows_carry_all_four_lists_and_bucket_rows_one(self):
        keys = [key for key, _, _ in R.BUCKETS]
        for item in ITEMS[R.ROLE]:
            self.assertEqual(list(item.row["answer"]), keys)
        for item in ITEMS[R.BUCKET]:
            self.assertEqual(len(item.row["answer"]), 1)
            self.assertTrue(next(iter(item.row["answer"].values())))

    def test_eval_rows_use_the_preferred_label(self):
        for lang in LANGS:
            title = {u: plain(esco.pref(r)).casefold() for u, r in esco.occupations(lang).items()}
            for task in OCCUPATION_TASKS:
                for item in ITEMS[task]:
                    if item.row["lang"] == lang and item.row["split"] != TRAIN:
                        self.assertEqual(item.key[1], title[occupations_of(item.row)[0]])

    def test_one_role_row_per_occupation_and_language(self):
        seen = Counter((i.row["lang"], occupations_of(i.row)[0]) for i in ITEMS[R.ROLE])
        self.assertEqual(max(seen.values()), 1)

    def test_role_eval_rows_are_about_held_out_occupations(self):
        held = [i for i in ITEMS[R.ROLE] if i.row["split"] != TRAIN]
        self.assertTrue(held)
        for item in held:
            self.assertNotEqual(occupation_split()[occupations_of(item.row)[0]], TRAIN, item.row["id"])

    def test_no_eval_list_of_a_train_occupation_is_taught_by_a_train_row(self):
        taught = defaultdict(set)
        both = ITEMS[R.ROLE] + ITEMS[R.BUCKET]
        for item in both:
            if item.row["split"] == TRAIN:
                for key, found in item.row["answer"].items():
                    taught[(item.row["lang"], occupations_of(item.row)[0], key)].update(found)
        checked = 0
        for item in both:
            occ = occupations_of(item.row)[0]
            if item.row["split"] != TRAIN and occupation_split()[occ] == TRAIN:
                checked += 1
                for key, found in item.row["answer"].items():
                    self.assertFalse(set(found) & taught[(item.row["lang"], occ, key)], item.row["id"])
        self.assertGreater(checked, 100)


class Relevance(unittest.TestCase):
    def test_classes_follow_esco(self):
        links = typed_links()
        for item in ITEMS[R.RELEVANCE]:
            pair = (occupations_of(item.row)[0], skills_of(item.row)[0])
            self.assertEqual(item.row["answer"]["relation"], links.get(pair, "unrelated"))

    def test_every_skill_is_linked_to_at_most_100_occupations(self):
        for item in ITEMS[R.RELEVANCE]:
            self.assertTrue(1 <= breadth_of()[skills_of(item.row)[0]] <= 100, item.row["id"])

    def test_unrelated_skills_are_safe(self):
        """Narrow ones are the speciality of one sibling, wide ones foreign to the sub-major group."""
        links, group = typed_links(), {u: r["iscoGroup"] for u, r in esco.occupations("en").items()}
        linked, users = defaultdict(set), defaultdict(dict)
        for (occ, skill), relation in links.items():
            linked[occ].add(skill)
            users[skill][occ] = relation
        pairs = {(occupations_of(i.row)[0], skills_of(i.row)[0]) for i in ITEMS[R.RELEVANCE]
                 if i.row["answer"]["relation"] == "unrelated"}
        self.assertGreater(len(pairs), 5000)
        for occ, skill in pairs:
            self.assertFalse(any(skill in linked[o] for o in relatives(occ)), (occ, skill))
            nearby = {o: rel for o, rel in users[skill].items() if group[o][:2] == group[occ][:2]}
            if breadth_of()[skill] <= 30:
                self.assertEqual(list(nearby.values()), ["essential"], (occ, skill))
                self.assertEqual(group[next(iter(nearby))][:3], group[occ][:3], (occ, skill))
            else:
                self.assertFalse(nearby, (occ, skill))

    def test_quota_per_occupation(self):
        seen = Counter((i.row["lang"], occupations_of(i.row)[0], i.row["answer"]["relation"])
                       for i in ITEMS[R.RELEVANCE])
        for (_, _, relation), n in seen.items():
            self.assertLessEqual(n, R.RELEVANCE_QUOTA[relation])

    def test_classes_are_roughly_40_30_30(self):
        for lang in LANGS:
            for split in SPLITS:
                counts = REPORT["skill_relevance_classes"][lang][split]
                total = sum(counts.values())
                self.assertTrue(0.35 <= counts["essential"] / total <= 0.47, (lang, split, counts))
                self.assertTrue(0.22 <= counts["optional"] / total <= 0.35, (lang, split, counts))
                self.assertTrue(0.22 <= counts["unrelated"] / total <= 0.38, (lang, split, counts))

    def test_breadth_of_the_skill_does_not_give_the_class_away(self):
        counts = defaultdict(Counter)
        for item in ITEMS[R.RELEVANCE]:
            where = (item.row["split"] == TRAIN, band(skills_of(item.row)[0]))
            counts[where][item.row["answer"]["relation"]] += 1
            self.assertEqual(item.scoring["breadth"], where[1])
        self.assertEqual(len(counts), 2 * len(BANDS))
        for where, classes in counts.items():
            share = classes["unrelated"] / sum(classes.values())
            self.assertTrue(0.24 <= share <= 0.38, (where, dict(classes)))


class SkillTasks(unittest.TestCase):
    def test_normalise_answers_are_the_esco_record(self):
        english = esco.skills("en")
        seen = Counter()
        for item in ITEMS[R.NORMALISE]:
            row, uri = item.row, skills_of(item.row)[0]
            record = esco.skills(row["lang"])[uri]
            raw = {plain(x).casefold() for x in esco.other_labels(record)}
            self.assertIn(item.key[1], raw)
            self.assertEqual(row["answer"], {
                "skill": plain(esco.pref(record)), "english": plain(esco.pref(english[uri])),
                "type": R.KIND[record["skillType"]], "reuse": record["reuseLevel"]})
            self.assertNotEqual(item.key[1], row["answer"]["skill"].casefold())
            seen[(row["lang"], uri)] += 1
        for (lang, _), n in seen.items():
            self.assertLessEqual(n, R.NORMALISE_PER_SKILL[lang])

    def test_few_normalise_phrases_only_inflect_the_label(self):
        for lang in LANGS:
            rows = [i for i in ITEMS[R.NORMALISE] if i.row["lang"] == lang]
            same = sum(1 for i in rows if stem_set(i.key[1]) == stem_set(i.row["answer"]["skill"]))
            self.assertLessEqual(same / len(rows), 0.12, lang)

    def test_occupation_lists_are_whole_essential_and_in_range(self):
        links = typed_links()
        needed_in, reuse = defaultdict(set), {u: r["reuseLevel"] for u, r in esco.skills("en").items()}
        for (occ, skill), relation in links.items():
            if relation == "essential":
                needed_in[skill].add(occ)
        for item in ITEMS[R.OCCUPATIONS]:
            skill, listed = skills_of(item.row)[0], occupations_of(item.row)
            self.assertTrue(2 <= len(listed) <= 8, item.row["id"])
            self.assertEqual(set(listed), needed_in[skill], item.row["id"])
            self.assertIn(reuse[skill], ("sector-specific", "occupation-specific"))

    def test_masked_descriptions_hide_every_label_of_the_skill(self):
        for item in ITEMS[R.FROM_DESCRIPTION]:
            text, uri = item.key[1], skills_of(item.row)[0]
            label = re.escape(item.row["answer"]["skill"])
            self.assertIsNone(re.search(r"(?<!\w)" + label, text, re.IGNORECASE), item.key)
            for name in skill_labels(item.row["lang"], uri):
                self.assertFalse(stands_in(words(name), words(text)), (name, text))

    def test_masked_descriptions_say_enough(self):
        for item in ITEMS[R.FROM_DESCRIPTION]:
            left = [w for w in item.key[1].split() if R.MASK not in w]
            self.assertGreaterEqual(len(left), 8)
            if item.key[1].startswith(R.MASK):
                self.assertGreaterEqual(len(left), 15, item.key)

    def test_mask_label(self):
        self.assertEqual(R.mask_label("Human hair, its composition.", "hair"), "Human ____, its composition.")
        self.assertEqual(R.mask_label("Repair of chairs.", "hair"), "Repair of chairs.")
        self.assertIsNone(R.mask_label("Kinds of hairs.", "hair"))

    def test_has_phrase_ignores_plural_endings_and_hyphens(self):
        text = R.tokens("Operate cable propelled systems and gondolas.")
        self.assertTrue(R.has_phrase(text, R.tokens("cable-propelled system")))
        self.assertTrue(R.has_phrase(text, R.tokens("gondola")))
        self.assertFalse(R.has_phrase(text, R.tokens("propelled cable")))
        self.assertFalse(R.has_phrase(text, []))

    def test_clean_and_prose(self):
        self.assertEqual(R.clean("​public  relations <i>consultant</i>﻿"), "public relations consultant")
        self.assertEqual(R.prose("A plain​ sentence."), "A plain sentence.")
        self.assertIsNone(R.prose('Dances such as \\street dance\\".'))
        self.assertIsNone(R.prose("One line\nand another"))

    def test_gender_forms(self):
        self.assertEqual(R.gender_forms("director técnico/directora técnica"), ["director técnico", "directora técnica"])
        self.assertEqual(R.gender_forms("copy editor/fact checker"), [])
        self.assertEqual(R.gender_forms("comprador/compradora de café verde"), [])
        self.assertEqual(R.gender_forms("fisioterapeuta"), [])


class Scoring(unittest.TestCase):
    """The records written beside the rows for a scorer."""

    def test_only_eval_rows_and_every_one_that_needs_it(self):
        records = list(R.scoring_rows(ITEMS))
        ids = Counter(r["id"] for r in records)
        self.assertEqual(max(ids.values()), 1)
        self.assertFalse(any(r["split"] == TRAIN for r in records))
        for task in LIST_TASKS + (R.RELEVANCE, R.FROM_DESCRIPTION):
            held = {i.row["id"] for i in ITEMS[task] if i.row["split"] != TRAIN}
            self.assertEqual(held, {r["id"] for r in records if r["task"] == task}, task)

    def test_whole_requirement_lists_extend_the_answer(self):
        sk = skill_split()
        for lang in LANGS:
            label = {u: plain(esco.pref(r)) for u, r in esco.skills(lang).items()}
            held_labels = {label[u] for u in label if sk[u] == "eval"}
            seen_labels = {label[u] for u in label if sk[u] == "train"}
            for item in ITEMS[R.ROLE] + ITEMS[R.BUCKET]:
                row = item.row
                if row["lang"] != lang or row["split"] == TRAIN:
                    continue
                for key, found in row["answer"].items():
                    full, held = item.scoring["full"][key], set(item.scoring["held_out"][key])
                    self.assertEqual(full[:len(found)], found, row["id"])
                    self.assertTrue(held <= set(full) & held_labels, row["id"])
                    self.assertTrue(set(full) - held <= seen_labels, row["id"])

    def test_optional_occupations_of_a_skill(self):
        links, occ = typed_links(), occupation_split()
        optional_in = defaultdict(set)
        for (occupation, skill), relation in links.items():
            if relation == "optional":
                optional_in[skill].add(occupation)
        for item in ITEMS[R.OCCUPATIONS]:
            row = item.row
            title = {u: plain(esco.pref(r)) for u, r in esco.occupations(row["lang"]).items()}
            skill = skills_of(row)[0]
            self.assertEqual(set(item.scoring["optional"]), {title[o] for o in optional_in[skill]})
            self.assertEqual(set(item.scoring["held_out"]), {title[o] for o in occupations_of(row) if occ[o] != TRAIN})

    def test_label_words_left(self):
        self.assertEqual(R.label_words_left("hair", "Human ____, its composition."), "none")
        self.assertEqual(R.label_words_left("manage budgets", "Plan and monitor the budget of a team."), "some")
        self.assertEqual(R.label_words_left("manage budgets", "Managing budgets and reporting on them."), "all")
        bands = REPORT["skill_from_description_label_words_left"]
        self.assertEqual(sum(bands[TRAIN].values()), sum(1 for i in ITEMS[R.FROM_DESCRIPTION] if i.row["split"] == TRAIN))


class DigComp(unittest.TestCase):
    def test_the_headings_are_excluded_and_counted(self):
        headings = {u for u, r in esco.skills("en").items() if not r["skillType"]}
        self.assertEqual(len(headings), 5)
        for items in ITEMS.values():
            for item in items:
                self.assertFalse(headings & set(item.row["concepts"]))
        self.assertEqual(REPORT["source"]["digcomp_heading_skills_excluded"], 5)
        self.assertEqual(REPORT["source"]["digcomp_heading_relation_rows_excluded"], {"essential": 39, "optional": 20})


class KnownFacts(unittest.TestCase):
    """Facts read by hand from the ESCO CSVs."""

    def rows(self, task, lang, concept):
        return [i.row for i in ITEMS[task] if i.row["lang"] == lang and concept in i.row["concepts"]]

    def test_metal_drawing_machine_operator_essential_knowledge(self):
        uri = {esco.pref(r): u for u, r in esco.skills("en").items()}
        self.assertEqual(skill_split()[uri["dies"]], "eval")
        expected = [x for x, _ in METAL_DRAWER_ESSENTIAL_KNOWLEDGE if skill_split()[uri[x]] == "train"]
        self.assertEqual(expected, ["cold drawing processes", "quality and cycle time optimisation",
                                    "types of metal", "quality standards"])
        full = self.rows(R.ROLE, "en", METAL_DRAWER)
        self.assertEqual([(r["split"], r["answer"]["essential_knowledge"]) for r in full], [(TRAIN, expected)])
        one = [r for r in self.rows(R.BUCKET, "en", METAL_DRAWER) if "essential_knowledge" in r["answer"]]
        self.assertEqual([r["answer"] for r in one], [{"essential_knowledge": expected}])

    def test_the_same_occupation_in_spanish_and_portuguese(self):
        first = {"es": "procesos de estirado en frío", "pt": "processos de estiragem a frio"}
        title = {"es": "operador de máquina perfiladora de metal/operadora de máquina perfiladora de metal",
                 "pt": "Operador de máquinas de trefilagem/Operadora de máquinas de trefilagem"}
        for lang in ("es", "pt"):
            rows = self.rows(R.ROLE, lang, METAL_DRAWER)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["answer"]["essential_knowledge"][0], first[lang])
            shown = [r["messages"][0]["content"] for r in rows + self.rows(R.BUCKET, lang, METAL_DRAWER)]
            self.assertTrue(any(title[lang] in text or title[lang].split("/")[0] in text for text in shown))

    def test_alternative_label_normalises_to_its_skill(self):
        rows = [i.row for i in ITEMS[R.NORMALISE] if i.key == ("en", "analyse available services")]
        self.assertEqual([r["answer"] for r in rows], [{
            "skill": "identify available services", "english": "identify available services",
            "type": "skill", "reuse": "cross-sector"}])

    def test_occupations_that_need_a_skill(self):
        found = {i.key[1]: i for i in ITEMS[R.OCCUPATIONS] if i.row["lang"] == "en"}
        self.assertNotIn("liaise with typists", found)  # essential to one occupation only
        self.assertEqual(found["maintain personal hygiene standards when cleaning"].row["answer"]["occupations"], [
            "laundromat attendant", "window cleaner", "drapery and carpet cleaner", "domestic cleaner",
            "spa attendant", "building cleaner", "street sweeper"])
        laundry = found["wash the laundry"]
        self.assertEqual(set(laundry.row["answer"]["occupations"]), {
            "home care aide", "domestic housekeeper", "domestic cleaner", "companion", "laundromat attendant"})
        self.assertEqual(laundry.scoring["optional"], ["linen room attendant"])

    def test_a_sibling_speciality_is_unrelated(self):
        """Essential to the beer sommelier (5131.2.2.1) and to no other occupation of ISCO 51."""
        rows = [r for r in self.rows(R.RELEVANCE, "en", HEAD_SOMMELIER) if BEER_INGREDIENTS in r["concepts"]]
        self.assertEqual([r["answer"] for r in rows], [{"relation": "unrelated"}])
        self.assertIn("ingredients for beer production", rows[0]["messages"][0]["content"])

    def test_description_of_hair_is_masked(self):
        rows = self.rows(R.FROM_DESCRIPTION, "en", HAIR)
        self.assertEqual([r["answer"] for r in rows], [{"skill": "hair", "type": "knowledge"}])
        masked = "Human ____, its composition and interaction with various chemicals, environment factors and health issues."
        self.assertIn(masked, rows[0]["messages"][0]["content"])
        described = self.rows(R.DESCRIBE, "en", HAIR)
        self.assertEqual(described[0]["answer"], masked.replace("____", "hair"))


if __name__ == "__main__":
    unittest.main()
