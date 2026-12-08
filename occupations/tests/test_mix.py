"""Tests for mix/build.py and mix/caps.py.

The first part runs the selection, the prompt reader and the checks on
made-up rows and needs no source data: the caps hold, a cap takes round-robin
over the concepts, the choice is the same whatever the order of its input,
classes come out balanced, plain rows go before copies, new rows before
repeats, no concept gives more than its ceiling, the held-out wording and the
inputs that would teach two answers (a hyphen or a space apart) are left out,
and every safety check stops the build. A whole build runs in a temporary
folder on made-up gold files, with the split lookup replaced by a stub, and
--check compares a build with a folder without writing.

The second part reads the mix under out/mix/gold-v1 and skips when it is not
built: the counts and hashes are the manifest's, the two files hold the same
conversations line by line, every row is a gold train row within its cap, no
row has the held-out wording, nothing of an eval file is in it, the numbers
the manifest gives the trainer are those of the rows, the answer priors are
counted again from the gold answers, a fresh build gives the same bytes, and
the numbers that mix/caps.py and the README's "Training mix" state are the
manifest's. The six US requirement tasks are in it under their own rule: no
row of them names a code whose requirements are held out (the 'seen' codes
that the title tasks train on among them), and no row of any task states a
task statement or a software name that an eval row of the six asks for.
"""
import contextlib
import hashlib
import io
import json
import math
import re
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

from gold import occupations as occupations_gold
from gold import requirements as requirements_gold
from gold import us_requirements as us_req_gold
from gold import us_titles as us_gold
from lib.io import dumps, example
from lib.paths import OUT, PROJECT, esco_csv
from mix import build as mix
from mix import caps as caps_module
from mix.caps import (ALL, BANDED, BATCH_SIZES, CAPS, CONCEPT, EVIDENCE_IN_PROMPT, HELD_WORDING,
                      LENGTH_BOUND_CHARS_PER_TOKEN, MAX_SEQUENCE_TOKENS, MIX_NAME, NOVEL, NOVEL_FIRST, PER_CONCEPT,
                      RESERVED, SHARED_TITLES, STRATA)

BASE = "http://data.europa.eu/esco/occupation/"
SKILL = "http://data.europa.eu/esco/skill/"
MIX_DIR = OUT / "mix" / MIX_NAME
GOLD_DIR = OUT / "gold"
REQ_TASKS = us_req_gold.TASKS
STATEMENT_TASKS = (us_req_gold.T_CHOICE, us_req_gold.T_FROM_TASKS, us_req_gold.T_TASKS)
# Made-up text for every slot of the six requirement tasks' wordings.
REQ_SLOTS = {"input": "Welders", "n": "4", "options": "a) one\nb) two", "occupation": "Tool Makers",
             "general": "Word; Excel", "ask": "Which zone?", "classes": "2 = little\n3 = some",
             "key": "job_zone", "value": "<a number>"}


def requirement_row(task, wording, split="train", concepts=("11-1011.00",), answer=None, **slots):
    """A row of one of the six US requirement tasks in the gold format, written with a real wording."""
    user = us_req_gold.fill(us_req_gold.TEMPLATES[task][wording], **dict(REQ_SLOTS, **slots))
    return example(task, "en", split, user, answer or {"choice": "a"}, list(concepts), "onet-31.0")


def cand(i, concept, stratum="", tier=0, lang="en", wording="0"):
    return mix.Candidate("row%04d" % i, lang, concept, stratum, tier, wording, None)


def grid(concepts, per_concept, **more):
    """`per_concept` rows for each of `concepts` concepts."""
    return [cand(c * 100 + k, "c%02d" % c, **more) for c in range(concepts) for k in range(per_concept)]


def per_concept(taken):
    return Counter(c.concept for c in taken)


def normalise_row(title, label, uri, split="train", lang="en", wording=None):
    """A title-normalise row in the gold format, written with a real wording.

    Unless `wording` names one, the wording is one of the five the mix trains
    on (0 to 4, by the length of the title), never the held-out one.
    """
    templates = occupations_gold.TEMPLATES["title-normalise"][lang]
    user = templates[len(title) % 5 if wording is None else wording].replace("{title}", title)
    answer = {"occupation": label, "english": label, "isco": "2166", "isco_title": "Graphic and multimedia designers"}
    return example("title-normalise", lang, split, user, answer, [BASE + uri], "esco-1.2.1")


def no_held(ids=(), users=(), folded=(), codes=(), keys=None):
    return mix.Held(set(ids), {mix.digest(u) for u in users}, {mix.digest(mix.fold_punctuation(u)) for u in folded},
                    set(codes), 1, keys or {}, {})


def all_train(concept):
    return None


class EvenSplit(unittest.TestCase):
    def test_even_and_exact(self):
        self.assertEqual(mix.even_split(9, {"a": 10, "b": 10, "c": 10}), {"a": 3, "b": 3, "c": 3})

    def test_a_short_cell_leaves_the_rest_to_the_others(self):
        self.assertEqual(mix.even_split(12, {"a": 1, "b": 10, "c": 10, "d": 10}), {"a": 1, "b": 4, "c": 4, "d": 3})

    def test_never_more_than_exists(self):
        self.assertEqual(mix.even_split(100, {"a": 2, "b": 5}), {"a": 2, "b": 5})
        self.assertEqual(mix.even_split(0, {"a": 2}), {"a": 0})

    def test_remainder_goes_to_the_first_keys(self):
        self.assertEqual(mix.even_split(5, {"b": 9, "a": 9, "c": 9}), {"a": 2, "b": 2, "c": 1})

    def test_sum_is_the_cap_or_everything(self):
        for total in range(0, 40):
            available = {"a": 3, "b": 0, "c": 11, "d": 7}
            self.assertEqual(sum(mix.even_split(total, available).values()), min(total, 21))


class Quotas(unittest.TestCase):
    counts = {"en": {"x": 50, "y": 10}, "es": {"x": 20, "y": 20}}

    def test_all_takes_everything(self):
        self.assertEqual(mix.quotas(ALL, self.counts), self.counts)

    def test_per_language_cap_larger_than_what_exists(self):
        self.assertEqual(mix.quotas({"en": 30, "es": 1000}, self.counts),
                         {"en": {"x": 20, "y": 10}, "es": {"x": 20, "y": 20}})

    def test_a_language_without_a_number_is_an_error(self):
        with self.assertRaises(mix.MixError):
            mix.quotas({"en": 30}, self.counts)

    def test_total_is_spread_over_languages_then_strata(self):
        self.assertEqual(mix.quotas(40, self.counts), {"en": {"x": 10, "y": 10}, "es": {"x": 10, "y": 10}})
        self.assertEqual(mix.quotas(90, self.counts), {"en": {"x": 40, "y": 10}, "es": {"x": 20, "y": 20}})


class Select(unittest.TestCase):
    def test_cap_respected(self):
        for n in (0, 1, 7, 30, 50, 80):
            self.assertEqual(len(mix.select(grid(10, 5), {"": n}, "t|en")), min(n, 50))

    def test_no_row_twice(self):
        taken = mix.select(grid(10, 5), {"": 37}, "t|en")
        self.assertEqual(len({c.id for c in taken}), 37)

    def test_every_concept_once_before_any_twice(self):
        self.assertEqual(set(per_concept(mix.select(grid(10, 5), {"": 6}, "t|en")).values()), {1})
        self.assertEqual(len(per_concept(mix.select(grid(10, 5), {"": 10}, "t|en"))), 10)
        self.assertEqual(sorted(per_concept(mix.select(grid(10, 5), {"": 15}, "t|en")).values()), [1] * 5 + [2] * 5)
        self.assertEqual(set(per_concept(mix.select(grid(10, 5), {"": 23}, "t|en")).values()), {2, 3})

    def test_concepts_of_unequal_size(self):
        rows = [cand(i, "big") for i in range(20)] + [cand(100 + i, "small%d" % i) for i in range(5)]
        counts = per_concept(mix.select(rows, {"": 9}, "t|en"))
        self.assertEqual(counts["big"], 4)
        self.assertEqual(len(counts), 6)

    def test_same_choice_whatever_the_input_order(self):
        rows = grid(12, 4)
        first = [c.id for c in mix.select(rows, {"": 20}, "t|en")]
        self.assertEqual(first, [c.id for c in mix.select(rows[::-1], {"": 20}, "t|en")])
        self.assertEqual(first, [c.id for c in mix.select(sorted(rows, key=lambda c: mix.rank(c.id)), {"": 20}, "t|en")])

    def test_another_salt_chooses_other_rows(self):
        rows = grid(40, 3)
        self.assertNotEqual({c.id for c in mix.select(rows, {"": 20}, "t|en")},
                            {c.id for c in mix.select(rows, {"": 20}, "t|es")})

    def test_plain_rows_go_first(self):
        rows = []
        for c in range(8):
            rows += [cand(c * 10, "c%d" % c, tier=2), cand(c * 10 + 1, "c%d" % c, tier=0), cand(c * 10 + 2, "c%d" % c, tier=1)]
        self.assertEqual({c.tier for c in mix.select(rows, {"": 8}, "t|en")}, {0})
        self.assertEqual(Counter(c.tier for c in mix.select(rows, {"": 16}, "t|en")), {0: 8, 1: 8})
        self.assertEqual(Counter(c.tier for c in mix.select(rows, {"": 20}, "t|en")), {0: 8, 1: 8, 2: 4})

    def test_a_copy_is_still_taken_from_a_concept_with_nothing_else(self):
        rows = [cand(1, "only-copies", tier=2), cand(2, "rich", tier=0), cand(3, "rich", tier=0)]
        self.assertEqual(per_concept(mix.select(rows, {"": 2}, "t|en")), {"only-copies": 1, "rich": 1})

    def test_classes_balanced_and_concepts_covered(self):
        rows = []
        for c in range(30):
            rows += [cand(c * 10 + k, "c%02d" % c, stratum=s) for k, s in
                     enumerate(["essential"] * 4 + ["optional"] * 3 + ["unrelated"] * 3)]
        taken = mix.select(rows, {"essential": 15, "optional": 15, "unrelated": 15}, "t|en")
        self.assertEqual(Counter(c.stratum for c in taken), {"essential": 15, "optional": 15, "unrelated": 15})
        self.assertEqual(sorted(per_concept(taken).values()), [1] * 15 + [2] * 15)

    def test_balance_as_far_as_the_data_allows(self):
        rows = [cand(i, "c%02d" % i, stratum="common") for i in range(40)] + \
               [cand(100 + i, "c%02d" % i, stratum="rare") for i in range(4)]
        quota = mix.quotas(20, {"en": dict(Counter(c.stratum for c in rows))})["en"]
        self.assertEqual(quota, {"common": 16, "rare": 4})
        self.assertEqual(Counter(c.stratum for c in mix.select(rows, quota, "t|en")), {"common": 16, "rare": 4})

    def test_a_concept_of_a_full_stratum_does_not_block(self):
        rows = [cand(i, "a%d" % i, stratum="x") for i in range(10)] + [cand(50 + i, "b%d" % i, stratum="y") for i in range(10)]
        taken = mix.select(rows, {"x": 2, "y": 10}, "t|en")
        self.assertEqual(Counter(c.stratum for c in taken), {"x": 2, "y": 10})

    def test_a_ceiling_holds_even_when_the_quota_is_not_reached(self):
        rows = [cand(i, "big") for i in range(58)] + [cand(100 + i, "small%d" % i) for i in range(5)]
        counts = per_concept(mix.select(rows, {"": 1000}, "t|en", ceiling=6))
        self.assertEqual(counts["big"], 6)
        self.assertEqual(sum(counts.values()), 11)
        self.assertEqual(per_concept(mix.select(rows, {"": 1000}, "t|en"))["big"], 58)

    def test_a_ceiling_keeps_the_best_rows(self):
        rows = [cand(i, "big", tier=2) for i in range(10)] + [cand(20 + i, "big", tier=0) for i in range(4)]
        self.assertEqual(Counter(c.tier for c in mix.select(rows, {"": 99}, "t|en", ceiling=6)), {0: 4, 2: 2})

    def test_a_ceiling_changes_nothing_below_it(self):
        rows = grid(10, 5)
        self.assertEqual([c.id for c in mix.select(rows, {"": 23}, "t|en", ceiling=5)],
                         [c.id for c in mix.select(rows, {"": 23}, "t|en")])


class Choose(unittest.TestCase):
    def rows(self):
        return grid(10, 5, lang="en") + [c._replace(id="es" + c.id) for c in grid(6, 2, lang="es")]

    def test_all(self):
        self.assertEqual(len(mix.choose("t", ALL, self.rows())), 62)

    def test_per_language(self):
        chosen = mix.choose("t", {"en": 12, "es": 100}, self.rows())
        self.assertEqual(Counter("es" if i.startswith("es") else "en" for i in chosen), {"en": 12, "es": 12})

    def test_in_all(self):
        chosen = mix.choose("t", 20, self.rows())
        self.assertEqual(Counter("es" if i.startswith("es") else "en" for i in chosen), {"en": 10, "es": 10})
        chosen = mix.choose("t", 40, self.rows())
        self.assertEqual(Counter("es" if i.startswith("es") else "en" for i in chosen), {"en": 28, "es": 12})

    def test_two_runs_agree(self):
        self.assertEqual(mix.choose("t", 31, self.rows()), mix.choose("t", 31, self.rows()[::-1]))

    def test_the_ceiling_of_a_task(self):
        rows = [cand(i, "big") for i in range(40)] + [cand(100 + i, "small%d" % i) for i in range(3)]
        with mock.patch.dict(mix.PER_CONCEPT, {"t": 6}):
            self.assertEqual(len(mix.choose("t", {"en": 1000}, rows)), 9)
            self.assertEqual(len(mix.choose("t", ALL, rows)), 9)
            self.assertEqual(len(mix.choose("t", {"en": 7}, rows)), 7)
        self.assertEqual(len(mix.choose("t", {"en": 1000}, rows)), 43)

    def test_new_rows_of_every_concept_go_before_any_repeat(self):
        """Six concepts with one new row each and twenty with repeats only: a cap of 8 over two
        strata takes the six new rows whatever their concept's turn, then two repeats."""
        new = [cand(i, "n%d" % i, stratum="xy"[i % 2], tier=0) for i in range(6)]
        old = [cand(100 + i, "o%d" % i, stratum="xy"[i % 2], tier=1) for i in range(20)]
        with mock.patch.object(mix, "NOVEL_FIRST", ("t",)):
            chosen = mix.choose("t", 8, new + old)
            self.assertLessEqual({c.id for c in new}, chosen)
            strata = Counter(c.stratum for c in new + old if c.id in chosen)
            self.assertEqual(strata, {"x": 4, "y": 4})
            self.assertEqual(mix.choose("t", 8, (new + old)[::-1]), chosen)
        self.assertLess(len({c.id for c in new} & mix.choose("t", 8, new + old)), 6)

    def test_new_rows_beyond_a_stratum_s_quota_stay_out(self):
        new = [cand(i, "n%d" % i, stratum="x", tier=0) for i in range(6)]
        old = [cand(100 + i, "o%d" % i, stratum="y", tier=1) for i in range(20)]
        with mock.patch.object(mix, "NOVEL_FIRST", ("t",)):
            chosen = mix.choose("t", 8, new + old)
        self.assertEqual(Counter(c.stratum for c in new + old if c.id in chosen), {"x": 4, "y": 4})


class Caps(unittest.TestCase):
    def test_twenty_six_tasks_each_with_a_reason_and_a_concept_rule(self):
        tasks = [task for task, _, _ in CAPS]
        self.assertEqual(len(tasks), 26)
        self.assertEqual(len(set(tasks)), 26)
        self.assertEqual(tuple(tasks[-6:]), REQ_TASKS)  # the six US requirement tasks, in their builder's order
        self.assertEqual(set(tasks), set(CONCEPT))
        for task, cap, why in CAPS:
            self.assertTrue(why.strip() and "\n" not in why, task)
            self.assertTrue(cap is ALL or isinstance(cap, int) or set(cap) <= {"en", "es", "pt"}, task)
        self.assertLessEqual(set(STRATA) | set(BANDED), set(tasks))

    def test_the_caps_asked_for(self):
        caps = {task: cap for task, cap, _ in CAPS}
        self.assertEqual(caps["title-normalise"], {"en": 9000, "es": 7000, "pt": 4000})
        self.assertEqual(caps["title-pivot"], {"en": 4000, "es": 4500, "pt": 3500})
        self.assertEqual(caps["skill-normalise"], {"en": 3600, "es": 3600, "pt": 1765})
        self.assertEqual({t: c for t, c in caps.items() if isinstance(c, int)}, {
            "role-requirements-bucket": 5000, "skill-relevance": 18000, "skill-occupations": 4500,
            "skill-describe": 4500, "skill-from-description": 4500, "us-title-candidates": 1000})
        self.assertEqual(sum(1 for c in caps.values() if c is ALL), 17)
        self.assertEqual(PER_CONCEPT, {"title-normalise": 6, "us-task-choice": 2})
        for task in REQ_TASKS:  # none of the six is cut by a number; one has a ceiling per occupation
            self.assertIs(caps[task], ALL, task)

    def test_the_rules_of_the_six_requirement_tasks(self):
        self.assertEqual({task: CONCEPT[task] for task in REQ_TASKS},
                         dict(dict.fromkeys(REQ_TASKS, "only"), **{"us-task-choice": "asked"}))
        self.assertEqual(STRATA["us-preparation"], "field")
        self.assertEqual(set(EVIDENCE_IN_PROMPT) & set(REQ_TASKS),
                         {"us-occupation-from-tasks", "us-task-choice", "us-software-category"})
        self.assertFalse(set(REQ_TASKS) & (set(BANDED) | set(NOVEL) | set(SHARED_TITLES) | set(SHARED_TITLES.values())))
        self.assertEqual(mix.TARGET_LABELS["us-occupation-from-tasks"]({"occupation": "Welders", "soc": "x"}), ["Welders"])
        self.assertEqual(mix.REQUIREMENT_TASKS, frozenset(REQ_TASKS))

    def test_the_rules_name_tasks_that_exist(self):
        tasks = [task for task, _, _ in CAPS]
        self.assertLessEqual(set(PER_CONCEPT) | set(NOVEL) | set(NOVEL_FIRST) | set(EVIDENCE_IN_PROMPT), set(tasks))
        self.assertLessEqual(set(SHARED_TITLES) | set(SHARED_TITLES.values()), set(tasks))
        self.assertLessEqual(set(NOVEL_FIRST), set(NOVEL))
        for task in NOVEL:  # they read what role-requirements took
            self.assertLess(tasks.index(mix.ROLE), tasks.index(task))
            self.assertEqual(CONCEPT[task], CONCEPT[mix.ROLE])
        self.assertFalse(set(NOVEL) & set(BANDED))

    def test_every_task_has_the_held_out_wording_in_every_language(self):
        for (task, lang), found in mix.wordings().items():
            ids = [wording for wording, _, _ in found]
            held = [w for w in ids if mix.is_held(w)]
            self.assertEqual(len(held) * 6, len(ids), (task, lang))
            self.assertIn(len(ids), (6, 36), (task, lang))

    def test_the_reserve_is_a_budget_in_tokens_too(self):
        self.assertEqual(RESERVED["rows"], [30000, 40000])
        self.assertIsInstance(RESERVED["tokens_at_most"], int)
        self.assertIn("tokens", RESERVED["note"])

    def test_every_gold_task_has_wordings_to_read(self):
        langs = {(task, lang) for task, lang in mix.wordings()}
        for task, _, _ in CAPS:
            self.assertIn((task, "en"), langs)


class Prompts(unittest.TestCase):
    def test_a_filled_wording_is_read_back(self):
        for lang in ("en", "es", "pt"):
            for i, template in enumerate(occupations_gold.TEMPLATES["title-normalise"][lang]):
                wording, slots = mix.read_prompt("title-normalise", lang, template.replace("{title}", "head of 3D"))
                self.assertEqual((wording, slots), (str(i), {"title": "head of 3D"}))

    def test_instruction_and_format_are_both_named(self):
        task = requirements_gold.RELEVANCE
        user = requirements_gold.prompt(task, "pt", "seed", title="soldador", skill="soldar metais")
        wording, slots = mix.read_prompt(task, "pt", user)
        self.assertRegex(wording, r"^[0-5]\.[0-5]$")
        self.assertEqual(slots, {"title": "soldador", "skill": "soldar metais"})

    def test_text_of_several_lines_in_a_slot(self):
        template = occupations_gold.TEMPLATES["title-siblings"]["en"][0]
        user = template.replace("{title}", "t").replace("{options}", "a) x\nb) y").replace("{letters}", '"a", "b"')
        self.assertEqual(mix.read_prompt("title-siblings", "en", user)[1]["options"], "a) x\nb) y")

    def test_the_wordings_of_the_six_requirement_tasks_are_read_back(self):
        """Every wording of every task gives back its own number and the text of each of its slots."""
        for task in REQ_TASKS:
            for i, template in enumerate(us_req_gold.TEMPLATES[task]):
                named = set(mix.PLACEHOLDER.findall(template))
                wording, slots = mix.read_prompt(task, "en", us_req_gold.fill(template, **REQ_SLOTS))
                self.assertEqual((wording, slots), (str(i), {name: REQ_SLOTS[name] for name in named}), (task, i))
                self.assertLessEqual(named, set(REQ_SLOTS), (task, i))
        self.assertEqual(mix.read_prompt("us-preparation", "en", "Which zone?"), (None, {}))

    def test_an_unknown_text_matches_nothing(self):
        self.assertEqual(mix.read_prompt("title-normalise", "en", "What is this job?"), (None, {}))
        self.assertEqual(mix.read_prompt("no-such-task", "en", "x"), (None, {}))

    def test_a_slot_written_twice_must_agree(self):
        compiled = mix.pattern("{a} and {a}, then {b}")
        self.assertEqual(compiled.fullmatch("x and x, then y").groupdict(), {"a": "x", "b": "y"})
        self.assertIsNone(compiled.fullmatch("x and z, then y"))

    def test_fixed_characters_are_the_template_without_its_slots(self):
        self.assertEqual(mix.wording_of("0", "Say {a}, then {b}.")[2], len("Say , then ."))
        template = occupations_gold.TEMPLATES["title-normalise"]["en"][2]
        wording, slots, fixed = mix.match_prompt("title-normalise", "en", template.replace("{title}", "head of 3D"))
        self.assertEqual((wording, fixed), ("2", len(template) - len("{title}")))
        self.assertEqual(mix.match_prompt("title-normalise", "en", "nothing"), (None, {}, 0))


class HeldWording(unittest.TestCase):
    def test_the_last_part_of_the_id_decides(self):
        held = str(HELD_WORDING)
        self.assertTrue(mix.is_held(held))
        self.assertTrue(mix.is_held("0." + held))
        self.assertTrue(mix.is_held(held + "." + held))
        self.assertFalse(mix.is_held("0"))
        self.assertFalse(mix.is_held(held + ".0"))  # the instruction alone does not make a prompt unseen
        self.assertFalse(mix.is_held("1" + held))

    def test_status_of_a_prompt(self):
        for lang in ("en", "es", "pt"):
            for i, template in enumerate(occupations_gold.TEMPLATES["title-normalise"][lang]):
                status = mix.wording_status("title-normalise", lang, template.replace("{title}", "welder"))
                self.assertEqual(status, "unseen" if i == HELD_WORDING else "seen", (lang, i))
        self.assertIsNone(mix.wording_status("title-normalise", "en", "What is this job?"))
        self.assertIsNone(mix.wording_status("cv-reading", "en", "Read this"))

    def test_status_of_a_prompt_of_the_six_requirement_tasks(self):
        for task in REQ_TASKS:
            templates = us_req_gold.TEMPLATES[task]
            self.assertEqual(len(templates), 6, task)
            for i, template in enumerate(templates):
                status = mix.wording_status(task, "en", us_req_gold.fill(template, **REQ_SLOTS))
                self.assertEqual(status, "unseen" if i == HELD_WORDING else "seen", (task, i))

    def test_status_of_an_instruction_and_format_prompt(self):
        task = requirements_gold.RELEVANCE
        asks, formats = requirements_gold.ASKS[task]["es"], requirements_gold.FORMATS[task]["es"]
        seen = Counter()
        for i, ask in enumerate(asks):
            for j, fmt in enumerate(formats):
                user = requirements_gold.fill(ask + "\n\n" + fmt, {"title": "soldador", "skill": "soldar"})
                status = mix.wording_status(task, "es", user)
                self.assertEqual(status, "unseen" if j == HELD_WORDING else "seen", (i, j))
                seen[status] += 1
        self.assertEqual(seen, {"seen": 30, "unseen": 6})


class Folding(unittest.TestCase):
    def test_punctuation_is_read_as_a_space(self):
        same = ("baby-sitter", "Baby Sitter", "baby – sitter", "«baby» sitter.", "(baby) sitter")
        self.assertEqual({mix.fold_punctuation(t) for t in same}, {"baby sitter"})
        self.assertEqual(mix.fold_punctuation("clay, or metal"), mix.fold_punctuation("clay or metal"))
        self.assertEqual(mix.fold_punctuation("Técnico/Técnica de Animação"), "tecnico tecnica de animacao")

    def test_signs_that_tell_inputs_apart_stay(self):
        self.assertEqual(len({mix.fold_punctuation(t) for t in ("C", "C#", "C++", "C & C", "100%")}), 5)
        self.assertNotEqual(mix.fold_punctuation("babysitter"), mix.fold_punctuation("baby-sitter"))

    def test_fold_keeps_punctuation(self):
        self.assertNotEqual(mix.fold("baby-sitter"), mix.fold("baby sitter"))
        self.assertEqual(mix.fold("ANIMATIÓN  x"), "animation x")

    def test_item_key_ignores_the_wording_and_the_punctuation(self):
        a = mix.item_key("t", "en", {"title": "Electro-Mechanic"})
        self.assertEqual(a, mix.item_key("t", "en", {"title": "electro mechanic"}))
        self.assertNotEqual(a, mix.item_key("t", "es", {"title": "electro mechanic"}))
        self.assertNotEqual(a, mix.item_key("u", "en", {"title": "electro mechanic"}))
        self.assertNotEqual(a, mix.item_key("t", "en", {"title": "electromechanic"}))
        self.assertNotEqual(mix.item_key("t", "en", {"a": "x", "b": "y"}), mix.item_key("t", "en", {"a": "x y", "b": ""}))
        rows = [normalise_row("Electro-Mechanic", "x", "aaa", wording=0), normalise_row("electro mechanic", "x", "aaa", wording=3)]
        self.assertEqual(len({mix.describe(r).key for r in rows}), 1)
        self.assertEqual(len({mix.describe(r).answer for r in rows}), 1)

    def test_squeeze_ignores_the_spaces_too(self):
        self.assertEqual({mix.squeeze(t) for t in ("hand carver", "Hand-Carver", "handcarver", " hand  carver. ")}, {"handcarver"})
        self.assertEqual(len({mix.squeeze(t) for t in ("C", "C#", "C ++", "C & C")}), 4)

    def test_item_key_without_spaces(self):
        def tight(lang, title, task="t"):
            return mix.item_key(task, lang, {"title": title}, spaces=False)
        self.assertEqual(tight("en", "Electro-Mechanic"), tight("en", "electromechanic"))
        self.assertEqual(tight("en", "delivery woman"), tight("en", "Deliverywoman"))
        self.assertNotEqual(tight("en", "electromechanic"), tight("es", "electromechanic"))
        self.assertNotEqual(tight("en", "electromechanic"), tight("en", "electromechanic", task="u"))
        self.assertNotEqual(tight("en", "electromechanics"), tight("en", "electromechanic"))
        # the two kinds of key share one set (eval_index) and never meet
        self.assertNotEqual(tight("en", "welder"), mix.item_key("t", "en", {"title": "welder"}))
        rows = [normalise_row("hand carver", "x", "aaa", wording=0), normalise_row("handcarver", "x", "aaa", wording=3)]
        self.assertEqual(len({mix.describe(r).tight for r in rows}), 1)
        self.assertEqual(len({mix.describe(r).key for r in rows}), 2)


def keyed(i, title, answer, wording="0", lang="en", shared_title=""):
    return mix.Candidate("row%04d" % i, lang, "c", "", 0, wording, None,
                         mix.item_key("t", lang, {"title": title}), mix.digest(answer), mix.squeeze(shared_title), 0,
                         mix.item_key("t", lang, {"title": title}, spaces=False))


def eval_keys(lang, *titles):
    """The keys eval_index keeps for eval rows that ask about these titles."""
    return {mix.item_key("t", lang, {"title": title}, spaces=spaces) for title in titles for spaces in (True, False)}


class SetAside(unittest.TestCase):
    def test_rows_without_a_twin_stay(self):
        rows = [keyed(1, "welder", "a"), keyed(2, "baker", "b"), keyed(3, "welder", "a", lang="es")]
        self.assertEqual(mix.set_aside(rows), {})

    def test_two_answers_to_one_input_both_go(self):
        rows = [keyed(1, "Electro Mechanic", "49-2092.00"), keyed(2, "Electro-Mechanic", "17-3024.00", wording="3"),
                keyed(3, "baker", "b")]
        self.assertEqual(mix.set_aside(rows), {"row0001": mix.OTHER_ANSWER, "row0002": mix.OTHER_ANSWER})

    def test_two_answers_go_even_when_one_row_has_the_held_out_wording(self):
        rows = [keyed(1, "frame maker", "a"), keyed(2, "frame-maker", "b", wording=str(HELD_WORDING))]
        self.assertEqual(set(mix.set_aside(rows)), {"row0001", "row0002"})

    def test_one_answer_twice_keeps_one_row(self):
        rows = [keyed(i, title, "a", wording=str(i)) for i, title in enumerate(("baby sitter", "baby-sitter", "Baby Sitter"))]
        aside = mix.set_aside(rows)
        self.assertEqual(len(aside), 2)
        self.assertEqual(set(aside.values()), {mix.SAME_ANSWER})
        self.assertEqual(mix.set_aside(rows[::-1]), aside)
        self.assertEqual(len(mix.eligible(rows, aside)), 1)

    def test_the_row_kept_is_one_the_mix_can_train_on(self):
        rows = [keyed(1, "baby sitter", "a", wording=str(HELD_WORDING)), keyed(2, "baby-sitter", "a", wording="2")]
        self.assertEqual(mix.set_aside(rows), {})
        self.assertEqual([c.id for c in mix.eligible(rows, {})], ["row0002"])

    def test_an_eval_input_up_to_punctuation(self):
        rows = [keyed(1, "mind reader", "psychic"), keyed(2, "baker", "b")]
        self.assertEqual(mix.set_aside(rows, eval_keys("en", "Mind-Reader")), {"row0001": mix.EVAL_INPUT})
        self.assertEqual(mix.set_aside(rows, {mix.item_key("t", "en", {"title": "Mind-Reader"})}), {"row0001": mix.EVAL_INPUT})

    def test_an_eval_input_a_space_apart(self):
        """'delivery woman' is a postwoman in training; an eval row asks who a 'deliverywoman' is."""
        rows = [keyed(1, "delivery woman", "postman/postwoman"), keyed(2, "baker", "b")]
        self.assertEqual(mix.set_aside(rows, eval_keys("en", "deliverywoman")), {"row0001": mix.EVAL_INPUT})
        self.assertEqual(mix.set_aside(rows, eval_keys("es", "deliverywoman")), {})
        self.assertEqual(mix.set_aside(rows, eval_keys("en", "deliverywomen")), {})

    def test_two_answers_a_space_apart_both_go(self):
        rows = [keyed(1, "hand carver", "stone engraver"), keyed(2, "handcarver", "woodcarver", wording="3"),
                keyed(3, "Hand-Carver", "stone engraver", wording="2"), keyed(4, "baker", "b"),
                keyed(5, "handcarver", "tallista", lang="es")]
        self.assertEqual(mix.set_aside(rows), {"row0001": mix.OTHER_ANSWER, "row0002": mix.OTHER_ANSWER,
                                                "row0003": mix.OTHER_ANSWER})
        held = [keyed(1, "shoe maker", "a"), keyed(2, "shoemaker", "b", wording=str(HELD_WORDING))]
        self.assertEqual(set(mix.set_aside(held)), {"row0001", "row0002"})

    def test_one_answer_a_space_apart_both_stay(self):
        """Two spellings of one title with one answer are two rows; only a punctuation twin is a repeat."""
        rows = [keyed(1, "shoe maker", "shoemaker"), keyed(2, "shoemaker", "shoemaker", wording="1"),
                keyed(3, "shoe-maker", "shoemaker", wording="2")]
        aside = mix.set_aside(rows)
        self.assertEqual(set(aside.values()), {mix.SAME_ANSWER})
        self.assertEqual(len(aside), 1)
        self.assertNotIn("row0002", aside)

    def test_a_title_of_the_candidates_task(self):
        rows = [keyed(1, "screen printer", "a", shared_title="screen printer"), keyed(2, "baker", "b", shared_title="baker"),
                keyed(3, "screen printer", "c", lang="es", shared_title="screen printer")]
        self.assertEqual(mix.set_aside(rows, shared={"en": {mix.squeeze("screen printer")}}), {"row0001": mix.SHARED_TITLE})
        self.assertEqual(mix.set_aside(rows, shared=None), {})

    def test_a_title_of_the_candidates_task_a_space_apart(self):
        rows = [keyed(1, "Co-Pilot", "a", shared_title="Co-Pilot"), keyed(2, "chamber maid", "b", shared_title="chamber maid"),
                keyed(3, "pilot", "c", shared_title="pilot")]
        shared = {"en": {mix.squeeze("Copilot"), mix.squeeze("chambermaid")}}
        self.assertEqual(mix.set_aside(rows, shared=shared), {"row0001": mix.SHARED_TITLE, "row0002": mix.SHARED_TITLE})

    def test_made_up_candidates_without_a_key_are_compared_with_nothing(self):
        self.assertEqual(mix.set_aside(grid(3, 3)), {})

    def test_eligible_leaves_out_the_held_out_wording(self):
        rows = [cand(i, "c", wording=str(i)) for i in range(6)]
        self.assertEqual([c.wording for c in mix.eligible(rows, {"row0001": "x"})], ["0", "2", "3", "4"])


class Novelty(unittest.TestCase):
    shown = {"essential_skills": ["weld", "braze"], "essential_knowledge": ["metals"],
             "optional_skills": ["paint"], "optional_knowledge": []}

    def test_a_list(self):
        task = requirements_gold.BUCKET
        self.assertEqual(mix.novelty(task, {"essential_skills": ["weld", "braze"]}, {}, self.shown), mix.REPEAT)
        self.assertEqual(mix.novelty(task, {"essential_skills": ["weld"]}, {}, self.shown), mix.NEW)
        self.assertEqual(mix.novelty(task, {"optional_knowledge": []}, {}, self.shown), mix.REPEAT)
        self.assertEqual(mix.novelty(task, {"essential_skills": ["weld", "braze"]}, {}, None), mix.NEW)

    def test_a_pair(self):
        task = requirements_gold.RELEVANCE
        for relation, skill, expected in (("essential", "weld", mix.REPEAT), ("essential", "metals", mix.REPEAT),
                                          ("essential", "paint", mix.NEW), ("optional", "paint", mix.REPEAT),
                                          ("optional", "weld", mix.NEW), ("unrelated", "weld", mix.NEW)):
            self.assertEqual(mix.novelty(task, {"relation": relation}, {"skill": skill}, self.shown), expected, (relation, skill))
        self.assertEqual(mix.novelty(task, {"relation": "essential"}, {"skill": "weld"}, None), mix.NEW)

    def test_a_pair_that_only_a_bucket_row_states(self):
        """The occupation's role-requirements row is not in the mix, one of its bucket rows is."""
        task, listed = requirements_gold.RELEVANCE, {}
        mix.stated_lists(listed, "en", "o", {"optional_skills": ["paint", "prime"]})
        shown = listed[("en", "o")]
        self.assertEqual(mix.novelty(task, {"relation": "optional"}, {"skill": "prime"}, shown), mix.REPEAT)
        self.assertEqual(mix.novelty(task, {"relation": "essential"}, {"skill": "prime"}, shown), mix.NEW)
        self.assertEqual(mix.novelty(task, {"relation": "optional"}, {"skill": "weld"}, shown), mix.NEW)

    def test_stated_lists_join_the_role_row_and_the_bucket_rows(self):
        listed = {}
        mix.stated_lists(listed, "en", "o", self.shown)
        mix.stated_lists(listed, "en", "o", {"essential_skills": ["braze", "solder"]})
        mix.stated_lists(listed, "es", "o", {"optional_knowledge": ["metales"]})
        self.assertEqual(listed[("en", "o")]["essential_skills"], ["weld", "braze", "solder"])
        self.assertEqual(listed[("en", "o")]["optional_skills"], ["paint"])
        self.assertEqual(listed[("es", "o")], {"optional_knowledge": ["metales"]})
        self.assertEqual(self.shown["essential_skills"], ["weld", "braze"])  # the answer itself is not touched

    def test_describe_reads_what_role_requirements_took(self):
        task = requirements_gold.RELEVANCE
        user = requirements_gold.prompt(task, "en", "s", title="welder", skill="weld")
        row = example(task, "en", "train", user, {"relation": "essential"}, [BASE + "w", SKILL + "s"], "esco-1.2.1")
        self.assertEqual(mix.describe(row).tier, mix.NOVELTY.index(mix.NEW))
        self.assertEqual(mix.describe(row, {("en", BASE + "w"): self.shown}).tier, mix.NOVELTY.index(mix.REPEAT))
        self.assertEqual(mix.describe(row, {("es", BASE + "w"): self.shown}).tier, mix.NOVELTY.index(mix.NEW))


class Closeness(unittest.TestCase):
    def test_bands(self):
        self.assertEqual(mix.closeness("en", "3D Animator", "3D animator"), mix.TRIVIAL)
        self.assertEqual(mix.closeness("en", "3D animators", "3D animator"), mix.TRIVIAL)
        self.assertEqual(mix.closeness("es", "abogada de empresa", "abogado de empresa/abogada de empresa"), mix.TRIVIAL)
        self.assertEqual(mix.closeness("en", "2D automotive designer", "automotive designer"), mix.NEAR)
        self.assertEqual(mix.closeness("en", "2D animation artist", "animator"), mix.PLAIN)

    def test_the_closest_label_decides(self):
        self.assertEqual(mix.band("en", "Security Manager", ["Chief Executives", "Security Managers"]), mix.TRIVIAL)
        self.assertEqual(mix.band("en", "CEO", ["Chief Executives", "Sales Managers"]), mix.PLAIN)
        self.assertEqual(mix.band("en", "CEO", []), mix.PLAIN)

    def test_label_in_input(self):
        self.assertTrue(mix.label_in(mix.spaced_words("Senior 3D-Animator (games)"), "3D animator"))
        self.assertTrue(mix.label_in(mix.spaced_words("animadora de eventos"), "animador/animadora"))
        self.assertTrue(mix.label_in(mix.spaced_words("Técnico de Animação"), "tecnico de animacao"))
        self.assertFalse(mix.label_in(mix.spaced_words("cookbook writer"), "cook"))
        self.assertFalse(mix.label_in(mix.spaced_words("designer animator"), "animator designer"))
        self.assertFalse(mix.label_in(mix.spaced_words("potable water projects"), "Water/Wastewater Engineers"))
        self.assertFalse(mix.label_in(mix.spaced_words("anything"), ""))


class Describe(unittest.TestCase):
    def test_a_title_row(self):
        c = mix.describe(normalise_row("2D animation artist", "animator", "aaa"))
        self.assertEqual((c.lang, c.concept, c.stratum, c.tier, c.contained), ("en", BASE + "aaa", "", 0, False))
        self.assertIn(c.wording, "012345")
        c = mix.describe(normalise_row("lead animator", "animator", "aaa"))
        self.assertEqual((c.tier, c.contained), (mix.BANDS.index(mix.NEAR), True))
        c = mix.describe(normalise_row("Animators", "animator", "aaa"))
        self.assertEqual((c.tier, c.contained), (mix.BANDS.index(mix.TRIVIAL), False))

    def test_a_row_with_strata(self):
        task = requirements_gold.RELEVANCE
        user = requirements_gold.prompt(task, "en", "s", title="welder", skill="weld")
        row = example(task, "en", "train", user, {"relation": "optional"}, [BASE + "w", SKILL + "s"], "esco-1.2.1")
        c = mix.describe(row)
        self.assertEqual((c.concept, c.stratum, c.tier, c.contained), (BASE + "w", "optional", 0, None))

    def test_a_prompt_no_wording_matches_stops_the_build(self):
        row = normalise_row("x", "y", "aaa")
        row["messages"][0]["content"] = "Name this job: x"
        with self.assertRaises(mix.MixError):
            mix.describe(row)

    def test_subject_rules(self):
        occupation, skill, code = BASE + "o", SKILL + "s", "11-1011.00"
        self.assertEqual(mix.subject("title-normalise", "en", [occupation], {}), occupation)
        self.assertEqual(mix.subject("skill-occupations", "en", [occupation, BASE + "p", skill], {}), skill)
        self.assertEqual(mix.subject("role-requirements", "en", [occupation, skill, SKILL + "t"], {}), occupation)
        self.assertEqual(mix.subject("us-esco-crosswalk", "en", [code, occupation, BASE + "p"], {}), code)
        self.assertEqual(mix.subject("us-title-to-esco", "en", [code, occupation], {}), occupation)
        self.assertEqual(mix.subject("us-title-candidates", "en", ["13-1.00", code], {}), code + "|13-1.00")
        for task, concepts in (("title-normalise", [occupation, BASE + "p"]), ("skill-occupations", [occupation]),
                               ("us-esco-crosswalk", [occupation])):
            with self.assertRaises(mix.MixError):
                mix.subject(task, "en", concepts, {})

    def test_the_code_a_task_choice_row_asks_about(self):
        """us-task-choice names six codes; the row is about the one whose title the prompt gives."""
        titles = {"11-1011.00": ("Chief Executives", ""), "13-1021.00": ("Buyers", ""), "15-2011.00": ("Actuaries", "")}
        with mock.patch.object(us_gold, "onet", lambda: titles):
            self.assertEqual(mix.subject("us-task-choice", "en", sorted(titles), {"input": "Buyers"}), "13-1021.00")
            with self.assertRaises(mix.MixError):
                mix.subject("us-task-choice", "en", sorted(titles), {"input": "Welders"})
            row = requirement_row("us-task-choice", 2, concepts=sorted(titles), input="Actuaries")
            c = mix.describe(row)
            self.assertEqual((c.concept, c.wording, c.stratum, c.contained), ("15-2011.00", "2", "", None))
        self.assertEqual(mix.subject("us-preparation", "en", ["13-1021.00"], {"input": "Buyers"}), "13-1021.00")

    def test_rows_of_the_six_requirement_tasks(self):
        row = requirement_row("us-preparation", 1, answer={"education": "Bachelor's Degree"}, key="education")
        c = mix.describe(row)
        self.assertEqual((c.concept, c.stratum, c.tier, c.wording, c.contained), ("11-1011.00", "education", 0, "1", None))
        row = requirement_row("us-occupation-from-tasks", 0, answer={"occupation": "Welders", "soc": "51-4121.00"},
                              input="- Weld parts.\n- Help welders, cutters and brazers.\n- Grind welds.")
        self.assertIs(mix.describe(row).contained, True)  # the title's words stand in a statement: counted
        row = requirement_row("us-occupation-from-tasks", 0, answer={"occupation": "Welders", "soc": "51-4121.00"},
                              input="- Weld parts.\n- Grind seams.\n- Read plans.")
        self.assertIs(mix.describe(row).contained, False)

    def test_stratum(self):
        self.assertEqual(mix.stratum("role-requirements-bucket", {"optional_skills": ["a"]}), "optional_skills")
        self.assertEqual(mix.stratum("skill-relevance", {"relation": "unrelated"}), "unrelated")
        self.assertEqual(mix.stratum("title-normalise", {"occupation": "x"}), "")
        self.assertEqual(mix.stratum("us-preparation", {"job_zone": 4}), "job_zone")
        self.assertEqual(mix.stratum("us-preparation", {"education": "Bachelor's Degree"}), "education")
        with self.assertRaises(mix.MixError):
            mix.stratum("us-preparation", {"job_zone": 4, "education": "x"})


class Measures(unittest.TestCase):
    def test_percentile_is_the_nearest_rank(self):
        values = list(range(1, 101))
        self.assertEqual([mix.percentile(values, p) for p in (0.5, 0.9, 0.99, 1.0)], [50, 90, 99, 100])
        self.assertEqual(mix.percentile([7], 0.99), 7)
        self.assertEqual(mix.spread([3, 1, 2]), {"p50": 2, "p90": 3, "p99": 3, "max": 3, "sum": 6})

    def test_tokens_rule(self):
        self.assertEqual(mix.tokens(0), 12)
        self.assertEqual(mix.tokens(8), 14)
        self.assertEqual(mix.tokens(9), 15)
        self.assertEqual(mix.tokens(9, 3.0), 15)
        self.assertEqual(mix.tokens(10, 3.0), 16)
        self.assertGreater(mix.tokens(2852, LENGTH_BOUND_CHARS_PER_TOKEN), mix.tokens(2852))

    def test_padding(self):
        self.assertEqual(mix.padded([1, 9, 2, 2, 5], 2), 18 + 4 + 5)
        self.assertEqual(mix.padded(sorted([1, 9, 2, 2, 5]), 2), 4 + 10 + 9)
        self.assertEqual(mix.padded([3, 4, 5], 1), 12)
        self.assertEqual(mix.padded([], 4), 0)

    def test_needed_length(self):
        self.assertEqual(mix.needed_length([100, 725]), MAX_SEQUENCE_TOKENS)
        self.assertEqual(mix.needed_length([MAX_SEQUENCE_TOKENS]), MAX_SEQUENCE_TOKENS)
        self.assertEqual(mix.needed_length([MAX_SEQUENCE_TOKENS + 1]), MAX_SEQUENCE_TOKENS + 128)
        with mock.patch.object(mix, "MAX_SEQUENCE_TOKENS", 768):
            self.assertEqual(mix.needed_length([769]), 896)

    def test_the_maximum_length_is_bounded_below_the_estimate_s_rate(self):
        """The longest gold conversation has 2,852 characters: 725 tokens by the estimate, which a
        maximum of 768 covers with 6% to spare; at 3 characters per token it is 963."""
        self.assertLess(LENGTH_BOUND_CHARS_PER_TOKEN, caps_module.CHARS_PER_TOKEN)
        rows = [{"id": "long", "task": "t", "messages": [{"content": "u" * 744}, {"content": "a" * 2108}]},
                {"id": "short", "task": "t", "messages": [{"content": "u" * 300}, {"content": "a" * 100}]}]
        with mock.patch.object(mix, "MAX_SEQUENCE_TOKENS", 128):
            notes = mix.trainer_notes(rows, {})
        bound = notes["why"]["length_bound"]
        self.assertEqual(bound["longest_conversation"], {"characters": 2852, "tokens_estimate": 725, "tokens_at_the_bound": 963})
        self.assertEqual(notes["max_sequence_tokens_at_least"], 1024)
        self.assertEqual(bound["conversations_over_at_the_bound"], {"512": 1, "640": 1, "768": 1, "1024": 0})
        self.assertEqual(notes["why"]["conversations_over"]["768"], 0)

    def test_lengths_by_role(self):
        rows = [{"messages": [{"content": "u" * 30}, {"content": "a" * 10}]}, {"messages": [{"content": "u" * 6}, {"content": "a" * 2}]}]
        found = mix.lengths(rows)
        self.assertEqual(found["tokens_estimate_by_role"], {"user": 9, "assistant": 3, "assistant_share": 0.25})
        self.assertEqual(found["tokens_estimate"]["sum"], (10 + 12) + (2 + 12))
        self.assertEqual(set(found["tokens_estimate"]["conversations_over"]), {"512", "640", "768", "1024", "2048", "4096"})

    def test_trainer_notes(self):
        rows = [{"id": "r%d" % i, "task": "t", "messages": [{"content": "u" * (40 * (i + 1))}, {"content": "a" * 40}]}
                for i in range(4)]
        notes = mix.trainer_notes(rows, {"r0": 30, "r1": 30, "r2": 30})
        self.assertEqual((notes["loss"], notes["budget_unit"]), ("assistant tokens only", "tokens"))
        self.assertIn("length", notes["batching"])
        self.assertEqual(notes["max_sequence_tokens_at_least"], MAX_SEQUENCE_TOKENS)
        why = notes["why"]
        self.assertEqual(why["length_bound"]["characters_per_token"], LENGTH_BOUND_CHARS_PER_TOKEN)
        self.assertEqual(why["length_bound"]["longest_conversation"]["tokens_at_the_bound"], math.ceil(200 / 3.0) + 12)
        self.assertEqual(why["user_characters_of_gold_rows"], {"all": 240, "outside_the_slots": 90, "share_outside_the_slots": 0.375})
        self.assertEqual(why["epoch_tokens"]["real"], 32 + 42 + 52 + 62)
        self.assertEqual(why["epoch_tokens"]["padded_in_file_order"]["4"], 62 * 4)
        self.assertEqual(set(why["epoch_tokens"]["padded_grouped_by_length"]), {str(n) for n in BATCH_SIZES})
        self.assertEqual(why["assistant_share_of_content_tokens"], round(40 / 140, 4))
        self.assertTrue(notes["rules"] and notes["if_the_trainer_cannot_mask_the_prompt"])

    def test_nature(self):
        def row(task, answer):
            return {"task": task, "messages": [{"content": "u"}, {"content": answer}]}
        rows = [row("title-siblings", "ab"), row("title-normalise", "abcdef"), row("cv-reading", "ab")]
        found = mix.nature(rows, {"title-siblings", "title-normalise"})
        self.assertEqual(found["answer_worked_out_from_the_prompt"]["rows"], 1)
        self.assertEqual(found["answer_worked_out_from_the_prompt"]["share_of_assistant_characters"], 0.2)
        self.assertEqual(found["answer_recalled_from_the_name_of_a_train_concept"]["share_of_assistant_characters"], 0.6)
        self.assertEqual(found["added_with_extra"]["rows"], 1)
        self.assertNotIn("added_with_extra", mix.nature(rows[:2], {"title-siblings", "title-normalise"}))

    def test_reserve_use(self):
        def row(task, characters):
            return {"task": task, "messages": [{"content": "u" * characters}, {"content": "a" * 4}]}
        rows = [row("title-normalise", 396)] * 3 + [row("cv-reading", 3996)] * 2
        used = mix.reserve_use(rows, {"title-normalise"})
        self.assertEqual((used["rows"], used["tokens_estimate"], used["gold_tokens_estimate"]), (2, 2024, 336))
        self.assertTrue(used["within_rows"] and used["within_tokens"])
        with mock.patch.dict(mix.RESERVED, {"rows": [1, 1], "tokens_at_most": 2000}):
            used = mix.reserve_use(rows, {"title-normalise"})
        self.assertFalse(used["within_rows"] or used["within_tokens"])

    def test_wording_drift(self):
        have = [cand(i, "c", wording="%d.%d" % (i % 2, i % 3)) for i in range(60)]
        self.assertEqual(mix.wording_drift(have, have), 0.0)
        self.assertEqual(mix.wording_drift(have, [c for c in have if c.wording.startswith("0")]), 0.5)
        self.assertEqual(mix.wording_drift(have, []), 0.0)

    def test_measure(self):
        have = [cand(1, "a", tier=0), cand(2, "a", tier=2), cand(3, "b", tier=1)]
        have = [c._replace(contained=c.tier > 0) for c in have]
        found = mix.measure("title-normalise", have, {}, {"row0001", "row0002"})["en"]
        self.assertEqual((found["available"], found["eligible"], found["taken"]), (3, 3, 2))
        self.assertEqual((found["concepts_available"], found["concepts_covered"], found["most_rows_of_one_concept"]), (2, 1, 2))
        self.assertEqual(found["target_in_input"], {"eligible": 0.6667, "taken": 0.5})
        self.assertEqual(found["bands"]["taken"], {mix.PLAIN: 1, mix.NEAR: 0, mix.TRIVIAL: 1})
        self.assertEqual((found["held_wording"], found["set_aside"]), (0, {}))

    def test_measure_counts_what_was_left_out(self):
        have = [cand(1, "a"), cand(2, "a", wording=str(HELD_WORDING)), cand(3, "b"), cand(4, "c", wording=str(HELD_WORDING)),
                cand(5, "d")]
        found = mix.measure("describe-occupation", have, {"row0003": mix.EVAL_INPUT, "row0004": mix.EVAL_INPUT},
                            {"row0001", "row0002", "row0003"})["en"]
        self.assertEqual((found["available"], found["held_wording"], found["eligible"], found["taken"]), (5, 1, 2, 1))
        self.assertEqual(found["set_aside"], {mix.EVAL_INPUT: 2})
        self.assertEqual(found["set_aside_with_held_wording"], 1)  # row 4: counted under 'set_aside', not 'held_wording'
        self.assertEqual((found["concepts_available"], found["concepts_eligible"], found["concepts_covered"]), (4, 2, 1))
        self.assertEqual(found["available"], found["eligible"] + found["held_wording"] + sum(found["set_aside"].values()))

    def test_measure_of_a_task_with_novelty(self):
        have = [cand(1, "a", stratum="essential", tier=0), cand(2, "a", stratum="optional", tier=1)]
        found = mix.measure(requirements_gold.RELEVANCE, have, {}, {"row0002"})["en"]
        self.assertEqual(found["novelty"], {"eligible": {mix.NEW: 1, mix.REPEAT: 1}, "taken": {mix.NEW: 0, mix.REPEAT: 1}})
        self.assertEqual(found["novelty_by_stratum"], {
            "essential": {"eligible": {mix.NEW: 1, mix.REPEAT: 0}, "taken": {mix.NEW: 0, mix.REPEAT: 0}},
            "optional": {"eligible": {mix.NEW: 0, mix.REPEAT: 1}, "taken": {mix.NEW: 0, mix.REPEAT: 1}}})
        self.assertNotIn("bands", found)

    def test_prior_counts(self):
        answers = [{"broader": None, "isco_path": []}, {"broader": "animator", "isco_path": []}, {"broader": None, "isco_path": []}]
        self.assertEqual(mix.prior_counts("occupation-hierarchy", answers), {"rows": 3, "'broader' is null": 2})
        self.assertEqual(mix.prior_counts("occupation-hierarchy", []), {"rows": 0, "'broader' is null": 0})
        full, short = ["s%d" % i for i in range(requirements_gold.SKILL_CAP)], ["s0"]
        lists = [{"essential_skills": full, "essential_knowledge": [], "optional_skills": short, "optional_knowledge": []},
                 {"essential_skills": short, "essential_knowledge": [], "optional_skills": full, "optional_knowledge": []},
                 {"essential_skills": full, "essential_knowledge": [], "optional_skills": full, "optional_knowledge": []}]
        counts = mix.prior_counts(requirements_gold.ROLE, lists)
        self.assertEqual([counts[name] for name, _ in mix.PRIORS[requirements_gold.ROLE]], [2, 2])
        self.assertEqual(mix.prior_counts(requirements_gold.BUCKET, [{"optional_skills": ["a"]}, {"optional_skills": ["a", "b"]},
                                                                     {"essential_knowledge": []}])["the list has one item"], 1)
        relation = mix.prior_counts(requirements_gold.RELEVANCE, [{"relation": "optional"}] * 3 + [{"relation": "unrelated"}])
        self.assertEqual(relation, {"rows": 4, "'relation' is essential": 0, "'relation' is optional": 3, "'relation' is unrelated": 1})
        self.assertEqual(mix.prior_counts("skill-occupations", [{"occupations": ["a", "b"]}, {"occupations": ["a"]}])["two occupations"], 1)
        self.assertEqual(mix.prior_counts("us-esco-crosswalk", [{"esco": [{"occupation": "a"}]}])["one ESCO occupation"], 1)
        self.assertEqual(mix.prior_counts("skill-normalise", [{"reuse": "occupation-specific"}, {"reuse": "transversal"}])
                         ["'reuse' is occupation-specific"], 1)

    def test_priors_set_the_mix_beside_the_eval_rows(self):
        mine = {"occupation-hierarchy": {"rows": 50, "'broader' is null": 31}}
        theirs = {"occupation-hierarchy": {"rows": 20, "'broader' is null": 9}, "skill-occupations": {"rows": 5, "two occupations": 1}}
        found = mix.priors(mine, theirs)
        self.assertEqual(found["tasks"], {"occupation-hierarchy": {
            "rows": {"mix": 50, "gold_eval_rows": 20},
            "share_of_rows": {"'broader' is null": {"mix": 0.62, "gold_eval_rows": 0.45, "difference": 0.17}}}})
        self.assertIn("broader_named", found["note"])
        self.assertIn("recall_asked", found["note"])
        self.assertEqual(mix.priors(mine, {})["tasks"]["occupation-hierarchy"]["share_of_rows"]["'broader' is null"]["gold_eval_rows"], 0.0)

    def test_every_task_of_priors_is_a_gold_task(self):
        self.assertLessEqual(set(mix.PRIORS), {task for task, _, _ in CAPS})


class Checks(unittest.TestCase):
    def rows(self):
        return [normalise_row("2D animation artist", "animator", "aaa"), normalise_row("welding hand", "welder", "bbb")]

    def trips(self, rows, held=None, reason=all_train, says=""):
        with self.assertRaises(mix.MixError) as caught:
            mix.check_rows(rows, held or no_held(), reason)
        self.assertIn(says, str(caught.exception))

    def test_clean_rows_pass(self):
        counts = mix.check_rows(self.rows(), no_held(), all_train)
        self.assertEqual(counts["rows"], 2)
        self.assertEqual(counts["concept_mentions"], {"esco_occupations": 2})

    def test_a_row_of_another_split(self):
        rows = self.rows()
        rows[1]["split"] = "eval_b"
        self.trips(rows, says="split is not train")
        del rows[1]["split"]
        self.trips(rows, says="split is not train")

    def test_an_id_twice(self):
        rows = self.rows()
        rows[1]["id"] = rows[0]["id"]
        self.trips(rows, says="id twice")

    def test_a_user_text_twice(self):
        rows = self.rows()
        rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"]
        self.trips(rows, says="user text twice")

    def test_a_user_text_twice_after_folding(self):
        rows = self.rows()
        rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"].upper().replace(" ", "  ")
        self.trips(rows, says="user text twice after folding")

    def test_a_user_text_twice_up_to_a_hyphen(self):
        rows = [normalise_row("baby sitter", "babysitter", "aaa", wording=1), normalise_row("baby-sitter", "au pair", "bbb", wording=1)]
        self.trips(rows, says="user text twice after folding")
        self.trips(rows[:1], no_held(folded=[rows[1]["messages"][0]["content"]]), says="user text of an eval row after folding")

    def test_a_row_of_the_held_out_wording(self):
        rows = self.rows() + [normalise_row("pipe fitter", "plumber", "ccc", wording=HELD_WORDING)]
        self.trips(rows, says="held-out wording")

    def test_two_answers_to_inputs_a_space_apart(self):
        rows = self.rows() + [normalise_row("hand carver", "stone engraver", "ccc", wording=0),
                              normalise_row("handcarver", "woodcarver", "ddd", wording=2)]
        self.trips(rows, says="two answers to one input up to punctuation and spaces: 2 row(s)")
        rows[3] = normalise_row("handcarver", "stone engraver", "ccc", wording=2)  # two spellings, one answer
        self.assertEqual(mix.check_rows(rows, no_held(), all_train)["rows"], 4)

    def test_an_eval_input_a_space_apart(self):
        rows = self.rows() + [normalise_row("delivery woman", "postman/postwoman", "ccc", wording=1)]
        asked = {"title-normalise": {mix.item_key("title-normalise", "en", {"title": "deliverywoman"}, spaces=False)}}
        self.trips(rows, no_held(keys=asked), says="input of an eval row up to punctuation and spaces")
        other = {"title-pivot": asked["title-normalise"]}  # inputs are compared inside one task
        self.assertEqual(mix.check_rows(rows, no_held(keys=other), all_train)["rows"], 3)

    def test_a_row_without_a_source(self):
        rows = self.rows()
        del rows[0]["source"]
        self.trips(rows, says="no source")

    def test_an_eval_id(self):
        rows = self.rows()
        self.trips(rows, no_held(ids=[rows[1]["id"]]), says="id of an eval row")

    def test_an_eval_user_text(self):
        rows = self.rows()
        user = rows[0]["messages"][0]["content"]
        self.trips(rows, no_held(users=[user]), says="user text of an eval row")
        self.trips(rows, no_held(folded=[user.replace("animation", "ANIMATIÓN")]), says="user text of an eval row after folding")

    def test_a_held_out_concept(self):
        held = BASE + "bbb"
        self.trips(self.rows(), reason=lambda c: "eval_a ESCO occupation" if c == held else None,
                   says="held-out concept (eval_a ESCO occupation)")

    def test_a_concept_of_an_unknown_kind(self):
        """Runs without the source data: no row names an ESCO or O*NET concept, so nothing is looked up."""
        self.assertEqual(mix.held_out_reason("isco:2166"), "concept of a kind the split cannot be recomputed for")
        rows = self.rows()
        rows[0]["concepts"], rows[1]["concepts"] = ["isco:2166"], []
        self.trips(rows, reason=mix.held_out_reason, says="kind the split cannot be recomputed for")

    def test_a_concept_held_out_in_one_family_of_tasks_only(self):
        """A 'seen' code: a train concept in a title row, refused in a row of a requirement task."""
        seen = "11-1011.00"
        title = example("us-describe-occupation", "en", "train", "Describe Chief Executives.", "They lead.", [seen], "onet-31.0")
        asked = requirement_row("us-role-tasks", 0, concepts=[seen], answer={"tasks": ["Lead."]})

        def in_task(task, concept):
            return "requirements held out (seen)" if task in mix.REQUIREMENT_TASKS and concept == seen else None

        self.assertEqual(mix.check_rows([title], no_held(), all_train, in_task)["rows"], 1)
        with self.assertRaises(mix.MixError) as caught:
            mix.check_rows([title, asked], no_held(), all_train, in_task)
        self.assertIn("held-out concept (requirements held out (seen)): 1 row(s)", str(caught.exception))
        self.assertIn("us-role-tasks", str(caught.exception))
        self.assertNotIn("us-describe-occupation", str(caught.exception))
        self.assertEqual(mix.check_rows([title, asked], no_held(), all_train)["rows"], 2)  # no task rule, no refusal
        counts = mix.check_rows([title, requirement_row("us-role-tasks", 0, concepts=["13-1011.00"])], no_held(),
                                all_train, lambda task, concept: None)
        self.assertEqual(counts["onet_codes_checked_as_requirement_concepts"], 1)

    def test_the_reason_a_requirement_row_may_not_name_a_code(self):
        """Runs without the source data: the title table and the builder's class are made up."""
        classes = {"11-1011.00": "train", "13-1011.00": "seen", "15-1011.00": "eval_b", "17-1011.00": "twin",
                   "19-1011.00": "train"}
        with mock.patch.object(us_gold, "onet", lambda: dict.fromkeys(classes, ("t", "d"))), \
                mock.patch.object(us_req_gold, "req_class", classes.get):
            self.assertIsNone(mix.requirement_reason("11-1011.00"))
            self.assertIn("(seen)", mix.requirement_reason("13-1011.00"))
            self.assertIn("(eval_b)", mix.requirement_reason("15-1011.00"))
            self.assertIn("(twin)", mix.requirement_reason("17-1011.00"))
            self.assertIn("eval row of the requirement tasks", mix.requirement_reason("19-1011.00", {"19-1011.00"}))
            self.assertEqual(mix.requirement_reason("99-9999.00"), "unknown O*NET-SOC code")
            self.assertIsNone(mix.requirement_reason(BASE + "aaa"))
            held = no_held()._replace(req_codes=frozenset({"19-1011.00"}))
            reason = mix.task_reason(held)
            self.assertIsNone(reason("us-describe-occupation", "13-1011.00"))  # a title task trains on a seen code
            self.assertIn("(seen)", reason("us-preparation", "13-1011.00"))
            self.assertIn("eval row", reason("us-task-choice", "19-1011.00"))
            self.assertIsNone(reason("us-task-choice", "11-1011.00"))

    def test_the_eval_codes_are_kept_per_family_of_tasks(self):
        """An eval row of a requirement task on a code is no reason to refuse that code in a title row."""
        with tempfile.TemporaryDirectory() as folder:
            for task, row in (
                    ("us-describe-occupation", example("us-describe-occupation", "en", "eval_a", "Describe Actuaries.",
                                                       "They count.", ["15-2011.00"], "onet-31.0")),
                    ("us-role-tasks", requirement_row("us-role-tasks", 0, split="eval_b", concepts=["11-1011.00"])),
                    ("us-task-choice", requirement_row("us-task-choice", 5, split="eval_a",
                                                       concepts=["13-1011.00", "15-2011.00"]))):
                d = Path(folder) / task
                d.mkdir()
                (d / (row["split"] + ".jsonl")).write_text(json.dumps(row) + "\n", encoding="utf-8")
            held = mix.eval_index(folder)
        self.assertEqual(held.codes, {"15-2011.00"})
        self.assertEqual(held.req_codes, {"11-1011.00", "13-1011.00", "15-2011.00"})
        self.assertEqual(held.rows, 3)
        self.assertEqual(held.wordings["us-task-choice"], {"seen": 0, "unseen": 1})
        self.assertEqual(held.wordings["us-role-tasks"], {"seen": 1, "unseen": 0})

    def test_malformed_messages(self):
        for damage, says in (
            (lambda r: r["messages"].append({"role": "user", "content": "more"}), "not two messages"),
            (lambda r: r["messages"][1].update(role="model"), "user then assistant"),
            (lambda r: r["messages"][0].update(name="x"), "user then assistant"),
            (lambda r: r["messages"][1].update(content=""), "empty or non-text"),
            (lambda r: r["messages"][1].update(content={"a": 1}), "empty or non-text"),
            (lambda r: r.update(id=""), "id, task or lang missing"),
        ):
            rows = self.rows()
            damage(rows[0])
            self.trips(rows, says=says)


SMALL_CAPS = (("title-normalise", {"en": 4}, "made up"),)


def write_gold(folder, train, held):
    d = Path(folder) / "gold" / "title-normalise"
    d.mkdir(parents=True)
    for name, rows in (("train", train), ("eval_a", held), ("eval_b", [])):
        with open(d / (name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def made_up_train():
    rows = []
    for c in range(3):
        rows += [normalise_row("title %d of job %d" % (k, c), "job %d" % c, "c%d" % c) for k in range(3)]
    return rows


def stubbed(test):
    """Run a whole build with one made-up task and without the ESCO files.

    A handful of rows cannot keep the shares of six wordings, so the limit on
    their drift is lifted here; test_wordings_keep_their_shares holds it on the
    mix as built.
    """
    def run(self):
        with mock.patch.object(mix, "CAPS", SMALL_CAPS), \
                mock.patch.object(mix, "TEMPLATE_DRIFT_LIMIT", 1.0), \
                mock.patch.object(mix, "held_out_reason", lambda concept, codes=(): None), \
                mock.patch.object(mix, "subjects", lambda rows: {}), \
                tempfile.TemporaryDirectory() as folder:
            test(self, Path(folder))
    return run


def file_hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir())}


class WholeBuild(unittest.TestCase):
    held = [normalise_row("someone else", "other job", "zzz", split="eval_a")]

    @stubbed
    def test_files_and_manifest(self, folder):
        write_gold(folder, made_up_train(), self.held)
        manifest = mix.build(out=folder)
        out = folder / "mix" / MIX_NAME
        rows = list(mix.read_jsonl(out / "train.jsonl"))
        bare = list(mix.read_jsonl(out / "train.messages.jsonl"))
        self.assertEqual(len(rows), 4)
        self.assertEqual(manifest["rows"], 4)
        self.assertEqual([list(r) for r in rows], [["id", "task", "lang", "source", "messages"]] * 4)
        self.assertEqual({r["source"] for r in rows}, {"esco-1.2.1"})
        self.assertEqual([r["messages"] for r in rows], [r["messages"] for r in bare])
        self.assertEqual([set(r) for r in bare], [{"messages"}] * 4)
        gold = {r["id"]: r["messages"] for r in made_up_train()}
        for r in rows:
            self.assertEqual(r["messages"], gold[r["id"]])
        self.assertEqual(len({r["messages"][1]["content"] for r in rows}), 3)  # every concept before any twice
        self.assertEqual(json.loads((out / "manifest.json").read_text(encoding="utf-8")), manifest)
        hashes = file_hashes(out)
        for name, found in manifest["files"].items():
            self.assertEqual(found["sha256"], hashes[name])
        self.assertEqual(manifest["tasks"]["title-normalise"]["by_language"]["en"]["concepts_covered"], 3)
        self.assertEqual(manifest["reserved"], RESERVED)
        self.assertNotIn(str(folder), json.dumps(manifest))
        self.assertEqual(manifest["trainer"]["conversation_field"], "messages")
        self.assertEqual(manifest["trainer"]["loss"], "assistant tokens only")
        self.assertEqual(manifest["trainer"]["why"]["epoch_tokens"]["real"], manifest["lengths"]["tokens_estimate"]["sum"])
        self.assertEqual(manifest["attribution"]["rows_by_source"], {"esco-1.2.1": 4})
        self.assertIn("ESCO", manifest["attribution"]["text"])
        self.assertEqual(manifest["reserved_use"]["rows"], 0)
        self.assertEqual(manifest["held_wording"]["gold_eval_rows"], {"title-normalise": {"seen": 1, "unseen": 0}})
        self.assertEqual(manifest["priors"]["tasks"], {})  # no task of PRIORS among the made-up ones
        self.assertEqual(manifest["trainer"]["max_sequence_tokens_at_least"], MAX_SEQUENCE_TOKENS)

    @stubbed
    def test_the_held_out_wording_is_left_out(self, folder):
        """Every job has one title written with the held-out wording; none of them is trained on,
        and the manifest counts them."""
        train = made_up_train() + [normalise_row("held title of job %d" % c, "job %d" % c, "c%d" % c, wording=HELD_WORDING)
                                   for c in range(3)]
        write_gold(folder, train, self.held + [normalise_row("unseen prompt", "other job", "zzz", "eval_a", wording=HELD_WORDING)])
        with mock.patch.object(mix, "CAPS", (("title-normalise", ALL, "made up"),)):
            manifest = mix.build(out=folder)
        rows = list(mix.read_jsonl(folder / "mix" / MIX_NAME / "train.jsonl"))
        self.assertEqual(len(rows), 9)
        self.assertEqual({mix.wording_status(r["task"], r["lang"], r["messages"][0]["content"]) for r in rows}, {"seen"})
        found = manifest["tasks"]["title-normalise"]["by_language"]["en"]
        self.assertEqual((found["available"], found["held_wording"], found["eligible"], found["taken"]), (12, 3, 9, 9))
        self.assertEqual(manifest["held_wording"]["train_rows_left_out"], 3)
        self.assertEqual(manifest["held_wording"]["train_rows_with_it"], 3)
        self.assertEqual(manifest["held_wording"]["gold_eval_rows"], {"title-normalise": {"seen": 1, "unseen": 1}})
        self.assertEqual(manifest["totals"]["gold_held_wording"], 3)

    @stubbed
    def test_inputs_that_would_teach_two_answers_are_set_aside(self, folder):
        """'frame maker' and 'frame-maker' name two jobs, 'pipe fitter' is asked twice with one
        answer, and 'Mind-Reader' is what an eval row asks about another job."""
        train = made_up_train() + [
            normalise_row("frame maker", "job 0", "c0", wording=0), normalise_row("frame-maker", "job 1", "c1", wording=2),
            normalise_row("pipe fitter", "job 2", "c2", wording=1), normalise_row("pipe-fitter", "job 2", "c2", wording=3),
            normalise_row("mind reader", "job 0", "c0", wording=4)]
        write_gold(folder, train, self.held + [normalise_row("Mind-Reader", "other job", "zzz", "eval_a", wording=0)])
        with mock.patch.object(mix, "CAPS", (("title-normalise", ALL, "made up"),)):
            manifest = mix.build(out=folder)
        rows = list(mix.read_jsonl(folder / "mix" / MIX_NAME / "train.jsonl"))
        users = " ".join(r["messages"][0]["content"] for r in rows)
        self.assertEqual(len(rows), 10)
        self.assertNotIn("frame", users)
        self.assertNotIn("mind reader", users)
        self.assertEqual(users.count("pipe fitter") + users.count("pipe-fitter"), 1)
        self.assertEqual(manifest["tasks"]["title-normalise"]["by_language"]["en"]["set_aside"],
                         {mix.EVAL_INPUT: 1, mix.SAME_ANSWER: 1, mix.OTHER_ANSWER: 2})
        self.assertEqual(manifest["totals"]["gold_set_aside"],
                         {mix.EVAL_INPUT: 1, mix.OTHER_ANSWER: 2, mix.SAME_ANSWER: 1, mix.SHARED_TITLE: 0})

    @stubbed
    def test_inputs_a_space_apart(self, folder):
        """'hand carver' and 'handcarver' name two jobs and both go; 'shoe maker' and 'shoemaker'
        name one and both stay; 'delivery woman' is what an eval row asks, written 'deliverywoman'."""
        train = made_up_train() + [
            normalise_row("hand carver", "job 0", "c0", wording=0), normalise_row("handcarver", "job 1", "c1", wording=2),
            normalise_row("shoe maker", "job 2", "c2", wording=1), normalise_row("shoemaker", "job 2", "c2", wording=3),
            normalise_row("delivery woman", "job 0", "c0", wording=4)]
        write_gold(folder, train, self.held + [normalise_row("deliverywoman", "other job", "zzz", "eval_a", wording=0)])
        with mock.patch.object(mix, "CAPS", (("title-normalise", ALL, "made up"),)):
            manifest = mix.build(out=folder)
        rows = list(mix.read_jsonl(folder / "mix" / MIX_NAME / "train.jsonl"))
        users = " ".join(r["messages"][0]["content"] for r in rows)
        self.assertEqual(len(rows), 11)
        self.assertNotIn("carver", users)
        self.assertNotIn("delivery", users)
        self.assertEqual((users.count("shoe maker"), users.count("shoemaker")), (1, 1))
        self.assertEqual(manifest["tasks"]["title-normalise"]["by_language"]["en"]["set_aside"],
                         {mix.EVAL_INPUT: 1, mix.OTHER_ANSWER: 2})

    @stubbed
    def test_a_title_of_the_candidates_task_a_space_apart(self, folder):
        train = made_up_train() + [normalise_row("Co-Pilot", "job 0", "c0", wording=0)]
        write_gold(folder, train, self.held)
        d = folder / "gold" / "title-candidates"
        d.mkdir(parents=True)
        user = occupations_gold.TEMPLATES["title-candidates"]["en"][0].replace("{title}", "Copilot")
        shared = example("title-candidates", "en", "train", user, {"occupations": []}, [BASE + "c0", BASE + "c1"], "esco-1.2.1")
        (d / "train.jsonl").write_text(json.dumps(shared) + "\n", encoding="utf-8")
        with mock.patch.object(mix, "CAPS", (("title-normalise", ALL, "made up"),)):
            manifest = mix.build(out=folder)
        self.assertEqual(manifest["rows"], 9)
        self.assertEqual(manifest["tasks"]["title-normalise"]["by_language"]["en"]["set_aside"], {mix.SHARED_TITLE: 1})

    @stubbed
    def test_a_title_of_the_candidates_task_is_no_single_answer_row(self, folder):
        train = made_up_train() + [normalise_row("screen-printer", "job 0", "c0", wording=0)]
        write_gold(folder, train, self.held)
        d = folder / "gold" / "title-candidates"
        d.mkdir(parents=True)
        user = occupations_gold.TEMPLATES["title-candidates"]["en"][0].replace("{title}", "Screen printer")
        shared = example("title-candidates", "en", "eval_b", user, {"occupations": []}, [BASE + "c0", BASE + "zzz"], "esco-1.2.1")
        (d / "eval_b.jsonl").write_text(json.dumps(shared) + "\n", encoding="utf-8")
        with mock.patch.object(mix, "CAPS", (("title-normalise", ALL, "made up"),)):
            manifest = mix.build(out=folder)
        self.assertEqual(manifest["rows"], 9)
        self.assertEqual(manifest["tasks"]["title-normalise"]["by_language"]["en"]["set_aside"], {mix.SHARED_TITLE: 1})

    @stubbed
    def test_the_ceiling_per_concept_holds_below_the_cap(self, folder):
        train = [normalise_row("title %02d of the big job" % k, "big job", "big") for k in range(20)] + made_up_train()
        write_gold(folder, train, self.held)
        with mock.patch.object(mix, "CAPS", (("title-normalise", {"en": 1000}, "made up"),)), \
                mock.patch.dict(mix.PER_CONCEPT, {"title-normalise": 6}):
            manifest = mix.build(out=folder)
        found = manifest["tasks"]["title-normalise"]["by_language"]["en"]
        self.assertEqual((found["eligible"], found["taken"], found["most_rows_of_one_concept"]), (29, 15, 6))
        self.assertEqual(manifest["tasks"]["title-normalise"]["per_concept"], 6)

    @stubbed
    def test_two_builds_write_the_same_bytes(self, folder):
        write_gold(folder, made_up_train(), self.held)
        mix.build(out=folder)
        first = file_hashes(folder / "mix" / MIX_NAME)
        write_gold(folder / "again", made_up_train()[::-1], self.held)
        mix.build(out=folder / "again")
        second = file_hashes(folder / "again" / "mix" / MIX_NAME)
        self.assertEqual(first["train.jsonl"], second["train.jsonl"])
        self.assertEqual(first["train.messages.jsonl"], second["train.messages.jsonl"])

    @stubbed
    def test_a_build_without_writing_and_its_check(self, folder):
        """What --check does: the manifest of a build that writes nothing is the one a build
        writes, and check() names every file that is not that build's."""
        write_gold(folder, made_up_train(), self.held)
        out = folder / "mix" / MIX_NAME
        dry = mix.build(out=folder, write=False)
        self.assertFalse((folder / "mix").exists())
        self.assertEqual(mix.check(dry, out), ["train.jsonl", "train.messages.jsonl", "manifest.json"])
        written = mix.build(out=folder)
        self.assertEqual(dry, written)
        self.assertEqual(mix.check(dry, out), [])
        self.assertEqual((out / "manifest.json").read_text(encoding="utf-8"), mix.manifest_text(dry))
        before = file_hashes(out)
        with (out / "train.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n")
        self.assertEqual(mix.check(dry, out), ["train.jsonl"])
        (out / "train.jsonl").write_text((out / "train.messages.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(mix.check(dry, out), ["train.jsonl"])
        mix.build(out=folder)
        self.assertEqual(file_hashes(out), before)
        (out / "manifest.json").write_text(mix.manifest_text(dict(dry, rows=5)), encoding="utf-8")
        self.assertEqual(mix.check(dry, out), ["manifest.json"])

    @stubbed
    def test_the_command_checks_and_says_so_with_its_exit_code(self, folder):
        write_gold(folder, made_up_train(), self.held)

        def run(*argv):
            said, complained = io.StringIO(), io.StringIO()
            with mock.patch.object(mix, "OUT", folder), contextlib.redirect_stdout(said), contextlib.redirect_stderr(complained):
                return mix.main(list(argv)), said.getvalue(), complained.getvalue()
        code, _, complained = run("--check")
        self.assertEqual(code, 1)  # nothing is built yet
        self.assertIn("train.jsonl", complained)
        self.assertFalse((folder / "mix").exists())
        code, said, _ = run()
        self.assertEqual(code, 0)
        self.assertIn("maximum length at least", said)
        before = file_hashes(folder / "mix" / MIX_NAME)
        code, said, _ = run("--check")
        self.assertEqual((code, file_hashes(folder / "mix" / MIX_NAME)), (0, before))
        self.assertIn("fresh build", said)
        (folder / "gold" / "title-normalise" / "eval_a.jsonl").write_text("", encoding="utf-8")
        code, _, complained = run("--check")  # a rule that stops the build is an exit code, not a traceback
        self.assertEqual(code, 1)
        self.assertIn("no eval row", complained)

    @stubbed
    def test_a_train_row_that_is_an_eval_input_stops_the_build(self, folder):
        train = made_up_train()[:4]
        leaked = dict(train[0], split="eval_a")
        write_gold(folder, train, [leaked])
        with self.assertRaises(mix.MixError):
            mix.build(out=folder)

    @stubbed
    def test_an_eval_row_in_the_train_file_stops_the_build(self, folder):
        train = made_up_train()
        train[2]["split"] = "eval_b"
        write_gold(folder, train, self.held)
        with self.assertRaises(mix.MixError):
            mix.build(out=folder)

    @stubbed
    def test_no_eval_files_stops_the_build(self, folder):
        write_gold(folder, made_up_train(), [])
        with self.assertRaises(mix.MixError):
            mix.build(out=folder)

    @stubbed
    def test_extra_rows_are_appended_under_another_name(self, folder):
        write_gold(folder, made_up_train(), self.held)
        extra = folder / "cv.jsonl"
        more = [example("cv-reading", "pt", "train", "Lê este currículo: %d" % i, {"jobs": []}, [], "synthetic") for i in range(5)]
        extra.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in more), encoding="utf-8")
        with self.assertRaises(mix.MixError):
            mix.build(extra=[extra], out=folder)  # the gold name is for the gold tasks alone
        with self.assertRaises(mix.MixError):
            mix.build("Bad Name", extra=[extra], out=folder)
        manifest = mix.build("gold-v1-cv", extra=[extra], out=folder)
        self.assertEqual(manifest["rows"], 9)
        self.assertEqual(manifest["totals"]["by_task"], {"title-normalise": 4, "cv-reading": 5})
        self.assertEqual(manifest["totals"]["by_language"], {"en": 4, "pt": 5})
        self.assertEqual(manifest["extra"][0]["file"], "cv.jsonl")
        self.assertEqual(manifest["checks"]["counts"]["rows_without_concepts"], 5)
        used = manifest["reserved_use"]
        self.assertEqual(used["rows"], 5)
        self.assertEqual(used["tokens_estimate"], manifest["tasks"]["cv-reading"]["lengths"]["tokens_estimate"]["sum"])
        self.assertEqual(used["tokens_estimate"] + used["gold_tokens_estimate"], manifest["lengths"]["tokens_estimate"]["sum"])
        self.assertTrue(used["within_rows"] and used["within_tokens"])
        self.assertEqual(manifest["nature"]["added_with_extra"]["rows"], 5)
        self.assertEqual(manifest["attribution"]["rows_by_source"], {"esco-1.2.1": 4, "synthetic": 5})
        self.assertTrue(any("cv-reading" in line for line in mix.table(manifest)))
        self.assertTrue(any("cv-reading" in line for line in mix.token_table(manifest)))
        rows = list(mix.read_jsonl(folder / "mix" / "gold-v1-cv" / "train.jsonl"))
        self.assertEqual(Counter(r["task"] for r in rows), {"title-normalise": 4, "cv-reading": 5})
        self.assertEqual({r["id"] for r in rows if r["task"] == "title-normalise"},
                         {r["id"] for r in mix.read_jsonl(self.gold_only(folder) / "train.jsonl")})

    def gold_only(self, folder):
        mix.build(out=folder)
        return folder / "mix" / MIX_NAME

    @stubbed
    def test_extra_rows_are_checked_too(self, folder):
        write_gold(folder, made_up_train(), self.held)
        extra = folder / "cv.jsonl"
        for bad in (
            example("cv-reading", "en", "eval_a", "Read this", {}, [], "synthetic"),  # not a train row
            example("title-normalise", "en", "train", "Read this", {}, [], "synthetic"),  # a capped gold task
            dict(example("cv-reading", "en", "train", "Read this", {}, [], "synthetic"), id=self.held[0]["id"]),
            dict(example("cv-reading", "en", "train", "Read this", {}, [], "synthetic"), source=""),  # no credit
        ):
            extra.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(mix.MixError):
                mix.build("with-cv", extra=[extra], out=folder)


# ---------------------------------------------------------------------------
# The mix as built.
# ---------------------------------------------------------------------------


def built():
    return (MIX_DIR / "manifest.json").is_file() and (MIX_DIR / "train.jsonl").is_file()


def estimate(row):
    return mix.tokens(len(row["messages"][0]["content"]) + len(row["messages"][1]["content"]))


@unittest.skipUnless(built(), "no mix under out/mix/%s" % MIX_NAME)
class Built(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((MIX_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.rows = list(mix.read_jsonl(MIX_DIR / "train.jsonl"))

    def test_counts_are_the_manifest_s(self):
        m = self.manifest
        self.assertEqual(len(self.rows), m["rows"])
        self.assertEqual(dict(Counter(r["task"] for r in self.rows)), m["totals"]["by_task"])
        self.assertEqual(dict(Counter(r["lang"] for r in self.rows)), m["totals"]["by_language"])
        cells = Counter((r["task"], r["lang"]) for r in self.rows)
        for task, entry in m["tasks"].items():
            self.assertEqual(sum(f["taken"] for f in entry["by_language"].values()), entry["taken"])
            self.assertEqual(sum(f["available"] for f in entry["by_language"].values()), entry["available"])
            self.assertEqual(entry["distinct_answers"],
                             len({r["messages"][1]["content"] for r in self.rows if r["task"] == task}))
            for lang, found in entry["by_language"].items():
                self.assertEqual(cells[(task, lang)], found["taken"], (task, lang))
                self.assertLessEqual(found["taken"], found["eligible"])
                self.assertEqual(found["available"],
                                 found["eligible"] + found["held_wording"] + sum(found["set_aside"].values()), (task, lang))
                self.assertLessEqual(found["concepts_covered"], found["concepts_eligible"])
                self.assertLessEqual(found["concepts_eligible"], found["concepts_available"])
        t = m["totals"]
        self.assertEqual(t["gold_taken"], m["rows"])
        self.assertEqual(t["gold_available"], t["gold_eligible"] + t["gold_held_wording"] + sum(t["gold_set_aside"].values()))

    def test_the_total_is_in_the_range_asked_for(self):
        self.assertGreaterEqual(self.manifest["rows"], 95000)
        self.assertLessEqual(self.manifest["rows"], 125000)

    def test_hashes_are_the_manifest_s(self):
        for name, found in self.manifest["files"].items():
            data = (MIX_DIR / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), found["sha256"], name)
            self.assertEqual(len(data), found["bytes"], name)

    def test_the_two_files_are_aligned(self):
        bare = list(mix.read_jsonl(MIX_DIR / "train.messages.jsonl"))
        self.assertEqual(len(bare), len(self.rows))
        for full, short in zip(self.rows, bare):
            self.assertEqual(set(short), {"messages"})
            self.assertEqual(short["messages"], full["messages"])

    def test_row_format(self):
        for r in self.rows:
            self.assertEqual(list(r), ["id", "task", "lang", "source", "messages"])
            self.assertTrue(isinstance(r["source"], str) and r["source"])
            self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"])
            self.assertTrue(all(set(m) == {"role", "content"} and isinstance(m["content"], str) and m["content"].strip()
                                for m in r["messages"]))

    def test_every_row_names_its_source_and_the_manifest_carries_the_credits(self):
        credits = self.manifest["attribution"]
        self.assertEqual(dict(Counter(r["source"] for r in self.rows)), credits["rows_by_source"])
        self.assertEqual(set(credits["rows_by_source"]), {"esco-1.2.1", "onet-31.0", "esco-onet-crosswalk-1"})
        for name in ("ESCO", "European Commission", "O*NET", "USDOL/ETA", "CC BY 4.0", "ISCO-08", "International Labour"):
            self.assertIn(name, credits["text"])

    def test_no_id_and_no_user_text_twice(self):
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({r["messages"][0]["content"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({mix.fold_punctuation(r["messages"][0]["content"]) for r in self.rows}), len(self.rows))

    def test_no_input_twice_up_to_punctuation(self):
        """Whatever the wording: a task and language ask about one input once."""
        keys = Counter()
        for r in self.rows:
            slots = mix.read_prompt(r["task"], r["lang"], r["messages"][0]["content"])[1]
            keys[(r["task"], mix.item_key(r["task"], r["lang"], slots))] += 1
        self.assertEqual([k for k, n in keys.items() if n > 1], [])

    def test_no_two_answers_to_inputs_a_space_apart(self):
        """'hand carver' and 'handcarver' may both be rows only when they have one answer."""
        answers, twins = defaultdict(set), Counter()
        for r in self.rows:
            slots = mix.read_prompt(r["task"], r["lang"], r["messages"][0]["content"])[1]
            tight = (r["task"], mix.item_key(r["task"], r["lang"], slots, spaces=False))
            answers[tight].add(r["messages"][1]["content"])
            twins[tight] += 1
        self.assertEqual([k for k, found in answers.items() if len(found) > 1], [])
        self.assertGreater(sum(n > 1 for n in twins.values()), 0)  # the spellings with one answer are kept

    def test_no_row_has_the_held_out_wording(self):
        seen = Counter()
        for r in self.rows:
            wording = mix.read_prompt(r["task"], r["lang"], r["messages"][0]["content"])[0]
            self.assertIsNotNone(wording, r["id"])
            self.assertFalse(mix.is_held(wording), r["id"])
            seen[(r["task"], r["lang"], wording)] += 1
        held = self.manifest["held_wording"]
        self.assertEqual(held["place"], HELD_WORDING)
        self.assertEqual(len(seen), held["prompt_skeletons_trained_on"])
        for (task, lang), found in mix.wordings().items():  # and every other wording of every task is there
            for wording, _, _ in found:
                self.assertEqual((task, lang, wording) in seen, not mix.is_held(wording), (task, lang, wording))
        self.assertGreater(held["train_rows_left_out"], 0)
        self.assertEqual(held["train_rows_left_out"], self.manifest["totals"]["gold_held_wording"])
        self.assertGreaterEqual(held["train_rows_with_it"], held["train_rows_left_out"])
        for task, _, _ in CAPS:  # the eval files do have rows of that wording to score
            self.assertGreater(held["gold_eval_rows"][task]["unseen"], 0, task)
            self.assertGreater(held["gold_eval_rows"][task]["seen"], 0, task)

    def test_order_is_the_hash_of_the_id(self):
        ids = [r["id"] for r in self.rows]
        self.assertEqual(ids, sorted(ids, key=lambda i: (mix.rank("shuffle|" + i), i)))
        tasks = [r["task"] for r in self.rows[:200]]
        self.assertGreaterEqual(len(set(tasks)), 12)  # interleaved, not task after task

    def test_caps_hold(self):
        caps = {task: cap for task, cap, _ in CAPS}
        self.assertEqual(self.manifest["caps"], {t: mix.cap_as_data(c) for t, c in caps.items()})
        self.assertEqual(self.manifest["per_concept"], PER_CONCEPT)
        for task, entry in self.manifest["tasks"].items():
            cap, cells, ceiling = caps[task], entry["by_language"], PER_CONCEPT.get(task)
            self.assertEqual(entry["per_concept"], ceiling)
            for lang, found in cells.items():
                if ceiling is not None:
                    self.assertLessEqual(found["most_rows_of_one_concept"], ceiling, (task, lang))
                if cap is ALL and ceiling is None:
                    self.assertEqual(found["taken"], found["eligible"], (task, lang))
                elif isinstance(cap, dict):
                    most = min(cap[lang], found["eligible"])
                    self.assertLessEqual(found["taken"], most, (task, lang))
                    if found["taken"] < most:  # only the ceiling may keep a cell under its cap
                        self.assertEqual(found["most_rows_of_one_concept"], ceiling, (task, lang))
            if isinstance(cap, int):
                self.assertEqual(entry["taken"], min(cap, sum(f["eligible"] for f in cells.values())), task)
                self.assertLessEqual(max(f["taken"] for f in cells.values()) - min(f["taken"] for f in cells.values()), 1)

    def test_strata_are_balanced(self):
        for task in STRATA:
            for lang, found in self.manifest["tasks"][task]["by_language"].items():
                taken = found["strata"]["taken"]
                short = [s for s, n in found["strata"]["eligible"].items() if n == taken.get(s, 0)]
                rest = [n for s, n in taken.items() if s not in short]
                if rest:  # under the cap ALL every stratum is taken whole (us-preparation) and nothing is spread
                    self.assertLessEqual(max(rest) - min(rest), 1, (task, lang))
                else:
                    self.assertEqual(taken, found["strata"]["eligible"], (task, lang))

    def test_every_concept_before_any_twice(self):
        for task, cap, _ in CAPS:
            if cap is ALL or task in NOVEL_FIRST:  # there the new rows go first, whoever's they are
                continue
            for lang, found in self.manifest["tasks"][task]["by_language"].items():
                if found["taken"] == found["eligible"]:
                    continue
                if found["taken"] <= found["concepts_eligible"] and task not in STRATA:
                    self.assertEqual(found["concepts_covered"], found["taken"], (task, lang))
                    self.assertEqual(found["most_rows_of_one_concept"], 1, (task, lang))
                if found["taken"] >= found["concepts_eligible"]:
                    self.assertEqual(found["concepts_covered"], found["concepts_eligible"], (task, lang))

    def test_new_rows_go_before_repeats(self):
        for task in NOVEL:
            for lang, found in self.manifest["tasks"][task]["by_language"].items():
                eligible, taken = found["novelty"]["eligible"], found["novelty"]["taken"]
                self.assertEqual(sum(taken.values()), found["taken"])
                self.assertGreaterEqual(taken[mix.NEW] / found["taken"], eligible[mix.NEW] / found["eligible"], (task, lang))
                if task in NOVEL_FIRST:  # a stratum holds a repeat only when every new row of it is taken
                    for name, cell in found["novelty_by_stratum"].items():
                        self.assertEqual(cell["taken"][mix.NEW],
                                         min(cell["eligible"][mix.NEW], found["strata"]["taken"].get(name, 0)), (task, lang, name))
                        self.assertEqual(sum(cell["taken"].values()), found["strata"]["taken"].get(name, 0))
                    self.assertEqual(sum(cell["taken"][mix.NEW] for cell in found["novelty_by_stratum"].values()), taken[mix.NEW])
            if task == "role-requirements-bucket":  # every list the mix holds nowhere else is in it
                for lang, found in self.manifest["tasks"][task]["by_language"].items():
                    self.assertEqual(found["novelty"]["taken"][mix.NEW], found["novelty"]["eligible"][mix.NEW], (task, lang))

    def test_wordings_keep_their_shares(self):
        for task, entry in self.manifest["tasks"].items():
            for lang, found in entry["by_language"].items():
                self.assertLessEqual(found["wording_drift"], self.manifest["wording_drift_limit"], (task, lang))

    def test_manifest_says_what_it_must(self):
        m = self.manifest
        self.assertEqual(m["name"], MIX_NAME)
        self.assertEqual(m["reserved"], RESERVED)
        self.assertEqual(m["reserved"]["rows"], [30000, 40000])
        self.assertEqual(m["reserved_use"]["rows"], 0)
        self.assertEqual(m["reserved_use"]["gold_tokens_estimate"], m["lengths"]["tokens_estimate"]["sum"])
        self.assertIn("estimate", m["tokens_rule"])
        self.assertTrue(m["selection"] and m["checks"]["done"] and m["checks"]["not_done"])
        self.assertIn("recall", m["nature"]["note"])
        self.assertEqual(m["nature"]["answer_worked_out_from_the_prompt"]["rows"],
                         sum(r["task"] in EVIDENCE_IN_PROMPT for r in self.rows))
        for entry in list(m["tasks"].values()) + [m]:
            for part in ("user", "assistant", "conversation"):
                self.assertEqual(set(entry["lengths"]["characters"][part]), {"p50", "p90", "p99", "max", "sum"})
        text = (MIX_DIR / "manifest.json").read_text(encoding="utf-8")
        self.assertNotIn(str(Path.home()), text)
        self.assertNotIn(str(OUT), text)

    def test_the_manifest_says_how_to_train(self):
        trainer, estimates = self.manifest["trainer"], [estimate(r) for r in self.rows]
        self.assertEqual(trainer["conversation_field"], "messages")
        self.assertEqual((trainer["file"], trainer["file_if_unknown_fields_are_refused"]), ("train.jsonl", "train.messages.jsonl"))
        self.assertEqual(trainer["loss"], "assistant tokens only")
        self.assertIn("length", trainer["batching"])
        self.assertEqual(trainer["budget_unit"], "tokens")
        self.assertGreaterEqual(trainer["max_sequence_tokens_at_least"], max(estimates))  # no answer is cut
        self.assertGreaterEqual(trainer["max_sequence_tokens_at_least"], MAX_SEQUENCE_TOKENS)
        self.assertEqual(trainer["max_sequence_tokens_at_least"] % 128, 0)
        self.assertEqual(len(trainer["rules"]), 5)
        self.assertIn("mask", trainer["if_the_trainer_cannot_mask_the_prompt"])
        why = trainer["why"]
        self.assertEqual(why["epoch_tokens"]["real"], sum(estimates))
        self.assertEqual(why["epoch_tokens"]["real"], self.manifest["lengths"]["tokens_estimate"]["sum"])
        for size in BATCH_SIZES:
            in_order, grouped = why["epoch_tokens"]["padded_in_file_order"][str(size)], \
                why["epoch_tokens"]["padded_grouped_by_length"][str(size)]
            self.assertEqual(in_order, mix.padded(estimates, size))
            self.assertEqual(grouped, mix.padded(sorted(estimates), size))
            self.assertGreater(in_order, 1.3 * sum(estimates))  # the reason for the rule
            self.assertLess(grouped, 1.01 * sum(estimates))
        user = sum(len(r["messages"][0]["content"]) for r in self.rows)
        outside = sum(mix.match_prompt(r["task"], r["lang"], r["messages"][0]["content"])[2] for r in self.rows)
        self.assertEqual(why["user_characters_of_gold_rows"],
                         {"all": user, "outside_the_slots": outside, "share_outside_the_slots": round(outside / user, 4)})
        self.assertGreater(why["user_characters_of_gold_rows"]["share_outside_the_slots"], 0.5)
        self.assertLess(why["assistant_share_of_content_tokens"], 0.5)
        # the numbers two texts of the manifest give
        self.assertAlmostEqual(1 - why["assistant_share_of_content_tokens"], 0.71, delta=0.005)
        self.assertIn("about 71% of the tokens", trainer["rules"][0])
        self.assertIn("nearly 800 prompt skeletons", trainer["rules"][0])
        self.assertEqual(round(self.manifest["held_wording"]["prompt_skeletons_trained_on"], -2), 800)
        added = sum(r["task"] in us_req_gold.TASKS for r in self.rows)
        self.assertIn("{:,} us-requirements rows were added".format(added), self.manifest["tokens_rule"])
        self.assertEqual(why["conversations_over"], self.manifest["lengths"]["tokens_estimate"]["conversations_over"])

    def test_the_maximum_length_has_a_margin_on_the_estimate(self):
        """A maximum that only just covers the estimate (768 against 725) cut 227 answers at 3
        characters per token: the length asked for covers every row at the bound's rate."""
        trainer = self.manifest["trainer"]
        characters = [len(r["messages"][0]["content"]) + len(r["messages"][1]["content"]) for r in self.rows]
        bounds = [mix.tokens(n, LENGTH_BOUND_CHARS_PER_TOKEN) for n in characters]
        bound = trainer["why"]["length_bound"]
        self.assertEqual(bound["characters_per_token"], LENGTH_BOUND_CHARS_PER_TOKEN)
        self.assertLessEqual(LENGTH_BOUND_CHARS_PER_TOKEN, 3.0)
        self.assertEqual(bound["longest_conversation"],
                         {"characters": max(characters), "tokens_estimate": max(map(estimate, self.rows)),
                          "tokens_at_the_bound": max(bounds)})
        self.assertGreaterEqual(trainer["max_sequence_tokens_at_least"], max(bounds))
        self.assertEqual(bound["conversations_over_at_the_bound"][str(trainer["max_sequence_tokens_at_least"])], 0)
        for limit, count in bound["conversations_over_at_the_bound"].items():
            self.assertEqual(count, sum(t > int(limit) for t in bounds), limit)
        # the numbers the comment in mix/caps.py gives for the choice
        self.assertEqual((max(map(estimate, self.rows)), max(bounds)), (725, 963))
        self.assertEqual(sum(t > 768 for t in bounds), 227)
        self.assertEqual(sum(mix.tokens(n, 3.5) > 768 for n in characters), 4)
        self.assertEqual(sum(mix.tokens(n, 2.5) > 1024 for n in characters), 16)
        self.assertEqual(self.manifest["lengths"]["tokens_estimate"]["conversations_over"]["640"], 22)

    def test_what_the_caps_module_says_of_single_tasks(self):
        """The comments and reasons of mix/caps.py that went stale once: keep them true."""
        tasks = self.manifest["tasks"]
        english = tasks["title-normalise"]["by_language"]["en"]
        self.assertEqual(english["taken"], 9000)  # 'English, whose cap is reached, ends at 4 or 5 per occupation'
        self.assertIn(english["most_rows_of_one_concept"], (4, 5))
        self.assertIn("about a fifth", dict((t, why) for t, _, why in CAPS)["us-title-candidates"])
        ratio = tasks["us-title-candidates"]["taken"] / tasks["us-title-normalise"]["taken"]
        self.assertTrue(0.18 <= ratio <= 0.22, ratio)
        answers = defaultdict(Counter)
        for r in self.rows:
            answers[r["task"]][(r["lang"], r["messages"][1]["content"])] += 1
        self.assertEqual({task: max(answers[task].values()) for task in ("us-title-normalise", "us-title-to-esco", "title-candidates")},
                         {"us-title-normalise": 8, "us-title-to-esco": 10, "title-candidates": 11})
        relevance, why = tasks["skill-relevance"], dict((t, why) for t, _, why in CAPS)["skill-relevance"]
        self.assertIn("{:,} pairs".format(relevance["available"]), why)
        cells = relevance["by_language"].values()
        repeats = sum(f["novelty"]["taken"][mix.REPEAT] for f in cells)
        self.assertIn("about 40% of the rows", why)
        self.assertEqual(round(100 * repeats / relevance["taken"]), 40)
        self.assertIn("one to seven pairs", why)
        self.assertEqual(max(f["most_rows_of_one_concept"] for f in cells), 7)
        for found in cells:  # 'one to seven': no occupation is left without a pair
            self.assertEqual(found["concepts_covered"], found["concepts_eligible"])
        shares = self.manifest["priors"]["tasks"]["skill-relevance"]["share_of_rows"]
        stated = ["%d%% %s" % (round(100 * shares["'relation' is %s" % name]["gold_eval_rows"]), name)
                  for name in ("essential", "optional", "unrelated")]
        self.assertIn("%s, %s and %s" % tuple(stated), " ".join(why.split()))
        self.assertEqual({shares["'relation' is %s" % name]["mix"] for name in ("essential", "optional", "unrelated")}, {0.3333})

    def test_the_numbers_the_readme_states(self):
        """README, 'Training mix': the counts are the manifest's."""
        text = (PROJECT / "README.md").read_text(encoding="utf-8")
        section = " ".join(text[text.index("## Training mix"):text.index("## What never leaves")].split())
        m, t = self.manifest, self.manifest["totals"]
        aside = sum(t["gold_set_aside"].values())
        for number, what in ((m["rows"], "rows of the mix"), (t["gold_available"], "gold train rows"),
                             (t["gold_held_wording"], "rows left out for the held-out wording alone"),
                             (aside, "rows set aside"),
                             (m["held_wording"]["train_rows_with_it"], "rows that have the held-out wording"),
                             (m["trainer"]["max_sequence_tokens_at_least"], "maximum length")):
            self.assertIn("{:,}".format(number), section, what)
        self.assertEqual(t["gold_available"] - aside - t["gold_held_wording"], t["gold_eligible"])
        epoch = m["trainer"]["why"]["epoch_tokens"]
        self.assertIn("%.1f million tokens" % (epoch["real"] / 1e6), section)
        low, high = (min(epoch["padded_in_file_order"].values()) / epoch["real"],
                     max(epoch["padded_in_file_order"].values()) / epoch["real"])
        self.assertIn("%.1f to %.1f times" % (low, high), section)
        why = m["trainer"]["why"]
        self.assertIn("%d%% of the tokens" % round(100 * (1 - why["assistant_share_of_content_tokens"])), section)
        self.assertIn("%d%% of their characters" % round(100 * why["user_characters_of_gold_rows"]["share_outside_the_slots"]), section)
        recall = m["nature"]["answer_recalled_from_the_name_of_a_train_concept"]["share_of_rows"]
        self.assertIn("%d%% of its rows" % round(100 * recall), section)
        us = m["tasks"]
        for task in ("us-describe-occupation", "us-title-from-description", "us-esco-crosswalk"):
            found = us[task]["by_language"]["en"]
            lost = found["concepts_available"] - found["concepts_covered"]
            self.assertIn("%d of %d" % (lost, found["concepts_available"]), section, task)

    def test_the_numbers_the_caps_module_states(self):
        """mix/caps.py says how large the six bulk tasks are before and after; keep its text true."""
        bulk = ("skill-relevance", "skill-normalise", "skill-describe", "skill-from-description",
                "title-normalise", "title-pivot")
        tasks = self.manifest["tasks"]
        largest = sorted(tasks, key=lambda t: -tasks[t]["available"])[:6]
        self.assertEqual(set(largest), set(bulk))
        stated = " ".join(caps_module.__doc__.split())
        for number in (sum(tasks[t]["available"] for t in bulk), self.manifest["totals"]["gold_available"],
                       self.manifest["rows"], sum(tasks[t]["taken"] for t in bulk)):
            self.assertIn("{:,}".format(number), stated)

    def test_lengths_are_the_rows(self):
        lengths = mix.lengths(self.rows)
        self.assertEqual(lengths, self.manifest["lengths"])


@unittest.skipUnless(built() and GOLD_DIR.is_dir(), "no mix or no gold output")
class BuiltAgainstGold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((MIX_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.rows = list(mix.read_jsonl(MIX_DIR / "train.jsonl"))
        cls.gold = {}
        wanted = {r["id"] for r in cls.rows}
        for task, _, _ in CAPS:
            for r in mix.read_jsonl(GOLD_DIR / task / "train.jsonl"):
                if r["id"] in wanted:
                    cls.gold[r["id"]] = r

    def occupation(self, row):
        return [c for c in self.gold[row["id"]]["concepts"] if c.startswith(BASE)][0]

    def test_every_row_is_a_gold_train_row_copied_whole(self):
        self.assertEqual(len(self.gold), len(self.rows))
        for r in self.rows:
            source = self.gold[r["id"]]
            self.assertEqual(source["split"], "train")
            self.assertEqual((r["task"], r["lang"], r["source"], r["messages"]),
                             (source["task"], source["lang"], source["source"], source["messages"]))

    def test_the_gold_files_are_the_ones_the_manifest_names(self):
        for task, digest in self.manifest["gold_train_sha256"].items():
            self.assertEqual(mix.sha256_file(GOLD_DIR / task / "train.jsonl"), digest, task)

    def test_nothing_of_an_eval_file(self):
        ids = {r["id"] for r in self.rows}
        users = {r["messages"][0]["content"] for r in self.rows}
        folded = {mix.fold_punctuation(u) for u in users}
        keys = set()
        for r in self.rows:
            slots = mix.read_prompt(r["task"], r["lang"], r["messages"][0]["content"])[1]
            keys.add((r["task"], mix.item_key(r["task"], r["lang"], slots)))
            keys.add((r["task"], mix.item_key(r["task"], r["lang"], slots, spaces=False)))
        seen, wordings = 0, defaultdict(Counter)
        for path in sorted(GOLD_DIR.glob("*/eval_[ab].jsonl")):
            for r in mix.read_jsonl(path):
                seen += 1
                user = r["messages"][0]["content"]
                self.assertNotIn(r["id"], ids)
                self.assertNotIn(user, users)
                self.assertNotIn(mix.fold_punctuation(user), folded)
                wording, slots = mix.read_prompt(r["task"], r["lang"], user)
                self.assertNotIn((r["task"], mix.item_key(r["task"], r["lang"], slots)), keys, r["id"])
                # nor a space apart: 'delivery woman' in training, 'deliverywoman' asked by an eval row
                self.assertNotIn((r["task"], mix.item_key(r["task"], r["lang"], slots, spaces=False)), keys, r["id"])
                wordings[r["task"]]["unseen" if mix.is_held(wording) else "seen"] += 1
        self.assertEqual(seen, self.manifest["checks"]["counts"]["eval_rows_compared"])
        self.assertGreater(seen, 0)
        self.assertEqual({task: dict(found) for task, found in wordings.items()}, self.manifest["held_wording"]["gold_eval_rows"])

    def test_no_single_answer_row_for_a_title_of_the_candidates_task(self):
        shared = mix.shared_titles(GOLD_DIR)
        for r in self.rows:
            if r["task"] in SHARED_TITLES:
                slots = mix.read_prompt(r["task"], r["lang"], r["messages"][0]["content"])[1]
                title = mix.squeeze([slots[s] for s in mix.LABEL_SLOTS if s in slots][0])
                self.assertNotIn(title, shared[SHARED_TITLES[r["task"]]].get(r["lang"], ()), r["id"])
        self.assertIn(mix.squeeze("Copilot"), shared["us-title-candidates"]["en"])  # 'Co-Pilot' is no row of one code

    def test_no_concept_gives_more_than_its_ceiling(self):
        for task, ceiling in PER_CONCEPT.items():
            counts = Counter()
            for r in self.rows:
                if r["task"] == task:
                    slots = mix.read_prompt(task, r["lang"], r["messages"][0]["content"])[1]
                    counts[(r["lang"], mix.subject(task, r["lang"], self.gold[r["id"]]["concepts"], slots))] += 1
            self.assertLessEqual(max(counts.values()), ceiling, task)
            self.assertEqual(max(counts.values()), ceiling, task)  # and the ceiling is what limits it
        answers = Counter((r["lang"], r["messages"][1]["content"]) for r in self.rows if r["task"] == "title-normalise")
        self.assertLessEqual(max(answers.values()), PER_CONCEPT["title-normalise"])  # no answer repeated dozens of times

    def test_the_ceiling_of_task_choice_takes_two_rows_of_every_occupation_that_has_them(self):
        """us-task-choice: cap ALL with a ceiling. Counted again from the gold train file: an occupation
        gives min(2, its eligible rows), so none is lost, and the rows left out are third and fourth ones."""
        task, eligible, taken = "us-task-choice", Counter(), Counter()
        ids = {r["id"] for r in self.rows if r["task"] == task}
        for r in mix.read_jsonl(GOLD_DIR / task / "train.jsonl"):
            wording, slots = mix.read_prompt(task, "en", r["messages"][0]["content"])
            code = mix.subject(task, "en", r["concepts"], slots)
            eligible[code] += not mix.is_held(wording)
            taken[code] += r["id"] in ids
        self.assertEqual({code: n for code, n in taken.items() if n != min(PER_CONCEPT[task], eligible[code])}, {})
        found = self.manifest["tasks"][task]["by_language"]["en"]
        self.assertEqual(found["set_aside"], {})
        self.assertEqual((found["eligible"], found["taken"]), (sum(eligible.values()), sum(taken.values())))
        self.assertEqual(found["concepts_covered"], found["concepts_eligible"])
        why = " ".join(dict((t, why) for t, _, why in CAPS)[task].split())
        self.assertIn("{:,} of its {:,} eligible rows".format(found["taken"], found["eligible"]), why)
        tokens = self.manifest["tasks"][task]["lengths"]["tokens_estimate"]["sum"]
        self.assertIn("%d thousand tokens" % round(tokens / 1000), why)
        text = " ".join(Path(caps_module.__file__).read_text(encoding="utf-8").replace("#", " ").split())
        by_ceiling = {n: sum(min(n, k) for k in eligible.values()) for n in (1, 2, 3, 4)}
        self.assertIn("a ceiling of 1 leaves {:,} rows".format(by_ceiling[1]), text)
        self.assertIn("2 leaves {:,}".format(by_ceiling[2]), text)
        self.assertIn("3 leaves {:,}".format(by_ceiling[3]), text)
        self.assertIn("none {:,}".format(by_ceiling[4]), text)

    def test_what_the_caps_module_says_of_the_six_requirement_tasks(self):
        """The numbers mix/caps.py gives for its choices, counted again from the gold train files and the mix."""
        tasks, why = self.manifest["tasks"], {t: " ".join(text.split()) for t, _, text in CAPS}
        stated = " ".join(caps_module.__doc__.split())
        before = {}
        for task in REQ_TASKS:
            rows = [r for r in mix.read_jsonl(GOLD_DIR / task / "train.jsonl")
                    if mix.wording_status(task, "en", r["messages"][0]["content"]) == "seen"]
            before[task] = (len(rows), sum(map(estimate, rows)))
            self.assertEqual(len(rows), tasks[task]["by_language"]["en"]["eligible"], task)
        after = {task: tasks[task]["lengths"]["tokens_estimate"]["sum"] for task in REQ_TASKS}
        available, eligible = sum(tasks[t]["available"] for t in REQ_TASKS), sum(n for n, _ in before.values())
        taken, tokens_before, tokens_after = sum(tasks[t]["taken"] for t in REQ_TASKS), \
            sum(n for _, n in before.values()), sum(after.values())
        self.assertIn("{:,} train rows, {:,} after the held-out wording, {:.2f} million tokens".format(
            available, eligible, tokens_before / 1e6), stated)
        self.assertIn("leaves {:,} rows and {:.2f} million tokens, {:d}% of the mix's tokens".format(
            taken, tokens_after / 1e6, round(100 * tokens_after / self.manifest["lengths"]["tokens_estimate"]["sum"])), stated)
        self.assertIn("127 'seen' codes", stated)
        # us-task-choice: the largest of the six before its ceiling, a third of their tokens, under a quarter after
        choice = "us-task-choice"
        self.assertEqual(max(before, key=lambda t: before[t][1]), choice)
        self.assertIn("(%d thousand of their %.2f million before the ceiling)" % (
            round(before[choice][1] / 1000), tokens_before / 1e6), why[choice])
        self.assertIn("%.1f%% of its text" % (100 * tasks[choice]["lengths"]["tokens_estimate_by_role"]["assistant_share"]),
                      why[choice])
        self.assertEqual(round(3 * before[choice][1] / tokens_before), 1)
        self.assertLess(after[choice] / tokens_after, 0.25)
        # us-role-tasks: the one task of the six that is mostly answer
        answers = {t: tasks[t]["lengths"]["tokens_estimate_by_role"] for t in REQ_TASKS}
        mostly = [t for t in REQ_TASKS if answers[t]["assistant_share"] > 0.5]
        self.assertEqual(mostly, ["us-role-tasks"])
        others = sum(answers[t]["assistant"] for t in REQ_TASKS if t != "us-role-tasks")
        mine = answers["us-role-tasks"]["assistant"]
        self.assertIn("(%d%% of its text)" % round(100 * answers["us-role-tasks"]["assistant_share"]), why["us-role-tasks"])
        self.assertIn("its {:,} rows".format(tasks["us-role-tasks"]["taken"]), why["us-role-tasks"])
        self.assertIn("%d thousand answer tokens, more than the other five together (%d thousand) and %.1f%% of the mix's" % (
            round(mine / 1000), round(others / 1000),
            100 * mine / self.manifest["lengths"]["tokens_estimate_by_role"]["assistant"]), why["us-role-tasks"])
        # us-role-software: the list of general-purpose names every prompt repeats
        software = [r for r in self.rows if r["task"] == "us-role-software"]
        general = {mix.read_prompt(r["task"], "en", r["messages"][0]["content"])[1]["general"] for r in software}
        self.assertEqual(len(general), 1)
        self.assertIn("list of %d general-purpose names" % len(general.pop().split(us_req_gold.GENERAL_JOIN)), why["us-role-software"])
        text = sum(len(m["content"]) for r in software for m in r["messages"])
        self.assertIn("two fifths of a row's text", why["us-role-software"])
        self.assertEqual(round(5 * len(software) * len(us_req_gold.general_text()) / text), 2)

    def test_the_six_requirement_tasks_are_in_the_mix(self):
        counts = Counter(r["task"] for r in self.rows)
        for task in REQ_TASKS:
            entry = self.manifest["tasks"][task]
            self.assertGreater(counts[task], 400, task)
            self.assertEqual(counts[task], entry["taken"], task)
            self.assertEqual(set(entry["by_language"]), {"en"}, task)
            self.assertEqual(entry["cap"], "all", task)
            self.assertEqual({r["source"] for r in self.rows if r["task"] == task}, {"onet-31.0"}, task)
            if task not in PER_CONCEPT:  # every row the held-out wording leaves
                self.assertEqual(entry["taken"], entry["by_language"]["en"]["eligible"], task)
        fields = self.manifest["tasks"]["us-preparation"]["by_language"]["en"]["strata"]["taken"]
        self.assertEqual(set(fields), {"job_zone", "education"})
        self.assertEqual(dict(Counter(list(self.gold[r["id"]]["answer"])[0] for r in self.rows if r["task"] == "us-preparation")),
                         fields)
        self.assertGreater(fields["job_zone"], fields["education"])  # not every occupation has a clear modal level

    def test_wording_5_of_the_six_requirement_tasks_is_absent(self):
        """The mix has rows of wordings 0 to 4 of each of the six, none of wording 5, and the gold
        train files do have rows of wording 5: it is the rule that leaves them out, not the builder."""
        in_mix = defaultdict(Counter)
        for r in self.rows:
            if r["task"] in REQ_TASKS:
                in_mix[r["task"]][mix.read_prompt(r["task"], "en", r["messages"][0]["content"])[0]] += 1
        for task in REQ_TASKS:
            self.assertEqual(sorted(in_mix[task]), ["0", "1", "2", "3", "4"], task)
            gold = Counter(mix.read_prompt(task, "en", r["messages"][0]["content"])[0]
                           for r in mix.read_jsonl(GOLD_DIR / task / "train.jsonl"))
            self.assertGreater(gold[str(HELD_WORDING)], 50, task)
            found = self.manifest["tasks"][task]["by_language"]["en"]
            self.assertEqual(found["held_wording"], gold[str(HELD_WORDING)], task)
            self.assertEqual(self.manifest["held_wording"]["gold_eval_rows"][task]["unseen"], sum(
                mix.wording_status(task, "en", r["messages"][0]["content"]) == "unseen"
                for name in ("eval_a", "eval_b") for r in mix.read_jsonl(GOLD_DIR / task / (name + ".jsonl"))), task)

    @unittest.skipUnless(esco_csv("occupations", "en").is_file(), "no ESCO files")
    def test_no_requirement_row_names_a_code_whose_requirements_are_held_out(self):
        """Three readings that must agree: the builder's class of every code a row of the six names, the
        codes of the eval files of the six, and the title the prompt gives."""
        held = set()
        for task in REQ_TASKS:
            for name in ("eval_a", "eval_b"):
                for r in mix.read_jsonl(GOLD_DIR / task / (name + ".jsonl")):
                    held.update(r["concepts"])
        classes = Counter(us_req_gold.req_class(code) for code in held)
        self.assertEqual(set(classes), {"seen", "eval_a", "eval_b"})
        self.assertEqual(classes["seen"], 127)
        titles = {us_gold.onet()[code][0]: code for code in us_gold.onet()}
        named, checked = set(), 0
        for r in self.rows:
            if r["task"] not in REQ_TASKS:
                continue
            concepts = self.gold[r["id"]]["concepts"]
            self.assertTrue(concepts, r["id"])
            for code in concepts:
                self.assertEqual(us_req_gold.req_class(code), "train", (r["task"], r["id"], code))
                self.assertNotIn(code, held, (r["task"], r["id"]))
                self.assertIsNone(mix.requirement_reason(code, held), (r["task"], r["id"], code))
            slots = mix.read_prompt(r["task"], "en", r["messages"][0]["content"])[1]
            for slot in ("input", "occupation"):  # the O*NET-SOC title written in the prompt
                if slot in slots and not (slot == "input" and r["task"] in ("us-software-category", "us-occupation-from-tasks")):
                    self.assertIn(titles[slots[slot]], concepts, r["id"])
                    self.assertEqual(us_req_gold.req_class(titles[slots[slot]]), "train", r["id"])
                    checked += 1
            named.update(concepts)
        self.assertEqual(checked, sum(r["task"] in REQ_TASKS and r["task"] != "us-occupation-from-tasks" for r in self.rows))
        self.assertGreater(len(named), 500)
        self.assertEqual(self.manifest["checks"]["counts"]["onet_codes_checked_as_requirement_concepts"], len(named))
        # and the seen codes are in the mix all the same, as train concepts of the title tasks
        elsewhere = {c for r in self.rows if r["task"] not in REQ_TASKS for c in self.gold[r["id"]]["concepts"]}
        seen = {code for code in held if us_req_gold.req_class(code) == "seen"}
        self.assertGreater(len(seen & elsewhere), 100)
        self.assertFalse((held - seen) & elsewhere)

    def test_no_row_of_any_task_states_a_requirement_an_eval_row_asks_for(self):
        """The facts the eval rows of the six ask for, looked for in every English row of the mix.

        Task statements: every statement an eval row shows (an option, a '- ' line) or asks for (an
        item of its answer) is a statement of a code whose requirements are held out. None is a whole
        statement of a mix row, and none stands in a mix row about its own occupation (the title tasks
        train on the seen codes' descriptions). Its words may stand inside a longer text about another
        occupation, which states nothing of the held-out one; those are counted, and the long ones named.
        Software: no mix row about a held-out code writes a name its eval rows ask for or show (names of
        three characters or more), and no mix row asks the category of a product an eval row asks.
        """
        def units(row):
            user = row["messages"][0]["content"]
            lines = [m.group(1) for m in re.finditer(r"^(?:[a-f]\)|-) (.*)$", user, re.M)]
            return lines + [x for x in row["answer"].get("tasks", ())]

        def tokens(text):
            return mix.WORD.findall(mix.fold(text))

        statements, software, products = {}, defaultdict(set), set()
        for task in REQ_TASKS:
            for name in ("eval_a", "eval_b"):
                for r in mix.read_jsonl(GOLD_DIR / task / (name + ".jsonl")):
                    slots = mix.read_prompt(task, "en", r["messages"][0]["content"])[1]
                    if task in STATEMENT_TASKS:
                        about = r["concepts"][0] if len(r["concepts"]) == 1 else None  # an option may be another code's
                        for text in units(r):
                            statements.setdefault(tuple(tokens(text)), (text, about))
                    elif task == "us-role-software":
                        software[r["concepts"][0]].update(r["answer"]["software"])
                    elif task == "us-software-category":
                        software[r["concepts"][0]].add(slots["input"])
                        products.add(us_req_gold.product_key(slots["input"]))
        self.assertGreater(len(statements), 2000)
        self.assertGreater(sum(map(len, software.values())), 1000)
        owner = {}
        for code, found in us_req_gold.statements().items():
            for st in found:
                owner.setdefault(tuple(tokens(st.text)), set()).add(code)
        lengths = defaultdict(set)
        for phrase in statements:
            self.assertTrue(all(us_req_gold.req_class(c) != "train" for c in owner[phrase]), phrase)
            lengths[phrase[0]].add(len(phrase))
        whole, own, inside = [], [], defaultdict(set)
        for r in self.rows:
            if r["lang"] != "en":
                continue
            gold = self.gold[r["id"]]
            mine = {tuple(tokens(text)) for text in units(gold)} if r["task"] in STATEMENT_TASKS else set()
            whole += [(r["id"], phrase) for phrase in mine if phrase in statements]
            words = tokens(r["messages"][0]["content"] + "\n" + r["messages"][1]["content"])
            for i, word in enumerate(words):
                for n in lengths.get(word, ()):
                    phrase = tuple(words[i:i + n])
                    if phrase in statements and phrase not in mine:
                        if owner[phrase] & set(gold["concepts"]):
                            own.append((r["id"], phrase))
                        else:
                            inside[phrase].add(r["id"])
            both = r["messages"][0]["content"] + "\n" + r["messages"][1]["content"]
            for code in gold["concepts"]:
                for name in software.get(code, ()):
                    if len(name) >= 3:  # 'C' and 'R' are initials in a job title ('I and C Technician')
                        flags = 0 if name.isupper() or len(name) < 4 else re.IGNORECASE
                        self.assertIsNone(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", both, flags),
                                          (r["task"], r["id"], name))
            if r["task"] == "us-software-category":
                slots = mix.read_prompt(r["task"], "en", r["messages"][0]["content"])[1]
                self.assertNotIn(us_req_gold.product_key(slots["input"]), products, r["id"])
        self.assertEqual(whole, [])
        self.assertEqual(own, [])
        # What is left: short generic statements ('Receive and store supplies.') inside other texts, and
        # two long ones that another occupation's statement in the mix holds whole. They state nothing of
        # the held-out occupation, but they show that 'worded for this occupation alone' is not quite true.
        long_ones = sorted(statements[phrase][0] for phrase in inside if len(phrase) >= 8)
        self.assertEqual(long_ones, [
            "Evaluate patients' vital signs or laboratory data to determine emergency intervention needs.",
            "Recruit, hire, train, and evaluate primary and supplemental staff."])
        self.assertLessEqual(len(inside), 12)
        self.assertLessEqual(sum(map(len, inside.values())), 30)


    def test_classes_of_skill_relevance(self):
        counts = defaultdict(Counter)
        for r in self.rows:
            if r["task"] == "skill-relevance":
                counts[r["lang"]][self.gold[r["id"]]["answer"]["relation"]] += 1
        for lang, found in counts.items():
            self.assertEqual(dict(found), self.manifest["tasks"]["skill-relevance"]["by_language"][lang]["strata"]["taken"])
            self.assertEqual(len(set(found.values())), 1, (lang, found))
            self.assertEqual(set(found), {"essential", "optional", "unrelated"})

    def test_repeats_of_the_lists_are_counted_as_the_manifest_says(self):
        """Counted again from the rows alone: a list that is the same list of the occupation's
        role-requirements row in the mix; a pair whose skill stands in the lists of that row or
        of a bucket row of the mix for the occupation."""
        shown = {(r["lang"], self.occupation(r)): self.gold[r["id"]]["answer"] for r in self.rows if r["task"] == mix.ROLE}
        listed = defaultdict(lambda: defaultdict(set))
        for r in self.rows:
            if r["task"] in (mix.ROLE, mix.BUCKET):
                for key, items in self.gold[r["id"]]["answer"].items():
                    listed[(r["lang"], self.occupation(r))][key.split("_")[0]].update(items)
        repeats, only_a_bucket = defaultdict(Counter), 0
        for r in self.rows:
            if r["task"] not in NOVEL:
                continue
            place = (r["lang"], self.occupation(r))
            answer, stated = self.gold[r["id"]]["answer"], shown.get(place)
            if NOVEL[r["task"]] == "list":
                key = list(answer)[0]
                again = stated is not None and stated[key] == answer[key]
            else:
                skill = mix.read_prompt(r["task"], r["lang"], r["messages"][0]["content"])[1]["skill"]
                relation = answer["relation"]
                again = skill in listed[place][relation]
                only_a_bucket += again and (stated is None or skill not in stated[relation + "_skills"] + stated[relation + "_knowledge"])
            repeats[(r["task"], r["lang"])][mix.REPEAT if again else mix.NEW] += 1
        for (task, lang), found in repeats.items():
            self.assertEqual({name: found[name] for name in mix.NOVELTY},
                             self.manifest["tasks"][task]["by_language"][lang]["novelty"]["taken"], (task, lang))
        self.assertGreater(only_a_bucket, 0)  # the pairs the count missed when it read role-requirements alone

    def test_every_pair_no_list_states_is_in_the_mix(self):
        """skill-relevance is new-first: the essential and optional pairs left out all restate a
        list of the mix. An unrelated pair is always new, and its third of the cap bounds those."""
        new, repeats = 0, 0
        for lang, found in self.manifest["tasks"]["skill-relevance"]["by_language"].items():
            cells = found["novelty_by_stratum"]
            for relation in ("essential", "optional"):
                self.assertEqual(cells[relation]["taken"][mix.NEW], cells[relation]["eligible"][mix.NEW], (lang, relation))
                self.assertGreater(cells[relation]["taken"][mix.REPEAT], 0, (lang, relation))
                new += cells[relation]["taken"][mix.NEW]
                repeats += cells[relation]["taken"][mix.REPEAT]
            self.assertEqual(cells["unrelated"]["eligible"][mix.REPEAT], 0, lang)
            self.assertEqual(found["concepts_covered"], found["concepts_eligible"], lang)
        text = (PROJECT / "README.md").read_text(encoding="utf-8")
        section = " ".join(text[text.index("## Training mix"):text.index("## What never leaves")].split())
        self.assertIn("{:,} of the 18,000 pairs".format(repeats), section)
        self.assertIn("{:,} essential and optional pairs".format(new), section)

    def test_answer_priors_are_counted_from_the_gold_answers(self):
        block = self.manifest["priors"]
        self.assertEqual(set(block["tasks"]), set(mix.PRIORS))
        held = defaultdict(list)
        for task in mix.PRIORS:
            for name in ("eval_a", "eval_b"):
                held[task] += [r["answer"] for r in mix.read_jsonl(GOLD_DIR / task / (name + ".jsonl"))]
        for task, found in block["tasks"].items():
            mine = [self.gold[r["id"]]["answer"] for r in self.rows if r["task"] == task]
            self.assertEqual(found["rows"], {"mix": len(mine), "gold_eval_rows": len(held[task])}, task)
            self.assertEqual(len(mine), self.manifest["tasks"][task]["taken"])
            for name, test in mix.PRIORS[task]:
                a, b = sum(map(test, mine)) / len(mine), sum(map(test, held[task])) / len(held[task])
                self.assertEqual(found["share_of_rows"][name], {"mix": round(a, 4), "gold_eval_rows": round(b, 4),
                                                                "difference": round(round(a, 4) - round(b, 4), 4)}, (task, name))
        # what the audit found, and the note tells the reader of a score to remember
        null = block["tasks"]["occupation-hierarchy"]["share_of_rows"]["'broader' is null"]
        self.assertGreater(null["difference"], 0.10)
        full = block["tasks"][mix.ROLE]["share_of_rows"]["essential_skills holds 12 items, the most it may"]
        self.assertLess(full["difference"], -0.10)

    def test_json_answers_are_still_the_gold_answers(self):
        prose = ("describe-occupation", "skill-describe", "us-describe-occupation")
        for r in self.rows:
            answer = self.gold[r["id"]]["answer"]
            self.assertEqual(r["messages"][1]["content"], answer if r["task"] in prose else dumps(answer))

    @unittest.skipUnless(esco_csv("occupations", "en").is_file(), "no ESCO files")
    def test_a_fresh_build_gives_the_same_bytes(self):
        """What `python3 -m mix.build --check` does: build again, write nothing, compare."""
        before = file_hashes(MIX_DIR)
        fresh = mix.build(write=False)
        self.assertEqual(mix.check(fresh, MIX_DIR), [])
        self.assertEqual(fresh, self.manifest)
        self.assertEqual(file_hashes(MIX_DIR), before)
        self.assertEqual(mix.check(dict(fresh, rows=fresh["rows"] + 1), MIX_DIR), ["manifest.json"])

    @unittest.skipUnless(esco_csv("occupations", "en").is_file(), "no ESCO files")
    def test_no_held_out_concept(self):
        held = mix.eval_index(GOLD_DIR)
        reasons = {}
        for r in self.rows:
            for concept in self.gold[r["id"]]["concepts"]:
                if concept not in reasons:
                    reasons[concept] = mix.held_out_reason(concept, held.codes)
        self.assertEqual({c: why for c, why in reasons.items() if why}, {})
        self.assertGreater(len(reasons), 10000)


if __name__ == "__main__":
    unittest.main()
