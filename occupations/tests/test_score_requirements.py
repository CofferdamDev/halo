"""Tests of score.requirements.

The first part scores made-up rows and needs nothing on disk. The second
part runs over the built eval files (out/eval) and skips when they are
absent; its last test rebuilds 'score' blocks from the source data and skips
when that is absent too.
"""
import json
import os
import unittest

from score import requirements as R
from score import text as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HALO_OUT", os.path.join(os.path.dirname(HERE), "out"))
EVAL_FILES = [os.path.join(OUT, "eval", name) for name in ("test.jsonl", "dev.jsonl")]
JUNK = ("", " ", "{", "[]", "null", "42", '"text"', '{"essential_skills": 5}', '{"relation": ["essential"]}',
        '{"occupations": "a, b; c"}', '{"skill": {"a": {"b": 1}}}', "```json\n{\n```", "\x00�",
        '{"essential_skills": [null, 3, [], {}], "optional_skills": {"x": "y"}}', '{"type": 1, "reuse": null}')


def target(pref, others=(), lang="en"):
    forms = T.accept_forms(pref, lang)
    return {"pref": forms, "alt": sorted(set(T.accept_forms(list(others), lang)) - set(forms))}


def row(task, lang, answer, block):
    text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    return {"id": "0" * 16, "task": task, "lang": lang, "split": "eval_b", "concepts": [], "source": "made-up",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": text}],
            "answer": answer, "score": block}


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def bucket(labels, expected, held_out=(), cap=12):
    """A bucket whose full list is `labels` (label, or (label, other labels))."""
    full = [target(x) if isinstance(x, str) else target(x[0], x[1]) for x in labels]
    return {"full": full, "expected": list(expected), "held_out": list(held_out), "cap": cap}


class OneList(unittest.TestCase):
    """role-requirements-bucket: ESCO lists five skills, the prompt asked for the first three."""
    ANSWER = {"essential_skills": ["weld metal", "read blueprints", "grind surfaces"]}

    def setUp(self):
        self.row = row(R.BUCKET, "en", self.ANSWER, {"buckets": {"essential_skills": bucket(
            ["weld metal", ("read blueprints", ["interpret technical drawings"]), "grind surfaces",
             "operate crane", "use measuring tools"], expected=[0, 1, 2], held_out=[2], cap=3)}})

    def score(self, items, key="essential_skills"):
        return R.score(self.row, dumps({key: items}))

    def test_gold_in_any_order(self):
        for items in (self.ANSWER["essential_skills"], self.ANSWER["essential_skills"][::-1]):
            s = self.score(items)
            self.assertEqual((s["precision"], s["recall"], s["f1"], s["f1_exact"], s["soft_f1"]), (1.0,) * 5)

    def test_a_right_item_beyond_the_capped_answer_is_right(self):
        # The prompt asked for three; ESCO lists five. Any three right items
        # are a complete answer: which three the gold answer kept follows a
        # count the model cannot see. recall_asked still says how many of
        # the gold answer's own items were named.
        s = self.score(["weld metal", "operate crane", "use measuring tools"])
        self.assertEqual((s["precision"], s["recall"], s["f1"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(s["recall_asked"], 1 / 3.0)
        s = self.score(["operate crane"])
        self.assertEqual(s["precision"], 1.0)
        self.assertAlmostEqual(s["recall"], 1 / 3.0)
        self.assertAlmostEqual(s["f1"], 0.5)
        self.assertEqual(s["recall_asked"], 0.0)

    def test_any_label_of_the_concept_and_folding(self):
        s = self.score(["WELD METAL.", "Interpret technical drawings", "grind  surfaces"])
        self.assertEqual((s["f1"], s["essential_skills_f1"]), (1.0, 1.0))
        self.assertLess(s["f1_exact"], 1.0)

    def test_repeats_wrong_items_and_items_over_the_cap(self):
        s = self.score(["weld metal", "weld metal", "Weld Metal"])
        self.assertEqual(s["precision"], 1.0)
        s = self.score(["weld metal", "paint walls"])
        self.assertEqual(s["precision"], 0.5)
        s = self.score(["paint walls", "lay bricks", "mix cement", "weld metal", "read blueprints"])
        self.assertEqual((s["precision"], s["recall"]), (0.0, 0.0))

    def test_held_out_items_are_reported_apart(self):
        s = self.score(["weld metal", "read blueprints"])
        self.assertEqual((s["recall_seen"], s["recall_held_out"]), (1.0, 0.0))
        s = self.score(["grind surfaces"])
        self.assertEqual((s["recall_seen"], s["recall_held_out"]), (0.0, 1.0))

    def test_a_paraphrase_earns_soft_credit_only(self):
        s = self.score(["weld metal parts", "study blueprints carefully"])
        self.assertEqual(s["f1"], 0.0)
        # 'weld metal parts' shares 2 of its 3 words with 'weld metal' (2
        # words): 0.8. 'study blueprints carefully' shares 1 of 3 with 'read
        # blueprints': 0.4, not above the minimum of 0.5, so nothing.
        self.assertAlmostEqual(s["soft_precision"], 0.8 / 2)
        self.assertAlmostEqual(s["soft_recall"], 0.8 / 3)
        self.assertAlmostEqual(s["f1_blend"], s["soft_f1"] / 2)
        self.assertEqual(self.score(["bake bread"])["soft_f1"], 0.0)
        # An article, a plural or a spelling apart is the label itself.
        s = self.score(["weld the metals", "read the blueprint", "grind surface"])
        self.assertEqual((s["f1"], s["soft_f1"], s["f1_exact"]), (1.0, 1.0, 0.0))

    def test_other_shapes_of_one_list(self):
        gold = self.ANSWER["essential_skills"]
        for text in (dumps(gold), dumps({"skills": gold}), dumps({"Essential Skills": gold}),
                     dumps({"essential_skills": [{"skill": x} for x in gold]}),
                     dumps({"essential_skills": "; ".join(gold)})):
            self.assertEqual(R.score(self.row, text)["f1"], 1.0, text)

    def test_empty_and_unreadable(self):
        s = self.score([])
        self.assertEqual((s["f1"], s["parsed"]), (0.0, 1.0))
        s = R.score(self.row, "They need to weld.")
        self.assertTrue(all(v in (0.0, None) for v in s.values()))
        self.assertEqual((s["f1"], s["soft_f1"], s["parsed"]), (0.0, 0.0, 0.0))
        self.assertIsNone(s["pooled_f1"])


class FourLists(unittest.TestCase):
    ANSWER = {"essential_skills": ["weld metal", "read blueprints"], "essential_knowledge": ["metallurgy"],
              "optional_skills": ["operate crane"], "optional_knowledge": []}

    def setUp(self):
        self.row = row(R.ROLE, "en", self.ANSWER, {"buckets": {
            "essential_skills": bucket(["weld metal", "read blueprints"], [0, 1]),
            "essential_knowledge": bucket(["metallurgy"], [0], cap=8),
            "optional_skills": bucket(["operate crane", "drive forklift"], [0]),
            "optional_knowledge": bucket([], [], cap=8)}})

    def test_gold(self):
        s = R.score(self.row, dumps(self.ANSWER))
        self.assertEqual((s["f1"], s["pooled_f1"], s["empty_respected"]), (1.0, 1.0, 1.0))
        self.assertIsNone(s["optional_knowledge_f1"])
        self.assertEqual(s["essential_knowledge_f1"], 1.0)

    def test_the_lists_are_pooled_into_one_f1(self):
        s = R.score(self.row, dumps(dict(self.ANSWER, essential_skills=["weld metal"], essential_knowledge=[])))
        self.assertEqual(s["precision"], 1.0)
        self.assertEqual(s["recall"], 0.5)

    def test_all_empty_lists_score_zero_not_a_quarter(self):
        s = R.score(self.row, dumps({k: [] for k in self.ANSWER}))
        self.assertEqual((s["f1"], s["precision"], s["recall"], s["empty_respected"], s["parsed"]),
                         (0.0, 0.0, 0.0, 1.0, 1.0))

    def test_filling_a_list_esco_leaves_empty_costs_precision(self):
        s = R.score(self.row, dumps(dict(self.ANSWER, optional_knowledge=["welding theory"])))
        self.assertEqual((s["recall"], s["empty_respected"]), (1.0, 0.0))
        self.assertEqual(s["precision"], 0.8)

    def test_the_right_skill_in_the_wrong_list(self):
        swapped = {"essential_skills": ["operate crane"], "essential_knowledge": ["metallurgy"],
                   "optional_skills": ["weld metal", "read blueprints"], "optional_knowledge": []}
        s = R.score(self.row, dumps(swapped))
        self.assertEqual(s["pooled_f1"], 1.0)
        self.assertAlmostEqual(s["f1"], 0.25)

    def test_missing_keys_are_empty_lists(self):
        s = R.score(self.row, dumps({"essential_skills": ["weld metal", "read blueprints"]}))
        self.assertEqual((s["precision"], s["recall"], s["parsed"]), (1.0, 0.5, 1.0))


class Relevance(unittest.TestCase):
    def setUp(self):
        self.row = row(R.RELEVANCE, "es", {"relation": "optional"}, {})

    def test_ways_of_saying_optional(self):
        for text in ('{"relation": "optional"}', '{"relation": "Optional."}', '{"relation": "OPTIONAL"}',
                     '{"relation": optional}', "optional", '{"relation": "opcional"}', '{"relation": "optativa"}',
                     '```\n{"relation": "optional"}\n```', '{"Relation": " optional "}'):
            s = R.score(self.row, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0), text)
            self.assertEqual(R.classes(self.row, text), {"relation": ["optional", "optional"]})

    def test_wrong_and_unreadable(self):
        s = R.score(self.row, '{"relation": "essential"}')
        self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 1.0))
        self.assertEqual(R.classes(self.row, '{"relation": "no relacionado"}')["relation"], ["optional", "unrelated"])
        for text in ('{"relation": "essential or optional"}', '{"relation": null}', "It is probably optional.", "",
                     "{'relation': 'optional'}", '{"relation": "maybe"}'):
            s = R.score(self.row, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 0.0), text)
            self.assertEqual(R.classes(self.row, text)["relation"], ["optional", None])


class Normalise(unittest.TestCase):
    ANSWER = {"skill": "realizar estudios toxicológicos", "english": "perform toxicological studies",
              "type": "skill", "reuse": "cross-sector"}

    def setUp(self):
        self.row = row(R.NORMALISE, "es", self.ANSWER, {
            "skill": target("realizar estudios toxicológicos", ["efectuar estudios toxicológicos"], "es"),
            "english": target("perform toxicological studies", ["carry out toxicological studies"])})

    def test_labels_and_classes(self):
        s = R.score(self.row, dumps(self.ANSWER))
        self.assertEqual((s["concept"], s["skill_exact"], s["english_exact"], s["type"], s["reuse"]), (1.0,) * 5)
        s = R.score(self.row, dumps({"skill": "Efectuar estudios toxicologicos", "english": "toxicology",
                                     "type": "Knowledge", "reuse": "cross sector"}))
        self.assertEqual((s["skill_exact"], s["skill_concept"], s["english_concept"], s["concept"]), (0.0, 1.0, 0.0, 0.5))
        self.assertEqual((s["type"], s["reuse"]), (0.0, 1.0))

    def test_the_echoed_phrase_is_no_answer_when_the_block_left_it_out(self):
        s = R.score(self.row, dumps(dict(self.ANSWER, skill="hacer estudios toxicológicos", english="x")))
        self.assertEqual(s["concept"], 0.0)

    def test_classes_for_the_report(self):
        found = R.classes(self.row, dumps(dict(self.ANSWER, type="competence", reuse="everywhere")))
        self.assertEqual(found, {"type": ["skill", "skill"], "reuse": ["cross-sector", None]})

    def test_english_row(self):
        r = row(R.NORMALISE, "en", {"skill": "weld metal", "english": "weld metal", "type": "skill",
                                    "reuse": "sector-specific"}, {"skill": target("weld metal"), "english": None})
        s = R.score(r, '{"english": "Weld metal", "type": "skill", "reuse": "sector-specific"}')
        self.assertEqual((s["concept"], s["skill_exact"]), (1.0, 1.0))
        self.assertIsNone(s["english_concept"])


class SkillOccupations(unittest.TestCase):
    ANSWER = {"occupations": ["jefe de cocina/jefa de cocina", "gerente de restaurante"]}

    def setUp(self):
        self.row = row(R.OCCUPATIONS, "es", self.ANSWER, {
            "cap": 8, "held_out": [1],
            "full": [target("jefe de cocina/jefa de cocina", ["chef"], "es"), target("gerente de restaurante", [], "es")],
            "optional": [target("pastelero/pastelera", [], "es")]})

    def test_set_scoring(self):
        s = R.score(self.row, dumps({"occupations": ["Gerente de restaurante", "jefa de cocina"]}))
        self.assertEqual((s["f1"], s["f1_exact"], s["recall_held_out"]), (1.0, 1.0, 1.0))
        s = R.score(self.row, dumps(["chef"]))
        self.assertEqual((s["precision"], s["recall"], s["recall_held_out"]), (1.0, 0.5, 0.0))
        self.assertLess(s["f1_exact"], s["f1"])

    def test_an_optional_occupation_is_wrong_but_linked(self):
        s = R.score(self.row, dumps({"occupations": ["pastelera", "jefe de cocina", "fontanero"]}))
        self.assertAlmostEqual(s["precision"], 1 / 3.0)
        self.assertAlmostEqual(s["precision_linked"], 2 / 3.0)

    def test_more_than_the_cap(self):
        many = ["oficio %d" % i for i in range(8)] + ["jefe de cocina", "gerente de restaurante"]
        s = R.score(self.row, dumps({"occupations": many}))
        self.assertEqual((s["precision"], s["recall"]), (0.0, 0.0))


class ProseAndDescription(unittest.TestCase):
    def test_describe(self):
        text = "Perform tests to detect poisons or drug misuse."
        r = row(R.DESCRIBE, "en", text, {})
        self.assertEqual(R.score(r, "Definition: " + text)["chrf"], 1.0)
        self.assertEqual(R.score(r, "")["chrf"], 0.0)
        self.assertEqual(R.classes(r, text), {})

    def test_from_description(self):
        r = row(R.FROM_DESCRIPTION, "en", {"skill": "perform toxicological studies", "type": "skill"},
                {"skill": target("perform toxicological studies", ["carry out toxicological studies"])})
        s = R.score(r, '{"skill": "Carry out toxicological studies", "type": "skill/competence"}')
        self.assertEqual((s["concept"], s["skill_exact"], s["type"]), (1.0, 0.0, 1.0))
        s = R.score(r, '{"skill": "toxicology", "type": "knowledge"}')
        self.assertEqual((s["concept"], s["type"], s["parsed"]), (0.0, 0.0, 1.0))
        self.assertEqual(R.classes(r, '{"skill": "x", "type": "conocimiento"}'), {"type": ["skill", "knowledge"]})


class Module(unittest.TestCase):
    def test_interface(self):
        self.assertEqual(len(R.TASKS), 7)
        self.assertEqual(set(R.PRIMARY), set(R.TASKS))
        self.assertEqual(set(R.SCORERS), set(R.TASKS))
        self.assertEqual(set(R.ANNOTATORS), set(R.TASKS))


def built_rows():
    rows = []
    for path in EVAL_FILES:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows += [r for r in map(json.loads, f) if r["task"] in R.TASKS]
    return rows


class AfterTheAudit(unittest.TestCase):
    """Rules added after the audit of the scorer; each test names what it pins."""
    ANSWER = {"essential_skills": ["weld metal", "read blueprints"], "essential_knowledge": ["metallurgy"],
              "optional_skills": ["operate crane"], "optional_knowledge": []}

    def setUp(self):
        self.row = row(R.ROLE, "en", self.ANSWER, {"input": "welder", "buckets": {
            "essential_skills": bucket(["weld metal", "read blueprints", "grind surfaces"], [0, 1], cap=2),
            "essential_knowledge": bucket(["metallurgy"], [0], cap=8),
            "optional_skills": bucket(["operate crane"], [0], cap=12),
            "optional_knowledge": bucket([], [], cap=8)}})

    def test_knowing_the_skills_and_knowing_the_split_are_read_apart(self):
        """Audit: gold with essential and optional swapped scored 0.000 on the
        primary. The strict reading still does; the lenient one ignores the
        bucket, and the primary is their mean."""
        a = self.ANSWER
        swapped = {"essential_skills": a["optional_skills"], "essential_knowledge": a["optional_knowledge"],
                   "optional_skills": a["essential_skills"], "optional_knowledge": a["essential_knowledge"]}
        s = R.score(self.row, dumps(swapped))
        self.assertEqual((s["f1"], s["pooled_f1"], s["pooled_soft_f1"], s["f1_blend"]), (0.0, 1.0, 1.0, 0.5))
        s = R.score(self.row, dumps(a))
        self.assertEqual((s["f1"], s["pooled_f1"], s["pooled_soft_f1"], s["f1_blend"], s["recall_asked"]),
                         (1.0,) * 5)
        # Another right item instead of one the gold answer kept: still complete.
        other = dict(a, essential_skills=["grind surfaces", "weld metal"])
        s = R.score(self.row, dumps(other))
        self.assertEqual((s["f1"], s["f1_blend"]), (1.0, 1.0))
        self.assertAlmostEqual(s["recall_asked"], 3 / 4.0)

    def test_the_four_lists_nested_the_other_way(self):
        """Audit: {"essential": {"skills", "knowledge"}, "optional": {...}} was unparsed."""
        a = self.ANSWER
        nested = {"essential": {"skills": a["essential_skills"], "knowledge": a["essential_knowledge"]},
                  "optional": {"skills": a["optional_skills"], "knowledge": a["optional_knowledge"]}}
        s = R.score(self.row, dumps(nested))
        self.assertEqual((s["f1"], s["parsed"], s["format_clean"]), (1.0, 1.0, 1.0))
        self.assertEqual(R.score(self.row, dumps({"essential": ["weld metal"]}))["parsed"], 0.0)

    def test_dumping_labels_cannot_win_the_soft_score(self):
        """Audit: 300 labels of other occupations in every bucket scored soft_f1 0.18."""
        junk = ["weld plastic pipe %d" % i for i in range(300)] + ["weld metal parts"]
        s = R.score(self.row, dumps({k: junk for k in self.ANSWER}))
        self.assertEqual((s["f1"], s["soft_f1"], s["pooled_soft_f1"], s["f1_blend"]), (0.0, 0.0, 0.0, 0.0))

    def relevance(self, relation, lang="es"):
        r = row(R.RELEVANCE, lang, {"relation": relation}, {})
        r["messages"][0]["content"] = ('¿Es «soldar» esencial, optativo o ajeno para un soldador? Esquema: '
                                       '{"relation": cadena}, "essential", "optional" o "unrelated".')
        return r

    def test_the_words_the_prompts_themselves_use(self):
        """Audit: 52 Spanish prompts say 'esencial, optativo o ajeno' and 51
        Portuguese ones 'essencial, facultativo ou alheio'; 'ajeno' and
        'alheio' were not read, nor a class with a remark."""
        for relation, values in (("unrelated", ("ajeno", "ajena", "alheio", "alheia", "irrelevant", "not relevant")),
                                 ("essential", ("esencial", "necessary", "essential (normally required)")),
                                 ("optional", ("optativo", "facultativo", "Optional (some jobs only)"))):
            r = self.relevance(relation)
            for value in values:
                s = R.score(r, dumps({"relation": value}))
                self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0), value)
        r = self.relevance("optional")
        for key in ("relación", "relação", "Relation"):
            self.assertEqual(R.score(r, dumps({key: "optional"}))["accuracy"], 1.0, key)
        self.assertEqual(R.score(r, dumps({"relation": "essential (or optional)"}))["parsed"], 0.0)

    def test_linked_reads_the_link_apart_from_its_kind(self):
        """Audit: essential against optional is ESCO's editorial call. 'linked'
        is right when the answer and the gold agree on linked or not."""
        r = self.relevance("optional")
        s = R.score(r, dumps({"relation": "essential"}))
        self.assertEqual((s["accuracy"], s["linked"]), (0.0, 1.0))
        s = R.score(r, dumps({"relation": "unrelated"}))
        self.assertEqual((s["accuracy"], s["linked"]), (0.0, 0.0))
        self.assertEqual(R.score(r, "no idea")["linked"], 0.0)
        self.assertEqual(R.score(self.relevance("unrelated"), dumps({"relation": "ajeno"}))["linked"], 1.0)

    def test_an_optional_link_is_not_a_wrong_occupation(self):
        """Audit: half of the essential occupations plus as many optional-linked
        ones scored F1 0.51 with precision_linked 1.0."""
        r = row(R.OCCUPATIONS, "en", {"occupations": ["welder", "boilermaker"]}, {
            "input": "weld metal", "cap": 8, "full": [target("welder"), target("boilermaker")],
            "optional": [target("pipe fitter")], "held_out": [0]})
        s = R.score(r, dumps({"occupations": ["welder", "pipe fitter"]}))
        self.assertEqual((s["precision"], s["precision_linked"], s["recall"]), (0.5, 1.0, 0.5))
        self.assertAlmostEqual(s["f1"], 0.5)
        self.assertAlmostEqual(s["f1_linked"], 2 / 3.0)
        self.assertAlmostEqual(s["soft_f1"], 2 / 3.0)
        self.assertAlmostEqual(s["f1_blend"], (0.5 + 2 / 3.0) / 2)
        s = R.score(r, dumps({"occupations": ["welders", "the boilermaker"]}))
        # A plural is the label but not its exact form; a leading article is no part of a label.
        self.assertEqual((s["f1"], s["f1_exact"], s["recall_held_out"]), (1.0, 0.5, 1.0))

    def test_a_skill_in_other_words(self):
        """Audit: 'iniciar el contacto con vendedores' against '... con los
        vendedores' and 'Ruby' against 'Ruby (programación informática)' scored 0."""
        r = row(R.NORMALISE, "es", {"skill": "iniciar el contacto con los vendedores",
                                    "english": "initiate contact with sellers", "type": "skill",
                                    "reuse": "sector-specific"},
                {"input": "ponerse en contacto con los vendedores",
                 "skill": target("iniciar el contacto con los vendedores", lang="es"),
                 "english": target("initiate contact with sellers")})
        s = R.score(r, dumps({"skill": "iniciar el contacto con vendedores", "english": "initiate contact with seller",
                              "type": "skill", "reuse": "sector-specific"}))
        self.assertEqual((s["skill_exact"], s["skill_concept"], s["english_concept"], s["label"]), (0.0, 1.0, 1.0, 1.0))
        s = R.score(r, dumps({"skill": "ponerse en contacto con los vendedores", "english": "contact sellers"}))
        self.assertEqual((s["skill_concept"], s["skill_soft"]), (0.0, 0.0))            # the input again
        self.assertEqual(s["english_concept"], 0.0)
        self.assertAlmostEqual(s["english_soft"], 0.8)
        self.assertAlmostEqual(s["label"], (0.0 + 0.4) / 2)
        ruby = row(R.FROM_DESCRIPTION, "es", {"skill": "Ruby (programación informática)", "type": "knowledge"},
                   {"skill": target("Ruby (programación informática)", lang="es")})
        s = R.score(ruby, dumps({"skill": "Ruby", "type": "knowledge"}))
        self.assertEqual((s["concept"], s["concept_soft"], s["label"], s["type"]), (0.0, 0.5, 0.25, 1.0))


@unittest.skipUnless(all(os.path.exists(p) for p in EVAL_FILES), "out/eval is not built")
class SecondAudit(unittest.TestCase):
    """Rules added after the second audit; each test names what it pins."""
    ANSWER = AfterTheAudit.ANSWER

    def setUp(self):
        self.row = row(R.ROLE, "en", self.ANSWER, {"input": "welder", "buckets": {
            "essential_skills": bucket(["weld metal", "read blueprints", "grind surfaces"], [0, 1], cap=2),
            "essential_knowledge": bucket(["metallurgy"], [0], cap=8),
            "optional_skills": bucket(["operate crane"], [0], cap=12),
            "optional_knowledge": bucket([], [], cap=8)}})

    def test_the_lenient_reading_is_never_below_the_strict_one(self):
        """Audit: the gold answer with made-up items appended to the first
        list scored LOWER on the 'lenient' pooled reading than on the strict
        one (0.41 against 0.80 with 20 extra items): the surplus used up the
        pooled budget and the right items of the later lists fell 'over'."""
        for extra in (0, 1, 2, 4, 8, 20, 60):
            answer = dict(self.ANSWER)
            answer["essential_skills"] = self.ANSWER["essential_skills"] + ["made up %d" % i for i in range(extra)]
            s = R.score(self.row, dumps(answer))
            self.assertGreaterEqual(s["pooled_soft_f1"] + 1e-12, s["f1"], extra)
            self.assertGreaterEqual(s["pooled_f1"] + 1e-12, s["f1"], extra)
            self.assertEqual(s["recall"], 1.0, extra)
            if extra:
                self.assertLess(s["f1"], 1.0)
        # Items beyond a cap are still wrong in the pooled reading: dumping cannot win it.
        s = R.score(self.row, dumps(dict(self.ANSWER, essential_skills=["weld metal", "read blueprints",
                                                                         "grind surfaces"])))
        self.assertAlmostEqual(s["pooled_f1"], s["f1"])
        self.assertLess(s["pooled_f1"], 1.0)

    def test_surplus_and_swaps_together(self):
        a = self.ANSWER
        swapped = {"essential_skills": a["optional_skills"] + ["x1", "x2", "x3"], "essential_knowledge": [],
                   "optional_skills": a["essential_skills"], "optional_knowledge": a["essential_knowledge"]}
        s = R.score(self.row, dumps(swapped))
        self.assertEqual(s["f1"], 0.0)
        # 4 right of the 4 asked; 7 items counted, of which x2 and x3 fell over the cap of 2.
        self.assertAlmostEqual(s["pooled_soft_f1"], 2 * (4 / 7.0) * 1.0 / (4 / 7.0 + 1.0))
        self.assertAlmostEqual(s["pooled_f1"], s["pooled_soft_f1"])

    def test_one_list_under_another_key(self):
        """Audit: a one-key object under another key name was read in two tasks and refused in six."""
        r = row(R.OCCUPATIONS, "en", {"occupations": ["baker", "pastry chef"]},
                {"cap": 8, "full": [target("baker"), target("pastry chef")], "optional": []})
        for text in (dumps({"answer": ["baker", "pastry chef"]}), dumps({"result": ["Pastry chef", "baker"]})):
            s = R.score(r, text)
            self.assertEqual((s["f1"], s["parsed"]), (1.0, 1.0), text)
        self.assertEqual(R.score(r, dumps({"answer": "baker"}))["parsed"], 0.0)
        rel = row(R.RELEVANCE, "en", {"relation": "optional"}, {})
        s = R.score(rel, dumps({"answer": "optional"}))
        self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0))
        self.assertEqual(R.classes(rel, dumps({"answer": "optional"})), {"relation": ["optional", "optional"]})

    def test_a_draft_before_the_class(self):
        """Audit: a draft before the answer left 150 skill-relevance test rows unreadable."""
        rel = row(R.RELEVANCE, "en", {"relation": "optional"}, {})
        rel["messages"][0]["content"] = ('Is it needed? JSON only: {"relation": "essential"}, '
                                         '{"relation": "optional"} or {"relation": "unrelated"}')
        s = R.score(rel, 'Draft: {"relation": "essential"}\nFinal answer: {"relation": "optional"}')
        self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0))
        s = R.score(rel, '{"relation": "essential"}, {"relation": "optional"} or {"relation": "unrelated"}')
        self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 0.0))

    def test_another_occupation_in_a_list_of_occupations(self):
        r = row(R.OCCUPATIONS, "en", {"occupations": ["pastry chef"]},
                {"cap": 8, "full": [target("pastry chef")], "optional": [], "other": ["pastry maker"]})
        self.assertEqual(R.score(r, dumps({"occupations": ["pastry maker"]}))["soft_f1"], 0.0)
        self.assertGreater(R.score(r, dumps({"occupations": ["pastry cook chef"]}))["soft_f1"], 0.5)

    def test_unreadable_items_each_count(self):
        """Audit: five unreadable list items counted as one wrong item."""
        r = row(R.OCCUPATIONS, "en", {"occupations": ["baker", "pastry chef"]},
                {"cap": 8, "full": [target("baker"), target("pastry chef")], "optional": []})
        one = R.score(r, dumps({"occupations": ["baker", "pastry chef", None]}))
        five = R.score(r, dumps({"occupations": ["baker", "pastry chef", None, {}, True, 3.5, None]}))
        self.assertAlmostEqual(one["precision"], 2 / 3.0)
        self.assertAlmostEqual(five["precision"], 2 / 7.0)


class OnEvalFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = built_rows()

    def test_every_task_has_rows(self):
        self.assertEqual({r["task"] for r in self.rows}, set(R.TASKS))

    def test_gold_answer_scores_one_and_nothing_scores_zero(self):
        for r in self.rows:
            gold = R.score(r, r["messages"][1]["content"])
            name = R.PRIMARY[r["task"]]
            self.assertEqual((gold[name], gold["parsed"], gold["format_clean"]), (1.0, 1.0, 1.0), r["id"])
            empty = R.score(r, "")
            self.assertEqual(set(empty), set(gold), r["id"])
            for metric, value in empty.items():
                self.assertEqual(value is None, gold[metric] is None, (r["id"], metric))
                self.assertIn(value, (0.0, None), (r["id"], metric))

    def test_junk_never_raises_and_stays_in_range(self):
        for r in self.rows[::7]:
            for text in JUNK:
                for value in R.score(r, text).values():
                    self.assertTrue(value is None or 0.0 <= value <= 1.0, (r["id"], text))
                R.classes(r, text)

    def test_tags(self):
        kinds = set()
        for r in self.rows:
            tags = r["score"]["tags"]
            kinds.add(tags["kind"])
            self.assertEqual(tags["kind"] == "unseen-family", r["split"] == "eval_a", r["id"])
            self.assertIn(tags["hard"], ("yes", "no"))
            self.assertTrue(all(isinstance(v, str) for v in tags.values()))
        self.assertEqual(kinds, {"unseen-family", "unseen-occupation", "held-out-skill"})

    def test_lists_expected_inside_full_and_within_the_cap(self):
        for r in self.rows:
            for key, b in r["score"].get("buckets", {}).items():
                self.assertLessEqual(len(b["expected"]), b["cap"], r["id"])
                self.assertEqual(len(b["expected"]), len(r["answer"][key]), r["id"])
                self.assertTrue(all(0 <= i < len(b["full"]) for i in b["expected"] + b["held_out"]), r["id"])

    def test_blocks_are_what_annotate_builds(self):
        try:
            from lib import esco
            esco.skills("en")
        except (ImportError, OSError):
            self.skipTest("the ESCO source data is not here")
        seen = {}
        for r in self.rows:
            seen.setdefault(r["task"], []).append(r)
        for task, rows in seen.items():
            for r in rows[:12]:
                gold = {k: v for k, v in r.items() if k != "score"}
                block = {k: v for k, v in r["score"].items() if k not in ("cluster", "distractors")}
                # evalset.build adds the wording tag on top of annotate (tests.test_evalset checks it)
                block["tags"] = {k: v for k, v in block["tags"].items() if k != "wording"}
                self.assertEqual(R.annotate(gold), block, r["id"])


if __name__ == "__main__":
    unittest.main()
