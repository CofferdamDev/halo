"""Tests of score.us.

The first part scores made-up rows and needs nothing on disk. The second
part runs over the built eval files (out/eval) and skips when they are
absent; its last test rebuilds 'score' blocks from the source data and skips
when that is absent too.
"""
import json
import os
import unittest

from score import text as T
from score import us as U

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HALO_OUT", os.path.join(os.path.dirname(HERE), "out"))
EVAL_FILES = [os.path.join(OUT, "eval", name) for name in ("test.jsonl", "dev.jsonl")]
JUNK = ("", " ", "{", "[]", "null", "42", '"text"', '{"occupations": 5}', '{"esco": "a, b"}',
        '{"soc": {"a": 1}, "occupation": []}', "```json\n{\n```", "\x00�",
        '{"esco": [null, 3, [], {}, {"occupation": 4, "match": []}]}', '{"occupation": null, "isco": 21.5}')


def target(pref, others=()):
    forms = T.accept_forms(pref, "en")
    return {"pref": forms, "alt": sorted(set(T.accept_forms(list(others), "en")) - set(forms))}


def row(task, answer, block):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {"id": "0" * 16, "task": task, "lang": "en", "split": "eval_a", "concepts": [], "source": "made-up",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": text}],
            "answer": answer, "score": block}


def dumps(value):
    return json.dumps(value)


class Title(unittest.TestCase):
    ANSWER = {"occupation": "Registered Nurses", "soc": "29-1141.00"}

    def setUp(self):
        self.row = row(U.T_NORMALISE, self.ANSWER, {
            "occupation": target("Registered Nurses", ["Staff Nurse", "RN (Registered Nurse)"]), "soc": "29-1141.00"})

    def score(self, **fields):
        return U.score(self.row, dumps(fields))

    def test_gold(self):
        s = self.score(**self.ANSWER)
        self.assertEqual((s["concept_code"], s["occupation_exact"], s["soc_8"], s["soc_depth"]), (1.0,) * 4)

    def test_title_forms(self):
        self.assertEqual(self.score(occupation="registered nurses", soc="29-1141.00")["occupation_exact"], 1.0)
        s = self.score(occupation="Staff nurse", soc="29-1141.00")
        self.assertEqual((s["occupation_exact"], s["occupation_concept"], s["concept_code"]), (0.0, 1.0, 1.0))
        # The title in the singular, or with its words in another order, is
        # the title (finding: 'Phlebotomist' for 'Phlebotomists' scored 0).
        s = self.score(occupation="Registered Nurse", soc="29-1141.00")
        self.assertEqual((s["occupation_exact"], s["occupation_concept"], s["concept_code"]), (0.0, 1.0, 1.0))
        s = self.score(occupation="Nurses, Registered", soc="29-1141.00")
        self.assertEqual((s["occupation_concept"], s["label_code"]), (1.0, 1.0))
        # Another occupation is not: half the words in common is half the soft credit.
        s = self.score(occupation="Licensed Nurses", soc="29-1141.00")
        self.assertEqual((s["occupation_concept"], s["occupation_soft"]), (0.0, 0.5))
        self.assertEqual((s["concept_code"], s["soft_code"], s["label_code"]), (0.5, 0.75, 0.625))

    def test_code_by_prefix(self):
        for code in ("29-1141", "291141", "29-1141.00", "SOC 29-1141.00", " 29–1141.00 "):
            self.assertEqual(self.score(occupation="x", soc=code)["soc_8"], 1.0, code)
        s = self.score(occupation="x", soc="29-1141.01")
        self.assertEqual([s["soc_%d" % n] for n in (8, 6, 5, 3, 2)], [0.0, 1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(s["soc_depth"], 0.8)
        self.assertAlmostEqual(s["concept_code"], 0.4)
        s = self.score(occupation="x", soc="29-2061.00")
        self.assertEqual([s["soc_%d" % n] for n in (8, 6, 5, 3, 2)], [0.0, 0.0, 0.0, 0.0, 1.0])
        s = self.score(occupation="x", soc="29")
        self.assertEqual((s["soc_2"], s["soc_3"]), (1.0, 0.0))
        self.assertEqual(self.score(occupation="x", soc="nurse")["soc_depth"], 0.0)
        # Another name for one key is read when the object is otherwise the asked one ...
        self.assertEqual(self.score(occupation="Registered Nurses", code="29-1141.00")["concept_code"], 1.0)
        # ... but an object with none of the asked keys is not an answer to this prompt.
        self.assertEqual(self.score(title="Registered Nurses", code="29-1141.00")["parsed"], 0.0)

    def test_unreadable(self):
        s = U.score(self.row, "Registered Nurses, 29-1141.00")
        self.assertTrue(all(v == 0.0 for v in s.values()))


class Candidates(unittest.TestCase):
    ANSWER = {"occupations": [{"occupation": "Atmospheric and Space Scientists", "soc": "19-2021.00"},
                              {"occupation": "News Analysts, Reporters, and Journalists", "soc": "27-3023.00"}]}

    def setUp(self):
        self.row = row(U.T_CANDIDATES, self.ANSWER, {"candidates": [
            {"o": target("Atmospheric and Space Scientists"), "soc": "19-2021.00"},
            {"o": target("News Analysts, Reporters, and Journalists"), "soc": "27-3023.00"}]})

    def test_named_by_code_or_title(self):
        s = U.score(self.row, dumps(self.ANSWER))
        self.assertEqual((s["f1"], s["soc_8"], s["title"]), (1.0, 1.0, 1.0))
        s = U.score(self.row, dumps({"occupations": [{"soc": "27-3023"}, {"occupation": "atmospheric and space scientists"}]}))
        self.assertEqual((s["f1"], s["soc_8"], s["title"]), (1.0, 0.5, 0.5))
        s = U.score(self.row, dumps({"occupations": [{"occupation": "Meteorologists", "soc": "19-2021.00"},
                                                     {"occupation": "Reporters", "soc": "27-3022.00"}]}))
        self.assertEqual((s["precision"], s["recall"]), (0.5, 0.5))

    def test_empty(self):
        s = U.score(self.row, '{"occupations": []}')
        self.assertEqual((s["f1"], s["parsed"]), (0.0, 1.0))


class ToEsco(unittest.TestCase):
    def test_label_and_isco(self):
        r = row(U.T_TO_ESCO, {"occupation": "transport engineer", "isco": "2142"},
                {"occupation": target("transport engineer", ["traffic engineer"]), "isco": "2142"})
        self.assertEqual(U.score(r, '{"occupation": "Transport Engineer", "isco": 2142}')["concept_code"], 1.0)
        s = U.score(r, '{"occupation": "Traffic engineer", "isco": "2149"}')
        self.assertEqual((s["occupation_exact"], s["occupation_concept"], s["isco_depth"]), (0.0, 1.0, 0.75))
        self.assertEqual(U.score(r, '{"occupation": "Transportation Engineer", "isco": "2142"}')["concept_code"], 0.5)


class Crosswalk(unittest.TestCase):
    ANSWER = {"esco": [{"occupation": "civil engineer", "match": "narrowMatch"},
                       {"occupation": "transport engineer", "match": "exactMatch"}]}

    def setUp(self):
        self.row = row(U.T_CROSSWALK, self.ANSWER, {"items": [
            {"o": target("civil engineer"), "match": "narrowMatch"},
            {"o": target("transport engineer", ["traffic engineer"]), "match": "exactMatch"}]})

    def test_occupations_as_a_set_and_the_match_type(self):
        s = U.score(self.row, dumps(self.ANSWER))
        self.assertEqual((s["f1"], s["f1_exact"], s["match"]), (1.0, 1.0, 1.0))
        s = U.score(self.row, dumps({"esco": [{"occupation": "Traffic engineer", "match": "exact match"},
                                              {"occupation": "Civil Engineer", "match": "broadMatch"}]}))
        self.assertEqual((s["f1"], s["match"]), (1.0, 0.5))
        self.assertLess(s["f1_exact"], 1.0)
        s = U.score(self.row, dumps([{"occupation": "civil engineer", "match": "narrow"}, {"occupation": "architect"}]))
        self.assertEqual((s["precision"], s["recall"], s["match"]), (0.5, 0.5, 0.5))
        s = U.score(self.row, dumps({"esco": ["transport engineer"]}))
        self.assertEqual((s["precision"], s["recall"], s["match"]), (1.0, 0.5, 0.0))


class Describe(unittest.TestCase):
    def test_prose(self):
        text = "Observe, research, and interpret astronomical phenomena."
        r = row(U.T_DESCRIBE, text, {})
        self.assertEqual(U.score(r, text)["chrf"], 1.0)
        self.assertEqual(U.score(r, "Answer: " + text)["chrf"], 1.0)
        self.assertLess(U.score(r, "Astronomers")["chrf"], 0.3)
        self.assertEqual(U.classes(r, text), {})


class Module(unittest.TestCase):
    def test_interface(self):
        self.assertEqual(len(U.TASKS), 6)
        self.assertEqual(set(U.PRIMARY), set(U.TASKS))
        self.assertEqual(set(U.SCORERS), set(U.TASKS))
        self.assertEqual(set(U.ANNOTATORS), set(U.TASKS))


def built_rows():
    rows = []
    for path in EVAL_FILES:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows += [r for r in map(json.loads, f) if r["task"] in U.TASKS]
    return rows


class AfterTheAudit(unittest.TestCase):
    """Rules added after the audit of the scorer; each test names what it pins."""

    def title(self, official, others=(), code="53-7064.00", given=None):
        block = {"occupation": target(official, others), "soc": code}
        if given:
            block["input"] = given
        return row(U.T_NORMALISE, {"occupation": official, "soc": code}, block)

    def test_the_title_in_the_singular_or_in_natural_word_order(self):
        """Audit: 'Phlebotomist' for 'Phlebotomists' and 'Hand Packers and
        Packagers' for 'Packers and Packagers, Hand' earned no label credit."""
        r = self.title("Packers and Packagers, Hand", ["Bagger"])
        for value in ("Hand Packers and Packagers", "hand packer and packager", "Packers and Packagers (Hand)",
                      "Baggers", "the bagger"):
            s = U.score(r, dumps({"occupation": value, "soc": "53-7064.00"}))
            self.assertEqual((s["occupation_concept"], s["label_code"]), (1.0, 1.0), value)
        s = U.score(self.title("Phlebotomists", code="31-9097.00"),
                    dumps({"occupation": "Phlebotomist", "soc": "31-9097.00"}))
        self.assertEqual((s["occupation_exact"], s["occupation_concept"], s["label_code"]), (0.0, 1.0, 1.0))
        s = U.score(r, dumps({"occupation": "Hand Packers", "soc": "53-7064.00"}))
        self.assertEqual(s["occupation_concept"], 0.0)
        self.assertAlmostEqual(s["occupation_soft"], 0.8)

    def test_a_code_with_its_title_behind_it(self):
        r = self.title("Phlebotomists", code="31-9097.00")
        for code in ("31-9097.00 Phlebotomists", "31-9097.00 - Phlebotomists", "O*NET-SOC 31-9097.00 (Phlebotomists)"):
            self.assertEqual(U.score(r, dumps({"occupation": "x", "soc": code}))["soc_8"], 1.0, code)

    def test_the_input_title_again_is_not_an_alternative(self):
        r = self.title("Lighting Technicians", ["Lamp Operators", "Light Tech"], code="27-4015.00",
                       given="Lamp Operator")
        for value in ("Lamp Operator", "Lamp Operators", "Operator, Lamp"):
            s = U.score(r, dumps({"occupation": value, "soc": ""}))
            self.assertEqual((s["occupation_concept"], s["occupation_soft"]), (0.0, 0.0), value)
        self.assertEqual(U.score(r, dumps({"occupation": "light tech", "soc": ""}))["occupation_concept"], 1.0)

    def test_lists_with_soft_credit(self):
        r = row(U.T_CROSSWALK, {"esco": [{"occupation": "engineering lecturer", "match": "exactMatch"}]},
                {"input": "Engineering Teachers, Postsecondary",
                 "items": [{"o": target("engineering lecturer", ["engineering professor"]), "match": "exactMatch"}]})
        s = U.score(r, dumps({"esco": [{"occupation": "Engineering lecturers", "match": "exact"}]}))
        self.assertEqual((s["f1"], s["f1_exact"], s["f1_blend"], s["match"]), (1.0, 0.0, 1.0, 1.0))
        s = U.score(r, dumps({"esco": [{"occupation": "senior engineering lecturer", "match": "exact"}]}))
        self.assertEqual(s["f1"], 0.0)
        self.assertAlmostEqual(s["soft_f1"], 0.8)                 # 'lecturer' is not a word of the input
        self.assertAlmostEqual(s["f1_blend"], 0.4)
        s = U.score(r, dumps({"esco": [{"occupation": "engineering teacher", "match": "exact"}]}))
        self.assertEqual(s["soft_f1"], 0.0)                       # only words the input gave


@unittest.skipUnless(all(os.path.exists(p) for p in EVAL_FILES), "out/eval is not built")
class SecondAudit(unittest.TestCase):
    """Rules added after the second audit; each test names what it pins."""

    def test_the_title_of_another_code_earns_no_overlap(self):
        other = T.loose_key("Machine Feeders and Offbearers", "en", bag=True)
        block = {"occupation": dict(target("Packers and Packagers, Hand"), other=[other]), "soc": "53-7064.00"}
        r = row(U.T_NORMALISE, {"occupation": "Packers and Packagers, Hand", "soc": "53-7064.00"}, block)
        s = U.score(r, dumps({"occupation": "Machine Offbearers and Feeders", "soc": "53-7064.00"}))
        self.assertEqual((s["occupation_soft"], s["soft_code"]), (0.0, 0.5))
        s = U.score(r, dumps({"occupation": "machine packers", "soc": "53-7064.00"}))
        self.assertGreater(s["occupation_soft"], 0.0)

    def test_one_list_under_another_key(self):
        r = row(U.T_CROSSWALK, {"esco": [{"occupation": "civil engineer", "match": "exactMatch"}]},
                {"items": [{"o": target("civil engineer"), "match": "exactMatch"}]})
        s = U.score(r, dumps({"answer": [{"occupation": "Civil engineer", "match": "exact match"}]}))
        self.assertEqual((s["f1"], s["match"], s["parsed"]), (1.0, 1.0, 1.0))
        c = row(U.T_CANDIDATES, {"occupations": [{"occupation": "Phlebotomists", "soc": "31-9097.00"}]},
                {"candidates": [{"o": target("Phlebotomists"), "soc": "31-9097.00"}]})
        s = U.score(c, dumps({"result": [{"occupation": "phlebotomist", "soc": "31-9097.00"}]}))
        self.assertEqual((s["f1"], s["parsed"]), (1.0, 1.0))


class OnEvalFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = built_rows()

    def test_every_task_has_rows(self):
        self.assertEqual({r["task"] for r in self.rows}, set(U.TASKS))

    def test_gold_answer_scores_one_and_nothing_scores_zero(self):
        for r in self.rows:
            gold = U.score(r, r["messages"][1]["content"])
            name = U.PRIMARY[r["task"]]
            self.assertEqual((gold[name], gold["parsed"], gold["format_clean"]), (1.0, 1.0, 1.0), r["id"])
            empty = U.score(r, "")
            self.assertEqual(set(empty), set(gold), r["id"])
            for metric, value in empty.items():
                self.assertEqual(value is None, gold[metric] is None, (r["id"], metric))
                self.assertIn(value, (0.0, None), (r["id"], metric))

    def test_junk_never_raises_and_stays_in_range(self):
        for r in self.rows:
            for text in JUNK:
                for value in U.score(r, text).values():
                    self.assertTrue(value is None or 0.0 <= value <= 1.0, (r["id"], text))

    def test_tags(self):
        for r in self.rows:
            tags = r["score"]["tags"]
            # What is held out in a US row is the ESCO occupation its code maps to,
            # never the SOC family: the kind says so and stays out of 'unseen-family'.
            self.assertIn(tags["kind"], ("unseen-esco-family", "unseen-esco-occupation"), r["id"])
            self.assertEqual(tags["kind"] == "unseen-esco-family", r["split"] == "eval_a", r["id"])
            self.assertIn(tags["hard"], ("yes", "no"))
            self.assertRegex(tags["group"], r"\A\d\d\Z")

    def test_the_input_title_is_never_an_alternative(self):
        for r in self.rows:
            if r["task"] == U.T_NORMALISE:
                self.assertNotIn(T.fold(r["score"]["input"], "en"), r["score"]["occupation"]["alt"], r["id"])

    def test_blocks_are_what_annotate_builds(self):
        try:
            from gold import us_titles
            us_titles.onet()
        except (ImportError, OSError):
            self.skipTest("the O*NET source data is not here")
        for r in self.rows[::5]:
            gold = {k: v for k, v in r.items() if k != "score"}
            block = {k: v for k, v in r["score"].items() if k not in ("cluster", "distractors")}
            # evalset.build adds the wording tag on top of annotate (tests.test_evalset checks it)
            block["tags"] = {k: v for k, v in block["tags"].items() if k != "wording"}
            self.assertEqual(U.annotate(gold), block, r["id"])


if __name__ == "__main__":
    unittest.main()
