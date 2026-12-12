"""official/snap.py on synthetic concepts and titles: the demo's question, and scoring by ISCO-08 unit group."""
import unittest

from official.snap import NONE_TEXT, fold, snap_row, summary, verdicts

CONCEPTS = {f"c{i}": {"es": {"text": f"oficio {i}: hace la tarea {i}."}, "pt": {"text": f"ofício {i}: faz a tarefa {i}."}}
            for i in range(6)}
ISCO = {"c0": "7126", "c1": "7126", "c2": "5120", "c3": "2221", "c4": "9112", "c5": "7212"}
TITLES = [{"id": "t1", "title": "Fontanero", "lang": "es", "isco08": "7126"},
          {"id": "t2", "title": "Cozinheiro  de bordo", "lang": "pt", "isco08": "5120"},
          {"id": "t3", "title": "Soldador", "lang": "es", "isco08": "7212"}]


class OfficialSnapTest(unittest.TestCase):
    def rows(self):
        return [snap_row(t, ["c0", "c1", "c2", "c3", "c4"], CONCEPTS) for t in TITLES]

    def test_the_question_is_the_demos(self):
        r = self.rows()[1]
        self.assertEqual(r["labels"], list("ABCDEF"))
        self.assertEqual(sorted(r["options"]), ["c0", "c1", "c2", "c3", "c4", "none"])
        text = r["messages"][0]["content"]
        self.assertIn('Input:\n"""\nCozinheiro de bordo\n"""', text)
        self.assertIn("in Portuguese. Which ESCO occupation does it name?", text)
        self.assertIn(NONE_TEXT, text)
        self.assertTrue(text.endswith("Reply with the single uppercase letter (A-F) only."))

    def test_the_order_is_fixed_by_the_phrase(self):
        self.assertEqual(self.rows()[0]["options"], self.rows()[0]["options"])
        self.assertNotEqual(self.rows()[0]["options"], self.rows()[2]["options"])

    def test_a_pick_is_right_by_unit_group(self):
        rows = self.rows()
        def pick(r, c):
            return [0.0 if o == c else -5.0 for o in r["options"]]
        answers = {"t1": pick(rows[0], "c1"), "t2": pick(rows[1], "none"), "t3": pick(rows[2], "c0")}
        v = verdicts(rows, answers, TITLES, ISCO)
        self.assertEqual(v["t1"]["verdict"], "right")   # c1 is in 7126 too, not only c0
        self.assertEqual(v["t2"]["verdict"], "none")
        self.assertEqual(v["t3"]["verdict"], "wrong")
        self.assertFalse(v["t3"]["offered"])            # no option in 7212
        rep = summary(TITLES, {"m": v}, exact={"t1"})
        self.assertEqual(rep["all/all"]["titles"], 3)
        self.assertEqual(rep["all/all"]["m"]["right"], 0.3333)
        self.assertEqual(rep["es/exact"]["m"]["right"], 1.0)
        self.assertEqual(rep["all/all"]["retriever_offered"], 0.6667)
        self.assertEqual(rep["all/all"]["m"]["right_when_offered"], 0.5)

    def test_fold(self):
        self.assertEqual(fold("Técnico/a de Sistemas!"), "tecnico a de sistemas")


if __name__ == "__main__":
    unittest.main()
