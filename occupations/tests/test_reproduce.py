"""reproduce.py's scoring paths on synthetic rows, with a stand-in reader (no model, no Hub, no torch)."""
import json
import tempfile
import unittest
from pathlib import Path

import reproduce

ROWS = [
    {"id": f"q{i}", "type": t, "labels": ["A", "B", "C"], "correct_label": "B",
     "messages": [{"role": "user", "content": f"question {i}"}]}
    for i, t in enumerate(["snap"] * 6 + ["fit"] * 4)
]


def fake_reader(right):
    """Answers B (correct) for the ids in `right`, A otherwise."""
    def read(model, revision, rows):
        return {r["id"]: [0.0, -1.0, -2.0] if r["id"] not in right else [-1.0, 0.0, -2.0] for r in rows}
    return read


class ReproduceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "stage_b_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
        (d / "stage_b_clusters_test.jsonl").write_text(
            "".join(json.dumps({"id": r["id"], "cluster": f"c{i // 2}"}) + "\n" for i, r in enumerate(ROWS)))
        self.dir = d
        self.saved = reproduce.reader

    def tearDown(self):
        reproduce.reader = self.saved
        self.tmp.cleanup()

    def run_main(self, *args, right=()):
        reproduce.reader = lambda a: fake_reader(set(right))
        out = self.dir / "out"
        reproduce.main([*args, "--data-dir", str(self.dir), "--out", str(out)])
        return out

    def test_score_reports_one_model_per_type_and_overall(self):
        out = self.run_main("score", "--seed", "3", right={"q0", "q1", "q2", "q6"})
        rep = json.loads((out / "score.3.json").read_text())
        self.assertEqual(rep["model"], reproduce.SYSTEM_ONE)
        self.assertEqual(rep["types"]["snap"]["accuracy"], 0.5)
        self.assertEqual(rep["types"]["fit"]["accuracy"], 0.25)
        self.assertEqual(rep["types"]["all"]["accuracy"], 0.4)
        self.assertEqual(rep["types"]["all"]["questions"], 10)
        self.assertLessEqual(rep["types"]["all"]["lo"], 0.4)
        self.assertGreaterEqual(rep["types"]["all"]["hi"], 0.4)
        self.assertNotIn("seniority", rep["types"])

    def test_score_pins_the_base_revision(self):
        out = self.run_main("score", "--model", reproduce.SYSTEM_ONE_BASE[0])
        rep = json.loads((out / "score.0.json").read_text())
        self.assertEqual(rep["revision"], reproduce.SYSTEM_ONE_BASE[1])

    def test_answers_do_not_depend_on_the_seed(self):
        a = json.loads((self.run_main("score", "--seed", "1", right={"q1"}) / "score.1.json").read_text())
        b = json.loads((self.run_main("score", "--seed", "2", right={"q1"}) / "score.2.json").read_text())
        self.assertEqual({t: v["accuracy"] for t, v in a["types"].items()},
                         {t: v["accuracy"] for t, v in b["types"].items()})

    def test_limit_takes_an_even_sample(self):
        out = self.run_main("score", "--limit", "5")
        self.assertEqual(json.loads((out / "score.0.json").read_text())["types"]["all"]["questions"], 5)

    def test_system_one_still_pairs_both_models(self):
        out = self.run_main("system-one", right={"q0"})
        rep = json.loads((out / "report.json").read_text())["system_one"]
        self.assertEqual(rep["snap"]["questions"], 6)
        self.assertIn("difference", rep["snap"])


if __name__ == "__main__":
    unittest.main()
