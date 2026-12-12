"""M2's scorers (m2/) and M1's adapter and Halo files (m1/) read no held-out evidence, and their
outputs cover the rows the cascade reads.

Needs numpy and scikit-learn (the .venv beside halo/), the ESCO source (HALO_DATA_ROOT) and
out/stage-b built; the output checks also need the M2 and M1 runs:

    .venv/bin/python -m m2.pairs --stage-b out/stage-b && .venv/bin/python -m m2.fit --stage-b out/stage-b
    .venv/bin/python -m m2.seniority --stage-b out/stage-b && .venv/bin/python -m m1.halo_data --stage-b out/stage-b
    .venv/bin/python -m unittest tests.test_suite_m1_m2
"""
import json
import unittest

from lib.paths import OUT

DIR = OUT / "stage-b"
BUILT = (DIR / "manifest.json").is_file() and (DIR / "cache" / "registry.f16.npy").is_file()
TYPES = ("skill-held", "requirement-level", "fit", "seniority")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@unittest.skipUnless(BUILT, "out/stage-b and its registry cache are not built")
class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from m2.pairs import Evidence
        from stageb import common as C
        cls.C, cls.ev = C, Evidence(str(DIR))

    def test_relations_are_train_only(self):
        C = self.C
        for o, rel in self.ev.R.items():
            self.assertEqual(C.concept_side(C.OCCUPATION, o), "train")
            for s in rel:
                self.assertEqual(C.concept_side(C.SKILL, s), "train", (o, s))

    def test_train_neighbours_leave_out_the_family(self):
        from evalset.sources import minor_group
        from lib import esco
        keys = read(DIR / "m2" / "skill-held.train.jsonl")[:300]
        for k in keys:
            top, _ = self.ev.neighbours(self.ev.masked(k["occupation"], True), k["occupation"])
            names = [self.ev.train_occ[t] for t in top]
            self.assertNotIn(k["occupation"], names)
            same_minor = any(minor_group(n) == minor_group(k["occupation"]) for n in names)
            same_root = any(esco.occupation_root(n) == esco.occupation_root(k["occupation"]) for n in names)
            self.assertFalse(same_minor and same_root, k["pair_key"])

    def test_popularity_leaves_out_the_row_and_its_family(self):
        """A skill only the row's own occupation lists reads as listed by nobody (review 2026-12-06)."""
        ev = self.ev
        for o in ev.train_occ[:400]:
            own = [s for s in ev.R[o] if ev.pop[s] == 1]
            if own:
                k = {"occupation": o, "skill": own[0], "side": "dev", "pair_key": "test|" + o}
                f = ev.features(k)
                from m2.pairs import FEATURES
                self.assertEqual(f[FEATURES.index("pop")], 0.0, o)
                return
        self.skipTest("no skill listed by one train occupation only")

    def test_eval_neighbours_are_train_occupations(self):
        C = self.C
        for k in read(DIR / "m2" / "skill-held.dev.jsonl")[:200]:
            top, _ = self.ev.neighbours(self.ev.masked(k["occupation"], False), k["occupation"])
            for t in top:
                self.assertEqual(C.concept_side(C.OCCUPATION, self.ev.train_occ[t]), "train")


@unittest.skipUnless(BUILT, "out/stage-b is not built")
class Outputs(unittest.TestCase):
    def test_every_dev_row_has_an_m2_answer(self):
        for t in TYPES:
            path = OUT / "m2" / f"{t}.dev.jsonl"
            if not path.is_file():
                self.skipTest(f"{path} is not built")
            rows = read(DIR / "rows" / t / "dev.jsonl")
            dump = {d["row_id"]: d for d in read(path)}
            self.assertEqual(set(dump), {r["id"] for r in rows}, t)
            for r in rows:
                d = dump[r["id"]]
                self.assertIn(d["best"], r["values"], t)
                self.assertEqual(d["correct"], r["correct_value"], t)
                self.assertAlmostEqual(sum(d["probs"].values()), 1.0, places=3)

    def test_fit_titles_parse(self):
        from m2.fit import job_title
        for r in read(DIR / "rows" / "fit" / "dev.jsonl")[:200]:
            t = job_title(r)
            self.assertTrue(t and "\n" not in t)

    def test_cascade_answers_none_only_for_the_snap(self):
        from m2 import cascade
        items = [{"p": p / 10, "m2_best": "yes", "m3": "no", "truth": "yes" if p > 4 else "no", "t": 0.0}
                 for p in range(11)]
        lo, hi = cascade.tune(items, snap=False)
        self.assertEqual(lo, -1.0)
        self.assertTrue(all(cascade.answer(it, lo, hi)[0] != "none" for it in items))


@unittest.skipUnless(BUILT, "out/stage-b is not built")
class M1Files(unittest.TestCase):
    def test_training_pairs_name_train_concepts_only(self):
        from stageb import common as C
        for q in read(DIR / "m1" / "pairs.train.jsonl"):
            self.assertEqual(C.concept_side(q["kind"], q["concept"]), "train")
            for h in q["hard_negatives"]:
                self.assertEqual(C.concept_side(q["kind"], h["concept"]), "train", q["query_id"])

    def test_halo_rows_carry_the_engine_prompts(self):
        from m1.halo_data import DOCUMENT, QUERY
        path = OUT / "m1" / "halo" / "train.triplets.jsonl"
        if not path.is_file():
            self.skipTest(f"{path} is not built")
        for r in read(path)[:2000]:
            self.assertTrue(r["anchor"].startswith(QUERY))
            self.assertTrue(r["positive"].startswith(DOCUMENT) and r["negative"].startswith(DOCUMENT))
            self.assertNotEqual(r["positive"], r["negative"])
            self.assertNotEqual(r["anchor"][len(QUERY):], r["positive"][len(DOCUMENT):])

    def test_halo_rows_put_their_columns_in_the_trainers_order(self):
        """Halo's trainer reads anchor, positive, negative by position, not by name:
        sorted keys put "negative" second, and the first eg2-m1 run (2026-12-08)
        learned to pull every query towards its hard negative (dev recall@1 0.15)."""
        for name, order in (("train.triplets.jsonl", ["anchor", "positive", "negative"]),
                            ("train.pairs.jsonl", ["anchor", "positive"])):
            path = OUT / "m1" / "halo" / name
            if not path.is_file():
                self.skipTest(f"{path} is not built")
            with open(path, encoding="utf-8") as f:
                for _, line in zip(range(2000), f):
                    self.assertEqual(list(json.loads(line)), order, name)


if __name__ == "__main__":
    unittest.main()
