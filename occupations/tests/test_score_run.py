"""Tests of the harness: score.registry, score.run, score.compare, score.baselines.

Each test of a rule that an audit found missing says which behaviour it
pins (an incomplete prediction file, reports on different eval files,
clustered rows, groups that differ between languages ...).

The first part writes a small made-up eval file into a temporary folder and
needs nothing else on disk, including the purity test: scoring and comparing
in a process where the source-data root is an empty folder and the packages
lib, gold, evalset, mix and profile cannot be imported. The second part
scores the baselines of the built eval files (out/eval) and skips when they
are absent.
"""
import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from score import baselines, compare, registry, run
from score import us_requirements as R
from score import metrics as M
from score import text as T

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT = os.environ.get("HALO_OUT", os.path.join(PROJECT, "out"))
EVAL_FILES = {name: os.path.join(OUT, "eval", name + ".jsonl") for name in ("test", "dev")}
FORBIDDEN = ("lib", "gold", "evalset", "mix", "profile")
FLOOR_LIMIT = 0.5

# A child process in which the source data and the build-time packages do not exist.
SEALED = r"""
import importlib.abc, runpy, sys
class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in %r:
            raise ImportError("sealed: " + name)
sys.meta_path.insert(0, Refuse())
sys.argv = sys.argv[1:]
runpy.run_module(sys.argv[0], run_name="__main__")
"""


def target(pref, others=(), lang="en"):
    forms = T.accept_forms(pref, lang)
    return {"pref": forms, "alt": sorted(set(T.accept_forms(list(others), lang)) - set(forms))}


def made_row(n, task, answer, block, lang="en", split="eval_a", **tags):
    text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    block = dict(block, unit="unit-%d" % (n // 2), cluster="cluster-%d" % (n // 2),
                 tags=dict({"kind": "unseen-family", "hard": "no"}, **tags))
    return {"id": "%016x" % n, "task": task, "lang": lang, "split": split, "concepts": ["c%d" % n],
            "source": "made-up", "answer": answer, "score": block,
            "messages": [{"role": "user", "content": "question number %d" % n},
                         {"role": "assistant", "content": text}]}


def made_rows():
    """Twelve rows over five tasks and three headline groups (two tasks are pooled)."""
    rows = []
    for n, relation in enumerate(("essential", "essential", "optional", "unrelated", "optional", "essential")):
        rows.append(made_row(n, "skill-relevance", {"relation": relation}, {}, lang=("en", "es")[n % 2],
                             split="eval_b", band="1-3", hard="yes", kind="unseen-occupation"))
    options = {"a": T.accept_forms("baker", "en"), "b": T.accept_forms("pastry chef", "en")}
    for n, choice in enumerate(("a", "none"), 10):
        rows.append(made_row(n, "title-siblings", {"choice": choice},
                             {"letters": ["a", "b"], "options": options, "input": "bread baker"}))
    for n in (20, 21):
        rows.append(made_row(n, "us-describe-occupation", "Bake bread and pastries for sale.", {"input": "Bakers"},
                             kind="unseen-esco-family"))
    for n in (30, 31):
        rows.append(made_row(n, "us-esco-crosswalk", {"esco": [{"occupation": "baker", "match": "exactMatch"}]},
                             {"items": [{"o": target("baker"), "match": "exactMatch"}], "input": "Bakers"},
                             kind="unseen-esco-family"))
    return rows


STATEMENTS = ["Bake bread and rolls in deck ovens.", "Weigh flour and salt for each batch.",
              "Check the dough before it is shaped.", "Clean the ovens at the end of a shift."]
OTHER_STATEMENTS = ["Install plumbing lines in new homes.", "Repair leaking valves under pressure.",
                    "Inspect drains with a camera."]


def requirement_rows():
    """Two rows of each us-requirements task, in the three kinds."""
    rows, kinds = [], ("seen-occupation", "unseen-esco-family", "unseen-esco-occupation", "seen-occupation")

    def add(n, task, answer, block, **tags):
        row = made_row(n, task, answer, block, kind=kinds[n % 4], wording=("seen", "unseen")[n % 2], **tags)
        row["score"]["unit"] = "11-00%02d.00" % n
        row["score"]["cluster"] = "onet-req:11-00%02d" % n
        rows.append(row)
    zones = [{"n": z, "text": "Job Zone %d" % z, "forms": [str(z), "zone %d" % z, "job zone %d" % z]}
             for z in (2, 3, 4, 5)]
    levels = [{"n": 2, "text": "High School Diploma (or the same)", "forms": ["High School Diploma (or the same)",
                                                                              "High School Diploma"]},
              {"n": 6, "text": "Bachelor's Degree", "forms": ["Bachelor's Degree"]}]
    for n, zone in ((40, 4), (41, 2)):
        add(n, R.T_PREPARATION, {"job_zone": zone},
            {"input": "Bakers", "field": "job_zone", "scale": None, "gold": zone, "classes": zones, "shares": None,
             "one_level": []}, field="job_zone")
    for n, level in ((42, 6), (43, 2)):
        add(n, R.T_PREPARATION, {"education": levels[0 if level == 2 else 1]["text"]},
            {"input": "Bakers", "field": "education", "scale": "RL", "gold": level, "classes": levels,
             "shares": {"2": 5000, "6": 4000}, "one_level": []}, field="education")
    names = ["OvenMaster", "Dough Planner", "BakeTrack"]
    for n, start in ((44, 0), (45, 1)):
        mine = names[start:] + names[:start]
        add(n, R.T_SOFTWARE, {"software": mine},
            {"input": "Bakers", "n": 3, "listed": [{"name": x, "key": R.product_key(x), "alias": [], "step": 2}
                                                   for x in mine], "expected": [0, 1, 2],
             "over_listed": ["microsoft excel"], "vendors": []})
    options = {"a": "Bake bread in deck ovens.", "b": "Install plumbing lines.", "c": "Teach algebra to children."}
    for task, first in ((R.T_CATEGORY, 46), (R.T_CHOICE, 48)):
        for n, letter in ((first, "a"), (first + 1, "c")):
            add(n, task, {"choice": letter},
                {"input": "Bakers", "letters": list("abc"),
                 "options": {x: T.accept_forms(o, "en") for x, o in options.items()}})
            rows[-1]["messages"][0]["content"] = "question %d\n" % n + "\n".join(
                "%s) %s" % p for p in sorted(options.items()))
    for n, title in ((50, "Bakers"), (51, "Plumbers")):
        add(n, R.T_FROM_TASKS, {"occupation": title, "soc": "51-3011.00"},
            {"text": "- " + STATEMENTS[0], "occupation": dict(target(title), other=[]), "soc": "51-3011.00"})
    for n, mine, other in ((52, STATEMENTS, OTHER_STATEMENTS), (53, OTHER_STATEMENTS, STATEMENTS)):
        add(n, R.T_TASKS, {"tasks": mine[:3]}, {"input": "Bakers", "n": 3, "statements": mine, "expected": [0, 1, 2],
                                                "contrast": [other]})
    return rows


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class Registry(unittest.TestCase):
    def test_twenty_six_tasks_four_families_sixteen_groups(self):
        self.assertEqual(len(registry.TASKS), 26)
        self.assertEqual(len(set(registry.TASKS)), 26)
        self.assertEqual(set(registry.FAMILY.values()), {"occupations", "requirements", "us", "us-requirements"})
        self.assertEqual(len(registry.GROUPS), 16)
        self.assertNotIn(None, registry.GROUPS)
        self.assertEqual(len(registry.ESCO_GROUPS), 13)
        self.assertEqual(registry.US_GROUPS, ("us-title-normalise", registry.US_OTHER, registry.US_REQUIREMENTS))
        # Audit: groups of 57 and 59 rows carried 2/17 of the headline. A task
        # with few rows does not stand alone.
        self.assertEqual(registry.GROUP["title-candidates"], "title-normalise")
        self.assertEqual(sorted(t for t, g in registry.GROUP.items() if g == registry.US_OTHER),
                         sorted(t for t in registry.TASKS if registry.FAMILY[t] == "us" and t != "us-title-normalise"))
        for task in registry.TASKS:
            for table in (registry.PRIMARY, registry.STRICT, registry.LENIENT):
                self.assertIsInstance(table[task], str)

    def test_one_group_for_four_requirement_tasks_and_two_tasks_in_none(self):
        """Decided: four of the six us-requirements tasks are pooled in one
        group; us-role-software and us-role-tasks are scored and reported per
        task and are in no headline group."""
        self.assertEqual(registry.OUTSIDE, ("us-role-software", "us-role-tasks"))
        self.assertEqual([t for t in registry.TASKS if registry.GROUP[t] is None], list(registry.OUTSIDE))
        self.assertEqual(sorted(t for t, g in registry.GROUP.items() if g == registry.US_REQUIREMENTS),
                         ["us-occupation-from-tasks", "us-preparation", "us-software-category", "us-task-choice"])
        self.assertEqual(registry.KINDS_APART, (registry.US_REQUIREMENTS,))
        self.assertIn("us_requirements.py", run.SCORER_FILES)
        self.assertEqual(set(run.SCORER_FILES) | {"__init__.py", "baselines.py", "compare.py"},
                         {n for n in os.listdir(os.path.join(PROJECT, "score")) if n.endswith(".py")})

    def test_every_family_has_the_interface(self):
        for _, module in registry.FAMILIES:
            for name in ("TASKS", "PRIMARY", "STRICT", "LENIENT", "annotate", "score"):
                self.assertTrue(hasattr(module, name), (module.__name__, name))

    def test_one_token_ceiling_per_task_with_room_for_a_sentence(self):
        """Audit: the hint was 32 tokens for skill-relevance, so one sentence
        before the answer cut it off, and it differed between dev and test."""
        self.assertEqual(set(registry.MAX_NEW_TOKENS), set(registry.TASKS))
        for task, limit in registry.MAX_NEW_TOKENS.items():
            self.assertGreaterEqual(limit, registry.MIN_NEW_TOKENS, task)
        self.assertGreaterEqual(registry.MIN_NEW_TOKENS, 256)

    def test_scorer_modules_import_nothing_from_the_build_side_at_load(self):
        """Module-level imports of score/*.py: the standard library and score itself."""
        folder = os.path.join(PROJECT, "score")
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in tree.body:
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    roots = [] if node.level else [(node.module or "").split(".")[0]]
                else:
                    continue
                self.assertFalse(set(roots) & set(FORBIDDEN), (name, roots))

    def test_nothing_public_is_left_unused(self):
        """Audit: four definitions were referenced by tests only."""
        self.assertFalse(hasattr(registry, "module"))
        self.assertFalse(hasattr(T, "label_match"))
        self.assertFalse(hasattr(T, "STATUSES"))
        from score import metrics
        self.assertFalse(hasattr(metrics, "macro_f1"))


class WithFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.rows = made_rows()
        self.eval = os.path.join(self.folder.name, "eval.jsonl")
        write_jsonl(self.eval, self.rows)
        # The made-up rows sit in six clusters; the real sets have hundreds.
        self.min_clusters, M.MIN_CLUSTERS = M.MIN_CLUSTERS, 2

    def tearDown(self):
        M.MIN_CLUSTERS = self.min_clusters
        self.folder.cleanup()

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def preds(self, name, records):
        path = self.path(name)
        write_jsonl(path, records)
        return path

    def baseline(self, name):
        return self.preds(name + ".jsonl", baselines.predictions(self.rows, name))


class Run(WithFiles):
    def test_oracle_and_empty(self):
        report, _ = run.run(self.eval, self.baseline("oracle"), resamples=50)
        head = report["headline"]
        self.assertEqual(head["score"], 1.0)
        self.assertEqual((head["lo"], head["hi"]), (1.0, 1.0))
        self.assertEqual((head["strict"]["score"], head["lenient"]["score"]), (1.0, 1.0))
        self.assertEqual((head["parsed"], head["coverage"]), (1.0, 1.0))
        self.assertEqual(report["predictions"]["missing"], 0)
        self.assertEqual(report["scorer_errors"], [])
        report, _ = run.run(self.eval, self.baseline("empty"), resamples=50)
        self.assertEqual(report["headline"]["score"], 0.0)
        self.assertEqual(report["predictions"]["empty"], len(self.rows))

    def test_headline_is_the_mean_of_group_means_with_small_tasks_pooled(self):
        records = baselines.predictions(self.rows, "oracle")
        wrong = {"%016x" % n for n in (0, 1, 2, 30)}        # 3 of 6 relevance rows, 1 of 4 pooled US rows
        for record in records:
            if record["id"] in wrong:
                record["output"] = "{}"
        report, _ = run.run(self.eval, self.preds("p.jsonl", records), resamples=50)
        head = report["headline"]
        self.assertEqual(head["n_groups"], 3)
        self.assertEqual(head["groups"], {"title-siblings": 1.0, "skill-relevance": 0.5, "us-other": 0.75})
        self.assertAlmostEqual(head["score"], (1.0 + 0.5 + 0.75) / 3, places=5)
        self.assertLessEqual(head["lo"], head["score"])
        self.assertGreaterEqual(head["hi"], head["score"])
        self.assertEqual(report["tasks"]["us-esco-crosswalk"]["score"], 0.5)
        self.assertEqual(report["tasks"]["us-describe-occupation"]["score"], 1.0)
        self.assertEqual(head["by_family"]["requirements"]["score"], 0.5)
        self.assertEqual(set(head["by_hard"]), {"yes", "no"})

    def test_languages_are_compared_over_the_same_groups(self):
        """Audit: by_lang averaged 17 groups for English and 14 for Spanish
        and Portuguese, so the US tasks made English look worse. by_lang now
        covers the groups all three languages have; the US groups are apart;
        every break-down says how many groups it is a mean of."""
        records = baselines.predictions(self.rows, "oracle")
        for record in records:
            if record["id"] in {"%016x" % n for n in (20, 21, 30, 31)}:      # every US row wrong
                record["output"] = ""
        report, _ = run.run(self.eval, self.preds("p.jsonl", records), resamples=20)
        head = report["headline"]
        self.assertEqual(head["by_lang"]["en"], {"score": 1.0, "groups": 2, "rows": 5})
        self.assertEqual(head["by_lang"]["es"], {"score": 1.0, "groups": 1, "rows": 3})
        self.assertEqual(head["us"], {"score": 0.0, "groups": 1, "rows": 4})
        self.assertEqual(head["by_kind"]["unseen-esco-family"]["groups"], 1)
        # The two kinds that are compared exist together in no group here.
        self.assertEqual(head["by_kind_same_groups"], {})
        text = run.summary(report)
        self.assertIn("groups)", text)
        self.assertIn("English only", text)

    def test_task_report(self):
        records = baselines.predictions(self.rows, "majority")
        report, scored = run.run(self.eval, self.preds("m.jsonl", records), resamples=50)
        task = report["tasks"]["skill-relevance"]
        self.assertEqual((task["rows"], task["primary"], task["score"]), (6, "accuracy", 0.5))
        self.assertEqual((task["units"], task["clusters"]), (3, 3))
        self.assertEqual(task["strict"], {"metric": "accuracy", "score": 0.5})
        self.assertEqual(task["metrics"]["parsed"], {"mean": 1.0, "n": 6})
        self.assertEqual(task["metrics"]["linked"]["mean"], round(5 / 6.0, 6))
        self.assertEqual(set(task["by"]), {"lang", "split", "kind", "hard", "band"})
        classes = task["classes"]["relation"]
        self.assertEqual(classes["accuracy"], 0.5)
        self.assertAlmostEqual(classes["macro_f1"], (2 / 3.0) / 3, places=5)
        self.assertEqual(classes["confusion"]["optional"], {"essential": 2})
        self.assertEqual(len(report["rows"]["skill-relevance"]), 6)
        self.assertEqual(report["clusters"]["skill-relevance"]["%016x" % 0], "cluster-0")
        self.assertEqual(len(scored), len(self.rows))

    def test_the_interval_resamples_clusters_not_rows(self):
        """Audit: rows about one family are right or wrong together, and an
        interval that resamples rows is too narrow. Here the two rows of each
        cluster agree, so the cluster interval is the wider one."""
        records = baselines.predictions(self.rows, "oracle")
        for record in records:
            if record["id"] in {"%016x" % n for n in (0, 1)}:                # one whole cluster wrong
                record["output"] = "{}"
        report, _ = run.run(self.eval, self.preds("p.jsonl", records), resamples=400)
        task = report["tasks"]["skill-relevance"]
        self.assertEqual(task["clusters"], 3)
        self.assertLess(task["lo"], task["rows_lo"])
        self.assertIn("clusters", run.summary(report))
        self.assertIn("clusters", report["about"]["interval"])

    def test_an_incomplete_prediction_file_is_an_error(self):
        """Audit: an empty or half-written prediction file was scored with
        exit 0 and then lost the comparison. Missing ids, lines without an id
        or an 'output', and an id given twice now stop with status 1."""
        records = baselines.predictions(self.rows, "oracle")
        first = records[0]
        records = records[1:] + [{"id": "f" * 16, "output": "x"}, {"output": "no id"},
                                 dict(records[1], output="{}"), dict(records[1])]
        path = self.preds("p.jsonl", records)
        report, _ = run.run(self.eval, path, resamples=50)
        pred = report["predictions"]
        self.assertEqual((pred["missing"], pred["missing_ids"]), (1, [first["id"]]))
        self.assertEqual((pred["unknown_ids"], pred["ids_given_twice"], pred["lines_without_id"]), (1, 2, 1))
        self.assertEqual(report["rows"]["skill-relevance"][first["id"]], [0.0, 0.0, 0.0])
        self.assertEqual(report["rows"]["skill-relevance"][records[0]["id"]], [1.0, 1.0, 1.0])  # the last line won
        self.assertLess(report["headline"]["coverage"], 1.0)
        self.assertIn("INCOMPLETE", run.summary(report))
        self.assertEqual(run.main(["--eval", self.eval, "--pred", path, "--quiet", "--resamples", "100"]), 1)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", path, "--quiet", "--resamples", "100",
                                   "--allow-missing"]), 0)
        for name, records in (("empty.jsonl", []), ("three.jsonl", baselines.predictions(self.rows, "oracle")[:3])):
            self.assertEqual(run.main(["--eval", self.eval, "--pred", self.preds(name, records), "--quiet",
                                       "--resamples", "100"]), 1, name)

    def test_only_the_key_output_is_read(self):
        """Audit: the keys 'prediction', 'response', 'completion' and 'text'
        were read without being documented, and a file with another key
        scored 0 with no warning. A line without 'output' is now counted."""
        records = [{"id": r["id"], "generated_text": r["messages"][1]["content"]} for r in self.rows]
        path = self.preds("p.jsonl", records)
        report, _ = run.run(self.eval, path, resamples=20)
        self.assertEqual(report["headline"]["score"], 0.0)
        self.assertEqual(report["predictions"]["lines_without_output"], len(self.rows))
        self.assertEqual(run.main(["--eval", self.eval, "--pred", path, "--quiet", "--resamples", "100"]), 1)
        records = [{"id": r["id"], "output": r["answer"]} for r in self.rows]          # a parsed JSON value
        report, _ = run.run(self.eval, self.preds("q.jsonl", records), resamples=20)
        self.assertEqual(report["headline"]["score"], 1.0)

    def test_a_byte_order_mark_is_accepted(self):
        path = self.baseline("oracle")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write("﻿" + text)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", path, "--quiet", "--resamples", "100"]), 0)

    def test_copies_of_the_prompt_and_cut_off_answers_are_counted(self):
        records = baselines.predictions(self.rows, "prompt-then-oracle")
        records[0]["finish_reason"] = "length"
        records[1]["truncated"] = True
        report, _ = run.run(self.eval, self.preds("p.jsonl", records), resamples=20)
        self.assertEqual(report["headline"]["score"], 1.0)
        self.assertEqual(report["predictions"]["with_a_copy_of_the_prompt"], len(self.rows))
        self.assertEqual(report["predictions"]["cut_off_as_the_file_says"], 2)
        self.assertEqual(report["tasks"]["skill-relevance"]["outputs"]["cut_off_as_the_file_says"], 2)
        self.assertIn("copy of the prompt", run.summary(report))

    def test_numbers_are_rounded_so_python_versions_write_one_file(self):
        records = baselines.predictions(self.rows, "oracle")
        place = next(i for i, r in enumerate(self.rows) if r["task"] == "us-describe-occupation")
        records[place]["output"] = "Bake bread."
        report, _ = run.run(self.eval, self.preds("p.jsonl", records), resamples=20)
        value = report["tasks"]["us-describe-occupation"]["metrics"]["chrf"]["mean"]
        self.assertTrue(0.5 < value < 1.0)
        self.assertEqual(value, round(value, 6))

    def test_same_inputs_same_report(self):
        pred = self.baseline("echo")
        first, _ = run.run(self.eval, pred, resamples=200)
        second, _ = run.run(self.eval, pred, resamples=200)
        self.assertEqual(json.dumps(first), json.dumps(second))

    def test_command_line_and_a_report_that_describes_itself(self):
        out, rows = self.path("report.json"), self.path("rows.jsonl")
        code = run.main(["--eval", self.eval, "--pred", self.baseline("oracle"), "--out", out, "--rows", rows,
                         "--resamples", "100", "--quiet"])
        self.assertEqual(code, 0)
        with open(out, encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(list(report), ["about", "eval", "predictions", "scorer_errors", "headline", "tasks",
                                        "rows", "clusters"])
        # Audit: a report said neither what its number is nor how its intervals were made.
        about = report["about"]
        self.assertEqual((about["scorer_version"], about["resamples"], about["alpha"]),
                         (registry.VERSION, 100, 0.05))
        self.assertRegex(about["scorer_sha256"], r"\A[0-9a-f]{64}\Z")
        self.assertEqual(about["scorer_sha256"], run.scorer_hash())
        self.assertIn("higher is better", about["unit"])
        self.assertEqual(about["groups"]["us-other"][0], "us-title-candidates")
        self.assertEqual(report["eval"]["rows"], len(self.rows))
        self.assertNotIn(self.folder.name, json.dumps(report))            # file names only, never a path
        with open(rows, encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), len(self.rows))
        self.assertIn("headline", run.summary(report))

    def test_an_output_that_is_not_text_makes_the_file_incomplete(self):
        """Audit: "output": null on every tenth line (what a generation step
        writes when it fails) was scored as a weaker model, exit 0."""
        records = baselines.predictions(self.rows, "oracle")
        for record, value in zip(records, (None, 0, True, 3.5)):
            record["output"] = value
        path = self.preds("p.jsonl", records)
        report, _ = run.run(self.eval, path, resamples=20)
        self.assertEqual(report["predictions"]["lines_with_non_text_output"], 4)
        self.assertEqual(report["predictions"]["empty"], 4)
        self.assertIn("not text", "; ".join(run.problems(report)))
        self.assertEqual(run.main(["--eval", self.eval, "--pred", path, "--quiet"]), 1)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", path, "--quiet", "--allow-missing"]), 0)
        out = self.path("r.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f)
        self.assertEqual(compare.main([out, out, "--quiet"]), 2)                # refused as incomplete
        self.assertEqual(compare.load_report(out)["incomplete"], {"lines_with_non_text_output": 4})

    def test_a_scorer_error_makes_the_run_incomplete(self):
        """Audit: a scorer that raised was scored 0.0 and the run exited 0;
        score.compare took the report."""
        real = registry.score

        def broken(row, output):
            if row["task"] == "title-siblings":
                raise KeyError("made up")
            return real(row, output)
        registry.score = broken
        try:
            path = self.baseline("oracle")
            report, _ = run.run(self.eval, path, resamples=20)
            code = run.main(["--eval", self.eval, "--pred", path, "--quiet"])
            allowed = run.main(["--eval", self.eval, "--pred", path, "--quiet", "--allow-missing"])
        finally:
            registry.score = real
        self.assertEqual((len(report["scorer_errors"]), code, allowed), (2, 1, 0))
        self.assertIn("raised an error in the scorer", "; ".join(run.problems(report)))
        system = compare.system_of(report, "x")
        self.assertEqual(system["incomplete"], {"scorer_errors": 2})
        with self.assertRaises(compare.CompareError):
            compare.build([system], [dict(system, name="y")], resamples=20)

    def test_operator_mistakes_stop_with_a_message(self):
        """Audit: a UTF-16 file ended in a traceback, --out over the
        prediction file replaced it with the report, --out into a folder that
        does not exist lost the run after scoring, --resamples 1 printed an
        interval that did not hold its own mean."""
        pred = self.baseline("oracle")
        with open(pred, encoding="utf-8") as f:
            text = f.read()
        for name, data in (("utf16.jsonl", text.encode("utf-16")), ("latin1.jsonl", text.encode("utf-8")[:-40] + b"\xe9\n"),
                           ("cut.jsonl", "é".encode("utf-8")[:1] + b"\n")):
            with open(self.path(name), "wb") as f:
                f.write(data)
            with self.assertRaises(run.RunError) as caught:
                run.read_jsonl(self.path(name))
            self.assertIn("not UTF-8", str(caught.exception))
            self.assertEqual(run.main(["--eval", self.eval, "--pred", self.path(name), "--quiet"]), 2)
        before = os.path.getsize(pred)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", pred, "--out", pred, "--quiet"]), 2)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", pred, "--rows", self.eval, "--quiet"]), 2)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", pred, "--out", self.path("o.json"),
                                   "--rows", self.path("o.json"), "--quiet"]), 2)
        self.assertEqual(os.path.getsize(pred), before)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", pred, "--quiet",
                                   "--out", os.path.join(self.folder.name, "no", "such", "folder", "r.json")]), 2)
        for value in ("0", "-5", "1", "99", "many"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.main(["--eval", self.eval, "--pred", pred, "--quiet", "--resamples", value])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                compare.main([pred, pred, "--resamples", value])
        report = self.path("report.json")
        self.assertEqual(run.main(["--eval", self.eval, "--pred", pred, "--out", report, "--quiet"]), 0)
        self.assertEqual(compare.main([report, report, "--out", report, "--quiet"]), 2)
        self.assertEqual(compare.main([report, report, "--quiet",
                                       "--out", os.path.join(self.folder.name, "no", "folder", "c.json")]), 2)
        records = baselines.predictions(self.rows, "oracle")
        records[0]["id"] = 12
        found, _ = run.run(self.eval, self.preds("n.jsonl", records), resamples=20)
        self.assertIn("an id that is not a string", "; ".join(run.problems(found)))

    def test_few_clusters_give_no_interval_and_are_named(self):
        """Audit: a task in one cluster got the interval [x, x]; the two US
        groups rest on one family and nothing said so."""
        M.MIN_CLUSTERS = 10
        report, _ = run.run(self.eval, self.baseline("oracle"), resamples=20)
        task = report["tasks"]["title-siblings"]
        self.assertEqual((task["score"], task["lo"], task["hi"], task["se"], task["clusters"]), (1.0, None, None, None, 1))
        self.assertIsNotNone(task["rows_lo"])
        self.assertIsNone(report["headline"]["lo"])
        shape = report["headline"]["group_clusters"]["us-other"]
        self.assertEqual((shape["rows"], shape["clusters"], shape["largest_cluster_share"], shape["effective_clusters"]),
                         (4, 2, 0.5, 2.0))
        self.assertEqual(run.cluster_shape([("a", 1)] * 3 + [("b", 1)])["effective_clusters"], 16 / 10.0)
        self.assertEqual(run.cluster_shape([])["clusters"], 0)
        text = run.summary(report)
        self.assertIn("groups that rest on few clusters", text)
        self.assertIn("us-other 4 rows in 2 clusters, 50% in one", text)

    def test_wording_is_reported_for_esco_and_us_apart_with_rows(self):
        """Audit: the unseen-wording headline gave 2/15 of its weight to 57
        US rows and did not print the rows per group."""
        rows = [dict(r, score=dict(r["score"], tags=dict(r["score"]["tags"], wording=("seen", "unseen")[n % 2])))
                for n, r in enumerate(self.rows)]
        report, _ = run.evaluate(rows, {r["id"]: r["messages"][1]["content"] for r in rows}, resamples=20)
        head = report["headline"]
        self.assertEqual(set(head["by_wording"]), {"seen", "unseen"})
        self.assertEqual(head["by_wording"]["unseen"]["rows_by_group"], {"title-siblings": 1, "skill-relevance": 3})
        self.assertEqual(head["by_wording_us"]["seen"]["rows_by_group"], {"us-other": 2})
        self.assertEqual((head["by_wording"]["seen"]["groups"], head["by_wording_us"]["seen"]["groups"]), (2, 1))
        self.assertIn("the smallest group has 1 rows of one wording", run.summary(report))

    def test_bad_files_stop_with_a_message(self):
        gold = self.preds("gold.jsonl", [{k: v for k, v in r.items() if k != "score"} for r in self.rows])
        self.assertEqual(run.main(["--eval", gold, "--pred", self.baseline("oracle"), "--quiet"]), 2)
        broken = self.path("broken.jsonl")
        with open(broken, "w", encoding="utf-8") as f:
            f.write("{not json\n")
        self.assertEqual(run.main(["--eval", self.eval, "--pred", broken, "--quiet"]), 2)
        self.assertEqual(run.main(["--eval", self.eval, "--pred", self.path("absent.jsonl"), "--quiet"]), 2)


class OutsideTheHeadline(unittest.TestCase):
    """The six us-requirements tasks beside the made-up rows of the others."""

    def setUp(self):
        self.rows = made_rows() + requirement_rows()
        self.min_clusters, M.MIN_CLUSTERS = M.MIN_CLUSTERS, 2

    def tearDown(self):
        M.MIN_CLUSTERS = self.min_clusters

    def report(self, name="oracle", wrong=()):
        outputs = {r["id"]: r["output"] for r in baselines.predictions(self.rows, name)}
        outputs.update({r["id"]: "" for r in self.rows if r["task"] in wrong})
        return run.evaluate(self.rows, outputs, resamples=50)[0]

    def system(self, report, name):
        found = compare.system_of(dict(report, eval={"sha256": "e" * 64}), name)
        return found

    def test_a_task_outside_is_reported_and_moves_no_headline_number(self):
        report, broken = self.report(), self.report(wrong=registry.OUTSIDE)
        head, other = report["headline"], broken["headline"]
        self.assertEqual((head["score"], other["score"]), (1.0, 1.0))
        self.assertEqual((other["strict"]["score"], other["lenient"]["score"], other["us"]["score"]), (1.0, 1.0, 1.0))
        self.assertEqual(head["n_groups"], 4)
        self.assertEqual(set(head["groups"]), {"title-siblings", "skill-relevance", "us-other", "us-requirements"})
        self.assertEqual(head["rows"] + head["rows_outside"], len(self.rows))
        self.assertEqual(head["rows_outside"], 4)
        self.assertEqual(set(head["outside"]), set(registry.OUTSIDE))
        self.assertEqual(other["outside"]["us-role-software"],
                         {"primary": "f1_blend", "score": 0.0, "strict": 0.0, "lenient": 0.0, "rows": 2})
        self.assertEqual(broken["tasks"]["us-role-tasks"]["score"], 0.0)
        self.assertEqual(len(broken["rows"]["us-role-tasks"]), 2)
        for key in ("by_family", "by_kind", "by_hard"):
            self.assertTrue(all(v["score"] == 1.0 for v in other[key].values() if v["groups"]), key)
        self.assertEqual(report["about"]["tasks_outside_the_headline"], list(registry.OUTSIDE))
        self.assertNotIn(None, report["about"]["groups"])
        self.assertLess(other["parsed"], 1.0)                       # over all rows
        text = run.summary(broken)
        self.assertIn("outside the headline (us-role-software, us-role-tasks)", text)
        self.assertIn("us-role-tasks *", text)

    def test_the_group_is_all_its_rows_and_its_kinds_are_apart(self):
        report = self.report(wrong=("us-task-choice",))
        head = report["headline"]
        mine = [r for r in self.rows if registry.GROUP[r["task"]] == "us-requirements"]
        self.assertAlmostEqual(head["groups"]["us-requirements"], 1 - 2 / float(len(mine)), places=5)
        kinds = head["kinds_of_group"]["us-requirements"]
        self.assertEqual(set(kinds), {"seen-occupation", "unseen-esco-family", "unseen-esco-occupation"})
        self.assertEqual(sum(v["rows"] for v in kinds.values()), len(mine))
        self.assertAlmostEqual(sum(v["rows"] * v["score"] for v in kinds.values()) / len(mine),
                               head["groups"]["us-requirements"], places=5)
        self.assertIn("seen-occupation", head["by_kind"])
        self.assertEqual(head["by_lang"]["en"]["groups"], 2)        # over ESCO groups only
        self.assertEqual(head["us"]["groups"], 2)
        self.assertIn("us-requirements: seen-occupation", run.summary(report))

    def test_wording_of_the_group_is_with_the_us_groups(self):
        head = self.report()["headline"]
        self.assertEqual(set(head["by_wording_us"]["unseen"]["rows_by_group"]), {"us-requirements"})
        self.assertEqual(head["by_wording"], {})

    def test_missing_rows_are_counted_over_all_rows(self):
        report, _ = run.evaluate(self.rows, {}, resamples=20)
        self.assertIn("%d of %d rows have no prediction" % (len(self.rows), len(self.rows)), run.problems(report)[0])

    def test_compare_leaves_them_out_of_the_headline_and_keeps_the_tasks(self):
        base = self.system(self.report(wrong=registry.OUTSIDE), "base")
        tuned = self.system(self.report(), "tuned")
        result = compare.build([base], [tuned, dict(tuned, name="again")], resamples=50)
        found = result["systems"]["tuned"]
        self.assertEqual(result["tasks_outside_the_headline"], list(registry.OUTSIDE))
        self.assertEqual((found["headline"]["diff"], found["headline"]["verdict"]), (0.0, "equal"))
        self.assertEqual(found["tasks"]["us-role-tasks"]["diff"], 1.0)
        self.assertNotIn(None, found["groups"])
        self.assertEqual(len(found["groups"]), 4)
        self.assertEqual(result["runs"]["system"]["mean"], 1.0)
        self.assertIn("* outside the headline", compare.summary(result))

    def test_a_file_of_outside_tasks_only_has_no_headline(self):
        self.rows = [r for r in self.rows if r["task"] in registry.OUTSIDE]
        report = self.report()
        self.assertEqual((report["headline"]["score"], report["headline"]["rows"]), (None, 0))
        self.assertEqual(report["tasks"]["us-role-software"]["score"], 1.0)
        run.summary(report)
        result = compare.build([self.system(report, "a")], [self.system(report, "b")], resamples=20)
        self.assertEqual(result["systems"]["b"]["headline"]["verdict"], "no rows")
        compare.summary(result)

    def test_ceilings_and_floors_of_the_six_tasks(self):
        for name in baselines.CEILINGS:
            report = self.report(name)
            low = [(t, i, v) for t, rows in report["rows"].items() for i, v in rows.items() if v != [1.0, 1.0, 1.0]]
            self.assertEqual(low, [], name)
            self.assertEqual(report["headline"]["parsed"], 1.0, name)
        for name in ("empty", "single-quotes"):
            for task in R.TASKS:
                self.assertEqual(self.report(name)["tasks"][task]["score"], 0.0, (name, task))

    def test_the_constant_answer_of_each_requirement_task(self):
        """One constant per task (and field), the best of its kind on the file."""
        rows = [r for r in self.rows if r["task"] in R.TASKS]
        constants = baselines.requirement_constants(rows)
        self.assertEqual(constants[(R.T_CATEGORY, None)], {"choice": "a"})
        self.assertEqual(set(constants), {(t, None) for t in R.TASKS if t != R.T_PREPARATION}
                         | {(R.T_PREPARATION, "job_zone"), (R.T_PREPARATION, "education")})
        # 'High School Diploma' is right once and has more than the gold's share on the other row.
        self.assertEqual(constants[(R.T_PREPARATION, "education")], {"education": 2})
        software = next(r for r in rows if r["task"] == R.T_SOFTWARE)
        short = dict(software, score=dict(software["score"], n=2))
        self.assertEqual(len(json.loads(baselines.majority(short, None, constants))["software"]), 2)
        self.assertEqual(json.loads(baselines.majority(software)), {"software": []})
        self.assertEqual(json.loads(baselines.majority(rows[0])), {"job_zone": 2})

    def test_the_echo_of_a_choice_row_is_an_option_text_and_shuffled_keeps_the_field(self):
        row = next(r for r in self.rows if r["task"] == R.T_CHOICE)
        self.assertIn(json.loads(baselines.echo(row))["choice"], R.option_texts(row).values())
        self.assertEqual(baselines.echo(row), baselines.echo_variant(row))
        self.assertGreaterEqual(R.score(row, baselines.echo(row))["parsed"], 1.0)
        mine = [r for r in self.rows if r["task"] == R.T_PREPARATION]
        other = baselines.shuffled(mine)
        for r in mine:
            self.assertEqual(list(json.loads(other[r["id"]])), list(r["answer"]))
            self.assertNotEqual(other[r["id"]], r["messages"][1]["content"])


class Baselines(WithFiles):
    def test_every_baseline_gives_one_line_per_row(self):
        for name in baselines.NAMES:
            records = baselines.predictions(self.rows, name)
            self.assertEqual([r["id"] for r in records], [r["id"] for r in self.rows], name)
            self.assertTrue(all(isinstance(r["output"], str) for r in records), name)
        self.assertEqual(set(baselines.CEILINGS) | set(baselines.FLOORS) | {"single-quotes", "empty"},
                         set(baselines.NAMES))

    def test_noisy_oracle_is_forgiven_and_single_quotes_are_not(self):
        noisy, _ = run.run(self.eval, self.baseline("noisy-oracle"), resamples=20)
        self.assertEqual(noisy["headline"]["score"], 1.0)
        self.assertEqual(noisy["headline"]["format_clean"], 0.0)
        quoted, _ = run.run(self.eval, self.baseline("single-quotes"), resamples=20)
        for task, found in quoted["tasks"].items():
            self.assertEqual(found["score"], 1.0 if task in baselines.PROSE_TASKS else 0.0, task)

    def test_an_answer_after_talk_or_after_the_question_is_read(self):
        """Audit: the first JSON value in an output was the answer, so a
        restated format, a '[1]' or the quoted question zeroed a right answer."""
        for name in ("restated-oracle", "prompt-then-oracle"):
            report, _ = run.run(self.eval, self.baseline(name), resamples=20)
            self.assertEqual((report["headline"]["score"], report["headline"]["parsed"]), (1.0, 1.0), name)
        report, _ = run.run(self.eval, self.baseline("prompt-echo"), resamples=20)
        self.assertEqual(report["headline"]["score"], 0.0)

    def test_the_constant_answer_carries_the_best_constant_code(self):
        """Audit: 'majority' left codes empty and understated what a constant answer scores."""
        rows = [made_row(n, "title-from-description", {"occupation": "x", "isco": code},
                         {"occupation": target("x"), "isco": code})
                for n, code in enumerate(("2141", "2142", "2149", "7111"))]
        self.assertEqual(baselines.constant_codes(rows), {"title-from-description": "2141"})
        records = baselines.predictions(rows, "majority")
        self.assertEqual(json.loads(records[0]["output"]), {"occupation": "", "isco": "2141"})

    def test_echo_variant(self):
        self.assertEqual(baselines.variant("mediador de seguros", "es"), "mediador de seguros/mediadora de seguros")
        self.assertEqual(baselines.variant("data analysts", "en"), "data analyst")
        self.assertEqual(baselines.variant("data analyst", "en"), "data analysts")

    def test_writes_files_named_after_the_eval_file(self):
        written = baselines.write(self.eval, self.path("b"), ("oracle", "empty"))
        self.assertEqual([p.name for p in written], ["eval.oracle.jsonl", "eval.empty.jsonl"])
        with contextlib.redirect_stdout(io.StringIO()):
            code = baselines.main(["--eval", self.eval, "--out-dir", self.path("c"), "--only", "oracle"])
        self.assertEqual(code, 0)
        self.assertEqual(os.listdir(self.path("c")), ["eval.oracle.jsonl"])

    def test_the_echo_of_title_siblings_is_the_option_spelled_most_alike(self):
        """Audit: the shared-long-words rule understated the floor of
        title-siblings (34% right) against character 3-grams (46%)."""
        row = self.rows[6]
        self.assertEqual(json.loads(baselines.echo(row)), {"choice": "a"})
        row = dict(row, score=dict(row["score"], input="pastry cook"))
        self.assertEqual(json.loads(baselines.echo(row)), {"choice": "b"})

    def test_the_echo_of_a_description_is_its_first_words(self):
        """Audit: copying the first words of the description earned 0.17 on
        skill-from-description and no floor showed it."""
        text = "Position ____ in the machines of a tobacco plant, with the conveyor leading to them."
        self.assertEqual(baselines.first_words(text, "en"), "Position machines tobacco plant conveyor leading")
        self.assertEqual(baselines.first_words("[occupation] draw blood for tests.", "en", 3), "draw blood tests")
        self.assertEqual(baselines.first_words(None, "en"), "")
        row = made_row(40, "skill-from-description", {"skill": "position tobacco products in machines", "type": "skill"},
                       {"skill": target("position tobacco products in machines"), "text": text})
        self.assertEqual(json.loads(baselines.echo(row)),
                         {"skill": "Position machines tobacco plant conveyor leading", "type": "skill"})
        self.assertEqual(baselines.echo(row), baselines.echo_variant(row))
        scores = registry.score(row, baselines.echo(row))
        self.assertEqual(scores["concept"], 0.0)
        self.assertGreater(scores["concept_soft"], 0.5)                      # the floor is real: it is reported

    def test_shuffled_is_the_answer_of_another_concept(self):
        """Audit round two: in a cell of five rows of which four are about one
        occupation, 'the next row' handed three rows their own gold answer
        (0.6 on us-title-to-esco in dev)."""
        rows = [made_row(n, "us-title-to-esco", {"occupation": name, "isco": "5329"}, {"occupation": target(name)})
                for n, name in enumerate(("phlebotomist", "phlebotomist", "phlebotomist", "transport engineer"))]
        for n, unit in enumerate(("u1", "u1", "u1", "u2")):
            rows[n]["score"]["unit"] = unit
        other = baselines.shuffled(rows)
        self.assertEqual([json.loads(other[r["id"]])["occupation"] for r in rows],
                         ["transport engineer"] * 3 + ["phlebotomist"])
        alone = baselines.shuffled(rows[:3])
        self.assertEqual(set(alone.values()), {""})                          # no other concept in the cell

    def test_a_draft_then_the_answer(self):
        """Audit: a draft or a rejected alternative before the answer did
        harm in skill-relevance, and no ceiling had one."""
        records = baselines.predictions(self.rows, "draft-then-oracle")
        self.assertIn("Draft: ", records[0]["output"])
        self.assertIn("Final answer: ", records[0]["output"])
        self.assertEqual(records[8]["output"], self.rows[8]["messages"][1]["content"])     # prose: the text alone
        report, _ = run.run(self.eval, self.preds("d.jsonl", records), resamples=20)
        self.assertEqual((report["headline"]["score"], report["headline"]["parsed"]), (1.0, 1.0))

    def test_score_writes_reports_and_comparisons(self):
        """Audit: the comparisons on disk were of an older eval file; no command wrote them."""
        test = self.path("test.jsonl")
        write_jsonl(test, self.rows)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = baselines.main(["--eval", test, "--out-dir", self.path("b"), "--score"])
        self.assertEqual(code, 0)
        folder = self.path("reports")
        names = sorted(os.listdir(folder))
        self.assertEqual(len(names), len(baselines.NAMES) + len(baselines.COMPARISONS))
        self.assertIn("compare.empty-echo.json", names)
        with open(os.path.join(folder, "compare.oracle-noisy.json"), encoding="utf-8") as f:
            found = json.load(f)
        with open(os.path.join(folder, "test.oracle.json"), encoding="utf-8") as f:
            oracle = json.load(f)
        self.assertEqual(found["eval_sha256"], oracle["eval"]["sha256"])
        self.assertEqual(found["systems"]["test.noisy-oracle"]["headline"]["diff"], 0.0)
        self.assertIn("title-siblings", printed.getvalue())
        self.assertIn("headline", printed.getvalue())


class Compare(WithFiles):
    def report(self, name, wrong=(), drop=()):
        records = baselines.predictions(self.rows, "oracle")
        for record in records:
            if record["id"] in {"%016x" % n for n in wrong}:
                record["output"] = "{}"
        records = [r for r in records if r["id"] not in {"%016x" % n for n in drop}]
        found, _ = run.run(self.eval, self.preds(name + ".jsonl", records), resamples=20)
        path = self.path(name + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(found, f)
        return path

    def load(self, *paths):
        return compare.unique_names([compare.load_report(p) for p in paths])

    def test_better_worse_equal(self):
        base = self.report("base", wrong=(0, 1, 2, 3, 4, 5, 10))
        tuned = self.report("tuned", wrong=(10,))
        a, b = self.load(base, tuned)
        result = compare.build([a], [b], resamples=300)
        found = result["systems"]["tuned"]
        self.assertEqual(result["rows"], len(self.rows))
        self.assertEqual(found["tasks"]["skill-relevance"]["diff"], 1.0)
        self.assertEqual(found["tasks"]["skill-relevance"]["verdict"], "better")
        self.assertEqual(found["tasks"]["title-siblings"]["verdict"], "equal")
        self.assertAlmostEqual(found["headline"]["diff"], 1 / 3.0, places=5)
        self.assertEqual(found["headline"]["verdict"], "better")
        self.assertGreater(found["headline"]["lo"], 0)
        self.assertEqual(found["headline"]["strict"]["verdict"], "better")
        self.assertIn("lenient", compare.summary(result))
        back = compare.build([b], [a], resamples=300)
        self.assertEqual(back["systems"]["base"]["headline"]["verdict"], "worse")
        self.assertAlmostEqual(back["systems"]["base"]["headline"]["diff"], -1 / 3.0, places=5)

    def test_a_small_difference_is_unclear(self):
        a, b = self.load(self.report("base", wrong=(0, 20)), self.report("tuned", wrong=(2, 30)))
        result = compare.build([a], [b], resamples=300)
        head = result["systems"]["tuned"]["headline"]
        self.assertEqual(head["diff"], 0.0)
        self.assertEqual(head["verdict"], "unclear")
        self.assertLess(head["lo"], 0)
        self.assertGreater(head["hi"], 0)
        self.assertGreater(head["detectable"], 0)

    def test_clusters_are_resampled_together(self):
        """Audit: with rows resampled one by one a difference carried by one
        family looked sure. The two rows of cluster-0 are wrong for the base
        and right for the system; that is one cluster of three, not two rows
        of six."""
        a, b = self.load(self.report("base", wrong=(0, 1)), self.report("tuned"))
        found = compare.build([a], [b], resamples=400)["systems"]["tuned"]["tasks"]["skill-relevance"]
        self.assertEqual(found["clusters"], 3)
        self.assertEqual(found["lo"], 0.0)                   # a resample without that cluster shows no difference
        self.assertGreater(found["rows_lo"], found["lo"] - 1e-9)
        self.assertEqual(found["verdict"], "unclear")

    def test_runs_of_one_system(self):
        files = [self.report("base", wrong=(0, 1, 2)), self.report("s1", wrong=(0,)), self.report("s2", wrong=(1,)),
                 self.report("s3", wrong=())]
        loaded = self.load(*files)
        result = compare.build(loaded[:1], loaded[1:], resamples=100)
        self.assertEqual(result["runs"]["system"]["n"], 3)
        self.assertEqual(result["runs"]["system"]["max"], 1.0)
        self.assertGreater(result["mean_of_runs"]["headline"]["diff"], 0)
        self.assertIn("run-to-run", result["mean_of_runs"]["note"])
        self.assertIn("3 system runs", compare.summary(result))

    def test_several_base_runs_against_several_system_runs(self):
        """Audit: base1 base2 base3 tuned1 tuned2 tuned3 read base2 and base3 as tuned runs."""
        files = [self.report("b1", wrong=(0, 1, 2)), self.report("b2", wrong=(0, 1)), self.report("t1", wrong=(0,)),
                 self.report("t2")]
        out = self.path("cmp.json")
        code = compare.main(["--base", files[0], files[1], "--system", files[2], files[3], "--out", out,
                             "--resamples", "100", "--quiet"])
        self.assertEqual(code, 0)
        with open(out, encoding="utf-8") as f:
            result = json.load(f)
        self.assertEqual(result["baseline"], "mean of 2 base runs")
        self.assertEqual(list(result["systems"]), ["t1", "t2"])
        self.assertEqual((result["runs"]["base"]["n"], result["runs"]["system"]["n"]), (2, 2))
        # base rows: mean of 0 and 0 on row 0, 0 and 0 on row 1, 0 and 1 on row 2; system: 0.5, 1, 1.
        relevance = result["mean_of_runs"]["tasks"]["skill-relevance"]
        self.assertAlmostEqual(relevance["base"], (0 + 0 + 0.5 + 3) / 6, places=5)
        self.assertAlmostEqual(relevance["system"], (0.5 + 5) / 6, places=5)
        self.assertEqual(compare.main(["--base", files[0], "--quiet"]), 2)
        self.assertEqual(compare.main([files[0], "--base", files[1], "--system", files[2], "--quiet"]), 2)

    def test_reports_on_different_rows(self):
        base, = self.load(self.report("base"))
        short = dict(base, name="short", rows={task: dict(rows) for task, rows in base["rows"].items()})
        short["rows"]["title-siblings"].popitem()
        with self.assertRaises(compare.CompareError):
            compare.build([base], [short], resamples=20)
        result = compare.build([base], [short], common=True, resamples=20)
        self.assertEqual((result["rows"], result["rows_left_out_as_not_common"]), (len(self.rows) - 1, 1))

    def test_reports_of_different_scorer_versions_are_refused(self):
        """Audit: a report made before a scorer change compared with one made
        after it, exit 0, and the difference was printed as the models'."""
        a, b = self.load(self.report("base"), self.report("tuned"))
        self.assertEqual(a["scorer_version"], registry.VERSION)
        b["scorer_version"] = "1"
        with self.assertRaises(compare.CompareError) as caught:
            compare.build([a], [b], resamples=20)
        self.assertIn("different versions of the scorer", str(caught.exception))
        del b["scorer_version"]                                             # a report that names none
        with self.assertRaises(compare.CompareError):
            compare.build([a], [b], resamples=20)

    def test_a_report_that_does_not_name_its_eval_file_is_refused(self):
        a, b = self.load(self.report("base"), self.report("tuned"))
        b["eval_sha256"] = None
        with self.assertRaises(compare.CompareError) as caught:
            compare.build([a], [b], resamples=20)
        self.assertIn("does not say which eval file", str(caught.exception))
        self.assertEqual(compare.build([a], [b], resamples=20, allow_missing=True)["rows"], len(self.rows))

    def test_a_comparison_says_what_it_measured(self):
        """Audit: a comparison named no metric, no unit, no scorer version,
        no hash of the prediction files and no headline per run."""
        base, tuned = self.report("base", wrong=(0,)), self.report("tuned")
        result = compare.build(*[[x] for x in self.load(base, tuned)], resamples=20)
        self.assertEqual(result["metric"], run.METRIC)
        self.assertIn("higher is better", result["unit"])
        self.assertEqual((result["scorer_version"], result["scorer_sha256"]), (registry.VERSION, run.scorer_hash()))
        self.assertEqual(result["inputs"]["tuned"]["headline"], 1.0)
        self.assertEqual(result["inputs"]["base"]["role"], "baseline")
        self.assertRegex(result["inputs"]["base"]["predictions_sha256"], r"\A[0-9a-f]{64}\Z")
        self.assertNotEqual(result["inputs"]["base"]["predictions_sha256"],
                            result["inputs"]["tuned"]["predictions_sha256"])

    def test_too_few_clusters_is_a_verdict(self):
        """Audit: with every row of a task in one cluster, any difference was 'better' with p_better 1.0."""
        M.MIN_CLUSTERS = 10
        a, b = self.load(self.report("base", wrong=(10, 0)), self.report("tuned"))
        result = compare.build([a], [b], resamples=20)
        found = result["systems"]["tuned"]
        task = found["tasks"]["title-siblings"]
        self.assertEqual((task["diff"], task["lo"], task["p_better"], task["verdict"]), (0.5, None, None, "too few clusters"))
        self.assertEqual(found["tasks"]["us-esco-crosswalk"]["verdict"], "equal")           # no row differs
        self.assertEqual(found["headline"]["verdict"], "too few clusters")
        self.assertIn("no interval, fewer than 10 clusters", compare.summary(result))

    def test_reports_on_different_eval_files_are_refused(self):
        """Audit: a report with another eval hash compared with exit 0."""
        a, b = self.load(self.report("base"), self.report("tuned"))
        b["eval_sha256"] = "0" * 64
        with self.assertRaises(compare.CompareError) as caught:
            compare.build([a], [b], resamples=20)
        self.assertIn("different eval files", str(caught.exception))

    def test_a_report_of_an_incomplete_run_is_refused(self):
        """Audit: a baseline with 7,757 missing predictions lost the
        comparison and the output did not say why."""
        base, tuned = self.report("base", drop=(0, 1, 2)), self.report("tuned")
        self.assertEqual(compare.main([base, tuned, "--resamples", "100", "--quiet"]), 2)
        a, b = self.load(base, tuned)
        with self.assertRaises(compare.CompareError) as caught:
            compare.build([a], [b], resamples=20)
        self.assertIn("missing 3", str(caught.exception))
        result = compare.build([a], [b], resamples=20, allow_missing=True)
        self.assertEqual(result["inputs"]["base"]["incomplete"], {"missing": 3})
        self.assertIn("missing 3", compare.summary(result))

    def test_command_line_on_reports_and_on_prediction_files(self):
        base, tuned, out = self.report("base", wrong=(0, 1)), self.report("tuned"), self.path("cmp.json")
        self.assertEqual(compare.main([base, tuned, "--out", out, "--resamples", "100", "--quiet"]), 0)
        with open(out, encoding="utf-8") as f:
            found = json.load(f)
        self.assertEqual(found["baseline"], "base")
        self.assertEqual(len(found["eval_sha256"]), 64)
        self.assertEqual(compare.main(["--eval", self.eval, self.baseline("empty"), self.baseline("oracle"),
                                       "--resamples", "100", "--quiet"]), 0)
        self.assertEqual(compare.main([base, "--quiet"]), 2)
        self.assertEqual(compare.main([base, self.eval, "--quiet"]), 2)


class Purity(WithFiles):
    def setUp(self):
        super().setUp()
        self.rows = made_rows() + requirement_rows()         # every family, those outside the headline too
        write_jsonl(self.eval, self.rows)

    def sealed(self, *argv):
        empty = self.path("no-data")
        os.makedirs(empty, exist_ok=True)
        env = dict(os.environ, HALO_DATA_ROOT=empty, HALO_OUT=self.path("no-out"), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-c", SEALED % (FORBIDDEN,)] + list(argv), cwd=PROJECT, env=env,
                              capture_output=True, text=True)

    def test_the_seal_refuses_the_build_side(self):
        done = self.sealed("evalset.build")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("sealed", done.stderr)

    def test_scoring_and_comparing_need_no_source_data_and_no_lib(self):
        oracle, echo = self.baseline("oracle"), self.baseline("echo")
        reports = []
        for name, pred in (("oracle", oracle), ("echo", echo)):
            out = self.path(name + ".json")
            done = self.sealed("score.run", "--eval", self.eval, "--pred", pred, "--out", out)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("headline", done.stdout)
            reports.append(out)
        with open(reports[0], encoding="utf-8") as f:
            self.assertEqual(json.load(f)["headline"]["score"], 1.0)
        done = self.sealed("score.compare", reports[1], reports[0])
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("against", done.stdout)
        done = self.sealed("score.compare", "--eval", self.eval, echo, oracle)
        self.assertEqual(done.returncode, 0, done.stderr)
        done = self.sealed("score.baselines", "--eval", self.eval, "--out-dir", self.path("sealed-baselines"))
        self.assertEqual(done.returncode, 0, done.stderr)


@unittest.skipUnless(all(os.path.exists(p) for p in EVAL_FILES.values()), "out/eval is not built")
class OnEvalFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {name: run.load_eval(path) for name, path in EVAL_FILES.items()}
        cls.reports = {}

    def report(self, name, baseline):
        key = (name, baseline)
        if key not in self.reports:
            rows = self.rows[name]
            outputs = {r["id"]: r["output"] for r in baselines.predictions(rows, baseline)}
            self.reports[key], _ = run.evaluate(rows, outputs, resamples=20)
        return self.reports[key]

    def test_the_tasks_are_in_both_files(self):
        """All twenty-six in test. In dev every task over ESCO and the six
        us-requirements tasks; a US title task with a handful of eval rows in
        one held-out family may fall wholly in test."""
        self.assertEqual({r["task"] for r in self.rows["test"]}, set(registry.TASKS))
        esco = {t for t in registry.TASKS if registry.FAMILY[t] != "us"}
        self.assertLessEqual(esco, {r["task"] for r in self.rows["dev"]})

    def test_no_group_of_the_test_set_is_small(self):
        """Audit: two groups of under 60 rows carried 2/17 of the headline."""
        counts = {}
        for r in self.rows["test"]:
            counts[registry.GROUP[r["task"]]] = counts.get(registry.GROUP[r["task"]], 0) + 1
        outside = counts.pop(None)
        self.assertEqual(outside, sum(1 for r in self.rows["test"] if r["task"] in registry.OUTSIDE))
        self.assertEqual(set(counts), set(registry.GROUPS))
        for group, n in counts.items():
            self.assertGreaterEqual(n, registry.MIN_GROUP_ROWS, group)

    def test_every_ceiling_is_one_on_every_row(self):
        """The gold answer, the gold answer with every forgiven noise, after a
        restated format and after the quoted question: 1.0 on the primary,
        the strict and the lenient reading of every row."""
        for name in EVAL_FILES:
            for baseline in baselines.CEILINGS:
                report = self.report(name, baseline)
                low = [(t, i) for t, rows in report["rows"].items() for i, v in rows.items() if v != [1.0, 1.0, 1.0]]
                self.assertEqual(low, [], (name, baseline))
                self.assertEqual(report["headline"]["parsed"], 1.0, (name, baseline))
                self.assertEqual(report["scorer_errors"], [])
            self.assertEqual(self.report(name, "oracle")["headline"]["format_clean"], 1.0)
            self.assertEqual(self.report(name, "noisy-oracle")["headline"]["format_clean"], 0.0)

    def test_empty_is_zero_everywhere(self):
        for name in EVAL_FILES:
            report = self.report(name, "empty")
            self.assertEqual(report["headline"]["score"], 0.0)
            for task, found in report["tasks"].items():
                for metric, value in found["metrics"].items():
                    self.assertIn(value["mean"], (0.0, None), (name, task, metric))

    def test_single_quotes_are_refused(self):
        for name in EVAL_FILES:
            report = self.report(name, "single-quotes")
            for task, found in report["tasks"].items():
                self.assertEqual(found["score"], 1.0 if task in baselines.PROSE_TASKS else 0.0, (name, task))

    def test_no_task_is_solved_by_an_answer_that_knows_nothing(self):
        """The floors: echoing the input, the input dressed up, the prompt
        copied out, one constant answer, another row's answer and a sentence
        that says nothing all stay under FLOOR_LIMIT on every task of the
        test set and under 0.15 on the headline (the small dev cells are
        noisier)."""
        for baseline in baselines.FLOORS:
            report = self.report("test", baseline)
            for task, found in report["tasks"].items():
                self.assertLess(found["score"], FLOOR_LIMIT, (baseline, task))
            self.assertLess(report["headline"]["score"], 0.15, baseline)
            self.assertLess(report["headline"]["lenient"]["score"], 0.15, baseline)

    def test_the_floors_of_the_six_requirement_tasks(self):
        """What the README's floor table prints for them, and that the prompt
        copied out earns nothing. The floors that know the family (the train
        majority of the SOC major group, the nearest train title) are the
        gold builder's, not a baseline here: about 0.6 on us-preparation."""
        limits = {"us-preparation": 0.45, "us-role-software": 0.25, "us-software-category": 0.35,
                  "us-task-choice": 0.35, "us-occupation-from-tasks": 0.2, "us-role-tasks": 0.1}
        self.assertEqual(set(limits), set(R.TASKS))
        for baseline in baselines.FLOORS:
            report = self.report("test", baseline)
            for task, limit in limits.items():
                self.assertLess(report["tasks"][task]["score"], limit, (baseline, task))
        for task in R.TASKS:
            self.assertEqual(self.report("test", "prompt-echo")["tasks"][task]["score"], 0.0, task)
        for task in (R.T_PREPARATION, R.T_SOFTWARE, R.T_TASKS):
            self.assertEqual(self.report("test", "echo")["tasks"][task]["score"], 0.0, task)

    def test_the_floor_table_of_the_readme_is_the_floors(self):
        """README, 'Baselines without a model': every row names a task (or
        the headline, or the us-requirements group) and five floors."""
        with open(os.path.join(PROJECT, "README.md"), encoding="utf-8") as f:
            text = f.read()
        columns = ("echo", "echo-variant", "majority", "shuffled", "template")
        table = text[text.index("| | echo |"):]
        table = table[:table.index("\n\n")]
        seen = set()
        for line in table.splitlines()[2:]:
            cells = [c.strip() for c in line.strip("|").split("|")]
            name = cells[0].split("`")[1] if "`" in cells[0] else cells[0].split(" (")[0]
            for column, cell in zip(columns, cells[1:]):
                if not cell.replace(".", "", 1).isdigit():
                    continue
                report = self.report("test", column)
                if name == "headline":
                    value = report["headline"]["score"]
                elif name == "us-requirements":
                    value = report["headline"]["groups"][name]
                elif name in registry.TASKS:
                    value = report["tasks"][name]["score"]
                else:
                    continue
                self.assertEqual("%.3f" % value, cell, (name, column))
                seen.add(name)
        self.assertLessEqual({"headline", "us-requirements"} | set(R.TASKS), seen)
        section = " ".join(text[text.index("## Scoring"):text.index("## Training mix")].split())
        for side, rows in self.rows.items():
            self.assertIn("{:,} rows".format(len(rows)), section, side)
        counts = {}
        for r in self.rows["test"]:
            counts[r["task"]] = counts.get(r["task"], 0) + 1
        for task in ("us-preparation", "us-software-category", "us-task-choice", "us-occupation-from-tasks"):
            self.assertRegex(section, "`%s` \\(%d( test rows)?\\)" % (task, counts[task]))
        for task in registry.OUTSIDE:
            self.assertIn("`%s` (outside, %d rows)" % (task, counts[task]), section)

    def test_the_kinds_of_the_requirements_group(self):
        for name in EVAL_FILES:
            kinds = self.report(name, "majority")["headline"]["kinds_of_group"]["us-requirements"]
            self.assertEqual(set(kinds), {"seen-occupation", "unseen-esco-family", "unseen-esco-occupation"}, name)

    def test_copying_the_prompt_or_the_title_earns_nothing_in_prose(self):
        """Audit: with plain chrF a knowledge-free text scored 0.29 to 0.35,
        above correct answers in other words. The contrastive score gives
        the prompt copied out 0 and a bare title 0."""
        for baseline in ("prompt-echo", "echo"):
            report = self.report("test", baseline)
            for task in baselines.PROSE_TASKS:
                self.assertEqual(report["tasks"][task]["score"], 0.0, (baseline, task))
        for baseline in ("shuffled", "template"):
            report = self.report("test", baseline)
            for task in baselines.PROSE_TASKS:
                self.assertLess(report["tasks"][task]["score"], 0.12, (baseline, task))

    def test_dressing_the_input_up_earns_no_more_than_copying_it(self):
        """Audit: the input written as 'masculine/feminine' earned concept
        credit 0.67 in Spanish title-normalise where the plain echo earned 0."""
        plain, dressed = self.report("test", "echo"), self.report("test", "echo-variant")
        for task in ("title-normalise", "title-pivot", "skill-normalise", "title-candidates"):
            for metric in ("score",):
                self.assertLess(dressed["tasks"][task][metric], plain["tasks"][task][metric] + 0.03, task)
        by_lang = dressed["tasks"]["title-normalise"]["by"]["lang"]
        for lang in ("es", "pt"):
            self.assertLess(by_lang[lang]["mean"], 0.03, lang)


if __name__ == "__main__":
    unittest.main()
