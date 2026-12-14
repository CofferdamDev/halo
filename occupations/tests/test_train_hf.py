"""The Hugging Face Jobs runner: run paths, the Halo config a job writes, the
job command, the data builder, the decide submission and M1's recall.

Standard library only; nothing reaches Hugging Face.

    ../.venv/bin/python -m unittest tests.test_train_hf     (m1.recall needs numpy)
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class Runs(unittest.TestCase):
    def test_paths(self):
        from train.runs import model_dir, paths, run_of

        self.assertEqual(run_of("e2b-stage-a-check"), "e2b-stage-a")
        self.assertEqual(paths("e2b-stage-a", root="/r")["data"], "/r/data/gold-v1b-a/train.messages.jsonl")
        self.assertEqual(paths("e2b-stage-a-check", root="/r")["out"], "/r/checkpoints/e2b-stage-a-check")
        self.assertEqual(model_dir("e2b-stage-b", root="/r"), "/r/merged/e2b-stage-a")
        self.assertEqual(model_dir("e2b-stage-a", root="/r"), "/r/models/gemma-4-e2b-it-noaudio")
        with self.assertRaises(SystemExit):
            run_of("gold-v1-r64")


class JobConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        env = {"HALO_ROOT": str(root / "bucket"), "HALO_LOCAL": str(root / "local")}
        self.env = mock.patch.dict(os.environ, env)  # TMPDIR too: local_env sets it
        self.env.start()
        for m in ("runs", "template", "job", "train.job"):
            sys.modules.pop(m, None)
        self.job = importlib.import_module("train.job")
        self.root = root

    def tearDown(self):
        self.env.stop()
        tempfile.tempdir = None  # job.local_env points it at the job's disk
        for m in ("runs", "template", "job", "train.job"):
            sys.modules.pop(m, None)
        self.tmp.cleanup()

    def data(self, run, text):
        p = Path(self.job.paths(run)["data"])
        p.parent.mkdir(parents=True)
        p.write_text(text)

    def test_sft(self):
        model = self.root / "model"
        model.mkdir()
        (model / "chat_template.jinja").write_text("stock")
        self.data("e2b-stage-a", '{"messages": []}\n')
        with mock.patch("template.prepare", return_value=("tpl", "<|turn>model\n")):
            self.job.local_env()
            method, cfg = self.job.halo_config("e2b-stage-a-check", "/o", str(model), max_steps=3)
        self.assertEqual(method, "sft")
        self.assertEqual(cfg["dataset"], [self.job.paths("e2b-stage-a")["data"]])
        self.assertEqual(cfg["assistant_message_template"], "<|turn>model\n")
        self.assertEqual(cfg["lora_target_modules"][-1], "mlp.down_proj")
        self.assertEqual((cfg["learning_rate"], cfg["lora_dropout"], cfg["max_steps"]), (1e-4, 0.05, 3))
        self.assertEqual(Path(cfg["chat_template"]).read_text(), "tpl")
        json.loads(json.dumps(cfg))  # written as JSON, which YAML reads

    def test_embedding(self):
        self.data("eg2-m1", '{"anchor": "a", "positive": "p", "negative": "n"}\n')
        method, cfg = self.job.halo_config("eg2-m1", "/o", "/m")
        self.assertEqual(method, "embedding")
        self.assertEqual(cfg["loss_type"], "mnrl")
        self.assertNotIn("chat_template", cfg)

    def test_missing_data(self):
        with self.assertRaises(SystemExit):
            self.job.halo_config("e2b-stage-b", "/o", "/m")


class Submit(unittest.TestCase):
    def submit(self, argv):
        from train import hf

        calls = []
        with mock.patch.dict(os.environ, {"HALO_HF_NAMESPACE": "someone"}), \
                mock.patch.object(hf, "sh", lambda cmd, dry=False: calls.append(cmd)):
            hf.main(argv)
        return calls[0]

    def test_train(self):
        cmd = self.submit(["submit", "train", "--run", "e2b-stage-a"])
        self.assertIn("h200", cmd)
        self.assertEqual(cmd[cmd.index("--namespace") + 1], "someone")
        self.assertIn("public.ecr.aws/whitecircle/halo:hopper-1.3.1", cmd)
        self.assertIn("hf://buckets/someone/halo-runs:/outputs", cmd)
        self.assertEqual(cmd[-3:-1], ["bash", "-lc"])
        self.assertEqual(cmd[-1], "python /code/job.py train --run e2b-stage-a")

    def test_decide_flags_reach_the_job(self):
        cmd = self.submit(["submit", "decide", "--rows", "r.json", "--model-dir", "/outputs/merged/x",
                           "--name", "x", "--dry-run"])
        self.assertIn("--dry-run", cmd)
        self.assertIn("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1", cmd)
        self.assertIn("$PY /code/job.py decide --run e2b-stage-a --rows r.json --model-dir "
                      "/outputs/merged/x --name x", cmd[-1])

    def test_push_data(self):
        cmd = self.submit(["push-data", "e2b-stage-b", "f.jsonl"])
        self.assertEqual(cmd[-1], "hf://buckets/someone/halo-runs/data/stage-b-v1/train.messages.jsonl")


class BuildData(unittest.TestCase):
    def test_stage_a_repeats_the_requirement_tasks(self):
        from train import build_data

        with tempfile.TemporaryDirectory() as d:
            rows = [{"task": "skill-describe", "messages": [{"role": "user", "content": "a"}]},
                    {"task": "role-requirements", "messages": [{"role": "user", "content": "b"}]}]
            Path(d, "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            Path(d, "train.messages.jsonl").write_text(
                "".join(json.dumps({"messages": r["messages"]}) + "\n" for r in rows))
            data, n = build_data.stage_a(d)
        self.assertEqual(n, 3)
        self.assertEqual([json.loads(l)["messages"][0]["content"] for l in data.splitlines()], ["a", "b", "b"])


class Decide(unittest.TestCase):
    def test_run_sends_no_answer(self):
        from train import decide

        rows = [{"id": "1", "type": "snap", "user": "u", "labels": ["A", "B"], "correct": "A",
                 "lang": "en", "tags": {}}]
        sent = []

        def fake(argv):
            if argv[0] == "push-rows":
                sent.append(json.loads(Path(argv[2]).read_text()))
            sent.append(argv)

        with mock.patch.object(decide, "load_rows", return_value=rows), mock.patch("train.hf.main", fake):
            decide.run(argparse.Namespace(stage_b="x", side="dev", name=["b=/outputs/merged/e2b-stage-b"]))
        self.assertEqual(sent[0], [{"id": "1", "user": "u", "labels": ["A", "B"]}])
        self.assertEqual(sent[2], ["submit", "decide", "--rows", "stage-b-dev.json", "--model-dir",
                                   "/outputs/merged/e2b-stage-b", "--name", "b"])


class Predict(unittest.TestCase):
    def test_run_sends_no_answer(self):
        from train import predict

        sent = []

        def fake(argv):
            if argv[0] == "push-rows":
                sent.append(json.loads(Path(argv[2]).read_text()))
            sent.append(argv)

        with tempfile.TemporaryDirectory() as d:
            ev = Path(d, "dev.jsonl")
            ev.write_text(json.dumps({"id": "1", "task": "skill-describe", "answer": "secret",
                                      "messages": [{"role": "user", "content": "u"}]}) + "\n")
            with mock.patch("train.hf.main", fake):
                predict.run(argparse.Namespace(eval=str(ev), name=["e2b=/outputs/merged/e2b-stage-b"], seed=1))
        self.assertEqual(list(sent[0][0]), ["id", "user", "max_tokens"])
        self.assertNotIn("secret", json.dumps(sent[0]))
        self.assertEqual(sent[2][:3], ["submit", "predict", "--rows"])
        self.assertEqual(sent[2][3], "dev.s1.json")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "m1.recall needs numpy: run with ../.venv/bin/python")
class Recall(unittest.TestCase):
    def test_own_label_left_out_and_concepts_deduplicated(self):
        from m1 import recall

        with tempfile.TemporaryDirectory() as d:
            Path(d, "eval").mkdir()
            labels = [{"concept": "c1", "kind": "skill", "lang": "en", "label": "weld pipes"},
                      {"concept": "c2", "kind": "skill", "lang": "en", "label": "weld tubes"},
                      {"concept": "c2", "kind": "skill", "lang": "en", "label": "tube welding"},
                      {"concept": "c1", "kind": "skill", "lang": "en", "label": "pipe welding"}]
            Path(d, "eval", "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels))
            q = {"concept": "c1", "kind": "skill", "lang": "en", "query_id": "q", "query_text": "Weld pipes"}
            Path(d, "eval", "queries.dev.jsonl").write_text(json.dumps(q) + "\n")
            p = Path(d, "p.json")
            p.write_text(json.dumps({"rows": [{"query_id": "q", "hits": [[0, 1.0], [1, .9], [2, .8], [3, .7]]}]}))
            _, r = recall.ranks(d, "dev", p)
        self.assertEqual(r, {"q": 1})  # its own label skipped, c2 first, c1 second


if __name__ == "__main__":
    unittest.main()
