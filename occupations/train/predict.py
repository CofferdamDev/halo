"""The generative readout on Hugging Face Jobs: answer an eval set, then score it on the Mac.

    python3 -m train.predict run   --eval out/eval/dev.jsonl --name NAME=MODEL_DIR ... [--seed N]
    python3 -m train.predict fetch --eval out/eval/dev.jsonl --name NAME ... --out-dir out/preds [--seed N]
    python3 -m score.run --eval out/eval/dev.jsonl --pred out/preds/NAME.dev.jsonl --out ...report.json

`run` puts the rows in the bucket (rows/<eval stem>.s<seed>.json: each row's
id, user message and its task's token ceiling, never the gold answer) and
submits one predict job per model (train/job.py predict). MODEL_DIR is a
folder in the bucket: /outputs/models/gemma-4-e2b-it-noaudio for the untuned
model, /outputs/merged/<run> for a tuned one. `fetch` writes
<out-dir>/<name>.<eval stem>.jsonl ({id, output}) and a .meta.json beside it.

vLLM answers greedily but not bit for bit the same on every run: batching
changes bf16 rounding, so the final test read uses three seeds.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path


def rows_of(eval_path):
    from score.registry import MAX_NEW_TOKENS

    rows = []
    for line in Path(eval_path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["messages"][0]["role"] != "user":
            raise SystemExit(f"{r['id']}: the first message is not the user's")
        rows.append({"id": r["id"], "user": r["messages"][0]["content"], "max_tokens": MAX_NEW_TOKENS[r["task"]]})
    return rows


def staged(a):
    return f"{Path(a.eval).stem}.s{a.seed}.json"


def run(a):
    from train import hf

    rows = rows_of(a.eval)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, staged(a))
        f.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        hf.main(["push-rows", staged(a), str(f)])
    for spec in a.name:
        name, model_dir = spec.split("=", 1)
        hf.main(["submit", "predict", "--rows", staged(a), "--model-dir", model_dir, "--name", name,
                 "--seed", str(a.seed)])


def fetch(a):
    from train import hf

    rows = rows_of(a.eval)
    raw = Path(a.eval).read_bytes()
    for name in a.name:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "r.json")
            hf.main(["pull", f"preds/{staged(a)}.{name}.predict.json", str(f)])
            res = json.loads(f.read_text(encoding="utf-8"))
        if [r["id"] for r in res["rows"]] != [r["id"] for r in rows]:
            raise SystemExit(f"{name}: the answered rows differ from {a.eval}")
        out = Path(a.out_dir, f"{name}.{Path(a.eval).stem}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps({"id": r["id"], "output": r["output"]}, ensure_ascii=False) + "\n"
                               for r in res["rows"]), encoding="utf-8")
        meta = {k: v for k, v in res.items() if k != "rows"}
        meta.update(eval=a.eval, eval_sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows), temperature=0.0,
                    thinking=False, cut_off=sum(r["finish"] == "length" for r in res["rows"]),
                    output_tokens=sum(r["tokens"] for r in res["rows"]))
        Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        print(out, meta["rows"], "rows,", meta["cut_off"], "cut off")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "fetch"))
    p.add_argument("--eval", required=True)
    p.add_argument("--name", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="out/preds")
    a = p.parse_args(argv)
    {"run": run, "fetch": fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
