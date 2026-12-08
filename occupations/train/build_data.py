"""The training files of M3's two stages, rebuilt from the gold mix and the Stage B rows.

    python3 -m train.build_data stage-a --mix out/mix/gold-v1 --out FILE
    python3 -m train.build_data stage-b --mix out/mix/gold-v1 --stage-b out/stage-b --out FILE

stage-a  the mix's train.messages.jsonl, then once more every row of the nine
         requirement tasks (REPEAT): those tasks seen twice. From the mix of
         sha256 4758c03f... it is 137,183 rows, sha256 25f73fb2...
stage-b  the train side of every Stage B question type, plus 10,000 rows of the
         mix drawn with random.Random(0) and replayed so Stage B keeps the
         knowledge stage; shuffled with the same generator. 90,772 rows,
         sha256 a3b452db...

Both print their row count and sha256, which train/job.py prints again
before training. Standard library only.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

REPEAT = {"role-requirements", "role-requirements-bucket", "skill-occupations", "us-role-tasks",
          "us-role-software", "us-preparation", "us-software-category", "us-task-choice",
          "us-occupation-from-tasks"}
TYPES = ("snap", "skill-held", "requirement-level", "fit", "seniority")
REPLAY = 10_000


def stage_a(mix):
    lines = Path(mix, "train.messages.jsonl").read_bytes().splitlines(keepends=True)
    extra = []
    with open(Path(mix, "train.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["messages"] != json.loads(lines[i])["messages"]:
                raise SystemExit(f"train.jsonl and train.messages.jsonl differ at line {i}")
            if r["task"] in REPEAT:
                extra.append(lines[i])
    if i + 1 != len(lines):
        raise SystemExit("train.jsonl and train.messages.jsonl differ in length")
    return b"".join(lines + extra), len(lines) + len(extra)


def stage_b(mix, stage_b_dir):
    rows = []
    for t in TYPES:
        with open(Path(stage_b_dir, "rows", t, "train.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["side"] != "train":
                    raise SystemExit(f"{t}: a {r['side']} row in train.jsonl")
                rows.append({"messages": r["messages"]})
    mix_lines = Path(mix, "train.messages.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    rng = random.Random(0)
    rows += [json.loads(l) for l in rng.sample(mix_lines, REPLAY)]
    rng.shuffle(rows)
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(), len(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("stage-a", "stage-b"))
    p.add_argument("--mix", default="out/mix/gold-v1")
    p.add_argument("--stage-b", default="out/stage-b")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    data, n = stage_a(a.mix) if a.stage == "stage-a" else stage_b(a.mix, a.stage_b)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(data)
    print(a.out, n, "rows, sha256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
