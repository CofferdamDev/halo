"""Time reproduce.py's eval_command in Halo's own training image, with nothing installed, on one H100.

    uvx --with huggingface_hub modal run train/reproduce_modal.py            # check, then time both models on the test split
    uvx --with huggingface_hub modal run train/reproduce_modal.py --check-only
    HALO_IMAGE=hopper-1.3.0 uvx --with huggingface_hub modal run train/reproduce_modal.py --no-check --seeds 0,1,2

HALO_IMAGE picks Halo's image tag (default hopper-1.3.1): the judges rerun in the image
of base_commit's release, hopper-1.3.0 for ours. --seeds times score once per seed and
model, each launch on its own, as the rerun repeats it.

Check: on an even sample of 2,000 test questions, each model is read one question at a
time (--batch 1) and in batches of one token length (the default), and the two sets of
log-probabilities are compared. Time: `reproduce.py score` on all 37,145 test questions,
once for the untuned base (from the Hub at its pinned revision) and once for System One,
each timed from launch to exit, model load included.

Until the Hub repositories are public the container has no token, so System One is read
from the Volume's merged copy (merged/e2b-stage-b-text, the form the Hub holds) and the
test files are uploaded from this machine's Hub cache; the base comes from the Hub as a
judge's would. Results land on the Volume under repro/ and are printed.
"""
import json
import os
from pathlib import Path

import modal

MNT = "/mnt/halo"
HERE = Path(__file__).resolve().parent.parent
OURS = f"{MNT}/merged/e2b-stage-b-text"
BASE = "google/gemma-4-E2B-it"
DATA = f"{MNT}/repro/data"
TAG = os.environ.get("HALO_IMAGE", "hopper-1.3.1")
app = modal.App("halo-reproduce")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{TAG}")
    .entrypoint([])
    .add_local_file(HERE / "reproduce.py", "/app/reproduce.py")
    .add_local_file(HERE / "train" / "decide.py", "/app/train/decide.py")
)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume}, timeout=45 * 60,
              retries=0, max_containers=1)
def run(check_only: bool = False, check: bool = True, seeds: tuple = (0,), tag: str = TAG) -> dict:
    """tag comes from the Mac: HALO_IMAGE is not set inside the container."""
    import subprocess
    import time

    out = Path(MNT) / "repro" / ("out" if tag == "hopper-1.3.1" else f"out-{tag}")
    out.mkdir(parents=True, exist_ok=True)

    def call(name, *args):
        cmd = ["python3", "/app/reproduce.py", "score", "--data-dir", DATA, "--out", str(out / name), *args]
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd="/app")
        took = round(time.time() - t, 1)
        print(p.stdout[-3000:], p.stderr[-3000:], flush=True)
        if p.returncode:
            raise RuntimeError(f"{name} exited {p.returncode}")
        last = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
        return {"step": name, "wall_seconds": took, "result": last[-1] if last else None}

    def answers(name):
        return json.loads(next((out / name).glob("score.*.test.json")).read_text())

    import transformers

    res = {"image": tag, "transformers": transformers.__version__, "check": [], "time": []}
    for model, tag in ((BASE, "base"), (OURS, "ours")) if check else ():
        res["check"].append(call(f"check-{tag}-b1", "--model", model, "--limit", "2000", "--batch", "1"))
        res["check"].append(call(f"check-{tag}-grouped", "--model", model, "--limit", "2000"))
        a, b = answers(f"check-{tag}-b1"), answers(f"check-{tag}-grouped")
        diffs = [abs(x - y) for k in a for x, y in zip(a[k], b[k])]
        same = sum(max(range(len(a[k])), key=a[k].__getitem__) == max(range(len(b[k])), key=b[k].__getitem__)
                   for k in a)
        res["check"].append({"model": tag, "questions": len(a), "same_answer": same,
                             "max_abs_logprob_diff": max(diffs), "mean_abs_logprob_diff": sum(diffs) / len(diffs)})
        volume.commit()
    if not check_only:
        for seed in seeds:
            for model, tag in ((BASE, "base"), (OURS, "ours")):
                res["time"].append(call(f"test-{tag}-seed{seed}", "--model", model, "--seed", str(seed)))
                volume.commit()
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    volume.commit()
    return res


@app.local_entrypoint()
def main(check_only: bool = False, no_check: bool = False, seeds: str = "0") -> None:
    from huggingface_hub import hf_hub_download

    with volume.batch_upload(force=True) as up:
        for name in ("stage_b_test.jsonl", "stage_b_clusters_test.jsonl"):
            local = hf_hub_download("cofferdamxyz/cofferdam-system-one-data", f"data/{name}", repo_type="dataset")
            up.put_file(local, f"/repro/data/{name}")
    print(json.dumps(run.remote(check_only, not no_check, tuple(int(x) for x in seeds.split(",")), TAG), indent=1))
