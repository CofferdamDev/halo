"""Run train/job.py on Hugging Face Jobs, from the Mac.

    uvx --from 'huggingface_hub>=1.8' hf auth login                  once, by hand
    python3 -m train.hf bucket                                       creates <you>/halo-runs, private
    python3 -m train.hf push-data e2b-stage-a FILE                   a run's training file (train/build_data.py)
    python3 -m train.hf push-rows NAME FILE                          rows for decide / embed-search
    python3 -m train.hf submit STAGE --run RUN [job.py flags] [--dry-run]
    python3 -m train.hf pull REMOTE LOCAL [--dir]                    a file, or a folder, from the bucket
    uvx --from 'huggingface_hub>=1.8' hf jobs logs|ls|cancel ...     watching

Stages, hardware and image (the costs are Hugging Face's list prices on 2026-12-07):

  fetch, strip-audio   cpu-upgrade ($0.03/h), Halo's Hopper image
  check                h200 ($5/h), 30 minutes at most
  train, merge         h200, 4 hours at most; train merges its last adapter
  decide, predict      h200, Halo's vLLM 0.32.0 image
  embed-search         h200, Halo's Hopper image

HALO_HF_NAMESPACE names the account or organization that holds the bucket and
pays for the jobs (credits given through an organization invite sit on the
organization); without it, the logged-in user.

The code mounts read-only at /code (hf syncs train/ to a bucket for it), the
bucket halo-runs at /outputs. Nothing secret is passed: the models are
ungated and the bucket mount is the job's own. Every call goes through the
`hf` CLI with the login on this Mac; no token is read here.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from train.runs import MOUNT, paths, run_of

HF = ["uvx", "--from", "huggingface_hub>=1.8", "hf"]
VERSION = "1.3.1"
HOPPER = f"public.ecr.aws/whitecircle/halo:hopper-{VERSION}"
VLLM = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{VERSION}"
BUCKET = "halo-runs"
STAGES = {
    "fetch": ("cpu-upgrade", HOPPER, "1h"),
    "strip-audio": ("cpu-upgrade", HOPPER, "1h"),
    "check": ("h200", HOPPER, "30m"),
    "train": ("h200", HOPPER, "4h"),
    "merge": ("h200", HOPPER, "1h"),
    "decide": ("h200", VLLM, "1h"),
    "predict": ("h200", VLLM, "1h"),
    "embed-search": ("h200", HOPPER, "1h"),
}
ENV = {
    "PYTHONPATH": "/workspace",
    "HALO_IN_CONTAINER": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    # FlashInfer's sampler compiles at startup with nvcc; greedy decoding does not use it.
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def namespace():
    if os.environ.get("HALO_HF_NAMESPACE"):
        return os.environ["HALO_HF_NAMESPACE"]
    out = subprocess.run(HF + ["auth", "whoami", "-q"], capture_output=True, text=True)
    names = out.stdout.split()
    if out.returncode or not names:
        raise SystemExit("not logged in: uvx --from 'huggingface_hub>=1.8' hf auth login")
    return names[0]  # the user; orgs follow


def bucket_url(rel=""):
    return f"hf://buckets/{namespace()}/{BUCKET}" + (f"/{rel}" if rel else "")


def sh(cmd, dry=False):
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def job_command(a, extra):
    flags = ["--run", a.run] + extra
    body = "python /code/job.py " + a.stage + " " + " ".join(shlex.quote(f) for f in flags)
    if a.stage in ("decide", "predict"):  # the vLLM image has no bare python: take vllm's
        body = ('PY=$(command -v python3 || command -v python || sed -n "1s/^#!//p" "$(command -v vllm)"); '
                + body.replace("python ", "$PY ", 1))
    if a.stage == "embed-search":
        body = "python -c 'import sentence_transformers' 2>/dev/null || pip install -q sentence-transformers; " + body
    return ["bash", "-lc", body]


def submit(a, extra):
    run_of(a.run)
    flavor, image, timeout = STAGES[a.stage]
    cmd = HF + ["jobs", "run", "--detach", "--name", f"halo-{a.stage}-{a.run}", "--flavor", flavor,
                "--timeout", a.timeout or timeout, "--namespace", namespace()]
    if a.dry_run:
        cmd[cmd.index("--detach")] = "--dry-run"
    for k, v in ENV.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += ["-v", f"{Path(__file__).resolve().parent}:/code:ro", "-v", f"{bucket_url()}:{MOUNT}", image, "--"]
    sh(cmd + job_command(a, extra))


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bucket")
    d = sub.add_parser("push-data")
    d.add_argument("run")
    d.add_argument("file")
    r = sub.add_parser("push-rows")
    r.add_argument("name")
    r.add_argument("file")
    s = sub.add_parser("submit")
    s.add_argument("stage", choices=sorted(STAGES))
    s.add_argument("--run", default="e2b-stage-a")
    s.add_argument("--timeout", default="")
    s.add_argument("--dry-run", action="store_true")
    g = sub.add_parser("pull")
    g.add_argument("remote")
    g.add_argument("local")
    g.add_argument("--dir", action="store_true", help="a folder (hf buckets sync)")
    a, extra = p.parse_known_args(argv)
    if a.cmd != "submit" and extra:
        p.error(f"unknown arguments {extra}")
    if a.cmd == "bucket":
        sh(HF + ["buckets", "create", BUCKET, "--private"])
    elif a.cmd == "push-data":
        rel = paths(a.run, root="")["data"][1:]
        sh(HF + ["buckets", "cp", a.file, bucket_url(rel)])
    elif a.cmd == "push-rows":
        sh(HF + ["buckets", "cp", a.file, bucket_url(f"rows/{a.name}")])
    elif a.cmd == "submit":
        submit(a, extra)
    elif a.cmd == "pull":
        Path(a.local).parent.mkdir(parents=True, exist_ok=True)
        sh(HF + ["buckets", "sync" if a.dir else "cp", bucket_url(a.remote), a.local])


if __name__ == "__main__":
    main()
