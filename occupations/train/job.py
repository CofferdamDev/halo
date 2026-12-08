"""What a Hugging Face job runs: one stage of a run, inside a Halo image.

    python /code/job.py STAGE --run RUN [--steps N] [--step N] [--rows NAME] [--model-dir DIR]

train/hf.py submits it; read that file for the commands. The run storage (the
bucket halo-runs) is mounted at /outputs, this folder at /code. Stages:

  fetch         the run's base model to models/<name> at the pinned revision
                (runs.REVISIONS); strip-audio after it for E2B
  strip-audio   models/gemma-4-e2b-it-noaudio: E2B without its audio tower
  check         the run cut at --steps (default 3) into checkpoints/<run>-check:
                read the first loss, the peak GPU memory and that no row was
                dropped before paying for train
  train         the run, then its last adapter merged into merged/<run>
  merge         an adapter folded into its base (--step N: that checkpoint)
  decide        Stage C: rows/<rows>.json read through --model-dir, letter
                log-probabilities as LiteRT-LM's Decision API reads them, to
                preds/<rows>.<name>.decide.json (vLLM image)
  predict       the generative readout: rows/<rows> ({id, user, max_tokens})
                answered greedily with thinking off through --model-dir, to
                preds/<rows>.<name>.predict.json (vLLM image; train/predict.py)
  embed-search  M1: the stock or tuned EmbeddingGemma 2 (--model-dir) embeds
                rows/m1-labels.jsonl with the document prompt and
                rows/<rows> (the queries of one side) with the query prompt,
                and writes each query's 200 nearest labels of its kind to
                preds/<rows>.<name>.json; m1/recall.py scores it on the Mac.
                --vectors also saves the query vectors (float16, the rows'
                order) as preds/<rows>.<name>.npy, which refit the engine's
                adapter on query-prompt vectors; --vectors-only skips the
                labels and the search

The model is read from the bucket once and copied to the job's own disk, where
caches and temporary files also go. A save holds no optimizer state, so a cut
run is not resumed. No logging service, no retries.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import CONFIG, MODELS, REVISIONS, ROOT, RUNS, TEXT_ONLY, model_dir, paths, run_of  # noqa: E402

LOCAL = Path(os.environ.get("HALO_LOCAL", "/tmp/halo"))
QUERY = "task: search result | query: "
DOCUMENT = "title: none | text: "


def local_env():
    for sub in ("hf", "tmp", "models"):
        (LOCAL / sub).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(LOCAL / "hf"))
    os.environ["TMPDIR"] = tempfile.tempdir = str(LOCAL / "tmp")


def local_copy(src):
    """The model on the job's disk: the bucket mount is read once."""
    dst = LOCAL / "models" / Path(src).name
    if not dst.exists():
        t = time.time()
        shutil.copytree(src, dst)
        print(f"copied {src} in {time.time() - t:.0f} s", flush=True)
    return str(dst)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(a):
    from huggingface_hub import HfApi, snapshot_download

    name = RUNS[run_of(a.run)]["model"]
    name = TEXT_ONLY.get(name, name)
    dst = Path(ROOT, "models", name)
    if Path(dst, "config.json").exists():
        raise SystemExit(f"{dst} exists")
    sha = HfApi().model_info(MODELS[name], revision=REVISIONS[name]).sha
    if not sha.startswith(REVISIONS[name]):
        raise SystemExit(f"{MODELS[name]} resolved to {sha}, not {REVISIONS[name]}")
    snapshot_download(MODELS[name], revision=sha, local_dir=str(LOCAL / "fetch" / name))
    shutil.copytree(LOCAL / "fetch" / name, dst, ignore=shutil.ignore_patterns(".cache"))
    Path(dst, "REVISION").write_text(sha + "\n")
    print(MODELS[name], sha)


def strip_audio(a):
    from safetensors import safe_open
    from safetensors.torch import save_file

    for name, base in TEXT_ONLY.items():
        src, dst = Path(ROOT, "models", base), Path(ROOT, "models", name)
        if dst.exists():
            raise SystemExit(f"{dst} exists")
        work = LOCAL / "strip" / name
        work.mkdir(parents=True)
        config = json.loads((src / "config.json").read_text())
        config["audio_config"] = None
        (work / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        dropped = kept = 0
        for f in sorted(src.glob("*.safetensors")):
            tensors = {}
            with safe_open(str(f), framework="pt") as r:
                for k in r.keys():
                    if "audio" in k:
                        dropped += 1
                        continue
                    tensors[k] = r.get_tensor(k)
                    kept += 1
            save_file(tensors, str(work / f.name), metadata={"format": "pt"})
        index = src / "model.safetensors.index.json"
        if index.exists():
            data = json.loads(index.read_text())
            data["weight_map"] = {k: v for k, v in data["weight_map"].items() if "audio" not in k}
            (work / index.name).write_text(json.dumps(data, indent=2) + "\n")
        for f in src.iterdir():
            if f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", index.name):
                shutil.copyfile(f, work / f.name)
        shutil.copytree(work, dst)
        print(f"{name}: kept {kept} tensors, dropped {dropped} audio tensors")


def gpu_peak():
    peak, stop = [0], threading.Event()

    def watch():
        while not stop.wait(2):
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                peak[0] = max(peak[0], int(r.stdout.split()[0]))

    threading.Thread(target=watch, daemon=True).start()
    return peak, stop


def halo_config(run, out_dir, model, **changes):
    """The YAML Halo reads (JSON is YAML). dataset cannot be set on the command line."""
    from template import prepare

    r = RUNS[run_of(run)]
    data = paths(run)["data"]
    if not Path(data).exists():
        raise SystemExit(f"{data} is not in the bucket: train/hf.py push-data")
    print("data sha256", sha256(data), flush=True)
    base = dict(model_name_or_path=model, output_dir=out_dir, dataset=[data])
    if r.get("method") == "embedding":
        return "embedding", {**base, **r["config"], **changes}
    template, prefix = prepare(Path(model, "chat_template.jinja").read_text(encoding="utf-8"))
    tpl = LOCAL / "train_template.jinja"
    tpl.write_text(template, encoding="utf-8")
    return "sft", {**base, **CONFIG, "chat_template": str(tpl), "assistant_message_template": prefix,
                   **r["config"], **changes}


def train_run(run, **changes):
    out_dir = paths(run)["out"]
    if Path(out_dir).exists() and any(Path(out_dir).iterdir()):
        raise SystemExit(f"{out_dir} is not empty: name another run or remove it")
    model = local_copy(model_dir(run))
    method, cfg = halo_config(run, out_dir, model, **changes)
    cfg_path = LOCAL / f"{run}.yaml"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("run", run, method, {k: cfg.get(k) for k in ("lora_target_modules", "learning_rate",
                                                         "num_train_epochs", "max_steps")}, flush=True)
    peak, stop = gpu_peak()
    t = time.time()
    code = subprocess.run(["halo", "launch", method, str(cfg_path)], cwd="/workspace").returncode
    stop.set()
    saved = sorted(str(p.relative_to(out_dir)) for p in Path(out_dir).rglob("*.safetensors"))
    print(f"exit {code} after {(time.time() - t) / 60:.1f} minutes, peak GPU memory {peak[0]} MiB",
          "\nsaved:", saved, flush=True)
    return code or (0 if saved else 1)


def check(a):
    return train_run(f"{run_of(a.run)}-check", max_steps=a.steps, warmup_steps=1, logging_steps=1,
                     save_strategy="steps", save_steps=a.steps)


def merge_run(run, step=0):
    out_dir, merged = paths(run)["out"], paths(run)["merged"]
    found = [p.parent for p in Path(out_dir).rglob("adapter_model.safetensors")]
    if not found:
        raise SystemExit(f"no adapter under {out_dir}")

    def step_of(d):
        return int(d.name.split("-")[1]) if d.name.startswith("checkpoint-") else float("inf")

    adapter = Path(out_dir, f"checkpoint-{step}") if step else max(found, key=step_of)
    if step:
        merged = f"{merged}-step{step}"
    if Path(merged).exists():
        raise SystemExit(f"{merged} exists")
    work = LOCAL / "merged" / Path(merged).name
    # The adapter names its base by the path training read it from: the local copy.
    base = json.loads(Path(adapter, "adapter_config.json").read_text())["base_model_name_or_path"]
    if local_copy(model_dir(run)) != base:
        print(f"warning: {adapter} names its base {base}, not the local copy", flush=True)
    print("merging", adapter, flush=True)
    subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", f"--adapter_dir={adapter}",
                    f"--output_dir={work}", "--streaming"], cwd="/workspace", check=True)
    # Serve the merged model under the base's files; the training template is for training only.
    for name in ("chat_template.jinja", "generation_config.json", "processor_config.json", "tokenizer.json",
                 "tokenizer_config.json"):
        if Path(model_dir(run), name).exists():
            shutil.copyfile(Path(model_dir(run), name), work / name)
    shutil.copytree(work, merged)
    print(merged, sorted(p.name for p in Path(merged).iterdir()))


def train(a):
    code = train_run(a.run, max_steps=-1)
    if code == 0 and RUNS[a.run].get("method") != "embedding":
        merge_run(a.run)
    return code


def merge(a):
    merge_run(a.run, a.step)


def decide(a):
    """Read the option letters' log-probabilities, as LiteRT-LM's Decision API does.

    Each row's user turn is rendered with the model's chat template (thinking
    off), the model turn is opened with 'Answer:' (LlmDecisionEngine's
    assistant prefix for Gemma 4), and the next token's log-probabilities of
    ' A', ' B', ... are read; letters below the top 20 count as -inf.
    """
    from vllm import LLM, SamplingParams

    rows = json.loads(Path(ROOT, "rows", f"{a.rows}.json").read_text(encoding="utf-8"))
    t0 = time.time()
    llm = LLM(model=local_copy(a.model_dir), dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0}, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) + "Answer:"
               for r in rows]
    letter = {}
    for r in rows:
        for l in r["labels"]:
            if l not in letter:
                ids = tok.encode(" " + l, add_special_tokens=False)
                if len(ids) != 1:
                    raise SystemExit(f"' {l}' is {len(ids)} tokens")
                letter[l] = ids[0]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))
    res = [{"id": r["id"], "logprobs": [(lp[letter[l]].logprob if letter[l] in lp else float("-inf"))
                                        for l in r["labels"]]}
           for r, o in zip(rows, outs) for lp in [o.outputs[0].logprobs[0]]]
    out = Path(ROOT, "preds", f"{a.rows}.{a.name}.decide.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": res, "load_s": round(time.time() - t0, 1), "model_dir": a.model_dir,
                               "first_prompt": prompts[0]}, ensure_ascii=False), encoding="utf-8")
    print(out, len(res), "rows", flush=True)


def predict(a):
    """Greedy answers with thinking off, as the scorer asks; --seed fixes vLLM's."""
    import vllm
    from vllm import LLM, SamplingParams

    rows = json.loads(Path(ROOT, "rows", a.rows).read_text(encoding="utf-8"))
    t0 = time.time()
    llm = LLM(model=local_copy(a.model_dir), dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0}, seed=a.seed)
    t1 = time.time()
    outs = llm.chat([[{"role": "user", "content": r["user"]}] for r in rows],
                    [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], seed=a.seed) for r in rows],
                    chat_template_kwargs={"enable_thinking": False})
    res = {"rows": [{"id": r["id"], "output": o.outputs[0].text, "finish": o.outputs[0].finish_reason,
                     "tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)],
           "first_prompt": outs[0].prompt, "vllm": vllm.__version__, "model_dir": a.model_dir, "seed": a.seed,
           "load_s": round(t1 - t0, 1), "generate_s": round(time.time() - t1, 1),
           "prompt_tokens": sum(len(o.prompt_token_ids) for o in outs)}
    out = Path(ROOT, "preds", f"{a.rows}.{a.name}.predict.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(out, len(rows), "rows", flush=True)


def embed_search(a, top=200):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    def read(name):
        return [json.loads(l) for l in Path(ROOT, "rows", name).read_text(encoding="utf-8").splitlines()]

    queries = read(a.rows)
    model = SentenceTransformer(local_copy(a.model_dir), device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    t = time.time()
    qv = model.encode([QUERY + q["query_text"] for q in queries], batch_size=512, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    if a.vectors or a.vectors_only:
        out = Path(ROOT, "preds", f"{a.rows}.{a.name}.npy")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            np.save(f, qv.astype(np.float16))
        print(out, qv.shape, flush=True)
        if a.vectors_only:
            return
    labels = read("m1-labels.jsonl")
    lv = model.encode([DOCUMENT + r["label"] for r in labels], batch_size=512, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    print(f"embedded {len(labels)} labels and {len(queries)} queries in {time.time() - t:.0f} s", flush=True)
    res = []
    for kind in sorted({q["kind"] for q in queries}):
        idx = np.array([i for i, r in enumerate(labels) if r["kind"] == kind])
        sub = torch.from_numpy(lv[idx]).cuda()
        kq = [i for i, q in enumerate(queries) if q["kind"] == kind]
        for b in range(0, len(kq), 512):
            part = kq[b:b + 512]
            sims = torch.from_numpy(qv[part]).cuda() @ sub.T
            s, j = sims.topk(top, dim=1)
            for r, qi in enumerate(part):
                res.append({"query_id": queries[qi]["query_id"],
                            "hits": [[int(idx[x]), round(float(y), 5)] for x, y in zip(j[r].tolist(), s[r].tolist())]})
    out = Path(ROOT, "preds", f"{a.rows}.{a.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model_dir": a.model_dir, "top": top, "rows": res}), encoding="utf-8")
    print(out, len(res), "queries", flush=True)


STAGES = {"fetch": fetch, "strip-audio": strip_audio, "check": check, "train": train, "merge": merge,
          "decide": decide, "predict": predict, "embed-search": embed_search}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--run", default="e2b-stage-a")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--rows", default="")
    p.add_argument("--model-dir", default="")
    p.add_argument("--name", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vectors", action="store_true")
    p.add_argument("--vectors-only", action="store_true")
    a = p.parse_args(argv)
    run_of(a.run)
    local_env()
    sys.exit(STAGES[a.stage](a) or 0)


if __name__ == "__main__":
    main()
