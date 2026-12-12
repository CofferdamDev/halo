"""Answer an eval set on Modal (vLLM, one H100): the untuned model, or --model-dir.

    uvx modal run train/predict_modal.py --eval out/eval/dev.jsonl --out out/preds/base.dev.jsonl
    uvx modal run train/predict_modal.py --eval ... --out ... --limit 20    a first look

The call runs spawned and saves its result to the Volume (preds/<out stem>.json);
the client polls it and reconnects when the connection drops. Run with
`modal run --detach` so the app outlives a dropped client, and if the client
gives up, write the files from the saved result with the same flags plus --fetch.
The rows reach the Volume first, compressed and in 6 KiB parts: a spawn sends
larger arguments through blob storage, and large uploads from some networks stall.

Then, on the Mac:

    python3 -m score.run --eval out/eval/dev.jsonl --pred out/preds/base.dev.jsonl --out out/preds/base.dev.report.json

Only each row's id, its user message and the token ceiling of its task leave
the Mac, never the gold answer. Thinking is off, as the scorer asks: the chat
template then opens the answer with an empty thought channel. Decoding is
greedy. Without --model-dir the model is the pinned revision
train/smoke_modal.py put on the Volume; a tuned one is the folder
train/sft_modal.py merged, under the same chat template. No token, no retries, capped at 30 minutes.

vLLM answers greedily but not bit for bit the same on every run: batching
changes bf16 rounding. The file beside --out (<out>.meta.json) records what was run.
"""
import hashlib
import json
from pathlib import Path

import modal

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MNT = "/mnt/halo"
MODEL_DIR = f"{MNT}/models/gemma-4-26b-a4b-it"
# The vLLM release of Halo 1.3.0's and 1.3.1's own server image, which Modal's client cannot start in.
VLLM = "vllm==0.32.0"

app = modal.App("halo-predict")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# FlashInfer's sampler is compiled at startup with nvcc, which this image lacks; greedy
# decoding does not use it.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(VLLM)
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={MNT: volume},
    timeout=30 * 60,
    retries=0,
    max_containers=1,
)
def predict(rows: list, seed: int, model_dir: str, save_as: str = "") -> dict:
    import time

    if isinstance(rows, str):  # a path staged on the volume by stage_rows
        rows = json.loads(Path(rows).read_text(encoding="utf-8"))

    import vllm
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
        seed=seed,
    )
    t1 = time.time()
    outs = llm.chat(
        [[{"role": "user", "content": r["user"]}] for r in rows],
        [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], seed=seed) for r in rows],
        chat_template_kwargs={"enable_thinking": False},
    )
    res = {
        "rows": [
            {
                "id": r["id"],
                "output": o.outputs[0].text,
                "finish": o.outputs[0].finish_reason,
                "tokens": len(o.outputs[0].token_ids),
            }
            for r, o in zip(rows, outs)
        ],
        "first_prompt": outs[0].prompt,
        "first_prompt_tail": llm.get_tokenizer().decode(outs[0].prompt_token_ids[-12:]),
        "vllm": vllm.__version__,
        "load_s": round(t1 - t0, 1),
        "generate_s": round(time.time() - t1, 1),
        "prompt_tokens": sum(len(o.prompt_token_ids) for o in outs),
    }
    if save_as:
        # The client's connection can drop mid-call; the volume keeps the result.
        out = Path(MNT) / "preds" / f"{save_as}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        volume.commit()
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={MNT: volume},
    timeout=30 * 60,
    retries=0,
    max_containers=1,
)
def decide(rows: str, model_dir: str, save_as: str) -> dict:
    """Stage C: read the option letters' log-probabilities, as LiteRT-LM's Decision API does.

    Each row's user turn is rendered with the model's chat template (thinking
    off), the model turn is opened with 'Answer:' (LlmDecisionEngine's
    assistant prefix for Gemma 4), and the next token's log-probabilities of
    ' A', ' B', ... are read; letters below the top 20 count as -inf. `rows` is
    a staged path of [{"id", "user", "labels"}].
    """
    import time

    from vllm import LLM, SamplingParams

    rows = json.loads(Path(rows).read_text(encoding="utf-8"))
    t0 = time.time()
    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0}, seed=0)
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False) + "Answer:"
        for r in rows
    ]
    letter_ids = {}
    for r in rows:
        for l in r["labels"]:
            if l not in letter_ids:
                ids = tok.encode(" " + l, add_special_tokens=False)
                if len(ids) != 1:
                    raise RuntimeError(f"' {l}' is {len(ids)} tokens")
                letter_ids[l] = ids[0]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))
    res = []
    for r, o in zip(rows, outs):
        lp = o.outputs[0].logprobs[0]
        res.append({"id": r["id"], "logprobs": [
            (lp[letter_ids[l]].logprob if letter_ids[l] in lp else float("-inf")) for l in r["labels"]]})
    out = {"rows": res, "load_s": round(time.time() - t0, 1), "first_prompt": prompts[0]}
    path = Path(MNT) / "preds" / f"{save_as}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"rows": len(res)}


@app.function(volumes={MNT: volume}, timeout=120)
def stage_rows(name: str, chunk: bytes, part: int, parts: int) -> str:
    """Store the rows on the volume, so a spawned call carries only a path.

    A spawn uploads arguments over 8 KiB to blob storage, and large requests
    from some networks stall; the rows travel as zlib-compressed JSON in small
    parts, joined when the last one arrives.
    """
    import zlib

    folder = Path(MNT) / "preds" / f"{name}.rows"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{part:04d}").write_bytes(chunk)
    path = Path(MNT) / "preds" / f"{name}.rows.json"
    have = sorted(folder.iterdir())
    if len(have) == parts:
        path.write_bytes(zlib.decompress(b"".join(f.read_bytes() for f in have)))
    volume.commit()
    return str(path)


def _stage(name: str, rows: list, size: int = 6 * 1024) -> str:
    import zlib

    packed = zlib.compress(json.dumps(rows, ensure_ascii=False).encode("utf-8"), 9)
    chunks = [packed[i : i + size] for i in range(0, len(packed), size)]
    for i, c in enumerate(chunks):
        path = stage_rows.remote(name, c, i, len(chunks))
    return path


def _call(rows: list, seed: int, model_dir: str, save_as: str) -> dict:
    """Spawn the call and poll it, reconnecting when the connection drops.

    Run with `modal run --detach` so the app outlives a dropped client; the
    result is also saved to the volume under preds/<save_as>.json.
    """
    import time

    call = predict.spawn(_stage(save_as, rows), seed, model_dir, save_as)
    print(f"call {call.object_id}, saving to preds/{save_as}.json", flush=True)
    for attempt in range(60):
        try:
            return call.get(timeout=60)
        except TimeoutError:
            continue
        except Exception as e:  # dropped connection: wait and poll again
            print(f"poll {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(15)
    raise SystemExit(f"no result; fetch preds/{save_as}.json from the volume")


@app.local_entrypoint()
def main(
    eval: str, out: str, limit: int = 0, seed: int = 0, model_dir: str = MODEL_DIR, fetch: bool = False
) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from score.registry import MAX_NEW_TOKENS

    raw = Path(eval).read_bytes()
    rows = []
    for line in raw.decode("utf-8").splitlines():
        r = json.loads(line)
        assert r["messages"][0]["role"] == "user", r["id"]
        rows.append(
            {
                "id": r["id"],
                "user": r["messages"][0]["content"],
                "max_tokens": MAX_NEW_TOKENS[r["task"]],
            }
        )
    if limit:
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    if fetch:  # the call ran without this client: read its saved result
        res = json.loads(b"".join(volume.read_file(f"preds/{Path(out).stem}.json")))
        assert [r["id"] for r in res["rows"]] == [r["id"] for r in rows], "rows differ"
    else:
        res = _call(rows, seed, model_dir, Path(out).stem)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in res["rows"]:
            f.write(json.dumps({"id": r["id"], "output": r["output"]}, ensure_ascii=False) + "\n")
    meta = {k: v for k, v in res.items() if k != "rows"}
    meta.update(
        model=MODEL,
        revision=REVISION,
        model_dir=model_dir,
        image=VLLM,
        eval=eval,
        eval_sha256=hashlib.sha256(raw).hexdigest(),
        rows=len(res["rows"]),
        seed=seed,
        temperature=0.0,
        thinking=False,
        cut_off=sum(r["finish"] == "length" for r in res["rows"]),
        output_tokens=sum(r["tokens"] for r in res["rows"]),
    )
    Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
