"""The generated layer's model work on Modal (decision 0120): the model fetch, the generator, the description check, the eval gate.

    uvx modal run train/layer_modal.py --stage fetch --model gemma      a generator to the Volume (CPU, once each)
    uvx modal run train/layer_modal.py --stage fetch --model qwen
    uvx modal run --detach train/layer_modal.py --stage generate --run bakeoff-1 --model gemma
    uvx modal run train/layer_modal.py --stage generate --run bakeoff-1 --model gemma --fetch   if the client gave up
    uvx modal run train/layer_modal.py --stage describe --run bakeoff-1.gemma
    uvx modal run train/layer_modal.py --stage generate --run bakeoff-1.gemma --model qwen \
        --requests verify.requests.jsonl --tag .verify             the self-check by the other family
    uvx modal run train/layer_modal.py --stage gate --run thin-1.gemma  the eval gate's search (layer.gate)
    uvx modal run train/layer_modal.py --stage nearest --run br-occ-1.gemma  the open dataset's vector check (brdata)

generate: one request per concept (out/layer/<run>/requests.jsonl, from
layer.sample: public ESCO text only, no code, no probe phrase), answered by a
generator at a pinned revision with vLLM on one H100, greedy, thinking off, the
answer held to the request's JSON schema (which allows only the concept's own
URI). The generators (Apache-2.0, ungated; decision 0120 ruling 1's bake-off):
Gemma 4 26B-A4B (the default) and Qwen3 32B (the other family). The answers
come back to out/layer/<run>.<model>/raw.jsonl.

describe: the stock EmbeddingGemma 2 (the Volume's frozen copy, its revision
recorded) embeds each label to check with the engine's query prompt and each
concept's ESCO description with the document prompt, and returns the label's
cosine with its own concept's description and with each neighbour's
(out/layer/<run>/describe.in.jsonl from layer.checks, back as describe.json).
Not the retriever's nearest label: a label is compared with what its concept
says it is.

gate: the same embedder, the same prompts, M1's search (train/embed_modal.py):
each query's 200 nearest base labels and 400 nearest generated labels of its
kind (out/layer/<run>/gate.in.json from layer.gate, back as gate.json).

nearest: the same embedder and prompts; each label of the open Brazilian dataset (decision 0132, brdata.build)
against every concept of its kind: its own description's cosine and rank, the nearest other description, the
nearest other concept's label (out/layer/<run>/nearest.in.json, back as nearest.json).

Priced and approved one run at a time (decision 0120). No token, no retries.
"""
import json
import os
import time
from pathlib import Path

import modal

MNT = "/mnt/halo"
GENERATORS = {
    "gemma": {"repo": "google/gemma-4-26B-A4B-it", "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
              "dir": f"{MNT}/models/gemma-4-26b-a4b-it", "max_model_len": 6144, "mm": True},
    "qwen": {"repo": "Qwen/Qwen3-32B", "revision": "9216db5781bf21249d130ec9da846c4624c16137",
             "dir": f"{MNT}/models/qwen3-32b", "max_model_len": 4096, "mm": False},
}
EMBEDDER_DIR = f"{MNT}/models/embeddinggemma-2"
VLLM = "vllm==0.32.0"
QUERY = "task: search result | query: "
DOCUMENT = "title: none | text: "
OUT = Path(os.environ.get("HALO_OUT", Path(__file__).resolve().parent.parent / "out"))

app = modal.App("halo-layer")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(VLLM)
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
embed_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands("python -c 'import sentence_transformers' || pip install sentence-transformers")
)


@app.function(image=modal.Image.debian_slim().pip_install("huggingface_hub[hf_xet]>=0.34"),
              volumes={MNT: volume}, cpu=4, memory=8192, timeout=2 * 3600, retries=0)
def fetch_model(name: str) -> str:
    """Download a generator at its pinned revision to the Volume (the weights are public, no token)."""
    from huggingface_hub import snapshot_download

    g = GENERATORS[name]
    if Path(g["dir"], "REVISION").exists():
        return f"{g['dir']} is already on the Volume"
    snapshot_download(g["repo"], revision=g["revision"], local_dir=g["dir"])
    Path(g["dir"], "REVISION").write_text(g["revision"] + "\n")
    volume.commit()
    return f"{g['repo']} {g['revision']}"


def _structured(schema):
    """The request's JSON schema as vLLM's structured-output parameter (its name moved across releases)."""
    try:
        from vllm.sampling_params import StructuredOutputsParams

        return {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams

        return {"guided_decoding": GuidedDecodingParams(json=schema)}


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume},
              timeout=3 * 3600, retries=0, max_containers=1)
def generate(run: str, name: str, requests: str = "requests.jsonl", tag: str = "") -> dict:
    import vllm
    from vllm import LLM, SamplingParams

    g = GENERATORS[name]
    if Path(g["dir"], "REVISION").read_text().strip() != g["revision"]:
        raise RuntimeError("the Volume's generator is not the pinned revision")
    rows = [json.loads(l) for l in Path(MNT, "layer", run, requests).read_text(encoding="utf-8").splitlines()]
    t0 = time.time()
    extra = {"limit_mm_per_prompt": {"image": 0, "audio": 0, "video": 0}} if g["mm"] else {}
    llm = LLM(model=g["dir"], dtype="bfloat16", max_model_len=g["max_model_len"], gpu_memory_utilization=0.92,
              seed=0, **extra)
    t1 = time.time()
    outs = llm.chat(
        [[{"role": "user", "content": r["user"]}] for r in rows],
        [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], seed=0, **_structured(r["schema"])) for r in rows],
        chat_template_kwargs={"enable_thinking": False},
    )
    res = {
        "rows": [{"id": r["id"], "output": o.outputs[0].text, "finish": o.outputs[0].finish_reason,
                  "tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)],
        "vllm": vllm.__version__,
        "model": g["repo"],
        "revision": g["revision"],
        "load_s": round(t1 - t0, 1),
        "generate_s": round(time.time() - t1, 1),
        "prompt_tokens": sum(len(o.prompt_token_ids) for o in outs),
        "output_tokens": sum(len(o.outputs[0].token_ids) for o in outs),
        "first_prompt": outs[0].prompt,
    }
    path = Path(MNT, "layer", run, f"raw.{name}{tag}.json")
    path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {k: v for k, v in res.items() if k not in ("rows", "first_prompt")}


@app.function(image=embed_image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume},
              timeout=30 * 60, retries=0, max_containers=1)
def describe(run: str) -> dict:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    data = json.loads(Path(MNT, "layer", run, "describe.in.json").read_text(encoding="utf-8"))
    # [{id, text, lang, concept}], {"uri|lang": description}, {uri: [neighbour uris]}
    labels, docs, nb = data["labels"], data["descriptions"], data["neighbours"]
    keys = sorted(docs)
    model = SentenceTransformer(EMBEDDER_DIR, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    enc = dict(batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    t = time.time()
    lv = model.encode([QUERY + x["text"] for x in labels], **enc).astype(np.float32)
    dv = model.encode([DOCUMENT + docs[k] for k in keys], **enc).astype(np.float32)
    at = {k: i for i, k in enumerate(keys)}
    rows = []
    for x, v in zip(labels, lv):
        own = float(v @ dv[at[f"{x['concept']}|{x['lang']}"]])
        near = [f"{n}|{x['lang']}" for n in nb[x["concept"]]]
        others = {k: round(float(v @ dv[at[k]]), 5) for k in near if k in at}
        rows.append({"id": x["id"], "own": round(own, 5), "others": others})
    rev = Path(EMBEDDER_DIR, "REVISION")
    out = {"rows": rows, "embedder": EMBEDDER_DIR, "revision": rev.read_text().strip() if rev.exists() else "",
           "seconds": round(time.time() - t, 1)}
    Path(MNT, "layer", run, "describe.json").write_text(json.dumps(out), encoding="utf-8")
    volume.commit()
    return {"rows": len(rows), "descriptions": len(keys), "seconds": out["seconds"], "revision": out["revision"]}


@app.function(image=embed_image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume},
              timeout=30 * 60, retries=0, max_containers=1)
def gate(run: str) -> dict:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    data = json.loads(Path(MNT, "layer", run, "gate.in.json").read_text(encoding="utf-8"))
    qs, base, layer, top = data["queries"], data["base"], data["layer"], data["top"]
    model = SentenceTransformer(EMBEDDER_DIR, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    enc = dict(batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    t = time.time()
    qv = model.encode([QUERY + q["text"] for q in qs], **enc).astype(np.float32)
    vecs = {"base": model.encode([DOCUMENT + r["text"] for r in base], **enc).astype(np.float32),
            "layer": model.encode([DOCUMENT + r["text"] for r in layer], **enc).astype(np.float32)}
    rows = [{} for _ in qs]
    for kind in sorted({q["kind"] for q in qs}):
        kq = [i for i, q in enumerate(qs) if q["kind"] == kind]
        for side, labels in (("base", base), ("layer", layer)):
            idx = np.array([i for i, r in enumerate(labels) if r["kind"] == kind])
            sub = torch.from_numpy(vecs[side][idx]).cuda()
            k = min(top[side], len(idx))
            for b in range(0, len(kq), 512):
                part = kq[b : b + 512]
                s, j = (torch.from_numpy(qv[part]).cuda() @ sub.T).topk(k, dim=1)
                for r, qi in enumerate(part):
                    rows[qi][side] = [[int(idx[x]), round(float(y), 5)] for x, y in zip(j[r].tolist(), s[r].tolist())]
    rev = Path(EMBEDDER_DIR, "REVISION")
    out = {"rows": rows, "revision": rev.read_text().strip() if rev.exists() else "", "seconds": round(time.time() - t, 1)}
    Path(MNT, "layer", run, "gate.json").write_text(json.dumps(out), encoding="utf-8")
    volume.commit()
    return {"queries": len(rows), "seconds": out["seconds"], "revision": out["revision"]}


@app.function(image=embed_image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume},
              timeout=30 * 60, retries=0, max_containers=1)
def nearest(run: str) -> dict:
    """The open dataset's vector check (decision 0132, brdata/build.py): each label against every concept of its kind.

    Per label: its cosine with its own concept's description, how many of the kind's descriptions are nearer, the
    nearest other concept's description, and the nearest label of another concept in the index (ESCO's own
    labels in the label's language). Query prompt for the label, document prompt for descriptions and index.
    """
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    data = json.loads(Path(MNT, "layer", run, "nearest.in.json").read_text(encoding="utf-8"))
    # labels [{id, text, concept, kind}], descriptions {kind: {uri: text}}, index [{text, concept, kind}]
    labels, descs, index = data["labels"], data["descriptions"], data["index"]
    model = SentenceTransformer(EMBEDDER_DIR, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    enc = dict(batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    t = time.time()
    rows = [None] * len(labels)
    for kind in sorted(descs):
        uris = sorted(descs[kind])
        at = {u: i for i, u in enumerate(uris)}
        li = [i for i, x in enumerate(labels) if x["kind"] == kind]
        ix = [r for r in index if r["kind"] == kind]
        if not li:
            continue
        lv = torch.from_numpy(model.encode([QUERY + labels[i]["text"] for i in li], **enc).astype(np.float32)).cuda()
        dv = torch.from_numpy(model.encode([DOCUMENT + descs[kind][u] for u in uris], **enc).astype(np.float32)).cuda()
        iv = torch.from_numpy(model.encode([DOCUMENT + r["text"] for r in ix], **enc).astype(np.float32)).cuda()
        owner = torch.tensor([at.get(r["concept"], -1) for r in ix]).cuda()
        for b in range(0, len(li), 1024):
            part = li[b : b + 1024]
            own_i = torch.tensor([at[labels[i]["concept"]] for i in part]).cuda()
            sd = lv[b : b + len(part)] @ dv.T
            own = sd.gather(1, own_i[:, None])[:, 0]
            rank = (sd > own[:, None]).sum(1)
            sd.scatter_(1, own_i[:, None], -2.0)
            od, oj = sd.max(1)
            si = lv[b : b + len(part)] @ iv.T
            si[owner[None, :] == own_i[:, None]] = -2.0
            ol, ok = si.max(1)
            for r, i in enumerate(part):
                rows[i] = {"id": labels[i]["id"], "own": round(float(own[r]), 5), "rank": int(rank[r]),
                           "other_desc": [uris[int(oj[r])], round(float(od[r]), 5)],
                           "other_label": [ix[int(ok[r])]["concept"], round(float(ol[r]), 5), int(ok[r])]}
    rev = Path(EMBEDDER_DIR, "REVISION")
    out = {"rows": [r for r in rows if r], "revision": rev.read_text().strip() if rev.exists() else "",
           "seconds": round(time.time() - t, 1)}
    Path(MNT, "layer", run, "nearest.json").write_text(json.dumps(out), encoding="utf-8")
    volume.commit()
    return {"rows": len(out["rows"]), "seconds": out["seconds"], "revision": out["revision"]}


def _upload(run, name):
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(OUT / "layer" / run / name), f"layer/{run}/{name}")


def _download(run, name):
    return b"".join(volume.read_file(f"layer/{run}/{name}"))


@app.local_entrypoint()
def main(stage: str, run: str = "", model: str = "gemma", fetch: bool = False, requests: str = "requests.jsonl",
         tag: str = "") -> None:
    folder = OUT / "layer" / run
    if stage == "fetch":
        print(fetch_model.remote(model))
    elif stage == "generate":
        out = OUT / "layer" / f"{run}.{model}{tag}"
        out.mkdir(parents=True, exist_ok=True)
        if not fetch:
            _upload(run, requests)
            call = generate.spawn(run, model, requests, tag)
            print(f"call {call.object_id}; the answers are saved to layer/{run}/raw.{model}{tag}.json", flush=True)
            for attempt in range(240):
                try:
                    print(json.dumps(call.get(timeout=60), indent=1), flush=True)
                    break
                except TimeoutError:
                    continue
                except Exception as e:  # a dropped connection: poll again
                    print(f"poll {attempt}: {type(e).__name__}: {e}", flush=True)
                    time.sleep(15)
            else:
                raise SystemExit("no result yet; run again with --fetch when the call has finished")
        res = json.loads(_download(run, f"raw.{model}{tag}.json"))
        with open(out / "raw.jsonl", "w", encoding="utf-8") as f:
            for r in res.pop("rows"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / "raw.meta.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        print(out / "raw.jsonl")
    elif stage == "describe":
        _upload(run, "describe.in.json")
        print(json.dumps(describe.remote(run), indent=1))
        (folder / "describe.json").write_bytes(_download(run, "describe.json"))
        print(folder / "describe.json")
    elif stage == "nearest":
        _upload(run, "nearest.in.json")
        print(json.dumps(nearest.remote(run), indent=1))
        (folder / "nearest.json").write_bytes(_download(run, "nearest.json"))
        print(folder / "nearest.json")
    elif stage == "gate":
        _upload(run, "gate.in.json")
        print(json.dumps(gate.remote(run), indent=1))
        (folder / "gate.json").write_bytes(_download(run, "gate.json"))
        print(folder / "gate.json")
    else:
        raise SystemExit("--stage fetch | generate | describe | nearest | gate")
