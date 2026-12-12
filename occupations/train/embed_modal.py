"""M1's embed-search on Modal (one H100): the nearest registry labels of each snap query.

    uvx modal run train/embed_modal.py --side dev --name stock --model-dir /mnt/halo/models/embeddinggemma-2
    uvx modal run train/embed_modal.py --side dev --name eg2-m1 --model-dir /mnt/halo/checkpoints/eg2-m1/checkpoint-664
    ../.venv/bin/python -m m1.recall --halo out/m1/halo --side dev --base out/m1/preds/dev.stock.json \
        --system out/m1/preds/dev.eg2-m1.json

The same search as train/job.py embed-search on Hugging Face Jobs: queries with
EmbeddingGemma 2's query prompt, labels with its document prompt, both
normalised, and each query's 200 nearest labels of its own kind. The eval files
(out/m1/halo/eval: the side's queries and the registry's labels, all public
ESCO and O*NET text) go to the Volume once, under m1/; the result comes back to
out/m1/preds/<side>.<name>.json for m1.recall. No token, no retries.
"""
import json
from pathlib import Path

import modal

MNT = "/mnt/halo"
QUERY = "task: search result | query: "
DOCUMENT = "title: none | text: "

app = modal.App("halo-embed")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands("python -c 'import sentence_transformers' || pip install sentence-transformers")
)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume}, timeout=30 * 60,
              retries=0, max_containers=1)
def embed_search(side: str, model_dir: str, name: str, top: int = 200) -> str:
    import time

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    def read(rel):
        return [json.loads(l) for l in Path(MNT, "m1", rel).read_text(encoding="utf-8").splitlines()]

    queries, labels = read(f"queries.{side}.jsonl"), read("labels.jsonl")
    model = SentenceTransformer(model_dir, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    t = time.time()
    enc = dict(batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    qv = model.encode([QUERY + q["query_text"] for q in queries], **enc).astype(np.float32)
    lv = model.encode([DOCUMENT + r["label"] for r in labels], **enc).astype(np.float32)
    print(f"embedded {len(labels)} labels and {len(queries)} queries in {time.time() - t:.0f} s", flush=True)
    res = []
    for kind in sorted({q["kind"] for q in queries}):
        idx = np.array([i for i, r in enumerate(labels) if r["kind"] == kind])
        sub = torch.from_numpy(lv[idx]).cuda()
        kq = [i for i, q in enumerate(queries) if q["kind"] == kind]
        for b in range(0, len(kq), 512):
            part = kq[b : b + 512]
            s, j = (torch.from_numpy(qv[part]).cuda() @ sub.T).topk(top, dim=1)
            for r, qi in enumerate(part):
                res.append({"query_id": queries[qi]["query_id"],
                            "hits": [[int(idx[x]), round(float(y), 5)] for x, y in zip(j[r].tolist(), s[r].tolist())]})
    out = Path(MNT, "m1", "preds", f"{side}.{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model_dir": model_dir, "top": top, "rows": res}), encoding="utf-8")
    volume.commit()
    return str(out.relative_to(MNT))


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume}, timeout=30 * 60,
              retries=0, max_containers=1)
def embed_labels(model_dir: str, name: str) -> str:
    """Every label of m1/labels.jsonl with the document prompt, unit vectors in float16, in the file's order."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    labels = [json.loads(l) for l in Path(MNT, "m1", "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(model_dir, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    lv = model.encode([DOCUMENT + r["label"] for r in labels], batch_size=512, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    out = Path(MNT, "m1", "vectors", f"labels.{name}.f16.npy")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        np.save(f, lv)
    volume.commit()
    return f"{out.relative_to(MNT)} {lv.shape}"


@app.local_entrypoint()
def main(side: str, name: str, model_dir: str, halo: str = "out/m1/halo") -> None:
    try:
        have = {e.path for e in volume.listdir("m1")}
    except Exception:  # no m1/ yet
        have = set()
    with volume.batch_upload(force=False) as batch:
        for rel in ("labels.jsonl", f"queries.{side}.jsonl"):
            if f"m1/{rel}" not in have:
                batch.put_file(str(Path(halo, "eval", rel)), f"m1/{rel}")
    remote = embed_search.remote(side, model_dir, name)
    data = b"".join(volume.read_file(remote))
    local = Path("out/m1/preds", f"{side}.{name}.json")
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(data)
    print(local, len(json.loads(data)["rows"]), "queries")
