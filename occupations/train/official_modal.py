"""Score the retriever, System One and its untuned base on job titles from official national classifications.

    uvx modal run train/official_modal.py --titles out/official/titles.jsonl

titles.jsonl: one title per line, {"id", "title", "lang" (es | pt), "isco08" (4 digits), "source", "code"},
built by official/build.py. On one H100 in Halo's hopper-1.3.0 image, nothing installed: the retriever
(the Volume's eg2-m1 checkpoint, the one on the Hub) embeds each title with its query prompt and takes
the five closest ESCO occupations from the demo's label vectors, exactly as the demo does; System One
and the base then read the demo's snap question with reproduce.py's reader. A pick is right when its
ESCO occupation is in the title's ISCO-08 unit group (official/snap.py). Writes out/official/ here:
answers.jsonl (per title) and report.json (counts).
"""
import json
from pathlib import Path

import modal

MNT = "/mnt/halo"
HERE = Path(__file__).resolve().parent.parent
TAG = "hopper-1.3.0"
OURS = f"{MNT}/merged/e2b-stage-b-text"
BASE = ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37")
RETRIEVER = f"{MNT}/checkpoints/eg2-m1/checkpoint-664"
DEMO = f"{MNT}/m1/demo"
QUERY = "task: search result | query: "
app = modal.App("halo-official")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{TAG}")
    .entrypoint([])
    .add_local_file(HERE / "reproduce.py", "/app/reproduce.py")
    .add_local_file(HERE / "train" / "decide.py", "/app/train/decide.py")
    .add_local_file(HERE / "official" / "__init__.py", "/app/official/__init__.py")
    .add_local_file(HERE / "official" / "snap.py", "/app/official/snap.py")
)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume}, timeout=40 * 60,
              retries=0, max_containers=1)
def score(titles: list, isco_of: dict) -> dict:
    import sys
    import time

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    sys.path.insert(0, "/app")
    import reproduce
    from official.snap import fold, snap_row, summary, verdicts

    t0 = time.time()
    labels = [json.loads(l) for l in open(f"{DEMO}/labels.jsonl", encoding="utf-8")]
    concepts = {r["concept"]: r for r in map(json.loads, open(f"{DEMO}/concepts.jsonl", encoding="utf-8"))}
    vectors = np.load(f"{DEMO}/labels.eg2-m1.f16.npy").astype(np.float32)
    occ = np.array([i for i, r in enumerate(labels) if r["kind"] == "occupation"])
    m = SentenceTransformer(RETRIEVER, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16})
    q = m.encode([QUERY + t["title"] for t in titles], batch_size=256, normalize_embeddings=True,
                 convert_to_numpy=True).astype(np.float32)
    del m
    sims = q @ vectors[occ].T
    rows = []
    for k, t in enumerate(titles):
        seen, found = set(), []
        for j in np.argsort(-sims[k])[:200]:
            c = labels[occ[j]]["concept"]
            if c not in seen:
                seen.add(c)
                found.append(c)
            if len(found) == 5:
                break
        rows.append(snap_row(t, found, concepts))
    exact_labels = {fold(r["label"]) for r in labels if r["kind"] == "occupation"}
    exact = {t["id"] for t in titles if fold(t["title"]) in exact_labels}
    retrieve_s = round(time.time() - t0, 1)
    answers, seconds = {}, {}
    for name, (model, revision) in (("untuned", BASE), ("system-one", (OURS, None))):
        t = time.time()
        answers[name] = reproduce.read_transformers(model, revision, rows)
        seconds[name] = round(time.time() - t, 1)
    by_model = {n: verdicts(rows, a, titles, isco_of) for n, a in answers.items()}
    return {"report": summary(titles, by_model, exact), "image": TAG, "retrieve_seconds": retrieve_s,
            "read_seconds": seconds, "exact": sorted(exact),
            "answers": {n: {i: {"logprobs": answers[n][i], **by_model[n][i]} for i in answers[n]} for n in answers},
            "options": {r["id"]: r["options"] for r in rows}}


@app.local_entrypoint()
def main(titles: str = "out/official/titles.jsonl") -> None:
    import csv
    import sys

    sys.path.insert(0, str(HERE))
    from lib.paths import esco_csv

    rows = [json.loads(l) for l in open(titles, encoding="utf-8") if l.strip()]
    with open(esco_csv("occupations", "en"), encoding="utf-8") as f:
        isco_of = {r["conceptUri"]: r["iscoGroup"] for r in csv.DictReader(f)}
    groups = set(isco_of.values())
    kept = [t for t in rows if t["isco08"] in groups]
    print(f"{len(rows) - len(kept)} titles left out: their ISCO-08 unit group holds no ESCO occupation")
    rows = kept
    res = score.remote(rows, isco_of)
    out = Path(titles).parent
    with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
        for t in rows:
            f.write(json.dumps({"id": t["id"], "exact": t["id"] in set(res["exact"]), "options": res["options"][t["id"]],
                                **{n: res["answers"][n][t["id"]] for n in res["answers"]}}, ensure_ascii=False) + "\n")
    report = {k: res[k] for k in ("image", "retrieve_seconds", "read_seconds", "report")}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
