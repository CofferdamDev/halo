"""Reproduce the test numbers of Cofferdam's Halo entry from the Hugging Face Hub, in one command.

    python3 reproduce.py score [--model google/gemma-4-E2B-it] [--seed 0]   one model: the eval_command
    python3 reproduce.py all                  System One and the retriever, test split
    python3 reproduce.py system-one [--split validation] [--engine vllm] [--limit 500]
    python3 reproduce.py retriever  [--split validation]

Runs as it is in Halo's training image (transformers, sentence-transformers,
huggingface_hub and numpy are there; nothing to install). Needs one GPU: in
Halo's hopper-1.3.0 image on one H100, score took 2.7 minutes per model from launch
to exit, 3.8 with the first download (2026-12-12). The retriever also runs on CPU, slowly. Everything comes from the Hub at pinned
revisions: the two fine-tuned models, their untuned bases, and the two datasets.
Results go to --out (default reproduce-out/): each model's answers, and report.json
(score.<seed>.json for score) with the tables.

System One: every question is rendered with the model's chat template (thinking off),
the assistant turn is opened with "Answer:", and the next token's log-probabilities of
" A", " B", ... are read, as LiteRT-LM's Decision API reads an on-device model. The
default engine, transformers, reads the full distribution and batches only questions
of the same token length, so no prompt is padded (left padding moved some answers;
--batch 1 reads one at a time). --engine vllm (pip install vllm==0.32.0; not in
Halo's training image) is faster, and letters outside its top 20 count as -inf.
score reports one model's accuracy per question type and over all questions, with a
95% interval resampling clusters; its last line starts with RESULT. all and
system-one report both System One and its untuned base, and the paired difference
with a 95% interval that resamples clusters (the concept, occupation, profile or code
a question is about). --seed seeds every resampled interval; the answers never depend
on it.

Retriever: queries are embedded with EmbeddingGemma 2's query prompt and the 229,645
labels with its document prompt; each query's 200 nearest labels of its kind are
ranked by concept (a concept scores its best label; the query's own label, up to case,
accents and punctuation, is left out). Reported: recall@1 and @5 for the fine-tuned
model and the stock one, paired, with a 95% interval resampling concepts.
"""
import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train.decide import TYPES, fit_t, metrics, paired  # noqa: E402  (standard library only)

SYSTEM_ONE = "cofferdamxyz/cofferdam-e2b-system-one"
SYSTEM_ONE_BASE = ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37")
RETRIEVER = "cofferdamxyz/cofferdam-embeddinggemma-2-occupations"
RETRIEVER_BASE = ("google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e")
SYSTEM_ONE_DATA = "cofferdamxyz/cofferdam-system-one-data"
RETRIEVAL_DATA = "cofferdamxyz/cofferdam-retrieval-data"
QUERY = "task: search result | query: "
DOCUMENT = "title: none | text: "
SPLIT_FILE = {"validation": "dev", "test": "test"}


def data_file(repo, name, data_dir):
    if data_dir:
        return Path(data_dir, name)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, f"data/{name}", repo_type="dataset"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- System One


def letter_ids(tok, labels):
    out = {}
    for l in labels:
        ids = tok.encode(" " + l, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"' {l}' is {len(ids)} tokens for this tokenizer")
        out[l] = ids[0]
    return out


def prompts_for(tok, rows):
    return [tok.apply_chat_template([{"role": "user", "content": r["messages"][0]["content"]}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) + "Answer:" for r in rows]


def read_vllm(model, revision, rows):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, revision=revision, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0}, seed=0)
    tok = llm.get_tokenizer()
    ids = letter_ids(tok, sorted({l for r in rows for l in r["labels"]}))
    outs = llm.generate(prompts_for(tok, rows), SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))
    res = {}
    for r, o in zip(rows, outs):
        lp = o.outputs[0].logprobs[0]
        res[r["id"]] = [lp[ids[l]].logprob if ids[l] in lp else float("-inf") for l in r["labels"]]
    del llm
    return res


def read_transformers(model, revision, rows, batch=0):
    """Full-distribution letter log-probabilities, batched only among prompts of the same token length.

    No prompt is ever padded, so a batch holds what one question at a time would read (left
    padding in a batch moved some answers, 2026-12-09); --batch 1 reads one question at a time.
    """
    import inspect

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        m = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16)
    except (ValueError, KeyError):  # the untuned base is Gemma 4's multimodal class
        from transformers import AutoModelForImageTextToText

        m = AutoModelForImageTextToText.from_pretrained(model, revision=revision, dtype=torch.bfloat16)
    m = m.to(device).eval()
    batch = batch or (64 if device == "cuda" else 4)
    keep = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(m.forward).parameters else {}
    letters = sorted({l for r in rows for l in r["labels"]})
    ids = letter_ids(tok, letters)
    cols = torch.tensor([ids[l] for l in letters], device=device)
    at = {l: i for i, l in enumerate(letters)}
    encoded = [tok(text, add_special_tokens=False)["input_ids"] for text in prompts_for(tok, rows)]
    by_len = {}
    for i, e in enumerate(encoded):
        by_len.setdefault(len(e), []).append(i)
    res = {}
    with torch.inference_mode():
        for _, idx in sorted(by_len.items()):
            for b in range(0, len(idx), batch):
                part = idx[b : b + batch]
                x = torch.tensor([encoded[i] for i in part], device=device)
                logits = m(input_ids=x, attention_mask=torch.ones_like(x), **keep).logits[:, -1].float()
                lp = torch.log_softmax(logits, dim=-1)[:, cols].tolist()
                for k, i in enumerate(part):
                    res[rows[i]["id"]] = [lp[k][at[l]] for l in rows[i]["labels"]]
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def load_system_one(a):
    split = SPLIT_FILE[a.split]
    rows = read_jsonl(data_file(SYSTEM_ONE_DATA, f"stage_b_{split}.jsonl", a.data_dir))
    cluster = {r["id"]: r["cluster"] for r in read_jsonl(
        data_file(SYSTEM_ONE_DATA, f"stage_b_clusters_{split}.jsonl", a.data_dir))}
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    return rows, cluster


def reader(a):
    if a.engine == "vllm":
        return read_vllm
    return lambda model, revision, rows: read_transformers(model, revision, rows, a.batch)


def correct(answers, rows):
    return [float(r["labels"][max(range(len(answers[r["id"]])), key=answers[r["id"]].__getitem__)] == r["correct_label"])
            for r in rows]


def score(a):
    """One model, every System One question type: the eval_command the judges run on the base and on ours."""
    rows, cluster = load_system_one(a)
    model = a.model or a.system_one
    revision = SYSTEM_ONE_BASE[1] if model == SYSTEM_ONE_BASE[0] else None
    print(f"Score: {model} on {len(rows)} {a.split} questions, engine {a.engine}, seed {a.seed}", flush=True)
    t = time.time()
    answers = reader(a)(model, revision, rows)
    seconds = round(time.time() - t, 1)
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model.strip("/")).strip("-")
    (a.out / f"score.{slug}.{a.split}.json").write_text(json.dumps(answers))
    report = {"model": model, "revision": revision, "split": a.split, "engine": a.engine, "seed": a.seed,
              "seconds": seconds, "types": {}}
    groups = [(t, sorted((r for r in rows if r["type"] == t), key=lambda r: r["id"])) for t in TYPES]
    groups.append(("all", sorted(rows, key=lambda r: r["id"])))
    print(f"\n{'question':20s} {'accuracy':>8s}  95% interval (resampling clusters, seed {a.seed})")
    for t, sub in groups:
        if not sub:
            continue
        ok = correct(answers, sub)
        iv = paired(ok, [0.0] * len(ok), [cluster[r["id"]] for r in sub], seed=a.seed)
        report["types"][t] = {"questions": len(sub), "accuracy": iv["diff"], "lo": iv["lo"], "hi": iv["hi"]}
        print(f"{t:20s} {iv['diff']:8.3f}  {iv['lo']:.3f} to {iv['hi']:.3f}, {len(sub)} questions")
    print(f"\nRESULT accuracy {report['types']['all']['accuracy']:.4f} ({model}, {a.split}, read in {seconds:.0f} s)")
    return report


def system_one(a):
    rows, cluster = load_system_one(a)
    print(f"System One: {len(rows)} {a.split} questions, engine {a.engine}", flush=True)
    read = reader(a)
    answers = {}
    for name, (model, revision) in (("untuned", (a.system_one_base, a.system_one_base_revision)),
                                    ("system-one", (a.system_one, None))):
        t = time.time()
        answers[name] = read(model, revision, rows)
        print(f"  {name}: {model} read in {time.time() - t:.0f} s", flush=True)
        (a.out / f"system-one.{name}.{a.split}.json").write_text(json.dumps(answers[name]))
    report = {}
    for t in TYPES:
        sub = sorted((r for r in rows if r["type"] == t), key=lambda r: r["id"])
        if not sub:
            continue
        entry = {"questions": len(sub)}
        ok = {}
        for name in answers:
            items = [(answers[name][r["id"]], r["labels"], r["correct_label"]) for r in sub]
            half = len(items) // 2
            tf = fit_t(items[:half]) if half else 1.0
            entry[name] = {"accuracy": round(metrics(items, 1.0)["accuracy"], 4), "fitted_t": tf,
                           "coverage_at_95": round(metrics(items[half:], tf)["coverage_at_95"], 4)}
            ok[name] = correct(answers[name], sub)
        entry["difference"] = paired(ok["system-one"], ok["untuned"], [cluster[r["id"]] for r in sub], seed=a.seed)
        report[t] = entry
    print(f"\n{'question':20s} {'untuned':>8s} {'System One':>11s}  difference (95% interval)")
    for t, e in report.items():
        d = e["difference"]
        print(f"{t:20s} {e['untuned']['accuracy']:8.3f} {e['system-one']['accuracy']:11.3f}  "
              f"{d['diff']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f}), {e['questions']} questions")
    return report


# ---------------------------------------------------------------- retriever


def fold(text):
    """Case, accents and punctuation folded: a query's own label is left out in this form."""
    chars = []
    for ch in unicodedata.normalize("NFKD", text):
        if ch.isascii():
            chars.append(ch)
        elif not unicodedata.combining(ch):
            chars.append("-")
    return re.sub(r"[^a-z0-9]+", "-", "".join(chars).lower()).strip("-")


def nearest(model, revision, queries, labels, top=200):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = SentenceTransformer(model, revision=revision, device=device,
                            model_kwargs={"torch_dtype": torch.bfloat16} if device == "cuda" else {})
    enc = dict(batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    qv = m.encode([QUERY + q["query_text"] for q in queries], **enc).astype(np.float32)
    lv = m.encode([DOCUMENT + r["label"] for r in labels], **enc).astype(np.float32)
    hits = {}
    for kind in sorted({q["kind"] for q in queries}):
        idx = np.array([i for i, r in enumerate(labels) if r["kind"] == kind])
        sub = torch.from_numpy(lv[idx]).to(device)
        kq = [i for i, q in enumerate(queries) if q["kind"] == kind]
        for b in range(0, len(kq), 512):
            part = kq[b : b + 512]
            _, j = (torch.from_numpy(qv[part]).to(device) @ sub.T).topk(top, dim=1)
            for r, qi in enumerate(part):
                hits[queries[qi]["query_id"]] = [int(idx[x]) for x in j[r].tolist()]
    return hits


def ranks(queries, labels, hits):
    out = {}
    for q in queries:
        own, seen, order = fold(q["query_text"]), set(), []
        for i in hits[q["query_id"]]:
            lab = labels[i]
            if lab["kind"] != q["kind"] or fold(lab["label"]) == own or lab["concept"] in seen:
                continue
            seen.add(lab["concept"])
            order.append(lab["concept"])
        out[q["query_id"]] = order.index(q["concept"]) if q["concept"] in order else None
    return out


def recall(r, k):
    return sum(v is not None and v < k for v in r.values()) / len(r)


def paired_recall(queries, a, b, k, n=2000, seed=0):
    groups = {}
    for q in queries:
        qid = q["query_id"]
        groups.setdefault(q["concept"], []).append((a[qid] is not None and a[qid] < k) - (b[qid] is not None and b[qid] < k))
    keys, rng, draws = list(groups), random.Random(seed), []
    for _ in range(n):
        pick = [groups[rng.choice(keys)] for _ in keys]
        draws.append(sum(map(sum, pick)) / sum(map(len, pick)))
    draws.sort()
    point = sum(map(sum, groups.values())) / len(queries)
    return {"diff": round(point, 4), "lo": round(draws[int(0.025 * n)], 4), "hi": round(draws[int(0.975 * n) - 1], 4)}


def retriever(a):
    split = SPLIT_FILE[a.split]
    queries = read_jsonl(data_file(RETRIEVAL_DATA, f"queries_{split}.jsonl", a.data_dir))
    labels = read_jsonl(data_file(RETRIEVAL_DATA, "labels.jsonl", a.data_dir))
    print(f"Retriever: {len(queries)} {a.split} queries over {len(labels)} labels", flush=True)
    r = {}
    for name, (model, revision) in (("stock", (a.retriever_base, a.retriever_base_revision)),
                                    ("retriever", (a.retriever, None))):
        t = time.time()
        hits = nearest(model, revision, queries, labels)
        r[name] = ranks(queries, labels, hits)
        print(f"  {name}: {model} in {time.time() - t:.0f} s", flush=True)
        (a.out / f"retriever.{name}.{a.split}.json").write_text(json.dumps(r[name]))
    report = {}
    for kind in sorted({q["kind"] for q in queries}) + ["all"]:
        qs = [q for q in queries if kind in ("all", q["kind"])]
        ids = {q["query_id"] for q in qs}
        s, b = ({i: r[n][i] for i in ids} for n in ("retriever", "stock"))
        report[kind] = {"queries": len(qs),
                        "stock": {"r1": round(recall(b, 1), 4), "r5": round(recall(b, 5), 4)},
                        "retriever": {"r1": round(recall(s, 1), 4), "r5": round(recall(s, 5), 4)},
                        "r1_difference": paired_recall(qs, s, b, 1, seed=a.seed),
                        "r5_difference": paired_recall(qs, s, b, 5, seed=a.seed)}
    print(f"\n{'queries':12s} {'stock r@1':>9s} {'ours r@1':>9s}  difference (95% interval)   r@5 stock, ours")
    for kind, e in report.items():
        d = e["r1_difference"]
        print(f"{kind:12s} {e['stock']['r1']:9.3f} {e['retriever']['r1']:9.3f}  "
              f"{d['diff']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f})   {e['stock']['r5']:.3f}, {e['retriever']['r5']:.3f}")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("all", "system-one", "retriever", "score"))
    p.add_argument("--split", choices=tuple(SPLIT_FILE), default="test")
    p.add_argument("--engine", choices=("transformers", "vllm"), default="transformers")
    p.add_argument("--batch", type=int, default=0,
                   help="transformers: questions per batch, all of one token length (default 64 on a GPU; 1 = one at a time)")
    p.add_argument("--limit", type=int, default=0, help="System One: an even sample of this many questions")
    p.add_argument("--model", help="score: the one model to score (default System One; the base: google/gemma-4-E2B-it)")
    p.add_argument("--seed", type=int, default=0, help="seed of the resampled 95%% intervals (the answers do not depend on it)")
    p.add_argument("--out", type=Path, default=Path("reproduce-out"))
    p.add_argument("--data-dir", help="read the dataset files from this folder instead of the Hub")
    p.add_argument("--system-one", default=SYSTEM_ONE)
    p.add_argument("--system-one-base", default=SYSTEM_ONE_BASE[0])
    p.add_argument("--system-one-base-revision", default=SYSTEM_ONE_BASE[1])
    p.add_argument("--retriever", default=RETRIEVER)
    p.add_argument("--retriever-base", default=RETRIEVER_BASE[0])
    p.add_argument("--retriever-base-revision", default=RETRIEVER_BASE[1])
    a = p.parse_args(argv)
    if a.system_one_base != SYSTEM_ONE_BASE[0]:
        a.system_one_base_revision = None
    if a.retriever_base != RETRIEVER_BASE[0]:
        a.retriever_base_revision = None
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"split": a.split}
    if a.what == "score":
        report = score(a)
    if a.what in ("all", "system-one"):
        report["system_one"] = system_one(a)
    if a.what in ("all", "retriever"):
        report["retriever"] = retriever(a)
    name = "report.json" if a.what != "score" else f"score.{a.seed}.json"
    (a.out / name).write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nreport: {a.out / name}")


if __name__ == "__main__":
    main()
