"""M1's Halo fine-tune against the stock EmbeddingGemma 2: recall@1 and @5 on one side's snap queries.

    ../.venv/bin/python -m m1.recall --halo out/m1/halo --side dev --base PREDS --system PREDS [--out FILE]

PREDS is what train/job.py embed-search wrote (preds/m1-queries.<side>.jsonl.<name>.json,
pulled with train/hf.py): each query's 200 nearest labels of its kind, the
query embedded with the engine's query prompt and the labels with the
document prompt. Scored as the stock search scores (stageb.snap.stock_candidates):
the query's own label is left out by slug, each concept takes its best label,
and a query is right at k when its concept is among the first k concepts. A
concept whose labels all fall below the 200th hit is not ranked, which can
only cost recall. The paired difference has a 95% interval that resamples the
queries' concepts (2,000 draws).
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from stageb.snap import fold


def ranks(halo, side, preds):
    labels = [json.loads(l) for l in Path(halo, "eval", "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    queries = {q["query_id"]: q for q in (json.loads(l) for l in Path(
        halo, "eval", f"queries.{side}.jsonl").read_text(encoding="utf-8").splitlines())}
    got = json.loads(Path(preds).read_text(encoding="utf-8"))["rows"]
    if {g["query_id"] for g in got} != set(queries):
        raise SystemExit(f"{preds} answers other queries than queries.{side}.jsonl")
    out = {}
    for g in got:
        q = queries[g["query_id"]]
        own, seen, order = fold(q["query_text"]), set(), []
        for i, _ in g["hits"]:
            lab = labels[i]
            if lab["kind"] != q["kind"] or fold(lab["label"]) == own or lab["concept"] in seen:
                continue
            seen.add(lab["concept"])
            order.append(lab["concept"])
        out[g["query_id"]] = order.index(q["concept"]) if q["concept"] in order else None
    return queries, out


def recall(r, k):
    return sum(v is not None and v < k for v in r.values()) / len(r)


def paired(queries, a, b, k=1, n=2000, seed=0):
    groups = defaultdict(list)
    for qid, q in queries.items():
        groups[q["concept"]].append((a[qid] is not None and a[qid] < k) - (b[qid] is not None and b[qid] < k))
    keys, rng, draws = list(groups), random.Random(seed), []
    for _ in range(n):
        pick = [groups[rng.choice(keys)] for _ in keys]
        draws.append(sum(map(sum, pick)) / sum(map(len, pick)))
    draws.sort()
    point = sum(map(sum, groups.values())) / len(queries)
    return round(point, 4), round(draws[int(0.025 * n)], 4), round(draws[int(0.975 * n) - 1], 4)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--halo", default="out/m1/halo")
    p.add_argument("--side", default="dev")
    p.add_argument("--base", required=True)
    p.add_argument("--system", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    queries, base = ranks(a.halo, a.side, a.base)
    _, system = ranks(a.halo, a.side, a.system)
    report = {"side": a.side, "queries": len(queries)}
    for kind in sorted({q["kind"] for q in queries.values()}) + ["all"]:
        ids = {i for i, q in queries.items() if kind in ("all", q["kind"])}
        qs = {i: queries[i] for i in ids}
        b, s = {i: base[i] for i in ids}, {i: system[i] for i in ids}
        report[kind] = {"queries": len(ids),
                        "base": {"r1": round(recall(b, 1), 4), "r5": round(recall(b, 5), 4)},
                        "system": {"r1": round(recall(s, 1), 4), "r5": round(recall(s, 5), 4)},
                        "r1_diff": paired(qs, s, b, 1), "r5_diff": paired(qs, s, b, 5)}
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
