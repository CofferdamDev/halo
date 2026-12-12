"""The eval gate per batch (decision 0120, ruling of 2026-12-09): does a batch of generated labels help the search?

    python3 -m layer.gate --run thin-1.gemma --prepare      out/layer/<run>/gate.in.json (free)
    uvx modal run train/layer_modal.py --stage gate --run thin-1.gemma
    python3 -m layer.gate --run thin-1.gemma                gate.json and gate.md (free)

The search is M1's (m1.recall): the stock EmbeddingGemma 2, each query with the
query prompt and each label with the document prompt, searched among labels of
the query's kind in every language; a concept takes its best label and a query
is right at k when its concept is among the first k concepts. The base index is
out/m1/halo/eval/labels.jsonl. The queries are its held-out labels (dev and
test, which the generator never saw: a generated label equal to one was dropped
as rediscovered) and the fixed check set's phrases that have an accepted
concept (layer/probe_set.json; right when any accepted concept is at k). The
query's own label is left out of the base index by slug, as m1.recall does.

The Modal stage returns each query's 200 nearest base labels and 400 nearest
generated labels (all of the run's, kept or not), so any choice of generated
labels is scored here without another run: a concept ranked only below those
cut-offs is not ranked, which can only cost recall on either side.

A batch (language x ISCO sub-major group) is scored alone: the base index plus
that batch's kept labels (`keep` in layer.jsonl), against the base index, on
every query (a batch's labels can mislead queries of any language) and on the
batch's own queries (the query's language and its concept's group). Paired
differences carry a 95% interval clustered by the query's concept. A batch
fails when it measurably hurts: the interval of its change in recall@1 or @5 on
all queries lies below zero, or its own queries (at least MIN_OWN of them) lose
recall@5. Every other batch passes; most move few queries, so a pass often
means no measured effect, which gate.md says per batch. The dev and test sides
are pooled to have queries in most batches; the gate's choice is made on them,
so their score after the choice is not an unbiased estimate.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from lib.paths import OUT

from . import concepts as C
from .concepts import fold

BASE_TOP, LAYER_TOP = 200, 400
KS = (1, 5, 20)
MIN_OWN = 20
Z = 1.96


def folder(run):
    return OUT / "layer" / run


def queries():
    """Held-out labels of dev and test, then the check set's phrases with an accepted concept."""
    out = []
    for side in ("dev", "test"):
        for l in (C.eval_dir() / f"queries.{side}.jsonl").read_text(encoding="utf-8").splitlines():
            q = json.loads(l)
            out.append({"qid": q["query_id"], "text": q["query_text"], "kind": q["kind"], "lang": q["lang"],
                        "side": side, "expected": [q["concept"]], "own": fold(q["query_text"])})
    probe = json.loads((Path(__file__).resolve().parent / "probe_set.json").read_text(encoding="utf-8"))["rows"]
    for r in probe:
        if r["expected"]:
            out.append({"qid": f"probe-{r['n']}", "text": r["phrase"], "kind": r["kind"], "lang": r["lang"],
                        "side": "probe", "expected": list(r["expected"]), "own": None})
    return out


def base_labels():
    return [json.loads(l) for l in (C.eval_dir() / "labels.jsonl").read_text(encoding="utf-8").splitlines()]


def layer_rows(run):
    return [json.loads(l) for l in (folder(run) / "layer.jsonl").read_text(encoding="utf-8").splitlines()]


def prepare(run):
    qs, base, layer = queries(), base_labels(), layer_rows(run)
    data = {"queries": [{"text": q["text"], "kind": q["kind"]} for q in qs],
            "base": [{"text": r["label"], "kind": r["kind"]} for r in base],
            "layer": [{"text": e["text"], "kind": e["kind"]} for e in layer],
            "top": {"base": BASE_TOP, "layer": LAYER_TOP}}
    (folder(run) / "gate.in.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"queries": len(qs), "base": len(base), "layer": len(layer),
                      "probe": sum(q["side"] == "probe" for q in qs)}))


def ranker(qs, base, layer, hits):
    """rank(i, chosen) -> 0-based rank of query i's first accepted concept, or None; chosen(j) picks layer labels.

    A concept's score is its best label's; the rank is the number of other concepts scoring above the best
    accepted one. The base side is computed once per query, so a choice of layer labels costs only its own hits."""
    pre = []
    for i, q in enumerate(qs):
        best = {}
        for j, s in hits[i]["base"]:
            if fold(base[j]["label"]) != q["own"]:
                c = base[j]["concept"]
                if s > best.get(c, -2.0):
                    best[c] = s
        pre.append((best, sorted(best.values(), reverse=True)))

    def rank(i, chosen=None):
        exp = set(qs[i]["expected"])
        best, desc = pre[i]
        upd = {}
        if chosen is not None:
            for j, s in hits[i]["layer"]:
                if chosen(j):
                    c = layer[j]["concept"]
                    if s > upd.get(c, -2.0):
                        upd[c] = s
        g = max((max(best.get(c, -2.0), upd.get(c, -2.0)) for c in exp), default=-2.0)
        if g == -2.0:
            return None
        lo, hi = 0, len(desc)  # base concepts scoring above g
        while lo < hi:
            mid = (lo + hi) // 2
            if desc[mid] > g:
                lo = mid + 1
            else:
                hi = mid
        above = lo - sum(1 for c in exp if best.get(c, -2.0) > g)
        for c, s in upd.items():
            if c in exp:
                continue
            b = best.get(c, -2.0)
            above += (max(b, s) > g) - (b > g)
        return above
    return rank


def at(r, k):
    return r is not None and r < k


def paired(idx, qs, a, b, k):
    """Mean of (b right at k) - (a right at k) over idx, and a 95% interval clustered by the query's concept."""
    if not idx:
        return None
    diff = {i: at(b[i], k) - at(a[i], k) for i in idx}
    n = len(idx)
    mean = sum(diff.values()) / n
    groups = defaultdict(list)
    for i in idx:
        groups[qs[i]["expected"][0]].append(diff[i])
    g = len(groups)
    var = sum((sum(v) - len(v) * mean) ** 2 for v in groups.values()) / n ** 2 * (g / (g - 1) if g > 1 else 1)
    half = Z * math.sqrt(var)
    return round(mean, 4), round(mean - half, 4), round(mean + half, 4)


def recall(idx, r, k):
    return round(sum(at(r[i], k) for i in idx) / len(idx), 4) if idx else None


def score(run):
    qs, base, layer = queries(), base_labels(), layer_rows(run)
    res = json.loads((folder(run) / "gate.json").read_text(encoding="utf-8"))
    hits = res["rows"]
    if len(hits) != len(qs):
        raise SystemExit("gate.json answers other queries than gate.in.json")
    rank = ranker(qs, base, layer, hits)
    keep = [e.get("keep", False) for e in layer]
    batch_of = [e["batch"] for e in layer]
    qbatch = [C.batch_id(q["expected"][0], q["lang"]) for q in qs]
    held = [i for i, q in enumerate(qs) if q["side"] != "probe"]
    a = {i: rank(i) for i in range(len(qs))}
    full = {i: rank(i, lambda j: keep[j]) for i in range(len(qs))}

    touched = defaultdict(set)  # batch -> queries with a kept label of that batch among their hits
    for i, h in enumerate(hits):
        for j, _ in h["layer"]:
            if keep[j]:
                touched[batch_of[j]].add(i)
    kept_by_batch = Counter(b for b, k in zip(batch_of, keep) if k)
    own_by_batch = defaultdict(list)
    for i in held:
        own_by_batch[qbatch[i]].append(i)
    batches = {}
    for bt in sorted(kept_by_batch):
        b = dict(a)
        for i in touched[bt]:
            b[i] = rank(i, lambda j, bt=bt: keep[j] and batch_of[j] == bt)
        own = own_by_batch.get(bt, [])
        row = {"labels": kept_by_batch[bt], "queries_moved": sum(a[i] != b[i] for i in held),
               "own_queries": len(own)}
        for k in KS:
            row[f"all_r{k}"] = paired(held, qs, a, b, k)
            row[f"own_r{k}"] = paired(own, qs, a, b, k)
        hurt_all = any(row[f"all_r{k}"][2] < 0 for k in (1, 5))
        hurt_own = len(own) >= MIN_OWN and row["own_r5"][0] < 0
        row["pass"] = not (hurt_all or hurt_own)
        row["why"] = ("hurts all queries" if hurt_all else "hurts its own queries" if hurt_own
                      else "helps" if row["queries_moved"] and (row["all_r1"][0] > 0 or row["all_r5"][0] > 0)
                      else "no measured effect")
        batches[bt] = row

    passed = {bt for bt, r in batches.items() if r["pass"]}
    gated = {i: rank(i, lambda j: keep[j] and batch_of[j] in passed) for i in range(len(qs))}
    groups = {"all held-out": held}
    for side in ("dev", "test"):
        groups[side] = [i for i in held if qs[i]["side"] == side]
    for lang in ("en", "es", "pt"):
        for kind in ("occupation", "skill"):
            groups[f"{lang} {kind}"] = [i for i in held if qs[i]["lang"] == lang and qs[i]["kind"] == kind]
    run_concepts = {e["concept"] for e in layer}
    groups["concepts of the run"] = [i for i in held if qs[i]["expected"][0] in run_concepts]
    summary = {}
    for name, idx in groups.items():
        summary[name] = {"queries": len(idx),
                         **{f"base_r{k}": recall(idx, a, k) for k in KS},
                         **{f"kept_r{k}": recall(idx, full, k) for k in KS},
                         **{f"gated_r{k}": recall(idx, gated, k) for k in KS},
                         **{f"gated_d{k}": paired(idx, qs, a, gated, k) for k in KS}}
    probe = [{"qid": qs[i]["qid"], "text": qs[i]["text"], "lang": qs[i]["lang"], "base": a[i], "kept": full[i],
              "gated": gated[i]} for i in range(len(qs)) if qs[i]["side"] == "probe"]
    out = {"run": run, "embedder_revision": res.get("revision", ""), "queries": len(held), "probe": len(probe),
           "batches": batches, "passed": sorted(passed), "summary": summary, "probe_rows": probe,
           "gated_labels": sum(kept_by_batch[bt] for bt in passed), "kept_labels": sum(keep)}
    (folder(run) / "gate.score.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    md = render(out)
    (folder(run) / "gate.md").write_text(md, encoding="utf-8")
    print(md)


def fmt(t):
    return "-" if t is None else f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def render(o):
    s = o["summary"]
    lines = [f"# Eval gate per batch, run {o['run']}", "",
             f"Stock EmbeddingGemma 2 (revision {o['embedder_revision'] or '?'}), M1's search. {o['queries']} held-out "
             f"queries (dev and test pooled) and {o['probe']} check-set phrases. {len(o['passed'])} of "
             f"{len(o['batches'])} batches pass; {o['gated_labels']} of {o['kept_labels']} kept labels enter.", "",
             "## Recall, base index against base plus the passing batches", "",
             "| queries | n | base r1 | gated r1 | base r5 | gated r5 | base r20 | gated r20 | change r1 | change r5 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in s.items():
        lines.append(f"| {name} | {r['queries']} | {r['base_r1']} | {r['gated_r1']} | {r['base_r5']} | {r['gated_r5']} "
                     f"| {r['base_r20']} | {r['gated_r20']} | {fmt(r['gated_d1'])} | {fmt(r['gated_d5'])} |")
    lines += ["", "With every kept label, before the gate: "
              + "; ".join(f"{n} r1 {r['kept_r1']}, r5 {r['kept_r5']}" for n, r in s.items() if n in ("all held-out", "concepts of the run")) + ".",
              "", "## Batches", "",
              f"A batch fails when its change in recall@1 or @5 on all queries lies below zero (95% interval), "
              f"or its own queries (at least {MIN_OWN}) lose recall@5.", "",
              "| batch | labels | queries moved | own queries | all r1 | all r5 | own r5 | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for bt, r in sorted(o["batches"].items()):
        lines.append(f"| {bt} | {r['labels']} | {r['queries_moved']} | {r['own_queries']} | {fmt(r['all_r1'])} "
                     f"| {fmt(r['all_r5'])} | {fmt(r['own_r5'])} | {'pass' if r['pass'] else '**fail**'}: {r['why']} |")
    lines += ["", "## Check-set phrases (rank of the first accepted concept, 0 = first; - = not in the first ranks)", "",
              "| # | phrase | lang | base | all kept | gated |", "|---|---|---|---|---|---|"]
    show = lambda v: "-" if v is None else str(v)
    for p in o["probe_rows"]:
        lines.append(f"| {p['qid'][6:]} | {p['text']} | {p['lang']} | {show(p['base'])} | {show(p['kept'])} | {show(p['gated'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args(argv)
    prepare(a.run) if a.prepare else score(a.run)


if __name__ == "__main__":
    main()
