"""M1 in the engine: a query-side adapter over the stock registry vectors.

    ../.venv/bin/python -m m1.adapter --stage-b out/stage-b [--out out/m1]

The registry is never re-embedded: a 768 by 768 matrix W turns the stock query
vector q into normalize(q W), which is searched against the stock label
vectors exactly as the snap's stock candidates are (stageb.snap.stock_candidates:
every concept of the query's kind, each scored by its best label, the query's
own label left out by slug). W is ridge regression towards I:

    W = argmin  sum_i |q_i W - t_i|^2 + lam |W - I|^2
      = (Q'Q + lam I)^-1 (Q'T + lam I)

with t_i the query's concept's label centroid and lam 1 (the best of the
centroid and preferred-label targets and of lam 0.1 to 1000 on 2026-12-06).
The holdout that picks the contrastive fit's epoch is a tenth of the train
families by hash (an occupation's ISCO-08 minor group, as eval_a holds out;
a skill itself), and its concepts are never a fit query's negative; dev only
measures, against the stock search (W = I) on the same queries.

The queries here are registry labels, embedded as registry labels are, with
the document prompt; the engine embeds a query with the query prompt
('task: search result | query: ', EmbeddingGemma 2's query prompt).
So these numbers measure the adapter on label-to-label search only: the
engine's adapter is refitted on the same queries embedded with the query
prompt (the M1 job writes them: --query-vectors) before it is used.

A ridge fit (W towards I, targets the concept's label centroid) is kept for
the record: it gains less than the contrastive fit, which is one matrix per
kind (the engine searches each kind apart), Adam from I on a softmax over the
truth and its stock hard negatives, each concept scored by a soft maximum
over its labels, the epoch chosen on the holdout.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stageb import common as C, registry
from stageb.snap import fold
from m2 import base

HOLDOUT = 0.1


def read(stage_b, side):
    with open(Path(stage_b, "m1", f"pairs.{side}.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Registry:
    def __init__(self, stage_b):
        x16, meta = registry.load()
        self.kinds = {}
        for kind in (C.OCCUPATION, C.SKILL):
            idx = np.array([i for i, m in enumerate(meta) if m["kind"] == kind])
            concepts = [meta[i]["concept"] for i in idx]
            starts = [0] + [j for j in range(1, len(concepts)) if concepts[j] != concepts[j - 1]]
            names = [concepts[j] for j in starts]
            labels = [fold(meta[i]["label"]) for i in idx]
            same, own = defaultdict(list), {}
            for j, lab in enumerate(labels):
                same[lab].append(j)
                own.setdefault((concepts[j], meta[idx[j]]["lang"], lab), j)
            pref = {}
            for j, i in enumerate(idx):
                c, lang = concepts[j], meta[i]["lang"]
                if (c, lang) not in pref and lang in ("en", "es", "pt") and \
                        labels[j] == fold(C.pref(kind, lang, c)):
                    pref[(c, lang)] = j
            self.kinds[kind] = dict(sub=x16[idx].astype(np.float32), starts=np.array(starts), names=names,
                                    ci={n: k for k, n in enumerate(names)}, same=same, own=own, pref=pref)
        v = base.vectors(stage_b)
        self.mean = {k: (dict(zip(v[k][0], range(len(v[k][0])))), v[k][1]) for k in v}

    def query_vector(self, q):
        r = self.kinds[q["kind"]]
        j = r["own"].get((q["concept"], q["lang"], fold(q["query_text"])))
        return None if j is None else r["sub"][j]

    def target(self, q, how):
        if how == "mean":
            ix, m = self.mean[q["kind"]]
            return m[ix[q["concept"]]]
        r = self.kinds[q["kind"]]
        j = r["pref"].get((q["concept"], q["lang"]))
        if j is None:
            j = r["pref"].get((q["concept"], "en"))
        return None if j is None else r["sub"][j]

    def ranks(self, qs, Q, Ws=None, batch=256):
        """Rank (0 = first) of each query's concept among every concept of its kind; Ws maps a kind
        to its matrix (none, or a kind left out: the stock query)."""
        out = np.zeros(len(qs), int)
        for kind, r in self.kinds.items():
            at = [n for n, q in enumerate(qs) if q["kind"] == kind]
            for b in range(0, len(at), batch):
                part = at[b:b + batch]
                W = (Ws or {}).get(kind)
                qv = Q[part] if W is None else Q[part] @ W
                qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
                sims = qv @ r["sub"].T
                for row, n in enumerate(part):
                    sims[row, r["same"][fold(qs[n]["query_text"])]] = -np.inf
                best = np.maximum.reduceat(sims, r["starts"], axis=1)
                truth = np.array([r["ci"][qs[n]["concept"]] for n in part])
                tb = best[np.arange(len(part)), truth]
                out[part] = (best > tb[:, None]).sum(1)
        return out


def summary(qs, ranks):
    out = {"queries": len(qs), "top1": round(float((ranks == 0).mean()), 4),
           "top5": round(float((ranks < 5).mean()), 4)}
    for key in ("kind", "lang", "split"):
        for v in sorted({q[key] for q in qs}):
            m = np.array([q[key] == v for q in qs])
            out[f"top1 {key}={v}"] = round(float((ranks[m] == 0).mean()), 4)
    m = np.array([q["kind"] == C.OCCUPATION and q["lang"] == "en" for q in qs])
    if m.any():
        out["top1 occupation/en"] = round(float((ranks[m] == 0).mean()), 4)
    return out


def ridge(Q, T, lam):
    d = Q.shape[1]
    return np.linalg.solve(Q.T @ Q + lam * np.eye(d), Q.T @ T + lam * np.eye(d)).astype(np.float32)


def holdout_key(q):
    from evalset.sources import minor_group
    return "isco3:" + minor_group(q["concept"]) if q["kind"] == C.OCCUPATION else q["concept"]


def candidates(reg, q, skip=frozenset()):
    """Label rows of the query's concept (its own label left out) and of its hard negatives not in
    `skip`, with each row's candidate number (0 = the truth)."""
    r = reg.kinds[q["kind"]]
    own = set(r["same"][fold(q["query_text"])])
    rows, cand = [], []
    negatives = [h["concept"] for h in q["hard_negatives"] if h["concept"] not in skip]
    for k, c in enumerate([q["concept"]] + negatives):
        i = r["ci"][c]
        a, z = r["starts"][i], (r["starts"][i + 1] if i + 1 < len(r["starts"]) else len(r["sub"]))
        js = [j for j in range(a, z) if j not in own]
        assert js, (q["query_id"], c)   # every candidate keeps a label: segments stay aligned
        rows += js
        cand += [k] * len(js)
    return np.array(rows), np.array(cand)


def infonce(reg, qs, Q, epochs, check, skip=frozenset(), lr=1e-3, tau=0.05, tau_label=0.01, decay=1e-4, batch=256, seed=0):
    """W from I by Adam on a softmax over the truth and the hard negatives, each concept scored by a
    soft maximum over its labels; after each epoch `check(W)` returns the holdout top-1, and the
    best W is kept."""
    d = Q.shape[1]
    W, m, v = np.eye(d, dtype=np.float32), np.zeros((d, d), np.float32), np.zeros((d, d), np.float32)
    cands = [candidates(reg, q, skip) for q in qs]
    rng, step, best = np.random.default_rng(seed), 0, (check(None), None, 0)
    print("infonce start", best[0], flush=True)
    for epoch in range(epochs):
        order = rng.permutation(len(qs))
        for b in range(0, len(order), batch):
            part = order[b:b + batch]
            U = Q[part] @ W
            norm = np.linalg.norm(U, axis=1, keepdims=True)
            qh = U / norm
            D = np.zeros_like(U)
            for row, n in enumerate(part):
                rows, cand = cands[n]
                V = reg.kinds[qs[n]["kind"]]["sub"][rows]
                sims = V @ qh[row]
                starts = np.flatnonzero(np.r_[True, cand[1:] != cand[:-1]])
                e = np.exp((sims - sims.max()) / tau_label)
                seg = np.add.reduceat(e, starts)
                score = tau_label * np.log(seg) + sims.max()
                pz = np.exp((score - score.max()) / tau)
                pz /= pz.sum()
                pz[0] -= 1.0
                a = e / seg[cand]
                g = ((pz[cand] * a)[:, None] * V).sum(0) / tau
                D[row] = (g - (g @ qh[row]) * qh[row]) / norm[row]
            G = Q[part].T @ D / len(part) + decay * (W - np.eye(d, dtype=np.float32))
            step += 1
            m = 0.9 * m + 0.1 * G
            v = 0.999 * v + 0.001 * G * G
            W -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        top1 = check(W)
        print("infonce epoch", epoch + 1, top1, flush=True)
        if top1 > best[0]:
            best = (top1, W.copy(), epoch + 1)
    return best


def paired(qs, a, b, n=2000, seed=0):
    """Top-1 of a minus top-1 of b, with a 95% interval resampling the queries' concepts."""
    ok_a, ok_b = (a == 0).astype(float), (b == 0).astype(float)
    groups = defaultdict(list)
    for i, q in enumerate(qs):
        groups[q["concept"]].append(i)
    gl, rng, diffs = list(groups.values()), np.random.default_rng(seed), []
    for _ in range(n):
        pick = np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])
        diffs.append(ok_a[pick].mean() - ok_b[pick].mean())
    return {"diff": round(float(ok_a.mean() - ok_b.mean()), 4), "lo": round(float(np.quantile(diffs, 0.025)), 4),
            "hi": round(float(np.quantile(diffs, 0.975)), 4), "clusters": len(gl)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage-b", required=True)
    p.add_argument("--out", default="out/m1")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--query-vectors", help="a folder of m1-queries.<side>.jsonl.stock.npy (train/job.py embed-search "
                   "--vectors): the queries embedded with the query prompt, in m1/pairs.<side>.jsonl order")
    a = p.parse_args(argv)
    reg = Registry(a.stage_b)

    def usable(side):
        if a.query_vectors:
            qs = read(a.stage_b, side)
            Q = np.load(Path(a.query_vectors, f"m1-queries.{side}.jsonl.stock.npy")).astype(np.float32)
            if len(Q) != len(qs):
                raise SystemExit(f"{side}: {len(Q)} vectors for {len(qs)} queries")
            return qs, Q
        qs = [q for q in read(a.stage_b, side) if reg.query_vector(q) is not None]
        return qs, np.vstack([reg.query_vector(q) for q in qs])

    train, Qt = usable("train")
    hold = np.array([base.stable("m1|" + holdout_key(q)) < HOLDOUT for q in train])
    held_concepts = frozenset(q["concept"] for q, h in zip(train, hold) if h)
    choice, Ws = {}, {}
    for kind in (C.OCCUPATION, C.SKILL):
        fit_m = np.array([q["kind"] == kind for q in train]) & ~hold
        hold_m = np.array([q["kind"] == kind for q in train]) & hold
        fit_q = [q for q, m in zip(train, fit_m) if m]
        hold_q = [q for q, m in zip(train, hold_m) if m]
        Qh = Qt[hold_m]
        stock = summary(hold_q, reg.ranks(hold_q, Qh))["top1"]
        # Ridge towards the concept's label centroid, for the record: the weaker form.
        keep = [n for n, q in enumerate(fit_q) if reg.target(q, "mean") is not None]
        Wr = ridge(Qt[fit_m][keep], np.vstack([reg.target(fit_q[n], "mean") for n in keep]), 1.0)
        ridge_top1 = summary(hold_q, reg.ranks(hold_q, Qh, {kind: Wr}))["top1"]
        top1, W, epoch = infonce(reg, fit_q, Qt[fit_m], a.epochs,
                                 lambda W: summary(hold_q, reg.ranks(hold_q, Qh, {kind: W}))["top1"],
                                 skip=held_concepts)
        choice[kind] = {"fit_queries": len(fit_q), "holdout_queries": len(hold_q), "stock": stock,
                        "ridge_mean_lam1": ridge_top1, "infonce": top1, "infonce_epochs": epoch}
        if W is not None:
            Ws[kind] = W
        print(kind, choice[kind], flush=True)
    dev, Qd = usable("dev")
    rs, ra = reg.ranks(dev, Qd), reg.ranks(dev, Qd, Ws)
    result = {"choice": choice, "adapted_kinds": sorted(Ws), "dev_stock": summary(dev, rs),
              "dev_adapter": summary(dev, ra), "dev_adapter_minus_stock_top1": paired(dev, ra, rs)}
    for kind in (C.OCCUPATION, C.SKILL):
        m = np.array([q["kind"] == kind for q in dev])
        result[f"dev_{kind}_minus_stock_top1"] = paired([q for q, x in zip(dev, m) if x], ra[m], rs[m])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if Ws:
        np.savez(Path(a.out, "adapter.npz"), **{k: w.astype(np.float16) for k, w in Ws.items()})
    Path(a.out, "adapter.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "choice"}, indent=1))


if __name__ == "__main__":
    main()
