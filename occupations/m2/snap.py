"""M2 for the registry snap: rank a query's candidate concepts from their label evidence.

    ../.venv/bin/python -m m2.snap --stage-b out/stage-b [--out out/m2/snap.json]

Each candidate concept is scored by a logistic regression over the evidence the
stock label vectors give it (best label cosine, its margin to the row's best,
how many of its labels are near the query, in which languages and label types,
where its preferred label ranks), and the row answers its best candidate, or
"none" when that candidate's probability is under a threshold. The threshold is
chosen on training rows out of fold; dev only measures. Compared with the stock
retriever: its best label, never "none", and with a cosine threshold for "none".
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

TYPES = ("preferred", "alt", "hidden", "registry")
FEATURES = (
    ["best_cos", "margin_top", "margin_next", "rank", "n_labels_top50", "n_langs",
     "lang_hit", "en_hit", "log_rank_pref_lang", "log_rank_pref_en", "pref_lang_none",
     "pref_en_top5", "skill"]
    + [f"type_{t}" for t in TYPES]
)


def load(stage_b, side):
    langs = {}
    with open(Path(stage_b, "rows", "snap", f"{side}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            langs[r["id"]] = r["lang"]
    rows = []
    with open(Path(stage_b, "m2", f"snap.{side}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["lang"] = langs[r["row_id"]]
            rows.append(r)
    return rows


def features(row):
    cos = np.array([e["best_cos"] for e in row["evidence"]])
    order = np.argsort(-cos, kind="stable")
    rank = np.empty(len(cos), int)
    rank[order] = np.arange(len(cos))
    top, out = cos.max(), []
    for i, e in enumerate(row["evidence"]):
        others = np.delete(cos, i)
        rl, re_ = e["rank_pref_lang"], e["rank_pref_en"]
        out.append(
            [e["best_cos"], e["best_cos"] - top, e["best_cos"] - (others.max() if len(others) else 0),
             rank[i], e["n_labels_top50"], len(e["langs"]),
             float(row["lang"] in e["langs"]), float("en" in e["langs"]),
             np.log1p(200 if rl is None else rl), np.log1p(200 if re_ is None else re_),
             float(rl is None), float(bool(e["pref_en_top5"])), float(row["kind"] == "skill")]
            + [float(t in e["types"]) for t in TYPES]
        )
    return np.array(out, float)


def stack(rows):
    X, y, g = [], [], []
    for n, r in enumerate(rows):
        f = features(r)
        X.append(f)
        y += [float(c == r["correct"]) for c in r["options"]]
        g += [n] * len(r["options"])
    return np.vstack(X), np.array(y), np.array(g)


def answers(rows, probs, t):
    """The row's answer: the best candidate, or 'none' under the threshold."""
    out, at = [], 0
    for r in rows:
        p = probs[at : at + len(r["options"])]
        at += len(r["options"])
        i = int(p.argmax())
        out.append(r["options"][i] if p[i] >= t else "none")
    return out


def best_threshold(rows, probs):
    grid = np.linspace(0, 1, 201)
    acc = [np.mean([a == r["correct"] for a, r in zip(answers(rows, probs, t), rows)]) for t in grid]
    return float(grid[int(np.argmax(acc))])


def report(rows, picked):
    ok = np.array([a == r["correct"] for a, r in zip(picked, rows)])
    none = np.array([r["correct"] == "none" for r in rows])
    out = {"rows": len(rows), "accuracy": round(ok.mean(), 4),
           "on_none_rows": round(ok[none].mean(), 4) if none.any() else None,
           "on_truth_rows": round(ok[~none].mean(), 4)}
    for key in ("kind", "lang"):
        for v in sorted({r[key] for r in rows}):
            m = np.array([r[key] == v for r in rows])
            out[f"{key}={v}"] = round(ok[m].mean(), 4)
    for v in ("esco", "registry"):
        m = np.array([r.get("tags", {}).get("label", "esco") == v for r in rows])
        if m.any():
            out[f"label={v}"] = round(ok[m].mean(), 4)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage-b", required=True)
    p.add_argument("--out", default="out/m2/snap.json")
    p.add_argument("--dump", help="write each dev row's answer and top probability (JSONL)")
    a = p.parse_args(argv)
    train, dev = load(a.stage_b, "train"), load(a.stage_b, "dev")
    Xt, yt, gt = stack(train)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9

    def model():
        return LogisticRegression(C=1.0, max_iter=2000)

    # Out-of-fold probabilities on train choose the threshold for "none".
    oof = np.zeros(len(yt))
    for tr, te in GroupKFold(5).split(Xt, yt, gt):
        oof[te] = model().fit((Xt[tr] - mu) / sd, yt[tr]).predict_proba((Xt[te] - mu) / sd)[:, 1]
    t = best_threshold(train, oof)
    m = model().fit((Xt - mu) / sd, yt)
    Xd, _, _ = stack(dev)
    pd_ = m.predict_proba((Xd - mu) / sd)[:, 1]

    def stock(rows, t_cos=None):
        out = []
        for r in rows:
            i = int(np.argmax(r["cos"]))
            out.append(r["options"][i] if t_cos is None or r["cos"][i] >= t_cos else "none")
        return out

    grid = np.linspace(0.5, 1.0, 101)
    t_cos = float(grid[int(np.argmax([np.mean([x == r["correct"] for x, r in zip(stock(train, c), train)]) for c in grid]))])
    def paired(a, b, rows, n=2000, seed=0):
        """M2 minus the thresholded stock, resampling the query's concept as a cluster."""
        okm = np.array([x == r["correct"] for x, r in zip(a, rows)], float)
        oks = np.array([x == r["correct"] for x, r in zip(b, rows)], float)
        keys = sorted({r["concept"] for r in rows})
        idx = {k: [] for k in keys}
        for i, r in enumerate(rows):
            idx[r["concept"]].append(i)
        groups = [np.array(idx[k]) for k in keys]
        rng, diffs = np.random.default_rng(seed), []
        for _ in range(n):
            pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            diffs.append(okm[pick].mean() - oks[pick].mean())
        return {"diff": round(okm.mean() - oks.mean(), 4), "lo": round(float(np.quantile(diffs, 0.025)), 4),
                "hi": round(float(np.quantile(diffs, 0.975)), 4), "clusters": len(groups)}

    m2_dev, stock_dev = answers(dev, pd_, t), stock(dev, t_cos)
    result = {
        "m2_minus_stock_threshold": paired(m2_dev, stock_dev, dev),
        "none_threshold": t,
        "stock_cos_threshold": t_cos,
        "weights": dict(zip(FEATURES, np.round(m.coef_[0], 3).tolist())),
        "dev": {
            "stock_top1": report(dev, stock(dev)),
            "stock_with_cos_threshold": report(dev, stock(dev, t_cos)),
            "m2": report(dev, m2_dev),
        },
    }
    if a.dump:
        at = 0
        with open(a.dump, "w", encoding="utf-8") as f:
            for r in dev:
                p_ = pd_[at : at + len(r["options"])]
                at += len(r["options"])
                i = int(p_.argmax())
                f.write(json.dumps({"row_id": r["row_id"], "concept": r["concept"], "correct": r["correct"],
                                    "best": r["options"][i], "p_max": round(float(p_[i]), 6),
                                    "threshold": t}) + "\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["dev"], indent=1))
    print("M2 minus thresholded stock", result["m2_minus_stock_threshold"])
    print("none threshold", t, "stock cos threshold", t_cos)
    print("weights", result["weights"])


if __name__ == "__main__":
    main()
