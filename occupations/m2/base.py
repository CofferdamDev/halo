"""What M2's scorers for the other Stage B types share.

M2 is the Worker's scorer: a small sklearn model over evidence the engine
already has, the stock registry vectors (stageb.registry) and ESCO's and
O*NET's own tables as far as a row's view allows (stageb.common). It never
reads a row's text, its answer or any relation the row's side holds out.

  vectors()     per concept, the unit mean of its label vectors (all
                languages) and its English preferred label vector, cached
                in out/stage-b/cache/centroids.npz
  load()        a type's M2 keys with the row's values and answer
  fit_predict() a gradient-boosted classifier fitted on train, probabilities
                for the other sides
  report(), dump()  dev metrics; one line per row for m2.cascade

The dump's 'concept' is the row's cluster (train.decide.CLUSTER), so the
cascade's intervals resample what the readout's do. Test rows are dumped and
never scored here: the test set is read once, at the end.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from stageb import common as C

CLUSTER = {"snap": "concept", "skill-held": "occupation", "requirement-level": "occupation",
           "fit": "profile", "seniority": "code"}
CACHE = "cache/centroids.npz"


def stable(text):
    """A hash in [0, 1) for choices that must not change between runs."""
    return int(hashlib.sha256(("m2|" + text).encode("utf-8")).hexdigest()[:12], 16) / 16 ** 12


def vectors(stage_b):
    """{kind: (uris, centroids [n, 768] float32, pref_en [n, 768] float32)}, unit rows."""
    path = Path(stage_b, CACHE)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: (list(z[k + "_uris"]), z[k + "_mean"], z[k + "_pref"]) for k in (C.OCCUPATION, C.SKILL)}
    from stageb import registry
    from stageb.snap import fold
    x16, meta = registry.load()
    out, save = {}, {}
    for kind in (C.OCCUPATION, C.SKILL):
        idx = np.array([i for i, m in enumerate(meta) if m["kind"] == kind])
        uris, starts = [], []
        for j, i in enumerate(idx):
            if not uris or meta[i]["concept"] != uris[-1]:
                uris.append(meta[i]["concept"])
                starts.append(j)
        mean = np.zeros((len(uris), x16.shape[1]), np.float32)
        bounds = starts + [len(idx)]
        for n in range(0, len(uris), 2000):
            a, z = bounds[n], bounds[min(n + 2000, len(uris))]
            block = x16[idx[a:z]].astype(np.float32)
            mean[n:n + 2000] = np.add.reduceat(block, np.array(bounds[n:min(n + 2000, len(uris))]) - a)
        pref = mean.copy()
        for n, u in enumerate(uris):
            want = fold(C.pref(kind, "en", u))
            for j in range(bounds[n], bounds[n + 1]):
                m = meta[idx[j]]
                if m["lang"] == "en" and fold(m["label"]) == want:
                    pref[n] = x16[idx[j]].astype(np.float32)
                    break
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
        pref /= np.linalg.norm(pref, axis=1, keepdims=True)
        out[kind] = (uris, mean, pref)
        save.update({kind + "_uris": np.array(uris), kind + "_mean": mean, kind + "_pref": pref})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **save)
    return out


def load(stage_b, qtype, side):
    rows = {}
    with open(Path(stage_b, "rows", qtype, f"{side}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = (r["values"], r["correct_value"], r["tags"])
    out = []
    with open(Path(stage_b, "m2", f"{qtype}.{side}.jsonl"), encoding="utf-8") as f:
        for line in f:
            k = json.loads(line)
            k["values"], k["correct"], k["tags"] = rows[k["row_id"]]
            out.append(k)
    return out


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def fit_predict(X_train, y_train, others, classes, make=model):
    """Probabilities [n, len(classes)] for each matrix in `others`, columns in `classes` order."""
    m = make().fit(X_train, y_train)
    col = [list(m.classes_).index(c) for c in classes]
    return m, [m.predict_proba(X)[:, col] for X in others]


def metrics(keys, probs, classes):
    y = np.array([classes.index(k["correct"]) for k in keys])
    p = np.clip(probs, 1e-9, 1)
    pick = p.argmax(1)
    conf = p.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((pick[bins == b] == y[bins == b]).mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    return {"rows": len(keys), "accuracy": round(float((pick == y).mean()), 4),
            "nll": round(float(-np.log(p[np.arange(len(y)), y]).mean()), 4),
            "ece": round(float(ece), 4),
            "majority": round(float(np.bincount(y, minlength=len(classes)).max() / len(y)), 4)}


def report(keys, probs, classes, by=("held", "pair", "lang")):
    out = {"all": metrics(keys, probs, classes)}
    for tag in by:
        vals = sorted({str(k["tags"].get(tag, k.get(tag))) for k in keys})
        if len(vals) > 1:
            for v in vals:
                m = [i for i, k in enumerate(keys) if str(k["tags"].get(tag, k.get(tag))) == v]
                out[f"{tag}={v}"] = metrics([keys[i] for i in m], probs[m], classes)["accuracy"]
    return out


def dump(path, qtype, keys, probs, classes):
    """One line per row for m2.cascade: the best value and its probability (threshold 0: M2 alone
    answers its best value)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for k, p in zip(keys, probs):
            i = int(p.argmax())
            f.write(json.dumps({"row_id": k["row_id"], "concept": k[CLUSTER[qtype]], "correct": k["correct"],
                                "best": classes[i], "p_max": round(float(p[i]), 6), "threshold": 0.0,
                                "probs": {c: round(float(x), 6) for c, x in zip(classes, p)}}) + "\n")
