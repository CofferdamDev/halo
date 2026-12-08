"""M2 for seniority: an O*NET-SOC occupation's Job Zone.

    ../.venv/bin/python -m m2.seniority --stage-b out/stage-b [--out out/m2]

Evidence the engine has for a code without its zone: the ESCO occupations the
O*NET-ESCO crosswalk maps it to (their label centroids and ISCO-08 major
groups: ISCO's major groups follow its skill levels), the zones of the nearest
TRAIN codes by those centroids (the code itself left out), and the mean zone
of the train codes of its SOC major and minor groups (leave one out). The
reference codes are the train rows' codes only, so no held-out zone is read.
A multinomial logistic regression (568 train rows are too few for trees);
dev has 35 rows, so its accuracy is a rough check, not a result.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lib import esco
from gold.us_titles import mapped
from stageb import common as C
from . import base

K = 10
TAU = 0.05
CLASSES = ["2", "3", "4", "5"]
FEATURES = (["mapped", "knn_mean", "knn_top1", "knn_cos1"] + [f"knn_share_{z}" for z in CLASSES]
            + ["isco_major_mean", "isco_major_min", "soc_major_mean", "soc_major_n", "soc_minor_mean", "soc_minor_n"])


def model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage-b", required=True)
    p.add_argument("--out", default="out/m2")
    a = p.parse_args(argv)
    uris, mean, _ = base.vectors(a.stage_b)[C.OCCUPATION]
    oi = {u: i for i, u in enumerate(uris)}
    occ = esco.occupations("en")
    keys = {side: base.load(a.stage_b, "seniority", side) for side in C.SIDES}

    def vec(code):
        m = [oi[u] for u, _ in mapped(code) if u in oi]
        if not m:
            return None, []
        v = mean[m].mean(0)
        return v / np.linalg.norm(v), [int(occ[u]["iscoGroup"][0]) for u, _ in mapped(code) if u in occ]

    ref = [(k["code"], k["zone"]) for k in keys["train"]]
    ref_vec = {c: vec(c)[0] for c, _ in ref}
    ref = [(c, z) for c, z in ref if ref_vec[c] is not None]
    R = np.vstack([ref_vec[c] for c, _ in ref])
    rz = np.array([z for _, z in ref], float)
    groups = defaultdict(list)
    for c, z in ((k["code"], k["zone"]) for k in keys["train"]):
        groups["major|" + c[:2]].append((c, z))
        groups["minor|" + c[:4]].append((c, z))

    def loo(name, code):
        zs = [z for c, z in groups.get(name, []) if c != code]
        return (float(np.mean(zs)) if zs else np.nan), float(len(zs))

    def features(k):
        code = k["code"]
        v, majors = vec(code)
        f = [float(v is not None)]
        if v is None:
            f += [np.nan] * 7 + [np.nan, np.nan]
        else:
            s = R @ v
            s[[i for i, (c, _) in enumerate(ref) if c == code]] = -np.inf
            top = np.argsort(-s, kind="stable")[:K]
            w = np.exp((s[top] - s[top[0]]) / TAU)
            f += [float((w * rz[top]).sum() / w.sum()), float(rz[top[0]]), float(s[top[0]])]
            f += [float((w * (rz[top] == int(z))).sum() / w.sum()) for z in CLASSES]
            f += [float(np.mean(majors)), float(min(majors))] if majors else [np.nan, np.nan]
        f += list(loo("major|" + code[:2], code)) + list(loo("minor|" + code[:4], code))
        return f

    X = {s: np.array([features(k) for k in keys[s]], float) for s in C.SIDES}
    _, (pd_, pt_) = base.fit_predict(X["train"], np.array([k["correct"] for k in keys["train"]]),
                                     [X["dev"], X["test"]], CLASSES, make=model)
    result = {"features": FEATURES, "rows": {s: len(keys[s]) for s in C.SIDES},
              "unmapped": {s: int((X[s][:, 0] == 0).sum()) for s in C.SIDES},
              "dev": base.report(keys["dev"], pd_, CLASSES, by=("held",))}
    base.dump(Path(a.out, "seniority.dev.jsonl"), "seniority", keys["dev"], pd_, CLASSES)
    base.dump(Path(a.out, "seniority.test.jsonl"), "seniority", keys["test"], pt_, CLASSES)
    Path(a.out, "seniority.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "features"}, indent=1))


if __name__ == "__main__":
    main()
