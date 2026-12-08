"""M2 for occupation fit: is a job title the profile's occupation, another of its ISCO-08 unit
group, or another group?

    ../.venv/bin/python -m m2.fit --stage-b out/stage-b [--out out/m2]

The job title is searched in the stock occupation label vectors, as the snap
does: over the labels the row's view allows, less the title's own label (same
slug, any concept). Each occupation scores its best label; the profile's
occupation, the rest of its unit group, the rest of its minor group and the
others are then compared: their best cosines, the profile's rank, what the top
two hits are to the profile, and the softmax mass of each part. ISCO-08 codes
are the registry's metadata, which the Worker has for every occupation. One
model, fitted on train; dev only measures.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from lib import esco
from stageb import common as C, registry
from stageb.snap import fold
from . import base

TAU = 0.02
CLASSES = ["fit", "related", "other"]
PARTS = ("same", "unit", "minor", "far")
FEATURES = (["c_profile", "log_rank_profile", "c_top1", "margin_profile", "c_unit", "c_minor", "c_far",
             "margin_unit", "log_unit_size", "found"]
            + [f"top1_{x}" for x in PARTS] + [f"top2_{x}" for x in PARTS] + [f"mass_{x}" for x in PARTS])
TITLE = re.compile(r'^Job title: "(.*)"\nProfile occupation', re.S)


def job_title(row):
    text = row["messages"][0]["content"].split('Input:\n"""\n', 1)[1].split('\n"""\n', 1)[0]
    return TITLE.match(text).group(1)


class Search:
    def __init__(self):
        x16, meta = registry.load()
        idx = np.array([i for i, m in enumerate(meta) if m["kind"] == C.OCCUPATION])
        self.sub = x16[idx].astype(np.float32)
        self.concepts = [meta[i]["concept"] for i in idx]
        self.labels = [fold(meta[i]["label"]) for i in idx]
        self.langs = [meta[i]["lang"] for i in idx]
        self.uris, starts = [], []
        for j, c in enumerate(self.concepts):
            if not self.uris or c != self.uris[-1]:
                self.uris.append(c)
                starts.append(j)
        self.starts = np.array(starts)
        self.ci = {u: i for i, u in enumerate(self.uris)}
        occ = esco.occupations("en")
        self.unit = np.array([occ[u]["iscoGroup"] if u in occ else "" for u in self.uris])
        self.minor = np.array([u[:3] for u in self.unit])
        self.view = {side: np.array([not C.in_view(C.OCCUPATION, c, side) for c in self.concepts])
                     for side in C.SIDES}
        self.by_label = {}
        for j, lab in enumerate(self.labels):
            self.by_label.setdefault(lab, []).append(j)

    def own_vector(self, job, lang, title):
        """The registry vector of the title: the job's label in that language with the title's slug."""
        f = fold(title)
        for j in self.by_label.get(f, []):
            if self.concepts[j] == job and self.langs[j] == lang:
                return j
        return None

    def features(self, keys, titles):
        out = []
        for b in range(0, len(keys), 256):
            part = list(zip(keys[b:b + 256], titles[b:b + 256]))
            own = [self.own_vector(k["job"], k["lang"], t) for k, t in part]
            have = [n for n, j in enumerate(own) if j is not None]
            sims = self.sub[[own[n] for n in have]] @ self.sub.T if have else None
            for n, (k, t) in enumerate(part):
                if own[n] is None:
                    out.append([np.nan] * (len(FEATURES) - 1 - 4 * 3) + [0.0] + [np.nan] * 12)
                    continue
                s = sims[have.index(n)]
                s[self.view[k["side"]]] = -np.inf
                s[self.by_label[fold(t)]] = -np.inf
                best = np.maximum.reduceat(s, self.starts)
                p = self.ci[k["profile"]]
                g = self.unit[p]
                part_of = np.where(np.arange(len(best)) == p, 0,
                                   np.where(self.unit == g, 1, np.where(self.minor == g[:3], 2, 3)))
                order = np.argsort(-best, kind="stable")
                fin = np.isfinite(best)
                z = np.where(fin, np.exp((best - best[order[0]]) / TAU), 0.0)
                mass = [z[part_of == i].sum() / z.sum() for i in range(4)]

                def top(i):
                    return [float(part_of[order[i]] == x) for x in range(4)]

                def best_of(i):
                    m = (part_of == i) & fin
                    return float(best[m].max()) if m.any() else 0.0

                rank = int(np.where(order == p)[0][0])
                cp = float(best[p]) if fin[p] else 0.0
                out.append([cp, np.log1p(rank), float(best[order[0]]), cp - float(best[order[0]]),
                            best_of(1), best_of(2), best_of(3), best_of(1) - float(best[order[0]]),
                            np.log1p(int((part_of == 1).sum())), 1.0] + top(0) + top(1) + mass)
        return np.array(out, float)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage-b", required=True)
    p.add_argument("--out", default="out/m2")
    a = p.parse_args(argv)
    search = Search()
    data = {}
    for side in C.SIDES:
        keys = base.load(a.stage_b, "fit", side)
        rows = {}
        with open(Path(a.stage_b, "rows", "fit", f"{side}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows[r["id"]] = job_title(r)
        X = search.features(keys, [rows[k["row_id"]] for k in keys])
        data[side] = (X, keys)
    Xt, kt = data["train"]
    _, (pd_, pt_) = base.fit_predict(Xt, np.array([k["correct"] for k in kt]),
                                     [data["dev"][0], data["test"][0]], CLASSES)
    kd = data["dev"][1]
    result = {"features": FEATURES,
              "rows": {s: len(data[s][1]) for s in C.SIDES},
              "title_vector_missing": {s: int((data[s][0][:, FEATURES.index("found")] == 0).sum()) for s in C.SIDES},
              "dev": base.report(kd, pd_, CLASSES)}
    base.dump(Path(a.out, "fit.dev.jsonl"), "fit", kd, pd_, CLASSES)
    base.dump(Path(a.out, "fit.test.jsonl"), "fit", data["test"][1], pt_, CLASSES)
    Path(a.out, "fit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
