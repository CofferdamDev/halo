"""M2 for skill held and requirement level: does ESCO list this skill for this occupation, and how?

    ../.venv/bin/python -m m2.pairs --stage-b out/stage-b [--out out/m2]

A pair (occupation, skill) is scored from what the engine knows without the
pair's own relation: ESCO's relations among TRAIN concepts only (a held-out
occupation's or skill's relations are what the eval holds out), and the stock
label vectors. Features:

  neighbours  the K nearest train occupations by label centroid: how many of
              them (weighted by closeness) list the skill, as essential or
              optional; the nearest one's answer; how close they are
  skill side  how close the skill is to the skills those neighbours list
              (the skill itself left out), overall and among essential ones;
              how common its nearest train skills are
  direct      occupation-to-skill cosine; ESCO's skill type and reuse level;
              whether the skill has train relations at all ('seen')

A train row must look like an eval row, or the model learns evidence it will
not have: so its occupation's held-out unit is left out of its neighbours,
by hash either its ISCO-08 minor group (as eval_a holds out) or its ESCO
subtree (as eval_b does), and for SKILL_UNSEEN of the train pairs, by hash,
the skill is treated as held out (no neighbour may list it: the held-out-
skill rows). One model per type, fitted on train; dev only measures.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lib import esco
from stageb import common as C
from evalset.sources import minor_group
from . import base

K = 20               # neighbours read
K_SKILLS = 10        # neighbours whose skill lists the skill side reads
TAU = 0.05           # neighbour weight exp((cos - best) / TAU)
SKILL_UNSEEN = 0.4   # share of train pairs whose skill is treated as held out (dev 39%, test 45%)
REUSE = ("transversal", "cross-sector", "sector-specific", "occupation-specific")
FEATURES = (["seen", "cos_mean", "cos_pref", "nb_cos1", "nb_cos_mean", "nb_yes", "nb_ess", "nb_opt", "nb1_yes",
             "nb_count", "sk_best", "sk_best_ess", "sk_top3", "sk_weighted", "sk_union", "pop", "pop_near",
             "knowledge"] + ["reuse_" + r for r in REUSE])
TYPES = {"skill-held": ["no", "yes"], "requirement-level": ["essential", "optional", "not required"]}


class Evidence:
    def __init__(self, stage_b):
        v = base.vectors(stage_b)
        self.ouris, self.omean, self.opref = v[C.OCCUPATION]
        self.suris, self.smean, self.spref = v[C.SKILL]
        self.oi = {u: i for i, u in enumerate(self.ouris)}
        self.si = {u: i for i, u in enumerate(self.suris)}
        self.train_occ = [u for u in self.ouris if C.concept_side(C.OCCUPATION, u) == "train"]
        self.train_skill = {u for u in self.suris if C.concept_side(C.SKILL, u) == "train"}
        self.T = np.array([self.oi[u] for u in self.train_occ])
        self.ti = {u: i for i, u in enumerate(self.train_occ)}
        self.T_minor = np.array([minor_group(u) for u in self.train_occ])
        self.T_root = np.array([esco.occupation_root(u) for u in self.train_occ])
        by_occ, _ = esco.relations()
        self.R = {o: {s: r for s, r, _ in by_occ.get(o, []) if s in self.train_skill} for o in self.train_occ}
        pop = defaultdict(int)
        for o in self.train_occ:
            for s in self.R[o]:
                pop[s] += 1
        self.pop = pop
        self.ts = np.array(sorted(self.si[s] for s in self.train_skill))
        self.skills = esco.skills("en")

    def masked(self, o, family):
        """The train occupations a row may not read: the occupation itself and, when `family`
        (a train row made to look like a held-out family's), its minor group or ESCO subtree."""
        mask = np.zeros(len(self.T), bool)
        if o in self.ti:
            mask[self.ti[o]] = True
        if family:
            if base.stable(o + "|family") < 0.5:
                mask |= self.T_minor == minor_group(o)
            else:
                mask |= self.T_root == esco.occupation_root(o)
        return mask

    def neighbours(self, mask, o):
        """(indices into train_occ, cosines) of the K nearest train occupations not masked."""
        sims = np.where(mask, -np.inf, self.omean[self.T] @ self.omean[self.oi[o]])
        top = np.argpartition(-sims, K)[:K]
        top = top[np.argsort(-sims[top], kind="stable")]
        return top, sims[top]

    def features(self, k):
        o, s, side = k["occupation"], k["skill"], k["side"]
        if o not in self.oi or s not in self.si:
            return None
        unseen_mode = side == "train" and base.stable(k["pair_key"] + "|unseen") < SKILL_UNSEEN
        seen = s in self.train_skill and not unseen_mode
        # A train row imitates a held-out family's row (family masked) or, in unseen mode, a
        # held-out-skill row, whose occupation is a train one: only the occupation is masked.
        mask = self.masked(o, side == "train" and not unseen_mode)
        top, cos = self.neighbours(mask, o)
        hidden = [self.R[self.train_occ[t]] for t in np.flatnonzero(mask)]

        def pop(x):
            """Train occupations listing x, less those this row may not read."""
            return self.pop.get(x, 0) - sum(x in r for r in hidden)
        w = np.exp((cos - cos[0]) / TAU)
        rels = [self.R[self.train_occ[t]] for t in top]
        has = np.array([s in r for r in rels], float) if seen else np.zeros(K)
        ess = np.array([r.get(s) == "essential" for r in rels], float) if seen else np.zeros(K)
        sv = self.smean[self.si[s]]
        union, union_ess, per = set(), set(), []
        for r, wt in zip(rels[:K_SKILLS], w[:K_SKILLS]):
            others = [x for x in r if x != s]
            union.update(others)
            union_ess.update(x for x in others if r[x] == "essential")
            vs = [self.si[x] for x in others if x in self.si]
            per.append(float((self.smean[vs] @ sv).max()) if vs else 0.0)
        ul = [self.si[x] for x in union if x in self.si]
        uc = np.sort(self.smean[ul] @ sv)[::-1] if ul else np.zeros(1)
        ue = [self.si[x] for x in union_ess if x in self.si]
        near = self.smean[self.ts] @ sv
        near[self.ts == self.si[s]] = -np.inf
        nearest = self.ts[np.argpartition(-near, 5)[:5]]
        row = self.skills.get(s, {})
        reuse = row.get("reuseLevel", "") or ""
        return ([float(seen), float(self.omean[self.oi[o]] @ sv), float(self.opref[self.oi[o]] @ self.spref[self.si[s]]),
                 float(cos[0]), float(cos.mean()), float((w * has).sum() / w.sum()), float((w * ess).sum() / w.sum()),
                 float((w * (has - ess)).sum() / w.sum()), float(has[0]), float(has.mean()),
                 float(uc[0]), float((self.smean[ue] @ sv).max()) if ue else 0.0, float(uc[:3].mean()),
                 float(np.dot(w[:K_SKILLS], per) / w[:K_SKILLS].sum()), float(np.log1p(len(union))),
                 float(np.log1p(pop(s))) if seen else 0.0,
                 float(np.mean([np.log1p(pop(self.suris[i])) for i in nearest])),
                 float("knowledge" in (row.get("skillType") or ""))]
                + [float(r in reuse) for r in REUSE])


def matrix(ev, keys, cache):
    """Features per key; a pair without vectors gets NaN features (the model's missing value), so
    every row still has an answer."""
    X, missing = [], 0
    for k in keys:
        if k["pair_key"] not in cache:
            cache[k["pair_key"]] = ev.features(k)
        f = cache[k["pair_key"]]
        missing += f is None
        X.append([np.nan] * len(FEATURES) if f is None else f)
    return np.array(X, float), keys, missing


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage-b", required=True)
    p.add_argument("--out", default="out/m2")
    a = p.parse_args(argv)
    ev = Evidence(a.stage_b)
    result, cache = {"features": FEATURES}, {}   # the two types share their pairs
    for qtype, classes in TYPES.items():
        data = {side: matrix(ev, base.load(a.stage_b, qtype, side), cache) for side in C.SIDES}
        Xt, kt, _ = data["train"]
        yt = np.array([k["correct"] for k in kt])
        m, (pd_, pt_) = base.fit_predict(Xt, yt, [data["dev"][0], data["test"][0]], classes)
        kd = data["dev"][1]
        result[qtype] = {"rows": {s: len(data[s][1]) for s in C.SIDES},
                         "missing_vectors": {s: data[s][2] for s in C.SIDES},
                         "dev": base.report(kd, pd_, classes)}
        base.dump(Path(a.out, f"{qtype}.dev.jsonl"), qtype, kd, pd_, classes)
        base.dump(Path(a.out, f"{qtype}.test.jsonl"), qtype, data["test"][1], pt_, classes)
        print(qtype, json.dumps(result[qtype], indent=1))
    Path(a.out, "pairs.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
