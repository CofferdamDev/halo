"""The cascade: M2 answers what it is sure of, M3 (System One) the rest.

    ../.venv/bin/python -m m2.cascade --stage-b DIR --m2 out/m2/snap.dev.jsonl --m3 out/decide/e2b-stage-b.json
    ../.venv/bin/python -m m2.cascade --type fit --stage-b DIR --m2 out/m2/fit.dev.jsonl --m3 ... --out out/m2/cascade.fit.json

M2 answers its best value when its probability is at least `hi`, and hands
the row to M3 below; for the snap it also answers "none" when its best
candidate's probability is at most `lo` (another type has no "none", so `lo`
stays off). M3 answers its most likely letter. The rows' cluster is the dump's
'concept' (m2.base.CLUSTER). The two thresholds are chosen on one half of dev (rows split by
concept, so a concept's rows stay together) and scored on the other, both ways
round, so every row is answered by thresholds that did not see it. Reported
against M2 alone and M3 alone on the same rows, with intervals that resample
concepts.
"""
import argparse
import json
import random
import zlib
from pathlib import Path


def load(a):
    rows = {}
    for line in Path(a.stage_b, "rows", a.type, "dev.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[r["id"]] = r
    m2 = {}
    for line in Path(a.m2).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        m2[r["row_id"]] = r
    m3 = {}
    for g in json.loads(Path(a.m3).read_text(encoding="utf-8"))["rows"]:
        if g["id"] in rows:
            lps = g["logprobs"]
            m3[g["id"]] = rows[g["id"]]["values"][max(range(len(lps)), key=lps.__getitem__)]
    items = []
    for i, r in rows.items():
        m = m2[i]
        items.append({"id": i, "concept": m["concept"], "truth": r["correct_value"], "m2_best": m["best"],
                      "p": m["p_max"], "t": m["threshold"], "m3": m3[i]})
    return items


def answer(it, lo, hi):
    if it["p"] >= hi:
        return it["m2_best"], "m2"
    if it["p"] <= lo:
        return "none", "m2"
    return it["m3"], "m3"


def acc(items, lo, hi):
    return sum(answer(it, lo, hi)[0] == it["truth"] for it in items) / len(items)


def tune(items, snap=True):
    grid = [x / 100 for x in range(0, 101, 2)]
    los, his = (grid, grid) if snap else ([-1.0], grid + [1.01])   # hi 1.01: every row to M3
    return max(((acc(items, lo, hi), lo, hi) for lo in los for hi in his if lo < hi),
               key=lambda x: x[0])[1:]


def ci(a_ok, b_ok, keys, n=2000, seed=0):
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    gl, rng, diffs = list(groups.values()), random.Random(seed), []
    for _ in range(n):
        pick = [i for _ in gl for i in gl[rng.randrange(len(gl))]]
        diffs.append(sum(a_ok[i] - b_ok[i] for i in pick) / len(pick))
    diffs.sort()
    d = sum(a_ok) / len(a_ok) - sum(b_ok) / len(b_ok)
    return {"diff": round(d, 4), "lo": round(diffs[int(0.025 * n)], 4), "hi": round(diffs[int(0.975 * n) - 1], 4)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--type", default="snap")
    p.add_argument("--stage-b", required=True)
    p.add_argument("--m2", required=True)
    p.add_argument("--m3", required=True)
    p.add_argument("--out", default="out/m2/cascade.json")
    a = p.parse_args(argv)
    items = load(a)
    half = lambda it: zlib.crc32(it["concept"].encode()) % 2
    out, chosen = [], []
    for k in (0, 1):
        lo, hi = tune([it for it in items if half(it) == k], a.type == "snap")
        chosen.append({"tuned_on_half": k, "lo": lo, "hi": hi})
        for it in items:
            if half(it) != k:
                ans, who = answer(it, lo, hi)
                m2_alone = it["m2_best"] if it["p"] >= it["t"] else "none"
                out.append((it, ans == it["truth"], who, m2_alone == it["truth"], it["m3"] == it["truth"]))
    n = len(out)
    keys = [o[0]["concept"] for o in out]
    casc = [float(o[1]) for o in out]
    m2a = [float(o[3]) for o in out]
    m3a = [float(o[4]) for o in out]
    res = {
        "rows": n,
        "thresholds": chosen,
        "cascade": round(sum(casc) / n, 4),
        "m2_alone": round(sum(m2a) / n, 4),
        "m3_alone": round(sum(m3a) / n, 4),
        "share_to_m3": round(sum(o[2] == "m3" for o in out) / n, 4),
        "m2_accuracy_where_it_answers": round(sum(o[1] for o in out if o[2] == "m2") / max(1, sum(o[2] == "m2" for o in out)), 4),
        "m3_accuracy_where_it_answers": round(sum(o[1] for o in out if o[2] == "m3") / max(1, sum(o[2] == "m3" for o in out)), 4),
        "cascade_minus_m3": ci(casc, m3a, keys),
        "cascade_minus_m2": ci(casc, m2a, keys),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
