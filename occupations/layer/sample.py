"""The concepts of a generator run and its requests file.

    python3 -m layer.sample --run sample-1 [--size 200]   the probe's concepts, their neighbours, thin concepts
    python3 -m layer.sample --run bakeoff-1 --bakeoff     ~300: the probe's, occupations with O*NET titles, thin skills
    python3 -m layer.sample --run thin-1 --thin           every concept thin in es or pt (layer.coverage)

Writes out/layer/<run>/requests.jsonl (one request per concept: id, user,
schema, max_tokens) and concepts.json (each concept and why it is in the run).
The sample takes (1) the concepts the probe expected or wrongly chose, (2) up
to four occupations of the same ISCO unit group as each of those, nearest by
label words, and (3) the rest drawn at random, half occupations and half
skills, from the concepts thin in es or pt (out/layer/coverage.jsonl, from
layer.coverage). The probe's phrases are not read here: only the concepts its
fixture names.

The bake-off (decision 0120 ruling 1) takes the probe's concepts, 150
occupations that hold O*NET titles through the ESCO-O*NET crosswalk which are
none of their ESCO labels (the held-out official titles that score the
generators in English, layer.bakeoff), and thin skills to 300.
"""
import argparse
import json
import random
from pathlib import Path

from lib import esco
from lib.paths import OUT

from . import concepts as C
from . import prompt as P

PROBE = Path(__file__).resolve().parent / "probe_set.json"
# Concepts the probe's verdicts named wrongly (probe-2026-12-09.md), by English preferred label.
PROBE_WRONG = ("second officer", "cook", "ordinary seaman", "engine minder", "marine engineer", "marine mechanic")
SEED = "layer-sample-v1"


def probe_concepts():
    rows = json.loads(PROBE.read_text(encoding="utf-8"))["rows"]
    out = {u for r in rows for u in r["expected"]}
    occ = esco.occupations("en")
    out |= {u for u, r in occ.items() if esco.pref(r) in PROBE_WRONG}
    return sorted(out)


def thin():
    path = OUT / "layer" / "coverage.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python3 -m layer.coverage first")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["thin"] and r["concept"] in C.closed_list()]


def choose(size):
    why = {}
    for u in probe_concepts():
        why[u] = "probe"
    occ = esco.occupations("en")
    for u in list(why):
        if C.kind_of(u) != "occupation":
            continue
        group = [v for v, r in occ.items() if r["iscoGroup"] == occ[u]["iscoGroup"]]
        for v in C._closest(u, group, "occupation", n=4):
            why.setdefault(v, "probe-neighbour")
    pool = {k: sorted({r["concept"] for r in thin() if r["kind"] == k} - set(why)) for k in C.KINDS}
    rng = random.Random(SEED)
    left = max(0, size - len(why))
    for i, k in enumerate(C.KINDS):
        n = left // 2 + (left % 2 if i == 0 else 0)
        for u in rng.sample(pool[k], n):
            why[u] = "thin"
    return why


def onet_gold(reported=False):
    """occupation URI -> folded O*NET titles the crosswalk ties to it that are none of its ESCO labels.

    With `reported`, only the titles O*NET's sample of reported job titles lists
    (what workers wrote), a narrower and more telling gold than every job title.
    """
    from .checks import onet_reported, onet_titles

    out = {}
    for title, uris in (onet_reported() if reported else onet_titles()).items():
        for u in uris:
            if title not in C.existing_folds(u):
                out.setdefault(u, set()).add(title)
    return out


def bakeoff(size=300, occupations=150):
    why = {u: "probe" for u in probe_concepts()}
    rng = random.Random(SEED + "-bakeoff")
    gold = onet_gold()
    pool = sorted(u for u, t in gold.items() if len(t) >= 3 and u not in why)
    for u in rng.sample(pool, occupations):
        why[u] = "onet"
    skills = sorted({r["concept"] for r in thin() if r["kind"] == "skill"} - set(why))
    for u in rng.sample(skills, max(0, size - len(why))):
        why[u] = "thin"
    return why


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--thin", action="store_true")
    p.add_argument("--bakeoff", action="store_true")
    a = p.parse_args(argv)
    if a.thin:
        why = {r["concept"]: "thin" for r in thin()}
    elif a.bakeoff:
        why = bakeoff(a.size if a.size != 200 else 300)
    else:
        why = choose(a.size)
    folder = OUT / "layer" / a.run
    folder.mkdir(parents=True, exist_ok=True)
    hidden = 0
    with open(folder / "requests.jsonl", "w", encoding="utf-8") as f:
        for u in why:
            r = P.request(u)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for u in why:
        hidden += C.context(u)["hidden_labels"]
    (folder / "concepts.json").write_text(json.dumps(why, indent=1) + "\n", encoding="utf-8")
    counts = {}
    for u, w in why.items():
        key = f"{w}:{C.kind_of(u)}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"run": a.run, "concepts": len(why), "by_reason": counts,
                      "held_out_labels_hidden": hidden}, indent=1))


if __name__ == "__main__":
    main()
