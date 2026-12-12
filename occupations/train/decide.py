"""Stage C on the Mac: send Stage B rows to the decide readout and score what comes back.

    python3 -m train.decide run   --stage-b DIR --side dev --name NAME=MODEL_DIR ...
    python3 -m train.decide fetch --side dev --name NAME ...
    python3 -m train.decide score --stage-b DIR --side dev --name NAME ... [--out out/decide/dev.json]
    python3 -m train.decide compare --stage-b DIR --side dev --name BASE SYSTEM ...  paired, clustered

`run` puts the side's rows in the bucket once (rows/stage-b-<side>.json: id,
user turn and option letters, never the answer) and submits one decide job
per model through train/hf.py; MODEL_DIR is a folder in the bucket such as
/outputs/merged/e2b-stage-b. Each job writes
preds/stage-b-<side>.json.<name>.decide.json; `fetch` copies them to
out/decide/<name>.json. With --via modal both go through the deployed
halo-predict app instead (`uvx modal deploy train/predict_modal.py`, then
`uvx --from modal python -m train.decide run --via modal ...`): the rows are
staged on the Volume in parts, MODEL_DIR is a Volume folder such as
/mnt/halo/merged/e2b-stage-b, and results land as preds/<name>.decide.json.
`score` turns each
row's label log-probabilities into a softmax at a temperature and reports,
per question type: accuracy, negative log-likelihood, Brier score, expected
calibration error (10 bins), and the coverage at which the most confident
answers reach 95% accuracy (answers ordered by hesitation, the entropy scaled
by the option count). Temperatures: 3.5, LiteRT-LM's calibration for Gemma 4,
and one fitted per type on the first half of the rows (by id), reported on the
second half.
"""
import argparse
import json
import math
import tempfile
from pathlib import Path

TYPES = ("snap", "skill-held", "requirement-level", "fit", "seniority")


def load_rows(stage_b, side):
    rows = []
    for t in TYPES:
        p = Path(stage_b, "rows", t, f"{side}.jsonl")
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.append({"id": r["id"], "type": t, "user": r["messages"][0]["content"],
                         "labels": r["labels"], "correct": r["correct_label"], "lang": r.get("lang"),
                         "tags": r.get("tags", {})})
    return rows


def run(a):
    if getattr(a, "via", "hf") == "modal":
        return run_modal(a)
    from train import hf

    rows = load_rows(a.stage_b, a.side)
    name = f"stage-b-{a.side}.json"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, name)
        f.write_text(json.dumps([{k: r[k] for k in ("id", "user", "labels")} for r in rows],
                                ensure_ascii=False), encoding="utf-8")
        hf.main(["push-rows", name, str(f)])
    print(len(rows), "rows in the bucket as rows/" + name)
    for spec in a.name:
        model, model_dir = spec.split("=", 1)
        hf.main(["submit", "decide", "--rows", name, "--model-dir", model_dir, "--name", model])


def run_modal(a):
    import zlib

    import modal

    rows = load_rows(a.stage_b, a.side)
    packed = zlib.compress(json.dumps([{k: r[k] for k in ("id", "user", "labels")} for r in rows],
                                      ensure_ascii=False).encode(), 9)
    stage = modal.Function.from_name("halo-predict", "stage_rows")
    decide = modal.Function.from_name("halo-predict", "decide")
    size = 1_500_000
    parts = [packed[i : i + size] for i in range(0, len(packed), size)]
    for i, c in enumerate(parts):
        path = stage.remote(f"stage-b-{a.side}", c, i, len(parts))
    print(len(rows), "rows staged at", path)
    for spec in a.name:
        model, model_dir = spec.split("=", 1)
        call = decide.spawn(path, model_dir, f"{model}.decide")
        print(model, call.object_id)


def fetch(a):
    if getattr(a, "via", "hf") == "modal":
        import modal

        vol = modal.Volume.from_name("halo-runs", version=2)
        Path("out/decide").mkdir(parents=True, exist_ok=True)
        for name in a.name:
            data = b"".join(vol.read_file(f"preds/{name}.decide.json"))
            Path("out/decide", f"{name}.json").write_bytes(data)
            print(name, len(json.loads(data)["rows"]), "rows")
        return
    from train import hf

    for name in a.name:
        out = Path("out/decide", f"{name}.json")
        hf.main(["pull", f"preds/stage-b-{a.side}.json.{name}.decide.json", str(out)])
        print(name, len(json.loads(out.read_text(encoding="utf-8"))["rows"]), "rows")


def softmax(lps, t):
    xs = [x / t if x != float("-inf") else float("-inf") for x in lps]
    m = max(xs)
    if m == float("-inf"):
        return [1 / len(xs)] * len(xs)
    es = [math.exp(x - m) if x != float("-inf") else 0.0 for x in xs]
    z = sum(es)
    return [e / z for e in es]


def metrics(items, t):
    """items: (logprobs, labels, correct) per row."""
    n = len(items)
    acc = nll = brier = 0.0
    conf_ok, scored = [], []
    for lps, labels, correct in items:
        p = softmax(lps, t)
        k = labels.index(correct)
        i = max(range(len(p)), key=p.__getitem__)
        ok = i == k
        acc += ok
        nll += -math.log(max(p[k], 1e-12))
        brier += sum((p[j] - (j == k)) ** 2 for j in range(len(p)))
        conf_ok.append((p[i], ok))
        h = -sum(x * math.log(x) for x in p if x > 0) / math.log(len(p))
        scored.append((h, ok))
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        bucket = [(c, o) for c, o in conf_ok if lo < c <= hi or (b == 0 and c == 0)]
        if bucket:
            ece += len(bucket) / n * abs(sum(c for c, _ in bucket) / len(bucket) - sum(o for _, o in bucket) / len(bucket))
    scored.sort(key=lambda x: x[0])
    cover, right = 0, 0
    for j, (_, o) in enumerate(scored, 1):
        right += o
        if right / j >= 0.95:
            cover = j
    return {"rows": n, "accuracy": round(acc / n, 4), "nll": round(nll / n, 4), "brier": round(brier / n, 4),
            "ece": round(ece, 4), "coverage_at_95": round(cover / n, 4)}


def fit_t(items):
    best = min((sum(-math.log(max(softmax(l, t)[lab.index(c)], 1e-12)) for l, lab, c in items), t)
               for t in [x / 10 for x in range(3, 101)])
    return best[1]


def score(a):
    rows = {r["id"]: r for r in load_rows(a.stage_b, a.side)}
    report = {}
    for name in a.name:
        got = json.loads(Path("out/decide", f"{name}.json").read_text(encoding="utf-8"))["rows"]
        by_type = {}
        for g in got:
            r = rows[g["id"]]
            by_type.setdefault(r["type"], []).append((g["id"], (g["logprobs"], r["labels"], r["correct"])))
        out = {}
        for t, items in sorted(by_type.items()):
            items.sort()
            half = len(items) // 2
            fit, held = [x for _, x in items[:half]], [x for _, x in items[half:]]
            tf = fit_t(fit) if fit else 1.0
            out[t] = {"t3.5": metrics([x for _, x in items], 3.5), "t1": metrics([x for _, x in items], 1.0),
                      "fitted_t": tf, "fitted_on_second_half": metrics(held, tf)}
        report[name] = out
        print("==", name)
        for t, m in out.items():
            print(f"  {t:18s} acc {m['t1']['accuracy']:.3f}  nll@1 {m['t1']['nll']:.3f}  "
                  f"ece(T=3.5) {m['t3.5']['ece']:.3f}  T* {m['fitted_t']:.1f} ece(T*) {m['fitted_on_second_half']['ece']:.3f}  "
                  f"cov@95 {m['t1']['coverage_at_95']:.2f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


CLUSTER = {"snap": "concept", "skill-held": "occupation", "requirement-level": "occupation",
           "fit": "profile", "seniority": "code"}


def clusters(stage_b, side):
    """Row id to its cluster: the concept or occupation a row is about (from the m2 side files)."""
    out = {}
    for t, key in CLUSTER.items():
        for line in Path(stage_b, "m2", f"{t}.{side}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["row_id"]] = f"{t}|{r[key]}"
    return out


def correct_flags(name, rows):
    got = json.loads(Path("out/decide", f"{name}.json").read_text(encoding="utf-8"))["rows"]
    flags = {}
    for g in got:
        r = rows[g["id"]]
        lps = g["logprobs"]
        i = max(range(len(lps)), key=lps.__getitem__)
        flags[g["id"]] = float(r["labels"][i] == r["correct"])
    return flags


def paired(a_ok, b_ok, keys, n=2000, seed=0):
    """Mean of a minus mean of b, with a 95% interval resampling clusters."""
    import random

    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    gl = list(groups.values())
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        pick = [i for _ in gl for i in gl[rng.randrange(len(gl))]]
        diffs.append(sum(a_ok[i] - b_ok[i] for i in pick) / len(pick))
    diffs.sort()
    d = sum(a_ok[i] - b_ok[i] for i in range(len(keys))) / len(keys)
    return {"diff": round(d, 4), "lo": round(diffs[int(0.025 * n)], 4), "hi": round(diffs[int(0.975 * n) - 1], 4),
            "clusters": len(gl), "rows": len(keys)}


def compare(a):
    rows = {r["id"]: r for r in load_rows(a.stage_b, a.side)}
    cl = clusters(a.stage_b, a.side)
    base, systems = a.name[0], a.name[1:]
    fb = correct_flags(base, rows)
    report = {}
    for sname in systems:
        fs = correct_flags(sname, rows)
        report[sname] = {}
        for t in TYPES:
            ids = sorted(i for i in fs if rows[i]["type"] == t)
            report[sname][t] = paired([fs[i] for i in ids], [fb[i] for i in ids], [cl[i] for i in ids])
            r = report[sname][t]
            print(f"{sname} minus {base}  {t:18s} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  "
                  f"{r['clusters']} clusters, {r['rows']} rows")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "fetch", "score", "compare"))
    p.add_argument("--stage-b")
    p.add_argument("--side", default="dev")
    p.add_argument("--via", choices=("hf", "modal"), default="hf", help="run and fetch: where the readout runs")
    p.add_argument("--name", nargs="+", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    {"run": run, "fetch": fetch, "score": score, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
