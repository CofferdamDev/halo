"""Decision 0120 ruling 1's bake-off: two generator families on the same concepts, scored from local sources.

    python3 -m layer.bakeoff --run bakeoff-1 --models gemma qwen

Reads out/layer/<run>.<model>/ after layer.checks has run on each (layer.jsonl,
parse.json, raw.meta.json). The score that picks the generator is English
against official titles: how many O*NET titles that the ESCO-O*NET crosswalk
ties to an occupation, and that are none of its ESCO labels (the generators
never saw them), each model reproduces (layer.sample.onet_gold). CBO and SINCO
score es and pt once those files are imported; until then es and pt are read
through the checks and the two families' agreement. Writes
out/layer/<run>.bakeoff.md.
"""
import argparse
import json
from collections import Counter, defaultdict

from lib.paths import LANGS, OUT

from .checks import probe_hits
from .concepts import fold
from .sample import onet_gold


def load(run, model):
    folder = OUT / "layer" / f"{run}.{model}"
    entries = [json.loads(l) for l in (folder / "layer.jsonl").read_text(encoding="utf-8").splitlines()]
    parse = json.loads((folder / "parse.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "raw.meta.json").read_text(encoding="utf-8"))
    return entries, parse, meta


def key(e):
    return (e["concept"], e["lang"], fold(e["text"]))


def score(run, models):
    concepts = json.loads((OUT / "layer" / run / "concepts.json").read_text(encoding="utf-8"))
    onet_concepts = {u for u, w in concepts.items() if w == "onet"}
    gold = {u: t for u, t in onet_gold().items() if u in onet_concepts}
    rep = {u: t for u, t in onet_gold(reported=True).items() if u in onet_concepts}
    n_gold, n_rep = sum(len(t) for t in gold.values()), sum(len(t) for t in rep.values())
    data = {m: load(run, m) for m in models}
    keys = {m: {key(e) for e in data[m][0]} for m in models}
    out = {}
    for m in models:
        entries, parse, meta = data[m]
        en_onet = [e for e in entries if e["lang"] == "en" and e["concept"] in gold]
        hit = {(e["concept"], fold(e["text"])) for e in en_onet if fold(e["text"]) in gold[e["concept"]]}
        hit_rep = {(e["concept"], fold(e["text"])) for e in en_onet if fold(e["text"]) in rep.get(e["concept"], ())}
        other = [o for o in models if o != m]
        agree = [e for e in entries if any(key(e) in keys[o] for o in other)]
        out[m] = {
            "model": meta.get("model"), "revision": meta.get("revision"),
            "concepts": parse["concepts"], "labels": len(entries),
            "by_lang": {lang: sum(e["lang"] == lang for e in entries) for lang in LANGS},
            "dropped": parse["drops"],
            "onet_titles_reproduced": len(hit), "onet_titles": n_gold,
            "onet_recall": round(len(hit) / n_gold, 4) if n_gold else None,
            "onet_precision": round(len(hit) / len(en_onet), 4) if en_onet else None,
            "onet_reported_reproduced": len(hit_rep), "onet_reported": n_rep,
            "active": sum(e["state"] == "active" for e in entries),
            "ambiguous": sum(e["state"] == "ambiguous" for e in entries),
            "reasons": dict(Counter(r for e in entries for r in e["reasons"]).most_common()),
            "agreement": round(len(agree) / len(entries), 4) if entries else None,
            "agreement_by_lang": {lang: round(sum(e["lang"] == lang for e in agree)
                                              / max(1, sum(e["lang"] == lang for e in entries)), 4) for lang in LANGS},
            "probe_exact_right": sum(ok for _, _, ok in probe_hits(entries)),
            "probe_exact_wrong": sum(not ok for _, _, ok in probe_hits(entries)),
            "prompt_tokens": meta.get("prompt_tokens"), "output_tokens": meta.get("output_tokens"),
            "load_s": meta.get("load_s"), "generate_s": meta.get("generate_s"),
        }
    return out


def render(run, res):
    models = list(res)
    rows = [("generator", "model"), ("labels proposed", "labels"), ("O*NET titles reproduced (en)", "onet_titles_reproduced"),
            ("of held-out O*NET titles", "onet_titles"), ("O*NET recall", "onet_recall"),
            ("O*NET precision (hits / en labels on those concepts)", "onet_precision"),
            ("reported O*NET titles reproduced (en)", "onet_reported_reproduced"),
            ("of held-out reported titles", "onet_reported"), ("active", "active"),
            ("ambiguous", "ambiguous"), ("agreement with the other family", "agreement"),
            ("probe phrases now an exact label, right concept", "probe_exact_right"),
            ("probe phrases now an exact label, wrong concept", "probe_exact_wrong"),
            ("output tokens", "output_tokens"), ("generation seconds", "generate_s"), ("load seconds", "load_s")]
    lines = [f"# Generator bake-off, run {run}", "",
             "Decision 0120 ruling 1. English is scored against held-out O*NET titles through the ESCO-O*NET crosswalk; "
             "es and pt only through the checks and the two families' agreement until CBO and SINCO are imported.", "",
             "| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for name, k in rows:
        lines.append(f"| {name} | " + " | ".join(str(res[m][k]) for m in models) + " |")
    for k in ("by_lang", "agreement_by_lang", "reasons", "dropped"):
        lines.append(f"| {k} | " + " | ".join(json.dumps(res[m][k], ensure_ascii=False) for m in models) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--models", nargs="+", default=["gemma", "qwen"])
    a = p.parse_args(argv)
    res = score(a.run, a.models)
    text = render(a.run, res)
    (OUT / "layer" / f"{a.run}.bakeoff.md").write_text(text, encoding="utf-8")
    (OUT / "layer" / f"{a.run}.bakeoff.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(text)


if __name__ == "__main__":
    main()
