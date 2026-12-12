"""How many labels each concept has in en, es and pt, and which are thin in es and pt (no model, free).

    python3 -m layer.coverage [--index out/m1/halo/eval/labels.jsonl]

Two counts per concept and language:
- `esco`: ESCO v1.2.1's own labels (preferred, alternative, hidden; distinct
  after folding);
- `index`: the labels of the search index (M1's label file, built from the
  registry's vector metadata: ESCO plus the US layer's O*NET titles in en).

A concept is thin in a language when the index holds at most THIN labels for
it there. Thin concepts are ranked by their gap: the English count against the
language's own, so a concept with many English names and one Portuguese name
comes first. Writes out/layer/coverage.jsonl (one row per concept) and
out/layer/coverage.md (the summary and the 50 widest gaps per language and kind).
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from lib import esco
from lib.paths import LANGS, OUT

from . import concepts as C
from .concepts import fold

THIN = 1
BUCKETS = ((0, "0"), (1, "1"), (2, "2"), (5, "3-5"), (10, "6-10"), (10**9, ">10"))


def bucket(n):
    return next(name for top, name in BUCKETS if n <= top)


def esco_counts():
    out = {}
    for kind in C.KINDS:
        for lang in LANGS:
            for uri, row in C.table(kind, lang).items():
                labs = {fold(esco.pref(row))} | {fold(x) for x in esco.other_labels(row)}
                out.setdefault(uri, {"kind": kind})[lang] = len(labs - {""})
    return out


def index_counts(path):
    out = defaultdict(lambda: defaultdict(set))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["concept"]][r["lang"]].add(fold(r["label"]))
    return {u: {lang: len(v[lang]) for lang in LANGS} for u, v in out.items()}


def rows(index_path):
    ec, ic = esco_counts(), index_counts(index_path)
    occ = esco.occupations("en")
    groups = esco.isco_groups("en")
    out = []
    for uri in sorted(ec):
        kind = ec[uri]["kind"]
        r = {"concept": uri, "kind": kind, "label": esco.pref(C.table(kind, "en")[uri])}
        r["esco"] = {lang: ec[uri][lang] for lang in LANGS}
        r["index"] = {lang: ic.get(uri, {}).get(lang, 0) for lang in LANGS}
        r["thin"] = [lang for lang in ("es", "pt") if r["index"][lang] <= THIN]
        r["gap"] = {lang: r["index"]["en"] - r["index"][lang] for lang in ("es", "pt")}
        if kind == "occupation":
            r["isco_major"] = groups.get(occ[uri]["iscoGroup"][:1], "")
        out.append(r)
    return out


def summary(rs):
    lines = ["# Label coverage of ESCO v1.2.1 in en, es and pt", "",
             "Decision 0120, phase 1, step 1 (local sources only, no model). Built by `python3 -m layer.coverage`.", "",
             f"{len(rs):,} concepts. `index` counts the search index's labels (M1's label file, the registry's "
             "vector metadata: ESCO plus the US layer's O*NET titles in en); `esco` counts ESCO's own labels. "
             f"Thin: at most {THIN} index label in the language. "
             f"{sum(not any(r['index'].values()) for r in rs)} ESCO concepts are not in the index at all.", ""]
    tot = {lang: sum(r["index"][lang] for r in rs) for lang in LANGS}
    lines += ["## Totals", "", "| | en | es | pt |", "|---|---|---|---|",
              "| index labels | " + " | ".join(f"{tot[l]:,}" for l in LANGS) + " |",
              "| ESCO labels | " + " | ".join(f"{sum(r['esco'][l] for r in rs):,}" for l in LANGS) + " |"]
    for kind in C.KINDS:
        k = [r for r in rs if r["kind"] == kind]
        lines.append(f"| {kind}s: median index labels | "
                     + " | ".join(str(statistics.median(r["index"][l] for r in k)) for l in LANGS) + " |")
    lines += ["", "## Index labels per concept", "",
              "| kind | lang | " + " | ".join(n for _, n in BUCKETS) + " |",
              "|---|---|" + "---|" * len(BUCKETS)]
    for kind in C.KINDS:
        for lang in LANGS:
            c = Counter(bucket(r["index"][lang]) for r in rs if r["kind"] == kind)
            lines.append(f"| {kind} | {lang} | " + " | ".join(f"{c[n]:,}" for _, n in BUCKETS) + " |")
    lines += ["", "## Thin concepts", "", "| kind | thin in es | thin in pt | thin in both | of |", "|---|---|---|---|---|"]
    for kind in C.KINDS:
        k = [r for r in rs if r["kind"] == kind]
        lines.append(f"| {kind} | {sum('es' in r['thin'] for r in k):,} | {sum('pt' in r['thin'] for r in k):,} | "
                     f"{sum(len(r['thin']) == 2 for r in k):,} | {len(k):,} |")
    occ_thin = Counter(r["isco_major"] for r in rs if r["kind"] == "occupation" and "pt" in r["thin"])
    occ_all = Counter(r["isco_major"] for r in rs if r["kind"] == "occupation")
    lines += ["", "Occupations thin in pt by ISCO major group:", "", "| ISCO major group | thin in pt | of |", "|---|---|---|"]
    for g, n in occ_all.most_common():
        lines.append(f"| {g} | {occ_thin[g]:,} | {n:,} |")
    for lang in ("es", "pt"):
        for kind in C.KINDS:
            top = sorted((r for r in rs if r["kind"] == kind and lang in r["thin"]),
                         key=lambda r: (-r["gap"][lang], r["label"]))[:50]
            lines += ["", f"## Widest gaps, {kind}s thin in {lang} (first 50)", "",
                      "| # | concept (en) | en | es | pt |", "|---|---|---|---|---|"]
            for i, r in enumerate(top, 1):
                lines.append(f"| {i} | {r['label']} | {r['index']['en']} | {r['index']['es']} | {r['index']['pt']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--index", default=str(C.eval_dir() / "labels.jsonl"))
    a = p.parse_args(argv)
    rs = rows(a.index)
    folder = OUT / "layer"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "coverage.jsonl", "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (folder / "coverage.md").write_text(summary(rs), encoding="utf-8")
    print(folder / "coverage.md")


if __name__ == "__main__":
    main()
