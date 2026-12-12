"""Decision 0120 rule 3's checks on a generator run, from local sources only.

    python3 -m layer.checks --run sample-1 --prepare   parse raw.jsonl, local checks, describe.in.json
    uvx modal run train/layer_modal.py --stage describe --run sample-1
    python3 -m layer.checks --run sample-1             the description check, states, the report
    python3 -m layer.checks --run R.gemma --verify-prepare     the self-check's requests for the other family
    uvx modal run train/layer_modal.py --stage generate --run R.gemma --model qwen --requests verify.requests.jsonl --tag .verify
    python3 -m layer.checks --run R.gemma --verify-apply qwen

Local checks, per generated label (same kind of concept throughout):
- `collision`: the label, folded, is a label of another concept in ESCO (any
  language) or in the search index (ESCO plus the US layer's O*NET titles);
- `generated_collision`: the run proposes it for two concepts;
- `group_title`: it is the title of an ISCO group (in any language), too broad
  to name one concept;
- `onet_conflict` (en occupations): it is an O*NET title whose occupations the
  ESCO-O*NET crosswalk ties to other ESCO concepts and never to this one;
- `other_language` (es and pt): a word of it never occurs in ESCO's labels and
  descriptions in its own language and occurs at least FOREIGN_MIN times in the
  other's (Spanish filed under pt, the bake-off's commonest miss; about 7 in 10
  flags right on the bake-off, by one reading).
Evidence that counts for a label, never against: `other_language` (a label of
the same concept in another ESCO language), `onet_title` (an O*NET title the
crosswalk ties to this concept), `onet_tool` (a tool skill's O*NET software
example).

The description check (stock EmbeddingGemma 2, frozen on the Volume): the
label's cosine with its own concept's ESCO description in its language, and
with its neighbours' (the concepts the generator was warned about). The bars
come from ESCO's own labels of the same concepts, measured the same way:
- `far_from_description`: below the 5th percentile of ESCO's own labels in
  that language;
- `nearer_neighbour`: a neighbour's description is nearer than its own by more
  than ESCO's own labels' 95th percentile of that margin.

Any reason makes an entry `ambiguous` (kept, never deciding); otherwise it is
`active`. Nothing is edited by hand. Writes out/layer/<run>/layer.jsonl,
fields.jsonl, report.md, and the run's rows of out/layer/candidates.jsonl
(missing concepts the model named: read by nothing, decision 0120 rule 4).

`--verify-apply` records the other family's verdict and `keep`, the rule the
founder set on 2026-12-09: active and kept by the self-check; a tool name
instead when O*NET's software examples name it and no other concept carries
it. `finish` rewrites layer.jsonl, so run `--verify-apply` again after it.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from lib import esco
from lib.paths import LANGS, OUT

from . import concepts as C
from . import prompt as P
from .concepts import fold

LOW_PCT, MARGIN_PCT = 0.05, 0.95
BASE_CONCEPTS = 2000   # ESCO's own labels of at most this many of the run's concepts set the bars
LOCAL_REASONS = ("collision", "generated_collision", "group_title", "onet_conflict", "other_language")
FOREIGN_MIN = 10
# The keep rule (the founder, 2026-12-09): a label is kept when the checks leave it active and the other
# family's self-check keeps it. A tool name is kept on O*NET's software examples instead, since it sits far from
# a skill's description and the self-check refuses tools: kept when O*NET names it and no other concept carries it.
TOOL_HOLDS = ("collision", "generated_collision", "group_title", "onet_conflict")


def _words(text):
    return re.findall(r"[^\W\d_]{4,}", text.lower())


@lru_cache(maxsize=None)
def vocabulary(lang):
    """word -> how many ESCO labels and descriptions in `lang` hold it."""
    out = Counter()
    for kind in C.KINDS:
        for row in C.table(kind, lang).values():
            for x in [esco.pref(row)] + esco.other_labels(row) + [row.get("description") or ""]:
                out.update(set(_words(x)))
    return out


def foreign_words(text, lang):
    """The words of an es or pt label that only the other language's ESCO text uses."""
    other = {"es": "pt", "pt": "es"}.get(lang)
    if not other:
        return []
    return [w for w in _words(text) if vocabulary(lang)[w] == 0 and vocabulary(other)[w] >= FOREIGN_MIN]


@lru_cache(maxsize=None)
def owners():
    """(kind, folded label) -> concepts carrying it, in ESCO (every language) and the search index."""
    out = defaultdict(set)
    for kind in C.KINDS:
        for lang in LANGS:
            for uri, row in C.table(kind, lang).items():
                for x in [esco.pref(row)] + esco.other_labels(row):
                    out[(kind, fold(x))].add(uri)
    index = C.eval_dir() / "labels.jsonl"
    for line in index.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[(r["kind"], fold(r["label"]))].add(r["concept"])
    return out


@lru_cache(maxsize=None)
def own_by_lang():
    """(concept, lang) -> folded ESCO labels of the concept in that language."""
    out = defaultdict(set)
    for kind in C.KINDS:
        for lang in LANGS:
            for uri, row in C.table(kind, lang).items():
                out[(uri, lang)] = {fold(x) for x in [esco.pref(row)] + esco.other_labels(row)}
    return out


@lru_cache(maxsize=None)
def group_titles():
    return {fold(t) for lang in LANGS for t in esco.isco_groups(lang).values()}


@lru_cache(maxsize=None)
def onet_titles():
    """folded O*NET title (occupation titles, job titles, short titles) -> ESCO occupations the crosswalk ties it to."""
    from gold import us_titles as U

    occ = esco.occupations("en")
    tied = {code: {u for u, _ in links if u in occ} for code, links in U.crosswalk().items()}
    out = defaultdict(set)
    for code, (title, _) in U.onet().items():
        out[fold(title)] |= tied.get(code, set())
    for entry in U.title_index().values():
        for code in entry["codes"]:
            out[fold(entry["text"])] |= tied.get(code, set())
    return out


@lru_cache(maxsize=None)
def onet_reported():
    """folded reported job title (O*NET's sample of what workers wrote) -> ESCO occupations the crosswalk ties it to."""
    from gold import us_titles as U

    occ = esco.occupations("en")
    tied = {code: {u for u, _ in links if u in occ} for code, links in U.crosswalk().items()}
    out = defaultdict(set)
    for entry in U.title_index().values():
        for code in entry["reported"]:
            out[fold(entry["text"])] |= tied.get(code, set())
    return out


@lru_cache(maxsize=None)
def onet_tools():
    from lib.paths import ONET_DIR

    return {fold(r["Workplace Example"]) for r in esco.read_csv(ONET_DIR / "software_skills.csv")}


def local_checks(entries):
    """Adds `reasons` and `support` to each entry, in place."""
    seen = defaultdict(set)
    for e in entries:
        seen[(e["kind"], fold(e["text"]))].add(e["concept"])
    for e in entries:
        f, uri, kind = fold(e["text"]), e["concept"], e["kind"]
        reasons, support = [], []
        if owners().get((kind, f), set()) - {uri}:
            reasons.append("collision")
        if uri in owners().get((kind, f), set()):
            support.append("in_index")   # the US layer already gives this concept the label: adds nothing
        if len(seen[(kind, f)]) > 1:
            reasons.append("generated_collision")
        if kind == "occupation" and f in group_titles():
            reasons.append("group_title")
        if foreign_words(e["text"], e["lang"]):
            reasons.append("other_language")
        if any(f in own_by_lang()[(uri, lang)] for lang in LANGS if lang != e["lang"]):
            support.append("other_language")
        if kind == "occupation" and e["lang"] == "en" and f in onet_titles():
            tied = onet_titles()[f]
            if uri in tied:
                support.append("onet_title")
            elif tied:
                reasons.append("onet_conflict")
        if e["label_kind"] == "tool" and f in onet_tools():
            support.append("onet_tool")
        e["reasons"], e["support"] = reasons, support


def description(uri, lang):
    row = C.table(C.kind_of(uri), lang)[uri]
    return " ".join((row.get("description") or "").split()) or " ".join(
        (C.table(C.kind_of(uri), "en")[uri].get("description") or "").split())


def prepare(run):
    folder = OUT / "layer" / run
    raw = [json.loads(l) for l in (folder / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    entries, fields, missing, drops = [], [], [], Counter()
    for r in raw:
        got, field, miss, why = P.parse(r["output"], r["id"])
        if r.get("finish") == "length":
            drops["cut_off"] += 1
        entries += got
        drops.update(why)
        fields.append({"concept": r["id"], "field": field})
        missing += [{"run": run, "from": r["id"], "kind": C.kind_of(r["id"]), "name": m} for m in miss]
    for i, e in enumerate(entries):
        e["id"] = i
        e["batch"] = C.batch_id(e["concept"], e["lang"])
        e["vector_id"] = C.vector_id(e["concept"], e["lang"], e["text"])
        e["source"] = "generated"   # never preferred, never deciding alone (ruling 5)
    local_checks(entries)
    # ESCO's own labels of the run's concepts (a sample on a large run), measured the same way, set the bars
    concepts = sorted({r["id"] for r in raw})
    rng = random.Random("layer-bars-v1")
    sample = concepts if len(concepts) <= BASE_CONCEPTS else sorted(rng.sample(concepts, BASE_CONCEPTS))
    base = []
    for uri in sample:
        for lang in LANGS:
            row = C.table(C.kind_of(uri), lang)[uri]
            for x in [esco.pref(row)] + esco.other_labels(row):
                base.append({"id": f"esco:{len(base)}", "text": x, "lang": lang, "concept": uri})
    labels, docs, neighbours = [], {}, {}
    for x in entries + base:
        uri, lang = x["concept"], x["lang"]
        if uri not in neighbours:
            neighbours[uri] = C.neighbours(uri, C.kind_of(uri))
        for n in [uri] + neighbours[uri]:
            docs.setdefault(f"{n}|{lang}", description(n, lang))
        labels.append({"id": x["id"], "text": x["text"], "lang": lang, "concept": uri})
    (folder / "describe.in.json").write_text(
        json.dumps({"labels": labels, "descriptions": docs, "neighbours": neighbours}, ensure_ascii=False),
        encoding="utf-8")
    with open(folder / "entries.jsonl", "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(folder / "fields.jsonl", "w", encoding="utf-8") as f:
        for x in fields:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    write_candidates(run, missing)
    (folder / "parse.json").write_text(json.dumps({"concepts": len(raw), "entries": len(entries),
                                                   "drops": dict(drops), "missing": len(missing)}, indent=1) + "\n")
    print(json.dumps({"concepts": len(raw), "entries": len(entries), "esco_baseline_labels": len(base),
                      "descriptions": len(docs), "drops": dict(drops)}, indent=1))


def write_candidates(run, missing):
    """The run's missing-concept names, each marked when some ESCO label already carries it."""
    path = OUT / "layer" / "candidates.jsonl"
    others = []
    if path.exists():
        others = [l for l in path.read_text(encoding="utf-8").splitlines() if json.loads(l)["run"] != run]
    with open(path, "w", encoding="utf-8") as f:
        for l in others:
            f.write(l + "\n")
        for m in missing:
            m["in_esco"] = sorted(owners().get((m["kind"], fold(m["name"])), set()))
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * len(xs))))]


def finish(run):
    folder = OUT / "layer" / run
    entries = [json.loads(l) for l in (folder / "entries.jsonl").read_text(encoding="utf-8").splitlines()]
    desc = json.loads((folder / "describe.json").read_text(encoding="utf-8"))
    by_id = {str(r["id"]): r for r in desc["rows"]}
    inputs = json.loads((folder / "describe.in.json").read_text(encoding="utf-8"))["labels"]
    lang_of = {str(x["id"]): x["lang"] for x in inputs}
    bars = {}
    for lang in LANGS:
        base = [r for k, r in by_id.items() if k.startswith("esco:") and lang_of[k] == lang]
        margins = [max(r["others"].values()) - r["own"] for r in base if r["others"]]
        bars[lang] = {"low": round(quantile([r["own"] for r in base], LOW_PCT), 4),
                      "margin": round(quantile(margins, MARGIN_PCT), 4), "esco_labels": len(base)}
    for e in entries:
        d = by_id[str(e["id"])]
        e["desc_own"] = d["own"]
        e["desc_other"] = max(d["others"].values()) if d["others"] else None
        if d["own"] < bars[e["lang"]]["low"]:
            e["reasons"].append("far_from_description")
        if d["others"] and e["desc_other"] - d["own"] > bars[e["lang"]]["margin"]:
            e["reasons"].append("nearer_neighbour")
        e["state"] = "ambiguous" if e["reasons"] else "active"
    with open(folder / "layer.jsonl", "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    report = render(run, entries, bars, desc)
    (folder / "report.md").write_text(report, encoding="utf-8")
    print(report)


def probe_hits(entries):
    """The fixed check set against the layer by exact (folded) match: which phrases a generated label now carries."""
    rows = json.loads((Path(__file__).resolve().parent / "probe_set.json").read_text(encoding="utf-8"))["rows"]
    by = defaultdict(list)
    for e in entries:
        by[fold(e["text"])].append(e)
    out = []
    for r in rows:
        for e in by.get(fold(r["phrase"]), []):
            out.append((r, e, e["concept"] in r["expected"]))
    return out


def render(run, entries, bars, desc):
    parse = json.loads((OUT / "layer" / run / "parse.json").read_text(encoding="utf-8"))
    st = Counter(e["state"] for e in entries)
    lines = [f"# Generated layer, run {run}: checks", "",
             f"{parse['concepts']} concepts, {len(entries)} new labels after parsing; "
             f"{st['active']} active, {st['ambiguous']} ambiguous. Dropped while parsing: "
             + ", ".join(f"{k} {v}" for k, v in sorted(parse["drops"].items())) + ".",
             f"Embedder for the description check: stock EmbeddingGemma 2, revision {desc.get('revision') or '?'}.", "",
             "## Bars from ESCO's own labels of the same concepts", "",
             "| lang | ESCO labels | low (5th pct cosine with own description) | margin (95th pct, nearest neighbour minus own) |",
             "|---|---|---|---|"]
    for lang in LANGS:
        b = bars[lang]
        lines.append(f"| {lang} | {b['esco_labels']} | {b['low']} | {b['margin']} |")
    lines += ["", "## Reasons (an entry can have several)", "", "| reason | entries |", "|---|---|"]
    for k, v in Counter(r for e in entries for r in e["reasons"]).most_common():
        lines.append(f"| {k} | {v} |")
    lines += ["", "| support | entries |", "|---|---|"]
    for k, v in Counter(s for e in entries for s in e["support"]).most_common():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## By language, region and kind (active / all)", "", "| lang | region | kind | active | all |",
              "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for e in entries:
        groups[(e["lang"], e["region"] or "-", e["label_kind"])].append(e)
    for k in sorted(groups):
        g = groups[k]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {sum(e['state'] == 'active' for e in g)} | {len(g)} |")
    hits = probe_hits(entries)
    lines += ["", "## The fixed check set (probe phrases), exact match only", "",
              "A phrase listed here is now carried by a generated label. The phrases were never shown to the generator.", "",
              "| # | phrase | lang | label's concept | expected? | state |", "|---|---|---|---|---|---|"]
    for r, e, ok in hits:
        name = esco.pref(C.table(e["kind"], "en")[e["concept"]])
        lines.append(f"| {r['n']} | {r['phrase']} | {r['lang']} | {name} ({e['lang']}) | {'yes' if ok else 'no'} | {e['state']} |")
    if not hits:
        lines.append("| | none | | | | |")
    return "\n".join(lines) + "\n"


def verify_prepare(run):
    """The self-check's requests: each concept's labels in this run, for the other family to judge."""
    folder = OUT / "layer" / run
    entries = [json.loads(l) for l in (folder / "layer.jsonl").read_text(encoding="utf-8").splitlines()]
    by = defaultdict(list)
    for e in entries:
        by[e["concept"]].append(e)
    with open(folder / "verify.requests.jsonl", "w", encoding="utf-8") as f:
        for uri, es in by.items():
            f.write(json.dumps(P.verify_request(uri, es), ensure_ascii=False) + "\n")
    print(folder / "verify.requests.jsonl", len(by), "concepts", len(entries), "labels")


def keep(e, by="qwen"):
    """The keep rule of 2026-12-09 for one entry of layer.jsonl."""
    if e["label_kind"] == "tool":
        return "onet_tool" in e["support"] and not set(TOOL_HOLDS) & set(e["reasons"])
    return e["state"] == "active" and e.get("verified", {}).get(by) is True


def verify_apply(run, by):
    """Adds `verified` {model: keep} to each entry of layer.jsonl from <run>.<by>.verify/raw.jsonl."""
    folder = OUT / "layer" / run
    reqs = {r["id"]: r["ids"] for r in (json.loads(l) for l in
                                         (folder / "verify.requests.jsonl").read_text(encoding="utf-8").splitlines())}
    raw = OUT / "layer" / f"{run}.{by}.verify" / "raw.jsonl"
    verdicts = {}
    for r in (json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines()):
        verdicts.update(P.parse_verify(r["output"], r["id"], reqs[r["id"]]))
    entries = [json.loads(l) for l in (folder / "layer.jsonl").read_text(encoding="utf-8").splitlines()]
    for e in entries:
        if e["id"] in verdicts:
            e.setdefault("verified", {})[by] = verdicts[e["id"]]
        e["keep"] = keep(e, by)
    with open(folder / "layer.jsonl", "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    kept = sum(v for v in verdicts.values())
    print(json.dumps({"labels": len(entries), "judged": len(verdicts), "kept": kept,
                      "kept_active": sum(e.get("verified", {}).get(by) is True and e["state"] == "active" for e in entries),
                      "keep": sum(e["keep"] for e in entries),
                      "keep_tools": sum(e["keep"] and e["label_kind"] == "tool" for e in entries)}))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--verify-prepare", action="store_true")
    p.add_argument("--verify-apply", metavar="MODEL")
    a = p.parse_args(argv)
    if a.prepare:
        prepare(a.run)
    elif a.verify_prepare:
        verify_prepare(a.run)
    elif a.verify_apply:
        verify_apply(a.run, a.verify_apply)
    else:
        finish(a.run)


if __name__ == "__main__":
    main()
