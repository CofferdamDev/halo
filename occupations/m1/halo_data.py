"""M1's files for Halo's embedding trainer and for the job that measures it.

    ../.venv/bin/python -m m1.halo_data --stage-b out/stage-b [--out out/m1/halo] [--check]

  train.pairs.jsonl     {"anchor", "positive"}: a train snap query with the
                        model's query prompt, the preferred label of its
                        concept (in the query's language; English when that
                        is the query itself) with the document prompt
  train.triplets.jsonl  the same plus "negative": the preferred label (same
                        language rule) of the query's hardest stock negative
                        whose label is not the positive's
  eval/queries.<side>.jsonl  every snap query of the side with its concept, kind,
                        language, split and side, for recall@1 and @5
  eval/labels.jsonl     the registry's label rows in the cache's order
                        (concept, kind, lang, label): the job embeds them
                        with the document prompt and searches them as the
                        stock search does (stageb.snap.stock_candidates)
  manifest.json         counts, prompts and sha256 of every file

The eval files sit in their own folder because they hold held-out text (the
dev and test concepts' labels are the dev and test queries): the trainer is
given train.pairs.jsonl or train.triplets.jsonl only, never the folder.

Prompts are EmbeddingGemma 2's own, the ones the engine embeds with:
'task: search result | query: ' and 'title: none | text: '. Only train queries become training pairs; dev
and test queries are what the held-out families are measured on.
"""
import argparse
import hashlib
import json
from pathlib import Path

from stageb import common as C
from stageb.snap import fold

QUERY = "task: search result | query: "
DOCUMENT = "title: none | text: "
TRAIN_COLUMNS = ("anchor", "positive", "negative")


def positive(kind, lang, uri, query):
    p = C.pref(kind, lang, uri)
    if fold(p) == fold(query):
        p = C.pref(kind, "en", uri)
    return None if fold(p) == fold(query) else p


def build(stage_b):
    files, counts = {}, {}
    pairs, triplets, skipped = [], [], 0
    with open(Path(stage_b, "m1", "pairs.train.jsonl"), encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            pos = positive(q["kind"], q["lang"], q["concept"], q["query_text"])
            if pos is None:
                skipped += 1
                continue
            row = {"anchor": QUERY + q["query_text"], "positive": DOCUMENT + pos}
            pairs.append(row)
            for h in q["hard_negatives"]:
                neg = positive(q["kind"], q["lang"], h["concept"], q["query_text"])
                if neg is not None and fold(neg) != fold(pos):
                    triplets.append({**row, "negative": DOCUMENT + neg})
                    break
    files["train.pairs.jsonl"] = pairs
    files["train.triplets.jsonl"] = triplets
    counts["train_queries_without_a_positive"] = skipped
    for side in ("dev", "test"):
        with open(Path(stage_b, "m1", f"pairs.{side}.jsonl"), encoding="utf-8") as f:
            files[f"eval/queries.{side}.jsonl"] = [
                {k: q[k] for k in ("query_id", "query_text", "kind", "lang", "concept", "split", "side")}
                for q in map(json.loads, f)]
    meta = json.loads(Path(stage_b, "cache", "registry.meta.json").read_text(encoding="utf-8"))["meta"]
    files["eval/labels.jsonl"] = [{k: m[k] for k in ("concept", "kind", "lang", "label")} for m in meta]
    # Halo's trainer (sentence-transformers) reads the columns by position: anchor,
    # positive, negative. Sorted keys put "negative" second, and the first eg2-m1 run
    # (2026-12-08) learned to pull each query towards its hard negative.
    text = {name: "".join(json.dumps({k: r[k] for k in TRAIN_COLUMNS if k in r} if name.startswith("train.")
                                     else r, ensure_ascii=False, sort_keys=not name.startswith("train."))
                          + "\n" for r in rows)
            for name, rows in files.items()}
    manifest = {"prompts": {"query": QUERY, "document": DOCUMENT},
                "counts": {**{n: len(r) for n, r in files.items()}, **counts},
                "sha256": {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in sorted(text.items())}}
    return text, manifest


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage-b", required=True)
    p.add_argument("--out", default="out/m1/halo")
    p.add_argument("--check", action="store_true", help="build in memory and compare with --out")
    a = p.parse_args(argv)
    text, manifest = build(a.stage_b)
    out = Path(a.out)
    if a.check:
        old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        same = old["sha256"] == manifest["sha256"]
        print("same as", out if same else "DIFFERENT from " + str(out))
        raise SystemExit(0 if same else 1)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    for name, t in text.items():
        (out / name).write_text(t, encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))


if __name__ == "__main__":
    main()
