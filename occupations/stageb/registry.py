"""The engine's registry vectors (EmbeddingGemma 2, 768 dimensions) as one
compact cache, each vector tied to its ESCO concept.

Source: esco/import/registry-embeddinggemma-2/vectors-v3-*.ndjson under
HALO_DATA_ROOT, one JSON object per label vector: id, values (768 floats) and
metadata {token, kind ('pos' | 'skill'), lang, label, source, isco}. The
token is 'pos:' or 'skill:' and a slug of the English preferred label; it is
mapped back to the ESCO conceptUri here (slug of the English preferred label,
accents folded, kind by kind; a slug the registry cut short matches the one
concept it starts). Records of another source, and tokens that name no concept or
two, are counted and left out.

The folder's bench-cache/ (vectors of real documents) is never opened: only
the vectors-v3-*.ndjson files at its top are read.

    .venv/bin/python -m stageb.registry          build out/stage-b/cache/
    .venv/bin/python -m stageb.registry --check  build in memory, compare, write nothing

Writes registry.f16.npy (unit vectors, float16, rows sorted by concept) and
registry.meta.json (per row: concept, kind, lang, label; and the counts).
Needs numpy.
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

from lib import esco
from lib.paths import DATA, OUT

SOURCE_DIR = DATA / "esco" / "import" / "registry-embeddinggemma-2"
GLOB = "vectors-v3-*.ndjson"
CACHE = OUT / "stage-b" / "cache"
DIM = 768
KINDS = {"pos": "occupation", "skill": "skill"}


def slug(text):
    """The registry's token slug: accents folded, lower case, runs of other characters as one '-'."""
    chars = []
    for ch in unicodedata.normalize("NFKD", text):
        if ch.isascii():
            chars.append(ch)
        elif not unicodedata.combining(ch):
            chars.append("-")          # a letter or sign with no ASCII form ('’', '‐') separates, as the registry does
    return re.sub(r"[^a-z0-9]+", "-", "".join(chars).lower()).strip("-")


MIN_CUT = 40   # a token at least this long that is the start of one concept's token is that concept (cut slugs)


class Tokens:
    """Token -> conceptUri: exact, else the one concept whose token starts with it
    (the registry cuts long slugs)."""

    def __init__(self):
        self.exact, self.clash = token_map()
        self.by_prefix = {}

    def get(self, token):
        if token in self.exact:
            return self.exact[token]
        if token is None or len(token) < MIN_CUT or token in self.clash:
            return None
        if token not in self.by_prefix:
            hits = {u for t, u in self.exact.items() if t.startswith(token)}
            self.by_prefix[token] = hits.pop() if len(hits) == 1 else None
        return self.by_prefix[token]

    def ambiguous(self, token):
        return token is not None and len(token) >= MIN_CUT and \
            sum(1 for t in self.exact if t.startswith(token)) > 1


def token_map():
    """'pos:<slug>' / 'skill:<slug>' -> conceptUri, and the tokens two concepts share."""
    out, clash = {}, set()
    for prefix, table in (("pos", esco.occupations("en")), ("skill", esco.skills("en"))):
        for uri, row in table.items():
            t = prefix + ":" + slug(esco.pref(row))
            if t in out and out[t] != uri:
                clash.add(t)
            out[t] = uri
    for t in clash:
        out.pop(t)
    return out, clash


def files():
    found = sorted(p for p in SOURCE_DIR.glob(GLOB) if p.is_file())
    if not found:
        raise SystemExit("no %s under %s" % (GLOB, SOURCE_DIR))
    return found


def read():
    """(vectors float32 [n, 768] unit-normalised, meta list, counts)."""
    tokens = Tokens()
    clash = tokens.clash
    vecs, meta, counts = [], [], Counter()
    for path in files():
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                m = d.get("metadata") or {}
                v = d.get("values")
                if not v:
                    counts["no values"] += 1
                    continue
                if m.get("source") != "esco" or m.get("kind") not in KINDS:
                    counts["other source or kind"] += 1
                    continue
                uri = tokens.get(m.get("token"))
                if uri is None:
                    t = m.get("token")
                    counts["token shared by two concepts" if t in clash else
                           "cut token matching several concepts" if tokens.ambiguous(t) else
                           "token names no concept"] += 1
                    continue
                if len(v) != DIM:
                    counts["wrong dimension"] += 1
                    continue
                vecs.append(np.asarray(v, dtype=np.float32))
                meta.append({"concept": uri, "kind": KINDS[m["kind"]], "lang": m.get("lang"),
                             "label": " ".join((m.get("label") or "").split())})
                counts["kept"] += 1
    x = np.vstack(vecs)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["kind"], meta[i]["concept"], meta[i]["lang"],
                                                    meta[i]["label"]))
    x = x[order]
    meta = [meta[i] for i in order]
    return x, meta, counts


def build():
    x, meta, counts = read()
    x16 = x.astype(np.float16)
    info = {"source": "esco/import/registry-embeddinggemma-2/" + GLOB, "files": len(files()), "dim": DIM,
            "rows": len(meta), "counts": dict(sorted(counts.items())),
            "by_kind_lang": dict(sorted(Counter("%s/%s" % (m["kind"], m["lang"]) for m in meta).items())),
            "concepts": dict(sorted(Counter(k for k, _ in {(m["kind"], m["concept"]) for m in meta}).items())),
            "sha256_vectors": hashlib.sha256(x16.tobytes()).hexdigest(),
            "meta": meta}
    return x16, info


def load():
    """(float16 unit vectors, meta list) from the cache."""
    x = np.load(CACHE / "registry.f16.npy")
    info = json.loads((CACHE / "registry.meta.json").read_text(encoding="utf-8"))
    return x, info["meta"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cache the registry vectors for Stage B.")
    ap.add_argument("--check", action="store_true", help="build in memory and compare with the cache")
    a = ap.parse_args(argv)
    x16, info = build()
    text = json.dumps(info, ensure_ascii=False, indent=0) + "\n"
    summary = {k: v for k, v in info.items() if k != "meta"}
    print(json.dumps(summary, indent=1))
    if a.check:
        same = (CACHE / "registry.meta.json").read_text(encoding="utf-8") == text and \
            np.array_equal(np.load(CACHE / "registry.f16.npy"), x16)
        print("the cache is a fresh build" if same else "the cache differs")
        return 0 if same else 1
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "registry.f16.npy", x16)
    (CACHE / "registry.meta.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
