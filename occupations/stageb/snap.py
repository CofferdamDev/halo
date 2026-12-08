"""Registry snap (engine stage S3): a phrase, and the ESCO concepts the
retriever returns for it; which one does the phrase name, or none?

Queries. For every concept, the labels of its registry vectors that may
stand for a phrase the engine meets: an alternative or hidden label in
English, any label in Spanish or Portuguese, and the titles the registry
maps to the concept beyond ESCO's own labels (O*NET-style titles such as
'Oncology Art Therapist' for art therapist; their truth is the registry's
mapping, tagged label 'registry'). Never the concept's preferred label in
that language (the option text shows it); never a string that is, up to
case, accents and punctuation (stageb.registry.slug), a label of another
concept of either kind in any language (two concepts, one phrase: no single
truth) or of another vector of the same concept (its twin would match it at
cosine 1). Up to QUERIES_PER_CONCEPT per concept, chosen by hash.

Candidates. One JSON line per query: {query_id, query_text, kind, lang,
candidates: [{concept, cos}, ...]}, the TOP_K concepts of the query's kind
ranked by cosine, a concept scoring the best of its label vectors, over the
WHOLE registry less every vector whose label has the query text's slug (up
to case, accents and punctuation). Not cut to any view: M1 trains from
m1/pairs.train.jsonl, never from this file. A candidate file is checked on
reading (check_candidates): every query present, the same text, kind and
language, at least MIN_CANDIDATES known concepts of the right kind, sorted
here by cosine (ties by URI) with a concept listed twice kept once at its
best; and the build stops when the truth sits at cosine 1 in most rows (a
retriever that kept the query's own label). The stock file comes from the cached EmbeddingGemma 2 vectors
(stageb.registry); a tuned retriever (M1) writes the same shape and the rows
are rebuilt from it unchanged in split, side and id of query.

Rows. The candidates are cut to the row's view (stageb.common): a train row
sees train concepts, a dev or test row train concepts and its own side's.
In NONE_PERCENT of rows (by hash) the truth is removed first ('forced'
none). The options are the first OPTIONS candidates left and 'none of
these'; the answer is the truth when it is among them, else none (a
'natural' none: the retriever missed it).
"""
import json
from collections import defaultdict

from lib import esco
from . import common as C

QUERIES_PER_CONCEPT = 3
TOP_K = 50
MIN_CANDIDATES = 30
SELF_MATCH = 0.9999
OPTIONS = 5
NONE_PERCENT = 20
NONE = "none"
NONE_TEXT = "None of these: the phrase names none of the concepts above."
TASK_NAME = "stageb-snap"
QUESTION = ("The input is a phrase from a CV or a job ad, in %s. Which ESCO %s does it name? Choose none of "
            "these if no option is that %s.")
LANG_NAME = {"en": "English", "es": "Spanish", "pt": "Portuguese"}


def query_id(kind, lang, text):
    return C.hid("query|%s|%s|%s" % (kind, lang, text))


def fold(text):
    """The form two labels must not share: stageb.registry.slug (case, accents, punctuation)."""
    from .registry import slug
    return slug(text)


def esco_owners(kind):
    """casefolded label -> concepts of `kind` with that label in any language (ESCO's own files)."""
    out = defaultdict(set)
    for lang in esco.all_langs():
        for uri, row in C.table(kind, lang).items():
            for lab in [esco.pref(row)] + esco.other_labels(row):
                out[fold(lab)].add(uri)
    return out


def queries(meta):
    """[{query_id, query_text, kind, lang, concept, split, side, vector}] in a fixed order."""
    owners = defaultdict(set)
    for k in (C.OCCUPATION, C.SKILL):
        for f, uris in esco_owners(k).items():
            owners[f] |= {(k, u) for u in uris}
    esco_forms = {k: defaultdict(set) for k in (C.OCCUPATION, C.SKILL)}
    for k in (C.OCCUPATION, C.SKILL):
        for f, uris in esco_owners(k).items():
            for u in uris:
                esco_forms[k][u].add(f)
    count = defaultdict(int)
    for m in meta:
        owners[fold(m["label"])].add((m["kind"], m["concept"]))
        count[(m["kind"], m["concept"], fold(m["label"]))] += 1
    by_concept = defaultdict(list)
    for i, m in enumerate(meta):
        kind, uri, lang, text = m["kind"], m["concept"], m["lang"], m["label"]
        f = fold(text)
        if not text or lang not in esco.all_langs():
            continue
        if f == fold(C.pref(kind, lang, uri)):
            continue
        if owners[f] != {(kind, uri)}:
            continue
        if count[(kind, uri, f)] > 1:
            continue
        by_concept[(kind, uri)].append((C.h("q|%s|%s|%s" % (uri, lang, text)), i))
    out = []
    for (kind, uri) in sorted(by_concept):
        for _, i in sorted(by_concept[(kind, uri)])[:QUERIES_PER_CONCEPT]:
            m = meta[i]
            out.append({"query_id": query_id(kind, m["lang"], m["label"]), "query_text": m["label"],
                        "kind": kind, "lang": m["lang"], "concept": uri,
                        "split": C.concept_split(kind, uri), "side": C.concept_side(kind, uri), "vector": i,
                        "label": "esco" if fold(m["label"]) in esco_forms[kind][uri] else "registry"})
    return out


def stock_candidates(x16, meta, qs, batch=256):
    """The candidate file from the cached vectors (needs numpy)."""
    import numpy as np
    out = []
    for kind in (C.OCCUPATION, C.SKILL):
        idx = np.array([i for i, m in enumerate(meta) if m["kind"] == kind])
        sub = x16[idx].astype(np.float32)
        concepts = [meta[i]["concept"] for i in idx]
        starts = [0] + [j for j in range(1, len(concepts)) if concepts[j] != concepts[j - 1]]
        names = [concepts[j] for j in starts]
        labels = [fold(meta[i]["label"]) for i in idx]
        same_label = defaultdict(list)
        for j, lab in enumerate(labels):
            same_label[lab].append(j)
        kq = [q for q in qs if q["kind"] == kind]
        pos = {int(i): j for j, i in enumerate(idx)}
        for b in range(0, len(kq), batch):
            part = kq[b:b + batch]
            qv = sub[[pos[q["vector"]] for q in part]]
            sims = qv @ sub.T
            for r, q in enumerate(part):
                sims[r, same_label[fold(q["query_text"])]] = -np.inf
            best = np.maximum.reduceat(sims, starts, axis=1)
            top = np.argpartition(-best, TOP_K, axis=1)[:, :TOP_K]
            for r, q in enumerate(part):
                t = sorted(top[r], key=lambda c: (-best[r, c], names[c]))
                out.append({"query_id": q["query_id"], "query_text": q["query_text"], "kind": kind,
                            "lang": q["lang"],
                            "candidates": [{"concept": names[c], "cos": round(float(best[r, c]), 5)} for c in t]})
    out.sort(key=lambda c: c["query_id"])
    return out


LABEL_TOP = 50       # label hits read for the counts, languages and types
LABEL_RANKS = 200    # label hits ranked; a preferred label further down has rank None


def label_types(meta):
    """Per registry vector: 'preferred', 'alt' or 'hidden' (ESCO's own label of that kind in that
    language, compared by slug), else 'registry' (a title the registry maps beyond ESCO's labels)."""
    forms = {}
    for i, m in enumerate(meta):
        k = (m["kind"], m["concept"], m["lang"])
        if k not in forms:
            row = C.table(m["kind"], m["lang"])[m["concept"]] if m["lang"] in esco.all_langs() else {}
            forms[k] = ({fold(esco.pref(row))} if row else set(),
                        {fold(x) for x in esco.labels(row.get("altLabels"))} if row else set(),
                        {fold(x) for x in esco.labels(row.get("hiddenLabels"))} if row else set())
    out = []
    for m in meta:
        p, a, hd = forms[(m["kind"], m["concept"], m["lang"])]
        f = fold(m["label"])
        out.append("preferred" if f in p else "alt" if f in a else "hidden" if f in hd else "registry")
    return out


def label_evidence(x16, meta, qs, keys, batch=256):
    """Add 'evidence' to each snap M2 key: per option concept, in the order of 'options', the
    evidence of the STOCK label vectors (whatever retriever chose the options), over the labels
    the row's view allows, less the query's own label (same slug):

      best_cos         the concept's best label cosine
      n_labels_top50   its label vectors among the query's LABEL_TOP best label hits
      langs, types     the languages and label types (preferred, alt, hidden, registry) of those hits
      rank_pref_lang   rank (0 = first) of its preferred label in the query's language among the
                       query's label hits, None below LABEL_RANKS
      rank_pref_en     the same for its English preferred label
      pref_en_top5     rank_pref_en < 5: a stand-in for an English pivot
    """
    import numpy as np
    types = label_types(meta)
    by_query = {k["query_id"]: k for k in keys}
    for kind in (C.OCCUPATION, C.SKILL):
        idx = np.array([i for i, m in enumerate(meta) if m["kind"] == kind])
        sub = x16[idx].astype(np.float32)
        concepts = [meta[i]["concept"] for i in idx]
        span = {}
        for j, c in enumerate(concepts):
            a, _ = span.get(c, (j, j))
            span[c] = (a, j + 1)
        pref_at = {}
        for j, i in enumerate(idx):
            if types[i] == "preferred":
                pref_at.setdefault((concepts[j], meta[i]["lang"]), j)
        view = {}
        for side in C.SIDES:
            ok = {c: C.in_view(kind, c, side) for c in span}
            view[side] = np.array([not ok[c] for c in concepts])
        labels = [fold(meta[i]["label"]) for i in idx]
        same_label = defaultdict(list)
        for j, lab in enumerate(labels):
            same_label[lab].append(j)
        pos = {int(i): j for j, i in enumerate(idx)}
        kq = [q for q in qs if q["kind"] == kind and q["query_id"] in by_query]
        for b in range(0, len(kq), batch):
            part = kq[b:b + batch]
            sims = sub[[pos[q["vector"]] for q in part]] @ sub.T
            for r, q in enumerate(part):
                srow = sims[r]
                srow[view[q["side"]]] = -np.inf
                srow[same_label[fold(q["query_text"])]] = -np.inf
                top = np.argpartition(-srow, LABEL_RANKS)[:LABEL_RANKS]
                top = top[np.lexsort((top, -srow[top]))]
                rank = {int(j): n for n, j in enumerate(top)}
                hits = [int(j) for j in top[:LABEL_TOP]]
                key = by_query[q["query_id"]]
                ev = []
                for c in key["options"]:
                    a, z = span[c]
                    mine = [j for j in hits if a <= j < z]
                    rl = rank.get(pref_at.get((c, q["lang"]), -1))
                    re_ = rank.get(pref_at.get((c, "en"), -1))
                    ev.append({"concept": c, "best_cos": round(float(srow[a:z].max()), 5),
                               "n_labels_top50": len(mine),
                               "langs": sorted({meta[idx[j]]["lang"] for j in mine}),
                               "types": sorted({types[idx[j]] for j in mine}),
                               "rank_pref_lang": rl, "rank_pref_en": re_,
                               "pref_en_top5": re_ is not None and re_ < 5})
                key["evidence"] = ev


def check_candidates(qs, candidates):
    """{query_id: candidate line}, checked and each list sorted by (-cos, concept), a concept kept once."""
    known = {k: set(C.table(k, "en")) for k in (C.OCCUPATION, C.SKILL)}
    by_id = {}
    for c in candidates:
        if c["query_id"] in by_id:
            raise ValueError("query %s listed twice in the candidate file" % c["query_id"])
        by_id[c["query_id"]] = c
    out = {}
    for q in qs:
        c = by_id.get(q["query_id"])
        if c is None:
            raise ValueError("query %s has no candidates" % q["query_id"])
        for f in ("query_text", "kind", "lang"):
            if c.get(f) != q[f]:
                raise ValueError("candidates of %s: %s %r, the query has %r" % (q["query_id"], f, c.get(f), q[f]))
        best = {}
        for x in c["candidates"]:
            if x["concept"] not in known[q["kind"]]:
                raise ValueError("candidates of %s: %s is no ESCO %s" % (q["query_id"], x["concept"], q["kind"]))
            best[x["concept"]] = max(best.get(x["concept"], -2.0), float(x["cos"]))
        if len(best) < MIN_CANDIDATES:
            raise ValueError("candidates of %s: %d concepts, fewer than %d" % (q["query_id"], len(best), MIN_CANDIDATES))
        out[q["query_id"]] = sorted(({"concept": u, "cos": v} for u, v in best.items()),
                                    key=lambda x: (-x["cos"], x["concept"]))
    top = [out[q["query_id"]][0] for q in qs]
    at_one = sum(1 for q, t in zip(qs, top) if t["concept"] == q["concept"] and t["cos"] >= SELF_MATCH)
    if at_one * 2 > len(qs):
        raise ValueError("the truth is first at cosine >= %s in %d of %d queries: the retriever kept the query's "
                         "own label" % (SELF_MATCH, at_one, len(qs)))
    return out


def public_query(q):
    return {k: q[k] for k in ("query_id", "query_text", "kind", "lang", "split", "side")}


def rows(qs, candidates):
    """(lettered rows, M1 pairs, M2 keys) from the queries and a candidate file."""
    cand = check_candidates(qs, candidates)
    out, pairs, keys, dropped = [], [], [], defaultdict(int)
    for q in qs:
        kind, uri, lang, side = q["kind"], q["concept"], q["lang"], q["side"]
        ranked = [x for x in cand[q["query_id"]] if C.in_view(kind, x["concept"], side)]
        forced = C.h("none|" + q["query_id"]) % 100 < NONE_PERCENT
        shown = [x for x in ranked if not (forced and x["concept"] == uri)][:OPTIONS]
        if len(shown) < OPTIONS:
            dropped[side] += 1
            continue
        concepts = [x["concept"] for x in shown]
        correct = uri if uri in concepts else NONE
        why = "forced" if forced else ("natural" if correct == NONE else "")
        rank = next((n for n, x in enumerate(ranked) if x["concept"] == uri), None)
        options = [(x["concept"], C.concept_text(kind, lang, x["concept"])) for x in shown] + [(NONE, NONE_TEXT)]
        tags = {"kind": kind, "none": why, "truth_rank": rank, "held": q["split"], "label": q["label"]}
        out.append(C.lettered("snap", TASK_NAME, q["query_id"], lang, q["split"], side, q["query_text"],
                              QUESTION % (LANG_NAME[lang], kind, kind), options, correct, tags, [uri] + concepts))
        pairs.append({"query_id": q["query_id"], "query_text": q["query_text"], "kind": kind, "lang": lang,
                      "concept": uri, "preferred": C.pref(kind, lang, uri), "preferred_en": C.pref(kind, "en", uri),
                      "split": q["split"], "side": side,
                      "hard_negatives": [x for x in ranked if x["concept"] != uri][:20]})
        keys.append({"row_id": out[-1]["id"], "type": "snap", "side": side, "query_id": q["query_id"],
                     "kind": kind, "concept": uri, "options": concepts, "correct": correct,
                     "cos": [next(x["cos"] for x in shown if x["concept"] == u) for u in concepts]})
    return out, pairs, keys, dict(dropped)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
