"""Build the Stage B rows and their side files.

    .venv/bin/python -m stageb.registry                 once: cache the registry vectors
    .venv/bin/python -m stageb.build                    build out/stage-b/ from the stock vectors
    .venv/bin/python -m stageb.build --candidates F     the snap rows from another candidate file (M1)
    .venv/bin/python -m stageb.build --check            build in memory, compare, write nothing

Writes, under out/stage-b/:

  queries.jsonl              the snap queries: query_id, query_text, kind, lang, split, side
  candidates.stock.jsonl     their candidates from the stock EmbeddingGemma 2 vectors
                             (stageb.snap: top TOP_K concepts, cosine, whole registry less
                             the query's own label); a candidate file of a tuned retriever
                             has the same shape
  rows/<type>/<side>.jsonl   the lettered rows: snap, skill-held, requirement-level, fit,
                             seniority; side train, dev or test
  m1/pairs.<side>.jsonl      retrieval pairs: query, its concept and preferred labels, and
                             the hard negatives (the ranked candidates in view, less the truth)
  m2/<type>.<side>.jsonl     the concepts behind each row, for features (row_id, URIs, ISCO
                             codes, relation; for snap the stock label evidence of every option,
                             stageb.snap.label_evidence): never in a prompt
  manifest.json              rules, counts, the candidate file used (name and sha256), the snap
                             queries dropped (fewer than five candidates in view), sha256 of
                             every file written, credits. With --candidates the stock file on
                             disk is not rewritten, and the manifest does not list it.

Every row has the Stage A row's keys (id, task, lang, split, messages, concepts, source,
answer) and type, side, labels (letters in order), order (option ids in letter order),
values (what each letter stands for), correct_id, correct_label, correct_value, tags and key.
Nothing is random: every choice is a salted hash (stageb.common.SALT).
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from lib.paths import OUT
from . import common as C
from . import pairs as P
from . import seniority as SEN
from . import snap as S

DIR = OUT / "stage-b"
TYPES = ("snap", "skill-held", "requirement-level", "fit", "seniority")
NOTICE = Path(__file__).resolve().parent.parent / "NOTICE"


def lines(objs):
    return "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in objs)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def meta_only():
    from . import registry
    info = json.loads((registry.CACHE / "registry.meta.json").read_text(encoding="utf-8"))
    return info["meta"]


def build(candidates_path=None):
    """{relative path: text}."""
    meta = meta_only()
    qs = S.queries(meta)
    files = {"queries.jsonl": lines(S.public_query(q) for q in qs)}
    from . import registry
    x, _ = registry.load()
    if candidates_path:
        raw = Path(candidates_path).read_text(encoding="utf-8")
        cands = [json.loads(l) for l in raw.splitlines() if l.strip()]
        used = {"file": Path(candidates_path).name, "sha256": sha(raw)}
    else:
        cands = S.stock_candidates(x, meta, qs)
        files["candidates.stock.jsonl"] = lines(cands)
        used = {"file": "candidates.stock.jsonl", "sha256": sha(files["candidates.stock.jsonl"])}
    snap_rows, m1, snap_keys, dropped = S.rows(qs, cands)
    S.label_evidence(x, meta, qs, snap_keys)
    skill_pairs = P.skill_pairs()
    held, level, skill_keys = P.skill_rows(skill_pairs)
    phrases = defaultdict(list)
    for q in qs:
        if q["kind"] == C.OCCUPATION:
            phrases[q["concept"]].append((q["lang"], q["query_text"]))
    fit, fit_keys = P.fit_rows(phrases)
    sen, sen_keys = SEN.rows()
    by_type = {"snap": snap_rows, "skill-held": held, "requirement-level": level, "fit": fit, "seniority": sen}
    keys = {"snap": snap_keys, "fit": fit_keys, "seniority": sen_keys,
            "skill-held": [k for k in skill_keys if k["type"] == "skill-held"],
            "requirement-level": [k for k in skill_keys if k["type"] == "requirement-level"]}
    counts = {}
    for t in TYPES:
        rows = sorted(by_type[t], key=lambda r: r["id"])
        ids = Counter(r["id"] for r in rows)
        dup = [i for i, n in ids.items() if n > 1]
        if dup:
            raise SystemExit("%s: %d duplicate ids (first %s)" % (t, len(dup), dup[0]))
        for side in C.SIDES:
            part = [r for r in rows if r["side"] == side]
            files["rows/%s/%s.jsonl" % (t, side)] = lines(part)
            files["m2/%s.%s.jsonl" % (t, side)] = lines(sorted((k for k in keys[t] if k["side"] == side),
                                                               key=lambda k: k["row_id"]))
        counts[t] = {side: dict(sorted(Counter(r["correct_value"] if t != "snap" else
                                               ("none" if r["correct_value"] == S.NONE else "concept")
                                               for r in rows if r["side"] == side).items()))
                     for side in C.SIDES}
    for side in C.SIDES:
        files["m1/pairs.%s.jsonl" % side] = lines(sorted((p for p in m1 if p["side"] == side),
                                                         key=lambda p: p["query_id"]))
    manifest = {
        "name": "stage-b-v1",
        "candidates": used,
        "snap_queries_dropped_by_side": dropped,
        "types": list(TYPES),
        "counts": counts,
        "rules": {
            "split": "lib.split (the Stage A held-out families); side: evalset.build.side_of_key of the held-out unit "
                     "(stageb.common), so a family is dev or test in Stage B exactly as in Stage A",
            "view": "a train row names train concepts only; a dev or test row names train concepts and held-out "
                    "concepts of its own side",
            "snap": {"queries_per_concept": S.QUERIES_PER_CONCEPT, "top_k": S.TOP_K, "options": S.OPTIONS,
                     "forced_none_percent": S.NONE_PERCENT},
            "skill pairs": {"train": P.PER_TRAIN, "eval": P.PER_EVAL, "held_skill_pairs": P.HELD_SKILL_PAIRS,
                            "languages": dict(P.LANG_SHARE)},
            "fit": {"per_profile_and_kind": P.FIT_PER},
            "template": "LiteRT-LM Decision API layout (FormatQuestionUserTurn, google-ai-edge/LiteRT-LM %s): "
                        "Input block, the data line, 'Question: ...', 'A. <text>' options, 'Reply with the single "
                        "uppercase letter (A-<last>) only.'; the answer is '%s <letter>'. Choice types shuffled; "
                        "skill-held in noul order [no, yes]; seniority lowest first" % (C.LITERT_COMMIT,
                                                                                         C.ASSISTANT_PREFIX),
        },
        "tags": {t: {side: dict(sorted(Counter(json.dumps(r["tags"].get("held")) for r in by_type[t]
                                               if r["side"] == side).items())) for side in C.SIDES}
                 for t in TYPES},
        "credits": NOTICE.read_text(encoding="utf-8"),
    }
    manifest["files"] = {p: {"sha256": sha(t), "lines": t.count("\n")} for p, t in sorted(files.items())}
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the Stage B rows (out/stage-b/).")
    ap.add_argument("--candidates", help="a candidate file of another retriever (same shape as the stock one)")
    ap.add_argument("--check", action="store_true", help="build in memory, compare with out/stage-b, write nothing")
    a = ap.parse_args(argv)
    files = build(a.candidates)
    if a.check:
        bad = [p for p, t in files.items() if not (DIR / p).is_file() or (DIR / p).read_text(encoding="utf-8") != t]
        print("the files on disk are a fresh build" if not bad else "differ: " + ", ".join(bad))
        return 0 if not bad else 1
    for p, t in files.items():
        (DIR / p).parent.mkdir(parents=True, exist_ok=True)
        (DIR / p).write_text(t, encoding="utf-8")
    m = json.loads(files["manifest.json"])
    print(json.dumps(m["counts"], indent=1))
    print("%d files under %s" % (len(files), DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())
