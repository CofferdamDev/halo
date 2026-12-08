"""A recall set: facts the LoRA trained on, asked in the wording it never read.

    python3 -m train.recall_set --mix out/mix/gold-v1/train.messages.jsonl \
        --out out/eval/recall.jsonl [--per-task 80]

With --trained it takes rows the mix trained on, exact prompt and all: a
memory check (did the run store the answers at all?), not a recall one.

Also writes <out>.match.json: row id -> 'same-lang' or 'other-lang'.

The dev and test sets ask only about held-out occupations and skills, so they
measure generalisation, never whether the tuned model learned the occupations
it was trained on. This set does: it takes train-split gold rows in the
held-out wording (mix.build.is_held; never in any mix) whose task, language
and concepts match a row the mix trained on in another wording. The row's
facts were trained; its prompt text was not.

It is a diagnostic, never a headline: the rows are train facts, so the set
must never be reported as a held-out score. Rows carry the same 'score' block
as the eval sets (evalset.build.annotated, add_distractors, add_contrast,
checked), so score.run reads it unchanged.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict

from evalset import build as E
from evalset import sources as S
from lib.paths import OUT
from mix.build import is_held, read_prompt
from score import registry

SALT = "recall-v1"

_kind_of = S.kind_of


def kind_of(row):
    """The eval sets' kind, or 'trained' for a row that names no held-out concept."""
    try:
        return _kind_of(row)
    except ValueError:
        return "trained"


S.kind_of = kind_of  # the scorers tag every row with its kind; these rows have none

_ROWS = {}  # id -> the train rows being annotated


def train_record(row):
    """What out/reports/gold-requirements-scoring.jsonl holds for an eval row,
    computed the gold builder's way for a train row (the file has eval rows only)."""
    from gold import requirements as G
    task, lang = row["task"], row["lang"]
    if task in ("role-requirements", "role-requirements-bucket"):
        occ, = S.occupations_of(row)
        return G.whole_lists(lang, occ, list(row["answer"]))
    if task == "skill-relevance":
        skill, = S.skills_of(row)
        return {"breadth": G.breadth_name(G.breadth(skill))}
    if task == "skill-from-description":
        uri, = S.skills_of(row)
        skill = G.skills(lang)[uri]
        return {"label_words_left": G.label_words_left(skill.label, G.mask_label(G.prose(skill.description), skill.label))}
    raise KeyError(row["id"])


class Report(dict):
    def __missing__(self, key):
        self[key] = train_record(_ROWS[key])
        return self[key]


_report = Report(S.scoring_report())
S.scoring_report = lambda: _report


def rank(row):
    return (hashlib.sha256((SALT + ":" + row["id"]).encode()).hexdigest(), row["id"])


def trained_users(path):
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["messages"][0]["content"] for line in f if line.strip()}


def key(row, lang=True):
    return (row["task"], row["lang"] if lang else None, tuple(row["concepts"]))


def build_trained(mix_path, per_task):
    """The memory check: rows the mix trained on, with their exact prompts."""
    users = trained_users(mix_path)
    picked, counts, match = [], {}, {}
    for task in registry.TASKS:
        path = OUT / "gold" / task / "train.jsonl"
        if not path.exists():
            continue
        found = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["messages"][0]["content"] in users:
                    found.append(row)
        by_lang = defaultdict(list)
        for r in sorted(found, key=rank):
            by_lang[r["lang"]].append(r)
        langs = sorted(by_lang)
        share = per_task // max(1, len(langs))
        rows, failed = [], 0
        for lang in langs:
            for r in by_lang[lang][:share]:
                _ROWS[r["id"]] = r
                try:
                    rows.append(E.annotated(r))
                except (KeyError, ValueError):
                    failed += 1
        for r in rows:
            match[r["id"]] = "trained-prompt"
        counts[task] = {"trained": len(found), "taken": len(rows), "failed": failed}
        picked += rows
    E.add_distractors(picked)
    E.add_contrast(picked)
    rows = E.in_order([E.checked(r) for r in picked])
    return rows, counts, match


def build(mix_path, per_task):
    users = trained_users(mix_path)
    picked, counts, match = [], {}, {}
    for task in registry.TASKS:
        path = OUT / "gold" / task / "train.jsonl"
        if not path.exists():
            continue
        trained, anylang, held = set(), set(), []
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                user = row["messages"][0]["content"]
                if user in users:
                    trained.add(key(row))
                    anylang.add(key(row, lang=False))
                    continue
                wording = read_prompt(task, row["lang"], user)[0]
                if wording is not None and is_held(wording):
                    held.append(row)
        # The gold builders often ask a concept in one language per wording, so
        # a held-wording row's facts were mostly trained in another language:
        # 'other-lang' rows test cross-lingual recall, 'same-lang' plain recall.
        found = [r for r in held if key(r, lang=False) in anylang]
        for r in found:
            match[r["id"]] = "same-lang" if key(r) in trained else "other-lang"
        by_lang = defaultdict(list)
        for r in sorted(found, key=rank):
            by_lang[r["lang"]].append(r)
        langs = sorted(by_lang)
        share = per_task // max(1, len(langs))
        rows, failed = [], 0
        for lang in langs:
            for r in by_lang[lang][:share]:
                _ROWS[r["id"]] = r
                try:
                    rows.append(E.annotated(r))
                except (KeyError, ValueError):
                    failed += 1
        counts[task] = {"trained_facts": len(trained), "held_wording": len(held),
                        "held_wording_of_trained_facts": len(found), "taken": len(rows), "failed": failed,
                        "taken_same_lang": sum(match[r["id"]] == "same-lang" for r in rows)}
        picked += rows
    E.add_distractors(picked)
    E.add_contrast(picked)
    rows = E.in_order([E.checked(r) for r in picked])
    return rows, counts, {r["id"]: match[r["id"]] for r in rows}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mix", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-task", type=int, default=80)
    p.add_argument("--trained", action="store_true",
                   help="the memory check: trained rows with their exact prompts, not the held-out wording")
    a = p.parse_args(argv)
    rows, counts, match = (build_trained if a.trained else build)(a.mix, a.per_task)
    with open(a.out, "wb") as f:
        f.write(E.dump(rows))
    with open(a.out + ".match.json", "w", encoding="utf-8") as f:
        json.dump(match, f, indent=0)
    json.dump({"rows": len(rows), "salt": SALT, "per_task": counts}, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
