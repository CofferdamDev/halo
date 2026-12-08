"""One example format for every task, and the writer.

A row is a JSON object:
  id        16 hex chars, stable: sha1(task | lang | user text)
  task      short task id, e.g. 'title-normalise'
  lang      'en' | 'es' | 'pt' (ESCO's es is Spain's Spanish, its pt Portugal's Portuguese)
  split     'train' | 'eval_a' | 'eval_b'
  messages  [{'role': 'user', ...}, {'role': 'assistant', ...}]  (Halo SFT `conversation_field: messages`)
  concepts  the ESCO/O*NET identifiers the row mentions (for leak audits)
  source    e.g. 'esco-1.2.1', 'onet-31.0', 'esco-onet-crosswalk-1'
  answer    the target as structured data (what a scorer compares against);
            for JSON tasks `messages[1].content` is exactly dumps(answer);
            for prose tasks (describe-occupation, skill-describe,
            us-describe-occupation) it is the text itself, the same string as
            `messages[1].content`

Rule for every prompt: it states the task and the exact output format, so the
unmodified base model can be scored fairly on the same items.
"""
import hashlib
import json
from collections import Counter

from .paths import OUT
from .split import SPLITS


def dumps(obj):
    """The canonical JSON text of a target: compact, key order kept, UTF-8."""
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def example(task, lang, split, user, answer, concepts, source, assistant=None):
    assert split in SPLITS, split
    text = assistant if assistant is not None else dumps(answer)
    return {
        "id": hashlib.sha1(f"{task}|{lang}|{user}".encode()).hexdigest()[:16],
        "task": task,
        "lang": lang,
        "split": split,
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": text}],
        "concepts": sorted(set(concepts)),
        "source": source,
        "answer": answer,
    }


def write_task(task, rows):
    """Write out/gold/<task>/<split>.jsonl and stats.json; returns the counts.

    Drops exact duplicate ids (keeps the first) and refuses an id that appears
    in more than one split.
    """
    d = OUT / "gold" / task
    d.mkdir(parents=True, exist_ok=True)
    seen, by_split, counts = {}, {s: [] for s in SPLITS}, Counter()
    for r in rows:
        if r["id"] in seen:
            if seen[r["id"]] != r["split"]:
                raise ValueError(f"{task}: id {r['id']} in two splits")
            continue
        seen[r["id"]] = r["split"]
        by_split[r["split"]].append(r)
        counts[(r["split"], r["lang"])] += 1
    for s, rs in by_split.items():
        with open(d / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {s: {l: counts[(s, l)] for l in sorted({l for (_, l) in counts})} for s in SPLITS}
    (d / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
