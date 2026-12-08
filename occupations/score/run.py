"""Score one prediction file against one eval file.

    python3 -m score.run --eval out/eval/test.jsonl --pred preds.jsonl --out report.json

The eval file is out/eval/test.jsonl or dev.jsonl (evalset.build): each row
carries a 'score' block, so nothing else is read: no ESCO, no O*NET, no
network, standard library only.

The prediction file is JSONL (UTF-8, a byte-order mark is accepted), one
object per line:

    {"id": "<the row's id>", "output": "<the model's raw text>"}

'output' is the COMPLETION only, exactly as the model produced it: code
fences, a sentence around the JSON and chat-template markers are dealt with
here; a copy of the prompt in front of the answer is set aside and counted.
A line may also say that the answer was cut off by the token limit,
"truncated": true or "finish_reason": "length"; the share is reported.

A complete file has one line for every row of the eval file, and 'output' is
a string (a JSON object or list that was already parsed is also taken, and
written back as JSON). An id that is missing counts as an output that could
not be read (0.0 on every metric). A file that is not complete is a broken
run, not a weak model, so the command then prints what is wrong and exits
with status 1 (the report is still written): ids missing, lines without an
'id' (or with one that is not a string) or without an 'output', an 'output'
that is null, a number or true/false (what a generation step writes when it
failed), an id given twice (the last line is used), a row on which the
scorer itself raised an error. --allow-missing turns that into a warning. An
id the eval file does not have is counted and ignored. A file that is not
UTF-8, an --out or --rows path that is one of the files read, or one that
cannot be written, stops the command with status 2.

The report (JSON, also summarised on the terminal):

  about      what the number is: its name, unit and direction, the scorer's
             version and the sha256 of its source files, the bootstrap's
             resamples and level.
  headline   'score': the unweighted mean over the 16 headline groups of
             each group's mean primary metric (score.registry: every task is
             a group, except that title-candidates is pooled with
             title-normalise, five small US tasks into 'us-other' and four
             US requirement tasks into 'us-requirements'). Two tasks,
             us-role-software and us-role-tasks, are in no group: they are
             under 'tasks' and in 'outside' (task -> primary, score, strict,
             lenient, rows) and in no other number of the headline;
             'rows' counts the rows of the groups, 'rows_outside' theirs.
             'lo', 'hi': a 95% interval from a bootstrap that resamples
             CLUSTERS (the held-out occupation family or the skill a row is
             about, with all its rows in every task and language): rows
             about one family are right or wrong together. The interval is
             nominal (it covered the truth about 91 times in 100 when
             simulated on the test set's clusters) and is not given (null)
             for fewer than 10 clusters. 'rows_lo',
             'rows_hi': the narrower interval that resamples rows, for
             comparison only. 'se': the standard error from the cluster
             bootstrap. 'strict' and 'lenient': the same mean over the
             strict and the lenient reading of the answers; the primary is
             the mean of the two. 'groups'; the mean by family; 'by_lang'
             over the 13 groups that exist in all three languages, so the
             three numbers compare; 'us' for the three English-only groups;
             'by_kind' and 'by_hard' with the number of groups each value is
             a mean of (they differ, so read them inside a task);
             'kinds_of_group': for 'us-requirements' the mean of its rows of
             each kind ('seen-occupation' and the two unseen ones), which
             together are the group;
             'by_wording' over the ESCO groups that have both prompts whose
             wording the training mix holds ('seen') and prompts whose
             wording it never holds ('unseen'), with the rows of each group,
             and 'by_wording_us' the same for the US groups, whose unseen
             rows are few; 'group_clusters': for each group
             its clusters, the share of its rows in the largest one and its
             effective number of clusters;
             'parsed' and 'format_clean' over all rows, those outside the
             headline too; 'coverage', the share of rows that had a
             prediction.
  tasks      per task: rows, the primary metric's name, its mean with the
             cluster interval and the row interval, the strict and lenient
             means, the mean per unit and per cluster (each concept or
             family counting once), every metric's mean and the rows it
             applied to, the primary by language, split and tag, for class
             fields accuracy, macro-F1, per-class figures and the confusion
             table, and the counts of outputs that held a copy of the prompt
             or were cut off.
  rows       task -> id -> [primary, strict, lenient], which score.compare
             pairs across reports; 'clusters': task -> id -> cluster.

--rows FILE also writes every row's metrics as JSONL. The bootstrap is seeded
by the task name and every number is rounded to six decimals, so the same
inputs give the same report on every machine and Python version.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

from . import metrics as M
from . import registry
from . import text as T

RESAMPLES = 1000
ALPHA = 0.05
BREAKDOWN_SKIP = ("group",)        # too many values for a table; kept per row in --rows
KINDS_COMPARED = ("unseen-family", "unseen-occupation")
WORDINGS = ("seen", "unseen")      # whether the training mix holds the prompt's wording (mix.caps.HELD_WORDING)
LOPSIDED = 0.25                    # a group is named when one cluster holds this share of its rows
MIN_RESAMPLES = 100                # of the command line: fewer give no interval worth printing


METRIC = "halo-occupations headline"
UNIT = "fraction in [0, 1], higher is better"
SCORER_FILES = ("text.py", "metrics.py", "occupations.py", "requirements.py", "us.py", "us_requirements.py", "registry.py",
                "run.py")


class RunError(Exception):
    pass


def scorer_hash():
    """sha256 over the source of the scorer modules, in a fixed order, line
    ends made '\\n': which code made a report, beside the hand-kept
    scorer_version. None when the sources are not beside the package."""
    digest = hashlib.sha256()
    folder = os.path.dirname(os.path.abspath(__file__))
    try:
        for name in SCORER_FILES:
            with open(os.path.join(folder, name), "rb") as f:
                digest.update(name.encode("ascii") + b"\0" + f.read().replace(b"\r\n", b"\n") + b"\0")
    except OSError:
        return None
    return digest.hexdigest()


def read_jsonl(path):
    out, number = [], 0
    with open(path, encoding="utf-8-sig") as f:
        try:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    raise RunError("%s line %d is not JSON" % (os.path.basename(path), number))
        except UnicodeDecodeError:
            raise RunError("%s is not UTF-8 (near line %d): write the file as UTF-8"
                           % (os.path.basename(path), number + 1))
    return out


def file_info(path):
    with open(path, "rb") as f:
        data = f.read()
    return {"file": os.path.basename(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_eval(path):
    """The rows of an eval file; every row must carry its 'score' block."""
    rows = read_jsonl(path)
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or "score" not in row or row.get("task") not in registry.PRIMARY:
            raise RunError("%s is not an eval file built by evalset.build (row %r)"
                           % (os.path.basename(path), row.get("id") if isinstance(row, dict) else row))
        if row["id"] in seen:
            raise RunError("%s holds id %s twice" % (os.path.basename(path), row["id"]))
        seen.add(row["id"])
    return rows


def as_output(value):
    """The raw text of one prediction: a string as it is; a JSON object or
    list that was already parsed is written back as JSON; anything else
    (null, a number, true) is '' and is counted as a line without text."""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return ""


def load_predictions(path):
    """(id -> raw output, facts about the file).

    Only the key 'output' is read. The facts: 'ids_given_twice' (the last
    line wins), 'lines_without_id' (no 'id', or an id that is not a
    string), 'lines_without_output' (a line with an id and no 'output' key:
    it counts as an empty answer), 'lines_with_non_text_output' (an
    'output' that is null, a number or true/false, which a generation step
    writes when it failed: it counts as an empty answer too, and the file
    as incomplete), and 'truncated', the ids whose line says the answer was
    cut off ("truncated": true or "finish_reason": "length").
    """
    outputs, facts = {}, {"ids_given_twice": 0, "lines_without_id": 0, "lines_without_output": 0,
                          "lines_with_non_text_output": 0}
    truncated = set()
    for record in read_jsonl(path):
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            facts["lines_without_id"] += 1
            continue
        if "output" not in record:
            facts["lines_without_output"] += 1
        elif not isinstance(record["output"], (str, dict, list)):
            facts["lines_with_non_text_output"] += 1
        if record["id"] in outputs:
            facts["ids_given_twice"] += 1
        outputs[record["id"]] = as_output(record.get("output"))
        cut = record.get("truncated") is True or record.get("finish_reason") in ("length", "max_tokens")
        (truncated.add if cut else truncated.discard)(record["id"])
    facts["truncated"] = truncated
    return outputs, facts


def cluster(row):
    """What a row's errors follow: its 'cluster', else its group tag, its
    unit, its id (for an eval file built before clusters were stored)."""
    block = row["score"]
    return str(block.get("cluster") or block.get("tags", {}).get("group") or block.get("unit") or row["id"])


def score_rows(rows, outputs):
    """[(row, metrics, classes)] and the scorer errors. A scorer that raises
    is a bug: the row is scored as unreadable and the error is reported."""
    scored, errors = [], []
    for row in rows:
        output = outputs.get(row["id"], "")
        try:
            metrics = registry.score(row, output)
            classes = registry.classes(row, output)
        except Exception as error:                      # noqa: BLE001 - reported, never hidden
            errors.append({"id": row["id"], "task": row["task"], "error": repr(error)[:200]})
            task = row["task"]
            metrics = {"parsed": 0.0, "format_clean": 0.0}
            for name in (registry.PRIMARY[task], registry.STRICT[task], registry.LENIENT[task]):
                metrics[name] = 0.0
            classes = {}
        scored.append((row, metrics, classes))
    return scored, errors


def interval(pairs, seed, resamples):
    """The mean of (cluster, value) pairs with the cluster interval and the
    row interval."""
    found = M.bootstrap_clusters({"all": pairs}, seed, n_resamples=resamples, alpha=ALPHA)
    by_row = M.bootstrap_mean([v for _, v in pairs], seed, n_resamples=resamples, alpha=ALPHA)
    return {"score": found["mean"], "lo": found["lo"], "hi": found["hi"], "se": found["se"],
            "rows_lo": by_row["lo"], "rows_hi": by_row["hi"], "n": found["n"], "clusters": found["clusters"]}


def by_key(pairs):
    """Mean over keys of each key's mean: (key, value) pairs -> (mean, keys)."""
    groups = defaultdict(list)
    for key, value in pairs:
        groups[key].append(value)
    return M.macro_mean(groups), len(groups)


def holds_prompt(row, output):
    """True when an output holds a copy of the row's whole user text."""
    prompt = row["messages"][0]["content"]
    return bool(output) and T.strip_prompt(output, prompt) != output


def task_report(task, scored, resamples, copies, truncated):
    name = registry.PRIMARY[task]
    primaries = [m.get(name) for _, m, _ in scored]
    out = {"rows": len(scored), "primary": name}
    out.update(interval([(cluster(row), m.get(name)) for row, m, _ in scored], "task|" + task, resamples))
    out["strict"] = {"metric": registry.STRICT[task], "score": M.mean(m.get(registry.STRICT[task]) for _, m, _ in scored)}
    out["lenient"] = {"metric": registry.LENIENT[task],
                      "score": M.mean(m.get(registry.LENIENT[task]) for _, m, _ in scored)}
    out["score_by_unit"], out["units"] = by_key(
        [(row["score"].get("unit", row["id"]), v) for (row, _, _), v in zip(scored, primaries)])
    out["score_by_cluster"], _ = by_key([(cluster(row), v) for (row, _, _), v in zip(scored, primaries)])
    out["metrics"] = M.summarise([m for _, m, _ in scored])
    breakdown = {"lang": M.mean_by((row["lang"], m.get(name)) for row, m, _ in scored),
                 "split": M.mean_by((row["split"], m.get(name)) for row, m, _ in scored)}
    tags = sorted({t for row, _, _ in scored for t in row["score"].get("tags", {}) if t not in BREAKDOWN_SKIP})
    for tag in tags:
        breakdown[tag] = M.mean_by((row["score"]["tags"][tag], m.get(name))
                                   for row, m, _ in scored if tag in row["score"].get("tags", {}))
    out["by"] = breakdown
    fields = defaultdict(lambda: ([], []))
    for _, _, classes in scored:
        for field, (gold, pred) in classes.items():
            fields[field][0].append(gold)
            fields[field][1].append(pred)
    if fields:
        out["classes"] = {field: M.class_report(golds, preds) for field, (golds, preds) in sorted(fields.items())}
    out["outputs"] = {
        "with_a_copy_of_the_prompt": sum(1 for row, _, _ in scored if row["id"] in copies),
        "cut_off_as_the_file_says": sum(1 for row, _, _ in scored if row["id"] in truncated),
    }
    return out


def group_pairs(scored, value=registry.primary, keep=None):
    """headline group -> (cluster, value) of its rows (those `keep` accepts).
    A row of a task outside the headline is in no group."""
    groups = defaultdict(list)
    for row, metrics, _ in scored:
        group = registry.GROUP[row["task"]]
        if group is not None and (keep is None or keep(row)):
            groups[group].append((cluster(row), value(row, metrics)))
    return groups


def outside(scored):
    """task -> its means and rows, for the tasks outside the headline."""
    out = {}
    for task in registry.OUTSIDE:
        mine = [(row, metrics) for row, metrics, _ in scored if row["task"] == task]
        if mine:
            out[task] = {"primary": registry.PRIMARY[task], "score": M.mean(registry.primary(r, m) for r, m in mine),
                         "strict": M.mean(registry.strict(r, m) for r, m in mine),
                         "lenient": M.mean(registry.lenient(r, m) for r, m in mine), "rows": len(mine)}
    return out


def kinds_of_group(scored, group):
    """kind -> mean primary, rows and clusters of the rows of one headline group."""
    out = {}
    for kind in sorted({row["score"].get("tags", {}).get("kind") or "" for row, _, _ in scored
                        if registry.GROUP[row["task"]] == group}):
        pairs = group_pairs(scored, keep=lambda r: (r["score"].get("tags", {}).get("kind") or "") == kind)[group]
        out[kind] = {"score": M.mean(v for _, v in pairs), "rows": len(pairs),
                     "clusters": len({name for name, _ in pairs})}
    return out


def macro(scored, keep=None, only=None, by_group=False):
    groups = group_pairs(scored, keep=keep)
    if only is not None:
        groups = {g: v for g, v in groups.items() if g in only}
    out = {"score": M.macro_mean({g: [v for _, v in pairs] for g, pairs in groups.items()}),
           "groups": len([g for g in groups.values() if g]),
           "rows": sum(len(g) for g in groups.values())}
    if by_group:
        out["rows_by_group"] = {g: len(groups[g]) for g in registry.GROUPS if groups.get(g)}
    return out


def cluster_shape(pairs):
    """How a group's rows spread over its clusters: the number of clusters,
    the share of the rows in the largest one, and the effective number of
    clusters (the square of the rows over the sum of the squared cluster
    sizes: 14 clusters of which one holds half the rows count as 3.5)."""
    sizes = defaultdict(int)
    for name, _ in pairs:
        sizes[name] += 1
    rows = sum(sizes.values())
    if not rows:
        return {"rows": 0, "clusters": 0, "largest_cluster_share": None, "effective_clusters": None}
    return {"rows": rows, "clusters": len(sizes), "largest_cluster_share": max(sizes.values()) / float(rows),
            "effective_clusters": rows * rows / float(sum(n * n for n in sizes.values()))}


def headline(scored, resamples):
    groups = group_pairs(scored)
    found = M.bootstrap_clusters(groups, "headline", n_resamples=resamples, alpha=ALPHA)
    by_row = M.bootstrap_stratified({g: [v for _, v in pairs] for g, pairs in groups.items()}, "headline",
                                    n_resamples=resamples, alpha=ALPHA)
    out = {"score": found["mean"], "lo": found["lo"], "hi": found["hi"], "se": found["se"],
           "rows_lo": by_row["lo"], "rows_hi": by_row["hi"], "rows": found["n"],
           "n_groups": found["groups"], "clusters": found["clusters"]}
    out["outside"] = outside(scored)
    out["rows_outside"] = sum(v["rows"] for v in out["outside"].values())
    for key, value in (("strict", registry.strict), ("lenient", registry.lenient)):
        other = M.bootstrap_clusters(group_pairs(scored, value), "headline", n_resamples=resamples, alpha=ALPHA)
        out[key] = {"score": other["mean"], "lo": other["lo"], "hi": other["hi"]}
    out["groups"] = {g: M.mean(v for _, v in groups[g]) for g in registry.GROUPS if groups.get(g)}
    out["group_clusters"] = {g: cluster_shape(groups[g]) for g in registry.GROUPS if groups.get(g)}
    out["parsed"] = M.mean(m.get("parsed") for _, m, _ in scored)
    out["format_clean"] = M.mean(m.get("format_clean") for _, m, _ in scored)
    out["by_family"] = {name: macro(scored, lambda r, name=name: registry.FAMILY[r["task"]] == name)
                        for name, _ in registry.FAMILIES}
    langs = sorted({row["lang"] for row, _, _ in scored})
    out["by_lang"] = {v: macro(scored, lambda r, v=v: r["lang"] == v, only=registry.ESCO_GROUPS) for v in langs}
    out["us"] = macro(scored, only=registry.US_GROUPS)
    kind = lambda r: r["score"].get("tags", {}).get("kind")          # noqa: E731
    hard = lambda r: r["score"].get("tags", {}).get("hard")          # noqa: E731
    kinds = sorted({kind(row) for row, _, _ in scored if kind(row) is not None})
    out["by_kind"] = {v: macro(scored, lambda r, v=v: kind(r) == v) for v in kinds}
    out["kinds_of_group"] = {g: kinds_of_group(scored, g) for g in registry.KINDS_APART if groups.get(g)}
    have = {v: set(group_pairs(scored, keep=lambda r, v=v: kind(r) == v)) for v in KINDS_COMPARED}
    both = set.intersection(*have.values()) if all(have.values()) else set()
    out["by_kind_same_groups"] = {v: macro(scored, lambda r, v=v: kind(r) == v, only=both) for v in KINDS_COMPARED
                                  if both}
    hards = sorted({hard(row) for row, _, _ in scored if hard(row) is not None})
    out["by_hard"] = {v: macro(scored, lambda r, v=v: hard(r) == v) for v in hards}
    wording = lambda r: r["score"].get("tags", {}).get("wording")    # noqa: E731
    have = {v: set(group_pairs(scored, keep=lambda r, v=v: wording(r) == v)) for v in WORDINGS}
    both = set.intersection(*have.values()) if all(have.values()) else set()
    # As by language: the ESCO groups, which hold nearly all the rows, apart
    # from the US groups, whose unseen rows are few.
    for key, family in (("by_wording", registry.ESCO_GROUPS), ("by_wording_us", registry.US_GROUPS)):
        mine = both & set(family)
        out[key] = {v: macro(scored, lambda r, v=v: wording(r) == v, only=mine, by_group=True)
                    for v in WORDINGS if mine}
    return out


def evaluate(rows, outputs, resamples=RESAMPLES, truncated=()):
    """The whole report for eval rows and id -> raw output, as a dict."""
    scored, errors = score_rows(rows, outputs)
    ids = {row["id"] for row in rows}
    missing = sorted(i for i in ids if i not in outputs)
    by_task = defaultdict(list)
    for item in scored:
        by_task[item[0]["task"]].append(item)
    copies = {row["id"] for row in rows if holds_prompt(row, outputs.get(row["id"], ""))}
    head = headline(scored, resamples)
    head["coverage"] = (len(ids) - len(missing)) / float(len(ids)) if ids else None
    triple = lambda row, m: [registry.primary(row, m), registry.strict(row, m), registry.lenient(row, m)]  # noqa: E731
    report = {
        "about": {
            "metric": METRIC,
            "definition": "unweighted mean over the headline groups of each group's mean primary metric",
            "unit": UNIT,
            "scorer_version": registry.VERSION,
            "scorer_sha256": scorer_hash(),
            "interval": "%d%% percentile bootstrap over clusters (held-out families and skills), %d resamples"
                        % (round(100 * (1 - ALPHA)), resamples),
            "resamples": resamples, "alpha": ALPHA,
            "groups": {g: [t for t in registry.TASKS if registry.GROUP[t] == g] for g in registry.GROUPS},
            "tasks_outside_the_headline": list(registry.OUTSIDE),
        },
        "predictions": {
            "rows": len(outputs), "missing": len(missing), "missing_ids": missing[:20],
            "unknown_ids": len([i for i in outputs if i not in ids]),
            "empty": sum(1 for i in ids if i in outputs and not outputs[i].strip()),
            "with_a_copy_of_the_prompt": len(copies),
            "cut_off_as_the_file_says": len([i for i in truncated if i in ids]),
        },
        "scorer_errors": errors,
        "headline": head,
        "tasks": {task: task_report(task, by_task[task], resamples, copies, set(truncated))
                  for task in registry.TASKS if by_task.get(task)},
        "rows": {task: {row["id"]: triple(row, m) for row, m, _ in by_task[task]}
                 for task in registry.TASKS if by_task.get(task)},
        "clusters": {task: {row["id"]: cluster(row) for row, _, _ in by_task[task]}
                     for task in registry.TASKS if by_task.get(task)},
    }
    return M.rounded(report), scored


def fmt(value):
    return "  -  " if value is None else "%.3f" % value


def problems(report):
    """What makes a run incomplete, as a list of phrases: rows or lines the
    prediction file lacks or garbles, and rows the scorer itself failed on."""
    pred = report["predictions"]
    found = []
    if pred["missing"]:
        found.append("%d of %d rows have no prediction (scored as unreadable)"
                     % (pred["missing"], report["headline"]["rows"] + report["headline"]["rows_outside"]))
    if pred.get("lines_without_id"):
        found.append("%d lines have no 'id', or an id that is not a string" % pred["lines_without_id"])
    if pred.get("lines_without_output"):
        found.append("%d lines have no 'output' key (scored as empty)" % pred["lines_without_output"])
    if pred.get("lines_with_non_text_output"):
        found.append("%d lines have an 'output' that is not text (null, a number or true/false; scored as "
                     "empty)" % pred["lines_with_non_text_output"])
    if pred.get("ids_given_twice"):
        found.append("%d ids are given twice (the last line was used)" % pred["ids_given_twice"])
    if report.get("scorer_errors"):
        found.append("%d rows raised an error in the scorer (scored as unreadable; a bug to report)"
                     % len(report["scorer_errors"]))
    return found


def summary(report):
    """The terminal table of one report."""
    head = report["headline"]
    lines = ["%-28s %-13s %6s  %-15s %6s %7s %6s %6s" % (
        "task", "primary", "score", "95% interval", "strict", "lenient", "parsed", "rows")]
    for task, t in report["tasks"].items():
        parsed = t["metrics"].get("parsed", {}).get("mean")
        lines.append("%-28s %-13s %6s  [%s, %s] %6s %7s %6s %6d" % (
            task + (" *" if task in registry.OUTSIDE else ""), t["primary"], fmt(t["score"]), fmt(t["lo"]),
            fmt(t["hi"]), fmt(t["strict"]["score"]), fmt(t["lenient"]["score"]), fmt(parsed), t["rows"]))
    if head.get("outside"):
        lines.append("* outside the headline (%s): in no group and in no line below; %d rows"
                     % (", ".join(head["outside"]), head["rows_outside"]))
    lines.append("")
    lines.append("headline (mean of %d groups): %s  [%s, %s]   se %s   rows %d in %d clusters" % (
        head["n_groups"], fmt(head["score"]), fmt(head["lo"]), fmt(head["hi"]), fmt(head["se"]),
        head["rows"], head["clusters"]))
    lines.append("  the interval resamples clusters (held-out families and skills); resampling rows gives [%s, %s]"
                 % (fmt(head["rows_lo"]), fmt(head["rows_hi"])))
    lines.append("  strict %s [%s, %s]   lenient %s [%s, %s]   (the headline is the mean of the two)" % (
        fmt(head["strict"]["score"]), fmt(head["strict"]["lo"]), fmt(head["strict"]["hi"]),
        fmt(head["lenient"]["score"]), fmt(head["lenient"]["lo"]), fmt(head["lenient"]["hi"])))
    lines.append("  parsed %s   format_clean %s   coverage %s" % (
        fmt(head["parsed"]), fmt(head["format_clean"]), fmt(head.get("coverage"))))

    def cells(found):
        return "   ".join("%s %s (%d groups)" % (name, fmt(v["score"]), v["groups"]) for name, v in found.items())
    lines.append("%-10s %s" % ("family", cells(head["by_family"])))
    lines.append("%-10s %s   | us %s (%d groups, English only)" % (
        "lang", cells(head["by_lang"]), fmt(head["us"]["score"]), head["us"]["groups"]))
    if head.get("by_kind_same_groups"):
        lines.append("%-10s %s   (the same groups)" % ("kind", cells(head["by_kind_same_groups"])))
    lines.append("%-10s %s   (different groups: compare inside a task)" % ("kind", cells(head["by_kind"])))
    for group, found in (head.get("kinds_of_group") or {}).items():
        lines.append("%-10s %s: %s   (its rows by kind; the group is all of them)" % ("kind", group, "   ".join(
            "%s %s (%d rows)" % (name, fmt(v["score"]), v["rows"]) for name, v in found.items())))
    lines.append("%-10s %s" % ("hard", cells(head["by_hard"])))
    if head.get("by_wording"):
        us = head.get("by_wording_us") or {}
        lines.append("%-10s %s   (the same ESCO groups; 'unseen' is a wording the training mix never holds)%s"
                     % ("wording", cells(head["by_wording"]),
                        "" if not us else "   | us " + "   ".join(
                            "%s %s (%d rows)" % (name, fmt(v["score"]), v["rows"]) for name, v in us.items())))
        fewest = min((n for v in head["by_wording"].values() for n in v.get("rows_by_group", {}).values()), default=0)
        lines.append("%-10s the smallest group has %d rows of one wording: read the two headlines, not a group"
                     % ("", fewest))
    lopsided = [(g, c) for g, c in (head.get("group_clusters") or {}).items()
                if c["clusters"] and (c["largest_cluster_share"] >= LOPSIDED or c["clusters"] < M.MIN_CLUSTERS)]
    if lopsided:
        lines.append("groups that rest on few clusters: " + "; ".join(
            "%s %d rows in %d clusters, %d%% in one (effective %.1f)" % (
                g, c["rows"], c["clusters"], round(100 * c["largest_cluster_share"]), c["effective_clusters"])
            for g, c in lopsided))
    pred = report["predictions"]
    notes = []
    if pred["unknown_ids"]:
        notes.append("%d ids not in the eval file" % pred["unknown_ids"])
    if pred["empty"]:
        notes.append("%d empty outputs" % pred["empty"])
    if pred["with_a_copy_of_the_prompt"]:
        notes.append("%d outputs hold a copy of the prompt ('output' must be the completion only)"
                     % pred["with_a_copy_of_the_prompt"])
    if pred["cut_off_as_the_file_says"]:
        notes.append("%d outputs cut off at the token limit" % pred["cut_off_as_the_file_says"])
    if report["scorer_errors"]:
        notes.append("%d scorer errors" % len(report["scorer_errors"]))
    if notes:
        lines.append("predictions: " + "; ".join(notes))
    for found in problems(report):
        lines.append("INCOMPLETE: " + found)
    return "\n".join(lines)


def run(eval_path, pred_path, resamples=RESAMPLES):
    """(report, scored rows) for two files."""
    rows = load_eval(eval_path)
    outputs, facts = load_predictions(pred_path)
    truncated = facts.pop("truncated")
    report, scored = evaluate(rows, outputs, resamples, truncated)
    report["eval"] = dict(file_info(eval_path), rows=len(rows))
    report["predictions"] = dict(file_info(pred_path), **dict(facts, **report["predictions"]))
    order = ["about", "eval", "predictions", "scorer_errors", "headline", "tasks", "rows", "clusters"]
    return {k: report[k] for k in order}, scored


def resamples_arg(text):
    """The --resamples argument: an integer of at least MIN_RESAMPLES."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < MIN_RESAMPLES:
        raise argparse.ArgumentTypeError("give at least %d resamples (the default is %d)" % (MIN_RESAMPLES, RESAMPLES))
    return value


def same_file(a, b):
    """True when two paths name one file (which need not exist yet)."""
    try:
        if os.path.exists(a) and os.path.exists(b):
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def overwrites(outputs, inputs):
    """The first of `outputs` (None entries skipped) that is one of `inputs`,
    or None: a report must never be written over a file that is read."""
    for out in outputs:
        if out and any(same_file(out, given) for given in inputs if given):
            return out
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m score.run", description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval", required=True, help="out/eval/test.jsonl or dev.jsonl")
    parser.add_argument("--pred", required=True, help='JSONL of {"id", "output"}')
    parser.add_argument("--out", help="where to write the report (JSON)")
    parser.add_argument("--rows", help="where to write every row's metrics (JSONL)")
    parser.add_argument("--resamples", type=resamples_arg, default=RESAMPLES,
                        help="bootstrap resamples (default 1000, at least %d)" % MIN_RESAMPLES)
    parser.add_argument("--allow-missing", action="store_true",
                        help="exit 0 although rows have no prediction, lines no id or no text in 'output', an id "
                             "comes twice or the scorer failed on a row")
    parser.add_argument("--quiet", action="store_true", help="do not print the table")
    args = parser.parse_args(argv)
    clash = overwrites([args.out, args.rows], [args.eval, args.pred])
    if clash or (args.out and args.rows and same_file(args.out, args.rows)):
        print("score.run: --out and --rows must not be %s" % (
            "the file %s that is read" % os.path.basename(clash) if clash else "one file"), file=sys.stderr)
        return 2
    try:
        report, scored = run(args.eval, args.pred, args.resamples)
    except RunError as error:
        print("score.run: %s" % error, file=sys.stderr)
        return 2
    except OSError as error:
        print("score.run: cannot read %s (%s)" % (os.path.basename(str(error.filename)), error.strerror),
              file=sys.stderr)
        return 2
    try:
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
        if args.rows:
            with open(args.rows, "w", encoding="utf-8") as f:
                for row, metrics, _ in scored:
                    f.write(json.dumps({"id": row["id"], "task": row["task"], "lang": row["lang"],
                                        "split": row["split"], "cluster": cluster(row),
                                        "tags": row["score"].get("tags", {}),
                                        "metrics": M.rounded(metrics)}, ensure_ascii=False) + "\n")
    except OSError as error:
        print("score.run: cannot write %s (%s)" % (os.path.basename(str(error.filename)), error.strerror),
              file=sys.stderr)
        return 2
    if not args.quiet:
        print(summary(report))
    found = problems(report)
    if found and not args.allow_missing:
        print("score.run: the prediction file is not complete: %s. Fix the run, or pass --allow-missing to "
              "accept it." % "; ".join(found), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
