"""Paired comparison of two or more systems scored on the same eval file.

    python3 -m score.compare base.json tuned.json
    python3 -m score.compare base.json seed1.json seed2.json seed3.json --out comparison.json
    python3 -m score.compare --base base1.json base2.json --system tuned1.json tuned2.json tuned3.json
    python3 -m score.compare --eval out/eval/test.jsonl base.jsonl tuned.jsonl

Each argument is a report written by score.run (it holds every row's primary
metric and cluster) or, with --eval, a prediction file, which is scored
first. Without --base and --system the first file is the baseline and every
other one is compared with it.

For each system against the baseline:

  headline  the difference of the two headline scores (mean over the 16
            headline groups of the group's mean primary; a task outside the
            headline, score.registry.OUTSIDE, is in no group, and
            'tasks_outside_the_headline' names those tasks), with a 95% paired
            bootstrap interval that resamples CLUSTERS, the same for both
            systems: a cluster is the held-out occupation family or the
            skill a row is about, with all its rows in every task and
            language (score.metrics.bootstrap_clusters_paired). Rows about
            one family are right or wrong together, so an interval that
            resamples rows is too narrow; that one is printed beside it as
            'rows_lo', 'rows_hi' for comparison only. 'strict' and 'lenient'
            give the same difference for the strict and the lenient reading
            of the answers. 'detectable' is 2.8 standard errors: a true
            difference of that size is found 4 times in 5.
  groups    the same for each headline group alone.
  tasks     the same for each task alone, those outside the headline too.

A difference is called 'better' or 'worse' only when its interval leaves
zero out; 'equal' when no row, or no resample, differs at all; 'too few
clusters' when
the rows compared sit in fewer than 10 clusters (one cluster resampled is
itself every time, so any difference would look certain: no interval is
given); otherwise 'unclear'. p_better is the share of resamples in which
the system beat the baseline. The interval is nominal: simulated on the
cluster layout of the test set, where a few families hold half the rows,
the 95% interval of a paired difference covered the truth about 92 times
in 100 (91 for one headline, 88 to 96 for a single group). A 'better' is
wrong by chance some 8 times in 100, not 5: a difference should clear zero
with room. One comparison prints 43 intervals: one or two of the
per-task verdicts are expected to be wrong by chance, so read the headline
first and the tasks as a description.

Several runs. With three or more files and no --base/--system the later
ones are read as runs of one system (seeds); with --base and --system each
side may have several runs. 'runs' gives the spread of the headline scores
of each side, and 'mean_of_runs' compares the per-row means of the two
sides. Its interval covers the sampling of rows and clusters only, NOT the
run-to-run variance: read it together with the spread of the runs.

The systems must have been scored on the same eval file by the same scorer:
reports whose eval file hashes differ are refused, and so are reports of
different scorer versions (the rules differ, so the difference would not be
the models'), a report that does not name its eval file (unless
--allow-missing), and a row that one report has and another lacks, unless
--common keeps only the rows all of them have (the count is reported). A
report made from an incomplete run (rows without a prediction, lines without
an id or without text in 'output', an id given twice, rows on which the
scorer raised an error) is refused unless --allow-missing: a run that
crashed half way would otherwise be reported as a gain for the other
system. The comparison names what it measured: the metric and its unit, the
scorer's version and source hash, and for each input the sha256 of its
prediction file and its headline score. The bootstrap is
seeded by the task or group name and numbers are rounded to six decimals,
so the result is the same on every machine and Python version.

Pure: standard library, score.metrics, score.registry and, for --eval,
score.run.
"""
import argparse
import json
import os
import sys

from . import metrics as M
from . import registry

RESAMPLES = 1000
ALPHA = 0.05
METRIC = "halo-occupations headline"                  # as score.run names it
UNIT = "fraction in [0, 1], higher is better"
POWER_FACTOR = 2.8            # z(0.975) + z(0.80): detectable difference in standard errors
INCOMPLETE = ("missing", "lines_without_id", "lines_without_output", "lines_with_non_text_output",
              "ids_given_twice")
TOO_FEW = "too few clusters"


class CompareError(Exception):
    pass


def as_triple(value):
    """One row's [primary, strict, lenient]; a report written before the two
    readings were stored gives the primary three times."""
    if isinstance(value, list) and len(value) == 3:
        return value
    return [value, value, value]


def system_of(report, name):
    """What a comparison needs of one report."""
    rows = report.get("rows") if isinstance(report, dict) else None
    if not isinstance(rows, dict) or not rows:
        raise CompareError("%s holds no per-row scores" % name)
    pred = report.get("predictions") or {}
    about = report.get("about") or {}
    incomplete = {k: pred[k] for k in INCOMPLETE if pred.get(k)}
    if report.get("scorer_errors"):
        incomplete["scorer_errors"] = len(report["scorer_errors"])
    return {
        "name": name,
        "rows": {task: {i: as_triple(v) for i, v in found.items()} for task, found in rows.items()},
        "clusters": report.get("clusters") or {},
        "eval_sha256": (report.get("eval") or {}).get("sha256"),
        "predictions_sha256": pred.get("sha256"),
        "scorer_version": about.get("scorer_version"),
        "scorer_sha256": about.get("scorer_sha256"),
        "headline": (report.get("headline") or {}).get("score"),
        "incomplete": incomplete,
        "empty": pred.get("empty", 0),
    }


def load_report(path):
    """A report of score.run, as system_of reads it."""
    name = os.path.basename(path)
    with open(path, encoding="utf-8-sig") as f:
        try:
            report = json.load(f)
        except ValueError:
            raise CompareError("%s is not a report of score.run (give prediction files with --eval)" % name)
    return system_of(report, name)


def load_system(path, eval_path=None):
    if eval_path is None:
        return load_report(path)
    from . import run
    report, _ = run.run(eval_path, path, resamples=1)
    return system_of(report, os.path.basename(path))


def check_same_eval(systems, allow_missing=False):
    """Stop unless the systems were scored on one eval file, by one version
    of the scorer, and from complete prediction files."""
    hashes = {s["eval_sha256"] for s in systems if s["eval_sha256"]}
    if len(hashes) > 1:
        raise CompareError("the reports were scored on different eval files (%s); score every system on the "
                           "same file" % ", ".join("%s %s" % (s["name"], str(s["eval_sha256"])[:12]) for s in systems))
    versions = {str(s.get("scorer_version")) for s in systems}
    if len(versions) > 1:
        raise CompareError("the reports were made by different versions of the scorer (%s): the rules differ, so "
                           "the difference would not be the models'; score every system again with one scorer"
                           % ", ".join("%s version %s" % (s["name"], s.get("scorer_version")) for s in systems))
    unknown = [s["name"] for s in systems if not s["eval_sha256"]]
    if unknown and not allow_missing:
        raise CompareError("%s: the report does not say which eval file it was scored on (no eval sha256); "
                           "score it again with score.run, or pass --allow-missing" % ", ".join(unknown))
    broken = [s for s in systems if s["incomplete"]]
    if broken and not allow_missing:
        raise CompareError("incomplete prediction files: %s. Fix the runs, or pass --allow-missing" % "; ".join(
            "%s (%s)" % (s["name"], ", ".join("%s %d" % (k, v) for k, v in s["incomplete"].items()))
            for s in broken))


def aligned(systems, common=False):
    """(task -> ordered ids, rows dropped) for systems scored on the same rows."""
    ids = {}
    dropped = 0
    tasks = [t for t in registry.TASKS if any(t in s["rows"] for s in systems)]
    for task in tasks:
        sets = [set(s["rows"].get(task, {})) for s in systems]
        shared = set.intersection(*sets)
        extra = set.union(*sets) - shared
        if extra and not common:
            who = [s["name"] for s, found in zip(systems, sets) if found != shared]
            raise CompareError("%s: %d rows are not in every report (%s); score all systems on one eval "
                               "file, or pass --common" % (task, len(extra), ", ".join(who)))
        dropped += len(extra)
        if shared:
            ids[task] = sorted(shared)
    if not ids:
        raise CompareError("the reports share no row")
    return ids, dropped


def verdict(found, identical=False):
    if found["diff"] is None:
        return "no rows"
    if identical:
        return "equal"
    if found["lo"] is None:
        return TOO_FEW
    if found["lo"] == 0 and found["hi"] == 0 and found["diff"] == 0:
        return "equal"
    if found["lo"] > 0:
        return "better"
    if found["hi"] < 0:
        return "worse"
    return "unclear"


def tidy(found, by_row=None, identical=False):
    out = {"base": found["mean_a"], "system": found["mean_b"], "diff": found["diff"],
           "lo": found["lo"], "hi": found["hi"], "se": found.get("se"),
           "detectable": None if found.get("se") is None else POWER_FACTOR * found["se"],
           "p_better": found["p_better"], "p_worse": found["p_worse"], "rows": found["n"],
           "clusters": found.get("clusters"), "verdict": verdict(found, identical)}
    if by_row is not None:
        out["rows_lo"], out["rows_hi"] = by_row["lo"], by_row["hi"]
    return out


def clusters_of(systems, ids):
    """task -> id -> cluster, from the first system that has it; the id
    itself where no report says (then rows are resampled one by one)."""
    out = {}
    for task, found in ids.items():
        known = next((s["clusters"][task] for s in systems if task in s["clusters"]), {})
        out[task] = {i: str(known.get(i, i)) for i in found}
    return out


def compare(base, system, ids, clusters, resamples=RESAMPLES):
    """The paired comparison of one system (task -> id -> triple) with the
    baseline."""
    def rows_of(task, k):
        return [(clusters[task][i], base[task][i][k], system[task][i][k]) for i in ids[task]]

    def by_group(k):
        groups = {}
        for task in ids:
            if registry.GROUP[task] is not None:
                groups.setdefault(registry.GROUP[task], []).extend(rows_of(task, k))
        return groups

    def paired(groups, seed):
        found = M.bootstrap_clusters_paired(groups, seed, n_resamples=resamples, alpha=ALPHA)
        by_row = M.bootstrap_paired_stratified({g: [a for _, a, _ in v] for g, v in groups.items()},
                                               {g: [b for _, _, b in v] for g, v in groups.items()},
                                               seed, n_resamples=resamples, alpha=ALPHA)
        return tidy(found, by_row, same(groups))

    def same(groups):
        return all(a == b for rows in groups.values() for _, a, b in rows)

    groups = by_group(0)
    out = {
        "headline": paired(groups, "compare|headline"),
        "groups": {g: paired({g: groups[g]}, "compare|group|" + g) for g in registry.GROUPS if g in groups},
        "tasks": {t: paired({t: rows_of(t, 0)}, "compare|task|" + t) for t in registry.TASKS if t in ids},
    }
    out["headline"]["n_groups"] = len(groups)
    for k, name in ((1, "strict"), (2, "lenient")):
        mine = by_group(k)
        found = tidy(M.bootstrap_clusters_paired(mine, "compare|headline", n_resamples=resamples, alpha=ALPHA),
                     identical=same(mine))
        out["headline"][name] = {key: found[key] for key in ("base", "system", "diff", "lo", "hi", "verdict")}
    counts = {"better": 0, "worse": 0, "unclear": 0, "equal": 0, "no rows": 0, TOO_FEW: 0}
    for found in out["groups"].values():
        counts[found["verdict"]] += 1
    out["groups_better_worse_unclear_equal"] = [counts[k] for k in ("better", "worse", "unclear", "equal")]
    return out


def mean_rows(systems, ids):
    """The per-row mean of several runs (None where every run has None)."""
    return {task: {i: [M.mean([s["rows"][task][i][k] for s in systems]) for k in range(3)] for i in found}
            for task, found in ids.items()}


def headline_of(rows, ids):
    groups = {}
    for task, found in ids.items():
        if registry.GROUP[task] is not None:
            groups.setdefault(registry.GROUP[task], []).extend(rows[task][i][0] for i in found)
    return M.macro_mean(groups)


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    mean = sum(values) / len(values)
    sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
    return {"n": len(values), "mean": mean, "min": min(values), "max": max(values), "sd": sd}


def build(bases, systems, common=False, resamples=RESAMPLES, allow_missing=False):
    """The whole comparison: `bases` and `systems` are lists of loaded
    reports (system_of); several on a side are runs of one system."""
    if not bases or not systems:
        raise CompareError("give at least two systems: the baseline first")
    everyone = bases + systems
    check_same_eval(everyone, allow_missing)
    ids, dropped = aligned(everyone, common)
    clusters = clusters_of(everyone, ids)
    base = bases[0]["rows"] if len(bases) == 1 else mean_rows(bases, ids)
    hashes = {s.get("scorer_sha256") for s in everyone}
    out = {
        "metric": METRIC,
        "unit": "difference of two headline scores, each a %s; system minus baseline" % UNIT,
        "scorer_version": everyone[0].get("scorer_version"),
        "scorer_sha256": hashes.pop() if len(hashes) == 1 else None,
        "baseline": bases[0]["name"] if len(bases) == 1 else "mean of %d base runs" % len(bases),
        "eval_sha256": next((s["eval_sha256"] for s in everyone if s["eval_sha256"]), None),
        "interval": "%d%% paired percentile bootstrap over clusters, %d resamples; none for fewer than %d clusters"
                    % (round(100 * (1 - ALPHA)), resamples, M.MIN_CLUSTERS),
        "rows": sum(len(found) for found in ids.values()),
        "tasks_outside_the_headline": [t for t in registry.OUTSIDE if t in ids],
        "rows_left_out_as_not_common": dropped,
        "inputs": {s["name"]: {"role": "baseline" if s in bases else "system", "headline": s.get("headline"),
                               "predictions_sha256": s.get("predictions_sha256"),
                               "scorer_sha256": s.get("scorer_sha256"),
                               "incomplete": s["incomplete"], "empty": s["empty"]} for s in everyone},
        "systems": {s["name"]: compare(base, s["rows"], ids, clusters, resamples) for s in systems},
    }
    if len(systems) > 1 or len(bases) > 1:
        out["runs"] = {"system": dict(spread([headline_of(s["rows"], ids) for s in systems]),
                                      names=[s["name"] for s in systems])}
        if len(bases) > 1:
            out["runs"]["base"] = dict(spread([headline_of(s["rows"], ids) for s in bases]),
                                       names=[s["name"] for s in bases])
        out["mean_of_runs"] = compare(base, mean_rows(systems, ids), ids, clusters, resamples)
        out["mean_of_runs"]["note"] = ("the interval covers the sampling of rows and clusters, not the "
                                       "run-to-run variance: see 'runs'")
    return M.rounded(out)


def fmt(value):
    return "   -  " if value is None else "%+.3f" % value


def plain(value):
    return "  -  " if value is None else "%.3f" % value


def table(found, base_name, name, rows):
    lines = ["%s against %s (%d rows)" % (name, base_name, rows),
             "%-28s %6s %6s %7s  %-18s %8s  %s" % (
                 "task", "base", "system", "diff", "95% interval", "p_better", "verdict")]
    for task, t in found["tasks"].items():
        lines.append("%-28s %6s %6s %7s  [%s, %s] %8s  %s" % (
            task + (" *" if task in registry.OUTSIDE else ""), plain(t["base"]), plain(t["system"]), fmt(t["diff"]),
            fmt(t["lo"]), fmt(t["hi"]), plain(t["p_better"]), t["verdict"]))
    h = found["headline"]
    starred = [t for t in registry.OUTSIDE if t in found["tasks"]]
    if starred:
        lines.append("* outside the headline (%s): in no group" % ", ".join(starred))
    lines.append("%-28s %6s %6s %7s  [%s, %s] %8s  %s" % (
        "headline (%d groups)" % h["n_groups"], plain(h["base"]), plain(h["system"]), fmt(h["diff"]),
        fmt(h["lo"]), fmt(h["hi"]), plain(h["p_better"]), h["verdict"]))
    lines.append("  the interval resamples %s clusters; resampling rows gives [%s, %s]; detectable difference %s"
                 % (h["clusters"], fmt(h["rows_lo"]), fmt(h["rows_hi"]), plain(h["detectable"])))
    for key in ("strict", "lenient"):
        v = h[key]
        lines.append("  %-8s %6s %6s %7s  [%s, %s]  %s" % (
            key, plain(v["base"]), plain(v["system"]), fmt(v["diff"]), fmt(v["lo"]), fmt(v["hi"]), v["verdict"]))
    lines.append("groups better / worse / unclear / equal: %d / %d / %d / %d"
                 % tuple(found["groups_better_worse_unclear_equal"]))
    few = [t for t, v in found["tasks"].items() if v["verdict"] == TOO_FEW]
    if few:
        lines.append("no interval, fewer than %d clusters: %s" % (M.MIN_CLUSTERS, ", ".join(few)))
    lines.append("")
    return lines


def summary(result):
    lines = []
    for name, found in result["systems"].items():
        lines += table(found, result["baseline"], name, result["rows"])
    if "runs" in result:
        for side, r in sorted(result["runs"].items()):
            lines.append("%d %s runs: headline mean %s, min %s, max %s, sd %s" % (
                r["n"], side, plain(r.get("mean")), plain(r.get("min")), plain(r.get("max")), plain(r.get("sd"))))
        h = result["mean_of_runs"]["headline"]
        lines.append("mean of runs against %s: %s  [%s, %s]  %s  (row and cluster sampling only; the spread of "
                     "the runs is above)" % (result["baseline"], fmt(h["diff"]), fmt(h["lo"]), fmt(h["hi"]),
                                             h["verdict"]))
    for name, facts in result["inputs"].items():
        if facts["incomplete"] or facts["empty"]:
            lines.append("%s: %s%d empty outputs" % (
                name, "".join("%s %d, " % (k, v) for k, v in facts["incomplete"].items()), facts["empty"]))
    if result["rows_left_out_as_not_common"]:
        lines.append("%d rows left out: not in every report" % result["rows_left_out_as_not_common"])
    if result.get("scorer_sha256") is None and any(v.get("scorer_sha256") for v in result["inputs"].values()):
        lines.append("note: the reports were made by scorer sources that differ (scorer_sha256), though the version "
                     "is the same")
    return "\n".join(lines).rstrip()


def resamples_arg(text):
    """The --resamples argument: an integer of at least 100."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 100:
        raise argparse.ArgumentTypeError("give at least 100 resamples (the default is %d)" % RESAMPLES)
    return value


def same_file(a, b):
    """True when two paths name one file (which need not exist yet)."""
    try:
        if os.path.exists(a) and os.path.exists(b):
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def unique_names(systems):
    seen = []
    for s in systems:
        name = s["name"]
        for ending in (".jsonl", ".json"):
            if name.endswith(ending):
                name = name[:-len(ending)]
        while name in seen:
            name += "'"
        seen.append(name)
        s["name"] = name
    return systems


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m score.compare", description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", help="reports of score.run (or prediction files with --eval); "
                                                 "the baseline first")
    parser.add_argument("--base", nargs="+", default=[], help="the runs of the baseline (instead of the first file)")
    parser.add_argument("--system", nargs="+", default=[], help="the runs of the system compared with it")
    parser.add_argument("--eval", help="an eval file: the arguments are then prediction files")
    parser.add_argument("--out", help="where to write the comparison (JSON)")
    parser.add_argument("--common", action="store_true", help="keep only the rows every system has")
    parser.add_argument("--allow-missing", action="store_true",
                        help="compare although a prediction file was incomplete")
    parser.add_argument("--resamples", type=resamples_arg, default=RESAMPLES,
                        help="bootstrap resamples (default 1000, at least 100)")
    parser.add_argument("--quiet", action="store_true", help="do not print the table")
    args = parser.parse_args(argv)
    given = list(args.files) + list(args.base) + list(args.system) + ([args.eval] if args.eval else [])
    if args.out and any(same_file(args.out, path) for path in given):
        print("score.compare: --out must not be %s, a file that is read" % os.path.basename(args.out),
              file=sys.stderr)
        return 2
    try:
        if bool(args.base) != bool(args.system) or (args.base and args.files):
            raise CompareError("give either files (the baseline first) or both --base and --system")
        base_paths = args.base or args.files[:1]
        system_paths = args.system or args.files[1:]
        loaded = unique_names([load_system(path, args.eval) for path in base_paths + system_paths])
        bases, systems = loaded[:len(base_paths)], loaded[len(base_paths):]
        result = build(bases, systems, args.common, args.resamples, args.allow_missing)
    except CompareError as error:
        print("score.compare: %s" % error, file=sys.stderr)
        return 2
    except OSError as error:
        print("score.compare: cannot read %s (%s)" % (os.path.basename(str(error.filename)), error.strerror),
              file=sys.stderr)
        return 2
    except Exception as error:                       # a RunError from --eval
        if type(error).__name__ != "RunError":
            raise
        print("score.compare: %s" % error, file=sys.stderr)
        return 2
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
        except OSError as error:
            print("score.compare: cannot write %s (%s)" % (os.path.basename(str(error.filename)), error.strerror),
                  file=sys.stderr)
            return 2
    if not args.quiet:
        print(summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
