"""The fixed dev and test sets: sampled from the gold eval splits, annotated.

    python3 -m evalset.build            build and write out/eval/
    python3 -m evalset.build --check    build, compare with what is on disk, write nothing

Takes its rows from out/gold/<task>/eval_a.jsonl and eval_b.jsonl (never a
train file); their 'score' blocks are built from the ESCO and O*NET source
files (HALO_DATA_ROOT) and out/reports/gold-requirements-scoring.jsonl. It
writes, under out/eval/:

  test.jsonl     the rows a model is reported on
  dev.jsonl      a smaller set for choosing checkpoints and settings
  manifest.json  the rule, the caps, the counts, the hashes, the budget

Each line is a gold row (id, task, lang, split, messages, concepts, source,
answer) with one more key, "score": what the task's scorer needs to score an
output for that row (accepted labels, full lists, codes ...), the input the
prompt asks about, the concept the row is about ('unit'), the cluster its
errors follow ('cluster'), for a prose row a few reference texts of other
rows ('distractors') and its tags. With it a prediction file is scored from
the eval file alone: no ESCO, no O*NET, no network (score.run).

How rows are chosen. Nothing is random; every choice is a salted SHA-256.

  side   A row is a dev row when the hash of its deciding key falls in the
         first DEV_PERCENT of 100, else a test row. The keys of a row
         (evalset.sources.placement) are the held-out things it is tied to:
         the held-out FAMILY of every held-out occupation it names (its
         ISCO-08 minor group in eval_a, its ESCO subtree in eval_b; for a US
         row, of the occupations the crosswalk maps its code to) and the
         held-out skill it is about. A us-requirements row has the keys of
         the code it is ABOUT, and for a code seen in training whose
         requirements alone are held out 'onet-req:' + its six-digit SOC
         code. The first decides; when another key of
         the row falls on the other side the row is left out. So a held-out
         family is in dev or in test, never in both, in every task and
         language: an occupation, its siblings, its broader occupation, the
         candidates of an ambiguous title and the US titles mapped to it stay
         together, and so does a held-out skill with every row about it.
         build() checks it and stops otherwise. One thing is shared on
         purpose: a skill named INSIDE a requirements list may also be named
         in a list of the other side (a list names dozens; the count is in
         the manifest). So is the code that gave a wrong option of a
         us-task-choice row: the prompt shows one statement of it and not
         its title (counted in the manifest too).
  twin   A row of title-normalise, title-pivot or skill-normalise is left
         out when its input is also a label of another concept, as written
         or up to punctuation, a plural or a spelling variant
         (evalset.sources.seen_twin): two prompts that differ by a hyphen
         would ask for two different answers, and a title that two held-out
         occupations share has one gold answer of two. The us-requirements
         tasks need no such rule: an O*NET-SOC title names one code, a
         product is asked once, and a statement asked is no other code's
         (gold.us_requirements; tests hold it on the rows taken).
  cell   (task, language, kind), kind being why the row is held out:
         'unseen-family' (a held-out ISCO-08 minor group, split eval_a),
         'unseen-occupation' (a held-out ESCO subtree) or 'held-out-skill' (a
         seen occupation with a held-out skill); the last two share eval_b
         and are reported apart. The US rows have kinds of their own
         ('unseen-esco-family', 'unseen-esco-occupation' and, in the
         us-requirements tasks, 'seen-occupation'). us-preparation asks one
         of two fields and its cells are per field too.
  cap    Inside a cell the rows are ordered by the hash of their id and the
         first CAPS[side] are taken (TASK_CAPS for the task with the longest
         answers). A cell with fewer rows gives them all.

Every row taken is annotated (score.registry.annotate) and then scored
against its own gold answer: the build stops unless 'parsed' and the
primary, strict and lenient metrics are all 1.0 on every row, so a row the
scorer cannot score right is never published.

A prose row also gets DISTRACTORS reference texts of other rows of its task,
language and side (other concepts, first by the hash of the two ids): the
scorer measures how much closer an answer is to its own reference than to
those (score.metrics.chrf_contrast). A text that is all but the row's own
reference (chrF above NEAR_DUPLICATE: the same boilerplate with one word
changed) is passed over. A us-role-tasks row gets, the same way, up to
score.us_requirements.CONTRAST_LISTS statement lists of rows of its side
about other codes, less the statements that are its own or nearly so
(score.us_requirements.add_contrast).
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from lib.paths import OUT
from lib.split import EVAL_A, EVAL_B, TRAIN, occupation_split, skill_split
from mix.build import wording_status
from score import metrics, registry, us_requirements

from . import sources as S

SALT = "halo-eval-v1"
DEV_PERCENT = 20
SIDES = ("test", "dev")
CAPS = {"test": 100, "dev": 25}
TASK_CAPS = {"role-requirements": {"test": 50, "dev": 12}}
EVAL_SPLITS = (EVAL_A, EVAL_B)
CELL_FIELD_TASKS = ("us-preparation",)     # the cells of these tasks are per field asked (the answer's one key) too
PROSE_TASKS = ("describe-occupation", "skill-describe", "us-describe-occupation")
DISTRACTORS = 5
NEAR_DUPLICATE = 0.8      # chrF of a distractor against the row's reference above which it is passed over
TWIN_KIND = {"title-normalise": S.OCCUPATION, "title-pivot": S.OCCUPATION, "skill-normalise": S.SKILL}
LIST_TASKS = ("role-requirements", "role-requirements-bucket")
TWIN = "input is also a label of another concept"
NOTICE = "NOTICE"


class BuildError(Exception):
    pass


def attribution(rows):
    """The credits that must travel with the rows: the project's NOTICE,
    word for word, and the rows per source."""
    path = Path(__file__).resolve().parent.parent / NOTICE
    if not path.is_file():
        raise BuildError("no %s file at the root of the project: the eval sets may not be written without "
                         "their credits" % NOTICE)
    return {"file": NOTICE, "text": path.read_text(encoding="utf-8"),
            "rows_by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
            "note": "Every row of test.jsonl and dev.jsonl names its source in 'source'. Repeat the text "
                    "wherever the rows are published."}


def digest(text):
    return int(hashlib.sha256((SALT + ":" + text).encode("utf-8")).hexdigest(), 16)


def side_of_key(key):
    """'dev' or 'test' for one placement key."""
    return "dev" if digest("side:" + key) % 100 < DEV_PERCENT else "test"


def side_of(row):
    """'dev', 'test' or None (left out: its keys fall on both sides)."""
    key, others = S.placement(row)
    side = side_of_key(key)
    return side if all(side_of_key(k) == side for k in others) else None


def rank(row):
    return (digest("rank:" + row["id"]), row["id"])


def cap(task, side):
    return TASK_CAPS.get(task, CAPS)[side]


def gold_rows(task):
    """The eval rows of one task, eval_a then eval_b, in file order."""
    for split in EVAL_SPLITS:
        path = OUT / "gold" / task / (split + ".jsonl")
        if not path.exists():
            raise BuildError("missing %s/%s.jsonl under the gold output" % (task, split))
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def cell_of(row):
    """(language, kind) of a row, with the field asked in CELL_FIELD_TASKS."""
    cell = (row["lang"], S.kind_of(row))
    return cell + tuple(row["answer"]) if row["task"] in CELL_FIELD_TASKS else cell


def annotated(row):
    """The row with its 'score' block (not yet checked: see checked())."""
    out = dict(row)
    block = registry.annotate(row)
    block["cluster"] = S.cluster_of(row)
    wording = wording_status(row["task"], row["lang"], row["messages"][0]["content"])
    if wording is None:
        raise BuildError("%s: the prompt matches no wording of %s" % (row["id"], row["task"]))
    block["tags"]["wording"] = wording
    out["score"] = block
    return out


def is_twin(row):
    """True for an annotated row whose input is also a label of another concept."""
    kind = TWIN_KIND.get(row["task"])
    if kind is None:
        return False
    own = [c for c in row["concepts"] if (S.is_occupation(c) if kind == S.OCCUPATION else S.is_skill(c))]
    return S.seen_twin(kind, row["lang"], row["score"]["input"], own)


def choose(task):
    """({side: annotated rows taken}, {side: {cell: rows available}}, rows
    left out by reason) for one task."""
    cells = {side: defaultdict(list) for side in SIDES}
    left_out = Counter()
    longest = 0
    for row in gold_rows(task):
        longest = max(longest, len(row["messages"][1]["content"]))
        side = side_of(row)
        if side is None:
            left_out["keys on both sides"] += 1
            continue
        cells[side][cell_of(row)].append(row)
    need = max(registry.MIN_NEW_TOKENS, int(round(2 * longest / registry.CHARS_PER_TOKEN)))
    if registry.MAX_NEW_TOKENS[task] < need:
        raise BuildError("%s: score.registry.MAX_NEW_TOKENS is %d, the gold answers need %d"
                         % (task, registry.MAX_NEW_TOKENS[task], need))
    taken, available = {}, {}
    for side in SIDES:
        taken[side], available[side] = [], {}
        for cell in sorted(cells[side]):
            rows = sorted(cells[side][cell], key=rank)
            available[side][cell] = len(rows)
            kept = []
            for row in rows:
                if len(kept) == cap(task, side):
                    break
                found = annotated(row)
                if is_twin(found):
                    left_out[TWIN] += 1
                    continue
                kept.append(found)
            taken[side] += kept
    return taken, available, dict(sorted(left_out.items()))


def add_distractors(rows):
    """Give every prose row DISTRACTORS reference texts of other rows of its
    task and language in `rows` (one side), about other concepts: the first
    by sha256 of the two ids that are not near-duplicates of the row's own
    reference (chrF above NEAR_DUPLICATE; the descriptions of two lecturers
    differ by the subject alone, and such a text in the denominator makes
    the same raw difference worth up to twice as much). A row with no such
    other row gets none and is then scored by plain chrF."""
    pools = defaultdict(list)
    for r in rows:
        if r["task"] in PROSE_TASKS:
            pools[(r["task"], r["lang"])].append(r)
    for pool in pools.values():
        for r in pool:
            others = [o for o in pool if o["score"]["unit"] != r["score"]["unit"] and o["answer"] != r["answer"]]
            others.sort(key=lambda o: (digest("distractor:%s:%s" % (r["id"], o["id"])), o["id"]))
            texts = []
            for o in others:
                if o["answer"] not in texts and metrics.chrf(o["answer"], r["answer"]) <= NEAR_DUPLICATE:
                    texts.append(o["answer"])
                if len(texts) == DISTRACTORS:
                    break
            if texts:
                r["score"]["distractors"] = texts


def add_contrast(rows):
    """Give every us-role-tasks row its 'contrast': the statement lists of
    other rows of `rows` (one side) about other codes, the first by sha256
    of the two ids, as add_distractors orders its texts."""
    us_requirements.add_contrast(rows, lambda r, o: (digest("contrast:%s:%s" % (r["id"], o["id"])), o["id"]))


def checked(row):
    """Stop unless the row's own gold answer scores 1.0."""
    scores = registry.score(row, row["messages"][1]["content"])
    values = [scores.get("parsed"), registry.primary(row, scores), registry.strict(row, scores),
              registry.lenient(row, scores)]
    if any(v != 1.0 for v in values):
        raise BuildError("%s %s: the gold answer does not score 1.0 (%s)" % (row["task"], row["id"], scores))
    return row


def in_order(rows):
    place = {task: i for i, task in enumerate(registry.TASKS)}
    return sorted(rows, key=lambda r: (place[r["task"]], r["lang"], r["id"]))


def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def tokens(chars):
    return int(round(chars / registry.CHARS_PER_TOKEN))


def budget(rows):
    """What generating one answer per row costs, in characters and estimated tokens."""
    by_task = defaultdict(lambda: {"rows": 0, "prompt_chars": 0, "answer_chars": 0, "longest_answer_chars": 0})
    for r in rows:
        b = by_task[r["task"]]
        user, answer = r["messages"][0]["content"], r["messages"][1]["content"]
        b["rows"] += 1
        b["prompt_chars"] += len(user)
        b["answer_chars"] += len(answer)
        b["longest_answer_chars"] = max(b["longest_answer_chars"], len(answer))
    tasks = {}
    for task in registry.TASKS:
        if task in by_task:
            b = dict(by_task[task])
            b["prompt_tokens_estimate"] = tokens(b["prompt_chars"])
            b["answer_tokens_estimate"] = tokens(b["answer_chars"])
            b["max_new_tokens"] = registry.MAX_NEW_TOKENS[task]
            tasks[task] = b
    prompt = sum(b["prompt_tokens_estimate"] for b in tasks.values())
    answer = sum(b["answer_tokens_estimate"] for b in tasks.values())
    worst = sum(b["rows"] * b["max_new_tokens"] for b in tasks.values())
    return {
        "how": "tokens are estimated at one per %.1f characters, a low rate, so the counts are high; it is not a "
               "tokeniser. The gold answer stands for the output. max_new_tokens is score.registry.MAX_NEW_TOKENS: "
               "one ceiling per task, the same in dev and test, at least %d and at least twice the longest gold "
               "answer of the task over all its gold eval rows. It is a ceiling, not a target: generation stops "
               "at the end of the turn. Thinking must be off. Greedy decoding of the base model is deterministic: "
               "decode it once; seeds multiply the tuned runs only."
               % (registry.CHARS_PER_TOKEN, registry.MIN_NEW_TOKENS),
        "rows": len(rows),
        "prompt_tokens_estimate": prompt,
        "answer_tokens_estimate": answer,
        "output_tokens_if_every_answer_hits_its_ceiling": worst,
        "minutes_of_decoding_at_output_tokens_per_second": {
            str(rate): {"answers as long as gold": round(answer / float(rate) / 60.0, 1),
                        "every answer at its ceiling": round(worst / float(rate) / 60.0, 1)}
            for rate in (300, 1000, 3000)},
        "tasks": tasks,
    }


def table(rows):
    """task -> split -> lang -> rows."""
    out = {}
    for task in registry.TASKS:
        mine = [r for r in rows if r["task"] == task]
        langs = sorted({r["lang"] for r in mine})
        out[task] = {split: {lang: sum(1 for r in mine if r["split"] == split and r["lang"] == lang)
                             for lang in langs} for split in EVAL_SPLITS}
    return out


def tag_counts(rows):
    """task -> tag -> value -> rows ('group' has too many values to list: its count of values is given)."""
    out = {}
    for task in registry.TASKS:
        counts = defaultdict(Counter)
        for r in rows:
            if r["task"] == task:
                for tag, value in r["score"]["tags"].items():
                    counts[tag][value] += 1
        out[task] = {tag: ({"distinct values": len(c)} if tag == "group" else dict(sorted(c.items())))
                     for tag, c in sorted(counts.items())}
    return out


def keys_of(rows):
    """Every placement key of the rows."""
    out = set()
    for r in rows:
        key, others = S.placement(r)
        out.add(key)
        out.update(others)
    return out


def held_out_units(rows):
    """The held-out concepts the rows are about: the parts of 'unit' that are
    a held-out occupation, a held-out skill or an O*NET-SOC code."""
    occ, sk = occupation_split(), skill_split()
    out = set()
    for r in rows:
        for part in r["score"]["unit"].split("|"):
            if S.is_occupation(part) and occ[part] != TRAIN:
                out.add(part)
            elif S.is_skill(part) and sk[part] != TRAIN:
                out.add(part)
            elif S.is_soc(part):
                out.add(part)
    return out


def list_skills(rows):
    """The held-out skills named inside the requirement lists of the rows."""
    sk = skill_split()
    return {c for r in rows if r["task"] in LIST_TASKS for c in S.skills_of(r) if sk[c] != TRAIN}


def subject_skills(rows):
    """The held-out skills the rows are ABOUT (the skill tasks and the
    skill-relevance pairs): the 'skill:' keys of their placement."""
    return {k[len("skill:"):] for k in keys_of(rows) if k.startswith("skill:")}


def shared_skills(rows):
    """What dev and test share on purpose, counted: a held-out skill may be
    named inside a requirements list of the other side."""
    lists = {side: list_skills(rows[side]) for side in SIDES}
    about = {side: subject_skills(rows[side]) for side in SIDES}
    both_lists = lists["dev"] & lists["test"]
    dev_in_test, test_in_dev = about["dev"] & lists["test"], about["test"] & lists["dev"]
    return {
        "held_out_skills_named_in_requirement_lists_of_both": len(both_lists),
        "held_out_skills_named_in_requirement_lists": {side: len(lists[side]) for side in SIDES},
        "held_out_skills_a_dev_row_is_about_named_in_test_lists": len(dev_in_test),
        "held_out_skills_a_test_row_is_about_named_in_dev_lists": len(test_in_dev),
        "held_out_skills_on_both_sides_in_any_of_these_ways": len(both_lists | dev_in_test | test_in_dev),
        "held_out_skills_a_row_is_about_on_both_sides": len(about["dev"] & about["test"]),
    }


def requirement_codes(rows):
    """(codes the us-requirements rows are about, codes that gave a wrong
    option of a us-task-choice row)."""
    about, offered = set(), set()
    for r in rows:
        if r["task"] in S.REQ_TASKS:
            unit = r["score"]["unit"]
            about.add(unit)
            offered |= set(S.codes_of(r)) - {unit}
    return about, offered


def shared_codes(rows):
    """What dev and test share of the O*NET-SOC codes of the us-requirements
    rows: no code a row is about; a code may be what a row of one side is
    about and have given a wrong option (one statement, without its title)
    to the other; and the seen codes whose crosswalk names an ESCO occupation
    of a family held out on the other side."""
    from gold import us_titles as G
    found = {side: requirement_codes(rows[side]) for side in SIDES}
    mixed = set()
    for side in SIDES:
        for r in rows[side]:
            if S.req_key(r):
                families = filter(None, map(S.family_key, G.split_uris(r["score"]["unit"])))
                if any(side_of_key(k) != side for k in families):
                    mixed.add(r["score"]["unit"])
    return {
        "onet_codes_a_requirements_row_is_about": {side: len(found[side][0]) for side in SIDES},
        "onet_codes_a_requirements_row_is_about_on_both_sides": len(found["dev"][0] & found["test"][0]),
        "onet_codes_a_dev_row_is_about_that_gave_a_test_row_a_wrong_option": len(found["dev"][0] & found["test"][1]),
        "onet_codes_a_test_row_is_about_that_gave_a_dev_row_a_wrong_option": len(found["test"][0] & found["dev"][1]),
        "seen_onet_codes_mapped_in_part_to_an_esco_family_of_the_other_side": len(mixed),
    }


def describe(rows, data, available):
    groups = Counter(registry.GROUP[r["task"]] for r in rows)
    tasks = Counter(r["task"] for r in rows)
    return {
        "rows": len(rows),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "placement_keys": len(keys_of(rows)),
        "units": len({(r["task"], r["score"]["unit"]) for r in rows}),
        "clusters": len({r["score"]["cluster"] for r in rows}),
        "rows_by_headline_group": {g: groups[g] for g in registry.GROUPS},
        "rows_outside_the_headline": {task: tasks[task] for task in registry.OUTSIDE},
        "rows_by_task_split_lang": table(rows),
        "rows_by_family": dict(Counter(registry.FAMILY[r["task"]] for r in rows)),
        "rows_by_kind": dict(sorted(Counter(r["score"]["tags"]["kind"] for r in rows).items())),
        "rows_available_and_taken_by_cell": {
            task: {" ".join(cell): {"available": n, "taken": min(n, cap(task, side))}
                   for cell, n in cells.items()}
            for task, (side, cells) in available.items()},
        "tags": tag_counts(rows),
        "generation_budget": budget(rows),
    }


def build():
    """({side: rows}, {side: bytes}, manifest). Writes nothing."""
    rows = {side: [] for side in SIDES}
    available = {side: {} for side in SIDES}
    left_out = {}
    for task in registry.TASKS:
        taken, cells, dropped = choose(task)
        left_out[task] = dropped
        for side in SIDES:
            rows[side] += taken[side]
            available[side][task] = (side, cells[side])
    for side in SIDES:
        add_distractors(rows[side])
        add_contrast(rows[side])
        rows[side] = in_order([checked(r) for r in rows[side]])
    shared = {r["id"] for r in rows["dev"]} & {r["id"] for r in rows["test"]}
    shared |= keys_of(rows["dev"]) & keys_of(rows["test"])
    shared |= held_out_units(rows["dev"]) & held_out_units(rows["test"])
    if shared:
        raise BuildError("dev and test share %d ids, placement keys or held-out units" % len(shared))
    data = {side: dump(found) for side, found in rows.items()}
    manifest = {
        "salt": SALT,
        "scorer_version": registry.VERSION,
        "dev_percent_of_keys": DEV_PERCENT,
        "caps_per_task_language_kind": {"default": CAPS, "by_task": TASK_CAPS,
                                        "per_field_asked_too": list(CELL_FIELD_TASKS)},
        "rule": [
            "Rows come only from out/gold/<task>/eval_a.jsonl and eval_b.jsonl (never a train file); their "
            "'score' blocks are built from the ESCO and O*NET source files and "
            "out/reports/gold-requirements-scoring.jsonl.",
            "The keys of a row are the held-out family of each held-out occupation it is tied to ('isco3:' + its "
            "ISCO-08 minor group in eval_a, 'root:' + the ESCO subtree's root in eval_b; for a US row, of the "
            "occupations the crosswalk maps its code to) and 'skill:' + the held-out skill it is about. A row of "
            "the six us-requirements tasks has the keys of the O*NET-SOC code it is about (in us-task-choice the "
            "code whose title is asked), and for a code seen in training whose requirements alone are held out "
            "the one key 'onet-req:' + its six-digit SOC code, which is also its cluster. A key is "
            "dev when sha256('%s:side:' + key) %% 100 < %d, else test. A row is on the side of its first key and "
            "is left out when another of its keys is on the other side." % (SALT, DEV_PERCENT),
            "A title-normalise, title-pivot or skill-normalise row whose input is also a label of another "
            "concept (as written or up to punctuation, an article, a plural or a spelling variant) is left out.",
            "Inside a cell (task, language, kind; in us-preparation also the field asked) the rows are ordered by "
            "sha256('%s:rank:' + id) and the first "
            "cap that pass are taken." % SALT,
            "A prose row carries %d reference texts of other rows of its task, language and side, the first by "
            "sha256('%s:distractor:' + its id + ':' + the other id) whose chrF against the row's own reference "
            "is at most %.1f." % (DISTRACTORS, SALT, NEAR_DUPLICATE),
            "A us-role-tasks row carries up to %d statement lists of rows of its side about other O*NET-SOC codes, "
            "the first by sha256('%s:contrast:' + its id + ':' + the other id), without the statements that are "
            "its own or nearly so." % (us_requirements.CONTRAST_LISTS, SALT),
            "Every row taken scores 1.0 on 'parsed' and on its primary, strict and lenient metrics against its "
            "own gold answer.",
        ],
        "dev_and_test": dict({"ids_shared": 0, "placement_keys_shared": 0, "held_out_units_shared": 0},
                             **dict(shared_skills(rows), **shared_codes(rows))),
        "attribution": attribution([r for side in SIDES for r in rows[side]]),
        "rows_left_out": left_out,
        "headline_groups": list(registry.GROUPS),
        "headline_groups_in_three_languages": list(registry.ESCO_GROUPS),
        "headline_group_of_task": dict(registry.GROUP),
        "tasks_outside_the_headline": list(registry.OUTSIDE),
        "primary_metric": dict(registry.PRIMARY),
        "strict_metric": dict(registry.STRICT),
        "lenient_metric": dict(registry.LENIENT),
        "max_new_tokens": dict(registry.MAX_NEW_TOKENS),
        "files": {side + ".jsonl": describe(rows[side], data[side], available[side]) for side in SIDES},
    }
    return rows, data, manifest


def format_table(name, counts):
    lines = ["%s: rows per task, split and language" % name,
             "%-28s %-7s %6s %6s %6s" % ("task", "split", "en", "es", "pt")]
    for task, by_split in counts.items():
        for split, by_lang in by_split.items():
            lines.append("%-28s %-7s %6s %6s %6s" % (
                task, split, by_lang.get("en", "-"), by_lang.get("es", "-"), by_lang.get("pt", "-")))
    return "\n".join(lines)


def manifest_text(manifest):
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def check(data, manifest, folder):
    """The names of the files under `folder` that differ from a fresh build."""
    wanted = {side + ".jsonl": data[side] for side in SIDES}
    wanted["manifest.json"] = manifest_text(manifest).encode("utf-8")
    differing = []
    for name, content in wanted.items():
        path = folder / name
        if not path.exists() or path.read_bytes() != content:
            differing.append(name)
    return differing


def main(argv=None):
    """Build and write out/eval/, or with --check only compare. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="python3 -m evalset.build",
        description="Build the fixed dev and test sets from out/gold and write them under out/eval/.")
    parser.add_argument("--check", action="store_true",
                        help="build and compare with the files on disk; write nothing; exit 1 when they differ")
    parser.add_argument("--quiet", action="store_true", help="do not print the tables")
    args = parser.parse_args(argv)
    try:
        _, data, manifest = build()
    except BuildError as error:
        print("evalset.build: %s" % error, file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print("evalset.build: a source file is missing: %s. The ESCO and O*NET files are read from HALO_DATA_ROOT "
              "(default: the folder above the project) and the gold rows and reports from out/ (HALO_OUT)."
              % (error.filename or error), file=sys.stderr)
        return 2
    folder = OUT / "eval"
    if args.check:
        differing = check(data, manifest, folder)
        for side in SIDES:
            print("%s: sha256 %s" % (side, manifest["files"][side + ".jsonl"]["sha256"]))
        if differing:
            print("evalset.build --check: differs from a fresh build: %s" % ", ".join(differing), file=sys.stderr)
            return 1
        print("evalset.build --check: the files on disk are a fresh build")
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        (folder / (side + ".jsonl")).write_bytes(data[side])
    (folder / "manifest.json").write_text(manifest_text(manifest), encoding="utf-8")
    for side in SIDES:
        info = manifest["files"][side + ".jsonl"]
        if not args.quiet:
            print(format_table(side, info["rows_by_task_split_lang"]))
        b = info["generation_budget"]
        print("%s: %d rows, %d bytes, sha256 %s" % (side, info["rows"], info["bytes"], info["sha256"]))
        print("%s: by kind %s" % (side, info["rows_by_kind"]))
        print("%s: about %d prompt tokens and %d answer tokens (estimate)" % (
            side, b["prompt_tokens_estimate"], b["answer_tokens_estimate"]))
        print()
    print("rows left out: %s" % json.dumps(manifest["rows_left_out"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
