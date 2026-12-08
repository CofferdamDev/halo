"""The capped first training mix, in the format Halo's SFT trainer reads.

    python3 -m mix.build
    python3 -m mix.build --check    build, compare with what is on disk, write nothing
    python3 -m mix.build --name gold-v1-cv --extra path/to/cv-reading.jsonl

Reads out/gold/<task>/train.jsonl (train rows only, never an eval split),
takes the rows the rules and caps of mix/caps.py allow and writes, under
out/mix/<name>/ ('gold-v1' unless --name says otherwise):

  train.jsonl           {"id", "task", "lang", "source", "messages"} per line;
                        messages are the gold row's own (roles "user" and
                        "assistant", string content), for
                        `conversation_field: messages`; "source" names the
                        public source the row is derived from (see NOTICE)
  train.messages.jsonl  {"messages": ...} only, same lines in the same order,
                        in case the trainer refuses fields it does not know
  manifest.json         the caps, the counts, the hashes, the lengths, how the
                        mix must be trained, the selection rules in words,
                        what was checked and the attribution

Three rules leave rows out before any cap is applied:

  * The held-out wording (is_held, caps.HELD_WORDING). Every task has six
    prompt wordings, or six instructions times six formats, and train and
    eval rows are written with the same ones. One of them is never trained
    on, so the eval rows that have it measure a prompt the tuned model has
    not read; wording_status says of any prompt whether it is 'seen' or
    'unseen'. Without this a gain on the eval sets could not be told from
    familiarity with the instructions.
  * Inputs that would teach two answers (set_aside). The gold builders treat
    two titles that differ by a hyphen or a space ('hand carver',
    'handcarver') as two titles. A train row is left out when its input, with
    case, accents, punctuation and spaces ignored (item_key without spaces),
    is the input of an eval row of the same task, or of another train row of
    the task with another answer (then both are left out). Of several rows
    with one answer whose inputs differ by punctuation only a single one is
    kept; two spellings a space apart with one answer both stay. A train row
    that is an eval row as written (same id or same user text) is not left
    out: it means the split is broken, and the build stops.
  * A title that the candidates task gives several occupations (in any
    split) is not also a row of the single-answer task (caps.SHARED_TITLES),
    compared with punctuation and spaces ignored.

How a cap chooses among the rows that are left (choose, select):

  * A cap in all is split evenly over the languages of the task, and a
    language's share evenly over the strata the task has (the four lists of
    role-requirements-bucket, the three classes of skill-relevance). A cell
    with fewer rows than its share gives the rest to the cells that have more
    (even_split).
  * Inside a language the rows are taken round-robin over the concept each
    row is about (an occupation, a skill, an O*NET-SOC code, or the set of
    occupations a shared title names; for us-task-choice the code whose
    title the prompt gives, not the codes of its wrong statements): every
    concept gives one row before any gives a second. The order of the
    concepts in a round is a hash of the round and the concept, so which
    concepts a short cap reaches is not decided by anything in the rows.
  * A concept never gives more rows than caps.PER_CONCEPT allows, even when
    the cap is not reached or is ALL (us-task-choice: 2 rows per code).
  * A concept gives its rows in this order: first those whose input is no
    copy of the answer (band 'plain'), then near copies, then trivial
    variants; inside a band by a hash of the row id. Only the tasks of
    caps.BANDED have bands. So a cap prefers the titles that have to be
    understood over those that only have to be copied, without removing the
    copies: an occupation with few labels still gives them.
  * In the tasks of caps.NOVEL a concept gives first the rows that say
    something the lists of the mix do not already say (novelty): for a
    bucket row the role-requirements row of its occupation, for a
    skill-relevance pair that row and the bucket rows the mix took. In those
    of caps.NOVEL_FIRST every such row of every concept is taken before any
    repeat.
  * With strata, a concept gives its next row to the stratum that is furthest
    from its quota, which fills the strata evenly and exactly.
  * Nothing else looks at the prompt wording, so the wordings that are left
    keep about the shares they have in the rows the cap chose among; the
    build measures the difference and stops when one exceeds
    caps.TEMPLATE_DRIFT_LIMIT.

The file is then put in the order of a hash of the row id, which interleaves
the tasks and the languages.

Checks, every one of which stops the build (check_rows):

  * every row has split 'train', a source and two messages, user then
    assistant;
  * no id twice and no user text twice (compared as written and folded:
    case, accents, spacing and punctuation ignored);
  * no id and no user text (as written or folded) of any row of any
    out/gold/*/eval_a.jsonl or eval_b.jsonl, and no input that is an eval
    row's input of the task with punctuation and spaces ignored;
  * no two rows of a task whose inputs are the same with punctuation and
    spaces ignored and whose answers differ;
  * no held-out concept among row["concepts"] (held_out_reason):
      - ESCO occupations and skills are looked up again in
        lib.split.occupation_split and lib.split.skill_split; a row passes
        only when all of them are train, which is lib.split.item_split's rule.
      - lib.split has no rule for an O*NET-SOC code. A code passes when it is
        no concept of any eval row of the six title tasks of gold.us_titles
        under out/gold, and when the gold builder's own class for it
        (gold.us_titles.code_class, which reads the crosswalk and
        lib.split.occupation_split) is not held out and it is not one of its
        'twin' codes (the US name of a held-out ESCO occupation). The second
        part runs the builder's rule again; it is not an independent rule.
      - The six requirement tasks of gold.us_requirements hold out more: the
        requirements of 127 'seen' codes whose title and description the
        title tasks train on. So a code is checked per family of tasks. In a
        row of a title task a 'seen' code is a train concept like any other.
        In a row of a requirement task a code passes only when it also is no
        concept of any eval row of the six requirement tasks and
        gold.us_requirements.req_class says 'train' (requirement_reason);
        the eval rows of those tasks never count against a title row.
      - Not rechecked: the texts. A label of a held-out concept written in a
        prompt or an answer without the concept being listed in "concepts"
        would pass here; tests/audit_gold.py reads the texts.
  * no row has the held-out wording of its task.

The manifest also says how the mix must be trained (trainer_notes): loss on
the assistant tokens only, batches grouped by length, a maximum length that
covers the longest conversation at caps.LENGTH_BOUND_CHARS_PER_TOKEN, a
budget in tokens. The numbers that show why are worked out from the rows of
the mix at each build. It also gives, for the tasks of PRIORS, how often an
answer has a given form in the mix and in the gold eval rows (priors).

--extra PATH (repeatable) appends every row of another JSONL file in the gold
row format (id, task, lang, split 'train', source, messages; concepts when it
has them) to a mix with another --name, uncapped, under the same checks. The
tasks of such a file may not be gold tasks, whose caps would not apply. The
manifest then says how many tokens the added rows are beside the reserve of
caps.RESERVED, which is a budget in tokens as well as in rows.

Every choice is a hash of stable strings, so two runs write the same bytes;
--check builds again without writing and exits 1 when a file on disk differs.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache
from pathlib import Path

from gold import occupations as occupations_gold
from gold import requirements as requirements_gold
from gold import us_requirements as us_req_gold
from gold import us_titles as us_gold
from lib import esco
from lib.paths import OUT, PROJECT
from lib.split import TRAIN, occupation_split, skill_split

from .caps import (ALL, BANDED, BATCH_SIZES, CAPS, CHARS_PER_TOKEN, CONCEPT, EVIDENCE_IN_PROMPT, HELD_WORDING,
                   LENGTH_BOUND_CHARS_PER_TOKEN, MAX_SEQUENCE_TOKENS, MIX_NAME, NOVEL, NOVEL_FIRST, PER_CONCEPT,
                   RESERVED, SHARED_TITLES, STRATA, TEMPLATE_DRIFT_LIMIT, TEMPLATE_TOKENS, TRAINER_IF_NOT,
                   TRAINER_RULES)

SALT = "halo-mix-v1:"
OCCUPATION = "http://data.europa.eu/esco/occupation/"
SKILL = "http://data.europa.eu/esco/skill/"
SOC = re.compile(r"\d\d-\d{4}\.\d\d")
NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
WORD = re.compile(r"[^\W_]+")

# How close an input is to its target, best to take first.
PLAIN, NEAR, TRIVIAL = "plain", "near copy", "trivial variant"
BANDS = (PLAIN, NEAR, TRIVIAL)
# Whether a row of a caps.NOVEL task says something new, best to take first.
NEW, REPEAT = "new", "repeat"
NOVELTY = (NEW, REPEAT)

# The slots of a prompt that hold the item's own text (the rest state the format).
INPUT_SLOTS = ("title", "phrase", "skill", "input", "description")
# The slot that holds the raw label of a banded task.
LABEL_SLOTS = ("title", "phrase", "input")
TOKEN_LIMITS = (512, 640, 768, 1024, 2048, 4096)
OUT_KEYS = ("id", "task", "lang", "source", "messages")
ROLE, BUCKET = requirements_gold.ROLE, requirements_gold.BUCKET
# The six tasks of gold.us_requirements: their eval rows hold out the requirements of codes
# ('seen') whose titles and descriptions the other US tasks train on.
REQUIREMENT_TASKS = frozenset(us_req_gold.TASKS)
NOTICE = "NOTICE"
FILES = ("train.jsonl", "train.messages.jsonl")
MANIFEST = "manifest.json"

# Why set_aside leaves a row out.
EVAL_INPUT = "input of an eval row, up to punctuation and spaces"
OTHER_ANSWER = "same input as another train row up to punctuation and spaces, another answer"
SAME_ANSWER = "same input and answer as another train row up to punctuation"
SHARED_TITLE = "title the candidates task gives several answers"
ASIDE = (EVAL_INPUT, OTHER_ANSWER, SAME_ANSWER, SHARED_TITLE)

# Punctuation marks that tell two inputs apart ('C#' is not 'C'); '+' and the
# currency signs are symbols, not punctuation, and are kept anyway.
KEPT_SIGNS = "#&%@*"

# One train row as the selection sees it.
#   tier       the index of its band in BANDS (a caps.BANDED task) or of its
#              novelty in NOVELTY (a caps.NOVEL task); 0 for any other task
#   wording    the id of its prompt wording ('3', or '3.5': instruction 3, format 5)
#   contained  whether a target label stands in the input (None: no label target)
#   key        the digest of its input with punctuation ignored (item_key)
#   answer     the digest of its assistant text
#   title      its raw label with punctuation and spaces ignored (tasks of caps.SHARED_TITLES only)
#   fixed      the characters of its user text that are the wording, not the slots
#   tight      the digest of its input with punctuation and spaces ignored (item_key without spaces)
Candidate = namedtuple("Candidate", "id lang concept stratum tier wording contained key answer title fixed tight")
Candidate.__new__.__defaults__ = (None, None, "", 0, None)
# What the eval files hold (eval_index).
#   codes      the O*NET-SOC codes of the eval rows of every task outside REQUIREMENT_TASKS
#   req_codes  the O*NET-SOC codes of the eval rows of the tasks of REQUIREMENT_TASKS
Held = namedtuple("Held", "ids users folded codes rows keys wordings priors req_codes")
Held.__new__.__defaults__ = ({}, frozenset())


class MixError(Exception):
    """A rule of the mix does not hold; the build stops."""


def rank(key):
    """A stable pseudo-random number from a string (no random module)."""
    return int(hashlib.sha256((SALT + key).encode()).hexdigest(), 16)


def digest(text):
    return hashlib.sha1(text.encode()).digest()


# ---------------------------------------------------------------------------
# Reading a prompt back: which wording it uses and what it was filled with.
# ---------------------------------------------------------------------------


def pattern(template):
    """A regular expression that matches the template with its slots filled.

    A slot becomes a named group; a slot written twice must hold the same text
    both times.
    """
    parts, at, seen = [], 0, set()
    for found in PLACEHOLDER.finditer(template):
        name = found.group(1)
        parts.append(re.escape(template[at:found.start()]))
        parts.append("(?P=%s)" % name if name in seen else "(?P<%s>.+?)" % name)
        seen.add(name)
        at = found.end()
    parts.append(re.escape(template[at:]))
    return re.compile("".join(parts), re.DOTALL)


def wording_of(wording_id, template):
    """(wording id, pattern, characters of the template outside its slots)."""
    return wording_id, pattern(template), len(PLACEHOLDER.sub("", template))


@lru_cache(maxsize=None)
def wordings():
    """(task, lang) -> [(wording id, pattern, fixed characters)] for every prompt the gold builders write.

    The occupation and US tasks have one table of wordings ('3'); the
    requirement and skill tasks join an instruction and a format ('3.5').
    The slots of the six US requirement tasks are input, n, options,
    occupation, general, ask, classes, key and value.
    """
    table = defaultdict(list)
    for task, by_lang in occupations_gold.TEMPLATES.items():
        for lang, templates in by_lang.items():
            table[(task, lang)] = [wording_of(str(i), t) for i, t in enumerate(templates)]
    for task, by_lang in requirements_gold.ASKS.items():
        for lang, asks in by_lang.items():
            table[(task, lang)] = [wording_of("%d.%d" % (i, j), ask + "\n\n" + fmt)
                                   for i, ask in enumerate(asks)
                                   for j, fmt in enumerate(requirements_gold.FORMATS[task][lang])]
    for module in (us_gold, us_req_gold):
        for task, templates in module.TEMPLATES.items():
            table[(task, module.LANG)] = [wording_of(str(i), t) for i, t in enumerate(templates)]
    return dict(table)


def match_prompt(task, lang, user):
    """(wording id, {slot: text}, fixed characters) of a user text, or (None, {}, 0).

    The first wording that matches wins; on the gold rows exactly one does.
    """
    for wording, compiled, fixed in wordings().get((task, lang), ()):
        found = compiled.fullmatch(user)
        if found:
            return wording, found.groupdict(), fixed
    return None, {}, 0


def read_prompt(task, lang, user):
    """(wording id, {slot: text}) of a user text, or (None, {}) when no wording of the task matches."""
    return match_prompt(task, lang, user)[:2]


def is_held(wording):
    """True for the wording that is kept out of training (caps.HELD_WORDING).

    The last part of the id decides: '5' is wording 5 of a task with one
    table, '2.5' is format 5 whatever the instruction.
    """
    return wording.split(".")[-1] == str(HELD_WORDING)


def wording_status(task, lang, user):
    """'seen' or 'unseen': whether a prompt's wording is one the mix trains on.

    None when the text matches no wording of the task. This is the function an
    eval set calls to tag its rows, so that a score can be reported apart for
    the prompts the tuned model has never read. It reads the gold builders'
    wording tables only, no file.
    """
    wording = read_prompt(task, lang, user)[0]
    if wording is None:
        return None
    return "unseen" if is_held(wording) else "seen"


# ---------------------------------------------------------------------------
# What a row is about, and how close its input is to its target.
# ---------------------------------------------------------------------------


def fold(text):
    """Casefolded, compatibility forms and accents removed, single spaces."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in decomposed if unicodedata.category(c) != "Mn").split())


class _Unpunctuated(dict):
    """A str.translate table, filled as characters are met: a punctuation mark
    (any Unicode category P, the signs of KEPT_SIGNS excepted) becomes a space."""

    def __missing__(self, code):
        char = chr(code)
        self[code] = " " if unicodedata.category(char).startswith("P") and char not in KEPT_SIGNS else char
        return self[code]


UNPUNCTUATED = _Unpunctuated()


def fold_punctuation(text):
    """fold(), and every punctuation mark read as a space.

    'baby-sitter' and 'Baby Sitter' fold to the same text, as do two
    descriptions that differ by a comma. '#', '&', '%', '@' and '*' stay,
    and so does '+', so that 'C', 'C#' and 'C++' remain three inputs.
    """
    return " ".join(fold(text).translate(UNPUNCTUATED).split())


def squeeze(text):
    """fold_punctuation(), and the spaces removed: 'hand carver', 'hand-carver'
    and 'handcarver' are one text."""
    return fold_punctuation(text).replace(" ", "")


def item_key(task, lang, slots, spaces=True):
    """The digest of what a prompt asks, whatever its wording: the task, the
    language and every slot's text folded with fold_punctuation, or with
    squeeze when `spaces` is False. The two kinds of key never collide."""
    if spaces:
        parts = ["%s=%s" % (name, fold_punctuation(text)) for name, text in sorted(slots.items())]
        return digest("\x1f".join([task, lang] + parts))
    parts = ["%s=%s" % (name, squeeze(text)) for name, text in sorted(slots.items())]
    return digest("\x1f".join(["no spaces", task, lang] + parts))


def spaced_words(text):
    """The folded words of a text between single spaces, with a space at both ends."""
    return " %s " % " ".join(WORD.findall(fold(text)))


def label_forms(label):
    """A label and, when it is a 'masculine/feminine' pair, each of its two forms.

    The pair is the gold builder's (gold.occupations.gender_halves): one slash
    with as many words on each side, so 'actor/actress' gives its sides and
    'Water/Wastewater Engineers' does not.
    """
    return [label] + list(occupations_gold.gender_halves(label))


def label_in(haystack, label):
    """True when the words of the label, or of one form of a gender pair, stand
    together and in order in `haystack` (the output of spaced_words)."""
    return any(len(needle) > 2 and needle in haystack for needle in map(spaced_words, label_forms(label)))


# task -> the label strings of its answer. A task that is absent has no label
# target: its answer is prose, a class or a letter.
TARGET_LABELS = {
    "title-normalise": lambda a: [a["occupation"], a["english"]],
    "title-candidates": lambda a: [x for o in a["occupations"] for x in (o["occupation"], o["english"])],
    "title-pivot": lambda a: list(a.values()),
    "title-from-description": lambda a: [a["occupation"]],
    "occupation-hierarchy": lambda a: [a["broader"]] if a["broader"] else [],
    "role-requirements": lambda a: [x for found in a.values() for x in found],
    "role-requirements-bucket": lambda a: [x for found in a.values() for x in found],
    "skill-normalise": lambda a: [a["skill"], a["english"]],
    "skill-occupations": lambda a: list(a["occupations"]),
    "skill-from-description": lambda a: [a["skill"]],
    "us-title-normalise": lambda a: [a["occupation"]],
    "us-title-candidates": lambda a: [o["occupation"] for o in a["occupations"]],
    "us-title-to-esco": lambda a: [a["occupation"]],
    "us-title-from-description": lambda a: [a["occupation"]],
    "us-esco-crosswalk": lambda a: [o["occupation"] for o in a["esco"]],
    "us-occupation-from-tasks": lambda a: [a["occupation"]],
}


def closeness(lang, text, label):
    """PLAIN, NEAR or TRIVIAL: how close a raw label is to a target label.

    The rules are the gold builder's own (gold.occupations): a trivial variant
    is the target, or one side of its slash form, up to case, accents,
    spacing, hyphens and plural endings; a near copy shares at least
    NEAR_COPY_OVERLAP of the long words of the two.
    """
    g = occupations_gold
    if g.is_trivial_variant(lang, text, label):
        return TRIVIAL
    mine = len(g.distinct_words(text, g.LONG_WORD))
    for form in [label] + g.slash_parts(label):
        shared = g.common_words(lang, text, form, g.LONG_WORD)
        if shared and shared >= g.NEAR_COPY_OVERLAP * (mine + len(g.distinct_words(form, g.LONG_WORD)) - shared):
            return NEAR
    return PLAIN


def band(lang, text, labels):
    """The closest band the input has to any of the target labels."""
    return BANDS[max([BANDS.index(closeness(lang, text, label)) for label in labels] or [0])]


def one(found, what, concepts):
    if len(found) != 1:
        raise MixError("expected one %s among the concepts %s, found %d" % (what, concepts, len(found)))
    return found[0]


def subject(task, lang, concepts, slots):
    """The concept a row is about (caps.CONCEPT), as a string."""
    rule = CONCEPT[task]
    if rule == "only":
        return one(list(concepts), "concept", concepts)
    if rule == "occupation":
        return one([c for c in concepts if c.startswith(OCCUPATION)], "occupation", concepts)
    if rule == "skill":
        return one([c for c in concepts if c.startswith(SKILL)], "skill", concepts)
    if rule == "code":
        return one([c for c in concepts if SOC.fullmatch(c)], "O*NET-SOC code", concepts)
    if rule == "set":
        return "|".join(sorted(concepts))
    if rule == "child":
        parent = esco.occupation_parent()
        return concepts[0] if len(concepts) == 1 else one(
            [c for c in concepts if parent.get(c) in concepts], "narrower occupation", concepts)
    if rule == "titled":
        named = occupations_gold.owners(lang).get(slots.get("title", "").casefold(), ())
        return one([c for c in concepts if c in named], "occupation named by the title", concepts)
    if rule == "asked":
        named = slots.get("input", "")
        return one([c for c in concepts if us_gold.onet().get(c, ("",))[0] == named],
                   "O*NET-SOC code titled by the prompt", concepts)
    raise MixError("unknown concept rule %r for %s" % (rule, task))


def stratum(task, answer):
    """The stratum of a row (caps.STRATA), '' for a task without strata."""
    kind = STRATA.get(task)
    if kind == "bucket":
        return one(list(answer), "list", list(answer))
    if kind == "field":
        return one(list(answer), "field", list(answer))
    if kind == "relation":
        return answer["relation"]
    return ""


def novelty(task, answer, slots, shown):
    """NEW or REPEAT for a row of a caps.NOVEL task.

    `shown` is what the mix already holds for the row's occupation and
    language, or None when it holds nothing:
      list  the answer of its role-requirements row. REPEAT when the row's one
            list is that answer's list of the same key; NEW when there is no
            such row or the lists differ.
      pair  the four lists, by key, of its role-requirements row and of its
            role-requirements-bucket rows together (stated_lists). An
            'unrelated' pair is NEW (no list says what an occupation does not
            need); an 'essential' or 'optional' pair is REPEAT when its
            skill, as written in the prompt, stands in the two essential
            (optional) lists.
    """
    if shown is None:
        return NEW
    rule = NOVEL[task]
    if rule == "list":
        key = one(list(answer), "list", list(answer))
        return REPEAT if shown.get(key) == answer[key] else NEW
    if rule == "pair":
        relation = answer["relation"]
        stated = shown.get(relation + "_skills", []) + shown.get(relation + "_knowledge", [])
        return REPEAT if slots.get("skill") in stated else NEW
    raise MixError("unknown novelty rule %r for %s" % (rule, task))


def describe(row, shown=None):
    """A gold train row as the selection sees it.

    `shown` maps (language, occupation) to what the mix already holds for it,
    in the form the task's rule of caps.NOVEL reads (novelty); only the tasks
    of caps.NOVEL read it, and without it all their rows are new.
    """
    task, lang, user = row["task"], row["lang"], row["messages"][0]["content"]
    wording, slots, fixed = match_prompt(task, lang, user)
    if wording is None:
        raise MixError("%s %s: the prompt matches no wording of its task" % (task, row["id"]))
    labels = TARGET_LABELS[task](row["answer"]) if task in TARGET_LABELS else None
    contained = None
    if labels is not None:
        haystack = spaced_words("\n".join(slots[s] for s in INPUT_SLOTS if s in slots))
        contained = any(label_in(haystack, label) for label in labels)
    concept = subject(task, lang, row["concepts"], slots)
    tier, title = 0, ""
    if task in BANDED or task in SHARED_TITLES or task in SHARED_TITLES.values():
        raw = one([slots[s] for s in LABEL_SLOTS if s in slots], "label slot", sorted(slots))
        if task in BANDED:
            tier = BANDS.index(band(lang, raw, labels))
        if task in SHARED_TITLES or task in SHARED_TITLES.values():
            title = squeeze(raw)
    if task in NOVEL:
        tier = NOVELTY.index(novelty(task, row["answer"], slots, (shown or {}).get((lang, concept))))
    return Candidate(row["id"], lang, concept, stratum(task, row["answer"]), tier, wording, contained,
                     item_key(task, lang, slots), digest(row["messages"][1]["content"]), title, fixed,
                     item_key(task, lang, slots, spaces=False))


def stated_lists(listed, lang, occupation, answer):
    """Add the lists of a role-requirements or bucket answer the mix took to
    `listed`: {(language, occupation): {key of a list: its items, each once}}."""
    mine = listed.setdefault((lang, occupation), {})
    for key, items in answer.items():
        have = mine.setdefault(key, [])
        have.extend(item for item in items if item not in have)


# ---------------------------------------------------------------------------
# The rows left out before any cap.
# ---------------------------------------------------------------------------


def set_aside(candidates, eval_keys=frozenset(), shared=None):
    """{row id: reason} for the rows of one task that no cap may take.

    `eval_keys` are the item keys of the eval rows of the task, with and
    without spaces (eval_index); `shared` maps a language to the titles of the
    candidates task, folded with squeeze (None for a task that is not in
    caps.SHARED_TITLES). Each row has one reason, the first of:

      EVAL_INPUT    its input is an eval row's input up to punctuation and
                    spaces: the eval row asks about a held-out concept, so
                    the train row would teach another answer to the same
                    question;
      SHARED_TITLE  its title, up to punctuation and spaces, has several
                    occupations in the candidates task;
      OTHER_ANSWER  another train row of the task has the same input up to
                    punctuation and spaces and another answer: all of them
                    go, since nothing in the input says which answer is meant
                    ('hand carver' is a stone engraver and 'handcarver' a
                    woodcarver);
      SAME_ANSWER   another train row has the same input up to punctuation
                    and the same answer: one of them stays, the first by a
                    hash of the id among those that do not have the held-out
                    wording. Two spellings a space apart with one answer
                    ('shoe maker', 'shoemaker') both stay: they are two ways
                    of writing the title, and a CV has either.

    The rows compared are all the train rows of the task, with or without the
    held-out wording: a title is ambiguous whichever wording asks about it.
    A candidate without a key (made-up rows in tests) is compared with
    nothing; one without a key that ignores spaces is compared by the other.
    """
    aside, groups, tight = {}, defaultdict(list), defaultdict(list)
    for c in candidates:
        if c.key is None:
            continue
        if c.key in eval_keys or c.tight in eval_keys:
            aside[c.id] = EVAL_INPUT
        elif shared and c.title in shared.get(c.lang, ()):
            aside[c.id] = SHARED_TITLE
        groups[c.key].append(c)
        tight[c.key if c.tight is None else c.tight].append(c)
    for found in tight.values():
        if len({c.answer for c in found}) > 1:
            for c in found:
                aside.setdefault(c.id, OTHER_ANSWER)
    for found in groups.values():
        if len(found) < 2:
            continue
        free = [c for c in found if c.id not in aside and not is_held(c.wording)]
        keep = min(free, key=lambda c: (rank("keep|" + c.id), c.id)).id if free else None
        for c in free:
            if c.id != keep:
                aside[c.id] = SAME_ANSWER
    return aside


def eligible(candidates, aside):
    """The candidates a cap may choose among: not set aside and not of the held-out wording."""
    return [c for c in candidates if c.id not in aside and not is_held(c.wording)]


# ---------------------------------------------------------------------------
# The selection.
# ---------------------------------------------------------------------------


def even_split(total, available):
    """{key: quota}: `total` spread evenly over the keys, none above what it has.

    A key that cannot fill its share leaves the rest to the others. When the
    rows left are fewer than the keys still open, they go one each to the
    first keys in sorted order. The quotas sum to min(total, sum(available)).
    """
    quota = {key: 0 for key in available}
    left = min(total, sum(available.values()))
    while left > 0:
        open_keys = sorted(key for key in available if quota[key] < available[key])
        share = left // len(open_keys)
        if not share:
            for key in open_keys[:left]:
                quota[key] += 1
            break
        for key in open_keys:
            give = min(share, available[key] - quota[key])
            quota[key] += give
            left -= give
    return quota


def quotas(cap, counts):
    """{lang: {stratum: rows to take}} for one task; `counts` has the same shape.

    cap is ALL (everything), a dict of per-language caps (a language of the
    task that the dict does not name is an error) or a number in all.
    """
    totals = {lang: sum(by.values()) for lang, by in counts.items()}
    if cap is ALL:
        return {lang: dict(by) for lang, by in counts.items()}
    if isinstance(cap, dict):
        missing = sorted(set(counts) - set(cap))
        if missing:
            raise MixError("the cap names no number for %s" % ", ".join(missing))
        per_lang = {lang: min(cap[lang], totals[lang]) for lang in counts}
    else:
        per_lang = even_split(cap, totals)
    return {lang: even_split(per_lang[lang], counts[lang]) for lang in counts}


def select(candidates, quota, salt, ceiling=None):
    """The candidates of one language that fill `quota` ({stratum: n}), in the order taken.

    Round-robin over the concepts: in each round every concept that still has
    a row in a stratum with room gives one, to the stratum with most room
    left (ties by hash). A concept's rows of one stratum go out lowest tier
    first, then by a hash of the row id. The concepts of a round are in the
    order of a hash of the round and the concept. So no concept gives a
    second row before every concept that could give a first one has, and the
    quotas are met exactly when the rows exist. With a `ceiling` no concept
    gives more rows than that, so a quota may then stay short.
    """
    queues = defaultdict(lambda: defaultdict(list))
    for c in candidates:
        queues[c.concept][c.stratum].append(c)
    for by_stratum in queues.values():
        for queue in by_stratum.values():  # best row last, to pop it
            queue.sort(key=lambda c: (c.tier, rank("%s|row|%s" % (salt, c.id)), c.id), reverse=True)
    left = {s: n for s, n in quota.items() if n > 0}
    taken, turn = [], 0
    while left and (ceiling is None or turn < ceiling):
        ready = [concept for concept, by_stratum in queues.items() if any(by_stratum.get(s) for s in left)]
        if not ready:
            break
        ready.sort(key=lambda concept: (rank("%s|round %d|%s" % (salt, turn, concept)), concept))
        for concept in ready:
            open_strata = [s for s in left if queues[concept].get(s)]
            if not open_strata:
                continue
            best = max(open_strata, key=lambda s: (left[s], rank("%s|stratum|%s|%s" % (salt, concept, s)), s))
            taken.append(queues[concept][best].pop())
            left[best] -= 1
            if not left[best]:
                del left[best]
                if not left:
                    break
        turn += 1
    return taken


def choose(task, cap, candidates):
    """The ids of the candidates of one task that its cap takes.

    `candidates` are the rows a cap may choose among (eligible). In a task of
    caps.NOVEL_FIRST the new rows fill the quotas first and the repeats what
    is left of them; the two parts are separate round-robins.
    """
    ceiling = PER_CONCEPT.get(task)
    if cap is ALL and ceiling is None:
        return {c.id for c in candidates}
    by_lang = defaultdict(list)
    for c in candidates:
        by_lang[c.lang].append(c)
    counts = {lang: dict(Counter(c.stratum for c in found)) for lang, found in by_lang.items()}
    quota = quotas(cap, counts)
    chosen = set()
    for lang in sorted(by_lang):
        salt, left = "%s|%s" % (task, lang), dict(quota[lang])
        parts = [by_lang[lang]]
        if task in NOVEL_FIRST:
            parts = [[c for c in by_lang[lang] if c.tier == 0], [c for c in by_lang[lang] if c.tier != 0]]
        for part in parts:
            for c in select(part, left, salt, ceiling):
                chosen.add(c.id)
                left[c.stratum] -= 1
    return chosen


# ---------------------------------------------------------------------------
# Measures of what a cap took.
# ---------------------------------------------------------------------------


def share(part, whole):
    return round(part / whole, 4) if whole else 0.0


def wording_drift(available, taken):
    """The largest difference, in share of rows, between the wordings of the
    taken rows and of the rows they were chosen among; each part of a wording
    id ('3.5': instruction 3, format 5) is compared on its own."""
    def shares(found):
        counts = Counter((i, part) for c in found for i, part in enumerate(c.wording.split(".")))
        return {key: n / len(found) for key, n in counts.items()}
    if not taken:
        return 0.0
    mine, all_ = shares(taken), shares(available)
    return round(max(abs(mine.get(key, 0.0) - all_[key]) for key in all_), 4)


def measure(task, candidates, aside, chosen):
    """Per language: what the rules and the cap did to one task, as the manifest reports it.

    `candidates` are all the train rows of the task, `aside` the output of
    set_aside and `chosen` the ids the cap took. 'available' counts every
    train row; 'eligible' those left after the rows set aside and the rows of
    the held-out wording; the shares, bands, novelty and strata compare the
    eligible rows with the taken ones. A row that is set aside and has the
    held-out wording as well is counted under 'set_aside' only, and
    'set_aside_with_held_wording' says how many those are.
    """
    out = {}
    for lang in sorted({c.lang for c in candidates}):
        have = [c for c in candidates if c.lang == lang]
        open_ = eligible(have, aside)
        took = [c for c in open_ if c.id in chosen]
        per_concept = Counter(c.concept for c in took)
        entry = {
            "available": len(have),
            "set_aside": dict(sorted(Counter(aside[c.id] for c in have if c.id in aside).items())),
            "set_aside_with_held_wording": sum(1 for c in have if c.id in aside and is_held(c.wording)),
            "held_wording": sum(1 for c in have if c.id not in aside and is_held(c.wording)),
            "eligible": len(open_),
            "taken": len(took),
            "concepts_available": len({c.concept for c in have}),
            "concepts_eligible": len({c.concept for c in open_}),
            "concepts_covered": len(per_concept),
            "most_rows_of_one_concept": max(per_concept.values(), default=0),
            "target_in_input": None if have[0].contained is None else {
                "eligible": share(sum(c.contained for c in open_), len(open_)),
                "taken": share(sum(c.contained for c in took), len(took)),
            },
            "wording_drift": wording_drift(open_, took),
        }
        for names, kind, applies in ((BANDS, "bands", task in BANDED), (NOVELTY, "novelty", task in NOVEL)):
            if applies:
                entry[kind] = {
                    "eligible": {name: sum(c.tier == i for c in open_) for i, name in enumerate(names)},
                    "taken": {name: sum(c.tier == i for c in took) for i, name in enumerate(names)},
                }
        if task in STRATA:
            entry["strata"] = {
                "eligible": dict(sorted(Counter(c.stratum for c in open_).items())),
                "taken": dict(sorted(Counter(c.stratum for c in took).items())),
            }
            if task in NOVEL:  # new-first is a rule inside a stratum: a stratum's quota bounds its new rows
                entry["novelty_by_stratum"] = {
                    name: {"eligible": {kind: sum(c.tier == i and c.stratum == name for c in open_)
                                        for i, kind in enumerate(NOVELTY)},
                           "taken": {kind: sum(c.tier == i and c.stratum == name for c in took)
                                     for i, kind in enumerate(NOVELTY)}}
                    for name in sorted({c.stratum for c in open_})}
        out[lang] = entry
    return out


def percentile(ordered, part):
    """Nearest rank: the smallest value with at least `part` of the values at or below it."""
    return ordered[max(0, math.ceil(part * len(ordered)) - 1)]


def spread(values):
    ordered = sorted(values)
    return {"p50": percentile(ordered, 0.5), "p90": percentile(ordered, 0.9),
            "p99": percentile(ordered, 0.99), "max": ordered[-1], "sum": sum(ordered)}


def tokens(characters, rate=CHARS_PER_TOKEN):
    """The estimate of tokens of one conversation of that many characters, at
    `rate` characters per token (caps.CHARS_PER_TOKEN unless given)."""
    return math.ceil(characters / rate) + TEMPLATE_TOKENS


def lengths(rows):
    """Character lengths (code points) of the user text, the assistant text and
    both together, the estimate of tokens per conversation, and the estimate
    of the tokens of each role in all (without the chat template's allowance)."""
    user = [len(r["messages"][0]["content"]) for r in rows]
    assistant = [len(r["messages"][1]["content"]) for r in rows]
    both = [u + a for u, a in zip(user, assistant)]
    estimate = [tokens(n) for n in both]
    out = {"characters": {"user": spread(user), "assistant": spread(assistant), "conversation": spread(both)},
           "tokens_estimate": spread(estimate)}
    out["tokens_estimate"]["conversations_over"] = {str(n): sum(t > n for t in estimate) for n in TOKEN_LIMITS}
    by_role = {"user": math.ceil(sum(user) / CHARS_PER_TOKEN), "assistant": math.ceil(sum(assistant) / CHARS_PER_TOKEN)}
    by_role["assistant_share"] = share(by_role["assistant"], by_role["user"] + by_role["assistant"])
    out["tokens_estimate_by_role"] = by_role
    return out


def padded(estimates, size):
    """The tokens of an epoch when every batch of `size` conversations, taken
    in the order given, is padded to its longest one."""
    return sum(max(estimates[i:i + size]) * len(estimates[i:i + size]) for i in range(0, len(estimates), size))


def needed_length(bounds):
    """The least maximum sequence length to ask of the trainer: caps.MAX_SEQUENCE_TOKENS,
    or the next multiple of 128 at or above the longest conversation when that is more.

    `bounds` are the conversations' tokens at caps.LENGTH_BOUND_CHARS_PER_TOKEN,
    not the estimates the sums use: a length that only just covers an estimate
    cuts the answers of the rows the estimate is low for.
    """
    return max(MAX_SEQUENCE_TOKENS, 128 * math.ceil(max(bounds) / 128))


def trainer_notes(rows, fixed):
    """How the mix must be trained, with the numbers of this mix that say why.

    `rows` are in file order; `fixed` maps the id of a gold row to the
    characters of its user text that are the wording of its task. The
    estimates are those of tokens(); 'outside_the_slots' counts gold rows only,
    since the wording of an --extra row is not known here.
    """
    characters = [len(r["messages"][0]["content"]) + len(r["messages"][1]["content"]) for r in rows]
    estimates = [tokens(n) for n in characters]
    bounds = [tokens(n, LENGTH_BOUND_CHARS_PER_TOKEN) for n in characters]
    least = needed_length(bounds)
    gold = [r for r in rows if r["id"] in fixed]
    user = sum(len(r["messages"][0]["content"]) for r in gold)
    outside = sum(fixed[r["id"]] for r in gold)
    by_role = lengths(rows)["tokens_estimate_by_role"]
    return {
        "conversation_field": "messages",
        "file": "train.jsonl",
        "file_if_unknown_fields_are_refused": "train.messages.jsonl",
        "loss": "assistant tokens only",
        "batching": "grouped or bucketed by length",
        "max_sequence_tokens_at_least": least,
        "budget_unit": "tokens",
        "rules": list(TRAINER_RULES),
        "if_the_trainer_cannot_mask_the_prompt": TRAINER_IF_NOT,
        "why": {
            "assistant_share_of_content_tokens": by_role["assistant_share"],
            "user_characters_of_gold_rows": {"all": user, "outside_the_slots": outside,
                                             "share_outside_the_slots": share(outside, user)},
            "epoch_tokens": {
                "real": sum(estimates),
                "padded_in_file_order": {str(n): padded(estimates, n) for n in BATCH_SIZES},
                "padded_grouped_by_length": {str(n): padded(sorted(estimates), n) for n in BATCH_SIZES},
            },
            "conversations_over": {str(n): sum(t > n for t in estimates) for n in TOKEN_LIMITS},
            "length_bound": {
                "characters_per_token": LENGTH_BOUND_CHARS_PER_TOKEN,
                "longest_conversation": {"characters": max(characters), "tokens_estimate": max(estimates),
                                         "tokens_at_the_bound": max(bounds)},
                "conversations_over_at_the_bound": {str(n): sum(t > n for t in bounds) for n in TOKEN_LIMITS
                                                    if n <= least},
                "note": "The maximum length covers every conversation at the bound's rate, not only at the "
                        "estimate's: the estimate is rough for one row, and a length with a few per cent of margin "
                        "on it cuts the end of the longest JSON answers when the model's tokenizer gives more "
                        "tokens. With batches grouped by length the longer maximum costs nothing. It is still a "
                        "bound from characters: once the tokenizer has counted, the trainer must report that no "
                        "conversation was truncated.",
            },
        },
    }


NATURE_NOTE = (
    "Most of what the loss rewards in this mix is recall of ESCO and O*NET content from the name of a concept seen "
    "in training, and part of every JSON answer costs nothing to predict (keys and brackets, ISCO-08 group titles "
    "that follow from the code, a label repeated from the prompt). A high score on train concepts is therefore no "
    "sign of understanding: the held-out eval rows are the only evidence of generalisation, and the reserved CV and "
    "vacancy rows are what would add reading. No cap changes this; it is what the gold tasks are. If tokens have "
    "to be saved, the task with the fewest distinct answers per row ('distinct_answers' under 'tasks') loses rows "
    "most cheaply."
)


def nature(rows, gold_tasks):
    """What kind of answer the rows ask for: worked out from the prompt, or recalled."""
    def part(found):
        return {"rows": len(found), "share_of_rows": share(len(found), len(rows)),
                "share_of_assistant_characters": share(sum(len(r["messages"][1]["content"]) for r in found), total)}
    total = sum(len(r["messages"][1]["content"]) for r in rows)
    out = {
        "answer_worked_out_from_the_prompt": dict(
            part([r for r in rows if r["task"] in EVIDENCE_IN_PROMPT]), tasks=list(EVIDENCE_IN_PROMPT)),
        "answer_recalled_from_the_name_of_a_train_concept": part(
            [r for r in rows if r["task"] in gold_tasks and r["task"] not in EVIDENCE_IN_PROMPT]),
        "note": NATURE_NOTE,
    }
    added = [r for r in rows if r["task"] not in gold_tasks]
    if added:
        out["added_with_extra"] = part(added)
    return out


# task -> ((what an answer may be, test of a gold answer), ...): the forms of
# answer whose frequency the manifest gives for the mix beside the gold eval
# rows (priors). They are the forms a model can learn as a habit without
# knowing the concept: 'no broader occupation', a list that stops before the
# most it may hold, one item, a class.
PRIORS = {
    "occupation-hierarchy": (
        ("'broader' is null", lambda a: a["broader"] is None),),
    ROLE: (
        ("essential_skills holds %d items, the most it may" % requirements_gold.SKILL_CAP,
         lambda a: len(a["essential_skills"]) >= requirements_gold.SKILL_CAP),
        ("optional_skills holds %d items, the most it may" % requirements_gold.SKILL_CAP,
         lambda a: len(a["optional_skills"]) >= requirements_gold.SKILL_CAP)),
    BUCKET: (
        ("the list has one item", lambda a: [len(found) for found in a.values()] == [1]),),
    requirements_gold.RELEVANCE: tuple(
        ("'relation' is %s" % name, lambda a, name=name: a["relation"] == name)
        for name in ("essential", "optional", "unrelated")),
    requirements_gold.NORMALISE: (
        ("'reuse' is occupation-specific", lambda a: a["reuse"] == "occupation-specific"),),
    requirements_gold.OCCUPATIONS: (
        ("two occupations", lambda a: len(a["occupations"]) == 2),),
    "us-esco-crosswalk": (
        ("one ESCO occupation", lambda a: len(a["esco"]) == 1),),
}

PRIORS_NOTE = (
    "How often an answer has a form a model can learn as a habit, in the mix and in every gold eval row (eval_a and "
    "eval_b under out/gold; the eval sets are a sample of those). The differences follow from the split and from "
    "the removal of held-out skills from train lists, not from a cap, and no cap corrects them: a tuned model that "
    "has learnt the mix's share of 'broader': null, or to stop a list before the most it may hold, loses on the "
    "eval rows for that reason alone. Read the metrics that show it (broader_named for occupation-hierarchy, "
    "recall_asked for role-requirements) before reading a lower score as lost knowledge. The first digit of ISCO-08 "
    "and the SOC major group differ far more, because the held-out families are few; they are not listed."
)


def prior_counts(task, answers):
    """{'rows': n, form: rows whose answer has it} over the gold answers of one task of PRIORS."""
    counts = Counter()
    for answer in answers:
        counts["rows"] += 1
        counts.update(name for name, test in PRIORS[task] if test(answer))
    return {name: counts[name] for name in ["rows"] + [name for name, _ in PRIORS[task]]}


def priors(mine, theirs):
    """The manifest's block of answer priors: per task and form, the share of
    the rows of the mix and of the gold eval rows, and the difference in
    share points. `mine` and `theirs` map a task to its prior_counts."""
    out = {}
    for task in PRIORS:
        if task not in mine:
            continue
        mix_rows, eval_rows = mine[task]["rows"], theirs.get(task, {}).get("rows", 0)
        forms = {}
        for name, _ in PRIORS[task]:
            a, b = share(mine[task][name], mix_rows), share(theirs.get(task, {}).get(name, 0), eval_rows)
            forms[name] = {"mix": a, "gold_eval_rows": b, "difference": round(a - b, 4)}
        out[task] = {"rows": {"mix": mix_rows, "gold_eval_rows": eval_rows}, "share_of_rows": forms}
    return {"note": PRIORS_NOTE, "tasks": out}


# ---------------------------------------------------------------------------
# The checks.
# ---------------------------------------------------------------------------


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def eval_index(gold):
    """What the held-out files hold, over every eval_a and eval_b row under `gold`:

    ids, user texts (as written, and folded with fold_punctuation, as
    digests), O*NET-SOC codes, the item keys per task (item_key with and
    without spaces, in one set; a row whose prompt matches no wording of its
    task has none), per task how many rows have a wording the mix trains on
    ('seen') and the held-out one ('unseen'), and the prior_counts of the
    tasks of PRIORS.

    The codes are kept in two sets, because the two families of US tasks hold
    out different things: `codes` are those of the eval rows of every task
    outside REQUIREMENT_TASKS, which no train row of any task may name;
    `req_codes` are those of the eval rows of the six requirement tasks,
    which no train row of those six may name. A requirement eval row on a
    'seen' code (a code the title tasks train on) therefore stops no title
    row, and a requirement train row on it stops the build.
    """
    ids, users, folded, codes, req_codes, rows = set(), set(), set(), set(), set(), 0
    keys, seen, answers = defaultdict(set), defaultdict(Counter), defaultdict(list)
    for path in sorted(Path(gold).glob("*/eval_[ab].jsonl")):
        for row in read_jsonl(path):
            user = row["messages"][0]["content"]
            ids.add(row["id"])
            users.add(digest(user))
            folded.add(digest(fold_punctuation(user)))
            (req_codes if row["task"] in REQUIREMENT_TASKS else codes).update(
                c for c in row["concepts"] if SOC.fullmatch(c))
            wording, slots = read_prompt(row["task"], row["lang"], user)
            if wording is not None:
                keys[row["task"]].add(item_key(row["task"], row["lang"], slots))
                keys[row["task"]].add(item_key(row["task"], row["lang"], slots, spaces=False))
                seen[row["task"]]["unseen" if is_held(wording) else "seen"] += 1
            if row["task"] in PRIORS:
                answers[row["task"]].append(row["answer"])
            rows += 1
    return Held(ids, users, folded, codes, rows, dict(keys),
                {task: {"seen": found["seen"], "unseen": found["unseen"]} for task, found in sorted(seen.items())},
                {task: prior_counts(task, found) for task, found in sorted(answers.items())},
                frozenset(req_codes))


def held_out_reason(concept, held_codes=frozenset()):
    """Why a concept is not a train concept, or None when it is (see the module text)."""
    if concept.startswith(OCCUPATION):
        split = occupation_split().get(concept)
        return None if split == TRAIN else "%s ESCO occupation" % (split or "unknown")
    if concept.startswith(SKILL):
        split = skill_split().get(concept)
        return None if split == "train" else "%s ESCO skill" % ("held-out" if split else "unknown")
    if SOC.fullmatch(concept):
        if concept in held_codes:
            return "O*NET-SOC code of an eval row"
        if concept not in us_gold.onet():
            return "unknown O*NET-SOC code"
        if us_gold.code_class(concept) in us_gold.HELD_OUT:
            return "O*NET-SOC code the gold rule holds out"
        if concept in us_gold.twin_codes():
            return "O*NET-SOC code that names a held-out ESCO occupation"
        return None
    return "concept of a kind the split cannot be recomputed for"


def requirement_reason(concept, held_codes=frozenset()):
    """Why an O*NET-SOC code may not stand in a train row of a task of REQUIREMENT_TASKS, or None.

    Asked on top of held_out_reason, for the rows of those six tasks only
    (task_reason). `held_codes` are the codes of their eval rows
    (eval_index: req_codes). The class is gold.us_requirements.req_class,
    the builder's rule run again: 'seen' is a code whose title and
    description the title tasks train on and whose requirements are held
    out, so it is refused here and nowhere else. A concept that is no
    O*NET-SOC code has no reason of this kind.
    """
    if not SOC.fullmatch(concept):
        return None
    if concept in held_codes:
        return "O*NET-SOC code of an eval row of the requirement tasks"
    if concept not in us_gold.onet():
        return "unknown O*NET-SOC code"
    found = us_req_gold.req_class(concept)
    return None if found == TRAIN else "O*NET-SOC code whose requirements are held out (%s)" % found


def task_reason(held):
    """The check_rows argument of the same name for an eval_index: (task, concept) -> a reason or None."""
    def reason(task, concept):
        return requirement_reason(concept, held.req_codes) if task in REQUIREMENT_TASKS else None
    return reason


def shape_problem(row):
    """What is wrong with the form of a row, or None."""
    if any(not isinstance(row.get(key), str) or not row[key] for key in ("id", "task", "lang")):
        return "id, task or lang missing"
    if not isinstance(row.get("source"), str) or not row["source"]:
        return "no source"
    if row.get("split") != TRAIN:
        return "split is not train"
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        return "not two messages"
    for message, role in zip(messages, ("user", "assistant")):
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != role:
            return "messages are not user then assistant"
        if not isinstance(message["content"], str) or not message["content"].strip():
            return "empty or non-text message"
    if not isinstance(row.get("concepts", []), list):
        return "concepts is not a list"
    return None


def check_rows(rows, held, reason, task_reason=None):
    """Raise MixError unless every rule of the module text holds for `rows`.

    `held` is an eval_index; `reason(concept)` says why a concept is held out
    in every task, or None; `task_reason(task, concept)`, when given, says why
    a concept that is a train concept elsewhere may not stand in a row of
    that task (the 'seen' codes of the requirement tasks), or None. Returns
    the counts of what was checked, for the manifest.
    """
    problems = defaultdict(list)
    ids, users, folded, cache, in_task = set(), set(), set(), {}, {}
    concepts_checked, answers = Counter(), defaultdict(dict)
    for row in rows:
        name = "%s %s" % (row.get("task"), row.get("id"))
        wrong = shape_problem(row)
        if wrong:
            problems[wrong].append(name)
            continue
        user = row["messages"][0]["content"]
        as_written, as_folded = digest(user), digest(fold_punctuation(user))
        for found, seen, what in ((row["id"], ids, "id twice"), (as_written, users, "user text twice"),
                                  (as_folded, folded, "user text twice after folding")):
            if found in seen:
                problems[what].append(name)
            seen.add(found)
        if row["id"] in held.ids:
            problems["id of an eval row"].append(name)
        if as_written in held.users:
            problems["user text of an eval row"].append(name)
        elif as_folded in held.folded:
            problems["user text of an eval row after folding"].append(name)
        wording, slots = read_prompt(row["task"], row["lang"], user)
        if wording is not None:  # a prompt of a gold task: its input can be read
            if is_held(wording):
                problems["held-out wording"].append(name)
            tight = item_key(row["task"], row["lang"], slots, spaces=False)
            if tight in held.keys.get(row["task"], ()):
                problems["input of an eval row up to punctuation and spaces"].append(name)
            answers[(row["task"], tight)].setdefault(digest(row["messages"][1]["content"]), name)
        for concept in row.get("concepts", ()):
            if concept not in cache:
                cache[concept] = reason(concept)
            if cache[concept]:
                problems["held-out concept (%s)" % cache[concept]].append(name)
            elif task_reason is not None:
                if (row["task"], concept) not in in_task:
                    in_task[(row["task"], concept)] = task_reason(row["task"], concept)
                if in_task[(row["task"], concept)]:
                    problems["held-out concept (%s)" % in_task[(row["task"], concept)]].append(name)
            kind = "esco_occupations" if concept.startswith(OCCUPATION) else \
                "esco_skills" if concept.startswith(SKILL) else "onet_codes" if SOC.fullmatch(concept) else "other"
            concepts_checked[kind] += 1
    for found in answers.values():
        if len(found) > 1:
            problems["two answers to one input up to punctuation and spaces"] += sorted(found.values())
    if problems:
        raise MixError("; ".join("%s: %d row(s), first %s" % (what, len(found), found[:3])
                                 for what, found in sorted(problems.items())))
    distinct = Counter("esco_occupations" if c.startswith(OCCUPATION) else "esco_skills" if c.startswith(SKILL)
                       else "onet_codes" for c in cache)
    return {"rows": len(ids), "eval_rows_compared": held.rows,
            "concept_mentions": dict(sorted(concepts_checked.items())),
            "distinct_concepts": dict(sorted(distinct.items())),
            "onet_codes_checked_as_requirement_concepts": len(
                {concept for task, concept in in_task if task in REQUIREMENT_TASKS and SOC.fullmatch(concept)}),
            "rows_without_concepts": sum(1 for row in rows if not row.get("concepts"))}


# ---------------------------------------------------------------------------
# Building and writing.
# ---------------------------------------------------------------------------

SELECTION_RULES = [
    "Only out/gold/<task>/train.jsonl is read; an eval split is opened only to check that nothing of it is in the "
    "mix and to leave out the train rows that ask an eval row's question.",
    "One prompt wording of every task is never trained on (see 'held_wording'): its rows are left out whatever the "
    "cap, and a task with one row per concept loses that concept's row in that language.",
    "A train row is set aside when its input, with case, accents, punctuation and spaces ignored ('hand carver', "
    "'hand-carver', 'handcarver'), is the input of an eval row of the task, or of another train row of the task "
    "with another answer (all go). Of several rows with one answer whose inputs differ by punctuation only a single "
    "one stays; two spellings a space apart with one answer both stay. A title that the candidates task gives "
    "several occupations, compared the same way, is no row of the single-answer task. 'set_aside' counts them per "
    "task and language.",
    "A cap in all is split evenly over the languages of the task and, where the task has strata (the four lists of "
    "role-requirements-bucket, the three classes of skill-relevance), a language's share evenly over them; a cell "
    "short of rows leaves the rest to the others.",
    "Inside a language rows are taken round-robin over the concept the row is about: every concept gives one row "
    "before any gives a second. The order of the concepts in a round is a hash of the round and the concept.",
    "A concept gives at most the rows 'per_concept' names for its task, whether or not the cap is reached.",
    "A concept gives first the rows whose input is no copy of the answer (band 'plain'), then near copies, then "
    "trivial variants, by the gold builder's own rules; inside a band by a hash of the row id. Only the tasks listed "
    "under 'banded' have bands.",
    "In the tasks under 'novel' a concept gives first the rows that say what the lists of the mix do not already "
    "say for that occupation and language (a bucket row: its role-requirements row; a skill-relevance pair: that "
    "row and the bucket rows the mix took); in those under 'novel_first' every such row of every concept goes "
    "before any repeat, inside each stratum: a stratum holds a repeat only when all its new rows are taken "
    "('novelty_by_stratum').",
    "With strata, a concept gives its next row to the stratum furthest from its quota.",
    "Nothing else looks at the prompt wording; 'wording_drift' is the largest difference between a wording's share "
    "of the taken rows and of the eligible rows, and the build stops above the limit.",
    "The file is in the order of a hash of the row id, so tasks and languages are interleaved.",
]

CHECKS_DONE = [
    "Every row has split 'train', a source and two messages with text, user then assistant.",
    "No id twice; no user text twice, as written or folded (case, accents, spacing, punctuation).",
    "No id and no user text, as written or folded, of any eval_a or eval_b row under out/gold; no input that is "
    "the input of an eval row of the same task with punctuation and spaces ignored.",
    "No two rows of a task whose inputs are the same with punctuation and spaces ignored and whose answers differ.",
    "No row whose prompt has the held-out wording of its task.",
    "Every ESCO occupation and skill in a row's concepts is a train concept by lib.split.occupation_split and "
    "lib.split.skill_split (the rule of lib.split.item_split).",
    "Every O*NET-SOC code in a row's concepts is no concept of any eval row of the six US title tasks, is not held "
    "out by gold.us_titles.code_class and is not a twin code of gold.us_titles.twin_codes. lib.split has no rule "
    "for O*NET-SOC codes: this runs the gold builder's rule again and is not an independent rule.",
    "Every O*NET-SOC code in the concepts of a row of the six US requirement tasks (us-preparation, "
    "us-role-software, us-software-category, us-task-choice, us-occupation-from-tasks, us-role-tasks) is also no "
    "concept of any eval row of those six tasks and has the class 'train' by gold.us_requirements.req_class: the "
    "requirements of a 'seen' code, whose title and description the title tasks train on, are in no row of the mix "
    "('onet_codes_checked_as_requirement_concepts' under 'counts').",
]

CHECKS_NOT_DONE = [
    "The texts are not read for labels of held-out concepts: a row is trusted to list every concept it mentions in "
    "'concepts' (tests/audit_gold.py reads the texts).",
    "Nothing measures whether the tuned model has learnt the task or the wording of its prompts, except the eval "
    "rows of the held-out wording; of an instruction-and-format prompt only the format is unseen there.",
    "Two inputs that differ by more than punctuation and spaces (a plural, another spelling, another word order) "
    "are two inputs here.",
    "Inputs are compared inside one task. A title of one task that is, up to punctuation and spaces, the title an "
    "eval row of another task asks about is not looked for; the gold builders hold that rule (a train title is no "
    "label of a held-out occupation) and compare as written.",
]

HELD_WORDING_RULE = (
    "Wording %d of each task's table of six (counted from 0), the same place in every language, is never trained on: "
    "of the tasks with one table of wordings the whole prompt, of the requirement and skill tasks (wording id "
    "'instruction.format') the format, whatever the instruction. mix.build.wording_status(task, lang, user text) "
    "says 'seen' or 'unseen' for any prompt, so an eval set can tag its rows and a score can be reported apart for "
    "the prompts the tuned model has never read." % HELD_WORDING
)


def cap_as_data(cap):
    return "all" if cap is ALL else dict(cap) if isinstance(cap, dict) else {"total": cap}


def shared_titles(gold):
    """{candidates task: {lang: titles folded with squeeze}} over the train and
    eval rows of the candidates tasks of caps.SHARED_TITLES that exist under `gold`."""
    out = {}
    for task in sorted(set(SHARED_TITLES.values())):
        found = defaultdict(set)
        for path in sorted((Path(gold) / task).glob("*.jsonl")):
            for row in read_jsonl(path):
                slots = read_prompt(task, row["lang"], row["messages"][0]["content"])[1]
                found[row["lang"]].update(squeeze(slots[s]) for s in LABEL_SLOTS if s in slots)
        out[task] = dict(found)
    return out


def gold_rows(gold, held):
    """(rows taken, {task: manifest entry}, {task: sha256 of its train file},
    {row id: characters of its user text outside the slots},
    {task of PRIORS: prior_counts of the rows taken})."""
    rows, tasks, sources, fixed, forms = [], {}, {}, {}, {}
    shared, done = shared_titles(gold), set()
    # What the mix holds per (language, occupation), as the rules of caps.NOVEL read it:
    # the answer of its role-requirements row, and its lists by key from that row and its bucket rows.
    shown = {"list": {}, "pair": {}}
    for task, cap, why in CAPS:
        path = Path(gold) / task / "train.jsonl"
        if not path.is_file():
            raise MixError("no gold train file for %s under the output folder; build the gold tasks first" % task)
        for before in (ROLE,) + ((BUCKET,) if NOVEL.get(task) == "pair" else ()):
            if task in NOVEL and before not in done:
                raise MixError("%s reads what %s took, which must stand before it in the caps" % (task, before))
        sources[task] = sha256_file(path)
        full = list(read_jsonl(path))
        strangers = [r["id"] for r in full if r.get("task") != task or r.get("split") != TRAIN]
        if strangers:
            raise MixError("%s: %d row(s) of another task or split in train.jsonl, first %s"
                           % (task, len(strangers), strangers[:3]))
        copies = [r["id"] for r in full if r["id"] in held.ids or digest(r["messages"][0]["content"]) in held.users]
        if copies:
            raise MixError("%s: %d train row(s) with the id or the user text of an eval row, first %s"
                           % (task, len(copies), copies[:3]))
        candidates = [describe(r, shown.get(NOVEL.get(task))) for r in full]
        if not any(is_held(c.wording) for c in candidates) and len(candidates) > 100:
            raise MixError("%s: no train row has the held-out wording; is caps.HELD_WORDING a wording of it?" % task)
        aside = set_aside(candidates, held.keys.get(task, frozenset()), shared.get(SHARED_TITLES.get(task)))
        open_ = eligible(candidates, aside)
        chosen = choose(task, cap, open_)
        by_lang = measure(task, candidates, aside, chosen)
        if cap is not ALL or task in PER_CONCEPT:
            drift = max(entry["wording_drift"] for entry in by_lang.values())
            if drift > TEMPLATE_DRIFT_LIMIT:
                raise MixError("%s: a prompt wording's share moved by %.4f, over the limit" % (task, drift))
        taken = [r for r in full if r["id"] in chosen]
        tasks[task] = {"cap": cap_as_data(cap), "per_concept": PER_CONCEPT.get(task), "reason": why,
                       "concept": CONCEPT[task], "strata": STRATA.get(task), "available": len(full),
                       "taken": len(taken), "by_language": by_lang}
        rows += [{key: r[key] for key in OUT_KEYS + ("split", "concepts")} for r in taken]
        fixed.update((c.id, c.fixed) for c in candidates if c.id in chosen)
        if task in (ROLE, BUCKET):
            by_id = {c.id: c for c in candidates}
            for r in taken:
                if task == ROLE:
                    shown["list"][(r["lang"], by_id[r["id"]].concept)] = r["answer"]
                stated_lists(shown["pair"], r["lang"], by_id[r["id"]].concept, r["answer"])
        if task in PRIORS:
            forms[task] = prior_counts(task, (r["answer"] for r in taken))
        done.add(task)
    return rows, tasks, sources, fixed, forms


def extra_rows(paths):
    """(rows, manifest entries) of the --extra files: every row, uncapped."""
    rows, entries, capped = [], [], {task for task, _, _ in CAPS}
    for path in paths:
        path = Path(path)
        found = list(read_jsonl(path))
        gold_tasks = sorted({r.get("task") for r in found} & capped)
        if gold_tasks:
            raise MixError("%s holds rows of the gold task(s) %s, whose caps would not apply"
                           % (path.name, ", ".join(gold_tasks)))
        rows += [dict({key: r.get(key) for key in OUT_KEYS + ("split",)}, concepts=r.get("concepts", []))
                 for r in found]
        entries.append({"file": path.name, "sha256": sha256_file(path), "rows": len(found),
                        "tasks": dict(sorted(Counter(str(r.get("task")) for r in found).items()))})
    return rows, entries


def subjects(rows):
    """How many train concepts the mix mentions in a row's concepts, beside how many there are."""
    seen = {c for r in rows for c in r["concepts"]}
    train_occupations = {u for u, s in occupation_split().items() if s == TRAIN}
    train_skills = {u for u, s in skill_split().items() if s == "train"}
    return {
        "esco_occupations": {"mentioned": len(seen & train_occupations), "train": len(train_occupations)},
        "esco_skills": {"mentioned": len(seen & train_skills), "train": len(train_skills)},
        "onet_codes": {"mentioned": sum(1 for c in seen if SOC.fullmatch(c))},
    }


def totals(tasks, rows):
    """Rows by language and by task; the gold tasks (those with a concept rule) also beside what was available."""
    gold = [entry for entry in tasks.values() if "concept" in entry]
    by_language = defaultdict(lambda: {"available": 0, "eligible": 0, "taken": 0})
    left_out = Counter()
    for entry in gold:
        for lang, found in entry["by_language"].items():
            for key in ("available", "eligible", "taken"):
                by_language[lang][key] += found[key]
            left_out["held_wording"] += found["held_wording"]
            left_out.update(found["set_aside"])
    return {
        "gold_available": sum(entry["available"] for entry in gold),
        "gold_held_wording": left_out.pop("held_wording", 0),
        "gold_set_aside": {reason: left_out[reason] for reason in ASIDE},
        "gold_eligible": sum(found["eligible"] for entry in gold for found in entry["by_language"].values()),
        "gold_taken": sum(entry["taken"] for entry in gold),
        "gold_by_language": {lang: dict(found) for lang, found in sorted(by_language.items())},
        "by_language": dict(sorted(Counter(r["lang"] for r in rows).items())),
        "by_task": {task: entry["taken"] for task, entry in tasks.items()},
    }


def reserve_use(rows, gold_tasks):
    """The rows added with --extra beside the reserve of caps.RESERVED, in rows and in tokens."""
    added = [r for r in rows if r["task"] not in gold_tasks]
    spent = sum(tokens(len(r["messages"][0]["content"]) + len(r["messages"][1]["content"])) for r in added)
    gold = sum(tokens(len(r["messages"][0]["content"]) + len(r["messages"][1]["content"]))
               for r in rows if r["task"] in gold_tasks)
    return {"rows": len(added), "tokens_estimate": spent, "gold_tokens_estimate": gold,
            "share_of_all_tokens": share(spent, spent + gold),
            "within_rows": len(added) <= RESERVED["rows"][1],
            "within_tokens": spent <= RESERVED["tokens_at_most"]}


def attribution(rows):
    """The credits that must travel with the rows: the project's NOTICE, word for word, and the rows per source."""
    path = PROJECT / NOTICE
    if not path.is_file():
        raise MixError("no %s file at the root of the project: the mix may not be written without its credits" % NOTICE)
    return {"file": NOTICE, "text": path.read_text(encoding="utf-8"),
            "rows_by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
            "note": "Every row of train.jsonl names its source in 'source'; train.messages.jsonl holds the same "
                    "rows on the same lines without it. Repeat the text wherever the rows are published."}


def write_lines(path, lines):
    """Write the lines to `path`, or nowhere when it is None; the hash and the size of what was (or would be) written."""
    h, size = hashlib.sha256(), 0
    f = open(path, "wb") if path is not None else None
    try:
        for line in lines:
            data = line.encode("utf-8")
            h.update(data)
            size += len(data)
            if f is not None:
                f.write(data)
    finally:
        if f is not None:
            f.close()
    return {"sha256": h.hexdigest(), "bytes": size}


def manifest_text(manifest):
    return json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"


def check(manifest, folder):
    """The names of the files under `folder` that differ from the build `manifest` describes."""
    folder, differing = Path(folder), []
    for name in FILES:
        path, want = folder / name, manifest["files"][name]
        if not path.is_file() or path.stat().st_size != want["bytes"] or sha256_file(path) != want["sha256"]:
            differing.append(name)
    path = folder / MANIFEST
    if not path.is_file() or path.read_text(encoding="utf-8") != manifest_text(manifest):
        differing.append(MANIFEST)
    return differing


def build(name=MIX_NAME, extra=(), out=OUT, write=True):
    """Build the mix `name` and return its manifest; written under out/mix/ unless `write` is False.

    Without writing, the manifest is the one a build would write, hashes and
    sizes of the two files included: check() compares it with a folder.
    """
    extra = list(extra)
    if not NAME.fullmatch(name):
        raise MixError("a mix name is lower-case letters, digits, dots, dashes and underscores")
    if extra and name == MIX_NAME:
        raise MixError("%s is the gold tasks alone; give a mix with --extra rows another --name" % MIX_NAME)
    out = Path(out)
    held = eval_index(out / "gold")
    if not held.rows:
        raise MixError("no eval row found under the output folder; the mix cannot be checked against them")
    rows, tasks, sources, fixed, forms = gold_rows(out / "gold", held)
    gold_tasks = set(tasks)
    more, extras = extra_rows(extra)
    rows += more
    checked = check_rows(rows, held, lambda concept: held_out_reason(concept, held.codes), task_reason(held))
    rows.sort(key=lambda r: (rank("shuffle|" + r["id"]), r["id"]))
    credits = attribution(rows)

    folder = out / "mix" / name
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    files = {
        "train.jsonl": write_lines(folder / "train.jsonl" if write else None, (
            json.dumps({key: r[key] for key in OUT_KEYS}, ensure_ascii=False) + "\n" for r in rows)),
        "train.messages.jsonl": write_lines(folder / "train.messages.jsonl" if write else None, (
            json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows)),
    }
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    for task, found in by_task.items():
        tasks.setdefault(task, {"cap": "all", "reason": "added with --extra", "available": len(found),
                                "taken": len(found),
                                "by_language": {lang: {"available": n, "taken": n} for lang, n in
                                                sorted(Counter(r["lang"] for r in found).items())}})
        tasks[task]["distinct_answers"] = len({r["messages"][1]["content"] for r in found})
        tasks[task]["lengths"] = lengths(found)
    manifest = {
        "name": name,
        "rows": len(rows),
        "files": files,
        "row_format": {
            "train.jsonl": list(OUT_KEYS),
            "train.messages.jsonl": ["messages"],
            "messages": "two per row, roles 'user' then 'assistant', string content, copied from the gold row",
            "order": "hash of the row id; both files have the same rows on the same lines",
        },
        "trainer": trainer_notes(rows, fixed),
        "nature": nature(rows, gold_tasks),
        "priors": priors(forms, held.priors),
        "caps": {task: cap_as_data(cap) for task, cap, _ in CAPS},
        "per_concept": dict(PER_CONCEPT),
        "banded": list(BANDED),
        "novel": dict(NOVEL),
        "novel_first": list(NOVEL_FIRST),
        "shared_titles": dict(SHARED_TITLES),
        "held_wording": {
            "place": HELD_WORDING,
            "rule": HELD_WORDING_RULE,
            "train_rows_with_it": sum(found["held_wording"] + found["set_aside_with_held_wording"]
                                      for task in gold_tasks for found in tasks[task]["by_language"].values()),
            "train_rows_left_out": sum(found["held_wording"] for task in gold_tasks
                                       for found in tasks[task]["by_language"].values()),
            "prompt_skeletons_trained_on": len({(r["task"], r["lang"], read_prompt(r["task"], r["lang"],
                                                 r["messages"][0]["content"])[0]) for r in rows
                                                if r["task"] in gold_tasks}),
            "gold_eval_rows": held.wordings,
        },
        "wording_drift_limit": TEMPLATE_DRIFT_LIMIT,
        "selection": SELECTION_RULES,
        "checks": {"done": CHECKS_DONE, "not_done": CHECKS_NOT_DONE, "counts": checked},
        "totals": totals(tasks, rows),
        "concepts": subjects(rows),
        "lengths": lengths(rows),
        "tokens_rule": "an estimate, not a tokenizer: ceil(characters of user and assistant text / %s) + %d per "
                       "conversation for the chat template. Counted on every tenth row of the gold mix as first built "
                       "(before 8,002 skill-relevance pairs were chosen anew and 49 other rows gave way to 30, and "
                       "before the 5,629 us-requirements rows were added, which were never counted; the "
                       "other rows, the longest among them, are the same) with a Gemma-family vocabulary (not checked to "
                       "be that of the model to train): 4.04 characters per token of user text and 4.15 of "
                       "assistant text, so the sums here are about 2%% high; by task the ratio runs from 2.6 to "
                       "5.7, so one row's number is rough and can be low. The longest gold conversation counted "
                       "651 tokens, 441 counted over 512 and 2 over 640. The trainer's maximum length is therefore "
                       "bounded at a lower rate ('length_bound' under 'trainer'). Count again with the model's own "
                       "tokenizer before training."
                       % (CHARS_PER_TOKEN, TEMPLATE_TOKENS),
        "tasks": tasks,
        "gold_train_sha256": sources,
        "extra": extras,
        "reserved": RESERVED,
        "reserved_use": reserve_use(rows, gold_tasks),
        "attribution": credits,
    }
    if write:
        with open(folder / MANIFEST, "w", encoding="utf-8", newline="\n") as f:
            f.write(manifest_text(manifest))
    return manifest


def table(manifest):
    """The counts of a manifest as lines of text, one per task and language."""
    head = "%-26s %-4s %9s %6s %6s %8s %7s %16s %8s  %s" % (
        "task", "lang", "available", "held", "aside", "eligible", "taken", "concepts", "in input", "bands or novelty taken")
    lines = [head, "-" * len(head)]
    for task, entry in manifest["tasks"].items():
        for lang, found in entry["by_language"].items():
            if "eligible" not in found:  # a task added with --extra
                lines.append("%-26s %-4s %9d %6s %6s %8s %7d" % (task, lang, found["available"], "-", "-", "-", found["taken"]))
                continue
            inside = found.get("target_in_input")
            tiers = (found.get("bands") or found.get("novelty") or {}).get("taken")
            lines.append("%-26s %-4s %9d %6d %6d %8d %7d %16s %8s  %s" % (
                task, lang, found["available"], found["held_wording"], sum(found["set_aside"].values()),
                found["eligible"], found["taken"],
                "%d/%d/%d" % (found["concepts_covered"], found["concepts_eligible"], found["concepts_available"]),
                "-" if inside is None else "%.1f%%" % (100 * inside["taken"]),
                "" if tiers is None else " / ".join("%d %s" % (n, b) for b, n in tiers.items())))
    t = manifest["totals"]
    lines.append("-" * len(head))
    for lang, n in t["by_language"].items():
        found = t["gold_by_language"].get(lang, {})
        lines.append("%-26s %-4s %9s %6s %6s %8s %7d" % ("all tasks", lang, found.get("available", "-"), "", "",
                                                        found.get("eligible", "-"), n))
    lines.append("%-26s %-4s %9d %6d %6d %8d %7d" % ("all tasks", "all", t["gold_available"], t["gold_held_wording"],
                                                    sum(t["gold_set_aside"].values()), t["gold_eligible"], manifest["rows"]))
    lines.append("concepts: covered / eligible (after the held-out wording and the rows set aside) / in all train rows")
    return lines


def token_table(manifest):
    """Rows and estimated tokens per task, as lines of text."""
    whole = manifest["lengths"]["tokens_estimate"]["sum"]
    head = "%-26s %8s %12s %7s %6s %6s %9s" % ("task", "rows", "tokens (est)", "share", "p50", "max", "answers")
    lines = [head, "-" * len(head)]
    for task, entry in manifest["tasks"].items():
        found = entry["lengths"]["tokens_estimate"]
        lines.append("%-26s %8d %12d %6.1f%% %6d %6d %9d" % (
            task, entry["taken"], found["sum"], 100 * found["sum"] / whole, found["p50"], found["max"],
            entry["distinct_answers"]))
    found = manifest["lengths"]["tokens_estimate"]
    lines.append("%-26s %8d %12d %6.1f%% %6d %6d" % ("all tasks", manifest["rows"], whole, 100.0, found["p50"], found["max"]))
    return lines


def main(argv=None):
    """Build and write out/mix/<name>/, or with --check only compare. Returns the exit code."""
    parser = argparse.ArgumentParser(prog="python3 -m mix.build",
                                     description="Build the capped training mix under out/mix/<name>/.")
    parser.add_argument("--name", default=MIX_NAME, help="folder under out/mix (default %s)" % MIX_NAME)
    parser.add_argument("--extra", action="append", default=[], metavar="PATH",
                        help="a JSONL file of train rows to append whole (repeatable; needs another --name)")
    parser.add_argument("--check", action="store_true",
                        help="build and compare with the files on disk; write nothing; exit 1 when they differ")
    args = parser.parse_args(argv)
    try:
        manifest = build(args.name, args.extra, OUT, write=not args.check)
    except MixError as error:
        print("mix.build: %s" % error, file=sys.stderr)
        return 1
    if args.check:
        differing = check(manifest, OUT / "mix" / args.name)
        if differing:
            print("mix.build --check: differs from a fresh build: %s" % ", ".join(differing), file=sys.stderr)
            return 1
        print("mix.build --check: the files on disk are a fresh build")
        return 0
    print("\n".join(table(manifest)))
    print()
    print("\n".join(token_table(manifest)))
    print()
    for name, found in manifest["files"].items():
        print("%s  %s  %d bytes" % (found["sha256"], name, found["bytes"]))
    found, trainer = manifest["lengths"]["tokens_estimate"], manifest["trainer"]
    print("estimated tokens: %d in all, p50 %d, p99 %d and max %d per conversation; the assistant text is %.1f%% of "
          "the content tokens" % (found["sum"], found["p50"], found["p99"], found["max"],
                                  100 * trainer["why"]["assistant_share_of_content_tokens"]))
    epoch = trainer["why"]["epoch_tokens"]
    print("an epoch padded in file order: %s; grouped by length: %s" % (
        ", ".join("%d at batch %s" % (n, size) for size, n in epoch["padded_in_file_order"].items()),
        ", ".join("%d at batch %s" % (n, size) for size, n in epoch["padded_grouped_by_length"].items())))
    print("train with: loss on %s; batches %s; maximum length at least %d tokens" % (
        trainer["loss"], trainer["batching"], trainer["max_sequence_tokens_at_least"]))
    used = manifest["reserved_use"]
    if used["rows"]:
        print("added with --extra: %d rows, %d tokens by the estimate (%.1f%% of all); reserve %d to %d rows and at "
              "most %d tokens: %s" % (used["rows"], used["tokens_estimate"], 100 * used["share_of_all_tokens"],
                                      RESERVED["rows"][0], RESERVED["rows"][1], RESERVED["tokens_at_most"],
                                      "within both" if used["within_rows"] and used["within_tokens"] else "OVER"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
