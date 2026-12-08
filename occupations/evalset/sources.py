"""What the annotate() functions of the four scorers share at build time.

Reads ESCO through lib.esco and the split through lib.split. Nothing here is
imported when a prediction file is scored: a row's 'score' block carries all
of it.

  target(kind, lang, uri, prompt)  the accepted forms of one concept
  other_labels(kind, lang, uris, targets, minimum)
                                   preferred labels of other concepts that
                                   earn no word-overlap credit
  subject_code(row)                the O*NET-SOC code a us-requirements row is about
  kind_of(row)                     why the row is held out
  minor_group(uri)                 ISCO-08 minor group of an occupation
  placement(row)                   the held-out things that decide a row's side
  cluster_of(row)                  the family or skill a row's errors follow
  seen_twin(kind, lang, text, own) is an input also a label of another concept?
  scoring_report()                 out/reports/gold-requirements-scoring.jsonl

The accepted forms of a concept, {'pref': [...], 'alt': [...]}:

  pref  the forms of its preferred label (score.text.label_forms: the folded
        label; for a 'masculine/feminine' pair also each half and the two
        halves in both orders). These give 'exact' credit.
  alt   the forms of its alternative and hidden labels, which give 'concept'
        credit, with three kinds of form taken out:
          - a form that is a preferred form of ANOTHER concept in that
            language, or differs from one only by an article, a plural or a
            spelling variant (score.text.loose_key): a model that writes it
            named the other concept;
          - every form of a label that is written in the prompt, as it
            stands or up to an article, a plural or a spelling variant:
            copying the input shows nothing, and in the title and skill
            normalising tasks the input is itself a label of the answer;
          - every form of a label that is the other gender of a label
            written in the prompt (score.text.gender_twin): the prompt asks
            for 'masculine/feminine', so a model that knows nothing would
            write the input title in both genders;
          - a placeholder the source left in a label cell ('[...]').
        A label that is a 'masculine/feminine' pair goes out whole (both
        halves and the two orders) when any of its forms goes out for the
        prompt's sake.
        A preferred form is never taken out, also when the prompt holds it:
        it is the right answer however the model came by it (such rows are
        tagged, see written()).
  other the loose keys of the preferred labels of OTHER concepts that share
        half their content words or more with one of the forms above
        (other_labels). Only with target(..., other=True), for a field that
        holds a single label; a list of occupations carries one such list
        for the whole row. A value with one of these keys names that other
        concept and earns no word-overlap credit.
"""
import json
import re
from functools import lru_cache

from lib import esco
from lib.paths import OUT
from lib.split import EVAL_A, EVAL_B, TRAIN, occupation_split, skill_split
from score import metrics as M
from score import text as T
from score import us_requirements as R

OCCUPATION, SKILL = "occupation", "skill"
UNSEEN_FAMILY, UNSEEN_OCCUPATION, HELD_OUT_SKILL = "unseen-family", "unseen-occupation", "held-out-skill"
KIND_BY_SPLIT = {EVAL_A: UNSEEN_FAMILY, EVAL_B: UNSEEN_OCCUPATION}

_INVISIBLE = dict.fromkeys(map(ord, "​‌‍­﻿"))
_PLACEHOLDER = re.compile(r"\A\[.*\]\Z")
_SOC = re.compile(r"\A\d\d-\d{4}\.\d\d\Z")


def clean(text):
    """One line of text without invisible characters, single spaces."""
    return " ".join((text or "").translate(_INVISIBLE).split())


def is_occupation(concept):
    return "/esco/occupation/" in concept


def is_skill(concept):
    return "/esco/skill/" in concept


def is_soc(concept):
    return bool(_SOC.match(concept))


def occupations_of(row):
    return [c for c in row["concepts"] if is_occupation(c)]


def skills_of(row):
    return [c for c in row["concepts"] if is_skill(c)]


def codes_of(row):
    return [c for c in row["concepts"] if is_soc(c)]


def _table(kind, lang):
    return esco.occupations(lang) if kind == OCCUPATION else esco.skills(lang)


@lru_cache(maxsize=None)
def labels(kind, lang):
    """uri -> (preferred label, [other labels]) of every concept, cleaned."""
    out = {}
    for uri, row in _table(kind, lang).items():
        pref = clean(esco.pref(row))
        others = [clean(x) for x in esco.other_labels(row)]
        out[uri] = (pref, [x for x in others if x and not _PLACEHOLDER.match(x)])
    return out


def pref(kind, lang, uri):
    return labels(kind, lang)[uri][0]


@lru_cache(maxsize=None)
def pref_owners(kind, lang):
    """folded form -> the concepts that have it as a form of their preferred label."""
    out = {}
    for uri, (label, _) in labels(kind, lang).items():
        for form in T.label_forms(label, lang):
            out.setdefault(form, set()).add(uri)
    return {form: frozenset(uris) for form, uris in out.items()}


class Prompt(str):
    """A prompt folded for written(): the folded text between two spaces,
    with `loose`, the same text by its loose key (score.text.loose_key:
    articles dropped, plurals and spelling variants folded away)."""

    loose = " "


def padded(text, lang):
    """A prompt ready for written() and written_loosely()."""
    out = Prompt(" " + T.fold(text, lang) + " ")
    out.loose = " " + T.loose_key(text, lang) + " "
    return out


def written(form, prompt):
    """True when the folded form stands in the folded prompt as whole words."""
    return bool(form) and (" " + form + " ") in prompt


def written_loosely(form, prompt, lang):
    """True when the form stands in the prompt up to an article, a plural or
    a spelling variant."""
    key = T.loose_key(form, lang)
    return bool(key) and (" " + key + " ") in getattr(prompt, "loose", " ")


def forms_target(pref_labels, other_labels, lang, prompt=None, taken=()):
    """{'pref', 'alt'} from raw labels; see the module text for what is left
    out of 'alt'. `taken` holds forms that belong to other concepts."""
    pref_forms = set(T.accept_forms(pref_labels, lang))
    taken = set(taken)
    if prompt is None:
        alt = set(T.accept_forms(other_labels, lang)) - pref_forms - taken
        return {"pref": sorted(pref_forms), "alt": sorted(alt)}
    by_label = [T.label_forms(label, lang) for label in other_labels if isinstance(label, str)]
    shown = {f for forms in by_label for f in forms if written(f, prompt)}
    shown |= {f for f in pref_forms if written(f, prompt)}
    alt = set()
    for forms in by_label:
        echo = any(written(f, prompt) or written_loosely(f, prompt, lang)
                   or any(T.gender_twin(f, w) for w in shown) for f in forms)
        if not echo:
            alt |= forms
    alt -= pref_forms | taken
    return {"pref": sorted(pref_forms), "alt": sorted(alt)}


@lru_cache(maxsize=None)
def loose_owners(kind, lang):
    """loose key of a preferred form -> the concepts that have it."""
    out = {}
    for form, uris in pref_owners(kind, lang).items():
        out.setdefault(T.loose_key(form, lang), set()).update(uris)
    return {key: frozenset(uris) for key, uris in out.items()}


def target(kind, lang, uri, prompt=None, other=False):
    """The accepted forms of one ESCO concept in `lang`; `prompt` is the row's
    user text made ready with padded(), or None when nothing needs taking out.
    With other=True the target also carries 'other' (see other_labels): the
    scorer of a single label reads it; a list task stores one such list for
    the whole row instead."""
    label, others = labels(kind, lang)[uri]
    owners, loose = pref_owners(kind, lang), loose_owners(kind, lang)
    taken = set()
    for form_of in others:
        for form in T.label_forms(form_of, lang):
            if owners.get(form, frozenset()) - {uri} or loose.get(T.loose_key(form, lang), frozenset()) - {uri}:
                taken.add(form)
    out = forms_target([label], others, lang, prompt, taken)
    if other:
        out["other"] = other_labels(kind, lang, [uri], [out])
    return out


def single_forms(label, lang):
    """The folded forms of a label one gender at a time: each half of a
    'masculine/feminine' pair, or the label itself."""
    return sorted({f for f in (T.fold(part, lang) for part in T.gender_split(label)) if f})


@lru_cache(maxsize=None)
def word_owners(kind, lang):
    """content word -> [(loose key, content words, owners)] of every form
    (single_forms) of a preferred label that holds the word."""
    forms = {}
    for uri, (label, _) in labels(kind, lang).items():
        for form in single_forms(label, lang):
            forms.setdefault(form, set()).add(uri)
    out = {}
    for form, uris in forms.items():
        entry = (T.loose_key(form, lang), T.soft_words(form, lang), frozenset(uris))
        for word in entry[1]:
            out.setdefault(word, []).append(entry)
    return out


def other_labels(kind, lang, uris, targets, minimum=M.OTHER_MIN, above=False):
    """The loose keys of the preferred labels of OTHER concepts that a
    label in other words could be mistaken for: every preferred label (one
    gender at a time) of a concept not in `uris` whose word overlap
    (score.metrics.overlap, the scorer's own measure) with an accepted form
    of one of `targets` is at least `minimum` (above it with above=True),
    less the keys of the targets' own forms. Sorted, for a 'score' block.

    The scorer gives no word-overlap credit to a value that has one of
    these keys among its readings (score.metrics.label_credit, word_sets):
    'landscape designer' is not 'landscape gardener' in other words, it is
    another occupation. ESCO's labels come in families ('X shop manager',
    'X lecturer'), so without this a model that had learnt the pattern and
    not the occupation was paid for the pattern. For a single label the
    bound is score.metrics.OTHER_MIN (one half: a more distant label of
    another concept keeps its small overlap; listing every label that
    shares one word would put some 500 keys in a row). For a list it is
    'above score.metrics.SOFT_MIN', the overlap an item needs to earn any.
    """
    index, uris = word_owners(kind, lang), frozenset(uris)
    own, forms = set(), set()
    for t in targets:
        for form in list(t["pref"]) + list(t["alt"]):
            forms.add(form)
            own.add(T.loose_key(form, lang))
    found = set()
    for form in forms:
        mine = T.soft_words(form, lang)
        for word in mine:
            for key, words, owners in index.get(word, ()):
                if key in own or key in found or not (owners - uris):
                    continue
                score = M.overlap(mine, words)
                if score > minimum or (score == minimum and not above):
                    found.add(key)
    return sorted(found)


def merged(targets):
    """Targets in order, those with the same preferred forms made one concept.

    ESCO gives one preferred label to two concepts a few dozen times in
    Spanish and Portuguese. No output can tell them apart, so in a list they
    count as one: the first keeps its place and takes the other's forms.
    Returns (concepts, index of the concept each input target went to).
    """
    out, where, place = [], {}, []
    for t in targets:
        key = tuple(t["pref"])
        if key in where:
            kept = out[where[key]]
            kept["alt"] = sorted(set(kept["alt"]) | set(t["alt"]))
        else:
            where[key] = len(out)
            out.append({"pref": list(t["pref"]), "alt": list(t["alt"])})
        place.append(where[key])
    return out, place


def isco(uri):
    return esco.occupations("en")[uri]["iscoGroup"]


def minor_group(uri):
    """ISCO-08 minor group (3 digits) of an ESCO occupation."""
    return isco(uri)[:3]


US_KIND = {UNSEEN_FAMILY: "unseen-esco-family", UNSEEN_OCCUPATION: "unseen-esco-occupation"}
REQ_TASKS = R.TASKS                 # the six tasks of gold.us_requirements
REQ_KEY = "onet-req:"


def subject_code(row):
    """The O*NET-SOC code a row of one of the six us-requirements tasks is
    about: the one it names or, in us-task-choice, the code whose title is
    asked (its five others gave the wrong options and decide nothing). Taken
    from the gold builder's own record of the row."""
    codes = codes_of(row)
    if len(codes) == 1:
        return codes[0]
    from gold import us_requirements as G
    item = R.built_items(G).get(row.get("id"))
    if item is None or item.code not in codes:
        raise ValueError("%s %s: not a row gold.us_requirements builds" % (row.get("task"), row.get("id")))
    return item.code


def req_key(row):
    """'onet-req:' + the six-digit SOC code of a us-requirements row on a
    'seen' code (its requirements are held out, its title and description
    are not), the unit gold.us_requirements holds out; None for any other
    row. Its ESCO family is no key: a seen code's ESCO occupations are train
    or (a 'mixed' code) partly train, and its rows ask nothing of ESCO."""
    if row["task"] not in REQ_TASKS:
        return None
    from gold import us_requirements as G
    code = subject_code(row)
    return REQ_KEY + code[:7] if G.req_class(code) == G.SEEN else None


def req_kind(row):
    """The kind of a us-requirements row: 'seen-occupation',
    'unseen-esco-family' or 'unseen-esco-occupation', from
    gold.us_requirements.req_class of the code it is about."""
    from gold import us_requirements as G
    kind = G.kind_of(subject_code(row))
    if kind not in G.KINDS.values() or (kind == G.KINDS[EVAL_A]) != (row["split"] == EVAL_A):
        raise ValueError("%s %s: split %s does not fit its code" % (row["task"], row.get("id"), row["split"]))
    return kind


def kind_of(row):
    """Why a row is held out, from the concepts it names.

    'unseen-family' when one of its occupations is in a held-out ISCO-08
    minor group (the rows of eval_a); else 'unseen-occupation' when one is in
    a held-out ESCO subtree; else 'held-out-skill' when one of its skills is
    held out. A row with no held-out concept is not an eval row: ValueError.

    The rows of the US tasks get names of their own, 'unseen-esco-family' and
    'unseen-esco-occupation': what is held out there is the ESCO occupation
    the crosswalk maps the O*NET-SOC code to (the gold builder derives the
    split from it). The code's own SOC family is NOT unseen: other codes of
    the same SOC minor group are in training. So these rows must never be
    added into an 'unseen-family' figure of the ESCO tasks.

    A row of the six us-requirements tasks has the kind of the code it is
    about (req_kind): one of those two or 'seen-occupation'.
    """
    if row["task"] in REQ_TASKS:
        return req_kind(row)
    occ, sk = occupation_split(), skill_split()
    parts = {occ[u] for u in occupations_of(row)}
    if EVAL_A in parts:
        kind = UNSEEN_FAMILY
    elif EVAL_B in parts:
        kind = UNSEEN_OCCUPATION
    elif any(sk[u] != TRAIN for u in skills_of(row)):
        kind = HELD_OUT_SKILL
    elif codes_of(row) and row["split"] in KIND_BY_SPLIT:
        kind = KIND_BY_SPLIT[row["split"]]
    else:
        raise ValueError("row %s names no held-out concept" % row.get("id"))
    if (kind == UNSEEN_FAMILY) != (row["split"] == EVAL_A):
        raise ValueError("row %s: split %s does not fit its concepts" % (row.get("id"), row["split"]))
    if row["task"].startswith("us-"):
        kind = US_KIND[kind]
    return kind


# ---------------------------------------------------------------------------
# Which side a row is on, and what its errors follow
# ---------------------------------------------------------------------------

SKILL_SUBJECT = ("skill-normalise", "skill-occupations", "skill-describe", "skill-from-description")
RELEVANCE = "skill-relevance"


def family_key(uri):
    """The held-out family of an occupation, or None for a seen occupation:
    'isco3:<minor group>' when its whole ISCO-08 minor group is held out
    (eval_a), 'root:<uri>' of the ESCO subtree it belongs to otherwise
    (eval_b). These are the units lib.split holds out, so the occupations of
    one key are held out together and stay together here."""
    part = occupation_split()[uri]
    if part == EVAL_A:
        return "isco3:" + minor_group(uri)
    if part == EVAL_B:
        return "root:" + esco.occupation_root(uri)
    return None


def row_occupations(row):
    """The ESCO occupations a row is tied to: the ones it names and, for a
    row that names O*NET-SOC codes, the ones that decide the codes' split
    (gold.us_titles.split_uris: the crosswalk's targets). In the six
    us-requirements tasks only the code the row is about counts, and a
    'seen' one is tied to none (req_key)."""
    uris = list(occupations_of(row))
    codes = codes_of(row)
    if row["task"] in REQ_TASKS:
        codes = [] if req_key(row) else [subject_code(row)]
    if codes:
        from gold import us_titles as G
        for code in codes:
            uris += G.split_uris(code)
    return sorted(set(uris))


def placement(row):
    """(deciding key, other keys): the held-out things that must all be on
    one side, dev or test, for the row to be used.

    Keys are family_key of the held-out occupations the row is tied to and
    'skill:<uri>' of a held-out skill that the row is ABOUT: the skill of
    the four skill tasks and the skill of a skill-relevance pair. The skills
    inside a requirements list are not keys (a list names dozens, and no two
    lists could then be on different sides).

    The deciding key is the skill for a row about a held-out skill; else the
    first family key; else (a seen occupation whose requirement list is held
    out for its skills) 'unit:<occupation>'. evalset.build puts the row on
    the side of its deciding key and leaves it out when another key falls on
    the other side.

    A us-requirements row has the keys of the code it is about: the family
    keys of an unseen code; for a seen code 'onet-req:<six-digit SOC code>'
    alone (req_key), so that every row of one occupation in the six tasks,
    its '.00' and '.01' codes together, is on one side.
    """
    key = req_key(row)
    if key:
        return key, []
    sk = skill_split()
    families = sorted({k for k in map(family_key, row_occupations(row)) if k})
    skills = []
    if row["task"] in SKILL_SUBJECT or row["task"] == RELEVANCE:
        skills = sorted("skill:" + u for u in skills_of(row) if sk[u] != TRAIN)
    if skills and (row["task"] in SKILL_SUBJECT or not families):
        keys = skills + families
    else:
        keys = families + skills
    if not keys:
        occupations = occupations_of(row)
        if not occupations:
            raise ValueError("row %s has nothing to decide its side" % row.get("id"))
        keys = ["unit:" + occupations[0]]
    return keys[0], keys[1:]


def cluster_of(row):
    """The cluster a row belongs to when intervals are computed: rows of one
    cluster are right or wrong together, so they are resampled together.

    'isco:<minor group>' of the first held-out occupation the row is tied to
    (for a US row, through the crosswalk); else, for a row about a skill,
    'skill:<uri>'; else 'isco:<minor group>' of its (seen) occupation. The
    minor group is used for held-out subtrees too: it is the coarser unit,
    which makes an interval wider, never narrower. A us-requirements row on a
    seen code has its placement key for cluster ('onet-req:<six digits>').
    """
    key = req_key(row)
    if key:
        return key
    occ = occupation_split()
    tied = row_occupations(row)
    held = [u for u in tied if occ[u] != TRAIN]
    if held:
        return "isco:" + min(minor_group(u) for u in held)
    skills = skills_of(row)
    if skills and (row["task"] in SKILL_SUBJECT or row["task"] == RELEVANCE):
        return "skill:" + skills[0]
    if tied:
        return "isco:" + minor_group(tied[0])
    return "row:" + row["id"]


@lru_cache(maxsize=None)
def label_owners(kind, lang):
    """loose key (score.text.loose_key) of a form of ANY label (preferred or
    other) -> the concepts that have it."""
    out = {}
    for uri, (label, others) in labels(kind, lang).items():
        for text in [label] + others:
            for form in T.label_forms(text, lang):
                out.setdefault(T.loose_key(form, lang), set()).add(uri)
    return {form: frozenset(uris) for form, uris in out.items()}


def seen_twin(kind, lang, text, own):
    """True when an input title or phrase is also a label of a concept that
    is not one of `own` (the concepts the row is about), as written or up to
    punctuation, an article, a plural or a spelling variant
    (score.text.loose_key).

    The gold builders keep a title out of the normalising tasks when two
    concepts share it as written; they compare the strings, so 'laundry and
    dry-cleaning supervisor' (held out) and 'laundry and dry cleaning
    supervisor' (a label of a train occupation) both got a row, with two
    different answers. A model trained on the second is pushed to the wrong
    answer on the first, and no model can tell them apart. The same holds
    when the other owner is itself held out ('sous chef' is a label of two
    held-out occupations: one gold answer of two) and when the two labels
    differ by a plural ('knit designer', 'knits designer'). Such eval rows
    are left out of the eval sets.
    """
    owners = set()
    for reading in T.readings(text, lang):
        owners |= label_owners(kind, lang).get(T.loose_key(reading, lang), frozenset())
    return bool(owners - set(own))


@lru_cache(maxsize=None)
def scoring_report():
    """id -> the record of out/reports/gold-requirements-scoring.jsonl."""
    out = {}
    path = OUT / "reports" / "gold-requirements-scoring.jsonl"
    if not path.exists():
        raise FileNotFoundError(2, "run python3 -m gold.requirements first; missing", str(path))
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            out[record["id"]] = record
    return out


def user_text(row):
    return row["messages"][0]["content"]


def shown(row, text):
    """`text` (a description the gold builder put in the prompt), checked:
    ValueError when the row's prompt does not hold it. Stored in the 'score'
    block as 'text' so that a baseline can copy from it; no scorer reads it."""
    if not text or text not in user_text(row):
        raise ValueError("%s %s: the prompt does not hold the description" % (row["task"], row["id"]))
    return text


def yes(flag):
    return "yes" if flag else "no"
