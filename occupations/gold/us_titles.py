"""Gold tasks for US job titles, from O*NET 31.0 and the ESCO-O*NET crosswalk.

Reads occupation_data.csv, job_titles.csv and sample_of_reported_titles.csv
(O*NET 31.0), the official ESCO-O*NET crosswalk (made against ESCO v1.1.0)
and ESCO v1.2.1 (targets in English; the Spanish and Portuguese labels serve
the leak rule only), and writes six English tasks under out/gold/:

  us-title-normalise        US job title -> {"occupation", "soc"}
  us-title-candidates       US job title listed under 2 to MAX_CANDIDATES
                            codes -> {"occupations": [{"occupation", "soc"}]}
  us-title-to-esco          US job title -> {"occupation", "isco"}, for codes
                            with exactly one exactMatch ESCO occupation
  us-describe-occupation    O*NET-SOC title -> its O*NET description (text)
  us-title-from-description O*NET description -> {"occupation", "soc"}
  us-esco-crosswalk         O*NET-SOC title -> {"esco": [{"occupation", "match"}]}

The split of an O*NET-SOC code follows the ESCO occupations the crosswalk
maps it to (an `exactISCO` row counts as every ESCO occupation of that ISCO
group): 'train' when all are train, 'eval_a'/'eval_b' when all are held out,
'mixed' otherwise, 'unmapped' when it has none in v1.2.1. Mixed and unmapped
codes are train-only and never carry an ESCO target. A code that is the
exactMatch or the closeMatch of a held-out ESCO occupation, or whose title is
a label of one, is that concept under its US name: when it is not a held-out
code it is left out altogether. A train row is dropped when its input title is
listed under such a code or a held-out code, or is a label (en, es or pt) of a
held-out ESCO occupation, as written or a punctuation mark apart ('Ice Cream
Maker' for 'ice-cream maker'; title_drop alone reads punctuation as a space,
every other comparison is of the strings as written); an eval row is dropped
when its input title is a label of a train ESCO occupation, a train input of
the ESCO title tasks. Eval
titles are the ones workers reported; a held-out code without reported titles
falls back to its alternate titles.

Caps, the same in every split, reported titles first and then in a fixed hash
order: MAX_TITLES_PER_CODE titles per code in the two title tasks
(MAX_RESIDUAL_TITLES for a residual code, 'All ... not listed separately.'),
MAX_TITLES_PER_ESCO titles per ESCO occupation in us-title-to-esco. The two
description tasks leave residual codes out.

us-title-to-esco is silver: the crosswalk matches whole codes, not titles, so
a title is kept only when the words of an English label of the code's
exactMatch all stand in it and no label of another ESCO occupation that
stands in it is as long. A one-word label counts only when its word is in no
other occupation's preferred label ('technician' tells nothing).

Scoring: average per code (per ESCO occupation for us-title-to-esco), report
us-title-normalise with and without residual targets, and pool the eval rows
of us-title-candidates, us-describe-occupation, us-title-from-description and
us-esco-crosswalk into one score; each of those sets is too small to stand
alone.
"""
import csv
import re
import unicodedata
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache

from lib import esco
from lib.io import example, write_task
from lib.paths import CROSSWALK_CSV, LANGS, ONET_DIR
from lib.split import EVAL_A, EVAL_B, SPLITS, TRAIN, item_split, occupation_split, pick

LANG = "en"
SRC_ONET = "onet-31.0"
SRC_CROSSWALK = "esco-onet-crosswalk-1"
MIXED, UNMAPPED = "mixed", "unmapped"
HELD_OUT = (EVAL_A, EVAL_B)
ISCO_MATCH = "exactISCO"
EXACT, CLOSE = "exactMatch", "closeMatch"
MAX_CANDIDATES = 5
MAX_CROSSWALK = 12
MAX_TITLES_PER_CODE = 8
MAX_RESIDUAL_TITLES = 4
MAX_TITLES_PER_ESCO = 10
MASK = "[occupation]"
RESIDUAL = re.compile(r"All .* not listed separately(?: above)?\.")
WORD = re.compile(r"[^\W\d_]+")
LINKING = frozenset(("a", "an", "and", "at", "for", "in", "of", "on", "or", "the", "to", "with"))
KEPT_SIGNS = "#&%@*"  # punctuation marks that tell two titles apart ('C#' is not 'C'), as mix.build keeps them
Item = namedtuple("Item", "key entry split")

T_NORMALISE = "us-title-normalise"
T_CANDIDATES = "us-title-candidates"
T_TO_ESCO = "us-title-to-esco"
T_DESCRIBE = "us-describe-occupation"
T_FROM_DESCRIPTION = "us-title-from-description"
T_CROSSWALK = "us-esco-crosswalk"
TASKS = (T_NORMALISE, T_CANDIDATES, T_TO_ESCO, T_DESCRIBE, T_FROM_DESCRIPTION, T_CROSSWALK)

# Instruction templates: `{input}` is the job title, the O*NET-SOC title or
# the description. Each states the task and the exact output format.
TEMPLATES = {
    T_NORMALISE: (
        'Normalise this US job title to the O*NET-SOC 2019 taxonomy.\n'
        'Job title: {input}\n'
        'Reply with one JSON object and nothing else: {"occupation": the O*NET-SOC occupation title, '
        '"soc": its O*NET-SOC code as a string in the form "00-0000.00"}.',
        'A worker in the United States reports the job title "{input}". Which O*NET-SOC occupation is it '
        'filed under?\n'
        'Output JSON only, with exactly two keys: "occupation" (the title of the occupation in O*NET-SOC 2019) '
        'and "soc" (its O*NET-SOC code, a string shaped like 00-0000.00).',
        'US job title: {input}\n\n'
        'Give the single O*NET-SOC occupation (2019 taxonomy) this title belongs to. Return only JSON: '
        '{"occupation": "<title of the O*NET-SOC occupation>", "soc": "<its code, format 00-0000.00>"}',
        'Classify the job title below into O*NET-SOC, the US occupational taxonomy (2019 version).\n\n'
        'Title: {input}\n\n'
        'Your answer must be a JSON object with the keys "occupation" (the official O*NET-SOC occupation '
        'title) and "soc" (the O*NET-SOC code, a string like 00-0000.00). No other text.',
        'Find the O*NET-SOC occupation for the US job title "{input}".\n'
        'Respond in JSON, no prose: {"occupation": <official O*NET-SOC 2019 title, string>, '
        '"soc": <O*NET-SOC code, string, pattern 00-0000.00>}',
        'In the O*NET database every job title is listed under an O*NET-SOC occupation. Under which one is '
        '"{input}" listed?\n'
        'Write only this JSON object: {"occupation": "...", "soc": "..."}, where "occupation" is the '
        'O*NET-SOC 2019 occupation title and "soc" is its code in the form 00-0000.00.',
    ),
    T_CANDIDATES: (
        'The US job title "{input}" is used in more than one occupation. List every O*NET-SOC occupation '
        '(2019 taxonomy) it is listed under.\n'
        'Reply with JSON only: {"occupations": [{"occupation": "<O*NET-SOC occupation title>", '
        '"soc": "<O*NET-SOC code, format 00-0000.00>"}, ...]}, ordered by "soc" ascending.',
        'Ambiguous US job title: {input}\n\n'
        'O*NET lists this title under several O*NET-SOC occupations. Return all of them as JSON and nothing '
        'else: {"occupations": [...]}, where each element is {"occupation": the O*NET-SOC 2019 occupation '
        'title, "soc": its code as a string like 00-0000.00}, sorted by code.',
        'Which O*NET-SOC occupations could a US worker with the job title "{input}" belong to? The title is '
        'listed under more than one.\n'
        'Output a JSON object with one key, "occupations": a list of objects with the keys "occupation" '
        '(official O*NET-SOC 2019 title) and "soc" (O*NET-SOC code, string, pattern 00-0000.00), in ascending '
        'order of "soc". No other text.',
        'Job title (United States): {input}\n'
        'This title does not point to a single occupation. Give every O*NET-SOC 2019 occupation that O*NET '
        'lists it under.\n'
        'Format, JSON only: {"occupations": [{"occupation": "<O*NET-SOC title>", "soc": "<00-0000.00>"}]}, '
        'one element per occupation, lowest code first.',
        'List the candidate O*NET-SOC occupations for the US job title "{input}", which O*NET files under '
        'two or more occupations.\n'
        'Answer only with JSON: the key "occupations" holds a list; each item has "occupation" (the '
        'O*NET-SOC 2019 occupation title) and "soc" (its O*NET-SOC code in the form 00-0000.00); order the '
        'items by "soc".',
        'Several O*NET-SOC occupations share the job title "{input}". Name them all.\n'
        'Respond with a single JSON object, no prose: {"occupations": [{"occupation": <O*NET-SOC 2019 '
        'occupation title, string>, "soc": <its code, string like 00-0000.00>}, ...]}, sorted by "soc" from '
        'lowest to highest.',
    ),
    T_TO_ESCO: (
        'Map this US job title to its occupation in ESCO, the European classification of occupations '
        '(v1.2).\n'
        'Job title: {input}\n'
        'Reply with JSON only: {"occupation": "<the ESCO preferred label in English, spelled as ESCO writes '
        'it>", "isco": "<the 4-digit ISCO-08 unit group code of that ESCO occupation>"}',
        'A US worker gives the job title "{input}". Which ESCO occupation is that?\n'
        'Output one JSON object and nothing else, with the keys "occupation" (the English preferred label '
        'of the ESCO v1.2 occupation, exactly as ESCO writes it) and "isco" (the ISCO-08 unit group the '
        'occupation sits in, as a 4-digit string).',
        'US job title: {input}\n\n'
        'Give the equivalent ESCO occupation. Return only JSON: {"occupation": <ESCO v1.2 preferred label, '
        'English, as written in ESCO>, "isco": <its ISCO-08 unit group, a string of 4 digits>}',
        'Translate the American job title below into the European ESCO classification (v1.2).\n\n'
        'Title: {input}\n\n'
        'Answer with a JSON object that has exactly these keys: "occupation", the English preferred label of '
        'the ESCO occupation as ESCO spells it, and "isco", the 4-digit ISCO-08 code of the unit group that '
        'occupation belongs to (a string). No other text.',
        'Which ESCO occupation corresponds to the US job title "{input}"?\n'
        'Respond in JSON, no prose: {"occupation": "<English preferred label of the ESCO v1.2 occupation, '
        'ESCO spelling>", "isco": "<4-digit ISCO-08 unit group code>"}',
        'An employer in Europe needs the ESCO occupation for a candidate whose US job title is "{input}".\n'
        'Write only this JSON object: {"occupation": "...", "isco": "..."}, where "occupation" is the ESCO '
        'v1.2 preferred label in English, as ESCO writes it, and "isco" is the 4-digit ISCO-08 unit group '
        'code of that occupation.',
    ),
    T_DESCRIBE: (
        'Write the O*NET description of the occupation "{input}".\n'
        'Plain text only: one short paragraph in the style of O*NET, made of sentences without a subject '
        'that open with the verbs for what the workers do. Do not start with the occupation title; no '
        'heading, no list.',
        'O*NET-SOC occupation: {input}\n\n'
        'Describe what workers in this occupation do, as the O*NET database does: one short paragraph of '
        'plain text whose sentences have no subject and begin with the verbs for the work. Output the '
        'description only, without a title line, bullet points or any introduction.',
        'What does the O*NET-SOC occupation "{input}" do? Answer with its O*NET-style description.\n'
        'Format: plain text, a single short paragraph, sentences that open with a verb naming the work done '
        'instead of a subject, no title line, no list, nothing before or after the description.',
        'Give the occupational description for "{input}" from the US O*NET-SOC 2019 taxonomy.\n'
        'Return only the description: one short paragraph of plain text, written as O*NET writes it '
        '(sentences that start with the verbs of the work, not with "they" or the title), with no heading '
        'and no bullets.',
        'Occupation (O*NET-SOC): {input}\n'
        'Write the short definition O*NET gives for it. Use plain text in one paragraph; start the sentences '
        'with the verbs that describe the work, without a subject; do not put the occupation title in front; '
        'add no list, heading or comment.',
        'Draft the O*NET description for the occupation titled "{input}".\n'
        'The output is the description alone, as plain text: one compact paragraph of verb-first sentences '
        'without a subject about what the workers do, with no title line, headings or bullet points.',
    ),
    T_FROM_DESCRIPTION: (
        'Which O*NET-SOC occupation does this description define? Where the description named the '
        'occupation itself, the name is replaced by "[occupation]".\n\n'
        'Description: {input}\n\n'
        'Reply with JSON only: {"occupation": "<O*NET-SOC 2019 occupation title>", "soc": "<its O*NET-SOC '
        'code, format 00-0000.00>"}',
        'Read the occupational description and name the O*NET-SOC occupation it belongs to. The '
        'occupation\'s own title, if the text used it, is hidden as [occupation].\n'
        '"{input}"\n'
        'Output one JSON object and nothing else, with the keys "occupation" (the official title in '
        'O*NET-SOC 2019) and "soc" (the O*NET-SOC code, a string shaped like 00-0000.00).',
        'Description of an occupation: {input}\n\n'
        'Identify the occupation in the US O*NET-SOC 2019 taxonomy; "[occupation]" stands wherever the '
        'description repeated the occupation\'s own title. Return only JSON: {"occupation": '
        '<O*NET-SOC occupation title, string>, "soc": <O*NET-SOC code, string, pattern 00-0000.00>}',
        'The text below is how O*NET describes one of its occupations, with the title of that occupation '
        'masked as [occupation] if it appeared. Give that occupation.\n\n'
        '{input}\n\n'
        'Your answer must be a JSON object with exactly two keys: "occupation", the O*NET-SOC 2019 '
        'occupation title, and "soc", its code as a string like 00-0000.00. No other text.',
        'Find the O*NET-SOC occupation that matches this description: {input}\n'
        'A "[occupation]" in it marks a place where the description used the very title you are asked '
        'for.\n'
        'Respond in JSON, no prose: {"occupation": "<official O*NET-SOC 2019 title>", "soc": "<O*NET-SOC '
        'code in the form 00-0000.00>"}',
        'A job is described as follows; [occupation] replaces the title of the occupation where the '
        'description contained it.\n'
        '{input}\n'
        'Which occupation of the O*NET-SOC 2019 taxonomy is it? Write only this JSON object: '
        '{"occupation": "...", "soc": "..."}, where "occupation" is the O*NET-SOC occupation title and '
        '"soc" is its code in the form 00-0000.00.',
    ),
    T_CROSSWALK: (
        'The official ESCO-O*NET crosswalk links each O*NET-SOC occupation to one or more ESCO occupations. '
        'List the ESCO occupations it links to "{input}".\n'
        'Reply with JSON only: {"esco": [{"occupation": "<ESCO preferred label in English>", "match": '
        '"<exactMatch | closeMatch | broadMatch | narrowMatch>"}, ...]}, sorted alphabetically by '
        '"occupation". "broadMatch" means the O*NET-SOC occupation is broader than the ESCO occupation, '
        '"narrowMatch" that it is narrower.',
        'O*NET-SOC occupation: {input}\n\n'
        'Which ESCO occupations does the ESCO-O*NET crosswalk map it to, and with what type of match?\n'
        'Return only JSON: {"esco": [...]}, a list sorted by label in which each element is {"occupation": '
        'the English preferred label of the ESCO occupation, "match": one of "exactMatch", "closeMatch", '
        '"broadMatch" (the O*NET-SOC occupation is the broader one) or "narrowMatch" (the O*NET-SOC '
        'occupation is the narrower one)}.',
        'Give the European ESCO equivalents of the US occupation "{input}" (O*NET-SOC 2019), as the official '
        'ESCO-O*NET crosswalk lists them.\n'
        'Output a JSON object with one key, "esco": a list of objects with the keys "occupation" (ESCO '
        'preferred label, English) and "match" ("exactMatch", "closeMatch", "broadMatch" when the O*NET-SOC '
        'occupation is broader than the ESCO one, "narrowMatch" when it is narrower), in alphabetical order '
        'of "occupation". No other text.',
        'Crosswalk the O*NET-SOC occupation "{input}" to ESCO.\n'
        'Format, JSON only: {"esco": [{"occupation": "<English preferred label of an ESCO occupation>", '
        '"match": "<type of match>"}]}, with one element per ESCO occupation in the official ESCO-O*NET '
        'crosswalk, sorted A to Z by label. The type of match is "exactMatch", "closeMatch", "broadMatch" '
        '(O*NET-SOC occupation broader than the ESCO occupation) or "narrowMatch" (O*NET-SOC occupation '
        'narrower).',
        'US occupation (O*NET-SOC): {input}\n'
        'List every ESCO occupation the official ESCO-O*NET crosswalk relates to it.\n'
        'Answer only with JSON: the key "esco" holds a list ordered alphabetically by label; each item has '
        '"occupation" (the ESCO preferred label in English) and "match", one of "exactMatch", "closeMatch", '
        '"broadMatch" or "narrowMatch", where broad and narrow say whether the O*NET-SOC occupation is '
        'broader or narrower than the ESCO occupation.',
        'In the ESCO-O*NET crosswalk published by the ESCO Secretariat and the US Department of Labor, which '
        'ESCO occupations correspond to "{input}"?\n'
        'Respond with a single JSON object, no prose: {"esco": [{"occupation": <ESCO preferred label, '
        'English, string>, "match": <"exactMatch", "closeMatch", "broadMatch" or "narrowMatch">}, ...]}, '
        'sorted alphabetically by "occupation". A "broadMatch" is an O*NET-SOC occupation broader than the '
        'ESCO occupation; a "narrowMatch" is one that is narrower.',
    ),
}


def key(text):
    """The case-insensitive identity of a title string."""
    return " ".join(text.split()).casefold()


@lru_cache(maxsize=None)
def onet():
    """O*NET-SOC code -> (title, description), in file order."""
    rows = esco.read_csv(ONET_DIR / "occupation_data.csv")
    return {r["O*NET-SOC Code"]: (r["Title"], r["Description"]) for r in rows}


@lru_cache(maxsize=None)
def crosswalk():
    """O*NET-SOC code -> [(ESCO or ISCO URI, type of match)], as the file lists them."""
    with open(CROSSWALK_CSV, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    start = next(i for i, r in enumerate(rows) if r and r[0] == "O*NET Id")
    out = defaultdict(list)
    for r in rows[start + 1:]:
        d = dict(zip(rows[start], r))
        if d["O*NET Id"]:
            out[d["O*NET Id"]].append((d["ESCO or ISCO URI"], d["Type of Match"]))
    return dict(out)


def mapped(code):
    """[(ESCO occupation URI, type of match)] of a code, kept only when the URI exists in v1.2.1."""
    occ = esco.occupations(LANG)
    return [(u, m) for u, m in crosswalk().get(code, ()) if m != ISCO_MATCH and u in occ]


def isco_members(group):
    """The ESCO occupations of an ISCO-08 group, given its code (3 or 4 digits)."""
    return [u for u, r in esco.occupations(LANG).items() if r["iscoGroup"].startswith(group)]


def split_uris(code):
    """Every ESCO occupation that decides the split of a code."""
    uris = [u for u, _ in mapped(code)]
    for uri, match in crosswalk().get(code, ()):
        if match == ISCO_MATCH:
            uris += isco_members(uri.rsplit("/C", 1)[1])
    return uris


@lru_cache(maxsize=None)
def code_class(code):
    """'train' | 'eval_a' | 'eval_b' | 'mixed' | 'unmapped' for an O*NET-SOC code."""
    uris = split_uris(code)
    parts = {occupation_split()[u] for u in uris}
    if not parts:
        return UNMAPPED
    if TRAIN in parts and len(parts) > 1:
        return MIXED
    return item_split(uris)


def onet_split(codes):
    """The split of a row with only O*NET concepts, or None when its codes straddle train and held-out."""
    classes = {code_class(c) for c in codes}
    if classes <= set(HELD_OUT):
        return EVAL_A if EVAL_A in classes else EVAL_B
    if classes & set(HELD_OUT):
        return None
    return TRAIN


def title_forms(job_title, short_title):
    """The raw titles one job_titles.csv row gives: as written, its long form and its short form.

    A row with a short title is written 'Long (Short)' or 'Short (Long)'.
    """
    if not short_title:
        return [job_title]
    if job_title.endswith(f" ({short_title})"):
        long_form = job_title[: -len(short_title) - 3]
    else:
        long_form = job_title[len(short_title) + 2: -1]
    return [job_title, long_form, short_title]


@lru_cache(maxsize=None)
def title_index():
    """key(title) -> {'text', 'codes', 'reported'} for every distinct title string.

    'codes' are the O*NET-SOC codes that list it (file order), 'reported' the
    codes under which it is one of the sampled titles reported by workers.
    """
    rows = esco.read_csv(ONET_DIR / "sample_of_reported_titles.csv")
    reported = {(r["O*NET-SOC Code"], key(r["Reported Job Title"])) for r in rows}
    out = {}
    for r in esco.read_csv(ONET_DIR / "job_titles.csv"):
        code = r["O*NET-SOC Code"]
        is_reported = (code, key(r["Job Title"])) in reported
        for form in title_forms(r["Job Title"], r["Short Title"]):
            entry = out.setdefault(key(form), {"text": form, "codes": [], "reported": set()})
            if code not in entry["codes"]:
                entry["codes"].append(code)
            if is_reported:
                entry["reported"].add(code)
    return out


@lru_cache(maxsize=None)
def codes_with_reported():
    return frozenset(c for e in title_index().values() for c in e["reported"])


def in_eval_pool(entry):
    """True when a title of held-out codes is an eval title: reported, or its code has none reported."""
    return any(c in entry["reported"] or c not in codes_with_reported() for c in entry["codes"])


@lru_cache(maxsize=None)
def label_owners(lang):
    """key(label) -> the ESCO occupations that carry it in `lang` (preferred, alternative or hidden)."""
    out = defaultdict(set)
    for uri, row in esco.occupations(lang).items():
        for label in [esco.pref(row)] + esco.other_labels(row):
            out[key(label)].add(uri)
    return dict(out)


@lru_cache(maxsize=None)
def labels_of(train):
    """key(label), in en, es and pt, of every train ESCO occupation (or of every held-out one)."""
    occ = occupation_split()
    return frozenset(k for lang in LANGS for k, uris in label_owners(lang).items()
                     if any((occ[u] == TRAIN) == train for u in uris))


def exact_matches(code):
    return [u for u, m in mapped(code) if m == EXACT]


def names_heldout(code, matches):
    """True when the crosswalk ties the code to a held-out ESCO occupation by one of `matches`."""
    occ = occupation_split()
    return any(m in matches and occ[u] != TRAIN for u, m in mapped(code))


@lru_cache(maxsize=None)
def twin_codes():
    """Codes outside the held-out classes that still name a held-out ESCO occupation.

    The exactMatch or closeMatch of one, or an O*NET-SOC title that is one of
    its labels: no train concept, and no eval item either, because the
    crosswalk also maps the code to train occupations or to none.
    """
    return frozenset(c for c, (title, _) in onet().items() if code_class(c) not in HELD_OUT and (
        key(title) in labels_of(False) or names_heldout(c, (EXACT, CLOSE))))


@lru_cache(maxsize=None)
def heldout_strings():
    """Every string that may not be a train input.

    Titles listed under a held-out or twin code, the O*NET-SOC titles of
    those codes and the labels of held-out ESCO occupations.
    """
    held = {c for c in onet() if code_class(c) in HELD_OUT} | twin_codes()
    out = {k for k, e in title_index().items() if held.intersection(e["codes"])}
    out |= {key(onet()[c][0]) for c in held}
    return frozenset(out | labels_of(False))


def residual(code):
    """True for a code that only collects what its group does not list ('..., All Other')."""
    return bool(RESIDUAL.fullmatch(onet()[code][1]))


def stem(word):
    """A word casefolded, without its plural ending."""
    w = word.casefold()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def stems(text):
    """The stems of the words of a title or label, linking words left out."""
    return frozenset(stem(w) for w in WORD.findall(text)) - LINKING


@lru_cache(maxsize=None)
def label_stems():
    """stems of an English ESCO label -> the occupations that carry such a label."""
    out = defaultdict(set)
    for label, uris in label_owners(LANG).items():
        if stems(label):
            out[stems(label)] |= uris
    return dict(out)


@lru_cache(maxsize=None)
def labels_with_stem():
    """stem -> the English ESCO labels (as stems) that hold it."""
    out = defaultdict(list)
    for label in label_stems():
        for s in label:
            out[s].append(label)
    return dict(out)


@lru_cache(maxsize=None)
def preferred_words():
    """stem -> the ESCO occupations whose English preferred label holds it."""
    out = defaultdict(set)
    for uri, row in esco.occupations(LANG).items():
        for s in stems(esco.pref(row)):
            out[s].add(uri)
    return dict(out)


def tells(label, uri):
    """False for a one-word label of `uri` whose word also stands in the preferred label of another occupation."""
    return len(label) > 1 or not preferred_words().get(min(label), set()) - {uri}


def label_lengths(title, uri):
    """(own, other): the longest English ESCO label whose words all stand in the title, in stems,
    among the telling labels of `uri` and among the labels of every other occupation."""
    words = stems(title)
    inside = {label for s in words for label in labels_with_stem().get(s, ()) if label <= words}
    own = [len(label) for label in inside if uri in label_stems()[label] and tells(label, uri)]
    other = [len(label) for label in inside if label_stems()[label] - {uri}]
    return max(own, default=0), max(other, default=0)


def prompt(task, id_key, text):
    templates = TEMPLATES[task]
    return templates[pick(f"{task}|{id_key}", len(templates))].replace("{input}", text)


def soc_answer(code):
    return {"occupation": onet()[code][0], "soc": code}


def loose_key(text):
    """key(), with every punctuation mark but those of KEPT_SIGNS read as a space."""
    spaced = "".join(" " if unicodedata.category(c).startswith("P") and c not in KEPT_SIGNS else c for c in key(text))
    return " ".join(spaced.split())


@lru_cache(maxsize=None)
def heldout_labels_loose():
    """loose_key(label), in en, es and pt, of every held-out ESCO occupation."""
    return frozenset(loose_key(k) for k in labels_of(False))


def title_drop(k, entry, split):
    """Why a title cannot be an item of its split, or None.

    A train title is compared with the labels of the held-out ESCO occupations
    twice: as written (heldout_strings) and with punctuation read as a space,
    so that 'Ice Cream Maker' does not stay as a train title while 'ice-cream
    maker' is a label of a held-out occupation.
    """
    if split is None:
        return "codes in train and held-out"
    if split == TRAIN and (k in heldout_strings() or loose_key(k) in heldout_labels_loose()):
        return "train row would name a held-out title or label"
    if split != TRAIN and not in_eval_pool(entry):
        return "held-out code, title not reported"
    if split != TRAIN and k in labels_of(True):
        return "eval title is a label of a train ESCO occupation"
    if len(entry["codes"]) > MAX_CANDIDATES:
        return "more codes than MAX_CANDIDATES"
    return None


def admit(tally, task, reason):
    """Count a title that is left out, and why; True when it is kept."""
    if reason:
        tally[(task, "left out", reason)] += 1
    return not reason


def code_cap(code):
    return MAX_RESIDUAL_TITLES if residual(code) else MAX_TITLES_PER_CODE


def rank(task, item):
    """The order in which titles take the places under a cap: reported first, then a fixed hash order."""
    return (not item.entry["reported"], pick(f"{task}|cap|{item.key}", 1 << 32), item.key)


def within_caps(tally, task, items, groups, limit):
    """The items kept, in their own order, when each group holds at most limit(group) of them.

    An item takes a place in every one of its groups, best rank first.
    """
    used, kept = Counter(), set()
    for item in sorted(items, key=lambda it: rank(task, it)):
        own = groups(item)
        if all(used[g] < limit(g) for g in own):
            used.update(own)
            kept.add(item.key)
        else:
            tally[(task, "left out", "over the cap")] += 1
    return [item for item in items if item.key in kept]


def note_kept(tally, task, item):
    """Count where an eval row comes from, and the train rows of residual codes."""
    if item.split != TRAIN:
        origin = "reported title" if item.entry["reported"] else "alternate title, code has none reported"
        tally[(task, "eval row from", origin)] += 1
    elif any(residual(c) for c in item.entry["codes"]):
        tally[(task, "kept", "train rows on a residual code")] += 1


def title_items(tally):
    """The titles that may be an item: (listed under one code, listed under 2 to MAX_CANDIDATES codes)."""
    single, multi = [], []
    for k, entry in title_index().items():
        task, items = (T_NORMALISE, single) if len(entry["codes"]) == 1 else (T_CANDIDATES, multi)
        split = onet_split(entry["codes"])
        if admit(tally, task, title_drop(k, entry, split)):
            items.append(Item(k, entry, split))
    return single, multi


def title_row(tally, task, item):
    codes = sorted(item.entry["codes"])
    answer = soc_answer(codes[0]) if task == T_NORMALISE else {"occupations": [soc_answer(c) for c in codes]}
    note_kept(tally, task, item)
    return example(task, LANG, item.split, prompt(task, item.key, item.entry["text"]), answer, codes, SRC_ONET)


def title_rows(tally):
    """us-title-normalise (one code) and us-title-candidates (2 to MAX_CANDIDATES codes), capped per code."""
    out = []
    for task, items in zip((T_NORMALISE, T_CANDIDATES), title_items(tally)):
        kept = within_caps(tally, task, items, lambda item: item.entry["codes"], code_cap)
        out.append([title_row(tally, task, item) for item in kept])
    return out


def to_esco_drop(k, entry, uri):
    """Why a title of a code with one exactMatch cannot map to that ESCO occupation, or None."""
    if len(entry["codes"]) > 1:
        return "title listed under several codes"
    if label_owners(LANG).get(k, set()) - {uri}:
        return "title is a label of another ESCO occupation"
    own, other = label_lengths(entry["text"], uri)
    if not own:
        return "no label of the ESCO occupation stands in the title"
    if own <= other:
        return "as long a label of another ESCO occupation stands in the title"
    return title_drop(k, entry, item_split([uri]))


def to_esco_target(entry):
    """The one exactMatch ESCO occupation of a title's first code, or None when the code has no such target."""
    code = entry["codes"][0]
    if code_class(code) not in SPLITS or len(exact_matches(code)) != 1:
        return None
    return exact_matches(code)[0]


def to_esco_row(tally, item):
    code, uri = item.entry["codes"][0], to_esco_target(item.entry)
    row = esco.occupations(LANG)[uri]
    answer = {"occupation": esco.pref(row), "isco": row["iscoGroup"]}
    note_kept(tally, T_TO_ESCO, item)
    return example(T_TO_ESCO, LANG, item.split, prompt(T_TO_ESCO, item.key, item.entry["text"]), answer,
                   [code, uri], SRC_CROSSWALK)


def to_esco_rows(tally):
    """us-title-to-esco, for train and held-out codes with exactly one exactMatch ESCO occupation."""
    items = []
    for k, entry in title_index().items():
        uri = to_esco_target(entry)
        if uri and admit(tally, T_TO_ESCO, to_esco_drop(k, entry, uri)):
            items.append(Item(k, entry, item_split([uri])))
    kept = within_caps(tally, T_TO_ESCO, items, lambda item: [to_esco_target(item.entry)],
                       lambda uri: MAX_TITLES_PER_ESCO)
    return [to_esco_row(tally, item) for item in kept]


def mask_title(title, description):
    """The description with the occupation's own title replaced by MASK."""
    return re.sub(re.escape(title), MASK, description, flags=re.IGNORECASE)


def usable_codes(tally, task, classes):
    """(code, split) for codes of these classes whose O*NET-SOC title may be shown in that split."""
    for code, (title, _) in onet().items():
        if code_class(code) not in classes:
            continue
        split = onet_split([code])
        if split == TRAIN and key(title) in heldout_strings():
            tally[(task, "left out", "train row would name a held-out title or label")] += 1
        else:
            yield code, split


def described_codes(tally, task):
    """(code, split) for usable codes of every class whose description says what the workers do."""
    for code, split in usable_codes(tally, task, SPLITS + (MIXED, UNMAPPED)):
        if residual(code):
            tally[(task, "left out", "residual code, 'All ... not listed separately.'")] += 1
        else:
            yield code, split


def describe_rows(tally):
    """us-describe-occupation: one row per described code."""
    rows = []
    for code, split in described_codes(tally, T_DESCRIBE):
        title, description = onet()[code]
        rows.append(example(T_DESCRIBE, LANG, split, prompt(T_DESCRIBE, code, title), description, [code],
                            SRC_ONET, assistant=description))
    return rows


def from_description_rows(tally):
    """us-title-from-description: one row per described code, its own title masked in the description."""
    rows = []
    for code, split in described_codes(tally, T_FROM_DESCRIPTION):
        text = mask_title(*onet()[code])
        tally[(T_FROM_DESCRIPTION, "kept", "title masked in the description")] += MASK in text
        rows.append(example(T_FROM_DESCRIPTION, LANG, split, prompt(T_FROM_DESCRIPTION, code, text),
                            soc_answer(code), [code], SRC_ONET))
    return rows


def crosswalk_answer(code):
    """{"esco": [{"occupation", "match"}]} sorted by label, from the code's rows that exist in v1.2.1."""
    occ = esco.occupations(LANG)
    items = sorted((esco.pref(occ[u]).casefold(), esco.pref(occ[u]), m) for u, m in mapped(code))
    return {"esco": [{"occupation": label, "match": match} for _, label, match in items]}


def crosswalk_rows(tally):
    """us-esco-crosswalk, for train and held-out codes with at most MAX_CROSSWALK ESCO occupations."""
    rows = []
    for code, _ in usable_codes(tally, T_CROSSWALK, SPLITS):
        uris = [u for u, _ in mapped(code)]
        if not 0 < len(uris) <= MAX_CROSSWALK:
            tally[(T_CROSSWALK, "left out", "no ESCO occupation row, or more than MAX_CROSSWALK")] += 1
            continue
        rows.append(example(T_CROSSWALK, LANG, item_split(uris), prompt(T_CROSSWALK, code, onet()[code][0]),
                            crosswalk_answer(code), [code] + uris, SRC_CROSSWALK))
    return rows


def build():
    """({task: rows}, tally); tally counts (task, 'left out' | 'eval row from' | 'kept', detail)."""
    tally = Counter()
    single, multi = title_rows(tally)
    tasks = {
        T_NORMALISE: single,
        T_CANDIDATES: multi,
        T_TO_ESCO: to_esco_rows(tally),
        T_DESCRIBE: describe_rows(tally),
        T_FROM_DESCRIPTION: from_description_rows(tally),
        T_CROSSWALK: crosswalk_rows(tally),
    }
    return tasks, tally


def lone(code, match):
    return len([u for u, m in mapped(code) if m == match]) == 1


def lone_close(code):
    """True for a code with no exactMatch and exactly one closeMatch (an alternative that is not built)."""
    return not exact_matches(code) and lone(code, CLOSE)


def exact_only(code):
    """True for a code whose one exactMatch is the only ESCO occupation the crosswalk gives it."""
    return lone(code, EXACT) and len(mapped(code)) == 1


def by_class(test):
    return dict(Counter(code_class(c) for c in onet() if test(c)))


def single_code_titles(test):
    """How many titles listed under one code sit under a train or held-out code that passes `test`."""
    codes = [e["codes"][0] for e in title_index().values() if len(e["codes"]) == 1]
    return sum(code_class(c) in SPLITS and test(c) for c in codes)


def measures():
    """The counts the dataset card reports about the sources and the choices made here."""
    index = title_index()
    links = [(u, m) for rows in crosswalk().values() for u, m in rows]
    return {
        "O*NET-SOC codes by class": by_class(lambda c: True),
        "codes left out as the US name of a held-out ESCO occupation, by class": by_class(twin_codes().__contains__),
        "of which only the closeMatch of one": sum(
            not names_heldout(c, (EXACT,)) and key(onet()[c][0]) not in labels_of(False) for c in twin_codes()),
        "residual codes ('All ... not listed separately.')": sum(residual(c) for c in onet()),
        "held-out codes without a reported title": sum(
            code_class(c) in HELD_OUT and c not in codes_with_reported() for c in onet()),
        "distinct title strings": len(index),
        "title strings under one code": sum(len(e["codes"]) == 1 for e in index.values()),
        "title strings that come from a reported title": sum(bool(e["reported"]) for e in index.values()),
        "codes with one exactMatch, by class": by_class(lambda c: lone(c, EXACT)),
        "their single-code titles (train and held-out codes)": single_code_titles(lambda c: lone(c, EXACT)),
        "of which the exactMatch is the code's only ESCO occupation, by class": by_class(exact_only),
        "their single-code titles": single_code_titles(exact_only),
        "not built: codes with no exactMatch and one closeMatch, by class": by_class(lone_close),
        "not built: their single-code titles (train and held-out codes)": single_code_titles(lone_close),
        "crosswalk rows": len(links),
        "crosswalk rows to an ISCO group": sum(m == ISCO_MATCH for _, m in links),
        "crosswalk rows whose ESCO URI is not in v1.2.1": sum(
            m != ISCO_MATCH and u not in esco.occupations(LANG) for u, m in links),
    }


def print_tables(table, tally, facts):
    print(f"{'task':28}{'split':8}{'lang':6}{'rows':>7}")
    for task, stats in table.items():
        for split in SPLITS:
            for lang, n in stats[split].items():
                print(f"{task:28}{split:8}{lang:6}{n:>7}")
    print("\ntally")
    for (task, kind, detail), n in sorted(tally.items()):
        print(f"{task:28}{kind}: {detail}: {n}")
    print("\nmeasures")
    for name, value in facts.items():
        print(f"{name}: {value}")


def main():
    """Build and write every task; print and return the count table (task -> split -> lang -> rows)."""
    tasks, tally = build()
    table = {task: write_task(task, tasks[task]) for task in TASKS}
    print_tables(table, tally, measures())
    return table


if __name__ == "__main__":
    import argparse
    # no options: --help and a mistyped argument stop here, before anything is read or written
    argparse.ArgumentParser(prog="python3 -m gold.us_titles", description=(__doc__ or "").strip().splitlines()[0]).parse_args()
    main()
