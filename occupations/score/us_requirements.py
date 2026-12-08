"""Scorer of the six US requirement tasks built by gold.us_requirements (English only).

    TASKS      the task ids
    PRIMARY    task -> name of its primary metric
    STRICT     task -> the metric that reads the answer strictly
    LENIENT    task -> the metric that reads it leniently
    annotate   build time: one gold eval row -> its 'score' block
    score      run time, pure: (row with its 'score' block, raw output) -> metrics
    classes    run time, pure: (row, raw output) -> {field: [gold class, read class]}

    contrast_block, add_contrast   build time, pure: the statement lists of other
               rows that us-role-tasks is scored against (the eval builder
               chooses the rows; see add_contrast)
    product_key, option_texts      pure helpers, also for baselines

score() and classes() use only the row and score.text / score.metrics (and
score.us for the title and code credit). The imports of annotate() (lib, gold,
evalset) are made inside it, so this module loads where the source data and
those packages are absent. gold.us_requirements.SCORING sums up the rules.

  us-preparation            {"job_zone": 4} | {"education": "<one line of the list>"}
      The row asks one field and the answer is read from that key. A class is
      read (read_class) from its number, from its description, from the
      description cut before its first ' (', ' - ' or ' or ' when that form
      belongs to one class of the row only, and for a Job Zone from the
      zone's name or either half of it, 'zone 4', 'four'; '1', '1-2', 'one'
      and O*NET's name of Job Zone One are zone 2, which the file merges.
      Two of these forms with a separator between them are read when both
      are of one class ('Job Zone 4: Considerable Preparation Needed', '6.
      Bachelor's Degree'; score.text.as_class).
      class_exact (strict): 1.0 for the gold class. class_lenient: for
      job_zone the same; for education the share of respondents who chose the
      predicted category over the share who chose the gold one, at most 1.0,
      the categories of one level (scale RL: 10 First Professional Degree and
      11 Doctoral Degree) added together when the predicted or the gold class
      is one of them. class_blend (primary): their mean. within_one (job_zone
      rows only): the zone or a neighbouring one, reported, not scored.
      job_zone_exact, education_exact and education_lenient are the same
      numbers on the rows of one field, None on the others.
  us-role-software          {"software": [exactly n names]}
      Names are compared by product_key (HTML entities read, case and
      punctuation set aside, the words 'software', 'system', 'systems' and
      'suite' left out); a product named twice counts once. A predicted name
      whose product_key is that of an over-listed product (the block's
      'over_listed': the names the prompt itself lists) is ignored, neither
      right nor wrong; that test is on product_key only. Precision is against
      EVERY product O*NET lists for the code; recall is capped: any n right
      names are a complete answer; items beyond n are wrong. f1 (strict): a
      name matches by product_key or by an alias made by rule at build time
      (alias_keys): without a leading 'The'; with the acronym in place of the
      expansion it follows ('HTML' for 'Hypertext markup language HTML');
      and without its leading vendor words ('InDesign' for 'Adobe InDesign'),
      or with them, when that form names one listed product of the code.
      f1_key is f1 without the aliases.
      soft_f1 (lenient; soft_precision, soft_recall): word-overlap credit as
      for the other list tasks (score.metrics.soft_prf), over the words of
      product_key; a word of the title or a vendor's name alone earns none
      ('Microsoft' is not 'Microsoft Azure'). f1_blend (primary): the mean of
      f1 and soft_f1. recall_asked: the share of the n gold names that were
      named. over_listed: the share of the names written that were ignored
      (0.0 when none was written).
  us-software-category      {"choice": "<letter>"}
  us-task-choice            {"choice": "<letter>"}
      accuracy (primary, strict and lenient). The answer may be the letter
      (any case, with a bracket), 'option b', 'the answer is b', the full
      text of exactly one option, or the letter followed by its own option's
      text or the beginning of it (read_choice). A letter the row does not
      offer, two answers, a letter with another option's text, null, or a
      sentence are no choice.
  us-occupation-from-tasks  {"occupation": "<O*NET-SOC title>", "soc": "00-0000.00"}
      The label_code of us-title-from-description, by score.us.score_title
      itself: occupation_exact / _concept / _soft, soc_8 .. soc_2, soc_depth,
      strict concept_code, lenient soft_code, primary label_code.
  us-role-tasks             {"tasks": [exactly n statements]}
      tasks_contrast (primary, strict and lenient). Each item written (a
      repeat counts once) is paired with one statement O*NET lists for the
      code, the closest pairs first and each statement used once, and earns
      its chrF against it, the title's words left out, less the mean of its
      best chrF against each of the statement lists of five other rows (the
      block's 'contrast'), divided by one minus that mean and clipped to
      [0, 1]; a statement O*NET lists for the code, as written, is 1.0. The
      row's score is the sum over the first n items divided by max(n, items
      written), so a list that runs on loses. Without contrast lists the
      item's credit is its chrF. tasks_chrf is that chrF without the
      contrast, exact_recall the share of the n gold statements written
      word for word. (The pairing stops one statement written n times in n
      wordings from being paid n times.)

Every task reports parsed and format_clean (score.metrics.finish). An output
that cannot be read scores 0.0 on every metric that applies.

What an answer that copies the prompt earns: the title as a class, a name, an
occupation or a statement, nothing; the over-listed names, nothing (they are
ignored and nothing is left); the format template, nothing; the whole list
of classes or options in one value, nothing. An option's own text IS a
choice, so it earns what picking that option earns.

The 'score' block (annotate). Every block has 'unit' (the O*NET-SOC code the
row is about; in us-task-choice the code whose title is asked, never one of
the five others) and 'tags'; 'input' is the title the prompt names (the
software name in us-software-category), absent in us-occupation-from-tasks,
which gives statements and no title ('text' holds them, as in
us-title-from-description).
  us-preparation            field, scale (None | 'RL' | 'RQ'), gold (class
                            number), classes [{n, text, forms}], shares
                            ({category number as text: hundredths of a
                            percent}, None for job_zone), one_level (the
                            category numbers counted as one level)
  us-role-software          n, listed [{name, key, alias, step}] (every
                            product of the code under the cut, in the order
                            of the answer; step 0 in demand, 1 hot
                            technology, 2 listed for two or more occupations,
                            3 for this one alone), expected (indices of the
                            gold names), over_listed (product keys), vendors
                            (words of the vendors' names)
  us-software-category      occupation, letters, options {letter: forms}
  us-task-choice            letters, options {letter: forms}
  us-occupation-from-tasks  text, occupation {pref, alt, other}, soc
  us-role-tasks             n, statements (every statement O*NET lists for
                            the code, in file order), expected, and
                            'contrast': up to CONTRAST_LISTS lists of
                            statements of other rows. annotate() cannot
                            choose other rows; the eval builder adds the key
                            with add_contrast(rows, order) once the rows of a
                            side are chosen, as it adds 'distractors' to the
                            prose rows.

Tags (annotate): kind, from gold.us_requirements.req_class of the unit:
'seen-occupation' (the code's title and description are in training, its
requirements are not; split eval_b), 'unseen-esco-occupation' (eval_b) or
'unseen-esco-family' (eval_a); group (the SOC major group, two digits); hard;
and
  us-preparation            field 'job_zone' | 'education'; band 'family
                            majority' or 'other class' (hard): is the class
                            the most common one among the train codes of the
                            SOC major group?
  us-role-software          band 'in demand or hot' or 'listed only' (hard):
                            does the gold answer hold a name O*NET marks In
                            Demand or Hot Technology?
  us-software-category      band 'name words point to it' or 'plain': is the
                            right category the one option that shares most
                            word stems with the product's name? own: how
                            many wrong options are categories of the
                            occupation's other software; spelling (below);
                            hard when 'plain' in both
  us-task-choice            same_major: how many of the five wrong statements
                            come from the target's SOC major group ('0' ..
                            '5'); spelling; hard when all five do and the
                            spelling is 'plain'
  the two choice tasks      spelling 'closest is right' or 'plain': is the
                            right option the one spelled most like the input
                            (score.occupations.closest_option, character
                            3-grams, the floor 'echo' of score.baselines)?
  us-occupation-from-tasks  title_word 'yes' | 'no' (hard): does a word of the
                            title stand in the three statements?
  us-role-tasks             band '8 statements' or 'fewer'; always hard
"""
import html
import re
from functools import lru_cache

from . import metrics as M
from . import text as T
from . import us as U
from .occupations import closest_option

T_PREPARATION = "us-preparation"
T_SOFTWARE = "us-role-software"
T_CATEGORY = "us-software-category"
T_CHOICE = "us-task-choice"
T_FROM_TASKS = "us-occupation-from-tasks"
T_TASKS = "us-role-tasks"
TASKS = (T_PREPARATION, T_SOFTWARE, T_CATEGORY, T_CHOICE, T_FROM_TASKS, T_TASKS)
PRIMARY = {
    T_PREPARATION: "class_blend",
    T_SOFTWARE: "f1_blend",
    T_CATEGORY: "accuracy",
    T_CHOICE: "accuracy",
    T_FROM_TASKS: "label_code",
    T_TASKS: "tasks_contrast",
}
STRICT = {
    T_PREPARATION: "class_exact",
    T_SOFTWARE: "f1",
    T_CATEGORY: "accuracy",
    T_CHOICE: "accuracy",
    T_FROM_TASKS: "concept_code",
    T_TASKS: "tasks_contrast",
}
LENIENT = {
    T_PREPARATION: "class_lenient",
    T_SOFTWARE: "soft_f1",
    T_CATEGORY: "accuracy",
    T_CHOICE: "accuracy",
    T_FROM_TASKS: "soft_code",
    T_TASKS: "tasks_contrast",
}

LANG = "en"
JOB_ZONE, EDUCATION = "job_zone", "education"
FIELD_ALIASES = {
    JOB_ZONE: ("zone", "job_zone_number"),
    EDUCATION: ("education_level", "level", "level_of_education", "required_education"),
}
SOFTWARE_ALIASES = ("softwares", "names", "products", "tools", "examples")
TASKS_ALIASES = ("task", "statements", "task_statements", "core_tasks")
CONTRAST_LISTS = 5          # statement lists of other rows a us-role-tasks row is scored against
NEAR_PERCENT = 90           # word Jaccard, in a hundred, from which a statement of another row is the row's own
MAX_ITEM_CHARS = 500        # of one written statement that are compared; O*NET's longest has 332
# Words that do not tell one software product from another spelling of it
# (gold.us_requirements.GENERIC_WORDS; tests hold the two equal).
GENERIC_WORDS = frozenset(("software", "system", "systems", "suite"))
_PRODUCT_WORD = re.compile(r"[\w+#]+")
_LINKS = frozenset("a an and at by for in of on or the to with".split())
_LETTERS = re.compile(r"[^\W\d_]+")

_OPTION_LINE = re.compile(r"^([a-f])\) (.+)$", re.M)
_LEADING_LETTER = re.compile(r"\A\s*\(?([A-Fa-f])\s*[).:\-]\s*(.+)\Z", re.S)
_LETTER_REMARK = re.compile(r"\A\s*\(?([A-Fa-f])\)?\s*[(\[](.+?)[)\]]?\s*[.]?\s*\Z", re.S)
# 'option b', 'the answer is (b)', 'statement b', 'category b', 'letter b'.
_SAID_LETTER = re.compile(
    r"\A\s*(?:the\s+)?(?:correct\s+|right\s+)?(?:answer|option|choice|letter|statement|category)"
    r"\s*(?:is|:|=)?\s*[\"'“(]?([A-Fa-f])[\"'”)]?\s*[.)]?\s*\Z", re.I)
_MIN_START = 12             # folded characters of an option's text that, after its letter, stand for it
_MISSING = object()


# ---------------------------------------------------------------------------
# Small tools
# ---------------------------------------------------------------------------

def user_text(row):
    return row["messages"][0]["content"]


def blend(strict, soft):
    """The mean of the strict and the lenient reading of one answer."""
    return M.mean([strict, soft])


def product_key(name):
    """What two spellings of one software product share: its words, without
    case, punctuation ('+' and '#' kept), HTML entities or GENERIC_WORDS; the
    name itself, casefolded, when nothing else is left. The pure form of
    gold.us_requirements.product_key: the two agree on every name of
    software_skills.csv (tests). '' for anything that is not text."""
    if not isinstance(name, str):
        return ""
    return _product_key(name)


@lru_cache(maxsize=65536)
def _product_key(name):
    found = [w for w in _PRODUCT_WORD.findall(html.unescape(name).casefold()) if w not in GENERIC_WORDS]
    return " ".join(found) or " ".join(name.split()).casefold()


def option_texts(row):
    """{letter: text} of the options a choice row's prompt lists ('a) ...')."""
    return dict(_OPTION_LINE.findall(user_text(row)))


# ---------------------------------------------------------------------------
# us-preparation
# ---------------------------------------------------------------------------

def _field_key(key):
    """A key as score.text.get_field compares it: letters and digits only."""
    return "".join(c for c in str(key).casefold() if c.isalnum())


_FIELD_KEYS = {field: frozenset(_field_key(k) for k in (field,) + names) for field, names in FIELD_ALIASES.items()}
_OTHER_FIELD = {field: frozenset().union(*(keys for other, keys in _FIELD_KEYS.items() if other != field))
                for field in _FIELD_KEYS}


def read_class(row, output):
    """(the class number read from the output or None, status).

    The field the row asks ('job_zone' or 'education', or a near name of it)
    of the JSON object, or the output's only value, read with
    score.text.read_class against the forms the block lists for each class.
    An object that holds only the task's OTHER field ({"education": ...} on
    a Job Zone row) is no answer, whatever its value. Nor is a Python literal
    ({'job_zone': 4}), as on every other JSON task: read as bare text it
    would be the form 'job zone 4'.
    """
    block = row["score"]
    numbers, aliases = [], {}
    for entry in block["classes"]:
        numbers.append(str(entry["n"]))
        for form in entry["forms"]:
            aliases[form] = str(entry["n"])
    field, prompt = block["field"], user_text(row)
    values = T.json_values(output, prompt)
    if not values:
        bare = T.clean_prose(output, prompt).strip()
        if bare.startswith("{") and bare.endswith("}"):
            return None, "none"
    lone = T.lone_value(values)
    if lone is not None and _field_key(next(iter(values[0][0]))) in _OTHER_FIELD[field]:
        return None, values[0][1]                  # the other field of the task: no answer to this row
    found, status = T.read_class(output, field, numbers, aliases, prompt=prompt,
                                 key_aliases=FIELD_ALIASES.get(field, ()))
    if found is None and len(values) == 1:
        bare = values[0][0] if lone is None else lone                         # 4, or {"answer": 4}
        if isinstance(bare, (int, float)) and not isinstance(bare, bool):
            found, status = T.as_class(bare, numbers, aliases), values[0][1]
    return (int(found) if found is not None else None), status


def level_share(block, number):
    """The share of respondents in a category, those of its level added
    (the block's 'one_level') when it is one of them."""
    shares, level = block.get("shares") or {}, list(block.get("one_level") or ())
    if number in level:
        return sum(shares.get(str(n), 0) for n in level)
    return shares.get(str(number), 0)


def class_credit(block, number):
    """(strict, lenient) of one class number as the answer to a
    us-preparation row; (0.0, 0.0) for None."""
    if number is None:
        return 0.0, 0.0
    strict = 1.0 if number == block["gold"] else 0.0
    if block["field"] != EDUCATION or strict:
        return strict, strict
    whole = level_share(block, block["gold"])
    if not whole:
        return strict, strict
    return strict, min(1.0, level_share(block, number) / float(whole))


def score_preparation(row, output):
    block = row["score"]
    number, status = read_class(row, output)
    strict, lenient = class_credit(block, number)
    zone = block["field"] == JOB_ZONE
    near = 1.0 if number is not None and abs(number - block["gold"]) <= 1 else 0.0
    out = {
        "class_exact": strict, "class_lenient": lenient, "class_blend": blend(strict, lenient),
        "within_one": near if zone else None,
        "job_zone_exact": strict if zone else None,
        "education_exact": None if zone else strict,
        "education_lenient": None if zone else lenient,
    }
    return M.finish(out, number is not None, status == "clean")


def class_label(block, number):
    """What the class report calls a class: the number of a Job Zone, the
    description of an education level."""
    if number is None:
        return None
    if block["field"] == JOB_ZONE:
        return str(number)
    return next((entry["text"] for entry in block["classes"] if entry["n"] == number), str(number))


# ---------------------------------------------------------------------------
# us-role-software
# ---------------------------------------------------------------------------

def name_keys(name):
    """The keys of one written name: its product key and, when it opens with
    'the', the key without it."""
    key = product_key(name)
    if not key:
        return []
    return [key, key[4:]] if key.startswith("the ") and len(key) > 4 else [key]


def score_software(row, output):
    block = row["score"]
    n, listed = block["n"], block["listed"]
    obj, status = T.read_object(output, ("software",) + SOFTWARE_ALIASES, list_key="software",
                                prompt=user_text(row))
    written = T.as_list(T.get_field(obj or {}, "software", aliases=SOFTWARE_ALIASES))
    over = frozenset(block.get("over_listed") or ())
    items = [x for x in written if product_key(x) not in over]
    expected = list(block["expected"])
    keys = [["p|" + k for k in name_keys(x)] for x in items]
    forms = [frozenset("p|" + f for f in [c["key"]] + list(c.get("alias") or ())) for c in listed]
    found = M.set_prf(keys, forms, expected=expected, max_items=n, recall_cap=n)
    plain = M.set_prf([k[:1] for k in keys], [frozenset(["p|" + c["key"]]) for c in listed], expected=expected,
                      max_items=n, recall_cap=n)
    title = block.get("input")
    given = M.given_words(title, LANG) | frozenset(block.get("vendors") or ())
    soft = M.soft_prf(found, [M.word_sets(product_key(x), LANG, title) for x in items],
                      [[T.soft_words(f, LANG) for f in [c["key"]] + list(c.get("alias") or ())] for c in listed],
                      recall_cap=found["n_expected"], given=given)
    out = {
        "precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
        "f1_key": plain["f1"],
        "soft_precision": soft["precision"], "soft_recall": soft["recall"], "soft_f1": soft["f1"],
        "f1_blend": blend(found["f1"], soft["f1"]),
        "recall_asked": found["recall_asked"],
        "over_listed": (len(written) - len(items)) / float(len(written)) if written else 0.0,
    }
    return M.finish(out, obj is not None, status == "clean")


# ---------------------------------------------------------------------------
# us-software-category, us-task-choice
# ---------------------------------------------------------------------------

def starts_option(text, forms):
    """True when a text is an option's text or the beginning of it (at least
    _MIN_START folded characters): a long statement written after its
    letter and cut short."""
    folded = T.fold(text, LANG)
    if not folded or not forms:
        return False
    if folded in forms:
        return True
    return len(folded) >= _MIN_START and any(f.startswith(folded) for f in forms)


def read_choice(row, output):
    """(the letter read from the output or None, status), read the way
    score.occupations.read_choice reads title-siblings, for six letters and
    with no 'none' among the answers.

    Accepted: one of the row's letters in the 'choice' field (any case, with
    or without a bracket); 'option b', 'the answer is b', 'statement b'; the
    text of exactly one option in place of its letter; the letter followed
    by its own option's text or the start of it ('f) Consult with product
    development personnel'), or with it in brackets; the same when the
    output is not JSON but only that value, or its only JSON is an object
    with one key of another name ({"answer": "b"}). A letter the row does
    not offer, two answers, a letter with another option's text, JSON null
    or a sentence are no choice.
    """
    block, prompt = row["score"], user_text(row)
    letters = list(block["letters"])
    options = block.get("options") or {}
    limit = 2 * max([len(f) for forms in options.values() for f in forms] + [0]) + 64

    def named(value):
        """The letter one written value names, or None."""
        if not value or len(value) > limit:
            return None
        m = _LETTER_REMARK.match(value)
        if m is not None and m.group(1).lower() in letters:
            letter = m.group(1).lower()
            others = [x for x in letters if x != letter and T.matches_forms(m.group(2), options.get(x), LANG)]
            if others and not T.matches_forms(m.group(2), options.get(letter), LANG):
                return None                        # a letter with another option's text
        found = T.as_class(value, letters)
        if found is not None:
            return found
        m = _SAID_LETTER.match(value)
        if m is not None and m.group(1).lower() in letters:
            return m.group(1).lower()
        by_text = [x for x in letters if T.matches_forms(value, options.get(x), LANG)]
        if len(by_text) == 1:
            return by_text[0]
        m = _LEADING_LETTER.match(value)
        if m is not None and m.group(1).lower() in letters:
            letter = m.group(1).lower()
            if starts_option(m.group(2), options.get(letter)):
                return letter
        return None

    obj, status = T.read_object(output, ("choice",), prompt=prompt)
    if obj is not None:
        raw = T.get_field(obj, "choice", default=_MISSING)
        return (None if raw is _MISSING or raw is None else named(T.as_text(raw))), status
    values = T.json_values(output, prompt)
    if len(values) == 1 and isinstance(values[0][0], str):
        return named(values[0][0]), values[0][1]
    lone = T.lone_value(values)
    if isinstance(lone, str):
        return named(lone), values[0][1]              # {"answer": "b"}
    if values:
        return None, status
    found = named(T.clean_prose(output, prompt)) or named(T.bare_field(output, "choice"))
    return found, ("repaired" if found is not None else "none")


def score_choice(row, output):
    choice, status = read_choice(row, output)
    out = {"accuracy": M.correct(choice, row["answer"]["choice"])}
    return M.finish(out, choice is not None, status == "clean")


# ---------------------------------------------------------------------------
# us-role-tasks
# ---------------------------------------------------------------------------

@lru_cache(maxsize=65536)
def _apart(text, title):
    """A reference statement without the words of the row's title."""
    return M.without_given(text, title, LANG)


def best_chrf(text, references):
    """The best chrF of a text against any of the references; 0.0 with none."""
    best = 0.0
    for reference in references:
        found = M.chrf(text, reference)
        if found > best:
            best = found
    return best


def paired(texts, own, taken=()):
    """For each text the chrF it is paired with: every text gets ONE statement
    of `own` and every statement one text, the closest pairs first (ties in
    the order written). So a statement written twice in two wordings is
    paid once; its second copy is left with what no other text took. An
    empty text is paired with nothing (0.0). `taken` holds the indices of
    the statements already given away."""
    pairs = []
    for i, text in enumerate(texts):
        if text:
            pairs += [(-M.chrf(text, reference), i, j) for j, reference in enumerate(own) if j not in taken]
    pairs.sort()
    out, done, used = [0.0] * len(texts), set(), set()
    for negative, i, j in pairs:
        if i in done or j in used:
            continue
        done.add(i)
        used.add(j)
        out[i] = -negative
    return out


def contrast_credit(mine, text, others):
    """What a written statement earns for a chrF of `mine` against the
    statement of the code it is paired with: `mine` less the mean of its
    best chrF against each list of `others`, over one minus that mean,
    clipped to [0, 1]; `mine` itself without other lists."""
    lists = [found for found in others if found]
    if not lists or not text:
        return mine
    base = sum(best_chrf(text, found) for found in lists) / len(lists)
    if base >= 1.0:
        return 0.0
    return min(1.0, max(0.0, (mine - base) / (1.0 - base)))


def score_tasks(row, output):
    block = row["score"]
    n, statements, title = block["n"], block["statements"], block.get("input") or ""
    obj, status = T.read_object(output, ("tasks",) + TASKS_ALIASES, list_key="tasks", prompt=user_text(row))
    written = T.as_list(T.get_field(obj or {}, "tasks", aliases=TASKS_ALIASES))
    items, seen = [], set()
    for x in written:
        x = x[:MAX_ITEM_CHARS]
        key = T.fold(x, LANG)
        if key and key in seen:
            continue                               # a repeat counts once
        seen.add(key)
        items.append((x, key))                     # an unreadable item has no key: each one counts
    listed = {}
    for j, statement in enumerate(statements):
        listed.setdefault(T.fold(statement, LANG), j)
    counted = items[:n]
    # A statement O*NET lists for the code, as written, is that statement.
    exact = {i: listed[key] for i, (_, key) in enumerate(counted) if key in listed}
    texts = ["" if i in exact or not key else M.without_given(x, title, LANG, may_be_empty=True)
             for i, (x, key) in enumerate(counted)]
    own = [_apart(statement, title) for statement in statements]
    others = [[_apart(statement, title) for statement in found if isinstance(statement, str)]
              for found in (block.get("contrast") or ())[:CONTRAST_LISTS]]
    credit = chrf = 0.0
    for i, mine in enumerate(paired(texts, own, frozenset(exact.values()))):
        if i in exact:
            credit += 1.0
            chrf += 1.0
        else:
            credit += contrast_credit(mine, texts[i], others)
            chrf += mine
    room = float(max(n, len(items)))
    named = {key for _, key in counted}
    gold = [T.fold(statements[i], LANG) for i in block["expected"]]
    out = {
        "tasks_contrast": credit / room if room else 0.0,
        "tasks_chrf": chrf / room if room else 0.0,
        "exact_recall": sum(1.0 for g in gold if g in named) / len(gold) if gold else None,
    }
    return M.finish(out, obj is not None, status == "clean")


def statement_words(text):
    """The words of a statement as the gold builder's rule S1 reads them:
    letters only, case set aside."""
    return frozenset(w.casefold() for w in _LETTERS.findall(text))


def nearly(a, b):
    """True for two word sets that are one text by the builder's rule S1
    (gold.us_requirements.near): a Jaccard index of NEAR_PERCENT in a hundred
    or more."""
    return bool(a | b) and 100 * len(a & b) >= NEAR_PERCENT * len(a | b)


def contrast_block(statements, other_lists, limit=CONTRAST_LISTS):
    """The value of a us-role-tasks block's 'contrast' key: the first `limit`
    of `other_lists` (the 'statements' of other rows' blocks, in the order
    the eval builder ranks those rows), each without the statements that are
    the row's own (`statements`) as written or nearly so (nearly): O*NET
    lists some statements for several codes, and a right statement must not
    count against itself. A list with nothing left is passed over. Pure."""
    own = [s for s in statements if isinstance(s, str)]
    folded = {T.fold(s, LANG) for s in own}
    words = [statement_words(s) for s in own]
    out = []
    for found in other_lists:
        kept = [s for s in found if isinstance(s, str) and T.fold(s, LANG) not in folded
                and not any(nearly(statement_words(s), mine) for mine in words)]
        if kept:
            out.append(kept)
        if len(out) == limit:
            break
    return out


def add_contrast(rows, order):
    """Give every us-role-tasks row of `rows` (annotated rows of one side,
    dev or test) its 'contrast' lists: the statements of the rows about
    other codes, those rows taken in ascending order(row, other) (a hash of
    the two ids in evalset.build), through contrast_block. Rows of other
    tasks are left alone. A row with no other row gets no key and is then
    scored by plain best chrF."""
    pool = [r for r in rows if r["task"] == T_TASKS]
    for r in pool:
        others = [o for o in pool if o["score"]["unit"] != r["score"]["unit"]]
        others.sort(key=lambda o: order(r, o))
        found = contrast_block(r["score"]["statements"], (o["score"]["statements"] for o in others))
        if found:
            r["score"]["contrast"] = found


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

SCORERS = {
    T_PREPARATION: score_preparation,
    T_SOFTWARE: score_software,
    T_CATEGORY: score_choice,
    T_CHOICE: score_choice,
    T_FROM_TASKS: U.score_title,
    T_TASKS: score_tasks,
}


def score(row, output):
    """The metrics of one row for one raw output: {name: float in [0, 1] or
    None when the metric does not apply to the row}. Always has 'parsed',
    'format_clean' and the task's primary, strict and lenient metrics. Never
    raises on an output."""
    return SCORERS[row["task"]](row, output if isinstance(output, str) else "")


def classes(row, output):
    """{field: [gold class, class read from the output or None]} for the
    class fields of the row's task: 'job_zone' or 'education' in
    us-preparation, 'choice' in the two choice tasks; {} for the others."""
    task = row["task"]
    output = output if isinstance(output, str) else ""
    if task == T_PREPARATION:
        block = row["score"]
        return {block["field"]: [class_label(block, block["gold"]), class_label(block, read_class(row, output)[0])]}
    if task in (T_CATEGORY, T_CHOICE):
        return {"choice": [row["answer"]["choice"], read_choice(row, output)[0]]}
    return {}


# ---------------------------------------------------------------------------
# annotate (build time)
# ---------------------------------------------------------------------------

_CACHE = {}
ROW_KEYS = ("id", "task", "lang", "split", "messages", "concepts", "source", "answer")
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
CUTS = (" (", " - ", " or ")
ZONE_ONE = "Little or No Preparation Needed"       # O*NET's name of Job Zone One, which the file merges into 1-2


def built_items(G):
    """row id -> the gold builder's Item of every eval row of the six tasks."""
    if "items" not in _CACHE:
        items, _ = G.build_items()
        _CACHE["all"] = items
        _CACHE["items"] = {it.row["id"]: it for found in items.values() for it in found if it.kind != G.TRAIN}
    return _CACHE["items"]


def item_of(G, row):
    """The builder's Item of a row; ValueError when the row is not one the
    builder makes from the source files as they are."""
    it = built_items(G).get(row.get("id"))
    if it is None or any(it.row[k] != row.get(k) for k in ROW_KEYS):
        raise ValueError("%s %s: not a row gold.us_requirements builds" % (row.get("task"), row.get("id")))
    return it


def class_key(form):
    """How score.text.as_class compares a class: letters and digits only."""
    return "".join(c for c in str(form).casefold() if c.isalnum())


def unique_forms(classes):
    """The classes with every form left out that, as as_class compares it,
    belongs to two of them."""
    owners = {}
    for entry in classes:
        for form in entry["forms"]:
            owners.setdefault(class_key(form), set()).add(entry["n"])
    out = []
    for entry in classes:
        forms = list(dict.fromkeys(f for f in entry["forms"] if class_key(f) and len(owners[class_key(f)]) == 1))
        out.append({"n": entry["n"], "text": entry["text"], "forms": forms})
    return out


def zone_forms(zone, name):
    """The forms accepted for a Job Zone: its number, its name as
    job_zone_reference.csv writes it ('Job Zone Four: Considerable
    Preparation Needed'), either side of the colon, the prompt's line, 'zone
    4', 'four'. Zone 2 is O*NET's zones one and two together: '1', 'one',
    '1-2' and the names of both are read as it."""
    head, _, tail = name.partition(": ")
    forms = [str(zone), name, "%d = %s" % (zone, name), head, tail]
    if tail.endswith(" Needed"):
        forms.append(tail[:-len(" Needed")])
    for number in ((1, 2) if zone == 2 else (zone,)):
        for word in (str(number), NUMBER_WORDS[number]):
            forms += [word, "zone " + word, "job zone " + word]
    if zone == 2:
        for joined in ("1-2", "1 or 2", "1 to 2", "one or two", "one to two", "1 and 2", "one and two"):
            forms += [joined, "zone " + joined, "job zone " + joined, "zones " + joined, "job zones " + joined]
        first, sep, rest = tail.partition(" to ")
        if sep:                                         # 'Very Little to Some Preparation Needed'
            words = rest.split(" ", 1)
            forms += [rest, first + " " + words[1] if len(words) > 1 else first]
        forms += [ZONE_ONE, ZONE_ONE[:-len(" Needed")]]
    return forms


def level_forms(number, text):
    """The forms accepted for an education level: its description, the
    description cut before its first ' (', ' - ' or ' or ', its number."""
    forms = [text]
    for cut in CUTS:
        if cut in text:
            forms.append(text.split(cut)[0])
    return forms + [str(number)]


def family_majority(G):
    """({(field, SOC major group): class}, {field: class}): the most common
    class of the train codes of a group, and of all train codes."""
    if "majority" not in _CACHE:
        built_items(G)
        groups, every = {}, {}
        for it in _CACHE["all"][T_PREPARATION]:
            if it.kind == G.TRAIN:
                groups.setdefault((it.facts["field"], it.code[:2]), []).append(it.facts["gold"])
                every.setdefault(it.facts["field"], []).append(it.facts["gold"])
        _CACHE["majority"] = ({k: G.mode(v) for k, v in groups.items()}, {k: G.mode(v) for k, v in every.items()})
    return _CACHE["majority"]


def annotate_preparation(row, it, S, G, prompt, tags):
    facts = it.facts
    field, number, scale = facts["field"], facts["gold"], facts["scale"]
    if G.class_lines(field, scale) not in S.user_text(row):
        raise ValueError("us-preparation %s: the prompt does not list the classes" % row["id"])
    if field == JOB_ZONE:
        names = G.zone_names()
        classes = [{"n": n, "text": name, "forms": zone_forms(n, name)} for n, name in sorted(names.items())]
        answer = number
    else:
        names = G.category_names()[scale]
        classes = [{"n": n, "text": text, "forms": level_forms(n, text)} for n, text in sorted(names.items())]
        answer = names[number]
    if row["answer"] != {field: answer}:
        raise ValueError("us-preparation %s: the answer is not the class of the source" % row["id"])
    by_group, every = family_majority(G)
    guess = by_group.get((field, it.code[:2]), every.get(field))
    tags.update(field=field, band="family majority" if guess == number else "other class",
                hard=S.yes(guess != number))
    return {
        "input": G.title(it.code), "unit": it.code, "field": field, "scale": scale, "gold": number,
        "classes": unique_forms(classes),
        "shares": None if facts["shares"] is None else {str(n): share for n, share in sorted(facts["shares"].items())},
        "one_level": list(G.ONE_LEVEL.get(scale, ())),
    }


def name_words(name):
    """The words of a software name as written, without a leading 'The'."""
    words = _PRODUCT_WORD.findall(html.unescape(name))
    return words[1:] if len(words) > 1 and words[0].casefold() == "the" else words


def content(words):
    return [w for w in words if w.casefold() not in GENERIC_WORDS]


def proper(word):
    """True for a word written as a name: with a capital or a digit."""
    return any(c.isupper() or c.isdigit() for c in word)


def letters_of(word):
    return "".join(c for c in word if c.isalnum()).casefold()


def is_subsequence(short, long):
    rest = iter(long)
    return all(c in rest for c in short)


def acronym_spans(words):
    """[(start, at)]: words[at] is an acronym (capitals, two characters or
    more) that follows its expansion words[start:at]. The expansion is the
    shortest run of words in front of it whose initials, linking words left
    out, spell it ('Structured query language SQL'); or, from the third word
    on, the whole of what stands in front when the acronym's letters are
    found there in order and its first letter opens the name ('Hypertext
    markup language HTML', 'Extensible markup language XML')."""
    out = []
    for at, word in enumerate(words):
        if at == 0 or len(word) < 2 or word != word.upper() or not any(c.isalpha() for c in word):
            continue
        acronym = letters_of(word)
        start = None
        for first in range(at - 1, -1, -1):
            initials = "".join(letters_of(w)[:1] for w in words[first:at] if w.casefold() not in _LINKS)
            if initials == acronym:
                start = first
                break
        if start is None and at >= 2 and acronym[:1] in letters_of(words[0])[:2] \
                and is_subsequence(acronym, "".join(letters_of(w) for w in words[:at])):
            start = 0
        if start is not None:
            out.append((start, at))
    return out


def continuations(G):
    """Leading words of a software name (casefolded, GENERIC_WORDS left out)
    -> the words that follow them in some name of software_skills.csv, as
    long as every word so far is written as a name (proper)."""
    if "continuations" not in _CACHE:
        out = {}
        for name in G.listers():
            words = content(name_words(name))
            for at in range(1, len(words)):
                if not all(proper(w) for w in words[:at + 1]):
                    break
                out.setdefault(tuple(w.casefold() for w in words[:at]), set()).add(words[at].casefold())
        _CACHE["continuations"] = out
    return _CACHE["continuations"]


def vendor_cuts(G, words):
    """The places where the leading words of a name (GENERIC_WORDS left out)
    are a vendor's: every word up to and including the next one is written
    as a name, and software_skills.csv has names that open with those words
    and go on in at least two different ways ('Microsoft' Excel, Word ...;
    'Thomson Reuters' Elite, Westlaw ...)."""
    table = continuations(G)
    return [at for at in range(1, len(words))
            if len(table.get(tuple(w.casefold() for w in words[:at]), ())) >= 2
            and all(proper(w) for w in words[:at + 1])]


def name_variants(G, name):
    """({alias keys}, {vendor words}) of one O*NET software name, made by
    rule: the name without a leading 'The'; with each acronym in place of
    the expansion it follows; and each of those without its leading vendor
    words (at every place vendor_cuts finds; the vendor words kept are those
    of the first). The name's own product key is not among the aliases."""
    whole = name_words(name)
    lists = [whole]
    for start, at in acronym_spans(whole):
        lists.append(whole[:start] + whole[at:])
    keys, vendors = set(), set()
    for words in lists:
        keys.add(product_key(" ".join(words)))
        kept = content(words)
        cuts = vendor_cuts(G, kept)
        for at in cuts:
            keys.add(product_key(" ".join(kept[at:])))
        if cuts:                                        # the shortest of them is the vendor's own name
            vendors.update(T.soft_words(" ".join(kept[:cuts[0]]), LANG))
    keys.discard("")
    keys.discard(product_key(name))
    return keys, vendors


def file_aliases(G):
    """({product key: alias keys}, {alias key: product keys}, {product key:
    vendor words}) over every name of software_skills.csv.

    A form that the rules make from several products of the file names none
    of them, unless they are spellings of one another (the key of one is a
    rule-made form of the other: 'Estima RATS' and 'Estima Regression
    Analysis of Time Series RATS' both give 'rats'): 'server' is the tail
    of three unrelated names, 'java' of Oracle's and of Sun's, and 'HMS'
    follows two different expansions, so none of them is an alias of
    anything. Nor is a form that is O*NET's own name of a kind of
    software (a product key that is not name_like: 'Statistics software'
    is not 'IBM SPSS Statistics')."""
    if "aliases" not in _CACHE:
        made, makers, vendors = {}, {}, {}
        for name in sorted(G.listers()):
            key = G.product_key(name)
            if product_key(name) != key:
                raise ValueError("product_key of score.us_requirements and of gold.us_requirements differ on %r"
                                 % name)
            found, words = name_variants(G, name)
            made.setdefault(key, set()).update(found)
            vendors.setdefault(key, set()).update(words)
            for alias in found:
                makers.setdefault(alias, set()).add(key)

        def one_product(alias):
            named = sorted(makers[alias] | ({alias} if alias in made else set()))
            return all(a in made[b] or b in made[a] for i, a in enumerate(named) for b in named[i + 1:])

        kept = {alias for alias in makers if one_product(alias) and (alias not in made or name_like(G, alias))}
        forward = {key: found & kept for key, found in made.items()}
        backward = {alias: keys for alias, keys in makers.items() if alias in kept}
        _CACHE["aliases"] = (forward, backward, vendors)
    return _CACHE["aliases"]


def name_like(G, key):
    """True for a product O*NET writes as a name and nothing else: a
    spelling of it has no GENERIC_WORDS and only words written as names
    ('Bing', 'Active Directory'; not 'Calendar software'), and its key has
    three characters or more (not 'C', which 'Objective C' would claim)."""
    if len(key) < 3:
        return False
    for name in G.spellings().get(key, ()):
        words = name_words(name)
        if words and content(words) == words and all(proper(w) for w in words):
            return True
    return False


def alias_keys(G, keys):
    """[sorted alias keys] for the listed products of one code (`keys`, their
    product keys in order). An alias of a product is a rule-made form of one
    of its names (name_variants) or, for a product written as a name
    (name_like), the product key of a name of the file that has this
    product's key among ITS rule-made forms (the name with its vendor words
    or its expansion: 'Microsoft Bing' for 'Bing'). Left out: the key of an
    over-listed product, the key of another listed product of the code, and
    an alias two listed products of the code share: an alias must name one
    listed product of the code."""
    forward, backward, _ = file_aliases(G)
    over = G.over_listed_products()
    found = [(set(forward.get(key, ())) | (set(backward.get(key, ())) if name_like(G, key) else set()))
             - {key} - over for key in keys]
    owners = {}
    for i, aliases in enumerate(found):
        for alias in aliases:
            owners.setdefault(alias, set()).add(i)
    own = set(keys)
    return [sorted(a for a in aliases if a not in own and len(owners[a]) == 1) for aliases in found]


def annotate_software(row, it, S, G, prompt, tags):
    code, n = it.code, it.facts["n"]
    ordered = G.software_order(code)
    names = [name for _, _, name in ordered]
    if names[:n] != row["answer"]["software"] or len(row["answer"]["software"]) != n:
        raise ValueError("us-role-software %s: the answer is not the first n names of the code" % row["id"])
    keys = [G.product_key(name) for name in names]
    aliases = alias_keys(G, keys)
    vendors = set()
    for key in keys:
        vendors |= file_aliases(G)[2].get(key, set())
    marked = any(step <= 1 for step, _, _ in ordered[:n])
    tags.update(band="in demand or hot" if marked else "listed only", hard=S.yes(not marked))
    return {
        "input": G.title(code), "unit": code, "n": n,
        "listed": [{"name": name, "key": key, "alias": alias, "step": step}
                   for (step, _, name), key, alias in zip(ordered, keys, aliases)],
        "expected": list(range(n)),
        "over_listed": sorted(G.over_listed_products()),
        "vendors": sorted(vendors),
    }


def option_forms(texts, short=None):
    """{letter: accepted forms} of a row's options, in the prompt's order.
    `short` gives a second wording per text (a category without its last
    word 'software'); it is accepted when it belongs to one option only."""
    letters = "abcdefghijklmnopqrstuvwxyz"[:len(texts)]
    forms = {x: set(T.accept_forms(text, LANG)) for x, text in zip(letters, texts)}
    if short is not None:
        extra = {x: set(T.accept_forms(short(text), LANG)) for x, text in zip(letters, texts)}
        for x in letters:
            forms[x] |= {f for f in extra[x] if not any(f in forms[y] | extra[y] for y in letters if y != x)}
    return {x: sorted(forms[x]) for x in letters}


def checked_options(row, texts):
    """The options, checked: ValueError unless the prompt lists exactly
    these, in this order, and the answer is one of their letters."""
    shown = option_texts(row)
    letters = sorted(shown)
    if [shown[x] for x in letters] != list(texts) or row["answer"]["choice"] not in letters:
        raise ValueError("%s %s: the prompt's options are not the builder's" % (row["task"], row["id"]))
    return letters


def without_software(text):
    words = text.split()
    return " ".join(words[:-1]) if len(words) > 1 and words[-1].casefold() == "software" else text


def spelling_tag(row, name, options):
    """'closest is right' when the option spelled most like `name` is the
    answer (a rule that knows nothing of occupations or software)."""
    return "closest is right" if closest_option(name, options, LANG) == row["answer"]["choice"] else "plain"


def annotate_category(row, it, S, G, prompt, tags):
    facts = it.facts
    texts, name = facts["options"], facts["name"]
    letters = checked_options(row, texts)
    shared = [len(G.text_stems(option) & G.text_stems(name)) for option in texts]
    best = [i for i, s in enumerate(shared) if s == max(shared)]
    points = max(shared) > 0 and best == [texts.index(facts["right"])]
    options = option_forms(texts, without_software)
    spelling = spelling_tag(row, name, options)
    tags.update(band="name words point to it" if points else "plain", spelling=spelling,
                hard=S.yes(not points and spelling == "plain"), own=str(facts["own"]))
    return {"input": name, "unit": it.code, "occupation": G.title(it.code), "letters": letters, "options": options}


def annotate_choice(row, it, S, G, prompt, tags):
    facts = it.facts
    letters = checked_options(row, facts["options"])
    options = option_forms(facts["options"])
    spelling = spelling_tag(row, G.title(it.code), options)
    tags.update(same_major=str(facts["same_major"]), spelling=spelling,
                hard=S.yes(facts["same_major"] == G.OPTIONS - 1 and spelling == "plain"))
    return {"input": G.title(it.code), "unit": it.code, "letters": letters, "options": options}


def annotate_from_tasks(row, it, S, G, prompt, tags):
    from gold import us_titles
    code = it.code
    if row["answer"] != G.soc_answer(code):
        raise ValueError("us-occupation-from-tasks %s: the answer is not the code's title" % row["id"])
    text = "\n".join("- " + t for t in it.facts["texts"])
    word = bool(it.facts["title_word"])
    tags.update(title_word=S.yes(word), hard=S.yes(not word))
    return {"unit": code, "text": S.shown(row, text),
            "occupation": U.code_target(S, us_titles, code, prompt), "soc": code}


def annotate_tasks(row, it, S, G, prompt, tags):
    code, n = it.code, it.facts["n"]
    statements = list(dict.fromkeys(st.text for st in G.statements()[code]))
    answer = row["answer"]["tasks"]
    if len(answer) != n or any(text not in statements for text in answer):
        raise ValueError("us-role-tasks %s: the answer is not n statements of the code" % row["id"])
    tags.update(band="%d statements" % n if n == G.MAX_TASKS else "fewer", hard="yes")
    return {"input": G.title(code), "unit": code, "n": n, "statements": statements,
            "expected": [statements.index(text) for text in answer]}


ANNOTATORS = {
    T_PREPARATION: annotate_preparation,
    T_SOFTWARE: annotate_software,
    T_CATEGORY: annotate_category,
    T_CHOICE: annotate_choice,
    T_FROM_TASKS: annotate_from_tasks,
    T_TASKS: annotate_tasks,
}


def annotate(row):
    """The 'score' block of one gold eval row: everything score() needs
    beyond the row itself, 'input', 'unit' and 'tags' (see the module text).
    Reads O*NET through gold.us_requirements, finds the builder's own record
    of the row and checks the row against it; ValueError for a row the
    builder does not make. The block of a us-role-tasks row still lacks
    'contrast' (add_contrast)."""
    from evalset import sources as S
    from gold import us_requirements as G
    it = item_of(G, row)
    kind = G.kind_of(it.code)
    if (kind == G.KINDS[G.EVAL_A]) != (row["split"] == G.EVAL_A):
        raise ValueError("%s %s: split %s does not fit its code" % (row["task"], row["id"], row["split"]))
    tags = {"kind": kind, "group": it.code[:2]}
    prompt = S.padded(S.user_text(row), LANG)
    block = ANNOTATORS[row["task"]](row, it, S, G, prompt, tags)
    block["tags"] = tags
    return block
