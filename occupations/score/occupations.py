"""Scorer of the seven occupation tasks built by gold.occupations.

    TASKS      the task ids
    PRIMARY    task -> name of its primary metric
    STRICT     task -> the metric that reads the answer strictly
    LENIENT    task -> the metric that reads it leniently
    annotate   build time: one gold eval row -> its 'score' block
    score      run time, pure: (row with its 'score' block, raw output) -> metrics
    classes    run time, pure: (row, raw output) -> {field: [gold class, read class]}

score() and classes() use only the row and score.text / score.metrics. The
imports of annotate() (lib, gold, evalset) are made inside it, so this module
loads where the source data and those packages are absent.

Reading. The answer is the last JSON value of the asked shape in the output
that is not a copy of the prompt's own format template; a copy of the whole
question in front of it is set aside (score.text.read_object).

Three credits for a label (score.metrics.label_credit), after folding
(score.text.fold) and with either half of a 'masculine/feminine' pair read
as the label:
  exact    a form of ESCO's preferred label.
  concept  a form of any label ESCO lists for that concept in that language,
           an article, a plural or a spelling variant apart; never a label
           written in the prompt, its plural or its other gender, nor one
           that is another concept's preferred label (evalset.sources).
  soft     partial credit for a label in other words: the best word-set F1
           with any accepted form, over content words; 0 when the shared
           words are all words of the input title, and 0 for the preferred
           label of another occupation that shares half its words or more
           with an accepted label (the target's 'other' keys): that is
           another occupation, not this one in other words.
The strict reading of a task uses 'concept', the lenient one 'soft', and the
primary is the mean of the two: full credit for a label the source lists,
half the word overlap for one it does not.

ISCO-08 codes are compared by prefix: isco_4 (unit group) down to isco_1
(major group), and isco_depth is their mean, so a right minor group with a
wrong last digit is 0.75. A code may be followed by its title.

  title-normalise         {occupation, english, isco, isco_title}
      occupation_exact / _concept / _soft; english_* (None in English rows,
      where the field repeats 'occupation'); isco_*; isco_title_exact and
      isco_title_f1 (the group's name, word overlap).
      strict concept_code = mean(label concept, isco_depth), the label being
      the mean of occupation and, in es and pt, english; lenient soft_code
      the same with soft; primary label_code = their mean.
  title-candidates        {occupations: [{occupation, english, isco}]}
      The list as a set of concepts: precision, recall, f1 (strict), f1_exact
      with preferred labels only, soft_f1 (lenient: score.metrics.soft_prf)
      and f1_blend (primary: the mean of f1 and soft_f1). A record names a
      candidate by its 'english' or its 'occupation' value. isco_4 is the
      share of the gold candidates that were named with the right unit group.
  title-pivot             {es, pt} for an English title, {english} otherwise
      <field>_exact, _concept and _soft; strict concept, lenient
      concept_soft (means over the fields the row asks for); primary label =
      their mean. Where one field is asked, a lone label is read as it.
  title-from-description  {occupation, isco}
      as title-normalise without the English field.
  describe-occupation     prose
      chrf_contrast (primary, strict and lenient): chrF against the ESCO
      description less the mean chrF against five descriptions of other
      occupations, rescaled so the description itself is 1.0, the words of
      the title left out of the comparison (score.metrics.chrf_contrast).
      chrf, token_f1 and rouge_l are reported beside it. No model can know
      the wording, so this measures closeness, never equality.
  occupation-hierarchy    {broader, isco_path: [{code, title} x 4]}
      broader (the right broader occupation by any accepted label, or a null
      SAID where ESCO has none: an absent key is not a null), broader_exact,
      broader_soft, broader_named (on the rows that have a broader occupation
      only) and broader_null (on the others); isco_* read from the path,
      which may also be a list of codes, a string of codes or an object
      keyed by level; titles_exact and titles_f1 (the four group names).
      strict hierarchy_strict = mean(broader, isco_depth), lenient
      hierarchy_soft = mean(broader_soft, isco_depth), primary hierarchy =
      their mean. Whether ESCO puts an occupation straight under its unit
      group is ESCO's structure more than knowledge: read isco_depth and
      broader_named beside the primary.
  title-siblings          {choice}
      accuracy (primary, strict and lenient). The answer may be the letter,
      the option's label, 'option b', or 'none' in several wordings (JSON
      null is read as 'none').

Every task also reports parsed (the output could be read in the asked shape;
for title-siblings, an allowed choice could be read) and format_clean (the
output was exactly the asked JSON, or for prose exactly the text, with
nothing around it). An output that cannot be read scores 0.0 on every metric
that applies to the row.

Tags (annotate): kind ('unseen-family' for a held-out ISCO-08 minor group,
'unseen-occupation' for a held-out ESCO subtree), group (the ISCO-08 minor
group), band and hard. A row is hard when the words of the prompt do not give
the answer away:
  title-normalise         band 'plain' (hard) or 'near copy' of the preferred
                          label (gold.occupations.is_near_copy)
  title-candidates        hard when the title is the preferred label of none
                          of the candidates
  title-pivot             band 'other label' (hard) or 'preferred label': is
                          the input the occupation's preferred label?
  title-from-description  hard when no long word of the preferred label is
                          left in the masked description
  describe-occupation     band '2-4 sentences' (hard) or 'one sentence'
  occupation-hierarchy    band 'has broader' (hard) or 'top level'
  title-siblings          band 'plain' or 'word overlap right': a rule
                          that picks the option sharing most words with the
                          title gets it right; spelling 'closest is right'
                          or 'plain': the option spelled most like the title
                          (closest_option) is the answer; hard when neither
                          rule gives it
"""
import re

from . import metrics as M
from . import text as T

TASKS = (
    "title-normalise",
    "title-candidates",
    "title-pivot",
    "title-from-description",
    "describe-occupation",
    "occupation-hierarchy",
    "title-siblings",
)
PRIMARY = {
    "title-normalise": "label_code",
    "title-candidates": "f1_blend",
    "title-pivot": "label",
    "title-from-description": "label_code",
    "describe-occupation": "chrf_contrast",
    "occupation-hierarchy": "hierarchy",
    "title-siblings": "accuracy",
}
STRICT = {
    "title-normalise": "concept_code",
    "title-candidates": "f1",
    "title-pivot": "concept",
    "title-from-description": "concept_code",
    "describe-occupation": "chrf_contrast",
    "occupation-hierarchy": "hierarchy_strict",
    "title-siblings": "accuracy",
}
LENIENT = {
    "title-normalise": "soft_code",
    "title-candidates": "soft_f1",
    "title-pivot": "concept_soft",
    "title-from-description": "soft_code",
    "describe-occupation": "chrf_contrast",
    "occupation-hierarchy": "hierarchy_soft",
    "title-siblings": "accuracy",
}

PIVOT_ALIASES = {
    "es": ("spanish", "español", "espanol", "castellano"),
    "pt": ("portuguese", "português", "portugues"),
    "english": ("en", "inglés", "ingles", "inglês"),
}
PIVOT_LANG = {"es": "es", "pt": "pt", "english": "en"}
NULL_WORDS = frozenset(("", "null", "none", "n a", "na", "nil", "ninguno", "ninguna", "nenhum", "nenhuma"))
NONE = "none"
NONE_ALIASES = {"null": NONE, "ninguna": NONE, "ninguno": NONE, "nenhuma": NONE, "nenhum": NONE,
                "none of the above": NONE, "none of them": NONE, "none of these": NONE,
                "none of the options": NONE, "n/a": NONE, "ninguna de las anteriores": NONE,
                "ninguno de los anteriores": NONE, "ninguna de las opciones": NONE,
                "nenhuma das anteriores": NONE, "nenhum dos anteriores": NONE, "nenhuma delas": NONE,
                "nenhuma das opções": NONE}
_OPTION_LINE = re.compile(r"^([a-e])\) (.+)$", re.M)
_LEADING_LETTER = re.compile(r"\A\s*\(?([A-Ea-e])\s*[).:\-]\s*(.+)\Z", re.S)
_LETTER_REMARK = re.compile(r"\A\s*\(?([A-Ea-e])\)?\s*[(\[](.+?)[)\]]?\s*[.]?\s*\Z", re.S)
# 'option b', 'the answer is (b)', 'opción b', 'opção b', 'letra b'.
_SAID_LETTER = re.compile(
    r"\A\s*(?:the\s+|la\s+|a\s+)?(?:correct\s+|right\s+)?"
    r"(?:answer|option|choice|letter|opci[oó]n|op[cç][aã]o|respuesta|resposta|letra|alternativa)"
    r"(?:\s+correcta|\s+correta)?\s*(?:is|es|é|:|=)?\s*[\"'“«(]?([A-Ea-e])[\"'”»)]?\s*[.)]?\s*\Z", re.I)
_MISSING = object()


# ---------------------------------------------------------------------------
# Small tools shared by the task scorers
# ---------------------------------------------------------------------------

finish = M.finish


def user_text(row):
    """The row's prompt: a copy of it, or of its format template, in an
    output is not the answer (score.text.read_object)."""
    return row["messages"][0]["content"]


def isco_scores(pred, gold):
    """isco_4 .. isco_1 and isco_depth for one predicted code."""
    return M.code_scores(pred, gold, "isco")


def prose_scores(row, output):
    """The contrastive chrF, chrF, token F1 and ROUGE-L of a prose answer
    against the reference (score.metrics.prose_scores)."""
    return M.prose_scores(output, row["answer"], row["lang"], row["score"].get("distractors"), user_text(row),
                          row["score"].get("input"))


def blend(strict, soft):
    """The mean of the strict and the lenient reading of one answer."""
    return M.mean([strict, soft])


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def score_normalise(row, output):
    block, lang = row["score"], row["lang"]
    given = block.get("input")
    obj, status = T.read_object(output, ("occupation", "english", "isco", "isco_title"), prompt=user_text(row))
    o = obj or {}
    named = T.get_field(o, "occupation")
    if named is None and block.get("english") is None:
        named = T.get_field(o, "english")          # an English row: the two fields are one
    occ = M.label_credit(named, block["occupation"], lang, given=given)
    eng = M.label_credit(T.get_field(o, "english"), block.get("english"), "en", given=given)
    out = {
        "occupation_exact": occ[0], "occupation_concept": occ[1], "occupation_soft": occ[2],
        "english_exact": eng[0], "english_concept": eng[1], "english_soft": eng[2],
    }
    out.update(isco_scores(T.get_field(o, "isco"), block["isco"]))
    title, gold_title = T.as_text(T.get_field(o, "isco_title")) or "", row["answer"]["isco_title"]
    out["isco_title_exact"] = 1.0 if T.fold(title, lang) == T.fold(gold_title, lang) else 0.0
    out["isco_title_f1"] = M.token_f1(title, gold_title, lang)
    out["concept_code"] = M.mean([M.mean([occ[1], eng[1]]), out["isco_depth"]])
    out["soft_code"] = M.mean([M.mean([occ[2], eng[2]]), out["isco_depth"]])
    out["label_code"] = blend(out["concept_code"], out["soft_code"])
    return finish(out, obj is not None, status == "clean")


def candidate_keys(record, lang):
    """The keys of one predicted record: its English label first (it tells two
    candidates with one label in the title's language apart), then its label;
    each as written and by its loose key (score.text.loose_key)."""
    keys = []
    for prefix, value, language in (("e", T.get_field(record, "english"), "en"),
                                    ("o", T.get_field(record, "occupation"), lang)):
        found = T.readings(value, language)
        keys += [prefix + "|" + k for k in found]
        keys += [prefix + "~|" + T.loose_key(k, language) for k in found]
    return keys


def candidate_forms(candidate, exact, lang):
    forms = set()
    for prefix, target, language in (("o", candidate["o"], lang), ("e", candidate["e"], "en")):
        for f in M.concept_keys(target, exact):
            forms.add(prefix + "|" + f)
            if not exact:
                forms.add(prefix + "~|" + T.loose_key(f, language))
    return frozenset(forms)


def candidate_words(record, lang, given=None, other=((), ())):
    """The content-word sets of one predicted record, for word-overlap
    credit: none for a field that copies the row's input, none at all when
    a field is the preferred label of an occupation that is no candidate
    (`other`: the loose keys for the 'occupation' field and for 'english')."""
    occupation, english = T.get_field(record, "occupation"), T.get_field(record, "english")
    if M.names_other(T.readings(occupation, lang), other[0], lang) \
            or M.names_other(T.readings(english, "en"), other[1], "en"):
        return []
    return M.word_sets(english, "en", given) + M.word_sets(occupation, lang, given)


def others_of(targets):
    """The union of the 'other' keys of several targets."""
    out = set()
    for t in targets:
        out |= M.other_keys(t)
    return frozenset(out)


def target_words(candidate, lang):
    return ([T.soft_words(f, lang) for f in M.concept_keys(candidate["o"])]
            + [T.soft_words(f, "en") for f in M.concept_keys(candidate["e"])])


def score_candidates(row, output):
    block, lang = row["score"], row["lang"]
    obj, status = T.read_object(output, ("occupations",), list_key="occupations", prompt=user_text(row))
    records = T.as_records(T.get_field(obj or {}, "occupations", aliases=("candidates",)), "occupation")
    items = [candidate_keys(r, lang) for r in records]
    gold = block["candidates"]
    found = M.set_prf(items, [candidate_forms(c, False, lang) for c in gold])
    exact = M.set_prf(items, [candidate_forms(c, True, lang) for c in gold])
    other = (others_of(c["o"] for c in gold), others_of(c["e"] for c in gold))
    soft = M.soft_prf(found, [candidate_words(r, lang, block.get("input"), other) for r in records],
                      [target_words(c, lang) for c in gold], given=M.given_words(block.get("input"), lang))
    right_code = 0.0
    for record, index in zip(records, found["assigned"]):
        if index is not None and T.code_depth(T.get_field(record, "isco"), gold[index]["isco"], scheme="isco") == 4:
            right_code += 1.0
    out = {
        "precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
        "f1_exact": exact["f1"], "soft_f1": soft["f1"], "f1_blend": blend(found["f1"], soft["f1"]),
        "isco_4": right_code / len(gold) if gold else None,
    }
    return finish(out, obj is not None, status == "clean")


def single_label(output, prompt):
    """A lone label where the prompt asked for a one-key object: a bare JSON
    string, an object with one key of another name and a string value, or,
    when the output holds no JSON, one line of at most eight words with no
    bracket, colon or equals sign in it (so a single-quoted or unquoted
    object is still refused). Returns (label or None, status)."""
    values = T.json_values(output, prompt)
    if len(values) == 1:
        value, status, _ = values[0]
        if isinstance(value, dict) and len(value) == 1:
            value = next(iter(value.values()))
        if isinstance(value, str) and value.strip():
            return value.strip(), status
        return None, status
    if not values:
        text = T.clean_prose(output, prompt)
        if text and len(text.split()) <= 8 and not re.search(r"[\n{}\[\]:=]", text):
            return text, "repaired"
    return None, (values[0][1] if values else "none")


def score_pivot(row, output):
    block, prompt = row["score"], user_text(row)
    obj, status = T.read_object(output, tuple(PIVOT_LANG) + sum(PIVOT_ALIASES.values(), ()), prompt=prompt)
    asked = [f for f in PIVOT_LANG if block["targets"].get(f) is not None]
    if obj is None and len(asked) == 1:
        label, status = single_label(output, prompt)
        if label is not None:
            obj = {asked[0]: label}
    o = obj or {}
    out, exacts, concepts, softs = {}, [], [], []
    for field, lang in PIVOT_LANG.items():
        target = block["targets"].get(field)
        exact, concept, soft = M.label_credit(T.get_field(o, field, aliases=PIVOT_ALIASES[field]), target, lang,
                                              given=block.get("input"))
        out[field + "_exact"], out[field + "_concept"], out[field + "_soft"] = exact, concept, soft
        exacts.append(exact)
        concepts.append(concept)
        softs.append(soft)
    out["exact"], out["concept"], out["concept_soft"] = M.mean(exacts), M.mean(concepts), M.mean(softs)
    out["label"] = blend(out["concept"], out["concept_soft"])
    return finish(out, obj is not None, status == "clean")


def score_from_description(row, output):
    block, lang = row["score"], row["lang"]
    obj, status = T.read_object(output, ("occupation", "isco"), prompt=user_text(row))
    o = obj or {}
    exact, concept, soft = M.label_credit(T.get_field(o, "occupation"), block["occupation"], lang)
    out = {"occupation_exact": exact, "occupation_concept": concept, "occupation_soft": soft}
    out.update(isco_scores(T.get_field(o, "isco"), block["isco"]))
    out["concept_code"] = M.mean([concept, out["isco_depth"]])
    out["soft_code"] = M.mean([soft, out["isco_depth"]])
    out["label_code"] = blend(out["concept_code"], out["soft_code"])
    return finish(out, obj is not None, status == "clean")


def is_null(obj, key):
    """True when a read object SAYS 'there is none' for `key`: the key is
    there and its value is JSON null or a string such as '', 'null', 'none',
    'n/a'. An absent key says nothing and is not a null."""
    value = T.get_field(obj, key, default=_MISSING)
    if value is _MISSING:
        return False
    if value is None:
        return True
    return isinstance(value, str) and T.fold(value) in NULL_WORDS


def path_records(path):
    """A predicted isco_path as a list of records with a 'code'.

    The asked shape is a list of {code, title}. Also read: a list of bare
    codes (strings or numbers); an object keyed by level ('major',
    'sub_major' ...), whose values are taken in order; one string such as
    '3 > 31 > 311 > 3111', split into its runs of digits.
    """
    if isinstance(path, str):
        return [{"code": c} for c in re.findall(r"\d+", path)]
    if isinstance(path, dict) and T.get_field(path, "code") is None:
        path = list(path.values())
    if isinstance(path, (list, tuple)):
        out = []
        for x in path:
            if isinstance(x, dict):
                out.append(x)
            elif isinstance(x, bool) or x is None:
                out.append({})
            elif isinstance(x, (str, int, float)):
                out.append({"code": x})
            else:
                out.append({})
        return out
    return T.as_records(path, "code")


def path_levels(path):
    """ISCO level (1..4) -> the record of a predicted isco_path for it.

    A record belongs to the level its code has digits for. A code written as
    a number in a path of exactly four records is padded with leading zeros
    to the width of its place (JSON numbers cannot keep the 0 of the armed
    forces' groups: 0, 01, 011, 0110 arrive as 0, 1, 11, 110). When the
    codes do not say (missing, not digits) and the path has exactly four
    records, the position decides, as the prompt orders them from major to
    unit group.
    """
    records = path_records(path)
    four = len(records) == 4
    by_level, codes = {}, []
    for i, r in enumerate(records):
        raw = T.get_field(r, "code")
        numeric = isinstance(raw, (int, float)) and not isinstance(raw, bool)
        code = T.norm_isco(raw, width=i + 1 if (four and numeric) else None)
        if code and len(code) > 4:
            code = None
        codes.append(code)
        if code and len(code) not in by_level:
            by_level[len(code)] = dict(r, code=code)
    if four:
        for i, r in enumerate(records):
            if codes[i] is None:
                by_level.setdefault(i + 1, r)
    return by_level


def score_hierarchy(row, output):
    block, lang, answer = row["score"], row["lang"], row["answer"]
    obj, status = T.read_object(output, ("broader", "isco_path"), prompt=user_text(row))
    o = obj or {}
    if block.get("broader") is None:
        broader = broader_exact = broader_soft = 1.0 if is_null(o, "broader") else 0.0
        named, null = None, broader
    else:
        broader_exact, broader, broader_soft = M.label_credit(
            T.get_field(o, "broader"), block["broader"], lang, given=block.get("input"))
        named, null = broader, None
    levels = path_levels(T.get_field(o, "isco_path", aliases=("path", "isco")))
    codes = {lv: T.norm_isco(T.get_field(r, "code")) for lv, r in levels.items()}
    longest = max((c for c in codes.values() if c), key=len, default=None)
    out = {"broader": broader, "broader_exact": broader_exact, "broader_soft": broader_soft,
           "broader_named": named, "broader_null": null}
    per_level, title_exact, title_f1 = {}, [], []
    for gold in answer["isco_path"]:
        lv = len(gold["code"])
        pred = codes.get(lv) or (longest[:lv] if longest and len(longest) > lv else None)
        per_level[lv] = 1.0 if pred == gold["code"] else 0.0
        title = T.as_text(T.get_field(levels.get(lv), "title")) or ""
        title_exact.append(1.0 if T.fold(title, lang) == T.fold(gold["title"], lang) else 0.0)
        title_f1.append(M.token_f1(title, gold["title"], lang))
    for lv in T.ISCO_LEVELS:
        out["isco_%d" % lv] = per_level.get(lv)
    out["isco_depth"] = M.depth(per_level)
    out["titles_exact"], out["titles_f1"] = M.mean(title_exact), M.mean(title_f1)
    out["hierarchy_strict"] = M.mean([broader, out["isco_depth"]])
    out["hierarchy_soft"] = M.mean([broader_soft, out["isco_depth"]])
    out["hierarchy"] = blend(out["hierarchy_strict"], out["hierarchy_soft"])
    return finish(out, obj is not None, status == "clean")


def read_choice(row, output):
    """(the choice read from the output or None, status).

    Accepted: one of the row's letters or 'none' in the 'choice' field (any
    case, with or without a bracket); JSON null as 'none'; 'none of these',
    'ninguna de las anteriores', 'nenhuma das anteriores' and the like; the
    label of exactly one option instead of its letter, alone, after its
    letter ('b) theatre technician') or in brackets behind it ('b (theatre
    technician)'); 'option b', 'the answer is b', 'opción b', 'opção b'; the
    same when the output is not JSON but only that value, or the output's
    only JSON is an object with one key of another name ({"answer": "b"}).
    A letter the row does not offer, two answers, a letter with another
    option's label, or a sentence are no choice.
    """
    block, lang, prompt = row["score"], row["lang"], user_text(row)
    letters = list(block["letters"])
    options = block.get("options") or {}
    allowed = letters + [NONE]

    def named(value):
        """The choice one written value names, or None."""
        if not value:
            return None
        m = _LETTER_REMARK.match(value)
        if m is not None and m.group(1).lower() in letters:
            letter = m.group(1).lower()
            others = [x for x in letters if x != letter and T.matches_forms(m.group(2), options.get(x), lang)]
            if others and not T.matches_forms(m.group(2), options.get(letter), lang):
                return None                        # a letter with another option's label
        found = T.as_class(value, allowed, NONE_ALIASES)
        if found is not None:
            return found
        m = _SAID_LETTER.match(value)
        if m is not None and m.group(1).lower() in letters:
            return m.group(1).lower()
        by_label = [x for x in letters if T.matches_forms(value, options.get(x), lang)]
        if len(by_label) == 1:
            return by_label[0]
        m = _LEADING_LETTER.match(value)
        if m is not None and m.group(1).lower() in letters:
            letter = m.group(1).lower()
            if T.matches_forms(m.group(2), options.get(letter), lang):
                return letter
        return None

    obj, status = T.read_object(output, ("choice",), prompt=prompt)
    if obj is not None:
        raw = T.get_field(obj, "choice", default=_MISSING)
        if raw is None:
            return NONE, status
        return (None if raw is _MISSING else named(T.as_text(raw))), status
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


def score_siblings(row, output):
    choice, status = read_choice(row, output)
    out = {"accuracy": M.correct(choice, row["answer"]["choice"])}
    return finish(out, choice is not None, status == "clean")


def trigrams(form):
    """The character 3-grams of a folded form, spaces kept, as a set."""
    text = " " + form + " "
    return {text[i:i + 3] for i in range(len(text) - 2)}


def closest_option(title, options, lang):
    """The letter of the option whose label is spelled most like the title,
    by the Dice overlap of character 3-grams (the best over the option's
    forms and the title's readings, so the two halves of a gender pair are
    compared apart); the first letter among equals; never 'none'.

    This knows nothing about occupations, and it is right in 46% of the
    test rows: sibling occupations are told apart by the one word the
    title shares with its own. It is the floor of title-siblings
    (score.baselines, 'echo') and the tag 'spelling' says for each row
    whether it is right (annotate_siblings); a row is 'hard' only when
    neither this nor the gold builder's word-overlap rule gives the answer.
    """
    mine = [trigrams(r) for r in T.readings(title, lang)]
    best, winner = -1.0, None
    for letter in sorted(options):
        score = 0.0
        for form in options[letter]:
            theirs = trigrams(form)
            for own in mine:
                if own and theirs:
                    score = max(score, 2.0 * len(own & theirs) / (len(own) + len(theirs)))
        if score > best:
            best, winner = score, letter
    return winner


SCORERS = {
    "title-normalise": score_normalise,
    "title-candidates": score_candidates,
    "title-pivot": score_pivot,
    "title-from-description": score_from_description,
    "describe-occupation": prose_scores,
    "occupation-hierarchy": score_hierarchy,
    "title-siblings": score_siblings,
}


def score(row, output):
    """The metrics of one row for one raw output: {name: float in [0, 1] or
    None when the metric does not apply to the row}. Always has 'parsed',
    'format_clean' and the task's primary, strict and lenient metrics. Never
    raises on an output."""
    return SCORERS[row["task"]](row, output if isinstance(output, str) else "")


def classes(row, output):
    """{field: [gold class, class read from the output or None]} for the
    class fields of the row's task; {} for a task without one. The harness
    builds accuracy, macro-F1 and the confusion table from these."""
    if row["task"] != "title-siblings":
        return {}
    choice, _ = read_choice(row, output if isinstance(output, str) else "")
    return {"choice": [row["answer"]["choice"], choice]}


# ---------------------------------------------------------------------------
# annotate (build time)
# ---------------------------------------------------------------------------

def find_input(G, row, titles):
    """The input title of a row: the one whose prompt is the row's user text."""
    task, lang, user = row["task"], row["lang"], row["messages"][0]["content"]
    for title in titles:
        if G.prompt(task, lang, title, title=title) == user:
            return title
    raise ValueError("%s %s: no title of its concepts gives its prompt" % (task, row["id"]))


def annotate_normalise(row, S, G, prompt, tags):
    lang = row["lang"]
    uri, = S.occupations_of(row)
    title = find_input(G, row, [t for t, _ in G.raw_titles(lang, uri)])
    band = G.NEAR if G.is_near_copy(lang, uri, title) else G.PLAIN
    tags.update(band=band, hard=S.yes(band == G.PLAIN), group=S.minor_group(uri))
    return {
        "input": title, "unit": uri,
        "occupation": S.target(S.OCCUPATION, lang, uri, prompt, other=True),
        "english": None if lang == "en" else S.target(S.OCCUPATION, "en", uri, prompt, other=True),
        "isco": S.isco(uri),
    }


def annotate_candidates(row, S, G, prompt, tags):
    lang, uris = row["lang"], S.occupations_of(row)
    title = find_input(G, row, sorted({t for u in uris for t, _ in G.raw_titles(lang, u)}))
    by_english = {S.pref(S.OCCUPATION, "en", u): u for u in uris}
    candidates = []
    for entry in row["answer"]["occupations"]:
        uri = by_english[entry["english"]]
        candidates.append({
            "o": S.target(S.OCCUPATION, lang, uri, prompt, other=True),
            "e": S.target(S.OCCUPATION, "en", uri, prompt, other=True),
            "isco": S.isco(uri),
        })
    folded = T.fold(title, lang)
    is_preferred = any(folded in c["o"]["pref"] for c in candidates)
    tags.update(band="%d candidates" % len(candidates) if len(candidates) < 4 else "4+ candidates",
                hard=S.yes(not is_preferred), group=S.minor_group(uris[0]))
    return {"input": title, "unit": "|".join(uris), "candidates": candidates}


def annotate_pivot(row, S, G, prompt, tags):
    lang = row["lang"]
    uri, = S.occupations_of(row)
    title = find_input(G, row, [t for t, _ in G.pivot_sources(lang, uri)])
    targets = {field: S.target(S.OCCUPATION, PIVOT_LANG[field], uri, prompt, other=True) for field in row["answer"]}
    own = S.target(S.OCCUPATION, lang, uri)
    band = "preferred label" if T.fold(title, lang) in own["pref"] else "other label"
    tags.update(band=band, hard=S.yes(band == "other label"), group=S.minor_group(uri))
    return {"input": title, "unit": uri, "targets": targets}


def annotate_from_description(row, S, G, prompt, tags):
    lang = row["lang"]
    uri, = S.occupations_of(row)
    masked, _ = G.mask_description(lang, uri)
    left = bool(masked) and G.common_words(lang, G.titles(lang)[uri].pref, masked, G.LONG_WORD) > 0
    band = "label word in text" if left else "no label word in text"
    tags.update(band=band, hard=S.yes(not left), group=S.minor_group(uri))
    return {"unit": uri, "text": S.shown(row, masked),
            "occupation": S.target(S.OCCUPATION, lang, uri, prompt, other=True), "isco": S.isco(uri)}


def annotate_describe(row, S, G, prompt, tags):
    lang = row["lang"]
    uri, = S.occupations_of(row)
    band = "one sentence" if G.sentence_count(row["answer"]) <= 1 else "2-4 sentences"
    tags.update(band=band, hard=S.yes(band != "one sentence"), group=S.minor_group(uri))
    return {"input": G.titles(lang)[uri].pref, "unit": uri}


def annotate_hierarchy(row, S, G, prompt, tags):
    from lib import esco
    lang, uris, parent = row["lang"], S.occupations_of(row), esco.occupation_parent()
    if len(uris) == 1:
        uri, broader = uris[0], None
    else:
        uri = next(u for u in uris if parent.get(u) in uris)
        broader = parent[uri]
    if (broader is None) != (row["answer"]["broader"] is None):
        raise ValueError("occupation-hierarchy %s: broader does not fit its concepts" % row["id"])
    band = "has broader" if broader else "top level"
    tags.update(band=band, hard=S.yes(bool(broader)), group=S.minor_group(uri))
    return {
        "input": G.titles(lang)[uri].pref, "unit": uri,
        "broader": S.target(S.OCCUPATION, lang, broader, prompt, other=True) if broader else None,
        "isco": S.isco(uri),
    }


def annotate_siblings(row, S, G, prompt, tags):
    lang = row["lang"]
    made = uri = title = None
    for candidate in S.occupations_of(row):
        for t in G.sibling_titles(lang, candidate):
            item = G.sibling_item(lang, candidate, t)
            if item is not None and item.row["id"] == row["id"]:
                made, uri, title = item, candidate, t
    if made is None:
        raise ValueError("title-siblings %s: no title of its concepts gives the row" % row["id"])
    options = dict(_OPTION_LINE.findall(row["messages"][0]["content"]))
    letters = sorted(options)
    gold = row["answer"]["choice"]
    if gold != NONE and gold not in letters:
        raise ValueError("title-siblings %s: the answer is not an option" % row["id"])
    block = {
        "input": title, "unit": uri, "letters": letters,
        "options": {x: T.accept_forms(options[x], lang) for x in letters},
    }
    alike = closest_option(title, block["options"], lang) == gold
    tags.update(band=made.band, hard=S.yes(made.band == G.PLAIN and not alike), group=S.minor_group(uri),
                gold="none" if gold == NONE else "letter", spelling="closest is right" if alike else "plain")
    return block


ANNOTATORS = {
    "title-normalise": annotate_normalise,
    "title-candidates": annotate_candidates,
    "title-pivot": annotate_pivot,
    "title-from-description": annotate_from_description,
    "describe-occupation": annotate_describe,
    "occupation-hierarchy": annotate_hierarchy,
    "title-siblings": annotate_siblings,
}


def annotate(row):
    """The 'score' block of one gold eval row: everything score() needs
    beyond the row itself, 'input' (the title the prompt asks about, where
    there is one), 'unit' (the concept the row is about, for per-concept
    means) and 'tags'. Reads ESCO and the gold builder's own rules."""
    from evalset import sources as S
    from gold import occupations as G
    tags = {"kind": S.kind_of(row)}
    prompt = S.padded(S.user_text(row), row["lang"])
    block = ANNOTATORS[row["task"]](row, S, G, prompt, tags)
    block["tags"] = tags
    return block
