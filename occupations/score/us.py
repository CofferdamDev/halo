"""Scorer of the six US title tasks built by gold.us_titles (English only).

    TASKS      the task ids
    PRIMARY    task -> name of its primary metric
    STRICT     task -> the metric that reads the answer strictly
    LENIENT    task -> the metric that reads it leniently
    annotate   build time: one gold eval row -> its 'score' block
    score      run time, pure: (row with its 'score' block, raw output) -> metrics
    classes    run time, pure: no class field in this family, always {}

score() uses only the row and score.text / score.metrics. The imports of
annotate() (lib, gold, evalset) are made inside it.

O*NET-SOC codes are compared by prefix (score.text.code_prefix_score):
soc_8 (the O*NET-SOC occupation, '29-1141.01'), soc_6 (the SOC detailed
occupation), soc_5 (broad occupation), soc_3 (minor group), soc_2 (major
group); soc_depth is their mean. A code written without its extension is
read as '.00'; a code may be followed by its title. ISCO-08 codes: isco_4 ..
isco_1 and isco_depth.

An O*NET-SOC title is written in the plural with its head word in front
('Packers and Packagers, Hand'). A model writes 'Hand Packer and Packager'.
So a title is compared by its loose key in ANY word order
(score.text.loose_key, bag=True): the same words, a plural apart.

  us-title-normalise         {occupation, soc}
  us-title-from-description  {occupation, soc}
      occupation_exact: the O*NET-SOC title, folded. occupation_concept: the
      title or any job title O*NET lists under that code and no other, in
      any word order and number, except one written in the prompt (the input
      title itself is such a title) or one that is a title or job title of
      another code. occupation_soft: word-overlap credit for another
      wording, none for the title of ANOTHER O*NET-SOC occupation that
      shares half its words or more with an accepted one (the target's
      'other' keys). soc_*. strict concept_code = mean(occupation_concept,
      soc_depth), lenient soft_code = mean(occupation_soft, soc_depth),
      primary label_code = their mean.
  us-title-candidates        {occupations: [{occupation, soc}]}
      The list as a set: a record names a candidate by its 8-digit code or
      by its title. precision, recall, f1 (strict), soft_f1 (lenient),
      f1_blend (primary, their mean); soc_8 and title are the shares of the
      gold candidates named with the right code and the right title.
  us-title-to-esco           {occupation, isco}
      occupation_exact / _concept / _soft against the English labels of the
      ESCO occupation (labels written in the prompt left out, unless
      preferred), isco_*; concept_code, soft_code and label_code as above
      with isco_depth. In many rows the US title IS the ESCO preferred label
      up to case or a plural; those rows are tagged and an echo earns the
      label half there.
  us-describe-occupation     prose: chrf_contrast (primary; see
                             score.metrics.chrf_contrast), chrf, token_f1,
                             rouge_l.
  us-esco-crosswalk          {esco: [{occupation, match}]}
      The ESCO occupations as a set: precision, recall, f1 (strict),
      f1_exact, soft_f1 (lenient), f1_blend (primary). match is the share of
      the gold occupations named with the right type of match ('exact
      match', 'exact' and 'exactMatch' are one).

Every task reports parsed and format_clean (score.metrics.finish). An output
that cannot be read scores 0.0 on every metric that applies.

Tags (annotate): kind ('unseen-esco-family' / 'unseen-esco-occupation': what
is held out is the ESCO occupation the crosswalk maps the code to, in a
held-out ISCO-08 minor group or a held-out ESCO subtree; the code's own SOC
family is in training, so these rows are kept out of the 'unseen-family'
figures of the ESCO tasks), group (the SOC major group, two digits), band
and hard:
  us-title-normalise         band 'residual' (the target is an 'All Other'
                             code) or 'named occupation'; hard when residual
                             or when the title shares no word with the
                             O*NET-SOC title
  us-title-candidates        always hard
  us-title-to-esco           band 'preferred label in prompt' or 'other
                             title' (hard)
  us-describe-occupation     band 'short' or 'long' (hard: over 25 words)
  us-title-from-description  band 'title word in text' or 'no title word in
                             text' (hard)
  us-esco-crosswalk          band '1 occupation' or '2+ occupations' (hard)
The gold builder asks for means per code (per ESCO occupation in
us-title-to-esco); 'unit' carries that concept and the harness reports the
per-unit mean beside the per-row mean.
"""
from . import metrics as M
from . import text as T

T_NORMALISE = "us-title-normalise"
T_CANDIDATES = "us-title-candidates"
T_TO_ESCO = "us-title-to-esco"
T_DESCRIBE = "us-describe-occupation"
T_FROM_DESCRIPTION = "us-title-from-description"
T_CROSSWALK = "us-esco-crosswalk"
TASKS = (T_NORMALISE, T_CANDIDATES, T_TO_ESCO, T_DESCRIBE, T_FROM_DESCRIPTION, T_CROSSWALK)
PRIMARY = {
    T_NORMALISE: "label_code",
    T_CANDIDATES: "f1_blend",
    T_TO_ESCO: "label_code",
    T_DESCRIBE: "chrf_contrast",
    T_FROM_DESCRIPTION: "label_code",
    T_CROSSWALK: "f1_blend",
}
STRICT = {
    T_NORMALISE: "concept_code",
    T_CANDIDATES: "f1",
    T_TO_ESCO: "concept_code",
    T_DESCRIBE: "chrf_contrast",
    T_FROM_DESCRIPTION: "concept_code",
    T_CROSSWALK: "f1",
}
LENIENT = {
    T_NORMALISE: "soft_code",
    T_CANDIDATES: "soft_f1",
    T_TO_ESCO: "soft_code",
    T_DESCRIBE: "chrf_contrast",
    T_FROM_DESCRIPTION: "soft_code",
    T_CROSSWALK: "soft_f1",
}

LANG = "en"
LONG_DESCRIPTION_WORDS = 25
SOC_ALIASES = ("code", "soc_code", "onet_soc", "onet_soc_code", "o*net-soc")
MATCHES = ("exactMatch", "closeMatch", "broadMatch", "narrowMatch")
MATCH_ALIASES = {"exact": "exactMatch", "close": "closeMatch", "broad": "broadMatch", "narrow": "narrowMatch",
                 "broader": "broadMatch", "narrower": "narrowMatch"}


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def user_text(row):
    return row["messages"][0]["content"]


def blend(strict, soft):
    """The mean of the strict and the lenient reading of one answer."""
    return M.mean([strict, soft])


def score_title(row, output):
    """us-title-normalise and us-title-from-description."""
    block = row["score"]
    obj, status = T.read_object(output, ("occupation", "soc"), prompt=user_text(row))
    o = obj or {}
    exact, concept, soft = M.label_credit(T.get_field(o, "occupation", aliases=("title",)), block["occupation"],
                                          LANG, bag=True, given=block.get("input"))
    out = {"occupation_exact": exact, "occupation_concept": concept, "occupation_soft": soft}
    out.update(M.code_scores(T.get_field(o, "soc", aliases=SOC_ALIASES), block["soc"], "soc"))
    out["concept_code"] = M.mean([concept, out["soc_depth"]])
    out["soft_code"] = M.mean([soft, out["soc_depth"]])
    out["label_code"] = blend(out["concept_code"], out["soft_code"])
    return M.finish(out, obj is not None, status == "clean")


def bag(form):
    """The key of an O*NET-SOC title whatever its word order and number."""
    return "o~|" + T.loose_key(form, LANG, bag=True)


def others_of(targets):
    """The union of the 'other' keys of several targets
    (score.metrics.other_keys): preferred labels of occupations that are
    not among them, which earn no word-overlap credit."""
    out = set()
    for t in targets:
        out |= M.other_keys(t)
    return frozenset(out)


def candidate_keys(record):
    """The keys of one predicted record: its code (all 8 digits) and its
    title, as written and by its loose key in any word order."""
    keys = []
    code = T.norm_soc(T.get_field(record, "soc", aliases=SOC_ALIASES))
    if code and len(code) == 8:
        keys.append("s|" + code)
    found = T.readings(T.get_field(record, "occupation", aliases=("title",)), LANG)
    keys += ["o|" + k for k in found]
    keys += [bag(k) for k in found]
    return keys


def title_keys(target):
    forms = M.concept_keys(target)
    return frozenset("o|" + f for f in forms) | frozenset(bag(f) for f in forms)


def score_candidates(row, output):
    block = row["score"]
    gold = block["candidates"]
    obj, status = T.read_object(output, ("occupations",), list_key="occupations", prompt=user_text(row))
    records = T.as_records(T.get_field(obj or {}, "occupations", aliases=("candidates",)), "occupation")
    items = [candidate_keys(r) for r in records]
    forms = [frozenset(["s|" + T.norm_soc(c["soc"])]) | title_keys(c["o"]) for c in gold]
    found = M.set_prf(items, forms)
    other = others_of(c["o"] for c in gold)
    soft = M.soft_prf(found, [M.word_sets(T.get_field(r, "occupation", aliases=("title",)), LANG,
                                          block.get("input"), other, bag=True) for r in records],
                      [[T.soft_words(f, LANG) for f in M.concept_keys(c["o"])] for c in gold],
                      given=M.given_words(block.get("input"), LANG))
    code = title = 0.0
    for keys, index in zip(items, found["assigned"]):
        if index is None:
            continue
        code += 1.0 if "s|" + T.norm_soc(gold[index]["soc"]) in keys else 0.0
        title += 1.0 if title_keys(gold[index]["o"]) & set(keys) else 0.0
    out = {
        "precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
        "soft_f1": soft["f1"], "f1_blend": blend(found["f1"], soft["f1"]),
        "soc_8": code / len(gold) if gold else None,
        "title": title / len(gold) if gold else None,
    }
    return M.finish(out, obj is not None, status == "clean")


def score_to_esco(row, output):
    block = row["score"]
    obj, status = T.read_object(output, ("occupation", "isco"), prompt=user_text(row))
    o = obj or {}
    exact, concept, soft = M.label_credit(T.get_field(o, "occupation"), block["occupation"], LANG,
                                          given=block.get("input"))
    out = {"occupation_exact": exact, "occupation_concept": concept, "occupation_soft": soft}
    out.update(M.code_scores(T.get_field(o, "isco"), block["isco"], "isco"))
    out["concept_code"] = M.mean([concept, out["isco_depth"]])
    out["soft_code"] = M.mean([soft, out["isco_depth"]])
    out["label_code"] = blend(out["concept_code"], out["soft_code"])
    return M.finish(out, obj is not None, status == "clean")


def score_describe(row, output):
    return M.prose_scores(output, row["answer"], LANG, row["score"].get("distractors"), user_text(row),
                          row["score"].get("input"))


def score_crosswalk(row, output):
    block = row["score"]
    gold = block["items"]
    obj, status = T.read_object(output, ("esco",), list_key="esco", prompt=user_text(row))
    records = T.as_records(T.get_field(obj or {}, "esco", aliases=("occupations",)), "occupation")
    items = [T.as_text(T.get_field(r, "occupation")) or "" for r in records]
    found = M.set_prf(items, [M.concept_keys(c["o"]) for c in gold], lang=LANG, loose=True)
    exact = M.set_prf(items, [M.concept_keys(c["o"], True) for c in gold], lang=LANG)
    other = others_of(c["o"] for c in gold)
    soft = M.soft_prf(found, [M.word_sets(x, LANG, block.get("input"), other) for x in items],
                      [[T.soft_words(f, LANG) for f in M.concept_keys(c["o"])] for c in gold],
                      given=M.given_words(block.get("input"), LANG))
    right = 0.0
    for record, index in zip(records, found["assigned"]):
        if index is not None:
            kind = T.as_class(T.get_field(record, "match", aliases=("type", "match_type")), MATCHES, MATCH_ALIASES)
            right += 1.0 if kind == gold[index]["match"] else 0.0
    out = {
        "precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
        "f1_exact": exact["f1"], "soft_f1": soft["f1"], "f1_blend": blend(found["f1"], soft["f1"]),
        "match": right / len(gold) if gold else None,
    }
    return M.finish(out, obj is not None, status == "clean")


SCORERS = {
    T_NORMALISE: score_title,
    T_CANDIDATES: score_candidates,
    T_TO_ESCO: score_to_esco,
    T_DESCRIBE: score_describe,
    T_FROM_DESCRIPTION: score_title,
    T_CROSSWALK: score_crosswalk,
}


def score(row, output):
    """The metrics of one row for one raw output: {name: float in [0, 1] or
    None when the metric does not apply to the row}. Always has 'parsed',
    'format_clean' and the task's primary, strict and lenient metrics. Never
    raises on an output."""
    return SCORERS[row["task"]](row, output if isinstance(output, str) else "")


def classes(row, output):
    """No task of this family has a class field of its own (the match type of
    us-esco-crosswalk belongs to a list item and is scored as 'match')."""
    return {}


# ---------------------------------------------------------------------------
# annotate (build time)
# ---------------------------------------------------------------------------

_CACHE = {}


def titles_by_codes(G):
    """sorted tuple of codes -> [(key, entry)] of the title strings O*NET
    lists under exactly those codes (gold.us_titles.title_index)."""
    if "by_codes" not in _CACHE:
        out = {}
        for key, entry in G.title_index().items():
            out.setdefault(tuple(sorted(entry["codes"])), []).append((key, entry))
        _CACHE["by_codes"] = out
    return _CACHE["by_codes"]


def find_input(G, row, codes):
    """The input title of a row: the one whose prompt is the row's user text."""
    user = row["messages"][0]["content"]
    for key, entry in titles_by_codes(G).get(tuple(sorted(codes)), ()):
        if G.prompt(row["task"], key, entry["text"]) == user:
            return entry["text"]
    raise ValueError("%s %s: no title of its codes gives its prompt" % (row["task"], row["id"]))


def listed_forms(G):
    """({folded form: codes}, {loose key in any word order: codes}) over
    every job title O*NET lists, with the codes it is listed under. Two
    title strings that differ only in case, punctuation, a plural or word
    order are one form here, so a title listed under two codes is seen as
    such however each code spells it."""
    if "listed" not in _CACHE:
        exact, loose = {}, {}
        for _, entry in G.title_index().items():
            for form in T.label_forms(entry["text"], LANG):
                exact.setdefault(form, set()).update(entry["codes"])
                loose.setdefault(T.loose_key(form, LANG, bag=True), set()).update(entry["codes"])
        for code, (title, _) in G.onet().items():
            for form in T.label_forms(title, LANG):
                exact.setdefault(form, set()).add(code)
                loose.setdefault(T.loose_key(form, LANG, bag=True), set()).add(code)
        _CACHE["listed"] = (exact, loose)
    return _CACHE["listed"]


def code_target(S, G, code, prompt, alternates=True):
    """The accepted forms of one O*NET-SOC occupation: its title (pref) and,
    with `alternates`, the job titles listed under this code only (alt), less
    those written in the prompt (evalset.sources.forms_target) and those
    that are, as a form or up to a plural and word order, a title or a job
    title of another code."""
    title = G.onet()[code][0]
    others = [entry["text"] for _, entry in titles_by_codes(G).get((code,), ())] if alternates else []
    exact, loose = listed_forms(G)
    taken = set()
    for other in others:
        for form in T.label_forms(other, LANG):
            if exact.get(form, set()) - {code} or loose.get(T.loose_key(form, LANG, bag=True), set()) - {code}:
                taken.add(form)
    out = S.forms_target([title], others, LANG, prompt, taken)
    out["other"] = other_titles(G, code, out)
    return out


def soc_titles(G):
    """[(loose key in any word order, content words, code)] of every
    O*NET-SOC occupation title."""
    if "soc_titles" not in _CACHE:
        _CACHE["soc_titles"] = [(T.loose_key(T.fold(title, LANG), LANG, bag=True),
                                 T.soft_words(T.fold(title, LANG), LANG), code)
                                for code, (title, _) in sorted(G.onet().items())]
    return _CACHE["soc_titles"]


def other_titles(G, code, target):
    """The keys (loose, any word order) of the titles of OTHER O*NET-SOC
    occupations that share at least half their content words
    (score.metrics.OTHER_MIN) with an accepted form of this one: a value
    with such a key names that other occupation and earns no word-overlap
    credit (as evalset.sources.other_labels does for ESCO)."""
    forms = list(target["pref"]) + list(target["alt"])
    own = {T.loose_key(f, LANG, bag=True) for f in forms}
    mine = [T.soft_words(f, LANG) for f in forms]
    found = set()
    for key, words, other in soc_titles(G):
        if other != code and key not in own and any(M.overlap(m, words) >= M.OTHER_MIN for m in mine):
            found.add(key)
    return sorted(found)


def annotate_normalise(row, S, G, prompt, tags):
    code, = S.codes_of(row)
    title = find_input(G, row, [code])
    residual = G.residual(code)
    shares_word = bool(G.stems(title) & G.stems(G.onet()[code][0]))
    tags.update(band="residual" if residual else "named occupation",
                hard=S.yes(residual or not shares_word), group=code[:2])
    return {"input": title, "unit": code, "occupation": code_target(S, G, code, prompt), "soc": code}


def annotate_candidates(row, S, G, prompt, tags):
    codes = [entry["soc"] for entry in row["answer"]["occupations"]]
    if sorted(codes) != sorted(S.codes_of(row)):
        raise ValueError("us-title-candidates %s: the answer's codes are not its concepts" % row["id"])
    title = find_input(G, row, codes)
    tags.update(band="%d codes" % len(codes), hard="yes", group=codes[0][:2])
    return {
        "input": title, "unit": "|".join(sorted(codes)),
        "candidates": [{"o": code_target(S, G, c, prompt, alternates=False), "soc": c} for c in codes],
    }


def annotate_to_esco(row, S, G, prompt, tags):
    code, = S.codes_of(row)
    uri, = S.occupations_of(row)
    title = find_input(G, row, [code])
    target = S.target(S.OCCUPATION, LANG, uri, prompt, other=True)
    given = any(S.written(form, prompt) for form in target["pref"])
    tags.update(band="preferred label in prompt" if given else "other title", hard=S.yes(not given),
                group=code[:2])
    return {"input": title, "unit": uri, "occupation": target, "isco": S.isco(uri)}


def annotate_describe(row, S, G, prompt, tags):
    code, = S.codes_of(row)
    long = len(row["answer"].split()) > LONG_DESCRIPTION_WORDS
    tags.update(band="long" if long else "short", hard=S.yes(long), group=code[:2])
    return {"input": G.onet()[code][0], "unit": code}


def annotate_from_description(row, S, G, prompt, tags):
    code, = S.codes_of(row)
    title, description = G.onet()[code]
    left = bool(G.stems(title) & G.stems(G.mask_title(title, description).replace(G.MASK, " ")))
    tags.update(band="title word in text" if left else "no title word in text", hard=S.yes(not left),
                group=code[:2])
    return {"unit": code, "text": S.shown(row, G.mask_title(title, description)),
            "occupation": code_target(S, G, code, prompt), "soc": code}


def annotate_crosswalk(row, S, G, prompt, tags):
    from lib import esco
    code, = S.codes_of(row)
    table = esco.occupations(LANG)
    mapped = sorted((esco.pref(table[u]).casefold(), esco.pref(table[u]), m, u) for u, m in G.mapped(code))
    answer = row["answer"]["esco"]
    if [(label, m) for _, label, m, _ in mapped] != [(e["occupation"], e["match"]) for e in answer]:
        raise ValueError("us-esco-crosswalk %s: the answer is not the crosswalk's rows" % row["id"])
    if len({u for _, _, _, u in mapped}) != len(mapped):
        raise ValueError("us-esco-crosswalk %s: an ESCO occupation is mapped twice" % row["id"])
    items = [{"o": S.target(S.OCCUPATION, LANG, u, prompt, other=True), "match": m} for _, _, m, u in mapped]
    tags.update(band="1 occupation" if len(items) == 1 else "2+ occupations", hard=S.yes(len(items) > 1),
                group=code[:2])
    return {"input": G.onet()[code][0], "unit": code, "items": items}


ANNOTATORS = {
    T_NORMALISE: annotate_normalise,
    T_CANDIDATES: annotate_candidates,
    T_TO_ESCO: annotate_to_esco,
    T_DESCRIBE: annotate_describe,
    T_FROM_DESCRIPTION: annotate_from_description,
    T_CROSSWALK: annotate_crosswalk,
}


def annotate(row):
    """The 'score' block of one gold eval row: everything score() needs
    beyond the row itself, 'input' (the title the prompt asks about), 'unit'
    (the O*NET-SOC code, or the ESCO occupation in us-title-to-esco) and
    'tags'. Reads O*NET, the crosswalk and ESCO through the gold builder's
    own readers, and checks the row against them."""
    from evalset import sources as S
    from gold import us_titles as G
    tags = {"kind": S.kind_of(row)}
    prompt = S.padded(S.user_text(row), LANG)
    block = ANNOTATORS[row["task"]](row, S, G, prompt, tags)
    block["tags"] = tags
    return block
