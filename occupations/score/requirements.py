"""Scorer of the seven requirement and skill tasks built by gold.requirements.

    TASKS      the task ids
    PRIMARY    task -> name of its primary metric
    STRICT     task -> the metric that reads the answer strictly
    LENIENT    task -> the metric that reads it leniently
    annotate   build time: one gold eval row -> its 'score' block
    score      run time, pure: (row with its 'score' block, raw output) -> metrics
    classes    run time, pure: (row, raw output) -> {field: [gold class, read class]}

score() and classes() use only the row and score.text / score.metrics. The
imports of annotate() (lib, gold, evalset) are made inside it.

Labels are compared after folding (score.text.fold). A predicted label names
a concept when it is a form of ANY label ESCO lists for it in that language,
an article, a plural or a spelling variant apart ('concept' credit), except
a label written in the prompt or one that is the preferred label of another
concept; 'exact' credit asks for the preferred label; 'soft' credit is the
word overlap of a label in other words (score.metrics.label_credit, soft_prf).
In a single label field and in a list of occupations the preferred label of
ANOTHER concept that shares half its words or more with an accepted label
earns no soft credit (the 'other' keys of the block). In the requirement
lists it keeps its overlap: there precision is already judged against
everything ESCO links to the occupation, a model that names 'manage
budgets' where ESCO links 'manage operational budgets' knows the skill, and
the answers of other rows score under 0.03 on those tasks.
Lists are sets: order is never scored, because the gold order follows a
count the model cannot see; a concept named twice counts once. The strict
reading of a task uses the listed labels and ESCO's own buckets, the lenient
one forgives the wording and, where it says so, the bucket; the primary is
the mean of the two.

  role-requirements         {essential_skills, essential_knowledge,
                             optional_skills, optional_knowledge}
  role-requirements-bucket  {<one of the four>: [...]}
      Per list: precision against EVERYTHING ESCO lists in that bucket for
      the occupation; recall capped: ANY right items, as many as the prompt
      asked for at most (12 skills, 8 knowledge items, or all there are),
      are a complete answer, because which of them the gold answer kept
      follows a count of links no model can see; items beyond the cap are
      wrong. precision, recall and f1 (strict) pool the row's lists. So a
      list ESCO leaves empty adds nothing when the model leaves it empty and
      adds wrong items when it does not. <bucket>_f1 is the same for one
      list (None when ESCO lists nothing there) and empty_respected the
      share of ESCO-empty lists left empty. recall_asked is the share of the
      gold answer's own items that were named (the old recall), and
      recall_held_out / recall_seen split it into skills held out of
      training and the others. f1_exact counts preferred labels only.
      soft_f1 (with soft_precision, soft_recall) adds word-overlap credit
      for items in other words (score.metrics.soft_prf: one concept per
      item, an overlap above one half, nothing beyond the cap).
      role-requirements also has pooled_f1, which ignores the bucket: every
      item written (those each list counted inside its own cap; the items
      beyond a cap stay wrong, as in the strict reading) against every item
      ESCO links to the occupation; and pooled_soft_f1, the same with
      word-overlap credit, which is its lenient reading: it shows a model
      that knows the skills but neither ESCO's wording nor its
      essential/optional and skill/knowledge split. It is never below f1.
      The lenient reading of the one-list task is soft_f1.
      primary f1_blend = mean(f1, lenient).
  skill-relevance           {relation: essential | optional | unrelated}
      accuracy (primary, strict and lenient); the class report (macro-F1,
      confusion) is built by the harness from classes(). 'linked' reads the
      link apart from its kind: right when the answer and the gold agree on
      linked (essential or optional) or not. It is not in the headline: a
      constant 'essential' scores two thirds on it. Spanish and Portuguese
      words for the three classes, the words the prompts themselves use
      ('ajeno', 'alheio'), and a class with a remark in brackets are read.
  skill-normalise           {skill, english, type, reuse}
      skill_exact / _concept / _soft; english_* (None in English rows); type
      and reuse (accuracy of the two class fields). strict concept, lenient
      concept_soft (means of skill and, in es and pt, english); primary
      label = their mean. The input phrase is a label of the answer: echoing
      it earns nothing.
  skill-occupations         {occupations: [...]}
      The occupations the skill is essential to, as a set: precision, recall,
      f1 (strict), f1_exact, at most 8 items counted. precision_linked and
      f1_linked also accept an occupation ESCO links the skill to as
      optional; soft_f1 (lenient) does so too and adds word-overlap credit
      (none for the preferred label of an occupation ESCO does not link the
      skill to: the block's 'other' keys).
      primary f1_blend = mean(f1, soft_f1). recall_held_out is the recall on
      the occupations never seen in training.
  skill-describe            prose: chrf_contrast (primary; see
                            score.metrics.chrf_contrast), chrf, token_f1,
                            rouge_l.
  skill-from-description    {skill, type}
      skill_exact, skill_concept (strict: concept), skill_soft (lenient:
      concept_soft), primary label = their mean; type.

Every task reports parsed and format_clean (score.metrics.finish). An output
that cannot be read scores 0.0 on every metric that applies.

Tags (annotate): kind ('unseen-family', 'unseen-occupation', or
'held-out-skill' for a seen occupation paired with a held-out skill or, in
the list tasks, a seen occupation whose list is mostly held-out skills),
group (the occupation's ISCO-08 minor group, where the row has one
occupation), band and hard:
  role-requirements(-bucket)  band 'over cap' (a list ESCO has is longer
                              than the cap) or 'within cap'; held_out_items
                              'none' | 'some' | 'most'
  skill-relevance             band = how many occupations ESCO links the
                              skill to ('1-3' .. '31-100'); hard up to 30,
                              where an 'unrelated' skill is the speciality of
                              a sibling occupation of the same minor group
  skill-normalise             band 'other wording' (hard) or 'inflection'
                              (the phrase has the word stems of the label)
  skill-occupations           band '2-3 occupations' or '4-8 occupations'
                              (hard); skill 'held-out' or 'seen'. A 'seen'
                              skill is in training: its row is held out for
                              the occupations in its answer, and training
                              rows of the inverse tasks state part of that
                              answer. Report the two apart.
  skill-describe              band 'short' or 'long' (hard: over 25 words)
  skill-from-description      band = the label words the masked text keeps
                              ('all', 'some', 'none'); hard unless 'all'
"""
from . import metrics as M
from . import text as T

ROLE, BUCKET, RELEVANCE = "role-requirements", "role-requirements-bucket", "skill-relevance"
NORMALISE, OCCUPATIONS = "skill-normalise", "skill-occupations"
DESCRIBE, FROM_DESCRIPTION = "skill-describe", "skill-from-description"
TASKS = (ROLE, BUCKET, RELEVANCE, NORMALISE, OCCUPATIONS, DESCRIBE, FROM_DESCRIPTION)
PRIMARY = {
    ROLE: "f1_blend",
    BUCKET: "f1_blend",
    RELEVANCE: "accuracy",
    NORMALISE: "label",
    OCCUPATIONS: "f1_blend",
    DESCRIBE: "chrf_contrast",
    FROM_DESCRIPTION: "label",
}
STRICT = {
    ROLE: "f1",
    BUCKET: "f1",
    RELEVANCE: "accuracy",
    NORMALISE: "concept",
    OCCUPATIONS: "f1",
    DESCRIBE: "chrf_contrast",
    FROM_DESCRIPTION: "concept",
}
LENIENT = {
    ROLE: "pooled_soft_f1",
    BUCKET: "soft_f1",
    RELEVANCE: "accuracy",
    NORMALISE: "concept_soft",
    OCCUPATIONS: "soft_f1",
    DESCRIBE: "chrf_contrast",
    FROM_DESCRIPTION: "concept_soft",
}

BUCKET_KEYS = ("essential_skills", "essential_knowledge", "optional_skills", "optional_knowledge")
SKILL_CAP, KNOWLEDGE_CAP, OCCUPATION_CAP = 12, 8, 8
LONG_DESCRIPTION_WORDS = 25

RELATIONS = ("essential", "optional", "unrelated")
LINKED = ("essential", "optional")
RELATION_KEYS = ("relación", "relacion", "relação", "relacao", "relevance", "relevancia", "relevância")
RELATION_ALIASES = {
    "esencial": "essential", "essencial": "essential", "required": "essential",
    "necessary": "essential", "necesario": "essential", "necesaria": "essential",
    "necessário": "essential", "necessária": "essential",
    "opcional": "optional", "optativo": "optional", "optativa": "optional",
    "facultativo": "optional", "facultativa": "optional",
    "not related": "unrelated", "no relation": "unrelated", "no link": "unrelated", "none": "unrelated",
    "irrelevant": "unrelated", "not relevant": "unrelated",
    "ajeno": "unrelated", "ajena": "unrelated", "alheio": "unrelated", "alheia": "unrelated",
    "no relacionado": "unrelated", "no relacionada": "unrelated", "sin relacion": "unrelated",
    "sin relación": "unrelated", "nao relacionado": "unrelated", "não relacionado": "unrelated",
    "nao relacionada": "unrelated", "não relacionada": "unrelated", "sem relacao": "unrelated",
    "sem relação": "unrelated", "irrelevante": "unrelated",
}
TYPES = ("skill", "knowledge")
TYPE_ALIASES = {
    "skill/competence": "skill", "competence": "skill", "skills": "skill", "skill or competence": "skill",
    "capacidad": "skill", "competencia": "skill", "aptidão": "skill", "aptidao": "skill",
    "competência": "skill", "conocimiento": "knowledge", "conhecimento": "knowledge",
}
REUSE = ("transversal", "cross-sector", "sector-specific", "occupation-specific")
REUSE_ALIASES = {"cross-sectoral": "cross-sector", "cross sectoral": "cross-sector"}
NESTED = {"essential": ("essential", "esencial", "essencial", "esenciales", "essenciais"),
          "optional": ("optional", "opcional", "optativo", "optativos", "opcionales", "opcionais",
                       "facultativo", "facultativos")}
NESTED_KIND = {"skills": ("skills", "skill", "capacidades", "competencias", "competências", "aptidões"),
               "knowledge": ("knowledge", "conocimientos", "conocimiento", "conhecimentos", "conhecimento")}


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def user_text(row):
    return row["messages"][0]["content"]


def blend(strict, soft):
    """The mean of the strict and the lenient reading of one answer."""
    return M.mean([strict, soft])


def flattened(value):
    """{"essential": {"skills": [...], "knowledge": [...]}, "optional":
    {...}} as the four bucket keys, or None when the value is not that
    shape. The same four lists, grouped the other way round."""
    if not isinstance(value, dict):
        return None
    out = {}
    for relation, names in NESTED.items():
        inner = T.get_field(value, relation, aliases=names[1:])
        if not isinstance(inner, dict):
            continue
        for kind, kinds in NESTED_KIND.items():
            found = T.get_field(inner, kind, aliases=kinds[1:])
            if found is not None:
                out["%s_%s" % (relation, kind)] = found
    return out or None


def read_lists(row, output):
    """(object or None, status) for a requirement answer.

    The asked shape is an object with the bucket keys. Also read: the four
    lists nested as {"essential": {"skills", "knowledge"}, "optional": {..}};
    and, for the one-list task, a bare JSON list or an object whose only
    value is a list under another name ({"skills": [...]}).
    """
    keys = list(row["score"]["buckets"])
    single = keys[0] if len(keys) == 1 else None
    prompt = user_text(row)
    obj, status = T.read_object(output, BUCKET_KEYS, list_key=single, prompt=prompt)
    if obj is None:
        values = T.json_values(output, prompt)
        for value, found_status, _ in reversed(values):
            nested = flattened(value)
            if nested is not None:
                return nested, found_status
            if single is not None and isinstance(value, dict) and len(value) == 1 \
                    and isinstance(next(iter(value.values())), list):
                return {single: next(iter(value.values()))}, found_status
    return obj, status


def ratio(hits, total, empty):
    return hits / float(total) if total else empty


def nothing_at_all(concepts):
    """The precision of an empty answer: right when nothing was asked for."""
    return 1.0 if not concepts else 0.0


def concept_words(concepts, lang):
    return [[T.soft_words(f, lang) for f in M.concept_keys(c)] for c in concepts]


def score_lists(row, output):
    block, lang = row["score"], row["lang"]
    obj, status = read_lists(row, output)
    o = obj or {}
    given = M.given_words(block.get("input"), lang)
    out = {}
    hits = n_pred = hits_capped = n_capped = hits_asked = n_asked = 0
    exact_hits = exact_pred = exact_capped = 0
    soft_credit = soft_capped = 0.0
    held = [0, 0]
    seen = [0, 0]
    empty_buckets = []
    all_items, all_concepts, all_room, all_over = [], [], 0, 0
    for key in BUCKET_KEYS:
        b = block["buckets"].get(key)
        if b is None:
            continue
        items = T.as_list(T.get_field(o, key))
        full, expected, cap = b["full"], b["expected"], b["cap"]
        found = M.set_prf(items, [M.concept_keys(c) for c in full], expected=expected,
                          max_items=cap, recall_cap=cap, lang=lang, loose=True)
        exact = M.set_prf(items, [M.concept_keys(c, True) for c in full], expected=expected,
                          max_items=cap, recall_cap=cap, lang=lang)
        room = found["n_expected"]
        soft = M.soft_prf(found, [M.word_sets(x, lang) if isinstance(x, str) else [] for x in items],
                          concept_words(full, lang), recall_cap=room, given=given)
        hits += found["hits"]
        n_pred += found["n_pred"]
        hits_capped += found["hits_expected"]
        n_capped += room
        exact_hits += exact["hits"]
        exact_pred += exact["n_pred"]
        exact_capped += exact["hits_expected"]
        soft_credit += soft["credit"]
        soft_capped += min(soft["credit"], room)
        matched = {i for i in found["assigned"] if i is not None}
        held_out = set(b.get("held_out") or ())
        for i in expected:
            tally = held if i in held_out else seen
            tally[0] += 1 if i in matched else 0
            tally[1] += 1
            hits_asked += 1 if i in matched else 0
            n_asked += 1
        if full:
            out[key + "_f1"] = found["f1"]
        else:
            out[key + "_f1"] = None
            empty_buckets.append(1.0 if not found["n_pred"] else 0.0)
        all_concepts += full
        # The pooled reading takes what each list counted inside its own cap:
        # items beyond a cap are wrong once, in their list, and must not use
        # up the room of the lists behind it.
        all_items += [x for x, state in zip(items, found["status"]) if state != "over"]
        all_over += found["n_over"]
        all_room += room
    for key in BUCKET_KEYS:
        out.setdefault(key + "_f1", None)
    nothing = 1.0 if not n_capped else 0.0
    out["precision"] = ratio(hits, n_pred, nothing)
    out["recall"] = ratio(hits_capped, n_capped, 1.0)
    out["f1"] = M.f1(out["precision"], out["recall"])
    out["recall_asked"] = ratio(hits_asked, n_asked, 1.0)
    out["f1_exact"] = M.f1(ratio(exact_hits, exact_pred, nothing), ratio(exact_capped, n_capped, 1.0))
    out["recall_held_out"] = ratio(held[0], held[1], None)
    out["recall_seen"] = ratio(seen[0], seen[1], None)
    out["empty_respected"] = M.mean(empty_buckets)
    out["soft_precision"] = ratio(soft_credit, n_pred, nothing)
    out["soft_recall"] = ratio(soft_capped, n_capped, 1.0)
    out["soft_f1"] = M.f1(out["soft_precision"], out["soft_recall"])
    if len(block["buckets"]) > 1:
        pooled = M.set_prf(all_items, [M.concept_keys(c) for c in all_concepts], recall_cap=all_room,
                           lang=lang, loose=True)
        pooled["n_pred"] += all_over
        pooled["precision"] = ratio(pooled["hits"], pooled["n_pred"], nothing_at_all(all_concepts))
        pooled["f1"] = M.f1(pooled["precision"], pooled["recall"])
        pooled_soft = M.soft_prf(pooled, [M.word_sets(x, lang) if isinstance(x, str) else [] for x in all_items],
                                 concept_words(all_concepts, lang), recall_cap=all_room, given=given)
        out["pooled_f1"], out["pooled_soft_f1"] = pooled["f1"], pooled_soft["f1"]
        out["f1_blend"] = blend(out["f1"], out["pooled_soft_f1"])
    else:
        out["pooled_f1"] = out["pooled_soft_f1"] = None
        out["f1_blend"] = blend(out["f1"], out["soft_f1"])
    return M.finish(out, obj is not None, status == "clean")


def read_relation(row, output):
    return T.read_class(output, "relation", RELATIONS, RELATION_ALIASES, prompt=user_text(row),
                        key_aliases=RELATION_KEYS)


def score_relevance(row, output):
    found, status = read_relation(row, output)
    gold = row["answer"]["relation"]
    linked = 1.0 if found is not None and (found in LINKED) == (gold in LINKED) else 0.0
    out = {"accuracy": M.correct(found, gold), "linked": linked}
    return M.finish(out, found is not None, status == "clean")


def score_normalise(row, output):
    block, lang, answer = row["score"], row["lang"], row["answer"]
    given = block.get("input")
    obj, status = T.read_object(output, ("skill", "english", "type", "reuse"), prompt=user_text(row))
    o = obj or {}
    named = T.get_field(o, "skill")
    if named is None and block.get("english") is None:
        named = T.get_field(o, "english")          # an English row: the two fields are one
    own = M.label_credit(named, block["skill"], lang, given=given)
    eng = M.label_credit(T.get_field(o, "english"), block.get("english"), "en", given=given)
    out = {
        "skill_exact": own[0], "skill_concept": own[1], "skill_soft": own[2],
        "english_exact": eng[0], "english_concept": eng[1], "english_soft": eng[2],
        "type": M.correct(T.as_class(T.get_field(o, "type"), TYPES, TYPE_ALIASES), answer["type"]),
        "reuse": M.correct(T.as_class(T.get_field(o, "reuse"), REUSE, REUSE_ALIASES), answer["reuse"]),
        "concept": M.mean([own[1], eng[1]]),
        "concept_soft": M.mean([own[2], eng[2]]),
    }
    out["label"] = blend(out["concept"], out["concept_soft"])
    return M.finish(out, obj is not None, status == "clean")


def score_occupations(row, output):
    block, lang = row["score"], row["lang"]
    obj, status = T.read_object(output, ("occupations",), list_key="occupations", prompt=user_text(row))
    items = T.as_list(T.get_field(obj or {}, "occupations"))
    cap = block["cap"]
    essential = list(block["full"])
    every = essential + list(block.get("optional") or ())
    full = [M.concept_keys(c) for c in essential]
    found = M.set_prf(items, full, max_items=cap, lang=lang, loose=True)
    exact = M.set_prf(items, [M.concept_keys(c, True) for c in essential], max_items=cap, lang=lang)
    wanted = list(range(len(essential)))
    linked = M.set_prf(items, [M.concept_keys(c) for c in every], expected=wanted, max_items=cap,
                       lang=lang, loose=True)
    other = M.other_keys(block)
    soft = M.soft_prf(linked, [M.word_sets(x, lang, other=other) if isinstance(x, str) else [] for x in items],
                      concept_words(every, lang), expected=wanted,
                      given=M.given_words(block.get("input"), lang))
    matched = {i for i in found["assigned"] if i is not None}
    held_out = list(block.get("held_out") or ())
    out = {
        "precision": found["precision"], "recall": found["recall"], "f1": found["f1"],
        "f1_exact": exact["f1"],
        "precision_linked": linked["precision"],
        "f1_linked": M.f1(linked["precision"], linked["recall"]),
        "soft_f1": soft["f1"],
        "f1_blend": blend(found["f1"], soft["f1"]),
        "recall_held_out": ratio(len(matched & set(held_out)), len(held_out), None),
    }
    return M.finish(out, obj is not None, status == "clean")


def score_describe(row, output):
    return M.prose_scores(output, row["answer"], row["lang"], row["score"].get("distractors"), user_text(row),
                          row["score"].get("input"))


def score_from_description(row, output):
    block, lang = row["score"], row["lang"]
    obj, status = T.read_object(output, ("skill", "type"), prompt=user_text(row))
    o = obj or {}
    exact, concept, soft = M.label_credit(T.get_field(o, "skill"), block["skill"], lang)
    out = {
        "skill_exact": exact, "skill_concept": concept, "skill_soft": soft,
        "concept": concept, "concept_soft": soft, "label": blend(concept, soft),
        "type": M.correct(T.as_class(T.get_field(o, "type"), TYPES, TYPE_ALIASES), row["answer"]["type"]),
    }
    return M.finish(out, obj is not None, status == "clean")


SCORERS = {
    ROLE: score_lists,
    BUCKET: score_lists,
    RELEVANCE: score_relevance,
    NORMALISE: score_normalise,
    OCCUPATIONS: score_occupations,
    DESCRIBE: score_describe,
    FROM_DESCRIPTION: score_from_description,
}


def score(row, output):
    """The metrics of one row for one raw output: {name: float in [0, 1] or
    None when the metric does not apply to the row}. Always has 'parsed',
    'format_clean' and the task's primary, strict and lenient metrics. Never
    raises on an output."""
    return SCORERS[row["task"]](row, output if isinstance(output, str) else "")


def classes(row, output):
    """{field: [gold class, class read from the output or None]} for the
    class fields of the row's task; {} for a task without one."""
    task, answer = row["task"], row["answer"]
    output = output if isinstance(output, str) else ""
    if task == RELEVANCE:
        return {"relation": [answer["relation"], read_relation(row, output)[0]]}
    if task in (NORMALISE, FROM_DESCRIPTION):
        obj, _ = T.read_object(output, ("skill", "english", "type", "reuse"), prompt=user_text(row))
        o = obj or {}
        out = {"type": [answer["type"], T.as_class(T.get_field(o, "type"), TYPES, TYPE_ALIASES)]}
        if task == NORMALISE:
            out["reuse"] = [answer["reuse"], T.as_class(T.get_field(o, "reuse"), REUSE, REUSE_ALIASES)]
        return out
    return {}


# ---------------------------------------------------------------------------
# annotate (build time)
# ---------------------------------------------------------------------------

def bucket_of(relation, skill_type):
    return "%s_%s" % (relation, "skills" if skill_type == "skill/competence" else "knowledge")


def requirement_uris(occ):
    """bucket key -> the skills ESCO links to an occupation in that bucket.

    As gold.requirements does it: relation rows without a skill type (the
    DigComp headings) are left out, and the bucket follows the type of the
    skill itself.
    """
    from lib import esco
    by_occ, _ = esco.relations()
    table = esco.skills("en")
    out = {key: [] for key in BUCKET_KEYS}
    for skill, relation, row_type in by_occ.get(occ, ()):
        if row_type and table[skill]["skillType"]:
            out[bucket_of(relation, table[skill]["skillType"])].append(skill)
    return out


def ordered_concepts(S, kind, lang, uris, labels, prompt, what):
    """The concepts of `uris` in the order of `labels` (preferred labels as
    the gold builder wrote them), concepts with one preferred label merged.
    Returns (concepts, uri -> index). Raises when the two do not cover each
    other: the source and the gold report would then disagree."""
    by_key = {}
    for uri in sorted(uris):
        by_key.setdefault(T.fold(S.pref(kind, lang, uri), lang), []).append(uri)
    order, used = [], set()
    for label in labels:
        key = T.fold(label, lang)
        if key not in by_key:
            raise ValueError("%s: label %r is not among the concepts" % (what, label))
        if key not in used:
            used.add(key)
            order += by_key[key]
    if len(order) != len(set(uris)):
        raise ValueError("%s: %d concepts, %d reached by the labels" % (what, len(set(uris)), len(order)))
    concepts, place = S.merged([S.target(kind, lang, u, prompt) for u in order])
    return concepts, dict(zip(order, place))


def indices(concepts, labels, lang, what):
    """The index of the concept each label is the preferred label of."""
    where = {}
    for i, c in enumerate(concepts):
        for form in c["pref"]:
            where.setdefault(form, i)
    out = []
    for label in labels:
        key = T.fold(label, lang)
        if key not in where:
            raise ValueError("%s: answer label %r is not in the full list" % (what, label))
        if where[key] not in out:
            out.append(where[key])
    return out


def annotate_lists(row, S, prompt, tags):
    from lib.split import TRAIN, skill_split
    lang = row["lang"]
    occ, = S.occupations_of(row)
    report, split = S.scoring_report()[row["id"]], skill_split()
    uris = requirement_uris(occ)
    buckets, over, n_expected, n_held = {}, False, 0, 0
    for key in BUCKET_KEYS:
        if key not in row["answer"]:
            continue
        what = "%s %s %s" % (row["task"], row["id"], key)
        concepts, place = ordered_concepts(S, S.SKILL, lang, uris[key], report["full"][key], prompt, what)
        expected = indices(concepts, row["answer"][key], lang, what)
        held_out = sorted({place[u] for u in uris[key] if split[u] != TRAIN})
        if sorted(held_out) != sorted(indices(concepts, report["held_out"][key], lang, what)):
            raise ValueError("%s: held-out members differ from the gold report" % what)
        cap = SKILL_CAP if key.endswith("skills") else KNOWLEDGE_CAP
        over = over or len(concepts) > cap
        n_expected += len(expected)
        n_held += len(set(expected) & set(held_out))
        buckets[key] = {"full": concepts, "expected": expected, "held_out": held_out, "cap": cap}
    share = n_held / float(n_expected) if n_expected else 0.0
    tags.update(band="over cap" if over else "within cap", hard=S.yes(over), group=S.minor_group(occ),
                held_out_items="none" if not n_held else "most" if share >= 0.5 else "some")
    return {"input": S.pref(S.OCCUPATION, lang, occ), "unit": occ, "buckets": buckets}


def annotate_relevance(row, S, prompt, tags):
    occ, = S.occupations_of(row)
    band = S.scoring_report()[row["id"]]["breadth"]
    tags.update(band=band, hard=S.yes(band != "31-100"), group=S.minor_group(occ))
    return {"unit": occ}


def annotate_normalise(row, S, prompt, tags):
    from gold import requirements as G
    lang, user = row["lang"], S.user_text(row)
    uri, = S.skills_of(row)
    phrase = next((p for p in G.skill_labels(lang, uri)
                   if G.prompt(NORMALISE, lang, uri + "|" + p, phrase=p) == user), None)
    if phrase is None:
        raise ValueError("skill-normalise %s: no label of the skill gives its prompt" % row["id"])
    band = "inflection" if G.only_inflects(phrase, G.skills(lang)[uri].label) else "other wording"
    tags.update(band=band, hard=S.yes(band == "other wording"))
    return {
        "input": phrase, "unit": uri,
        "skill": S.target(S.SKILL, lang, uri, prompt, other=True),
        "english": None if lang == "en" else S.target(S.SKILL, "en", uri, prompt, other=True),
    }


def annotate_occupations(row, S, prompt, tags):
    from lib import esco
    from lib.split import TRAIN, occupation_split
    lang, what = row["lang"], "skill-occupations " + row["id"]
    uri, = S.skills_of(row)
    shown, split = S.occupations_of(row), occupation_split()
    _, by_skill = esco.relations()
    essential = {o for o, relation, kind in by_skill[uri] if kind and relation == "essential"}
    if essential != set(shown):
        raise ValueError("%s: the row's occupations are not the skill's essential ones" % what)
    full, place = ordered_concepts(S, S.OCCUPATION, lang, shown, row["answer"]["occupations"], prompt, what)
    taken = {tuple(c["pref"]) for c in full}
    optional = []
    for o in sorted(o for o, relation, kind in by_skill[uri] if kind and relation == "optional"):
        target = S.target(S.OCCUPATION, lang, o, prompt)
        if tuple(target["pref"]) not in taken:
            taken.add(tuple(target["pref"]))
            optional.append(target)
    band = "2-3 occupations" if len(full) <= 3 else "4-8 occupations"
    from lib.split import skill_split
    tags.update(band=band, hard=S.yes(len(full) > 3),
                skill="held-out" if skill_split()[uri] != TRAIN else "seen")
    linked = sorted(o for o, relation, kind in by_skill[uri] if kind)
    return {
        "input": S.pref(S.SKILL, lang, uri), "unit": uri, "cap": OCCUPATION_CAP,
        "full": full, "optional": optional,
        "other": S.other_labels(S.OCCUPATION, lang, linked, full + optional, M.SOFT_MIN, above=True),
        "held_out": sorted({place[o] for o in shown if split[o] != TRAIN}),
    }


def annotate_describe(row, S, prompt, tags):
    uri, = S.skills_of(row)
    long = len(row["answer"].split()) > LONG_DESCRIPTION_WORDS
    tags.update(band="long" if long else "short", hard=S.yes(long))
    return {"input": S.pref(S.SKILL, row["lang"], uri), "unit": uri}


def annotate_from_description(row, S, prompt, tags):
    from gold import requirements as G
    uri, = S.skills_of(row)
    band = S.scoring_report()[row["id"]]["label_words_left"]
    tags.update(band=band, hard=S.yes(band != "all"))
    skill = G.skills(row["lang"])[uri]
    return {"unit": uri, "text": S.shown(row, G.mask_label(G.prose(skill.description), skill.label)),
            "skill": S.target(S.SKILL, row["lang"], uri, prompt, other=True)}


ANNOTATORS = {
    ROLE: annotate_lists,
    BUCKET: annotate_lists,
    RELEVANCE: annotate_relevance,
    NORMALISE: annotate_normalise,
    OCCUPATIONS: annotate_occupations,
    DESCRIBE: annotate_describe,
    FROM_DESCRIPTION: annotate_from_description,
}


def annotate(row):
    """The 'score' block of one gold eval row: everything score() needs
    beyond the row itself, 'input' (the phrase the prompt asks about, where
    echoing it could be mistaken for an answer), 'unit' (the concept the row
    is about) and 'tags'. Reads ESCO, the split and the gold scoring report,
    and checks them against each other."""
    from evalset import sources as S
    tags = {"kind": S.kind_of(row)}
    prompt = S.padded(S.user_text(row), row["lang"])
    block = ANNOTATORS[row["task"]](row, S, prompt, tags)
    block["tags"] = tags
    return block
