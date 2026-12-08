"""Metric primitives and aggregation helpers.

Pure: standard library and score.text only; no file access. Runs unchanged on
Python 3.9 and 3.12 and gives the same numbers on both (the bootstrap draws
only from random.Random(seed).random(), whose stream is fixed across
versions).

Every per-row metric is a float in [0, 1], or None when it does not apply to
the row. None is never a zero: the helpers here leave it out of every mean.

Lists scored as sets
  set_prf(pred_items, full_accept, expected=None, max_items=None,
          recall_cap=None, lang=None, loose=False) -> dict
  soft_prf(found, pred_words, concept_words, expected=None,
           recall_cap=None, given=None) -> word-overlap P, R, F1
  word_sets(item, lang, given=None, other=()) -> the content-word sets of a
      predicted item (none for the input copied out or another concept's
      preferred label)
  other_keys(target) -> the loose keys of other concepts' preferred labels
  f1(precision, recall) -> float

Labels and codes
  label_credit(value, target, lang=None, bag=False, given=None)
      -> (exact, concept, soft)
  concept_keys(concept, exact=False) -> frozenset of forms
  depth(level_scores) -> float or None
  code_scores(pred, gold, scheme) -> {'isco_4': .., .., 'isco_depth': ..}

One row
  finish(out, parsed, clean) -> the row's metrics with 'parsed', 'format_clean'
  prose_scores(output, reference, lang, distractors=None, prompt=None)
      -> chrf_contrast, chrf, token_f1, rouge_l, flags

Classes
  correct(pred, gold) -> 1.0 | 0.0
  accuracy(golds, preds) -> float or None
  class_report(golds, preds, classes=None) -> dict

Prose
  chrf(hypothesis, reference, n=6, beta=CHRF_BETA) -> float
  chrf_contrast(hypothesis, reference, distractors) -> float
  token_f1(hypothesis, reference, lang=None) -> float
  rouge_l(hypothesis, reference, lang=None) -> float

Aggregation
  mean(values) -> float or None
  macro_mean(groups) -> float or None
  mean_by(pairs) -> {group: {'mean': .., 'n': ..}}
  summarise(score_dicts) -> {metric: {'mean': .., 'n': ..}}
  rounded(value, places=6) -> the same structure, floats rounded

Bootstrap (percentile intervals, seeded with a string)
  bootstrap_mean(values, seed, n_resamples=1000, alpha=0.05) -> dict
  bootstrap_stratified(groups, seed, n_resamples=1000, alpha=0.05) -> dict
  bootstrap_paired(a, b, seed, n_resamples=1000, alpha=0.05) -> dict
  bootstrap_paired_stratified(groups_a, groups_b, seed, ...) -> dict
  bootstrap_clusters(groups, seed, n_resamples=1000, alpha=0.05) -> dict
      The interval the reports print: whole clusters of rows are resampled
      (a held-out family, a skill), because rows about one concept are right
      or wrong together. No interval with fewer than MIN_CLUSTERS clusters.
  bootstrap_clusters_paired(groups, seed, ...) -> dict
"""
import hashlib
import random
import unicodedata
from collections import Counter
from functools import lru_cache

from . import text as _text

__all__ = [
    "set_prf", "f1", "label_credit", "concept_keys", "depth", "code_scores",
    "finish", "prose_scores", "without_given", "given_words", "other_keys", "names_other", "OTHER_MIN",
    "overlap", "soft_prf", "word_sets",
    "correct", "accuracy", "class_report",
    "chrf", "chrf_contrast", "token_f1", "rouge_l", "CHRF_BETA", "SOFT_MIN",
    "mean", "macro_mean", "mean_by", "summarise", "rounded",
    "bootstrap_mean", "bootstrap_stratified", "bootstrap_paired",
    "bootstrap_paired_stratified", "bootstrap_clusters", "bootstrap_clusters_paired",
    "percentile", "UNREADABLE", "MIN_CLUSTERS",
]


# ---------------------------------------------------------------------------
# Lists scored as sets
# ---------------------------------------------------------------------------

def f1(precision, recall):
    """Harmonic mean of precision and recall; 0.0 when both are 0."""
    if precision is None or recall is None:
        return None
    total = precision + recall
    return 2.0 * precision * recall / total if total > 0 else 0.0


LOOSE = "~"       # prefix of a loose key, so it never equals a folded form


def _item_keys(item, lang, loose=False):
    if isinstance(item, str):
        found = _text.readings(item, lang)
        if loose:
            found = found + [LOOSE + _text.loose_key(r, lang) for r in found]
        return found
    if isinstance(item, (list, tuple, set, frozenset)):
        return [k for k in item if isinstance(k, str) and k]
    return []


def set_prf(pred_items, full_accept, expected=None, max_items=None,
            recall_cap=None, lang=None, loose=False):
    """Precision, recall and F1 of a predicted label list scored as a set.

    pred_items   the model's list, in its order. A str is a raw label and is
                 read with score.text.readings(item, lang) (folded, either
                 half of a gender pair); a list/tuple/set is taken as keys
                 that are already folded. Anything else, and '', is an
                 unreadable item: it is counted, and it is wrong.
    full_accept  the FULL list of correct concepts for this field, each given
                 as an iterable of its accepted folded forms
                 (score.text.accept_forms). Precision is judged against all
                 of it: a model that names a correct item the capped gold
                 answer left out is right.
    expected     indices into full_accept of the concepts the prompt asked
                 for (the capped target). Recall is the share of these that
                 were named. When None, recall is against the whole of
                 full_accept, or, with recall_cap, against the best a list of
                 that length can do: min(hits, R) / R with
                 R = min(recall_cap, len(full_accept)).
    max_items    the longest list the prompt allowed. Distinct predictions
                 beyond it are counted as wrong and cannot be hits, so
                 dumping hundreds of labels cannot win.
    recall_cap   the number of items the prompt asked for at most. Recall is
                 then min(hits, R) / R with R = min(recall_cap, number of
                 correct concepts): ANY correct items up to the cap are a
                 complete answer. Which of them the capped gold answer kept
                 follows a count the model cannot see. With `expected` as
                 well, R is at most the length of the gold answer (which is
                 that cap's worth except where the source dropped an item),
                 and 'recall_asked' still reports the share of the gold
                 answer's own items that were named.
    loose        when True an item also names a concept by a form that
                 differs from an accepted one only by an article, a plural
                 or a spelling variant (score.text.loose_key in `lang`).
                 Applies to str items and to forms; keys given ready-made
                 are compared as they are.

    Counting. Predictions are taken in order. One that names a concept
    already named is a repeat and is dropped: a concept counts once, and
    saying it twice neither helps nor hurts. One that names no concept is
    wrong; the same wrong key twice counts once, but every unreadable item
    (no key at all: null, {}, a number where a label was asked) counts, so
    junk never shortens a list. Order is never scored (the source order is
    by a count the model cannot see).

    Edge cases. Nothing correct exists and nothing is predicted: precision,
    recall and F1 are 1.0. Nothing correct exists and something is predicted:
    precision 0.0, recall 1.0, F1 0.0. Something correct exists and nothing is
    predicted: all 0.0 (precision is 0.0 here, not undefined, so an empty or
    unreadable answer never scores above zero).

    Returns {'precision', 'recall', 'f1'} as floats, the counts 'hits'
    (distinct correct concepts within max_items), 'hits_expected',
    'n_expected' (the recall's numerator and denominator), 'recall_asked'
    (against `expected`; None without it), 'n_pred' (distinct predictions),
    'n_over' (those beyond max_items), 'assigned': for each item of
    pred_items the index of the concept it was credited with, or None, and
    'status': for each item 'hit', 'repeat', 'wrong', 'again' (a wrong item
    said twice) or 'over' (beyond max_items).
    """
    concepts = [frozenset(c) if not isinstance(c, str) else frozenset([c])
                for c in (full_accept or ())]
    index = {}
    for i, forms in enumerate(concepts):
        for form in forms:
            index.setdefault(form, []).append(i)
            if loose:
                index.setdefault(LOOSE + _text.loose_key(form, lang), []).append(i)
    n_full = len(concepts)
    if expected is None:
        expected_set = None
    else:
        expected_set = {i for i in expected if isinstance(i, int) and 0 <= i < n_full}

    matched, wrong_keys = set(), set()
    assigned, status, n_pred, n_over, hits = [], [], 0, 0, 0
    for item in (pred_items or ()):
        keys = _item_keys(item, lang, loose)
        candidates = []
        for k in keys:
            for i in index.get(k, ()):
                if i not in candidates:
                    candidates.append(i)
        if candidates:
            free = [i for i in candidates if i not in matched]
            if not free:
                assigned.append(None)          # a repeat of a named concept
                status.append("repeat")
                continue
            n_pred += 1
            if max_items is not None and n_pred > max_items:
                n_over += 1
                assigned.append(None)
                status.append("over")
                continue
            matched.add(free[0])
            hits += 1
            assigned.append(free[0])
            status.append("hit")
        else:
            key = keys[0] if keys else None
            if key is not None and key in wrong_keys:
                assigned.append(None)          # the same wrong item again
                status.append("again")
                continue
            if key is not None:
                wrong_keys.add(key)            # an unreadable item has no key: each one counts
            n_pred += 1
            if max_items is not None and n_pred > max_items:
                n_over += 1
                status.append("over")
            else:
                status.append("wrong")
            assigned.append(None)

    if n_pred:
        precision = hits / float(n_pred)
    else:
        precision = 1.0 if n_full == 0 else 0.0

    recall_asked = None
    if expected_set is not None:
        recall_asked = len(matched & expected_set) / float(len(expected_set)) if expected_set else 1.0
    if recall_cap is not None:
        n_expected = min(int(recall_cap), n_full)
        if expected_set is not None:
            n_expected = min(n_expected, len(expected_set))
        hits_expected = min(hits, n_expected)
    elif expected_set is not None:
        n_expected = len(expected_set)
        hits_expected = len(matched & expected_set)
    else:
        n_expected = n_full
        hits_expected = hits
    recall = hits_expected / float(n_expected) if n_expected else 1.0

    return {
        "precision": precision, "recall": recall, "f1": f1(precision, recall),
        "hits": hits, "hits_expected": hits_expected, "n_expected": n_expected,
        "recall_asked": recall_asked, "n_pred": n_pred, "n_over": n_over,
        "assigned": assigned, "status": status,
    }


# ---------------------------------------------------------------------------
# One label, one code
# ---------------------------------------------------------------------------

def concept_keys(concept, exact=False):
    """The folded forms of one concept as stored in a 'score' block.

    A concept is {'pref': [forms of its preferred label], 'alt': [forms of
    its other labels]} (built by evalset.sources.target). With exact=True only
    the preferred forms count.
    """
    if not isinstance(concept, dict):
        return frozenset()
    forms = list(concept.get("pref") or ())
    if not exact:
        forms += list(concept.get("alt") or ())
    return frozenset(f for f in forms if isinstance(f, str) and f)


OTHER_MIN = 0.5     # overlap from which another concept's preferred label is listed


def other_keys(target):
    """The loose keys (score.text.loose_key) of the preferred labels of
    OTHER concepts that share at least half their content words (OTHER_MIN)
    with a label of this one, as stored in a 'score' block under 'other'
    (evalset.sources.other_labels). A value with one of these keys among
    its readings names that other concept: it earns no word-overlap credit.
    `target` is a concept, or a block that holds 'other'. Empty for a block
    built without them."""
    if not isinstance(target, dict):
        return frozenset()
    found = target.get("other")
    return _frozen(tuple(found)) if found else frozenset()


def names_other(found, other, lang=None, bag=False):
    """True when one of the folded readings `found` has a key in `other`."""
    return bool(other) and any(_text.loose_key(r, lang, bag) in other for r in found)


@lru_cache(maxsize=4096)
def _frozen(keys):
    return frozenset(k for k in keys if isinstance(k, str))


def given_words(given, lang):
    """The content words of the input a row gives (its title or phrase)."""
    if not isinstance(given, str) or not given:
        return frozenset()
    words = set()
    for r in _text.readings(given, lang):
        words |= _text.soft_words(r, lang)
    return frozenset(words)


def _is_echo(reading, given, lang, bag=False):
    """True when a folded reading is the row's input again: the same loose
    key (an article, a plural, a spelling apart) or its other gender."""
    if not isinstance(given, str) or not given:
        return False
    key = _text.loose_key(reading, lang, bag)
    for g in _text.readings(given, lang):
        if key == _text.loose_key(g, lang, bag) or _text.gender_twin(reading, g):
            return True
    return False


def _is_given(word, given):
    """True when a content word is one of the input's, or the other gender of
    one ('asesor' when the input says 'asesora')."""
    if word in given:
        return True
    return any(_text.gender_twin(word, g) for g in given)


def overlap(a, b, given=frozenset()):
    """Word-set F1 of two labels' content words, 0.0 when every word they
    share is a word of the row's input (`given`) or its other gender:
    repeating the input, or dressing it up as a 'masculine/feminine' pair,
    names nothing."""
    if not a or not b:
        return 0.0
    common = a & b
    if not common:
        return 0.0
    if given and all(_is_given(w, given) for w in common):
        return 0.0
    return 2.0 * len(common) / (len(a) + len(b))


def label_credit(value, target, lang=None, bag=False, given=None):
    """(exact, concept, soft) for one label field, each in [0, 1].

    exact    1.0 when a reading of the model's value (score.text.readings:
             folded, either half of a gender pair, both halves in any order,
             a leading article or a trailing '(ESCO)' set aside) is a form of
             the concept's PREFERRED label.
    concept  1.0 when it is a form of any label the source lists for that
             concept in that language, or differs from one only by an
             article, a plural or a spelling variant (score.text.loose_key;
             with bag=True also by word order, for titles such as 'Packers
             and Packagers, Hand'). A reading that is the row's input again
             (`given`: the same loose key, or its other gender) earns this
             only through the preferred label: copying the title names
             nothing, and a preferred label is right however it was reached.
    soft     partial credit for a label in other words: the best word-set F1
             between the content words of any reading and of any accepted
             form (score.text.soft_words: articles, prepositions, plurals
             and spelling variants do not count; a 'masculine/feminine'
             value is compared one gender at a time), 0.0 when the shared words
             are all words of the input, and 0.0 for a value one of whose
             readings is the preferred label of ANOTHER concept (the
             target's 'other' keys, see other_keys): 'landscape designer'
             for 'landscape gardener' names a different occupation, it is
             not the right one in other words. 1.0 whenever concept is 1.0.
    exact implies concept implies soft = 1.0. A missing target (None) gives
    (None, None, None): the field does not apply to the row. A value that is
    missing, not text or empty scores (0.0, 0.0, 0.0).
    """
    if target is None:
        return None, None, None
    pref, every = concept_keys(target, exact=True), concept_keys(target)
    found = _text.readings(value, lang)
    exact = 1.0 if any(r in pref for r in found) else 0.0
    concept = exact
    if not concept and found:
        loose_pref = {_text.loose_key(f, lang, bag) for f in pref}
        loose_every = {_text.loose_key(f, lang, bag) for f in every}
        for r in found:
            key = _text.loose_key(r, lang, bag)
            if key in loose_pref:
                concept = 1.0
                break
            if (r in every or key in loose_every) and not _is_echo(r, given, lang, bag):
                concept = 1.0
                break
    soft = concept
    if not soft and found:
        seen = given_words(given, lang)
        forms = [_text.soft_words(f, lang) for f in every]
        if names_other(found, other_keys(target), lang, bag):
            found = ()                         # the preferred label of another concept
        for r in (_text.readings(value, lang, single=True) if found else ()):
            words = _text.soft_words(r, lang)
            for form in forms:
                score = overlap(words, form, seen)
                if score > soft:
                    soft = score
    return exact, concept, soft


def depth(level_scores):
    """One number for a code compared by prefix: the mean of the per-level
    scores of score.text.code_prefix_score that apply. ISCO '2142' against
    '2141' is right at 1, 2 and 3 digits and wrong at 4: 0.75. None when no
    level applies (the gold is not a code)."""
    if not isinstance(level_scores, dict):
        return None
    return mean(level_scores.values())


def code_scores(pred, gold, scheme):
    """The per-level scores of one predicted code under their report names:
    'isco_4' .. 'isco_1' and 'isco_depth' for scheme 'isco'; 'soc_8', 'soc_6',
    'soc_5', 'soc_3', 'soc_2' and 'soc_depth' for scheme 'soc' (O*NET-SOC
    occupation, detailed SOC occupation, broad, minor and major group)."""
    levels = _text.code_prefix_score(pred, gold, scheme=scheme)
    out = {"%s_%d" % (scheme, lv): levels[lv] for lv in levels}
    out[scheme + "_depth"] = depth(levels)
    return out


# ---------------------------------------------------------------------------
# One row
# ---------------------------------------------------------------------------

def finish(out, parsed, clean):
    """The metrics of one row with the two reading flags added.

    parsed        1.0 when the output could be read in the asked shape.
    format_clean  1.0 when, besides, the output was exactly that and nothing
                  else (no fence, no sentence around it, no repair).
    An output that could not be read scores 0.0 on every metric that applies
    to the row. None stays None: whether a metric applies depends on the gold
    row only, never on the output.
    """
    if not parsed:
        out = {k: (None if v is None else 0.0) for k, v in out.items()}
    out["parsed"] = 1.0 if parsed else 0.0
    out["format_clean"] = 1.0 if parsed and clean else 0.0
    return out


def without_given(text, given, lang=None, may_be_empty=False):
    """`text` without the words of the row's input: every word whose loose
    form (score.text.loose_key: plural and spelling folded away) is a content
    word of `given`, the title or phrase the prompt asks about. A
    description repeats its title, so a bare echo of the title would
    otherwise overlap with the reference and with no other text. When
    nothing would be left: '' with may_be_empty (an answer that only repeats
    the title says nothing), else the text itself (a reference stays a
    reference). The text itself when there is no input."""
    if not isinstance(text, str) or not given:
        return text or ""
    words = given_words(given, lang)
    if not words:
        return text
    kept, content = [], False
    for w in text.split():
        mine = _text.content_words(w, lang)
        if mine and all(_is_given(x, words) for x in mine):
            continue
        kept.append(w)
        content = content or bool(mine)
    if not content:
        return "" if may_be_empty else text
    return " ".join(kept)


def prose_scores(output, reference, lang=None, distractors=None, prompt=None, given=None):
    """The metrics of a prose answer against its reference text:
    chrf_contrast (see chrf_contrast; equal to chrf when the row has no
    distractors), chrf, token_f1 and rouge_l, with parsed (some text was
    written) and format_clean (the output was the text itself: no label,
    quotes, fence or JSON around it, which score.text.clean_prose would have
    removed). `prompt` is the row's user text: a copy of it in front of the
    answer is set aside. `given` is the title or phrase the prompt asks
    about: chrf_contrast compares the texts without its words
    (without_given), so that repeating the title earns nothing; the other
    three metrics compare the texts as written."""
    text = _text.clean_prose(output, prompt)
    own = chrf(text, reference)
    if given and text:
        contrast = chrf_contrast(without_given(text, given, lang, may_be_empty=True),
                                 without_given(reference, given, lang),
                                 [without_given(d, given, lang) for d in (distractors or ())])
    else:
        contrast = chrf_contrast(text, reference, distractors, own=own)
    out = {
        "chrf_contrast": contrast,
        "chrf": own,
        "token_f1": token_f1(text, reference, lang),
        "rouge_l": rouge_l(text, reference, lang),
    }
    raw = output.strip() if isinstance(output, str) else ""
    return finish(out, bool(text), text == raw)


SOFT_MIN = 0.5      # a word overlap must be ABOVE this to count in a list


def word_sets(item, lang=None, given=None, other=(), bag=False):
    """The content-word sets of one predicted list item, one per reading,
    for word-overlap credit (soft_prf), one gender at a time
    (score.text.readings, single=True). A reading earns none, and gives no
    set, when it is the row's input again (`given`: the same loose key or
    its other gender); the item gives none at all when one of its readings
    is the preferred label of another concept (`other`: loose keys, see
    other_keys)."""
    found = _text.readings(item, lang)
    if names_other(found, other, lang, bag):
        return []
    return [_text.soft_words(r, lang) for r in _text.readings(item, lang, single=True)
            if not (given and _is_echo(r, given, lang, bag))]


def soft_prf(found, pred_words, concept_words, expected=None, recall_cap=None, given=None,
             minimum=SOFT_MIN):
    """Word-overlap precision, recall and F1 of a label list: the strict
    result of set_prf plus partial credit for items that name a concept in
    other words.

    found          the result of set_prf for the same items and concepts.
    pred_words     for each predicted item, the content-word sets of its
                   readings (word_sets), in the order of the items.
    concept_words  for each concept, the content-word sets of its accepted
                   forms.
    Every item set_prf counted as a hit stays a hit worth 1.0. Each item it
    counted as wrong (inside the limit of items) may then be paired with ONE
    concept that no item named, by its best word-set F1 (overlap; 0.0 when
    the shared words are all words of `given`, the row's input). Pairs are
    made best first and each concept and item is used once, so one vague
    phrase cannot be credited against many concepts. An overlap must be
    above `minimum` (0.5): in a list the best of many concepts is taken, and
    'manage staff' against 'manage budgets' is half its words by chance.
    Items beyond the limit, repeats and unreadable items earn nothing.

    precision = (hits + sum of overlaps) / items counted, the same count of
    items as in set_prf. recall is the same sum over the items asked for:
    with recall_cap, min(sum, R) / R as in set_prf; else with `expected`,
    over the expected concepts only; else over all concepts. Soft scores
    are never below the strict ones. Empty against empty is 1.0. 'credit'
    is the sum itself (hits plus overlaps), for pooling several lists.
    """
    status, assigned = found["status"], found["assigned"]
    taken = {i for i in assigned if i is not None}
    seen = given or frozenset()
    pairs = []
    for i, state in enumerate(status):
        if state != "wrong" or i >= len(pred_words):
            continue
        for j, forms in enumerate(concept_words):
            if j in taken:
                continue
            best = 0.0
            for words in pred_words[i]:
                for form in forms:
                    score = overlap(words, form, seen)
                    if score > best:
                        best = score
            if best > minimum:
                pairs.append((-best, i, j))
    pairs.sort()
    used_items, credit = set(), {}
    for negative, i, j in pairs:
        if i in used_items or j in credit:
            continue
        used_items.add(i)
        credit[j] = -negative
    n_full, n_pred = len(concept_words), found["n_pred"]
    total = found["hits"] + sum(credit.values())
    if n_pred:
        precision = total / float(n_pred)
    else:
        precision = 1.0 if n_full == 0 else 0.0
    if recall_cap is not None:
        n = min(int(recall_cap), n_full)
        recall = min(total, n) / float(n) if n else 1.0
    elif expected is not None:
        wanted = {i for i in expected if isinstance(i, int) and 0 <= i < n_full}
        got = len(taken & wanted) + sum(v for j, v in credit.items() if j in wanted)
        recall = got / float(len(wanted)) if wanted else 1.0
    else:
        recall = total / float(n_full) if n_full else 1.0
    return {"precision": precision, "recall": recall, "f1": f1(precision, recall), "credit": total}


# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

# The confusion-table column of a prediction that named no class. Not 'none',
# which is a real class of one task.
UNREADABLE = "(unreadable)"

def correct(pred, gold):
    """Per-row correctness of a class: 1.0 when equal, else 0.0. A prediction
    of None (unreadable, or not one of the classes) is wrong."""
    return 1.0 if pred is not None and pred == gold else 0.0


def accuracy(golds, preds):
    """Share of rows whose predicted class equals the gold class; None when
    there are no rows. A None prediction is wrong."""
    golds, preds = list(golds), list(preds)
    if len(golds) != len(preds):
        raise ValueError("accuracy: golds and preds differ in length")
    if not golds:
        return None
    return sum(correct(p, g) for g, p in zip(golds, preds)) / float(len(golds))


def class_report(golds, preds, classes=None):
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion
    counts for a class task over many rows.

    A None prediction belongs to no class: it is a miss for its gold class and
    a false positive for none. `classes` fixes the classes and their order;
    by default they are the classes that occur in the gold, sorted.

    macro_f1 is the unweighted mean of the F1 of every class that has at
    least one gold row. A class with no gold row has no recall, so it is left
    out of the mean rather than counted as zero; its false positives still
    lower the precision of nothing but itself, and they lower accuracy.

    Returns {'accuracy', 'macro_f1', 'n', 'unreadable' (count of None
    predictions), 'per_class': {c: {'precision','recall','f1','support',
    'predicted'}}, 'confusion': {gold: {pred or UNREADABLE: count}}},
    where UNREADABLE is the string '(unreadable)'.
    Per-class precision is None when the class was never predicted, recall
    None when it has no gold row; F1 is 0.0 for a class with gold rows that
    was never predicted correctly.
    """
    golds, preds = list(golds), list(preds)
    if len(golds) != len(preds):
        raise ValueError("class_report: golds and preds differ in length")
    if classes is None:
        classes = sorted(set(golds), key=str)
    else:
        classes = list(classes)
    tp, gold_n, pred_n = Counter(), Counter(), Counter()
    confusion = {}
    for g, p in zip(golds, preds):
        gold_n[g] += 1
        if p is not None:
            pred_n[p] += 1
            if p == g:
                tp[g] += 1
        row = confusion.setdefault(str(g), {})
        key = UNREADABLE if p is None else str(p)
        row[key] = row.get(key, 0) + 1
    per_class, f1s = {}, []
    for c in classes:
        precision = tp[c] / float(pred_n[c]) if pred_n[c] else None
        recall = tp[c] / float(gold_n[c]) if gold_n[c] else None
        if gold_n[c]:
            score = f1(precision or 0.0, recall)
            f1s.append(score)
        else:
            score = None
        per_class[str(c)] = {"precision": precision, "recall": recall, "f1": score,
                             "support": gold_n[c], "predicted": pred_n[c]}
    return {
        "accuracy": accuracy(golds, preds),
        "macro_f1": mean(f1s),
        "n": len(golds),
        "unreadable": sum(1 for p in preds if p is None),
        "per_class": per_class,
        "confusion": confusion,
    }


# ---------------------------------------------------------------------------
# Prose
# ---------------------------------------------------------------------------

CHRF_BETA = 1.0
_CHRF_ORDERS = 6


@lru_cache(maxsize=8192)
def _profile(text):
    """The character n-gram counts (orders 1..6) of a text as chrf compares
    it: NFKC, case folded, accents removed, whitespace removed."""
    s = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text).casefold())
    s = "".join(c for c in s if not unicodedata.combining(c) and not c.isspace())
    return tuple(Counter(s[i:i + k] for i in range(len(s) - k + 1)) for k in range(1, _CHRF_ORDERS + 1))


def chrf(hypothesis, reference, n=_CHRF_ORDERS, beta=CHRF_BETA):
    """chrF: character n-gram F-score (Popović 2015), in [0, 1].

    For each order k = 1..n, the precision and recall of the hypothesis's
    character k-grams against the reference's, with clipped counts. The
    precisions and the recalls are averaged over the orders, and the score is
    F_beta of the two averages: (1 + beta^2) P R / (beta^2 P + R).

    As in the reference implementations, whitespace is removed before the
    n-grams are taken and an order for which either text is too short to
    have any n-gram is left out of the averages.

    Deviations from the published score, each for a stated reason:
      - reported in [0, 1], not 0..100;
      - beta = 1 (chrF1), not the usual 2. With beta = 2 recall counts four
        times precision, so a longer answer scores higher whatever it says:
        measured on the test set, three unrelated descriptions in a row beat
        one, and the reference followed by three unrelated texts beat the
        first half of the reference. beta = 1 gives padding no such reward;
      - case and accents are folded away (as for labels): an answer in
        capitals, or typed without accents, says the same thing;
      - both texts are first put in Unicode NFKC;
      - two empty texts score 1.0 (one empty text scores 0.0), where the
        definition is undefined.
    This is the sentence-level score of one hypothesis against one reference.
    At most 6 orders are compared.
    """
    h_all, r_all = _profile(hypothesis or ""), _profile(reference or "")
    if not h_all[0] and not r_all[0]:
        return 1.0
    if not h_all[0] or not r_all[0]:
        return 0.0
    sum_p = sum_r = 0.0
    orders = 0
    for k in range(min(n, _CHRF_ORDERS)):
        h, r = h_all[k], r_all[k]
        n_hyp, n_ref = sum(h.values()), sum(r.values())
        if n_hyp == 0 or n_ref == 0:
            continue
        match = sum(min(c, r[g]) for g, c in h.items() if g in r)
        sum_p += match / float(n_hyp)
        sum_r += match / float(n_ref)
        orders += 1
    if not orders:
        return 0.0
    p, r = sum_p / orders, sum_r / orders
    b2 = beta * beta
    denom = b2 * p + r
    return (1.0 + b2) * p * r / denom if denom > 0 else 0.0


def chrf_contrast(hypothesis, reference, distractors=None, own=None):
    """chrF of an answer against its own reference, less what any text of
    that kind scores: in [0, 1], 1.0 for the reference itself.

        (chrf(answer, reference) - mean chrf(answer, distractor))
        / (1 - mean chrf(reference, distractor)),  clipped to [0, 1]

    `distractors` are a few reference texts of OTHER rows of the same task
    and language (stored in the row's score block). Descriptions of one
    classification share a house style and a vocabulary, so plain chrF gives
    a third of its range to any fluent text in that style: a sentence that
    says nothing, the description of another occupation, the prompt copied
    out. Such a text is as close to the distractors as to the reference and
    scores about 0 here; only what is closer to THIS reference than to the
    others counts. The denominator makes the reference itself 1.0.

    Without distractors (None or empty) this is chrf itself.
    """
    if own is None:
        own = chrf(hypothesis, reference)
    texts = [d for d in (distractors or ()) if isinstance(d, str) and d.strip()]
    if not texts:
        return own
    if not (hypothesis or "").strip():
        return 0.0
    base = sum(chrf(hypothesis, d) for d in texts) / len(texts)
    ceiling = 1.0 - sum(chrf(reference, d) for d in texts) / len(texts)
    if ceiling <= 0:
        return own
    return min(1.0, max(0.0, (own - base) / ceiling))


def _tokens(s, lang):
    return _text.fold(s or "", lang).split()


def token_f1(hypothesis, reference, lang=None):
    """Bag-of-words F1 after folding (score.text.fold: case, accents and
    punctuation do not count). Each word counts as often as it occurs in both
    texts. Two empty texts score 1.0; one empty text scores 0.0."""
    h, r = _tokens(hypothesis, lang), _tokens(reference, lang)
    if not h and not r:
        return 1.0
    if not h or not r:
        return 0.0
    common = sum((Counter(h) & Counter(r)).values())
    if not common:
        return 0.0
    return f1(common / float(len(h)), common / float(len(r)))


def rouge_l(hypothesis, reference, lang=None):
    """ROUGE-L as an F1: the longest common subsequence of the two folded
    word sequences, over each length. Unlike token_f1 it rewards words in the
    same order. Two empty texts score 1.0; one empty text scores 0.0."""
    h, r = _tokens(hypothesis, lang), _tokens(reference, lang)
    if not h and not r:
        return 1.0
    if not h or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for x in h:
        cur = [0]
        for j, y in enumerate(r, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    return f1(lcs / float(len(h)), lcs / float(len(r)))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def mean(values):
    """The mean of the values that are not None; None when there are none.
    Booleans count as 1.0 / 0.0."""
    total, n = 0.0, 0
    for v in values:
        if v is None:
            continue
        total += float(v)
        n += 1
    return total / n if n else None


def macro_mean(groups):
    """The unweighted mean of the group means. `groups` maps a name to an
    iterable of values (averaged with mean) or to a single number. A group
    with no value is left out. None when no group has a value."""
    means = []
    for name in sorted(groups, key=str):
        g = groups[name]
        if g is None:
            continue
        m = float(g) if isinstance(g, (int, float)) else mean(g)
        if m is not None:
            means.append(m)
    return mean(means)


def mean_by(pairs):
    """Group (group, value) pairs: {group: {'mean': float or None, 'n': count
    of values that are not None}}, groups in sorted order."""
    buckets = {}
    for group, value in pairs:
        buckets.setdefault(group, []).append(value)
    out = {}
    for group in sorted(buckets, key=str):
        vals = [v for v in buckets[group] if v is not None]
        out[group] = {"mean": mean(vals), "n": len(vals)}
    return out


def summarise(score_dicts):
    """Average a list of per-row score dicts metric by metric:
    {metric: {'mean': float or None, 'n': rows where it applied}}. Values
    that are None or not numbers (lists, strings) are left out; metrics come
    out in sorted order."""
    buckets = {}
    for d in score_dicts:
        for k, v in d.items():
            if isinstance(v, bool):
                v = 1.0 if v else 0.0
            if v is None or isinstance(v, (int, float)):
                buckets.setdefault(k, []).append(v)
    out = {}
    for k in sorted(buckets):
        vals = [v for v in buckets[k] if v is not None]
        out[k] = {"mean": mean(vals), "n": len(vals)}
    return out


def rounded(value, places=6):
    """A JSON-like structure with every float rounded to `places` decimals.

    Reports are written through this. The built-in sum() adds floats a little
    more exactly from Python 3.12 on, so a mean can differ in its last bit
    between 3.9 and 3.12; rounded to six decimals the two write the same
    file. Six decimals is far below anything a score can mean.
    """
    if isinstance(value, float):
        return round(value, places)
    if isinstance(value, dict):
        return {k: rounded(v, places) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, places) for v in value]
    return value


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def _rng(seed):
    """A generator seeded from a string. Only .random() is ever called on it:
    that stream is the Mersenne Twister's and is the same on every Python 3."""
    digest = hashlib.sha256(("halo-bootstrap:" + str(seed)).encode("utf-8")).hexdigest()
    return random.Random(int(digest, 16))


def percentile(sorted_values, q):
    """The q-th quantile (q in [0, 1]) of an ascending list, by linear
    interpolation between the two nearest ranks. None for an empty list."""
    n = len(sorted_values)
    if not n:
        return None
    if n == 1:
        return sorted_values[0]
    pos = min(max(q, 0.0), 1.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _resample_sum(values, n, rnd):
    get = values.__getitem__
    return sum([get(int(rnd() * n)) for _ in range(n)])


def _interval(stats, alpha):
    stats.sort()
    return percentile(stats, alpha / 2.0), percentile(stats, 1.0 - alpha / 2.0)


def bootstrap_mean(values, seed, n_resamples=1000, alpha=0.05):
    """Percentile bootstrap interval for the mean over rows.

    Values that are None are left out first. Each resample draws n rows with
    replacement and takes their mean; the interval is the alpha/2 and
    1 - alpha/2 quantiles of the resampled means. The same values, seed and
    n_resamples always give the same interval.

    Returns {'mean', 'lo', 'hi', 'n'}; all None (n = 0) with no values.
    """
    vals = [float(v) for v in values if v is not None]
    n = len(vals)
    if not n:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rnd = _rng(seed).random
    stats = [_resample_sum(vals, n, rnd) / n for _ in range(n_resamples)]
    lo, hi = _interval(stats, alpha)
    return {"mean": sum(vals) / n, "lo": lo, "hi": hi, "n": n}


def _clean_groups(groups):
    out = []
    for name in sorted(groups, key=str):
        vals = [float(v) for v in groups[name] if v is not None]
        if vals:
            out.append((name, vals))
    return out


def bootstrap_stratified(groups, seed, n_resamples=1000, alpha=0.05):
    """Percentile bootstrap interval for the macro mean over groups (the mean
    of the group means), resampling rows WITHIN each group. Use it for a
    headline number that averages tasks: every resample keeps each task's
    number of rows, so a large task cannot crowd out a small one.

    `groups` maps a name (a task) to its per-row values; None values and
    empty groups are left out. Returns {'mean', 'lo', 'hi', 'n' (rows),
    'groups' (count)}.
    """
    clean = _clean_groups(groups)
    if not clean:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "groups": 0}
    rnd = _rng(seed).random
    k = float(len(clean))
    stats = []
    for _ in range(n_resamples):
        total = 0.0
        for _name, vals in clean:
            n = len(vals)
            total += _resample_sum(vals, n, rnd) / n
        stats.append(total / k)
    lo, hi = _interval(stats, alpha)
    point = sum(sum(v) / len(v) for _, v in clean) / k
    return {"mean": point, "lo": lo, "hi": hi,
            "n": sum(len(v) for _, v in clean), "groups": len(clean)}


def _paired(a, b):
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("paired bootstrap: the two systems differ in length")
    return [(float(x), float(y)) for x, y in zip(a, b) if x is not None and y is not None]


def bootstrap_paired(a, b, seed, n_resamples=1000, alpha=0.05):
    """Paired percentile bootstrap for the difference mean(b) - mean(a) of two
    systems scored on the SAME rows, in the same order.

    Rows are resampled as pairs, so what the two systems share (how hard a row
    is) cancels and the interval is as tight as the data allow. A pair in
    which either value is None is left out.

    Returns {'mean_a', 'mean_b', 'diff', 'lo', 'hi', 'p_better' (share of
    resamples with a difference above 0), 'p_worse' (below 0), 'n'}. The
    difference is credible at the 1 - alpha level when lo and hi have the
    same sign. All None (n = 0) with no pairs.
    """
    pairs = _paired(a, b)
    n = len(pairs)
    if not n:
        return {"mean_a": None, "mean_b": None, "diff": None, "lo": None,
                "hi": None, "p_better": None, "p_worse": None, "n": 0}
    diffs = [y - x for x, y in pairs]
    rnd = _rng(seed).random
    stats = [_resample_sum(diffs, n, rnd) / n for _ in range(n_resamples)]
    lo, hi = _interval(stats, alpha)
    return {
        "mean_a": sum(x for x, _ in pairs) / n,
        "mean_b": sum(y for _, y in pairs) / n,
        "diff": sum(diffs) / n, "lo": lo, "hi": hi,
        "p_better": sum(1 for s in stats if s > 0) / float(len(stats)),
        "p_worse": sum(1 for s in stats if s < 0) / float(len(stats)),
        "n": n,
    }


def bootstrap_paired_stratified(groups_a, groups_b, seed, n_resamples=1000, alpha=0.05):
    """Paired bootstrap for the difference of two systems' MACRO means (mean
    of group means), resampling pairs within each group. `groups_a` and
    `groups_b` map the same names (tasks) to per-row values on the same rows
    in the same order. A group missing from either side, or with no pair in
    which both values are present, is left out.

    Returns the keys of bootstrap_paired, where mean_a, mean_b and diff are
    macro means, plus 'groups' (count).
    """
    names = sorted(set(groups_a) & set(groups_b), key=str)
    clean = []
    for name in names:
        pairs = _paired(groups_a[name], groups_b[name])
        if pairs:
            clean.append(pairs)
    if not clean:
        return {"mean_a": None, "mean_b": None, "diff": None, "lo": None,
                "hi": None, "p_better": None, "p_worse": None, "n": 0, "groups": 0}
    k = float(len(clean))
    diffs = [[y - x for x, y in pairs] for pairs in clean]
    rnd = _rng(seed).random
    stats = []
    for _ in range(n_resamples):
        total = 0.0
        for d in diffs:
            n = len(d)
            total += _resample_sum(d, n, rnd) / n
        stats.append(total / k)
    lo, hi = _interval(stats, alpha)
    mean_a = sum(sum(x for x, _ in p) / len(p) for p in clean) / k
    mean_b = sum(sum(y for _, y in p) / len(p) for p in clean) / k
    return {
        "mean_a": mean_a, "mean_b": mean_b, "diff": mean_b - mean_a,
        "lo": lo, "hi": hi,
        "p_better": sum(1 for s in stats if s > 0) / float(len(stats)),
        "p_worse": sum(1 for s in stats if s < 0) / float(len(stats)),
        "n": sum(len(p) for p in clean), "groups": len(clean),
    }


def _cluster_table(groups, width):
    """(group names, clusters) for bootstrap_clusters: `groups` maps a name to
    [(cluster, v1, ..)] rows; a row with a None among its values is left
    out. clusters is a list, one per cluster id in sorted order, of
    [(group index, n, sum of v1, ..)]."""
    names, table = [], {}
    for name in sorted(groups, key=str):
        rows = [r for r in groups[name] if all(v is not None for v in r[1:1 + width])]
        if not rows:
            continue
        g = len(names)
        names.append(name)
        per = {}
        for r in rows:
            acc = per.setdefault(str(r[0]), [0] + [0.0] * width)
            acc[0] += 1
            for k in range(width):
                acc[1 + k] += float(r[1 + k])
        for cluster, acc in per.items():
            table.setdefault(cluster, []).append((g, acc[0]) + tuple(acc[1:]))
    return names, [table[c] for c in sorted(table)]


def _cluster_points(names, clusters, width):
    """The group means, per value column."""
    k = len(names)
    count = [0] * k
    total = [[0.0] * k for _ in range(width)]
    for entries in clusters:
        for e in entries:
            count[e[0]] += e[1]
            for w in range(width):
                total[w][e[0]] += e[2 + w]
    return [[total[w][g] / count[g] for g in range(k)] for w in range(width)]


def _cluster_stats(names, clusters, width, rnd, n_resamples):
    """Point estimates and resampled macro means, per value column."""
    k = len(names)
    count = [0] * k
    for entries in clusters:
        for e in entries:
            count[e[0]] += e[1]
    point = _cluster_points(names, clusters, width)
    c = len(clusters)
    stats = [[] for _ in range(width)]
    for _ in range(n_resamples):
        n = [0] * k
        sums = [[0.0] * k for _ in range(width)]
        for _draw in range(c):
            for e in clusters[int(rnd() * c)]:
                g = e[0]
                n[g] += e[1]
                for w in range(width):
                    sums[w][g] += e[2 + w]
        for w in range(width):
            stats[w].append(sum((sums[w][g] / n[g]) if n[g] else point[w][g] for g in range(k)) / k)
    return point, stats, sum(count)


def _sd(values):
    n = len(values)
    if n < 2:
        return 0.0
    m = sum(values) / n
    return (sum((v - m) ** 2 for v in values) / (n - 1)) ** 0.5


MIN_CLUSTERS = 10     # fewer clusters than this give no interval


def _too_few(clusters, min_clusters):
    return len(clusters) < max(2, MIN_CLUSTERS if min_clusters is None else min_clusters)


def bootstrap_clusters(groups, seed, n_resamples=1000, alpha=0.05, min_clusters=None):
    """Percentile bootstrap interval for the macro mean over groups (the mean
    of the group means; one group gives a plain mean), resampling CLUSTERS.

    `groups` maps a name (a headline group, or one task) to its rows as
    (cluster, value) pairs. A cluster is what makes rows right or wrong
    together: the held-out occupation family a row is about, or its skill.
    Each resample draws as many clusters as there are, with replacement, and
    takes every row of a drawn cluster in every group, so rows about one
    family stay together across tasks and languages; a group's mean is its
    resampled sum over its resampled count, and a group that drew no row
    keeps its own mean for that resample. Rows are not independent (one
    occupation gives rows in three languages and up to ten tasks), and an
    interval that resamples rows is too narrow by the factor of that
    correlation; this one is not.

    With fewer than `min_clusters` clusters (MIN_CLUSTERS, 10) there is no
    interval: 'lo', 'hi' and 'se' are None. One cluster resampled is itself
    every time, which would print a zero-width interval around any number,
    and a handful of clusters give percentiles that mean little.

    The interval is nominal. Simulated on the cluster layout of the test
    set (a few families hold half the rows), the 95% interval of the
    headline covered the truth about 91 times in 100, and that of a single
    group 88 to 96 times: read a difference that only just clears it as
    weak evidence.

    Returns {'mean', 'lo', 'hi', 'se' (standard deviation of the resampled
    means), 'n' (rows), 'groups', 'clusters'}; all None with no rows.
    """
    names, clusters = _cluster_table(groups, 1)
    if not names:
        return {"mean": None, "lo": None, "hi": None, "se": None, "n": 0, "groups": 0, "clusters": 0}
    if _too_few(clusters, min_clusters):
        point = _cluster_points(names, clusters, 1)
        return {"mean": sum(point[0]) / len(names), "lo": None, "hi": None, "se": None,
                "n": sum(e[1] for entries in clusters for e in entries),
                "groups": len(names), "clusters": len(clusters)}
    point, stats, n = _cluster_stats(names, clusters, 1, _rng(seed).random, n_resamples)
    se = _sd(stats[0])
    lo, hi = _interval(stats[0], alpha)
    return {"mean": sum(point[0]) / len(names), "lo": lo, "hi": hi, "se": se, "n": n,
            "groups": len(names), "clusters": len(clusters)}


def bootstrap_clusters_paired(groups, seed, n_resamples=1000, alpha=0.05, min_clusters=None):
    """Paired cluster bootstrap for the difference of two systems' macro
    means on the same rows: bootstrap_clusters on the row-by-row differences.

    `groups` maps a name to (cluster, a, b) rows: the two systems' values on
    one row. Clusters are resampled as in bootstrap_clusters and both systems
    see the same draw, so what they share cancels.

    With fewer than `min_clusters` clusters there is no interval ('lo',
    'hi', 'se', 'p_better' and 'p_worse' are None), as in bootstrap_clusters.

    Returns {'mean_a', 'mean_b', 'diff', 'lo', 'hi', 'se', 'p_better' (share
    of resamples with a difference above 0), 'p_worse', 'n', 'groups',
    'clusters'}; all None with no rows.
    """
    names, clusters = _cluster_table(groups, 2)
    if not names:
        return {"mean_a": None, "mean_b": None, "diff": None, "lo": None, "hi": None, "se": None,
                "p_better": None, "p_worse": None, "n": 0, "groups": 0, "clusters": 0}
    if _too_few(clusters, min_clusters):
        point = _cluster_points(names, clusters, 2)
        mean_a, mean_b = sum(point[0]) / len(names), sum(point[1]) / len(names)
        return {"mean_a": mean_a, "mean_b": mean_b, "diff": mean_b - mean_a, "lo": None, "hi": None, "se": None,
                "p_better": None, "p_worse": None, "n": sum(e[1] for entries in clusters for e in entries),
                "groups": len(names), "clusters": len(clusters)}
    point, stats, n = _cluster_stats(names, clusters, 2, _rng(seed).random, n_resamples)
    diffs = [b - a for a, b in zip(stats[0], stats[1])]
    mean_a, mean_b = sum(point[0]) / len(names), sum(point[1]) / len(names)
    se = _sd(diffs)
    better = sum(1 for d in diffs if d > 1e-12) / float(len(diffs))
    worse = sum(1 for d in diffs if d < -1e-12) / float(len(diffs))
    lo, hi = _interval(diffs, alpha)
    return {"mean_a": mean_a, "mean_b": mean_b, "diff": mean_b - mean_a, "lo": lo, "hi": hi, "se": se,
            "p_better": better, "p_worse": worse, "n": n, "groups": len(names), "clusters": len(clusters)}
