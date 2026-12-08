"""Skill held (S7), requirement level (S5) and occupation fit (S8).

Skill pairs. For each occupation, a few skills chosen by hash:
  essential, optional   ESCO's own relations of the occupation;
  near (negative)       a skill of another unit group of the same ISCO-08
                        sub-major group (two digits), not related to the
                        occupation nor to any occupation of its unit group;
  sibling (hard neg.)   a skill of another occupation of its unit group that
                        ESCO does not relate to this one; ESCO's lists are
                        incomplete, so this is tagged 'hard' and is the
                        noisiest label here.
Every pair is written twice: as skill held (yes = essential or optional, no =
a negative) and as requirement level (essential, optional, not required),
with the same split and side, so no pair is train in one view and dev in the
other. A pair must stay in its row's view (stageb.common): a train
occupation with a held-out skill gives an eval row on the skill's side
('held-out-skill'): at most HELD_SKILL_PAIRS related held-out skills per
occupation, and as many held-out negatives of each kind, so that the subset
does not always answer yes.

Occupation fit. A job title (a phrase of the job's occupation, as in the snap
queries, never its preferred label) against a profile's occupation:
  fit      the same occupation;
  related  another occupation of the same ISCO-08 unit group;
  other    another unit group: 'hard' when in the same minor group (three
           digits), 'far' otherwise.
ISCO-08 unit group is a coarse 'related': two occupations of one unit group
may share little, and two of different groups much.
"""
from collections import defaultdict

from lib import esco
from . import common as C

LANG_SHARE = (("en", 60), ("es", 20), ("pt", 20))
PER_TRAIN = {"essential": 2, "optional": 2, "near": 1, "sibling": 1}
PER_EVAL = {"essential": 6, "optional": 6, "near": 3, "sibling": 3}
HELD_SKILL_PAIRS = 1
FIT_PER = {"train": 1, "dev": 3, "test": 3}   # job occupations per profile and kind of pair
NEGATIVE = ("near", "sibling")
HELD_TASK = "Does ESCO list this skill for the occupation in the input, as essential or optional? Skill: %s"
LEVEL_TASK = "How does ESCO require this skill for the occupation in the input? Skill: %s"
FIT_TASK = ("The input names a job title from a job ad and the occupation in a candidate's profile. How does the "
            "profile's occupation fit the job?")
HELD_OPTIONS = [("no", "No: ESCO does not list the skill for the occupation."),   # the engine's noul order:
                ("yes", "Yes: ESCO lists the skill for the occupation.")]          # [false, true], unshuffled
LEVEL_OPTIONS = [("essential", "Essential: the occupation needs the skill."),
                 ("optional", "Optional: the occupation may use the skill."),
                 ("not required", "Not required: ESCO does not list the skill for the occupation.")]
FIT_OPTIONS = [("fit", "Fit: the profile's occupation is the job's occupation."),
               ("related", "Related: another occupation of the same ISCO-08 unit group."),
               ("other", "Other: an occupation of another ISCO-08 unit group.")]
LANG_NAME = {"en": "English", "es": "Spanish", "pt": "Portuguese"}


def lang_of(key):
    n = C.h("lang|" + key) % 100
    for lang, share in LANG_SHARE:
        if n < share:
            return lang
        n -= share
    return "en"


def unit(uri):
    return esco.occupations("en")[uri]["iscoGroup"]


def structure():
    occ = esco.occupations("en")
    by_unit = defaultdict(list)
    for u in sorted(occ):
        by_unit[unit(u)].append(u)
    by_occ, _ = esco.relations()
    rel = {o: {s: r for s, r, _ in by_occ.get(o, [])} for o in occ}
    unit_skills = {g: set().union(*(rel[o] for o in us)) for g, us in by_unit.items()}
    sub = defaultdict(set)
    for g, s in unit_skills.items():
        sub[g[:2]] |= s
    return by_unit, rel, unit_skills, sub


def ranked(key, items):
    return sorted(items, key=lambda x: C.h("%s|%s" % (key, x)))


def skill_pairs():
    """[(occupation, skill, relation, kind_of_pair, side)]."""
    by_unit, rel, unit_skills, sub = structure()
    out = []
    for o in sorted(rel):
        g = unit(o)
        o_side = C.concept_side(C.OCCUPATION, o)
        side_ok = lambda s: C.in_view(C.SKILL, s, o_side) if o_side != "train" else \
            C.concept_side(C.SKILL, s) == "train"
        pools = {
            "essential": [s for s, r in rel[o].items() if r == "essential"],
            "optional": [s for s, r in rel[o].items() if r == "optional"],
            "near": sorted(sub[g[:2]] - unit_skills[g]),
            "sibling": sorted(unit_skills[g] - set(rel[o])),
        }
        per = PER_TRAIN if o_side == "train" else PER_EVAL
        for what, n in per.items():
            chosen = [s for s in ranked("pair|%s|%s" % (o, what), pools[what]) if side_ok(s)][:n]
            for s in chosen:
                out.append((o, s, rel[o].get(s, "none"), what, o_side))
        if o_side == "train":
            held = [s for s in ranked("held|" + o, rel[o]) if C.concept_side(C.SKILL, s) != "train"]
            for s in held[:HELD_SKILL_PAIRS]:
                out.append((o, s, rel[o][s], rel[o][s], C.concept_side(C.SKILL, s)))
            for what in NEGATIVE:
                neg = [s for s in ranked("held-neg|%s|%s" % (o, what), pools[what])
                       if C.concept_side(C.SKILL, s) != "train"]
                for s in neg[:HELD_SKILL_PAIRS]:
                    out.append((o, s, "none", what, C.concept_side(C.SKILL, s)))
    return out


def skill_rows(pairs):
    held, level, keys = [], [], []
    for o, s, relation, what, side in pairs:
        key = "pair|%s|%s" % (o, s)
        lang = lang_of(key)
        split = C.items_split([(C.OCCUPATION, o), (C.SKILL, s)])
        occupation = "Occupation (%s): %s" % (LANG_NAME[lang], C.concept_text(C.OCCUPATION, lang, o))
        skill = C.concept_text(C.SKILL, lang, s)
        tags = {"pair": what, "hard": what == "sibling", "relation": relation,
                "held": "held-out-skill" if C.concept_side(C.OCCUPATION, o) == "train" and side != "train"
                else split}
        concepts = [o, s]
        yes = "yes" if relation in ("essential", "optional") else "no"
        lvl = relation if relation in ("essential", "optional") else "not required"
        held.append(C.lettered("skill-held", "stageb-skill-held", key, lang, split, side, occupation,
                               HELD_TASK % skill, HELD_OPTIONS, yes, tags, concepts, shuffle=False))
        level.append(C.lettered("requirement-level", "stageb-requirement-level", key, lang, split, side, occupation,
                                LEVEL_TASK % skill, LEVEL_OPTIONS, lvl, tags, concepts))
        for r in (held[-1], level[-1]):
            keys.append({"row_id": r["id"], "type": r["type"], "side": side, "pair_key": key, "occupation": o,
                         "skill": s, "isco": unit(o), "relation": relation, "pair": what, "lang": lang})
    return held, level, keys


def fit_rows(job_phrases):
    """job_phrases: {occupation uri: [(lang, text)]} (the snap queries of occupations)."""
    by_unit, _, _, _ = structure()
    occ = sorted(esco.occupations("en"))
    minor = defaultdict(list)
    for u in occ:
        minor[unit(u)[:3]].append(u)
    rows, keys = [], []
    for p in occ:
        g = unit(p)
        cands = {
            "fit": [p],
            "related": [u for u in by_unit[g] if u != p],
            "hard": [u for u in minor[g[:3]] if unit(u) != g],
            "far": [u for u in occ if unit(u)[:3] != g[:3]],
        }
        for what, pool in cands.items():
            taken = 0
            for j in ranked("fit|%s|%s" % (p, what), pool):
                if taken == FIT_PER[C.concept_side(C.OCCUPATION, p)]:
                    break
                side = C.items_side([(C.OCCUPATION, p), (C.OCCUPATION, j)])
                if side is None or not job_phrases.get(j):
                    continue
                lang, text = ranked("phrase|%s|%s" % (p, j), job_phrases[j])[0]
                key = "fit|%s|%s|%s" % (p, j, lang)
                label = "fit" if what == "fit" else "related" if what == "related" else "other"
                split = C.items_split([(C.OCCUPATION, p), (C.OCCUPATION, j)])
                data = 'Job title: "%s"\nProfile occupation (%s): %s' % (
                    text, LANG_NAME[lang], C.concept_text(C.OCCUPATION, lang, p))
                tags = {"pair": what, "hard": what == "hard", "held": split}
                r = C.lettered("fit", "stageb-fit", key, lang, split, side, data, FIT_TASK, FIT_OPTIONS, label,
                               tags, [p, j])
                rows.append(r)
                keys.append({"row_id": r["id"], "type": "fit", "side": side, "profile": p, "job": j,
                             "isco_profile": g, "isco_job": unit(j), "relation": label, "pair": what, "lang": lang})
                taken += 1
    return rows, keys
