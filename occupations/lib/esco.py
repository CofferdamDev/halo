"""ESCO v1.2.1 as plain Python structures (stdlib only).

The export lists a few concepts twice (rows that differ only in
`modifiedDate`); the first row wins, giving 3,039 occupations and 13,939
skills in each of en, es and pt, aligned by `conceptUri`.
"""
import csv
from collections import defaultdict
from functools import lru_cache

from .paths import LANGS, esco_csv

csv.field_size_limit(10**9)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def labels(cell):
    """A multi-value cell (one label per line) as a clean list, order kept."""
    seen, out = set(), []
    for x in (cell or "").split("\n"):
        x = " ".join(x.split())
        if x and x.casefold() not in seen:
            seen.add(x.casefold())
            out.append(x)
    return out


@lru_cache(maxsize=None)
def occupations(lang):
    """conceptUri -> row dict (preferredLabel, altLabels, hiddenLabels, description, iscoGroup, code...)."""
    out = {}
    for r in read_csv(esco_csv("occupations", lang)):
        out.setdefault(r["conceptUri"], r)
    return out


@lru_cache(maxsize=None)
def skills(lang):
    """conceptUri -> row dict (preferredLabel, altLabels, skillType, reuseLevel, description...)."""
    out = {}
    for r in read_csv(esco_csv("skills", lang)):
        out.setdefault(r["conceptUri"], r)
    return out


@lru_cache(maxsize=None)
def isco_groups(lang):
    """ISCO-08 code ('3151', '315', '31', '3') -> preferredLabel in `lang`."""
    return {r["code"]: " ".join(r["preferredLabel"].split()) for r in read_csv(esco_csv("ISCOGroups", lang))}


@lru_cache(maxsize=None)
def relations():
    """Occupation-skill links (language independent).

    Returns (by_occupation, by_skill); each maps a URI to a list of
    (other_uri, relation, skill_type) with relation in {'essential','optional'}
    and skill_type in {'skill/competence','knowledge',''}.
    """
    by_occ, by_skill = defaultdict(list), defaultdict(list)
    for r in read_csv(esco_csv("occupationSkillRelations", "en")):
        by_occ[r["occupationUri"]].append((r["skillUri"], r["relationType"], r["skillType"]))
        by_skill[r["skillUri"]].append((r["occupationUri"], r["relationType"], r["skillType"]))
    return dict(by_occ), dict(by_skill)


@lru_cache(maxsize=None)
def occupation_parent():
    """Narrower occupation URI -> its broader occupation URI (ESCO levels below ISCO)."""
    out = {}
    for r in read_csv(esco_csv("broaderRelationsOccPillar", "en")):
        if r["conceptType"] == "Occupation" and r["broaderType"] == "Occupation":
            out[r["conceptUri"]] = r["broaderUri"]
    return out


def occupation_root(uri):
    """The occupation directly under an ISCO unit group that `uri` descends from."""
    parent = occupation_parent()
    while uri in parent:
        uri = parent[uri]
    return uri


def pref(row):
    return " ".join(row["preferredLabel"].split())


def other_labels(row):
    """Alternative and hidden labels that differ from the preferred label."""
    p = pref(row).casefold()
    return [x for x in labels(row.get("altLabels")) + labels(row.get("hiddenLabels")) if x.casefold() != p]


def all_langs():
    return LANGS
