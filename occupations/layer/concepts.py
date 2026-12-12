"""What the generator reads about one ESCO concept: its own public text and its neighbours' names.

Nothing here is written by hand: labels, descriptions, the ISCO unit group's
title, the broader and narrower concepts and the neighbours all come from the
ESCO v1.2.1 files. No code (ISCO, ESCO or national) is shown to the model, so
it has none to copy (decision 0018).

Held-out labels. The retriever's dev and test queries are ESCO labels of
held-out concepts (out/m1/halo/eval). The generator is not shown them, so the
layer cannot copy a query into the index it is measured on; a generated label
that equals one is counted as a rediscovery, a measure of the generator.
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from lib import esco
from lib.paths import LANGS, OUT, esco_csv

KINDS = ("occupation", "skill")
MAX_LABELS = 14      # per language, preferred first
MAX_DESC = 700       # characters of the English description
MAX_NEIGHBOURS = 12


def fold(text):
    """The form two labels must not share: the registry's slug (stageb.registry.slug, kept here without numpy)."""
    chars = []
    for ch in unicodedata.normalize("NFKD", text):
        if ch.isascii():
            chars.append(ch)
        elif not unicodedata.combining(ch):
            chars.append("-")
    return re.sub(r"[^a-z0-9]+", "-", "".join(chars).lower()).strip("-")


def table(kind, lang):
    return esco.occupations(lang) if kind == "occupation" else esco.skills(lang)


def kind_of(uri):
    if "/esco/occupation/" in uri:
        return "occupation"
    if "/esco/skill/" in uri:
        return "skill"
    raise ValueError(uri)


@lru_cache(maxsize=None)
def closed_list():
    """Every concept URI the generator may name: the 16,976 occupations and skills."""
    return frozenset(esco.occupations("en")) | frozenset(esco.skills("en"))


def eval_dir():
    return OUT / "m1" / "halo" / "eval"


@lru_cache(maxsize=None)
def held_out():
    """(concept, lang) -> folded labels that are the retriever's dev or test queries."""
    out = defaultdict(set)
    for side in ("dev", "test"):
        path = eval_dir() / f"queries.{side}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing: build M1's eval (m1.halo_data) or link out/m1 first")
        for line in path.read_text(encoding="utf-8").splitlines():
            q = json.loads(line)
            out[(q["concept"], q["lang"])].add(fold(q["query_text"]))
    return dict(out)


def _words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower()))


@lru_cache(maxsize=None)
def _isco_members():
    """ISCO unit group code -> occupation URIs directly or indirectly in it."""
    out = defaultdict(list)
    for uri, row in esco.occupations("en").items():
        out[row["iscoGroup"]].append(uri)
    return dict(out)


@lru_cache(maxsize=None)
def _occupation_children():
    out = defaultdict(list)
    for child, parent in esco.occupation_parent().items():
        out[parent].append(child)
    return dict(out)


@lru_cache(maxsize=None)
def _skill_broader():
    """skill URI -> broader URIs (skills or skill groups); broader URI -> narrower skill URIs."""
    up, down = defaultdict(list), defaultdict(list)
    for r in esco.read_csv(esco_csv("broaderRelationsSkillPillar", "en")):
        if r["conceptType"] == "KnowledgeSkillCompetence":
            up[r["conceptUri"]].append(r["broaderUri"])
            down[r["broaderUri"]].append(r["conceptUri"])
    return dict(up), dict(down)


@lru_cache(maxsize=None)
def _skill_group_labels():
    return {r["conceptUri"]: esco.pref(r) for r in esco.read_csv(esco_csv("skillGroups", "en"))}


def _closest(uri, candidates, kind, n=MAX_NEIGHBOURS):
    """The candidate URIs whose English preferred label shares the most words with `uri`'s, then by label."""
    t = table(kind, "en")
    mine = _words(esco.pref(t[uri]))
    scored = sorted(
        (-len(mine & _words(esco.pref(t[c]))), esco.pref(t[c]), c) for c in set(candidates) if c != uri and c in t
    )
    return [c for _, _, c in scored[:n]]


def neighbours(uri, kind):
    """The URIs of the concepts a label of `uri` could be confused with:
    the occupations of its ISCO minor group, or the skills under its broader concepts,
    the ones sharing the most words with its preferred label first."""
    if kind == "occupation":
        # the ISCO minor group (three digits): ship engineers, deck officers and pilots share 315
        minor = esco.occupations("en")[uri]["iscoGroup"][:3]
        members = [u for g, us in _isco_members().items() if g[:3] == minor for u in us]
        return _closest(uri, members, kind)
    up, down = _skill_broader()
    siblings = [s for b in up.get(uri, []) for s in down.get(b, [])]
    return _closest(uri, siblings, kind)


def context(uri, hide=True):
    """Everything the generator is told about `uri`, as plain data (no codes)."""
    if uri not in closed_list():
        raise KeyError(uri)
    kind = kind_of(uri)
    hidden = held_out() if hide else {}
    labels, hid = {}, 0
    for lang in LANGS:
        row = table(kind, lang)[uri]
        drop = hidden.get((uri, lang), set())
        pref = esco.pref(row)
        others = [x for x in esco.other_labels(row) if fold(x) not in drop]
        hid += sum(fold(x) in drop for x in esco.other_labels(row))
        labels[lang] = [pref] + others[: MAX_LABELS - 1]
    en = table(kind, "en")[uri]
    desc = " ".join((en.get("description") or en.get("definition") or "").split())
    if len(desc) > MAX_DESC:
        desc = desc[:MAX_DESC].rsplit(" ", 1)[0] + " ..."
    ctx = {"uri": uri, "kind": kind, "labels": labels, "description": desc, "hidden_labels": hid}
    if kind == "occupation":
        ctx["isco_group"] = esco.isco_groups("en").get(en["iscoGroup"], "")
        parent = esco.occupation_parent().get(uri)
        ctx["broader"] = esco.pref(esco.occupations("en")[parent]) if parent else ""
        kids = _occupation_children().get(uri, [])
        ctx["narrower"] = sorted(esco.pref(esco.occupations("en")[k]) for k in kids)[:MAX_NEIGHBOURS]
    else:
        ctx["skill_type"] = en.get("skillType", "")
        up, _ = _skill_broader()
        groups = _skill_group_labels()
        sk = esco.skills("en")
        ctx["broader"] = "; ".join(sorted({groups.get(b) or esco.pref(sk[b]) for b in up.get(uri, [])
                                           if b in groups or b in sk}))
        by_skill = esco.relations()[1]
        occ = esco.occupations("en")
        ess = sorted(esco.pref(occ[o]) for o, rel, _ in by_skill.get(uri, []) if rel == "essential" and o in occ)
        ctx["used_by"] = ess[:6]
    ctx["neighbours"] = [esco.pref(table(kind, "en")[n]) for n in neighbours(uri, kind)]
    return ctx


@lru_cache(maxsize=None)
def existing_folds(uri):
    """Every label of `uri` in every language, folded (preferred, alternative, hidden, held-out included)."""
    kind = kind_of(uri)
    out = set()
    for lang in LANGS:
        row = table(kind, lang)[uri]
        out.add(fold(esco.pref(row)))
        out.update(fold(x) for x in esco.other_labels(row))
    return frozenset(out)


@lru_cache(maxsize=None)
def isco_submajor(uri):
    """The ISCO-08 sub-major group (two digits) a concept's labels are batched under.

    An occupation's own; a skill's is the commonest among the occupations that
    need it (essential links first, then optional), '00' when none does.
    """
    if kind_of(uri) == "occupation":
        return esco.occupations("en")[uri]["iscoGroup"][:2]
    occ = esco.occupations("en")
    links = esco.relations()[1].get(uri, [])
    for rel in ("essential", "optional"):
        groups = Counter(occ[o]["iscoGroup"][:2] for o, r, _ in links if r == rel and o in occ)
        if groups:
            return sorted(groups.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return "00"


def batch_id(uri, lang):
    """Decision 0120 ruling 5: language x ISCO sub-major group, e.g. 'pt-31'."""
    return f"{lang}-{isco_submajor(uri)}"


def vector_id(uri, lang, text, source="generated"):
    """A deterministic id for a label's vector: the same label of the same concept always gets the same one."""
    return hashlib.sha256(f"{source}|{uri}|{lang}|{fold(text)}".encode("utf-8")).hexdigest()[:20]
