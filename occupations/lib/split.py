"""The held-out split. The unit is always an ESCO concept, never a row.

Occupations
  eval_a  unseen family: every occupation of a held-out ISCO-08 minor group
          (3 digits); sha256('halo-v1:isco3:' + code) % 100 < 12.
  eval_b  unseen occupation in a seen family: among the rest, whole ESCO
          subtrees (an occupation directly under an ISCO unit group plus all
          its narrower occupations); sha256('halo-v1:root:' + rootUri) % 100 < 10.
  train   everything else.

Skills
  eval    a skill linked only to held-out occupations, or
          sha256('halo-v1:skill:' + uri) % 100 < 10.
  train   everything else.

The split is the same in every language and every task. An item that mentions
a held-out concept anywhere (input, target, distractor) is not a train item.
"""
import hashlib
from functools import lru_cache

from . import esco

SALT = "halo-v1:"
TRAIN, EVAL_A, EVAL_B = "train", "eval_a", "eval_b"
SPLITS = (TRAIN, EVAL_A, EVAL_B)


def _h(s):
    return int(hashlib.sha256((SALT + s).encode()).hexdigest(), 16)


@lru_cache(maxsize=None)
def occupation_split():
    """conceptUri -> 'train' | 'eval_a' | 'eval_b' for all 3,039 occupations."""
    occ = esco.occupations("en")
    out = {}
    for uri, row in occ.items():
        if _h("isco3:" + row["iscoGroup"][:3]) % 100 < 12:
            out[uri] = EVAL_A
    for uri in occ:
        if uri in out:
            continue
        root = esco.occupation_root(uri)
        out[uri] = EVAL_B if (root not in out or out[root] != EVAL_A) and _h("root:" + root) % 100 < 10 else TRAIN
    return out


def occ_split(uri):
    return occupation_split()[uri]


@lru_cache(maxsize=None)
def skill_split():
    """skillUri -> 'train' | 'eval' for all 13,939 skills."""
    occ = occupation_split()
    _, by_skill = esco.relations()
    out = {}
    for uri in esco.skills("en"):
        linked = [o for o, _, _ in by_skill.get(uri, [])]
        only_heldout = bool(linked) and all(occ[o] != TRAIN for o in linked)
        out[uri] = "eval" if only_heldout or _h("skill:" + uri) % 100 < 10 else "train"
    return out


def item_split(occupation_uris=(), skill_uris=()):
    """The split of an item that mentions these concepts.

    Returns 'train' only when every concept is a train concept. Otherwise the
    item is an eval item: 'eval_a' if any occupation is in eval_a, else
    'eval_b'. (A held-out skill with train occupations lands in 'eval_b'.)
    """
    occ, sk = occupation_split(), skill_split()
    parts = {occ[u] for u in occupation_uris}
    held_skill = any(sk[u] == "eval" for u in skill_uris)
    if EVAL_A in parts:
        return EVAL_A
    if EVAL_B in parts or held_skill:
        return EVAL_B
    return TRAIN


def pick(key, n):
    """Deterministic choice in range(n) from a string key (no random module)."""
    return _h("pick:" + key) % n
