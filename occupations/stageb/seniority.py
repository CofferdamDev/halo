"""Seniority (S8): an O*NET-SOC occupation's Job Zone, one of four
(O*NET 31.0 joins zones 1 and 2), as an ordinal question.

The rows are the us-preparation rows that ask the Job Zone
(out/gold/us-preparation/*.jsonl, gold.us_requirements), with their split:
a held-out code (eval_a, eval_b, or a 'seen' code whose requirements alone
are held out) is never a train row. Side: evalset.sources.placement of the
gold row, as for Stage A. The state is the O*NET title and the first
sentence of its description; options are the four zones with O*NET's names,
lowest first and never shuffled: the engine's score questions list their
levels lowest to highest.
"""
import json

from evalset.build import side_of_key
from evalset.sources import placement
from gold import us_requirements as G
from gold.us_titles import onet
from lib.paths import OUT
from lib.split import SPLITS
from . import common as C

QUESTION = ("Which O*NET Job Zone is the occupation in the input in? A Job Zone rates how much education, "
            "related experience and on-the-job training the work needs, lowest first.")
SOURCE = "onet-31.0"


def first_sentence(text):
    return C.SENTENCE.split(" ".join(text.split()), 1)[0]


def rows():
    names = G.zone_names()
    zones = sorted(G.job_zones()[c] for c in G.job_zones())
    zones = sorted(set(zones))
    out, keys = [], []
    for split in SPLITS:
        with open(OUT / "gold" / G.T_PREPARATION / ("%s.jsonl" % split), encoding="utf-8") as f:
            gold = [json.loads(l) for l in f]
        for g in gold:
            if "job_zone" not in g["answer"]:
                continue
            code = g["concepts"][0]
            if split == "train":
                side = "train"
            else:
                key, others = placement(g)
                side = side_of_key(key)
                if any(side_of_key(k) != side for k in others):
                    continue
            title, description = onet()[code]
            zone = g["answer"]["job_zone"]
            options = [(str(z), names[z]) for z in zones]
            data = "Occupation (O*NET 31.0): %s: %s" % (title, first_sentence(description))
            tags = {"held": G.kind_of(code), "zone": zone}
            r = C.lettered("seniority", "stageb-seniority", "zone|" + code, "en", split, side, data, QUESTION,
                           options, str(zone), tags, [code], source=SOURCE, shuffle=False)
            out.append(r)
            keys.append({"row_id": r["id"], "type": "seniority", "side": side, "code": code, "zone": zone,
                         "held": G.kind_of(code)})
    return out, keys
