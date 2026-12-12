"""The generator's request for one concept, its JSON schema, and the parser of its answer.

The answer names its concept by URI from a closed list: the schema allows
exactly the URI asked about, and the parser checks it against ESCO's 16,976.
No field of the schema holds a code, and a label that looks like one is
dropped (decision 0018: no model writes a code).
"""
import json
import re

from lib.paths import LANGS

from . import concepts as C
from .concepts import fold

LABEL_KINDS = ("regional", "rank", "abbreviation", "tool")
REGIONS = {"en": ("", "US"), "es": ("", "ES", "MX"), "pt": ("", "PT", "BR")}
MAX_LABEL_CHARS = 80
MAX_FIELD_CHARS = 200
MAX_TOKENS = 1200

PROMPT = """You extend ESCO, the European taxonomy of occupations and skills, with the words people really write on CVs and in job ads in English, in Spanish (Spain and Mexico) and in Portuguese (Portugal and Brazil).

{card}

Propose NEW labels for this concept, only ones that are not among its existing labels above:
- regional: the everyday title or wording used in one country: pt-BR (region BR), pt-PT (PT), es-MX (MX), es-ES (ES), US English (US), or "" when the label is used everywhere in that language.
- rank: rank, grade or ordinal titles that fall under this concept, only when the work is organised in ranks or grades.
- abbreviation: abbreviations and acronyms in real use for this concept.
- tool: {tool_rule}

Rules:
- Every label must mean exactly this concept: not a broader one, not a narrower one, and not one of the neighbouring concepts. When unsure, leave it out; an empty list is a good answer.
- No classification codes. Labels only, no explanations.
- At most 8 labels per language.

Also write "field": one line per language (at most 15 words) naming the domain and setting where this work is done, so that it cannot be confused with a concept of a similar name in another field (for example "commercial kitchen of a restaurant or hotel").

Finally, "missing": up to 3 English names of {kind}s in this same field that workers hold and name on CVs but that are none of the concepts above (not this one, its broader, narrower or neighbouring concepts). An empty list is a good answer.

Answer with JSON only, in this shape:
{{"concept": "{uri}", "field": {{"en": "...", "es": "...", "pt": "..."}}, "labels": [{{"text": "...", "lang": "en|es|pt", "region": "", "kind": "regional|rank|abbreviation|tool"}}], "missing": []}}"""

TOOL_SKILL = "names of software, machines, instruments or methods whose use is this skill (brand names allowed)."
TOOL_OCCUPATION = "leave empty for an occupation."


def card(ctx):
    """The concept as the model reads it: ESCO's text and its neighbours' names, no code."""
    lines = [f"Concept: {ctx['uri']}", f"Type: {ctx['kind']}"]
    if ctx["kind"] == "occupation":
        if ctx.get("isco_group"):
            lines.append(f"Occupation group: {ctx['isco_group']}")
        if ctx.get("broader"):
            lines.append(f"Broader occupation: {ctx['broader']}")
        if ctx.get("narrower"):
            lines.append("Narrower occupations: " + "; ".join(ctx["narrower"]))
    else:
        if ctx.get("skill_type"):
            lines.append(f"Skill type: {ctx['skill_type']}")
        if ctx.get("broader"):
            lines.append(f"Broader group: {ctx['broader']}")
        if ctx.get("used_by"):
            lines.append("Essential for: " + "; ".join(ctx["used_by"]))
    if ctx.get("description"):
        lines.append(f"Description: {ctx['description']}")
    lines.append("Existing labels:")
    for lang in LANGS:
        lines.append(f"  {lang}: " + " | ".join(ctx["labels"][lang]))
    if ctx.get("neighbours"):
        lines.append("Neighbouring concepts (their labels are not this concept's): " + "; ".join(ctx["neighbours"]))
    return "\n".join(lines)


def request(uri, hide=True):
    ctx = C.context(uri, hide=hide)
    tool = TOOL_SKILL if ctx["kind"] == "skill" else TOOL_OCCUPATION
    return {
        "id": uri,
        "user": PROMPT.format(card=card(ctx), tool_rule=tool, uri=uri, kind=ctx["kind"]),
        "schema": schema(uri),
        "max_tokens": MAX_TOKENS,
    }


def schema(uri):
    return {
        "type": "object",
        "properties": {
            "concept": {"type": "string", "enum": [uri]},
            "field": {
                "type": "object",
                "properties": {lang: {"type": "string"} for lang in LANGS},
                "required": list(LANGS),
                "additionalProperties": False,
            },
            "labels": {
                "type": "array",
                "maxItems": 30,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "lang": {"type": "string", "enum": list(LANGS)},
                        "region": {"type": "string", "enum": sorted({r for v in REGIONS.values() for r in v})},
                        "kind": {"type": "string", "enum": list(LABEL_KINDS)},
                    },
                    "required": ["text", "lang", "region", "kind"],
                    "additionalProperties": False,
                },
            },
            "missing": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
        },
        "required": ["concept", "field", "labels", "missing"],
        "additionalProperties": False,
    }


_CODE = re.compile(r"^[\d\W_]+$")
_DIGITS = re.compile(r"\d{3,}")


def _json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    return json.loads(text[start:end + 1])


def parse(output, uri):
    """(entries, field, missing, drops): the answer's new labels, its field lines, its candidate
    missing concepts (names, read by nothing), and why the rest were dropped.

    An entry is {concept, kind, lang, region, label_kind, text}. Dropped:
    `existing` (already a label of the concept in some language), `rediscovered`
    (a held-out ESCO label of the concept, counted apart), `duplicate`, `code`
    (looks like a code), `long`, `region` (region of another language), `tool`
    (a tool on an occupation), `empty`.
    """
    drops = {}

    def drop(reason):
        drops[reason] = drops.get(reason, 0) + 1

    try:
        data = _json(output)
    except (ValueError, json.JSONDecodeError):
        return [], {}, [], {"unparsed": 1}
    if data.get("concept") != uri or uri not in C.closed_list():
        return [], {}, [], {"wrong_concept": 1}
    kind = C.kind_of(uri)
    field = {}
    for lang in LANGS:
        line = " ".join(str((data.get("field") or {}).get(lang, "")).split())
        if line:
            field[lang] = line[:MAX_FIELD_CHARS]
    have = C.existing_folds(uri)
    held = set().union(*(C.held_out().get((uri, lang), set()) for lang in LANGS))
    seen, out = set(), []
    for item in data.get("labels") or []:
        if not isinstance(item, dict):
            drop("unparsed")
            continue
        text = " ".join(str(item.get("text", "")).split()).strip(" .;,")
        lang, region, lk = item.get("lang"), item.get("region", ""), item.get("kind")
        f = fold(text)
        if not f:
            drop("empty")
        elif lang not in LANGS or lk not in LABEL_KINDS:
            drop("unparsed")
        elif region not in REGIONS[lang]:
            drop("region")
        elif lk == "tool" and kind == "occupation":
            drop("tool")
        elif len(text) > MAX_LABEL_CHARS:
            drop("long")
        elif _CODE.match(text) or (lk != "tool" and _DIGITS.search(text)):
            drop("code")
        elif f in held:
            drop("rediscovered")
        elif f in have:
            drop("existing")
        elif (f, lang) in seen:
            drop("duplicate")
        else:
            seen.add((f, lang))
            out.append({"concept": uri, "kind": kind, "lang": lang, "region": region,
                        "label_kind": lk, "text": text})
    missing = []
    for name in data.get("missing") or []:
        name = " ".join(str(name).split())[:MAX_LABEL_CHARS]
        if name and fold(name) not in {fold(m) for m in missing}:
            missing.append(name)
    return out, field, missing[:3], drops


VERIFY = """You check proposed labels for ESCO, the European taxonomy of occupations and skills.

{card}

Each label below was proposed for this concept by another model. Keep a label only if a worker or employer in that language and region would use it to mean exactly this concept: not a broader one, not a narrower one, and not one of the neighbouring concepts. Drop it otherwise, or when unsure.

{items}

Answer with JSON only, one verdict per label, in this shape:
{{"concept": "{uri}", "verdicts": [{{"n": 1, "keep": true}}]}}"""


def verify_request(uri, entries, hide=True):
    """The self-check (decision 0120 ruling 1): the other family keeps or drops each proposed label."""
    ctx = C.context(uri, hide=hide)
    items = "\n".join(f"{i}. [{e['lang']}{'-' + e['region'] if e['region'] else ''}, {e['label_kind']}] {e['text']}"
                      for i, e in enumerate(entries, 1))
    n = len(entries)
    return {
        "id": uri,
        "user": VERIFY.format(card=card(ctx), items=items, uri=uri),
        "schema": {
            "type": "object",
            "properties": {
                "concept": {"type": "string", "enum": [uri]},
                "verdicts": {"type": "array", "minItems": n, "maxItems": n, "items": {
                    "type": "object",
                    "properties": {"n": {"type": "integer", "minimum": 1, "maximum": n}, "keep": {"type": "boolean"}},
                    "required": ["n", "keep"], "additionalProperties": False}},
            },
            "required": ["concept", "verdicts"],
            "additionalProperties": False,
        },
        "max_tokens": 40 + 16 * n,
        "ids": [e["id"] for e in entries],
    }


def parse_verify(output, uri, ids):
    """entry id -> keep (True/False); ids with no verdict are left out."""
    try:
        data = _json(output)
    except (ValueError, json.JSONDecodeError):
        return {}
    if data.get("concept") != uri:
        return {}
    out = {}
    for v in data.get("verdicts") or []:
        n = v.get("n") if isinstance(v, dict) else None
        if isinstance(n, int) and 1 <= n <= len(ids) and isinstance(v.get("keep"), bool):
            out.setdefault(ids[n - 1], v["keep"])
    return out
