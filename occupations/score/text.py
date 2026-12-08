"""Reading a model's raw output, and comparing labels and codes.

Pure: standard library only, no file access, no source data. Runs unchanged on
Python 3.9 and 3.12.

Reading the output
  strip_markers(output) -> str
      The answer text without chat-template debris: thinking blocks, turn
      markers, anything after the end of the model's turn.
  extract_json(output) -> (value or None, status)
      The first JSON value in a raw output. status is 'clean' (the output is
      JSON and nothing else), 'fenced' (taken from a ``` block), 'extracted'
      (found inside other text, or after markers were removed), 'repaired'
      (parsed only after a repair), 'none' (no JSON; value is None).
  json_values(output, prompt=None) -> [(value, status, fenced)]
      EVERY JSON value in a raw output, in the order written. The task
      readers choose among them (read_object, read_class): the answer is the
      last value of the asked shape that is not a copy of the prompt's own
      format template, a complete value before one cut off by the end of the
      text.
  strip_prompt(text, prompt) -> str
      The text after the last copy of the prompt it holds, if any.
  clean_prose(output, prompt=None) -> str
      The text of a prose answer.

Reading fields (all lenient, none raises)
  as_object(value, expected_keys=()) -> dict or None
  get_field(obj, key, default=None, aliases=()) -> value
  as_text(value) -> str or None
  as_list(value, keys=NAME_KEYS) -> list of str
  as_records(value, name_key) -> list of dict
  as_class(value, classes, aliases=None) -> the class or None
  read_object(output, expected_keys=(), list_key=None, prompt=None)
      -> (dict or None, status)
  bare_field(output, key) -> str or None
  read_class(output, key, classes, aliases=None, null_class=None,
             prompt=None, key_aliases=()) -> (class or None, status)
  lone_value(values) -> the value of an output's only one-key object

Labels
  fold(text, lang=None) -> str            comparison key of a label
  gender_split(label, lang=None, strict=False) -> list of str
                                          the 1 or 2 readings of a label
  label_forms(label, lang) -> set of str  folded forms accepted for one label
  accept_forms(labels, lang) -> list      sorted union, for a 'score' block
  readings(value, lang, single=False) -> list of str
                                          folded readings of a model's value
  matches_forms(value, forms, lang) -> bool
  loose_key(form, lang, bag=False) -> str the key that forgives an article,
                                          a plural and a spelling variant
  soft_words(form, lang) -> frozenset     the content words of a label
  gender_twin(a, b) -> bool               the same words in the other gender

Codes
  norm_isco(value) -> digits or None;  norm_soc(value) -> digits or None
      (a code followed by its title, '3521 - Broadcasting technicians', is
      read as the code)
  code_prefix_score(pred, gold, levels=None, scheme=None) -> {level: 1.0|0.0}
  code_depth(pred, gold, levels=None, scheme=None) -> deepest level matched
  ISCO_LEVELS = (4, 3, 2, 1);  SOC_LEVELS = (8, 6, 5, 3, 2)

What is accepted and what is not is stated on each function. The short
version: prose around the JSON, code fences, trailing commas, an output cut
off by the token limit, capitals, accents, punctuation, either half of a
gender pair. Never: single-quoted or unquoted JSON, a wrong digit in a code, a
label of another concept, a slash split that is not a gender pair.

Cost. Every reader is linear in the text it reads, and reads at most 20,000
characters of one output (the end of it for JSON, the start for prose); a
structure nested more than 64 deep and a label longer than 400 characters
are not looked into. 200 KB of any repeated pattern is read in under half a
second (tests.test_score_core.DegenerateOutputs).

Measured on ESCO v1.2.1 (tests/test_score_core.py holds the numbers and
`python3 -m tests.test_score_core report` prints them):
  - Preferred occupation labels read as a gender pair: en 16 of 16 with a
    slash; es 2,427 and 11 doubled forms of 2,438; pt 2,262 and 15 doubled
    forms of 2,278 (the one left whole is two spellings of one form).
  - Slash labels left whole (not gender pairs): 107 in en, 29 in es, 22 in pt,
    over preferred and other labels of occupations and skills.
  - Folding makes no two concepts with different preferred labels collide
    that case alone does not already make collide, in any language. Over all
    labels it adds 17 shared keys for en occupations (997 exact, 999 ignoring
    case, 1,016 folded), 2 for pt occupations, 1 each for en and es skills,
    none elsewhere. Accepting either half of a gender pair involves 11 more
    es occupations and 3 more pt occupations in a shared key (out of 3,039).
  - ESCO itself gives one preferred label to two concepts 13 times in es
    occupations, 20 in es skills, 1 and 9 in pt: no scorer can tell those
    apart by label.
  - loose_key (an article, a plural, a spelling variant apart) brings into
    a shared key concepts that the fold keeps apart: none in English, 4 of
    3,039 occupations in es and 4 in pt, 18 of 13,939 skills in es and 36 in
    pt. evalset.sources takes an alternative label out of a concept's accept
    list when its loose key is another concept's preferred label.
"""
import json
import re
import unicodedata
from functools import lru_cache

__all__ = [
    "strip_markers", "extract_json", "clean_prose",
    "as_object", "get_field", "as_text", "as_list", "as_records", "as_class",
    "read_object", "bare_field", "read_class", "json_values", "strip_prompt", "lone_value",
    "fold", "gender_split", "label_forms", "accept_forms", "readings",
    "matches_forms", "loose_key", "soft_words", "content_words", "gender_twin",
    "norm_isco", "norm_soc", "code_prefix_score", "code_depth",
    "ISCO_LEVELS", "SOC_LEVELS", "NAME_KEYS",
]


# ---------------------------------------------------------------------------
# Chat-template debris
# ---------------------------------------------------------------------------

# Thinking blocks, as (opener, closer) patterns. The text between them is the
# model's scratch work and never the answer.
_THINK = (
    (r"<think>", r"</think>"),
    (r"<thinking>", r"</thinking>"),
    (r"<thought>", r"</thought>"),
    (r"<reasoning>", r"</reasoning>"),
    (r"<\|channel>\s*thought", r"<channel\|>"),
    (r"<\|think\|>", r"<\|/think\|>"),
    (r"<start_of_thought>", r"<end_of_thought>"),
)
# Start of a turn. The role word after it is part of the marker when it ends
# the line (so an answer that happens to begin with 'model' keeps its word).
_TURN_START = (
    r"(?:<start_of_turn>|<\|turn>|<\|turn\|>|<\|im_start\|>|"
    r"<\|start_header_id\|>)[ \t]*"
    r"(?:(?P<role>model|assistant|user|system)(?=[ \t]*(?:\n|<|\Z)))?"
    r"(?:<\|end_header_id\|>)?[ \t]*\n?"
)
# End of a turn or of the text.
_TURN_END = (
    r"<end_of_turn>|<turn\|>|<eos>|</s>|<\|im_end\|>|<\|eot_id\|>|"
    r"<\|endoftext\|>|<\|end_of_text\|>|<\|end\|>"
)
# Tokens that mean nothing wherever they stand.
_FILLER = r"<bos>|<s>|<pad>|<unused\d+>|<\|begin_of_text\|>"

_RE_TURN_START = re.compile(_TURN_START)
_RE_BOUNDARY = re.compile("(?:" + _TURN_END + ")|(?:" + _TURN_START + ")")
_RE_FILLER = re.compile(_FILLER)


_THINK_RE = tuple((re.compile(opener, re.I), re.compile(closer, re.I)) for opener, closer in _THINK)
_RE_ANGLE = re.compile(r"<[|/A-Za-z]")


def _strip_thinking(s):
    """`s` without thinking blocks. One pass per kind of block: an opener
    is paired with the next closer behind it, and the search stops at the
    first opener that has none (no later one has one either), so a text made
    of a hundred thousand openers costs no more than its length."""
    if _RE_ANGLE.search(s) is None:
        return s
    for opener, closer in _THINK_RE:
        first = opener.search(s)
        if first is None and closer.search(s) is None:
            continue
        # Closed blocks.
        out, pos, a = [], 0, first
        while a is not None:
            b = closer.search(s, a.end())
            if b is None:
                break
            out += [s[pos:a.start()], " "]
            pos = b.end()
            a = opener.search(s, pos)
        if pos:
            out.append(s[pos:])
            s = "".join(out)
        # A closer with no opener: the template opened the block in the
        # prompt, so everything up to the closer is scratch work.
        m = None
        for m in closer.finditer(s):
            pass
        if m is not None:
            s = s[m.end():]
        # An opener that is never closed: the output was cut off inside the
        # scratch work, so no answer follows it.
        m = opener.search(s)
        if m is not None:
            s = s[:m.start()]
    return s


_RE_USER_LINE = re.compile(r"^[ \t]*user[ \t]*$", re.M)
_RE_MODEL_LINE = re.compile(r"^[ \t]*model[ \t]*$", re.M)


def _cut_plain_turn(s):
    """`s` up to a next turn written without its markers: a line that holds
    only 'user', with text before it and a line that holds only 'model'
    somewhere behind it. A decode that drops the special tokens turns
    '<end_of_turn>\\n<start_of_turn>user\\n...<start_of_turn>model\\n...' into
    exactly that, and what a model writes after its own turn is not its
    answer. A 'user' line that opens the text is the prompt kept by the
    decode and is left for strip_prompt."""
    for m in _RE_USER_LINE.finditer(s):
        if not s[:m.start()].strip():
            continue
        return s[:m.start()] if _RE_MODEL_LINE.search(s, m.end()) is not None else s
    return s


def strip_markers(output):
    """The answer text of a raw model output, without chat-template debris.

    Rules, in order:
      1. A thinking block (<think>...</think>, <thinking>, <thought>,
         <reasoning>, Gemma's <|channel>thought...<channel|>) is removed. A
         closer without an opener removes everything before it; an opener
         without a closer removes everything after it (the output ended
         inside the scratch work, so there is no answer).
      2. Filler tokens (<bos>, <s>, <pad>, <unusedN>) are removed.
      3. If the text opens with a turn marker (<start_of_turn>, <|turn>,
         <|im_start|>, a header id), the answer starts after the FIRST model
         or assistant turn marker: a decode that still holds the prompt is
         read correctly. Otherwise the answer starts at the beginning.
      4. The answer ends at the next turn marker of any kind (<end_of_turn>,
         <turn|>, <eos>, </s>, <|im_end|>, <|eot_id|>, a new turn): what a
         model writes after ending its turn is not its answer.
      5. The same for a next turn whose markers the decode dropped: the
         answer ends before a line that holds only 'user' when text stands
         before it and a line that holds only 'model' follows it.

    Anything that is not a str gives ''. Tags that are part of ordinary text
    (ESCO writes <i>software</i> in a few Portuguese labels) are left alone.
    """
    if not isinstance(output, str):
        return ""
    s = _strip_thinking(output)
    s = _RE_FILLER.sub("", s).strip()
    m = _RE_TURN_START.match(s)
    if m is not None:
        first_model = None
        for t in _RE_TURN_START.finditer(s):
            if t.group("role") in ("model", "assistant"):
                first_model = t
                break
        if first_model is not None:
            s = s[first_model.end():]
        else:
            while m is not None:
                s = s[m.end():].lstrip()
                m = _RE_TURN_START.match(s)
    m = _RE_BOUNDARY.search(s)
    if m is not None:
        s = s[:m.start()]
    if "user" in s:
        s = _cut_plain_turn(s)
    return s.strip()


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_STRICT = json.JSONDecoder()
# strict=False lets a string hold a raw newline or tab, which JSON forbids but
# models write; the meaning is the same.
_LOOSE = json.JSONDecoder(strict=False)
_RE_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n?(.*?)```", re.S)
_RE_OPEN_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n?(.*)\Z", re.S)
_SMART_DOUBLE = {0x201C: '"', 0x201D: '"', 0x201E: '"', 0x201F: '"', 0xFF02: '"'}
_PY_LITERALS = {"None": "null", "True": "true", "False": "false"}
_MAX_STARTS = 64        # opening brackets tried before giving up
_MAX_DEPTH = 64         # brackets open at once; no answer nests a tenth as deep
_MAX_TEXT = 20000       # characters of one output that are read (see json_values)
_CLOSER = {"{": "}", "[": "]"}


def _loads(s, decoder=_STRICT):
    """json.loads that returns (ok, value) and never raises."""
    try:
        value, end = decoder.raw_decode(s)
    except (ValueError, RecursionError):
        return False, None
    if s[end:].strip():
        return False, None
    return True, value


def _walk(s, start):
    """Walk the bracket structure that opens at s[start].

    Returns (end, stack, in_string, last_comma). `end` is the index after the
    matching closer, or None when the text ends first; then `stack` holds the
    brackets still open, `in_string` says whether a string was open, and
    `last_comma` is (index, open brackets at that point) for the last comma
    outside a string, or None. A structure that opens more than _MAX_DEPTH
    brackets at once is not walked further (it is no answer, and the copy of
    the open brackets kept at each comma would make the walk quadratic).
    """
    stack, in_string, escaped, last_comma = [], False, False, None
    i, n = start, len(s)
    while i < n:
        ch = s[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
            if len(stack) > _MAX_DEPTH:
                return None, [], False, None      # too deep: not an answer
        elif ch in "}]":
            if not stack or _CLOSER[stack[-1]] != ch:
                return None, [], False, None      # mismatched: not JSON here
            stack.pop()
            if not stack:
                return i + 1, [], False, None
        elif ch == ",":
            last_comma = (i, list(stack))
        i += 1
    return None, stack, in_string, last_comma


def _repair_span(span):
    """A balanced span with the two harmless slips fixed, outside strings only:
    a comma straight before a closing bracket is dropped, and Python's None,
    True and False become null, true and false."""
    out, i, n = [], 0, len(span)
    in_string = escaped = False
    while i < n:
        ch = span[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and span[j] in " \t\r\n":
                j += 1
            if j < n and span[j] in "}]":
                i += 1
                continue
        if ch.isalpha():
            j = i
            while j < n and (span[j].isalnum() or span[j] == "_"):
                j += 1
            word = span[i:j]
            out.append(_PY_LITERALS.get(word, word))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _close_truncated(s, start, stack, in_string, last_comma):
    """Candidates for a structure cut off by the end of the text: first with
    the open string and brackets closed where they stand, then cut back to the
    last comma (which drops a dangling key or half-written item)."""
    body = s[start:]
    if in_string:
        if body.endswith("\\") and not body.endswith("\\\\"):
            body = body[:-1]
        body += '"'
    body = body.rstrip()
    if body.endswith(","):
        body = body[:-1]
    elif body.endswith(":"):
        body += " null"
    yield body + "".join(_CLOSER[b] for b in reversed(stack))
    if last_comma is not None:
        idx, open_then = last_comma
        yield s[start:idx] + "".join(_CLOSER[b] for b in reversed(open_then))


def _scan(s):
    """The first JSON object or list in `s`, by position of its opening
    bracket. Returns (found, value, repaired).

    At each '{' or '[' in turn: a strict parse; else, when the brackets
    balance, a parse after _repair_span; else, when the text ends before they
    balance, a parse after _close_truncated. The first start that gives a
    value wins, so an outer object with a slip is repaired rather than one of
    its inner lists being returned.
    """
    starts = 0
    for m in re.finditer(r"[{\[]", s):
        starts += 1
        if starts > _MAX_STARTS:
            break
        p = m.start()
        try:
            value, _ = _STRICT.raw_decode(s, p)
            return True, value, False
        except (ValueError, RecursionError):
            pass
        end, stack, in_string, last_comma = _walk(s, p)
        if end is not None:
            fixed = _repair_span(s[p:end])
            for decoder in (_STRICT, _LOOSE):
                ok, value = _loads(fixed, decoder)
                if ok:
                    return True, value, True
        elif stack:
            for cand in _close_truncated(s, p, stack, in_string, last_comma):
                ok, value = _loads(_repair_span(cand), _LOOSE)
                # An empty result means nothing had been written yet.
                if ok and isinstance(value, (dict, list)) and value:
                    return True, value, True
    return False, None, False


def _fence_bodies(s):
    """The bodies of ``` blocks, in order; an unclosed last block counts."""
    bodies, last = [], 0
    for m in _RE_FENCE.finditer(s):
        bodies.append(m.group(2))
        last = m.end()
    m = _RE_OPEN_FENCE.search(s, last)
    if m is not None:
        bodies.append(m.group(2))
    return bodies


def extract_json(output):
    """Find the JSON value in a raw model output: (value or None, status).

    Steps; the first that gives a value wins:
      1. The whole text (after strip_markers) is JSON. status 'clean' when the
         raw output was already that text, else 'extracted'. A bare list,
         string or number is returned as it is: the task scorer decides
         whether the shape is acceptable. A JSON string that itself holds a
         JSON object or list (the answer encoded twice) is opened: 'repaired'.
      2. A ``` block (any language tag, closed or cut off) holds JSON:
         'fenced'. Blocks are tried in order and come before step 3 because a
         fenced block is where a chat model puts its answer.
      3. The first object or list found in the text, by the position of its
         opening bracket: 'extracted'. When several complete values are
         present the first one is taken; text before, between and after is
         ignored.
      4. As 3, after typographic double quotes (“ ” „) are read as '"':
         'repaired'.

    Repairs, each tried only when the strict parse at that place fails, each
    reported as 'repaired':
      - a trailing comma before } or ] is dropped;
      - Python's None / True / False are read as null / true / false;
      - a raw newline or tab inside a string is accepted;
      - an object or list cut off by the end of the text (the token limit) is
        closed where it stands; if that does not parse, it is cut back to its
        last comma. The value is then a prefix of what the model was writing.
        A lone '{' or '[' with nothing in it is not a value.

    Not accepted, on purpose: single-quoted strings and unquoted keys or
    values. Repairing them would also turn a format template that the model
    echoed, such as {"choice": x}, into an answer.

    The value is None exactly when the status is 'none'; a bare JSON null is
    no answer. Never evaluates anything; only json parsing. Never raises.
    """
    if not isinstance(output, str):
        return None, "none"
    text = strip_markers(output)
    if not text:
        return None, "none"
    untouched = text == output.strip()

    ok, value = _loads(text)
    if ok and value is not None:
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            ok2, inner = _loads(value.strip())
            if ok2 and isinstance(inner, (dict, list)):
                return inner, "repaired"
        return value, ("clean" if untouched else "extracted")

    for body in _fence_bodies(text):
        body = body.strip()
        if not body:
            continue
        ok, value = _loads(body)
        if ok and value is not None:
            return value, "fenced"
        found, value, repaired = _scan(body)
        if found:
            return value, ("repaired" if repaired else "fenced")

    found, value, repaired = _scan(text)
    if found:
        return value, ("repaired" if repaired else "extracted")

    smart = text.translate(_SMART_DOUBLE)
    if smart != text:
        ok, value = _loads(smart)
        if ok and value is not None:
            return value, "repaired"
        found, value, _ = _scan(smart)
        if found:
            return value, "repaired"
    return None, "none"


_RE_OPEN = re.compile(r"[{\[]")
_MAX_VALUES = 64        # complete values kept from one output
_RE_ROLE_LINE = re.compile(r"\A\s*(?:model|assistant)[ \t]*\n", re.I)


def strip_prompt(text, prompt):
    """`text` after the last copy of `prompt` it holds; `text` itself when it
    holds none.

    A decode that skipped the special tokens gives 'user\\n<prompt>\\nmodel\\n
    <answer>', and a model may quote the whole question before answering it.
    Whatever stands up to the end of the question is not the answer. The copy
    is found whatever its line breaks and spacing; a prompt of fewer than
    three words is never looked for. A line holding only 'model' or
    'assistant' straight after the copy is dropped with it.
    """
    if not isinstance(text, str) or not isinstance(prompt, str):
        return text
    words = prompt.split()
    if len(words) < 3:
        return text
    whole = prompt.strip()
    at = text.rfind(whole)
    if at >= 0:
        end = at + len(whole)
    else:
        # Cheap refusals first: a copy holds the prompt's first, middle and
        # last word. Only then is the copy looked for with any spacing.
        if words[0] not in text or words[-1] not in text or words[len(words) // 2] not in text:
            return text
        last = None
        for last in re.finditer(r"\s+".join(re.escape(w) for w in words), text):
            pass
        if last is None:
            return text
        end = last.end()
    return _RE_ROLE_LINE.sub("", text[end:], count=1)


def _scan_all(s):
    """Every top-level JSON object or list in `s`, in order:
    [(value, repaired, start, end, cut)].

    As _scan at each opening bracket, but after a value is read the search
    goes on behind it, so a value inside another is never returned apart. A
    structure cut off by the end of the text is the last value, and `cut`
    is True for it: it is a prefix of what the model was writing.
    """
    out, pos, failed, n = [], 0, 0, len(s)
    while len(out) < _MAX_VALUES and failed <= _MAX_STARTS:
        m = _RE_OPEN.search(s, pos)
        if m is None:
            break
        p = m.start()
        try:
            value, end = _STRICT.raw_decode(s, p)
            out.append((value, False, p, end, False))
            pos = end
            continue
        except (ValueError, RecursionError):
            pass
        end, stack, in_string, last_comma = _walk(s, p)
        found = False
        if end is not None:
            fixed = _repair_span(s[p:end])
            for decoder in (_STRICT, _LOOSE):
                ok, value = _loads(fixed, decoder)
                if ok:
                    out.append((value, True, p, end, False))
                    pos, found = end, True
                    break
        elif stack:
            for cand in _close_truncated(s, p, stack, in_string, last_comma):
                ok, value = _loads(_repair_span(cand), _LOOSE)
                if ok and isinstance(value, (dict, list)) and value:
                    out.append((value, True, p, n, True))
                    pos, found = n, True
                    break
        if not found:
            failed += 1
            pos = p + 1
    return out


def _fence_spans(s):
    spans, last = [], 0
    for m in _RE_FENCE.finditer(s):
        spans.append((m.start(2), m.end(2)))
        last = m.end()
    m = _RE_OPEN_FENCE.search(s, last)
    if m is not None:
        spans.append((m.start(2), m.end(2)))
    return spans


def json_values(output, prompt=None):
    """Every JSON value in a raw model output, in the order written:
    [(value, status, fenced)].

    The text is first cleaned with strip_markers and, when `prompt` (the
    row's user text) is given, with strip_prompt. Then:
      - the whole text is JSON: that one value, status 'clean' when the raw
        output was exactly it, else 'extracted' (a JSON string that itself
        holds an object or list is opened: 'repaired');
      - else every top-level object and list found in the text, with the
        repairs of extract_json; status 'fenced' for a value inside a ```
        block, 'extracted' otherwise, 'repaired' when a repair was needed;
      - else the same after typographic double quotes are read as '"'
        ('repaired').
    `fenced` says whether the value stood in a ``` block. A bare JSON null is
    no value. The list is empty when the output holds no JSON. Never raises.

    Only the last _MAX_TEXT (20,000) characters of the cleaned text are
    read: the longest gold answer is under 2,400 characters and the highest
    token ceiling gives about 7,000, so a longer text is a generation that
    ran away, and reading its end keeps the cost of one output bounded.
    """
    return [v[:3] for v in _values(output, prompt)]


def _values(output, prompt=None):
    """As json_values, each value with a fourth field: True when the value
    was cut off by the end of the text and closed by the reader."""
    if not isinstance(output, str):
        return []
    return list(_values_cached(output, prompt if isinstance(prompt, str) else None))


@lru_cache(maxsize=16)
def _values_cached(output, prompt):
    # One output is read by a task's score() and again by its classes(), and
    # some readers ask twice: the values are worked out once. Callers never
    # change a value they are given.
    text = strip_markers(output)
    if prompt:
        text = strip_prompt(text, prompt).strip()
    if not text:
        return ()
    untouched = text == output.strip()
    if len(text) > _MAX_TEXT:
        text = text[-_MAX_TEXT:]
    ok, value = _loads(text)
    if ok and value is not None:
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            ok2, inner = _loads(value.strip())
            if ok2 and isinstance(inner, (dict, list)):
                return ((inner, "repaired", False, False),)
        return ((value, "clean" if untouched else "extracted", False, False),)
    for attempt, source in enumerate((text, text.translate(_SMART_DOUBLE))):
        if attempt and source == text:
            break
        spans = _fence_spans(source)
        out = []
        for value, repaired, start, _end, cut in _scan_all(source):
            fenced = any(a <= start < b for a, b in spans)
            status = "repaired" if (repaired or attempt) else ("fenced" if fenced else "extracted")
            out.append((value, status, fenced, cut))
        if out:
            return tuple(out)
    return ()


def _canon(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


@lru_cache(maxsize=4096)
def _prompt_values(prompt):
    """The JSON values a prompt itself holds (its format templates), as a
    tuple of canonical texts with repeats."""
    return tuple(_canon(v[0]) for v in _scan_all(prompt))


_RE_PLACEHOLDER = re.compile(r"\A\s*(?:\.{2,}|…|<[^<>]*>|\[[^\[\]]*\])\s*\Z")


def _is_template(value):
    """True for an object or list that holds strings and whose every string
    is a placeholder ('...', '…', '<the label>', '[label]'): a format
    template written out, not an answer."""
    strings, stack = [], [value]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
        elif isinstance(v, str):
            strings.append(v)
    return bool(strings) and all(_RE_PLACEHOLDER.match(x) for x in strings)


def _is_cut(entry):
    return len(entry) > 3 and bool(entry[3])


def _choose(values, accepts, prompt=None):
    """The index in `values` (_values, or json_values) of the value that is
    the answer, or None.

    Only values `accepts` says have the asked shape count. One such value is
    the answer. Among several, templates written out with placeholders are
    set aside first, then copies of the prompt's own format examples (a
    value equal to one the prompt holds, as often as the prompt holds it,
    earliest copies first); the LAST value left is the answer: a model that
    restates the format, drafts, or thinks aloud gives its answer last.
    Except that a value cut off by the end of the text gives way to a
    complete one before it: a model that repeats its answer until the token
    limit has given the answer, and the cut-off repeat is a worse copy of it.

    When nothing is left, every value is one the prompt itself writes (a
    prompt may list its legal answers as JSON). Then the values are the
    answer's drafts and the last is the answer.

    One case has no answer: the prompt writes several examples of the asked
    shape and the output's values are exactly those, in the prompt's own
    order, once or several times over. That is the format line copied out,
    which chooses nothing.
    """
    fitting = [i for i, v in enumerate(values) if accepts(v[0])]
    if len(fitting) <= 1:
        return fitting[0] if fitting else None
    real = [i for i in fitting if not _is_template(values[i][0])]
    budget, examples = {}, []
    if isinstance(prompt, str) and prompt:
        for key in _prompt_values(prompt):
            budget[key] = budget.get(key, 0) + 1
            examples.append(key)
    kept = []
    for i in real:
        key = _canon(values[i][0])
        if budget.get(key, 0) > 0:
            budget[key] -= 1
        else:
            kept.append(i)
    written = [_canon(values[i][0]) for i in real]
    own = [key for key in examples if _accepted(accepts, key)]
    if len(own) > 1 and len(written) % len(own) == 0 and written == own * (len(written) // len(own)):
        return None
    if kept:
        whole = [i for i in kept if not _is_cut(values[i])]
        return whole[-1] if whole else kept[-1]
    return real[-1] if real else None


def _accepted(accepts, canonical):
    """accepts() of a value given by its canonical text (_canon)."""
    try:
        return bool(accepts(json.loads(canonical)))
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Prose
# ---------------------------------------------------------------------------

# A label a model may put in front of a prose answer. Matched only as the
# whole text before the first colon, because gold definitions themselves often
# open with 'Something: ...'.
_PROSE_LABELS = frozenset("""
description descripcion descricao definition definicion definicao answer
respuesta resposta response output salida saida result resultado text texto
paragraph parrafo paragrafo
""".split())
_QUOTE_PAIRS = (('"', '"'), ("“", "”"), ("«", "»"), ("'", "'"), ("‘", "’"))


def _bare(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold())
                   if c.isalpha())


def clean_prose(output, prompt=None):
    """The text of a prose answer.

    Rules, in order:
      1. strip_markers and, when `prompt` (the row's user text) is given,
         strip_prompt: a question copied out before the answer is no part of
         the answer.
      2. If the whole text is one ``` block, its body is the text.
      3. If the whole text is JSON: a string is the text; an object with
         exactly one string value gives that value; a list of strings is
         joined with spaces. (The prompt asked for no JSON; the wording is
         still judged.) Any other JSON is left as it is written.
      4. One leading label is removed: a known word ('Description',
         'Definición', 'Resposta', 'Answer' ... in en/es/pt, with optional
         markdown bold) followed by a colon; or a whole first line that ends
         with a colon when more text follows on later lines ('Here is the
         description:').
      5. Quotes around the whole text are removed, only when the same kind of
         quote does not also occur inside it.

    Whitespace inside the text is kept; the ends are stripped. A text with no
    label, fence or wrapping comes back unchanged apart from that strip.
    Only the first _MAX_TEXT (20,000) characters are kept: no reference is a
    tenth as long.
    """
    s = strip_markers(output)
    if prompt:
        s = strip_prompt(s, prompt).strip()
    if not s:
        return ""
    if len(s) > _MAX_TEXT:
        s = s[:_MAX_TEXT].rstrip()
    m = re.match(r"\A```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n?(.*?)```\Z", s, re.S)
    if m is not None:
        s = m.group(1).strip()
    if s[:1] in ('{', '[', '"'):
        ok, value = _loads(s)
        if ok:
            if isinstance(value, str):
                s = value.strip()
            elif isinstance(value, dict):
                strings = [v for v in value.values() if isinstance(v, str)]
                if len(value) == 1 and len(strings) == 1:
                    s = strings[0].strip()
            elif isinstance(value, list) and value and all(isinstance(v, str) for v in value):
                s = " ".join(v.strip() for v in value)
    # A leading label.
    m = re.match(r"\A[*_#\s]*([^\n:*_]{1,40}?)[*_\s]*:[*_ \t]*", s)
    if m is not None and _bare(m.group(1)) in _PROSE_LABELS and s[m.end():].strip():
        s = s[m.end():].strip()
    else:
        first, sep, rest = s.partition("\n")
        if sep and first.rstrip().endswith(":") and rest.strip():
            s = rest.strip()
    # Quotes around everything.
    for left, right in _QUOTE_PAIRS:
        if len(s) >= 2 and s.startswith(left) and s.endswith(right):
            inner = s[len(left):-len(right)]
            if left not in inner and right not in inner:
                s = inner.strip()
            break
    return s


# ---------------------------------------------------------------------------
# Lenient field readers
# ---------------------------------------------------------------------------

# Keys under which a list element given as an object most likely holds its
# name, in order of preference.
NAME_KEYS = ("label", "name", "skill", "knowledge", "occupation", "title",
             "preferredLabel", "preferred_label", "term", "value", "text",
             "english")
_WRAPPER_KEYS = ("answer", "result", "response", "output", "json", "data")


def _key(k):
    """Key comparison: case, underscores, hyphens and spaces do not count."""
    return "".join(c for c in str(k).casefold() if c.isalnum())


def get_field(obj, key, default=None, aliases=()):
    """obj[key], read leniently: an exact key first, then a key that differs
    only by case, '_', '-' or spaces ('Essential Skills', 'essentialSkills'),
    then the same for each alias. `default` when obj is not a dict or has no
    such key."""
    if not isinstance(obj, dict):
        return default
    for name in (key,) + tuple(aliases):
        if name in obj:
            return obj[name]
    wanted = [_key(name) for name in (key,) + tuple(aliases)]
    folded = {}
    for k, v in obj.items():
        folded.setdefault(_key(k), v)
    for w in wanted:
        if w in folded:
            return folded[w]
    return default


def as_object(value, expected_keys=()):
    """The object a scorer should read fields from, or None.

    A dict is returned as it is, except that a wrapper is opened: a dict with
    exactly one key, named 'answer', 'result', 'response', 'output', 'json' or
    'data', whose value is a dict. A list holding exactly one dict gives that
    dict. Anything else gives None, also when `expected_keys` is given and the
    object has none of them (by get_field's lenient key comparison).
    """
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        value = value[0]
    if not isinstance(value, dict):
        return None
    if len(value) == 1:
        (k, v), = value.items()
        if isinstance(v, dict) and _key(k) in _WRAPPER_KEYS:
            wanted = {_key(e) for e in expected_keys}
            if not wanted or _key(k) not in wanted:
                value = v
    if expected_keys:
        have = {_key(k) for k in value}
        if not any(_key(e) in have for e in expected_keys):
            return None
    return value


def as_text(value):
    """A scalar field as a string, or None.

    str -> stripped (None when empty). int -> its digits. A float with no
    fraction -> its integer digits ('2142.0' written as a number means 2142).
    A list with exactly one element, or a dict with exactly one value -> that
    element read the same way. Everything else (None, bool, longer lists)
    -> None.
    """
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return str(int(value)) if value == int(value) else repr(value)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return as_text(value[0])
    if isinstance(value, dict) and len(value) == 1:
        return as_text(next(iter(value.values())))
    return None


_RE_BULLET = re.compile(r"\A\s*(?:[-*•–—]+|\(?\d{1,3}[.)]|\(?[A-Za-z][.)])\s+")


def _element(x, keys):
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, dict):
        for k in keys:
            v = get_field(x, k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        strings = [v for v in x.values() if isinstance(v, str) and v.strip()]
        return strings[0].strip() if len(strings) == 1 else ""
    if isinstance(x, bool) or x is None:
        return ""
    if isinstance(x, (int, float)):
        return as_text(x) or ""
    return ""


def as_list(value, keys=NAME_KEYS):
    """A list field read leniently, as a list of raw strings (order and
    duplicates kept; nothing is folded here).

    - A list: a string element is kept (stripped); an object element gives its
      name, taken from the first of `keys` it has, else from its only string
      value; a number gives its digits; a nested list is flattened one level.
      An element that cannot be read gives '' and is KEPT, so that it still
      counts as one (wrong) prediction: junk does not shorten a list.
    - A single string: split on newlines, ';' or '|' when it has any, else on
      commas; list bullets and numbering are removed from each part. This
      breaks a label that itself holds a comma, which only matters for an
      answer that was already not a list.
    - A dict: its values, when every value is a string; else the one list
      among its values, when there is exactly one; else [].
    - None, a bool: []. A number: one element.
    """
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        if re.search(r"[\n;|]", s):
            parts = re.split(r"[\n;|]+", s)
        else:
            parts = s.split(",")
        parts = [_RE_BULLET.sub("", p).strip() for p in parts]
        return [p for p in parts if p]
    if isinstance(value, (int, float)):
        t = as_text(value)
        return [t] if t else []
    if isinstance(value, dict):
        vals = list(value.values())
        if vals and all(isinstance(v, str) for v in vals):
            return [v.strip() for v in vals]
        lists = [v for v in vals if isinstance(v, list)]
        return as_list(lists[0], keys) if len(lists) == 1 else []
    if isinstance(value, (list, tuple)):
        out = []
        for x in value:
            if isinstance(x, (list, tuple)):
                out.extend(_element(y, keys) for y in x)
            else:
                out.append(_element(x, keys))
        return out
    return []


def as_records(value, name_key):
    """A list of objects read leniently, as a list of dicts.

    A list: a dict element is kept; a string element becomes {name_key: it};
    anything else becomes {} (kept, so it counts as one wrong record). A
    single dict that has `name_key` is a list of one. A dict without it gives
    the one list among its values when there is exactly one. A string is read
    with as_list and each part becomes {name_key: part}. Otherwise [].
    """
    if isinstance(value, dict):
        if get_field(value, name_key) is not None:
            return [value]
        lists = [v for v in value.values() if isinstance(v, list)]
        return as_records(lists[0], name_key) if len(lists) == 1 else []
    if isinstance(value, str):
        return [{name_key: p} for p in as_list(value)]
    if isinstance(value, (list, tuple)):
        out = []
        for x in value:
            if isinstance(x, dict):
                out.append(x)
            elif isinstance(x, str) and x.strip():
                out.append({name_key: x.strip()})
            else:
                out.append({})
        return out
    return []


def as_class(value, classes, aliases=None):
    """The member of `classes` that `value` names, or None.

    The value (read with as_text) and each class are compared by letters and
    digits only, case ignored: 'Essential', ' essential. ', 'exact match' and
    'exactMatch', 'cross sector' and 'cross-sector', 'a)' and '(A)' and 'a'.
    `aliases` maps further spellings to a class (compared the same way), for
    example {'no link': 'unrelated'}.

    A class followed by a remark in brackets is the class: 'essential
    (normally required)', 'b (theatre technician)'. Not when the remark
    names another class ('essential (or optional)'). So is a class written
    twice with a separator between, in the same or other accepted words
    ('4: Considerable Preparation Needed', "6. Bachelor's Degree"); a
    number and the words of another class ("8. Bachelor's Degree") are no
    class. '4.0' is 4.

    Never a guess: a value that names no class, names two, or is null gives
    None. 'none' is a class only when `classes` holds it; it never matches a
    letter and null is not 'none' unless an alias says so.
    """
    text = as_text(value)
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text)
    whole = _RE_WHOLE_NUMBER.match(text)
    if whole is not None:
        text = whole.group(1)
    k = _key(text)
    if not k:
        return None
    table = {}
    for c in classes:
        table.setdefault(_key(c), c)
    for a, c in (aliases or {}).items():
        table.setdefault(_key(a), c)
    if k in table:
        return table[k]
    if len(text) <= _MAX_TWICE:
        for m in _RE_BETWEEN.finditer(text):
            head = table.get(_key(text[:m.start()]))
            if head is not None and head == table.get(_key(text[m.end():])):
                return head
    m = _RE_GLOSS.match(text)
    if m is None:
        return None
    head = table.get(_key(m.group(1)))
    if head is None:
        return None
    remark = m.group(2)
    if table.get(_key(remark), head) != head:
        return None
    for word in re.split(r"[^\w]+", remark):
        if len(word) > 1 and table.get(_key(word), head) != head:
            return None
    return head


_RE_WHOLE_NUMBER = re.compile(r"\A\s*(\d+)\.0+\s*\Z")
_RE_BETWEEN = re.compile(r"[-\u2010-\u2015\u2212:;=,.)]")
_MAX_TWICE = 200            # characters of a value that are searched for a class written twice
_RE_GLOSS = re.compile(r"\A\s*([^()\[\]]+?)\s*[(\[](.*?)[)\]]?\s*[.]?\s*\Z", re.S)


def read_object(output, expected_keys=(), list_key=None, prompt=None):
    """The object a task scorer reads its fields from: (dict or None, status).

    json_values gives every JSON value in the output; a value has the asked
    shape when as_object accepts it with `expected_keys`. One such value is
    the answer; among several, _choose takes the LAST one that is not a copy
    of a format template of `prompt` (the row's user text) nor a template
    written out with placeholders. So 'The format is {"occupation": "..."}.
    Answer: {...}', a draft before the answer, and the question quoted in
    front of the answer are all read as the answer; a JSON value with other
    keys ('{"key": "value"}', a '[1]' footnote) is passed over. An object
    that has none of the expected keys is not an answer to this prompt.

    With `list_key`, when no object has the asked shape, a bare JSON list
    where the prompt asked for {list_key: [...]} is read as that object (the
    last non-empty list of the output, a complete one before one cut off):
    the wrapping key carries no knowledge, and a list of the right things is
    the answer. So is the list under another key when the output's only
    JSON value is an object with that one key ({"answer": [...]}).

    status is the chosen value's ('clean', 'fenced', 'extracted',
    'repaired'); with no answer it is the first value's, or 'none'.
    """
    values = _values(output, prompt)
    chosen = _choose(values, lambda v: as_object(v, expected_keys) is not None, prompt)
    if chosen is not None:
        return as_object(values[chosen][0], expected_keys), values[chosen][1]
    status = values[0][1] if values else "none"
    if list_key is not None and not any(as_object(v[0], expected_keys) is not None for v in values):
        lists = [v for v in values if isinstance(v[0], list) and v[0]]
        whole = [v for v in lists if not _is_cut(v)]
        if lists:
            last = (whole or lists)[-1]
            return {list_key: last[0]}, last[1]
        found = lone_value(values)
        if isinstance(found, list) and found:
            return {list_key: found}, values[0][1]
    return None, status


def lone_value(values):
    """The value of an output's only JSON value when that is an object with
    exactly one key, else None: '{"answer": "b"}' where the prompt asked for
    {"choice": ...}. The name of the key carries no knowledge; the readers
    take the value as the one field they asked for, when the output holds no
    object of the asked shape."""
    if len(values) == 1 and isinstance(values[0][0], dict) and len(values[0][0]) == 1:
        return next(iter(values[0][0].values()))
    return None


def bare_field(output, key):
    """The value written after `key` when it carries no quotes, or None.

    '{"relation": essential}' is not JSON, yet what the model meant is plain.
    The value is taken only when it starts with a letter or a digit straight
    after the colon (so a single-quoted value is still refused, as everywhere
    else) and runs to the next ',', '}', quote or line end. The caller must
    check it against a closed set of classes: an echoed template such as
    {"choice": x} gives 'x', which is no class.
    """
    s = strip_markers(output)
    if not s or not isinstance(key, str) or not key:
        return None
    m = re.search(r'"?' + re.escape(key) + r'"?[ \t]*:[ \t]*([^\W_][^,}\n"\']{0,60})', s, re.I)
    if m is None:
        return None
    return m.group(1).strip() or None


def read_class(output, key, classes, aliases=None, null_class=None, prompt=None, key_aliases=()):
    """The class a raw output gives for `key`: (class or None, status).

    In order: the field `key` (or one of `key_aliases`) of the JSON object
    in the output, read with as_class; a JSON null there is `null_class`
    when one is given (a task whose classes include "none" may read null as
    it). When the output holds several such objects the answer is chosen as
    in read_object: the last that is not a copy of a template of `prompt`.
    When the output holds no JSON at all: the whole cleaned text, when it is
    exactly one class ('essential', 'b)'); then bare_field (an unquoted
    value). A bare JSON string is read the same way, and so is the value of
    an object with one key of another name when it is the output's only
    JSON ('{"answer": "optional"}'). Never a guess from a sentence: 'I
    think it is optional' gives None. status is the chosen value's, or
    'repaired' when a fallback read it.
    """
    keys = (key,) + tuple(key_aliases)
    values = _values(output, prompt)
    chosen = _choose(values, lambda v: as_object(v, keys) is not None, prompt)
    if chosen is not None:
        obj, status = as_object(values[chosen][0], keys), values[chosen][1]
        field = get_field(obj, key, default=_MISSING, aliases=key_aliases)
        if field is None and null_class is not None:
            return null_class, status
        if field is not _MISSING:
            return as_class(field, classes, aliases), status
        return None, status
    if not values:
        found = as_class(clean_prose(output, prompt), classes, aliases)
        if found is None:
            found = as_class(bare_field(output, key), classes, aliases)
        return found, ("repaired" if found is not None else "none")
    if len(values) == 1 and isinstance(values[0][0], str):
        return as_class(values[0][0], classes, aliases), values[0][1]
    found = lone_value(values)
    if isinstance(found, str):
        return as_class(found, classes, aliases), values[0][1]
    return None, values[0][1]


_MISSING = object()


# ---------------------------------------------------------------------------
# Folding a label into a comparison key
# ---------------------------------------------------------------------------

_RE_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,9}>")
# Apostrophes are dropped with no space, so "performers' needs",
# "performers’ needs" and "performers needs" are one key.
_APOSTROPHES = frozenset("'’‘ʼ`´′")
_AND = {"en": "and", "es": "y", "pt": "e"}


def _lang(lang):
    """A language argument that is safe as a cache key: a str or None."""
    return lang if isinstance(lang, str) else None


_AMP = "\x00"          # stands for '&' between the two passes of fold


class _FoldTable(dict):
    """What fold does with one character, worked out once per character and
    then looked up by str.translate: keep it, drop it, or make it a space."""

    def __missing__(self, code):
        ch = chr(code)
        if ch.isalnum() or ch in "+#":
            out = ch
        elif unicodedata.combining(ch) or ch in _APOSTROPHES or unicodedata.category(ch) == "Cf":
            out = None
        elif ch == "&":
            out = _AMP
        else:
            out = " "
        self[code] = out
        return out


_FOLD_TABLE = _FoldTable()


def fold(text, lang=None):
    """The comparison key of a label. Two labels are 'the same' when their
    keys are equal.

    Steps:
      1. Unicode NFKC (full-width forms, ligatures, º and ª become plain).
      2. Simple markup tags are removed (<i>software</i> -> software).
      3. casefold.
      4. Accents are removed (NFKD, combining marks dropped). ñ becomes n and
         ç becomes c with the rest: measured on ESCO 1.2.1, no two different
         occupations or skills in es or pt differ only by ñ/n or ç/c, so the
         choice changes no result and forgives a keyboard without the letter.
      5. Apostrophes are dropped without a space; invisible format characters
         (zero-width space, soft hyphen) are dropped.
      6. Every other character that is not a letter or a digit becomes a
         space: hyphens and dashes of every kind, slashes, commas, full stops,
         brackets, quotation marks of every kind. So 'import/export manager',
         'import-export manager' and 'import export manager' are one key, and
         'Teachers, Postsecondary' equals 'teachers postsecondary'.
         '+' and '#' are kept (C++, C#, I+D).
         '&' becomes the word for 'and' in `lang` (and / y / e) when `lang` is
         given, else it stays '&' as a word of its own.
      7. Whitespace is collapsed and the ends stripped.

    Word order and every letter and digit still count. fold is idempotent.
    Anything that is not a str gives ''.
    """
    if not isinstance(text, str):
        return ""
    return _fold(text, _lang(lang))


@lru_cache(maxsize=200000)
def _fold(text, lang):
    s = unicodedata.normalize("NFKC", text)
    if "<" in s:
        s = _RE_TAG.sub(" ", s)
    s = unicodedata.normalize("NFKD", s.casefold()).translate(_FOLD_TABLE)
    if _AMP in s:
        s = s.replace(_AMP, " " + _AND.get(lang, "&") + " ")
    return " ".join(s.split())


# ---------------------------------------------------------------------------
# Gender pairs
# ---------------------------------------------------------------------------

# How the two words of a gender pair differ after their common beginning, as
# (ending of one, ending of the other). Measured on every ESCO 1.2.1 label
# that holds a slash (en, es, pt; occupations and skills), plus the plurals.
_GENDER_ENDINGS = frozenset([
    ("", "a"), ("o", "a"), ("e", "a"), ("os", "as"), ("es", "as"),  # director/a, técnico/a, jefe/a
    ("or", "riz"), ("ores", "rices"),                # actor/actriz, ator/atriz
    ("", "sa"), ("", "esa"),                          # alcalde/alcaldesa, chófer/choferesa
    ("o", ""), ("o", "ina"), ("ao", "ona"), ("eu", "eia"),  # tecelão/tecelã, maestro/maestrina
    ("", "ess"), ("er", "ress"), ("or", "ress"),     # host/hostess, waiter/waitress, actor/actress
    ("man", "woman"), ("men", "women"),               # doorman/doorwoman
    ("r", "se"), ("n", "id"), ("aster", "istress"),  # masseur/masseuse, barman/barmaid, choirmaster
])
# Pairs with no common beginning, listed whole.
_GENDER_IRREGULAR = frozenset([
    ("master", "mistress"), ("monk", "nun"), ("monge", "freira"),
    ("mayordomo", "gobernanta"), ("mordomo", "governanta"),
])
_MIN_STEM = 2          # 'ator/atriz' shares only 'at'
# An abbreviated feminine: 'técnico/a', 'redactor/a', 'director/ora'.
_RE_ABBREV = re.compile(r"\A-?(a|as|[a-zà-ÿ]{1,3}as?|t?riz)\Z", re.I)
_RE_PAREN = re.compile(r"\A(?P<w>[^\W\d_]{3,})\((?P<s>-?[^\W\d_]{1,5})\)(?P<t>[,.;:]?)\Z")
_EDGE = "()[]{}«»\"“”'‘’,.;:"
_OR = {"en": "or", "es": "o", "pt": "ou"}


def _pair_parts(a, b):
    """Are the plain words a and b a gender pair? (both already folded)"""
    if a == b:
        return False
    if (a, b) in _GENDER_IRREGULAR or (b, a) in _GENDER_IRREGULAR:
        return True
    i, n = 0, min(len(a), len(b))
    while i < n and a[i] == b[i]:
        i += 1
    if i < _MIN_STEM:
        return False
    ends = (a[i:], b[i:])
    return ends in _GENDER_ENDINGS or (ends[1], ends[0]) in _GENDER_ENDINGS


def _gender_words(a, b):
    """Are two written words a gender pair? Hyphenated compounds are compared
    part by part ('bombero-conductor' / 'bombera-conductora'): every part the
    same or a pair, and at least one a pair."""
    pa, pb = fold(a).split(), fold(b).split()
    if not pa or len(pa) != len(pb):
        return False
    differing = 0
    for x, y in zip(pa, pb):
        if x == y:
            continue
        if not _pair_parts(x, y):
            return False
        differing += 1
    return differing > 0


def _expand_abbrev(word, suffix):
    """'técnico' + 'a' -> 'técnica'; 'director' + 'ora' -> 'directora';
    None when the result is not a gender pair with `word`."""
    suffix = suffix.lstrip("-")
    if len(fold(word)) < 3 or not _RE_ABBREV.match(suffix):
        return None
    w, s = word, suffix.casefold()
    low = w.casefold()
    if s == "a":
        full = w[:-1] + suffix if low[-1:] in ("o", "e") else w + suffix
    elif s == "as":
        full = w[:-2] + suffix if low[-2:] in ("os", "es") else w + suffix
    else:
        cut = low.rfind(s[0], max(0, len(low) - 4))
        full = w[:cut] + suffix if cut > 0 else w + suffix
    return full if _gender_words(word, full) else None


def _token_pair(token):
    """A token such as 'comprador/compradora', 'técnico/a' or 'director(a)'
    as (first, second), or None when it is not a gender pair."""
    m = _RE_PAREN.match(token)
    if m is not None:
        full = _expand_abbrev(m.group("w"), m.group("s"))
        if full is not None:
            return m.group("w") + m.group("t"), full + m.group("t")
        return None
    if token.count("/") != 1:
        return None
    lead = token[:len(token) - len(token.lstrip(_EDGE))]
    tail = token[len(token.rstrip(_EDGE)):]
    core = token[len(lead):len(token) - len(tail)]
    if core.count("/") != 1:
        return None
    a, b = core.split("/")
    if not a or not b:
        return None
    if _gender_words(a, b):
        return lead + a + tail, lead + b + tail
    full = _expand_abbrev(a, b)
    if full is not None:
        return lead + a + tail, lead + full + tail
    return None


def _tidy_slashes(label):
    """Spaces beside a slash and a slash at either end are data-entry slips
    ('tornero/ tornera', '.../directora de .../'), not content."""
    s = " ".join(label.split())
    s = re.sub(r"\s*/\s*", "/", s)
    return s.strip("/").strip()


def _same_rest(a, b):
    """True when two lists of words are the same words, gender apart, up to
    one word on each side."""
    rest, spare = [fold(w) for w in b], 0
    for w in a:
        f = fold(w)
        hit = next((k for k, x in enumerate(rest) if x == f or _gender_words(f, x)), None)
        if hit is None:
            spare += 1
        else:
            del rest[hit]
    return spare <= 1 and len(rest) <= 1


def _split_at(s, i, width, strict=False):
    left, right = s[:i].strip(), s[i + width:].strip()
    if not left or not right:
        return None
    lw, rw = left.split(), right.split()
    if _gender_words(lw[0], rw[0]) and (not strict or _same_rest(lw[1:], rw[1:])):
        return [left, right]
    # 'head waiter/head waitress', 'artista callejero/artista callejera': the
    # gendered word is not the first. Then the two sides must line up word
    # for word, each word the same or a pair.
    if len(lw) == len(rw):
        differing = 0
        for a, b in zip(lw, rw):
            if fold(a) == fold(b):
                continue
            if not _gender_words(a, b):
                return None
            differing += 1
        if differing:
            return [left, right]
    return None


_MAX_LABEL = 400        # characters; the longest ESCO label is under 300
_MAX_SLASHES = 8


@lru_cache(maxsize=100000)
def _gender_split(label, lang, strict=False):
    if len(label) > _MAX_LABEL or label.count("/") > _MAX_SLASHES:
        return (label,)                     # no label: never split, never slow
    if "/" not in label and "(" not in label:
        word = _OR.get(lang)
        if not word or (" " + word + " ") not in label.casefold():
            return (label,)
    s = _tidy_slashes(label)
    if not s:
        return (label,)
    tokens = s.split(" ")
    marked = [i for i, t in enumerate(tokens) if "/" in t or _RE_PAREN.match(t)]
    # T: a marked token is itself a pair. Marked tokens that are not pairs
    # ('importación/exportación' beside 'director/directora') stay as written.
    if marked:
        pairs = {i: _token_pair(tokens[i]) for i in marked}
        pairs = {i: p for i, p in pairs.items() if p is not None}
        if pairs:
            first = " ".join(pairs[i][0] if i in pairs else t for i, t in enumerate(tokens))
            second = " ".join(pairs[i][1] if i in pairs else t for i, t in enumerate(tokens))
            return (first, second)
    # S: two full forms on either side of one slash.
    slashes = [i for i, ch in enumerate(s) if ch == "/"]
    for i in slashes:
        halves = _split_at(s, i, 1, strict)
        if halves is not None:
            return tuple(halves)
    # I: the same form written twice.
    if len(slashes) == 1:
        left, right = s[:slashes[0]], s[slashes[0] + 1:]
        if fold(left) and fold(left) == fold(right):
            return (left.strip(),)
    # The same, joined by the language's 'or' instead of a slash.
    word = _OR.get(lang)
    if word and not slashes:
        for m in re.finditer(r"\s" + word + r"\s", s, flags=re.I):
            halves = _split_at(s, m.start(), m.end() - m.start(), strict)
            if halves is not None:
                return tuple(halves)
    return (label,)


def gender_split(label, lang=None, strict=False):
    """The readings of a label that may name both genders: a list of one or
    two raw strings (the caller folds them).

    A label is split only when the slash separates two gendered forms of the
    same words. Three shapes are recognised, in this order:

      T  a word holding the slash is itself a pair, anywhere in the label and
         as often as needed: 'actor/actriz', 'comprador/compradora de café
         verde', 'hotel doorman/doorwoman', 'pirata informático/informática
         ético/ética', and the abbreviated 'técnico/a de ...', 'redactor/a',
         'director(a) técnico(a)'. Readings: all first forms, all second
         forms. A slashed word in the same label that is not a pair is left
         as written ('director/directora de importación/exportación').
      S  two full forms: 'director técnico/directora técnica'. Either the
         FIRST words of the two sides are a pair, and the rest is not
         compared, because ESCO's two sides often differ by a slip ('... del
         medio ambiente/... del medioambiente'); or the two sides line up
         word for word, each word the same or a pair ('head waiter/head
         waitress'). Readings: the two sides as written. With strict=True
         (a value written by a model: readings) the rest IS compared: the
         two sides must be the same words, gender apart, up to one word on
         each side, or 'comprador de TIC/compradora pública independiente'
         would put two occupations in one field and be paid for either.
      I  the same form written twice ('instructor de primeros
         auxilios/instructor de primeros auxilios'): one reading.

    Two words are a pair when, after folding, they share at least 2 opening
    letters and their endings are one of the gender endings measured on ESCO
    (-o/-a, -or/-ora, -e/-a, -or/-riz, -/-esa, -ão/-ã, -man/-woman, -er/-ress,
    -/-ess ...), or they are one of five irregular pairs (monk/nun,
    master/mistress, monge/freira, mayordomo/gobernanta, mordomo/governanta).

    Spaces beside a slash and a slash at either end are ignored. With `lang`
    given, the language's word for 'or' between two full forms is read like a
    slash ('director técnico o directora técnica'); that is for model outputs.

    Everything else is returned whole: 'import/export manager', 'puppet
    designer/maker', 'dog/cat boarding manager', 'QC/QA ...', 'TCP/IP',
    'aconselhar pacientes/clientes', 'seguir as instruções do/da dentista',
    and anything longer than 400 characters or with more than 8 slashes.
    """
    if not isinstance(label, str):
        return []
    return list(_gender_split(label, _lang(lang), bool(strict)))


@lru_cache(maxsize=100000)
def _label_forms(label, lang):
    forms = {fold(label, lang)}
    parts = _gender_split(label, None)
    for p in parts:
        forms.add(fold(p, lang))
    if len(parts) == 2:
        forms.add(fold(parts[0] + " " + parts[1], lang))
        forms.add(fold(parts[1] + " " + parts[0], lang))
    forms.discard("")
    return frozenset(forms)


def label_forms(label, lang):
    """The folded forms accepted for ONE source label.

    Always the whole label. For a gender pair (see gender_split) also each
    reading alone and the two readings in both orders, so 'directora técnica',
    'director técnico', 'directora técnica / director técnico' and
    'director técnico, directora técnica' are all accepted for
    'director técnico/directora técnica'. Applies in every language (ESCO's
    English has 'waiter/waitress'). A label that folds to nothing gives an
    empty set.
    """
    if not isinstance(label, str):
        return set()
    return set(_label_forms(label, _lang(lang)))


def accept_forms(labels, lang):
    """The accept set for several labels of one concept (preferred,
    alternative, hidden ...): the sorted union of label_forms, as a list so it
    can be stored in a row's 'score' block. One label may be given as a plain
    string; entries that are not strings are skipped."""
    if isinstance(labels, str):
        labels = (labels,)
    forms, lang = set(), _lang(lang)
    for label in labels or ():
        if isinstance(label, str):
            forms |= _label_forms(label, lang)
    return sorted(forms)


_ARTICLES = {
    "en": frozenset(("the", "a", "an")),
    "es": frozenset(("el", "la", "los", "las", "un", "una", "unos", "unas", "lo")),
    "pt": frozenset(("o", "a", "os", "as", "um", "uma", "uns", "umas")),
}
# A trailing bracket that names the classification, not the concept:
# 'sound operator (ESCO)', 'Phlebotomists [O*NET-SOC 31-9097.00]'.
_RE_SOURCE_BRACKET = re.compile(
    r"\s*[(\[]\s*(?:esco|isco|ciuo|citp|cnp|o\*?net|soc)\b[^()\[\]]*[)\]]\s*\Z", re.I)


def _without_article(text, lang):
    """`text` without one leading article of `lang`, or None when it has none
    (or nothing would be left)."""
    words = text.split()
    if len(words) > 1 and words[0].casefold().strip("\"'«“‘") in _ARTICLES.get(lang, ()):
        return " ".join(words[1:])
    return None


def readings(value, lang=None, single=False):
    """The folded readings of a value written by a model, most literal first.

    The whole value folded, then each gender reading (gender_split with
    strict=True: the two sides of a slash must be the same words, including
    'x o y' / 'x ou y' / 'x or y' in `lang`). A model that writes
    'Diretor(a) técnico(a)' or 'técnica/técnico de laboratorio' is read as
    naming both forms. Then the same for the value without a trailing bracket
    that names the source ('... (ESCO)', '... (ISCO-08 3521)') and, with
    `lang`, without one leading article ('the sound operator', 'el operador
    de sonido', 'o operador de som'): neither is part of a label. A value
    that is not text, or folds to nothing, gives [].

    With single=True a value that names both genders is given by its two
    gender readings only, not as a whole: word overlap is measured one
    gender at a time, or the gendered head word would count twice and
    'profesor/profesora de equitación' would share half its words with
    every 'profesor ...'.
    """
    text, lang = as_text(value), _lang(lang)
    if text is None:
        return []
    variants = [text]
    bare = _RE_SOURCE_BRACKET.sub("", text).strip()
    if bare and bare != text:
        variants.append(bare)
    for v in list(variants):
        short = _without_article(v, lang)
        if short:
            variants.append(short)
    out = []
    for v in variants:
        parts = [fold(p, lang) for p in _gender_split(v, lang, True)]
        for r in (parts if single and len(parts) == 2 else [fold(v, lang)] + parts):
            if r and r not in out:
                out.append(r)
    return out


def matches_forms(value, forms, lang=None):
    """True when any reading of the model's value is one of the accepted
    folded forms (a set, list or frozenset built by label_forms /
    accept_forms). Empty values never match."""
    if not forms:
        return False
    if not isinstance(forms, (set, frozenset, dict)):
        forms = set(forms)
    return any(r in forms for r in readings(value, lang))


# ---------------------------------------------------------------------------
# Loose keys and content words
# ---------------------------------------------------------------------------

# A preposition fused with an article, read as the preposition.
_CONTRACTIONS = {
    "es": {"del": "de", "al": "a"},
    "pt": {"do": "de", "da": "de", "dos": "de", "das": "de", "no": "em", "na": "em", "nos": "em",
           "nas": "em", "ao": "a", "aos": "a", "pelo": "por", "pela": "por", "pelos": "por",
           "pelas": "por", "num": "em", "numa": "em", "dum": "de", "duma": "de"},
}
# Words that carry no content in a label: prepositions and conjunctions.
_LINK_WORDS = {
    "en": frozenset("of for in on to and with at by from or as into per".split()),
    "es": frozenset("de en para con por y e o u a sobre entre segun".split()),
    "pt": frozenset("de em para com por e ou a sobre entre segundo".split()),
}
# British spellings and their American form, word by word. Applied to both
# sides of a comparison, so a rule that also rewrites a word spelled one way
# everywhere ('promise' -> 'promize') changes nothing.
_SPELL_EN = {
    "centre": "center", "centres": "centers", "centred": "centered", "theatre": "theater",
    "theatres": "theaters", "metre": "meter", "metres": "meters", "litre": "liter", "litres": "liters",
    "fibre": "fiber", "fibres": "fibers", "calibre": "caliber", "programme": "program",
    "programmes": "programs", "tyre": "tire", "tyres": "tires", "grey": "gray", "licence": "license",
    "licences": "licenses", "defence": "defense", "offence": "offense", "offences": "offenses",
    "practise": "practice", "practises": "practices", "practising": "practicing",
    "jewellery": "jewelry", "jeweller": "jeweler", "jewellers": "jewelers", "mould": "mold",
    "moulds": "molds", "moulding": "molding", "plough": "plow", "aluminium": "aluminum",
    "enquiry": "inquiry", "enquiries": "inquiries", "enquire": "inquire", "cheque": "check",
    "cheques": "checks", "kerb": "curb", "draught": "draft", "storey": "story",
    "artefact": "artifact", "artefacts": "artifacts", "ageing": "aging", "judgement": "judgment",
    "speciality": "specialty", "specialities": "specialties", "aeroplane": "airplane",
    "aeroplanes": "airplanes", "whilst": "while", "towards": "toward", "organisational": "organizational",
    "kilometre": "kilometer", "kilometres": "kilometers", "millimetre": "millimeter",
    "centimetre": "centimeter", "manoeuvre": "maneuver", "manoeuvres": "maneuvers",
    "pyjamas": "pajamas", "sceptical": "skeptical", "cosy": "cozy", "woollen": "woolen",
}
_SPELL_EN_PREFIX = (
    ("paed", "ped"), ("anaesth", "anesth"), ("haem", "hem"), ("gynaec", "gynec"),
    ("orthopaed", "orthoped"), ("logopaed", "logoped"), ("oestr", "estr"), ("foet", "fet"),
    ("leukaem", "leukem"), ("oesoph", "esoph"), ("diarrhoea", "diarrhea"), ("sulph", "sulf"),
    ("manoeuvr", "maneuver"), ("archaeolog", "archeolog"),
)
_SPELL_EN_SUFFIX = (
    (re.compile(r"is(e|es|ed|ing|er|ers|ation|ations|ational|able)\Z"), r"iz\1"),
    (re.compile(r"ys(e|es|ed|ing)\Z"), r"yz\1"),
    (re.compile(r"our(s|ed|ing|able|ite|ites|er|ers|ful|less|ist|ists|al)?\Z"), r"or\1"),
    (re.compile(r"ll(ing|ed|er|ers)\Z"), r"l\1"),
    (re.compile(r"ogue(s?)\Z"), r"og\1"),
)
# Portugal's spelling and Brazil's for the same word (ESCO's Portuguese is
# Portugal's; a model often writes Brazil's).
_SPELL_PT = {
    "equipa": "equipe", "equipas": "equipes", "registo": "registro", "registos": "registros",
    "controlo": "controle", "planeamento": "planejamento", "contacto": "contato",
    "contactos": "contatos", "contactar": "contatar", "facto": "fato", "seccao": "secao",
    "rececao": "recepcao", "concecao": "concepcao", "aspeto": "aspecto", "aspetos": "aspectos",
    "desporto": "esporte", "desportos": "esportes", "desportivo": "esportivo",
    "desportiva": "esportiva", "gestao": "gestao", "direcao": "direcao", "eletrico": "eletrico",
    "electrico": "eletrico", "electrica": "eletrica", "director": "diretor", "directora": "diretora",
    "actividade": "atividade", "actividades": "atividades", "projecto": "projeto",
    "projectos": "projetos", "accao": "acao", "optimizar": "otimizar", "optimizacao": "otimizacao",
    "ecra": "tela", "utilizador": "usuario", "utilizadores": "usuarios", "ficheiro": "arquivo",
    "ficheiros": "arquivos", "camiao": "caminhao", "comboio": "trem", "comboios": "trens",
    "autocarro": "onibus", "autocarros": "onibus", "telemovel": "celular", "monitorizar": "monitorar",
    "monitorizacao": "monitoramento", "planear": "planejar", "registar": "registrar",
    "detetar": "detectar", "gerenciar": "gerir", "gerenciamento": "gestao",
    # Plurals the endings below would get wrong: -eis of a word in unstressed
    # -il (the rule reads -eis as the plural of -el), and a singular in -s.
    "texteis": "textil", "portateis": "portatil", "fosseis": "fossil", "uteis": "util",
    "faceis": "facil", "dificeis": "dificil", "repteis": "reptil", "projeteis": "projetil",
    "frageis": "fragil", "volateis": "volatil", "versateis": "versatil", "estereis": "esteril",
    "paises": "pais",
}
# Words whose singular ends in -s: the plural rules leave them alone.
_KEEP_S = {"es": frozenset(("pais",)), "pt": frozenset(("pais",))}
_SPELL_ES = {"paises": "pais"}


@lru_cache(maxsize=200000)
def _loose_word(word, lang):
    """One folded word with its spelling variant and its plural folded away.

    en: British spellings become American (-ise/-ize, -our/-or, -lling/-ling,
    centre/center ...); then a final -ies becomes -y, -es after s, x, z, ch,
    sh is dropped, and a final -s is dropped (not -ss, -us, -is); then the
    spelling table is read once more, so the plural of a word it holds has
    the key of its singular (calibres, calibre, caliber).
    es: a final -s, then a final -e, is dropped and a final c becomes z
    (luces, luz; clientes, cliente; vendedores, vendedor); país and países
    are one key.
    pt: Portugal/Brazil spellings of a few dozen common words are made one;
    -ões and -ães become -ão, -ais -al, -eis -el, -ois -ol, -ns -m, else a
    final -s is dropped; the spelling table is read once more (receções,
    receção, recepção; desportivos, esportivos); then a final -e is
    dropped. Plurals in -eis of words in unstressed -il (têxteis, têxtil)
    and país, países are in the table.
    Words of three letters or fewer are left alone. The result is a key, not
    a word: both sides of a comparison go through it.
    """
    w = word
    if lang == "en":
        w = _SPELL_EN.get(w, w)
        for old, new in _SPELL_EN_PREFIX:
            if w.startswith(old):
                w = new + w[len(old):]
                break
        if len(w) >= 5:
            for pattern, new in _SPELL_EN_SUFFIX:
                w = pattern.sub(new, w)
        if len(w) > 3:
            if w.endswith("ies"):
                w = w[:-3] + "y"
            elif w.endswith(("sses", "shes", "ches", "xes", "zes")):
                w = w[:-2]
            elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
                w = w[:-1]
            w = _SPELL_EN.get(w, w)
    elif lang == "es":
        w = _SPELL_ES.get(w, w)
        if len(w) > 3 and w not in _KEEP_S["es"]:
            if w.endswith("s"):
                w = w[:-1]
            if w.endswith("e"):
                w = w[:-1]
            if w.endswith("c"):
                w = w[:-1] + "z"
    elif lang == "pt":
        w = _SPELL_PT.get(w, w)
        if len(w) > 3 and w not in _KEEP_S["pt"]:
            if w.endswith(("oes", "aes")):
                w = w[:-3] + "ao"
            elif w.endswith("ais"):
                w = w[:-3] + "al"
            elif w.endswith("eis"):
                w = w[:-3] + "el"
            elif w.endswith("ois"):
                w = w[:-3] + "ol"
            elif w.endswith("ns"):
                w = w[:-2] + "m"
            elif w.endswith("s"):
                w = w[:-1]
            w = _SPELL_PT.get(w, w)
            if w.endswith("e"):
                w = w[:-1]
    return w


@lru_cache(maxsize=200000)
def _loose_words(form, lang):
    words = fold(form, lang).split()
    fused = _CONTRACTIONS.get(lang, {})
    words = [fused.get(w, w) for w in words]
    articles = _ARTICLES.get(lang, ())
    kept = [w for w in words if w not in articles] or words
    return tuple(_loose_word(w, lang) for w in kept)


def loose_key(form, lang=None, bag=False):
    """The key under which two labels are the same label up to grammar and
    spelling: an article more or less, a singular for a plural, a British or
    American (Portugal's or Brazil's) spelling.

    The label is folded (fold), a preposition fused with an article is read
    as the preposition (es del, al; pt do, da, no, na, ao, pelo ...), the
    articles of `lang` are dropped, and each word goes through _loose_word.
    The words keep their order; every content word and every preposition
    still counts, so 'translate from English' and 'translate into English'
    stay apart. With bag=True the words are sorted: 'Packers and Packagers,
    Hand' and 'hand packers and packagers' are one key (for titles written
    with an inverted head word, as O*NET does). Without `lang` nothing but
    the fold is applied. '' for anything that is not text.
    """
    if not isinstance(form, str):
        return ""
    words = _loose_words(form, _lang(lang))
    return " ".join(sorted(words) if bag else words)


@lru_cache(maxsize=200000)
def _soft_words(form, lang):
    words = _loose_words(form, lang)
    links = _LINK_WORDS.get(lang, ())
    kept = [w for w in words if w not in links] or list(words)
    return frozenset(kept)


def soft_words(form, lang=None):
    """The content words of a label, as a set: the words of loose_key less
    the prepositions and conjunctions of `lang` (all the words when nothing
    else is left). Word-overlap credit is computed on these sets."""
    if not isinstance(form, str):
        return frozenset()
    return _soft_words(form, _lang(lang))


def content_words(form, lang=None):
    """As soft_words, but possibly empty: a label made of articles and
    prepositions only has no content word."""
    if not isinstance(form, str):
        return frozenset()
    lang = _lang(lang)
    links = _LINK_WORDS.get(lang, ())
    return frozenset(w for w in _loose_words(form, lang) if w not in links and w not in _ARTICLES.get(lang, ()))


def gender_twin(a, b):
    """True when two labels are the same words in the two genders: equally
    many words, each the same or a gender pair (see gender_split), at least
    one a pair. 'mediador de seguros' and 'mediadora de seguros' are twins;
    'director de ventas' and 'directora comercial' are not."""
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    return _gender_words(a, b)


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------

ISCO_LEVELS = (4, 3, 2, 1)        # unit, minor, sub-major, major group
SOC_LEVELS = (8, 6, 5, 3, 2)      # O*NET-SOC, detailed, broad, minor, major

_RE_ISCO_PREFIX = re.compile(r"\A(?:isco|ciuo|citp)[\s:_-]*(?:08)?[\s:_-]*", re.I)
_RE_ISCO_TITLED = re.compile(r"\A(\d{1,4})(?:\s*[-–—:;,.(\[/|]\s*|\s+)(?=[^\d\s])")
_RE_SOC_TITLED = re.compile(
    r"\A(\d{2}\s*[-.\u2010-\u2015\u2212]?\s*\d{4}(?:\.\d{1,2})?)(?:\s*[-–—:;,(\[/|]\s*|\s+)(?=[^\d\s])")
_RE_SOC = re.compile(r"\A(\d{2})[-.]?(\d{4})(?:[.\-](\d{1,2}))?\Z")
_RE_SOC_BARE = re.compile(r"\A\d{8}\Z")
_RE_SOC_SHORT = re.compile(r"\A(\d{2})(?:[-.]?(\d{1,3}))?\Z")
_CODE_EDGES = " \t\r\n\"'`.,;:()[]"     # what may stand around a code as written
_RE_SOC_PREFIX = re.compile(r"\A(?:o\*?net)?[\s-]*(?:soc)?[\s:_-]*", re.I)


def norm_isco(value, width=None):
    """An ISCO-08 code as a string of 1 to 4 digits, or None.

    Accepts a string of digits with spaces around or inside it, or with a full
    stop, comma, semicolon, colon, quote or bracket around it, an int, a
    float with no fraction, a leading 'ISCO', 'ISCO-08', 'CIUO' or 'CITP',
    and a code followed by its title after a space or a separator ('3521 -
    Broadcasting technicians', '2142: Civil engineers').
    A number is padded with leading zeros to `width` when given, because JSON
    numbers cannot keep them (ISCO major group 0, '0110', arrives as 110).
    Anything else (letters, more than 4 digits, a decimal) is None: a code is
    never guessed.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        t = as_text(value)
        if t is None or not t.isdigit() or len(t) > 4:
            return None
        return t.zfill(width) if width else t
    if not isinstance(value, str):
        return None
    s = unicodedata.normalize("NFKC", value).strip().strip(_CODE_EDGES)
    s = _RE_ISCO_PREFIX.sub("", s).strip(_CODE_EDGES)
    joined = "".join(s.split())
    if joined.isdigit():
        return joined if 1 <= len(joined) <= 4 else None
    m = _RE_ISCO_TITLED.match(s)
    return m.group(1) if m is not None else None


def norm_soc(value):
    """An O*NET-SOC or SOC code as a string of digits, or None.

    '29-1141.00' -> '29114100', and so are the eight digits alone. Spaces are
    ignored, any dash is a hyphen, a leading 'SOC' or 'O*NET-SOC' is dropped,
    and so is a full stop, comma, semicolon, colon, quote or bracket around
    the code ('29-1141.00.', '(29-1141.00)'). A code with no O*NET extension
    ('29-1141', '291141') is read as '.00', the extension of the SOC
    occupation itself: it matches a gold '.00' at 8 digits and a gold '.01'
    only down to 6. A one-digit extension ('29-1141.0') is not a valid
    extension and is dropped (6 digits). A short code ('29', '29-1') is kept
    as its digits and can match only down to its own depth. A code followed
    by its title ('31-9097.00 Phlebotomists', '29-1141.00 - Registered
    Nurses') is read as the code. Anything else is None.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        s = str(value)
    elif isinstance(value, float):
        s = as_text(value) or ""
    elif isinstance(value, str):
        s = unicodedata.normalize("NFKC", value).strip().strip(_CODE_EDGES)
        s = _RE_SOC_PREFIX.sub("", s).strip(_CODE_EDGES)
        titled = _RE_SOC_TITLED.match(s)
        if titled is not None:
            s = titled.group(1)
        s = "".join(s.split())
        s = re.sub("[\u2010-\u2015\u2212]", "-", s)
    else:
        return None
    if _RE_SOC_BARE.match(s) is not None:
        return s
    m = _RE_SOC.match(s)
    if m is not None:
        ext = m.group(3)
        if ext is None:
            ext = "00"
        elif len(ext) == 1:
            ext = ""
        return m.group(1) + m.group(2) + ext
    m = _RE_SOC_SHORT.match(s)
    if m is not None:
        return m.group(1) + (m.group(2) or "")
    return None


def _scheme(gold, levels, scheme):
    if scheme in ("isco", "soc"):
        return scheme
    if levels and max(levels) > 4:
        return "soc"
    if isinstance(gold, str) and ("-" in gold or "." in gold):
        return "soc"
    return "isco"


def code_prefix_score(pred, gold, levels=None, scheme=None):
    """Compare a predicted code with the gold code at each prefix depth.

    Returns {level: 1.0 or 0.0} for every level in `levels`: 1.0 when the
    first `level` digits of the two codes are equal. A level deeper than the
    prediction's own digits is 0.0. A prediction that is not a code scores 0.0
    everywhere. A gold that is not a code gives None at every level (the
    metric does not apply).

    scheme 'isco': digits as norm_isco reads them; levels default to
    ISCO_LEVELS (4 unit group, 3 minor, 2 sub-major, 1 major). '2142' against
    gold '2141' -> {4: 0.0, 3: 1.0, 2: 1.0, 1: 1.0}.
    scheme 'soc': digits as norm_soc reads them; levels default to SOC_LEVELS
    (8 O*NET-SOC occupation, 6 detailed SOC, 5 broad, 3 minor, 2 major).
    When `scheme` is None it is 'soc' if any level is above 4 or the gold
    holds '-' or '.', else 'isco'.

    Tolerant of how a code is written (int, spaces, missing '.00'), never of a
    wrong digit.
    """
    scheme = _scheme(gold, levels, scheme)
    if levels is None:
        levels = SOC_LEVELS if scheme == "soc" else ISCO_LEVELS
    if scheme == "soc":
        g, p = norm_soc(gold), norm_soc(pred)
    else:
        g = norm_isco(gold)
        p = norm_isco(pred, width=len(g) if g else None)
    if g is None:
        return {lv: None for lv in levels}
    out = {}
    for lv in levels:
        if len(g) < lv:
            out[lv] = None
        elif p is None or len(p) < lv:
            out[lv] = 0.0
        else:
            out[lv] = 1.0 if p[:lv] == g[:lv] else 0.0
    return out


def code_depth(pred, gold, levels=None, scheme=None):
    """The deepest level at which the two codes agree, 0 when none (or when
    the gold is not a code)."""
    scores = code_prefix_score(pred, gold, levels, scheme)
    hit = [lv for lv, v in scores.items() if v == 1.0]
    return max(hit) if hit else 0
