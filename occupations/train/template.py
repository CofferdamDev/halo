"""The training chat template: the model's own, with the empty thought channel.

With thinking off, Gemma 4's template opens the answer with an empty thought
channel ('<|turn>model\\n<|channel>thought\\n<channel|>'), but renders a finished
assistant turn without one. Trained on the stock render, the model would learn
to answer after a prefix it is never asked with. patch() adds the channel to
the assistant turn after the last user message, where it has no reasoning of
its own, so that a training row is the scoring prompt, then the answer, then
the turn's end. Nothing else changes, the generation prompt included.

google/gemma-4-E2B-it's template opens no thought channel when thinking is
off, at the generation prompt or in a finished turn, so a training row on its
stock render is already the scoring prompt, then the answer: prepare() keeps it
unchanged and the loss starts after '<|turn>model\n'.

Standard library only; tests/test_template.py renders both.
"""
import hashlib

EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
# The prefix the loss starts after (Halo's assistant_message_template).
ASSISTANT_PREFIX = "<|turn>model\n" + EMPTY_THOUGHT
TURN_END = "<turn|>\n"
# chat_template.jinja of google/gemma-4-26B-A4B-it at the pinned revision.
STOCK_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
# chat_template.jinja of google/gemma-4-E2B-it at 4adf15748de9e1a0097b6274cee9c15836c41c37.
E2B_SHA256 = "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5"
E2B_PREFIX = "<|turn>model\n"

_ANCHOR = """        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- endif -%}
"""
_PATCHED = """        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- elif role == 'model' and not enable_thinking and not continue_same_model_turn and loop.index0 > ns_turn.last_user_idx -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- endif -%}
"""


def patch(stock):
    got = hashlib.sha256(stock.encode("utf-8")).hexdigest()
    if got != STOCK_SHA256:
        raise ValueError(f"not the pinned chat template: {got}")
    if stock.count(_ANCHOR) != 1:
        raise ValueError("the thought block is not where it was")
    return stock.replace(_ANCHOR, _PATCHED)


def prepare(stock):
    """The training template and the prefix the loss starts after, per model."""
    got = hashlib.sha256(stock.encode("utf-8")).hexdigest()
    if got == E2B_SHA256:
        if "'<|channel>thought\\n<channel|>'" in stock:  # as the template source spells it
            raise ValueError("the E2B template opens a thought channel after all")
        return stock, E2B_PREFIX
    return patch(stock), ASSISTANT_PREFIX
