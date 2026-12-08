"""A training row renders as the scoring prompt, then the answer.

Needs jinja2 and the model's chat_template.jinja, which is not in this
repository: HALO_CHAT_TEMPLATE=path/to/chat_template.jinja; skipped without them.

    HALO_CHAT_TEMPLATE=... uvx --with jinja2 python -m unittest tests.test_template
"""
import json
import os
import unittest
from pathlib import Path

from train.template import ASSISTANT_PREFIX, TURN_END, patch

PATH = os.environ.get("HALO_CHAT_TEMPLATE")
try:
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:
    ImmutableSandboxedEnvironment = None


@unittest.skipUnless(PATH and ImmutableSandboxedEnvironment, "needs jinja2 and HALO_CHAT_TEMPLATE")
class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # As transformers compiles a chat template.
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        cls.source = Path(PATH).read_text(encoding="utf-8")
        cls.stock = env.from_string(cls.source)
        cls.train = env.from_string(patch(cls.source))

    def render(self, t, messages, **kw):
        return t.render(messages=messages, bos_token="<bos>", **kw)

    def check(self, user, answer):
        u, a = {"role": "user", "content": user}, {"role": "assistant", "content": answer}
        prompt = self.render(self.stock, [u], add_generation_prompt=True)
        self.assertTrue(prompt.endswith(ASSISTANT_PREFIX))
        self.assertEqual(self.render(self.train, [u, a]), prompt + answer + TURN_END)
        self.assertEqual(self.render(self.train, [u], add_generation_prompt=True), prompt)

    def test_row_is_prompt_then_answer(self):
        self.check("Map it.", '{"isco": "3122"}')
        self.check("Descríbela.", "Um texto.\nCom duas linhas.")

    def test_stock_lacks_the_channel(self):
        u, a = {"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}
        self.assertNotIn("<|channel>", self.render(self.stock, [u, a]))

    def test_rest_unchanged(self):
        u, a = {"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}
        for m, kw in [
            ([u, a, u], {}),
            ([u, a, u], {"add_generation_prompt": True}),
            ([u, dict(a, reasoning="why")], {}),
            ([u], {"add_generation_prompt": True, "enable_thinking": True}),
            ([u, a], {"enable_thinking": True}),
            ([{"role": "system", "content": "s"}, u], {"add_generation_prompt": True}),
        ]:
            self.assertEqual(self.render(self.train, m, **kw), self.render(self.stock, m, **kw))

    def test_every_row_of_the_mix(self):
        path = Path(__file__).resolve().parent.parent / "out/mix/gold-v1/train.messages.jsonl"
        if not path.exists():
            self.skipTest("the mix is not built")
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)["messages"]
                self.assertEqual([x["role"] for x in m], ["user", "assistant"])
                self.check(m[0]["content"], m[1]["content"])
                n += 1
        print(f"{n} rows")


class Pinned(unittest.TestCase):
    def test_another_template_is_refused(self):
        with self.assertRaises(ValueError):
            patch("{{ messages }}")
