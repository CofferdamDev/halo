"""The generated layer's request, parser and local checks (decision 0120), on ESCO alone."""
import json
import re
import unittest
from pathlib import Path

from layer import checks as K
from layer import concepts as C
from layer import prompt as P
from layer.concepts import fold

AE = "http://data.europa.eu/esco/occupation/9dbbeb2c-0d51-4c03-8ef6-8dfa7360db22"   # ship assistant engineer
DECK = "http://data.europa.eu/esco/occupation/e3df1f82-3df9-41e5-8487-635e184653d1"  # deck officer
XL = "http://data.europa.eu/esco/skill/1973c966-f236-40c9-b2d4-5d71a89019be"         # use spreadsheets software
LAYER = Path(__file__).resolve().parent.parent / "layer"


def answer(uri, labels, missing=()):
    return json.dumps({"concept": uri, "field": {"en": "a", "es": "b", "pt": "c"},
                       "labels": labels, "missing": list(missing)})


class Request(unittest.TestCase):
    def test_no_code_reaches_the_model(self):
        for uri in (AE, XL):
            user = P.request(uri, hide=False)["user"]
            self.assertNotRegex(user, r"\b\d{4}\b")  # no ISCO or ESCO code
            self.assertIn(uri, user)

    def test_schema_allows_only_the_concept(self):
        s = P.schema(AE)
        self.assertEqual(s["properties"]["concept"]["enum"], [AE])
        self.assertFalse(s["additionalProperties"])

    def test_closed_list(self):
        self.assertEqual(len(C.closed_list()), 16978)  # 3,039 occupations and 13,939 skills
        self.assertIn(AE, C.closed_list())

    def test_the_probe_is_never_an_input(self):
        """Rule 5: nothing that builds a request reads the fixed check set."""
        for name in ("concepts.py", "prompt.py"):
            self.assertNotIn("probe", (LAYER / name).read_text(encoding="utf-8").lower())


class Parse(unittest.TestCase):
    def test_keeps_new_labels_and_drops_the_rest(self):
        out, field, missing, drops = P.parse(answer(AE, [
            {"text": "Segundo Oficial de Máquinas", "lang": "pt", "region": "BR", "kind": "rank"},
            {"text": "segundo oficial de maquinas", "lang": "pt", "region": "", "kind": "regional"},
            {"text": "3151", "lang": "en", "region": "", "kind": "abbreviation"},
            {"text": "ship assistant engineer", "lang": "es", "region": "", "kind": "regional"},
            {"text": "wrench", "lang": "en", "region": "", "kind": "tool"},
            {"text": "x", "lang": "en", "region": "BR", "kind": "regional"},
        ], missing=["second engineer officer"]), AE)
        self.assertEqual([e["text"] for e in out], ["Segundo Oficial de Máquinas"])
        self.assertEqual(drops, {"duplicate": 1, "code": 1, "existing": 1, "tool": 1, "region": 1})
        self.assertEqual(field, {"en": "a", "es": "b", "pt": "c"})
        self.assertEqual(missing, ["second engineer officer"])

    def test_another_concept_is_refused(self):
        self.assertEqual(P.parse(answer(DECK, []), AE)[3], {"wrong_concept": 1})

    def test_unparsed(self):
        self.assertEqual(P.parse("no json here", AE)[3], {"unparsed": 1})

    def test_fenced_json(self):
        out = P.parse("```json\n" + answer(XL, [{"text": "Apple Numbers", "lang": "en", "region": "",
                                                    "kind": "tool"}]) + "\n```", XL)[0]
        self.assertEqual(out[0]["label_kind"], "tool")


class LocalChecks(unittest.TestCase):
    def entry(self, uri, text, lang="en", kind="regional"):
        return {"concept": uri, "kind": C.kind_of(uri), "lang": lang, "region": "", "label_kind": kind, "text": text}

    def test_collision_with_another_concepts_label(self):
        e = self.entry(AE, "deck officer")
        K.local_checks([e])
        self.assertIn("collision", e["reasons"])

    def test_the_same_label_for_two_concepts(self):
        a, b = self.entry(AE, "engine officer X"), self.entry(DECK, "engine officer X")
        K.local_checks([a, b])
        self.assertIn("generated_collision", a["reasons"])

    def test_isco_group_title(self):
        e = self.entry(AE, "Ships' engineers")
        K.local_checks([e])
        self.assertIn("group_title", e["reasons"])

    def test_spanish_under_pt(self):
        e = self.entry(XL, "procesos de purificación de gases", lang="pt")
        K.local_checks([e])
        self.assertIn("other_language", e["reasons"])
        ok = self.entry(XL, "domínio de planilhas", lang="pt")
        K.local_checks([ok])
        self.assertNotIn("other_language", ok["reasons"])

    def test_onet_tool_supports(self):
        e = self.entry(XL, "Microsoft Excel", kind="tool")
        K.local_checks([e])
        self.assertEqual(e["reasons"], [])
        self.assertIn("onet_tool", e["support"])

    def test_fold(self):
        self.assertEqual(fold("Segundo Oficial de Máquinas"), "segundo-oficial-de-maquinas")
        self.assertTrue(re.fullmatch(r"[a-z0-9-]+", fold("2nd Engineer’s mate")))


class Verify(unittest.TestCase):
    def test_request_and_parse(self):
        es = [{"id": 7, "lang": "pt", "region": "BR", "label_kind": "rank", "text": "Segundo Oficial de Máquinas"},
              {"id": 9, "lang": "en", "region": "", "label_kind": "regional", "text": "deck hand"}]
        r = P.verify_request(AE, es, hide=False)
        self.assertIn("1. [pt-BR, rank] Segundo Oficial de Máquinas", r["user"])
        self.assertEqual(r["schema"]["properties"]["verdicts"]["maxItems"], 2)
        out = json.dumps({"concept": AE, "verdicts": [{"n": 1, "keep": True}, {"n": 2, "keep": False}]})
        self.assertEqual(P.parse_verify(out, AE, r["ids"]), {7: True, 9: False})
        self.assertEqual(P.parse_verify(out, DECK, r["ids"]), {})


class Batch(unittest.TestCase):
    def test_batch_and_vector_ids(self):
        self.assertEqual(C.batch_id(AE, "pt"), "pt-31")
        self.assertRegex(C.batch_id(XL, "es"), r"^es-\d\d$")
        self.assertEqual(C.vector_id(AE, "pt", "Segundo oficial de máquinas"),
                         C.vector_id(AE, "pt", "segundo  Oficial de maquinas"))
        self.assertNotEqual(C.vector_id(AE, "pt", "x"), C.vector_id(AE, "es", "x"))


if __name__ == "__main__":
    unittest.main()


class Keep(unittest.TestCase):
    def entry(self, **kw):
        e = {"label_kind": "regional", "state": "active", "reasons": [], "support": [], "verified": {"qwen": True}}
        e.update(kw)
        return e

    def test_active_and_kept_by_the_self_check(self):
        self.assertTrue(K.keep(self.entry()))
        self.assertFalse(K.keep(self.entry(verified={"qwen": False})))
        self.assertFalse(K.keep(self.entry(verified={})))
        self.assertFalse(K.keep(self.entry(state="ambiguous", reasons=["far_from_description"])))

    def test_a_tool_is_kept_on_onet_alone(self):
        tool = dict(label_kind="tool", state="ambiguous", verified={"qwen": False})
        self.assertTrue(K.keep(self.entry(support=["onet_tool"], reasons=["far_from_description"], **tool)))
        self.assertFalse(K.keep(self.entry(support=[], **tool)))
        self.assertFalse(K.keep(self.entry(support=["onet_tool"], reasons=["generated_collision"], **tool)))
        self.assertFalse(K.keep(self.entry(label_kind="tool")))  # active and verified, but no O*NET example


class Gate(unittest.TestCase):
    def test_rank_merges_layer_labels(self):
        from layer import gate as G
        base = [{"concept": "A", "label": "alpha"}, {"concept": "B", "label": "beta"},
                {"concept": "C", "label": "gamma"}, {"concept": "A", "label": "query text"}]
        layer = [{"concept": "C", "text": "c2"}, {"concept": "A", "text": "a2"}]
        qs = [{"expected": ["C"], "own": fold("query text")}]
        hits = [{"base": [[3, 0.99], [0, 0.9], [1, 0.8], [2, 0.7]], "layer": [[0, 0.95], [1, 0.97]]}]
        rank = G.ranker(qs, base, layer, hits)
        self.assertEqual(rank(0), 2)                        # A 0.9, B 0.8 above C 0.7; the own label is left out
        self.assertEqual(rank(0, lambda j: j == 0), 0)      # C's generated label at 0.95 tops A's 0.9
        self.assertEqual(rank(0, lambda j: True), 1)        # A's generated label at 0.97 tops it again
        qs2 = [{"expected": ["D"], "own": None}]
        self.assertIsNone(G.ranker(qs2, base, layer, hits)(0))

    def test_paired_interval(self):
        from layer import gate as G
        qs = [{"expected": [c]} for c in "AABC"]
        a, b = {0: None, 1: 0, 2: 3, 3: 0}, {0: 0, 1: 0, 2: 0, 3: 0}
        mean, lo, hi = G.paired([0, 1, 2, 3], qs, a, b, 1)
        self.assertEqual(mean, 0.5)
        self.assertLess(lo, mean)
        self.assertGreater(hi, mean)
