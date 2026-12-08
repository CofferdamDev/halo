"""Tests of score.occupations.

The first part scores made-up rows and needs nothing on disk: what must be
forgiven stands next to what must not. The second part runs over the built
eval files (out/eval) and skips when they are absent; its last test rebuilds
'score' blocks from the source data and skips when that is absent too.
"""
import json
import os
import unittest

from score import occupations as O
from score import text as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HALO_OUT", os.path.join(os.path.dirname(HERE), "out"))
EVAL_FILES = [os.path.join(OUT, "eval", name) for name in ("test.jsonl", "dev.jsonl")]
JUNK = ("", " ", "{", "[]", "null", "42", '"text"', '{"occupations": 5}', '{"choice": ["a", "b"]}',
        '{"isco_path": "2141"}', '{"occupation": {"a": {"b": 1}}}', "```json\n{\n```", "\x00�",
        '{"occupations": [null, 3, [], {}]}', '{"broader": 7, "isco_path": [1, "x", null]}')


def target(pref, others=(), lang="en"):
    """A concept as evalset.sources.target writes it, from made-up labels."""
    forms = T.accept_forms(pref, lang)
    return {"pref": forms, "alt": sorted(set(T.accept_forms(list(others), lang)) - set(forms))}


def row(task, lang, answer, block):
    text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    return {"id": "0" * 16, "task": task, "lang": lang, "split": "eval_a", "concepts": [], "source": "made-up",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": text}],
            "answer": answer, "score": block}


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


class Normalise(unittest.TestCase):
    ANSWER = {"occupation": "director técnico/directora técnica", "english": "technical director",
              "isco": "3435", "isco_title": "Otros profesionales de nivel medio"}

    def setUp(self):
        self.row = row("title-normalise", "es", self.ANSWER, {
            "occupation": target("director técnico/directora técnica", ["jefe técnico"], "es"),
            "english": target("technical director", ["technical manager"]),
            "isco": "3435"})

    def score(self, value):
        return O.score(self.row, value if isinstance(value, str) else dumps(value))

    def test_gold_is_full_marks(self):
        s = self.score(self.ANSWER)
        for name in ("concept_code", "occupation_exact", "english_exact", "isco_4", "isco_title_exact", "parsed",
                     "format_clean"):
            self.assertEqual(s[name], 1.0, name)

    def test_one_gender_half_capitals_and_no_accents_are_exact(self):
        for label in ("Directora Técnica", "DIRECTOR TECNICO", "directora técnica / director técnico",
                      "director técnico o directora técnica"):
            s = self.score(dict(self.ANSWER, occupation=label))
            self.assertEqual((s["occupation_exact"], s["concept_code"]), (1.0, 1.0), label)

    def test_another_label_of_the_concept_is_concept_not_exact(self):
        s = self.score(dict(self.ANSWER, occupation="Jefe técnico", english="Technical Manager"))
        self.assertEqual((s["occupation_exact"], s["occupation_concept"]), (0.0, 1.0))
        self.assertEqual((s["english_exact"], s["english_concept"]), (0.0, 1.0))
        self.assertEqual(s["concept_code"], 1.0)

    def test_a_label_of_nothing_is_zero_and_half_a_label_is_no_label(self):
        for label in ("director", "director técnico de sonido", ""):
            s = self.score(dict(self.ANSWER, occupation=label))
            self.assertEqual(s["occupation_concept"], 0.0, label)
        self.assertEqual(self.score(dict(self.ANSWER, occupation="x"))["concept_code"], 0.75)

    def test_code_scored_by_prefix_and_read_leniently(self):
        s = self.score(dict(self.ANSWER, isco="3431"))
        self.assertEqual([s["isco_%d" % n] for n in (4, 3, 2, 1)], [0.0, 1.0, 1.0, 1.0])
        self.assertEqual(s["isco_depth"], 0.75)
        self.assertEqual(s["concept_code"], 0.875)
        for code in (3435, "ISCO-08 3435", " 3435 ", 3435.0):
            self.assertEqual(self.score(dict(self.ANSWER, isco=code))["isco_4"], 1.0, code)
        for code in ("34350", "3435a", None, [3, 4]):
            self.assertEqual(self.score(dict(self.ANSWER, isco=code))["isco_depth"], 0.0, code)

    def test_group_title_exact_and_by_words(self):
        s = self.score(dict(self.ANSWER, isco_title="otros profesionales de NIVEL medio."))
        self.assertEqual(s["isco_title_exact"], 1.0)
        s = self.score(dict(self.ANSWER, isco_title="Profesionales de nivel medio"))
        self.assertEqual(s["isco_title_exact"], 0.0)
        self.assertGreater(s["isco_title_f1"], 0.8)

    def test_wrapping_is_read_but_not_clean(self):
        for text in ("```json\n%s\n```" % dumps(self.ANSWER), "Here you go: %s Hope it helps." % dumps(self.ANSWER),
                     dumps(self.ANSWER)[:-1] + ",}"):
            s = self.score(text)
            self.assertEqual((s["concept_code"], s["parsed"], s["format_clean"]), (1.0, 1.0, 0.0), text)

    def test_unreadable_output_is_zero_everywhere_never_none(self):
        gold = self.score(self.ANSWER)
        for text in ("I do not know.", repr(self.ANSWER), "", '{"something": "else"}'):
            s = self.score(text)
            self.assertEqual(set(s), set(gold))
            self.assertTrue(all(v == 0.0 for v in s.values()), (text, s))

    def test_english_row_has_no_english_metric_and_reads_either_field(self):
        r = row("title-normalise", "en", {"occupation": "waste broker", "english": "waste broker", "isco": "3324",
                                          "isco_title": "Trade brokers"},
                {"occupation": target("waste broker"), "english": None, "isco": "3324"})
        s = O.score(r, '{"english": "Waste broker", "isco": "3324"}')
        self.assertIsNone(s["english_exact"])
        self.assertIsNone(s["english_concept"])
        self.assertEqual((s["occupation_exact"], s["concept_code"]), (1.0, 1.0))
        self.assertIsNone(O.score(r, "")["english_concept"])


class Candidates(unittest.TestCase):
    ANSWER = {"occupations": [{"occupation": "arboricultor/arboricultora", "english": "arboriculturist", "isco": "6112"},
                              {"occupation": "arborista", "english": "tree surgeon", "isco": "6113"}]}

    def setUp(self):
        self.row = row("title-candidates", "es", self.ANSWER, {"candidates": [
            {"o": target("arboricultor/arboricultora", [], "es"), "e": target("arboriculturist"), "isco": "6112"},
            {"o": target("arborista", ["podador de árboles"], "es"), "e": target("tree surgeon"), "isco": "6113"}]})

    def score(self, records):
        return O.score(self.row, dumps({"occupations": records}))

    def test_gold_any_order_and_a_bare_list(self):
        records = self.ANSWER["occupations"]
        self.assertEqual(self.score(records)["f1"], 1.0)
        self.assertEqual(self.score(records[::-1])["f1"], 1.0)
        s = O.score(self.row, dumps(records))
        self.assertEqual((s["f1"], s["parsed"]), (1.0, 1.0))

    def test_a_record_is_named_by_either_label(self):
        s = self.score([{"english": "Tree surgeon"}, {"occupation": "Arboricultora", "isco": 6112}])
        self.assertEqual((s["precision"], s["recall"], s["f1"]), (1.0, 1.0, 1.0))
        self.assertEqual(s["isco_4"], 0.5)

    def test_repeats_count_once_and_wrong_records_cost_precision(self):
        s = self.score([{"occupation": "arborista"}, {"occupation": "arborista"}])
        self.assertEqual((s["precision"], s["recall"]), (1.0, 0.5))
        s = self.score([{"occupation": "arborista"}, {"occupation": "jardinero"}, {}])
        self.assertAlmostEqual(s["precision"], 1 / 3.0)

    def test_exact_asks_for_the_preferred_label(self):
        s = self.score([{"occupation": "podador de árboles"}, {"occupation": "arboricultor"}])
        self.assertEqual(s["f1"], 1.0)
        self.assertLess(s["f1_exact"], 1.0)

    def test_empty_and_unreadable(self):
        s = self.score([])
        self.assertEqual((s["f1"], s["parsed"]), (0.0, 1.0))
        s = O.score(self.row, "none of them")
        self.assertTrue(all(v == 0.0 for v in s.values()))


class Pivot(unittest.TestCase):
    def test_english_title_to_two_languages(self):
        r = row("title-pivot", "en", {"es": "actor/actriz", "pt": "Ator/Atriz"},
                {"targets": {"es": target("actor/actriz", ["intérprete"], "es"), "pt": target("Ator/Atriz", [], "pt")}})
        s = O.score(r, '{"es": "Actriz", "pt": "ator"}')
        self.assertEqual((s["es_exact"], s["pt_exact"], s["exact"], s["concept"]), (1.0, 1.0, 1.0, 1.0))
        self.assertIsNone(s["english_exact"])
        s = O.score(r, '{"spanish": "intérprete", "portuguese": "actor de teatro"}')
        self.assertEqual((s["es_exact"], s["es_concept"], s["pt_concept"], s["concept"]), (0.0, 1.0, 0.0, 0.5))

    def test_other_languages_to_english(self):
        r = row("title-pivot", "pt", {"english": "prop master/prop mistress"},
                {"targets": {"english": target("prop master/prop mistress")}})
        for value in ("prop master", "Prop Mistress", "prop master/prop mistress"):
            self.assertEqual(O.score(r, dumps({"english": value}))["concept"], 1.0, value)
        s = O.score(r, '{"english": "property master"}')
        self.assertEqual((s["concept"], s["parsed"]), (0.0, 1.0))
        self.assertIsNone(s["es_concept"])


class FromDescription(unittest.TestCase):
    def test_label_and_code_are_half_each(self):
        r = row("title-from-description", "en", {"occupation": "shipbroker", "isco": "3324"},
                {"occupation": target("shipbroker", ["ship broker"]), "isco": "3324"})
        self.assertEqual(O.score(r, '{"occupation": "Ship broker", "isco": "3324"}')["concept_code"], 1.0)
        self.assertEqual(O.score(r, '{"occupation": "broker", "isco": "3324"}')["concept_code"], 0.5)
        self.assertEqual(O.score(r, '{"occupation": "shipbroker", "isco": "3311"}')["concept_code"], 0.75)
        self.assertEqual(O.score(r, '{"occupation": "shipbroker"}')["concept_code"], 0.5)


class Describe(unittest.TestCase):
    TEXT = "Los aparcacoches trasladan los vehículos de los clientes a un aparcamiento."

    def setUp(self):
        self.row = row("describe-occupation", "es", self.TEXT, {})

    def test_the_text_itself_and_its_wrappings(self):
        s = O.score(self.row, self.TEXT)
        self.assertEqual((s["chrf"], s["token_f1"], s["rouge_l"], s["parsed"], s["format_clean"]), (1.0,) * 5)
        for text in ("Descripción: " + self.TEXT, '"%s"' % self.TEXT, dumps({"description": self.TEXT}),
                     "```\n%s\n```" % self.TEXT):
            s = O.score(self.row, text)
            self.assertEqual((s["chrf"], s["format_clean"]), (1.0, 0.0), text)

    def test_closeness_not_equality(self):
        near = O.score(self.row, "Los aparcacoches llevan los coches de los clientes al aparcamiento.")
        far = O.score(self.row, "Profesionales de la salud que atienden a pacientes.")
        self.assertGreater(near["chrf"], far["chrf"])
        self.assertGreater(near["token_f1"], 0.5)
        self.assertLess(far["chrf"], 0.3)

    def test_nothing_written(self):
        self.assertEqual(O.score(self.row, "  "), {"chrf_contrast": 0.0, "chrf": 0.0, "token_f1": 0.0,
                                                    "rouge_l": 0.0, "parsed": 0.0, "format_clean": 0.0})


class Hierarchy(unittest.TestCase):
    PATH = [{"code": "2", "title": "Professionals"}, {"code": "21", "title": "Science and engineering professionals"},
            {"code": "214", "title": "Engineering professionals"}, {"code": "2141", "title": "Industrial engineers"}]

    def top(self):
        return row("occupation-hierarchy", "en", {"broader": None, "isco_path": self.PATH},
                   {"broader": None, "isco": "2141"})

    def narrow(self):
        return row("occupation-hierarchy", "en", {"broader": "industrial engineer", "isco_path": self.PATH},
                   {"broader": target("industrial engineer", ["production engineer"]), "isco": "2141"})

    def test_no_broader_occupation(self):
        r = self.top()
        for text in (dumps({"broader": None, "isco_path": self.PATH}), dumps({"broader": "N/A", "isco_path": self.PATH}),
                     dumps({"broader": "none", "isco_path": self.PATH}), dumps({"broader": "", "isco_path": self.PATH})):
            s = O.score(r, text)
            self.assertEqual((s["broader"], s["hierarchy"], s["broader_null"], s["broader_named"]),
                             (1.0, 1.0, 1.0, None), text)
        # An absent key says nothing: it is not a null.
        s = O.score(r, dumps({"isco_path": self.PATH}))
        self.assertEqual((s["broader"], s["hierarchy"]), (0.0, 0.5))
        s = O.score(r, dumps({"isco_path": []}))
        self.assertEqual((s["broader"], s["hierarchy"], s["parsed"]), (0.0, 0.0, 1.0))
        s = O.score(r, dumps({"broader": "engineer", "isco_path": self.PATH}))
        self.assertEqual((s["broader"], s["hierarchy"]), (0.0, 0.5))

    def test_an_unreadable_output_earns_nothing_for_a_null(self):
        s = O.score(self.top(), "no idea")
        self.assertEqual((s["broader"], s["hierarchy"], s["parsed"]), (0.0, 0.0, 0.0))

    def test_broader_label(self):
        r = self.narrow()
        s = O.score(r, dumps({"broader": "Production engineer", "isco_path": self.PATH}))
        self.assertEqual((s["broader"], s["broader_exact"]), (1.0, 0.0))
        self.assertEqual(O.score(r, dumps({"broader": None, "isco_path": self.PATH}))["broader"], 0.0)

    def test_path_codes_by_level(self):
        r = self.top()
        s = O.score(r, dumps({"broader": None, "isco_path": [{"code": 2}, {"code": 21}, {"code": 214}, {"code": 2142}]}))
        self.assertEqual([s["isco_%d" % n] for n in (1, 2, 3, 4)], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(s["isco_depth"], 0.75)
        s = O.score(r, dumps({"broader": None, "isco_path": [{"code": "2141", "title": "Industrial engineers"}]}))
        self.assertEqual((s["isco_depth"], s["titles_exact"]), (1.0, 0.25))
        s = O.score(r, dumps({"broader": None, "isco_path": [{"code": "3"}, {"code": "21"}, {"code": "214"},
                                                            {"code": "2141"}]}))
        self.assertEqual([s["isco_%d" % n] for n in (1, 2, 3, 4)], [0.0, 1.0, 1.0, 1.0])
        s = O.score(r, dumps({"broader": None, "isco_path": []}))
        self.assertEqual((s["isco_depth"], s["hierarchy"]), (0.0, 0.5))

    def test_group_names(self):
        s = O.score(self.top(), dumps({"broader": None, "isco_path": [
            {"code": "2", "title": "professionals"}, {"code": "21", "title": "Science professionals"},
            {"code": "214", "title": "x"}, {"code": "2141", "title": "Industrial engineers"}]}))
        self.assertEqual(s["titles_exact"], 0.5)
        self.assertGreater(s["titles_f1"], 0.5)


class Siblings(unittest.TestCase):
    def setUp(self):
        options = {"a": "scenery technician", "b": "theatre technician", "c": "director técnico/directora técnica",
                   "d": "stage technician"}
        self.row = row("title-siblings", "es", {"choice": "b"}, {
            "letters": sorted(options), "options": {k: T.accept_forms(v, "es") for k, v in options.items()}})
        self.none = dict(self.row, answer={"choice": "none"})

    def test_ways_of_saying_b(self):
        for text in ('{"choice": "b"}', '{"choice": "B"}', '{"choice": "(b)"}', '{"choice": "b)"}', '{"Choice": "b"}',
                     '{"choice": b}', "b", "B)", '"b"', '{"choice": "theatre technician"}',
                     '{"choice": "b) Theatre technician"}', "```json\n{\"choice\": \"b\"}\n```"):
            s = O.score(self.row, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0), text)
            self.assertEqual(O.classes(self.row, text), {"choice": ["b", "b"]}, text)

    def test_a_label_in_place_of_the_letter(self):
        self.assertEqual(O.classes(self.row, '{"choice": "directora técnica"}')["choice"][1], "c")
        self.assertEqual(O.classes(self.row, '{"choice": "a) theatre technician"}')["choice"][1], None)

    def test_none(self):
        for text in ('{"choice": "none"}', '{"choice": null}', '{"choice": "None"}', "none", '{"choice": "ninguna"}'):
            self.assertEqual(O.score(self.none, text)["accuracy"], 1.0, text)
            self.assertEqual(O.score(self.row, text)["accuracy"], 0.0, text)

    def test_no_choice(self):
        for text in ('{"choice": "e"}', '{"choice": x}', '{"choice": "a or b"}', "I think it is b.", "", "{'choice': 'b'}",
                     '{"choice": ["a", "b"]}'):
            s = O.score(self.row, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 0.0), text)
            self.assertEqual(O.score(self.none, text)["accuracy"], 0.0, text)


class AfterTheAudit(unittest.TestCase):
    """Rules added after the audit of the scorer; each test names what it pins."""
    PATH = [{"code": "0", "title": "Armed forces occupations"}, {"code": "01", "title": "Commissioned officers"},
            {"code": "011", "title": "Commissioned officers"}, {"code": "0110", "title": "Commissioned officers"}]

    def hierarchy(self, broader=None):
        answer = {"broader": broader, "isco_path": self.PATH}
        block = {"input": "army general", "isco": "0110",
                 "broader": target(broader) if broader else None}
        return row("occupation-hierarchy", "en", answer, block)

    def test_the_path_in_other_plain_shapes(self):
        """Audit: a list of numbers, a string and an object keyed by level
        scored isco_depth 0; numbers lost the leading zero of group 0."""
        r = self.hierarchy()
        codes = [p["code"] for p in self.PATH]
        shapes = (codes, [int(c) for c in codes], " > ".join(codes),
                  dict(zip(("major", "sub_major", "minor", "unit"), codes)),
                  [{"code": int(c), "title": p["title"]} for c, p in zip(codes, self.PATH)],
                  [{"code": c + " - " + p["title"]} for c, p in zip(codes, self.PATH)])
        for shape in shapes:
            s = O.score(r, dumps({"broader": None, "isco_path": shape}))
            self.assertEqual((s["isco_depth"], s["hierarchy"]), (1.0, 1.0), shape)
        s = O.score(r, dumps({"broader": None, "isco_path": [0, 1, 11, 111]}))
        self.assertEqual([s["isco_%d" % n] for n in (1, 2, 3, 4)], [1.0, 1.0, 1.0, 0.0])

    def test_a_null_must_be_said(self):
        """Audit: '{"isco_path": []}' earned the null credit on 268 of 600 rows."""
        top, narrow = self.hierarchy(), self.hierarchy("military officer")
        for text in ('{"isco_path": []}', '{"isco_path": "?"}', '{"isco_path": [{"code":"x"'):
            self.assertEqual(O.score(top, text)["broader"], 0.0, text)
        for text in ('{"broader": null}', '{"broader": ""}', '{"broader": "n/a"}', '{"broader": "None"}'):
            s = O.score(top, text)
            self.assertEqual((s["broader"], s["broader_null"], s["hierarchy"]), (1.0, 1.0, 0.5), text)
            self.assertEqual(O.score(narrow, text)["broader"], 0.0, text)
        s = O.score(narrow, dumps({"broader": "military officers", "isco_path": self.PATH}))
        self.assertEqual((s["broader"], s["broader_named"], s["broader_null"], s["hierarchy"]), (1.0, 1.0, None, 1.0))
        s = O.score(narrow, dumps({"broader": "naval officer", "isco_path": self.PATH}))
        self.assertEqual((s["broader"], s["broader_soft"]), (0.0, 0.5))
        self.assertEqual((s["hierarchy_strict"], s["hierarchy_soft"], s["hierarchy"]), (0.5, 0.75, 0.625))

    def siblings(self, choice):
        options = {"a": T.accept_forms("baker", "en"), "b": T.accept_forms("pastry chef", "en"),
                   "c": T.accept_forms("confectioner", "en")}
        prompt = ('Job title: bread baker\na) baker\nb) pastry chef\nc) confectioner\n'
                  'Return only JSON: {"choice": ...}, one of "a", "b", "c", or "none".')
        r = row("title-siblings", "en", {"choice": choice}, {"letters": ["a", "b", "c"], "options": options,
                                                             "input": "bread baker"})
        r["messages"][0]["content"] = prompt
        return r

    def test_none_in_more_words(self):
        """Audit: 'none of these', 'N/A', 'ninguna de las anteriores' and
        'nenhuma das anteriores' scored 0 on the 93 'none' rows."""
        r = self.siblings("none")
        for value in ("none of these", "None of the options", "N/A", "ninguna de las anteriores",
                      "nenhuma das anteriores", "none of the above", "ninguna", None):
            self.assertEqual(O.score(r, dumps({"choice": value}))["accuracy"], 1.0, value)
        self.assertEqual(O.score(r, dumps({"choice": "a"}))["accuracy"], 0.0)

    def test_a_letter_said_in_words(self):
        """Audit: 'option b', 'b (text)' and 'The answer is b' were unparsed."""
        r = self.siblings("b")
        for text in (dumps({"choice": "option b"}), dumps({"choice": "b (pastry chef)"}), "The answer is b",
                     dumps({"choice": "Option (B)."}), "opción b", dumps({"choice": "b) pastry chef"}),
                     dumps({"choice": "pastry chef"}), "b", '{"choice": b}',
                     'The format is {"choice": ...}. Answer: {"choice": "b"}',
                     dumps({"answer": "b"}), "```json\n" + dumps({"letter": "(B)"}) + "\n```"):
            s = O.score(r, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0), text)
        for text in (dumps({"choice": "b (baker)"}), dumps({"choice": "a or b"}), "I would say it is b or c",
                     dumps({"choice": "option z"}), dumps({"answer": "b", "why": "x"}),
                     dumps({"answer": "z"}), r["messages"][0]["content"]):
            s = O.score(r, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 0.0), text)

    def pivot(self):
        return row("title-pivot", "es", {"english": "wood sander"},
                   {"input": "lijador de madera", "targets": {"english": target("wood sander", ["timber sander"])}})

    def test_a_lone_label_where_one_field_was_asked(self):
        """Audit: a bare value was read for classes and lists but not for the
        one-field label task."""
        r = self.pivot()
        for text in ('"wood sander"', '{"label": "wood sander"}', "Wood sander", '{"en": "timber sander"}'):
            s = O.score(r, text)
            self.assertEqual((s["concept"], s["label"], s["parsed"]), (1.0, 1.0, 1.0), text)
        for text in ("{'english': 'wood sander'}", "english: wood sander", "The English term is, I believe, a "
                     "wood sander or something close to that kind of job", '["wood sander", "x"]'):
            self.assertEqual(O.score(r, text)["label"], 0.0, text)
        both = row("title-pivot", "en", {"es": "lijador", "pt": "lixador"},
                   {"input": "sander", "targets": {"es": target("lijador", lang="es"),
                                                   "pt": target("lixador", lang="pt")}})
        self.assertEqual(O.score(both, '"lijador"')["parsed"], 0.0)                   # two fields asked: no guess

    def test_the_input_dressed_up_earns_nothing(self):
        """Audit: 'mediador de seguros/mediadora de seguros' for the input
        'mediador de seguros' earned occupation_concept 1.0."""
        r = row("title-normalise", "es", {"occupation": "corredor de seguros/corredora de seguros",
                                          "english": "insurance broker", "isco": "3321", "isco_title": "x"},
                {"input": "mediador de seguros",
                 # as built before the fix: the other gender of the input still among the alternatives
                 "occupation": target("corredor de seguros/corredora de seguros",
                                      ["mediadora de seguros", "agente de seguros"], "es"),
                 "english": target("insurance broker"), "isco": "3321"})
        for value in ("mediador de seguros/mediadora de seguros", "mediadora de seguros", "mediador de seguros",
                      "mediadores de seguros"):
            s = O.score(r, dumps({"occupation": value, "english": "", "isco": "", "isco_title": ""}))
            self.assertEqual((s["occupation_concept"], s["occupation_soft"], s["label_code"]), (0.0, 0.0, 0.0), value)
        s = O.score(r, dumps({"occupation": "agente de seguros", "english": "", "isco": "", "isco_title": ""}))
        self.assertEqual(s["occupation_concept"], 1.0)

    def test_strict_lenient_and_their_mean(self):
        r = row("title-from-description", "es", {"occupation": "chef de pastelería", "isco": "3434"},
                {"occupation": target("chef de pastelería", ["jefe de pastelería"], "es"), "isco": "3434"})
        s = O.score(r, dumps({"occupation": "chef de pastelería y repostería", "isco": "3435 - Otros"}))
        self.assertEqual(s["occupation_concept"], 0.0)
        self.assertAlmostEqual(s["occupation_soft"], 0.8)
        self.assertAlmostEqual(s["concept_code"], (0.0 + 0.75) / 2)
        self.assertAlmostEqual(s["soft_code"], (0.8 + 0.75) / 2)
        self.assertAlmostEqual(s["label_code"], (s["concept_code"] + s["soft_code"]) / 2)
        for task in O.TASKS:
            self.assertIn(task, O.STRICT)
            self.assertIn(task, O.LENIENT)


class SecondAudit(unittest.TestCase):
    """Rules added after the second audit; each test names what it pins."""

    def test_the_option_spelled_most_like_the_title(self):
        """Audit: the option whose label shares most character 3-grams with
        the title is the answer in 46% of the title-siblings test rows, not
        the 34% of the shared-long-words rule. It is the floor and a tag."""
        options = {"a": T.accept_forms("footwear production supervisor", "en"),
                   "b": T.accept_forms("electrical equipment production supervisor", "en"),
                   "c": T.accept_forms("electrical supervisor", "en")}
        self.assertEqual(O.closest_option("electrical equipment production manager", options, "en"), "b")
        self.assertEqual(O.closest_option("zzz", options, "en"), "a")                 # never 'none'
        pairs = {"a": T.accept_forms("director técnico/directora técnica", "es"),
                 "b": T.accept_forms("directora de ventas/director de ventas", "es")}
        self.assertEqual(O.closest_option("directora técnica de sonido", pairs, "es"), "a")   # halves apart
        self.assertEqual(O.trigrams("ab"), {" ab", "ab "})

    def test_a_candidate_that_copies_the_title_earns_no_overlap(self):
        """Audit: 'Chef de cozinha' copied into both fields earned soft_f1 0.44:
        'de' is a content word in the English field."""
        r = row("title-candidates", "pt", {"occupations": [{"occupation": "Chef", "english": "chef", "isco": "3434"}]},
                {"input": "Chef de cozinha", "candidates": [
                    {"o": target("Chef", [], "pt"), "e": target("chef", ["chef de cuisine", "sous chef"]),
                     "isco": "3434"},
                    {"o": target("Chef principal", [], "pt"), "e": target("head chef", ["chef de cuisine"]),
                     "isco": "3434"}]})
        echo = {"occupations": [{"occupation": "Chef de cozinha", "english": "Chef de cozinha", "isco": ""}]}
        s = O.score(r, dumps(echo))
        self.assertEqual((s["f1"], s["soft_f1"], s["f1_blend"]), (0.0, 0.0, 0.0))
        other = {"occupations": [{"occupation": "Chef pasteleiro principal", "english": "", "isco": ""}]}
        self.assertGreater(O.score(r, dumps(other))["soft_f1"], 0.0)

    def test_another_occupation_is_not_this_one_in_other_words(self):
        """Audit: the preferred label of another occupation earned word-overlap credit."""
        block = {"occupation": dict(target("landscape gardener"), other=["landscape designer"]), "english": None,
                 "isco": "6113"}
        r = row("title-normalise", "en", {"occupation": "landscape gardener", "english": "landscape gardener",
                                          "isco": "6113", "isco_title": "Gardeners"}, block)
        named = O.score(r, dumps({"occupation": "landscape designer", "isco": "6113"}))
        words = O.score(r, dumps({"occupation": "landscape worker", "isco": "6113"}))
        self.assertEqual((named["occupation_soft"], named["concept_code"], named["soft_code"]), (0.0, 0.5, 0.5))
        self.assertEqual((words["occupation_soft"], words["soft_code"]), (0.5, 0.75))
        cand = row("title-candidates", "en", {"occupations": []}, {"candidates": [
            {"o": dict(target("landscape gardener"), other=["landscape designer"]),
             "e": dict(target("landscape gardener"), other=["landscape designer"]), "isco": "6113"}]})
        for name, want in (("landscape designer", 0.0), ("landscape gardener assistant", 0.8)):
            s = O.score(cand, dumps({"occupations": [{"occupation": name, "english": name}]}))
            self.assertAlmostEqual(s["soft_f1"], want, msg=name)


class Module(unittest.TestCase):
    def test_interface(self):
        self.assertEqual(len(O.TASKS), 7)
        self.assertEqual(set(O.PRIMARY), set(O.TASKS))
        self.assertEqual(set(O.SCORERS), set(O.TASKS))
        self.assertEqual(set(O.ANNOTATORS), set(O.TASKS))


def built_rows():
    rows = []
    for path in EVAL_FILES:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows += [r for r in map(json.loads, f) if r["task"] in O.TASKS]
    return rows


@unittest.skipUnless(all(os.path.exists(p) for p in EVAL_FILES), "out/eval is not built")
class OnEvalFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = built_rows()

    def test_every_task_has_rows(self):
        self.assertEqual({r["task"] for r in self.rows}, set(O.TASKS))

    def test_gold_answer_scores_one_and_nothing_scores_zero(self):
        for r in self.rows:
            gold = O.score(r, r["messages"][1]["content"])
            name = O.PRIMARY[r["task"]]
            self.assertEqual((gold[name], gold["parsed"], gold["format_clean"]), (1.0, 1.0, 1.0), r["id"])
            empty = O.score(r, "")
            self.assertEqual(set(empty), set(gold), r["id"])
            for metric, value in empty.items():
                self.assertEqual(value is None, gold[metric] is None, (r["id"], metric))
                self.assertIn(value, (0.0, None), (r["id"], metric))

    def test_junk_never_raises_and_stays_in_range(self):
        for r in self.rows[::7]:
            for text in JUNK:
                for value in O.score(r, text).values():
                    self.assertTrue(value is None or 0.0 <= value <= 1.0, (r["id"], text))
                O.classes(r, text)

    def test_tags(self):
        for r in self.rows:
            tags = r["score"]["tags"]
            self.assertIn(tags["kind"], ("unseen-family", "unseen-occupation"), r["id"])
            self.assertEqual(tags["kind"] == "unseen-family", r["split"] == "eval_a", r["id"])
            self.assertIn(tags["hard"], ("yes", "no"))
            self.assertRegex(tags["group"], r"\A\d{3}\Z")
            self.assertTrue(all(isinstance(v, str) for v in tags.values()))

    def test_a_label_written_in_the_prompt_is_never_an_alternative(self):
        for r in self.rows:
            if r["task"] == "title-normalise":
                title = T.fold(r["score"]["input"], r["lang"])
                self.assertNotIn(title, r["score"]["occupation"]["alt"], r["id"])

    def test_blocks_are_what_annotate_builds(self):
        try:
            from lib import esco
            esco.occupations("en")
        except (ImportError, OSError):
            self.skipTest("the ESCO source data is not here")
        seen = {}
        for r in self.rows:
            seen.setdefault(r["task"], []).append(r)
        for task, rows in seen.items():
            for r in rows[:12]:
                gold = {k: v for k, v in r.items() if k != "score"}
                block = {k: v for k, v in r["score"].items() if k not in ("cluster", "distractors")}
                # evalset.build adds the wording tag on top of annotate (tests.test_evalset checks it)
                block["tags"] = {k: v for k, v in block["tags"].items() if k != "wording"}
                self.assertEqual(O.annotate(gold), block, r["id"])


if __name__ == "__main__":
    unittest.main()
