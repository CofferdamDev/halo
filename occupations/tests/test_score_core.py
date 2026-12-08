"""Tests of the scoring primitives (score.text, score.metrics).

The first part uses made-up data only and needs nothing on disk. Each table
holds the lenient cases that must pass next to the cases that must not.

The second part checks properties over the real data and skips cleanly when
the data is absent: every gold eval row under out/gold, and every ESCO label
(through lib.esco). `python3 -m tests.test_score_core report` prints the
measured label and collision counts instead of running the tests.
"""
import json
import sys
import time
import unittest
from collections import Counter, defaultdict

from score import metrics as M
from score import text as T

PROSE_TASKS = ("describe-occupation", "skill-describe", "us-describe-occupation")
STATUSES = ("clean", "fenced", "extracted", "repaired", "none")


def label_match(value, labels, lang=None):
    """True when the value names one of the source labels (raw strings)."""
    return T.matches_forms(value, T.accept_forms(labels, lang), lang)


# ---------------------------------------------------------------------------
# Reading the output
# ---------------------------------------------------------------------------

class StripMarkers(unittest.TestCase):
    CASES = [
        ("plain", "plain"),
        ("  plain \n", "plain"),
        ("answer<end_of_turn>", "answer"),
        ("answer<end_of_turn>\n<start_of_turn>user\nmore", "answer"),
        ("answer<turn|>", "answer"),
        ("answer<eos>", "answer"),
        ("answer</s>", "answer"),
        ("answer<|im_end|>", "answer"),
        ("answer<|eot_id|>", "answer"),
        ("<bos>answer", "answer"),
        ("<start_of_turn>model\nanswer<end_of_turn>", "answer"),
        ("<|turn>model\nanswer<turn|>", "answer"),
        ("<|im_start|>assistant\nanswer<|im_end|>", "answer"),
        ("<|start_header_id|>assistant<|end_header_id|>\n\nanswer<|eot_id|>", "answer"),
        # A role word is part of the marker only when it ends the line.
        ("<start_of_turn>system administrators manage", "system administrators manage"),
        ("<start_of_turn>model\nmodel answer", "model answer"),
        # A decode that still holds the prompt: the first model turn is the answer.
        ("<start_of_turn>user\nprompt<end_of_turn>\n<start_of_turn>model\nanswer<end_of_turn>", "answer"),
        # A model that runs on into a second turn: the first answer stands.
        ("answer<end_of_turn>\n<start_of_turn>user\nq<end_of_turn>\n<start_of_turn>model\nsecond", "answer"),
        ("<think>scratch</think>answer", "answer"),
        ("<think>\nscratch\n</think>\n\nanswer", "answer"),
        ("<thinking>scratch</thinking>answer", "answer"),
        ("scratch</think>answer", "answer"),
        ("<|channel>thought\nscratch<channel|>answer", "answer"),
        ("<think>scratch that never ends", ""),
        ("before <think>scratch that never ends", "before"),
        # Markup that is part of a label is not a marker.
        ("<i>software</i> de gestão", "<i>software</i> de gestão"),
        ("", ""),
    ]

    def test_table(self):
        for raw, want in self.CASES:
            self.assertEqual(T.strip_markers(raw), want, raw)

    def test_not_text(self):
        for raw in (None, 3, ["a"], {"a": 1}):
            self.assertEqual(T.strip_markers(raw), "")


class ExtractJson(unittest.TestCase):
    A = {"choice": "a"}
    ACCEPT = [
        # (raw output, value, status)
        ('{"choice": "a"}', A, "clean"),
        ('  {"choice": "a"}\n', A, "clean"),
        ('["a", "b"]', ["a", "b"], "clean"),
        ('"none"', "none", "clean"),
        ("2142", 2142, "clean"),
        ('{"occupation": "x", "isco": 2142}', {"occupation": "x", "isco": 2142}, "clean"),
        ('{"a": "has } brace and \\" quote"}', {"a": 'has } brace and " quote'}, "clean"),
        ('```json\n{"choice": "a"}\n```', A, "fenced"),
        ('```\n{"choice": "a"}\n```', A, "fenced"),
        ('```JSON\n{"choice": "a"}```', A, "fenced"),
        ('Here is the answer:\n```json\n{"choice": "a"}\n```\nHope it helps.', A, "fenced"),
        # A fenced block beats an object written before it.
        ('Shape {"choice": "z"} then\n```json\n{"choice": "a"}\n```', A, "fenced"),
        ('Answer: {"choice": "a"}', A, "extracted"),
        ('Answer:\n{"choice": "a"}\nThe title matches option a.', A, "extracted"),
        ('“{"choice": "a"}”', A, "extracted"),
        ('[see ESCO] {"choice": "a"}', A, "extracted"),
        ('{"choice": "a"}<end_of_turn>', A, "extracted"),
        ('<|turn>model\n{"choice": "a"}<turn|>', A, "extracted"),
        ('<think>maybe {"choice": "b"}?</think>{"choice": "a"}', A, "extracted"),
        ('thinking {"choice": "b"} </think>\n{"choice": "a"}', A, "extracted"),
        ('<|channel>thought\n{"choice":"b"}<channel|>{"choice": "a"}<turn|>', A, "extracted"),
        ('<start_of_turn>user\nGive {"choice": x}<end_of_turn>\n<start_of_turn>model\n{"choice": "a"}<end_of_turn>', A, "extracted"),
        ('{"choice": "a"}<end_of_turn>\n<start_of_turn>user\nagain<end_of_turn>\n<start_of_turn>model\n{"choice": "b"}', A, "extracted"),
        # Several objects: the first complete one.
        ('{"choice": "a"} {"choice": "b"}', A, "extracted"),
        ('{"choice": "a"}\n\n{"choice": "b"}', A, "extracted"),
        # An echoed template that is not JSON is skipped.
        ('The format is {"choice": x}. My answer: {"choice": "a"}', A, "extracted"),
        ('{"a": {"b": [1, {"c": "}"}]}} trailing', {"a": {"b": [1, {"c": "}"}]}}, "extracted"),
        # Repairs.
        ('{"choice": "a",}', A, "repaired"),
        ('{"a": [1, 2,], "b": None, "c": True, "d": False}', {"a": [1, 2], "b": None, "c": True, "d": False}, "repaired"),
        ('{"s": ["a", "b",], "k": ["c"],}', {"s": ["a", "b"], "k": ["c"]}, "repaired"),
        ('{“choice”: “a”}', A, "repaired"),
        ('{"a": "line one\nline two"}', {"a": "line one\nline two"}, "repaired"),
        ('"{\\"choice\\": \\"a\\"}"', A, "repaired"),
        # Cut off by the token limit.
        ('{"s": ["a", "b"], "k": ["c", "d', {"s": ["a", "b"], "k": ["c", "d"]}, "repaired"),
        ('{"s": ["a", "b"], "k', {"s": ["a", "b"]}, "repaired"),
        ('{"s": ["a", "b"], "k":', {"s": ["a", "b"], "k": None}, "repaired"),
        ('{"s": ["a", "b"', {"s": ["a", "b"]}, "repaired"),
        ('```json\n{"choice": "a"', A, "repaired"),
        # The outer object is repaired; its inner list is not returned instead.
        ('{"s": ["a", "b"], "k": ["c"],}', {"s": ["a", "b"], "k": ["c"]}, "repaired"),
    ]
    REJECT = [
        "", "   ", "none", "a", "I cannot answer that.",
        "null", "```json\nnull\n```",        # a bare null is no answer
        "{'choice': 'a'}",                  # single quotes
        '{choice: "a"}',                    # unquoted key
        '{"choice": a}',                    # unquoted value
        'The format is {"choice": x}.',     # an echoed template only
        "<think>never closed {\"choice\": \"b\"}",
        "{", "[", "}{", "{]",
    ]

    def test_accept(self):
        for raw, want, status in self.ACCEPT:
            self.assertEqual(T.extract_json(raw), (want, status), raw)

    def test_reject(self):
        for raw in self.REJECT:
            self.assertEqual(T.extract_json(raw), (None, "none"), raw)

    def test_not_text(self):
        for raw in (None, 3, ["a"], {"a": 1}):
            self.assertEqual(T.extract_json(raw), (None, "none"))

    def test_status_is_known(self):
        for raw, _, status in self.ACCEPT:
            self.assertIn(status, STATUSES)

    def test_no_eval(self):
        # Text that would do something if evaluated is only ever parsed.
        value, status = T.extract_json('{"a": __import__("os").getcwd()}')
        self.assertEqual((value, status), (None, "none"))

    def test_long_garbage_terminates(self):
        raw = "{[" * 5000
        t0 = time.time()
        self.assertEqual(T.extract_json(raw), (None, "none"))
        self.assertLess(time.time() - t0, 10)


class NeverRaises(unittest.TestCase):
    """Whatever a model writes, every reader returns; none raises."""
    PIECES = ["{", "}", "[", "]", '"', ",", ":", "a", "\\", "\n", " ", "1", "null", "None",
              "“", "”", "```", "```json\n", "<think>", "</think>", "<end_of_turn>",
              "<start_of_turn>model\n", "/", "(a)", "é", "'", "choice", "o", "-"]

    def texts(self, n=3000):
        import hashlib
        for i in range(n):
            h = hashlib.sha256(("fuzz:%d" % i).encode()).digest()
            yield "".join(self.PIECES[b % len(self.PIECES)] for b in h[:4 + h[31] % 28])

    def test_fuzz(self):
        statuses = Counter()
        for s in self.texts():
            value, status = T.extract_json(s)
            statuses[status] += 1
            self.assertIn(status, STATUSES, s)
            self.assertEqual(value is None, status == "none", s)
            json.dumps(value)
            self.assertIsInstance(T.clean_prose(s), str)
            self.assertIsInstance(T.strip_markers(s), str)
            key = T.fold(s, "es")
            self.assertEqual(T.fold(key, "es"), key, s)
            self.assertTrue(1 <= len(T.gender_split(s, "es")) <= 2, s)
            for r in T.readings(s, "pt"):
                self.assertTrue(r)
            self.assertIsInstance(T.as_list(s), list)
            self.assertIsInstance(T.as_list(value), list)
            self.assertIsInstance(T.as_records(value, "occupation"), list)
            T.as_object(value, ("choice",))
            T.as_text(value)
            T.as_class(value, ["a", "none"])
            label_match(value, [s], "en")
            T.code_prefix_score(value, "2141")
            T.code_prefix_score(s, "29-1141.00")
            M.set_prf(T.as_list(value), [["a"], ["o"]], expected=[0], max_items=3, lang="es")
            M.chrf(s, "a o"), M.token_f1(s, "a o"), M.rouge_l(s, "a o")
        # The fuzz reaches more than the 'none' branch.
        self.assertGreater(statuses["none"], 100)
        self.assertGreater(sum(statuses.values()) - statuses["none"], 20)

    def test_odd_values(self):
        for v in (None, True, 0, 1.5, float("nan"), float("inf"), "", [], {}, [[]], [{}], {"a": {"b": []}},
                  ["a", None, 3, [4], {"x": [1]}], object()):
            T.as_object(v); T.as_text(v); T.as_list(v); T.as_records(v, "k"); T.as_class(v, ["a"])
            T.readings(v); label_match(v, ["a"], "en"); T.matches_forms(v, ["a"]); T.fold(v)
            T.norm_isco(v); T.norm_soc(v); T.code_prefix_score(v, "2141"); T.code_prefix_score("2141", v)
            T.get_field(v, "a"); T.gender_split(v); T.label_forms(v, "en"); T.clean_prose(v); T.extract_json(v)
            M.set_prf(v if isinstance(v, list) else [v], [["a"]])


class CleanProse(unittest.TestCase):
    CASES = [
        ("Plain text.", "Plain text."),
        ("  Plain text. \n", "Plain text."),
        ("Description: Plain text.", "Plain text."),
        ("**Description:** Plain text.", "Plain text."),
        ("Descripción: Texto.", "Texto."),
        ("Descrição: Texto.", "Texto."),
        ("Resposta:\nTexto.", "Texto."),
        ("Here is the description:\n\nPlain text.", "Plain text."),
        ('"Plain text."', "Plain text."),
        ("“Plain text.”", "Plain text."),
        ("«Texto.»", "Texto."),
        ("```\nPlain text.\n```", "Plain text."),
        ("```text\nPlain text.\n```", "Plain text."),
        ('{"description": "Plain text."}', "Plain text."),
        ('"Plain \\"x\\" text."', 'Plain "x" text.'),
        ('["A.", "B."]', "A. B."),
        ("Plain text.<end_of_turn>", "Plain text."),
        ("<think>hm</think>Plain text.", "Plain text."),
        # Must stay as written: gold definitions open like this.
        ("Process of curdling: the separation.", "Process of curdling: the separation."),
        ("'Live' online reporting.", "'Live' online reporting."),
        ('"Live" reporting is "real-time".', '"Live" reporting is "real-time".'),
        ("Two lines.\nSecond line.", "Two lines.\nSecond line."),
        ('{"a": "x", "b": "y"}', '{"a": "x", "b": "y"}'),
        ("Answer:", "Answer:"),
        ("", ""),
    ]

    def test_table(self):
        for raw, want in self.CASES:
            self.assertEqual(T.clean_prose(raw), want, raw)

    def test_not_text(self):
        for raw in (None, 12, ["a"]):
            self.assertEqual(T.clean_prose(raw), "")


# ---------------------------------------------------------------------------
# Field readers
# ---------------------------------------------------------------------------

class FieldReaders(unittest.TestCase):
    def test_get_field(self):
        obj = {"essential_skills": [1], "Optional Knowledge": [2], "ISCO": "2141"}
        self.assertEqual(T.get_field(obj, "essential_skills"), [1])
        self.assertEqual(T.get_field(obj, "essentialSkills"), [1])
        self.assertEqual(T.get_field(obj, "optional_knowledge"), [2])
        self.assertEqual(T.get_field(obj, "isco"), "2141")
        self.assertEqual(T.get_field(obj, "code", aliases=("isco",)), "2141")
        self.assertIsNone(T.get_field(obj, "essential"))          # not a prefix match
        self.assertEqual(T.get_field(obj, "missing", default=7), 7)
        self.assertEqual(T.get_field(["a"], "x", default=7), 7)
        # The exact key wins over a look-alike.
        self.assertEqual(T.get_field({"A_b": 1, "a_b": 2}, "a_b"), 2)

    def test_as_object(self):
        self.assertEqual(T.as_object({"a": 1}), {"a": 1})
        self.assertEqual(T.as_object([{"a": 1}]), {"a": 1})
        self.assertEqual(T.as_object({"answer": {"choice": "a"}}), {"choice": "a"})
        self.assertEqual(T.as_object({"Result": {"choice": "a"}}, ("choice",)), {"choice": "a"})
        # A wrapper name that is itself an expected key is not opened.
        self.assertEqual(T.as_object({"answer": {"x": 1}}, ("answer",)), {"answer": {"x": 1}})
        self.assertEqual(T.as_object({"Choice": "a"}, ("choice",)), {"Choice": "a"})
        for bad in (None, "a", 3, ["a"], [{"a": 1}, {"b": 2}], []):
            self.assertIsNone(T.as_object(bad))
        self.assertIsNone(T.as_object({"other": 1}, ("choice",)))

    def test_as_text(self):
        cases = [("a", "a"), ("  a ", "a"), ("", None), ("  ", None), (None, None),
                 (2142, "2142"), (2142.0, "2142"), (True, None), (["a"], "a"),
                 (["a", "b"], None), ({"k": "a"}, "a"), ({"k": "a", "j": "b"}, None),
                 ([], None), (float("nan"), None)]
        for value, want in cases:
            self.assertEqual(T.as_text(value), want, repr(value))

    def test_as_list(self):
        cases = [
            (["a", " b "], ["a", "b"]),
            (["a", {"skill": "b"}, {"label": "c", "id": 3}], ["a", "b", "c"]),
            ([{"only": "x"}], ["x"]),
            # Unreadable elements are kept as '' so they still count.
            (["a", {"x": 1, "y": 2}, None, 3, True], ["a", "", "", "3", ""]),
            ([["a", "b"], "c"], ["a", "b", "c"]),
            ("a; b; c", ["a", "b", "c"]),
            ("- a\n- b\n3. c", ["a", "b", "c"]),
            ("a, b, c", ["a", "b", "c"]),
            ("single", ["single"]),
            ("", []),
            (None, []),
            (True, []),
            (7, ["7"]),
            ({"1": "a", "2": "b"}, ["a", "b"]),
            ({"skills": ["a", "b"], "n": 2}, ["a", "b"]),
            ({"a": ["x"], "b": ["y"]}, []),
            (["a", "a"], ["a", "a"]),          # duplicates kept; set_prf handles them
        ]
        for value, want in cases:
            self.assertEqual(T.as_list(value), want, repr(value))

    def test_as_records(self):
        self.assertEqual(T.as_records([{"occupation": "a", "isco": "1"}], "occupation"),
                         [{"occupation": "a", "isco": "1"}])
        self.assertEqual(T.as_records({"occupation": "a"}, "occupation"), [{"occupation": "a"}])
        self.assertEqual(T.as_records(["a", {"occupation": "b"}, 3], "occupation"),
                         [{"occupation": "a"}, {"occupation": "b"}, {}])
        self.assertEqual(T.as_records({"occupations": [{"occupation": "a"}]}, "occupation"),
                         [{"occupation": "a"}])
        self.assertEqual(T.as_records("a; b", "occupation"), [{"occupation": "a"}, {"occupation": "b"}])
        for bad in (None, 3, {"x": 1}):
            self.assertEqual(T.as_records(bad, "occupation"), [])

    def test_as_class(self):
        letters = ["a", "b", "c", "none"]
        relation = ["essential", "optional", "unrelated"]
        match = ["exactMatch", "closeMatch", "broadMatch", "narrowMatch"]
        reuse = ["transversal", "cross-sector", "sector-specific", "occupation-specific"]
        ok = [("a", letters, "a"), ("A", letters, "a"), ("a)", letters, "a"), ("(B)", letters, "b"),
              (" c. ", letters, "c"), ("none", letters, "none"), ("None", letters, "none"),
              (["a"], letters, "a"),
              ("Essential", relation, "essential"), ("essential.", relation, "essential"),
              ("exact match", match, "exactMatch"), ("ExactMatch", match, "exactMatch"),
              ("broad_match", match, "broadMatch"),
              ("cross sector", reuse, "cross-sector"), ("Sector-Specific", reuse, "sector-specific")]
        for value, classes, want in ok:
            self.assertEqual(T.as_class(value, classes), want, repr(value))
        bad = [(None, letters), ("", letters), ("d", letters), ("ab", letters), ("a or b", letters),
               ("option a", letters), ("null", letters), ("no", letters), (1, letters),
               ("essential or optional", relation), ("required", relation), ("match", match),
               ("sector", reuse)]
        for value, classes in bad:
            self.assertIsNone(T.as_class(value, classes), repr(value))
        # 'none' is not a letter and a letter is not 'none'.
        self.assertNotEqual(T.as_class("none", letters), "a")
        self.assertIsNone(T.as_class("none", ["a", "b"]))
        # Aliases are the task scorer's choice, stated by it.
        self.assertEqual(T.as_class("no link", relation, {"no link": "unrelated"}), "unrelated")
        self.assertEqual(T.as_class("null", letters, {"null": "none"}), "none")


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

class Fold(unittest.TestCase):
    CASES = [
        ("Director Técnico", "director tecnico"),
        ("  import/export   manager ", "import export manager"),
        ("import-export manager", "import export manager"),
        ("Teachers, Postsecondary", "teachers postsecondary"),
        ("identify performers' needs", "identify performers needs"),
        ("bring out performers’ artistic potential", "bring out performers artistic potential"),
        ("llevar a cabo «cross merchandising»", "llevar a cabo cross merchandising"),
        ('tabaco "flue cured"', "tabaco flue cured"),
        ("Professor do 1.º ciclo — ensino", "professor do 1 o ciclo ensino"),
        ("niñero", "ninero"),
        ("Tecelão/Tecelã", "tecelao tecela"),
        ("<i>software</i> de gestão imobiliária", "software de gestao imobiliaria"),
        ("​public relations consultant", "public relations consultant"),
        ("usados ​​em aeródromos", "usados em aeródromos".replace("ó", "o")),
        ("ＡＢＣ ﬁre", "abc fire"),
        ("C++", "c++"), ("C#", "c#"), ("I+D", "i+d"),
        ("MySQL Embedded (OEM/ISV)", "mysql embedded oem isv"),
        ("Cat C/C+E instructor", "cat c c+e instructor"),
        ("", ""), ("  ", ""), ("...", ""),
    ]

    def test_table(self):
        for raw, want in self.CASES:
            self.assertEqual(T.fold(raw), want, raw)

    def test_ampersand(self):
        self.assertEqual(T.fold("R&D manager"), "r & d manager")
        self.assertEqual(T.fold("R&D manager", "en"), "r and d manager")
        self.assertEqual(T.fold("salud & seguridad", "es"), "salud y seguridad")
        self.assertEqual(T.fold("saúde & segurança", "pt"), "saude e seguranca")
        self.assertEqual(T.fold("health & safety", "en"), T.fold("health and safety", "en"))

    def test_keeps_what_matters(self):
        different = [("C", "C++"), ("C#", "C++"), ("web developer", "developer web"),
                     ("nurse", "nurses"), ("año", "anos"), ("level 2", "level 3"),
                     ("e-mail", "email"), ("actor", "actriz")]
        for a, b in different:
            self.assertNotEqual(T.fold(a), T.fold(b), (a, b))

    def test_idempotent(self):
        for raw, _ in self.CASES:
            for lang in (None, "en", "es", "pt"):
                once = T.fold(raw, lang)
                self.assertEqual(T.fold(once, lang), once, raw)

    def test_not_text(self):
        for raw in (None, 3, ("a",)):
            self.assertEqual(T.fold(raw), "")


class GenderSplit(unittest.TestCase):
    SPLIT = [
        # T: the slashed word is the pair.
        ("actor/actriz", ["actor", "actriz"]),
        ("peón/peona", ["peón", "peona"]),
        ("Juiz/Juíza", ["Juiz", "Juíza"]),
        ("Ator/Atriz", ["Ator", "Atriz"]),
        ("Tecelão/Tecelã", ["Tecelão", "Tecelã"]),
        ("maestro/maestrina", ["maestro", "maestrina"]),
        ("waiter/waitress", ["waiter", "waitress"]),
        ("masseur/masseuse", ["masseur", "masseuse"]),
        ("doorman/doorwoman", ["doorman", "doorwoman"]),
        ("choirmaster/choirmistress", ["choirmaster", "choirmistress"]),
        ("monk/nun", ["monk", "nun"]),
        ("Monge/Freira", ["Monge", "Freira"]),
        ("Barman/Barmaid", ["Barman", "Barmaid"]),
        ("comprador/compradora de café verde", ["comprador de café verde", "compradora de café verde"]),
        ("hotel doorman/doorwoman", ["hotel doorman", "hotel doorwoman"]),
        ("prop master/mistress assistant", ["prop master assistant", "prop mistress assistant"]),
        ("pirata informático/informática ético/ética", ["pirata informático ético", "pirata informática ética"]),
        ("bombero-conductor/bombera-conductora", ["bombero-conductor", "bombera-conductora"]),
        ("organizar pruebas de actores/actrices", ["organizar pruebas de actores", "organizar pruebas de actrices"]),
        # T beside a slash that is not a pair: only the pair is read.
        ("director/directora de importaci\u00f3n/exportaci\u00f3n",
         ["director de importaci\u00f3n/exportaci\u00f3n", "directora de importaci\u00f3n/exportaci\u00f3n"]),
        # T, abbreviated second form.
        ("técnico/a de codificación", ["técnico de codificación", "técnica de codificación"]),
        ("redactor/a de revista", ["redactor de revista", "redactora de revista"]),
        ("director/ora", ["director", "directora"]),
        ("técnicos/as", ["técnicos", "técnicas"]),
        ("Diretor(a) técnico(a)", ["Diretor técnico", "Diretora técnica"]),
        ("jefe/a de cocina", ["jefe de cocina", "jefa de cocina"]),
        # S: two full forms.
        ("director técnico/directora técnica", ["director técnico", "directora técnica"]),
        ("Diretor hoteleiro/Diretora hoteleira", ["Diretor hoteleiro", "Diretora hoteleira"]),
        ("head waiter/head waitress", ["head waiter", "head waitress"]),
        ("prop master/prop mistress", ["prop master", "prop mistress"]),
        ("artista callejero/artista callejera", ["artista callejero", "artista callejera"]),
        ("mayordomo de hostelería/gobernanta de hostelería", ["mayordomo de hostelería", "gobernanta de hostelería"]),
        ("chófer privado/choferesa privada", ["chófer privado", "choferesa privada"]),
        # S, sides that differ by a slip in the source.
        ("director de protección del medio ambiente/directora de protección del medioambiente",
         ["director de protección del medio ambiente", "directora de protección del medioambiente"]),
        ("Modelador de metais ornamentais/Modeladora", ["Modelador de metais ornamentais", "Modeladora"]),
        # Slips beside the slash.
        ("tornero/ tornera", ["tornero", "tornera"]),
        ("director de producto turístico /directora de producto turístico",
         ["director de producto turístico", "directora de producto turístico"]),
        ("director de desarrollo/directora de desarrollo/", ["director de desarrollo", "directora de desarrollo"]),
        ("Diretor de importação/exportação de perfumaria/Diretora de importação e exportação de perfumaria",
         ["Diretor de importação/exportação de perfumaria", "Diretora de importação e exportação de perfumaria"]),
        # I: the same form twice.
        ("instructor de primeros auxilios/instructor de primeros auxilios", ["instructor de primeros auxilios"]),
        ("Professor de Filosofia/Professor de Filosofia", ["Professor de Filosofia"]),
    ]
    WHOLE = [
        "import/export manager", "puppet designer/maker", "dog/cat boarding manager",
        "quality assurance/quality control manager", "QC/QA laboratory technician leather goods",
        "paper embossing/debossing press operator", "toolmaker/tooling engineer",
        "prelim/prepress Operator", "audio/visual technician", "naval engineer/architect",
        "Cat C/C+E instructor", "TCP/IP", "PL/I", "SAP R/3", "OB/GYN", "MARPOL 73/87",
        "CA Datacom/DB", "DB2 for z/OS", "MySQL Embedded (OEM/ISV)", "fit DC/AC inverter",
        "study communications channels for different employers/contractors",
        "support a social service user to manage his/her financial affairs",
        "agujerear azulejos/baldosas", "tipos de baldosas/azulejos",
        "supervisar la llegada y salida de buques al/del puerto",
        "gestión/comprobación de la información de los paquetes turísticos contratados",
        "jefe de equipo de operadores de impresión/encuadernación",
        "Reglamento REACH 1907/2006",
        "aconselhar pacientes/clientes", "preparação para a maternidade/paternidade",
        "transferir pacientes de/para ambulâncias", "seguir as instruções do/da dentista",
        "assistir o/a dentista durante o tratamento dentário",
        "prestar assistência ao psicólogo/à psicóloga",
        "Engenheiro especialista em energia eólica/solar",
        "Gestor de agência de tradução/interpretação",
        "Trabalhadores não qualificados/Profissões elementares",
        "skill(s)", "plain label", "Teachers, Postsecondary",
        # O*NET-SOC titles.
        "Water/Wastewater Engineers", "Computer Systems Engineers/Architects",
        "Career/Technical Education Teachers, Secondary School",
        "Biofuels/Biodiesel Technology and Product Development Managers",
        "First-Line Supervisors of Weapons Specialists/Crew Members",
    ]

    def test_split(self):
        for label, want in self.SPLIT:
            self.assertEqual(T.gender_split(label), want, label)

    def test_whole(self):
        for label in self.WHOLE:
            self.assertEqual(T.gender_split(label), [label], label)

    def test_or_only_with_lang(self):
        s = "director técnico o directora técnica"
        self.assertEqual(T.gender_split(s), [s])
        self.assertEqual(T.gender_split(s, "es"), ["director técnico", "directora técnica"])
        self.assertEqual(T.gender_split("Diretor técnico ou Diretora técnica", "pt"),
                         ["Diretor técnico", "Diretora técnica"])
        self.assertEqual(T.gender_split("waiter or waitress", "en"), ["waiter", "waitress"])
        # 'or' between two different things is not a pair.
        for s, lang in (("cook or waiter", "en"), ("carpintero o albañil", "es"), ("venda ou aluguer", "pt")):
            self.assertEqual(T.gender_split(s, lang), [s])

    def test_not_text(self):
        self.assertEqual(T.gender_split(None), [])


class Labels(unittest.TestCase):
    ES = "director técnico/directora técnica"

    def test_label_forms(self):
        self.assertEqual(T.label_forms(self.ES, "es"), {
            "director tecnico directora tecnica", "director tecnico", "directora tecnica",
            "directora tecnica director tecnico"})
        self.assertEqual(T.label_forms("import/export manager", "en"), {"import export manager"})
        self.assertEqual(T.label_forms("técnico/a de laboratorio", "es"), {
            "tecnico a de laboratorio", "tecnico de laboratorio", "tecnica de laboratorio",
            "tecnico de laboratorio tecnica de laboratorio",
            "tecnica de laboratorio tecnico de laboratorio"})
        self.assertEqual(T.label_forms("Professor de Filosofia/Professor de Filosofia", "pt"), {
            "professor de filosofia professor de filosofia", "professor de filosofia"})
        self.assertEqual(T.label_forms("...", "en"), set())
        self.assertEqual(T.label_forms(None, "en"), set())

    def test_accept_forms(self):
        forms = T.accept_forms(["waiter/waitress", "server", "Server", None], "en")
        self.assertEqual(forms, sorted(forms))
        self.assertEqual(set(forms), {"waiter waitress", "waitress waiter", "waiter", "waitress", "server"})
        json.dumps(forms)
        self.assertEqual(T.accept_forms([], "en"), [])
        self.assertEqual(T.accept_forms(None, "en"), [])

    MATCH = [
        # (model value, source labels, lang)
        ("Director técnico", [ES], "es"),
        ("directora técnica", [ES], "es"),
        ("director tecnico", [ES], "es"),                       # no accents
        ("DIRECTOR TÉCNICO/DIRECTORA TÉCNICA", [ES], "es"),
        ("Directora técnica / Director técnico", [ES], "es"),  # other order
        ("director técnico, directora técnica", [ES], "es"),
        ("director técnico (directora técnica)", [ES], "es"),
        ("director técnico o directora técnica", [ES], "es"),
        ("Director(a) técnico(a)", [ES], "es"),
        ("director/a técnico/a", [ES], "es"),
        ("directora técnica.", [ES], "es"),
        ('"director técnico"', [ES], "es"),
        ("waitress", ["waiter/waitress"], "en"),
        ("actriz", ["actor/actriz"], "es"),
        ("Juíza", ["Juiz/Juíza"], "pt"),
        ("freira", ["Monge/Freira"], "pt"),
        ("governanta doméstica", ["Mordomo doméstico/Governanta doméstica"], "pt"),
        ("técnica de codificación de documentación sanitaria",
         ["técnico/a de codificación de documentación sanitaria"], "es"),
        ("import-export manager", ["import/export manager"], "en"),
        ("Import Export Manager", ["import/export manager"], "en"),
        ("teachers postsecondary", ["Teachers, Postsecondary"], "en"),
        ("identify performers needs", ["identify performers' needs"], "en"),
        ("identify performers’ needs", ["identify performers' needs"], "en"),
        ("software de gestão imobiliária", ["<i>software</i> de gestão imobiliária"], "pt"),
        ("health and safety officer", ["health & safety officer"], "en"),
        ("prop mistress", ["prop master/prop mistress"], "en"),
        # Concept credit: any label of the concept.
        ("server", ["waiter/waitress", "server", "table attendant"], "en"),
        ("camarera", ["camarero/camarera", "mesero"], "es"),
        (["waiter"], ["waiter/waitress"], "en"),                # a one-element list
    ]
    NO_MATCH = [
        ("director comercial", [ES], "es"),                     # another concept
        ("directora", [ES], "es"),                              # half a label
        ("técnico", [ES], "es"),
        ("director técnico de obra", [ES], "es"),               # a longer name
        ("director técnico/director comercial", [ES], "es"),    # two concepts joined
        ("import manager", ["import/export manager"], "en"),    # a slash that is not a gender pair
        ("export manager", ["import/export manager"], "en"),
        ("designer", ["puppet designer/maker"], "en"),
        ("maker", ["puppet designer/maker"], "en"),
        ("Postsecondary Teachers", ["Teachers, Postsecondary"], "en"),   # word order counts
        ("performers needs", ["identify performers' needs"], "en"),
        ("C", ["C++"], "en"), ("C#", ["C++"], "en"),
        ("nurse", ["nurses"], "en"),
        ("waiter", ["head waiter/head waitress"], "en"),
        ("", [ES], "es"), ("   ", [ES], "es"), ("...", [ES], "es"),
        (None, [ES], "es"), (3, [ES], "es"), (["a", "b"], [ES], "es"),
        ("anything", [], "es"), ("anything", [""], "es"), ("", [""], "es"),
    ]

    def test_match(self):
        for value, labels, lang in self.MATCH:
            self.assertTrue(label_match(value, labels, lang), repr(value))
            self.assertTrue(T.matches_forms(value, T.accept_forms(labels, lang), lang), repr(value))

    def test_no_match(self):
        for value, labels, lang in self.NO_MATCH:
            self.assertFalse(label_match(value, labels, lang), repr(value))
            self.assertFalse(T.matches_forms(value, T.accept_forms(labels, lang), lang), repr(value))

    def test_single_label_as_string(self):
        self.assertTrue(label_match("waitress", "waiter/waitress", "en"))

    def test_readings(self):
        self.assertEqual(T.readings("Director Técnico", "es"), ["director tecnico"])
        self.assertEqual(T.readings("Diretor(a) técnico(a)", "pt"),
                         ["diretor a tecnico a", "diretor tecnico", "diretora tecnica"])
        self.assertEqual(T.readings(None), [])
        self.assertEqual(T.readings("..."), [])


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------

class Codes(unittest.TestCase):
    def test_norm_isco(self):
        ok = [("2141", "2141"), (" 2141 ", "2141"), ("21 41", "2141"), (2141, "2141"), (2141.0, "2141"),
              ("214", "214"), ("2", "2"), ("ISCO 2141", "2141"), ("ISCO-08 2141", "2141"),
              ("isco-08: 2141", "2141"), ("CIUO-08 2141", "2141"), ('"2141"', "2141"), ("0110", "0110"),
              ("2141.", "2141"), ("2141;", "2141"), ("(2141)", "2141"), ("ISCO-08 (2141).", "2141")]
        for value, want in ok:
            self.assertEqual(T.norm_isco(value), want, repr(value))
        for value in (None, True, "", "abcd", "21411", 21411, "2141.0", 2141.5, "21a1", "29-1141.00", ["2141"]):
            self.assertIsNone(T.norm_isco(value), repr(value))
        self.assertEqual(T.norm_isco(110, width=4), "0110")

    def test_norm_soc(self):
        ok = [("29-1141.00", "29114100"), (" 29-1141.00 ", "29114100"), ("29 1141.00", "29114100"),
              ("291141.00", "29114100"), ("29-1141", "29114100"), ("291141", "29114100"),
              (291141, "29114100"), ("29–1141.00", "29114100"), ("SOC 29-1141.00", "29114100"),
              ("O*NET-SOC 29-1141.01", "29114101"), ("29-1141.01", "29114101"),
              ("29-1141.0", "291141"), ("29", "29"), ("29-1", "291"), ("29-114", "29114"),
              # Audit: a right code in brackets or before a full stop scored 0.
              ("39-9031.00.", "39903100"), ("39-9031.00;", "39903100"), ("39-9031.00,", "39903100"),
              ("(39-9031.00)", "39903100"), ("[39-9031.01]", "39903101"), ("39-9031.", "39903100"),
              ("SOC: (39-9031.00).", "39903100"), ("\"39-9031.00\".", "39903100"), ("39903100", "39903100"),
              (39903101, "39903101"), ("SOC 39903100", "39903100")]
        for value, want in ok:
            self.assertEqual(T.norm_soc(value), want, repr(value))
        for value in (None, True, "", "abcd", "2", "29-11411.00", "29-1141.001", "2141a", ["29-1141.00"],
                      "39-9031.00, 39-9032.00", "(39-9031.00, 39-9032.00)", "3990310", "399031000", "39-903100",
                      "().", 3990310, 399031000):
            self.assertIsNone(T.norm_soc(value), repr(value))

    def test_isco_prefix(self):
        full = {4: 1.0, 3: 1.0, 2: 1.0, 1: 1.0}
        cases = [
            ("2141", "2141", full),
            (2141, "2141", full),
            (" 21 41 ", "2141", full),
            ("ISCO-08 2141", "2141", full),
            (110, "0110", full),                                    # JSON number lost the zero
            ("2142", "2141", {4: 0.0, 3: 1.0, 2: 1.0, 1: 1.0}),     # a wrong last digit
            ("2151", "2141", {4: 0.0, 3: 0.0, 2: 1.0, 1: 1.0}),
            ("2241", "2141", {4: 0.0, 3: 0.0, 2: 0.0, 1: 1.0}),
            ("3141", "2141", {4: 0.0, 3: 0.0, 2: 0.0, 1: 0.0}),     # a wrong first digit
            ("214", "2141", {4: 0.0, 3: 1.0, 2: 1.0, 1: 1.0}),      # a shorter code
            ("21411", "2141", {4: 0.0, 3: 0.0, 2: 0.0, 1: 0.0}),    # not a code
            ("1412", "2141", {4: 0.0, 3: 0.0, 2: 0.0, 1: 0.0}),     # same digits, other order
            (None, "2141", {4: 0.0, 3: 0.0, 2: 0.0, 1: 0.0}),
            ("abcd", "2141", {4: 0.0, 3: 0.0, 2: 0.0, 1: 0.0}),
        ]
        for pred, gold, want in cases:
            self.assertEqual(T.code_prefix_score(pred, gold), want, repr(pred))
        self.assertEqual(T.code_prefix_score("2142", "2141", T.ISCO_LEVELS), cases[5][2])
        self.assertEqual(T.code_depth("2142", "2141"), 3)
        self.assertEqual(T.code_depth("3141", "2141"), 0)
        self.assertEqual(T.code_depth("2141", "2141"), 4)
        self.assertEqual(T.code_prefix_score("2141", "2141", (4, 1)), {4: 1.0, 1: 1.0})

    def test_soc_prefix(self):
        full = {8: 1.0, 6: 1.0, 5: 1.0, 3: 1.0, 2: 1.0}
        cases = [
            ("29-1141.00", "29-1141.00", full),
            ("29-1141", "29-1141.00", full),                                          # missing .00
            ("291141.00", "29-1141.00", full),
            ("SOC 29-1141.00", "29-1141.00", full),
            ("29-1141", "29-1141.01", {8: 0.0, 6: 1.0, 5: 1.0, 3: 1.0, 2: 1.0}),      # .00 is not .01
            ("29-1141.01", "29-1141.00", {8: 0.0, 6: 1.0, 5: 1.0, 3: 1.0, 2: 1.0}),
            ("29-1142.00", "29-1141.00", {8: 0.0, 6: 0.0, 5: 1.0, 3: 1.0, 2: 1.0}),
            ("29-1151.00", "29-1141.00", {8: 0.0, 6: 0.0, 5: 0.0, 3: 1.0, 2: 1.0}),
            ("29-2141.00", "29-1141.00", {8: 0.0, 6: 0.0, 5: 0.0, 3: 0.0, 2: 1.0}),
            ("39-1141.00", "29-1141.00", {8: 0.0, 6: 0.0, 5: 0.0, 3: 0.0, 2: 0.0}),
            ("29", "29-1141.00", {8: 0.0, 6: 0.0, 5: 0.0, 3: 0.0, 2: 1.0}),
            ("garbage", "29-1141.00", {8: 0.0, 6: 0.0, 5: 0.0, 3: 0.0, 2: 0.0}),
            (None, "29-1141.00", {8: 0.0, 6: 0.0, 5: 0.0, 3: 0.0, 2: 0.0}),
        ]
        for pred, gold, want in cases:
            self.assertEqual(T.code_prefix_score(pred, gold), want, repr(pred))
            self.assertEqual(T.code_prefix_score(pred, gold, T.SOC_LEVELS, "soc"), want, repr(pred))
        self.assertEqual(T.code_depth("29-1142.00", "29-1141.00"), 5)
        self.assertEqual(T.code_prefix_score("29-1141.00", "29-1141.00", (6, 2)), {6: 1.0, 2: 1.0})

    def test_gold_not_a_code(self):
        self.assertEqual(T.code_prefix_score("2141", None), {4: None, 3: None, 2: None, 1: None})
        self.assertEqual(T.code_depth("2141", None), 0)
        # A gold shorter than a level: that level does not apply.
        self.assertEqual(T.code_prefix_score("214", "214"), {4: None, 3: 1.0, 2: 1.0, 1: 1.0})


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def concepts(*labels):
    return [T.accept_forms([label], "en") for label in labels]


class SetPrf(unittest.TestCase):
    FULL = concepts("alpha", "beta", "gamma", "delta", "waiter/waitress")

    def prf(self, pred, **kw):
        kw.setdefault("lang", "en")
        return M.set_prf(pred, self.FULL, **kw)

    def test_perfect(self):
        r = self.prf(["Alpha", "BETA", "gamma", "delta", "waitress"])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 1.0, 1.0))
        self.assertEqual(r["assigned"], [0, 1, 2, 3, 4])

    def test_precision_against_full_recall_against_expected(self):
        # The prompt asked for two; the model named two other correct ones.
        r = self.prf(["gamma", "delta"], expected=[0, 1])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 0.0, 0.0))
        r = self.prf(["alpha", "gamma"], expected=[0, 1])
        self.assertEqual((r["precision"], r["recall"]), (1.0, 0.5))
        self.assertAlmostEqual(r["f1"], 2 / 3.0)
        self.assertEqual((r["hits"], r["hits_expected"], r["n_expected"]), (2, 1, 2))

    def test_recall_cap(self):
        # Any two correct items fill a list of two.
        r = self.prf(["gamma", "delta"], recall_cap=2)
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 1.0, 1.0))
        r = self.prf(["gamma", "zzz"], recall_cap=2)
        self.assertEqual((r["precision"], r["recall"]), (0.5, 0.5))
        # The cap is never above what exists.
        r = self.prf(["alpha", "beta", "gamma", "delta", "waiter"], recall_cap=12)
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["n_expected"], 5)
        # No cap, no expected: recall against the full list.
        self.assertEqual(self.prf(["alpha"])["recall"], 0.2)

    def test_same_concept_twice_counts_once(self):
        r = self.prf(["alpha", "Alpha", "ALPHA"])
        self.assertEqual((r["precision"], r["hits"], r["n_pred"]), (1.0, 1, 1))
        self.assertEqual(r["assigned"], [0, None, None])
        # Both halves of a gender pair are one concept.
        r = self.prf(["waiter", "waitress", "waiter/waitress"])
        self.assertEqual((r["hits"], r["n_pred"]), (1, 1))
        # The same wrong item twice is one wrong item.
        r = self.prf(["zzz", "ZZZ", "alpha"])
        self.assertEqual((r["hits"], r["n_pred"], r["precision"]), (1, 2, 0.5))

    def test_padding_with_junk_lowers_precision(self):
        clean = self.prf(["alpha", "beta"], expected=[0, 1])
        padded = self.prf(["alpha", "beta"] + ["junk %d" % i for i in range(8)], expected=[0, 1])
        self.assertEqual(clean["f1"], 1.0)
        self.assertEqual(padded["recall"], 1.0)
        self.assertEqual(padded["precision"], 0.2)
        self.assertLess(padded["f1"], clean["f1"])

    def test_max_items(self):
        # Correct items after the limit are not hits and count as wrong.
        r = self.prf(["zzz", "yyy", "alpha", "beta"], expected=[0, 1], max_items=2)
        self.assertEqual((r["hits"], r["n_pred"], r["n_over"]), (0, 4, 2))
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (0.0, 0.0, 0.0))
        r = self.prf(["alpha", "beta", "gamma", "delta"], max_items=2, recall_cap=2)
        self.assertEqual((r["precision"], r["recall"]), (0.5, 1.0))
        self.assertEqual(r["assigned"], [0, 1, None, None])
        # Repeats do not use up the limit.
        r = self.prf(["alpha", "alpha", "beta"], max_items=2)
        self.assertEqual((r["hits"], r["n_over"]), (2, 0))
        # Dumping every label cannot beat a short right answer.
        dump = self.prf(["alpha", "beta", "gamma", "delta", "waiter"] + ["j%d" % i for i in range(300)],
                        expected=[0, 1], max_items=2)
        short = self.prf(["alpha", "beta"], expected=[0, 1], max_items=2)
        self.assertLess(dump["f1"], 0.02)
        self.assertEqual(short["f1"], 1.0)

    def test_empty_cases(self):
        r = M.set_prf([], [])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 1.0, 1.0))
        r = M.set_prf(["x"], [])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (0.0, 1.0, 0.0))
        r = self.prf([])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (0.0, 0.0, 0.0))
        r = self.prf([], expected=[0])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (0.0, 0.0, 0.0))
        r = M.set_prf(None, None)
        self.assertEqual(r["f1"], 1.0)

    def test_unreadable_items_count_as_wrong(self):
        r = self.prf(["alpha", "", None, 3, {"x": 1}])
        self.assertEqual(r["hits"], 1)
        self.assertEqual(r["n_pred"], 5)          # every unreadable item is one wrong item
        self.assertEqual(r["precision"], 0.2)
        self.assertEqual(r["status"], ["hit", "wrong", "wrong", "wrong", "wrong"])

    def test_junk_does_not_shorten_a_list(self):
        """Audit: five unreadable items counted as one wrong item, five wrong
        labels as five. What as_list keeps as '' counts every time."""
        one = self.prf(["alpha"] + T.as_list([None]))
        five = self.prf(["alpha"] + T.as_list([None, {}, True, {"a": 1, "b": 2}, None]))
        labels = self.prf(["alpha", "v", "w", "x", "y", "z"])
        self.assertEqual((one["n_pred"], five["n_pred"], labels["n_pred"]), (2, 6, 6))
        self.assertEqual(five["precision"], labels["precision"])
        self.assertEqual(self.prf(["alpha", "x", "x"])["n_pred"], 2)      # the same wrong label twice: once

    def test_label_of_another_concept(self):
        r = self.prf(["alphabet", "bet", "gamma ray", "wait"])
        self.assertEqual((r["hits"], r["precision"]), (0, 0.0))

    def test_ready_keys(self):
        r = self.prf([["nope", "alpha"], {"beta"}, ("zzz",)])
        self.assertEqual(r["assigned"], [0, 1, None])

    def test_shared_form_between_concepts(self):
        full = [["x", "shared"], ["y", "shared"]]
        r = M.set_prf(["shared", "shared", "shared"], full)
        self.assertEqual((r["hits"], r["n_pred"], r["assigned"]), (2, 2, [0, 1, None]))

    def test_order_does_not_count(self):
        a = self.prf(["alpha", "beta", "gamma"], expected=[0, 1, 2])
        b = self.prf(["gamma", "alpha", "beta"], expected=[0, 1, 2])
        self.assertEqual((a["precision"], a["recall"]), (b["precision"], b["recall"]))

    def test_f1(self):
        self.assertEqual(M.f1(0.0, 0.0), 0.0)
        self.assertEqual(M.f1(1.0, 1.0), 1.0)
        self.assertAlmostEqual(M.f1(0.5, 1.0), 2 / 3.0)
        self.assertIsNone(M.f1(None, 1.0))


class Classes(unittest.TestCase):
    def test_correct(self):
        self.assertEqual(M.correct("a", "a"), 1.0)
        self.assertEqual(M.correct("b", "a"), 0.0)
        self.assertEqual(M.correct(None, "a"), 0.0)
        self.assertEqual(M.correct("none", "a"), 0.0)
        self.assertEqual(M.correct("a", "none"), 0.0)
        self.assertEqual(M.correct("none", "none"), 1.0)
        self.assertEqual(M.correct(None, None), 0.0)

    def test_accuracy(self):
        self.assertEqual(M.accuracy(["a", "b", "a", "a"], ["a", "b", "b", None]), 0.5)
        self.assertIsNone(M.accuracy([], []))
        with self.assertRaises(ValueError):
            M.accuracy(["a"], [])

    def test_report_by_hand(self):
        golds = ["e", "e", "e", "o", "o", "u"]
        preds = ["e", "e", "o", "o", None, "e"]
        r = M.class_report(golds, preds)
        self.assertAlmostEqual(r["accuracy"], 3 / 6.0)
        # e: tp 2, predicted 3, support 3 -> P 2/3, R 2/3, F 2/3
        # o: tp 1, predicted 2, support 2 -> P 1/2, R 1/2, F 1/2
        # u: tp 0, predicted 0, support 1 -> F 0
        self.assertAlmostEqual(r["per_class"]["e"]["f1"], 2 / 3.0)
        self.assertAlmostEqual(r["per_class"]["o"]["f1"], 0.5)
        self.assertEqual(r["per_class"]["u"]["f1"], 0.0)
        self.assertIsNone(r["per_class"]["u"]["precision"])
        self.assertAlmostEqual(r["macro_f1"], (2 / 3.0 + 0.5 + 0.0) / 3)
        self.assertEqual(r["unreadable"], 1)
        self.assertEqual(r["confusion"]["o"], {"o": 1, M.UNREADABLE: 1})
        self.assertEqual(r["confusion"]["u"], {"e": 1})

    def test_majority_class_does_not_win_macro_f1(self):
        golds = ["e"] * 8 + ["o", "u"]
        r = M.class_report(golds, ["e"] * 10)
        self.assertEqual(r["accuracy"], 0.8)
        self.assertAlmostEqual(r["macro_f1"], (2 * 0.8 / 1.8) / 3)

    def test_class_without_gold_is_left_out(self):
        r = M.class_report(["a", "a"], ["a", "b"], classes=["a", "b", "c"])
        self.assertIsNone(r["per_class"]["b"]["f1"])
        self.assertIsNone(r["per_class"]["c"]["f1"])
        self.assertAlmostEqual(r["macro_f1"], 2 / 3.0)

    def test_none_class_is_a_class(self):
        r = M.class_report(["none", "a"], ["none", None])
        self.assertEqual(r["per_class"]["none"]["f1"], 1.0)
        self.assertEqual(r["confusion"]["a"], {M.UNREADABLE: 1})

    def test_empty(self):
        r = M.class_report([], [])
        self.assertIsNone(r["accuracy"])
        self.assertIsNone(r["macro_f1"])


class Prose(unittest.TestCase):
    def test_chrf_by_hand(self):
        # 'abc' vs 'abd'. 1-grams: 2 of 3 match both ways. 2-grams: 'ab' of
        # {ab, bc} vs {ab, bd}: 1 of 2. 3-grams: 0 of 1. Orders 4-6 have no
        # n-gram and are left out. P = R = (2/3 + 1/2 + 0) / 3 = 7/18.
        self.assertAlmostEqual(M.chrf("abc", "abd"), 7 / 18.0)
        # 'ab' vs 'abc'. Order 1: P 1, R 2/3. Order 2: P 1, R 1/2. Order 3:
        # the hypothesis has none, left out. P = 1, R = 7/12.
        # The default is beta = 1, the plain harmonic mean: 14/19.
        self.assertEqual(M.CHRF_BETA, 1.0)
        self.assertAlmostEqual(M.chrf("ab", "abc"), 14 / 19.0)
        # The other way round precision is the short side: P 7/12, R 1. With
        # beta = 1 the two directions score the same, so length is not
        # rewarded.
        self.assertAlmostEqual(M.chrf("abc", "ab"), 14 / 19.0)
        # With beta = 2 (the usual chrF2) recall weighs four times as much:
        # F2 = 5 * 1 * (7/12) / (4 * 1 + 7/12) = 7/11 and, the other way,
        # 5 * (7/12) / (4 * 7/12 + 1) = 7/8.
        self.assertAlmostEqual(M.chrf("ab", "abc", beta=2.0), 7 / 11.0)
        self.assertAlmostEqual(M.chrf("abc", "ab", beta=2.0), 7 / 8.0)
        # Clipped counts: 'aa' vs 'a'. Order 1: match 1, P 1/2, R 1. Order 2
        # is left out. F1 = 2/3; F2 = 5 * 0.5 / (4 * 0.5 + 1) = 5/6.
        self.assertAlmostEqual(M.chrf("aa", "a"), 2 / 3.0)
        self.assertAlmostEqual(M.chrf("aa", "a", beta=2.0), 5 / 6.0)
        # n = 1 uses single characters only.
        self.assertAlmostEqual(M.chrf("abc", "abd", n=1), 2 / 3.0)

    def test_chrf_properties(self):
        s = "Observe, research, and interpret astronomical phenomena."
        self.assertAlmostEqual(M.chrf(s, s), 1.0)
        self.assertEqual(M.chrf("", ""), 1.0)
        self.assertEqual(M.chrf("", s), 0.0)
        self.assertEqual(M.chrf(s, ""), 0.0)
        self.assertEqual(M.chrf(None, s), 0.0)
        self.assertEqual(M.chrf("xyz", "abc"), 0.0)
        # Whitespace does not count; case and accents do.
        self.assertAlmostEqual(M.chrf("a b  c", "abc"), 1.0)
        # Case and accents are folded away, as for labels.
        self.assertEqual(M.chrf("ABC", "abc"), 1.0)
        self.assertEqual(M.chrf("tecnico", "técnico"), 1.0)
        # The same letters typed two ways are the same.
        self.assertAlmostEqual(M.chrf("técnico", "técnico"), 1.0)
        close = M.chrf("Observe and interpret astronomical phenomena.", s)
        far = M.chrf("Sell tickets at a cinema.", s)
        self.assertTrue(0.0 < far < close < 1.0)

    def test_token_f1(self):
        self.assertEqual(M.token_f1("a b c", "a b c"), 1.0)
        self.assertEqual(M.token_f1("A, b. C!", "a b c"), 1.0)
        self.assertEqual(M.token_f1("c b a", "a b c"), 1.0)          # a bag: order does not count
        self.assertAlmostEqual(M.token_f1("a b", "a b c d"), 2 * 1.0 * 0.5 / 1.5)
        self.assertAlmostEqual(M.token_f1("a a a", "a b"), 2 * (1 / 3.0) * 0.5 / (1 / 3.0 + 0.5))
        self.assertEqual(M.token_f1("x y", "a b"), 0.0)
        self.assertEqual(M.token_f1("", ""), 1.0)
        self.assertEqual(M.token_f1("", "a"), 0.0)
        self.assertEqual(M.token_f1("a", None), 0.0)
        self.assertEqual(M.token_f1("técnico de obra", "TECNICO DE OBRA"), 1.0)

    def test_rouge_l(self):
        self.assertEqual(M.rouge_l("a b c", "a b c"), 1.0)
        # LCS of 'a c b' and 'a b c' is 2 words of 3 each.
        self.assertAlmostEqual(M.rouge_l("a c b", "a b c"), 2 / 3.0)
        # LCS 'a c' : P 2/2, R 2/4.
        self.assertAlmostEqual(M.rouge_l("a c", "a b c d"), 2 * 1.0 * 0.5 / 1.5)
        self.assertEqual(M.rouge_l("x", "a b"), 0.0)
        self.assertEqual(M.rouge_l("", ""), 1.0)
        self.assertEqual(M.rouge_l("a", ""), 0.0)
        self.assertLess(M.rouge_l("c b a", "a b c"), M.token_f1("c b a", "a b c"))


class Aggregation(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(M.mean([1.0, 0.0, None, 0.5]), 0.5)
        self.assertIsNone(M.mean([]))
        self.assertIsNone(M.mean([None, None]))
        self.assertEqual(M.mean([True, False]), 0.5)
        self.assertEqual(M.mean(x for x in (1, 3)), 2.0)

    def test_macro_mean(self):
        groups = {"big": [1.0] * 100, "small": [0.0], "empty": [], "none": [None]}
        self.assertEqual(M.macro_mean(groups), 0.5)
        self.assertEqual(M.macro_mean({"a": 0.2, "b": [0.4, None], "c": None}), (0.2 + 0.4) / 2)
        self.assertIsNone(M.macro_mean({}))
        self.assertIsNone(M.macro_mean({"a": []}))

    def test_mean_by(self):
        out = M.mean_by([("b", 1.0), ("a", 0.0), ("a", 1.0), ("a", None), ("c", None)])
        self.assertEqual(list(out), ["a", "b", "c"])
        self.assertEqual(out["a"], {"mean": 0.5, "n": 2})
        self.assertEqual(out["c"], {"mean": None, "n": 0})

    def test_summarise(self):
        rows = [{"parsed": 1.0, "exact": 1.0, "isco@4": None, "note": "x"},
                {"parsed": 0.0, "exact": 0.0, "isco@4": 1.0, "items": [1]},
                {"parsed": True}]
        out = M.summarise(rows)
        self.assertEqual(list(out), ["exact", "isco@4", "parsed"])
        self.assertEqual(out["parsed"], {"mean": 2 / 3.0, "n": 3})
        self.assertEqual(out["isco@4"], {"mean": 1.0, "n": 1})

    def test_percentile(self):
        self.assertEqual(M.percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertEqual(M.percentile([1, 2, 3, 4, 5], 0.0), 1)
        self.assertEqual(M.percentile([1, 2, 3, 4, 5], 1.0), 5)
        self.assertAlmostEqual(M.percentile([0.0, 1.0], 0.25), 0.25)
        self.assertIsNone(M.percentile([], 0.5))
        self.assertEqual(M.percentile([7], 0.9), 7)


def fake_scores(n, salt, shift=0.0):
    """n made-up row scores in [0, 1], fixed by a hash (no random module)."""
    import hashlib
    out = []
    for i in range(n):
        h = int(hashlib.sha256(("%s:%d" % (salt, i)).encode()).hexdigest(), 16)
        out.append(min(1.0, max(0.0, (h % 1000) / 1000.0 + shift)))
    return out


class Bootstrap(unittest.TestCase):
    def test_deterministic(self):
        vals = fake_scores(300, "a")
        a = M.bootstrap_mean(vals, "seed-1", 200)
        b = M.bootstrap_mean(vals, "seed-1", 200)
        c = M.bootstrap_mean(vals, "seed-2", 200)
        self.assertEqual(a, b)
        self.assertNotEqual((a["lo"], a["hi"]), (c["lo"], c["hi"]))
        self.assertEqual(a["mean"], c["mean"])

    def test_pinned_stream(self):
        # The draw depends only on Random(seed).random(); these numbers must
        # be the same on every Python 3 (checked on 3.9).
        a = [0.0, 0.13, 0.5, 0.71, 1.0, 0.29, 0.88]
        b = [0.1, 0.33, 0.4, 0.91, 1.0, 0.59, 0.80]
        r = M.bootstrap_mean(a, "pin", 200)
        self.assertEqual((round(r["lo"], 9), round(r["hi"], 9)), (0.217071429, 0.776142857))
        r = M.bootstrap_paired(a, b, "pin", 200)
        self.assertEqual((round(r["lo"], 9), round(r["hi"], 9)), (-0.014357143, 0.185785714))
        self.assertEqual((r["p_better"], r["p_worse"]), (0.95, 0.05))

    def test_interval_contains_the_mean(self):
        vals = fake_scores(500, "b")
        r = M.bootstrap_mean(vals, "s", 400)
        self.assertEqual(r["n"], 500)
        self.assertAlmostEqual(r["mean"], sum(vals) / 500)
        self.assertLess(r["lo"], r["mean"])
        self.assertLess(r["mean"], r["hi"])
        # About two standard errors each side for a uniform variable.
        self.assertTrue(0.03 < r["hi"] - r["lo"] < 0.08, r)

    def test_none_and_empty(self):
        r = M.bootstrap_mean([None, 1.0, None, 0.0], "s", 50)
        self.assertEqual((r["n"], r["mean"]), (2, 0.5))
        self.assertEqual(M.bootstrap_mean([], "s"), {"mean": None, "lo": None, "hi": None, "n": 0})
        self.assertEqual(M.bootstrap_mean([None], "s")["n"], 0)
        r = M.bootstrap_mean([0.7], "s", 20)
        self.assertEqual((r["lo"], r["hi"]), (0.7, 0.7))

    def test_stratified(self):
        groups = {"big": [1.0] * 400, "small": [0.0, 1.0, 0.0, 1.0], "empty": [], "gone": [None]}
        r = M.bootstrap_stratified(groups, "s", 300)
        self.assertEqual((r["groups"], r["n"]), (2, 404))
        self.assertEqual(r["mean"], 0.75)           # the macro mean, not the row mean
        self.assertTrue(0.5 <= r["lo"] <= r["mean"] <= r["hi"] <= 1.0)
        self.assertEqual(M.bootstrap_stratified({}, "s")["mean"], None)
        self.assertEqual(r, M.bootstrap_stratified(groups, "s", 300))

    def test_paired_is_tighter_than_unpaired(self):
        base = fake_scores(800, "c")
        tuned = [min(1.0, x + 0.03) for x in base]
        r = M.bootstrap_paired(base, tuned, "s", 400)
        self.assertAlmostEqual(r["diff"], r["mean_b"] - r["mean_a"])
        self.assertGreater(r["lo"], 0.0)            # a small gain on the same rows is seen
        self.assertEqual(r["p_better"], 1.0)
        self.assertEqual(r["p_worse"], 0.0)
        unpaired = M.bootstrap_mean(tuned, "s", 400)
        self.assertLess(r["hi"] - r["lo"], (unpaired["hi"] - unpaired["lo"]) / 5)

    def test_paired_no_difference(self):
        a = fake_scores(400, "d")
        b = fake_scores(400, "e")
        r = M.bootstrap_paired(a, b, "s", 400)
        self.assertTrue(r["lo"] < 0.0 < r["hi"], r)
        same = M.bootstrap_paired(a, a, "s", 100)
        self.assertEqual((same["diff"], same["lo"], same["hi"], same["p_better"]), (0.0, 0.0, 0.0, 0.0))

    def test_paired_sign(self):
        r = M.bootstrap_paired([1.0] * 50, [0.0] * 50, "s", 50)
        self.assertEqual((r["diff"], r["lo"], r["hi"], r["p_worse"]), (-1.0, -1.0, -1.0, 1.0))

    def test_paired_drops_incomplete_pairs_and_checks_length(self):
        r = M.bootstrap_paired([1.0, None, 0.0, 1.0], [1.0, 1.0, None, 0.0], "s", 50)
        self.assertEqual(r["n"], 2)
        self.assertEqual(M.bootstrap_paired([], [], "s")["n"], 0)
        with self.assertRaises(ValueError):
            M.bootstrap_paired([1.0], [1.0, 0.0], "s")

    def test_paired_stratified(self):
        a = {"t1": fake_scores(200, "f"), "t2": fake_scores(20, "g"), "only_a": [1.0]}
        b = {"t1": [min(1.0, x + 0.05) for x in a["t1"]], "t2": list(a["t2"]), "only_b": [0.0]}
        r = M.bootstrap_paired_stratified(a, b, "s", 300)
        self.assertEqual((r["groups"], r["n"]), (2, 220))
        d1 = sum(y - x for x, y in zip(a["t1"], b["t1"])) / 200
        self.assertAlmostEqual(r["diff"], d1 / 2)   # t2 is unchanged and weighs the same
        self.assertGreater(r["lo"], 0.0)
        self.assertEqual(r, M.bootstrap_paired_stratified(a, b, "s", 300))
        self.assertEqual(M.bootstrap_paired_stratified({}, {}, "s")["groups"], 0)

    def test_speed(self):
        # ~10,000 rows x 1,000 resamples must be far below a minute.
        base = fake_scores(10000, "h")
        tuned = fake_scores(10000, "i", 0.01)
        t0 = time.time()
        M.bootstrap_paired(base, tuned, "speed", 1000)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 30.0, "paired bootstrap took %.1f s" % elapsed)



# ---------------------------------------------------------------------------
# Properties over the real data
# ---------------------------------------------------------------------------

def _gold_dir():
    from lib.paths import OUT
    return OUT / "gold"


# ---------------------------------------------------------------------------
# Rules added after the audit of the scorer (each test names what it pins)
# ---------------------------------------------------------------------------

class ChoosingTheAnswer(unittest.TestCase):
    """Audit: the first JSON value in an output was the answer, whatever its
    keys. A restated format, a '[1]' footnote or the quoted question scored
    a right answer as 0, often with parsed = 1."""
    KEYS = ("occupation", "isco")
    GOLD = '{"occupation": "sound operator", "isco": "3521"}'
    WANT = {"occupation": "sound operator", "isco": "3521"}
    PROMPT = ('Which occupation is described here? It works with sound.\n'
              'Answer with JSON only: {"occupation": "...", "isco": "..."}.')

    def read(self, output, prompt=None):
        return T.read_object(output, self.KEYS, prompt=prompt)[0]

    def test_json_before_the_answer_is_passed_over(self):
        for before in ('I will answer in the form {"key": "value"}.\n\n',
                       'The format is {"occupation": "...", "isco": "..."}. Answer: ',
                       'The answer must look like {"occupation": "<label>", "isco": "<code>"}.\n',
                       'According to ESCO [1], the answer is:\n', 'Sources: []\n',
                       'Thinking: the format is {"key": "value"}.\n\nFinal answer:\n',
                       'Draft: {"occupation": "audio engineer", "isco": "2149"}\nFinal: '):
            self.assertEqual(self.read(before + self.GOLD, self.PROMPT), self.WANT, before)
            self.assertEqual(self.read(before + self.GOLD), self.WANT, before)       # also without the prompt

    def test_the_question_quoted_before_the_answer_is_set_aside(self):
        for output in ("user\n" + self.PROMPT + "\nmodel\n" + self.GOLD,
                       "You asked: " + self.PROMPT + "\n\nMy answer:\n" + self.GOLD,
                       "> " + self.PROMPT.replace("\n", "   \n  ") + "\n" + self.GOLD):
            self.assertEqual(self.read(output, self.PROMPT), self.WANT, output)
        self.assertEqual(T.strip_prompt("x " + self.PROMPT + "\nmodel\n y", self.PROMPT).strip(), "y")
        self.assertEqual(T.strip_prompt("no copy here", self.PROMPT), "no copy here")
        self.assertEqual(T.strip_prompt("a q b", "q"), "a q b")                     # too short to look for

    def test_the_prompt_copied_out_is_no_answer(self):
        obj, _ = T.read_object(self.PROMPT, self.KEYS, prompt=self.PROMPT)
        self.assertIsNone(obj)
        # Its template alone is read as an object and names nothing.
        obj, _ = T.read_object('{"occupation": "...", "isco": "..."}', self.KEYS, prompt=self.PROMPT)
        self.assertEqual(obj, {"occupation": "...", "isco": "..."})

    def test_a_class_among_the_prompts_examples(self):
        prompt = 'Schema. JSON only: {"relation": "essential"}, {"relation": "optional"} or {"relation": "unrelated"}'
        classes = ("essential", "optional", "unrelated")

        def read(output):
            return T.read_class(output, "relation", classes, prompt=prompt)[0]
        self.assertEqual(read('{"relation": "essential"}'), "essential")               # one of the examples, chosen
        self.assertIsNone(read(prompt))                                                # the whole prompt copied
        self.assertIsNone(read(prompt.split(": ", 1)[1]))                              # the three examples copied
        self.assertEqual(read(prompt.split(": ", 1)[1] + '\nAnswer: {"relation": "optional"}'), "optional")
        self.assertEqual(read('The answer must be of the form {"relation": "..."}.\n\n{"relation": "essential"}'),
                         "essential")
        # The format line copied out, once or twice over, chooses nothing.
        self.assertIsNone(read(prompt.split(": ", 1)[1] + "\n" + prompt.split(": ", 1)[1]))

    def test_a_draft_among_the_prompts_examples(self):
        """Audit: where the prompt writes its three legal answers as JSON, a
        draft or a rejected alternative before the answer left no answer (150
        test rows of skill-relevance): every value was 'a copy of the prompt'.
        Now the last one is the answer, as everywhere else, unless the values
        are the prompt's examples in the prompt's own order."""
        prompt = 'Schema. JSON only: {"relation": "essential"}, {"relation": "optional"} or {"relation": "unrelated"}'
        classes = ("essential", "optional", "unrelated")

        def read(output):
            return T.read_class(output, "relation", classes, prompt=prompt)[0]
        for gold in classes:
            for wrong in classes:
                if wrong != gold:
                    self.assertEqual(read('Draft: {"relation": "%s"}\nFinal answer: {"relation": "%s"}'
                                          % (wrong, gold)), gold, (wrong, gold))
                    self.assertEqual(read('It could be {"relation": "%s"}, but ESCO lists it differently.\n'
                                          '```json\n{"relation": "%s"}\n```' % (wrong, gold)), gold)
        self.assertEqual(read('{"relation": "optional"} ... no: {"relation": "unrelated"}'), "unrelated")
        self.assertEqual(read('{"relation": "optional"}\n{"relation": "optional"}'), "optional")
        # A hedge is read like a draft: the last value, here as for any other prompt.
        self.assertEqual(read('It is {"relation": "essential"} or {"relation": "optional"}.'), "optional")

    def test_a_cut_off_repeat_gives_way_to_the_complete_answer(self):
        """Audit: 'the last JSON value wins' took a repeat cut off by the
        token limit over the complete answer in front of it; a model that
        repeats its answer up to the limit lost a third of the headline."""
        gold = '{"occupation": "sound operator", "isco": "3521"}'
        for cut in (12, 25, 40, len(gold) - 2):
            self.assertEqual(self.read(gold + "\n" + gold + "\n" + gold[:cut], self.PROMPT), self.WANT, cut)
            self.assertEqual(self.read(gold + "\n" + gold[:cut]), self.WANT, cut)
        # Alone, or after nothing but the format, the cut-off value is still the answer.
        self.assertEqual(self.read(gold[:30]), {"occupation": "sound operator"})
        self.assertEqual(self.read('The format is {"occupation": "...", "isco": "..."}.\n' + gold[:30], self.PROMPT),
                         {"occupation": "sound operator"})
        # The same for a class and for a bare list.
        self.assertEqual(T.read_class('{"relation": "optional"} {"relation": "optiona', "relation",
                                      ("essential", "optional"))[0], "optional")
        obj, _ = T.read_object('["baker", "pastry chef"]\n["baker", "past', ("occupations",), list_key="occupations")
        self.assertEqual(obj, {"occupations": ["baker", "pastry chef"]})
        self.assertEqual([cut for _, _, _, cut in T._values(gold + gold[:30])], [False, True])
        self.assertEqual([len(v) for v in T.json_values(gold + gold[:30])], [3, 3])       # the public shape

    def test_a_next_turn_without_its_markers_is_not_the_answer(self):
        """Audit: the gold answer followed by a made-up next turn whose
        markers the decode dropped scored 0.10 (1.00 with <end_of_turn>)."""
        gold = '{"occupation": "sound operator", "isco": "3521"}'
        other = 'Name the occupation.\nJSON: {"occupation": "..."}'
        tail = "\nuser\n" + other + '\nmodel\n{"occupation": "baker", "isco": "7512"}'
        self.assertEqual(self.read(gold + tail, self.PROMPT), self.WANT)
        self.assertEqual(T.strip_markers("An answer in prose." + tail), "An answer in prose.")
        # The prompt kept by the decode opens with 'user': that line is the prompt's, not a next turn.
        kept = "user\n" + self.PROMPT + "\nmodel\n" + gold
        self.assertEqual(self.read(kept, self.PROMPT), self.WANT)
        self.assertEqual(self.read(kept + tail, self.PROMPT), self.WANT)
        # A line 'user' with no 'model' line behind it, or the word inside a line, is text.
        for text in ("The system has one\nuser\nat a time.", "user\nmodel", "a user\nmodel\nb"):
            self.assertEqual(T.strip_markers(text), text)

    def test_one_key_under_another_name(self):
        """Audit: '{"answer": "b"}' scored 0 where a bare 'b' scored 1, in six
        tasks; two tasks already read it."""
        classes = ("essential", "optional", "unrelated")
        self.assertEqual(T.read_class('{"answer": "optional"}', "relation", classes)[0], "optional")
        self.assertEqual(T.read_class('```json\n{"label": "Essential."}\n```', "relation", classes)[0], "essential")
        self.assertIsNone(T.read_class('{"key": "value"}', "relation", classes)[0])
        self.assertIsNone(T.read_class('{"a": "optional", "b": 1}', "relation", classes)[0])        # two keys
        self.assertIsNone(T.read_class('{"a": "optional"} {"b": "essential"}', "relation", classes)[0])
        obj, _ = T.read_object('{"answer": ["baker", "pastry chef"]}', ("occupations",), list_key="occupations")
        self.assertEqual(obj, {"occupations": ["baker", "pastry chef"]})
        obj, _ = T.read_object('{"answer": []}', ("occupations",), list_key="occupations")
        self.assertIsNone(obj)
        obj, _ = T.read_object('{"answer": ["baker"]}', ("occupations",))                           # no list asked
        self.assertIsNone(obj)
        self.assertEqual(T.lone_value([({"a": 1}, "clean", False)]), 1)
        self.assertIsNone(T.lone_value([({"a": 1, "b": 2}, "clean", False)]))
        self.assertIsNone(T.lone_value([]))

    def test_a_bare_list_does_not_hide_an_object(self):
        gold = '{"occupations": ["baker", "pastry chef"]}'
        obj, _ = T.read_object("See [1].\n" + gold, ("occupations",), list_key="occupations")
        self.assertEqual(obj, {"occupations": ["baker", "pastry chef"]})
        obj, _ = T.read_object('See [1]. ["baker", "pastry chef"]', ("occupations",), list_key="occupations")
        self.assertEqual(obj, {"occupations": ["baker", "pastry chef"]})

    def test_json_values_in_order(self):
        found = T.json_values('a {"x": 1} b ```json\n{"y": 2}\n``` c [3] d {"z": ')
        # The last one was cut off by the end of the text and is closed where it stands.
        self.assertEqual([(v, fenced) for v, _, fenced in found],
                         [({"x": 1}, False), ({"y": 2}, True), ([3], False), ({"z": None}, False)])
        self.assertEqual([status for _, status, _ in found], ["extracted", "fenced", "extracted", "repaired"])
        self.assertEqual(T.json_values('{"x": 1}'), [({"x": 1}, "clean", False)])
        self.assertEqual(T.json_values("no json"), [])
        self.assertEqual(T.json_values(None), [])

    def test_single_quotes_are_still_refused(self):
        self.assertIsNone(self.read("{'occupation': 'sound operator', 'isco': '3521'}", self.PROMPT))


class DegenerateOutputs(unittest.TestCase):
    """Audit: one degenerate output of 200 KB took from 5 s to over 100 s to
    score (three quadratic paths and a scan of 65 failed starts over the
    whole text). Every reader is now linear in what it reads, and reads at
    most 20,000 characters of one output."""
    SIZE = 200000
    PATTERNS = ("[1,", "{", "<think>", "<|channel>thought", "a/", "[[", '{"a":', "```json\n{", "[a", '{"',
                "</think>", "user\n", "(", "word ")

    def test_every_reader_is_fast_on_200_kb(self):
        prompt = 'Name it. JSON only: {"occupation": "...", "isco": "..."}'
        for pattern in self.PATTERNS:
            text = pattern * (self.SIZE // len(pattern))
            start = time.time()
            T.json_values(text, prompt)
            T.read_object(text, ("occupation", "isco"), prompt=prompt)
            T.read_class(text, "relation", ("essential", "optional"), prompt=prompt)
            T.clean_prose(text, prompt)
            T.readings(text, "es")
            T.gender_split(text, "es")
            M.label_credit(text, {"pref": ["a b"], "alt": []}, "es")
            M.prose_scores(text, "A reference text of a few words.", "en", ["Another text."], prompt, "reference")
            self.assertLess(time.time() - start, 4.0, pattern)       # measured: under 0.5 s each

    def test_the_end_of_a_long_output_is_what_is_read(self):
        gold = '{"occupation": "sound operator", "isco": "3521"}'
        self.assertEqual(T.read_object("x " * 30000 + gold, ("occupation",))[0]["isco"], "3521")
        self.assertEqual(len(T.clean_prose("word " * 30000)), 20000 - 1)
        self.assertEqual(T.json_values("[1," * 5000), [])                       # too deep to be an answer
        self.assertEqual(T.gender_split("a/" * 200), ["a/" * 200])              # no label: never split

    def test_thinking_blocks_as_before(self):
        self.assertEqual(T.strip_markers("<think>a</think>X<think>b</think>Y"), "X Y")
        self.assertEqual(T.strip_markers("scratch</think>answer"), "answer")
        self.assertEqual(T.strip_markers("answer<think>cut off"), "answer")
        self.assertEqual(T.strip_markers("<THINK>a</Think>X"), "X")
        self.assertEqual(T.strip_markers("<|channel>thought\nhm<channel|>X"), "X")
        self.assertEqual(T.strip_markers("<think>a</think>X</think>Y"), "Y")


class Glosses(unittest.TestCase):
    def test_a_class_with_a_remark_in_brackets(self):
        """Audit: '{"relation": "essential (normally required)"}' was unparsed."""
        classes = ("essential", "optional", "unrelated")
        self.assertEqual(T.as_class("essential (normally required)", classes), "essential")
        self.assertEqual(T.as_class("Optional [needed in some jobs].", classes), "optional")
        self.assertIsNone(T.as_class("essential (or optional)", classes))            # names two
        self.assertIsNone(T.as_class("it is essential (I think)", classes))          # a sentence
        self.assertEqual(T.as_class("b (a theatre technician)", "abcd"), "b")
        self.assertEqual(T.as_class("(A)", "abcd"), "a")

    def test_a_class_written_twice_with_a_separator(self):
        """Audit: "6. Bachelor's Degree" and 'Job Zone 4: Considerable Preparation Needed' were unread."""
        classes = ("1", "10", "4", "5")
        words = {"considerable preparation": "4", "job zone 4": "4", "extensive preparation": "5"}
        for value in ("Job Zone 4: Considerable Preparation", "4 - considerable preparation", "4) Considerable "
                      "preparation.", "4 = Considerable Preparation", "Considerable Preparation, Job Zone 4",
                      "4 – Considerable Preparation", "4.0", " 4.00 ", "4. Considerable preparation"):
            self.assertEqual(T.as_class(value, classes, words), "4", value)
        for value in ("4: Extensive Preparation", "4 - 5", "4, 5", "Job Zone 4: 5", "4: it depends", "4.5", "6.0",
                      "4: " + "x" * 300, "-" * 20000):
            self.assertIsNone(T.as_class(value, classes, words), value[:40])
        self.assertEqual(T.as_class("1.0", classes), "1")                            # not "10"
        self.assertIsNone(T.as_class("a, b", "abcd"))

    def test_a_code_followed_by_its_title(self):
        """Audit: "3521 - Técnicos de radiodifusión" scored isco_depth 0."""
        self.assertEqual(T.norm_isco("3521 - Técnicos de radiodifusión y grabación audiovisual"), "3521")
        self.assertEqual(T.norm_isco("ISCO-08 3521: Broadcasting technicians"), "3521")
        self.assertEqual(T.norm_isco("2142 (Civil engineers)"), "2142")
        self.assertEqual(T.norm_isco("2 1 4 2"), "2142")
        self.assertIsNone(T.norm_isco("2142.5"))
        self.assertIsNone(T.norm_isco("21425 engineers"))
        self.assertIsNone(T.norm_isco("engineers 2142"))
        self.assertEqual(T.norm_soc("31-9097.00 Phlebotomists"), "31909700")
        self.assertEqual(T.norm_soc("29-1141.00 - Registered Nurses"), "29114100")
        self.assertEqual(T.norm_soc("29-1141 (Registered Nurses)"), "29114100")
        self.assertIsNone(T.norm_soc("Registered Nurses"))

    def test_an_article_or_the_source_around_a_label(self):
        """Audit: 'el <gold>', 'the <gold>' and '<gold> (ESCO)' scored 0."""
        forms = T.accept_forms(["sound operator"], "en")
        for value in ("the sound operator", "Sound operator (ESCO)", "a sound operator [ISCO-08 3521]"):
            self.assertTrue(T.matches_forms(value, forms, "en"), value)
        self.assertTrue(T.matches_forms("el operador de sonido", T.accept_forms(["operador de sonido"], "es"), "es"))
        self.assertTrue(T.matches_forms("o operador de som", T.accept_forms(["operador de som"], "pt"), "pt"))
        self.assertFalse(T.matches_forms("the sound operator", forms))               # no language, no article
        self.assertFalse(T.matches_forms("sound operator (film)", forms, "en"))      # not a source: part of the label
        self.assertFalse(T.matches_forms("el sound operator", forms, "en"))          # another language's article


class LooseKeys(unittest.TestCase):
    """Audit: outside English a label had to be the source's exact string; a
    plural, an article or an American spelling apart scored 0."""

    def test_same_label(self):
        same = (
            ("es", "iniciar el contacto con los vendedores", "iniciar el contacto con vendedores"),
            ("es", "gestión del personal", "gestión de personal"),
            ("es", "tramitar solicitudes", "tramitar solicitud"),
            ("es", "luces de escena", "luz de escena"),
            ("en", "ensure finished product meet requirements", "ensure finished products meet requirements"),
            ("en", "cultural centre director", "cultural center director"),
            ("en", "analyse software specifications", "analyze software specifications"),
            ("en", "design for organisational complexity", "design for organizational complexity"),
            ("en", "respond to enquiries", "respond to inquiries"),
            ("en", "colour technician", "color technicians"),
            ("en", "modelling tools", "modeling tool"),
            ("en", "the paediatric nurse", "pediatric nurse"),
            ("pt", "operações de equipa", "operação de equipe"),
            ("pt", "limpar as instalações do parque de campismo", "limpar instalações de parque de campismo"),
            ("pt", "níveis de controlo", "nível de controle"),
            # Audit: the spelling tables were read before the plural was folded, so the plural of
            # a table word had another key than its singular, and than the other country's plural.
            ("pt", "receção", "receções"), ("pt", "desportivos", "esportivos"), ("pt", "controlos", "controles"),
            ("pt", "secção", "secções"), ("pt", "organizações desportivas", "organizações esportiva"),
            ("pt", "camiões", "caminhões"), ("pt", "loja têxtil", "lojas têxteis"), ("pt", "país", "países"),
            ("pt", "planear atividades", "planejar atividades"), ("pt", "registar dados", "registrar dados"),
            ("pt", "hotel", "hotéis"),
            ("es", "país", "países"),
            ("en", "calibre", "calibres"), ("en", "defence", "defences"), ("en", "plough", "plows"),
            ("en", "storey", "storeys"), ("en", "judgement", "judgments"), ("en", "kerb", "kerbs"),
            ("en", "draught", "draughts"),
        )
        for lang, a, b in same:
            self.assertEqual(T.loose_key(a, lang), T.loose_key(b, lang), (a, b))

    def test_other_label(self):
        other = (
            ("en", "translate from English", "translate into English"),
            ("en", "sound operator", "operator sound"),
            ("en", "sound operator", "sound designer"),
            ("es", "director de ventas", "directora de ventas"),
            ("es", "tramitar solicitudes", "tramitar solicitudes de pasaportes"),
            ("pt", "engenheiro do ambiente", "engenheiro ambiental"),
        )
        for lang, a, b in other:
            self.assertNotEqual(T.loose_key(a, lang), T.loose_key(b, lang), (a, b))
        self.assertEqual(T.loose_key("The Sounds", None), "the sounds")              # no language: the fold only

    def test_any_word_order_for_inverted_titles(self):
        self.assertEqual(T.loose_key("Packers and Packagers, Hand", "en", bag=True),
                         T.loose_key("hand packer and packager", "en", bag=True))
        self.assertNotEqual(T.loose_key("Packers and Packagers, Hand", "en"),
                            T.loose_key("hand packer and packager", "en"))

    def test_content_words(self):
        self.assertEqual(T.soft_words("tramitar las solicitudes de pasaportes", "es"),
                         frozenset(["tramitar", "solicitud", "pasaport"]))
        self.assertEqual(T.soft_words("of the", "en"), frozenset(["of"]))            # nothing else: the words stay
        self.assertEqual(T.content_words("of the", "en"), frozenset())
        self.assertEqual(T.soft_words(None, "en"), frozenset())

    def test_gender_twin(self):
        self.assertTrue(T.gender_twin("mediador de seguros", "mediadora de seguros"))
        self.assertTrue(T.gender_twin("tapicero de aeronaves", "tapicera de aeronaves"))
        self.assertFalse(T.gender_twin("mediador de seguros", "mediador de seguros"))
        self.assertFalse(T.gender_twin("director de ventas", "directora comercial"))
        self.assertFalse(T.gender_twin("mediador de seguros", None))


class LabelCredit(unittest.TestCase):
    def target(self, pref, others=(), lang="es"):
        forms = T.accept_forms(pref, lang)
        return {"pref": forms, "alt": sorted(set(T.accept_forms(list(others), lang)) - set(forms))}

    def test_exact_concept_soft(self):
        t = self.target("iniciar el contacto con los vendedores", ["contactar con los vendedores"])
        credit = lambda value, **kw: M.label_credit(value, t, "es", **kw)             # noqa: E731
        self.assertEqual(credit("Iniciar el contacto con los vendedores"), (1.0, 1.0, 1.0))
        self.assertEqual(credit("contactar con los vendedores"), (0.0, 1.0, 1.0))
        # Audit: 'iniciar el contacto con vendedores' against '... con los vendedores' scored 0.
        self.assertEqual(credit("iniciar el contacto con vendedores"), (0.0, 1.0, 1.0))
        # Other words for it: half the words in common is half the soft credit.
        exact, concept, soft = credit("contactar vendedores nuevos")
        self.assertEqual((exact, concept), (0.0, 0.0))
        self.assertAlmostEqual(soft, 2 * 2 / (3 + 2.0))
        self.assertEqual(credit("gestionar almacenes"), (0.0, 0.0, 0.0))
        self.assertEqual(credit(""), (0.0, 0.0, 0.0))
        self.assertEqual(credit(None), (0.0, 0.0, 0.0))
        self.assertEqual(M.label_credit("x", None, "es"), (None, None, None))

    def test_audited_rows(self):
        cases = (
            # A pair is compared one gender at a time, so it earns what either half earns (it was 8/9,
            # the two gendered words counted on both sides).
            ("es", "enfermero responsable de cuidados generales/enfermera responsable de cuidados generales",
             "enfermero de cuidados generales/enfermera de cuidados generales", 6 / 7.0),
            ("es", "enfermero responsable de cuidados generales/enfermera responsable de cuidados generales",
             "enfermera de cuidados generales", 6 / 7.0),
            ("es", "tramitar solicitudes", "tramitar solicitudes de pasaportes", 0.8),
            ("es", "Ruby (programación informática)", "Ruby", 0.5),
            ("pt", "Engenheiro ambiental/Engenheira ambiental", "Engenheiro do ambiente/Engenheira do ambiente", 0.5),
        )
        for lang, gold, value, want in cases:
            exact, concept, soft = M.label_credit(value, self.target(gold, lang=lang), lang)
            self.assertEqual((exact, concept), (0.0, 0.0), value)
            self.assertAlmostEqual(soft, want, places=6, msg=value)

    def test_the_preferred_label_of_another_concept_earns_no_overlap(self):
        """Audit: the lenient reading paid for the preferred label of a
        DIFFERENT occupation of the same family ('landscape designer' for
        'landscape gardener' 0.5, 'Geólogo/Geóloga' for 'Geólogo de exploração'
        0.67), in half the title rows. A target now lists those labels
        ('other', loose keys, one gender at a time) and a value that has one
        among its readings earns no word overlap."""
        t = dict(self.target("landscape gardener", ["garden landscaper"], "en"),
                 other=["landscape designer", "landscape architect"])
        credit = lambda value: M.label_credit(value, t, "en")                         # noqa: E731
        self.assertEqual(credit("landscape designer"), (0.0, 0.0, 0.0))
        self.assertEqual(credit("Landscape Designers"), (0.0, 0.0, 0.0))              # its plural is the same key
        self.assertEqual(credit("the landscape architect (ESCO)"), (0.0, 0.0, 0.0))
        self.assertEqual(credit("landscape worker")[2], 0.5)                          # no ESCO label: other words
        self.assertEqual(credit("garden landscaper"), (0.0, 1.0, 1.0))
        self.assertEqual(credit("landscape gardener"), (1.0, 1.0, 1.0))
        pt = dict(self.target("Geólogo de exploração/Geóloga de exploração", lang="pt"), other=["geologo", "geologa"])
        for value in ("Geólogo/Geóloga", "geóloga", "Geólogo", "o geólogo"):
            self.assertEqual(M.label_credit(value, pt, "pt"), (0.0, 0.0, 0.0), value)
        self.assertGreater(M.label_credit("geólogo de minas", pt, "pt")[2], 0.3)
        # Audit: a pair written out shared its gendered head word twice with every pair of that head.
        prof = self.target("profesor universitario de arquitectura/profesora universitaria de arquitectura")
        for value in ("profesor de equitación/profesora de equitación", "profesor/profesora de equitación",
                      "profesor de equitación"):
            self.assertAlmostEqual(M.label_credit(value, prof, "es")[2], 2 * 1 / (2 + 3.0), msg=value)
        self.assertEqual(T.readings("profesor/profesora de equitación", "es", single=True),
                         ["profesor de equitacion", "profesora de equitacion"])
        self.assertEqual(T.readings("sound operator", "en", single=True), ["sound operator"])
        self.assertEqual(M.other_keys(t), frozenset(["landscape designer", "landscape architect"]))
        self.assertEqual(M.other_keys({"pref": []}), frozenset())
        self.assertEqual(M.other_keys(None), frozenset())
        # O*NET titles are compared in any word order: so are their 'other' keys.
        us = dict(self.target("Packers and Packagers, Hand", lang="en"),
                  other=[T.loose_key("Machine Feeders and Offbearers", "en", bag=True)])
        self.assertEqual(M.label_credit("machine feeder and offbearer", us, "en", bag=True)[2], 0.0)

    def test_word_sets_for_a_list_item(self):
        """Audit: the input copied into a list earned word overlap through a
        word that is a content word in another language's field ('Chef de
        cozinha' in the English field against 'chef de cuisine')."""
        self.assertEqual(M.word_sets("chef de cuisine", "en"), [frozenset(["chef", "de", "cuisine"])])
        self.assertEqual(M.word_sets("Chef de cozinha", "en", given="Chef de cozinha"), [])
        self.assertEqual(M.word_sets("chefs de cozinha", "pt", given="Chef de cozinha"), [])
        self.assertEqual(M.word_sets("mediadora de seguros", "es", given="mediador de seguros"), [])
        self.assertEqual(len(M.word_sets("chef pasteleiro", "pt", given="Chef de cozinha")), 1)
        self.assertEqual(M.word_sets("head chef", "en", other=frozenset(["head chef"])), [])
        self.assertEqual(M.word_sets("chef/chefa principal", "pt", other=frozenset(["chefa principal"])), [])
        self.assertEqual(len(M.word_sets("head chef", "en", other=frozenset(["sous chef"]))), 1)

    def test_two_occupations_in_one_field(self):
        """Audit: 'comprador de TIC/compradora pública independiente' got full
        credit for 'comprador público independiente/compradora pública
        independiente': a model's value was split wherever the first words
        of the two sides were a gender pair, so one field held two guesses."""
        t = self.target("comprador público independiente/compradora pública independiente")
        self.assertEqual(M.label_credit("comprador de TIC/compradora pública independiente", t, "es")[:2], (0.0, 0.0))
        self.assertEqual(M.label_credit("gerente de ventas/compradora pública independiente", t, "es")[:2], (0.0, 0.0))
        for value in ("comprador público independiente/compradora pública independiente",
                      "compradora pública independiente / comprador público independiente",
                      "compradora pública independiente", "comprador/a público/a independiente",
                      "comprador público independiente o compradora pública independiente"):
            self.assertEqual(M.label_credit(value, t, "es")[:2], (1.0, 1.0), value)
        self.assertEqual(T.readings("comprador de TIC/compradora pública independiente", "es"),
                         ["comprador de tic compradora publica independiente"])
        # A source label keeps the loose split: ESCO's two sides often differ by a slip.
        slip = "director de protección del medio ambiente/directora de protección del medioambiente"
        self.assertEqual(len(T.gender_split(slip)), 2)
        self.assertEqual(len(T.gender_split(slip, strict=True)), 1)
        self.assertEqual(len(T.gender_split("director técnico/directora técnica", strict=True)), 2)
        self.assertEqual(len(T.gender_split("director técnico/directora técnica adjunta", strict=True)), 2)

    def test_copying_the_input_earns_nothing(self):
        """Audit: the input title in the other gender, or as a
        'masculine/feminine' pair, earned full concept credit. The echo, its
        plural and its other gender earn alternative-label credit never, and
        word overlap only for a word the input did not give."""
        t = self.target("corredor de seguros/corredora de seguros",
                        ["mediadora de seguros", "mediadores de seguros", "agente de seguros"])
        given = "mediador de seguros"
        credit = lambda value: M.label_credit(value, t, "es", given=given)            # noqa: E731
        for value in ("mediador de seguros", "mediadora de seguros", "mediadores de seguros",
                      "mediador de seguros/mediadora de seguros", "mediadora de seguros / mediador de seguros"):
            self.assertEqual(credit(value), (0.0, 0.0, 0.0), value)
        self.assertEqual(credit("agente de seguros"), (0.0, 1.0, 1.0))                # another label: knowledge
        self.assertEqual(credit("corredora de seguros"), (1.0, 1.0, 1.0))
        exact, concept, soft = credit("corredor de seguros y reaseguros")
        self.assertEqual((exact, concept), (0.0, 0.0))
        self.assertAlmostEqual(soft, 2 * 2 / (3 + 2.0))                               # 'corredor' is new
        self.assertEqual(credit("asesor de seguros")[2], 0.0)                         # shares only 'seguros'
        # Without the input given, the same values are labels like any other.
        self.assertEqual(M.label_credit("mediadora de seguros", t, "es"), (0.0, 1.0, 1.0))
        # A preferred label is right however it was reached.
        near = self.target("data analyst", lang="en")
        self.assertEqual(M.label_credit("data analysts", near, "en", given="data analysts"), (0.0, 1.0, 1.0))

    def test_overlap(self):
        a, b = frozenset(["weld", "metal"]), frozenset(["weld", "metal", "part"])
        self.assertAlmostEqual(M.overlap(a, b), 0.8)
        self.assertEqual(M.overlap(a, frozenset(["bake"])), 0.0)
        self.assertEqual(M.overlap(a, b, frozenset(["weld", "metal"])), 0.0)
        self.assertEqual(M.overlap(frozenset(["asesor", "seguro"]), frozenset(["asesor", "seguro"]),
                                   frozenset(["asesora", "seguro"])), 0.0)            # the other gender is given too
        self.assertEqual(M.overlap(frozenset(), b), 0.0)


class CappedRecallAndSoftLists(unittest.TestCase):
    FULL = [["weld metal"], ["read blueprints"], ["grind surfaces"], ["operate crane"], ["use measuring tools"]]

    def test_any_right_items_up_to_the_cap_are_a_complete_answer(self):
        """Audit: recall was against the capped gold answer, so a model that
        knew every link but not the hidden count topped out at F1 0.85."""
        r = M.set_prf(["operate crane", "use measuring tools", "weld metal"], self.FULL, expected=[0, 1, 2],
                      max_items=3, recall_cap=3, lang="en")
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(r["recall_asked"], 1 / 3.0)
        r = M.set_prf(["operate crane"], self.FULL, expected=[0, 1, 2], max_items=3, recall_cap=3, lang="en")
        self.assertAlmostEqual(r["recall"], 1 / 3.0)
        # Without the cap, recall is against the expected items, as before.
        r = M.set_prf(["operate crane"], self.FULL, expected=[0, 1, 2], lang="en")
        self.assertEqual((r["recall"], r["recall_asked"]), (0.0, 0.0))
        # A gold answer shorter than the cap bounds the denominator.
        r = M.set_prf(["weld metal", "operate crane"], self.FULL, expected=[0, 1], max_items=3, recall_cap=3, lang="en")
        self.assertEqual((r["recall"], r["n_expected"]), (1.0, 2))
        # Items over the limit still count as wrong.
        r = M.set_prf([x[0] for x in self.FULL], self.FULL, expected=[0, 1, 2], max_items=3, recall_cap=3, lang="en")
        self.assertEqual((r["hits"], r["n_pred"], r["n_over"]), (3, 5, 2))
        self.assertEqual(r["status"], ["hit", "hit", "hit", "over", "over"])

    def test_loose_matching_in_a_list(self):
        items = ["weld the metals", "read blueprint"]
        self.assertEqual(M.set_prf(items, self.FULL, lang="en")["hits"], 0)
        found = M.set_prf(items, self.FULL, lang="en", loose=True)
        self.assertEqual((found["hits"], found["assigned"]), (2, [0, 1]))

    def soft(self, items, **kw):
        found = M.set_prf(items, self.FULL, max_items=kw.pop("max_items", None), lang="en", loose=True)
        words = [[T.soft_words(f, "en") for f in forms] for forms in self.FULL]
        return found, M.soft_prf(found, [M.word_sets(x, "en") for x in items], words, **kw)

    def test_soft_credit_is_one_to_one_and_above_a_minimum(self):
        found, soft = self.soft(["weld metal parts", "operate a tower crane"])
        self.assertEqual(found["hits"], 0)
        self.assertAlmostEqual(soft["credit"], 0.8 + 0.8)
        self.assertAlmostEqual(soft["precision"], 0.8)
        self.assertAlmostEqual(soft["recall"], 1.6 / 5)
        # Half the words by chance is nothing: 'operate machines' against 'operate crane'.
        self.assertEqual(self.soft(["operate machines"])[1]["credit"], 0.0)
        # One vague phrase is credited against one concept only, and a strict hit stays 1.0.
        found, soft = self.soft(["weld metal", "weld metal sheets", "weld metal plates"])
        self.assertEqual(found["hits"], 1)
        self.assertAlmostEqual(soft["credit"], 1.0)                 # 'weld metal' is taken: nothing left to pair with
        # Items over the limit earn nothing: dumping labels cannot win.
        many = ["bake bread %d" % i for i in range(5)] + ["weld metal parts"]
        self.assertEqual(self.soft(many, max_items=3)[1]["credit"], 0.0)
        # Words of the row's input do not count.
        self.assertEqual(self.soft(["weld metal parts"], given=frozenset(["weld", "metal"]))[1]["credit"], 0.0)
        # Never below the strict score; empty against empty is 1.0.
        found, soft = self.soft(["weld metal", "bake bread"])
        self.assertEqual(soft["precision"], found["precision"])
        empty = M.set_prf([], [])
        self.assertEqual(M.soft_prf(empty, [], [])["f1"], 1.0)


class ContrastiveProse(unittest.TestCase):
    """Audit: with plain chrF a knowledge-free text scored 0.29 to 0.35,
    above correct answers in other words; a longer text scored higher; an
    answer in capitals scored 0."""
    REF = "Bakers make bread, rolls and pastries. They mix dough, shape it and bake it in ovens."
    OTHERS = ["Welders join metal parts with heat. They read drawings and check the joints they make.",
              "Nurses care for patients. They give medicines, watch symptoms and keep records.",
              "Drivers move goods by road. They load the vehicle, plan the route and keep a log."]

    def test_the_reference_is_one_and_a_text_about_something_else_is_zero(self):
        self.assertEqual(M.chrf_contrast(self.REF, self.REF, self.OTHERS), 1.0)
        self.assertEqual(M.chrf_contrast(self.REF.upper(), self.REF, self.OTHERS), 1.0)
        self.assertLess(M.chrf_contrast(self.OTHERS[0], self.REF, self.OTHERS[1:]), 0.05)
        self.assertEqual(M.chrf_contrast("", self.REF, self.OTHERS), 0.0)
        generic = "They plan, organise and carry out the tasks of their occupation and keep records."
        self.assertLess(M.chrf_contrast(generic, self.REF, self.OTHERS), 0.05)

    def test_a_right_answer_in_other_words_is_above_the_floor(self):
        own = "A baker mixes dough and bakes bread and pastries in an oven."
        self.assertGreater(M.chrf_contrast(own, self.REF, self.OTHERS), 0.25)

    def test_padding_does_not_pay(self):
        padded = self.REF + " " + " ".join(self.OTHERS)
        half = self.REF[:len(self.REF) // 2]
        self.assertLess(M.chrf_contrast(padded, self.REF, self.OTHERS),
                        M.chrf_contrast(half, self.REF, self.OTHERS))
        self.assertLess(M.chrf(padded, self.REF), M.chrf(half, self.REF))            # beta = 1
        self.assertGreater(M.chrf(padded, self.REF, beta=2.0), M.chrf(half, self.REF, beta=2.0))   # why not beta = 2

    def test_without_distractors_it_is_chrf(self):
        text = "Bakers make bread."
        self.assertEqual(M.chrf_contrast(text, self.REF, None), M.chrf(text, self.REF))
        self.assertEqual(M.chrf_contrast(text, self.REF, []), M.chrf(text, self.REF))

    def test_the_title_is_not_part_of_the_comparison(self):
        """The description repeats its title, so a bare title overlapped with
        the reference and with no distractor."""
        self.assertEqual(M.without_given("Bakers make bread", "baker", "en"), "make bread")
        self.assertEqual(M.without_given("Bakers", "baker", "en"), "Bakers")
        self.assertEqual(M.without_given("Bakers, the", "baker", "en", may_be_empty=True), "")
        self.assertEqual(M.without_given("Los panaderos y panaderas hacen pan", "panadero/panadera", "es"),
                         "Los y hacen pan")
        for echo in ("baker", "Bakers", "The baker."):
            s = M.prose_scores(echo, self.REF, "en", self.OTHERS, given="baker")
            self.assertEqual((s["chrf_contrast"], s["parsed"]), (0.0, 1.0), echo)
            self.assertGreater(s["chrf"], 0.0)                     # the plain overlap is still reported
        s = M.prose_scores(self.REF, self.REF, "en", self.OTHERS, given="baker")
        self.assertEqual((s["chrf_contrast"], s["chrf"], s["format_clean"]), (1.0, 1.0, 1.0))

    def test_the_question_copied_out_is_not_the_answer(self):
        prompt = "Occupation: baker\nWrite the description of this occupation in two to four sentences."
        s = M.prose_scores(prompt, self.REF, "en", self.OTHERS, prompt=prompt, given="baker")
        self.assertEqual((s["chrf_contrast"], s["chrf"], s["parsed"]), (0.0, 0.0, 0.0))
        s = M.prose_scores("user\n" + prompt + "\nmodel\n" + self.REF, self.REF, "en", self.OTHERS, prompt=prompt)
        self.assertEqual(s["chrf_contrast"], 1.0)


class ClusterBootstrap(unittest.TestCase):
    """Audit: intervals resampled rows as if independent; the rows are
    clustered (one occupation in three languages and up to ten tasks)."""

    def clustered(self, per_cluster):
        """40 clusters; in half of them every row is right, in the others wrong."""
        return [("c%d" % c, 1.0 if c % 2 else 0.0) for c in range(40) for _ in range(per_cluster)]

    def test_clustered_rows_give_a_wider_interval_than_rows(self):
        rows = self.clustered(10)
        by_cluster = M.bootstrap_clusters({"t": rows}, "s", 400)
        by_row = M.bootstrap_mean([v for _, v in rows], "s", 400)
        self.assertEqual((by_cluster["mean"], by_cluster["n"], by_cluster["clusters"]), (0.5, 400, 40))
        wide, narrow = by_cluster["hi"] - by_cluster["lo"], by_row["hi"] - by_row["lo"]
        self.assertGreater(wide, 2.5 * narrow)                     # sqrt(10) = 3.2 in theory
        self.assertAlmostEqual(by_cluster["se"], 0.5 / 40 ** 0.5, delta=0.015)

    def test_independent_rows_give_the_same_interval(self):
        rows = [("row%d" % i, 1.0 if (i * 7919) % 10 < 3 else 0.0) for i in range(400)]
        by_cluster = M.bootstrap_clusters({"t": rows}, "s", 400)
        by_row = M.bootstrap_mean([v for _, v in rows], "s", 400)
        ratio = (by_cluster["hi"] - by_cluster["lo"]) / (by_row["hi"] - by_row["lo"])
        self.assertTrue(0.8 < ratio < 1.25, ratio)

    def test_macro_mean_over_groups_that_share_clusters(self):
        groups = {"a": [("c1", 1.0), ("c1", 1.0), ("c2", 0.0)], "b": [("c1", 1.0), ("c3", 0.5)], "empty": []}
        r = M.bootstrap_clusters(groups, "s", 200, min_clusters=2)
        self.assertAlmostEqual(r["mean"], (2 / 3.0 + 0.75) / 2)
        self.assertEqual((r["groups"], r["clusters"], r["n"]), (2, 3, 5))
        self.assertLessEqual(r["lo"], r["mean"])
        self.assertGreaterEqual(r["hi"], r["mean"])
        self.assertEqual(r, M.bootstrap_clusters(groups, "s", 200, min_clusters=2))   # seeded
        self.assertEqual(M.bootstrap_clusters({}, "s")["mean"], None)
        self.assertEqual(M.bootstrap_clusters({"a": [("c", None)]}, "s")["n"], 0)

    def test_paired(self):
        rows = [("c%d" % (i // 5), 0.0, 1.0 if i < 50 else 0.0) for i in range(100)]   # 10 of 20 clusters gain
        r = M.bootstrap_clusters_paired({"t": rows}, "s", 400)
        self.assertEqual((r["mean_a"], r["mean_b"], r["diff"], r["clusters"]), (0.0, 0.5, 0.5, 20))
        self.assertGreater(r["lo"], 0.2)
        self.assertEqual(r["p_better"], 1.0)
        by_row = M.bootstrap_paired([a for _, a, _ in rows], [b for _, _, b in rows], "s", 400)
        self.assertGreater(r["hi"] - r["lo"], 1.5 * (by_row["hi"] - by_row["lo"]))
        same = M.bootstrap_clusters_paired({"t": [("c", 1.0, 1.0), ("d", 0.0, 0.0)]}, "s", 50, min_clusters=2)
        self.assertEqual((same["diff"], same["lo"], same["hi"], same["p_better"], same["p_worse"]), (0.0,) * 5)
        self.assertEqual(M.bootstrap_clusters_paired({}, "s")["n"], 0)
        # One cluster carries the whole gain: no certainty.
        one = [("big", 0.0, 1.0)] * 30 + [("c%d" % i, 0.5, 0.5) for i in range(30)]
        r = M.bootstrap_clusters_paired({"t": one}, "s", 400)
        self.assertEqual(r["lo"], 0.0)

    def test_too_few_clusters_give_no_interval(self):
        """Audit: a task whose rows sit in one cluster got a zero-width
        interval, and any difference there was 'better' with p_better 1.0."""
        one = M.bootstrap_clusters({"a": [("c", 0.0), ("c", 1.0), ("c", 1.0)]}, "s")
        self.assertAlmostEqual(one["mean"], 2 / 3.0)
        self.assertEqual((one["lo"], one["hi"], one["se"], one["n"], one["clusters"]), (None, None, None, 3, 1))
        nine = [("c%d" % (i % 9), float(i % 2)) for i in range(90)]
        self.assertIsNone(M.bootstrap_clusters({"a": nine}, "s", 100)["lo"])
        ten = [("c%d" % (i % 10), float(i % 3 == 0)) for i in range(90)]
        self.assertIsNotNone(M.bootstrap_clusters({"a": ten}, "s", 100)["lo"])
        self.assertEqual(M.MIN_CLUSTERS, 10)
        pair = M.bootstrap_clusters_paired({"a": [("c", 0.0, 1.0)] * 4}, "s")
        self.assertEqual((pair["diff"], pair["lo"], pair["hi"], pair["se"], pair["p_better"], pair["n"]),
                         (1.0, None, None, None, None, 4))
        # min_clusters can never go below two: one cluster has no spread at all.
        self.assertIsNone(M.bootstrap_clusters({"a": [("c", 1.0)]}, "s", min_clusters=0)["lo"])


def _eval_rows():
    """Every eval row of every task under out/gold, as (task, row)."""
    gold = _gold_dir()
    for task_dir in sorted(p for p in gold.iterdir() if p.is_dir()):
        for split in ("eval_a", "eval_b"):
            path = task_dir / (split + ".jsonl")
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    yield task_dir.name, json.loads(line)


def _have_gold():
    try:
        return _gold_dir().is_dir() and any(_gold_dir().glob("*/eval_b.jsonl"))
    except Exception:
        return False


def _have_esco():
    try:
        from lib.paths import LANGS, esco_csv
        return all(esco_csv(name, lang).exists() for lang in LANGS for name in ("occupations", "skills"))
    except Exception:
        return False


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            for s in _strings(v):
                yield s
    elif isinstance(value, list):
        for v in value:
            for s in _strings(v):
                yield s


@unittest.skipUnless(_have_gold(), "out/gold is not built")
class OnGold(unittest.TestCase):
    """The gold assistant text must read back as exactly the gold answer: the
    'oracle' prediction then scores as a perfect, cleanly parsed output."""

    def test_every_eval_row_reads_back(self):
        counts, tasks = Counter(), set()
        for task, row in _eval_rows():
            tasks.add(task)
            text = row["messages"][1]["content"]
            if task in PROSE_TASKS:
                self.assertEqual(T.clean_prose(text), row["answer"], row["id"])
                self.assertEqual(M.chrf(T.clean_prose(text), row["answer"]), 1.0, row["id"])
                counts["prose"] += 1
            else:
                value, status = T.extract_json(text)
                self.assertEqual(status, "clean", row["id"])
                self.assertEqual(value, row["answer"], row["id"])
                counts["json"] += 1
            # Wrapped the way a chat model wraps it, the answer is the same.
            if counts["json"] % 50 == 1 and task not in PROSE_TASKS:
                fenced = "Here is the JSON:\n```json\n" + text + "\n```\n<end_of_turn>"
                self.assertEqual(T.extract_json(fenced), (row["answer"], "fenced"), row["id"])
                self.assertEqual(T.extract_json("Answer: " + text + " Done.")[0], row["answer"], row["id"])
        from score import registry
        self.assertEqual(tasks, set(registry.TASKS))
        self.assertEqual(len(tasks), 26)
        self.assertGreater(counts["json"], 10000)
        self.assertGreater(counts["prose"], 1000)

    def test_fold_idempotent_and_self_match_on_answers(self):
        seen = set()
        for task, row in _eval_rows():
            if task in PROSE_TASKS:
                continue
            for s in _strings(row["answer"]):
                if (s, row["lang"]) in seen:
                    continue
                seen.add((s, row["lang"]))
                for lang in (None, row["lang"]):
                    once = T.fold(s, lang)
                    self.assertEqual(T.fold(once, lang), once, s)
                if T.fold(s):
                    self.assertTrue(label_match(s, [s], row["lang"]), s)
        self.assertGreater(len(seen), 5000)


# Measured on ESCO v1.2.1. Slash labels by how gender_split reads them:
# (lang, kind, which) -> {'T': word pair, 'S': two full forms, 'I': same form
# twice, 'whole': a slash that is not a gender pair}.
SPLIT_COUNTS = {
    ("en", "occupation", "preferred"): {"T": 10, "S": 6},
    ("en", "occupation", "other"): {"T": 5, "S": 1, "whole": 70},
    ("en", "skill", "preferred"): {"whole": 2},
    ("en", "skill", "other"): {"whole": 35},
    ("es", "occupation", "preferred"): {"T": 227, "S": 2200, "I": 11},
    ("es", "occupation", "other"): {"T": 7, "whole": 7},
    ("es", "skill", "preferred"): {"T": 1, "whole": 10},
    ("es", "skill", "other"): {"whole": 12},
    ("pt", "occupation", "preferred"): {"T": 178, "S": 2084, "I": 15, "whole": 1},
    ("pt", "occupation", "other"): {"whole": 6},
    ("pt", "skill", "preferred"): {"T": 3, "whole": 13},
    ("pt", "skill", "other"): {"whole": 2},
}


def _esco_labels():
    """(lang, kind, which, uri, label) for every ESCO label."""
    from lib import esco
    from lib.paths import LANGS
    for lang in LANGS:
        for kind, table in (("occupation", esco.occupations(lang)), ("skill", esco.skills(lang))):
            for uri, row in table.items():
                yield lang, kind, "preferred", uri, esco.pref(row)
                for label in esco.other_labels(row):
                    yield lang, kind, "other", uri, label


def _split_kind(label):
    """How gender_split read a label that holds a slash."""
    if "/" not in label:
        return None
    parts = T.gender_split(label)
    if len(parts) == 1:
        return "whole" if parts[0] == label else "I"
    tidy = T._tidy_slashes(label)
    marked = [t for t in tidy.split(" ") if "/" in t]
    return "T" if any(T._token_pair(t) for t in marked) else "S"


def split_counts():
    counts = defaultdict(Counter)
    for lang, kind, which, _, label in _esco_labels():
        k = _split_kind(label)
        if k:
            counts[(lang, kind, which)][k] += 1
    return {key: dict(c) for key, c in counts.items()}


def collision_table():
    """Per (lang, kind, scope): for each way of comparing labels, how many
    keys are shared by two or more DISTINCT concepts, and how many concepts
    are involved. 'exact' is the raw label, 'casefold' ignores case only,
    'fold' is score.text.fold, 'forms' adds the gender forms of label_forms.
    Collisions under 'exact' are ESCO's own (two concepts with one label);
    what 'fold' and 'forms' add on top is the price of the scorer's leniency.
    """
    maps = defaultdict(lambda: defaultdict(set))
    for lang, kind, which, uri, label in _esco_labels():
        scopes = ("preferred", "all") if which == "preferred" else ("all",)
        for scope in scopes:
            base = (lang, kind, scope)
            maps[base + ("exact",)][label].add(uri)
            maps[base + ("casefold",)][label.casefold()].add(uri)
            maps[base + ("fold",)][T.fold(label, lang)].add(uri)
            for form in T.label_forms(label, lang):
                maps[base + ("forms",)][form].add(uri)
    table = {}
    for key, m in maps.items():
        shared = [uris for form, uris in m.items() if form and len(uris) > 1]
        involved = set()
        for uris in shared:
            involved |= uris
        table[key] = (len(shared), len(involved))
    return table


# Measured on ESCO v1.2.1: (keys shared by 2+ concepts, concepts involved).
COLLISIONS = {
    ("en", "occupation", "preferred"): {"exact": (0, 0), "casefold": (0, 0), "fold": (0, 0), "forms": (0, 0)},
    ("en", "skill", "preferred"): {"exact": (0, 0), "casefold": (0, 0), "fold": (0, 0), "forms": (0, 0)},
    ("es", "occupation", "preferred"): {"exact": (13, 26), "casefold": (13, 26), "fold": (13, 26), "forms": (46, 26)},
    ("es", "skill", "preferred"): {"exact": (20, 40), "casefold": (21, 42), "fold": (21, 42), "forms": (21, 42)},
    ("pt", "occupation", "preferred"): {"exact": (1, 2), "casefold": (3, 6), "fold": (3, 6), "forms": (13, 14)},
    ("pt", "skill", "preferred"): {"exact": (9, 18), "casefold": (9, 18), "fold": (9, 18), "forms": (9, 18)},
    ("en", "occupation", "all"): {"exact": (997, 967), "casefold": (999, 968), "fold": (1016, 983), "forms": (1017, 983)},
    ("en", "skill", "all"): {"exact": (707, 847), "casefold": (716, 857), "fold": (717, 857), "forms": (717, 857)},
    ("es", "occupation", "all"): {"exact": (665, 621), "casefold": (665, 621), "fold": (665, 621), "forms": (703, 632)},
    ("es", "skill", "all"): {"exact": (265, 434), "casefold": (267, 436), "fold": (268, 438), "forms": (268, 438)},
    ("pt", "occupation", "all"): {"exact": (335, 347), "casefold": (357, 373), "fold": (359, 375), "forms": (364, 378)},
    ("pt", "skill", "all"): {"exact": (44, 93), "casefold": (44, 93), "fold": (44, 93), "forms": (44, 93)},
}


@unittest.skipUnless(_have_esco(), "the ESCO source data is not here")
class OnEsco(unittest.TestCase):
    def test_every_label_matches_itself_and_fold_is_idempotent(self):
        n = empty = 0
        for lang, kind, which, _, label in _esco_labels():
            n += 1
            key = T.fold(label, lang)
            self.assertEqual(T.fold(key, lang), key, label)
            self.assertEqual(T.fold(T.fold(label)), T.fold(label), label)
            if not key:
                empty += 1
                self.assertNotEqual(which, "preferred", label)
                continue
            self.assertIn(key, T.label_forms(label, lang), label)
            self.assertTrue(label_match(label, [label], lang), label)
            if which == "preferred":
                # Each reading alone is accepted too.
                for part in T.gender_split(label):
                    self.assertTrue(label_match(part, [label], lang), (label, part))
        self.assertGreater(n, 200000)
        self.assertEqual(empty, 0)

    def test_split_counts(self):
        self.assertEqual(split_counts(), SPLIT_COUNTS)

    def test_preferred_gender_pairs_all_read(self):
        """Every es/pt preferred occupation label with a slash is read as a
        pair or as a doubled form, bar one that is two spellings of one form."""
        from lib import esco
        whole = []
        for lang in ("en", "es", "pt"):
            for row in esco.occupations(lang).values():
                label = esco.pref(row)
                if _split_kind(label) == "whole":
                    whole.append(label)
        self.assertEqual(whole, ["Operador de máquinas de tratamento de couro/Operador de máquina de tratamento de couro"])

    def test_collisions(self):
        table = collision_table()
        got = {}
        for (lang, kind, scope, how), value in table.items():
            got.setdefault((lang, kind, scope), {})[how] = value
        self.assertEqual(got, COLLISIONS)
        # Folding case, accents and punctuation makes no two concepts with
        # different preferred labels collide beyond what case alone does.
        for (lang, kind, scope), row in got.items():
            if scope == "preferred":
                self.assertEqual(row["fold"], row["casefold"], (lang, kind))
                # The gender forms involve no concept that folding did not,
                # except in pt, where 4 more pairs of occupations share a half.
                if (lang, kind) != ("pt", "occupation"):
                    self.assertEqual(row["forms"][1], row["fold"][1], (lang, kind))

    def test_n_tilde_and_cedilla_change_nothing(self):
        """Keeping ñ and ç apart from n and c would not separate any two
        concepts: no pair of labels of different concepts differs only there."""
        import unicodedata
        mark = "zzq"
        plain = defaultdict(set)
        kept = {"ñ": defaultdict(set), "ç": defaultdict(set)}
        for lang, kind, which, uri, label in _esco_labels():
            scopes = ("preferred", "all") if which == "preferred" else ("all",)
            low = unicodedata.normalize("NFC", label.casefold())
            for scope in scopes:
                plain[(scope, lang, kind, T.fold(label, lang))].add(uri)
                for letter, table in kept.items():
                    table[(scope, lang, kind, T.fold(low.replace(letter, mark), lang))].add(uri)
        for scope in ("preferred", "all"):
            a = sum(1 for k, v in plain.items() if k[0] == scope and len(v) > 1)
            self.assertGreater(a, 0)
            for letter, table in kept.items():
                b = sum(1 for k, v in table.items() if k[0] == scope and len(v) > 1)
                self.assertEqual(a, b, (letter, scope))


def report():
    if not _have_esco():
        print("the ESCO source data is not here")
        return
    print("slash labels by reading (T word pair, S two full forms, I same form twice, whole = not split)")
    for key, value in sorted(split_counts().items()):
        print("  %-28s %s" % (" ".join(key), dict(sorted(value.items()))))
    print("keys shared by 2+ distinct concepts (keys, concepts involved)")
    table = collision_table()
    for lang, kind, scope in sorted({k[:3] for k in table}):
        row = ["%s %s" % (how, table[(lang, kind, scope, how)]) for how in ("exact", "casefold", "fold", "forms")]
        print("  %-28s %s" % (" ".join((lang, kind, scope)), "  ".join(row)))


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        unittest.main()
