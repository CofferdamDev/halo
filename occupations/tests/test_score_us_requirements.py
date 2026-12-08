"""Tests of score.us_requirements.

Run from the project folder: python3 -m unittest tests.test_score_us_requirements
`python3 -m tests.test_score_us_requirements report` prints the floors, the
aliases and the token ceilings the registry needs.

The first part scores made-up rows and needs nothing on disk. The second part
runs over EVERY eval row of the six tasks: the files out/gold/<task>/eval_a.jsonl
and eval_b.jsonl (of HALO_OUT, else of the project) when all twelve are there,
else the rows gold.us_requirements.build() gives in memory. It annotates each
row from the O*NET source files, so it is skipped when those are absent.
"""
import hashlib
import json
import os
import sys
import time
import unittest
from collections import Counter, defaultdict
from functools import lru_cache

from score import metrics as M
from score import text as T
from score import us_requirements as R
from score.occupations import closest_option

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HALO_OUT", os.path.join(os.path.dirname(HERE), "out"))
SPLITS = ("eval_a", "eval_b")
KINDS = ("seen-occupation", "unseen-esco-family", "unseen-esco-occupation")
JUNK = ("", " ", "{", "[]", "null", "42", '"text"', '{"software": 5}', '{"tasks": "a, b"}', '{"choice": null}',
        '{"choice": ["a", "b"]}', '{"job_zone": {"a": 1}}', '{"education": []}', "```json\n{\n```", "\x00�",
        '{"software": [null, 3, [], {}, {"name": 4}]}', '{"tasks": [null, {}, 7, ""]}',
        '{"occupation": null, "soc": 21.5}',
        '{"job_zone": 1e999}', '{"choice": "g"}', '{"software": []}', '{"tasks": []}')
FLOOR_LIMIT = 0.5
SIZE = 200000


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def row(task, answer, block, user="q"):
    text = answer if isinstance(answer, str) else dumps(answer)
    return {"id": "0" * 16, "task": task, "lang": "en", "split": "eval_b", "concepts": [], "source": "made-up",
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": text}],
            "answer": answer, "score": block}


def target(pref, others=()):
    forms = T.accept_forms(pref, "en")
    return {"pref": forms, "alt": sorted(set(T.accept_forms(list(others), "en")) - set(forms))}


# ---------------------------------------------------------------------------
# Made-up rows
# ---------------------------------------------------------------------------

ZONES = {2: "Job Zone 1-2: Very Little to Some Preparation Needed", 3: "Job Zone Three: Medium Preparation Needed",
         4: "Job Zone Four: Considerable Preparation Needed", 5: "Job Zone Five: Extensive Preparation Needed"}
RL = {1: "Less than a High School Diploma", 2: "High School Diploma or the equivalent (such as a GED)",
      3: "Post-Secondary Certificate", 4: "Some College Courses", 5: "Associate's Degree or other 2-year degree",
      6: "Bachelor's Degree", 7: "Post-Baccalaureate Certificate", 8: "Master's Degree",
      9: "Post-Master's Certificate", 10: "First Professional Degree", 11: "Doctoral Degree",
      12: "Post-Doctoral Training"}
RQ = dict(RL)
RQ[10] = "Doctor's Degree - Professional Practice (such as a J.D. for Law or an M.D. for Medicine)"
RQ[11] = "Doctor's Degree - Research/Scholarship (such as a Ph.D.)"
ZONE_PROMPT = ('O*NET-SOC occupation: Marketing Managers\n\nWhich O*NET Job Zone is this occupation in?\n'
               + "\n".join("%d = %s" % pair for pair in sorted(ZONES.items()))
               + '\n\nReply with one JSON object and nothing else: {"job_zone": <2, 3, 4 or 5, as a number>}')


def zone_row(gold=4):
    classes = R.unique_forms([{"n": n, "text": name, "forms": R.zone_forms(n, name)}
                              for n, name in sorted(ZONES.items())])
    block = {"input": "Marketing Managers", "unit": "11-2021.00", "field": "job_zone", "scale": None, "gold": gold,
             "classes": classes, "shares": None, "one_level": []}
    return row(R.T_PREPARATION, {"job_zone": gold}, block, ZONE_PROMPT)


def level_row(gold, shares, scale="RL"):
    names = RL if scale == "RL" else RQ
    classes = R.unique_forms([{"n": n, "text": text, "forms": R.level_forms(n, text)}
                              for n, text in sorted(names.items())])
    block = {"input": "Lawyers", "unit": "23-1011.00", "field": "education", "scale": scale, "gold": gold,
             "classes": classes, "shares": {str(n): shares.get(n, 0) for n in names},
             "one_level": [10, 11] if scale == "RL" else []}
    prompt = ("O*NET-SOC occupation: Lawyers\n\nWhich level of education?\n"
              + "\n".join("- " + t for t in names.values())
              + '\n\nReply with one JSON object and nothing else: {"education": "<one line of the list, copied '
              'without the dash>"}')
    return row(R.T_PREPARATION, {"education": names[gold]}, block, prompt)


class Preparation(unittest.TestCase):
    def test_a_job_zone_by_number_name_or_word(self):
        r = zone_row(4)
        for text in ('{"job_zone": 4}', '{"job_zone": "4"}', '{"job_zone": 4.0}', '{"Job Zone": "Zone 4"}',
                     '{"job_zone": "Job Zone Four: Considerable Preparation Needed"}', '{"job_zone": "four"}',
                     '{"job_zone": "4 = Job Zone Four: Considerable Preparation Needed"}', '{"zone": 4}',
                     '{"job_zone": "Considerable Preparation Needed"}', '{"job_zone": "Job Zone Four"}',
                     '{"answer": 4}', "4", "Job Zone Four", '```json\n{"job_zone": 4}\n```',
                     'It needs a degree. {"job_zone": 4}', '{"job_zone": "4 (considerable preparation)"}',
                     # Audit: the forms most models write were unread.
                     '{"job_zone": "Job Zone 4: Considerable Preparation Needed"}', '{"job_zone": "4.0"}',
                     '{"job_zone": "Job Zone 4 - Considerable Preparation Needed"}',
                     '{"job_zone": "4: Considerable Preparation Needed"}',
                     '{"job_zone": "4 - Considerable Preparation"}', "Job Zone 4: Considerable Preparation Needed",
                     '{"job_zone": "4 = Considerable Preparation Needed"}'):
            s = R.score(r, text)
            self.assertEqual((s["class_exact"], s["class_lenient"], s["class_blend"], s["within_one"], s["parsed"]),
                             (1.0,) * 5, text)
        self.assertEqual(R.score(r, '{"job_zone": 4}')["format_clean"], 1.0)
        self.assertEqual(R.score(r, 'So: {"job_zone": 4}')["format_clean"], 0.0)

    def test_zones_one_and_two_are_one_class(self):
        r = zone_row(2)
        for value in (2, 1, "1", "1-2", "one", "two", "Job Zone One", "Job Zone 1-2", "Zone 2",
                      "Job Zone 1-2: Very Little to Some Preparation Needed", "Some Preparation Needed",
                      "Little or No Preparation Needed", "Job Zone 2: Some Preparation Needed",
                      "Job Zone Two: Some Preparation Needed", "Job Zone One: Little or No Preparation Needed"):
            self.assertEqual(R.score(r, dumps({"job_zone": value}))["class_exact"], 1.0, value)

    def test_a_wrong_zone_and_within_one(self):
        r = zone_row(4)
        s = R.score(r, '{"job_zone": 5}')
        self.assertEqual((s["class_exact"], s["class_lenient"], s["class_blend"], s["within_one"], s["parsed"]),
                         (0.0, 0.0, 0.0, 1.0, 1.0))
        self.assertEqual(R.score(r, '{"job_zone": 2}')["within_one"], 0.0)
        self.assertEqual((s["job_zone_exact"], s["education_exact"], s["education_lenient"]), (0.0, None, None))

    def test_what_is_no_zone(self):
        r = zone_row(4)
        for text in ('{"job_zone": 6}', '{"job_zone": 0}', '{"job_zone": [2, 3, 4, 5]}', '{"job_zone": "2, 3, 4 or 5"}',
                     '{"job_zone": <2, 3, 4 or 5, as a number>}', '{"job_zone": "Marketing Managers"}',
                     '{"education": "Bachelor\'s Degree"}', '{"job_zone": null}', "I think it is four.", ZONE_PROMPT,
                     '{"job_zone": "4 or 5"}', '{"job_zone": "4: Extensive Preparation Needed"}',
                     '{"job_zone": "4 - 5"}', '{"job_zone": "4, 5"}', '{"job_zone": "between three and four"}', '{"job_zone": true}'):
            s = R.score(r, text)
            self.assertEqual((s["class_blend"], s["parsed"], s["within_one"]), (0.0, 0.0, 0.0), text)
        # A Python literal is refused, as on every other JSON task; a cut-off object is not one.
        for text in ("{'job_zone': 4}", "{job_zone: 4}"):
            self.assertEqual(R.score(r, text)["class_blend"], 0.0, text)
        self.assertEqual(R.score(r, "job_zone: 4")["class_blend"], 1.0)
        self.assertEqual(R.score(r, '{"job_zone": 4')["class_blend"], 1.0)
        # the prompt copied out in front of an answer does no harm
        self.assertEqual(R.score(r, ZONE_PROMPT + '\n{"job_zone": 4}')["class_blend"], 1.0)

    def test_an_education_level_by_description_cut_or_number(self):
        r = level_row(6, {6: 6000, 8: 3000, 2: 1000})
        for value in ("Bachelor's Degree", "bachelors degree", "BACHELOR’S DEGREE", "- Bachelor's Degree", 6, "6",
                      "Bachelor's Degree (four years)", "6. Bachelor's Degree", "6) Bachelor's Degree",
                      "6 - Bachelor's Degree", "6.0"):
            s = R.score(r, dumps({"education": value}))
            self.assertEqual((s["class_exact"], s["class_blend"], s["education_exact"]), (1.0, 1.0, 1.0), value)
        self.assertIsNone(R.score(r, '{"education": 6}')["within_one"])
        cuts = {"High School Diploma": 2, "High School Diploma or the equivalent": 2, "Associate's Degree": 5,
                "High School Diploma or the equivalent (such as a GED)": 2, "Post-Doctoral Training": 12}
        for value, number in cuts.items():
            self.assertEqual(R.read_class(r, dumps({"education": value}))[0], number, value)
        for value in ("Degree", "Certificate", "Marketing Managers", "<one line of the list, copied without the dash>",
                      "\n".join(RL.values()), 13, 0, "College", "8. Bachelor's Degree"):
            self.assertIsNone(R.read_class(r, dumps({"education": value}))[0], value)
        self.assertEqual(R.read_class(r, '{"level": "Master\'s Degree"}')[0], 8)
        self.assertEqual(R.read_class(r, '{"job_zone": 4}')[0], None)

    def test_the_lenient_reading_is_the_share_of_respondents(self):
        r = level_row(6, {6: 6000, 8: 3000, 2: 1000})
        s = R.score(r, '{"education": "Master\'s Degree"}')
        self.assertEqual((s["class_exact"], s["class_lenient"], s["class_blend"]), (0.0, 0.5, 0.25))
        s = R.score(r, '{"education": "Doctoral Degree"}')
        self.assertEqual((s["class_exact"], s["class_lenient"], s["parsed"]), (0.0, 0.0, 1.0))
        # A share above the gold one cannot be (the gold is the largest), and nothing is above 1.
        r = level_row(6, {6: 4000, 10: 3000, 11: 3000})
        self.assertEqual(R.score(r, '{"education": "Doctoral Degree"}')["class_lenient"], 1.0)

    def test_first_professional_and_doctoral_degree_are_one_level_on_rl(self):
        r = level_row(10, {10: 5000, 11: 3000, 8: 2000})
        s = R.score(r, '{"education": "Doctoral Degree"}')
        self.assertEqual((s["class_exact"], s["class_lenient"], s["class_blend"]), (0.0, 1.0, 0.5))
        s = R.score(r, '{"education": "Master\'s Degree"}')
        self.assertEqual((s["class_exact"], s["class_lenient"]), (0.0, 0.25))
        r = level_row(8, {8: 5000, 10: 2000, 11: 2000, 6: 1000})
        self.assertEqual(R.score(r, '{"education": "First Professional Degree"}')["class_lenient"], 0.8)
        # Scale RQ has two doctorates of its own and pools nothing.
        r = level_row(10, {10: 5000, 11: 3000, 8: 2000}, "RQ")
        self.assertEqual(R.score(r, dumps({"education": RQ[11]}))["class_lenient"], 0.6)
        self.assertEqual(R.read_class(r, '{"education": "Doctor\'s Degree - Research/Scholarship"}')[0], 11)
        self.assertEqual(R.read_class(r, '{"education": "Doctor\'s Degree - Professional Practice"}')[0], 10)
        self.assertIsNone(R.read_class(r, '{"education": "Doctor\'s Degree"}')[0])     # two classes start so

    def test_classes(self):
        self.assertEqual(R.classes(zone_row(4), '{"job_zone": "Job Zone Five"}'), {"job_zone": ["4", "5"]})
        self.assertEqual(R.classes(zone_row(4), "no idea"), {"job_zone": ["4", None]})
        r = level_row(6, {6: 6000})
        self.assertEqual(R.classes(r, '{"education": 8}'), {"education": ["Bachelor's Degree", "Master's Degree"]})

    def test_a_form_of_two_classes_is_a_form_of_none(self):
        found = R.unique_forms([{"n": 1, "text": "a", "forms": ["A b", "x"]},
                                {"n": 2, "text": "b", "forms": ["a-B", "y", "y"]}])
        self.assertEqual([c["forms"] for c in found], [["x"], ["y"]])


SOFTWARE = [
    {"name": "Adobe InDesign", "key": "adobe indesign", "alias": ["indesign"], "step": 0},
    {"name": "Hypertext markup language HTML", "key": "hypertext markup language html", "alias": ["html"], "step": 1},
    {"name": "Figma", "key": "figma", "alias": [], "step": 2},
    {"name": "The Foundry Nuke", "key": "the foundry nuke", "alias": ["foundry nuke", "nuke"], "step": 2},
    {"name": "Microsoft Azure software", "key": "microsoft azure", "alias": ["azure"], "step": 3},
    {"name": "Quark enterprise publishing software", "key": "quark enterprise publishing", "alias": [], "step": 3},
]
SOFTWARE_PROMPT = ('Software for the O*NET-SOC occupation Graphic Designers: give 3 examples. Leave out: Microsoft '
                   'Excel; Adobe Photoshop.\nRespond in JSON, no prose: {"software": ["<name as written in O*NET>", '
                   '...]}, exactly 3 names.')


def software_row():
    block = {"input": "Graphic Designers", "unit": "27-1024.00", "n": 3, "listed": SOFTWARE, "expected": [0, 1, 2],
             "over_listed": ["adobe photoshop", "microsoft excel"],
             "vendors": ["adobe", "foundry", "microsoft", "quark"]}
    return row(R.T_SOFTWARE, {"software": [c["name"] for c in SOFTWARE[:3]]}, block, SOFTWARE_PROMPT)


class Software(unittest.TestCase):
    def setUp(self):
        self.row = software_row()

    def score(self, *names):
        return R.score(self.row, dumps({"software": list(names)}))

    def test_product_key(self):
        same = ("Adobe InDesign", "adobe indesign software", "ADOBE-INDESIGN", "Adobe  InDesign System",
                "Adobe&nbsp;InDesign")
        self.assertEqual({R.product_key(x) for x in same}, {"adobe indesign"})
        self.assertEqual(R.product_key("AT&amp;T C++ / C#"), "at t c++ c#")
        self.assertEqual(R.product_key("Software"), "software")           # nothing else is left
        self.assertEqual((R.product_key(None), R.product_key(7)), ("", ""))

    def test_gold_and_any_n_right_names(self):
        s = self.score("Adobe InDesign", "Hypertext markup language HTML", "Figma")
        self.assertEqual((s["f1"], s["f1_key"], s["soft_f1"], s["f1_blend"], s["recall_asked"]), (1.0,) * 5)
        s = self.score("figma", "The Foundry Nuke", "Microsoft Azure")
        self.assertEqual((s["precision"], s["recall"], s["f1"], s["f1_blend"]), (1.0,) * 4)
        self.assertAlmostEqual(s["recall_asked"], 1 / 3)

    def test_aliases_count_in_the_strict_reading(self):
        s = self.score("InDesign", "HTML", "Azure")
        self.assertEqual((s["f1"], s["f1_blend"], s["f1_key"]), (1.0, 1.0, 0.0))
        s = self.score("Foundry Nuke", "Nuke", "the foundry nuke software")       # one product, three times
        self.assertEqual(s["precision"], 1.0)
        self.assertAlmostEqual(s["recall"], 1 / 3)
        # a leading 'The' on the model's side
        self.assertEqual(self.score("The Figma")["precision"], 1.0)

    def test_over_listed_names_are_neither_right_nor_wrong(self):
        s = self.score("Adobe InDesign", "Microsoft Excel", "HTML", "ADOBE PHOTOSHOP software", "Figma")
        self.assertEqual((s["f1"], s["precision"]), (1.0, 1.0))
        self.assertAlmostEqual(s["over_listed"], 0.4)
        s = self.score("Microsoft Excel", "Adobe Photoshop")
        self.assertEqual((s["f1"], s["soft_f1"], s["f1_blend"], s["parsed"], s["over_listed"]),
                         (0.0, 0.0, 0.0, 1.0, 1.0))
        # only the product key is looked at: another wording of an over-listed product is a wrong name
        self.assertEqual(self.score("Excel")["precision"], 0.0)

    def test_items_beyond_n_and_wrong_items(self):
        s = self.score("Adobe InDesign", "HTML", "Figma", "Nuke")
        self.assertEqual((s["precision"], s["recall"]), (0.75, 1.0))
        s = self.score("Adobe InDesign", "GIMP", "Inkscape")
        self.assertAlmostEqual(s["precision"], 1 / 3)
        self.assertAlmostEqual(s["recall"], 1 / 3)
        s = self.score("Adobe InDesign", "Adobe InDesign", "adobe indesign software")
        self.assertEqual(s["precision"], 1.0)
        s = R.score(self.row, '{"software": ["Adobe InDesign", null, {}, 5]}')
        self.assertEqual(s["precision"], 0.25)
        self.assertEqual(self.score()["f1_blend"], 0.0)

    def test_word_overlap_in_the_lenient_reading(self):
        s = self.score("Adobe InDesign CC")
        self.assertEqual(s["f1"], 0.0)
        self.assertAlmostEqual(s["soft_precision"], 0.8)
        s = self.score("Quark publishing")
        self.assertAlmostEqual(s["soft_precision"], 0.8)
        # a vendor's name alone, a word of the title, and half the words name nothing
        for name in ("Microsoft", "Adobe", "Adobe Creative Cloud", "Graphic design software", "Microsoft Teams",
                     "Graphic Designers", "enterprise software"):
            self.assertEqual(self.score(name)["soft_f1"], 0.0, name)
        # a plural is the same words
        self.assertEqual(self.score("Figmas")["soft_precision"], 1.0)

    def test_other_shapes(self):
        gold = ["Adobe InDesign", "HTML", "Figma"]
        for text in (dumps(gold), dumps({"names": gold}), dumps({"software": [{"name": x} for x in gold]}),
                     dumps({"answer": gold}), dumps({"software": "; ".join(gold)}),
                     SOFTWARE_PROMPT + "\n" + dumps({"software": gold}),
                     'The format is {"software": ["<name as written in O*NET>", ...]}. ' + dumps({"software": gold})):
            self.assertEqual(R.score(self.row, text)["f1"], 1.0, text)
        for text in (SOFTWARE_PROMPT, "Adobe InDesign, HTML, Figma",
                     '{"software": ["<name as written in O*NET>", ...]}'):
            s = R.score(self.row, text)
            self.assertEqual((s["f1_blend"], s["over_listed"]), (0.0, 0.0), text)


CATEGORIES = ["Medical software", "Computer aided design CAD software", "Document management software",
              "Web page creation and editing software", "Analytical or scientific software",
              "Data base user interface and query software"]
STATEMENTS = [
    "Review and approve new programs, or recommend modifications to existing programs.",
    "Collaborate with investigators to prepare presentations or reports of clinical study procedures.",
    "Plan or direct research, development, or production activities.",
    "Receive, record, and authorize requests for disbursements in accordance with company policies.",
    "Analyze training needs to design employee development, language training, and health and safety programs.",
    "Consult with product development personnel on product specifications, such as design, color, or packaging.",
]


def choice_row(task, texts, gold, short=None):
    user = "Which one?\n" + "\n".join("%s) %s" % pair for pair in zip("abcdef", texts)) + \
        '\nReply with JSON only: {"choice": "<letter>"}, one of "a", "b", "c", "d", "e", "f".'
    block = {"input": "Adobe Acrobat Reader", "unit": "11-2021.00", "letters": list("abcdef"),
             "options": R.option_forms(texts, short)}
    return row(task, {"choice": gold}, block, user)


class Choice(unittest.TestCase):
    def setUp(self):
        self.category = choice_row(R.T_CATEGORY, CATEGORIES, "c", R.without_software)
        self.task = choice_row(R.T_CHOICE, STATEMENTS, "f")

    def test_the_letter(self):
        for text in ('{"choice": "c"}', '{"choice": "C"}', '{"choice": "c)"}', '{"choice": "(c)"}', '{"Choice": "c."}',
                     '{"answer": "c"}', '"c"', "c", "c)", '{"choice": c}', '```\n{"choice": "c"}\n```',
                     'Acrobat reads PDFs. {"choice": "c"}', '{"choice": "option c"}', '{"choice": "The answer is c."}',
                     '{"choice": "category c"}', '{"choice": ["c"]}'):
            s = R.score(self.category, text)
            self.assertEqual((s["accuracy"], s["parsed"]), (1.0, 1.0), text)
        for letter in "abcdef":
            self.assertEqual(R.read_choice(self.task, dumps({"choice": letter}))[0], letter)
            self.assertEqual(R.read_choice(self.task, dumps({"choice": "Option %s" % letter.upper()}))[0], letter)
        self.assertEqual(R.score(self.category, '{"choice": "c"}')["format_clean"], 1.0)
        s = R.score(self.category, '{"choice": "d"}')
        self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 1.0))

    def test_the_text_of_one_option(self):
        for value in ("Document management software", "document management software.", "Document management",
                      "c) Document management software", "c (Document management software)", "C. Document management",
                      "c: document management software"):
            self.assertEqual(R.read_choice(self.category, dumps({"choice": value}))[0], "c", value)
        whole = STATEMENTS[5]
        for value in (whole, whole.upper(), whole.rstrip("."), "f) " + whole, "f) Consult with product development",
                      "f) Consult with product development personnel…", "f (" + whole + ")"):
            self.assertEqual(R.read_choice(self.task, dumps({"choice": value}))[0], "f", value)
        self.assertEqual(R.read_choice(self.task, whole)[0], "f")              # no JSON at all, only the text

    def test_what_is_no_choice(self):
        for value in ("g", "none", "a or b", "a, b", "Adobe Acrobat Reader", "software", "<letter>",
                      "\n".join(CATEGORIES), "f) Con", "Consult with product development", "It is probably c", "",
                      None, 3, ["a", "b"], "\n".join(STATEMENTS), STATEMENTS[0] + " " + STATEMENTS[1]):
            for r in (self.category, self.task):
                s = R.score(r, dumps({"choice": value}))
                self.assertEqual((s["accuracy"], s["parsed"]), (0.0, 0.0), value)
        # a letter with another option's text is two answers
        for value in ("c) Medical software", "c (Medical software)", "C. medical software"):
            self.assertIsNone(R.read_choice(self.category, dumps({"choice": value}))[0], value)
        for value in ("f) " + STATEMENTS[0], "f (%s)" % STATEMENTS[0], "f) Review and approve new programs"):
            self.assertIsNone(R.read_choice(self.task, dumps({"choice": value}))[0], value)
        self.assertEqual(R.score(self.category, self.category["messages"][0]["content"])["parsed"], 0.0)
        # 'software' cut off a category is accepted only where one option is left by it
        r = choice_row(R.T_CATEGORY, ["Data base software", "Data base", "x", "y", "z", "w"], "a", R.without_software)
        self.assertEqual(R.read_choice(r, '{"choice": "Data base"}')[0], "b")

    def test_classes(self):
        self.assertEqual(R.classes(self.category, '{"choice": "D"}'), {"choice": ["c", "d"]})
        self.assertEqual(R.classes(self.task, "?"), {"choice": ["f", None]})

    def test_option_texts(self):
        self.assertEqual(R.option_texts(self.task), dict(zip("abcdef", STATEMENTS)))


class FromTasks(unittest.TestCase):
    def test_the_label_code_of_the_title_tasks(self):
        block = {"unit": "11-2021.00", "text": "- a\n- b\n- c", "soc": "11-2021.00",
                 "occupation": target("Marketing Managers", ["Brand Manager"])}
        r = row(R.T_FROM_TASKS, {"occupation": "Marketing Managers", "soc": "11-2021.00"}, block)
        s = R.score(r, dumps(r["answer"]))
        self.assertEqual((s["label_code"], s["concept_code"], s["soft_code"], s["soc_8"]), (1.0,) * 4)
        s = R.score(r, '{"soc": "11-2021", "occupation": "marketing manager"}')
        self.assertEqual((s["label_code"], s["occupation_exact"]), (1.0, 0.0))
        s = R.score(r, '{"occupation": "Sales Managers", "soc": "11-2022.00"}')
        self.assertEqual((s["occupation_concept"], s["occupation_soft"], s["soc_5"], s["soc_6"]), (0.0, 0.5, 1.0, 0.0))
        self.assertAlmostEqual(s["label_code"], (0.3 + 0.55) / 2)
        self.assertEqual(R.score(r, "- a\n- b\n- c")["label_code"], 0.0)
        self.assertEqual(R.classes(r, dumps(r["answer"])), {})


TASKS_OWN = [
    "Formulate, direct, or coordinate marketing activities or policies to promote products or services.",
    "Identify, develop, or evaluate marketing strategy, based on knowledge of establishment objectives.",
    "Develop pricing strategies, balancing firm objectives and customer satisfaction.",
    "Compile lists describing product or service offerings.",
    "Initiate market research studies, or analyze their findings.",
]
TASKS_OTHER = [
    ["Examine patients to assess general physical condition.",
     "Prescribe or administer treatment, therapy, or medication.",
     "Compile lists describing product or service offerings."],
    ["Operate tractors, tractor-drawn machinery, and self-propelled machinery to plow, harrow and fertilize soil.",
     "Repair and maintain farm vehicles, implements, and mechanical equipment."],
]


def tasks_row(contrast=True):
    block = {"input": "Marketing Managers", "unit": "11-2021.00", "n": 3, "statements": TASKS_OWN,
             "expected": [0, 1, 2]}
    if contrast:
        block["contrast"] = R.contrast_block(TASKS_OWN, TASKS_OTHER)
    return row(R.T_TASKS, {"tasks": TASKS_OWN[:3]}, block)


class RoleTasks(unittest.TestCase):
    def setUp(self):
        self.row = tasks_row()

    def score(self, *items):
        return R.score(self.row, dumps({"tasks": list(items)}))

    def test_gold_and_any_statement_of_the_code(self):
        s = self.score(*TASKS_OWN[:3])
        self.assertEqual((s["tasks_contrast"], s["tasks_chrf"], s["exact_recall"], s["parsed"]), (1.0,) * 4)
        s = self.score(TASKS_OWN[4].upper(), TASKS_OWN[3], TASKS_OWN[0].rstrip("."))
        self.assertEqual(s["tasks_contrast"], 1.0)
        self.assertAlmostEqual(s["exact_recall"], 1 / 3)

    def test_fewer_more_and_repeated_items(self):
        self.assertAlmostEqual(self.score(TASKS_OWN[0])["tasks_contrast"], 1 / 3)
        self.assertAlmostEqual(self.score(TASKS_OWN[0], TASKS_OWN[0], TASKS_OWN[0].lower())["tasks_contrast"], 1 / 3)
        s = self.score(*(TASKS_OWN[:3] + ["Do other things.", "Attend meetings."]))
        self.assertAlmostEqual(s["tasks_contrast"], 3 / 5)                # the list ran on: 3 of 5
        s = self.score("Do other things.", "Attend meetings.", *TASKS_OWN[:3])
        self.assertLess(s["tasks_contrast"], 0.3)                         # only the first n are read
        s = R.score(self.row, '{"tasks": [null, {}, 4]}')
        self.assertEqual((s["tasks_contrast"], s["parsed"]), (0.0, 1.0))
        self.assertEqual(self.score()["tasks_contrast"], 0.0)

    def test_one_statement_in_n_wordings_is_paid_once(self):
        """Each statement of the code is paired with one item only."""
        first = TASKS_OWN[2]
        again = ["Also " + first.lower(), first.replace("Develop", "Develop the"), first + " Always."]
        one = self.score(first)["tasks_contrast"]
        many = self.score(first, *again[:2])["tasks_contrast"]
        self.assertLess(many - one, 0.1)                                  # each copy alone would earn about 0.3
        self.assertGreater(self.score(again[0])["tasks_contrast"], 0.25)
        # different statements are each paired with their own
        s = self.score(TASKS_OWN[0] + " Daily.", "Often " + TASKS_OWN[1].lower(), TASKS_OWN[2] + " Always.")
        self.assertGreater(s["tasks_contrast"], 0.8)
        self.assertEqual(R.paired(["b c d e f", "a b c d e f", ""], ["a b c d e f", "x y z"]), [0.0, 1.0, 0.0])
        self.assertEqual(R.paired(["a b c d e f"], ["a b c d e f", "x"], taken={0}), [0.0])

    def test_a_statement_in_other_words_earns_part_and_another_occupations_none(self):
        near = self.score("Develop pricing strategies that balance the firm's objectives with customer satisfaction.")
        self.assertGreater(near["tasks_contrast"], 0.15)
        self.assertLess(near["tasks_contrast"], 1 / 3)
        other = self.score(*TASKS_OTHER[1])
        self.assertEqual(other["tasks_contrast"], 0.0)
        self.assertGreater(other["tasks_chrf"], 0.05)                     # plain chrF pays any statement
        for text in ("Marketing Managers", "marketing manager", "Managers, Marketing"):
            s = self.score(text, text + ".", "The " + text)
            self.assertEqual((s["tasks_contrast"], s["tasks_chrf"]), (0.0, 0.0), text)

    def test_contrast_block_leaves_out_the_rows_own_statements(self):
        found = R.contrast_block(TASKS_OWN, TASKS_OTHER)
        self.assertEqual(found, [TASKS_OTHER[0][:2], TASKS_OTHER[1]])
        self.assertEqual(R.contrast_block(TASKS_OWN, [TASKS_OWN, [TASKS_OWN[0].upper()]] + TASKS_OTHER * 5, limit=3),
                         [TASKS_OTHER[0][:2], TASKS_OTHER[1], TASKS_OTHER[0][:2]])
        # a shared statement is right for this code: it must not be held against it
        self.assertEqual(self.score(TASKS_OWN[3])["tasks_contrast"] * 3, 1.0)
        bare = dict(self.row, score=dict(self.row["score"], contrast=TASKS_OTHER))
        self.assertEqual(R.score(bare, dumps({"tasks": [TASKS_OWN[3]]}))["tasks_contrast"] * 3, 1.0)

    def test_a_statement_that_is_nearly_the_rows_own_is_no_contrast(self):
        own = ["Clean, repair, and maintain work areas, tools and equipment used in the shop every day."]
        # 14 of its 15 words
        near = "Clean, repair and maintain work areas, tools, and equipment used daily in the shop every day."
        far = "Clean and maintain work areas and tools."
        self.assertTrue(R.nearly(R.statement_words(own[0]), R.statement_words(near)))
        self.assertFalse(R.nearly(R.statement_words(own[0]), R.statement_words(far)))
        self.assertEqual(R.contrast_block(own, [[near, far], [near], [own[0].upper()]]), [[far]])
        self.assertEqual(R.statement_words("Co-ordinate 3 X-ray units."), {"co", "ordinate", "x", "ray", "units"})
        self.assertFalse(R.nearly(frozenset(), frozenset()))

    def test_without_contrast_lists_the_credit_is_plain_chrf(self):
        r = tasks_row(contrast=False)
        s = R.score(r, dumps({"tasks": TASKS_OTHER[1]}))
        self.assertEqual(s["tasks_contrast"], s["tasks_chrf"])
        self.assertGreater(s["tasks_contrast"], 0.0)
        self.assertEqual(R.score(r, dumps(r["answer"]))["tasks_contrast"], 1.0)

    def test_add_contrast(self):
        rows = []
        for i, statements in enumerate([TASKS_OWN] + TASKS_OTHER + [["Teach courses.", "Grade papers."]] * 2):
            rows.append({"id": "r%d" % i, "task": R.T_TASKS,
                         "score": {"unit": "u%d" % min(i, 3), "statements": statements}})
        rows.append({"id": "x", "task": R.T_CHOICE, "score": {"unit": "u9"}})
        R.add_contrast(rows, lambda r, o: o["id"])
        teach = ["Teach courses.", "Grade papers."]
        self.assertEqual(rows[0]["score"]["contrast"], [TASKS_OTHER[0][:2], TASKS_OTHER[1], teach, teach])
        self.assertEqual(len(rows[3]["score"]["contrast"]), 3)            # the other row of its own unit is no contrast
        self.assertNotIn("contrast", rows[5]["score"])
        alone = [{"id": "a", "task": R.T_TASKS, "score": {"unit": "u", "statements": TASKS_OWN}}]
        R.add_contrast(alone, lambda r, o: o["id"])
        self.assertNotIn("contrast", alone[0]["score"])

    def test_other_shapes(self):
        gold = TASKS_OWN[:3]
        for text in (dumps(gold), dumps({"statements": gold}), dumps({"tasks": [{"task": x} for x in gold]}),
                     "```json\n" + dumps({"tasks": gold}) + "\n```",
                     dumps({"tasks": "\n".join("- " + x for x in gold)})):
            self.assertEqual(R.score(self.row, text)["tasks_contrast"], 1.0, text)


class Aliases(unittest.TestCase):
    def test_acronym_after_its_expansion(self):
        def spans(name):
            return R.acronym_spans(R.name_words(name))
        self.assertEqual(spans("Structured query language SQL"), [(0, 3)])
        self.assertEqual(spans("Computer aided design CAD software"), [(0, 3)])
        self.assertEqual(spans("Hypertext markup language HTML"), [(0, 3)])
        self.assertEqual(spans("Extensible markup language XML"), [(0, 3)])
        self.assertEqual(spans("Amazon Web Services AWS CloudFormation"), [(0, 3)])
        self.assertEqual(spans("Avaaz Innovations Computerized Speech Research Environment CSRE"), [(2, 6)])
        self.assertEqual(spans("National Instruments NI Multisim"), [(0, 2)])
        self.assertEqual(spans("Analysis and Visualization of Time Sequences AVTS"), [(0, 6)])
        for name in ("IBM SPSS Statistics", "Microsoft SQL Server", "The MathWorks MATLAB", "Autodesk AutoCAD LT",
                     "Microsoft Windows XP Professional", "SAS", "Dassault Systemes CATIA", "IBM DB2"):
            self.assertEqual(spans(name), [], name)

    def test_name_words_and_proper(self):
        self.assertEqual(R.name_words("The MathWorks MATLAB"), ["MathWorks", "MATLAB"])
        self.assertEqual(R.name_words("A&amp;D Technology iTest"), ["A", "D", "Technology", "iTest"])
        self.assertEqual([R.proper(w) for w in ("Excel", "iTest", "3D", "aided", "e")],
                         [True, True, True, False, False])


class Module(unittest.TestCase):
    def rows(self):
        return [zone_row(4), level_row(6, {6: 6000, 8: 4000}), software_row(),
                choice_row(R.T_CATEGORY, CATEGORIES, "c", R.without_software), choice_row(R.T_CHOICE, STATEMENTS, "f"),
                row(R.T_FROM_TASKS, {"occupation": "Marketing Managers", "soc": "11-2021.00"},
                    {"unit": "11-2021.00", "soc": "11-2021.00", "occupation": target("Marketing Managers")}),
                tasks_row()]

    def test_interface(self):
        self.assertEqual(len(R.TASKS), 6)
        for table in (R.PRIMARY, R.STRICT, R.LENIENT, R.SCORERS, R.ANNOTATORS):
            self.assertEqual(set(table), set(R.TASKS))
        self.assertEqual({r["task"] for r in self.rows()}, set(R.TASKS))

    def test_gold_empty_and_junk(self):
        for r in self.rows():
            gold = R.score(r, r["messages"][1]["content"])
            for name in (R.PRIMARY[r["task"]], R.STRICT[r["task"]], R.LENIENT[r["task"]], "parsed", "format_clean"):
                self.assertEqual(gold[name], 1.0, (r["task"], name))
            for text in JUNK + (None, 5, b"x", ["a"]):
                found = R.score(r, text)
                self.assertEqual(set(found), set(gold), (r["task"], text))
                for name, value in found.items():
                    self.assertEqual(value is None, gold[name] is None, (r["task"], text, name))
                    self.assertTrue(value is None or 0.0 <= value <= 1.0, (r["task"], text, name))
                self.assertIsInstance(R.classes(r, text), dict)
            empty = R.score(r, "")
            self.assertTrue(all(v in (0.0, None) for v in empty.values()), r["task"])

    def test_the_module_loads_without_the_source_data(self):
        import subprocess
        code = ("import sys; from score import us_requirements as R; "
                "bad = [m for m in sys.modules if m.split('.')[0] in ('gold', 'lib', 'evalset', 'mix')]; "
                "sys.exit(1 if bad else 0)")
        env = dict(os.environ, HALO_DATA_ROOT=os.path.join(HERE, "no-such-folder"), PYTHONDONTWRITEBYTECODE="1")
        self.assertEqual(subprocess.call([sys.executable, "-c", code], cwd=os.path.dirname(HERE), env=env), 0)

    def test_degenerate_outputs_are_read_in_under_a_second(self):
        """200 KB of '{', of '[1,' and of an option's text; and the costliest
        answer us-role-tasks reads: n long statements that match nothing."""
        for r in self.rows():
            texts = ["{" * SIZE, "[1," * (SIZE // 3)]
            for option in (STATEMENTS[5], CATEGORIES[2], "f) " + STATEMENTS[5] + "\n", "Adobe InDesign; ",
                           TASKS_OWN[0] + "\n", "c (", '{"choice": "c"} ', '{"tasks": ["' + TASKS_OWN[0] + '"]} ',
                           "a ( "):
                texts.append(option * (SIZE // len(option)))
            texts.append(dumps({"tasks": [("%d zebra quartz " % i) * 60 for i in range(40)]}))
            texts.append(dumps({"software": ["name %d" % i for i in range(3000)]}))
            for text in texts:
                start = time.time()
                R.score(r, text)
                R.classes(r, text)
                self.assertLess(time.time() - start, 1.0, (r["task"], text[:30]))


# ---------------------------------------------------------------------------
# Every eval row of the six tasks
# ---------------------------------------------------------------------------

def digest(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


@lru_cache(maxsize=None)
def gold_rows():
    """(rows, where they came from) or (None, why not)."""
    paths = [os.path.join(OUT, "gold", task, split + ".jsonl") for task in R.TASKS for split in SPLITS]
    try:
        from gold import us_requirements as G
        G.job_zones()
    except (ImportError, OSError) as error:
        return None, "the O*NET source data is not here (%s)" % type(error).__name__
    if all(os.path.exists(p) for p in paths):
        rows = []
        for path in paths:
            with open(path, encoding="utf-8") as f:
                rows += [json.loads(line) for line in f if line.strip()]
        return rows, "files under " + os.path.join(OUT, "gold")
    built, _ = G.build()
    return [r for task in R.TASKS for r in built[task] if r["split"] != "train"], "gold.us_requirements.build()"


@lru_cache(maxsize=None)
def annotated_rows():
    """Every eval row with its 'score' block, the contrast lists chosen as an
    eval builder would (one pool, a hash of the two ids); None without data."""
    rows, _ = gold_rows()
    if rows is None:
        return None
    out = []
    for r in rows:
        r = dict(r)
        r["score"] = R.annotate(r)
        out.append(r)
    R.add_contrast(out, lambda r, o: (digest("contrast:%s:%s" % (r["id"], o["id"])), o["id"]))
    return out


def title_case(text):
    """A text with every word capitalised and the rest of it in lower case;
    a word that holds an HTML entity is left as it is."""
    return " ".join(w if "&" in w else w[:1].upper() + w[1:].lower() for w in text.split(" "))


def recased(value, change):
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [recased(v, change) for v in value]
    if isinstance(value, dict):
        return {k: recased(v, change) for k, v in value.items()}
    return value


def reordered(answer):
    """The answer with its keys, and the items of its lists, in reverse order."""
    return {k: (list(reversed(v)) if isinstance(v, list) else v) for k, v in reversed(list(answer.items()))}


def variants(r):
    """The gold answer written the ways a model that knows it may write it."""
    gold, answer = r["messages"][1]["content"], r["answer"]
    return {
        "gold": gold,
        "code fence": "```json\n" + gold + "\n```",
        "sentence before": "Here is the answer you asked for.\n\n" + gold,
        "keys reordered": dumps(reordered(answer)),
        "title case": dumps(recased(answer, title_case)),
        "upper case": dumps(recased(answer, str.upper)),
        "pretty": json.dumps(answer, ensure_ascii=False, indent=2),
        "after the prompt": r["messages"][0]["content"] + "\n" + gold,
    }


def main_scores(r, output):
    s = R.score(r, output)
    task = r["task"]
    return s[R.PRIMARY[task]], s[R.STRICT[task]], s[R.LENIENT[task]], s["parsed"]


# --- floors: answers that know nothing about the occupation -----------------

NEIGHBOUR = "the answer of the next code in SOC order (a neighbour's, not a know-nothing answer)"
SHUFFLED = "another row's answer (the next row by id)"


def other_row(mine, i, same=lambda a, b: True):
    """The next row of the list about another unit (and `same` as this one)."""
    r = mine[i]
    for k in range(1, len(mine)):
        o = mine[(i + k) % len(mine)]
        if o["score"]["unit"] != r["score"]["unit"] and same(r, o):
            return o
    return r


def other_answers(mine, same=lambda a, b: True):
    """{floor name: outputs}: the gold answer of another row, for each row of
    `mine` (in the gold files' order, which is SOC order). SHUFFLED takes the
    next row by id, a hash: an occupation that has nothing to do with this
    one. NEIGHBOUR takes the next row of the file about another code: the
    next O*NET-SOC code, most often of the same minor group. That one knows
    the family, so it is printed and never held to the bound."""
    by_id = sorted(mine, key=lambda r: r["id"])
    place = {r["id"]: i for i, r in enumerate(by_id)}
    return {
        SHUFFLED: [other_row(by_id, place[r["id"]], same)["messages"][1]["content"] for r in mine],
        NEIGHBOUR: [other_row(mine, i, same)["messages"][1]["content"] for i in range(len(mine))],
    }


def closest_letter(r):
    """The option that shares most content words with the row's input (the
    first among equals)."""
    given = T.soft_words(T.fold(r["score"].get("input") or "", "en"), "en")
    texts = R.option_texts(r)
    return max(sorted(texts), key=lambda x: (len(given & T.soft_words(T.fold(texts[x], "en"), "en")), -ord(x)))


def floor_outputs(task, mine):
    """{floor name: [one output per row of `mine`]}."""
    out = {}
    n = len(mine)
    title = [r["score"].get("input") or "" for r in mine]
    if task == R.T_PREPARATION:
        by_field = defaultdict(list)
        for r in mine:
            by_field[r["score"]["field"]].append(r)
        best = {}
        for field, rows in by_field.items():
            numbers = sorted({c["n"] for r in rows for c in r["score"]["classes"]})
            best[field] = max(numbers, key=lambda k: (
                M.mean(R.score(r, dumps({field: k}))["class_blend"] for r in rows), -k))
        out["constant class (the best one per field)"] = [
            dumps({r["score"]["field"]: best[r["score"]["field"]]}) for r in mine]
        out["title echoed"] = [dumps({r["score"]["field"]: t}) for r, t in zip(mine, title)]
        out["every class of the prompt in one value"] = [
            dumps({r["score"]["field"]: "\n".join(c["text"] for c in r["score"]["classes"])}) for r in mine]
        out.update(other_answers(mine, lambda a, b: a["score"]["field"] == b["score"]["field"]))
    elif task == R.T_SOFTWARE:
        count = Counter(c["name"] for r in mine for c in r["score"]["listed"])
        common = [name for name, _ in sorted(count.items(), key=lambda p: (-p[1], p[0]))[:8]]
        asked = Counter(c["name"] for r in mine for c in r["score"]["listed"][:r["score"]["n"]])
        common_asked = [name for name, _ in sorted(asked.items(), key=lambda p: (-p[1], p[0]))[:8]]
        vendors = Counter(w for r in mine for w in r["score"]["vendors"])
        makers = [w for w, _ in sorted(vendors.items(), key=lambda p: (-p[1], p[0]))[:8]]
        out["the 8 products most listed over the eval rows"] = [
            dumps({"software": common[:r["score"]["n"]]}) for r in mine]
        out["the 8 names most often in a gold answer"] = [
            dumps({"software": common_asked[:r["score"]["n"]]}) for r in mine]
        out["the 35 named products echoed"] = [dumps({"software": r["score"]["over_listed"]}) for r in mine]
        out["the 8 most common vendor names"] = [dumps({"software": makers[:r["score"]["n"]]}) for r in mine]
        out["title echoed"] = [dumps({"software": [t]}) for t in title]
        out["title + ' software'"] = [dumps({"software": [t + " software"]}) for t in title]
        out.update(other_answers(mine))
    elif task in (R.T_CATEGORY, R.T_CHOICE):
        letters = "abcdef"
        best = max(letters, key=lambda x: sum(r["answer"]["choice"] == x for r in mine))
        out["constant letter (the best one: %s)" % best] = [dumps({"choice": best})] * n
        out["the text of option a echoed"] = [dumps({"choice": R.option_texts(r)["a"]}) for r in mine]
        out["the option closest in words to the input, by its text"] = [
            dumps({"choice": R.option_texts(r)[closest_letter(r)]}) for r in mine]
        out["every option of the prompt in one value"] = [
            dumps({"choice": "\n".join("%s) %s" % p for p in sorted(R.option_texts(r).items()))}) for r in mine]
        out["input echoed"] = [dumps({"choice": t}) for t in title]
        out.update(other_answers(mine))
    elif task == R.T_FROM_TASKS:
        units = Counter(r["score"]["unit"] for r in mine)
        code = max(sorted(units), key=lambda u: units[u])
        constant = next(r["messages"][1]["content"] for r in mine if r["score"]["unit"] == code)
        out["constant answer (the code with most rows)"] = [constant] * n
        out["first statement echoed as the occupation"] = [
            dumps({"occupation": r["score"]["text"].split("\n")[0][2:], "soc": ""}) for r in mine]
        out["first six words of the statements as the occupation"] = [
            dumps({"occupation": " ".join(r["score"]["text"].replace("- ", "").split()[:6]), "soc": ""}) for r in mine]
        out.update(other_answers(mine))
    else:
        out["title echoed"] = [dumps({"tasks": [t]}) for t in title]
        out["title echoed n times in other words"] = [
            dumps({"tasks": ["Work as %s (%d)." % (t, k) for k in range(r["score"]["n"])]})
            for r, t in zip(mine, title)]
        out.update(other_answers(mine))
        out["constant list (the first row's answer)"] = [mine[0]["messages"][1]["content"]] * n
    out["the prompt copied out"] = [r["messages"][0]["content"] for r in mine]
    return out


@lru_cache(maxsize=None)
def floors():
    """task -> floor -> {'all' | kind: (mean primary, rows)}."""
    out = {}
    for task in R.TASKS:
        mine = [r for r in annotated_rows() if r["task"] == task]
        out[task] = {}
        for name, outputs in floor_outputs(task, mine).items():
            scores = [(r["score"]["tags"]["kind"], R.score(r, text)[R.PRIMARY[task]]) for r, text in zip(mine, outputs)]
            found = {"all": (M.mean(v for _, v in scores), len(scores))}
            for kind in KINDS:
                values = [v for k, v in scores if k == kind]
                found[kind] = (M.mean(values), len(values))
            out[task][name] = found
    return out


def report():
    rows, where = gold_rows()
    if rows is None:
        print("no rows: " + where)
        return
    print("rows from: %s" % where)
    done = annotated_rows()
    print("\nrows by task and kind")
    for task in R.TASKS:
        kinds = Counter(r["score"]["tags"]["kind"] for r in done if r["task"] == task)
        print("  %-26s %5d  %s" % (task, sum(kinds.values()), dict(sorted(kinds.items()))))
    print("\nfloors: mean primary of answers that know nothing (all rows | %s)" % " | ".join(KINDS))
    for task, found in floors().items():
        print("  %s (%s)" % (task, R.PRIMARY[task]))
        for name, cells in found.items():
            numbers = "  ".join("%.3f" % cells[k][0] if cells[k][0] is not None else "  -  " for k in ("all",) + KINDS)
            flag = "   <-- ABOVE %.1f" % FLOOR_LIMIT if cells["all"][0] > FLOOR_LIMIT else ""
            if not flag and any((cells[k][0] or 0) > FLOOR_LIMIT for k in KINDS):
                flag = "   <-- a kind above %.1f" % FLOOR_LIMIT
            print("    %-58s %s%s" % (name, numbers, flag))
    print("\ntags")
    for task in R.TASKS:
        tags = defaultdict(Counter)
        for r in done:
            if r["task"] == task:
                for tag, value in r["score"]["tags"].items():
                    if tag != "group":
                        tags[tag][value] += 1
        print("  %-26s %s" % (task, {tag: dict(sorted(c.items())) for tag, c in sorted(tags.items())}))
    print("\ntoken ceilings (score.registry.MAX_NEW_TOKENS: at least 256, twice the longest gold answer at 2.5 "
          "characters per token, rounded up to 64)")
    for task in R.TASKS:
        longest = max(len(r["messages"][1]["content"]) for r in done if r["task"] == task)
        need = max(256, int(round(2 * longest / 2.5)))
        print("  %-26s longest answer %5d characters, needs %5d, suggest %5d"
              % (task, longest, need, -(-need // 64) * 64))
    software = [r for r in done if r["task"] == R.T_SOFTWARE]
    listed = [c for r in software for c in r["score"]["listed"]]
    print("\nus-role-software: %d listed products in %d rows, %d with an alias, %d aliases"
          % (len(listed), len(software), sum(1 for c in listed if c["alias"]), sum(len(c["alias"]) for c in listed)))
    seen = {}
    for c in listed:
        if c["alias"]:
            seen.setdefault(c["name"], c["alias"])
    for name in sorted(seen, key=lambda x: digest("alias:" + x))[:40]:
        print("    %-58s %s" % (name, seen[name]))
    print("\nblock size, mean characters of JSON per row")
    for task in R.TASKS:
        sizes = [len(dumps(r["score"])) for r in done if r["task"] == task]
        print("  %-26s %6d" % (task, sum(sizes) // len(sizes)))


@unittest.skipIf(gold_rows()[0] is None, "the six tasks cannot be built here: %s" % gold_rows()[1])
class OnEveryEvalRow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = annotated_rows()
        cls.by_task = defaultdict(list)
        for r in cls.rows:
            cls.by_task[r["task"]].append(r)

    def test_every_task_and_kind_has_rows(self):
        self.assertEqual(set(self.by_task), set(R.TASKS))
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        for task, rows in self.by_task.items():
            self.assertEqual({r["score"]["tags"]["kind"] for r in rows}, set(KINDS), task)

    def test_the_gold_answer_scores_one_however_it_is_written(self):
        for r in self.rows:
            for name, text in variants(r).items():
                self.assertEqual(main_scores(r, text), (1.0, 1.0, 1.0, 1.0), (r["task"], r["id"], name))
            gold = R.score(r, r["messages"][1]["content"])
            self.assertEqual(gold["format_clean"], 1.0, r["id"])
            for name, value in gold.items():
                self.assertTrue(value is None or 0.0 <= value <= 1.0, (r["id"], name))

    def test_an_empty_output_scores_zero(self):
        for r in self.rows:
            gold = R.score(r, r["messages"][1]["content"])
            for text in ("", "   ", None):
                empty = R.score(r, text)
                self.assertEqual(set(empty), set(gold), r["id"])
                self.assertEqual(main_scores(r, text), (0.0, 0.0, 0.0, 0.0), r["id"])
                self.assertTrue(all(v in (0.0, None) for v in empty.values()), r["id"])

    def test_junk_never_raises_and_stays_in_range(self):
        for r in self.rows[::7]:
            for text in JUNK:
                for value in R.score(r, text).values():
                    self.assertTrue(value is None or 0.0 <= value <= 1.0, (r["id"], text))
                R.classes(r, text)

    def test_blocks_are_plain_json_and_hold_what_the_family_holds(self):
        for r in self.rows:
            block = r["score"]
            self.assertEqual(json.loads(json.dumps(block)), block, r["id"])
            self.assertRegex(block["unit"], r"\A\d\d-\d{4}\.\d\d\Z")
            self.assertIn(block["unit"], r["concepts"])
            tags = block["tags"]
            self.assertIn(tags["kind"], KINDS)
            self.assertEqual(tags["kind"] == "unseen-esco-family", r["split"] == "eval_a", r["id"])
            self.assertIn(tags["hard"], ("yes", "no"))
            self.assertEqual(tags["group"], block["unit"][:2])
            self.assertTrue(all(isinstance(v, str) for v in tags.values()), r["id"])
            if r["task"] == R.T_FROM_TASKS:
                self.assertNotIn("input", block)
                self.assertIn(block["text"], r["messages"][0]["content"])
            else:
                self.assertIn(block["input"], r["messages"][0]["content"], r["id"])

    def test_tags_of_each_task(self):
        want = {R.T_PREPARATION: {"field": ("job_zone", "education"), "band": ("family majority", "other class")},
                R.T_SOFTWARE: {"band": ("in demand or hot", "listed only")},
                R.T_CATEGORY: {"band": ("name words point to it", "plain"), "own": tuple("012345"),
                               "spelling": ("closest is right", "plain")},
                R.T_CHOICE: {"same_major": tuple("012345"), "spelling": ("closest is right", "plain")},
                R.T_FROM_TASKS: {"title_word": ("yes", "no")},
                R.T_TASKS: {"band": ("8 statements", "fewer")}}
        for task, rows in self.by_task.items():
            for r in rows:
                tags = r["score"]["tags"]
                self.assertEqual(set(tags), {"kind", "group", "hard"} | set(want[task]), r["id"])
                for tag, values in want[task].items():
                    self.assertIn(tags[tag], values, (r["id"], tag))
        for r in self.by_task[R.T_CHOICE]:
            from gold import us_requirements as G
            others = [c for c in r["concepts"] if c != r["score"]["unit"]]
            same = sum(c[:2] == r["score"]["unit"][:2] for c in others)
            self.assertEqual(r["score"]["tags"]["same_major"], str(same))
            self.assertEqual(G.title(r["score"]["unit"]), r["score"]["input"])
            self.assertEqual(r["score"]["tags"]["hard"] == "yes",
                             same == 5 and r["score"]["tags"]["spelling"] == "plain", r["id"])
        for r in self.by_task[R.T_FROM_TASKS]:
            self.assertEqual(r["score"]["tags"]["hard"] == "yes", r["score"]["tags"]["title_word"] == "no")
        for task in (R.T_CATEGORY, R.T_CHOICE):
            # A floor the gold builder's word rules do not see: the option spelled most like the input.
            right = 0
            for r in self.by_task[task]:
                tags = r["score"]["tags"]
                closest = closest_option(r["score"]["input"], r["score"]["options"], "en") == r["answer"]["choice"]
                self.assertEqual(tags["spelling"], "closest is right" if closest else "plain", r["id"])
                if closest or tags.get("band", "plain") != "plain":
                    self.assertEqual(tags["hard"], "no", r["id"])
                right += closest
            self.assertTrue(0.2 < right / float(len(self.by_task[task])) < 0.4, (task, right))

    def test_the_kind_is_the_requirement_class_of_the_unit(self):
        from gold import us_requirements as G
        for r in self.rows:
            self.assertEqual(r["score"]["tags"]["kind"], G.KINDS[G.req_class(r["score"]["unit"])], r["id"])

    def test_annotate_refuses_a_row_the_builder_does_not_make(self):
        r = {k: v for k, v in self.rows[0].items() if k != "score"}
        self.assertEqual(R.annotate(r), {k: v for k, v in self.rows[0]["score"].items() if k != "contrast"})
        changed = dict(r, answer={"job_zone": 9})
        self.assertRaises(ValueError, R.annotate, changed)
        self.assertRaises(ValueError, R.annotate, dict(r, id="f" * 16))

    def test_product_key_is_the_builders_on_every_name_of_the_file(self):
        from gold import us_requirements as G
        self.assertEqual(R.GENERIC_WORDS, G.GENERIC_WORDS)
        names = list(G.listers())
        self.assertGreater(len(names), 8000)
        for name in names:
            self.assertEqual(R.product_key(name), G.product_key(name), name)
        for name in G.over_listed():
            for r in self.by_task[R.T_SOFTWARE][:3]:
                self.assertIn(R.product_key(name), r["score"]["over_listed"])
                self.assertIn(name, r["messages"][0]["content"])

    def test_the_class_credit_is_the_builders_for_every_class(self):
        from gold import us_requirements as G
        items = R.built_items(G)
        fields = Counter()
        for r in self.by_task[R.T_PREPARATION]:
            it, block = items[r["id"]], r["score"]
            fields[block["field"], block["scale"]] += 1
            for entry in block["classes"]:
                number = entry["n"]
                value = number if block["field"] == "job_zone" else entry["text"]
                s = R.score(r, dumps({block["field"]: value}))
                strict, lenient = G.class_scores(it, number)
                self.assertEqual((s["class_exact"], s["parsed"]), (strict, 1.0), (r["id"], number))
                self.assertAlmostEqual(s["class_lenient"], lenient, places=12, msg=(r["id"], number))
                self.assertEqual(R.read_class(r, dumps({block["field"]: number}))[0], number)
                for form in entry["forms"]:
                    self.assertEqual(R.read_class(r, dumps({block["field"]: form}))[0], number, (r["id"], form))
        self.assertEqual(set(fields), {("job_zone", None), ("education", "RL"), ("education", "RQ")})

    def test_the_strict_software_reading_without_aliases_is_the_builders(self):
        from gold import us_requirements as G
        items = R.built_items(G)
        mine = self.by_task[R.T_SOFTWARE]
        count = Counter(c["name"] for r in mine for c in r["score"]["listed"])
        common = [name for name, _ in count.most_common(8)]
        for i, r in enumerate(mine):
            it = items[r["id"]]
            other = mine[(i + 1) % len(mine)]["answer"]["software"]
            every = [c["name"] for c in r["score"]["listed"]]
            for names in (r["answer"]["software"], other, common, list(G.over_listed()[:5]) + every[:2],
                          every, every[::-1][:r["score"]["n"]], [G.title(it.code)], other + r["answer"]["software"]):
                s = R.score(r, dumps({"software": names}))
                self.assertAlmostEqual(s["f1_key"], G.software_f1(names, it), places=12, msg=(r["id"], names))
                self.assertGreaterEqual(s["f1"] + 1e-12, s["f1_key"])
                self.assertGreaterEqual(s["soft_f1"] + 1e-12, s["f1"])

    def test_aliases_name_one_listed_product(self):
        with_alias = 0
        for r in self.by_task[R.T_SOFTWARE]:
            block = r["score"]
            keys = [c["key"] for c in block["listed"]]
            self.assertEqual(len(set(keys)), len(keys), r["id"])
            self.assertEqual([c["name"] for c in block["listed"][:block["n"]]], r["answer"]["software"])
            self.assertEqual(block["expected"], list(range(block["n"])))
            aliases = [a for c in block["listed"] for a in c["alias"]]
            self.assertEqual(len(set(aliases)), len(aliases), r["id"])
            self.assertFalse(set(aliases) & set(keys), r["id"])
            self.assertFalse((set(aliases) | set(keys)) & set(block["over_listed"]), r["id"])
            self.assertEqual(len(block["over_listed"]), 35)
            for c in block["listed"]:
                self.assertEqual(c["key"], R.product_key(c["name"]))
                with_alias += bool(c["alias"])
                for alias in c["alias"]:
                    s = R.score(r, dumps({"software": [alias]}))
                    self.assertEqual((s["precision"], s["f1_key"]), (1.0, 0.0), (r["id"], alias))
        self.assertGreater(with_alias, 500)

    def test_the_alias_rules_on_names_of_the_file(self):
        from gold import us_requirements as G
        forward, backward, vendors = R.file_aliases(G)
        want = {"Adobe InDesign": {"indesign"}, "Atlassian JIRA": {"jira"}, "Hypertext markup language HTML": {"html"},
                "Extensible markup language XML": {"xml"}, "Microsoft Windows Server": {"windows server"},
                "The MathWorks MATLAB": {"mathworks matlab", "matlab"},
                "National Instruments LabVIEW": {"instruments labview", "labview"},
                "Amazon Web Services AWS CloudFormation": {"aws cloudformation", "cloudformation",
                                                           "web services aws cloudformation"},
                "IBM SPSS Statistics": {"spss statistics"}}
        for name, aliases in want.items():
            self.assertEqual(forward[G.product_key(name)], aliases, name)
        self.assertEqual(vendors[G.product_key("Microsoft Windows Server")], {"microsoft"})
        self.assertEqual(vendors[G.product_key("Hypertext markup language HTML")], set())
        # the tail of many names, an acronym of two expansions, a kind of software: aliases of nothing
        for alias in ("server", "java", "hms", "statistics", "calendar", "c"):
            self.assertNotIn(alias, backward, alias)
        self.assertEqual(backward["photoshop"], {"adobe photoshop"})
        self.assertEqual(backward["rats"], {"estima rats", "estima regression analysis of time series rats"})
        self.assertEqual(backward["bing"], {"microsoft bing"})
        self.assertEqual([R.name_like(G, key) for key in ("bing", "calendar", "c", "adobe indesign")],
                         [True, False, False, True])
        # 'Microsoft Bing' names the listed product 'Bing'; nothing with vendor words names 'Calendar software'
        self.assertEqual(R.alias_keys(G, ["bing", "calendar", "adobe indesign"]),
                         [["microsoft bing"], [], ["indesign"]])
        # an alias two listed products share, and one that is a listed product's own key, name neither
        self.assertEqual(R.alias_keys(G, ["adobe indesign", "indesign"]), [[], []])

    def test_the_choice_rows_read_every_option_by_letter_and_by_text(self):
        for task in (R.T_CATEGORY, R.T_CHOICE):
            for r in self.by_task[task]:
                texts = R.option_texts(r)
                self.assertEqual(sorted(texts), list("abcdef"), r["id"])
                self.assertEqual(r["score"]["letters"], list("abcdef"))
                for letter, text in texts.items():
                    for value in (letter, letter.upper() + ")", text, "%s) %s" % (letter, text), text.upper()):
                        self.assertEqual(R.read_choice(r, dumps({"choice": value}))[0], letter, (r["id"], value))
                self.assertEqual(R.classes(r, dumps(r["answer"])), {"choice": [r["answer"]["choice"]] * 2})

    def test_the_role_tasks_rows(self):
        for r in self.by_task[R.T_TASKS]:
            block = r["score"]
            self.assertEqual([block["statements"][i] for i in block["expected"]], r["answer"]["tasks"], r["id"])
            self.assertEqual(len(block["contrast"]), R.CONTRAST_LISTS, r["id"])
            own = {T.fold(s, "en") for s in block["statements"]}
            for found in block["contrast"]:
                self.assertTrue(found)
                self.assertFalse(own & {T.fold(s, "en") for s in found}, r["id"])
            # any n statements O*NET lists for the code are a complete answer
            last = block["statements"][-block["n"]:]
            self.assertEqual(R.score(r, dumps({"tasks": last}))["tasks_contrast"], 1.0, r["id"])

    def test_the_near_rule_of_the_contrast_lists_is_the_builders(self):
        from gold import us_requirements as G
        self.assertEqual(R.NEAR_PERCENT, G.NEAR_PERCENT)
        texts = [s for r in self.by_task[R.T_TASKS][::4] for s in r["score"]["statements"]]
        for text in texts:
            self.assertEqual(R.statement_words(text), G.words(text), text)
        for a, b in zip(texts, texts[1:]):
            self.assertEqual(R.nearly(R.statement_words(a), R.statement_words(b)), G.near(G.words(a), G.words(b)))

    def test_no_floor_is_above_one_half(self):
        """Know-nothing answers, over all rows of a task. `report` prints
        every number, per kind too; this holds only the bound."""
        for task, found in floors().items():
            for name, cells in found.items():
                if name != NEIGHBOUR:
                    self.assertLessEqual(cells["all"][0], FLOOR_LIMIT, (task, name))
            self.assertEqual(found["the prompt copied out"]["all"][0], 0.0, task)
        for task in (R.T_SOFTWARE, R.T_TASKS):
            self.assertEqual(floors()[task]["title echoed"]["all"][0], 0.0, task)
        self.assertEqual(floors()[R.T_SOFTWARE]["the 35 named products echoed"]["all"][0], 0.0)
        for task in (R.T_CATEGORY, R.T_CHOICE):
            self.assertEqual(floors()[task]["every option of the prompt in one value"]["all"][0], 0.0)
        self.assertEqual(floors()[R.T_PREPARATION]["title echoed"]["all"][0], 0.0)

    def test_scoring_one_built_row_of_each_task_is_fast_on_degenerate_outputs(self):
        for task, rows in self.by_task.items():
            r = max(rows, key=lambda x: len(dumps(x["score"])))
            option = (R.option_texts(r).get("a") or r["messages"][1]["content"]) + "\n"
            for text in ("{" * SIZE, "[1," * (SIZE // 3), option * (SIZE // len(option)),
                         dumps({"tasks": [("%d zebra quartz " % i) * 60 for i in range(40)]})):
                start = time.time()
                R.score(r, text)
                R.classes(r, text)
                self.assertLess(time.time() - start, 1.0, (task, text[:30]))


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        unittest.main()
