"""Tests of evalset.build, evalset.sources and of the files they write.

The first part tests the choosing rules on made-up values and needs nothing
on disk beyond the code. The second part needs the source data (ESCO, O*NET)
and skips without it. The third part checks the built files under out/eval
and skips when they are absent; the checks against out/gold, the training
mix, the source data and a fresh build skip when those are absent too.

Each test of a rule that an audit found missing says which behaviour it pins.
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from score import metrics as M
from score import registry
from score import text as T
from score import us_requirements as R

try:
    from evalset import build as B
    from evalset import sources as S
except (ImportError, OSError) as error:          # the build side needs lib; scoring does not
    B = S = None

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HALO_OUT", os.path.join(os.path.dirname(HERE), "out"))
EVAL = os.path.join(OUT, "eval")
FILES = {side: os.path.join(EVAL, side + ".jsonl") for side in ("test", "dev")}
MANIFEST = os.path.join(EVAL, "manifest.json")
GOLD = os.path.join(OUT, "gold")
KINDS = ("unseen-family", "unseen-occupation", "held-out-skill", "unseen-esco-family", "unseen-esco-occupation",
         "seen-occupation")
ESCO_KINDS = KINDS[:3]
PROSE = ("describe-occupation", "skill-describe", "us-describe-occupation")
INPUT_IS_A_LABEL = ("title-normalise", "title-pivot", "skill-normalise", "us-title-normalise")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def built():
    return all(os.path.exists(p) for p in list(FILES.values()) + [MANIFEST])


def have_gold():
    return all(os.path.exists(os.path.join(GOLD, task, "eval_b.jsonl")) for task in registry.TASKS)


def have_sources():
    try:
        from lib import esco
        from gold import us_titles
        esco.occupations("en")
        us_titles.onet()
    except (ImportError, OSError):
        return False
    return have_gold() and os.path.exists(os.path.join(OUT, "reports", "gold-requirements-scoring.jsonl"))


@unittest.skipIf(B is None, "evalset.build cannot be imported here")
class Rules(unittest.TestCase):
    def row(self, n, task="skill-relevance", lang="en", unit="u", answer=None):
        answer = "a" * 35 if answer is None else answer
        return {"id": "%016x" % n, "task": task, "lang": lang, "answer": answer, "score": {"unit": unit},
                "messages": [{"role": "user", "content": "u" * 70}, {"role": "assistant", "content": answer}]}

    def test_about_a_fifth_of_the_keys_are_dev(self):
        sides = [B.side_of_key("isco3:%d" % i) for i in range(4000)]
        self.assertEqual(set(sides), set(B.SIDES))
        share = sides.count("dev") / 4000.0
        self.assertGreater(share, 0.17)
        self.assertLess(share, 0.23)
        self.assertEqual(B.side_of_key("skill:x"), B.side_of_key("skill:x"))

    def test_rank_is_a_fixed_order_that_ignores_file_order(self):
        rows = [self.row(i) for i in range(50)]
        ordered = sorted(rows, key=B.rank)
        self.assertEqual(sorted(reversed(rows), key=B.rank), ordered)
        self.assertNotEqual([r["id"] for r in ordered], [r["id"] for r in rows])

    def test_caps(self):
        self.assertEqual(B.cap("title-normalise", "test"), B.CAPS["test"])
        self.assertEqual(B.cap("role-requirements", "dev"), B.TASK_CAPS["role-requirements"]["dev"])
        self.assertLess(B.cap("role-requirements", "test"), B.cap("title-normalise", "test"))

    def test_budget_uses_one_ceiling_per_task(self):
        """Audit: the limit of new tokens was derived per file from the
        longest answer in it, so dev and test differed and a short task got
        32 tokens. It is now score.registry.MAX_NEW_TOKENS, whatever the rows."""
        found = B.budget([self.row(i) for i in range(10)])
        self.assertEqual(found["rows"], 10)
        task = found["tasks"]["skill-relevance"]
        self.assertEqual((task["prompt_chars"], task["answer_chars"], task["longest_answer_chars"]), (700, 350, 35))
        self.assertEqual((found["prompt_tokens_estimate"], found["answer_tokens_estimate"]), (280, 140))
        self.assertEqual(task["max_new_tokens"], registry.MAX_NEW_TOKENS["skill-relevance"])
        self.assertEqual(found["output_tokens_if_every_answer_hits_its_ceiling"],
                         10 * registry.MAX_NEW_TOKENS["skill-relevance"])
        self.assertIn("ceiling", found["how"])
        self.assertIn("Thinking must be off", found["how"])

    def test_distractors_are_other_concepts_of_the_same_task_and_language(self):
        rows = [self.row(i, "skill-describe", lang, "unit-%d" % (i // 2), "text %d" % (i // 2))
                for i, lang in enumerate(["en"] * 16 + ["es"] * 2)]
        rows.append(self.row(99, "skill-normalise", "en", "x", "not prose"))
        B.add_distractors(rows)
        english = rows[0]["score"]["distractors"]
        self.assertEqual(len(english), B.DISTRACTORS)
        self.assertEqual(len(set(english)), B.DISTRACTORS)
        self.assertNotIn("text 0", english)                    # never the row's own reference
        self.assertTrue(all(t.startswith("text ") for t in english))
        self.assertNotIn("distractors", rows[16]["score"])     # the only Spanish concept: nothing to compare with
        self.assertNotIn("distractors", rows[-1]["score"])     # not a prose task
        again = [dict(r, score={"unit": r["score"]["unit"]}) for r in reversed(rows)]
        B.add_distractors(again)
        self.assertEqual(again[-1]["score"]["distractors"], english)      # the order of the rows does not matter

    def test_a_near_duplicate_of_the_reference_is_no_distractor(self):
        """Audit: 40 distractors were the row's own reference with one word
        changed (the archaeology lecturer against the sociology lecturer)."""
        text = ("Lecturers are subject professors, teachers, or lecturers who instruct students who have obtained "
                "an upper secondary education diploma in their own specialised field of study, %s.")
        rows = [self.row(0, "describe-occupation", "en", "u0", text % "archaeology"),
                self.row(1, "describe-occupation", "en", "u1", text % "sociology")]
        rows += [self.row(i, "describe-occupation", "en", "u%d" % i, "A quite different text, number %d." % i)
                 for i in range(2, 9)]
        B.add_distractors(rows)
        self.assertGreater(M.chrf(rows[0]["answer"], rows[1]["answer"]), B.NEAR_DUPLICATE)
        self.assertNotIn(rows[1]["answer"], rows[0]["score"]["distractors"])
        self.assertNotIn(rows[0]["answer"], rows[1]["score"]["distractors"])
        self.assertEqual(len(rows[0]["score"]["distractors"]), B.DISTRACTORS)

    def test_contrast_lists_ignore_the_order_of_the_rows_and_other_tasks(self):
        def row(n, unit, task=R.T_TASKS):
            return {"id": "%016x" % n, "task": task, "lang": "en", "score": {
                "unit": unit, "statements": ["%s %s %s" % (chr(97 + n % 26) * 3, x * 4, chr(98 + n % 25) * 5)
                                             for x in "abc"]}}
        rows = [row(i, "11-%04d.00" % (i // 2)) for i in range(20)] + [row(99, "11-9999.00", R.T_CHOICE)]
        B.add_contrast(rows)
        first = rows[0]["score"]["contrast"]
        self.assertEqual(len(first), R.CONTRAST_LISTS)
        texts = {t for found in first for t in found}
        self.assertFalse(texts & {t for i in (0, 1, 20) for t in rows[i]["score"]["statements"]})
        self.assertNotIn("contrast", rows[-1]["score"])
        again = [row(i, "11-%04d.00" % (i // 2)) for i in reversed(range(20))]
        B.add_contrast(again)
        self.assertEqual(again[-1]["score"]["contrast"], first)

    def test_cells_are_per_field_in_us_preparation_only(self):
        real, S.kind_of = S.kind_of, lambda r: "seen-occupation"
        try:
            self.assertEqual(B.cell_of({"task": R.T_PREPARATION, "lang": "en", "answer": {"job_zone": 4}}),
                             ("en", "seen-occupation", "job_zone"))
            self.assertEqual(B.cell_of({"task": R.T_CHOICE, "lang": "en", "answer": {"choice": "a"}}),
                             ("en", "seen-occupation"))
        finally:
            S.kind_of = real

    def test_missing_sources_stop_with_a_message(self):
        """Audit: without the source data the build died in a traceback that
        named neither HALO_DATA_ROOT nor what to run first."""
        with tempfile.TemporaryDirectory() as empty:
            env = dict(os.environ, HALO_DATA_ROOT=empty, PYTHONDONTWRITEBYTECODE="1")
            done = subprocess.run([sys.executable, "-m", "evalset.build", "--check"], env=env,
                                  cwd=os.path.dirname(HERE), capture_output=True, text=True)
        self.assertEqual(done.returncode, 2, done.stderr[-400:])
        self.assertIn("HALO_DATA_ROOT", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_command_line_reads_its_arguments(self):
        """Audit: --help and an unknown flag rebuilt and overwrote out/eval."""
        for argv in (["--help"], ["--no-such-flag"]):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    B.main(argv)
            self.assertEqual(stopped.exception.code, 0 if argv == ["--help"] else 2)

    def test_what_the_prompt_shows_is_taken_out_of_the_accepted_forms(self):
        """Audit: only the forms literally in the prompt were taken out, so
        the input in the other gender, or as a 'masculine/feminine' pair,
        still earned full credit (0.67 in Spanish title-normalise)."""
        prompt = S.padded('Normaliza "mediador de seguros" y los "analistas de datos".', "es")
        found = S.forms_target(
            ["corredor de seguros/corredora de seguros"],
            ["mediador de seguros", "mediadora de seguros", "agente de seguros/agenta de seguros",
             "analista de datos", "asesor de seguros"], "es", prompt)
        self.assertIn("corredora de seguros", found["pref"])
        # written, its other gender, and a plural of something written: all out.
        for form in ("mediador de seguros", "mediadora de seguros", "analista de datos"):
            self.assertNotIn(form, found["alt"], form)
        self.assertEqual(found["alt"], ["agenta de seguros", "agenta de seguros agente de seguros",
                                        "agente de seguros", "agente de seguros agenta de seguros",
                                        "asesor de seguros"])
        # A pair goes out whole when one half is written.
        pair = S.forms_target(["x"], ["mediador de seguros/mediadora de seguros"], "es", prompt)
        self.assertEqual(pair["alt"], [])
        # A preferred form stays, also when the prompt holds it.
        kept = S.forms_target(["mediador de seguros"], [], "es", prompt)
        self.assertEqual(kept["pref"], ["mediador de seguros"])
        # Without a prompt nothing is taken out.
        self.assertIn("mediadora de seguros", S.forms_target(["x"], ["mediadora de seguros"], "es")["alt"])


@unittest.skipUnless(B is not None and have_sources(), "the source data or out/gold is not here")
class Sources(unittest.TestCase):
    def test_family_keys_follow_the_split(self):
        from lib.split import EVAL_A, EVAL_B, TRAIN, occupation_split
        split = occupation_split()
        seen = {}
        for uri, part in sorted(split.items()):
            key = S.family_key(uri)
            if part == TRAIN:
                self.assertIsNone(key)
            elif part == EVAL_A:
                self.assertEqual(key, "isco3:" + S.minor_group(uri))
            else:
                self.assertTrue(key.startswith("root:"), key)
            seen.setdefault(part, set()).add(key)
        self.assertEqual(len(seen[EVAL_A]), 11)                # the eleven held-out ISCO-08 minor groups
        self.assertGreater(len(seen[EVAL_B]), 50)

    def test_a_title_that_is_also_a_label_of_a_seen_occupation(self):
        """Audit: 'laundry and dry-cleaning supervisor' (held out) has a train
        twin that differs by a hyphen and has another answer."""
        from lib.split import TRAIN, occupation_split
        split = occupation_split()
        owners = S.label_owners(S.OCCUPATION, "en")
        twins = owners[T.loose_key("laundry and dry-cleaning supervisor", "en")]
        self.assertGreater(len(twins), 1)
        held = [u for u in twins if split[u] != TRAIN]
        self.assertTrue(held)
        self.assertTrue(S.seen_twin(S.OCCUPATION, "en", "laundry and dry-cleaning supervisor", held))
        self.assertTrue(S.seen_twin(S.OCCUPATION, "en", "Laundry and dry cleaning supervisor", held))
        self.assertFalse(S.seen_twin(S.OCCUPATION, "en", "a title no occupation has", held))
        self.assertFalse(S.seen_twin(S.OCCUPATION, "en", "laundry and dry-cleaning supervisor", list(twins)))

    def test_a_title_two_held_out_occupations_share_or_a_plural_apart(self):
        """Audit: 'sous chef' is a label of two held-out occupations, so its
        row had one gold answer of two; 'knit designer' is 'knits designer',
        a label of another occupation, a plural apart. The twin rule looked
        at train concepts and at folded strings only."""
        owners = S.label_owners(S.OCCUPATION, "en")
        chefs = sorted(owners[T.loose_key("sous chef", "en")])
        self.assertGreater(len(chefs), 1)
        self.assertTrue(S.seen_twin(S.OCCUPATION, "en", "sous chef", chefs[:1]))
        self.assertFalse(S.seen_twin(S.OCCUPATION, "en", "sous chef", chefs))
        knits = owners[T.loose_key("knits designer", "en")]
        self.assertEqual(knits, owners[T.loose_key("knit designer", "en")])
        self.assertGreater(len(knits), 1)

    def test_the_preferred_labels_of_other_concepts_near_a_target(self):
        """Audit: the lenient reading paid for the preferred label of another
        occupation of the same family. A target lists them."""
        uri, = S.pref_owners(S.OCCUPATION, "en")[T.fold("landscape gardener", "en")]
        found = S.target(S.OCCUPATION, "en", uri, other=True)
        own = {T.loose_key(f, "en") for f in found["pref"] + found["alt"]}
        self.assertIn("landscape designer", found["other"])
        self.assertFalse(own & set(found["other"]))
        self.assertEqual(found["other"], sorted(set(found["other"])))
        self.assertNotIn("other", S.target(S.OCCUPATION, "en", uri))
        self.assertEqual(M.label_credit("landscape designer", found, "en"), (0.0, 0.0, 0.0))
        self.assertGreater(M.label_credit("landscape and garden worker", found, "en")[2], 0.0)
        # One gender at a time: either half, or the pair, of another occupation's label is barred.
        geo, = S.pref_owners(S.OCCUPATION, "pt")[T.fold("Geólogo de exploração", "pt")]
        pt = S.target(S.OCCUPATION, "pt", geo, other=True)
        self.assertIn("geologo", pt["other"])
        self.assertIn("geologa", pt["other"])
        self.assertEqual(M.label_credit("Geólogo/Geóloga", pt, "pt"), (0.0, 0.0, 0.0))
        self.assertEqual(M.label_credit("Geóloga de exploração", pt, "pt"), (1.0, 1.0, 1.0))
        # For a list: only labels above the overlap an item needs to earn any.
        wide = S.other_labels(S.OCCUPATION, "en", [uri], [found])
        narrow = S.other_labels(S.OCCUPATION, "en", [uri], [found], M.SOFT_MIN, above=True)
        self.assertLess(set(narrow), set(wide))

    def test_us_accept_lists_leave_out_a_title_listed_under_two_codes(self):
        """Audit: 'Core Drill Operator Helper' is listed under 47-3019.00 and
        47-5081.00 and was accepted for the first."""
        from gold import us_titles as G
        from score import us as U
        exact, loose = U.listed_forms(G)
        form = T.fold("Core Drill Operator Helper", "en")
        self.assertGreater(len(exact[form]), 1)
        for code in sorted(exact[form]):
            target = U.code_target(S, G, code, S.padded("no title here", "en"))
            self.assertNotIn(form, target["alt"], code)
            for alt in target["alt"]:
                self.assertEqual(exact[alt], {code}, (code, alt))
                self.assertEqual(loose[T.loose_key(alt, "en", bag=True)], {code}, (code, alt))


@unittest.skipUnless(built(), "out/eval is not built")
class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {side: read(path) for side, path in FILES.items()}
        with open(MANIFEST, encoding="utf-8") as f:
            cls.manifest = json.load(f)

    def test_manifest_describes_the_files(self):
        for side, path in FILES.items():
            with open(path, "rb") as f:
                data = f.read()
            info = self.manifest["files"][side + ".jsonl"]
            self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest(), side)
            self.assertEqual(info["bytes"], len(data), side)
            self.assertEqual(info["rows"], len(self.rows[side]), side)
            total = sum(n for by_split in info["rows_by_task_split_lang"].values()
                        for by_lang in by_split.values() for n in by_lang.values())
            self.assertEqual(total, len(self.rows[side]), side)
            self.assertEqual(sum(info["rows_by_kind"].values()), len(self.rows[side]), side)
            self.assertEqual(sum(info["rows_by_headline_group"].values())
                             + sum(info["rows_outside_the_headline"].values()), len(self.rows[side]), side)
            self.assertEqual(set(info["rows_outside_the_headline"]), set(registry.OUTSIDE), side)
            self.assertEqual(info["clusters"], len({r["score"]["cluster"] for r in self.rows[side]}), side)
        self.assertEqual(self.manifest["primary_metric"], registry.PRIMARY)
        self.assertEqual(self.manifest["strict_metric"], registry.STRICT)
        self.assertEqual(self.manifest["lenient_metric"], registry.LENIENT)
        self.assertEqual(self.manifest["headline_groups"], list(registry.GROUPS))
        self.assertEqual(self.manifest["headline_group_of_task"], registry.GROUP)
        self.assertEqual(self.manifest["tasks_outside_the_headline"], list(registry.OUTSIDE))
        self.assertEqual(self.manifest["scorer_version"], registry.VERSION)

    def test_one_token_ceiling_for_dev_and_test(self):
        """Audit: role-requirements had 992 in test and 704 in dev."""
        self.assertEqual(self.manifest["max_new_tokens"], registry.MAX_NEW_TOKENS)
        for side in FILES:
            for task, found in self.manifest["files"][side + ".jsonl"]["generation_budget"]["tasks"].items():
                self.assertEqual(found["max_new_tokens"], registry.MAX_NEW_TOKENS[task], (side, task))
                need = 2 * found["longest_answer_chars"] / registry.CHARS_PER_TOKEN
                self.assertGreaterEqual(found["max_new_tokens"], need, (side, task))

    def test_no_path_of_this_machine_in_the_manifest(self):
        with open(MANIFEST, encoding="utf-8") as f:
            text = f.read()
        here = os.path.dirname(HERE)
        for place in (os.path.expanduser("~"), here, os.path.dirname(here), os.path.realpath(OUT)):
            self.assertNotIn(place, text)

    def test_rows_keep_the_gold_format_and_carry_a_score_block(self):
        keys = {"id", "task", "lang", "split", "messages", "concepts", "source", "answer", "score"}
        for side, rows in self.rows.items():
            for r in rows:
                self.assertEqual(set(r), keys, r["id"])
                self.assertIn(r["split"], ("eval_a", "eval_b"), r["id"])
                self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"], r["id"])
                tags = r["score"]["tags"]
                self.assertIn(tags["kind"], KINDS, r["id"])
                self.assertEqual(tags["kind"] in KINDS[3:], r["task"].startswith("us-"), r["id"])
                if tags["kind"] == "seen-occupation":
                    self.assertIn(r["task"], R.TASKS, r["id"])
                    self.assertEqual(r["split"], "eval_b", r["id"])
                self.assertEqual(r["score"]["cluster"].startswith("onet-req:"), tags["kind"] == "seen-occupation",
                                 r["id"])
                self.assertIn(tags["hard"], ("yes", "no"), r["id"])
                self.assertTrue(r["score"]["unit"], r["id"])
                self.assertRegex(r["score"]["cluster"], r"\A(isco:\d{3}|skill:http.+|onet-req:\d\d-\d{4})\Z", r["id"])

    def test_dev_and_test_share_no_row_and_no_concept_a_row_is_about(self):
        """Audit: the side followed the first of a row's sorted concepts, so
        230 units were on both sides and 17% of the test rows were about a
        concept dev also asks about. A row that names exactly one ESCO
        concept is held out for that concept: none of those is on both sides."""
        dev, test = self.rows["dev"], self.rows["test"]
        self.assertFalse({r["id"] for r in dev} & {r["id"] for r in test})
        self.assertFalse({r["messages"][0]["content"] for r in dev} & {r["messages"][0]["content"] for r in test})
        for side, rows in self.rows.items():
            self.assertEqual(len({r["id"] for r in rows}), len(rows), side)

        def about(rows):
            return {r["concepts"][0] for r in rows if len(r["concepts"]) == 1 and "/esco/" in r["concepts"][0]}
        self.assertGreater(len(about(dev)), 200)
        self.assertFalse(about(dev) & about(test))
        shared = self.manifest["dev_and_test"]
        self.assertEqual((shared["ids_shared"], shared["placement_keys_shared"], shared["held_out_units_shared"]),
                         (0, 0, 0))

    @unittest.skipUnless(B is not None and have_sources(), "the source data or out/gold is not here")
    def test_no_held_out_family_or_unit_is_on_both_sides(self):
        """The same with the split itself: every held-out occupation a row
        names (or a US code is mapped to) belongs to a family that is on one
        side only, and so does every held-out concept a row is about."""
        dev, test = self.rows["dev"], self.rows["test"]
        self.assertFalse(B.keys_of(dev) & B.keys_of(test))
        self.assertFalse(B.held_out_units(dev) & B.held_out_units(test))
        self.assertGreater(len(B.held_out_units(test)), 1000)
        from lib.split import TRAIN, occupation_split
        split = occupation_split()
        families = {}
        for side, rows in self.rows.items():
            for r in rows:
                self.assertEqual(B.side_of(r), side, r["id"])
                self.assertEqual(S.cluster_of(r), r["score"]["cluster"], r["id"])
                for uri in S.row_occupations(r):
                    if split[uri] != TRAIN:
                        self.assertEqual(families.setdefault(S.family_key(uri), side), side, r["id"])
        # What is shared on purpose is counted, all of it (audit: the manifest named the 82 skills that
        # lists of both sides hold, not the skills a row of one side is about and a list of the other names).
        shared = self.manifest["dev_and_test"]
        lists = B.list_skills(dev) & B.list_skills(test)
        self.assertEqual(shared["held_out_skills_named_in_requirement_lists_of_both"], len(lists))
        about_dev, about_test = B.subject_skills(dev), B.subject_skills(test)
        self.assertFalse(about_dev & about_test)
        self.assertEqual(shared["held_out_skills_a_row_is_about_on_both_sides"], 0)
        self.assertEqual(shared["held_out_skills_a_dev_row_is_about_named_in_test_lists"],
                         len(about_dev & B.list_skills(test)))
        self.assertEqual(shared["held_out_skills_a_test_row_is_about_named_in_dev_lists"],
                         len(about_test & B.list_skills(dev)))
        self.assertEqual(shared["held_out_skills_on_both_sides_in_any_of_these_ways"],
                         len(lists | (about_dev & B.list_skills(test)) | (about_test & B.list_skills(dev))))
        self.assertGreater(shared["held_out_skills_on_both_sides_in_any_of_these_ways"], len(lists))

    @unittest.skipUnless(B is not None and have_sources(), "the source data or out/gold is not here")
    def test_no_input_is_also_a_label_of_a_seen_concept(self):
        """Audit: one test row and three more gold eval rows had a train twin
        that differs by a hyphen and has another answer."""
        for rows in self.rows.values():
            for r in rows:
                self.assertFalse(B.is_twin(r), r["id"])
        inputs = {T.fold(r["score"]["input"], "en") for rows in self.rows.values() for r in rows
                  if r["task"] in ("title-normalise", "title-pivot") and r["lang"] == "en"}
        for title in ("laundry and dry-cleaning supervisor", "mind reader", "palm reader",
                      "mattress-making machine operator"):
            self.assertNotIn(T.fold(title, "en"), inputs, title)
        for title in ("sous chef", "knit designer"):                        # two held-out owners; a plural apart
            self.assertNotIn(T.fold(title, "en"), inputs, title)
        left_out = self.manifest["rows_left_out"]
        self.assertGreaterEqual(sum(v.get(B.TWIN, 0) for v in left_out.values()), 13)

    def test_no_accepted_form_is_the_input_in_another_gender_or_number(self):
        """Audit: in 157 of 200 Spanish and 137 of 200 Portuguese
        title-normalise rows an accepted alternative was the gender twin of
        the input. Checked here with the scorer's own functions, on every
        row whose input is itself a label."""
        checked = 0
        for rows in self.rows.values():
            for r in rows:
                if r["task"] not in INPUT_IS_A_LABEL:
                    continue
                block, lang = r["score"], r["lang"]
                given = T.readings(block["input"], lang)
                targets = [block[k] for k in ("occupation", "skill") if isinstance(block.get(k), dict)]
                targets += [t for field, t in (block.get("targets") or {}).items() if field == lang]
                bag = r["task"].startswith("us-")
                for target in targets:
                    for form in target["alt"]:
                        for g in given:
                            self.assertNotEqual(form, g, r["id"])
                            self.assertFalse(T.gender_twin(form, g), (r["id"], form))
                            if not bag:
                                self.assertNotEqual(T.loose_key(form, lang), T.loose_key(g, lang), (r["id"], form))
                    checked += 1
        self.assertGreater(checked, 1000)

    def requirement_rows(self, side, task=None):
        return [r for r in self.rows[side] if r["task"] in ([task] if task else R.TASKS)]

    def test_no_requirements_row_shares_its_subject_with_the_other_side(self):
        """Decided: every us-requirements row of one occupation (six tasks,
        '.00' and '.01' codes together) is on one side; dev and test share no
        subject code. What they may share, a code that gave a wrong option,
        is counted in the manifest."""
        about = {side: {r["score"]["unit"] for r in self.requirement_rows(side)} for side in FILES}
        self.assertFalse(about["dev"] & about["test"])
        seen = {side: {r["score"]["unit"][:7] for r in self.requirement_rows(side)
                       if r["score"]["tags"]["kind"] == "seen-occupation"} for side in FILES}
        self.assertFalse(seen["dev"] & seen["test"])
        self.assertGreater(min(len(v) for v in seen.values()), 20)
        # No older US row asks a seen code: its title and description are in training.
        seen_codes = {r["score"]["unit"] for side in FILES for r in self.requirement_rows(side)
                      if r["score"]["tags"]["kind"] == "seen-occupation"}
        others = {r["score"]["unit"] for rows in self.rows.values() for r in rows if r["task"] not in R.TASKS}
        self.assertFalse(seen_codes & others)
        shared = self.manifest["dev_and_test"]
        self.assertEqual(shared["onet_codes_a_requirements_row_is_about"], {k: len(v) for k, v in about.items()})
        self.assertEqual(shared["onet_codes_a_requirements_row_is_about_on_both_sides"], 0)
        offered = {side: {c for r in self.requirement_rows(side, R.T_CHOICE) for c in r["concepts"]
                          if c != r["score"]["unit"]} for side in FILES}
        self.assertEqual(shared["onet_codes_a_dev_row_is_about_that_gave_a_test_row_a_wrong_option"],
                         len(about["dev"] & offered["test"]))
        self.assertEqual(shared["onet_codes_a_test_row_is_about_that_gave_a_dev_row_a_wrong_option"],
                         len(about["test"] & offered["dev"]))
        self.assertIn("seen_onet_codes_mapped_in_part_to_an_esco_family_of_the_other_side", shared)

    def test_the_cluster_of_a_seen_code_row_is_its_six_digit_code(self):
        for side in FILES:
            for r in self.requirement_rows(side):
                block = r["score"]
                if block["tags"]["kind"] == "seen-occupation":
                    self.assertEqual(block["cluster"], "onet-req:" + block["unit"][:7], r["id"])
                self.assertIn(block["unit"], r["concepts"], r["id"])

    @unittest.skipUnless(B is not None and have_sources(), "the source data or out/gold is not here")
    def test_the_kind_and_the_keys_of_a_requirements_row_follow_the_code_it_is_about(self):
        """In us-task-choice the five codes that gave the wrong options decide nothing."""
        from gold import us_requirements as G
        others = 0
        for side in FILES:
            for r in self.requirement_rows(side):
                unit = r["score"]["unit"]
                bare = {k: v for k, v in r.items() if k != "score"}
                self.assertEqual(S.subject_code(bare), unit, r["id"])
                self.assertEqual(S.kind_of(bare), r["score"]["tags"]["kind"], r["id"])
                self.assertEqual((S.kind_of(bare) == "seen-occupation"), G.req_class(unit) == "seen", r["id"])
                key, more = S.placement(bare)
                if G.req_class(unit) == "seen":
                    self.assertEqual((key, more), ("onet-req:" + unit[:7], []), r["id"])
                else:
                    families = sorted({k for k in map(S.family_key, S.row_occupations(bare)) if k})
                    self.assertEqual([key] + more, families, r["id"])
                others += len({G.req_class(c) for c in r["concepts"]}) > 1
        self.assertGreater(others, 20)                         # rows whose wrong options are of another class
        with self.assertRaises(ValueError):
            S.subject_code({"id": "0" * 16, "task": R.T_CHOICE, "concepts": ["11-2021.00", "11-3031.00"]})

    @unittest.skipUnless(B is not None and have_sources(), "the source data or out/gold is not here")
    def test_the_six_tasks_need_no_twin_rule(self):
        """An O*NET-SOC title names one code, also up to punctuation, a
        plural or a spelling variant; a product is asked once; and no
        statement shown as the answer is another code's, loosely read."""
        from gold import us_requirements as G
        titles = {}
        for code in G.job_zones():
            titles.setdefault(T.loose_key(G.title(code), "en"), set()).add(code)
        self.assertEqual([v for v in titles.values() if len(v) > 1], [])
        owners = {}
        for code, found in G.statements().items():
            for st in found:
                owners.setdefault(T.loose_key(st.text, "en"), set()).add(code)
        products = {}
        for side in FILES:
            for r in self.requirement_rows(side):
                unit = r["score"]["unit"]
                if r["task"] == R.T_CATEGORY:
                    products.setdefault(R.product_key(r["score"]["input"]), []).append(r["id"])
                texts = []
                if r["task"] == R.T_CHOICE:
                    texts = [R.option_texts(r)[r["answer"]["choice"]]]
                elif r["task"] == R.T_FROM_TASKS:
                    texts = [line[2:] for line in r["score"]["text"].split("\n")]
                for text in texts:
                    self.assertEqual(owners[T.loose_key(text, "en")], {unit}, (r["id"], text))
        self.assertEqual([v for v in products.values() if len(v) > 1], [])

    def test_role_tasks_rows_carry_contrast_lists_of_their_own_side(self):
        for side in FILES:
            mine = self.requirement_rows(side, R.T_TASKS)
            listed = {}
            for r in mine:
                for text in r["score"]["statements"]:
                    listed.setdefault(text, set()).add(r["score"]["unit"])
            for r in mine:
                block = r["score"]
                self.assertEqual(len(block["contrast"]), R.CONTRAST_LISTS, r["id"])
                own = [R.statement_words(s) for s in block["statements"]]
                for found in block["contrast"]:
                    self.assertTrue(found, r["id"])
                    units = set.intersection(*[listed[text] for text in found])
                    self.assertTrue(units - {block["unit"]}, r["id"])          # one other row of this side
                    for text in found:
                        self.assertNotIn(text, block["statements"], r["id"])
                        self.assertFalse(any(R.nearly(R.statement_words(text), w) for w in own), (r["id"], text))
            for r in self.rows[side]:
                if r["task"] != R.T_TASKS:
                    self.assertNotIn("contrast", r["score"], r["id"])

    def test_prose_rows_carry_distractors_of_their_own_side(self):
        for side, rows in self.rows.items():
            answers = {}
            for r in rows:
                if r["task"] in PROSE:
                    answers.setdefault((r["task"], r["lang"]), set()).add(r["answer"])
            for r in rows:
                found = r["score"].get("distractors")
                if r["task"] not in PROSE:
                    self.assertIsNone(found, r["id"])
                    continue
                pool = answers[(r["task"], r["lang"])]
                if len(pool) > 5:
                    self.assertEqual(len(found), 5, r["id"])
                for text in found or ():
                    self.assertIn(text, pool, r["id"])
                    self.assertNotEqual(text, r["answer"], r["id"])
                    self.assertLessEqual(M.chrf(text, r["answer"]), 0.8, r["id"])     # no near-duplicate

    def test_the_manifest_carries_the_credits_and_says_what_is_read(self):
        """Audit: the manifest's first rule said only the gold eval files are
        read, and it carried no attribution although NOTICE says it does."""
        with open(os.path.join(os.path.dirname(HERE), "NOTICE"), encoding="utf-8") as f:
            notice = f.read()
        found = self.manifest["attribution"]
        self.assertEqual(found["text"], notice)
        rows = [r for side in self.rows.values() for r in side]
        self.assertEqual(sum(found["rows_by_source"].values()), len(rows))
        self.assertEqual(set(found["rows_by_source"]), {r["source"] for r in rows})
        self.assertIn("ESCO and O*NET source files", self.manifest["rule"][0])
        self.assertIn("gold-requirements-scoring.jsonl", self.manifest["rule"][0])

    def test_single_labels_carry_the_other_concepts_labels(self):
        """Audit: nothing kept the lenient reading from paying for another concept's preferred label."""
        counted = 0
        for rows in self.rows.values():
            for r in rows:
                block, lang = r["score"], r["lang"]
                targets = [(block.get(k), lang) for k in ("occupation", "skill", "broader")]
                targets += [(block.get("english"), "en")]
                targets += [(t, {"es": "es", "pt": "pt", "english": "en"}[f]) for f, t in (block.get("targets") or {}).items()]
                for target, language in targets:
                    if not isinstance(target, dict):
                        continue
                    self.assertIn("other", target, r["id"])
                    bag = r["task"] in ("us-title-normalise", "us-title-from-description")
                    own = {T.loose_key(f, language, bag) for f in target["pref"] + target["alt"]}
                    self.assertFalse(own & set(target["other"]), r["id"])
                    counted += 1
        self.assertGreater(counted, 4000)

    def test_rows_that_give_a_description_carry_it(self):
        for rows in self.rows.values():
            for r in rows:
                if r["task"] in ("title-from-description", "skill-from-description", "us-title-from-description",
                                 "us-occupation-from-tasks"):
                    self.assertIn(r["score"]["text"], r["messages"][0]["content"], r["id"])
                    self.assertGreater(len(r["score"]["text"].split()), 5, r["id"])
                else:
                    self.assertNotIn("text", r["score"], r["id"])

    def test_title_siblings_rows_say_whether_the_closest_spelling_is_right(self):
        """Audit: the option spelled most like the title is the answer in 46%
        of the test rows; 'hard' now means that no model-free rule finds it."""
        from score import occupations as O
        rows = [r for r in self.rows["test"] if r["task"] == "title-siblings"]
        right = 0
        for r in rows:
            block, tags = r["score"], r["score"]["tags"]
            alike = O.closest_option(block["input"], block["options"], r["lang"]) == r["answer"]["choice"]
            self.assertEqual(tags["spelling"], "closest is right" if alike else "plain", r["id"])
            if alike or tags["band"] != "plain":
                self.assertEqual(tags["hard"], "no", r["id"])
            right += alike
        self.assertTrue(0.40 < right / float(len(rows)) < 0.50, right)

    def test_every_task_language_and_kind_is_there_and_within_its_cap(self):
        for side, rows in self.rows.items():
            cells = {}
            for r in rows:
                cell = (r["task"], r["lang"], r["score"]["tags"]["kind"], r["score"]["tags"].get("field"))
                cells[cell] = cells.get(cell, 0) + 1
            for (task, lang, kind, _), n in cells.items():
                self.assertLessEqual(n, self.manifest["caps_per_task_language_kind"]["by_task"].get(
                    task, self.manifest["caps_per_task_language_kind"]["default"])[side], (side, task, lang, kind))
            esco_tasks = [t for t in registry.TASKS if registry.FAMILY[t] not in registry.US_FAMILIES]
            for task in R.TASKS:                 # every kind of the six tasks is on both sides
                self.assertEqual({(lang, kind) for t, lang, kind, _ in cells if t == task},
                                 {("en", kind) for kind in KINDS[3:]}, (side, task))
                self.assertEqual({field for t, _, _, field in cells if t == task},
                                 {"job_zone", "education"} if task == R.T_PREPARATION else {None}, (side, task))
            self.assertEqual(self.manifest["caps_per_task_language_kind"]["per_field_asked_too"], [R.T_PREPARATION])
            self.assertLessEqual(set(esco_tasks), {task for task, _, _, _ in cells}, side)
            for task in esco_tasks:
                if task == "title-candidates" and side == "dev":
                    continue                 # 70 gold eval rows in all: a language may be missing in dev
                self.assertEqual({lang for t, lang, _, _ in cells if t == task}, {"en", "es", "pt"}, (side, task))
            self.assertLessEqual(set(ESCO_KINDS), {kind for _, _, kind, _ in cells}, side)
        self.assertEqual({r["task"] for r in self.rows["test"]}, set(registry.TASKS))

    def test_rows_are_in_task_language_id_order(self):
        place = {task: i for i, task in enumerate(registry.TASKS)}
        for side, rows in self.rows.items():
            keys = [(place[r["task"]], r["lang"], r["id"]) for r in rows]
            self.assertEqual(keys, sorted(keys), side)

    def test_skill_occupation_rows_say_whether_their_skill_is_seen(self):
        """Audit: 266 skill-occupations test rows are about a TRAIN skill and
        part of their answer is stated by training rows of the inverse tasks."""
        tags = [r["score"]["tags"] for r in self.rows["test"] if r["task"] == "skill-occupations"]
        self.assertEqual({t["skill"] for t in tags}, {"seen", "held-out"})
        for t in tags:
            if t["kind"] == "held-out-skill":
                self.assertEqual(t["skill"], "held-out")

    def test_every_row_says_whether_its_wording_is_trained_on(self):
        """Audit: train and eval used the same prompt wordings, so nothing told
        learning the task from learning the prompts. One wording per task is
        kept out of the training mix and every eval row says which kind it is."""
        if B is None:
            self.skipTest("evalset.build cannot be imported here")
        from mix.build import wording_status
        for side, rows in self.rows.items():
            for r in rows:
                self.assertEqual(r["score"]["tags"]["wording"],
                                 wording_status(r["task"], r["lang"], r["messages"][0]["content"]), r["id"])
        groups = {}
        for r in self.rows["test"]:
            groups.setdefault(registry.GROUP[r["task"]] or r["task"], set()).add(r["score"]["tags"]["wording"])
        for group, found in groups.items():
            self.assertEqual(found, {"seen", "unseen"}, group)
        counts = self.manifest["files"]["test.jsonl"]["tags"]
        self.assertEqual(sum(c["wording"].get("unseen", 0) for c in counts.values()),
                         sum(1 for r in self.rows["test"] if r["score"]["tags"]["wording"] == "unseen"))

    @unittest.skipUnless(have_gold(), "out/gold is not built")
    def test_every_row_is_a_gold_eval_row_unchanged(self):
        wanted = {r["id"]: r for rows in self.rows.values() for r in rows}
        found = 0
        for task in registry.TASKS:
            for split in ("eval_a", "eval_b"):
                for gold in read(os.path.join(GOLD, task, split + ".jsonl")):
                    mine = wanted.get(gold["id"])
                    if mine is not None:
                        self.assertEqual({k: v for k, v in mine.items() if k != "score"}, gold, gold["id"])
                        found += 1
        self.assertEqual(found, len(wanted))

    def test_nothing_of_the_eval_sets_is_in_the_training_mix(self):
        mix = os.path.join(OUT, "mix")
        files = [os.path.join(folder, name) for folder, _, names in os.walk(mix) for name in names
                 if name == "train.jsonl"] if os.path.isdir(mix) else []
        if not files:
            self.skipTest("no training mix under out/mix")
        ids = {r["id"] for rows in self.rows.values() for r in rows}
        users = {r["messages"][0]["content"] for rows in self.rows.values() for r in rows}
        for path in files:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self.assertNotIn(row["id"], ids)
                    self.assertNotIn(row["messages"][0]["content"], users)

    @unittest.skipUnless(B is not None and have_sources(), "the source data or out/gold is not here")
    def test_a_fresh_build_gives_the_same_bytes(self):
        _, data, manifest = B.build()
        for side, path in FILES.items():
            with open(path, "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), hashlib.sha256(data[side]).hexdigest(), side)
        self.assertEqual(manifest, self.manifest)
        # --check compares and writes nothing.
        self.assertEqual(B.check(data, manifest, B.OUT / "eval"), [])
        broken = dict(data, test=data["test"] + b"\n")
        self.assertEqual(B.check(broken, manifest, B.OUT / "eval"), ["test.jsonl"])


if __name__ == "__main__":
    unittest.main()
