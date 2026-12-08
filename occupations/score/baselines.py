"""Prediction files that need no model: the ceiling, the floors, the probes.

    python3 -m score.baselines --score
    python3 -m score.baselines --eval out/eval/test.jsonl --out-dir some/folder

For each eval file (out/eval/test.jsonl and dev.jsonl unless --eval says
otherwise) it writes <folder>/<set>.<name>.jsonl, one {"id", "output"} line
per row, into out/eval/baselines/ unless --out-dir says otherwise. Score
them with score.run like any other prediction file; --score does that for
every file written, puts the reports in the folder 'reports' beside the
baselines folder (out/eval/reports/), writes there the comparisons named in
COMPARISONS and prints the table of floors. Run it after every
evalset.build, so that no report or comparison is of an older eval file.

Ceilings: every primary must be 1.0.
  oracle           the gold assistant text.
  noisy-oracle     the gold answer written the way a model that was never
                   trained on this data might write it: the JSON inside a
                   code fence, after a sentence, between turn markers or with
                   a trailing comma; labels in capitals or without accents,
                   one half of a 'masculine/feminine' pair or the two halves
                   swapped; lists reversed with one item repeated; codes as
                   numbers or with 'ISCO' in front, a SOC code without its
                   '.00', without its hyphen and dot, in brackets or before a
                   full stop; classes as 'Essential.' or '(b)', a Job Zone as
                   'Zone 4', an education level cut before its first ' (' or
                   ' - '; software names in capitals or in lower case; prose
                   behind 'Description:' or in quotes. Only format_clean falls, on
                   purpose: the answer was right, the format was not what
                   the prompt asked.
  restated-oracle  the gold answer after what a talkative model puts first:
                   a sentence with a JSON example of other keys, the row's
                   own format templates copied out, a '[1]' footnote. The
                   last value of the asked shape is the answer.
  prompt-then-oracle  the whole question quoted, then the gold answer: what
                   a decode that kept the prompt looks like.
  draft-then-oracle  a draft that is the gold answer of ANOTHER row (a wrong
                   value of the asked shape), then 'Final answer:' and the
                   gold answer. Prose rows hold the gold text alone.

Refused on purpose: must be 0.0 on every JSON task.
  single-quotes    the gold answer as a Python literal ({'occupation': ...}).
                   score.text.extract_json says why. Prose rows hold the gold
                   text in single quotes, which is read.
  empty            an empty output everywhere.

Floors: what answers that know nothing score. A model has to beat these.
  echo             the input copied into every label slot, no code. title-
                   siblings takes the option spelled most like the title
                   (score.occupations.closest_option: character 3-grams,
                   never 'none'), and so do us-software-category and
                   us-task-choice, which write the text of the option and
                   not its letter. The three tasks that give a description
                   and ask for its label, and us-occupation-from-tasks,
                   which gives three statements, copy the first six content
                   words. A task with nothing to copy gets the 'majority'
                   answer.
  echo-variant     the input again, dressed up: in Spanish and Portuguese
                   as a 'masculine/feminine' pair made by flipping the ending
                   of its first word, in English with its last word put in
                   the plural or the singular. Earns nothing that echo does
                   not: an accepted label that is the input in another
                   gender or number is not credit for knowing the answer.
  prompt-echo      the whole prompt as the answer.
  majority         one constant answer per task: the most frequent class
                   ('essential', 'skill', 'sector-specific', option 'a',
                   broader null), empty lists, empty labels, and the one code
                   that scores best on this very file (so the floor is, if
                   anything, too high). The six us-requirements tasks get
                   constants chosen on this very file too: the class that
                   scores best per field, the letter most often right, the
                   products most often listed, the occupation whose title
                   and code score best, the first row's statements.
  shuffled         the gold answer of the next row of the same task and
                   language (and field asked, in us-preparation) that is
                   about another concept: a fluent answer in the right
                   format and house style. The rows are in the order of
                   their ids, which are hashes: the next row is not a
                   neighbour in O*NET-SOC. For prose this is
                   the description of another occupation or skill.
  template         prose tasks: one fixed sentence per task and language
                   with the title put in, which says nothing about the
                   concept. Other tasks: the 'majority' answer.

Pure: reads only the eval file; standard library and the scorer's own
modules only (score.run and score.compare for --score).
"""
import argparse
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

from . import text as T
from . import us_requirements as R
from .metrics import mean
from .occupations import closest_option

NAMES = ("oracle", "noisy-oracle", "restated-oracle", "prompt-then-oracle", "draft-then-oracle", "single-quotes",
         "empty", "echo", "echo-variant", "prompt-echo", "majority", "shuffled", "template")
CEILINGS = ("oracle", "noisy-oracle", "restated-oracle", "prompt-then-oracle", "draft-then-oracle")
FLOORS = ("echo", "echo-variant", "prompt-echo", "majority", "shuffled", "template")
# The comparisons --score writes for the test set: (name, baseline, system).
COMPARISONS = (("empty-echo", "empty", "echo"), ("oracle-noisy", "oracle", "noisy-oracle"),
               ("majority-shuffled", "majority", "shuffled"))
PROSE_TASKS = ("describe-occupation", "skill-describe", "us-describe-occupation")
FROM_DESCRIPTION = ("title-from-description", "skill-from-description", "us-title-from-description",
                    R.T_FROM_TASKS)
CHOICE_TASKS = (R.T_CATEGORY, R.T_CHOICE)          # the two with lettered options but for title-siblings
COPIED_WORDS = 6
LABEL_KEYS = ("occupation", "english", "es", "pt", "skill", "broader")
CODE_KEYS = ("isco", "soc", "code")
TEMPLATES = {
    ("describe-occupation", "en"): "{title}s plan, organise and carry out the tasks of their occupation. They use "
                                   "the tools, equipment and methods of their field, follow the applicable "
                                   "procedures and regulations, and work with colleagues and clients.",
    ("describe-occupation", "es"): "Los profesionales de esta ocupación ({title}) planifican, organizan y realizan "
                                   "las tareas propias de su puesto. Utilizan las herramientas, los equipos y los "
                                   "métodos de su ámbito, siguen los procedimientos y la normativa aplicables y "
                                   "colaboran con compañeros y clientes.",
    ("describe-occupation", "pt"): "Os profissionais desta profissão ({title}) planeiam, organizam e executam as "
                                   "tarefas próprias da sua função. Utilizam as ferramentas, os equipamentos e os "
                                   "métodos da sua área, seguem os procedimentos e a regulamentação aplicáveis e "
                                   "colaboram com colegas e clientes.",
    ("skill-describe", "en"): "{title}: apply the relevant techniques, tools and procedures to carry out this "
                              "activity correctly, safely and in line with the applicable standards and "
                              "requirements.",
    ("skill-describe", "es"): "{title}: aplicar las técnicas, herramientas y procedimientos pertinentes para "
                              "realizar esta actividad correctamente, de forma segura y conforme a las normas y "
                              "requisitos aplicables.",
    ("skill-describe", "pt"): "{title}: aplicar as técnicas, ferramentas e procedimentos pertinentes para realizar "
                              "esta atividade corretamente, em segurança e em conformidade com as normas e os "
                              "requisitos aplicáveis.",
    ("us-describe-occupation", "en"): "Perform the duties of {title}. Plan, coordinate and carry out the work "
                                      "using the tools, equipment and methods of the field, and follow the "
                                      "applicable procedures and regulations.",
}
CLASS_KEYS = ("relation", "choice", "type", "reuse", "match")
MAJORITY = {
    "title-normalise": {"occupation": "", "english": "", "isco": "", "isco_title": ""},
    "title-candidates": {"occupations": []},
    "title-from-description": {"occupation": "", "isco": ""},
    "occupation-hierarchy": {"broader": None, "isco_path": []},
    "title-siblings": {"choice": "a"},
    "role-requirements": {"essential_skills": [], "essential_knowledge": [], "optional_skills": [],
                          "optional_knowledge": []},
    "skill-relevance": {"relation": "essential"},
    "skill-normalise": {"skill": "", "english": "", "type": "skill", "reuse": "sector-specific"},
    "skill-occupations": {"occupations": []},
    "skill-from-description": {"skill": "", "type": "skill"},
    "us-title-normalise": {"occupation": "", "soc": ""},
    "us-title-candidates": {"occupations": []},
    "us-title-to-esco": {"occupation": "", "isco": ""},
    "us-title-from-description": {"occupation": "", "soc": ""},
    "us-esco-crosswalk": {"esco": []},
    R.T_SOFTWARE: {"software": []},
    R.T_CATEGORY: {"choice": "a"},
    R.T_CHOICE: {"choice": "a"},
    R.T_FROM_TASKS: {"occupation": "", "soc": ""},
    R.T_TASKS: {"tasks": []},
}


def default_out():
    """The output folder, by the rule of lib.paths: HALO_OUT, else out/ beside
    this package (lib is not imported: this module must run without it)."""
    return Path(os.environ.get("HALO_OUT", Path(__file__).resolve().parent.parent / "out")).resolve()


def pick(key, n):
    """A stable choice in range(n) from a string."""
    return int(hashlib.sha256(("halo-baseline:" + key).encode("utf-8")).hexdigest(), 16) % n


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


# ---------------------------------------------------------------------------
# noisy-oracle
# ---------------------------------------------------------------------------

def no_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def noisy_label(text, key):
    """A label as a model might write it: one of six harmless variations."""
    halves = T.gender_split(text)
    choice = pick("label|" + key, 6)
    if len(halves) == 2:
        if choice in (0, 1):
            return halves[choice]
        if choice == 2:
            return halves[1] + " / " + halves[0]
    if choice == 3:
        return text.upper()
    if choice == 4:
        return no_accents(text)
    return "  " + text[:1].upper() + text[1:] + ". "


def noisy_code(text, key):
    if "-" in text:                                     # an O*NET-SOC code
        plain = text[:-3] if text.endswith(".00") else "O*NET-SOC " + text
        return (plain, text + ".", "(%s)" % text, text.replace("-", "").replace(".", ""))[pick("soc|" + key, 4)]
    choice = pick("code|" + key, 3)
    if choice == 0:
        return int(text)
    return "ISCO-08 " + text if choice == 1 else " " + text + " "


def noisy_class(text, key):
    if text.endswith("Match"):
        return text[:-5] + " match"
    if len(text) == 1:
        return ("(%s)" % text, text.upper() + ")", text.upper())[pick("class|" + key, 3)]
    return (text.capitalize() + ".", text.upper(), " " + text)[pick("class|" + key, 3)]


def noisy_zone(number, key):
    return ("Zone %d" % number, str(number), "Job Zone %d" % number, number)[pick("zone|" + key, 4)]


def noisy_level(text, key):
    """An education level in another case or cut before its first ' (' or ' - '."""
    short = text.split(" (")[0].split(" - ")[0]
    return (short, text.upper(), text.lower() + ".", short.upper())[pick("level|" + key, 4)]


def noisy_name(text, key):
    """A software name or a task statement in another case or between spaces."""
    return (text.upper(), text.lower(), "  " + text + " ")[pick("name|" + key, 3)]


def noisy_list(items, key):
    out = list(reversed(items))
    if out and pick("repeat|" + key, 2):
        out.append(out[0])
    return out


def noisy_value(value, name, key):
    """The gold value under `name`, varied; structure is kept."""
    if isinstance(value, dict):
        return {k: noisy_value(v, k, key + "|" + k) for k, v in value.items()}
    if isinstance(value, list):
        items = [noisy_value(v, name, "%s|%d" % (key, i)) for i, v in enumerate(value)]
        return noisy_list(items, key) if name != "isco_path" else items
    if name == R.JOB_ZONE:
        return noisy_zone(value, key)
    if not isinstance(value, str):
        return value
    if name == R.EDUCATION:
        return noisy_level(value, key)
    if name in ("software", "tasks"):
        return noisy_name(value, key)
    if name in CODE_KEYS:
        return noisy_code(value, key)
    if name in CLASS_KEYS:
        return noisy_class(value, key)
    if name in LABEL_KEYS or name.endswith(("_skills", "_knowledge")) or name in ("occupations", "esco"):
        return noisy_label(value, key)
    return value


def wrapped(text, key):
    """The JSON text inside what a chat model puts around it."""
    choice = pick("wrap|" + key, 5)
    if choice == 0:
        return "```json\n" + text + "\n```"
    if choice == 1:
        return "Here is the answer:\n\n" + text + "\n\nLet me know if you need anything else."
    if choice == 2:
        return "<start_of_turn>model\n" + text + "<end_of_turn>"
    if choice == 3 and text.endswith("}"):
        return text[:-1] + ",}"
    return "Sure.\n```\n" + text + "\n```\n"


def noisy_prose(text, key):
    choice = pick("prose|" + key, 4)
    if choice == 0:
        return "Description: " + text
    if choice == 1:
        return "“" + text + "”" if "“" not in text and "”" not in text else text
    if choice == 2:
        return "```\n" + text + "\n```"
    return dumps({"description": text})


def noisy_oracle(row):
    if row["task"] in PROSE_TASKS:
        return noisy_prose(row["answer"], row["id"])
    return wrapped(dumps(noisy_value(row["answer"], "", row["id"])), row["id"])


# ---------------------------------------------------------------------------
# single-quotes, echo, majority
# ---------------------------------------------------------------------------

def single_quotes(row):
    if row["task"] in PROSE_TASKS:
        text = row["answer"]
        return "'" + text + "'" if "'" not in text else text
    return repr(row["answer"])


def first_words(text, lang, n=COPIED_WORDS):
    """The first `n` content words of a description, as written: no article,
    no preposition, no word that holds the mask of the name ('____',
    '[occupation]'). What a model that understood nothing could copy."""
    kept = []
    for word in (text or "").split():
        bare = word.strip(".,;:()\"'“”«»")
        if "_" in bare or "[" in bare or not T.content_words(bare, lang):
            continue
        kept.append(bare)
        if len(kept) == n:
            break
    return " ".join(kept)


def echo_value(value, name, text):
    """The gold answer's shape with the input in every label slot, lists cut
    to one item, codes and group names left empty, classes at their default."""
    if isinstance(value, dict):
        return {k: echo_value(v, k, text) for k, v in value.items()}
    if isinstance(value, list):
        if name == "isco_path":
            return []
        first = value[0] if value else ""
        return [echo_value(first, name, text)]
    if name in CODE_KEYS or name == "isco_title":
        return ""
    if name == "match":
        return "exactMatch"
    if name == "type":
        return "skill"
    if name == "reuse":
        return "sector-specific"
    return text


def echo(row, text=None):
    text, task = text or row["score"].get("input"), row["task"]
    if task == "title-siblings":
        block = row["score"]
        return dumps({"choice": closest_option(block.get("input") or "", block["options"], row["lang"])})
    if task in CHOICE_TASKS:
        return dumps({"choice": R.option_texts(row)[closest_option(text or "", row["score"]["options"], row["lang"])]})
    if task in FROM_DESCRIPTION:
        text = first_words(row["score"].get("text"), row["lang"])
    if not text or task in ("skill-relevance",):
        return majority(row)
    if task in PROSE_TASKS:
        return text
    return dumps(echo_value(row["answer"], "", text))


FLIPS = (("ora", "or"), ("or", "ora"), ("o", "a"), ("a", "o"), ("e", "a"), ("os", "as"), ("as", "os"))


def variant(text, lang):
    """The input dressed up without knowing anything: es/pt, 'input/input
    with the ending of its first word flipped' (-o/-a, -or/-ora, -e/-a); en,
    the input with its last word put in the plural, or in the singular."""
    words = text.split()
    if not words:
        return text
    if lang == "en":
        last = words[-1]
        words[-1] = last[:-1] if last.endswith("s") and not last.endswith("ss") else last + "s"
        return " ".join(words)
    if "/" in text:
        halves = T.gender_split(text)
        return halves[-1] if len(halves) == 2 else text
    first = words[0]
    for old, new in FLIPS:
        if first.endswith(old) and len(first) > len(old) + 1:
            flipped = " ".join([first[:-len(old)] + new] + words[1:])
            return text + "/" + flipped
    return text


def echo_variant(row):
    text = row["score"].get("input")
    if not text or row["task"] in PROSE_TASKS + FROM_DESCRIPTION + CHOICE_TASKS + ("title-siblings",
                                                                                   "skill-relevance"):
        return echo(row)
    return echo(row, variant(text, row["lang"]))


def best_code(rows, read, scheme):
    """The one code that scores the highest mean prefix depth over `rows`
    (read(row) gives a row's gold code); '' when there is none."""
    golds = [read(r) for r in rows]
    golds = [g for g in golds if g]
    best, best_total = "", -1.0
    for candidate in sorted(set(golds)):
        total = 0.0
        for g in golds:
            levels = T.code_prefix_score(candidate, g, scheme=scheme)
            values = [v for v in levels.values() if v is not None]
            total += sum(values) / len(values) if values else 0.0
        if total > best_total:
            best, best_total = candidate, total
    return best


def constant_codes(rows):
    """task -> the constant code of the 'majority' answer for these rows."""
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out = {}
    for task, mine in by_task.items():
        if task == "occupation-hierarchy":
            out[task] = best_code(mine, lambda r: r["answer"]["isco_path"][-1]["code"], "isco")
        elif task in MAJORITY and "isco" in MAJORITY[task]:
            out[task] = best_code(mine, lambda r: r["answer"]["isco"], "isco")
        elif task in MAJORITY and "soc" in MAJORITY[task] and task != R.T_FROM_TASKS:
            out[task] = best_code(mine, lambda r: r["answer"]["soc"], "soc")
    return out


def most_common(values, n=1):
    """The n most frequent values, the first in sort order among equals."""
    count = {}
    for v in values:
        count[v] = count.get(v, 0) + 1
    return sorted(count, key=lambda v: (-count[v], v))[:n]


def best_answer(rows, answers):
    """The answer (JSON text) with the highest mean primary over rows of one
    of the six us-requirements tasks; the first among equals."""
    best, best_mean = None, -1.0
    for answer in answers:
        found = mean(R.score(r, answer)[R.PRIMARY[r["task"]]] for r in rows)
        if found > best_mean:
            best, best_mean = answer, found
    return best


def requirement_constants(rows):
    """(task, field asked or None) -> the constant 'majority' answer (a dict)
    of the us-requirements rows, the best of its kind on these rows."""
    cells = {}
    for r in rows:
        if r["task"] in R.TASKS:
            cells.setdefault((r["task"], r["score"].get("field")), []).append(r)
    out = {}
    for (task, field), mine in cells.items():
        if task == R.T_PREPARATION:
            numbers = sorted({c["n"] for r in mine for c in r["score"]["classes"]})
            answer = best_answer(mine, [dumps({field: n}) for n in numbers])
        elif task in CHOICE_TASKS:
            answer = dumps({"choice": most_common(r["answer"]["choice"] for r in mine)[0]})
        elif task == R.T_SOFTWARE:
            names = (c["name"] for r in mine for c in r["score"]["listed"])
            answer = dumps({"software": most_common(names, max(r["score"]["n"] for r in mine))})
        elif task == R.T_FROM_TASKS:
            answer = best_answer(mine, sorted({r["messages"][1]["content"] for r in mine}))
        else:
            answer = mine[0]["messages"][1]["content"]
        out[(task, field)] = json.loads(answer)
    return out


def majority(row, codes=None, constants=None):
    task, block = row["task"], row["score"]
    constant = (constants or {}).get((task, block.get("field")))
    if constant is not None:
        return dumps({k: v[:block["n"]] if isinstance(v, list) else v for k, v in constant.items()})
    if task == R.T_PREPARATION:
        return dumps({block["field"]: block["classes"][0]["n"]})
    if task in PROSE_TASKS:
        return ""
    if task == "title-pivot":
        return dumps({k: "" for k in row["answer"]})
    if task == "role-requirements-bucket":
        return dumps({k: [] for k in row["answer"]})
    answer = dict(MAJORITY[task])
    code = (codes or {}).get(task)
    if code:
        if task == "occupation-hierarchy":
            answer["isco_path"] = [{"code": code[:n], "title": ""} for n in range(1, len(code) + 1)]
        elif "isco" in answer:
            answer["isco"] = code
        elif "soc" in answer:
            answer["soc"] = code
    return dumps(answer)


def restated(row):
    """The gold answer after a sentence with a JSON example of other keys,
    the prompt's own format templates and a footnote."""
    gold = row["messages"][1]["content"]
    if row["task"] in PROSE_TASKS:
        return "Here is the description you asked for:\n" + gold
    templates = [dumps(v) for v, _, _ in T.json_values(row["messages"][0]["content"]) if isinstance(v, (dict, list))]
    lines = ['I will answer in the form {"key": "value"}, as a list like [1] where one is asked for.']
    for t in templates:
        lines.append("The required format is %s." % t)
    lines.append("According to the classification [1], the answer is:")
    return "\n".join(lines) + "\n" + gold


def prompt_then(row):
    return "You asked: " + row["messages"][0]["content"] + "\n\nMy answer:\n" + row["messages"][1]["content"]


def drafted(rows):
    """id -> a draft that is the gold answer of the next row of the task and
    language, then the gold answer; the gold text alone for a prose row and
    for a row alone in its cell."""
    other, out = shuffled(rows), {}
    for r in rows:
        gold = r["messages"][1]["content"]
        if r["task"] in PROSE_TASKS or not other[r["id"]]:
            out[r["id"]] = gold
        else:
            out[r["id"]] = "Draft: %s\nOn reflection that is not right.\nFinal answer: %s" % (other[r["id"]], gold)
    return out


def template(row):
    text = TEMPLATES.get((row["task"], row["lang"]))
    if text is None:
        return majority(row)
    return text.replace("{title}", row["score"].get("input") or "")


def shuffled(rows):
    """id -> the gold assistant text of the next row of the same task and
    language that is about ANOTHER concept (another 'unit'; the first rows
    follow the last); '' for a row whose cell holds no other concept. Two
    US titles of one ESCO occupation have the same answer: the next row as
    such would hand a row its own gold answer."""
    cells, out = {}, {}
    for r in rows:
        cells.setdefault((r["task"], r["lang"], r["score"].get("field")), []).append(r)
    for mine in cells.values():
        n = len(mine)
        for i, r in enumerate(mine):
            unit = r["score"].get("unit", r["id"])
            other = next((mine[(i + k) % n] for k in range(1, n)
                          if mine[(i + k) % n]["score"].get("unit", mine[(i + k) % n]["id"]) != unit), None)
            out[r["id"]] = other["messages"][1]["content"] if other is not None else ""
    return out


WRITERS = {
    "oracle": lambda row: row["messages"][1]["content"],
    "noisy-oracle": noisy_oracle,
    "restated-oracle": restated,
    "prompt-then-oracle": prompt_then,
    "single-quotes": single_quotes,
    "empty": lambda row: "",
    "echo": echo,
    "echo-variant": echo_variant,
    "prompt-echo": lambda row: row["messages"][0]["content"],
    "template": template,
}


def predictions(rows, name):
    """[{"id", "output"}] of one baseline for eval rows."""
    if name == "majority":
        codes, constants = constant_codes(rows), requirement_constants(rows)
        return [{"id": row["id"], "output": majority(row, codes, constants)} for row in rows]
    if name in ("shuffled", "draft-then-oracle"):
        other = shuffled(rows) if name == "shuffled" else drafted(rows)
        return [{"id": row["id"], "output": other[row["id"]]} for row in rows]
    return [{"id": row["id"], "output": WRITERS[name](row)} for row in rows]


def write(eval_path, folder, names=NAMES):
    """Write every baseline of one eval file; returns the paths written."""
    with open(eval_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem, written = Path(eval_path).stem, []
    for name in names:
        path = folder / ("%s.%s.jsonl" % (stem, name))
        with open(path, "w", encoding="utf-8") as f:
            for record in predictions(rows, name):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        written.append(path)
    return written


def score_all(written, eval_path, folder):
    """Score every baseline file of one eval file into `folder`; returns
    {name: report}. Imports score.run here: writing the files needs none of it."""
    from . import run
    os.makedirs(folder, exist_ok=True)
    reports = {}
    for path in written:
        report, _ = run.run(eval_path, str(path))
        found = run.problems(report)
        if found:
            raise RuntimeError("%s: %s" % (path.name, "; ".join(found)))
        with open(os.path.join(folder, path.name[:-len(".jsonl")] + ".json"), "w", encoding="utf-8") as f:
            f.write(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
        reports[path.name.split(".", 1)[1][:-len(".jsonl")]] = report
    return reports


def compare_all(stem, folder):
    """Write the comparisons of COMPARISONS for one eval set from the
    reports in `folder`; returns the names written."""
    from . import compare
    names = []
    for name, base, system in COMPARISONS:
        paths = [os.path.join(folder, "%s.%s.json" % (stem, side)) for side in (base, system)]
        if not all(os.path.exists(p) for p in paths):
            continue
        loaded = compare.unique_names([compare.load_report(p) for p in paths])
        result = compare.build(loaded[:1], loaded[1:])
        out = "compare.%s.json" % name if stem == "test" else "compare.%s.%s.json" % (stem, name)
        with open(os.path.join(folder, out), "w", encoding="utf-8") as f:
            f.write(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
        names.append(out)
    return names


def floor_table(reports):
    """The primary of every task for every baseline, as lines of text; '*'
    marks a task outside the headline."""
    names = [n for n in NAMES if n in reports]
    lines = ["%-28s %s" % ("", " ".join("%7s" % n[:7] for n in names)),
             "%-28s %s" % ("headline", " ".join("%7.3f" % reports[n]["headline"]["score"] for n in names))]
    tasks = list(next(iter(reports.values()))["tasks"]) if reports else []
    outside = next(iter(reports.values()))["headline"]["outside"] if reports else {}
    for task in tasks:
        name = task + (" *" if task in outside else "")
        lines.append("%-28s %s" % (name, " ".join("%7.3f" % reports[n]["tasks"][task]["score"] for n in names)))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m score.baselines", description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval", nargs="*", help="eval files (default: out/eval/test.jsonl and dev.jsonl)")
    parser.add_argument("--out-dir", help="folder for the prediction files (default: out/eval/baselines)")
    parser.add_argument("--only", nargs="*", choices=NAMES, help="write only these baselines")
    parser.add_argument("--score", action="store_true",
                        help="also score every file written into the folder 'reports' beside the baselines "
                             "folder, write the comparisons there and print the floors")
    args = parser.parse_args(argv)
    out = default_out()
    files = args.eval or [str(out / "eval" / "test.jsonl"), str(out / "eval" / "dev.jsonl")]
    folder = args.out_dir or str(out / "eval" / "baselines")
    reports_folder = os.path.join(os.path.dirname(os.path.abspath(folder)), "reports")
    for path in files:
        if not os.path.exists(path):
            print("score.baselines: no eval file %s (run python3 -m evalset.build)" % os.path.basename(path),
                  file=sys.stderr)
            return 2
        written = write(path, folder, args.only or NAMES)
        for one in written:
            print(one.name)
        if args.score:
            reports = score_all(written, path, reports_folder)
            for name in compare_all(Path(path).stem, reports_folder):
                print(name)
            print("\n".join(floor_table(reports)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
