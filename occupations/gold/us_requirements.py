"""Gold tasks for what a US occupation requires, from O*NET 31.0.

Reads task_statements.csv, software_skills.csv, job_zones.csv,
job_zone_reference.csv, education.csv and education_categories.csv (O*NET
31.0, CC BY 4.0), and occupation_data.csv through gold.us_titles, and writes
six English tasks under out/gold/:

  us-preparation            O*NET-SOC title, one field asked ->
                            {"job_zone": 4} | {"education": ...}
  us-role-software          O*NET-SOC title, n asked -> {"software": [...]}
  us-software-category      software name, occupation, six categories ->
                            {"choice": "e"}
  us-task-choice            O*NET-SOC title, six task statements ->
                            {"choice": "f"}
  us-occupation-from-tasks  three task statements -> {"occupation", "soc"}
  us-role-tasks             O*NET-SOC title, n asked -> {"tasks": [...]}

Split. The class of a code (req_class) is 'twin' when gold.us_titles leaves
it out as the US name of a held-out ESCO occupation (never in any row, as
input, target or distractor); 'eval_a' or 'eval_b' when
gold.us_titles.code_class says so; 'seen' for any other code with
lib.split.pick(HELD_KEY + code[:7], 100) < SHARE, a hold-out of this builder
alone (the key is the six-digit SOC code, so '.00' and '.01' go together);
'train' for the rest. A row (req_split) is train when every code it names is
train, eval_a when none is train and one is eval_a, eval_b when every code is
seen or eval_b, and is not built otherwise. The row format has no fourth
split: a row on a 'seen' code is an eval_b row, and is told from a row on an
unseen code only by its code, which out/reports/gold-us-requirements.json
lists per class. The title and the description of a seen code are in the
train rows of gold.us_titles by design; its requirements are in no train
row. A train or seen code whose title is one of
gold.us_titles.heldout_strings() carries no row.

Task statements (three tasks). A statement is usable when (S1) no other code
of the whole file, twin codes counted, lists its text or nearly its text: the
same text by gold.us_titles.key, or a text whose words (letters only, case
set aside, so punctuation and numbers do not count) have a Jaccard index of
NEAR_PERCENT in a hundred or more with its own; (S2) its text, a final '.'
removed, stands in no O*NET description; and (S3) its code's title does not
stand in it.

us-preparation. One row per code and field. job_zone is the Job Zone of
job_zones.csv, an integer 2 to 5. education is the category of element 2.D.1
with the largest share of respondents, on the code's own scale (RL or RQ). A
code has no education row when it has no rows for the element, when any row
of the scale is marked 'Recommend Suppress', or when the two largest shares
are less than one respondent apart (their difference times N is under 100
percent), equal shares included: the answer would turn on one person.
Categories are written as education_categories.csv writes them, RL category
10 cut before ' - '. The prompt lists the classes and says that respondents
are workers or occupational experts. Related work experience (3.A.1) and
on-the-job training (3.A.3) are not fields: their median category is no
better told from the occupation's family, its nearest title or even its Job
Zone than by one constant answer, and in two rows in five a shift of five
points of respondents moves it. On-site training (3.A.2) is not a field
either, and no prompt quotes the Experience or Examples columns of
job_zone_reference.csv.

Software names. Two names are spellings of one product when product_key
gives the same text for both: HTML entities read, case and punctuation set
aside ('+' and '#' kept), and the words of GENERIC_WORDS left out.

us-role-software. Every example O*NET lists for more than OVER_LISTED of its
occupations is left out, in any spelling, and the prompt names every one of
them (the {general} slot). What is left is ordered: In Demand for the
occupation, then Hot Technology, then examples listed for at least two
occupations, then examples listed for this occupation alone; inside each
step the fewest occupations first, then by name. A second spelling of a
product already in the order is left out. The answer is the first
min(MAX_SOFTWARE, names left); a code with fewer than MIN_ITEMS has no row.
The prompt states the cut, the order and the number.

us-software-category. A product is every spelling of a Workplace Example; it
is asked when its spellings together are listed for at least two occupations
and are all filed under one category. Every (code, name) pair of the file is
put in a hash order; a pair becomes a row when its product has no row yet
and its code has fewer than CATEGORY_ROWS_PER_CODE. So a product has one row
in the whole task, under the spelling its code lists. The options are the
right category and CATEGORY_OPTIONS - 1 others, each drawn with a chance in
proportion to the number of products asked that are filed under it (the
order is -ln(u) / that number, u a hash in (0, 1]; a category with none
comes last): first OWN_OPTIONS of the other categories O*NET uses for that
occupation's software, then the rest from every category. So a category is
offered about as often as it is right, and an answer that knows only how
often each category is right gains little.

us-task-choice. A target is a usable statement of the code that shares no
word stem with its title; TARGETS_PER_CODE per code, in a hash order. The
OPTIONS - 1 wrong statements come from codes outside the target's SOC minor
group, those of its major group first, each part in a hash order: train
codes for a train target, and for a held-out target the held-out codes that
leave the row in its target's split (seen and eval_b codes, and eval_a codes
when the target is one). A code gives its first usable statement, in a hash
order, that shares no stem with the target's title and has a word Jaccard
under MAX_JACCARD with every statement of the target's code.

us-occupation-from-tasks. The usable statements of a code in a hash order,
cut into consecutive bundles of BUNDLE; BUNDLES_PER_CODE per code.

us-role-tasks. The first min(MAX_TASKS, how many) statements, in file order,
among those of Task Type 'Core' that pass S1, which the prompt states; a
code with fewer than MIN_ITEMS has no row. A code has no row either when
one of the statements of that list stands in an O*NET description (S2): the
list is never made to skip a statement by a rule the prompt does not state.
Supplemental and untyped statements are never called core.

Every hash order is ascending lib.split.pick(key, 1 << 32), ties by the id
the key ends with. Every wording is picked by lib.split.pick(key,
len(templates)); wording 5 is the one the training mix leaves out.

main() also prints and writes the floors of the eval rows (floors) and how
each task is scored (SCORING; score/us_requirements.py has every detail).
"""
import html
import json
import math
import re
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache

from gold import us_titles
from gold.us_titles import code_class, heldout_strings, key, onet, stems, twin_codes
from lib import esco
from lib.io import example, write_task
from lib.paths import ONET_DIR, OUT
from lib.split import EVAL_A, EVAL_B, TRAIN, pick

LANG = "en"
SRC_ONET = "onet-31.0"
SHARE = 18
HELD_KEY = "us-requirements|held|"
TWIN, SEEN = "twin", "seen"
CLASSES = (TRAIN, SEEN, EVAL_A, EVAL_B, TWIN)
KINDS = {EVAL_A: "unseen-esco-family", EVAL_B: "unseen-esco-occupation", SEEN: "seen-occupation"}
REPORT_PATH = OUT / "reports" / "gold-us-requirements.json"

OVER_LISTED = 92            # a software example listed for more occupations is general-purpose
MAX_SOFTWARE = 8            # names asked in us-role-software
MAX_TASKS = 8               # statements asked in us-role-tasks
MIN_ITEMS = 3               # fewer names or statements than this: no row
CATEGORY_ROWS_PER_CODE = 8  # rows of us-software-category per code
CATEGORY_OPTIONS = 6        # options of us-software-category
TARGETS_PER_CODE = 4        # rows of us-task-choice per code
OPTIONS = 6                 # options of us-task-choice
MAX_JACCARD = 0.4           # a wrong statement this close to one of the target's code is not offered
NEAR_PERCENT = 90           # word Jaccard, in a hundred, from which two statements are one text (S1)
OWN_OPTIONS = 3             # wrong options of us-software-category taken from the occupation's own categories
BUNDLE = 3                  # statements per input of us-occupation-from-tasks
BUNDLES_PER_CODE = 4        # rows of us-occupation-from-tasks per code
WHOLE = 100.0               # percent: one respondent of N holds WHOLE / N
CUT_SCALE, CUT_CATEGORY, CUT_AT = "RL", 10, " - "
# Categories of a scale that are one level to a reader: on RL a J.D., M.D. or Pharm.D. is by the scale's own
# definition a first professional degree, and respondents file it under either. The lenient score adds them.
ONE_LEVEL = {"RL": (10, 11)}
# Words that do not tell one software product from another spelling of it.
GENERIC_WORDS = frozenset(("software", "system", "systems", "suite"))
PRODUCT_WORD = re.compile(r"[\w+#]+")
GENERAL_JOIN = "; "
CORE = "Core"
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
SLOT = re.compile(r"\{([a-z_]+)\}")
Statement = namedtuple("Statement", "id text type key")
Item = namedtuple("Item", "row code kind facts")

T_PREPARATION = "us-preparation"
T_SOFTWARE = "us-role-software"
T_CATEGORY = "us-software-category"
T_CHOICE = "us-task-choice"
T_FROM_TASKS = "us-occupation-from-tasks"
T_TASKS = "us-role-tasks"
TASKS = (T_PREPARATION, T_SOFTWARE, T_CATEGORY, T_CHOICE, T_FROM_TASKS, T_TASKS)

JOB_ZONE, EDUCATION = "job_zone", "education"
FIELDS = (JOB_ZONE, EDUCATION)
# field -> (file, element, the scales a code may answer on)
SURVEYS = {
    EDUCATION: ("education.csv", "2.D.1", ("RL", "RQ")),
}
CATEGORY_FILES = ("education_categories.csv",)

# The question of each field of us-preparation; the same text in every wording.
ASKS = {
    JOB_ZONE: 'Which O*NET Job Zone is this occupation in? A Job Zone rates how much education, related '
              'experience and on-the-job training the work needs. O*NET 31.0 has four:',
    EDUCATION: 'Which level of education did the largest share of the respondents O*NET surveyed (workers in the '
               'occupation or occupational experts) say this job requires? Choose one of the survey\'s twelve '
               'levels:',
}
VALUE_NUMBER = '<2, 3, 4 or 5, as a number>'
VALUE_LINE = '"<one line of the list, copied without the dash>"'

# Reasons a statement is not usable (S1 twice, S2, S3).
SHARED = "text shared by several codes"
NEARLY = "text nearly that of another code"
DESCRIBED = "text inside a description"
NAMES_TITLE = "text names its title"
OWN_TEXT = (SHARED, NEARLY)
USABLE = (SHARED, NEARLY, DESCRIBED, NAMES_TITLE)


def letter_list(n, last=", "):
    """'"a", "b", "c"' for n = 3; `last` stands before the last letter."""
    quoted = ['"%s"' % x for x in ALPHABET[:n]]
    return ", ".join(quoted[:-1]) + last + quoted[-1]


_CATEGORY_LETTERS = letter_list(CATEGORY_OPTIONS)
_CATEGORY_OR = letter_list(CATEGORY_OPTIONS, " or ")
_LETTERS = letter_list(OPTIONS)
_OR = letter_list(OPTIONS, " or ")

# Instruction templates. `{input}` is the O*NET-SOC title, the software name
# or the three statements; `{n}` the number asked; `{options}` the lettered
# lines; `{occupation}` the O*NET-SOC title of us-software-category;
# `{general}` the names us-role-software leaves out, the same text in every
# row (over_listed(), joined by GENERAL_JOIN); `{ask}`,
# `{classes}`, `{key}` and `{value}` the question, the classes, the answer's
# key and the shape of its value in us-preparation. Each states the task and
# the exact output format, and every rule the answer depends on.
TEMPLATES = {
    T_PREPARATION: (
        'O*NET-SOC occupation: {input}\n\n'
        '{ask}\n'
        '{classes}\n\n'
        'Reply with one JSON object and nothing else: {"{key}": {value}}',
        'Occupation (O*NET-SOC 2019 title): {input}\n'
        '{ask}\n'
        '{classes}\n'
        'Answer with JSON only, in exactly this form: {"{key}": {value}}',
        'This question is about the O*NET-SOC occupation "{input}".\n\n'
        '{ask}\n'
        '{classes}\n\n'
        'Return only JSON: {"{key}": {value}}',
        '{ask}\n'
        '{classes}\n\n'
        'The occupation in question is "{input}", as O*NET-SOC titles it.\n'
        'Your answer must be the JSON object {"{key}": {value}} and no other text.',
        'Take the US occupation "{input}" (O*NET-SOC 2019).\n'
        '{ask}\n'
        '{classes}\n'
        'Respond in JSON, no prose: {"{key}": {value}}',
        'A question on what the occupation {input} requires, from the O*NET 31.0 database.\n\n'
        '{ask}\n'
        '{classes}\n\n'
        'Write only this JSON object: {"{key}": {value}}',
    ),
    T_SOFTWARE: (
        'Which software do workers in the O*NET-SOC occupation "{input}" use? Give {n} of the examples O*NET '
        '31.0 lists for it. Leave out the general-purpose software that O*NET lists for more than one occupation '
        'in ten, however it is spelled, which is: {general}. Put first the software O*NET marks as in demand for '
        'this occupation, then its "hot technologies", then the other software it also lists for another '
        'occupation, and last the software it lists for this occupation alone; inside each of the four groups, '
        'start with what O*NET lists for the fewest occupations, in alphabetical order between equals.\n'
        'Reply with JSON only: {"software": ["<name as O*NET writes it>", ...]}, exactly {n} names.',
        'O*NET-SOC occupation: {input}\n\n'
        'Name {n} software products that O*NET 31.0 lists as workplace examples for this occupation. Skip '
        'general-purpose software, meaning the examples O*NET lists for more than one occupation in ten, under '
        'any spelling. They are: {general}. Order: software marked "In Demand" for the occupation first, then '
        'software marked "Hot Technology", then other software O*NET lists for at least two occupations, then '
        'software it lists for this occupation only. Within each of these four steps the example listed for the '
        'fewest occupations comes first, and equals go in alphabetical order.\n'
        'Output one JSON object and nothing else: {"software": [...]}, a list of exactly {n} names spelled as '
        'O*NET spells them.',
        'List the software used in the US occupation "{input}" (O*NET-SOC), from the software examples of O*NET '
        '31.0.\n'
        'Give exactly {n} names. General-purpose software does not count: leave out, in any spelling, every '
        'example that O*NET lists for more than one occupation in ten, namely {general}. Sort what is left in '
        'four groups: (1) in demand for this occupation, (2) hot technology, (3) the rest that O*NET lists for '
        'two or more occupations, (4) software listed for this occupation alone. In each group begin with the '
        'software listed for the fewest occupations; break ties alphabetically.\n'
        'Return only JSON: {"software": ["<name, as O*NET writes it>", ...]} with {n} items.',
        'What are the tools of the trade, in software, for "{input}"? Answer from O*NET 31.0, which lists '
        'software examples for each O*NET-SOC occupation.\n\n'
        'Your answer must be a JSON object with one key, "software": a list of exactly {n} of those examples, '
        'named as O*NET names them. Software that O*NET lists for more than one occupation in ten is '
        'general-purpose and must be left out, whatever its spelling. This is all of it: {general}. Start the '
        'list with the software O*NET flags as in demand for this occupation, continue with its hot '
        'technologies, then with other software listed for at least two occupations, and end with software '
        'listed for this occupation only; inside each of those four groups go from the fewest occupations listed '
        'to the most, alphabetically when equal. No other text.',
        'Software for the O*NET-SOC occupation {input}: give {n} examples from O*NET 31.0.\n'
        'Do not give general-purpose software, which here means an example O*NET lists for more than one '
        'occupation in ten, in any spelling. The list of those is: {general}. Take the other examples in this '
        'order until you have {n}: those in demand for this occupation; then hot technologies; then the others '
        'that O*NET lists for two occupations or more; then those it lists for this occupation alone. Inside '
        'each of the four, fewest occupations first, then alphabetical.\n'
        'Respond in JSON, no prose: {"software": ["<name as written in O*NET>", ...]}, exactly {n} names.',
        'An employer hiring for "{input}" (an O*NET-SOC occupation) asks which software the job uses. Pick {n} '
        'of the software examples O*NET 31.0 lists for the occupation.\n'
        'General-purpose software is out: nothing that O*NET lists for more than one occupation in ten, under '
        'any spelling, so none of these: {general}. Rank the rest in four groups, software in demand for this '
        'occupation, then hot technologies, then other software listed for at least two occupations, then '
        'software listed for this occupation only, and inside every group put first what O*NET lists for the '
        'fewest occupations (alphabetical order when equal).\n'
        'Write only this JSON object: {"software": ["...", ...]}, with exactly {n} names as O*NET writes them.',
    ),
    T_CATEGORY: (
        'O*NET lists "{input}" among the software used by {occupation}. Under which of these categories does it '
        'file it?\n'
        '{options}\n'
        'Reply with JSON only: {"choice": "<letter>"}, one of ' + _CATEGORY_LETTERS + '.',
        'Software: {input}\n'
        'Used in the O*NET-SOC occupation: {occupation}\n\n'
        'O*NET 31.0 files every software example under a category. Which of the categories below is the '
        'category of this one?\n'
        '{options}\n\n'
        'Output one JSON object and nothing else: {"choice": "<letter>"}, where the letter is '
        + _CATEGORY_OR + '.',
        'In O*NET 31.0, the software "{input}" is one of the examples listed for {occupation}. Pick the category '
        'O*NET puts it in.\n'
        '{options}\n'
        'Return only JSON: {"choice": "<letter>"} with the letter of the right category ('
        + _CATEGORY_OR + ').',
        'Which kind of software is "{input}"? It is used by {occupation}, and O*NET files it under exactly one '
        'of these categories:\n'
        '{options}\n\n'
        'Your answer must be a JSON object with the single key "choice", whose value is the letter of that '
        'category: ' + _CATEGORY_OR + '. No other text.',
        'Classify a software product the way O*NET 31.0 does.\n'
        'Product: {input}\n'
        'Occupation that uses it: {occupation}\n'
        'Categories:\n'
        '{options}\n'
        'Respond in JSON, no prose: {"choice": "<letter>"}, the letter (' + _CATEGORY_LETTERS + ') of the '
        'category O*NET files the product under.',
        'Workers in the occupation {occupation} use "{input}". O*NET groups the software it lists into '
        'categories; one of the following is the group of this product.\n'
        '{options}\n'
        'Write only this JSON object: {"choice": "..."}, where the value is one letter, ' + _CATEGORY_OR
        + ', for the category O*NET gives it.',
    ),
    T_CHOICE: (
        'O*NET-SOC occupation: {input}\n\n'
        'O*NET lists exactly one of these task statements for that occupation; each of the others belongs to '
        'another occupation.\n'
        '{options}\n\n'
        'Reply with JSON only: {"choice": "<letter>"}, the letter (one of ' + _LETTERS + ') of the statement '
        'O*NET lists for this occupation.',
        'Which of these tasks is done by {input}? One of the statements is a task O*NET 31.0 lists for that '
        'O*NET-SOC occupation; the others are tasks of other occupations.\n'
        '{options}\n'
        'Output one JSON object and nothing else: {"choice": "<letter>"}, with the letter of the right '
        'statement (' + _OR + ').',
        'Occupation (O*NET-SOC 2019): {input}\n'
        'Task statements:\n'
        '{options}\n'
        'Only one of the statements above is among the tasks O*NET lists for this occupation; O*NET lists every '
        'other one for a different occupation. Return only JSON: {"choice": "<letter>"}, the letter being '
        + _OR + '.',
        'Below are task statements from O*NET 31.0. Exactly one is a task of the occupation "{input}"; the rest '
        'are tasks of other occupations.\n\n'
        '{options}\n\n'
        'Your answer must be a JSON object with the single key "choice" and, as its value, the letter of the '
        'statement that belongs to the occupation: ' + _OR + '. No other text.',
        'Find the task of the O*NET-SOC occupation "{input}" among these statements. O*NET lists one of them '
        'for it and each of the others for another occupation.\n'
        '{options}\n'
        'Respond in JSON, no prose: {"choice": "<letter>"}, where the letter is ' + _OR + '.',
        'A job posting for {input} needs one line about the work. Which of the statements below is a task '
        'O*NET 31.0 lists for that occupation? The other ones are tasks it lists for other occupations.\n'
        '{options}\n'
        'Write only this JSON object: {"choice": "..."}, the value being the letter (' + _LETTERS + ') of the '
        'right statement.',
    ),
    T_FROM_TASKS: (
        'These three task statements come from one occupation of the O*NET-SOC 2019 taxonomy. Which one?\n'
        '{input}\n'
        'Reply with JSON only: {"occupation": "<O*NET-SOC 2019 occupation title>", "soc": "<its O*NET-SOC code, '
        'format 00-0000.00>"}',
        'Tasks of an occupation, as O*NET 31.0 words them:\n'
        '{input}\n\n'
        'Name the O*NET-SOC occupation whose task list holds all three. Output one JSON object and nothing '
        'else, with the keys "occupation" (the official title in O*NET-SOC 2019) and "soc" (the O*NET-SOC code, '
        'a string shaped like 00-0000.00).',
        'Which O*NET-SOC occupation does this work?\n\n'
        '{input}\n\n'
        'The three statements are tasks O*NET lists for a single occupation. Return only JSON: {"occupation": '
        '<O*NET-SOC 2019 occupation title, string>, "soc": <O*NET-SOC code, string, pattern 00-0000.00>}',
        'A worker describes the job with three task statements taken from O*NET:\n'
        '{input}\n'
        'Identify the occupation in the US O*NET-SOC 2019 taxonomy. Your answer must be a JSON object with '
        'exactly two keys: "occupation", the O*NET-SOC occupation title, and "soc", its code as a string like '
        '00-0000.00. No other text.',
        'Find the O*NET-SOC occupation these tasks belong to (all three are listed for the same occupation):\n'
        '{input}\n'
        'Respond in JSON, no prose: {"occupation": "<official O*NET-SOC 2019 title>", "soc": "<O*NET-SOC code '
        'in the form 00-0000.00>"}',
        'O*NET lists the following among the tasks of one of its occupations.\n'
        '{input}\n'
        'Which occupation of the O*NET-SOC 2019 taxonomy is it? Write only this JSON object: {"occupation": '
        '"...", "soc": "..."}, where "occupation" is the O*NET-SOC occupation title and "soc" is its code in '
        'the form 00-0000.00.',
    ),
    T_TASKS: (
        'List {n} core tasks of the O*NET-SOC occupation "{input}" as O*NET 31.0 states them: the first {n}, in '
        'O*NET\'s order, of the core tasks it words for this occupation alone (a task that another occupation '
        'has in the same or nearly the same words is left out).\n'
        'Reply with JSON only: {"tasks": ["<task statement>", ...]}, exactly {n} statements, each opening with '
        'a verb as O*NET\'s do.',
        'O*NET-SOC occupation: {input}\n\n'
        'What do workers in this occupation do? Give the task statements of O*NET 31.0: its core tasks only, '
        'leaving out any statement O*NET words identically or almost identically for another occupation, in the '
        'order O*NET lists them, and stop after the first {n}.\n'
        'Output one JSON object and nothing else: {"tasks": [...]}, a list of exactly {n} strings, each a task '
        'statement that begins with a verb.',
        'Write the first {n} core tasks O*NET 31.0 lists for the US occupation "{input}" (O*NET-SOC), keeping '
        'O*NET\'s order and skipping the tasks it states in the same or almost the same words for some other '
        'occupation.\n'
        'Return only JSON: {"tasks": ["<task statement, verb first>", ...]} with {n} items.',
        'Which tasks make up the work of "{input}"? Answer with the task statements of the O*NET 31.0 database '
        'for this O*NET-SOC occupation.\n\n'
        'Your answer must be a JSON object with one key, "tasks": a list of exactly {n} statements. Take them '
        'from the tasks O*NET marks as core and words for this occupation only (not in the same or nearly the '
        'same words for another one), in the order O*NET gives, the first {n} of them. Each statement starts '
        'with a verb. No other text.',
        'Core tasks of the O*NET-SOC occupation {input}: give {n}, as O*NET 31.0 states them.\n'
        'Use O*NET\'s own order and take the first {n} core tasks that are worded for this occupation alone (a '
        'statement that another occupation has word for word, or nearly, does not count).\n'
        'Respond in JSON, no prose: {"tasks": ["<task statement>", ...]}, exactly {n} statements, each opening '
        'with a verb.',
        'A vacancy for "{input}" needs its duties. From O*NET 31.0, take the core tasks of this O*NET-SOC '
        'occupation that no other occupation has in the same or nearly the same words, and give the first {n} '
        'in O*NET\'s order.\n'
        'Write only this JSON object: {"tasks": ["...", ...]}, with exactly {n} task statements, each beginning '
        'with a verb.',
    ),
}

# The answer and the score of each task, for the report; score/us_requirements.py is the rule and has every detail.
SCORING = {
    T_PREPARATION: (
        'Answer: one JSON object with one key, {"job_zone": 2 | 3 | 4 | 5} (a number) or {"education": "<one line '
        'of the list in the prompt>"}. The field is read from the key. A class is read from its description, from '
        'the description cut before its first " (", " - " or " or " when that form belongs to one class of the '
        'row only, from its number (a zone name, "1", "1-2" or "one" read as zone 2), or from two of these with a '
        'separator between them ("4: Considerable Preparation Needed"). Strict class_exact: 1 for the gold '
        'class. Lenient class_lenient: for job_zone the same as strict (within_one reported, not scored); for '
        'education the share of respondents in the predicted category over the share in the gold one, at most 1, '
        'where on scale RL the shares of categories 10 and 11 (First Professional Degree, Doctoral Degree) are '
        'added together when the predicted or the gold class is one of them (ONE_LEVEL, pooled, class_scores). '
        'Primary class_blend: the mean of the two. classes() returns {field: [gold, read]}. The score block '
        'needs the field, the scale, the shares by category number and the class descriptions (field_value, '
        'category_names, class_lines). Floors to read a tuned model against: the train majority of the SOC major '
        'group and the nearest train title (floors), not the constant.'),
    T_SOFTWARE: (
        'Answer: {"software": [exactly n names]}. Names are compared by product_key (HTML entities read, case and '
        'punctuation set aside, the words of GENERIC_WORDS left out), and one product counts once. A predicted '
        'name whose product_key is that of an over-listed name (over_listed_products; the names are in the '
        'prompt) is ignored, neither right nor wrong; this test is made on product_key only, never on an alias. '
        'Precision is against every name O*NET lists for the code; any n right names are a complete answer '
        '(recall capped); items beyond n are wrong. Strict f1: a name matches by product_key or by a rule-made '
        'alias (without a leading "The"; the acronym alone when it follows its expansion; the name without its '
        'leading vendor words, or with them, when that names one listed product of the code). Lenient soft_f1: '
        'word overlap over the words of product_key, where an overlap of 0.5 or less earns nothing and a word of the '
        'title or a vendor\'s name alone earns none. Primary f1_blend. recall_asked against the n gold names is reported apart. Outside the '
        'pooled headline: on a held-out code this measures recall of O*NET\'s own lists and spellings.'),
    T_CATEGORY: (
        'Answer: {"choice": "<letter>"}, one of CATEGORY_OPTIONS letters. accuracy, strict and lenient alike; the '
        'letter is read, and the full text of one option in place of the letter counts as that option. Floors: '
        'chance, and the pickers of category_priors (floors), which never read the product.'),
    T_CHOICE: (
        'Answer: {"choice": "<letter>"}, one of OPTIONS letters. accuracy, strict and lenient alike, read as in '
        'us-software-category. Report the three kinds apart, and the rows by the number of wrong options from '
        'the target\'s SOC major group (the tag same_major).'),
    T_FROM_TASKS: (
        'Answer: {"occupation": "<O*NET-SOC title>", "soc": "00-0000.00"}. The existing label_code of '
        'us-title-from-description, unchanged: strict concept_code, lenient soft_code. Report the per-code mean '
        'beside the per-row mean.'),
    T_TASKS: (
        'Answer: {"tasks": [exactly n statements]}. tasks_contrast, strict and lenient alike, outside the '
        'headline: each predicted item (a repeat counts once) is paired with one statement O*NET lists for the '
        'code, the closest pairs first and each statement used once, and earns its chrF against it, the title\'s '
        'words left out, less the mean of its best chrF against each of the statement lists of five other rows, '
        'divided by one minus that mean, clipped to [0, 1]; a statement of the code as written earns 1.0. The row '
        'score is the sum over the first n items divided by max(n, items given). exact_recall is reported apart.'),
}

def H(k):
    """The number that orders a key: ascending, ties broken by the caller."""
    return pick(k, 1 << 32)


def title(code):
    return onet()[code][0]


def soc_answer(code):
    return {"occupation": title(code), "soc": code}


def fill(template, **slots):
    """The template with every slot replaced, in one pass (a filled text is not read again)."""
    return SLOT.sub(lambda found: slots[found.group(1)], template)


def lettered(texts):
    """'a) ...' lines for the options, in the order given."""
    return "\n".join("%s) %s" % (ALPHABET[i], text) for i, text in enumerate(texts))


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def req_class(code):
    """'twin' | 'eval_a' | 'eval_b' | 'seen' | 'train' for an O*NET-SOC code."""
    if code in twin_codes():
        return TWIN
    if code_class(code) in (EVAL_A, EVAL_B):
        return code_class(code)
    return SEEN if pick(HELD_KEY + code[:7], 100) < SHARE else TRAIN


def req_split(codes):
    """The split of a row that names these codes, or None when it is not built."""
    classes = {req_class(c) for c in codes}
    if TWIN in classes or not classes:
        return None
    if classes == {TRAIN}:
        return TRAIN
    if TRAIN in classes:
        return None
    return EVAL_A if EVAL_A in classes else EVAL_B


def kind_of(code):
    """'train', or what is held out in an eval row about this code."""
    return KINDS.get(req_class(code), TRAIN)


def code_drop(code):
    """Why a code carries no row, or None."""
    if req_class(code) == TWIN:
        return "twin code"
    if req_class(code) in (TRAIN, SEEN) and key(title(code)) in heldout_strings():
        return "title is a held-out title or label"
    return None


def admit(tally, task, reason, n=1):
    """Count what is left out, and why; True when it is kept."""
    if reason:
        tally[(task, "left out", reason)] += n
    return not reason


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def job_zones():
    """O*NET-SOC code -> Job Zone (2 to 5), in file order: the codes that have requirement data."""
    return {r["O*NET-SOC Code"]: int(r["Job Zone"]) for r in esco.read_csv(ONET_DIR / "job_zones.csv")}


@lru_cache(maxsize=None)
def zone_names():
    """Job Zone -> its name, as job_zone_reference.csv writes it."""
    return {int(r["Job Zone"]): r["Name"] for r in esco.read_csv(ONET_DIR / "job_zone_reference.csv")}


@lru_cache(maxsize=None)
def category_names():
    """Scale ID -> {category number: description}, RL category 10 cut before ' - '."""
    out = defaultdict(dict)
    for name in CATEGORY_FILES:
        for r in esco.read_csv(ONET_DIR / name):
            scale, number, text = r["Scale ID"], int(r["Category"]), r["Category Description"]
            if (scale, number) == (CUT_SCALE, CUT_CATEGORY):
                text = text.split(CUT_AT)[0]
            out[scale][number] = text
    return {scale: dict(sorted(names.items())) for scale, names in out.items()}


def hundredths(value):
    """A percentage with two decimals as an integer, so that sums are exact."""
    return int(round(float(value) * 100))


@lru_cache(maxsize=None)
def survey(field):
    """code -> {scale: [(category number, share in hundredths of a percent, suppressed, respondents)]}, ascending."""
    name, element, scales = SURVEYS[field]
    out = defaultdict(lambda: defaultdict(list))
    for r in esco.read_csv(ONET_DIR / name):
        if r["Element ID"] == element and r["Scale ID"] in scales:
            out[r["O*NET-SOC Code"]][r["Scale ID"]].append(
                (int(r["Category"]), hundredths(r["Data Value"]), r["Recommend Suppress"] == "Y", int(r["N"])))
    return {code: {scale: sorted(rows) for scale, rows in by_scale.items()} for code, by_scale in out.items()}


def modal_category(shares, respondents=0):
    """The category with the largest share, or None when the two largest are equal or too close to tell apart.

    One respondent of N holds WHOLE / N percent: given the respondents, two
    shares are told apart when their difference times N reaches WHOLE.
    """
    ranked = sorted(shares.items(), key=lambda pair: (-pair[1], pair[0]))
    if len(ranked) > 1:
        gap = ranked[0][1] - ranked[1][1]
        if gap == 0 or (respondents and gap * respondents < hundredths(WHOLE)):
            return None
    return ranked[0][0]


def field_value(code, field):
    """(class number, scale, {category: share}) of a field of a code, or the reason it has none.

    For job_zone the class is the Job Zone itself and scale and shares are None.
    """
    if field == JOB_ZONE:
        return job_zones()[code], None, None
    by_scale = survey(field).get(code, {})
    if not by_scale:
        return "no survey rows"
    if len(by_scale) > 1:
        return "survey rows on two scales"
    scale, rows = next(iter(by_scale.items()))
    if any(suppressed for _, _, suppressed, _ in rows):
        return "a survey row is marked Recommend Suppress"
    shares = {number: share for number, share, _, _ in rows}
    if modal_category(shares) is None:
        return "the two largest shares are equal"
    found = modal_category(shares, min(n for _, _, _, n in rows))
    return "the two largest shares are less than one respondent apart" if found is None else (found, scale, shares)


def class_lines(field, scale):
    """The {classes} block of a field: one line per class."""
    if field == JOB_ZONE:
        return "\n".join("%d = %s" % (zone, name) for zone, name in sorted(zone_names().items()))
    return "\n".join("- " + text for text in category_names()[scale].values())


@lru_cache(maxsize=None)
def statements():
    """O*NET-SOC code -> [Statement], in the order of task_statements.csv."""
    out = defaultdict(list)
    for r in esco.read_csv(ONET_DIR / "task_statements.csv"):
        out[r["O*NET-SOC Code"]].append(Statement(r["Task ID"], r["Task"], r["Task Type"], key(r["Task"])))
    return dict(out)


@lru_cache(maxsize=None)
def descriptions_text():
    """Every O*NET description, as keys, one per line."""
    return "\n".join(key(description) for _, description in onet().values())


def bare(text_key):
    return text_key[:-1] if text_key.endswith(".") else text_key


def near(a, b):
    """True for two word sets that are one text by S1: a Jaccard index of NEAR_PERCENT in a hundred or more."""
    return bool(a | b) and 100 * len(a & b) >= NEAR_PERCENT * len(a | b)


@lru_cache(maxsize=None)
def nearly_shared():
    """The Task IDs of the statements whose words are, or nearly are, those of a statement of another code.

    Two texts that near() takes for one share all but a few of their words:
    of any `spare` words of one, at least one is in the other. So only the
    statements that hold one of a statement's `spare` rarest words are compared
    with it.
    """
    rows = [(code, st.id, words(st.text)) for code, found in statements().items() for st in found]
    count = Counter(w for _, _, found in rows for w in found)
    holders = defaultdict(list)
    for at, (_, _, found) in enumerate(rows):
        for w in found:
            holders[w].append(at)
    out = set()
    for code, task_id, found in rows:
        spare = len(found) * (100 - NEAR_PERCENT) // 100 + 1
        rarest = sorted(found, key=lambda w: (count[w], w))[:spare]
        for at in sorted({at for w in rarest for at in holders[w]}):
            if rows[at][0] != code and near(found, rows[at][2]):
                out.add(task_id)
                break
    return frozenset(out)


@lru_cache(maxsize=None)
def flaws():
    """Task ID -> the rules among S1 (twice), S2 and S3 its statement breaks (a tuple, in that order)."""
    owners = defaultdict(set)
    for code, found in statements().items():
        for st in found:
            owners[st.key].add(code)
    out = {}
    for code, found in statements().items():
        own_title = key(title(code))
        for st in found:
            shared = len(owners[st.key]) > 1
            out[st.id] = tuple(reason for reason, broken in (
                (SHARED, shared),
                (NEARLY, not shared and st.id in nearly_shared()),
                (DESCRIBED, bare(st.key) in descriptions_text()),
                (NAMES_TITLE, own_title in st.key)) if broken)
    return out


def usable(code, rules=USABLE):
    """The statements of a code that break none of these rules, in file order."""
    return [st for st in statements().get(code, ()) if not set(flaws()[st.id]).intersection(rules)]


def note_flaws(tally, task, code, found, rules):
    """Count, by the first rule broken, the statements of a code that `rules` leave out."""
    for st in found:
        broken = [reason for reason in flaws()[st.id] if reason in rules]
        if broken:
            tally[(task, "left out", "statement: " + broken[0])] += 1


@lru_cache(maxsize=None)
def words(text):
    """The words of a text, casefolded."""
    return frozenset(w.casefold() for w in us_titles.WORD.findall(text))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


@lru_cache(maxsize=None)
def text_stems(text):
    return stems(text)


@lru_cache(maxsize=None)
def software():
    """O*NET-SOC code -> [(name, category, hot technology, in demand)], in file order."""
    out = defaultdict(list)
    for r in esco.read_csv(ONET_DIR / "software_skills.csv"):
        out[r["O*NET-SOC Code"]].append(
            (r["Workplace Example"], r["Element Name"], r["Hot Technology"] == "Y", r["In Demand"] == "Y"))
    return dict(out)


@lru_cache(maxsize=None)
def product_key(name):
    """What two spellings of one software product share: its words, without case, punctuation or GENERIC_WORDS."""
    found = [w for w in PRODUCT_WORD.findall(html.unescape(name).casefold()) if w not in GENERIC_WORDS]
    return " ".join(found) or key(name)


@lru_cache(maxsize=None)
def listers():
    """Software name -> how many occupations O*NET lists it for (twin codes counted)."""
    count = Counter()
    for rows in software().values():
        count.update(list(dict.fromkeys(name for name, _, _, _ in rows)))
    return dict(count)


@lru_cache(maxsize=None)
def over_listed():
    """The names listed for more than OVER_LISTED occupations, most listed first."""
    found = [name for name, n in listers().items() if n > OVER_LISTED]
    return tuple(sorted(found, key=lambda name: (-listers()[name], key(name))))


@lru_cache(maxsize=None)
def over_listed_products():
    """The product keys of the over-listed names: a name is cut in any spelling."""
    return frozenset(product_key(name) for name in over_listed())


def general_text():
    """The {general} slot of us-role-software: every over-listed name, most listed first."""
    return GENERAL_JOIN.join(over_listed())


@lru_cache(maxsize=None)
def products():
    """Product key -> (how many occupations list a spelling of it, the categories its spellings are filed under)."""
    codes, filed = defaultdict(set), defaultdict(set)
    for code, rows in software().items():
        for name, category, _, _ in rows:
            codes[product_key(name)].add(code)
            filed[product_key(name)].add(category)
    return {product: (len(codes[product]), tuple(sorted(filed[product]))) for product in codes}


@lru_cache(maxsize=None)
def spellings():
    """Product key -> the names O*NET writes it with, sorted."""
    out = defaultdict(set)
    for name in listers():
        out[product_key(name)].add(name)
    return {product: tuple(sorted(found)) for product, found in out.items()}


@lru_cache(maxsize=None)
def categories():
    """Every software category, sorted."""
    return tuple(sorted({c for _, found in products().values() for c in found}))


def product_drop(product):
    """Why a product is not asked in us-software-category, or None."""
    occupations, filed = products()[product]
    return ("product listed for one occupation" if occupations < 2 else
            "product filed under several categories" if len(filed) > 1 else None)


@lru_cache(maxsize=None)
def category_weights():
    """Category -> how many products us-software-category may ask are filed under it."""
    count = Counter(filed[0] for product, (_, filed) in products().items() if not product_drop(product))
    return {category: count[category] for category in categories()}


def software_order(code):
    """The names O*NET lists for a code, over-listed ones left out, in the order of the answer.

    Each is (step, occupations listed for, name): step 0 in demand, 1 hot
    technology, 2 listed for at least two occupations, 3 for this one alone.
    A second spelling of a product already in the order is left out.
    """
    found = []
    for name, _, hot, demand in software().get(code, ()):
        if product_key(name) not in over_listed_products():
            step = 0 if demand else 1 if hot else 2 if listers()[name] > 1 else 3
            found.append((step, listers()[name], key(name), name))
    out, taken = [], set()
    for step, n, _, name in sorted(found):
        if product_key(name) not in taken:
            taken.add(product_key(name))
            out.append((step, n, name))
    return out


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def item(task, code, user, answer, concepts, **facts):
    row = example(task, LANG, req_split(concepts), user, answer, concepts, SRC_ONET)
    return Item(row, code, kind_of(code), facts)


def data_codes(tally, task):
    """The codes with requirement data that may carry a row of this task, in file order."""
    return [code for code in job_zones() if admit(tally, task, code_drop(code))]


def preparation_items(tally):
    """us-preparation: one row per code and field."""
    out = []
    templates = TEMPLATES[T_PREPARATION]
    for code in data_codes(tally, T_PREPARATION):
        for field in FIELDS:
            found = field_value(code, field)
            if not admit(tally, T_PREPARATION, isinstance(found, str) and "%s: %s" % (field, found)):
                continue
            number, scale, shares = found
            if field == JOB_ZONE:
                answer, value = {field: number}, VALUE_NUMBER
            else:
                answer, value = {field: category_names()[scale][number]}, VALUE_LINE
                tally[(T_PREPARATION, "kept", "%s rows on scale %s" % (field, scale))] += 1
            template = templates[pick("%s|%s|%s" % (T_PREPARATION, code, field), len(templates))]
            user = fill(template, input=title(code), ask=ASKS[field], classes=class_lines(field, scale),
                        key=field, value=value)
            out.append(item(T_PREPARATION, code, user, answer, [code], field=field, gold=number, scale=scale,
                            shares=shares))
    return out


def software_items(tally):
    """us-role-software: one row per code with at least MIN_ITEMS names under the cut."""
    out = []
    templates = TEMPLATES[T_SOFTWARE]
    for code in data_codes(tally, T_SOFTWARE):
        ordered = software_order(code)
        listed = [name for name, _, _, _ in software().get(code, ())]
        under = [name for name in listed if product_key(name) not in over_listed_products()]
        tally[(T_SOFTWARE, "left out", "names of an over-listed product")] += len(listed) - len(under)
        tally[(T_SOFTWARE, "left out", "second spellings of a product")] += len(under) - len(ordered)
        if not admit(tally, T_SOFTWARE, len(ordered) < MIN_ITEMS and "fewer than MIN_ITEMS names under the cut"):
            continue
        kept = ordered[:MAX_SOFTWARE]
        tally[(T_SOFTWARE, "left out", "names over the cap MAX_SOFTWARE")] += len(ordered) - len(kept)
        for step, n, _ in kept:
            tally[(T_SOFTWARE, "kept", "answer items: " + (
                "in demand", "hot technology", "listed for two or more occupations", "listed for one occupation",
            )[step])] += 1
        names = [name for _, _, name in kept]
        user = fill(templates[pick("%s|%s" % (T_SOFTWARE, code), len(templates))], input=title(code),
                    n=str(len(names)), general=general_text())
        out.append(item(T_SOFTWARE, code, user, {"software": names}, [code], n=len(names)))
    return out


def eligible_products(tally):
    """The products of us-software-category: listed for two or more occupations, filed under one category."""
    return {product for product in products() if admit(tally, T_CATEGORY, product_drop(product))}


def category_options(code, name):
    """(options in their places, the right one, how many wrong ones are categories of the code's own software).

    A wrong category is drawn with a chance in proportion to its weight
    (category_weights): the categories are ordered by -ln(u) / weight, u a hash
    in (0, 1], those without weight last. OWN_OPTIONS come from the other
    categories of the code's software, the rest from every category.
    """
    right = products()[product_key(name)][1][0]
    own = {category for _, category, _, _ in software()[code]} - {right}

    def drawn(category):
        number = H("%s|option|%s|%s" % (T_CATEGORY, name, category))
        weight = category_weights()[category]
        return (0, -math.log((number + 1) / ((1 << 32) + 1)) / weight, category) if weight else (1, number, category)

    wrong = sorted(own, key=drawn)[:min(OWN_OPTIONS, CATEGORY_OPTIONS - 1)]
    rest = [c for c in sorted(set(categories()) - {right}, key=drawn) if c not in wrong]
    wrong += rest[:CATEGORY_OPTIONS - 1 - len(wrong)]
    placed = sorted(wrong + [right], key=lambda c: (H("%s|place|%s|%s" % (T_CATEGORY, name, c)), c))
    return placed, right, len(own.intersection(wrong))


def category_items(tally):
    """us-software-category: one row per product, at most CATEGORY_ROWS_PER_CODE per code."""
    eligible = eligible_products(tally)
    codes = set(data_codes(tally, T_CATEGORY))
    pairs = [(code, name) for code, rows in software().items() if code in codes
             for name, _, _, _ in rows if product_key(name) in eligible]
    pairs.sort(key=lambda pair: (H("%s|pair|%s|%s" % ((T_CATEGORY,) + pair)), pair))
    placed, used, out = set(), Counter(), []
    templates = TEMPLATES[T_CATEGORY]
    for code, name in pairs:
        if product_key(name) in placed or used[code] >= CATEGORY_ROWS_PER_CODE:
            continue
        placed.add(product_key(name))
        used[code] += 1
        options, right, own = category_options(code, name)
        user = fill(templates[pick("%s|%s" % (T_CATEGORY, name), len(templates))], input=name,
                    occupation=title(code), options=lettered(options))
        answer = {"choice": ALPHABET[options.index(right)]}
        out.append(item(T_CATEGORY, code, user, answer, [code], name=name, options=options, right=right, own=own))
    listed = {product_key(name) for _, name in pairs}
    tally[(T_CATEGORY, "left out", "product listed by twin codes only")] += len(eligible - listed)
    tally[(T_CATEGORY, "left out", "product without room (its codes are full)")] += len(listed - placed)
    place = {code: i for i, code in enumerate(job_zones())}
    out.sort(key=lambda it: (place[it.code], key(it.facts["name"])))
    return out


def choice_targets(tally, code):
    """The statements of a code that us-task-choice asks for."""
    found = usable(code)
    note_flaws(tally, T_CHOICE, code, statements().get(code, ()), USABLE)
    apart = [st for st in found if not text_stems(st.text) & text_stems(title(code))]
    tally[(T_CHOICE, "left out", "target shares a title word")] += len(found) - len(apart)
    apart.sort(key=lambda st: (H("%s|target|%s|%s" % (T_CHOICE, code, st.id)), st.id))
    tally[(T_CHOICE, "left out", "targets over the cap TARGETS_PER_CODE")] += len(apart[TARGETS_PER_CODE:])
    return apart[:TARGETS_PER_CODE]


def offered(code, target, other):
    """The statement `other` gives as a wrong option for this target, or None."""
    barred = text_stems(title(code))
    own = [words(st.text) for st in statements()[code]]
    ordered = sorted(usable(other), key=lambda st: (
        H("%s|statement|%s|%s|%s" % (T_CHOICE, code, target.id, st.id)), st.id))
    for st in ordered:
        if not text_stems(st.text) & barred and all(jaccard(words(st.text), w) < MAX_JACCARD for w in own):
            return st
    return None


def wrong_statements(code, target, peers):
    """[(code, Statement)]: the wrong options of a target, at most OPTIONS - 1."""
    pool = [x for x in peers if x[:4] != code[:4]]
    out = []
    for part in ([x for x in pool if x[:2] == code[:2]], [x for x in pool if x[:2] != code[:2]]):
        for other in sorted(part, key=lambda x: (H("%s|code|%s|%s|%s" % (T_CHOICE, code, target.id, x)), x)):
            st = offered(code, target, other)
            if st:
                out.append((other, st))
            if len(out) == OPTIONS - 1:
                return out
    return out


def choice_peers(codes):
    """Requirement class of a target -> the codes its wrong statements may come from, in the order of `codes`.

    Train codes for a train target. For a held-out target every held-out code
    that leaves the row in the target's own split: seen and eval_b codes, and
    eval_a codes when the target is one.
    """
    def of(*classes):
        return [code for code in codes if req_class(code) in classes]

    return {TRAIN: of(TRAIN), SEEN: of(SEEN, EVAL_B), EVAL_B: of(SEEN, EVAL_B), EVAL_A: of(SEEN, EVAL_B, EVAL_A)}


def choice_items(tally):
    """us-task-choice: up to TARGETS_PER_CODE rows per code."""
    codes = data_codes(tally, T_CHOICE)
    peers = choice_peers(codes)
    out = []
    templates = TEMPLATES[T_CHOICE]
    for code in codes:
        for target in choice_targets(tally, code):
            wrong = wrong_statements(code, target, peers[req_class(code)])
            if not admit(tally, T_CHOICE, len(wrong) < OPTIONS - 1 and "fewer than OPTIONS - 1 wrong statements"):
                continue
            placed = sorted([target] + [st for _, st in wrong], key=lambda st: (
                H("%s|place|%s|%s|%s" % (T_CHOICE, code, target.id, st.id)), st.id))
            user = fill(templates[pick("%s|%s|%s" % (T_CHOICE, code, target.id), len(templates))],
                        input=title(code), options=lettered([st.text for st in placed]))
            answer = {"choice": ALPHABET[placed.index(target)]}
            others = [other for other, _ in wrong]
            assert req_split([code] + others) == req_split([code]), (code, others)
            out.append(item(T_CHOICE, code, user, answer, [code] + others, target=target.id,
                            options=[st.text for st in placed], others=others,
                            same_major=sum(other[:2] == code[:2] for other in others)))
    return out


def from_tasks_items(tally):
    """us-occupation-from-tasks: up to BUNDLES_PER_CODE bundles of BUNDLE usable statements per code."""
    out = []
    templates = TEMPLATES[T_FROM_TASKS]
    for code in data_codes(tally, T_FROM_TASKS):
        note_flaws(tally, T_FROM_TASKS, code, statements().get(code, ()), USABLE)
        found = sorted(usable(code), key=lambda st: (H("%s|order|%s|%s" % (T_FROM_TASKS, code, st.id)), st.id))
        if not admit(tally, T_FROM_TASKS, len(found) < BUNDLE and "fewer than BUNDLE usable statements"):
            continue
        bundles = [found[i:i + BUNDLE] for i in range(0, len(found) - len(found) % BUNDLE, BUNDLE)]
        tally[(T_FROM_TASKS, "left out", "statements in a last group under BUNDLE")] += len(found) % BUNDLE
        tally[(T_FROM_TASKS, "left out", "bundles over the cap BUNDLES_PER_CODE")] += len(bundles[BUNDLES_PER_CODE:])
        for bundle in bundles[:BUNDLES_PER_CODE]:
            text = "\n".join("- " + st.text for st in bundle)
            user = fill(templates[pick("%s|%s|%s" % (T_FROM_TASKS, code, bundle[0].id), len(templates))], input=text)
            title_word = bool(text_stems(" ".join(st.text for st in bundle)) & text_stems(title(code)))
            out.append(item(T_FROM_TASKS, code, user, soc_answer(code), [code],
                            ids=[st.id for st in bundle], texts=[st.text for st in bundle], title_word=title_word))
    return out


def tasks_items(tally):
    """us-role-tasks: the first MAX_TASKS core statements of a code that are its own."""
    out = []
    templates = TEMPLATES[T_TASKS]
    for code in data_codes(tally, T_TASKS):
        core = [st for st in statements().get(code, ()) if st.type == CORE]
        note_flaws(tally, T_TASKS, code, core, OWN_TEXT)
        found = [st for st in core if not set(flaws()[st.id]).intersection(OWN_TEXT)]
        if not admit(tally, T_TASKS, len(found) < MIN_ITEMS and "fewer than MIN_ITEMS core statements of its own"):
            continue
        kept = found[:MAX_TASKS]
        if not admit(tally, T_TASKS, any(DESCRIBED in flaws()[st.id] for st in kept)
                     and "the list would hold a statement standing in a description"):
            continue
        tally[(T_TASKS, "left out", "statements over the cap MAX_TASKS")] += len(found) - len(kept)
        user = fill(templates[pick("%s|%s" % (T_TASKS, code), len(templates))], input=title(code),
                    n=str(len(kept)))
        out.append(item(T_TASKS, code, user, {"tasks": [st.text for st in kept]}, [code], n=len(kept)))
    return out


BUILDERS = {
    T_PREPARATION: preparation_items,
    T_SOFTWARE: software_items,
    T_CATEGORY: category_items,
    T_CHOICE: choice_items,
    T_FROM_TASKS: from_tasks_items,
    T_TASKS: tasks_items,
}


def note_items(tally, task, items):
    """Count the eval rows by kind (and by field), and what the measures need."""
    for it in items:
        if it.kind != TRAIN:
            tally[(task, "eval row kind", it.kind)] += 1
        if task == T_PREPARATION:
            tally[(task, "rows by field and kind", "%s: %s" % (it.facts["field"], it.kind))] += 1
        if task == T_CHOICE:
            tally[(task, "wrong options from the target's major group", it.kind)] += it.facts["same_major"]
            tally[(task, "rows with %d wrong options from the target's major group" % it.facts["same_major"],
                   it.kind)] += 1
        if task == T_CATEGORY:
            tally[(task, "wrong options among the occupation's own categories", it.kind)] += it.facts["own"]
        if task == T_FROM_TASKS and it.facts["title_word"]:
            tally[(task, "bundles with a word of the title", it.kind)] += 1
        tally[(task, "rows by kind", it.kind)] += 1


def build_items():
    """({task: [Item]}, tally); tally counts (task, what, detail)."""
    tally = Counter()
    items = {}
    for task in TASKS:
        items[task] = BUILDERS[task](tally)
        note_items(tally, task, items[task])
    return items, tally


def build():
    """({task: rows}, tally); tally counts (task, 'left out' | 'kept' | 'eval row kind' | ..., detail)."""
    items, tally = build_items()
    return {task: [it.row for it in found] for task, found in items.items()}, tally


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------


def classes_report():
    """Requirement class -> {gold.us_titles class: codes}, over the codes with requirement data."""
    out = {name: Counter() for name in CLASSES}
    for code in job_zones():
        out[req_class(code)][code_class(code)] += 1
    return {name: dict(sorted(found.items())) for name, found in out.items()}


def share(part, whole):
    return round(part / whole, 4) if whole else None


def measures(items=None, tally=None):
    """The counts the dataset card reports about the sources and the choices made here."""
    if items is None:
        items, tally = build_items()
    by_class = classes_report()
    kinds = (TRAIN,) + tuple(KINDS.values())
    train_software = {tuple(it.row["answer"]["software"]) for it in items[T_SOFTWARE] if it.kind == TRAIN}
    seen = [code for code in job_zones() if req_class(code) == SEEN]
    return {
        "codes with requirement data": len(job_zones()),
        "codes by requirement class": {name: sum(found.values()) for name, found in by_class.items()},
        "requirement classes by gold.us_titles class": by_class,
        "seen codes: SOC major groups": len({code[:2] for code in seen}),
        "seen codes by Job Zone": dict(sorted(Counter(job_zones()[code] for code in seen).items())),
        "train or seen codes left out for a held-out title": sum(
            req_class(code) != TWIN and bool(code_drop(code)) for code in job_zones()),
        "software names listed for more than OVER_LISTED occupations": {
            name: listers()[name] for name in over_listed()},
        "software rows of those names": sum(listers()[name] for name in over_listed()),
        "us-preparation education rows by scale": {
            scale: tally[(T_PREPARATION, "kept", "%s rows on scale %s" % (EDUCATION, scale))]
            for scale in SURVEYS[EDUCATION][2]},
        "longest answer in characters": {
            task: max(len(it.row["messages"][1]["content"]) for it in found) for task, found in items.items()},
        "us-occupation-from-tasks: share of bundles with a word of the title, by kind": {
            kind: share(tally[(T_FROM_TASKS, "bundles with a word of the title", kind)],
                        tally[(T_FROM_TASKS, "rows by kind", kind)]) for kind in kinds},
        "us-task-choice: mean wrong options from the target's major group, by kind": {
            kind: share(tally[(T_CHOICE, "wrong options from the target's major group", kind)],
                        tally[(T_CHOICE, "rows by kind", kind)]) for kind in kinds},
        "us-software-category: mean wrong options among the occupation's own categories, by kind": {
            kind: share(tally[(T_CATEGORY, "wrong options among the occupation's own categories", kind)],
                        tally[(T_CATEGORY, "rows by kind", kind)]) for kind in kinds},
        "us-role-software: eval answers equal to a train answer": sum(
            it.kind != TRAIN and tuple(it.row["answer"]["software"]) in train_software for it in items[T_SOFTWARE]),
        "usable statements (S1, S2, S3) on codes that carry rows": sum(
            len(usable(code)) for code in job_zones() if not code_drop(code)),
        "statements a near text of another code leaves out (S1), beyond the shared ones": sum(
            NEARLY in found for found in flaws().values()),
        "us-task-choice: rows by wrong options from the target's major group, by kind": {
            kind: [tally[(T_CHOICE, "rows with %d wrong options from the target's major group" % n, kind)]
                   for n in range(OPTIONS)] for kind in kinds},
        "held-out codes with a train code of the same six-digit SOC": [
            code for code in job_zones() if req_class(code) in (SEEN, EVAL_A, EVAL_B) and any(
                other != code and other[:7] == code[:7] and req_class(other) == TRAIN for other in job_zones())],
        "us-role-software: eval answer names shown in an eval us-software-category prompt of the same code": sum(
            name in shown for it in items[T_SOFTWARE] if it.kind != TRAIN
            for shown in [{x.facts["name"] for x in items[T_CATEGORY] if x.code == it.code}]
            for name in it.row["answer"]["software"]),
        "us-software-category: products with several spellings": sum(
            len(found) > 1 for found in spellings().values()),
    }


# ---------------------------------------------------------------------------
# Floors: what an answer that knows nothing about the occupation scores
# ---------------------------------------------------------------------------


def mean(values):
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def by_kind(items):
    """{'all': eval items, kind: its items} for the kinds present, in a fixed order."""
    out = {"all": [it for it in items if it.kind != TRAIN]}
    for kind in KINDS.values():
        found = [it for it in items if it.kind == kind]
        if found:
            out[kind] = found
    return out


def pooled(shares, scale, number):
    """The share of a category, with those of its level added when ONE_LEVEL names it."""
    level = ONE_LEVEL.get(scale, ())
    return sum(shares.get(n, 0) for n in level) if number in level else shares.get(number, 0)


def class_scores(it, number):
    """(strict, lenient) of the class `number` as the answer to a us-preparation item.

    job_zone: lenient is strict. education: the share of respondents in the
    predicted category over the share in the gold one, at most 1, the
    categories of ONE_LEVEL counted together.
    """
    facts = it.facts
    strict = float(number == facts["gold"])
    if facts["field"] == JOB_ZONE:
        return strict, strict
    shares, scale = facts["shares"], facts["scale"]
    return strict, min(1.0, pooled(shares, scale, number) / pooled(shares, scale, facts["gold"]))


def best_constant(items):
    """The class that, given as every answer, has the best primary score on these us-preparation items."""
    field = items[0].facts["field"]
    numbers = sorted(zone_names()) if field == JOB_ZONE else sorted(category_names()[SURVEYS[field][2][0]])
    best = None
    for number in numbers:
        scores = [class_scores(it, number) for it in items]
        strict, lenient = mean(s for s, _ in scores), mean(l for _, l in scores)
        found = {"class": number, "strict": strict, "lenient": lenient, "primary": round((strict + lenient) / 2, 4)}
        if best is None or found["primary"] > best["primary"]:
            best = found
    best["rows"] = len(items)
    return best


def mode(values):
    """The most common value, the lowest when several are."""
    count = Counter(values)
    return min(count, key=lambda v: (-count[v], v)) if count else None


def scored(items, guess):
    """Mean strict, lenient and primary scores of guess(item) over us-preparation items."""
    scores = [class_scores(it, guess(it)) for it in items]
    strict, lenient = mean(s for s, _ in scores), mean(l for _, l in scores)
    return {"rows": len(items), "strict": strict, "lenient": lenient,
            "primary": None if strict is None else round((strict + lenient) / 2, 4)}


def neighbour(items):
    """What a guess from the occupation's family or title scores, with no knowledge of the occupation itself.

    'train majority of the SOC major group': an eval code gets the most common
    class of the train codes of its major group (of all train codes when the
    group has none). 'nearest train title': the class of the train code whose
    title shares most word stems with its own (the first in file order when
    several do; train's most common class when none shares a stem). A model
    tuned on the train rows has both for nothing, so its gain is read against
    these and not against the constant. 'leave one out' is the strict accuracy
    of the major-group guess over every code with a row, against the best
    constant.
    """
    gold = {it.code: it.facts["gold"] for it in items}
    train = [it for it in items if it.kind == TRAIN]
    common = mode(gold[it.code] for it in train)
    groups = defaultdict(list)
    for it in train:
        groups[it.code[:2]].append(gold[it.code])

    def nearest(it):
        own = text_stems(title(it.code))
        best = max(train, key=lambda t: len(own & text_stems(title(t.code))), default=None)
        return gold[best.code] if best and own & text_stems(title(best.code)) else common

    def left_out(code):
        return mode([gold[c] for c in gold if c != code and c[:2] == code[:2]]) or mode(
            [gold[c] for c in gold if c != code])

    out = {"leave one out, every code (strict)": mean(left_out(c) == gold[c] for c in gold),
           "best constant, every code (strict)": mean(gold[c] == mode(gold.values()) for c in gold)}
    for kind, rows in by_kind(items).items():
        out[kind] = {
            "train's most common class": scored(rows, lambda it: common),
            "train majority of the SOC major group": scored(rows, lambda it: mode(groups[it.code[:2]]) or common),
            "nearest train title": scored(rows, nearest),
        }
    return out


def preparation_floors(items):
    out = {}
    for field in FIELDS:
        found = [it for it in items if it.facts["field"] == field]
        out[field] = {"best constant": {kind: best_constant(rows) for kind, rows in by_kind(found).items()},
                      "guess from the family or the title": neighbour(found)}
    pooled = [best_constant([it for it in items if it.facts["field"] == field and it.kind != TRAIN])
              for field in FIELDS]
    rows = sum(found["rows"] for found in pooled)
    out["pooled over the fields, best constant per field"] = {
        name: round(sum(found[name] * found["rows"] for found in pooled) / rows, 4)
        for name in ("strict", "lenient", "primary")}
    return out


def software_f1(names, it):
    """Strict F1 of a list of names as the answer to a us-role-software item, names compared by product_key.

    Over-listed names are ignored, a repeat counts once, items beyond n are
    wrong, precision is against every name O*NET lists for the code and any
    n right names are a complete answer.
    """
    n = it.facts["n"]
    listed = {product_key(name) for name, _, _, _ in software()[it.code]}
    given = []
    for name in names:
        if product_key(name) not in over_listed_products() and product_key(name) not in given:
            given.append(product_key(name))
    right = sum(product in listed for product in given[:n])
    if not right:
        return 0.0
    precision, recall = right / len(given), min(right, n) / n
    return 2 * precision * recall / (precision + recall)


def most_listed(codes, limit, cut=True):
    """The names most often listed for these codes (over-listed ones left out when `cut`)."""
    count = Counter(name for code in codes for name, _, _, _ in software()[code]
                    if not (cut and product_key(name) in over_listed_products()))
    return sorted(count, key=lambda name: (-count[name], key(name)))[:limit]


def software_floors(items):
    train = [it.code for it in items if it.kind == TRAIN]
    constant = most_listed(train, MAX_SOFTWARE)
    office = most_listed(list(software()), 5, cut=False)
    groups = {}
    for code in train:
        groups.setdefault(code[:2], []).append(code)
    per_group = {group: most_listed(codes, MAX_SOFTWARE) for group, codes in sorted(groups.items())}
    out = {"constant list": constant, "five most listed names of the file (all over the cut)": office}
    for kind, rows in by_kind(items).items():
        out[kind] = {
            "rows": len(rows),
            "the MAX_SOFTWARE names most listed for train codes, after the cut": mean(
                software_f1(constant, it) for it in rows),
            "the same per SOC major group of train codes": mean(
                software_f1(per_group.get(it.code[:2], constant), it) for it in rows),
            "the five most listed names of the file": mean(software_f1(office, it) for it in rows),
            "the occupation title as the one name": mean(software_f1([title(it.code)], it) for it in rows),
        }
    return out


def best_credit(options, right, score):
    """Expected accuracy of picking the option with the highest score (ties split)."""
    scores = [score(option) for option in options]
    best = [i for i, s in enumerate(scores) if s == max(scores)]
    return (options.index(right) in best) / len(best)


def overlap_credit(it, text):
    """Expected accuracy of picking the option that shares most word stems with `text` (ties split)."""
    right = it.facts["options"][ALPHABET.index(it.row["answer"]["choice"])]
    return best_credit(it.facts["options"], right, lambda option: len(text_stems(option) & text_stems(text)))


def category_priors(items):
    """Pickers of us-software-category that never read the product, or read only its name, by what train says.

    'most often right': the option that is the right one in most train rows.
    'rate': the option with the highest share of right among the train rows
    that offer it. 'most products': the option under which most products the
    task may ask are filed (no train row needed). 'nearest train product': the
    category of the train product whose name shares most word stems with this
    one's, when it is offered and a stem is shared; else the 'rate' pick.
    """
    train = [it for it in items if it.kind == TRAIN]
    right = Counter(it.facts["right"] for it in train)
    shown = Counter(option for it in train for option in it.facts["options"])

    def rate(option):
        return right[option] / shown[option] if shown[option] else 0.0

    def nearest(it):
        own = text_stems(it.facts["name"])
        best = max(train, key=lambda t: len(own & text_stems(t.facts["name"])), default=None)
        if best and own & text_stems(best.facts["name"]) and best.facts["right"] in it.facts["options"]:
            return lambda option: float(option == best.facts["right"])
        return rate

    out = {}
    for kind, rows in by_kind(items).items():
        out[kind] = {
            "the option most often right in train": mean(
                best_credit(it.facts["options"], it.facts["right"], right.__getitem__) for it in rows),
            "the option with the highest rate of being right when offered in train": mean(
                best_credit(it.facts["options"], it.facts["right"], rate) for it in rows),
            "the option with the most products": mean(
                best_credit(it.facts["options"], it.facts["right"], category_weights().__getitem__) for it in rows),
            "the category of the nearest train product by name, else the rate pick": mean(
                best_credit(it.facts["options"], it.facts["right"], nearest(it)) for it in rows),
        }
    return out


def choice_floors(items, subject, n, more=()):
    out = {}
    for kind, rows in by_kind(items).items():
        letters = Counter(it.row["answer"]["choice"] for it in rows)
        out[kind] = {
            "rows": len(rows),
            "chance": round(1 / n, 4),
            "letter shares": {x: share(letters[x], len(rows)) for x in ALPHABET[:n]},
            "best constant letter": share(max(letters.values()), len(rows)),
            "option sharing most words with the " + subject[0]: mean(
                overlap_credit(it, subject[1](it)) for it in rows),
        }
        for name, text in more:
            out[kind]["option sharing most words with the " + name] = mean(overlap_credit(it, text(it)) for it in rows)
    if items and "right" in items[0].facts:
        rows = [it for it in items if it.kind != TRAIN]
        right = Counter(it.facts["right"] for it in rows)
        out["most common right category, share of eval rows"] = share(max(right.values()), len(rows))
        for kind, found in category_priors(items).items():
            out[kind].update(found)
    return out


def digits(code):
    return code.replace("-", "").replace(".", "")


def code_credit(pred, gold):
    """The mean of the prefix matches at 2, 3, 5, 6 and 8 digits of two O*NET-SOC codes."""
    a, b = digits(pred), digits(gold)
    return sum(a[:n] == b[:n] for n in (2, 3, 5, 6, 8)) / 5


def retrieved(text, weight, stems_of):
    """The code whose title and description share the heaviest word stems with a text (the first by code if equal)."""
    own = text_stems(text)
    return max(sorted(stems_of), key=lambda code: math.fsum(weight[w] for w in own & stems_of[code]))


def from_tasks_floors(items):
    """The best constant code, and what the titles and descriptions alone give.

    'best constant code': the mean of the title half (1 for the code itself)
    and the code half. 'retrieval': the O*NET-SOC code whose title and
    description share most word stems with the three statements, each stem
    weighted by ln(codes / codes that hold it); the share of rows where it is
    the right code. A seen code's title and description are train facts, so
    this is what a model that only learned those can do.
    """
    stems_of = {code: text_stems(name + " " + description) for code, (name, description) in onet().items()}
    count = Counter(w for found in stems_of.values() for w in found)
    weight = defaultdict(float, {w: math.log(len(stems_of) / n) for w, n in count.items()})
    out = {}
    for kind, rows in by_kind(items).items():
        gold = Counter(it.code for it in rows)
        best = max(((sum(n * (float(c == g) + code_credit(c, g)) / 2 for g, n in gold.items()), c)
                    for c in sorted(onet())), key=lambda pair: (pair[0], pair[1]))
        out[kind] = {"rows": len(rows), "codes": len(gold), "best constant code": best[1],
                     "label_code of that answer (strict)": round(best[0] / len(rows), 4),
                     "input echoed as the occupation": 0.0,
                     "retrieval over titles and descriptions, exact code": mean(
                         retrieved(" ".join(it.facts["texts"]), weight, stems_of) == it.code for it in rows)}
    return out


def tasks_floors(items):
    """Exact recall only: tasks_contrast needs chrF, which the scorer owns."""
    train = Counter(st for it in items if it.kind == TRAIN for st in it.row["answer"]["tasks"])
    constant = sorted(train, key=lambda st: (-train[st], st))[:MAX_TASKS]
    out = {}
    for kind, rows in by_kind(items).items():
        out[kind] = {
            "rows": len(rows),
            "exact_recall of a constant list of train statements": mean(
                len(set(constant[:it.facts["n"]]).intersection(it.row["answer"]["tasks"])) / it.facts["n"]
                for it in rows),
            "exact_recall of the title echoed": 0.0,
        }
    return out


def floors(items=None):
    """Know-nothing scores on the eval rows, per kind and pooled ('all')."""
    if items is None:
        items = build_items()[0]
    return {
        T_PREPARATION: preparation_floors(items[T_PREPARATION]),
        T_SOFTWARE: software_floors(items[T_SOFTWARE]),
        T_CATEGORY: choice_floors(items[T_CATEGORY], ("product name", lambda it: it.facts["name"]),
                                  CATEGORY_OPTIONS),
        T_CHOICE: choice_floors(items[T_CHOICE], ("title", lambda it: title(it.code)), OPTIONS,
                                more=(("occupation's O*NET description", lambda it: onet()[it.code][1]),)),
        T_FROM_TASKS: from_tasks_floors(items[T_FROM_TASKS]),
        T_TASKS: tasks_floors(items[T_TASKS]),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def sizes(items):
    """task -> rows, characters and estimated tokens (characters / 4) of its train rows."""
    out = {}
    for task, found in items.items():
        chars = sum(len(m["content"]) for it in found if it.kind == TRAIN for m in it.row["messages"])
        out[task] = {"train rows": sum(it.kind == TRAIN for it in found), "characters": chars,
                     "tokens (characters / 4)": chars // 4}
    return out


def report(items, tally, table):
    return {
        "source": SRC_ONET,
        "rows": table,
        "eval rows by kind": {task: {kind: tally[(task, "eval row kind", kind)] for kind in KINDS.values()}
                              for task in TASKS},
        "us-preparation rows by field and kind": {
            detail: n for (task, what, detail), n in sorted(tally.items()) if what == "rows by field and kind"},
        "tally": [[task, what, detail, n] for (task, what, detail), n in sorted(tally.items())],
        "measures": measures(items, tally),
        "train size": sizes(items),
        "floors": floors(items),
        "codes by requirement class": {name: [c for c in job_zones() if req_class(c) == name] for name in CLASSES},
        "scoring": dict(SCORING),
    }


def print_nested(value, indent=0):
    for name, found in value.items():
        if isinstance(found, dict):
            print("%s%s:" % (" " * indent, name))
            print_nested(found, indent + 2)
        else:
            print("%s%s: %s" % (" " * indent, name, found))


def main():
    """Build and write every task and the report; print and return the count table (task -> split -> lang -> rows)."""
    items, tally = build_items()
    table = {task: write_task(task, [it.row for it in items[task]]) for task in TASKS}
    found = report(items, tally, table)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    us_titles.print_tables(table, tally, found["measures"])
    print("\neval rows by kind")
    print_nested(found["eval rows by kind"])
    print("\ntrain size")
    print_nested(found["train size"])
    print("\nfloors on the eval rows")
    print_nested(found["floors"])
    print("\nanswer and score of each task")
    print_nested(SCORING)
    return table


if __name__ == "__main__":
    import argparse
    # no options: --help and a mistyped argument stop here, before anything is read or written
    argparse.ArgumentParser(prog="python3 -m gold.us_requirements",
                            description=(__doc__ or "").strip().splitlines()[0]).parse_args()
    main()
