"""Which module scores which task, and how the tasks add up to one number.

The four family modules (score.occupations, score.requirements, score.us,
score.us_requirements) each expose TASKS, PRIMARY, annotate(row) and score(row, output). Three
additions to that interface, used by the harness:

  STRICT, LENIENT   task -> the metric that reads the same answers strictly
                    (the source's own wording and editorial choices count)
                    and leniently (they do not). The primary of a task is the
                    mean of the two wherever they differ, so the headline is
                    the mean of a strict and a lenient headline and all three
                    are printed side by side.
  classes(row, output) -> {field: [gold class, class read or None]}, from
                    which accuracy, macro-F1 and the confusion table are
                    built. A per-row score cannot carry macro-F1, which is a
                    property of all the rows together.

  TASKS        the 26 task ids, in report order
  FAMILY       task -> 'occupations' | 'requirements' | 'us' |
               'us-requirements'
  PRIMARY      task -> name of its primary metric (STRICT, LENIENT alike)
  GROUP        task -> headline group, or None for a task outside the headline
  OUTSIDE      the tasks whose GROUP is None: scored and reported per task,
               in no group and so in no headline, strict or lenient reading of
               it, or break-down of it
  GROUPS       the 16 headline groups; ESCO_GROUPS the 13 that exist in
               English, Spanish and Portuguese; US_GROUPS the 3 English-only
  KINDS_APART  the groups whose kinds of held-out row are printed apart
  MAX_NEW_TOKENS  task -> the most new tokens a generation script should
               allow for one answer (a ceiling, the same for dev and test)

The headline is the unweighted mean, over the headline groups, of each
group's mean primary over its rows. One rule decides the groups: a task with
fewer than MIN_GROUP_ROWS (150) rows in the test set does not stand alone,
because a group of 57 rows would weigh as much as one of 900 and would carry
most of the headline's noise. So

  - title-candidates (an ambiguous title: name every occupation it may be)
    is pooled row by row with title-normalise (a title: name its
    occupation) in the group 'title-normalise';
  - the five small US tasks (us-title-candidates, us-title-to-esco,
    us-describe-occupation, us-title-from-description, us-esco-crosswalk)
    are pooled in the group 'us-other'.

The family us-requirements is one group by decision, not by that rule: four
of its tasks (us-preparation, us-software-category, us-task-choice,
us-occupation-from-tasks) are pooled row by row in the group
'us-requirements', over all their test rows; the kinds of held-out row
('seen-occupation' and the two unseen ones) are printed apart and none is
selected. Its two other tasks are OUTSIDE the headline: us-role-software and
us-role-tasks ask a held-out code for O*NET's own list of names or of
sentences, in O*NET's own order, which measures recall of lists no model can
work out from the occupation.

That makes 16 groups: 13 over ESCO in three languages and 3 over O*NET-SOC in
English (us-title-normalise, us-other and us-requirements), which are 3/16 of
the headline.

Pure: imports only the scorer modules, which import only score.text and
score.metrics.
"""
from . import occupations, requirements, us, us_requirements

# Of the scorer's rules; written into every report, and score.compare refuses
# reports of different versions. Raise it with every change to a rule.
#   3  which JSON value is the answer (a complete value before a cut-off one,
#      drafts among a prompt's own examples), no word-overlap credit for
#      another concept's preferred label, the pooled reading of
#      role-requirements, every unreadable list item counts, loose keys of
#      plurals of spelling-table words, a two-sided value must be one label.
#   4  the six us-requirements tasks; the headline has a sixteenth group,
#      'us-requirements', and two tasks outside it. The rules of the 20 older
#      tasks are those of 3.
#   5  a full stop, semicolon, colon, comma, quote or bracket around an ISCO or
#      SOC code, and the eight digits of a SOC code alone; a class written as
#      two of its forms with a separator between, and '4.0' for 4.
VERSION = "5"

FAMILIES = (("occupations", occupations), ("requirements", requirements), ("us", us),
            ("us-requirements", us_requirements))
TASKS = tuple(task for _, mod in FAMILIES for task in mod.TASKS)
FAMILY = {task: name for name, mod in FAMILIES for task in mod.TASKS}
PRIMARY = {task: mod.PRIMARY[task] for _, mod in FAMILIES for task in mod.TASKS}
STRICT = {task: mod.STRICT[task] for _, mod in FAMILIES for task in mod.TASKS}
LENIENT = {task: mod.LENIENT[task] for _, mod in FAMILIES for task in mod.TASKS}
_MODULE = {task: mod for _, mod in FAMILIES for task in mod.TASKS}

MIN_GROUP_ROWS = 150
US_OTHER = "us-other"
US_REQUIREMENTS = "us-requirements"
OUTSIDE = (us_requirements.T_SOFTWARE, us_requirements.T_TASKS)
POOLED = {
    "title-candidates": "title-normalise",
    "us-title-candidates": US_OTHER,
    "us-title-to-esco": US_OTHER,
    "us-describe-occupation": US_OTHER,
    "us-title-from-description": US_OTHER,
    "us-esco-crosswalk": US_OTHER,
    us_requirements.T_PREPARATION: US_REQUIREMENTS,
    us_requirements.T_CATEGORY: US_REQUIREMENTS,
    us_requirements.T_CHOICE: US_REQUIREMENTS,
    us_requirements.T_FROM_TASKS: US_REQUIREMENTS,
}
GROUP = {task: None if task in OUTSIDE else POOLED.get(task, task) for task in TASKS}
GROUPS = tuple(dict.fromkeys(GROUP[task] for task in TASKS if GROUP[task] is not None))
US_FAMILIES = ("us", "us-requirements")           # English only
US_GROUPS = tuple(dict.fromkeys(GROUP[task] for task in TASKS
                                if FAMILY[task] in US_FAMILIES and GROUP[task] is not None))
ESCO_GROUPS = tuple(g for g in GROUPS if g not in US_GROUPS)
KINDS_APART = (US_REQUIREMENTS,)

# The most new tokens to allow for one answer. A ceiling, not a target:
# generation stops at the end of the turn. Each is at least 256, so that a
# model that writes a sentence or a code fence before a short answer is not
# cut off, and at least twice the longest gold answer of the task over ALL
# its gold eval rows at 2.5 characters per token (a low rate, so the count is
# high; evalset.build checks this against the gold files and stops when a
# limit is too small). Thinking must be off, or its tokens need a limit of
# their own on top.
CHARS_PER_TOKEN = 2.5
MIN_NEW_TOKENS = 256
MAX_NEW_TOKENS = {
    "title-normalise": 320,
    "title-candidates": 320,
    "title-pivot": 320,
    "title-from-description": 256,
    "describe-occupation": 768,
    "occupation-hierarchy": 448,
    "title-siblings": 256,
    "role-requirements": 1856,
    "role-requirements-bucket": 704,
    "skill-relevance": 256,
    "skill-normalise": 256,
    "skill-occupations": 704,
    "skill-describe": 576,
    "skill-from-description": 256,
    "us-title-normalise": 256,
    "us-title-candidates": 256,
    "us-title-to-esco": 256,
    "us-describe-occupation": 384,
    "us-title-from-description": 256,
    "us-esco-crosswalk": 768,
    "us-preparation": 256,
    "us-role-software": 320,
    "us-software-category": 256,
    "us-task-choice": 256,
    "us-occupation-from-tasks": 256,
    "us-role-tasks": 1152,
}


def annotate(row):
    """Build time: the 'score' block of one gold eval row."""
    return _MODULE[row["task"]].annotate(row)


def score(row, output):
    """Run time: the metrics of one row for one raw output."""
    return _MODULE[row["task"]].score(row, output)


def classes(row, output):
    """Run time: {field: [gold class, read class]} of one row, {} when the
    task has no class field."""
    reader = getattr(_MODULE[row["task"]], "classes", None)
    return reader(row, output) if reader is not None else {}


def primary(row, scores):
    """The primary metric's value in one row's scores."""
    return scores.get(PRIMARY[row["task"]])


def strict(row, scores):
    """The strict reading's value in one row's scores."""
    return scores.get(STRICT[row["task"]])


def lenient(row, scores):
    """The lenient reading's value in one row's scores."""
    return scores.get(LENIENT[row["task"]])
