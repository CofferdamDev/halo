"""The caps of the first training mix, as data: the one place to change them.

The caps come from a quality audit of the gold rows: a few bulk tasks made up
most of the gold, and a LoRA trained on all of it would have become a lookup
table of ESCO labels. Counted here on the train files, the six largest tasks
(skill-relevance, skill-normalise, skill-describe, skill-from-description,
title-normalise, title-pivot) are 228,041 of the 312,404 train rows. The rules
below bring the mix to 116,331 rows, of which those six are 64,624; 18,000 of
these are skill-relevance pairs, a class to decide and not a label to recite,
and the cheapest rows of the mix in tokens.

The six US requirement tasks (gold.us_requirements) came later and are small:
7,703 train rows, 6,324 after the held-out wording, 1.35 million tokens by the
estimate. Five are taken whole and us-task-choice under a ceiling of 2 rows
per occupation, which leaves 5,629 rows and 1.18 million tokens, 6% of the
mix's tokens. Their eval rows hold out the requirements of 127 'seen' codes
whose titles and descriptions the six title tasks train on; no cap knows of
that, mix/build.py refuses such a code in a row of the six (requirement_reason).

Three rules come before any cap (mix/build.py: is_held, set_aside):

  * One prompt wording of every task is kept out of training (HELD_WORDING),
    so that the eval rows written with it measure a prompt the tuned model
    has never read.
  * A train row whose input is, up to case, accents, punctuation and spaces,
    the input of an eval row, or of another train row with another answer, is
    left out; of several rows with the same answer whose inputs differ by
    punctuation only one is kept.
  * A title that the candidates task lists under several occupations is not
    also taught as the title of one (SHARED_TITLES).

A cap is one of three things:

  ALL                 every row the three rules leave
  {"en": n, ...}      at most n rows per language (a cap larger than what
                      exists takes everything)
  n                   n rows in all, spread evenly over the languages the task
                      has (and over its strata, see STRATA); what one cell
                      cannot fill goes to the cells that still have rows

PER_CONCEPT adds a ceiling on the rows of one concept that holds whether or
not the cap is reached. How rows are chosen inside a cap is in mix/build.py.
"""
ALL = None

# (task, cap, the reason in one line), in the order the manifest lists them.
# role-requirements stands before the two tasks of NOVEL, which read what it
# took, and role-requirements-bucket before skill-relevance, which reads both.
CAPS = (
    ("title-normalise", {"en": 9000, "es": 7000, "pt": 4000},
     "bulk look-up: about four titles per occupation in English; es and pt have fewer rows than their caps, "
     "so there the ceiling of 6 rows per occupation is what limits an occupation with dozens of labels"),
    ("title-candidates", ALL,
     "small and the only task that lists every occupation an ambiguous title names"),
    ("title-pivot", {"en": 4000, "es": 4500, "pt": 3500},
     "bulk look-up of translations: under two titles per occupation and language"),
    ("title-from-description", ALL,
     "one row per occupation and language; reading a description is the skill a CV reader needs"),
    ("describe-occupation", ALL,
     "one row per occupation and language; the only occupation task that writes prose"),
    ("occupation-hierarchy", ALL,
     "one row per occupation and language; the only source of the ISCO-08 path"),
    ("title-siblings", ALL,
     "already capped by its builder at 1,500 per language; a choice among near occupations, not a look-up"),
    ("role-requirements", ALL,
     "one row per occupation and language; the core of the entry"),
    ("role-requirements-bucket", 5000,
     "its lists repeat those of role-requirements, so the lists the mix holds nowhere else go first (occupations "
     "whose role-requirements row has the held-out wording or mentions a held-out skill): the cap takes all of "
     "them, and repeats only fill what is left of each of the four lists"),
    ("skill-relevance", 18000,
     "62,680 pairs of one small answer, the cheapest rows of the mix in tokens. Every pair that no list of the mix "
     "states goes first: the unrelated pairs, and each essential or optional pair whose skill the occupation's "
     "role-requirements and bucket rows of the mix do not name; so an occupation gives one to seven pairs per "
     "language. The rest of the cap, about 40% of the rows, says again in another form what a list of the mix "
     "says. The three classes are kept at a third each, where the gold eval rows are 41% essential, 28% optional "
     "and 32% unrelated"),
    ("skill-normalise", {"en": 3600, "es": 3600, "pt": 1765},
     "bulk look-up of skill labels, cut to the size of the title look-ups"),
    ("skill-occupations", 4500,
     "kept near the size of the occupation tasks; its answers are the essential links read backwards"),
    ("skill-describe", 4500,
     "35,510 ESCO definitions to recite: an eighth teaches the register without the recital"),
    ("skill-from-description", 4500,
     "31,772 definitions to look up: as many rows as skill-describe, on skills chosen independently of it"),
    ("us-title-normalise", ALL,
     "English only and already capped per code by its builder; the US layer is small beside ESCO"),
    ("us-title-candidates", 1000,
     "a title shared by several codes is the rarer case: about a fifth of the single-code titles"),
    ("us-title-to-esco", ALL,
     "small and the only bridge from US titles to ESCO"),
    ("us-describe-occupation", ALL,
     "small: one row per O*NET-SOC occupation"),
    ("us-title-from-description", ALL,
     "small: one row per O*NET-SOC occupation"),
    ("us-esco-crosswalk", ALL,
     "small: one row per O*NET-SOC occupation"),
    ("us-preparation", ALL,
     "small: one row per O*NET-SOC occupation and field (Job Zone, level of education), the only rows that say how "
     "much preparation a US occupation asks for; an answer is one number or one line of a list the prompt gives, so "
     "nothing in it can be recited"),
    ("us-role-software", ALL,
     "small: one row per O*NET-SOC occupation, the only rows that name the software of a job; every prompt carries "
     "the same list of 35 general-purpose names the answer must leave out, which is two fifths of a row's text"),
    ("us-software-category", ALL,
     "one row per software product, so no fact is said twice; an occupation with much software gives up to 8 "
     "products, each a different question"),
    ("us-task-choice", ALL,
     "the largest of the six US requirement tasks in tokens (448 thousand of their 1.35 million before the ceiling) "
     "for an answer of one letter, 1.6% of its text: the ceiling of 2 rows per occupation asked about (PER_CONCEPT) "
     "leaves 1,099 of its 1,794 eligible rows and 274 thousand tokens, and every occupation keeps a row. What a "
     "third and a fourth row would add, more task statements of the same occupation, us-occupation-from-tasks and "
     "us-role-tasks already state in the answer or the input of rows that cost less per statement"),
    ("us-occupation-from-tasks", ALL,
     "up to 4 rows per O*NET-SOC occupation, each with three other task statements: reading duties and naming the "
     "occupation is what a CV or vacancy reader does, and us-title-normalise already lets one answer stand in 8 rows"),
    ("us-role-tasks", ALL,
     "small: one row per O*NET-SOC occupation, the US counterpart of role-requirements. It is the one task of the "
     "six that is mostly answer (67% of its text), so with loss on the assistant tokens its 449 rows weigh more than "
     "their count: 95 thousand answer tokens, more than the other five together (67 thousand) and 1.8% of the "
     "mix's; kept whole because each row is the only statement of that occupation's core tasks as a list"),
)

# The prompt wording kept out of training, by its place in the builder's
# table (counted from 0): wording 5 of the tasks with one table of six
# wordings, and format 5 of the requirement and skill tasks, whose prompt is
# one of six instructions followed by one of six formats (wording id 'i.5').
# The place is the same in every language, because the wordings of a task are
# translations of each other: a wording unseen in English is unseen in Spanish
# and Portuguese too. Of an instruction-and-format prompt only the format is
# unseen; its one-line instruction is one of the six the mix has.
HELD_WORDING = 5

# task -> the most rows one concept gives, whether or not the cap is reached.
# title-normalise: in es and pt the cap is larger than what exists, and
# without a ceiling one occupation gave 38 (es) and 58 (pt) rows with the same
# answer. English, whose cap is reached, ends at 4 or 5 per occupation. The
# ceiling is this task's alone: the builders' own caps let one answer stand in
# up to 8 rows of us-title-normalise, 10 of us-title-to-esco and 11 of
# title-candidates.
#
# us-task-choice: a builder cap of 4 targets per occupation made it the
# largest of the six US requirement tasks, 1,794 eligible rows of some 250
# tokens for one letter each. Counted on those rows: a ceiling of 1 leaves
# 561 rows (140 thousand tokens), 2 leaves 1,099 (274 thousand), 3 leaves
# 1,561 (390 thousand), none 1,794 (448 thousand). 2 was chosen: it is the
# lowest ceiling under which an occupation is not known to the task by a
# single statement, it takes the task from a third of the six tasks' tokens
# to under a quarter, and 3 would save only an eighth. The eval rows are not
# touched by it: a ceiling is a rule of the mix.
PER_CONCEPT = {
    "title-normalise": 6,
    "us-task-choice": 2,
}

# Tasks whose cap is also spread evenly over a field of the answer:
# task -> name of the stratum (read by mix.build.stratum).
STRATA = {
    "role-requirements-bucket": "bucket",  # the one key of the answer: which of the four lists
    "skill-relevance": "relation",  # essential | optional | unrelated
    # the one key of the answer: job_zone | education. The cap is ALL, so nothing is spread: the stratum only
    # makes the manifest count the two fields apart (an occupation without a clear modal level has no education row).
    "us-preparation": "field",
}

# Tasks whose rows may restate what the lists of the mix already hold:
# task -> what is compared (read by mix.build.novelty).
#   list  the row's one list is not the same list of the role-requirements
#         row of that occupation and language in the mix (or there is none)
#   pair  the row's skill does not stand in the essential (optional) lists of
#         that role-requirements row nor of the role-requirements-bucket rows
#         the mix took for the occupation and language; an 'unrelated' pair is
#         always new
# A concept gives its new rows before its repeats.
NOVEL = {
    "role-requirements-bucket": "list",
    "skill-relevance": "pair",
}

# Tasks of NOVEL in which every new row of every concept goes before any
# repeat. skill-relevance is one of them since the audit that counted, with
# two to three pairs per occupation and the new ones first only inside an
# occupation, 9,889 of the 12,000 essential and optional pairs restating an
# item of a list the mix holds, while pairs stated nowhere were left out.
NOVEL_FIRST = ("role-requirements-bucket", "skill-relevance")

# single-answer task -> the task that lists several answers for one title.
SHARED_TITLES = {
    "title-normalise": "title-candidates",
    "us-title-normalise": "us-title-candidates",
}

# The concept a row is about, over which a cap takes round-robin
# (read by mix.build.subject):
#   only        the row's single concept
#   occupation  the single ESCO occupation among its concepts
#   skill       the single ESCO skill among its concepts
#   code        the single O*NET-SOC code among its concepts
#   child       occupation-hierarchy: the occupation, not its broader one
#   titled      title-siblings: the occupation the input title names
#   asked       us-task-choice: the O*NET-SOC code whose title the prompt names, not the
#               five codes its wrong statements come from
#   set         all its concepts together (a title shared by several occupations)
CONCEPT = {
    "title-normalise": "only",
    "title-candidates": "set",
    "title-pivot": "only",
    "title-from-description": "only",
    "describe-occupation": "only",
    "occupation-hierarchy": "child",
    "title-siblings": "titled",
    "role-requirements": "occupation",
    "role-requirements-bucket": "occupation",
    "skill-relevance": "occupation",
    "skill-normalise": "only",
    "skill-occupations": "skill",
    "skill-describe": "only",
    "skill-from-description": "only",
    "us-title-normalise": "only",
    "us-title-candidates": "set",
    "us-title-to-esco": "occupation",
    "us-describe-occupation": "only",
    "us-title-from-description": "only",
    "us-esco-crosswalk": "code",
    "us-preparation": "only",
    "us-role-software": "only",
    "us-software-category": "only",
    "us-task-choice": "asked",
    "us-occupation-from-tasks": "only",
    "us-role-tasks": "only",
}

# Tasks whose input is a raw label and whose target is a label: their rows are
# banded by how close the input is to the target (plain, near copy, trivial
# variant), and inside a cap a concept gives its plain rows first.
BANDED = (
    "title-normalise",
    "title-pivot",
    "skill-normalise",
    "us-title-normalise",
    "us-title-candidates",
    "us-title-to-esco",
)

# Tasks whose answer can be worked out from evidence written in the prompt (a
# description to read, options to choose among). Every other task asks for
# ESCO or O*NET content of a train concept from its name: recall. Of the six
# US requirement tasks three give the evidence (task statements to read, a
# statement or a category to choose); us-preparation also lists its classes,
# but which of them an occupation has is recalled, like the software and the
# tasks of the two list tasks.
EVIDENCE_IN_PROMPT = (
    "title-from-description",
    "skill-from-description",
    "us-title-from-description",
    "title-siblings",
    "us-occupation-from-tasks",
    "us-task-choice",
    "us-software-category",
)

MIX_NAME = "gold-v1"

# Share points by which a prompt wording's share of the taken rows may differ
# from its share of the rows the cap chose among before the build stops (the
# choice is a hash, so the shares stay close on their own).
TEMPLATE_DRIFT_LIMIT = 0.05

# The estimate of tokens: an estimate, not a tokenizer. Counted on every tenth
# row of the mix (as first built: see 'tokens_rule' in the manifest) with a
# Gemma-family vocabulary (the EmbeddingGemma 2 GGUF,
# read by the tokenizer of llama.cpp): 4.04 characters per token of user
# text, 4.15 of assistant text, 4.15 in English, 4.08 in Spanish, 3.96 in
# Portuguese; by task between 2.6 (the letters of title-siblings) and 5.7
# (O*NET descriptions). So with 4.0 the sum is about 2% above that count, and
# one row's number is rough: of the 5,723 role-requirements rows 228 counted
# more tokens than their estimate. The longest conversation counted 651
# tokens with the allowance (estimate 725), 441 counted over 512 (estimate
# 1,001) and 2 over 640. Whether Gemma 4 26B shares that vocabulary was not
# checked: its tokenizer is not on the build machine.
CHARS_PER_TOKEN = 4.0
TEMPLATE_TOKENS = 12  # allowance per conversation for the chat template's turn markers

# What the trainer must do with this mix, and the numbers the build prints to
# show why (mix.build.trainer_notes).
#
# The maximum length is not taken from the estimate: at 4.0 characters per
# token the longest conversation is 725 tokens, 6% under 768, and that margin
# is on an estimate. At 3.5 four role-requirements answers are cut at 768, at
# 3.0 it is 227 (Spanish and Portuguese, the end of the last list and the
# closing brace). So the length is bounded at LENGTH_BOUND_CHARS_PER_TOKEN,
# where the longest conversation is 963 tokens, and rounded up to a multiple
# of 128. It is a bound from characters, not a count: at 2.5 characters per
# token, the rate score/registry.py allows for an answer, 16 conversations
# would still pass 1024. With batches grouped by length a longer maximum costs
# nothing, since 22 conversations are estimated over 640.
LENGTH_BOUND_CHARS_PER_TOKEN = 3.0
MAX_SEQUENCE_TOKENS = 1024  # the least the trainer's maximum length may be; mix.build raises it when a row needs more
BATCH_SIZES = (4, 8, 16, 32)  # the sizes for which the cost of padding is worked out
TRAINER_RULES = (
    "Loss on the assistant tokens only (response-only masking). The prompts are about 71% of the tokens and "
    "most of their text is the fixed wording of the task ('why' gives both shares): with loss on every token more "
    "than half of what is trained would be the nearly 800 prompt skeletons, not the answers.",
    "Batches grouped or bucketed by length. The file is in hash order, so nearly every batch holds a long row; "
    "padded to the longest row of each batch in file order an epoch costs what 'epoch_tokens' shows.",
    "A maximum sequence length of at least 'max_sequence_tokens_at_least' tokens: a shorter one may cut the JSON "
    "answers of the longest role-requirements rows at the end of a list. The number covers every conversation at "
    "the rate of 'length_bound' under 'why', which is lower than the estimate's; the trainer must still report how "
    "many conversations it truncated, and that number must be 0.",
    "The budget of a run is counted in tokens, not rows: rows differ tenfold in length.",
    "Count the tokens once with the model's own tokenizer on the training machine and write that count into the "
    "training notes; every token number here is the estimate of 'tokens_rule'.",
)
TRAINER_IF_NOT = (
    "If the trainer cannot mask the prompt, say so before training: the prompts would have to be shortened, and "
    "that changes the gold rows and the eval prompts with them."
)

RESERVED = {
    "rows": [30000, 40000],
    "tokens_at_most": 20000000,
    "for": ["CV reading", "vacancy reading", "CV-to-vacancy gap", "writing"],
    "note": "30,000 to 40,000 rows are reserved for synthetic CV-reading, vacancy-reading, "
            "CV-to-vacancy gap and writing tasks that do not exist yet; they are added with "
            "--extra under another --name, without touching this mix. The reserve is also a budget in tokens, "
            "because such a row holds a document: at most about as many tokens as the gold mix itself, so that "
            "the gold tasks stay at least half of what is trained. At 1,000 to 1,500 tokens a row that is 13,000 "
            "to 20,000 rows, not 30,000 to 40,000; the full count of rows fits only at a mean of 500 to 670 tokens. "
            "A mix built with --extra reports the tokens of the added rows beside both limits.",
}
