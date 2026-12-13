# Occupations data for the Halo entry

Builds the training and evaluation data for a Gemma 4 26B LoRA that reads and
writes about work: job titles, occupations, skills and what a role requires,
in English, Spanish and Portuguese. There are 26 tasks: 14 over ESCO in three
languages and 12 over O*NET-SOC in English, six about titles and six about
what an occupation requires (preparation, software, tasks).

Five things are built here:

- **Gold tasks** (`gold/`, written to `out/gold/`): prompts and answers made
  from ESCO v1.2.1, O*NET 31.0 and the ESCO-O*NET crosswalk. These are public
  and are meant to be published with the model. See `NOTICE` for the credits
  that must travel with them.
- **Eval sets** (`evalset/`, written to `out/eval/`): a fixed test set and a
  smaller dev set, sampled from the held-out gold rows. Every row carries what
  is needed to score an answer to it.
- **A scorer** (`score/`): reads a model's raw outputs and scores them against
  an eval set, with no source data. See "Scoring".
- **A first training mix** (`mix/`, written to `out/mix/`): a capped choice of
  the gold train rows, in the format the SFT trainer reads.

## Running

Python 3.9 or later, standard library only.

The source data sits in one folder that holds `esco/`, `us-layer-data/`,
`cv-bench/` and `jobs-bench/`. It defaults to the parent of this project; set
`HALO_DATA_ROOT` when it is elsewhere. `HALO_OUT` moves the output folder.

    python3 -m gold.occupations
    python3 -m gold.requirements
    python3 -m gold.us_titles
    python3 -m gold.us_requirements
    python3 -m mix.build
    python3 -m evalset.build
    python3 -m score.baselines
    python3 -m score.run --eval out/eval/test.jsonl --pred preds.jsonl --out report.json
    python3 -m score.compare base.json tuned.json

    python3 -m unittest discover -s tests -p 'test_*.py' -t .
    python3 -m unittest tests.audit_gold tests.audit_privacy

`python3 -m tests.audit_gold` and `python3 -m tests.audit_privacy` print the
full reports. The gold builders have no `--check`; two tests that the suite
skips build gold twice in a temporary folder and compare the bytes with
`out/gold`: set `HALO_AUDIT_REBUILD=1` for `tests.audit_gold` (every builder;
`python3 -m tests.audit_gold --rebuild` prints the same; two builds of some
430 MB) or `HALO_TEST_REBUILD=1` for `tests.test_gold_us_requirements` (that
builder alone, 11 MB).

The order is gold, then mix, then evalset. `mix.build` and `evalset.build`
read `out/gold`, so the four gold builders run first; `evalset.build` takes
the held-out wording from the code of `mix/`. Each of the two takes `--check`, which builds again, compares with the files on
disk, writes nothing and exits 1 when they differ. The three `score` commands
read only the files they are given: they need neither the source data nor
`lib/`.

**Without the private folders.** `cv-bench/` and `jobs-bench/` are not
published. Only the three `profile` commands and `tests.audit_privacy` read
them, and the `profile` commands stop with an error when they are missing;
skip them. The gold builders, `mix.build`, `evalset.build`, the scorer and
`tests.audit_gold` never open them, and the unit tests that need them are
skipped when they are absent.

**Source data.** Three public sources, read from these places under the data
root (`lib/paths.py`). Nothing is downloaded by the code.

- `esco/ESCO dataset - v1.2.1 - classification - <lang> - csv/`, one folder
  for each of `en`, `es` and `pt`: the CSV package of the ESCO classification
  v1.2.1 in that language, as downloaded from the ESCO portal of the European
  Commission (esco.ec.europa.eu, "Download") and unpacked under its own name.
  Read: `occupations_<lang>.csv`, `skills_<lang>.csv`, `ISCOGroups_<lang>.csv`
  and, from the English package only, `occupationSkillRelations_en.csv`,
  `broaderRelationsOccPillar_en.csv`, `broaderRelationsSkillPillar_en.csv`
  and `skillSkillRelations_en.csv`.
- `us-layer-data/onet-31.0/`: tables of the O*NET 31.0 Database of USDOL/ETA
  (O*NET Resource Center, onetcenter.org) as CSV files whose first line names
  the columns. `gold.us_titles` reads `occupation_data.csv` (`O*NET-SOC Code`,
  `Title`, `Description`), `job_titles.csv` (`O*NET-SOC Code`, `Job Title`,
  `Short Title`) and `sample_of_reported_titles.csv` (`O*NET-SOC Code`,
  `Reported Job Title`). `gold.us_requirements` reads `task_statements.csv`,
  `software_skills.csv`, `job_zones.csv`, `job_zone_reference.csv`,
  `education.csv` and `education_categories.csv` too.
- `us-layer-data/esco-onet/ONET_Occupations_0_updated.csv`: the ESCO-O*NET
  crosswalk of the ESCO Secretariat and USDOL/ETA, as the ESCO portal
  publishes it; the rows are read from the line that starts with `O*NET Id`.

`NOTICE` holds the credits these sources ask for.

## Row format

One JSON object per line, described in `lib/io.py`: `id`, `task`, `lang`,
`split`, `messages` (user, assistant), `concepts`, `source`, `answer`. Every
prompt states the task and the exact output format, so the unmodified base
model can be scored on the same items.

## Held-out split

`lib/split.py`. An occupation is held out with its whole ISCO-08 minor group
(`eval_a`) or its whole ESCO subtree (`eval_b`); a skill is held out when it is
linked only to held-out occupations or falls in a hashed tenth. A row is train
only when every concept it mentions is train. The rule is a salted hash, so
anyone can recompute it.

`eval_b` holds two kinds of item in the requirement and relevance tasks: an
occupation never seen in training, and a seen occupation paired with a held-out
skill. Report them apart.

The six us-requirements tasks have a hold-out of their own
(`gold/us_requirements.py`). Of the 923 O*NET-SOC codes with requirement data
183 are in no row (US names of a held-out ESCO occupation), 568 are train, 33
are `eval_a` and 12 `eval_b`. The other 127 are 'seen': the US title tasks
train on their titles and descriptions, and their requirements are in no train
row. They are 18 in 100 by a salted hash of the six-digit SOC code, so the
`.00` and `.01` codes of one occupation go together. The row format has no
fourth split, so their rows are written as `eval_b` and told from the rows of
an unseen code by `gold.us_requirements.req_class`; the eval sets call their
kind `seen-occupation`. The mix takes no row about the requirements of those
127 codes, and their rows ask what an occupation known by name requires. Only
in `us-preparation` and `us-software-category` (173 and 100 of the 473 seen
test rows of the headline) is a gain on them a gain in requirements and not in
knowing the occupation. In `us-occupation-from-tasks` the answer itself, the
title and the code, is a train fact: the code of every one of its 100 seen
test rows is an answer of `us-title-normalise` in the mix, and of 84 of them
one of `us-title-from-description` too. In `us-task-choice` the description is
one for 83 of the 100, and it points to the right statement more often than
chance (see the floors). A gain in those two may be a gain in knowing the code.

All 127 seen codes have a title row in the mix and 124 have their description
in it, as an input or an answer; the other three (11-3031.00, 29-2035.00,
43-9071.00; 12 of the 652 seen test rows of the six tasks, 7 of the 174 dev
rows) lost it to the held-out wording. No statement asked stands word for word
in a description of O*NET, but 10 of the 96 seen test rows of `us-role-tasks`
(outside the headline), 3 of the 100 of `us-occupation-from-tasks` and none of
`us-task-choice` have one close to a sentence of the code's own (0.8 of its
content words in it, or a word Jaccard of 0.6). For `eval_a` and `eval_b` the
unit is the code and not its six digits: two `eval_b` codes have a train
sibling of the same six (31-9099.01, 14 test rows, beside 31-9099.02;
17-2051.01, 18 dev rows, beside 17-2051.02).

## Scoring

    python3 -m evalset.build
    python3 -m score.run --eval out/eval/test.jsonl --pred preds.jsonl --out report.json
    python3 -m score.compare base.json tuned.json
    python3 -m score.compare --base base.json --system seed1.json seed2.json seed3.json
    python3 -m score.baselines --score

`evalset.build` writes `out/eval/test.jsonl` (8,768 rows), `dev.jsonl` (2,065
rows) and `manifest.json`; `--check` rebuilds and compares without writing. At
most 100 test rows and 25 dev rows are taken per task, language and kind of
held-out row (50 and 12 for `role-requirements`; for `us-preparation` per
field asked too); every choice is a salted hash, so two builds give the same
bytes. The 7,711 test and 1,809 dev rows of the 20 older tasks are byte for
byte those of scorer version 3; the six us-requirements tasks add 1,057 and
256. Each row is a gold row plus a `score`
block: the labels accepted for each field, the preferred labels of other
concepts that are close to them, the full ESCO and O*NET lists, the codes, the
cluster the row belongs to, a few reference texts of other rows for the prose
tasks (and statement lists of other codes for `us-role-tasks`), and tags for
break-downs. That is why scoring needs only the eval file:
standard library, no source data, no network. The build itself reads the ESCO
and O*NET source files and `out/reports/gold-requirements-scoring.jsonl`, and
the manifest carries the credits of `NOTICE` and the rows per source.

**Dev and test.** A held-out family is on one side only: the ISCO-08 minor
group of an `eval_a` occupation, the ESCO subtree of an `eval_b` occupation,
and a held-out skill with every row about it. A row that names occupations of
families on both sides is left out (1,327 gold eval rows, most of them
`skill-relevance` pairs and `title-siblings` option lists), and so are 14 rows
whose input title or phrase is also a label of another concept, as written or
a hyphen, a plural or a spelling apart: a label of an occupation seen in
training, or of a second held-out occupation (`sous chef`), where one gold
answer of two would be asked for. The build checks that no row id, no family
and no held-out concept a row is about is on both sides. One thing is shared
on purpose: a held-out skill may be named inside a requirements list of the
other side. That is 212 skills in all: 82 are in lists of both sides, 81 that
dev rows are about are named in test lists and 112 that test rows are about
are named in dev lists (the manifest counts each). Ten of the eleven held-out
minor groups fell in test and one (312) in dev, so dev says little about
unseen families: use it to compare checkpoints, per task, not as a small test
set. A us-requirements row is placed by the code it is about: the families
of an unseen code, `onet-req:` and the six-digit SOC code of a seen one, so
every row of one occupation in the six tasks is on one side (137 codes in
test, 35 in dev, none in both). A code that only gave a wrong option of
`us-task-choice` decides nothing: the prompt shows one statement of it and
not its title. 33 codes that dev rows are about gave a wrong option to a
test row, and 80 the other way. Six seen codes are mapped in part to an ESCO
family of the other side (the manifest counts each); their rows ask nothing
of ESCO. `us-title-candidates` has 5 gold eval rows, 4 of them in one family (the
fifth names families of both sides and is left out), and none in dev.

A prediction file is JSONL in UTF-8, one line per row, with the completion
only; `output` must be a string:

    {"id": "<row id>", "output": "<raw model text>"}

`score.run` exits with status 1 when the run is not complete (a row without a
prediction, a line without `id` or `output`, an `output` that is null, a
number or true/false, an id given twice, a row on which the scorer itself
failed), unless `--allow-missing`; with status 2 when a file cannot be read
(not UTF-8, not JSON) or `--out` names a file that is read. `score.compare`
refuses reports of incomplete runs, reports scored on different eval files or
that name none, and reports made by different versions of the scorer
(`score.registry.VERSION`, written into every report beside a hash of the
scorer's source); its output names the metric, the scorer and each
prediction file's hash. `score.registry.MAX_NEW_TOKENS` gives one ceiling of
new tokens per task, the same for dev and test: at least 256, at least twice
the longest gold answer. Thinking must be off. One output is read to at most
20,000 characters and scored in well under a second whatever it holds.

**The headline** is one number in [0, 1], higher is better: the unweighted
mean, over 16 groups, of each group's mean primary metric. Every task is a
group, except that a task with fewer than 150 test rows does not stand alone:
`title-candidates` is pooled with `title-normalise`, and the five small US
tasks form `us-other`. Four of the six us-requirements tasks form one group,
`us-requirements`, by decision and not by that rule (each has over 150 test
rows). As four groups they would be 4 of 19, a fifth of the headline, for one
family of tasks in English over the same few codes. They are `us-preparation`
(244 test rows), `us-software-category` (161), `us-task-choice` (222) and
`us-occupation-from-tasks` (191), pooled row by row over all 818 rows. 473 of
them are `seen-occupation`, 261 `unseen-esco-family` and 84
`unseen-esco-occupation`; `score.run` prints the three apart and selects none. `us-role-software` (117 test rows) and
`us-role-tasks` (122) are scored and reported per task and are in no group:
`score.run` and `score.compare` mark them with `*`, and no headline,
break-down of the headline or interval of it holds them. On a held-out code
they ask for O*NET's own list in O*NET's own wording, which knowing the
occupation gives only in part.

Thirteen groups are over ESCO in three languages; three (`us-title-normalise`,
`us-other`, `us-requirements`) are over O*NET-SOC in English only and carry
3/16 of the headline with 1,171 of the 8,529 headline rows. Two of those three
rest on few families: `us-title-normalise` and `us-other` have 14 clusters
each, and one of them, ISCO minor group 231 (university teachers: the `...
Teachers, Postsecondary` codes), holds 95 of the 187 rows of `us-other` and 54
of the 166 of `us-title-normalise`, which leaves them 3.5 and 6.4 effective
clusters. `us-requirements` has 103 clusters, 24 effective; the same minor
group holds 138 of its rows (17%), and its two unseen kinds have 6 clusters
each, so read the seen kind (91 clusters) and not those. `score.run` prints
this under the table for every group in which one cluster holds a quarter of
the rows.

Every answer is read twice. The **strict** reading wants a label the source
lists and the source's own editorial choices (which bucket a skill is in).
The **lenient** reading gives word-overlap credit to a label in other words
and sets those choices aside; it is never below the strict one. The primary
metric of a task is the mean of the two, so the headline is the mean of a
strict and a lenient headline, and the three are printed side by side:

| task | strict | lenient | primary |
|---|---|---|---|
| `title-normalise`, `title-from-description`, `us-title-normalise`, `us-title-from-description`, `us-title-to-esco`, `us-occupation-from-tasks` | `concept_code`: mean of label credit and code credit | `soft_code`: the same with word overlap for the label | `label_code` |
| `title-pivot`, `skill-normalise`, `skill-from-description` | `concept` | `concept_soft` | `label` |
| `title-candidates`, `us-title-candidates`, `us-esco-crosswalk`, `role-requirements-bucket`, `skill-occupations` | set `f1` | `soft_f1` (for `skill-occupations` an optional link is not a wrong occupation) | `f1_blend` |
| `role-requirements` | `f1` in ESCO's four buckets | `pooled_soft_f1`: buckets ignored, word overlap; items beyond a list's cap stay wrong | `f1_blend` |
| `occupation-hierarchy` | `hierarchy_strict`: mean of the broader occupation and the ISCO path | `hierarchy_soft` | `hierarchy` |
| `title-siblings`, `skill-relevance`, `us-software-category`, `us-task-choice` | `accuracy` | the same | `accuracy` |
| `us-preparation` | `class_exact`: the Job Zone or the level of education | `class_lenient`: for education the share of respondents in the class named over the share in the gold one; for a Job Zone the same as strict | `class_blend` |
| `us-role-software` (outside the headline) | `f1` by product name or a rule-made alias; the 35 general-purpose names in the prompt count neither way | `soft_f1`: word overlap | `f1_blend` |
| `us-role-tasks` (outside the headline) | `tasks_contrast`: chrF to a statement of the code less chrF to the statements of five other codes | the same | `tasks_contrast` |
| `describe-occupation`, `skill-describe`, `us-describe-occupation` | `chrf_contrast` | the same | `chrf_contrast` |

Each scorer module states its metrics in full. Next to the primary, read the
metric that carries the knowledge without ESCO's editorial choices: `linked`
for `skill-relevance` (linked or not, whatever the kind of link), `isco_depth`
and `broader_named` for `occupation-hierarchy`, `pooled_f1` for
`role-requirements`. For `us-preparation` read `job_zone_exact`,
`education_exact`, `education_lenient` and `within_one`; for
`us-role-software` `f1_key` (no aliases) and `recall_asked`; for
`us-role-tasks` `exact_recall`.

**Intervals.** The 95% interval resamples clusters, not rows: a cluster is the
held-out minor group a row's occupation belongs to, or the skill a row is
about, or the six-digit SOC code of a us-requirements row on a seen code,
with all its rows in every task and language (1,037 clusters in test).
Rows about one family are right or wrong together; on the constant-answer
baseline the cluster interval of the headline is four times as wide as the
interval that resamples rows, which is printed beside it for comparison.
The interval is nominal: nearly half the test rows (47%) sit in ten families,
and when simulated on the layout of the 7,711 older rows (not yet on the new
one, whose added clusters are small) it covered the truth about 91 times in
100 for the headline (92 for a paired difference, 88 to 96 for a single
group). A task or
group with fewer than 10 clusters gets no interval at all (in test
`us-title-candidates`, one cluster, and `us-title-to-esco`, eight; in dev six
of the small tasks), and `score.compare` then says `too few clusters`.
`score.compare` pairs the rows of two reports and resamples the same clusters
for both; it also prints the strict and lenient differences and the detectable
difference (2.8 standard errors). With several runs per side it compares the
per-row means; that interval leaves out the run-to-run variance, which is
printed apart. One comparison prints 28 intervals (the file holds 16 more, one
per group): read the headline first, and want a difference to clear zero with room.

**What a comparison can show.** Between the two baselines `majority` and
`shuffled` (`out/eval/reports/compare.majority-shuffled.json`) the detectable
difference of the headline is 0.018. Per group it runs from under 0.03 (the
list, prose and skill-label groups, on answers that score near zero) to 0.04
for `us-other`, 0.06 to 0.07 for `us-requirements`, `skill-relevance` and
`title-siblings`, 0.11 to 0.12 for `title-normalise`, `title-from-description`
and `us-title-normalise` and 0.16 for `occupation-hierarchy`, where a code is
right or wrong for a whole family. So the headline resolves about 0.02 to
0.03; no single group can be trusted to show a gain of 0.05, and the US
groups least of all. Of the six tasks alone, `us-preparation` shows 0.19 (one
constant class is right or wrong for a whole family), `us-software-category`
0.12, `us-task-choice` 0.09, `us-occupation-from-tasks` 0.07 and
`us-role-software` 0.35. Over the ESCO rows of an unseen wording (1,261) the same
pair gives 0.023 against 0.017 over the seen ones.

The report also gives every metric of every task, the primary by language,
split, kind and difficulty, and accuracy, macro-F1 and the confusion table of
the class fields. The headline by language is over the 13 ESCO groups only, so
the three numbers compare, with the US groups apart. Kinds are compared over
the groups that have both `unseen-family` and `unseen-occupation` rows;
`held-out-skill` rows exist in 6 tasks only and the US rows have kinds of
their own (`unseen-esco-family`: the ESCO occupation their code maps to is
held out, the SOC family is not; `seen-occupation`: see "Held-out split"; it
is in the `us-requirements` group only). Every break-down says how many groups it is
a mean of.

Every eval row is also tagged `wording`: `seen` when the training mix holds
prompts with the row's wording, `unseen` when that wording is never trained on
(see "Training mix"; 1,487 of the 8,768 test rows and 323 of the 2,065 dev
rows). The report gives the headline for each over the 13 ESCO groups
(`by_wording`, 1,261 unseen rows, 51 to 157 per group, which it lists) and
over the three US groups apart (`by_wording_us`, 187 unseen rows, 130 of them
in `us-requirements` and 26 and 31 in the other two: too few to read). A tuned model that scores well on `seen` and no better than the base
model on `unseen` has learned the prompts, not the work; a gain under about
0.03 cannot be told from none there.

**What the scorer forgives**, so that a model never trained on this data is
scored on what it knows:

- Format: text around the JSON, code fences, chat markers, a trailing comma,
  an answer cut off by the token limit. The answer is the last JSON value of
  the asked shape that is not a copy of the prompt's format template, so a
  restated format, a draft, a `[1]` footnote or the quoted question before the
  answer do no harm, also where the prompt itself lists its legal answers as
  JSON. A value cut off by the end of the text gives way to a complete one
  before it (a model that repeats its answer up to the token limit has given
  it), and a next turn written without its markers (a line `user`, later a
  line `model`) is not read. One field under another key (`{"answer": "b"}`)
  is read as that field. Single-quoted JSON is not read.
- Spelling of a label: capitals, accents, punctuation, spacing, a leading
  article, a trailing `(ESCO)`, either half of a `masculine/feminine` pair or
  both in any order, a plural for a singular, British or American (Portugal's
  or Brazil's) spelling; for O*NET-SOC titles also the word order
  (`Hand Packers and Packagers`).
- Choice of label: any label ESCO or O*NET lists for the right concept counts
  (`concept`), the preferred one is reported apart (`exact`), and a label in
  other words earns its word overlap (`soft`). In Spanish and most of all in
  Portuguese ESCO lists few alternative labels (9 in 10 Portuguese skills have
  none), so there `concept` is close to `exact` and the lenient reading is the
  one that tells knowing the skill from knowing ESCO's wording.
- Codes by prefix: an ISCO-08 code right to 3 digits of 4 scores 0.75; an
  O*NET-SOC code is compared at 2, 3, 5, 6 and 8 digits. A code may be followed
  by its title, stand in brackets or quotes, end in a full stop, and a SOC code
  may be its eight digits alone. A wrong digit is wrong.
- Classes by number or words, or both (`4`, `Job Zone Four`, `Job Zone 4:
  Considerable Preparation Needed`, `6. Bachelor's Degree`) when both name one
  class.
- Lists as sets, in any order: precision against everything the source lists;
  recall capped, so that any right items, as many as the prompt asked for at
  most, are a complete answer (which of them the gold answer kept follows a
  count of links no model can see; `recall_asked` still reports that).
- Prose by overlap with the source text, never by equality: `chrf_contrast` is
  chrF (case and accents folded, precision and recall weighted alike) against
  the row's own reference less the mean against five references of other rows,
  rescaled so the reference itself is 1.0, with the words of the title left
  out. Plain chrF gave a third of its range to any fluent text in the house
  style; this gives it nothing. A reference of another row that is the row's
  own with one word changed (chrF above 0.8) is never one of the five.

**What it does not forgive.**

- The input copied out. A label written in the prompt, its plural or its
  other gender, earns nothing as an alternative label, and word overlap counts
  only for a word the input did not give. That guard has a price: where ESCO's
  label is made of the input's words, an answer in other words has no word
  left to earn with. The preferred label with one neutral word added earns no
  overlap in 16% (English), 8% (Spanish) and 24% (Portuguese) of the
  `title-normalise` rows, in 4 to 14% of the `skill-normalise` rows and in 37
  to 47% of the `occupation-hierarchy` rows that have a broader occupation;
  there the lenient reading can add nothing to the strict one, so read
  `broader_named` with that in mind.
- Another concept. A label that is another concept's preferred label is that
  concept: it is never accepted, and in a single label and in a list of
  occupations it earns no word overlap either when it shares half its content
  words or more with an accepted label (`landscape designer` for `landscape
  gardener`, `Geólogo/Geóloga` for `Geólogo de exploração`). ESCO's labels
  come in families (`... shop manager`, `... lecturer`), and without this rule
  the preferred label of some other occupation earned more than half the label
  credit in a third to three fifths of the title rows. A more distant label of
  another concept keeps its overlap, which is under 0.5. In the requirement
  lists the rule is not applied: precision there is already against everything
  ESCO links to the occupation, and `manage budgets` for `manage operational
  budgets` is the skill in other words.
- Two answers in one field. Either side of a slash must be the same label in
  the other gender (compared one gender at a time), or the value is read as
  one, wrong, label.
- Lists that run on. Items beyond the asked number are wrong, in the strict
  and in the lenient reading, and every item that cannot be read (null, `{}`)
  is a wrong item.

**Baselines without a model** (`score.baselines --score` writes the
prediction files to `out/eval/baselines/`, their reports and three
comparisons to `out/eval/reports/`, and prints this table; run it after every
`evalset.build`). Five ceilings score 1.000 on every row of test and dev: the
gold answers, the gold answers rewritten with every kind of noise listed
above, after a restated format, after the quoted question, and after a draft
that is another row's answer. An empty answer scores 0.000, and so does
single-quoted JSON on the 23 JSON tasks (the three prose tasks read the text,
which gives that file a headline of 0.138). The floors are answers that know
nothing: the input copied out (`echo`; for `title-siblings`,
`us-software-category` and `us-task-choice` the option spelled most like the
input, for the three tasks that give a description and for
`us-occupation-from-tasks` the first six content words), the same
dressed up as a `masculine/feminine` pair or in the plural (`echo-variant`),
one constant answer per task with the best constant code (`majority`; for the
us-requirements tasks the best class per field, the letter most often right,
the products most often listed, the best occupation, all chosen on the file
itself), the gold answer of a row about another concept (`shuffled`; for
`us-preparation` of the same field), one sentence that
says nothing (`template`, prose only), and the prompt copied out (0.000
everywhere). On the test set:

| | echo | echo-variant | majority | shuffled | template |
|---|---|---|---|---|---|
| headline (16 groups) | 0.084 | 0.084 | 0.096 | 0.078 | 0.065 |
| `title-siblings` | 0.463 | 0.463 | 0.183 | 0.185 | 0.183 |
| `skill-relevance` | 0.416 | 0.416 | 0.416 | 0.351 | 0.416 |
| `occupation-hierarchy` | 0.000 | 0.000 | 0.335 | 0.190 | 0.250 |
| `title-candidates` (53 rows) | 0.336 | 0.336 | 0.000 | 0.000 | 0.000 |
| `us-title-to-esco` (63 rows) | 0.063 | 0.063 | 0.268 | 0.149 | 0.000 |
| `us-title-candidates` (4 rows) | 0.000 | 0.000 | 0.000 | 0.225 | 0.000 |
| `skill-from-description` | 0.172 | 0.172 | 0.000 | 0.001 | 0.000 |
| `us-title-from-description` (39 rows) | 0.086 | 0.086 | 0.113 | 0.064 | 0.000 |
| `title-normalise` | 0.001 | 0.002 | 0.093 | 0.076 | 0.000 |
| `title-from-description` | 0.027 | 0.027 | 0.087 | 0.051 | 0.000 |
| `us-title-normalise` | 0.018 | 0.018 | 0.075 | 0.035 | 0.000 |
| `us-describe-occupation` (39 rows) | 0.000 | 0.000 | 0.000 | 0.080 | 0.014 |
| `us-esco-crosswalk` (42 rows) | 0.063 | 0.063 | 0.000 | 0.066 | 0.000 |
| `describe-occupation` | 0.000 | 0.000 | 0.000 | 0.034 | 0.025 |
| `skill-describe` | 0.000 | 0.000 | 0.000 | 0.017 | 0.019 |
| the other 5 older tasks | under 0.03 | under 0.03 | 0.000 | under 0.03 | 0.000 |
| `us-requirements` (the group) | 0.149 | 0.149 | 0.233 | 0.164 | 0.139 |
| `us-preparation` | 0.000 | 0.000 | 0.386 | 0.250 | 0.257 |
| `us-software-category` | 0.298 | 0.298 | 0.236 | 0.205 | 0.093 |
| `us-task-choice` | 0.302 | 0.302 | 0.203 | 0.158 | 0.162 |
| `us-occupation-from-tasks` | 0.037 | 0.037 | 0.071 | 0.026 | 0.000 |
| `us-role-software` (outside, 117 rows) | 0.000 | 0.002 | 0.181 | 0.021 | 0.000 |
| `us-role-tasks` (outside, 122 rows) | 0.000 | 0.000 | 0.022 | 0.015 | 0.000 |

(The template column of the six is one default answer: the first class of the
list, option `a`, nothing.)

No task is above 0.5 on these floors, in test or in dev. A rule that reads
job words of the title is, on one task: `us-preparation` (`Postsecondary` is
the top zone and a doctorate, `Engineer` or `Manager` a bachelor's degree, and
so on) at 0.63 in test and 0.56 to 0.61 in dev, two such lists written by
hand, with no model and no train data (0.59 to 0.60 on the seen kind, 0.74 to
0.76 on `unseen-esco-family`). With it and the best printed floors of the
three others the group `us-requirements` is at 0.35; an auditor's prompt-only
rules for all four reached 0.37 in test and 0.31 in dev. So read a model's
`us-requirements` against 0.37, not against the 0.233 of the table; the
headline moves by 0.009 for it. In `title-siblings` the option
whose label shares most character 3-grams with the title is the right one in
46% of the rows (51% in English, 44% in Spanish and Portuguese): siblings are
told apart by the one word the title shares with its own. Each row is tagged
with whether that rule finds it (`spelling`), and is `hard` only when neither
it nor shared words do (307 of 600 rows): read the accuracy on the hard rows.
`skill-relevance` has three classes and 42% of its rows are `essential`; a
model that told linked from unlinked perfectly and always said `essential`
would score 0.733, which is why `linked` is reported. In
`skill-from-description` the first six content words of the description earn
0.17 (0.34 on the lenient reading, nothing on the strict one), because a
description repeats words of its label even with the label masked: 0.24 where
the text keeps all of them, 0.05 where it keeps none (tag `band`). In
`title-candidates` the title is itself the preferred label of one candidate
in about half the rows. In `occupation-hierarchy` half the rows have no
broader occupation, and a constant code is right at the first digit often
because the test rows come from few families. The description of another
occupation of the same minor group scores 0.22 to 0.27 on
`describe-occupation`: that much of the prose score is knowing the family. A
model has to beat these numbers, not zero: taking for each group the best of
the five floors gives a headline of 0.132, taking for each task the best gives
0.138, and an auditor's script that chose its trick per task over the 20 older
tasks reached 0.144 before the `echo` floor learned two of its tricks. Read a
base model's headline against about 0.15, not against 0.096.

**The six us-requirements tasks, what their numbers mean.** The five ceilings
are 1.000 on every row, as everywhere: that says the scorer can read a right
answer, not that a person would give it.

- `us-preparation` is read against two numbers that cost a model nothing it
  does not already have. The gold builder computes them over the 307 eval rows
  (`python3 -m gold.us_requirements` prints them and
  `out/reports/gold-us-requirements.json` holds them): the most common class
  of the train codes of the SOC major group scores 0.58 on Job Zones and 0.60
  on education, and the class of the train code with the nearest title 0.65
  and 0.57. By kind they differ: the major group gives 0.18 and 0.28 on
  `unseen-esco-family`, where most rows are those university teachers and
  the train majority of their SOC group is a zone lower, and the nearest title 0.79
  and 0.58. The best constant is 0.386 in the test set. In the test set the
  major group is right in 132 of the 244 rows (54%) and 10 of the 56
  `unseen-esco-family` rows (tag `band`; `hard` rows are the 112 where it is
  wrong). The gold answer of the next code in SOC order scores 0.62 over all
  eval rows. A tuned model at 0.60 has learnt the families, not the codes, and
  a rule on words of the title alone is at 0.63 in test (above).
- `us-software-category` follows O*NET's own filing. A hand reading of a small
  sample of rows, not recorded, found a category a person who knows the product
  would not choose in about one row in eight, so a ceiling for knowledge is
  roughly 0.88 and not 1.0. No asked product is a train product, but 18 of the
  199 asked in test and dev have a train variant of the same category in the
  mix, one name's words inside the other's (`Microsoft ASP.NET`, `Microsoft
  ASP.NET Core MVC`). Pickers that never read
  the product: the best constant letter 0.21 over all eval rows (0.24 in test),
  the option with the most products 0.21, the option spelled most like the
  product name 0.30 in test (48 of 161 rows, tag `spelling`), and the category
  of the train product nearest by name 0.35 over all eval rows. `hard` rows
  (112 in test) are the ones neither word nor spelling of the name points to.
- `us-task-choice` has a wrong option as defensible as the right one in about
  one row in twenty by the same kind of unrecorded reading, so read its ceiling
  as roughly 0.95. Chance is 0.167. The
  option sharing most words with the occupation's O*NET description scores
  0.41: a train fact for a seen code, and the number a tuned model has to beat
  on those rows. The option spelled most like the title scores 0.30 in test
  (67 of 222 rows). Read the rows by `same_major` (how many wrong options are
  from the target's SOC major group): 134 of the 222 test rows have all five,
  and 95 of them are `hard`.
- `us-occupation-from-tasks` is `us-title-from-description` with three task
  statements for the description. Finding the code whose title and description
  share most words with the three is right in 29% of the rows (exact code).
  A word of the title stands in the statements in 59% of the test rows (112 of
  191, tag `title_word`).
- `us-role-software` and `us-role-tasks` are outside the headline because on a
  held-out code they measure recall of O*NET's own list. The eight products
  most listed score 0.181 on `us-role-software` in test, and that is one
  family: 0.714 on the 28 `unseen-esco-family` rows, 20 of which are
  postsecondary teachers and teaching assistants with nearly the same software
  list, and 0.014 on the 83 seen-code rows. The kinds of this task say nothing
  by themselves. A product's name without its vendor counts only when the rules
  can make the alias (a vendor is one that opens two or more names of the file,
  and an alias two products of the code share names neither: `Pro Tools` where
  O*NET lists both `Avid Pro Tools` and `Avid Technology Pro Tools`), so the
  task understates knowledge of those. Answers that name any other product of the code are
  right (precision is against everything listed), and an alias made by rule
  counts as the product (`f1_key` leaves the aliases out). `us-role-tasks`
  gives a statement in other words part credit and another occupation's
  statement none; its floors are 0.02.

The prose tasks reward the source's wording: in the second audit a correct
description written in other words scored 0.13 to 0.45 on `chrf_contrast`,
and only near-verbatim recall of the ESCO or O*NET text scored above 0.8. A
tuned model will gain there partly by learning the house wording; `token_f1`
is reported beside it.

**Not checked yet.** The thinking and turn markers `score.text` removes
(`<start_of_turn>`, `<|turn>`, `<|channel>thought`) have not been compared
with a real Gemma 4 generation. Before any base-model number is published,
look at one raw output, at `parsed`, and at the count of outputs that hold a
copy of the prompt, which `score.run` prints. Token counts in
`out/eval/manifest.json` are estimates at 2.5 characters per token (a low
rate, so the ceilings are high), those of the mix manifest at 4.0; neither is
a tokeniser's. `us-role-tasks` has the second longest answers (a ceiling of
1,152 new tokens) and costs about 64 ms a row to score. A prose answer written twice over scores about 0.6 of what it
scores once: `chrf_contrast` does not look for a repeat.

## Training mix

    python3 -m mix.build
    python3 -m mix.build --check

`mix.build` writes `out/mix/gold-v1/`: `train.jsonl` (116,331 rows of
`id`, `task`, `lang`, `source`, `messages`), `train.messages.jsonl` (the
`messages` alone, the file the SFT trainer reads with
`conversation_field: messages`) and `manifest.json`. Two builds give the same
bytes, and `--check` holds that: it builds again, writes nothing and exits 1
when a file on disk differs. `--extra FILE --name NAME` appends other rows (the
synthetic documents, when they exist) under another name and reports them
against the reserve.

The gold train rows are 312,404 and lopsided: five tasks hold nearly two
thirds of them. The mix takes a capped share per task and language (`mix/caps.py`, each
cap with its reason), spread over concepts before any concept gives a second
row. The six us-requirements tasks have 7,703 train rows; the mix takes
5,629 of them (1.18 million estimated tokens, 6% of the mix's): 828 of
`us-preparation`, 418 of `us-role-software`, 1,116 of `us-software-category`,
1,099 of `us-task-choice` (at most two per occupation asked), 1,719 of
`us-occupation-from-tasks` and 449 of `us-role-tasks`. None names the
requirements of a held-out code. Three rules beyond the caps:

- **One wording is never trained on.** Each task has six prompt wordings (or
  six output formats); the last one is left out of the mix in every language,
  so the eval sets can tell learning the task from learning the prompts.
  52,179 train rows have it: 52,162 are left out for that alone, and the
  other 17 are among the rows set aside below. For the seven tasks whose
  prompt is an instruction plus a format, only the format is unseen. Most of
  those rows a cap would have cut anyway; the rule costs the mix 9,419 rows,
  all in tasks whose cap does not bind. In the ESCO tasks with one row per
  occupation and language about four occupations in ten lose one language
  and 14 to 27 of some 2,400 lose all three. The US tasks have one language,
  so there the concept's row is gone: `us-describe-occupation` loses 128 of
  712 codes, `us-title-from-description` 118 of 712, `us-esco-crosswalk`
  104 of 593, `us-role-tasks` 91 of 540, `us-role-software` 74 of 492 and
  `us-preparation`, with two rows per code, 29 of 568. The mix holds prompts
  of 795 different skeletons.
- **Nothing an eval row asks is in it.** 236 train rows are set aside: 14
  whose input is an eval row's input of the same task with punctuation and
  spaces ignored (`delivery woman`, `deliverywoman`); 88 whose input has two
  answers in training when read that way (`hand carver` is a stone engraver,
  `handcarver` a woodcarver); 24 single-answer rows for a title the
  candidates task gives several occupations; and 110 repeats of one input
  with one answer, a punctuation mark apart. Two spellings a space apart
  with one answer both stay. The build stops on a held-out concept, an eval
  id, an eval prompt, or an input that breaks the first two of these rules.
  Inputs are compared inside one task.
- **New before repeated.** A `role-requirements-bucket` row is taken first
  when its list is in no `role-requirements` row of the mix, and a
  `skill-relevance` pair first when no list of the mix states it, neither
  the occupation's `role-requirements` row nor its bucket rows. Every such
  list is in the mix, and so are all 4,791 essential and optional pairs that
  no list states; an unrelated pair is stated by no list, and those fill
  their third of the cap. What is left of the two caps repeats a list: 817
  of the 5,000 bucket rows, and 7,209 of the 18,000 pairs (40%), which say
  again as a class what a list says.

`manifest.json` says how to train on it, and the training config must repeat
it: loss on the assistant tokens only (the prompts are 71% of the tokens and
79% of their characters are fixed wording), batches grouped by length (padding
in file order costs 1.5 to 2.6 times the tokens), a maximum length of at least
1,024 tokens. An epoch is about 19.4 million tokens at 4 characters per token;
counted on every tenth row of the mix without the us-requirements tasks, with
a Gemma-family vocabulary, the estimate was 2% high, and it has not been counted with Gemma 4 26B's own tokeniser. That is
why the maximum length is not taken from the estimate. The longest
conversation is 2,852 characters, 725 tokens by the estimate, which 768 would
cover with 6% to spare; at 3 characters per token it is 963 tokens and 227
`role-requirements` answers in Spanish and Portuguese would lose their end at
768. The manifest bounds the length at that rate (`length_bound`), and the
trainer must still report that it truncated nothing.

The manifest also carries the attribution of `NOTICE`, the rows per source,
and what the mix is by nature: 84% of its rows ask for recall of a concept
seen in training, 95% of the answer characters with them, so the held-out rows are the only evidence that anything
general was learned.

**Answer habits.** `priors` in the manifest gives, for seven tasks, how often
an answer has a form a model can pick up without knowing the concept, in the
mix and in all gold eval rows. The gaps follow from the split, not from a
cap, and no cap corrects them. `'broader': null` is 62% of the
`occupation-hierarchy` rows of the mix and 45% of the eval rows. A
`role-requirements` answer lists the full 12 essential skills in 57% of the
mix and 80% of the eval rows: the held-out families have longer lists, and
held-out skills are removed from train lists. A tuned model that has
learnt to say `null`, or to stop before 12, loses on the eval rows for that
alone: read `broader_named` and `recall_asked` in the report before reading a
lower `occupation-hierarchy` or `role-requirements` score as lost knowledge.
The other gaps over 10 points are in `skill-normalise` (`reuse`),
`skill-occupations` (lists of two) and `us-esco-crosswalk` (one match).

## Stage B: decision rows

The rows that teach a small model to decide with one letter, and the side
files of the two other models of the suite (a tuned retriever, M1, and a
small scorer, M2). Built from ESCO, O*NET and the engine's own registry
vectors (EmbeddingGemma 2 embeddings of every ESCO label, read from
`esco/import/registry-embeddinggemma-2/vectors-v3-*.ndjson`; its
`bench-cache/` is never opened). Needs numpy, in the `.venv` at the
repository root:

    ../.venv/bin/python -m stageb.registry      # cache the vectors (15 s, 350 MB)
    ../.venv/bin/python -m stageb.build         # out/stage-b/ (45 s)
    ../.venv/bin/python -m stageb.build --candidates M1.jsonl   # snap rows from another retriever
    ../.venv/bin/python -m stageb.build --check
    ../.venv/bin/python -m unittest tests.test_stageb

One template for every row (`stageb/common.py`): LiteRT-LM's Decision API
layout, byte for byte (`FormatQuestionUserTurn` in
`runtime/core/llm_decision_engine.cc` of google-ai-edge/LiteRT-LM, read at
commit 815049207dd4), since its calibration was fitted on it and System One
runs behind it on the phone: an `Input:` block in triple quotes, the line
telling the model to treat it as data, `Question: ...`, options `A. <text>`,
and `Reply with the single uppercase letter (A-<last>) only.`; the answer is
`Answer: <letter>`. No option id is shown. Choice types (snap, requirement
level, fit) are shuffled by a hash of the row; skill held keeps the engine's
yes/no order (no, then yes) and seniority its levels lowest first. Each row
also stores the letters in order, ids for its options (six hex characters of
a hash, never an ESCO URI), what each letter stands for, the right id,
letter and value, and tags; its id is a hash of type and key.

| Type | Question | Options | Truth |
|---|---|---|---|
| snap | a phrase (alternative or hidden label, a Spanish or Portuguese label, or a title the registry maps to the concept beyond ESCO's labels, tagged 'registry') and the five ESCO concepts the stock retriever ranks highest | the five, and none | the concept the phrase came from; none when it was removed (20% of rows, 'forced') or ranked below five ('natural') |
| skill-held | an occupation and a skill | yes, no | ESCO's essential and optional relations |
| requirement-level | the same pairs | essential, optional, not required | the same relations |
| fit | a job title (a phrase of the job's occupation) and a profile's occupation | fit, related, other | same occupation; same ISCO-08 unit group; another (tagged hard within the minor group) |
| seniority | an O*NET-SOC occupation | its four Job Zones | O*NET 31.0 |

Negatives of the skill pairs are a skill of another unit group of the same
sub-major group that no occupation of the unit group has ('near'), or a
skill of another occupation of the same unit group ('sibling', tagged hard).
ESCO's lists are incomplete, so both are noisier than the positives, the
sibling ones most. ISCO-08 unit group is a coarse 'related'. The
held-out-skill rows (a train occupation with a held-out skill) carry
negatives too, so the subset does not always answer yes.

Held-out families are those of Stage A, and so are their sides: a held-out
occupation family or skill is in Stage B's dev exactly when it is in Stage
A's dev (`evalset.build.side_of_key`). A train row names train concepts
only, anywhere in its text, retrieved candidates included: a train query's
candidates are cut to train concepts, a dev or test query's to train
concepts and its own side's. The tests check this on the built files, and
that no Stage A gold train row names a concept that a Stage B dev or test
row holds out.

| Type | Train | Dev | Test |
|---|---|---|---|
| snap | 42,488 | 1,580 | 5,890 |
| skill-held | 14,434 | 3,583 | 13,294 |
| requirement-level | 14,434 | 3,583 | 13,294 |
| fit | 8,848 | 1,381 | 4,530 |
| seniority | 568 | 35 | 137 |

The stock retriever ranks the truth first for 87% of snap queries and among
the first five for 97% (train, dev and test alike). Seniority is small: the
Job Zone rows of us-preparation, one per code.

Side files: `queries.jsonl` and `candidates.stock.jsonl` (top 50 concepts and
their cosines per query, over the whole registry less every label with the
query's form up to case, accents and punctuation;
a tuned retriever's file of the same shape rebuilds the snap rows with the
same query ids, splits and sides; it is checked on reading: every query, the
same text, kind and language, at least 30 ESCO concepts, re-sorted by
cosine, and refused when the truth sits at cosine 1 in most rows. The file
is not cut to any view, so M1 trains from `m1/pairs.train.jsonl`, never from
it), `m1/pairs.<side>.jsonl` (query, concept,
preferred labels, ranked hard negatives) and `m2/<type>.<side>.jsonl` (the
URIs and ISCO codes behind each row, for features; never in a prompt). The
snap keys also carry, for every option, the evidence of the stock label
vectors in the row's view, less the query's own label: the best label
cosine, how many of the concept's labels are among the query's 50 best label
hits, their languages and label types (preferred, alt, hidden, registry),
and the rank among the query's 200 best label hits of the concept's
preferred label in the query's language and in English (`stageb.snap.label_evidence`).
The evidence is always the stock vectors', whichever retriever chose the
options.
`manifest.json` holds the counts, the rules, the hash of every file and the
credits.

## M2 and M1 on the Mac

Both run in `cofferdam-training/.venv` (numpy, scikit-learn) on the built
`out/stage-b`, read no row's text or answer as a feature, and read no relation
or zone a row's side holds out. Dev measures; test is dumped and never scored
until the one final read.

    ../.venv/bin/python -m m2.snap --stage-b out/stage-b --dump out/m2/snap.dev.jsonl
    ../.venv/bin/python -m m2.pairs --stage-b out/stage-b        skill held and requirement level
    ../.venv/bin/python -m m2.fit --stage-b out/stage-b
    ../.venv/bin/python -m m2.seniority --stage-b out/stage-b
    ../.venv/bin/python -m m2.cascade --type T --stage-b out/stage-b --m2 out/m2/T.dev.jsonl --m3 out/decide/e2b-stage-b.json --out out/m2/cascade.T.json
    ../.venv/bin/python -m m1.adapter --stage-b out/stage-b
    ../.venv/bin/python -m m1.halo_data --stage-b out/stage-b [--check]

M2 per type (`m2/base.py` holds what they share; a gradient-boosted classifier
unless said):

- skill held, requirement level (`m2/pairs.py`): the K nearest train
  occupations by label centroid and whether ESCO lists the skill for them,
  the skill's closeness to the skills they list (itself left out), the
  occupation-skill cosine, how many train occupations list the skill and its
  nearest skills, ESCO's skill type and reuse level. A train row is made to
  look like an eval row: its occupation's minor group or ESCO subtree (by
  hash) is left out of its neighbours and of every count, or, for 40% of
  train pairs, the skill is treated as held out (its relations unread) and
  only the occupation itself is left out, as in the held-out-skill rows.
- fit (`m2/fit.py`): the job title searched in the stock occupation labels as
  the snap does (its own label left out); the profile's occupation, the rest
  of its unit group, its minor group and the rest compared by best cosine,
  rank, top hits and softmax mass, with the registry's ISCO-08 codes.
- seniority (`m2/seniority.py`): a logistic regression on the crosswalked ESCO
  occupations' centroids and ISCO major groups, the zones of the nearest train
  codes and the SOC groups' mean train zones (leave one out).

`m2/cascade.py` lets M2 answer when its probability clears a threshold and
hands the rest to System One (M3); thresholds are tuned on one half of dev by
concept and scored on the other, both ways round. Dev accuracy, 2026-12-06
(M3 is e2b-stage-b; intervals resample clusters):

| Type | Dev rows | M2 | M3 | Cascade | Cascade minus M3 | To M3 |
|---|---|---|---|---|---|---|
| snap | 1,580 | 0.847 | 0.850 | 0.881 | +0.031 [0.017, 0.046] | 22% |
| skill held | 3,583 | 0.732 | 0.772 | 0.777 | +0.005 [-0.002, 0.012] | 52% |
| requirement level | 3,583 | 0.616 | 0.634 | 0.660 | +0.026 [0.013, 0.039] | 37% |
| fit | 1,381 | 0.981 | 0.764 | 0.976 | +0.212 [0.192, 0.235] | 2% |
| seniority | 35 | 0.686 | 0.743 | 0.714 | -0.029 [-0.086, 0.000] | 69% |

Fit is a registry question: once the title is found, ISCO-08 codes decide
it, so M2 alone answers it best (0.981; the cascade's 0.976 is no better). The
seniority dev set is too small to rank anything. Held-out-skill pairs are
M2's weakest skill rows (0.592 on skill held against 0.849 for held-out
ISCO minor groups).

M1's adapter (`m1/adapter.py`): one 768 by 768 matrix per kind on the stock
query vector, searched against the unchanged registry vectors under the stock
search's rules; fitted from I with Adam on a softmax over the truth and its
stock hard negatives, the epoch chosen on a tenth of the train families
(whose concepts are never a fit query's negative). Dev top-1, stock 0.881 to
0.901 (+0.020 [0.007, 0.033]; skills +0.026 [0.011, 0.041], occupations
+0.003 [-0.025, 0.030]); top-5 0.973 both. A ridge fit gains less. These queries are registry labels embedded with the document
prompt, while the engine embeds a query with the query prompt
('task: search result | query: '), so the numbers hold for label-to-label
search; the engine's adapter is refitted on query-prompt vectors before use.

`m1/halo_data.py` writes `out/m1/halo/`: Halo's embedding rows
(`train.pairs.jsonl` as anchor and positive, `train.triplets.jsonl` with the
hardest stock negative's preferred label as negative; the engine's prompts),
and, in `eval/` because they hold held-out text, the dev and test queries
and the registry's 229,645 label rows in the cache's order, for a GPU job that embeds both sides with the stock and the
tuned EmbeddingGemma 2 and measures recall@1 and @5 the same way.

## Training on Hugging Face Jobs

M3 (Gemma 4 E2B, two stages) and M1's Halo fine-tune (EmbeddingGemma 2) train
with Halo 1.3.1 on one H200 on Hugging Face Jobs. `train/runs.py` keeps every
run's settings, `train/job.py` is what a job runs inside Halo's image, and
`train/hf.py` submits it from the Mac through the `hf` CLI and its login. The
private bucket `halo-runs`, mounted at `/outputs`, holds base models, training
files, checkpoints, merged models and readouts. The model is copied to the
job's own disk before it is read.

    uvx --from 'huggingface_hub>=1.8' hf auth login              once, by hand
    python3 -m train.hf bucket
    python3 -m train.build_data stage-a --mix out/mix/gold-v1 --out A.jsonl
    python3 -m train.build_data stage-b --mix out/mix/gold-v1 --stage-b out/stage-b --out B.jsonl
    python3 -m train.hf push-data e2b-stage-a A.jsonl
    python3 -m train.hf push-data e2b-stage-b B.jsonl
    python3 -m train.hf submit fetch --run e2b-stage-a
    python3 -m train.hf submit strip-audio --run e2b-stage-a
    python3 -m train.hf submit check --run e2b-stage-a              3 steps: first loss, memory
    python3 -m train.hf submit train --run e2b-stage-a              then merged/e2b-stage-a
    python3 -m train.hf submit train --run e2b-stage-b              on merged/e2b-stage-a
    python3 -m train.decide run --stage-b out/stage-b --side dev --name e2b-stage-b=/outputs/merged/e2b-stage-b
    python3 -m train.decide fetch --side dev --name e2b-stage-b
    python3 -m train.predict run --eval out/eval/dev.jsonl --name e2b-stage-b=/outputs/merged/e2b-stage-b
    python3 -m train.predict fetch --eval out/eval/dev.jsonl --name e2b-stage-b
    uvx --from 'huggingface_hub>=1.8' hf jobs logs JOB_ID

M1: `m1.halo_data` writes the triplets and the eval files.
`push-data eg2-m1 out/m1/halo/train.triplets.jsonl` and `submit fetch`,
`check` and `train --run eg2-m1` train it. `push-rows m1-labels.jsonl
out/m1/halo/eval/labels.jsonl` and `push-rows m1-queries.dev.jsonl
out/m1/halo/eval/queries.dev.jsonl`, then `submit embed-search --rows
m1-queries.dev.jsonl` once with `--model-dir /outputs/models/embeddinggemma-2
--name stock` and once with the tuned checkpoint, write the nearest labels.
`m1.recall` scores both, paired. For the engine's adapter, the stock run's
`--vectors` (and `--vectors-only` on `out/stage-b/m1/pairs.train.jsonl`, pushed as
`m1-queries.train.jsonl`) saves the query-prompt vectors as
`preds/<rows>.stock.npy`, float16 in the rows' order.

The `stage-a` file is 137,183 rows (sha256 `25f73fb2…`) and the `stage-b` file
90,772 rows (sha256 `a3b452db…`), both built from the mix of sha256
`4758c03f…`. They are the same bytes the first runs trained on: those ran on
Modal from 2026-11-30 to 2026-12-02, and their checkpoints were lost with that
account on 2026-12-07.
`tests/test_train_hf.py` checks the run paths, the Halo config, the job
command and that no gold answer is sent.

## Training on Modal

The Modal scripts came back on 2026-12-08 for a new Modal account, with the
same runs as `train/runs.py`: `train/sft_modal.py` (one B200: upload, fetch,
strip-audio, check, train, merge) and `train/predict_modal.py` (vLLM on one
H100: answers an eval set, and its `decide` readout for Stage B). Their
headers give the commands; the Volume `halo-runs` is created at first use.
`train.decide run` and `fetch` take `--via modal` for the deployed
`halo-predict` app. M1's embed-search runs only on Hugging Face Jobs.

    uvx modal token new                                            once, by hand
    gzip -k A.jsonl
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage upload --data A.jsonl.gz
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage fetch
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage strip-audio
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage check
    uvx modal run --detach train/sft_modal.py --run e2b-stage-a --stage train
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage merge
    uvx modal run train/sft_modal.py --run e2b-stage-b --stage upload --data B.jsonl.gz
    uvx modal run --detach train/sft_modal.py --run e2b-stage-b --stage train
    uvx modal run train/sft_modal.py --run e2b-stage-b --stage merge

## System One as a LiteRT-LM file

Can the tuned E2B (Stage B, text only) replace the stock
`gemma-4-E2B-it.litertlm` that `cofferdam-app` ships as Cofferdam Local's
reader? Measured on the Mac on 2026-12-09; nothing shipped.
`train/litert_modal.py` puts the tuned language model back beside the stock
towers and exports it with litert-torch's Gemma 4 exporter at 4 bits (its
header has the commands and why Converter V2 is not used);
`train/litert_decide.py` asks Stage B's dev questions through LiteRT-LM's
Decision API (the nightly wheel's C library, through ctypes) and scores them
as `train.decide` does.

    uvx modal run train/litert_modal.py --stage assemble
    uvx modal run --detach train/litert_modal.py --stage export --runs s1-octav,stock-octav
    uv run --with litert-lm-api-nightly==0.21.0.dev20261207 python3 -m train.litert_decide run \
        --rows stage_b_dev.jsonl --model model.litertlm --name s1-octav-v1.gpu32 --backend gpu --activation f32
    python3 -m train.litert_decide score --rows stage_b_dev.jsonl \
        --name stock-shipped.gpu32 stock-octav-v1.gpu32 s1-octav-v1.gpu32 --bf16 out/decide/e2b-stage-b-text.json

Decision accuracy on all 10,162 dev rows (Metal, f32, LiteRT-LM's 3.5), beside
the one-question-at-a-time vLLM bf16 readout of the same model:

| Type | Stock app file | Stock re-export, 4-bit | System One, 4-bit | System One, bf16 |
|---|---|---|---|---|
| snap | 0.627 | 0.572 | 0.840 | 0.852 |
| skill-held | 0.484 | 0.491 | 0.738 | 0.771 |
| requirement-level | 0.572 | 0.525 | 0.593 | 0.632 |
| fit | 0.600 | 0.282 | 0.767 | 0.763 |
| seniority (35 rows) | 0.400 | 0.400 | 0.800 | 0.743 |

Quantization keeps the accuracy within four points but moves the confidence:
the share of skill-held answers at 95% falls from 0.26 to 0.03, so a cascade
threshold would have to be fitted on the phone's file.

The export is 3.02 GB (the app's file 2.59 GB: no audio tower here, but the
decoder's weights are 1.14 GB against 0.82 GB and its KV cache is float, not
int8), loads, and decodes CVs at 12.6 tokens a second on the Mac's CPU against
the app file's 17.2 without its drafter and 27.1 with it. No drafter can come
with it: the public exporter's `verify` signature fails to trace, and the app
file's drafter reads an int8 KV cache the exporter cannot write.

Reading CVs (the real-resume benchmark, the 20 resumes of 2026-10-30, CPU,
text layer, counts only): the stock file reads 20 of 20 with 98% of jobs, 96%
of titles, 98% of start dates and 93% of schools; System One reads 19 of 20
with 41% of jobs, 40% of titles, 35% of start dates and 73% of schools, and
0.74 spurious jobs a resume. Stage B taught one-letter answers, and the reader's
long JSON answer is lost (median answer about 440 tokens against the stock
file's 900). The stock E2B through the same exporter reads 14 of 20 (six
answers run to the 4,000-token cap) with 91% of jobs, 90% of titles and 85% of
start dates at 13.2 tokens a second: the exporter costs some of it, the
fine-tune most.

So System One stays off the phone as the reader. On the phone it would be a
second model or an adapter beside the stock reader, for the Decision API's
questions only; whether LiteRT-LM can load a LoRA over the app's file is not
measured here.

## The generated Cofferdam layer (decision 0120, phase 1)

Not part of the Halo entry, which keeps its models and data. `layer/` builds
the generated layer over ESCO from local sources only (the scope of
2026-12-09: no new download, no national file yet). Outputs go to
`out/layer/`; nothing in it is published.

    python3 -m layer.coverage                         labels per concept in en, es, pt; the thin ones (free)
    python3 -m layer.sample --run sample-1            ~200 concepts: the probe's, their neighbours, thin ones
    uvx modal run train/layer_modal.py::fetch_model   Gemma 4 26B-A4B to the Volume, once (CPU)
    uvx modal run --detach train/layer_modal.py --stage generate --run sample-1
    python3 -m layer.checks --run sample-1 --prepare
    uvx modal run train/layer_modal.py --stage describe --run sample-1
    python3 -m layer.checks --run sample-1

- **What the generator reads**: a concept's own ESCO v1.2.1 text in en, es
  and pt (labels, English description, ISCO group title, broader and narrower
  concepts) and its neighbours' names; never a code, never a probe phrase, and
  not the labels that are the retriever's dev and test queries (a generated
  label equal to one is counted as a rediscovery). It proposes pt-BR, es-MX
  and US English labels, ranks, abbreviations, tool names, a one-line field
  description per language, and up to three missing concepts. The answer is
  held to a JSON schema whose only allowed concept is the URI asked about.
- **Checks** (`layer/checks.py`): collisions with another concept's labels
  (ESCO in every language and the search index), the same label proposed for
  two concepts, ISCO group titles, O*NET titles the ESCO-O*NET crosswalk ties
  to other concepts, and the label's cosine with its own concept's ESCO
  description against its neighbours' with the stock EmbeddingGemma 2, with
  bars set by ESCO's own labels of the same concepts, and a word of an es or
  pt label that only the other language's ESCO text uses. Any failure makes
  the entry `ambiguous`; no entry is edited by hand.
- **The bake-off** (`layer/bakeoff.py`, ruling 1 of 2026-12-09): Gemma 4
  26B-A4B against Qwen3 32B on 300 concepts, English scored by held-out O*NET
  titles. Run bakeoff-1 (2026-12-09, about $2.8): Gemma won (60 titles against
  42, 13.5% precision against 9.1%, 7x faster); 71 of 80 active labels right
  by one reading. The loser's self-check (`--verify-prepare`, `generate
  --requests verify.requests.jsonl --tag .verify`, `--verify-apply`) records
  `verified` per label: kept labels read 93% right.
- **The full run** (thin-1, 2026-12-09, about $5.4 of a $10 cap): Gemma on
  the 13,376 concepts with at most one es or pt label in the index (`python3
  -m layer.sample --run thin-1 --thin`), Qwen's self-check on every label.
  97,092 labels: 77,910 active, 61,287 kept by the self-check, 52,101 both;
  11,812 concepts gain at least one label that is both. By one reading of a
  sample, 46 of 50 labels that are both are right and about 24 of 30 active
  labels the self-check dropped are right too: the self-check is strict, not
  wrong. Tool names fail both checks (228 have an O*NET tool behind them; the
  self-check keeps 3, the description check passes 9), so tools need their
  own gate. Both, by batch: 34% (`en-25`) to 67% (`es-00`). The summary is
  `out/layer/thin-1.full.md`.
- **The keep rule and the tool gate** (the founder, 2026-12-09): a label is
  kept when it is active and the self-check keeps it; a tool name when O*NET's
  software examples name it and no other concept carries it. `--verify-apply`
  writes `keep`: 51,691 labels of thin-1, 34 of them tools.
- **The eval gate per batch** (`layer/gate.py`; `--prepare`, `layer_modal.py
  --stage gate`, then score): M1's search with the stock EmbeddingGemma 2 over
  the base index, with and without one batch's kept labels, on the 7,470
  held-out labels of dev and test (pooled) and the check set's 34 phrases with
  an accepted concept. A batch fails when its change in recall@1 or @5 on all
  queries lies below zero (95% interval clustered by concept) or its own
  queries (20 or more) lose recall@5. thin-1 (about $0.25): all 124 batches
  pass, 30 with a gain and 94 with no measured effect; with every batch,
  recall@5 rises from 0.9728 to 0.9739 on all queries (interval crossing zero)
  and by 0.0019 on the run's concepts (interval above zero); Portuguese
  seafarer titles of the check set move up (rank 7 to 2, 12 to 3, 8 to 3), and
  two phrases slip a place (Excel 0 to 1, carretillero 3 to 4). The held-out
  set has few es and pt queries (309 in pt), so the gate catches harm, not
  which es or pt batch helps.
- **On the plane** (phase 2, `cofferdam-api`: `src/services/work/layer.ts`,
  migration `0004_layer.sql`): `test/layer.import.test.ts` (opt-in,
  `LAYER_IMPORT=1`, local files only) reads `layer.jsonl`, where `keep` alone
  decides, and writes the load into `out/layer/<run>/plane/`: the SQL for D1,
  one metadata line per label for `scripts/work/embed-registry.mjs --litert`,
  and `review.md`. thin-1: 51,691 labels in 124 batches, each label's source
  `generated:thin-1:<batch>`, so a batch is withdrawn whole. On the plane a
  generated label never decides without a model: it brings its concept in as a
  candidate only. Nothing is loaded; the load is the founder's.
- **Missing concepts** go to `out/layer/candidates.jsonl`, which nothing
  reads: a new token needs an official file or workers' corrections (rule 4).
- **The fixed check set** is `layer/probe_set.json`, the probe's 44 phrases of
  2026-12-09 and the concepts accepted for each. It is the test, never an
  input (rule 5; `tests/test_layer.py` holds that the request builders do not
  read it).

Every paid run is priced and approved by the founder before it starts.

## What never leaves the bench folders

The résumés and vacancies in the two bench folders are private. They are never
published, never copied into an output and never shown to a hosted model. The
profile modules read them on this machine and write aggregates only:

- every count covers at least 10 documents, and counts are rounded;
- a heading or date form is named only when at least 20 documents use it;
- no smallest or largest value of any measure is reported;
- no word of a document's content appears: no title, employer, school, place,
  name or identifier;
- the gold builders do not read the bench folders at all.

`tests/audit_privacy.py` checks each of these against the private documents
themselves.

## Not built yet

The synthetic résumé and vacancy generator, the hand-checked set for rank,
regulated and new roles, and the submission files. No run on Hugging Face
Jobs or on the new Modal account is recorded here yet.
For M1 and M2: the adapter refitted on query-prompt vectors, and M2's weights
exported for the Worker.
For the six us-requirements tasks: a simulation of the cluster interval on the
new layout, a count of the mix's tokens with Gemma 4 26B's tokeniser (their
prompts are included in the estimate only), and hand checks of the alias rules
of `us-role-software` beyond a sample.

No licence is stated yet for the code or for the other built data: there is no `LICENSE` file, and `NOTICE`
gives only the terms and credits of the three sources. One has to be chosen before anything else is published.
The open Brazilian dataset is the exception: COBRA (`cofferdamxyz/cobra`, public since 2026-12-13, decision
0132) is CC BY 4.0, and `brdata/release.py` writes its `LICENSE` from `brdata/cc-by-4.0.txt`, the licence's
legal code as Creative Commons publishes it (its SHA-256 is checked before every release).
