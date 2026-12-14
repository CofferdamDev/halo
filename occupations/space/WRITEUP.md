# Cofferdam System One: mapping people's own words to jobs and skills, on a phone

**Team lead:** @CofferdamDev (Ícaro Hoff, Cofferdam). Built for the White Circle Halo competition, Gemma track.

People describe their work in their own words: "motoboy", "encanador", "Chief Mate",
"soldar con TIG". A hiring system needs to know which occupation or skill those words
name, in a shared classification, before it can match anyone to anything. We trained
two small Gemma models with Halo to do that step for English, Spanish and Portuguese
against ESCO, the European classification of 3,039 occupations and 13,939 skills:

- **The retriever**, a fine-tuned EmbeddingGemma 2, finds the closest concepts.
- **System One**, a fine-tuned Gemma 4 E2B small enough for a phone, reads them as a
  multiple-choice question and puts its probability on one option, or on "none of
  these".

The point of System One being small is where it runs. A worker's CV stays on their
phone; the model that reads it should too. And because it answers with a probability
for every option, the app can act on a confident answer and pass an unsure one on.

The demo above chains the two models on a CPU, about three seconds a phrase.

## Results

All numbers are on a held-out test set, read once, against the same model before
training, read the same way. Intervals are 95% and resample whole concepts, so many
questions about one concept count once.

### System One (Gemma 4 E2B), 37,145 test questions

| Question | Untuned | System One | Difference |
|---|---|---|---|
| Which concept does this phrase name (snap) | 0.607 | **0.847** | +0.240 (+0.227 to +0.254) |
| Does this occupation need this skill | 0.488 | **0.771** | +0.283 (+0.270 to +0.296) |
| How does a profile's occupation fit a job title | 0.641 | **0.806** | +0.165 (+0.150 to +0.179) |
| Which O*NET Job Zone (seniority) | 0.343 | **0.664** | +0.321 (+0.219 to +0.416) |
| How much of a requirement does it need | 0.581 | **0.634** | +0.054 (+0.045 to +0.062) |

The answer is read from the next-token log-probabilities of the option letters after
the assistant turn opens with `Answer:`, the way LiteRT-LM's Decision API reads an
on-device model. So the probabilities matter as much as the accuracy. Untuned, the
model is badly overconfident: the temperature that calibrates it is 5 to 10. After
training it is near 1, and the share of questions it can answer at 95% accuracy,
taking its most confident answers first, rises from at most 1% to between 22% (requirement level)
and 73% (snap). That is what would let a phone answer most questions itself and pass
the rest to a larger model. The entry measures it; neither the demo nor the entry
hands anything off yet.

### The retriever (EmbeddingGemma 2), 5,890 test phrases on concepts never seen in training

| | Stock | Retriever | Difference |
|---|---|---|---|
| Recall@1 | 0.880 | **0.920** | +0.040 (+0.033 to +0.047) |
| Recall@5 | 0.973 | **0.983** | +0.010 (+0.006 to +0.013) |
| Recall@1, skills (4,573) | 0.892 | **0.941** | +0.049 (+0.041 to +0.058) |
| Recall@1, occupations (1,317) | 0.837 | 0.847 | +0.010 (-0.005 to +0.026) |

The gain is in skills. Occupations do not move: their test concepts are mostly
titles the stock model already places well.

### Smaller without losing accuracy

System One reads text only, so we removed the vision and audio towers: 4.6B
parameters, identical answers on the validation set. We then converted it to
LiteRT-LM's 4-bit phone format with litert-torch's Gemma 4 exporter and asked the
10,162 validation questions through LiteRT-LM's Decision API, the way a phone asks
them:

| Question | System One, bf16 | System One, LiteRT-LM 4-bit | Untuned (Google's E2B file), LiteRT-LM |
|---|---|---|---|
| Snap | 0.852 | **0.840** | 0.627 |
| Skill held | 0.771 | **0.738** | 0.484 |
| Requirement level | 0.632 | **0.593** | 0.572 |
| Fit | 0.763 | **0.767** | 0.600 |
| Seniority (35 questions) | 0.743 | **0.800** | 0.400 |

At 4 bits the accuracy stays within four points of bf16, and ahead of the untuned
model on every question. The confidence moves more: the share of skill-held
answers the model can give at 95% accuracy falls from 26% to 3%. So the threshold
that hands a question to a larger model has to be fitted on the phone's file, not
carried over from bf16. (Through transformers, 4-bit NF4 weights moved validation
accuracy by about a point at most: -0.011 on fit, less elsewhere.)

The fine-tune has a cost the questions do not show. Asked to read a CV into
fields, System One finds 41% of the jobs on our résumé benchmark, where Google's
file finds 98%: it learned to answer with one letter. So on a phone it would run
beside the stock model, for these questions only, rather than replace it.

## Why these benchmarks

We wrote the evaluation before training, with one rule: a model must not be scored
on a concept it was trained on. The unit of the split is always a concept, never a
row, and it is the same in every language and task. Held out are whole ISCO-08 minor
groups (an unseen family), whole ESCO subtrees inside seen families (an unseen
occupation), and skills linked only to those. Any row that mentions a held-out concept
anywhere, even as a wrong option, is kept out of training. Snap, skill held,
requirement level and fit are tested only on held-out concepts. Seniority is the
exception: O*NET has under a thousand occupations with a Job Zone, so 98 of its 137
test questions are on occupations that appear in other training tasks, and 39 on
unseen ones. The test set was read once, after every choice was made on validation.

- **Snap** is the step everything else depends on: if a phrase lands on the wrong
  concept, the match is wrong however good the rest is. Its options are what the
  stock retriever returns, so the distractors are the hard ones, and a fifth of the
  questions have the true concept removed, so "none of these" has to be earned.
- **Skill held, requirement level, fit and seniority** are the questions a matcher
  asks after snap. Their answers come from ESCO's and O*NET's own relations, so the
  truth is the classification's, not ours.
- **Recall@1 and @5** for the retriever, because its job is to put the right concept
  among the few the next model reads.
- **The untuned model as baseline**, read the same way, because the question is what
  post-training adds.

## Data

Everything is built from public classifications: ESCO v1.2.1 (occupations, skills,
their labels in English, Spanish and Portuguese, and their relations), O*NET 31.0
(titles, tasks, Job Zones) and ISCO-08 codes. No personal data, résumé or job
advertisement is in any row. The phrases are ESCO's alternative and hidden labels, its
Spanish and Portuguese labels, and O*NET job titles mapped to ESCO.

System One trained in two LoRA stages with Halo, merged between them:

1. **Stage A**, 137,183 rows: knowledge tasks over the classifications (titles,
   codes, the hierarchy, the skills an occupation needs and how much).
2. **Stage B**, 90,772 rows: the multiple-choice questions above, plus 10,000 Stage A
   rows replayed so the knowledge stays.

Does the data drive the result? On validation, Stage A alone (its first training run) moves snap from 0.610 to
0.668 and skill held from 0.484 to 0.612, but leaves fit and requirement level where
they were. Stage B, the decision rows, is where the large gains come from: snap 0.852,
fit 0.763, seniority 0.743. The knowledge stage helps; the questions in the form the
model will be asked them help most.

The retriever trained on 42,488 triplets: a phrase, its concept's preferred label,
and the label the stock model wrongly ranked highest.

The datasets are on the Hub: `cofferdamxyz/cofferdam-system-one-data`
and `cofferdamxyz/cofferdam-retrieval-data`.

## Trying it on real phrases

We wrote 44 phrases the way people actually write them, leaning on hard cases:
merchant-ship ranks, Latin American words, abbreviations, tool names, and nonsense.
This is a stress test, not a sample, so the counts are not an accuracy figure.

- **19 right**, for example "motoboy" → *motorcycle delivery person* (86%),
  "encanador" → *plumber* (ESCO's Portuguese says "canalizador"), "manejo de
  montacargas" → *operate forklift*, "Chief Mate" → *deck officer* (82%).
- **10 honest "none"**, including all four nonsense phrases and "DP operator", a job
  ESCO does not have.
- **7 System One errors.** Five are a refusal with the right answer on offer: "Excel"
  (a label of *use spreadsheets software*), "MIG welding", "carretillero". Two pick by
  name over description: "Third Officer" went to the *aircraft* second officer at 68%
  although the option text says aircraft.
- **8 retriever errors**, mostly merchant-ship engine ranks. "Segundo Oficial de
  Máquinas" fails because ESCO has no second engineer officer, files a Spanish engine
  rank under *deck officer*, and calls the flight engineer "Segundo oficial" in
  Portuguese. Showing nine options instead of five did not help: offered the closest
  concept, System One gave it 3 to 6%.

Every wrong pick scored under 70%, so a confidence threshold catches most of them.
The lesson is in where the errors come from: more often the classification and the
wording of its labels than the size of the model.

### Official job titles from two national classifications

To test on fresh wording at scale, we took every title in Colombia's national
occupation index (CUOC 2026, DANE: 25,609 Spanish titles once gendered forms are
split and titles in groups ESCO lacks are left out) and the professions of Portugal's
classification (CPP/2010, INE: 287 Portuguese titles). Each title carries an official
code that reaches an ISCO-08 unit group, and ESCO files every occupation under one, so
the answer is scored with no one in the loop: a pick is right when its occupation is
in the title's unit group. Both models read the demo's question over the same five
retrieved occupations. None of these titles was written for the test or used in
training; 1,691 happen to equal an ESCO label.

| 25,896 official titles | Untuned | System One |
|---|---|---|
| Right unit group | **0.445** | 0.288 |
| Wrong unit group | 0.486 | **0.181** |
| "None of these" | 0.070 | 0.531 |
| Right when it commits to an answer | 0.478 | **0.614** |

This is the probe's main failure at scale. On real titles worded unlike ESCO's labels,
System One declines half the time, and it is right less often than the untuned model.
When it does answer, it is wrong little more than a third as often. Its "none" is informative: on the
titles it declines, the untuned model is right only 32% of the time, against about 59%
on the titles it answers. Letting System One answer and passing its refusals to the
untuned model gets 0.457 right, a little above either alone. The score is lenient
towards a guess: many titles are specific jobs ESCO does not have, where "none" is the
right answer to the question as trained but counts as a miss here. The retriever put
an occupation of the right unit group among its five for 70% of the titles (90% of
those equal to an ESCO label). These titles are the kind of data the layer below is
built to add.

## What we learned

- **Column order is part of the data.** Our first retriever run trained on triplets
  whose JSON keys were sorted, so the negative came before the positive, and the
  trainer reads columns by position. It learned to prefer the wrong answer: recall@1
  fell from 0.880 to 0.148. A three-step checkpoint read 0.880, which ruled out saving
  and loading. The fix was one line; a test now holds the order.
- **Batching can change an answer.** Reading log-probabilities in left-padded batches
  through a standard inference library moved snap accuracy from 0.852 to 0.822. One
  question at a time matched the serving engine exactly. Batching only questions of
  the same token length, so nothing is padded, gave the same accuracy at batch speed;
  `reproduce.py` does that, and the demo reads one at a time.
- **Read the confidence, not just the answer.** The untuned model's accuracy looks
  usable on some questions; its probabilities are not. Calibration is most of what
  makes a small model useful on a phone.

## What comes next

The probe shows the next gains are in the data, not the model. We are building a
layer over ESCO in English, Spanish and Portuguese: labels people actually use,
generated by an open model for every concept and kept only where checks against the
classification and its crosswalks agree; new concepts only from official national
classifications; and, once workers use it, their corrections proposing changes that a
person reviews. The models then retrain from that layer. None of this is in the
models above.

The first piece is public: **COBRA**, Cofferdam Occupations Brazil
([github.com/cofferdamxyz/cobra](https://github.com/cofferdamxyz/cobra), CC BY 4.0), ESCO's
3,039 occupations and 13,939 skills with Brazilian Portuguese labels, including the titles
job ads and CVs use, generated by an open model and kept only where those checks and model
reviews agree, plus 59 title strings from current Brazilian job ads (found through
Firecrawl, below) that three model
families placed on the same occupation and a strict review kept. People on our team read
400 labels of its first draft (8.1% wrong) and 300 of the labels added since, and their
corrections are applied. It is not in the models either: the demo's retriever searches
COBRA's labels beside ESCO's, and System One's question is unchanged. On 395 other current
Brazilian job-ad titles (found the same way, by searching with COBRA's labels and with the
ads' own most posted titles, worded by the employers and judged by three model families;
none of them is one of those 59 titles), COBRA's labels put the right ISCO-08 unit group
first for 65.1% against 58.7% with ESCO's alone (+6.3 points, 95% interval +1.5 to +11.1),
and Brazil's national classification, CBO 2002, added the same way reaches 62.3%. Much of
that gain is holding the test's own words: 121 of the 395 titles are COBRA labels word for
word, partly by construction, since the search phrases came from COBRA's labels (111 are
CBO titles, 85 ESCO labels). On the 274 that are not, COBRA's labels reach 54.4% against
52.6% with ESCO's alone and 53.6% with CBO's titles: +1.8 (-4.0 to +7.7), no significant
gain. CBO's titles likewise help only on their own strings: 72.3% on the 148 test titles
that are a CBO title, and 56.3% on the rest, below ESCO alone (62.8%). System One's
answers move within noise (50.1% right with ESCO's labels, 51.9% with COBRA's): there its
caution, not its vocabulary, is the limit.

## Reproduce

One command scores one model on all 37,145 System One test questions, from the Hub.
It runs as it is in Halo's own training image, with nothing to install:

```bash
python3 reproduce.py score --model google/gemma-4-E2B-it --seed 0   # the untuned base, at a pinned revision
python3 reproduce.py score --seed 0                                  # System One
```

Each prints accuracy per question type and over all questions, with a 95% interval
that resamples clusters, and ends with a `RESULT` line. The seed moves only the
interval; the answers never depend on it. In Halo 1.3.0's Hopper image on one H100,
each command took 2.7 minutes from launch to exit, model load included (3.8 the first
time, with the base model's download), and three seeds gave the same accuracies.
Over all questions the base scored 0.558 and System One 0.739. Every accuracy in the
table above came back within 0.001, except the base's seniority: 0.350 against 0.343,
one question of 137. (System One was read from a copy of its Hub files, made while the
repositories were still private.)

`reproduce.py` is in the submission repository, in
[`occupations/`](https://github.com/CofferdamDev/halo/tree/work/occupations). `python3 reproduce.py all`
recomputes both tables, each model against its base, the retriever's included, and
`--split validation` reads the validation set. Every answer is saved beside the
report. System One is read with transformers, batching only questions of the same
token length, so no prompt is padded; `--batch 1` reads one question at a time. On
2,000 test questions the two ways gave the same accuracy and agreed on 1,993 of
System One's answers and 1,998 of the base's. The tables above were made with
`--engine vllm` (`pip install vllm==0.32.0`), which counts letters outside its top 20
as impossible. On that run System One reproduced every number exactly, and the
retriever's recall came within 0.004 (recall@1 0.879 → 0.920, +0.041), which we put
down to the library versions vLLM pins.

## Platforms used

- **Halo** (White Circle), 1.3.0 for System One's two stages and 1.3.1 for the
  retriever: LoRA SFT and embedding training.
- **Modal**: every training run, every number in the result tables, and the work
  around them. Halo ships one image per GPU generation, and Modal runs those images as they
  are, so the training container is exactly the one Halo tests. One Modal Volume holds
  the training data, checkpoints and merged models between steps, and every run is
  launched detached from a laptop.

  | What ran | Where | How long |
  |---|---|---|
  | System One, Stage A (1,470 steps) and Stage B (1,205 steps), LoRA SFT, then merged | 1× B200, Halo's Blackwell image | 34 and 29 minutes |
  | The retriever, EmbeddingGemma 2 (664 steps) | 1× B200, Halo 1.3.1 | 2.2 minutes |
  | Text-only System One (vision and audio towers removed), saved from the merged model | Modal, on the Volume | one step after the merge |
  | Validation and test readouts of System One against its base (vLLM 0.32.0, letter log-probabilities, one question at a time) | 1× H100, Halo's vLLM image, deployed once and called per split | 10,162 and 37,145 questions |
  | The retriever's search over 229,645 labels, tuned and stock | 1× H100 | 5,890 test queries |
  | The bf16 and 4-bit (NF4) comparison through transformers | 1× H100 | 10,162 questions |
  | `reproduce.py all` from the Hub, as a judge would run it, with vLLM | 1× H100 | about 20 minutes |
  | `reproduce.py score` on the base and on System One in Halo's Hopper image, nothing installed: a 2,000-question check of the batching, then three seeds per model in 1.3.0's image | 1× H100 | about 10 and 17 minutes |
  | The official-titles test: 25,896 titles through the retriever, then System One and its base | 1× H100, Halo's Hopper 1.3.0 image | about 5 minutes |
  | Conversion of System One to LiteRT-LM's 4-bit phone format | CPU containers | about 13 minutes per export |
  | Beyond the entry: Gemma 4 26B-A4B writing candidate labels for 13,376 concepts in three languages, checked by Qwen3 32B (vLLM) | 1× H100 | 19 and 29 minutes |

  Why Modal: B200s and H100s by the minute for runs this short, Halo's own images
  without a rebuild, and one Volume for the hand-off from training to readout. One
  thing to know: Halo writes scratch files to the largest mount it finds, so on Modal
  set `HALO_SCRATCH` to the Volume's path.
- **Firecrawl**: the real-world wording behind COBRA's test and part of its data.
  Firecrawl's job search (postings in Brazil of the last 30 days) returns current
  Brazilian job-ad titles for a search phrase. The phrases come from the data, not from
  us: COBRA's own labels, one per ISCO-08 group, then the ads' own most posted
  titles, so the employers' wording enters and neither classification picks the test.
  Only titles seen in three postings or more are kept, and nothing of an ad but its title
  (no text, employer, place or link). The test's titles are not redistributed; only the
  59 market titles in the table below are published, as COBRA labels.

  | What ran | Searches | Credits |
  |---|---|---|
  | COBRA's test above: 521 titles from 7,276 postings; the 395 judged above are those the three families placed on an occupation | 165 phrases | 930 |
  | COBRA's market titles: 1,259 titles, of which the 59 that three model families placed on the same occupation and a strict review kept are in COBRA | 525 phrases | about 2,500 |
  | Beyond the entry: the first test of Brazil's own classification, CBO 2002, on 399 titles from 4,630 postings; then a count of formal against market wording for six job titles | 81 phrases, then six pairs | 540, then about 140 |

  Why Firecrawl: one API for current job postings in one country, searchable by phrase,
  without running a scraper of our own, so the test is the market's wording this month.
- **Lovable**: a results dashboard beside this write-up,
  [cofferdam-system-one.lovable.app](https://cofferdam-system-one.lovable.app): the five
  question types with their intervals, the retriever, the phone, the data and training
  runs, where System One falls short, and COBRA. It is static and holds only figures
  published here, built from a description in a few build messages with Lovable's generation credits.
  Why Lovable: a page a reader can take in at a glance, made from a description, without
  a front end of our own to build and host.
- **Hugging Face**: models, datasets, and this Space (CPU).

## Models, licences and credits

- `cofferdamxyz/cofferdam-e2b-system-one`,
  from google/gemma-4-E2B-it (Apache-2.0).
- `cofferdamxyz/cofferdam-embeddinggemma-2-occupations`,
  from google/embeddinggemma-2 (Apache-2.0).
- COBRA's Brazilian Portuguese labels, searched by the demo: `cofferdamxyz/cobra` (CC BY 4.0),
  built on ESCO v1.2.1; its credits are in its NOTICE.

This publication uses the ESCO classification of the European Commission. It includes
information from the O*NET 31.0 Database by the U.S. Department of Labor, Employment
and Training Administration (USDOL/ETA), used under the CC BY 4.0 license; O*NET® is a
trademark of USDOL/ETA. ISCO-08 codes and group titles © 2012 International Labour
Organization. The full statements are on the dataset cards.

The official-titles test uses the Clasificación Única de Ocupaciones para Colombia (CUOC)
2026 and its CIUO-08 A.C. to CIUO-08 correspondence, by the Departamento Administrativo
Nacional de Estadística (DANE), and the Classificação Portuguesa das Profissões 2010 by
Statistics Portugal (INE). The titles are not redistributed here; `official/build.py`
builds the set from the published files.
