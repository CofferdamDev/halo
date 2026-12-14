# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal, firecrawl, lovable
- Team lead: @CofferdamDev
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Gemma 4 E2B with Halo into System One, a model small enough for a phone that names the
occupation or skill in people's own words (English, Spanish, Portuguese) against ESCO. Two LoRA SFT stages:
knowledge, then lettered multiple-choice decisions, read from the option letters' next-token log-probabilities
as LiteRT-LM's Decision API reads an on-device model. A tuned EmbeddingGemma 2 retrieves the options. All data
are built from ESCO v1.2.1, O*NET 31.0 and their crosswalk, with no generated text, and the test set holds out
whole ISCO-08 minor groups, ESCO subtrees and skills. The code is in `occupations/`; the write-up is on the Space.

## Result

Accuracy of the most probable option letter over all 37,145 System One test questions: 0.5577 for the untuned
google/gemma-4-E2B-it, 0.7385 for System One (bf16, one H100, Halo's hopper-1.3.0 image, training seed 0; eval seeds
0, 1 and 2, three launches per model, gave the same accuracies).

- snap (5,890 questions): 0.607 → 0.847
- skill held (13,294): 0.487 → 0.772
- requirement level (13,294): 0.580 → 0.635
- fit (4,530): 0.642 → 0.806
- seniority (137): 0.350 → 0.664

## How to reproduce

```bash
python3 occupations/reproduce.py score --seed 0 --out /tmp/reproduce-out
python3 occupations/reproduce.py score --model google/gemma-4-E2B-it --seed 0 --out /tmp/reproduce-out
```

One GPU, measured on an H100 in Halo's hopper-1.3.0 image with nothing installed: 2.7 minutes per model from launch
to exit, model load included, and 3.8 the first time, with the base model's download.

## What it builds on

Google's google/gemma-4-E2B-it and google/embeddinggemma-2 (Apache-2.0); the ESCO classification v1.2.1 of the
European Commission; the O*NET 31.0 Database (USDOL/ETA, CC BY 4.0) and the ESCO-O*NET crosswalk; ISCO-08 (ILO);
for the official-titles test only, Colombia's CUOC 2026 with its CIUO-08 A.C. correspondence (DANE) and Portugal's
CPP/2010 (INE); for the phone file, Google's LiteRT-LM and litert-torch's Gemma 4 exporter.

## Limits

System One reads CVs worse than the stock model, so on a phone it would run beside it, for these questions only. On official
job titles worded unlike ESCO's labels it declines half the time and is right less often than the untuned model,
though wrong far less often when it answers.
Requirement level gains least, seniority has only 137 test questions, and the retriever does not improve on
occupations. Handing unsure answers to a larger model is measured, not built. At 4 bits the confidence shifts, so
thresholds must be fitted on the phone's file.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @CofferdamDev, 2026-12-13
