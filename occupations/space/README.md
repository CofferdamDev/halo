---
title: Cofferdam System One
emoji: 🧭
colorFrom: gray
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Map a CV or job-ad phrase to its ESCO occupation or skill
models:
- cofferdamxyz/cofferdam-e2b-system-one
- cofferdamxyz/cofferdam-embeddinggemma-2-occupations
datasets:
- cofferdamxyz/cofferdam-system-one-demo
- cofferdamxyz/cobra
tags:
- halo
- whitecircle-halo-competition
---

A phrase from a CV or a job ad, in English, Spanish or Portuguese, mapped to the
ESCO occupation or skill it names, by two models fine-tuned with Halo for the
White Circle Halo competition: the retriever (EmbeddingGemma 2) finds the five
closest concepts, and System One (Gemma 4 E2B) picks one or says none of them.
Runs on CPU, about three seconds a phrase.

With the demo's `cobra` revision (the Space variable `ASSETS_REVISION`), the
retriever also searches the Brazilian Portuguese labels of
[COBRA](https://github.com/cofferdamxyz/cobra), Cofferdam Occupations Brazil
(CC BY 4.0; ESCO's concepts, credits in its NOTICE), and a concept is named by
its COBRA label in Portuguese. System One's question is unchanged.
