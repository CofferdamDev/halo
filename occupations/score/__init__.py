"""The scorer: reads a model's raw output and compares it with a gold row.

It is built to be fair to a model that was never trained on this data. Such a
model cannot know how ESCO spells a label, which of several labels ESCO
prefers, that Spanish and Portuguese labels come as 'masculine/feminine'
pairs, in what hidden order a list is sorted, or the wording of a definition.
So the scorer reads leniently and compares meaning, never bytes; and every
answer is read twice, strictly (the source's own labels and editorial
choices) and leniently (word overlap, the choices set aside), the primary
being the mean of the two.

It is also built so that an answer that knows nothing scores next to nothing:
the input copied out, in another gender or number, the prompt copied out, a
sentence that says nothing, labels dumped by the hundred. What such answers
do score is measured, not assumed (score.baselines): where the right option
is the one spelled most like the title, or a description still holds the
words of its label, a rule that knows nothing is sometimes right, and the
floors say how often.

Everything in this package is pure at run time: standard library only, no
source data, no network. A row of an eval file (evalset.build) carries, in
its 'score' block, all a scorer needs.

  score.text          reading a raw output (every JSON value in it and which
                      of them is the answer, or the prose), turning a label
                      into a comparison key, the forms accepted for a label,
                      loose keys and content words, code comparison by
                      prefix, lenient readers for fields.
  score.metrics       set precision/recall/F1 for label lists with capped
                      recall, word-overlap credit, label and code credit,
                      accuracy and macro-F1 for classes, chrF and its
                      contrastive form, token F1 and ROUGE-L for prose, means
                      that ignore None, seeded bootstrap intervals over rows
                      and over clusters.
  score.occupations   the seven title and hierarchy tasks
  score.requirements  the seven requirement and skill tasks
  score.us            the six US title tasks
  score.us_requirements  the six US requirement tasks (what preparation an
                      occupation needs, its software, its tasks)
                      Each has TASKS, PRIMARY, STRICT, LENIENT, annotate(row)
                      (build time; its imports of the source readers are made
                      inside it), score(row, output) and classes(row, output).
  score.registry      task -> scorer, the headline groups and the tasks outside
                      them, the token ceilings
  score.run           python3 -m score.run: one prediction file -> a report
  score.compare       python3 -m score.compare: paired comparison of reports
  score.baselines     python3 -m score.baselines: prediction files without a
                      model (ceilings, refusals and floors); with --score
                      their reports and comparisons too
"""
