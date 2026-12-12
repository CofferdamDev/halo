"""The generated Cofferdam layer over ESCO (decision 0120, phase 1, offline).

An open model proposes, from each ESCO concept's own public text, regional
labels (pt-BR, es-MX), ranks and ordinals, abbreviations, tool names and a
one-line field description per language. Data checks, not people, decide what
stays: entries that collide with another concept's labels or that the
embedder does not place at their own concept become `ambiguous`; a label is
kept when it is active and the other family's self-check keeps it (a tool name
on O*NET's software examples instead), and a batch of kept labels enters only
when the eval gate finds it does not hurt the search.

    layer/coverage.py     labels per concept and language; the thin ones
    layer/concepts.py     what the generator reads about a concept (ESCO only)
    layer/prompt.py       the request, its JSON schema, the parser, the self-check
    layer/sample.py       the concepts of a run and its requests file
    layer/checks.py       collisions and placement -> active / ambiguous; the keep rule
    layer/bakeoff.py      two generator families against held-out O*NET titles
    layer/gate.py         the eval gate per batch: M1's search with and without a batch
    train/layer_modal.py  the model fetch, the generator and the embedder on Modal

The probe phrases (`layer/probe_set.json`) are the test, never an input: the
generator never reads them (rule 5).
"""
