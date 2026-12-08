"""The fixed dev and test sets, and what builds them.

  evalset.build    samples the two sets from out/gold/*/eval_*.jsonl, keeps every
                   held-out family and skill on one side, asks each task's
                   scorer to annotate its rows, gives the prose rows their
                   distractor texts and the us-role-tasks rows their contrast
                   lists, and writes out/eval/ (--check compares
                   without writing).
  evalset.sources  what the annotate() functions share at build time: the
                   labels of a concept as accepted forms (less what the
                   prompt shows, in any gender or number), the preferred
                   labels of other concepts close to them, why a row is held
                   out, the keys that decide its side, its cluster, the ISCO
                   group of an occupation.

Everything here runs at build time and may read the source data. Scoring
(score.*) never imports this package.
"""
