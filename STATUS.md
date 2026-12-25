# Status, 2026-12-25 07:34 UTC (deleted in a "Done" commit)

Nothing has stopped 1055, the review of 1031 to 1038, or 1075: all their code
is pushed. What is missing is the end of the closing run on the final code; the three "Done" commits follow it and
delete only these notes. PLAN 1082 is left alone.

Why so late: two earlier runs were lost to memory, beside builds of mine, and
one was stopped when the review's changes had moved the code under it.

In hand already:
- on ef8a9e53a (1055 and the review, before 1075), cargo test of rheon-core and
  rheon-polars, extended tests included: the ten failures known before, holt's
  nine and sgt's one, and no other; rheon-core's lib tests 5774 passed.
- on 6acf34a22 (1075), rheon-core's model_contract: 434 passed, 7 ignored.
- the closing run on 334f4e7f2: static checks 1006 passed, none failed; cargo
  test of rheon-core and rheon-polars, extended included: the ten known
  failures and no other. The Python tests are running (27% at 07:33 UTC).
  Clippy and Sphinx follow, then the three "Done" commits.
