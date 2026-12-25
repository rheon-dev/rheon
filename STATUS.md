# Status, 2026-12-25 08:00 UTC (deleted in a "Done" commit)

Nothing has stopped 1055, the review of 1031 to 1038, or 1075: all their code
is pushed. What is missing is the last item below; the three "Done" commits follow it and
delete only these notes. PLAN 1082 is left alone.

Why so late: two earlier runs were lost to memory, beside builds of mine, and
one was stopped when the review's changes had moved the code under it.

In hand already:
- on ef8a9e53a (1055 and the review, before 1075), cargo test of rheon-core and
  rheon-polars, extended tests included: the ten failures known before, holt's
  nine and sgt's one, and no other; rheon-core's lib tests 5774 passed.
- on 6acf34a22 (1075), rheon-core's model_contract: 434 passed, 7 ignored.
- the closing run on 334f4e7f2 has ended: static checks 1006 passed; cargo
  test of rheon-core and rheon-polars, extended included, 8204 passed and the
  ten known failures; the mapped Python tests 14346 passed, 22 skipped, 12
  serial passed, one failure, holt's in test_golden_pipeline; clippy shows the
  four known lints, Sphinx -W is clean.
- the Python files the mapping left out (test_label_window_chunks.py among
  them) are running now; the three "Done" commits follow.
