# Status, 2026-12-25 05:20 UTC (deleted in the next "Done" commit)

1055 and every point of the review of 1031 to 1038 are committed and pushed,
up to ef8a9e53a. One closing run covers both (`scripts/quick.sh --extended`'s
steps, from 04:52, two build jobs): static checks 1005 passed, 1 failed, for
REVIEW-1031.md, which cites tasks this branch's plan has no line for and goes
in the "Done" commit; the Rust tests are compiling.

1075, begun beside it and not yet compiled: lasso's `step_into` reads each
target's Kish size, then trims the window and keeps the size it read. By
reading, `ew_cov`, `ew_class` and `marginal` have the same order, and
`target_n_eff` is read at the same place; `expectile` writes its own after.
One test over the four, against exact integer sums, is written.
