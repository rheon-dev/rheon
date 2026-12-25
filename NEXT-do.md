# Batch DO: the second reading's corrections, and the fault you found

REVIEW-do.md has the reading, with the rows. Do both "must" entries and the optional points that take minutes.

**The fault is yours to cure too** (PLAN 1110). The owner said today (2026-12-25), in the coordinating session, that sessions may take library fixes. If what your owner told you does
not allow a change under `crates/*/src` beyond tests, do the corrections alone and say so in the commit message. Opus at high effort does this part, because it is a correctness fault.

- `RowPosterior::mode` (kalman/nonlinear.rs:1490): `grad * grad` overflows past |grad| of 1.34e154 and the non-finite test reads that as settled, so the index stays at the
  prior and the variance collapses. The reading suggests testing `step.is_finite()` alone; check it, do not take it on trust. Right: the mode at the clip, the variance kept.
- Test first: the failing row, seen to fail; both sides of the condition; Poisson, Gaussian-log, Gamma and Tweedie; the mode's true value from mpmath. The open mutant 1492:40 must then
  be caught, or gone with its line.
- Ordinary rows keep their bits. If a frozen fixture moves, stop and write "Question:". A CHANGELOG entry.

Checks: kalman's tests, both state_fixtures, tests/test_mutants_report.py, fmt, clippy. Then delete this file and REVIEW-do.md in a last commit titled "Done: DO corrections".
