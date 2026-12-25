# Batch DG: the second reading's corrections

REVIEW-dg.md has the reading. Do every "must"; the optional ones where they take minutes. The reader ran a Python port, no Rust: confirm each with one hand mutation, and
if a mutant does not change a verdict as the reading says, keep its entry, say so in the commit message and give the figures.

- The seven regressor-unit mutants are listed as below-error and are not: each needs a test (the reading gives the streams: a regressor scaled by 2^30, a 0/1 dummy with a
  0/1 target, a constant regressor), and its entry goes.
- The fault it found in est.rs (a constant regressor whose rounded variance is above 0 passes the gate) is library code: leave it, it is PLAN 1108. Do not pin the
  faulty verdict in a test.
- Name the four mutants that only timed out, each with the assertion that fails.

Checks: sarima's tests, tests/test_mutants_report.py, fmt, clippy. Then delete this file and REVIEW-dg.md in a last commit titled "Done: DG corrections".
