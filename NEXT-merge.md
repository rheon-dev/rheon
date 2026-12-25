Status, 13:32 UTC: every correction is pushed; the full Rust run (c66ea2f9b) had 12988 pass and 3 fail, two mended since and `garch_figarch` left; the static checks pass (1008). The holt test is compiling with 320, then state_fixtures and clippy, then "Done: merge".

# Finish the merge of your fixes with the release branch

Your 1031 to 1038, 1055 and 1075 are accepted. This branch is now the release branch
(`bd1a6324f`) with your work merged in: the four conflicts are settled, the EXCEPTION files are
out. Nothing has been compiled. The review is `REVIEW-1075.md`; its musts are yours:

1. M1: the CHANGELOG sentence on `ew_cov`, and the comment in `ewcov.rs`.
2. M2: `stats.rs` is the release branch's side already. Drop your test
   `a_run_of_errors_whose_squares_sum_past_the_doubles_is_not_scored`, correct the comment in
   `own_scores_load_tests.rs`, drop the entry's third bullet ("these two diagnostics").
3. M3: `fm` in the 1055 entry (`Moves:` and the bullet), and in the two tests (O4).
4. M4: `hst.rs`: set the root to `w_sum` only where the sample was scaled.
5. M5: the four tests of the release branch that hold the old rules; then run the five
   `dcc/fit/mutant_tests.rs` tests it names and `tests/test_label_window_chunks.py`. Rewrite
   the two dcc tests whose comments wait for PLAN 1031. Where a test of the release branch
   fails, decide from the definition which side is wrong; never copy a number from the code.
6. O1 (into PLAN 1082's entry), O2, O3, O5, O6 and O7 where they hold up.
7. The mutant lists (`scripts/mutants_*/`): entries whose lines are gone, and docs/TESTING.md's
   counts; `tests/test_mutants_report.py` must pass.
8. PLAN 1031 to 1038, 1055 and 1075 out of PLAN.md, one line each in PLAN-INDEX.md, if any is left.

Then the whole workspace's Rust tests (`--include-ignored` for the modules you touched), clippy
with -D warnings on what you touched, fmt, the static tests, and `quick.sh --extended` as far as the
container lets it. Known on the release branch: the core fixture check fails on `garch_figarch`
on macOS only. Regenerate no fixture of another model; report any that moves.
Delete this file and the review, and end with a commit titled "Done: merge". Push at least every
30 minutes, to this branch only.
