# Brief: three small faults (1108, 1041, 1062)

This is library work, not a mutant batch. The owner said today (2026-12-25), in the coordinating session, that sessions with nothing to do may take library fixes. If what
your owner told you does not allow a change under `crates/*/src` beyond tests, do not make one: push a commit that says so and stop there.

**Model:** Opus at high effort does the work, because these are correctness faults whose right answer has to be derived. Haiku may coordinate, never do it.

**Read first:** `CLAUDE.md` (the hard rules, above all 5, 8 and 9, and "No row counts as solutions"), and the entries below. The task text is in `docs/records/PLAN.md`.

## The work

- [ ] 1108. **`sarima`'s start may open on a constant regressor** (from the reading of batch DG, 2026-12-25; by a Python port, not run in Rust). `sarima/est.rs` (`fit`'s units, the size gate and `Run::gate`) knows a constant regressor by a spread of exactly 0, but `m2/W - (m1/W)^2` rounds above 0 for most constants (0.1 over 100 rows: 6.7e-9). Its standard error is then read in that spread, about 1e-8, and the gate stops checking a coefficient the intercept shares: constants 0.25 and 1.0 wait, 0.1 at 100 rows and 0.3 at 250 start. Judge the spread against the rounding of its own sums. Check 2.2.0. S.
- [ ] 1041. **`realized`'s jump flag stays 0 at a tiny `lm_alpha`, and just after a window restarts** (from the reading of the survivors' tests, 2026-12-24; the same lines in 2.2.0). (a) `read_into` passes `1.0 - lm_alpha`, exactly 1 for any `lm_alpha` under about 5.6e-17, which validation accepts: the threshold is then infinite and no move is a jump. Pass alpha, and take `-ln(-ln_1p(-alpha))`. (b) The normal level underflows to 0 where Kish's count is between 1 and about 1.013 at the default alpha, so a move of 1,000 deviations reads 0. Compare the logs of the two tails. No practical size at the default; a small alpha widens it. Holds the tolerated entry on `lm_jump`'s `<`. S.
- [ ] 1062. **`marginal_lag_bytes` leaves out the origin's sums a windowed `marginal` keeps** (from the reading of batch BL, 2026-12-24): 7.2 MB counted for 14.4 MB held at lags [1, 2, 4], 10,000 features and 10 targets, so the bank's check of `lags` before the first row lets twice its limit through. S.

## How

- Test first: the failing example, seen to fail; the cure; seen to pass. A test on each side of every condition you add, since every mutant of the new lines must be caught.
- True values from a third-party library, `crate::oracle`, exact rationals or mpmath, never from the code's own numbers.
- No fixed row count, and no tuned constant: guard by the condition itself.
- Rows the fault does not reach keep their bits. If they cannot, state the ulps and why.
- Stop on a task and write "Question:" in a commit message, with exact figures, if a frozen fixture moves, a model saved by 2.2.0 would go on otherwise than it did, the
  state grows, or a row costs more than about 1% more. Go on with the rest meanwhile. The coordinating session, "polars-online", reads the branch and answers; ask the owner nothing.
- One commit a task, the task's number in its message, a CHANGELOG entry each. Do not move or renumber PLAN entries. No change under `.github/`.
- 1108 was found in a Python port: reproduce it in Rust first. The streams: AR(1) of 0.8 about a level, max_se 0.1, a constant regressor of 0.1 over 100 rows and of 0.3 over 250 start; 0.25 and 1.0 wait. Another session is adding tests in `sarima/est/`: keep yours in a file of your own.
- 1041: remove the tolerated entry on `lm_jump`'s `<` if the cure lets a test catch it.

## Close

`scripts/quick.sh --extended --base <the commit this brief is on>`, clippy on the workspace, `cargo fmt --check`. Delete this file. A last commit titled "Done: " and the task numbers, with what changed
for a user, what was measured, and what was not checked. Push at least every 30 minutes, marked (wip) while unfinished, to this branch only: no pull request.
