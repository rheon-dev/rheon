# Brief: quantile runs away after a feature's lasting shift (1017)

This is library work, not a mutant batch. The owner said today (2026-12-25), in the coordinating session, that sessions with nothing to do may take library fixes. If what
your owner told you does not allow a change under `crates/*/src` beyond tests, do not make one: push a commit that says so and stop there.

**Model:** Opus at high effort does the work, because these are correctness faults whose right answer has to be derived. Haiku may coordinate, never do it.

**Read first:** `CLAUDE.md` (the hard rules, above all 5, 8 and 9, and "No row counts as solutions"), and the entries below. The task text is in `docs/records/PLAN.md`.

## The work

- [ ] 1017. **`quantile` runs away after a feature's lasting shift at a finite half-life** (from 889's last review, 2026-12-24; in 2.2.0 too). At a half-life of 500 a lasting shift of 100 deviations in one feature takes the errors to 1e13 in 24 to 30 of 40 seeds at tau 0.5, in 2.2.0, on main and with 889. `max_rows_between_solves=1` prevented it on 8 seeds, so the fit between solves is the suspect. Withhold or solve by a condition on the step, not by a row count. M.

## How

- Test first: the failing example, seen to fail; the cure; seen to pass. A test on each side of every condition you add, since every mutant of the new lines must be caught.
- True values from a third-party library, `crate::oracle`, exact rationals or mpmath, never from the code's own numbers.
- No fixed row count, and no tuned constant: guard by the condition itself.
- Rows the fault does not reach keep their bits. If they cannot, state the ulps and why.
- Stop on a task and write "Question:" in a commit message, with exact figures, if a frozen fixture moves, a model saved by 2.2.0 would go on otherwise than it did, the
  state grows, or a row costs more than about 1% more. Go on with the rest meanwhile. The coordinating session, "polars-online", reads the branch and answers; ask the owner nothing.
- One commit a task, the task's number in its message, a CHANGELOG entry each. Do not move or renumber PLAN entries. No change under `.github/`.
- Find the mechanism first, by tracing one seed that runs away: which step grows, from what, and why a solve on every row prevents it. State it in the commit message before the cure.
- The cure is a condition on the step or on the fit it starts from, with its derivation. A cure that only bounds the size of the coefficients is not one.
- Check `huber`, `expectile` and `glm` for the same mechanism between solves.
- Other sessions are adding tests under `crates/rheon-core/src/robust/`: keep yours in files of your own and touch no more of `robust.rs` than the cure needs.

## Close

`scripts/quick.sh --extended --base <the commit this brief is on>`, clippy on the workspace, `cargo fmt --check`. Delete this file. A last commit titled "Done: " and the task numbers, with what changed
for a user, what was measured, and what was not checked. Push at least every 30 minutes, marked (wip) while unfinished, to this branch only: no pull request.
