# Brief: a window without a half-life keeps a wild value's rounding for good (981)

This is library work, not a mutant batch. The owner said today (2026-12-25), in the coordinating session, that sessions with nothing to do may take library fixes. If what
your owner told you does not allow a change under `crates/*/src` beyond tests, do not make one: push a commit that says so and stop there.

**Model:** Opus at high effort does the work, because these are correctness faults whose right answer has to be derived. Haiku may coordinate, never do it.

**Read first:** `CLAUDE.md` (the hard rules, above all 5, 8 and 9, and "No row counts as solutions"), and the entries below. The task text is in `docs/records/PLAN.md`.

## The work

- [ ] 981. **A window without a half-life keeps a wild value's rounding for good** (975; in 2.2.0). `ewridge(half_life=inf, window_size=200)` with one target 1e9 off: mean squared error 2.32 for ever after the row has left, against 0.031, silently; a feature the same withholds for ever. Also `lasso`, `ew_class`, `ew_cov`, `ar`, `vector_ar`, `marginal`. 1e6 costs 1e-4 of an sd, 1e7 2%. The window is running sums less a snapshot, so the square's rounding stays. Rebuild when the part taken off dominates what is left, as `ddsketch` does. M.

## How

- Test first: the failing example, seen to fail; the cure; seen to pass. A test on each side of every condition you add, since every mutant of the new lines must be caught.
- True values from a third-party library, `crate::oracle`, exact rationals or mpmath, never from the code's own numbers.
- No fixed row count, and no tuned constant: guard by the condition itself.
- Rows the fault does not reach keep their bits. If they cannot, state the ulps and why.
- Stop on a task and write "Question:" in a commit message, with exact figures, if a frozen fixture moves, a model saved by 2.2.0 would go on otherwise than it did, the
  state grows, or a row costs more than about 1% more. Go on with the rest meanwhile. The coordinating session, "polars-online", reads the branch and answers; ask the owner nothing.
- One commit a task, the task's number in its message, a CHANGELOG entry each. Do not move or renumber PLAN entries. No change under `.github/`.
- First list the models that keep a window as running sums less a snapshot, and measure each on the task's stream. Look at how `ddsketch` decides to rebuild, and derive the condition (the rounding left by what was taken off, against what is left) before choosing where it goes; one shared helper if the models allow it.
- A rebuild reads the rows held: say what it costs in the worst case (a wild value in every window) and on ordinary rows (one comparison).
- Models that keep no rows cannot rebuild from them: say what they can do, and write "Question:" before adding state.

## Close

`scripts/quick.sh --extended --base <the commit this brief is on>`, clippy on the workspace, `cargo fmt --check`. Delete this file. A last commit titled "Done: " and the task numbers, with what changed
for a user, what was measured, and what was not checked. Push at least every 30 minutes, marked (wip) while unfinished, to this branch only: no pull request.
