# PLAN 1133, the rework: build Q

Model: opus high, because it is a start gate whose rule was derived in this task.

Your derivation was checked independently and holds, the counterexample to R2 included.
**Build Q**, in the exact form `ANSWER-Q.md` gives, with its text for
`docs/records/ARIMA-DESIGN.md` and its tests. The `1/n` term is accepted: it is the
standard error of the coefficient's part of a one-step prediction, not a row count.
`REVIEW-1133.md`'s R1, R3, R5 and R6 stand; R2 and R4's wording are replaced by Q.

What the reviewer did not run is yours to hold with tests: moving-average and seasonal
orders, `d` and `D`, decay from 60 to 3,000 rows, SARIMAX's agreement, rounding where the
persistence is high, and the bound `ANSWER-Q.md` proves, as a property test.

The rest is as the last brief had it:
- A test on each side of every condition you add; tests that fail on the build before.
- The state does not grow. Files written by the 2.2.0 wheel load; a started fit goes on to
  the bit; a waiting one keeps its rows and opens by the new rule. Drop the override in
  `state_fixtures_parts/sarima_level.rs` if the two streams start again by their saves. If
  a committed fixture would have to change, stop with a "Question:".
- A decayed run made by this build's own start is held by a fixture case; its file is
  written on macOS by the coordinator: say its name.
- CHANGELOG: what moves for a user, plainly, 1108's entry made to agree; the docstring of
  `max_se`, with the shortest half-life it serves and the remedy, and that the promise is
  one step ahead; the guide; `docs/OUTPUTS.md`.
- The cost in instructions a row, under a decay and without.
- Mutants of your changed lines, "delete field" ones too, each caught or shown equivalent.
- The raw borrows in dist_fit/lattice/ew_tests.rs are cured on the merged branch: leave them.

Push at least every 20 minutes, `(wip)`. Closing checks as for the last build, and
`scripts/quick.sh --extended` in one piece if the machine allows. Delete the working files
(BRIEF, REVIEW-1133, ANSWER-Q, prototype-*) in the last commit, whose subject is
"Done: 1133 rework".
