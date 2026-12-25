Draft, for the owner (rule 5, tier (c); the number is the coordinator's to give). **Not granted: the check is as it
was, and fails on macOS once the two current fixtures below are regenerated.**

The question, in plain words:

> A saved GARCH model carries on from the fit it holds. When a later update would leave the allowed range, 2.2.0
> sometimes put it at the wrong point; the new build puts it at the nearest allowed one. So a saved model can part
> from what 2.2.0 would have done, from that update on. In our tests such changes were tiny, but nothing bounds
> them. May old models take the corrected step, and may four old test files stop matching the new ones exactly?

The Nth, **to be granted by the user** (PLAN 1053, `garch`'s projection onto its limits): a step that would leave the
limits goes to the nearest point inside them in the metric of the fit's information. Where the sweeps that find it do
not settle, it is solved for exactly, and 2.2.0's exact solve could return another point, one outside the limits
included: it excused a multiplier against the largest, which is of another unit, and took sets of limits that cannot
all hold at once. A correction of a computed value: no field is added, no schema moves, nothing saved is read under
another meaning.
Which released states: those of 2.1.0 and 2.2.0 with a `garch`.
What continues, to the bit and to the byte: every state's load and save, and every row until a step is solved exactly.
What moves, from that row on: the fit's coefficients, and the variances, forecasts and standard errors read from it.
What restarts: nothing. A state goes on from the fit it holds.
There is no bound on the move, because there is none on the old error: on 4,000 random projections it was over 1e-6 of
a standard error on 471, and up to thousands of standard errors.
Measured on states that go on. 4,000 states of ten forms (GARCH, GJR, FIGARCH and EGARCH, normal, t and skewed t, up
to three inputs, sizes to `1e9`), each saved by 2.2.0's solve at row 260, 400 or 700 and fed the rest of 1,200 rows
under each solve: 144 reach an exact solve, and 8 of them part, all with inputs, by at most 6.0e-8 in a coefficient,
2.8e-8 of a variance and 2.8e-7 in the log-likelihood. None parts without reaching one. With PLAN 1027's stop, which
sends more steps to the exact solve, 223 reach it and 56 part from 2.2.0, by at most 5.5e-4 in a coefficient and
3.3e-4 of a variance; one FIGARCH state's log-likelihood moves by 150. That is 1027's part of it: between the two
exact solves under its stop the most is 4.1e-8, 6.8e-8 and 1.5e-7. 1027's own exception should say so.
The alternative: keep 2.2.0's solve for old states, behind a mark in the file. They would keep points outside the
limits, where the variance need not be positive nor the process stationary.
The relaxation: four frozen files, `v72/garch_started`, `v72/garch_skewt`, `v75/garch_started` and `v75/garch_skewt`.
Each loads and continues to the bit against its own frozen rows, but it keeps the fit it was saved with, and the
current fixture of the same case is written under the new solve, so what it saves is no longer that fixture's bytes.
Asked for: that they be held to tier (a) there, saved bytes that load back the same.
To regenerate, on macOS arm64, the writer of every set: two current fixtures.
`PRINT_STATE_FIXTURES=garch_started,garch_skewt cargo test -p rheon-core --test state_fixtures`
Tried on Linux with the check of one writer lifted for `garch`, and put back: the two regenerated, the four files
above are the only ones that no longer convert, and every kept and current `garch` file continues to the bit.
`crates/rheon-core/src/garch/exact_tests.rs` holds the solve to its definition.
