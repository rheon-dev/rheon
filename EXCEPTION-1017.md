Without a number, **granted by the user, 2026-12-25 (as relayed by the
coordinating session)** (PLAN 1017, the step of a `quantile` row outside its
band; tier (c), a change of definition): no layout changes, no field is added,
no state is refused, no kept or current fixture moves and no check is relaxed.
*Which states*: a `quantile` state whose spec solves less often than every row:
a finite `half_life` at the default cadence, or `solve_every` set. A state with
no half-life or under `lam`, which solves on every row unless `solve_every` is
set, goes on to the bit, as does one under `max_rows_between_solves=1`.
*The change*: a row outside the band steps the fit at most to its own target.
That was read at the fit of the last solve, for each row alone, so `m` rows
lying the same way out moved the fit `m` times over. It is now read at the fit
the sums already solve to, where the row's own step, repeated over the weight
learned since the last solve, would pass its target. From one state the new
step is never the longer.
*Tier (a)*: holds. Every field is read under the meaning it had;
`weight_since_solve`, which the new reading uses, is in every schema from 61.
*What continues*: everything the state holds. *What restarts*: nothing.
*What moves*: the steps of rows learned after the load that the new reading
shortens, so the coefficients from the next solve on, and the predictions,
residuals, level, scale and diagnostics read from them. Every prediction is
2.2.0's to the bit until the first solve after such a row.
*The alternative*: keep the old reading for old files, behind a new mark in
the state. Such a state still runs away after a feature's lasting shift: on the
build before the change, 30 of 40 streams at a half-life of 500 after a shift
of 100 deviations, errors to 2e14 (the 2.2.0 wheel: 6 of 8, to 1.4e13).
*Measured*: 2,160 states saved by the build before the change (889 in it, so
not files of the 2.2.0 wheel, which 889 moves first: the hundred-and-twelfth)
and gone on with for 1,000 rows by both builds. Features normal, correlated,
heavy-tailed, and normal with one shifted by 100 deviations 100 rows after the
load; 1, 3 and 10 features; quantiles 0.1, 0.5, 0.9, 0.99; half-lives 50 and
500 at the default cadence, and none at several rows a solve, which stands for
a spec with `solve_every` set; saved at rows 200, 500 and 1,500; five streams a
cell; equal weights. Distance is a prediction's mean distance from the true
quantile, the noise's deviation 0.5.
Normal and correlated features: 72 of 1,080 move on some row, 67 of them at a
half-life of 50 and none without one; distance 0.97 to 1.01 of what it was.
Heavy-tailed: 217 of 540, 0.98 to 1.04. A shift: 450 of 540, the worst error 19
where it was 1.5e7. Where the old reading threw the fit, none of 316 ends
further off. Where it did not, 55 of 134 end further off and 79 nearer, 0.89 of
the old distance over the 134; three are past 1.3 times, the most 2.70 (0.27
for 0.10), all saved at row 1,500 at 0.9 or 0.99. Under finite half-lives
alone, 280 of 360 move; the old reading did not throw 81 of them, and 26 of
those end further off and 55 nearer, 0.88 of the old distance, the most 1.55
(0.059 for 0.038).
A step held to its target carries no level, so after a shift the coefficients
land among the rows' targets and reach a tail quantile at the memory's pace.
Over rows 300 to 900 after the shift they are on the median side of their
quantile in 33 of the 46 states of the 55 that are at a tail, and in 41 of the
54 at a tail that end nearer: so it is the rule's, and does not say which states
end further off. The level served on top makes up most of it: what is served is
on the median side in 19 of the 46 and 22 of the 54. 2.2.0 solved on every row
does it too (the served 0.99 quantile 0.58 low over the first 20 rows after the
shift, 0.15 over rows 50 to 100, level by 200 to 400; 60 streams, half-life
500).
`crates/rheon-core/src/robust/summed_steps_tests.rs` holds the reading to its
definition.
