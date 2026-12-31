<!-- kind: record -->
# The exceptions to state continuation (CLAUDE.md hard rule 5)

Each is the user's decision, numbered in the order given; a code comment or
test that cites "rule 5's Nth exception" means the Nth below. Moved
verbatim from CLAUDE.md on 2026-11-14 (the user: cut the size of the docs
read most). A new exception is added here, numbered next, and counted in
CLAUDE.md's rule 5.

One exception, the user's (2026-10-24, task 275): a *windowed* state of
schema 61 or 62 continues within the golden tolerance, not to the bit,
once a snapshot taken after its load is the window's edge (those states
never recorded the per-row decay factors); its first read is exact.
A second, the user's (2026-10-25, task 278): a `kmeans` state of schema
61-63 saved before it seeded seeds by the new rule after loading -- the
same centres and distances to the bit, the cluster labels possibly
permuted, held to one consistent relabelling.
A third, the user's (2026-10-25, task 278): a `lasso` state of schema
61-63 continues within 1e-9 relative, not to the bit (the stopping rule
became relative to the target's spread), and still loads and re-saves the
same bytes.
A fourth, the user's (2026-10-25, task 278): a diagnosed state of schema
61-63 continues to the current values in its windowed `cusum_*` and
`cusum_sq_*` fields while their sums are young (their null's share is now
read at the sums' age); every other field continues to the bit.
A fifth, the user's (2026-10-26, task 278): a `holt` state of schema
61-63 loads with no line fit and continues with the textbook gains it
was fitted under, within 1e-14 in its predictions and state, and its
diagnostics derived over many rows within the golden 1e-12 (to the bit
until task 291a's kept reciprocals, the user's, 2026-11-01); its re-saved bytes cannot be the current
fixture's (which carries the line fit), so it is held, beside `kmeans`,
to re-saving bytes that load back the same.
A sixth, the user's (2026-11-01, task 294): the co-moment matrix every
`EwCov` keeps is now stored as its lower triangle and read through its
mirror, so a state of schema 61-63 continues within rounding, not to the
bit, where it read an upper entry: an `ew_cov` state's covariances and
correlations within 1e-15 by |Δ|/(1+|x|), and a diagnosed state's
specification, calibration, break and `ic` statistics (and a closed
group's exported `comoments`) within the golden 1e-12; every prediction
continues to the bit, `lasso` stays inside its own 1e-9, and each state
still re-saves the current fixture's bytes exactly.
A seventh, the user's (2026-11-03, task 311): an `ewridge` state saved
by an earlier build no longer runs a solve its weight schedule brings due
while the weight is below `(1 − s)(1 − 2⁻¹⁶)` of its lowest floor. It
continues with every residual, spread, weight and Gram to the bit, and
every prediction to the bit except where a target's weight has decayed to
exactly 0 below the floor or a fit's factorization fails at every rung:
there a row may read the last fit solved rather than the skipped one.
Until the next solve run, its `coef`, `support_coef` and `se_coef` report
the file's fit and `solve_failures` counts only the solves run, so the
state it re-saves after those rows is not the old build's. No frozen
fixture reaches it.
An eighth, the user's (2026-11-05, task 323; amended 2026-11-05, task
340): a state of schema 64 or earlier that holds a MAD scale sketch
(`huber`, `quantile`, `sgd(loss="huber")`, `marginal`'s huber bins)
keeps the rule it was saved under -- a sketch awaiting its anchor takes
its first value, a warm-up with no held residuals reads its sketch --
marked in its bytes (`anchor_by_first_value`, `before_65`). It continues
to the bit, but re-saves to its own marked bytes, not the current
fixture's, so it is held, beside `kmeans` and `holt`, to re-saving bytes
that load back the same (`kept_scale_rule`). A converted `marginal`
state re-saves so only until its histogram is built: `before_65` acts at
the freeze and is cleared there (schema 67), so from the freeze it
re-saves the current form; a state of 65 or 66 saved past its freeze
still carries the mark and loads without it, converting to the current
fixture's bytes exactly (`marginal_bins_refit_first_value_frozen`, kept
under `v66/` by the 66 build).
A ninth, the user's (2026-11-05, task 328): a `corrchange(kind="window")`
state of schema 65 or earlier loads numbered from its ring's oldest row
(it never recorded `ring_rows`), and where its windows span four blocks
or more its statistic is merged from block moments rather than read from
the rows, so `stat` continues within the merged form's derived rounding
bound (held at 1e-14 of `1 + |stat|`, measured 4e-16), not to the bit;
every other output continues to the bit, a kept `permute_every_rows`
stays as saved, and its re-saved state equals the current fixture's but
for `ring_rows` (`RENUMBERED`).
A tenth, the user's (2026-11-05, task 327): a windowed `ew_class` under
`covariance_type="diag"` now counts each snapshot class at its k
variances, not k² co-moments, against `window_budget`, so a state of
schema 65 or earlier that had reached its budget thins or refuses later
than it would have, and from that row does not continue to the bit. No
frozen fixture reaches it; every state below its budget continues to the
bit.
An eleventh, the user's (2026-11-05, task 331): `refit_budget`'s
default rose from 256 to 320 MiB, and the spec keeps only a budget the
user gave, so a bank saved under the old default reads its saved
reservation against 320 MiB when loaded. The groups it gave up stay
given up and every group it holds continues to the bit, but a group it
first sees after the load refits until 320 MiB is reserved, where the
old build would have given it up. No frozen fixture reaches the
default budget.
A twelfth, the user's (2026-11-08, task 364): an `ewridge` state
saved by an earlier build no longer runs a solve its row cap brings due
under a weight share (the default schedule under a finite half-life)
while the weight is below `(1 − s)(1 − 2⁻¹⁶)` of its lowest floor, as it
already ran none the weight brought due there. It continues with every
residual, spread, weight and Gram to the bit, and every prediction to
the bit except in the seventh exception's two cases. Until the next
solve run, its `coef`, `support_coef` and `se_coef` report the file's
fit and `solve_failures` counts only the solves run, so the state it
re-saves after those rows is not the old build's. A given
`solve_every`'s clock and row cap still run every solve they bring due.
No frozen fixture reaches it.
A thirteenth, the user's (2026-11-09, task 368): a conformal tracker
now keeps a multiplier `m` of the residual spread, the interval being
`pred ± m·σ`, where a state of schema 66 or earlier holds the radius
`q`. Such a state loads with `q` kept, re-saves it, and shows it to the
bit on its next row; that row, if it reads an error scale, converts it
to `m = q / σ` and steps `m`, so from there its intervals and coverage
go on under the multiplier, not to the old build's, and the state it
re-saves is not the old build's. Every other field continues to the
bit. No frozen fixture holds a conformal tracker;
`a_conformal_radius_of_schema_66_is_shown_then_converted` holds the form,
written from a current bank, and `tests/test_released_state.py` each
release's file (`CONVERTED`: each group's first row to the bit).
A fourteenth, the user's (2026-11-15, task 405): a `lasso` coordinate
descent that reaches `max_iter` while its Gram has too few effective rows
(Kish n) for its features to settle in that many sweeps on any data -- the
smallest eigenvalue such rows can give, by the Marchenko-Pastur edge, is
below what `max_iter` sweeps need to reach `tol` -- is no longer counted in
`solve_failures`. A `lasso` state saved by an earlier build loads and
continues with every prediction, coefficient and other field to the bit;
its `solve_failures` grows by the counted cap hits only, so where a later
descent of its warm-up runs out of sweeps the count it re-saves is lower
than the old build's would be. The current fixture `lasso_window`
regenerated by one byte (its count 2 to 0); no schema bump.
A fifteenth, the user's (2026-11-17, task 457, landed in task 461): a
window operator's held mass -- the time a row's value is held over, `c (1 -
2^-x)` of the gap `x` half-lives before it, the partner of that row's
discount -- is now taken from the discount's own `exp2` for a gap of at
least a hundredth of a half-life (one `exp2` for a row's step and its mass),
where it was `exp_m1` at every gap; below a hundredth of a half-life it is
`exp_m1` still, so every row of such a gap is as it was. The two forms agree
to a few ulps of the mass (at most `2^-52 / (1 - d)`, 1.6e-14 at the edge and
less above), which is the whole difference: outputs of `ewm_mean`,
`ewm_std`, `ewm_var` and the mean and variance of a windowed operator move by
a median of a few ulps over the rows that move, and by at most about 1e-13
relative (1.05e-13 in the landing's re-measurement over 188 cases and 90M
rows, at a floor of 0.01 on the value, the largest at a 50 ns half-life and
1 ns steps; 52 cases move, and none flips a null, a non-finite value or a
decision), where `ewm_sum`, `ewm_rate` and `ewm_quantile` do not move.
A window run's state, or a bank's holding a window formula, saved by an
earlier build loads and re-saves the same bytes; its queue's sums hold the
bits the old form made for the rows before the save, so it continues within
that bound of the old build's run, not to the bit, once a row after the
load has a gap of a hundredth of a half-life or more, and the sums it
re-saves after that row are not the old build's. The user took the change
for its speed on 2026-11-17 (task 457: a window operator on an irregular
clock 14-16% faster on arm64 with one operator, 0.83-0.96 of the time on
x86; outputs moving by a median of 1-2 ulps and at most about 7e-14), and
the regeneration below is under this exception. The window digest's pinned
bits and the current `with_windows` and `with_windows_int` fixtures were
regenerated (no layout change, no `SCHEMA_VERSION`); no other fixture moved
(`with_windows_quantile` and every bank fixture re-save as before). The kept
previous-schema fixtures of window runs (`v62/`, `v63/`, `v66/`'s
`with_windows*`) are held to the golden 1e-12 against their frozen frames
and to re-saving bytes that load back the same, where the current set stays
to the bit (`moved_by_the_held_mass` in `state_fixtures.rs`).

A sixteenth, the user's (2026-11-17, task 457; built in task 462):
`bocpd` under the diagonal covariance, `covariance_type = "diag"` (with
`robust_beta` as well), and two features or more, takes the logarithms of
its predictive differently. It adds the features' `ln ψₙ` and
`ln(1 + z²/νₙ)` as the logs of products of blocks of 8 values (a block's
logarithm once, where its product is a normal number far from overflow, else
one at a time), and holds `ln(π(κₙ+1)/κₙ)`, the term `ln(νₙπ·var)` splits
into beside `ln ψₙ`, once for each run length (keyed by the run's weight),
where it took two logarithms for each feature of each run. The forms are
equal in exact arithmetic and differ by rounding, which the weight
`(νₙ+1)/2` of the second term scales. A diagonal `bocpd` state of two
features or more saved by an earlier build loads with every stored number as
it was and continues with `loglik`, `p_change`, `run_mean` and the
predictions parting from the old build's in their last digits, not to the
bit. Measured on 16 diagonal cases (2 to 200 features, 1, 100 and 10,000
groups, up to a million rows, a save and load, nulls) against the build
before: `pred` moved at most 2.0e-6 relative (a changepoint row; p99.9 at
most 5.0e-10, median at most 6e-14), `loglik` at most 2.0e-10 (median at
most 9.7e-14), `p_change` and `run_mean` at most 9.3e-10, with `robust_beta`
at most 1.1e-7 (p99.9 3.4e-10); no `run_mode`, `weight_sum`, withheld reason
or null changed, and no row crossed `p_change > 0.5` or `> 0.1`. The state it
re-saves is not the old build's. `bocpd` with one feature, with
`covariance_type = "full"`, and every other model continue to the bit, and
their states are the old build's byte for byte. The current fixtures `bocpd`
and `bocpd_warming` regenerated (their continuations moved by at most
1.4e-15 relative, each saved state by the last bit of one float); no schema
bump. The kept sets' two cases are held to that bound by `MOVED`
(`crates/online-core/tests/state_fixtures.rs`).

A seventeenth, the user's (2026-11-17, task 457: "keep the corrchange
improvement", after the per-seed difference below was put to them; built in
task 464): `corrchange(kind = "window")` draws the swaps of its permutation
critical value by Lemire's multiply-shift reduction (the high word of a
64-bit draw times the bound, with a draw whose low word is under
`2^64 mod n` redrawn, so it is exactly uniform) where it took the draw
modulo the bound (`x % n`, a 64-bit division a draw, biased by up to
`n / 2^64`). The generator is called once a draw as before, and a redraw has
probability under `n / 2^64`, so a state's saved generator is the old
build's after the same draws and nothing about the layout changes. What
moves is which permutations a seed visits: for a given `seed` and rows, every
redrawn critical value is a different draw from the same distribution, so it
parts from the old build's, and a flag whose statistic sits near the old or
the new critical value can differ. A window-kind state saved by an earlier
build loads with every stored number as it was, including the critical value
it holds until its next redraw, and its next redraw, from its saved
generator, takes the new draws; so it continues to the bit until that
redraw and parts from the old build's critical values from there, and the
state it re-saves is not the old build's. `corrchange` with `kind = "monitor"`
or `"sequential"`, which draw nothing, and every other model continue to
the bit. Measured against the build before (2026-11-18, arm64, the harness of
task 452: a window of 20, 100 and 400 rows, 4
columns, `n_perm = 200`, `perm_block` 1 and 10, 8 pools of correlated
Gaussian rows with 2,000 seeds each, 16,000 critical values a case): the
distribution of the critical value over seeds is the same (two-sample
Kolmogorov-Smirnov distance median 0.020-0.030 and at most 0.044 where the
5% critical value at 2,000 and 2,000 draws is 0.043; mean difference at most
0.076 of a standard deviation; standard deviation ratio 0.96-1.05; each
0.13-0.15 standard deviations above the critical value of 20,000 draws, the
bias of an order statistic of 200 draws, equal for both); a given seed's
critical value, paired against the old build's, moves by a median of 3.6% to
4.1% of its value (none identical), p99 15% to 16%, at most 32%. Over 3,000
streams of 3,000 rows (3 columns, correlation 0.3, and 0.8 from the middle for
the alternative): per-row flag rate 0.0511 against 0.0512 at window 100 (null,
standard error 0.0005), 0.0935 against 0.0933 (alternative); 0.0522 against
0.0522 and 0.0685 against 0.0685 at window 50; 0.0566 against 0.0567 and
0.0928 against 0.0928 at window 100 with `perm_block` 10; the median delay to
the first flag after the change 33 against 33 rows (22 against 22, 32 against
31). 1.60% to 1.71% of rows carry another `flag` than the old build gave in
the same stream; no stream changes whether it ever flags. The current fixtures
`corrchange_window` (core) and `bank_diagnosed` (bank), whose saved critical
values and redrawn ones moved, regenerated, with the two oracle hash guards
`corrchange.n_perm` and `truth_recovery.corrchange_break` re-run and
re-pinned; no schema bump. The kept sets are held by bounds: core's
`corrchange_window` in `v65/` and `v66/` is in `MOVED` at 0.25 of `1 + |x|`
(measured: the saved `perm_crit` 0.115, the redrawn `crit` 0.140; a flipped
`flag` would read 0.5, so none may), and the bank's `corr_window` `crit` in
`v65/` and `v66/` `bank_diagnosed` is in `CONTINUES_WITHIN` at 0.25 (measured
0.063), every other field staying to the bit.

An eighteenth, the user's (2026-11-18, "Yes option 1", the review of the
proposal to take faer's product from order 24; built in task 469, which
replaces that proposal's branch): the break
distance `break_wald` (`emit_breaks`) is formed in another way and moves at
every order. The variance of the two fits' difference was
`A_f H_ff A_f + A_s H_ss A_s − A_f H_fs A_s − A_s H_fs' A_f`, four terms
that are 500 times the sum or more over the first rows past the `2k` wait
and cancel to it. It is now `D H_ff D' + A_s E₂ A_s + C + C'` with
`D = A_f − A_s`, `E_ff = H_ff − H_fs`, `E₂ = H_ff + H_ss − H_fs − H_fs'` and
`C = D E_ff A_s`, each term the size of the sum: the same matrix in exact
arithmetic, nearer the exact one in floating point (against the exact
distance of the stored Grams and sums, to a thousand bits: the 12 largest
movers of 14,000 distances at order 32 with an intercept, relative error
geometric mean 1.4e-5 to 2.3e-7 and largest 2.5e-4 to 1.6e-5; ordinary rows
3.4e-11 to 2.7e-12; without an intercept 5.3e-5 to 1.1e-5 and 4.1e-10 to
7.4e-11; the first-row-past-the-gate rows of orders 4 and 20, 6.9e-6 to
4.7e-7 and 7.2e-6 to 9.9e-8; order 2's 12 largest, geometric mean 9.8e-6 to
4.3e-6 but largest 9.2e-5 to 1.9e-4, the one case where its largest is
not smaller; after a 4,000-step gap at order 24 the form gains little).
The products run as the plain loops' sums to the bit under 22 coefficients
and through faer's matrix multiply from 22 (the three full products; the
three half ones stay on the register tile), which add in blocks and fuse
where the machine does, so from 22 the distance also differs by the kernel
(about 1e-13 relative on ordinary rows, 1e-6 on the first rows past the
gate, and more near a singular variance), the same on every thread count
and chunking, and another platform's kernel can round it differently.
Measured by `scripts/compare_outputs.py`, main's release wheel against this
build's (arm64, polars 2.0.0), over 42 cases (1 to 200 features, 1 to
1,000 groups, 1 and 3 targets, chunks of 1 and 1,000 rows, a million rows,
nulls, gaps, a shift, a save and load): only `break_wald` moves, in every
case; 0 flips of its thresholds at `chi2(k+1)`'s 0.9, 0.99, 0.999 and
0.9999 values and of `zscore`, `drift`, `cusum` and `cusum_sq`, and 0 nulls,
NaNs or infinities appearing or vanishing. Relative movement, max / p99.9 /
median over the case's rows: one group of 100,000 to 200,000 rows, k = 4 1.8e-11 / 5.0e-15 /
5.2e-16, k = 12 8.2e-11 / 4.1e-14 / 1.6e-15, k = 20 1.5e-9 / 1.6e-13 /
3.6e-15, k = 32 2.3e-10 / 2.0e-13 / 3.8e-15, k = 64 6.6e-9 / 1.2e-11 /
1.5e-14, k = 100 6.8e-5 / 9.7e-11 / 2.5e-14, k = 200 1.8e-7 / 1.8e-10 /
1.4e-13, a million rows at k = 32 and 64 1.5e-10 / 1.5e-13 / 3.7e-15 and
5.1e-10 / 6.4e-13 / 1.2e-14; 1,000 groups of 300 to 400 rows (most rows
young, the first past the gate large) k = 1 1.7e-6 / 2.8e-11 / 1.2e-15,
k = 2 1.2e-5 / 6.2e-11 / 2.2e-15, k = 4 8.1e-7 / 6.9e-11 / 4.6e-15, k = 8
2.3e-5 / 2.4e-10 / 1.6e-14, k = 12 7.7e-4 / 5.2e-10 / 4.1e-14, k = 20
2.3e-4 / 8.6e-10 / 8.6e-14, k = 24 1.4e-4 / 1.2e-9 / 1.4e-13, k = 32
7.1e-4 / 2.4e-9 / 3.2e-13, k = 64 1.4e-7 / 1.4e-8 / 1.5e-11, k = 100
8.5e-6 / 7.0e-8 / 7.5e-11. Native, over 1,180,000 distances of random designs at
orders 1 to 48 (a decay with a half-life of 200 rows, 800 to 3,000 groups
each, the first seven rows past the gate, with and without an intercept, and
after a gap) D refuses no distance the four-term form reads and the
four-term form refuses 2 that D reads, and the four thresholds above flip on
none. On designs whose features are
collinear (to 1e-4 or 1e-7) the two forms refuse different rows, each where
its rounding breaks a factorization of a variance whose exact pivots span
fewer than six digits, in both directions in about equal number (a number
where the four-term form had none, and none where it had a number); where
the exact variance of the stored sums is not positive definite either form
can read a number. A saved state of an earlier build loads and continues
with every field to the bit except `break_wald`; its last row's
`break_wald`, kept in the state's last-row part, is the new build's, so a
state saved by the new build after a row with a distance differs from the
old build's by that float. The current fixture `bank_diagnosed` of
`online-polars` regenerated (17 lines: its `break_wald_y` fields move by rounding, 1 ulp
on the first row, within the golden 1e-12 throughout; no schema bump); every other fixture, the whole of
`online-core`'s, is byte for byte. The kept previous-schema fixtures
(`v61/` and later `bank_diagnosed`) are held to the golden tolerance
against their frozen frames in `break_wald_` (`quantiled`'s entry of
`CONTINUES_WITHIN`, 4.7e-16 relative here) and re-save the current
fixture's bytes.

A nineteenth, the user's (2026-11-20, task 526: "Accept as exception 19"):
a windowed `lasso` state saved by 2.0.0 or earlier continues to the bit in
every field except `solve_failures`. Once rows have aged out of the window,
a descent that runs out of `max_iter` sweeps now counts, where the window's
effective rows alone used to excuse it, so a continued state counts its cap
hits under the new rule (the rebuild after a clock gap longer than the
window included). No emitted column moves and the layout is unchanged. The
current fixture `lasso_window` of `rheon-core` regenerated: one byte, its
`solve_failures` 0 -> 1, after its clock gap at row 36; every other fixture
is byte for byte, and the kept `v61` to `v66` fixtures load and continue as
before.

A twentieth, the user's (2026-11-20, task 479: "Land it from k ≥ 13"):
`hmm` under `covariance_type = "full"` with 13 features or more keeps each
state, once seeded, as its weight, its means and the Cholesky factor of its
matrix, `M = σ·L Lᵀ` with `σ` in `[1/4, 1]`, and a learned row moves the
factor by plane rotations, where the co-moments were updated and factorized
afresh on the next row (schema 69). An `hmm` full-covariance state of 13 or
more features saved before schema 69, once seeded, holds co-moments: it
loads, converts its co-moments to their factor -- the factor its next row
would have read, to the bit -- and continues in the factor form. Its first
row reads as the old build's, to the bit; from the first row it learns, it
continues within the measured bound rather than to the bit: on 13, 20 and
32 features under half-lives of 20 and 400 rows and none, 2,000 rows a run
saved after 600 (`a_state_of_schema_68_loads_over_the_grid`,
`crates/rheon-core/src/hmm/tests_factor.rs`, macOS arm64), a filtered or
predicted posterior moved by at most 1.9e-13 from the old build's and
`loglik` by at most 6.8e-14 of `1 + |loglik|`, and no reported `state`
changed; the test holds them to 2e-12 and 1e-12. Every weight, mean and
ridge scale continues to the bit until the posteriors that weigh the rows
part. Such a state re-saves in the factor form: not the old build's bytes,
nor this build's for the same rows, whose factor was taken up at the
seeding and rotated since, but bytes that load back the same; its matrices
are within 4.7e-16 of the largest diagonal entry of this build's (the kept
`v68/hmm_full`, held to 1e-14, its 16-row continuation to 1e-13 of
`1 + |x|`, measured 5.3e-15, by `TAKEN_UP` in
`crates/rheon-core/tests/state_fixtures.rs`). A state saved inside its
warm-up loads in co-moments and takes its factor up at its seeding, so it
continues to the bit of this build's run. Narrower `full` states, `tied` and
`diag` keep their layout and continue to the bit, and re-save the current
fixture's bytes (`v68/hmm_full_narrow`, 12 features). The current fixture
`hmm_full` (13 features) is the factor form; every other fixture moved only
its schema number.

A twenty-first, the user's (2026-11-20, review P1: "Accept exception 21";
its holding of a row of weight 0 superseded by the twenty-fifth):
under `label_clock` a row of weight 0 with a label time is held and
learned at that time as a zero-weight step of the clock of the labels
learned, as `embargo` learns it, where a build before scored it and held
nothing; and a stream whose first row is skipped starts that clock at the
skipped row's label time (P1b), as `embargo`'s starts at its clock. The
layout is unchanged (a held row of weight 0 is a `PendingRow` with `w = 0`)
and there is no schema bump. A `label_clock` state of schema 67 to 69 saved
by a build before the fix holds none of the zero-weight rows it scored whose
label times had not passed at the save, and the rows it holds, those a full
buffer dropped among them, were chosen without them; no loader can restore
rows never written. It loads, re-saves its own bytes, and continues by the
new rule from the rows it holds, every later zero-weight row held: so its
continuation is neither the old build's nor a fresh run's of this build, and
the state it re-saves after those rows is neither. Exactly, it continues as
this build continues the same stream with the label times of the
zero-weight rows before the save null (scored and not held, as the old
build did), to the bit, but for `labels_missing`, which counts those nulls.
A state saved after a skipped first row and before its first label was
learned holds no start for that clock, and continues without it, as the old
build did.
A stream with no zero-weight row and no skipped first row, every `embargo`
and every spec without a delay continue to the bit. Measured by
`scripts/compare_outputs.py` against `a5c4dcef` (arm64, polars 2.0.0; 12
models in four cases of 4,000 to 30,000 rows, 1 to 200 groups, chunks of 7
to a whole stream, gaps, nulls, a save and load): only the weighted
`label_clock` specs moved, by up to the whole value with nulls appearing and
vanishing at `min_weight`, and the unweighted `label_clock` `rls`, `sgd` and
`pa` where a group's first row was skipped; `embargo`, no delay, and the
smoke, `kalman` and `lasso` cases 0 ulps. The current fixtures
`bank_label_clock` and `bank_conformal_auto` of `rheon-polars` regenerated
(their `label_frame` scores a zero-weight row on rows 7, 17, 27 and 37, and
row 37's label time, 94, is in flight at the save at row 40;
`bank_conformal_auto`'s unbounded buffer holds it, which
`a_label_buffer_is_frozen_holding_a_zero_weight_row` holds non-empty); every
other fixture, the whole of `rheon-core`'s, is byte for byte. The kept
`v67/` and `v68/` sets of those two kinds are held by `HELD_ZERO_WEIGHT`
(`crates/rheon-polars/tests/state_fixtures.rs`): each re-saves bytes that
load back the same, and continues to the bit of its twin, a bank of this
build fed the rows before the save with the zero-weight rows' label times
null, `labels_missing` aside.

A twenty-second, the user's (2026-11-20, review fable2's C4: stabilized
forgetting "Bd" as `hmm`'s default for `covariance_type` `"full"` and
`"diag"`, at `τ = 1/16`, in the deficit-triggered form; schema 70): an
`hmm` under `"full"` or `"diag"` in a model that learns forgets each
state's covariance toward a stabilized prior (Kulhavý and Zarrop, 1993),
`Σ = (W·M + P₀·diag(ψ))/(W + P₀)` after the row's decay, with `P₀` the new
spec option `prior_rows` (`d` by default) and `ψ` the features' pooled
within-state variance `ŝ`, tracked at ten half-lives with weight `V`, where
it kept a ridge that decayed with the state's data. At 13 features or more
the factor form holds the prior as factored, `f`, decaying with the data
and moved back to `(1 + τ/2)·P₀ψ` by one factorization of each state when
any coordinate is more than `τ` from `P₀ψ`. The model keeps `ŝ`, `V` and
`f` (`2d + 1` numbers a model in the factor form, `d + 1` under `"diag"`
and under `"full"` below 13 features) in `stabilized`, its last field,
written only where it has a prior; `factor_states` is no longer the last
field and is written always; the configuration gains `prior_rows`. Where
the states were given (`means` and `covs`) and are not one diagonal matrix
for every state, each state's prior is the matrix it was given, `G_s`,
rescaled, `diag(√ψ)·G_s·diag(√ψ)`, and `ŝ` is in units of the given
variances (1 as given; a state of 69 or earlier loads with its variances
over the given ones, pooled by weight); the given matrices are read from
the configuration, so the layout is the same and nothing more is written
(review fable2's C4-BD-GIVEN: under the diagonal prior a learning filter
given two regimes that differ in correlation alone put 0.792 of the rows in
the true state, where 0.948 were under the ridge; under each state's own
matrix, 0.976). A state
of schema 69 or earlier keeps none of them, and no loader can replay the
rows it learned under the ridge. It loads as this build would continue
from its moments: `prior_rows` absent (the default, `d`), `ŝ` its states'
variances pooled by weight and `V` their total weight, as the seeding seeds
them; a factor form of schema 69, held under the ridge, is read back as its
co-moments, `σ·L Lᵀ` less the ridge it has reached, and taken up again from
them under the prior with `f` at its target `P₀ψ`; a co-moment state of
schema 68 or earlier at 13 features or more is taken up from its
co-moments the same way (where the twentieth exception took it up under
the ridge). From there it goes on under the prior: neither to the bit nor
within rounding of the old build's continuation, nor as this build's own
run from the same rows, whose prior acted from the seeding. Its
`weight_sum` goes on to the bit, and its other fields are numbers wherever
the old build's were. A state saved inside its warm-up holds no moments to
seed from: it loads with the prior at nothing, seeds it at its seeding, and
goes on to the bit of this build's run. `"tied"`, a model that does not
learn, and every other model continue to the bit, and re-save the current
fixture's bytes.
Measured on macOS arm64: over 4 and 20 features under `"diag"` and 12,
13, 20 and 32 under `"full"`, half-lives of 20 and 400 rows and none,
2,000 rows a run saved after 60 (in the warm-up) and after 600, at schema
68 and 69 (`a_state_before_schema_70_loads_under_the_prior_over_the_grid`,
`crates/rheon-core/src/hmm/tests_stabilized.rs`; 27 runs saved seeded, 18
of them in the factor form, and 27 in the warm-up), the converted `ŝ` is
the states' variances pooled by weight within 1e-13 and `V` their weight
to the bit, a factor form's matrix is `(W·C + P₀ψ)/(W + P₀)` within 1e-13
of its largest entry, each state's `σ` 1 and `f` its target; the
continuation keeps `weight_sum` to the bit and a number wherever the old
build had one, and a state saved inside the warm-up continues to the bit
of this build's run. The posteriors part from the old build's by up to the
whole probability, and the reported `state` differs on 17% of the rows
after the load: on these streams of three blobs the decaying ridge loses
a state that the prior keeps. A state re-saves bytes that load back the
same and continue to the bit. Measured by `scripts/compare_outputs.py`
against `6a594f88` (arm64, polars 2.0.0; the smoke cases, and eight cases
of 6,000 and 8,000 rows over 4 and 14 features, 2 and 3 groups, chunks of
700 and 900 rows, gaps, a shift, nulls, a save and load at half, holding
`hmm` under `"full"`, `"diag"`, `"tied"` and with `learn = False` beside
every other kind but `seqtest` and `rcov`): only `hmm` under `"full"` and
`"diag"` moved, in its posteriors, `state`, `loglik` and `coef`; its
`weight_sum`, `settled_frac` and `withheld_reason`, the `"tied"` and
not-learning `hmm`, and every other model moved 0 ulps. The current
fixtures `hmm_diag`, `hmm_full` and `hmm_full_narrow` of `rheon-core`
regenerated (their continuations are the prior's), `hmm` (`"tied"`) by
its configuration's `prior_rows` and its empty factor list alone (its
continuation to the bit), the new case `hmm_full_warming` (saved inside
its warm-up with `prior_rows = 6.5`) written; every other fixture of
both crates moved only its schema number, or, where a bank holds an
`hmm` spec, by its `prior_rows` and its model's empty factor list. The
kept `v69/` sets are the schema-69 build's; the kept `hmm_diag`,
`hmm_full` and `hmm_full_narrow` of `v65/` to `v69/` are held by
`UNDER_THE_PRIOR` (`crates/rheon-core/tests/state_fixtures.rs`): each
loads, re-saves bytes that load back the same and hold the prior, keeps
its frozen `weight_sum` to the bit and a number wherever the frozen
continuation has one. A released file of `hmm` (the release comparison's
workload holds one under `"full"`) is held the same way against its
release's continuation (`UNDER_THE_PRIOR` in `tests/test_released_state.py`).

A twenty-third, the user's (2026-11-20, review C1: "Accept exception 23";
the twenty-second is `hmm`'s stabilized forgetting, written on its own
branch): `sgd` and `pa` under `standardize` read each row in the stream's
own unit of weight, one row's `ŵ = Σw²/Σw` over the rows the scaler
learned until the switch (Kish's weight per row, held in `Warmup`'s two
sums, frozen with the count), where they read every row at weight 1. While
the scaler warms up a row is admitted to the moments at `ŵ`, and once the
fit is held at `min(ŵ, w)`, its own weight and at most one row's; and the
scaler's history keeps at least `ŵ·n/(n + 1)` of weight into a row before
the switch (`n` Kish's count) and `ŵ` after it, its decay taken as
`max(lam, min(1, floor/W))`. The layout is unchanged (the two sums were
already in the state, only counted) and there is no schema bump. On a
stream whose weights are all 1, `ŵ` is exactly 1 and the read is the old
build's, so a unit-weight state continues to the bit (where a later gap
leaves the history's decayed weight under one row, the floor binds and the
row is read as this build reads any stream there: the fix of the gap, a
change to the outputs the CHANGELOG declares, not of the state). A state
saved by an earlier build
whose rows were not all of weight 1 loads, re-saves the same bytes, and
continues by the new read from the old read's moments and fit, not to the
bit: at a half-life of 20 rows and weights of 0.5 to 1.5, its predictions,
residuals and coefficients move by a median of 2e-3 to 5e-3 relative from
the first row whose step is read at another weight, with no `weight_sum`,
`min_weight` gate or null moved. There is no fix of the weighted read
without it: the defect was in how every weighted row was read. The current
fixtures of `rheon-core` that hold a weighted `sgd` or `pa`, every `sgd_*`
and `pa*` case (15: `sgd`, `sgd_warming`, `sgd_huber`, `sgd_huber_mad`,
`sgd_huber_mad_anchored`, `sgd_huber_refit`, `sgd_huber_refit_done`,
`sgd_spread`, `sgd_unstable`, `sgd_resting`, `sgd_spread_adagrad`, `sgd_eps`,
`sgd_logistic`, `pa`, `pa_warming`), regenerated; every other fixture, and
the whole of `rheon-polars`'s, is byte for byte. The kept `v61/` to `v68/`
sets of those cases are held by `READ_ANEW`
(`crates/rheon-core/tests/state_fixtures.rs`): each re-saves bytes that load
back the same, and continues within a measured bound of its frozen
continuation (the largest move of any number after the save, measured
2026-11-20 on macOS arm64 over every kept set: 1.1e-4 to 1.9e-3 of
`1 + |x|` for a held fit, from the third row after the save, and 3.1e-2 and
8.6e-2 for `sgd_warming` and `pa_warming`, whose predictions read the
moments, from the first; `sgd_unstable`'s outputs did not move). The
kept `v69/` set of those cases, copied when the twenty-second exception
bumped the schema to 70, holds this read's bytes at schema 69 (C1 changed
no layout, and no release carried schema 69 before it), so it converts to
the current fixture's bytes exactly and continues to the bit. A
release's own files (`tests/test_released_state.py`) of the 14 `sgd` and
`pa` specs of its probe, all on weighted rows, are declared moved since
2.0.0 and held to the release's own continuation within `WITHIN`'s 0.06 of
`1 + |v|` (measured: 2.9e-3 to 2.1e-2 in predictions, residuals and
coefficients) and 0.25 for the two diagnosed specs (6.6e-2 and 8.0e-2, in a
Jarque-Bera statistic and a hit rate), every release from 1.0.0 to 2.0.0,
with no non-float field, null or withheld row moved; a 1.3.0 Huber `sgd`
state goes on within 3e-3 of 1.3.0's continuation (8.1e-4 measured).

A twenty-fourth, the user's (2026-11-21: "Accept exception 24"; hard
rule 9 for `audit`): an `audit` learns nothing from a row of weight 0.
Such a row's clock step is counted, as every row's is (until the
twenty-fifth, under which it is not), but its values
reach no count, moment, distinct-value counter, digest, run, lag or
pair, where they were counted like any other row's. The layout is
unchanged and there is no schema bump of its own (it landed beside
schema 71's checksum). An `audit` state of schema 61 to 70 keeps the
zero-weight values it already counted, which cannot be told apart from
the rest. It loads as it was and continues to the bit: an audit's one
output, `n_eff` (`weight_sum`), never took such a row's weight. From its
load it counts no zero-weight row. It re-saves bytes that load back the
same, which differ from the current fixture's in the columns' and pairs'
counts alone; its `n_eff`, clock, configuration and other fields are the
current fixture's. The current fixtures `audit`, `audit_exact` and
`audit_scaled` of `rheon-core` regenerated, because their streams hold
zero-weight rows before the save. The kept `v61/` to `v70/` sets of those
cases are held by `COUNTED_ZERO_WEIGHT` (`counted_zero_weight_rule`,
`crates/rheon-core/tests/state_fixtures.rs`): each loads, continues to
the bit, re-saves bytes that load back the same, matches the current
fixture outside its columns and pairs, and reads at least as many rows in
each column, more in one at least. A bank's `audit` refuses a `weight`
column, so every row it reads weighs 1 and no bank state, output or
`ModelBank.audit()` table moves. Measured by `scripts/compare_outputs.py`
against 2875e1f9 (arm64; the smoke cases, and two `audit` cases with
pairs beside a weighted `ewridge` on streams with zero-weight rows, one
saved and loaded at half): 0 ulps on every field, and the three audit
tables hash the same on both builds. No released file holds a weighted
`audit`, so `tests/test_released_state.py` meets none.

A twenty-fifth, the user's (2026-11-21: "539 exception approved"; hard
rule 9 as task 539 restates it, "the next row should decay as if they were
not present"): a row of weight 0 counts in no clock. The stream scores it as
`predict` scores a row and steps no model, window, diagnostic, held-row
buffer or notice wait on it, so the next row steps from the last row that
counted; it supersedes the twenty-first's holding of such a row under
`label_clock`, and the twenty-fourth's counting of its clock step in
`audit`. No bank layout changed and there is no schema bump. `hawkes` loses
its own `carry` and `seen`, which no released or pushed build wrote, and its
current fixtures were regenerated. A state saved by an earlier build after
rows of weight 0 holds what they did: its clock stands at the last such
row's clock (on a row clock, a row further on; its session that row's), its
models' memories decayed over their steps, every diagnostic aged over them,
under `embargo` and `label_clock` such rows held and waiting, and an
`audit`'s clock counted their steps. No loader can tell those steps from
the rest. It loads as it was and continues under the new rule, with no
loader: the next row steps from the clock the state holds, a held row of
weight 0 is released and replayed as the old build held it, and every row
of weight 0 after the load counts in nothing. So it continues neither to its
frozen continuation nor to a fresh run of this build. Measured on macOS
arm64 (`continuation.py` of the task's scratch, 2026-11-21): 20 kinds
weighted, 3% of the rows of weight 0 and the three rows before the save
among them, a gap past the cap before the save, three groups, chunks of
500, saved by a3554b27 at row 3,000 of 6,000 and continued by this build.
On a number clock, every fit field (predictions, residuals, intervals,
probabilities, distances, states) went on within 3.4e-15 of `1 + |x|` of
both the old build's continuation and this build's uninterrupted run;
`weight_sum` and `settled_frac` parted by up to 0.39 of `1 + |x|` from the
old continuation and 0.30 from the fresh run, on the rows after the load,
and the parting decays with the half-life; `hawkes`' intensities by 8.4e-2
of either. On the row clock the fits parted by 2.8e-3 to 9.1e-2 from the
old continuation and 1.6e-3 to 3.1e-2 from the fresh run (`quantile`'s
residual 0.57 and 0.31, `hawkes` 0.19 and 2.9e-2), the weights by 0.15 and
5.5e-2; `bocpd`, which steps on rows, by nothing; no null flipped anywhere.
The kept bank sets of `rheon-polars` whose frames hold rows of weight 0
(`bank`, `bank_gated`, `bank_label_clock` and `bank_conformal_auto`, `v61/`
to `v70/`) are held by `ZERO_WEIGHT_CLOCK`
(`crates/rheon-polars/tests/state_fixtures.rs`): each loads, re-saves bytes
that load back the same, and continues within the measured bound of its
frozen continuation, relative to `1 + |frozen|` over every number of every
frame, with no other cell moved: `bank` 3.77e-2 (`int_clock`'s `pred_y`),
`bank_gated` 1.67e-1, `bank_label_clock` 2.86e-3 for `v67/` and `v68/` and
1.64e-1 for `v69/` and `v70/`, `bank_conformal_auto` 2.86e-3 and 4.53e-2,
bounded at 0.04, 0.17, 0.17 and 0.05. The current fixtures `bank`,
`bank_gated`, `bank_label_clock` and `bank_conformal_auto` of
`rheon-polars` and `audit`, `audit_scaled`, `hawkes`, `hawkes_window` and
`hawkes_clock_window` of `rheon-core` regenerated. `rheon-core`'s kept
`audit` sets (`COUNTED_ZERO_WEIGHT`) match the current fixture outside their
columns, pairs and now their clock, which counted the steps of the rows of
weight 0 before the save, at least as many as the current one's. No bank's
`audit` takes a weight, so no bank state of one moves. A stream with no row
of weight 0 continues to the bit: every output of `scripts/compare_outputs.py`'s
unweighted cases moved 0 ulps against a3554b27, and a bank state saved
without one is the same bytes but for `hawkes`'.
Widened, the user's (2026-11-23: "Widen exception 25"; no new number): the
same change continued. After the review of 2026-11-23 (STRM-1), a row of
weight 0 under `embargo` or `label_clock` is scored as `predict` scores it
and releases no held row, where it released the rows its clock had seen
out into the live models. A kept state whose continued rows include such a
row goes on further from its frozen frame, and `ZERO_WEIGHT_CLOCK` is held
to the figures measured on macOS arm64 that day, each bound rounded up:
`bank` 3.77e-2 (0.04, unchanged); `bank_gated` 1.67e-1 and two other cells
of its frame (0.17, 2 cells, where no cell moved before);
`bank_label_clock` 4.11e-2 for `v67/` and `v68/` and 1.64e-1 for `v69/` and
`v70/` (0.17, unchanged); `bank_conformal_auto` 1.79e-2 for `v67/` and
`v68/` and 1.17e-1 for `v69/` and `v70/` (0.12, was 0.05). The schema-71
set, written by the build that counted such rows in no clock but released at
them, still loads and converts to the current schema's bytes exactly; its
frozen frames of those four kinds were rewritten to what its unchanged
state now continues to, and its state bytes are untouched. The current
fixtures of the four kinds were regenerated. The count in CLAUDE.md's rule 5
does not move.

A twenty-sixth, the user's (2026-11-22: "Switch, restarting the level",
asked whether a saved `deco` state of an earlier schema keeps the old form
of its level or switches to the new one; PLAN 551): a `deco` state of
schema 61 to 71 switches to the ratio level on load, its level restarted.
From schema 72 `deco`'s level `rho` is the ratio of the exponentially
weighted means of the row's numerator and denominator, `EW(A)/EW(V)` (or
their averaged DCC recursion, `N/D`, under `"linear"`), kept in the state's
`ratio`; a state of 71 or earlier kept `rho_bar` and `rho_bar_lo`, the
weighted mean of the row estimate `u` and what it leaves out, from which
neither mean can be had, and no `Σw²/(Σw)²` of the standardiser. What
continues: the configuration, the blocks and the standardiser (its weight,
means and variances) load as saved, so `u`, `weight_sum` and `settled_frac`
go on to the bit of the old build's continuation, and `loglik` is read
under the new level as soon as it has one. What restarts: the level. Every
value's `rho` is NaN, its weight 0, its means of `A`, `V` (and a pair's
second `V`) and `"linear"`'s `N` and `D` empty, and `rho_bar` is let go;
the standardiser's share `Σw²/(Σw)²`, which the warm-up reads, is taken as
1, one effective row, the cold side. The level then relearns from the next
rows under the same warm-up as a new model's (a row teaches it only once
the standardiser's Kish size `(Σw)²/Σw²` passes 5), and until it has a
value `rho` and `loglik` are null and `withheld_reason` reads
`below_warm_rows`. From the share of 1, the share falls below a fifth in
about 1.2 half-lives of rows at a steady rate (24 rows at a half-life of
20), where a state of this build that was warm carries on at once. So such
a state continues neither to its frozen continuation nor to a fresh run of
this build. The state re-saves in the current layout, bytes that load back
the same. No layout of any other model moved, and there is no schema bump
of its own (schema 72 was unreleased). The kept `deco` files of `v61/` to
`v71/` (`rheon-core`) are held by `RESTARTED_LEVEL`
(`restarted_level_rule`, `crates/rheon-core/tests/state_fixtures.rs`):
each loads, re-saves bytes that load back the same with the kept
configuration, blocks and standardiser, every `rho` NaN, every weight 0,
empty means and a share of 1, in the current fixture's layout key for key;
and continues with `weight_sum` and `u` to the bit of its frozen
continuation, and `rho` and `loglik` null until the level relearns and
numbers after, the relearning reached inside the 16 rows. `deco.rs`'s
`a_state_from_before_the_ratio_restarts_its_level` holds the restarted
model to this build's model with the same standardiser and its level
emptied by hand, to the bit, under both dynamics and with blocks. A
release's own `deco` file (`tests/test_released_state.py`,
`RESTARTED_LEVEL`) is declared moved since 2.0.0 and held, every release
from 1.0.0 to 2.0.0, to the release's own continuation in `u`,
`weight_sum` and `settled_frac` to the bit, `rho` and `loglik` null on a
run of first rows and numbers after it, and `withheld_reason`
`below_warm_rows` on that run and the release's value after. No bank
fixture of `rheon-polars` holds a `deco`. The current fixtures `deco`,
`deco_linear` and `deco_warming` of `rheon-core` are the ratio's.

A twenty-seventh, the user's (2026-11-22, PLAN 553: "Switch to the new
statistics", asked whether a state saved before keeps the papers'
statistics or switches; the twenty-sixth is `deco`'s, on its own branch):
`corrchange`'s `monitor` is the linear CUSUM `max_j |Σ_{t≤j} ξ_t|/(√T·D̂)`
against the Kolmogorov quantile less `0.5826/√T`, a pair's flag withheld
where the same CUSUM of `x̃² − ỹ²` passes it too, and its `sequential`
detector compares the monitored rows' correlation with the history's on
Fisher's scale, `((k − 3)/√(m − 3))·|atanh ρ̂_k − atanh ρ̂_h|·(1 − ρ̂_h²)/D̂`,
its critical value at `(K − 3)/(m − 3)`. No layout changed and there is no
schema bump: the state holds no number either old statistic computed (a
span's rows, a history's rows or its correlation and long-run deviation, the
monitored rows and their sums), so a state of schema 61 to 71 loads as it
was, re-saves the same bytes, and goes on under the new statistics from its
first row after the load. What it keeps of the old statistics is where they
flagged: `since_flag` counts from the last flag the old statistic made, and a
`sequential` cycle in progress began at the row after an old flag (or an old
period's end), so it monitors the rows of that cycle against that history
with the new detector, where this build from the same rows would be in
another cycle. The outputs from the load on are as this build computes them
from the state: `stat`, `crit`, `flag`, `since_change` and, after the next
flag, `since_flag`; under `monitor` a state goes on exactly as this build
from the same rows wherever the two statistics flagged alike before the
save. No loader is needed or could do more: the rows before an old flag are
not in the state. The kept sets `v61/` to `v71/` of `corrchange_monitor` and
`corrchange_sequential` are held by `NEW_STATISTICS`
(`crates/rheon-core/tests/state_fixtures.rs`): no span of the monitor's rows
flagged under either statistic before its save, so a kept `monitor` state
converts to the current fixture's bytes exactly and goes on to the current
fixture's frozen continuation to the bit; a kept `sequential` state (the old
detector flagged 8 learned rows before the save, the new one 19) saves bytes
that load back to the same and goes on with its frozen continuation's
`weight_sum` to the bit, its reports the new detector's over the old cycle.
The current fixtures `corrchange_monitor` and `corrchange_sequential`
regenerated (`corrchange_window` and `corrchange_permute_every` did not
move). A release's own file of `corrchange` (`tests/test_released_state.py`,
the probe's `monitor` over spans of 40 rows, every release from 1.0.0 to
2.0.0) is held by `NEW_STATISTICS` there: it goes on as this build goes on
from both halves, every field to the bit but `since_flag`; its release's own
continuation differs in `stat` from the first span closed after the load
(row 89: 0.704 against the release's 0.849).

A twenty-eighth, the user's (2026-11-23: "Accept exception 28"; Fable's
W13 review, A2, for `garch`; branch `w14-followups`): a `garch` state of
schema 71 saved within a start that had cleared its buffer goes on under the
current start rule, not to the current fixture's bytes. The start of schema
71 tried at one, two and four times `start_rows`, then let every row go and
buffered afresh; the start now keeps its rows after a try that does not
start, grows the buffer to each target's share of `max_state_bytes` and then
keeps the latest rows, with no count of tries. The rows let go are not in
the state, so no build reaches the current fixture's state from it, and no
loader could. Such a state loads as it was (its buffer a first one, `tried`
0, its next try at `start_rows`, at once where it holds them), re-saves the
same bytes, goes on with its frozen continuation's `weight_sum` to the bit,
and reports nothing wherever the frozen continuation does. No release wrote
such a state: `garch` is new since 2.0.0, whose schema was 67. The kept
sets `v71/` of `garch_egarch`, `garch_figarch`, `garch_skewt`,
`garch_started` and `garch_targeted` are held by `KEPT_START`
(`crates/rheon-core/tests/state_fixtures.rs`); `garch` and `garch_span`,
saved before a first try, convert to the current bytes exactly.

A moved readout, not an exception (the user, 2026-11-23: "Accept"; review
2026-11-23, STRM-3): `summary()["weight_sum_settled"]` now takes the rows'
mean weight over the rows that carry weight, the rows of weight 0 left out,
so a bank state with rows of weight 0 reports another value from the same
bytes. The kept schema-71 fixture `v71/bank_label_clock` loads, re-saves and
goes on to the bit as before; only its frozen frame of that one summary field
was updated, to what its state, loaded and continued, now reports
(16.398890461263203 where it froze 16.411711841536942), beside the current
set's regenerated `bank_label_clock`. Its state bytes are untouched, so the
count of exceptions in CLAUDE.md's rule 5 does not move.

A twenty-ninth, the user's (2026-11-23, review 2026-11-23's REG-18:
"Exception 29: start fresh", after the decision "Scales from every row"):
under `standardize=True`, `huber` and `quantile` read each feature's scale
from its moments over every row the target is learned on with a positive
weight, decayed as the model's own (`Robust::spread`), refreshed at each
row that moves the target's band (`Robust::spread_scale`), where they read
them from the band's Gram. The band holds only the rows near the fit under
the quantile loss, and a 0/1 feature constant on them had no variance
there, was dropped and held at 0 (the review's case read `[16.67, 0.29,
0.0]` where the unstandardized fit and statsmodels' `QuantReg` read `[0.0,
2.0, 20.0]`). A state of schema 71 or earlier holds no such moments, and
the rows before its save are not in it, so no loader can build them. It
loads with them empty and starts them at its first row after the load;
until they give a feature a scale (a usable variance over the rows since
the load, at least two rows apart), the feature's scale is the band's, as
it was, and a feature with neither is dropped, as it was. So its
continuation is neither the old build's nor this build's from the same
rows. No layout of any other model moved, and there is no schema bump of
its own (schema 72 was unreleased). The kept `huber*` and `quantile*`
files of `v61/` to `v71/` (`rheon-core`) are held by `started_fresh`
(`started_fresh_rule`, `crates/rheon-core/tests/state_fixtures.rs`): each
loads; re-saves bytes that load back the same, with every key the kept
state held, in the current fixture's layout key for key, each target's
moments empty under `standardize` (no weight, every moment 0) and its
scales none, and neither without it; and continues with `weight_sum` to the
bit of its frozen continuation, each prediction a number where the frozen
one is, and within `STARTED_FRESH_BOUND`, 2e-5 relative to the larger of
the frozen value and 1, of it (measured: at most 1.56e-5, `huber`'s fourth
row after the load in every kept set; 3,540 of 4,554 predictions moved,
every null kept). The kept bank files of `rheon-polars` that hold such a
model, `bank_diagnosed`, `bank_refit` and `bank_refit_64` of `v61/` to
`v71/`, are held by `STARTED_FRESH` there: each loads, saves bytes that load
back the same, and its frames go on to the bit of its frozen ones (the
fresh start moves no cell of them over their rows). The current fixtures
of every `huber*` and `quantile*` case and of those three banks were
regenerated, and `the_scales_from_every_row_are_written` holds the new form:
each standardized case's moments holding weight and its scales written,
neither in a case without `standardize`.

A thirtieth, the user's (2026-11-23: "Exception 30, full fix"; PLAN 578e,
review 2026-11-23 CLUST-3): the rows' EW mean weight kept by `micro` (its
`w_mean`, the unit a summary admits and `beta_mu` counts) and by the
conformal band (`Conformal::w_mean`, which scales its step) is taken at the
old mean's and the row's shares, `(R/R')·w̄ + (1/R')·w` with `R' = R + 1`,
where the Welford step `w̄ + (w − w̄)/R'` was. The Welford step cancels
where a heavy mean meets a light row it has all but forgotten: after a row
of weight `1e16`, a gap of 60 half-lives and a row of weight 1, `micro`'s
mean read 0 and a summary admitted a point `1.4e6` away at `eps = 1`; at a
share of `2^-30` it read `8e-8` off; and the band's read 0 after total
forgetting. A row at the mean leaves it to the bit, so a stream of constant
weights moves nothing; a stream of uneven weights moves the mean weight in
its last bits. No layout changes. A state saved before the change holds the
old step's bits: it loads, re-saves bytes that load back the same, and goes
on by the new step. The kept sets are held to bounds, not to the bit:
`v61/` to `v71/` `micro` (`crates/rheon-core/tests/state_fixtures.rs`,
`MOVED`, 1e-14 of `1 + |value|`; `w_mean` moved by one ulp, `2.2e-16`
relative, measured 2026-11-23), and `v71/` `bank_conformal_auto` and
`bank_label_clock` (`crates/rheon-polars/tests/state_fixtures.rs`,
`MEAN_WEIGHT_MOVED`, every frame within `TOL`, 1e-12 relative). The
current fixtures `micro`, `bank_conformal_auto` and `bank_label_clock`
regenerated.

A thirty-first, the user's (2026-11-23: the seed and its decay, with the
fallback form; PLAN 578e, review 2026-11-23 DIAG-1): under a horizon, the
breaks' long-run variance (`cusum_*`, and `break_wald_*` through the
residuals' long-run factor) and a quantile fit's coverage Wald
(`calibration_wald_*`) take the null's lag 0 (`Σ ω²` of the terms, or `q
(1 − q) Σ ω²` of the indicators) wherever that leaves the variance above 0,
and the terms' own lag 0 (`G1 = Σ (ω t)²`, Newey and West's, which
Bartlett's weights keep at or above 0) only where it does not. Before,
such a row read `None`. Where the null's form is above 0 every number is
the old one, to the bit. Measured on simulated nulls and shifts, size and
power are the null form's: run-once size 4.6%, 6.3% and 6.6% at horizons
of 1, 3 and 5, and the same rows to a flag after a shift of 1, 3, 10 and
1000 standard deviations. The empirical lag 0 alone would have held the
size (4.3%, 5.8%, 6.7%) and lost power: 197 rows to flag a 1000-sd break
where the null's form flags it on its row. The new sums, `Breaks::g1`,
`Breaks::gz` (a quantile fit's residuals) and `Coverage::g`, are kept on
every row under a horizon, written only there, and absent from a state
saved before the change. Such a state loads, reads the null's lag 0 in
their place until its next row, and on that row starts each at the
null's value, from which it decays as `Σ ω²` does and takes each row's own
square, so the seed's share fades with the horizon's weight. Its
continuation reads every number the old build read where that was one, to
the bit; where the old build read `None`, it reads a finite number, from
the seed and the rows after it, not the current fixture's. The kept sets
`v61/` to `v71/` `bank_diagnosed` are held to that
(`crates/rheon-polars/tests/state_fixtures.rs`, `seeded_lag0` and
`fallback_cells`): each saves bytes that load back the same, every field
but `cusum_*`, `break_wald_*` and `calibration_wald_*` goes on to its frozen
frames to the bit, and those three go on to the bit wherever the frozen
value is a number and to a finite number where it is `None`. The current
fixture `bank_diagnosed` regenerated, and freezes the three sums.

A thirty-second, the user's (2026-11-24: "No concern for continuing
differently here"; PLAN 578h, review 2026-11-23 COV-3): a window's
precision prior is the prior's weight in sum form over the window's
weight, `s·W/W_R`, where it was the whole history's share `s` read against
the window's co-moments. The prior is one row at the stream's start that
decays as the rows do, and the window lets go of rows, not of it: with no
decay this is a fresh accumulator's scale on the window's rows, and a
window nothing has left reads the live accumulator as before. It moves
every windowed `ew_class`'s class probabilities and every windowed
`ew_cov`'s distance and partial correlations once a row has left the
window (the `ew_class_windowed` golden by up to `3.5e-4` relative). No
layout changed, so a kept state converts to the current fixture's bytes
exactly, and goes on with the window's ridge: its frozen continuation, read
with the old ridge, parts from it (by up to `1e-3` of a probability over 16
rows). The kept sets `v61/` to `v71/` `ew_class_window` are held to that
(`crates/rheon-core/tests/state_fixtures.rs`, `WINDOW_RIDGE`): each
converts to the current fixture's bytes exactly and goes on as the current
fixture does, every output to the bit (the rings of 61 to 64, which carry
no running products, within the fixtures' tolerance after the first row,
as for every case).
Under it too (PLAN 584, review M11-1, decided by the coordinator under
the user's direction to adopt the review's first-principles fixes): the
window's prior is one unit row at the window's start, its weight in sum
form the decay since the cut, `f`, so the scale is `f / W_R`; `s·W / W_R`
kept the stream's own decay and first weight, and under a half-life the
window's ridge tended to 0 as the stream ran (1.00 where a model of the
window's rows reads 0.46, at a half-life of 50 after 400 rows). It moves
the same outputs under decay (the `ew_class_windowed` golden from 1.00 to
2e-6 on one class's probability), changes no layout, and the kept
`ew_class_window` sets go on as the current fixture does, as above.
Then (PLAN 584, integration, the coordinator's ruling on M11-1): the unit
row broke weight-scale invariance, a library contract, so a window's prior
is its first learned row (each class's own, under `ew_class`) at that
row's weight, decayed as the rows are, what a fresh model fed the
window's rows reads. Each windowed `ew_cov` and `ew_class` keeps, beside
its snapshots, a record of the first learned row after each
(`FirstRows`: the snapshot's row count, the row's weight and the decay
product at it, 32 bytes a class a snapshot). The current fixtures
regenerated. A state saved without the record (every kept set) is the
forty-third exception's, not this one's.

A thirty-third, the user's (2026-11-24: "No concern for continuing
differently here"; PLAN 578h, review 2026-11-23 COV-5): `rcov`'s kernel
estimate holds a stretch's leading jittered return until the stretch has
`2m` returns, and a stretch of `2m − 1` returns closes with its one
jittered return, `mean(X_m..X_{2m−1}) − mean(X_0..X_{m−1})`, where its lead
alone was emitted at its `m`-th return; a shorter one has none. The lead
could not be taken back once emitted, so a short stretch read otherwise
backwards. It moves the estimate of a group with stretches shorter than
`2m` (cut short by a break), and `n` with it. A kept state saved inside a
stretch past its lead and short of `2m` returns has emitted that lead,
which this build would emit again: it loads with that stretch closed as it
stands, as a break closes one, and the next return starts another. No
kept set holds such a state (`v61/` to `v71/` `rcov` were saved after 40
returns of one stretch): each converts to the current fixture's bytes
exactly and goes on to its frozen continuation to the bit.

A thirty-fourth, the user's (2026-11-24: "No concern for continuing
differently here"; review 2026-11-23, CWIN-3): a mean over a window is the
running mean less a snapshot's, and is now formed centred, `m + r·(m −
m_old)` with `r = f·w_old / w`, where `(w_now·m − f·w_old·m_old) / w` was
(`truncated_mean` and `truncated_scalar`, `crates/rheon-core/src/window.rs`).
The old form rounds as the level does: at a level of `1e8` a window holding
1% of the weight read 1.5e-7 off the exact value of its doubles, and at
`1e305` with a weight of `1e5` it overflowed to NaN. Against exact
rationals (Python's `fractions`) over 180,000 draws in 90 cells, the
centred form's largest and median error are at or under the old form's in
every cell, and it is exact where the two means are equal or nothing is
subtracted. No layout changes and no state's bytes move: every core
fixture, current and kept, loads, continues and converts as before. What
moves is a read: the bank fixture's `spread_window` spec reads `sigma_y`
one ulp apart on the first row after a load (`0.06739974994500426` where
it froze `0.06739974994500428`). The current `bank` fixture regenerated
(on macOS). The kept `bank` fixtures of schema 71 and earlier are held by
`moved_by_the_centred_mean` and `CENTRED_MEAN`
(`crates/rheon-polars/tests/state_fixtures.rs`): each loads, converts to
the current fixture's bytes exactly, and goes on to its frozen frames to
the bit in every field but `spread_window.sigma_y`, which is held within
1e-15 of `1 + |frozen|` (one ulp of the measured value is 1.4e-17 of it).
Only `v71/bank` holds a value that moved.

A thirty-fifth, the user's (2026-11-24: "No concern for continuing
differently here"; review 2026-11-23, KAL-6 claim (2)): under
`standardize`, `kalman`'s floor on the moments' history, which reads the
history at no less than the row's own weight on a row more than a
half-life after the moments last moved, reads the moments' own gap: the
clock since the last row of weight above 0. It read the clock since a
target was last observed, which runs on across rows that observe no target
although such rows move the moments, so the floor opened on 16 of 20 such
rows at a half-life of 5, and bound where such a row weighed more than the
history's decayed weight. The gap is kept in the state as `moments_gap`
(schema 72, unreleased, no bump), written last, after the covariance form,
and only where it is not the clock since a target was observed, so a
state whose last row of weight above 0 observed a target keeps its bytes.
A state of schema 71 or earlier holds no gap, and the rows before its save
are not in it, so no loader can know it: it reads the clock since a target
was observed, today's reading, until its next row of weight above 0. Where
the last such row before its save observed no target, that is not the gap
this build keeps from the same rows, so its continuation is not this
build's. The case `kalman_noise_units` is saved after three rows with no
target (its clock since a target 2, the moments' gap 0); its kept sets
`v64/` to `v71/` are held by `MOMENTS_GAP`
(`crates/rheon-core/tests/state_fixtures.rs`): each loads, continues to its
frozen continuation to the bit, and saves bytes that load back the same; it
is not held to the current fixture's bytes. The current fixture
`kalman_noise_units` regenerated (on macOS), and freezes `moments_gap`;
every other `kalman` case, current and kept, converts to the current
bytes exactly.

A thirty-sixth, the user's (2026-11-24: "Drop the v71 glm states"; PLAN
581, GLM-4), a removal: the kept schema-71 fixtures `v71/glm_cap` and
`v71/glm_refit_done` (`rheon-core`) are deleted, and `KEPT_COUNTS` holds
`v71/` at 102 of the 104 it was copied with. The log link's target guard
now scales an upward step that would carry a row's `η` past its own `ln
y`, and it fires on rows of both cases' generating streams (`glm_cap`: no
refit, a cap of 1; `glm_refit_done`: after its refit), so the current
fixtures of both were regenerated and their kept schema-71 states no
longer convert to the current bytes: they hold the old step's arithmetic,
which no build reaches from the same rows. No release wrote such a state:
`glm` is new since 2.0.0, whose schema was 67. `v71/glm_refit` (the refit
still waiting, where the guard does not apply) is kept and converts to the
current bytes exactly. No layout moved, and there is no schema bump.

A thirty-seventh, the user's (2026-11-29, accepting review item 2b (i): "return a finished refit's reservation";
PLAN 584-tr): under a spec whose groups' models cannot start over, a refit that has run returns its group's
reservation against `refit_budget` on the row it runs, and a new group is admitted against the reservations held
at its first row. A bank state of schema 71 or earlier held every reservation its bank ever made; it loads with
the reservations of its refits still waiting, read off its groups, and a group first seen after the load is
admitted by the new rule. The kept `bank_refit` and `bank_refit_64` of `v64/` to `v71/` convert to the current
bytes exactly, and continue to their frozen continuation to the bit but in the rows of group `e` (new after the
load, from row 72), whose summary row now counts its refit not given up (`a`'s refit has run and returned its
room before `e` arrives), held to the current fixture's numbers by `NEW_AFTER_LOAD` (`crates/rheon-polars/tests/state_fixtures.rs`),
as `e`'s `fit_predict` rows already were for v64. The current fixtures `bank_refit`, `bank_refit_64` (the
reservations of the refits that ran before the save are returned) and `bank_regression_variants` (every refit ran before the save, so no
reservation is held and the field is not written) regenerated (on macOS). No layout moved; the field's meaning
did, from schema 72 (rheon-core's SCHEMA_VERSION note).

A thirty-eighth, the user's (2026-12-01, granting it; PLAN 584, review
M7-6): `lasso`'s floor reads the fit's Kish size, `(Σw)²/Σw²`, where it
read the count of rows ever learned, so the selection scores a target, and
its first solve falls, once the Gram's Kish size reaches a row per
coefficient; under a decay that is a row or two later than the count. No
layout changed. A kept state is past its first solve, so it loads as it
was and continues to the bit of its frozen continuation, and saves bytes
that load back the same. The current fixture's state, run from the same
rows by this build, scored and solved those first rows otherwise, so a
kept state no longer re-saves to the current fixture's bytes, and no
loader can make it: the rows that would decide the first solve anew are
not in it. The kept `lasso_floor` and `lasso_first_period` of `v64/` to
`v71/` (`rheon-core`; 2.0.0 wrote schema 67) are held to that by
`KISH_FLOOR` (`crates/rheon-core/tests/state_fixtures.rs`). The current
fixtures of both regenerated (on macOS). There is no schema bump: 72 is
unreleased.

A thirty-ninth, the user's (2026-12-01, granting it on the thirty-sixth's
grounds; PLAN 584, review M8): the kept schema-71 fixtures `v71/glm_refit`
and `v71/expectile`, `v71/expectile_clock_window`, `v71/expectile_refit`,
`v71/expectile_refit_done` and `v71/expectile_window` (`rheon-core`) are
deleted, and `KEPT_COUNTS` holds `v71/` at 96. `glm`'s penalty now reads
each feature's mean square (a new field, `x_square`) and spares the
intercept, its score is formed in closed form, and `expectile`'s one pass
keeps centred moments where it kept raw ones, its penalty in each
feature's spread: a schema-71 state of either holds arithmetic no build
reaches from the same rows, and `glm`'s lacks the new field. No release
wrote such a state: both models are new since 2.0.0, whose schema was 67.
The current fixtures of both regenerated (on macOS), and `glm_adaptive`
and `expectile_adaptive` freeze the adaptive refit between two checks;
`glm`'s regenerated again for its fit re-solved at each row's penalty
(B1b). There is no schema bump: 72 is unreleased.

A fortieth, the user's (2026-12-01, granting it as proposed; PLAN 584, reviews M18 and M22): three bank diagnostics a
review 584 fix moved keep, in a state of schema 71 or earlier, the form that state was written under, by a loader flag
that such a state reads as off. The residual autocorrelation's lagged leg now keeps its own mean (`EwAutoCorr`'s
`pair_means`, M22-2); Ljung and Box's statistic and RESET's now read about origins that move to where the residuals and
predictions settle (`origins`, M22-2); the coverage test's long-run variance is read in its ratio form (`Coverage`'s
`ratio`, M18-3). A kept state holds the old form's sums for the rows before its save, which no loader can turn into the
new form's, so it goes on under the old form: its frames continue to its frozen frames to the bit, and the state it
saves after them, flags off, is held to loading back the same bytes, not to the current fixture's. The kept
`bank_autocorr` (`v63/` to `v71/`), `bank_gated` (`v64/` to `v71/`) and `bank_drift_kinds` (`v71/`; a kept ADWIN also
keeps the range it was built at) are held by `OLD_FORM_KEPT` (`crates/rheon-polars/tests/state_fixtures.rs`). A state
written by this build sets the flags and reads the new forms from its first row. The current fixtures of all three
regenerated (on macOS). No layout moved for an old state, and there is no schema bump: 72 is
unreleased.

A forty-first, the user's (2026-12-02, granting it; PLAN 584, review P7-4):
a `lasso` state keeps, from schema 72, its count of coordinate descents,
`solve_attempts`, the trials `solve_failures` is drawn from, so a failure
rate can be read off the state. A state of schema 71 or earlier holds no
such count, and the descents before its save are not in it, so no loader
can know it: it loads with the count at 0 and counts from the load. Its
continuation is to the bit of its frozen continuation, and it converts to
the current fixture's state but for that count, which the current state
holds from its first row. The kept `lasso`, `lasso_first_period`,
`lasso_floor`, `lasso_positive` and `lasso_window` of `v61/` to `v71/`
(those that exist in each set; `rheon-core`) are held to that by
`ATTEMPTS_FROM_LOAD` and `without_attempts`
(`crates/rheon-core/tests/state_fixtures.rs`). The current fixtures freeze
the count. There is no schema bump: 72 is unreleased.

A forty-second, the user's (2026-12-02, granting it; PLAN 584, review
P4a-11 as revised by X1-3), a widening of the twenty-fifth: under
`label_clock`, a late label's row is dated by its arrival. A row older than
the newest row learned weighs `λ^age` relative to that newest row, and a
scored row's step is its distance from the newest row learned, where the
row's own label time was read; equal delays still give `embargo`'s numbers.
A kept bank state of the two label kinds was written under the old dating,
and the rows before its save are not in it, so it continues by the new rule
from what it holds: held, as the twenty-fifth's are, to saving bytes that
load back the same and to its frozen frames within a bound, not to the bit
(`crates/rheon-polars/tests/state_fixtures.rs`, `ZERO_WEIGHT_CLOCK` and
`LATE_LABEL_DATED`). The bounds, measured on macOS arm64 on 2026-12-01 and
rounded up: `bank_label_clock` 0.21 (1.21e-1 for `v67/` and `v68/`, 2.08e-1
for `v69/` to `v71/`), `bank_conformal_auto` 0.19 (1.88e-1 for `v67/` to
`v71/`, and 5 other cells of `waiting`). The schema-71 sets, which converted
to the current bytes under the twenty-fifth, are held by the bound too. The
current fixtures of both regenerated.

A forty-third, the user's (2026-12-02: its own number, not part of the
thirty-second; PLAN 584, the coordinator's ruling on review M11-1): a
windowed `ew_cov` or `ew_class` now reads its precision prior as its first
learned row in the window at that row's weight, decayed as the rows are,
from a record kept beside each snapshot (`FirstRows`; the thirty-second's
last paragraph). A state of schema 71 or earlier holds no such record, and
the rows before its save are not in it, so no loader can build one: it
reads the one unit row at the window's start it was saved under, until its
window's edge is a snapshot taken after the load. It loads, saves bytes
that load back the same, and converts to the current fixture's bytes but
for the record (`without_firsts`). The kept `ew_cov_window` of `v61/` to
`v71/` goes on to its frozen continuation to the bit (`NO_FIRSTS_RECORD`);
the kept `ew_class_window` of the same sets goes on as the current fixture
does with its record taken out, every output to the bit (`WINDOW_RIDGE`;
`crates/rheon-core/tests/state_fixtures.rs`). Its continuation is so not
what this build reaches from the same rows with a record, which reads the
first row's weight in place of the unit row's.

A forty-fourth, the user's (2026-12-02, granting it; PLAN 584, CC1: reviews
M16-5 and M22-3; hard rule 8): under a window of clock units, a model's
read, its reported weight and every floor it is held to are those of the
window at the row's own stamp, the rows that have left by then out.
`hawkes` and `expectile` reported and gated on the window before the rows
that left at the row; `realized` and `power_variation` read the window as
the row before left it. No layout changed, so a kept state converts to the
current fixture's bytes exactly; its frozen continuation, read the old way,
is not what it is held to: it goes on as the current fixture does, every
output to the bit (`WINDOW_AT_STAMP`,
`crates/rheon-core/tests/state_fixtures.rs`). Of the four cases only
`v71/hawkes_clock_window` is kept: `v71/expectile_clock_window` went under
the thirty-ninth, and the other two cases are new since schema 71. There
is no schema bump: 72 is unreleased.

A forty-fifth, the user's (2026-12-05, granting it; PLAN 626, review
2026-12-05 IMP-01; hard rule 2): under a column `coef_prior` beside
`embargo`, `label_clock` or a formula target, a row held for its label
keeps its own row's prior after its features and is learned with it at its
release (schema 73), where 2.1.0 (schema 72) kept none and learned a
released row with the releasing row's value, before that row was scored.
A 72 state holding such rows loads with each held row given no prior (NaN,
what a null in the column gives): its own value was never saved, and the
releasing row's is the leak. `v72/bank_held_prior` is the file rheon 2.1.0
itself wrote (from a detached checkout of v2.1.0, with this build's
generator of the case), an embargo, a `label_clock` and a formula target
each holding rows with a prior. It is held to loading through the 72
loader, to each held row keeping its features alone and being given NaN,
to going on to the bit as the same state written at 73 with those NaN
priors does (the bytes it saves at once and every frame of its
continuation), and to saving bytes that load back the same. It is not
held to its own frozen frames, which 2.1.0 wrote by learning each released
row with the releasing row's prior, nor to the current fixture's bytes,
whose rows before the save were learned with their own
(`held_prior::kept_rows_given_no_prior`,
`crates/rheon-polars/tests/state_fixtures.rs`). Every other kept case of
schema 72 converts to the current bytes exactly.
PLAN 794 (2026-12-22) added `v72/bank_stale_prior`, 2.1.0's own file of
the case whose label time differs by row, held as `bank_held_prior` is. Its
frames part from 2.1.0's frozen ones by up to 0.24 of `1 + |v|` in
`pred_*` and 0.65 in `resid_*` (macOS arm64).

A forty-sixth, the user's (2026-12-05, granting it, on U3, "switch": each
old state continues under the new definition, seeded to reproduce its
numbers at the switch; PLAN 633, review 2026-12-05 THY-10): under
`calibrated_noise`, `kalman` keeps the rows' EW count `wr` beside the
instants' `wn` from schema 73, so a readout of one row reads one row's
noise. A state of schema 72 holds no `wr` and loads with it seeded from
`wn`, which reproduces 2.1.0's readouts at the load; the rows' count takes
over as the rows decay in, and every other field goes on to the bit. Where
a kept state's rows put two at one instant, the current fixture's `wr`
counts them both and the seeded one does not: `v72/kalman_smooth_break`
(its first case row shares the instant of the last row its build steps)
loads, saves bytes that load back the same, converts to the current
fixture's bytes but for `wr` (`without_rows_count`), holds `wr = wn`, and
goes on to its frozen continuation to the bit, since it emits no forecast
(`ROWS_COUNT_FROM_LOAD`, `crates/rheon-core/tests/state_fixtures.rs`). Every
other kept case has one row an instant and converts exactly. Schema 73,
shared with the forty-fifth: no release wrote a 73 state.
The same switch moves the released states' check (`tests/test_released_state.py`,
`READ_AT_THE_ROW`): a row's `error_inflation` reads its own weight, and the
probe's rows are weighted, so `full_kalman`'s file of 2.1.0 (the release
that wrote `calibrated_noise`) goes on with `error_inflation_*` equal to
this build's own continuation to the bit, its filter state being the
release's; the diagnostics that fold a row's recursive residual
(`INFLATION_FOLDED`: `studentized`, `cusum`, `cusum_sq`, `skew`,
`kurtosis`, `jarque_bera`, `influence`) go on from sums the release's
inflation made, neither the release's nor this build's own, and are held to
nothing but being there (measured 2026-12-05: up to 0.12 of `1 + |v|` from
either, one row of `cusum_sq_y` a number where the release's is NaN); every
other field goes on as the release's to the bit. A file of an earlier
release has no `calibrated_noise`, reads its readouts at a weight of 1 as
it did, and is not touched.

A forty-seventh, the user's (2026-12-05, granting it as proposed; PLAN 622,
on U3, "switch"): from schema 73 a fit's robust sandwich (`emit_robust_se`)
folds every row the fit learns into its bread, and its meat, folded from
readiness as before, is read times `S_all / S_ready`, the squared weights
`Σ ω²` of the bread's rows over the meat's (and over the `hc2` meat's for
`hc2`), which it keeps as `cover`. A state of schema 72 or earlier kept a
bread of the meat's rows alone, from readiness, and no such sums; the rows
before its save are gone, so no loader can build the bread this build
reaches from the same stream. It loads with `S_all = S_ready = 0` (and the
`hc2` sum 0), read as a scale of 1, so its standard errors at the load are
the ones it was saved with; from the load its bread folds every learned
row and the sums count the rows learned since. While every such row folds
into both bread and meat, the two sums are equal and the scale exactly 1;
a row the bread alone takes after the load (a learned row with no residual)
moves the scale by the post-load rows' share alone, the loaded rows counting
equally in both, until they decay out. A meat with no row beside a bread
with some reads no covariance (no member is written before readiness). The
kept `v72/bank_robust_se_types` loads, saves bytes that load back the same,
converts to the current fixture's bytes but for its robust sandwiches and
the robust standard errors its last row keeps (`without_robust_sandwich`),
and goes on to its frozen continuation to the bit (`COVER_SEEDED`,
`crates/rheon-polars/tests/state_fixtures.rs`); `bank_diagnosed`, the other
kept kind with a robust sandwich, holds a window and so is held to no
current bytes, and goes on to the bit as well. The released files of 2.1.0
and earlier with a robust sandwich (`full_ewridge`, `full_rls`) are moved
specs of the release (`DECLARED`, `tests/test_released_state.py`): they go
on as the release's own continuation does, to the bit, not as this build's
own, whose bread holds the rows before the release's readiness. The current
fixtures were regenerated, and `bank_robust_se_warming`, a bank saved before
readiness with a bread and no meat, is new at 73. Schema 73, shared with the
forty-fifth and forty-sixth: no release wrote a 73 state.
Widened by the user on 2026-12-23 to a bank 2.1.0 saved before readiness:
PLAN 794 added `v72/bank_robust_se_warming`, 2.1.0's own file of it. 2.1.0 gave its standard errors from a
bread of the meat's rows alone; this build's bread folds every row from the
load, so it gives them at the rows its own continuation does, earlier than
2.1.0 did (counting the continuation's rows from 0: from row 15 against 18
for `rls` and `ewridge`, 14 against 28 for `quantile`, 15 against 17 for
`huber`), and up to 0.51 of `1 + |v|` from 2.1.0's values.
Each `se_coef_*` is held to this
build's own continuation: the nulls in the same rows, the values within
0.018 (`warm_rls`, `warm_ew`; measured 1.61e-2 and 1.59e-2), 0.089
(`warm_quantile`; 8.02e-2) and 0.0145 (`warm_huber`; 1.30e-2) of
`1 + |own|`. Its `quantile` fit's other fields move under the ninety-third
exception (`pred_*` 7.8e-3, `resid_*` 1.07e-2, `coef` 7.4e-3 of
`1 + |frozen|`, each held to that plus about a tenth); every other field
goes on as before (`robust_cover::own_standard_errors`; macOS arm64).

A forty-eighth, the user's (2026-12-06, granting it; PLAN 644, review
2026-12-05 THY-09 (b)): a `dist_fit` fit of the normal inverse Gaussian reads its
expected information in the fit's coordinates node by node, each
quadrature node's scores taken to those coordinates before their outer
product, so it is positive semi-definite by construction, with no switch
between forms; it was `Jᵀ I(θ) J` formed after the quadrature, whose
rounding toward the normal at a large skew left a direction of negative
curvature (`−2.6·10⁻¹²` of the largest eigenvalue) that the trusted-share
statistic could read as converged. It is the same information in another
rounding, so every fit moves by its last digits. What is relaxed: the
fixtures `dist_fit_nig_heavy` and `dist_fit_nig_buffering` (2.1.0's,
schema 72, kept as committed) are not what this build writes to the bit;
the state this build writes after each case's rows is held within
`2.5·10⁻⁷` of the fixture's, each double relative to its frozen twin,
the frozen state still loads, saves its bytes again and goes on to its
frozen continuation to the bit (`PER_NODE_INFORMATION`, `PER_NODE_STATE`,
`the_per_node_information_states_hold_their_bound` and
`the_committed_fixtures_are_what_this_build_writes`,
`crates/rheon-core/tests/state_fixtures.rs`; a regeneration leaves the two
files as they are while they hold). The bound, measured on macOS arm64 on
2026-12-06 and rounded up: 2.2e-7 relative on `dist_fit_nig_heavy`'s
doubles (an entry of the information near 0; the fit's parameters move by
about 1e-9) and 8.1e-14 on `dist_fit_nig_buffering`'s. The outputs move
by about 4e-9 relative (5.5e-9 the most on the golden stream). No layout
changed and there is no schema bump. Every other fixture stays to the bit.

A forty-ninth, the user's (2026-12-06, granting it, on option (b), "keep
the old count for old states"; PLAN 651, review 2026-12-05 THY-25 (2)):
from schema 73 a `quantile` fit's warm-up reads Kish's size of its rows,
`(Σ λᵃ ω)²/Σ λᵃ ω²`, from `wsq`, each target's squared raw weights decayed
as its count of rows `nobs` is, where it read that count; at unit weights,
and at weights of 0 and 1, the two are the same numbers to the bit. A
quantile state of schema 72 or earlier holds no squares and its rows are
gone, so no loader can give it the squares this build reaches from the same
stream. It loads with `wsq` empty and goes on under the rule it was saved
under, its warm-up reading `nobs`, exactly as its release continues it,
until a reset rebuilds the model; it saves `wsq` empty, which loads back
the same. On weighted rows the current fixture's fit, whose warm-up read
Kish's size from the first row, is another state: the kept
`v72/quantile`, `quantile_mad`, `quantile_refit`, `quantile_refit_done`
and `quantile_refit_span` (`rheon-core`) and
`v72/bank_calibration_clock_embargo` (`rheon-polars`) load, continue to
their frozen continuations to the bit, and save bytes that load back the
same, but do not save the current fixtures' bytes (`SQUARES_FROM_LOAD`,
`crates/rheon-core/tests/state_fixtures.rs`; `quantile_count_kept`,
`crates/rheon-polars/tests/state_fixtures.rs`). `v72/bank_robust_se_types`,
already held under the forty-seventh to the current bytes but for its
robust sandwiches, is held to them but for its quantile's squared weights
too (`robust_cover`), the rest of its state converting exactly.
`v72/bank_diagnosed` holds a window and is held to no current bytes. The
released files of 2.1.0 of `quantile` and `full_quantile`, whose probe rows
are weighted, are moved specs of the release (`DECLARED`,
`tests/test_released_state.py`): they go on as the release's own
continuation does, to the bit, not as this build's own. Huber reads no
count and keeps no squares; every kept `huber` case converts exactly.
Schema 73, shared with the forty-fifth to forty-seventh: no release wrote
a 73 state.

A fiftieth, the user's (2026-12-06, granting it, on U3, "switch, seeded";
PLAN 678, found in 636): from schema 73 `expectile`'s one pass under a
ridge reads each slope's penalty, `r (W/S)` times its feature's spread,
from the spread at the rows' raw weights, which each target keeps beside
its sums (`raw_moments`: each feature's mean and spread beside an
intercept, its mean square without one, by Welford's recursion at `w/W`),
where 2.1.0 (schema 72) read the spread at the sides' weights `w a` its
sums hold. The refit and the batch definition read the raw weights, so one
row after a refit the old one pass stood up to 0.74 of the batch fit's
sampling error from it at a ridge of 0.3; the new one is the penalized fit
of every row at the sides it holds them on. At `τ = 1/2`, and at a ridge of
0, the two read the same numbers, and a state at either, or under a window
(which keeps no sums), keeps no moments and converts exactly. A state of
schema 72 under a ridge at another level holds no raw moments, and its rows
are gone: it loads with them seeded from its sums -- each feature's
side-weighted mean and spread, or its mean square -- so its penalty and its
fit at the load are the ones it was saved with; the rows it learns after
come in at their raw weights, and a refit that has not run rebuilds the
moments from its rows. Its rows before the save were fitted under the old
penalty, so it is not the state this build reaches from the same rows. The
kept `v72/expectile`, `expectile_adaptive`, `expectile_refit`,
`expectile_refit_clock` and `expectile_refit_done` (`rheon-core`, ridge
1e-6 at `τ = 0.8`) are held to loading, to their moments being their sums'
(and every other field the kept state's), to saving bytes that load back
the same, and to going on within 1e-5 of `1 + |pred|` of their frozen
continuations, `weight_sum` to the bit (measured 2026-12-06 on macOS arm64:
3.7e-6 at most; `MOMENTS_SEEDED`, `crates/rheon-core/tests/state_fixtures.rs`).
`v72/bank_refit_span` (`rheon-polars`, its `expectile` spec) is held to
loading, to its expectile's moments being its sums', to saving bytes that
load back the same, and to its `expectile` spec's predictions, residuals and
coefficients within 5e-5 of `1 + |frozen|` of its frozen frames (2.1e-5 at
most, a coefficient; the predictions under 1e-5), every other field and
spec to the bit (`moments_seeded`, `crates/rheon-polars/tests/state_fixtures.rs`).
The released files of 2.1.0 of `expectile`, `expectile_refit_span` and
`full_expectile` (`tests/test_released_state.py`; the last two the user's,
2026-12-06, widening this exception to them) are moved specs of the release
(`DECLARED`): each goes on from its seeded moments within a bound of
`1 + |v|` of the release's own continuation (`WITHIN`), not to the bit and
not as this build's own: `expectile` and `expectile_refit_span` within 1e-5
(2.4e-6 at most measured, in `resid_y`), `full_expectile` within 2e-4 (6.1e-5
measured, in `abs_resid_q0.1_y` on two rows; its predictions 3.1e-6, its
diagnostics 1.5e-5).
`v72/expectile_window` and `v72/expectile_clock_window` convert exactly. The
current fixtures were regenerated, and `expectile_ridge_no_intercept`, the
form without an intercept, is new at 73. Schema 73, shared with the
forty-fifth to forty-seventh and the forty-ninth: no release wrote a 73
state.
Widened by the user on 2026-12-18 (in chat: "Exception granted, everything
in the current project will go into the next minor version"; PLAN 797,
Fable's triage `.claude/coord/released-forms-793/fable/TRIAGE.md`, item 6)
to `v72/expectile_ridge_no_intercept` (`rheon-core`), 2.1.0's own file of
the form without an intercept, written by 2.1.0's build at its tag (PLAN
793), at a ridge of 0.3 and `τ = 0.8`. The definition is the one above and
nothing else: from the state's bytes, 2.1.0's penalty `r (W/S) G_ii`
reproduces its frozen continuation to `3e-16`, and today's `r (W/S) q_i`
(`q` seeded from the mean squares `G_ii` at the load, each later row at its
raw weight) gives the move measured. The ridge binds at 0.3 where the cases
the 1e-5 was sized on sit at 1e-6, so the move is large: at most
**0.13401528** of `1 + |pred|` (row 11, the second target; measured
2026-12-18 on macOS arm64, PLAN 797's build). It is in the new definition's
direction: on every one of the 32 slots the loaded state's prediction lies
no farther from the current fixture's continuation (the new definition from
row 0) than the frozen one does. The relaxation, for this case alone: its
predictions within **0.15** of `1 + |frozen|` of its frozen continuation
(1.12 times the measured), and beside that bound, which alone pins little:
rows 0 and 1, read from the saved fit before an update reaches a
prediction, to the bit of the frozen continuation; `weight_sum` to the bit
on every row; each slot no farther from the current fixture's continuation
than the frozen one; the moments seeded from the sums and every other field
the kept state's (`moments_seeded_rule`); the state re-saves bytes that
load back the same and is not the current fixture's. Schema 72 only.
`crates/rheon-core/tests/state_fixtures_parts/ridge_binding.rs` (`kept`,
`check`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A fifty-first, the user's (granted 2026-12-06, for the three cases the
merge wave found; PLAN 638, review 2026-12-05 THY-07 (2), and PLAN 631,
review 2026-12-05 THY-04): a kept state keeps what 2.1.0 stored, and is
not converted to the bytes this build reaches from the same rows. From 638
a group's `last_learned` keeps the newer of its clock and a late label's
row's; 2.1.0 stored the older clock of a label that overtook a newer row,
and emitted it in `learned_clock` until the group's next learned row. The
kept `v72/bank_label_clock` and `v72/bank_conformal_auto` (`rheon-polars`)
keep the clock they stored: their groups' `last_learned` (`I64` 70 and 58
where the current fixtures hold 72, and `bank_label_clock`'s `Ns` group 14
seconds older), and the checksum over it, are not the current fixtures'.
From 631 a `dcc` stage does not buffer the row on which a margin starts,
its transition row; 2.1.0 buffered it. The kept `v72/dcc_margins_null`
(`rheon-core`) keeps that row: its stage's `buffer` holds one row more, and
its `since` reads 131 where the current fixture's reads 130. Each of the
three loads, saves bytes that load back the same, converts to the current
fixture's state but for those fields, and goes on to its frozen
continuation to the bit (`KEPT_AS_STORED`,
`crates/rheon-core/tests/state_fixtures.rs`; `kept_as_stored`,
`crates/rheon-polars/tests/state_fixtures_extra/kept_as_stored.rs`). Only
the conversion to the current bytes is relaxed. No layout changed for
either: both are schema 73's rules for what a state holds, read off the
same fields.

A fifty-second, the user's (granted 2026-12-08, for when PLAN 669 lands;
669 itself is parked for review): under `embargo`, a reading-family model
and the conformal p ring read their window one delay behind. The frozen
`bank_conformal_scores` (`rheon-polars`), whose `p_clock` case is `rls`
with `embargo` 2, `emit_conformal_p` and `conformal_p_window_size` 15,
continues under that read, a p ring of 15 clock units where it held 13,
not to its old continuation's bits. Nothing changes until 669 lands. Lapsed (the user, 2026-12-09): 669 will not be built, so
nothing it covers changes; the number is kept.

A fifty-third, the user's (granted 2026-12-08; PLAN 586 C4): `isotonic`'s
fit is kept as pool-adjacent-violators blocks updated where a row enters
or leaves, with compensated block sums, where it was refit over every
distinct value. Against the exact rational fit of the same rows it is no
worse in any form and better on average (worst 2.1e-15 for both, mean
5.7e-17 where it was 9.8e-17 on the plain form). The saved bytes do not
change. The frozen `v72/isotonic` and `v72/isotonic_decayed`
(`rheon-core`) load, re-save the same bytes and continue within 1e-15 of
`1+|pred|` of their frozen continuations (worst measured 4.1e-16), the
bound `ew_cov` holds (`CONTINUES_WITHIN`,
`crates/rheon-core/tests/state_fixtures.rs`), not to the bit.

A fifty-fourth, the user's (granted 2026-12-09; PLAN 666 and 681): the
shared linear dot product `dot_aug` sums four features or more in four
accumulators, folded pairwise, where it summed in one; and `pca(method=
"svd")` retires a Jacobi row the rotations cancel to its own rounding.
Both move numbers by rounding, and the first moves numbers a state holds,
which the rows before its save formed. The current-schema `rheon-core`
fixtures `ar`, `ar_filling`, `ar_select`, `ar_spacing`, `ar_window`,
`vector_ar`, `vector_ar_filling`, `vector_ar_origin`, `vector_ar_window`
(666) and `pca_far` (681) are regenerated; every other fixture keeps its
bytes. The kept `v72/` sets of the nine `ar` and `vector_ar` cases convert
to a state whose floats part from the current fixture's in their last
bits, so neither the converted state nor the continuation is this build's
to the bit: each loads, re-saves bytes that load back the same, converts
to the current fixture field for field with each float within 2e-15 of
`1+|x|`, and continues within 2e-15 of `1+|value|` of its frozen
continuation (worst measured 5.9e-16 in the state, 3.9e-16 in the
continuation, `vector_ar_window`, on macOS arm64; `MOVED`,
`crates/rheon-core/tests/state_fixtures.rs`). No layout changed. No kept
`pca` case moves.

A fifty-fifth, the user's (granted 2026-12-09; PLAN 611, the caps half): a
group's parts that refuse at its cap share one count, so under that count
a conformal p-value ring over a span of the clock and a calibration clock
slot are held to, and save, the group's line (what the cap leaves beside
its settings' parts and allotments) where each saved its even share, the
cap its load reads as the bound its bytes were held to. Two frozen
fixtures re-save with those values and nothing else moved (each fixture's
state decoded and compared field by field): `bank_conformal_scores`
(`rheon-polars`), its `p_clock` ring `cap_bytes` 131072 where it wrote
65536; `bank_calibration_clock_embargo` (`rheon-polars`), the calibration
slots of `cal_num` and `cal_ts` 65536 where they wrote 32768 and the
coverage slot of `cov_num` 43691 where it wrote 21845 (its `quantile`
keeps its 21845-byte allotment). Both were regenerated; every other
fixture saves its bytes unchanged, and each v72 copy loads, takes the
counter's cap at the load as every saved cap is set again, and converts
to the current bytes. No output moves and no layout changed.

A fifty-sixth, the user's (granted 2026-12-09; PLAN 606, DECISIONS A6
option A): under `merit_preprune` both Hoeffding trees read a row weight
as an importance, not a count. The split's Hoeffding bound, the
regressor's two-sample t test and `min_child_weight` read Kish's effective
size `n = W^2 / sum w^2`, and the variances (the classifier's naive Bayes
and split observers, the regressor's split merit) read the reliability
form `S / (W - sum w^2 / W)`, so uneven weights count as fewer effective
rows. A state of schema 72 keeps no `sum w^2` and its rows are gone: the
loader seeds each class's (classifier) and each slot's (regressor) `w2`
with its weight `W`, every row read as one count, exact for a stream of
unit weights. The kept `v72/` sets of the trees, whose rows weigh other
than 1, were split and scored under the frequency reading, so they load,
re-save bytes that load back the same, hold every `w2` seeded to its `W`,
and are not the current fixtures' states. Their continuations: the
regressor's predictions and the classifier's predicted class continue to
the bit; the classifier's class probabilities `p_*` continue within 8e-4
of `1+|p|` in the bank (`bank_hoeffding_tree`, `rheon-polars`; measured
2.95e-4, `p_b`, macOS arm64; `state_fixtures_extra/w2_seeded.rs`), and
within 3e-4 in `rheon-core`'s `hoeffding_tree_classifier` and
`hoeffding_tree_classifier_capped` (measured 2.1e-6 and 1.09e-4;
`W2_SEEDED`, `crates/rheon-core/tests/state_fixtures.rs`). The current
fixtures were regenerated, and a form with `w2` other than `W` is frozen in
each.

A fifty-seventh, the user's (granted 2026-12-09; PLAN 688, FABLE-688,
adopted): the eight models that cut a hard window from snapshots of their
running sums (`ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`,
`marginal`, `spectral`) cut it at the row read, not at the newest row
learned (TIME-RULES rule 4), and under a window a solve the cadence brings
due (`max_rows_between_solves`, `solve_every`, `ew_cov`'s `pca_every`) runs
at the next read, from the window cut there. A fit's place against the cut
is kept as an optional field, `fit_age` (`due` or `current`; absent is
behind, the fit served as it stands until the next due solve), beside the
ring's flag `emptied` for a read that found no snapshot inside the window
(PLAN 671's empty window, which withholds); both are written only when set.
No layout of a kept state changed: a state of schema 72 or before holds
neither, so it loads as behind, with the fit it saved served until its
next solve, re-saves bytes that load back the same, and goes on under the
new cut. That is a change of definition (rule 5, tier (c)): the saved
fit, solved at the old cut, is served until the cadence next solves, and
every read after the load is cut at its own row. Its continuation is
therefore neither the frozen one (read at the old cut) nor the current
fixture's (whose solves ran at the reads), so the kept windowed sets are
held to this, not to the current bytes: each loads, re-saves bytes that
load back the same, and continues with each row's weight equal to the
current fixture's continuation's (the same rows inside the window at each
read; to the bit on the writer's platform from schema 65, within 1e-12 of
`1+|w|` before it, whose snapshots carry no running products), its
predictions recorded
against its frozen continuation (`CUT_AT_READ`,
`crates/rheon-core/tests/state_fixtures.rs`). Measured on macOS arm64,
2026-12-10, the largest part of `1 + |frozen|` over every kept schema:
`ar_window` 1.44e-2, `ew_class_fixed_window` 3.9e-3, `ew_class_window`
0.5 (a window of 12 snapshotted every 3 under three classes: a read that
drops a block of three rows can drop a class), `ew_cov_fixed_window`
7.85e-2, `ew_cov_oas_window` 0.128, `ew_cov_window` 0.269, `ewridge_window`
5.71e-2, `lasso_window` 0.120, `spectral_window` 0.208, `vector_ar_window`
0.117, and `marginal_window`, `marginal_window_lags` and
`marginal_window_lags_joining` 0 (their predictions read no window; their
weight moves). In the bank (`rheon-polars`), the kept `bank` and
`bank_diagnosed` sets hold their windowed specs' columns to a measured
bound, every other spec to its own rule (`CUT_AT_READ`,
`crates/rheon-polars/tests/state_fixtures.rs`): `bank`'s `windowed`
(`ew_cov`, a window of 12) 0.316 (bound 0.32) and `spread_window`
(`ewridge` with `sigma` under a window of 12, its spread's window cut where
the fit's is) 0.227 (bound 0.23), and `bank_diagnosed`'s `components`
(`ew_cov`'s component, a window of 12 snapshotted every 3) 0.655 (bound
0.66), in no other cell. The current fixtures of the fourteen windowed
cases and of `bank` and `bank_diagnosed` were regenerated, and two new
cases, `ewridge_window_current` (a read run after a due learned row) and
`ewridge_window_emptied` (a read past the window), freeze the forms
`fit_age = current` and an emptied ring; `ewridge_window` freezes `due`
(`state_fixtures_parts/layouts.rs` holds each non-empty).

A fifty-eighth, the user's (granted 2026-12-10; PLAN 670, its U3; the
transition decided the same day as option 2, withhold): a state saved by
2.1.0 or earlier of a windowed spec under `label_clock` keeps the snapshots
or rows it holds, keyed by label time, and trims them as if those stamps
were row times. A snapshot holds sums, not the row times of the rows in it,
so it cannot be re-keyed. While the window still holds an inherited entry,
every field that reads the window (`pred`, `resid`, `weight_sum`, the
per-target weights, the fit fields that read it, and, as the user widened
it on 2026-12-11, the fields that read the residual spread's window, below)
is withheld as null with `withheld_reason` `inherited_label_window`; `summary()`'s
`label_window_inherited` is true and `explain()` adds a line saying why.
Rows go on being learned throughout, keyed by row time. The guard is the
condition itself, never a row count: on load the bank stores, per stream,
the later of the stamp of the label clock learned at the save and the
newest learned row's arrival stamp (the stream's own clock where the file
kept none), in `Persisted::label_inherited` (about 25 to 40 bytes, written
only during the transition, read by `serde(default)`). A row is withheld
while that stamp has not left the window at the row's read stamp, by the
window's own edge rule; the first fitted chunk past it clears the field.
A label time is at or after its row's time, so once the later of the two
has left, every row learned before the save has left by either key, and the
window holds what a fresh run's does. Unwindowed `label_clock` states and
`embargo` states are unaffected. The reference is this build's own
continuation from both halves (a release's own keeps its label-time window
for good, 0.88 in `pred_y` at the stream's end). Measured on macOS arm64,
2026-12-10, on the probe's `ridge_label_window` (`ewridge`, a window of 40
under a `label_clock` of delays from 0 to 12 and 45 on every 23rd row), a
file of each release from 1.5.0, the first with `label_clock`, to 2.1.0:
the withheld run is the first 22 rows of the second half's 200 (its rows
in each group up to the group's own end of the transition), and every
field of every row after it, and every row of a group whose transition has
ended, is within 1e-12 of this build's own. `tests/test_released_state.py`
(`LABEL_WINDOW`) holds it: the window's fields null on each row withheld as
inherited and within 1e-12 elsewhere, the run leading and under a quarter
of the stream, the other fields within 1e-12 throughout, the transition
seen in `summary()` and `explain()` on load and gone at the stream's end
and after a re-save. The bank's own fixtures are schema 73's, unreleased,
and were regenerated (`PRINT_STATE_FIXTURES=1`); a case,
`bank_label_window` (`ewridge` with a window of 10 and `krls` with a
window of 16 under a `label_clock` of unequal delays, and an `ewridge`
with a coarse cadence), freezes `labels_outside_window` non-zero and a
window's `newest_learned` set.
PLAN 794 (2026-12-22) added `v72/bank_label_window`, 2.1.0's own file of
that case, held to this build's own continuation
(`state_fixtures_extra/label_window_kept.rs`): the runs withheld as
inherited are 9, 7 and 4 of its 20 rows, every other value is within 1e-15
of `1 + |own|` (9.3e-16 measured, macOS arm64), and `labels_outside_window`,
which 2.1.0 did not keep, counts the rows after the load.

Widened by the user on 2026-12-11 (Fable's answer of 2026-12-10, Q3; PLAN
670's follow-up): under `label_clock` the residual spread's window (`sigma`)
and `conformal_p`'s ring now hold a residual by its row's own time, where
they took it at the time it was learned, so a file of 2.1.0 or earlier keyed
the spread's window by learn time too; it holds snapshots of sums and cannot
be re-keyed either. While the fit's transition lasts, the fields that read
the spread's window at a row are withheld with the fit's. Found by grepping
`pre_row_sigma` and the conformal reads: `sigma_*` and `zscore_*`;
`se_coef` (`sigma` times each coefficient's variance per unit noise); the
conformal interval's `lo_*` and `hi_*` at every level (`pred ± m · sigma`);
`conformal_p_*` (`|resid| / sigma` ranked in its ring); and the
predictions `emit_selected` and `emit_averaged` choose or weigh by the
emitted `sigma`, null where every slot's is. Measured on the
probe, holding them to the fit's own transition was not enough: a residual
is the error of the prediction served, and the predictions the release
served before the save, and the ones served (withheld, but folded into the
spread as a gate's are) while the fit's window still held an inherited
entry, are a fit's a fresh run never had, so `sigma_y` parted from this
build's own by 0.11 for a window after the fit's transition ended. So the
spread's transition is its own condition: the fields above stay withheld,
with the reason named and the prediction standing, while the spread's
window read at the row can still hold such a residual, one served at or
before the stream's clock at the save, or less than a window past the
fit's inherited stamp, so less than two windows before the row. The load
keeps the stream's clock at the save in `Persisted::label_inherited_served`
(one stamp a stream, serde default, written only during the transition, and
only under a spec with a spread's window); the first fitted chunk past both
conditions clears both fields. Not withheld: the coverage and interval
scores (states of past intervals) and the recursions that take rows in the
order they are learned and read `sigma` as they learn (the drift detectors'
scale, the conformal multipliers), which keep no window to wait out; nor
`conformal_p`'s ring under a spec with no model window, which a file of
2.1.0 holds at learn-time stamps and discounted weights and which this
build reads as 2.1.0 read them until each entry leaves the ring, the new
entries beside them at their rows' own times. None of those is promised
within 1e-12 of this build's own, since each carries the first half's
`sigma`. The probe's `ridge_label_window_sigma` (`ridge_label_window` with
`emit_sigma` and `emit_zscore`) holds the rest (`tests/test_released_state.py`,
`LABEL_WINDOW_FIT` and `LABEL_WINDOW_SPREAD`): on a file of each release
from 1.5.0 to 2.1.0, measured on macOS arm64 on 2026-12-11, the
withheld run is the first 49 rows of the second half's 200, the fit's
fields null on its first 22 as before and this build's own from row 23,
`sigma_y` and `zscore_y` null on all 49 and within 1e-12 of this build's
own after them, the rest within 1e-12 throughout. No layout changed; the
unreleased schema 73's `bank_label_window` fixture was regenerated, since
its saved spread ring and its continuation's `sigma_y` moved with the
new keys. The new stamp is frozen by no fixture, as `label_inherited` is
not: only a file of schema 72 or older writes either.

A fifty-ninth, the user's (2026-12-10; PLAN 608, the adaptive leaf's
switch, and its follow-up of 2026-12-11, the mixture): a
`hoeffding_tree_classifier` state saved by 2.1.0 or earlier under
`merit_preprune` (the default) with `leaf_prediction = "adaptive"`
continues under the new rule, which predicts the majority shares `s` and
naive Bayes `b` mixed, `s + a (b - s)`, with the lean `a = clamp(A / B, 0,
1)` that minimises their prequential Brier score at the leaf (`A = sum w
<b - s, e_y - s>`, `B = sum w |b - s|^2`, `a = 0` while `B = 0`), where
2.1.0 chose one of the two by their correct weights. (608 first switched
to naive Bayes once its Brier score was below the shares'; the follow-up
replaced the switch with the mixture before any release held it.) The
user chose the new rule, not to keep the old one for old states. A kept
leaf holds correct weights and no lean sums, and one cannot be read as
the other, so on load each leaf's correct weights are dropped (not read
again, not written again) and its lean's sums start at 0: from the load
every active leaf starts at `a = 0`, its majority shares, and the evidence
restarts, so the lean grows from the rows after the load. What continues to the bit: the tree,
every leaf's class weights and observers, `weight_sum` and the withheld
reasons; naive Bayes itself, where a leaf reads it, is what the kept state
reads (within PLAN 606's `w2` seeding, the fifty-sixth exception). What
restarts: the switch's evidence. A kept leaf whose observers cannot say
whether a feature's rows mixed exact zeros and nonzeros (a class's values
span 0, or one class's are all zero and another's not) keeps the plain
Gaussian naive Bayes, marked `plain_nb` in its bytes, until its observers
start again (a split, or the cap's deactivation and return); a leaf whose
every feature was all zero or all of one sign takes the hurdle from its
next mixed row, exactly. Without `merit_preprune` (river's rule) nothing
changes and a state continues to the bit. The kept frozen sets are held to
this, not to the current bytes (`brier::RESTARTED` and `brier::Kept`,
`crates/rheon-core/tests/state_fixtures_parts/brier.rs`): each loads,
re-saves bytes that load back the same, keeps `weight_sum` to the bit, and
each row of its continuation reads either its leaf's majority shares, to
the bit (the same state loaded under `leaf_prediction = "majority"` gives
them), or `s + a (b - s)` for one `a` in `[0, 1]` to 1e-12, `b` naive
Bayes as the same state loaded under `leaf_prediction = "naive_bayes"`
(`nb_threshold = 0`) reads it, its class the argmax, never another number;
a row reads the shares first. The
bank's kept set `bank_hoeffding_tree` of schema 72 is held the same way in
`crates/rheon-polars/tests/state_fixtures.rs` (`w2_seeded::brier_restarted`):
its classifier's `class` and `p_*` are not compared with the frozen
continuation, each row's probabilities sum to 1, and every other field
keeps its rule. A release's file is held by `tests/test_released_state.py`'s
`KISH_FROM_LOAD`, which already holds the classifier's predictions to no
bound and its weights, clocks and withheld reasons to the release's.
Schema 73 is unreleased, so the classifier's current fixtures were
regenerated (`PRINT_STATE_FIXTURES=1`), and a case,
`hoeffding_tree_classifier_sparse`, freezes the hurdle's statistics
(`mixed`, `nz`) non-empty, with a class of no nonzero value, a spread and a
constant among them; the lean's sums (`mix_cov`, `mix_var`, the follow-up's
rename of 608's Brier sums) are written in place of the correct
weights in every case under the pre-prune.

A sixtieth, the user's (granted 2026-12-10; the `ar` half of the
unidentified-coefficients fix, branch `fix-ar-unidentified`, after
`vector_ar`'s in 0119b2551): a target's fit in `ar` keeps no coefficients
while the fit is not defined. At `ridge = 0` they were the solve of a
singular system, whose rounding arm64 and x86-64 differ in, kept in the
state; nothing read them, so they are now NaN there, on every platform the
same bits. The fit's residual variance, which `ar` reports nowhere, learned
from the predictions those coefficients made: it now ages on such rows and
learns from none. A state saved by 2.1.0 (schema 72) that went through such
rows holds the old residual variance and its weight, so it continues with
`wsig` and `sig2` alone moved and no reported output moved: the frozen
`v72/ar_select` converts with `wsig` 9.319626619555839 where this build's
own run holds 9.22743598537955, and `sig2` 0.01195240743497506 where it
holds 0.005977193061663165 (macOS arm64, 2026-12-10); every other field
converts exactly, and every output of its continuation is as before.
`state_fixtures.rs`'s `MOVED_ONLY` holds `ar_select`'s relaxation to the
keys `wsig` and `sig2` (bound 1: the change is of a definition, not a
rounding), and every other number and every output slot to the fifty-fourth
exception's 2e-15 (`MOVED_ONLY_ELSEWHERE`), as before;
the other `v72/ar*` sets saved no such rows and convert as before. The
current `ar_select` fixture, schema 73's, unreleased, was regenerated
(`wsig` and `sig2` only).

A sixty-first, the user's (granted 2026-12-11; PLAN 538 Q6, branch
`fable-ewridge-estimable`): under `window_size` `ewridge` serves a row only
where the rows its fit holds identify it, judged by the row's own leverage
`h(x) = (1 + z'(C + ridge I)^-1 z) / n_kish`: it withholds the row where
`sqrt(1 + h(x))` reaches `max(max_error_inflation, sqrt 2)`
(`not_identified`), and the bank's noise gate reads `max(edf / n_kish,
h(x))` against `max_error_inflation` (`above_max_error_inflation`). A
windowed `ewridge` saved before the rule takes it on load, a change of
definition (tier (c)), where its spec would take it today: its sums, window
and served fit go on to the bit, and rows are judged from the first solve
after the load. What is relaxed: in a saved windowed `ewridge` continued
under the rule, a row may be null, as `above_max_error_inflation` or
`not_identified`, where the frozen continuation served it, but only where
this build's rule withholds it: this build's own continuation from the
same stream withholds the row too, and the reference does,
`tests/reference_leverage.py`'s definition (not estimable from the window's
rows, or `max(h(x), edf / n_kish) >= 1`), written in the Rust test with
faer's self-adjoint eigensolver of the window's weighted Gram. Every other
cell is held as before, `spread_window`'s by the fifty-seventh exception's
bound. In the bank's kept sets `v61/` to `v72/` this is six rows of
`spread_window` (18 cells: `pred_y`, `resid_y` and `withheld_reason`), each
estimable with `h(x)` from 1.23 to 3.55 over 7 to 9 rows (macOS arm64,
2026-12-11). `crates/rheon-polars/tests/state_fixtures_extra/identified.rs`
holds it, called from `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`
and from the zero-weight clock rule before `cut_at_read`'s check; it fails
if no row is newly withheld. A release's file is held by
`tests/test_released_state.py`'s `IDENTIFIED` the same way, against this
build's own continuation.

A sixty-second, the user's (granted 2026-12-11; PLAN 596, branch
`task-596-kurtosis`; Fable's check of the built change, `ANSWERS-5`): under
`emit_breaks` the studentized residual is read through Student's t at its
spread's Kish size, `z = Phi^-1(F_nu(v / s))`, from the first row with a
spread (no ten-row gate), and `cusum_sq` divides by `beta* - 1`, the slow
memory's scale-free kurtosis `b2 = m4 / m2^2` corrected by `(K + 2) / K`
and shrunk to 3 by `min(1, V / (beta - 3)^2)`, `V = 24 (K - 1) / ((K + 4)
(K + 6))`. A change of definition (tier (c)); old states switch to the new
`z`, and no field of the raw ratio is added. Which states: a state with
`emit_breaks` of schema 61 to 72 (the kept sets' `bank_diagnosed`, both its
`diagnosed` and `quantiled` specs), and a release's file from 1.0.0 to
2.1.0 (`tests/test_released_state.py`'s specs with `emit_breaks`, the
`full_*` ones). What moves after the load, on every row and with no bound:
`studentized_*`, `cusum_*`, `cusum_sq_*`, and `break_wald_*` under a horizon
or a clock ring (through the long-run factor); an old null of those fields
(the ten-row gate, a fourth moment at or under 1) may read as a number. In
the kept sets `studentized` moved by up to 5.5%, `cusum` by up to 0.58,
`cusum_sq` by up to 0.56 and `break_wald` by up to 12.7 times, on the one
row where the long-run factor's null estimate crossed 0 (macOS arm64,
2026-12-11). What continues and what restarts: nothing restarts. The sums
keep the terms folded before the save as the old ratio, and take the new
`z` from the next row; the old terms fade at the breaks' memory (run once
they stay). The new slow second moment, `sum(w_slow z^2)`, is seeded at the
fourth moment's weight, so `b2` starts at the saved `m4`, and is written
from the next scored row. Bytes: a re-saved state is not the current
fixture's of the same case, and is held only to re-saving bytes that load
back the same (tier (a)). Every other field continues as it did.
`crates/rheon-polars/tests/state_fixtures_extra/pit_seeded.rs` holds it on
every kept set from `v61/` to `v72/` (`WITHIN`, the three prefixes in both
specs with no bound, every other field as before; `tier_a`, the bytes),
called from `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`;
`tests/test_released_state.py`'s `PIT_SEEDED` holds a release's file the
same way, those fields a number wherever the release's is, and fails if
none of them moved.

A sixty-third, the user's (granted 2026-12-11; PLAN 596, the long-run factor, branch
`breaks-factor`; Fable's `ANSWERS-6`): under a horizon (`horizon_rows`, or
an `embargo` or `horizon_span` on a clock) the breaks' long-run factor is
`f = (1 + 2 Be / Ge) / phi`, the ratio of a Bartlett kernel's lag products
over its own lag 0, of the terms less their weighted least squares on
`(1, omega)` at the CUSUM's weights `omega` (`e = t - b0 - b1 omega`, from
the factor's own `S1` to `S4`, `Z` and `U`; the projection on `omega`
alone where every present weight is equal; level centring folded in from
Fable's `ANSWERS-7`, 2026-12-11), the pair sums kept at four times the
breaks' memory over a ring aged at the breaks' own, divided by its exact
null mean `phi`; `cusum` and `cusum_sq` are read through Student's t and
`break_wald` through `F(k, nu)` mapped onto `chi2(k)`, at the kernel's Kish
size `nu = phi N^2 / (2 Q)`. A change of definition (tier (c)), with a
layout change (schema 74): the old lag products of the raw terms (`p1`,
`p2`, `pz`, their rings `ring1`, `ring2`, `ringz`, and the lag 0s `g1`,
`gz`) have no reading under the new form, so the loader drops them and the
factor restarts at the load (`FACTOR_FROM_SCHEMA`): its sums `fw`, `fs`,
its ring `fring` (on a clock, the clock ring) empty, and a quantile fit's
`zz` at 0. Every other sum continues: the CUSUM's `z1`, its weights, the
squares', the twin fits and the studentized residual's spread. Which
states: a state with `emit_breaks` under a horizon of schema 61 to 73 (the
kept sets' `bank_diagnosed`, both its specs, the rows form, and
`bank_horizon_span` at 73, the clock form). No released file reaches it
(`tests/test_released_state.py`, `FACTOR_RESTARTED`, held empty): a
release could save `emit_breaks` under `horizon_rows`, or under an
`embargo` with no clock, but the workload has neither; and a clocked
`embargo` was no horizon in any release (nor at 73 before
`horizon_span`), so a file with `emit_breaks` there holds no factor on the
clock and loads under `horizon_span = 0`, the horizon it was saved with
(review 2026-12-11, HSP-01; no exception: `crates/rheon-polars/src/bank/old_horizon.rs`,
`tests/test_released_state.py`'s `HORIZON_PINNED`), except a 2.1.0 file
whose `emit_calibration` read the embargo on the clock, whose factor
starts on the clock at the load (sixty-fifth exception below). Correction of
2026-12-12: this paragraph said until then that no released file had
`emit_breaks` under a horizon, counting the clocked `embargo` as one,
which it was not in any release. What moves after the load, on every row
and with no bound: `cusum_*`, `cusum_sq_*` and `break_wald_*`; the first
rows after the load read null where the restarted factor has no centred
lag 0 yet, as a fresh stream's do. In the kept sets `cusum` moved by up to
0.12, `cusum_sq` by up to 0.05 and `break_wald` by up to 1.45 of
`1 + |frozen|` (macOS arm64, 2026-12-11, with the level centring), with no other cell parting past
those leading nulls. With no horizon, not a bit moves. Bytes: a re-saved
state is not the current fixture's of the same case, holds a factor
wherever the current fixture does, and re-saves bytes that load back the
same (tier (a)). `crates/rheon-polars/tests/state_fixtures_extra/factor_restarted.rs`
holds it on every kept set from `v61/` to `v73/` (`WITHIN`, the three
prefixes in every spec with a horizon, with no bound; `leading_nulls`;
`tier_a`), called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A sixty-fourth, the user's (granted 2026-12-12; PLAN 695, the second tree
wave, branch `delegate/2026-12-11`, merged on `wave-1212`): under
`merit_preprune` both Hoeffding trees read `grace_period` (and the
classifier its `nb_threshold`) at Kish's effective size of a leaf's
observed rows, `W^2 / sum w^2`, not their weight `W`, and the regressor's
leaf variances (`predict_scales`, a linear leaf's residual scale) at the
reliability form `S / (W - sum w^2 / W)`. A change of definition (tier
(c)), with a layout change landing in schema 74: a regressor leaf keeps
its squared-weight sum `stats_w2` and a linear leaf `resid_w2`. A state of
schema 73 has neither and its rows are gone: the loader seeds each with
its weight `W`, every row read as one count, exact for a stream of unit
weights, and moves `last_split_attempt` from the leaf's total weight onto
its observed rows' weight (both trees). Schema 73 was never released, so
no user's file is of it; the kept `v73/` sets were frozen when schema 74
landed for the breaks' factor (the sixty-third), before 695 merged. Their
trees' rows weigh 2.5, 1, 0.5 and 0, so they were split under the
weight's reading, and the current fixtures' states, under Kish's from the
first row, are others. Which states: the core `v73/` cases
`hoeffding_tree_classifier`, `_capped`, `_sparse`,
`hoeffding_tree_regressor`, `_capped`, `_linear` and `_perceptron`, and
the bank's `bank_hoeffding_tree` and `bank_hoeffding_tree_leaves`. Bytes:
each loads, re-saves bytes that load back the same, and is not the
current fixture's state (tier (a)). Continuations, measured on macOS
arm64 (2026-12-12): the seven core cases and `bank_hoeffding_tree_leaves`
continue to the bit, every output of their rows; in
`bank_hoeffding_tree` the classifier's probabilities `p_*` move under the
new definition with no bound, by up to 0.33 of `1 + |p|` (`p_a`, row 18),
as a leaf turns on naive Bayes and attempts a split at Kish's size, which
these rows reach at other rows than their weight did (with Kish's size
read as the weight they agree to the last bits); its classes, its
regressor and every other field continue to the bit. What continues: the
trees, their leaves' class weights and observers, `weight_sum` and every
output above but those `p_*`. What restarts: nothing; the seeded sums and
the moved `last_split_attempt` are read under the new definition from the
load. `crates/rheon-core/tests/state_fixtures_parts/kish.rs` (`KISH_73`,
`tier_a`) and `crates/rheon-polars/tests/state_fixtures_extra/w2_seeded.rs`
(`kept_73`, `tier_a_73`, `WITHIN_73`) hold it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A sixty-fifth, the user's (granted 2026-12-12, for every fix adopting the
review of 2026-12-11: "You can grant an exception for all"; review
2026-12-11, HSP-01 with FAC-03, INV-01 and HSP-07; branch
`rv-old-horizon`). On a spec with a clock, an `embargo` and no
`horizon_rows` or `horizon_span`, 2.1.0 (schema 72), and schema 73 before
`horizon_span`, read the embargo as the target's horizon on the clock in
`emit_calibration` alone (its clock-duration Bartlett HAC over
`2 * embargo`), and as no horizon in the breaks, the specification tests
and the robust sandwich. This build reads it in every diagnostic. Pinning
`horizon_span = 0` at the load (as for a file without the calibration,
above) would take the horizon from the calibration and read its clock
accumulator under no horizon; a per-reader pin field would live in the
spec for good; refusing an ordinary 2.1.0 file is worse than either (the
coordinator, 2026-12-12). So such a file, with `emit_breaks`,
`emit_specification` or `emit_robust_se` on, keeps the horizon, and the
readers it moved start their forms on the clock at the load, empty: a
change of definition (tier (c)), no layout change, no schema bump. Which
states: a file of schema 72 or 73 of such a spec whose calibration holds
its clock accumulator (`Checks::holds_calibration_clock`; with no group, a
schema of 72 or 73) and whose readers hold no form on the clock. A file of
a release before 2.1.0 (schema 67 and older) read no horizon in the
calibration either, holds no clock accumulator, and is pinned like the
rest, under no exception. Amended 2026-12-25 (PLAN 1060): one that also has
`emit_arch_lm`, `emit_white` or `emit_spiegelhalter`, which no horizon
carries, was refused until then with the cause and the remedy, against tier
(a), which has no exception. It now loads like the rest, with any of the
three alone too: the horizon its calibration reads is kept, the readers
above restart, and the three tests are withheld, their sums dropped at the
load and `arch_lm_*`, `white_*` and `spiegelhalter_*` null on every row
after it. They do not run on as saved, since under that horizon they reject
an exact fit; Ljung and Box's lags are withheld there for the same reason. A
notice gives the cause and the way out (build again without them, or with
`horizon_span=0` where the target does not look ahead), the re-save keeps
the settings and loads back the same, and a new bank refuses them.
`v72/bank_independence_withheld.rs`, written by 2.1.0's released wheel, holds
it: every other field but the breaks' to the bit of 2.1.0's own
continuation (macOS arm64). No kept fixture has the restarted readers
beside no such test. What restarts, at the load, empty, on the
clock, in each group: the breaks' long-run factor and clock ring
(`Breaks::adopt_clock`, then `restart_factor`), so `cusum_*`,
`cusum_sq_*` and `break_wald_*`; Breusch and Pagan's and RESET's
sandwiches and Ljung and Box's lag sums at the horizon's lags
(`Specification::adopt_clock`), so `breusch_pagan_*`, `ramsey_reset_*`
and `ljung_box_*`; and the robust sandwich's lags on the clock
(`Sandwich::adopt_clock`), so `se_coef_hac`. What continues: the fit, the
calibration (its moments and clock accumulator), the breaks' CUSUM sums
and variances, the specification tests' moments and the scored residuals'
sums, the robust sandwich's sums, and every other accumulator. The
per-slot cap of the calibration's clock ring is now shared with the
diagnostics' rings (`calibration_clock_per_slot_cap`), as in a fresh
bank. A notice names the readers that restarted and why, once a spec.
Bytes: the re-saved state holds the forms on the clock and loads back,
under its spec and under none, to the same bytes (tier (a)). Continuation,
measured on macOS arm64 (2026-12-12) on the released workload's
`ridge_delay_calibrated` (`scripts/release_probe.py`; clock, `gap_cap`,
`embargo = 3`, calibration, breaks, specification, robust SE), 2.1.0's
file continued by this build against 2.1.0's own continuation: `pred`,
`resid`, `calibration_slope`, `calibration_intercept`,
`calibration_wald`, `coef`, `se_coef_hc0` and every field but those below
to the bit; `cusum`, `cusum_sq`, `break_wald`, `ljung_box`,
`breusch_pagan` and `ramsey_reset` move with no bound (restarted), and
`studentized` as the sixty-second exception moves it. Which restarted
form each group takes is held exactly: the forms a saved set takes are a
fresh set's of the spec, accumulator by accumulator, the calibration
kept (`bank::old_horizon`'s `the_adopted_forms_are_a_fresh_sets`). No
bank built here reproduces the restarted readers' values, since they
fold the continuing fit's residuals, which a fresh bank's differ from;
`test_a_released_calibration_on_the_clock_keeps_its_horizon` holds that
they read again (`break_wald` a number after the load).
`crates/rheon-polars/tests/state_fixtures_extra/calibration_kept.rs`
holds a schema-73 file of this shape built from this build's own (the
calibration and every field but the restarted readers' to the bit, the
re-save stable), and `tests/test_released_state.py`
(`CALIBRATION_KEPT`, `RESTARTED_READERS`, `_restarts`, `_pinned`) every
release's file: 2.1.0's restarts, 1.0.0 to 2.0.0's are pinned.

A sixty-sixth, the user's (granted 2026-12-12, for every fix adopting the
review of 2026-12-11; review 2026-12-11, LIN-02 with FABLE-A F3; branch
`rv-hac-kernel`). The robust sandwich's bread is the matrix the fit
inverts, `(B + P)⁻¹ M (B + P)⁻¹`, `P` the fit's penalty at the sandwich's
own weight `W`: a change of definition (tier (c)) of `se_coef_hc0`,
`se_coef_hc2`, `se_coef_hac` and `se_coef_cluster` on `ewridge`, `rls`,
`huber` and `quantile`, with a layout change in schema 74 (`Cover.w`, the
bread's weight where `B[0]` is not it, and `rls`'s `faded`, the share of
its prior `δ I` the decays have left). What continues, from a released
file (schema 72) or a kept one (73): every sum the sandwich held, to the
bit, and the fit. A least-squares sandwich with an intercept (`ewridge`,
`quantile`) reads `W` from its bread's `B[0]`, which it held, so its
standard errors move under the new definition from the first row after
the load: at the default ridge of 1e-6 by between 3e-7 and 1.1e-6 of
`1 + |se|` on the kept fixtures (8e-6 of the error itself, macOS arm64).
A `huber` sandwich, or one through the origin, has no `Cover.w`, and an
`rls` no `faded`, neither recoverable from the state (the rows are gone,
and `rls` keeps no count of its decays): those load with the field absent
and read no penalty, the old definition, to the bit; a group new after
the load, or a reset, takes the new one. Bytes: the `rls`-holding kept
files re-save with `faded` absent where the current fixture holds the
product, and are the current fixture's but for it, `Cover.w`, the last
row's `se_coef_*` and the checksum (`hac_review.rs`'s `tier_a`; the core
`rls` cases, `state_fixtures_parts/faded.rs`). Which files: `bank_reset`,
`bank_reset_held` (from `v64/`), `bank_conformal_scores`,
`bank_constrained`, `bank_drift_kinds`, `bank_drift_ranges` (from `v72/`),
`bank_label_clock` (`v72/` through `kept_as_stored`, `v73/`),
`bank_robust_se_types`, `bank_robust_se_warming` (`v73/`); the outputs,
`bank_diagnosed` (`v61/` to `v73/`), `bank_robust_se_types` (`v72/`,
`v73/`), `bank_horizon_span` and `bank_robust_se_warming` (`v73/`), their
`se_coef_*` held within 2e-6 of `1 + |se|` (`hac_review::within`; a
`quantile` fit's penalty is read in its check loss's units, `λ w D / (2h)`
over its band of half-width `h`, which moves its errors the most). The
released files of every release the probe holds move the same way: the
probe's `ewridge` specs with `emit_robust_se` (`full_ewridge`,
`ridge_delay_checks`, `ridge_delay_calibrated`) go on as their release's
own continuation but for `se_coef_*`, at most 5.3e-7 of `1 + |se|` from it
(`tests/test_released_state.py`'s `BREAD_PENALIZED`, bound 1e-6).

A sixty-seventh, the user's (granted 2026-12-12, as above; review
2026-12-11, HSP-03; branch `rv-hac-kernel`). The long-run variances weigh
their pairs on the elapsed clock, and a gap `gap_cap` shortens or a session
change empties none of them; only a reset does. 2.1.0 emptied the robust
sandwich's lags, the calibration's and coverage's clock rings and lag sums,
Breusch and Pagan's and RESET's at each capped gap and session change, and
weighed a clock ring's pairs on the capped clock. A change of definition
(tier (c)) with no layout change of its own for the rows form; on the
clock the calibration's and coverage's rings carry `elapsed` (schema 74,
absent and so false in a kept file). What continues: every sum and ring,
to the bit, until the first capped gap or session change after the load,
from which the lags are kept where 2.1.0 emptied them. A kept ring on the
capped clock is moved onto the elapsed clock at its next row: every entry
was folded since the last capped gap (2.1.0 emptied it there), so each
shares that row's offset between the two clocks and the move is exact;
where a stamp cannot be moved (a clock of another kind) the ring is
emptied, as 2.1.0 would have at the gap. No kept fixture has a capped gap
or session change inside a horizon reader's reach after its load, so
none moves; `tests/test_hac_kernel.py`'s
`test_a_capped_gap_cuts_no_long_run_variance` holds the new rule on both
forms, and the weekday case
`test_a_capped_weekend_leaves_the_size_where_an_open_one_does` the size
it buys (the slope's test rejected 28% capped against 13% open before).

A sixty-eighth, the user's (granted 2026-12-12, as above; review
2026-12-11, HSP-04 with FAC-01, LIN-03 and HSP-08; the user's decision of
2026-12-12; branch `rv-hac-kernel`). Every long-run variance under a
declared horizon reads the window truncated at it (`hac_kernel`, default
`"truncated"`), Bartlett's at twice the horizon the floor, and the breaks'
factor Bartlett's ratio inverted onto that window. A moving default: the
spec's `pinned` keeps `hac_kernel`, and a file saved without it, a
released one (72) or a kept one (73), loads pinned to `"bartlett"`, 2.1.0's
reading, so its readers, and those of a group new after its load, go on as
before: no output moves through the kernel. Bytes: a kept file under a
horizon on the clock (`bank_calibration_clock_embargo`, `v73/`) keeps
Bartlett's sums where the current fixture keeps the window's too
(`meat_w`, `lagged_w`), so it is held to tier (a) alone
(`hac_review::PINNED`). New forms (`kernel`, `window`, `meat_w`,
`lagged_w`, `geo`, `Cover.w`, `faded`, `elapsed` and the pin) are each
frozen by a current fixture (`hac_review::FORMS`; `bank_breaks_factor`
gains a rows sandwich under `horizon_rows`).

A sixty-ninth, the user's (granted 2026-12-12 for the review's adoption
fixes; review 1211, STR-03, branch `rv-ewridge-warmup`): a grid's
`emit_selected` and `emit_averaged` read among the slots that predict on
the row. A slot a gate withheld (`min_weight`, the noise gate) could hold
the least error, and the selection then was null, and the average left it
out only by its missing prediction; under `min_weight=100` the review read
`pred_y__selected` null on 2,768 of 4,890 rows while other slots
predicted. The fix is in the read, not the state: no byte of a saved
state changes, and a state saved before it reads the same scores (each
slot's `sigma²` at its own half-life, `eta` 1: `selection_half_life`'s
`"own"`, kept by the absent selection state and the spec's pin) and takes the argmin among
the predicting slots from the load. There is no old form worth keeping
for old states: a null selection beside a predicting grid is the defect.
What moves after the load, with no bound: `selected_<t>`,
`pred_<t>__selected` and `pred_<t>__averaged`, on rows where a slot with no
prediction had the least score, where they were null or another slot's;
everywhere else they continue to the bit. The relaxation: the frozen
fixtures' check takes those three prefixes from the current fixture's
frame (`MOVED_SINCE` in `crates/rheon-polars/tests/state_fixtures.rs`),
and `zero_weight_clock`'s `bank_gated` allows 14 other cells, not 2, past
its bound (`v64/` to `v70/`, macOS arm64, 2026-12-12). What continues:
every state byte and every other output. What restarts: nothing. Bytes:
each kept set loads, re-saves bytes that load back the same, and is held
to the current fixture's bytes where it converted exactly before (tier
(a)); the selection's flag is absent in a kept state, so it re-saves no
selection state, as a fresh one does only under the new rule.

A seventieth, the user's (granted 2026-12-12, for every fix adopting the
review of 2026-12-11: "You can grant an exception for all"; review
2026-12-11, GLM-01; branch `rv-ftrl-sgd`). Under a finite `half_life` (or
`lam < 1`), `ftrl` now ages round 0's proximal prior `beta / alpha` inside
`prox` (seeded at `beta / alpha` before the first update, dropped from the
un-aged denominator), ages each coordinate's squared-gradient sum `n` by
`lam^2` so `sqrt(n)` decays at the same rate `lam` as `zz` and `prox`, and
excludes the intercept (`fit_intercept && i == 0`) from `l1` and `l2` at
every half-life. A change of definition (tier (c)), no layout change, no
schema bump. Default changes in the same batch (`ftrl`'s `l2` from `1.0`
to `0.0` and `standardize` from `false` to `true`, and GLM-03's `sgd`
decay-matched `schedule = "inv_scaling"`, `learning_rate = 1.0`,
`power = 1.0` default under finite decay) need no output exception because
`spec::pinned` (`BANK-04`) pins every schema <= 73 bank to 2.1.0's
defaults (`l2 = 1.0`, `standardize = false`; `schedule = "constant"`,
`learning_rate = 0.01`) so `sgd` banks (`bank_refit`, `bank_refit_64`, and
every `sgd*` spec in PyPI releases 1.0.0 to 2.1.0) continue **to the bit**
(re-saving 2.1.0-pinned bytes rather than schema 74's freshly-built
defaults, tier (a)). Which states move in outputs: every `ftrl` core state
and every bank holding a decayed `ftrl` spec saved at schema 73 or earlier
(`v61..v73/ftrl`, `v72..v73/ftrl_standardized`,
`v72..v73/ftrl_standardized_warming`; `v72..v73/bank_diagnostics_ext`
spec `ext_clf`, `v72..v73/bank_conformal_scores` spec `binary_ll`; and
PyPI releases `1.0.0..2.1.0` specs `ftrl`, `ftrl_squared`, `full_ftrl`).
A state saved before this change holds `prox` without round 0's aged
`beta / alpha` (read as 0 on load, exact once a state is a few half-lives
old) and sums built under the old rule. What continues: every accumulator
(`zz`, `n`, `prox`, `weight_sum`, scaler, diagnostics), `weight_sum` and
`withheld_reason` to the bit, and every non-`ftrl` spec in a multi-spec
bank to the bit. What restarts: nothing. Bytes: every core and bank state
loads, re-saves bytes that load back the same, and differs from the
current fixture's freshly-fitted bytes (tier (a)). Continuations, measured
on macOS arm64 (2026-12-13): core kept fixtures move by at most `6.58e-2`
(`v61..v73/ftrl`), `1.48e-1` (`v72..v73/ftrl_standardized`), and `4.60e-2`
(`v72..v73/ftrl_standardized_warming`) in `|Δ| / (1 + |w|)` with
`weight_sum` to the bit; bank `v72..v73/bank_diagnostics_ext` (`ext_clf`)
moves by up to `1.48e-1` (`pred_yb`, `resid_yb`), `2.43e-1`
(`spiegelhalter_yb`), and `7.98e-1` (`coef`), and
`v72..v73/bank_conformal_scores` (`binary_ll`) by up to `1.28e-1`
(`pred_b`), `1.30e-1` (`resid_b`), `1.43e-1` (`r2_b`), `5.93e-2`
(`log_loss_b`), and `6.26e-1` (`coef`), with `weight_sum` and every other
spec in both banks to the bit; `v61..v73/bank_refit` and
`v64..v73/bank_refit_64` continue to the bit; PyPI releases `1.0.0..2.1.0`
(`tests/test_released_state.py`) move `ftrl` (`pred_hit` `2.2e-1`,
`resid_hit` `2.3e-1`, `coef` `6.9e-1`), `ftrl_squared` (`pred_y` `9.3e-1`,
`resid_y` `7.2e-1`, `coef` `3.2e-1`), and `full_ftrl` (diagnostics up to
`7.1e-1` in `calibration_wald_hit`), with `weight_sum`, `withheld_reason`,
and every `sgd*` spec to the bit.
`crates/rheon-core/tests/state_fixtures_parts/ftrl_aged.rs` (`kept`,
`tier_a`, `check_row`),
`crates/rheon-polars/tests/state_fixtures_extra/ftrl_sgd_defaults.rs`
(`kept_bytes`, `kept_ftrl`, `WITHIN`, `tier_a`, `new_after_load`), and
`tests/test_released_state.py` (`FTRL_AGED`, `DECLARED`) hold it.

A seventy-first, the user's (granted 2026-12-12, as above; review 2026-12-11,
BRK-01; branch `rv-breaks`). `cusum_sq` (`emit_breaks`) maps the
exponentially weighted sum of squared studentized residuals `Z2 / S1` onto
a standard normal through the chi-square probability integral transform
`Phi^-1(G_{K'}(K' Z2 / S1))` at Satterthwaite degrees of freedom
`K' = 2 S1^2 / (r f (beta* - 1) S2)` (and through Student's t at `nu`
under a declared horizon) instead of the linear standardization
`(Z2 - S1) / sqrt(r f (beta* - 1) S2)`. A change of definition (tier (c))
with no state layout change and no schema bump (schema stays 74): every
breaks slot already holds `S1`, `S2`, `Z2`, `beta*`, and the horizon
factor `f` and `nu`, and reads the new transform from them on load. Only
`cusum_sq_*` moves; every other column, every null mask, and every core
fixture (`rheon-core`'s 60 `state_fixtures` tests) stay to the bit.
Measured on macOS arm64 against the base build (`7b2b788ac`): the three
current schema-74 bank fixtures with `emit_breaks` moved only in
`cusum_sq_y` (`bank_diagnosed`: `diagnosed.cusum_sq_y` by up to 0.0983
absolute / 0.0968 of `1 + |v|`, `quantiled.cusum_sq_y` by up to 0.1073 /
0.1036; `bank_horizon_span`: `hs_num.cusum_sq_y` and `hs_ts.cusum_sq_y` by
up to 0.1297 / 0.1094, `hs_span.cusum_sq_y` by up to 0.1516 / 0.1369;
`bank_breaks_factor`: `qs_clock.cusum_sq_y` by up to 0.1262 / 0.1077) and
in their saved state's last-row `cusum_sq_y` and checksum (15 to 29
bytes); those three schema-74 fixtures regenerated. The kept files
(`v61/` to `v73/`) with `emit_breaks` (`bank_diagnosed` and
`bank_horizon_span`) already allow `cusum_*` under `factor_restarted` and
`pit_seeded`, and every released state from 1.0.0 to 2.1.0 with
`emit_breaks` is already in `tests/test_released_state.py`'s `PIT_SEEDED`
(`PIT_MOVED` matches `"cusum_"`), so no new kept-file or released-state
relaxation is added and all 47 bank `state_fixtures` tests and all 60
`test_released_state.py` tests pass.

A seventy-second, the user's (granted 2026-12-12, for every fix
adopting the review of 2026-12-11: "You can grant an exception for all";
review 2026-12-11, GATE-01 / FABLE-A F13; branch `rv-glm-gates`): while a
`glm` refit is pending on a `"log"` or `"logit"` link beside an intercept,
(1) the waiting recursion now withholds rows as `not_identified` until the
target's mean identifies the level at `SE(g(ȳ)) <= max_se` (using the
level's dispersion bound for Gamma and Tweedie; no-refit and given-up
refits keep `1/4`) and then initializes from the identified buffer fit
rather than `beta = 0`, and (2) any row immediately following a learned
step cut by `WAITING_CAP` (`1.0`) before the refit commits is withheld as
`not_identified` (`GlmRefit::cut_step`, schema 74, unreleased,
`#[serde(default, skip_serializing_if = "is_false")]`). A change of
definition (tier (c)) during the pre-commit window. Which states: only
mid-buffer `glm` states saved before commit on `"log"` or `"logit"` beside
an intercept (`v72/` and `v73/` kept sets: core `glm_refit`,
`glm_adaptive`, `glm_refit_clock`; bank `bank_refit_span`). Every
post-commit `glm` state, every no-refit `glm` state, every other model,
and the whole released 2.1.0 workload (`tests/test_released_state.py`)
continue to the bit. A saved `v72`/`v73` mid-buffer state stepped from
`beta = 0` without a waiting `level`; it loads with `cut_step = false` and
no waiting level, keeping its saved coefficients, Gram, and refit buffer.
Bytes: each re-saves bytes that load back the same and differ from the
current fixture's fresh start (tier (a)). Continuation, measured on macOS
arm64 (2026-12-13): every saved target continues to the bit in every
coefficient, weight, and prediction except on rows immediately after a
`WAITING_CAP`-cut step before commit, where `pred_*` and `resid_*` become
null (`NaN` in core) and `withheld_reason` becomes `"not_identified"` while
learning continues to the bit; in `bank_refit_span`, group `"e"` (first
seen after the load) starts fresh under F13 and matches the current
fixture's continuation to the bit. Current schema-74 fixtures regenerated:
core `glm_refit.rs`, `glm_adaptive.rs`, `glm_refit_clock.rs` (3 of 350)
and bank `bank_refit_span.rs` (1 of 65); no `v73/` or older fixture
touched. `crates/rheon-core/tests/state_fixtures_parts/glm_first_rows.rs`
(`kept`, `tier_a`, `cut_withheld`) and
`crates/rheon-polars/tests/state_fixtures_extra/glm_first_rows.rs`
(`kept`, `tier_a`, `cut_withheld`) hold it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A seventy-third, the user's (granted 2026-12-12, as above; review
2026-12-11, TS-01 / RUN-10 and GAP2-05 (c); branch `rv-kalman`): `kalman`
replaces its quadratic-in-gap additive process noise (`q * D²`,
`(ln 2 / h)² D²`) and per-covariance `elapsed` clock bookkeeping with:
(1) a multiplicative discount factor for `coef_half_life = h`, `P⁻ = S_a P S_aᵀ`
with `S_ii = min(2^(D / (2 h_i)), sqrt(cap / P_ii))` capped at the prior
`p0` (and `S_ii = phi_i` on pinned slots `h_i = inf`), matching EW-WLS /
`rls(half_life=h)` across arbitrary irregular clocks and remaining exact over
any split gap (hard rule 9); (2) linear process noise per clock unit `q * D`
for explicit `q` on random walks and exact Ornstein-Uhlenbeck discretization
`q * (1 - phi^(2 D)) / (1 - phi²)` (`phi = 2^(-1 / revert_half_life)`) on
reverting slots; (3) clock-only ageing across observed and null-target rows
alike (`RUN-10`), retiring `elapsed` from serialized `Kalman` states while
keeping `#[serde(default)] elapsed: Vec<f64>` last in `KalmanV4` so every
schema 61..73 state loads cleanly, drops `elapsed` on save, persists
`observed_at_instant` alongside `wn`/`wr` under `calibrated_noise`, and
writes `moments_gap` only when nonzero; and (4) non-null `withheld_reason`
(`WarmRows` / `NotIdentified`) on every null prediction (`GAP2-05 (c)`).
Schema stays 74 (already bumped from 73 for 2.2.0). Which states move:
all 19 `kalman*` core fixtures (`v61..v73`), the 6 `kalman` bank fixtures
(`bank_since_2_0`, `bank_smoothed`, `bank_smoothed_embargo`,
`bank_kalman_nonlinear`, `bank_kalman_extras`, `bank_smooth_span`), and
PyPI releases `1.0.0..2.1.0` specs with `builder == "kalman"` plus `seqtest`
(which reads `kalman`). What continues to the bit: `weight_sum`,
`withheld_reason`, `smoothed_for_*`, every non-`kalman` core fixture (331
of 350), every non-`kalman` bank fixture (80 of 86), every non-`kalman` spec
inside mixed banks (`vol`, `events`, `hmm_emb`, `hmm_span`), and every frame
of `bank_since_2_0` (unit row clock, explicit `q`). Bytes: every kept
schema 61..73 `kalman` core and bank state loads, drops `elapsed`, and
re-saves its own schema-74 bytes back unchanged (tier (a)). Continuations,
measured on macOS arm64 (2026-12-13): kept core fixtures (`v61..v73`, 19
cases) move in `|Δ| / (1 + |w|)` from `7.22e-5` (`kalman_ukf_merwe_binomial`)
to `2.61e-1` (`kalman_horizons`; `kalman` `4.47e-3`, `kalman_gap` `1.79e-2`,
`kalman_noise_units` `9.43e-2`, `kalman_square_root` `8.42e-2`,
`kalman_smooth` `2.38e-2`, `kalman_smooth_early` `1.16e-1`,
`kalman_smooth_span` `3.90e-2`), with `weight_sum` to the bit; all 19
current schema-74 core fixtures and all 6 current schema-74 bank fixtures
regenerated.
`crates/rheon-core/tests/state_fixtures_parts/kalman_discount.rs` (`kept`,
`tier_a`, `check_row`),
`crates/rheon-polars/tests/state_fixtures_extra/kalman_discount.rs`
(`kept_bytes`, `kept_kalman`, `WITHIN`, `tier_a`), and
`tests/test_released_state.py` (`KALMAN_DISCOUNT`, `DECLARED`) hold it.

A seventy-fourth, the user's (granted 2026-12-12, for every fix adopting the
review of 2026-12-11: "You can grant an exception for all"; review
2026-12-11, GAP-02 / FABLE-A F5; branch `rv-gap-02`): under `ewridge` with
a non-decaying `prior_weight` beside a finite decay (`half_life` finite or
`lam < 1`), the shared part of the age does not cancel out of the normal
equations because `W` decays while `tau` does not (TIME-RULES rule 3; note
that `ridge_scale="sum"` without `prior_weight` already scales
`prior_scale` alongside `W` and stays exact and bit-identical). Due solves
now defer from the learned row to the next read (`FitAge::Due`) and solve
at `W` decayed to that row's clock (and under `ridge_scale="sum"` with
`prior_weight`, at `prior_scale` decayed alongside `W`), and a read also
re-solves whenever the clock alone moves `W / (W + tau)` by more than the
schedule's share since the last solve (`EwRidge::prior_clock`, schema 74,
unreleased, optional trailing `#[serde(default)]` omitted when empty).
Rule 8 is untouched (`weight_sum` stays before the row's own decay, and
`min_weight` still reads it). A change of definition (tier (c)) for
decaying-prior fits. Which states: only `ewridge` states with
`prior_weight` under a finite decay (`v72/` and `v73/` kept sets: core
`ewridge_parent_prior`; bank `bank_parent_prior` and `v73/`
`bank_held_prior`; `v72/` `bank_held_prior` continues under exception 45).
Every non-prior `ewridge` state (including `ridge_scale="sum"` alone),
every infinite-half-life prior state, every other model, and every
released PyPI state from 1.0.0 to 2.1.0 (`tests/test_released_state.py`)
continue to the bit. A saved `v72`/`v73` decaying-prior state loads with
`prior_clock = None`, falling back to `since_solve`'s last stamp and the
current target weight for its first read after load. Bytes: each re-saves
bytes that load back the same and differ from the current fixture's bytes
(which carry `fit_age` and `prior_clock`; tier (a)). Continuation,
measured on macOS arm64 (2026-12-13): core `v72/` and `v73/`
`ewridge_parent_prior` match the current schema-74 fixture's continuation
`pred` and `weight_sum` to the bit, moving from their frozen un-decayed
continuation by at most `8.91e-3` (bound `1e-2`); bank `v72/` and `v73/`
`bank_parent_prior` keep `parent` and every prior spec's `weight_sum`,
`settled_frac`, and `withheld_reason` bit-identical while moving
`child_all` by `2.18e-3` (bound `3e-3`), `child_slopes` by `3.88e-3`
(bound `5e-3`), and `child_col` by `1.63e-2` (bound `2e-2`), with 0 other
cells; bank `v73/` `bank_held_prior` keeps `weight_sum`, `settled_frac`,
and `withheld_reason` bit-identical while moving `embargoed` by `4.68e-2`
(bound `5e-2`), `labelled` by `3.56e-2` (bound `4e-2`), and `ahead` by
`4.41e-2` (bound `5e-2`), with 0 other cells. Current schema-74 fixtures
regenerated: core `ewridge_parent_prior.rs` (1 of 350) and bank
`bank_parent_prior.rs`, `bank_held_prior.rs`, `bank_stale_prior.rs` (3 of
86); no `v73/` or older fixture touched.
`crates/rheon-core/tests/state_fixtures_parts/prior_units_802.rs` (`kept`,
`check`; with the ninety-seventh's, under which the kept state no longer
meets the current fixture's continuation) and
`crates/rheon-polars/tests/state_fixtures_extra/prior_at_read.rs` (`kept`,
`tier_a`, `split`) hold it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A seventy-fifth, the user's (granted 2026-12-12, for every fix adopting the
review of 2026-12-11: "You can grant an exception for all"; review
2026-12-11, TIME-02 / REG-04 and RUN-04; branch `rv-sequential-level`):
(1) `boundary::sup_inflation` replaces its 400-point midpoint quadrature,
25-point linear interpolation table, and silent `hi < 1e3` bracket cap with
exact inversion of the Student-`t` alternating series
`4 Σ_{k≥0} (−1)^k P(T_ν > (2k + 1)c)` via 26-term positive-weight
Cohen–Villegas–Zagier summation and a 5-panel Chebyshev curve (expanding
across finite `f64` and returning `NaN` on overflow rather than clamping),
and `special::student_t_sf` fixes large-`df` near-zero `1 − x` cancellation,
bounds the Cornish-Fisher shortcut to `|t| ≤ 10`, and handles `|t| > 1.34e154`
via `ln_beta_inc_far`; and (2) `corrchange(kind="sequential")` replaces
history-only Bartlett normalisation with finite-sample debiased pooled lag-0
variance combining history and monitoring rows (using online Pébay fourth
co-moments rebuilt from `Monitoring::rows` on load, scaled by the history's
debiased Bartlett autocorrelation ratio `ac_h = lrv_h / (lrv0_h · c_0(m, γ))`,
where `c_0(m, γ) = 1 − (2 / (m(m − 1))) Σ_{l=1}^{min(γ, m) − 1} (1 − l/γ)(m − l)`),
with pooled Satterthwaite degrees of freedom `ν_pool(k) = 2 / ((κ̂ − 1)/(I_h + I_k) + 4 Σ w_l² / I_h)`,
for both pairwise Fisher-`z` and `scalar=True`. Schema stays 74 (already
bumped from 73 for 2.2.0), adding optional trailing `Monitoring::lrv0`
(`#[serde(default, skip_serializing_if = "Vec::is_empty")]`). A change of
definition (tier (c)) for sequential `corrchange` monitoring states. Which
states move: only `v72/` and `v73/` core `corrchange_sequential` and
`corrchange_sequential_clock` (`v61..v71` `corrchange_sequential` remain
under exception 27, `NEW_STATISTICS`; `corrchange_sequential_realistic` is
saved between monitoring cycles with `monitoring = None` and continues to the
bit; all 348 other core fixtures, all 86 bank fixtures in `rheon-polars`, and
every released PyPI state from 1.0.0 to 2.1.0 continue to the bit). A kept
`v72`/`v73` in-progress monitoring state loads with empty `lrv0`, falling
back to `ac_h = 1` with debiased history variance for the remainder of its
active monitoring period (populating `lrv0` on the next cycle). Bytes: each
re-saves bytes that load back the same and differ from the current fixture's
bytes (tier (a)). Continuation, measured on macOS arm64 (2026-12-13): `v72/`
and `v73/` `corrchange_sequential` and `corrchange_sequential_clock` keep
`weight_sum` and `crit` bit-identical to their frozen continuations with
exact finite/NaN parity on every slot (zero flag flips), moving in
`|Δ| / (1 + |w|)` by at most `1.251605e-1` (`corrchange_sequential`, bound
`0.13`) and `8.505069e-2` (`corrchange_sequential_clock`, bound `0.09`).
Current schema-74 core fixtures regenerated: `corrchange_sequential.rs` and
`corrchange_sequential_clock.rs` (2 of 350), plus new schema-74 fixture
`corrchange_sequential_clock_monitoring.rs` (saved mid-monitoring at row 30
so `monitoring.{history, horizon, lrv0}` remain frozen after the calibrated
detector stopped false-alarming on rows 0..40 of `corrchange_sequential_clock`);
no `v73/` or older fixture touched.
`crates/rheon-core/tests/state_fixtures_parts/sequential_level.rs` (`kept`,
`check`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A seventy-sixth, the user's (granted 2026-12-16, in chat, after being told
that with a half-life and unit weights the default now opens earlier, 13
rows withheld against 45 on the test stream, and no longer withholds after
a time gap: 2.1.0 states continue as their release did except where the two
floors part; drafted 2026-12-15 with the user's decision of that day that
the default `min_weight` be compared with Kish's effective size, PLAN 753;
branch `kish-min-weight-753`; schema 75):
the default `min_weight` floor (a spec that gives none, whose default is
above 0) is compared with Kish's size `(Σw)²/Σw²` of the rows the fit is
read from, decayed (`Q ← λ²Q + w²`), windowed and per target as `n_eff` is.
`pa`, `ftrl`, `sgd`, `glm`, `expectile` without a window, `kalman` (per
target and shared), `kmeans` and `micro` keep `Σw²` beside each weight the
floor reads, as `kish` (`sqsum::Squares`), written only while the bank sets
the floor on; the other models in scope read sums they keep already, and a
model built or loaded in `rheon-core` alone keeps none. A change of
definition (tier (c)) for those eight models' states in a bank whose spec
gives no `min_weight`. A kept state of schema 74 or earlier has no `kish`,
and its rows are gone: each sum starts from the weight it is kept beside,
read as a count of rows (`Squares::set_on` from the weights), which is the
exact sum at unit weights without decay and otherwise reads Kish's size as
the weight until the rows after the load outweigh the history; every sum
after the load is exact, and every other field goes on. Which states move:
the bank fixtures whose specs give no `min_weight` to one of the eight
(`bank_conformal_scores`, `bank_diagnosed`, `bank_diagnostics_ext`,
`bank_pinned`, `bank_refit_64`, `bank_regression_variants`,
`bank_unstable`, in each kept set that has them); every core fixture, kept
or current, continues to the bit and re-saves the current bytes, since no
core state keeps the sums. Bytes: each such kept state re-saves bytes that
load back the same and differ from the current fixture's in the `kish`
sums alone (and the checksum over them) (tier (a)). Continuation, measured
on macOS arm64 (2026-12-15): every output of every kept bank fixture goes
on to the bit; the gate withholds on the same rows. A released file (1.0.0
to 2.1.0, `tests/test_released_state.py`) goes on as its release did but
on the rows where the two floors part, where one withholds below
`min_weight` and the other serves the fit at the same weight (`KISH_FLOOR`,
`_kish_floor_masked`): `lasso_split`'s 200 second-half rows, which the
release withheld because its decayed weight tops out below the floor, are
served. `ew_cov_full` (with `pca`) is declared moved against this build's
own run from the same stream: its components refresh once the floor is
met, so their cadence follows the first half's floor. Current fixtures
regenerated: all 87 bank fixtures (schema byte and checksum; 11 gain 26
`kish` sums, no other byte and no output moved) and all core fixtures
(schema byte), with 8 new core cases (`pa_kish`, `ftrl_kish`, `sgd_kish`,
`glm_kish`, `expectile_kish`, `kalman_kish`, `kmeans_kish`, `micro_kish`)
whose `kish` the layouts list holds non-empty; schema 74's sets kept as
`v74/` (368 core, 87 bank).
`crates/rheon-polars/tests/state_fixtures_extra/kish_floor.rs`
(`only_the_sums`, `tier_a`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

A seventy-seventh, **granted by the user** (2026-12-16, in chat, relayed by
the coordinator: "grant the saved-state exception for bank_robust_se_warming
(warm_huber)"; numbered after PLAN 753's seventy-sixth, granted the same day).
Proposed by PLAN 751's worker; not covered by the grant for review
2026-12-11's fixes, as 751 comes from the audit of fixed row counts, PLAN
744. The user's other answers the same day: the agreement gate commits on
one try that passes ("gate once", `AGREEING_TRIES = 1`); the short-group cost
and the default `refit_budget`'s capacity of about 1,280 pending groups are
accepted for now, `huber_refit_rows=500` the escape (PLAN 759-762 follow);
the version label 2.3.0 stands (superseded the same day: the user decided
that the whole of wave-2026-12-16 ships as 2.2.0, so the label is 2.2.0). `huber` and
`sgd(loss="huber")` specs that give no refit count now refit their first
rows adaptively (tries at `max(2k, 16)` learned rows and each doubling,
committed by the leverage rule and the split-sample agreement gate), where
2.1.0 and 2.2.0 refit at `max(500, 10k)` rows, off past 100 features;
`quantile` keeps that count (PLAN 751 (d)). A bank keeps the defaults it
resolved (`docs/VERSIONS.md`): an existing group's model holds its count of
500 in its configuration and refits there, to the bit; a saved `huber` or
`sgd(loss="huber")` spec of schema 74 or earlier loads with a new pin,
`refit_rule = "fixed"` (`spec::pinned`, `pin_released`, no schema bump:
schema 75 is unreleased), so a group the bank meets after the load takes the
same fixed count. A spec built now pins `"adaptive"`. No state layout
changes. The relaxation: a kept bank fixture whose case leaves a `huber`
refit to its default cannot save the current fixture's bytes of the same
case, which was built under the adaptive rule. Which states:
`v73..v74/bank_robust_se_warming` (its spec `warm_huber`; the four other
banks whose defaulted specs are all `quantile` convert as before). Each
loads, saves bytes that load back the same (tier (a)), holds `"fixed"` in
every `refit_rule` pin, and continues its frozen frames to the bit on every
field but those an earlier exception lets move since its schema
(`MOVED_SINCE`), which for `warm_huber` are not held to the current
fixture's, whose fit is the adaptive rule's. It supersedes, for that file,
the "current bytes but for" rules, which compare with bytes the kept state
can no longer reach. Current schema-75 fixture regenerated:
`bank_robust_se_warming` (and the four `quantile` banks back to their
fixed-count bytes). `crates/rheon-polars/tests/state_fixtures_extra/refit_fixed_kept.rs`
(`kept`, `tier_a`, `since`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`;
`spec::pinned`'s `a_schema_74_spec_keeps_the_fixed_refit` holds the pin.

A seventy-eighth, **granted by the user** (2026-12-17, in chat, relayed by
the coordinator: rule-5 exceptions 78, 79 and 80 granted, to ship in 2.2.0;
PLAN 778's exact form). Without decay (`Decay::decays()` false: a half-life
of infinity, or `lam` 1) a windowed model keeps each Kish sum `Σw²` the
window subtracts as a compensated pair: the plain sum, to the bit as
before, and beside it what each add rounded off (`sqsum::add_pair`,
Knuth's TwoSum), live and in each snapshot, so the window's sum is
`(Q − Q_u) + (lo − lo_u)`, the window's own rows' squares to a rounding of
the low parts (`sqsum::window_q`, with its error bound). It replaces the
plain difference wherever both pairs and the snapshot's row count are
there, and the count of rows (`sqsum::window_rows`, PLAN 778's fallback)
stays the last resort, read where the pair's bound is not under a
hundredth of the window's sum (a history some `1/(k²u)` times the window's
`k` rows) or no pair is kept. Under a decay no pair is kept: the snapshot's
`f²·Q_u` is rounded at the live sum's scale, which no low part recovers. A
change of no definition (tier (b)) and a layout change inside schema 75
(unreleased, so no bump): `EwCov` and `EwCovDiag` gain `q_lo`
(`Option<f64>`, last, skipped while `None`), `TargetMoments` and the
regressions' snapshots `q_lo` (one a target, skipped while empty),
`window::Moments` and `DiagMoments` `ql` (skipped while `None`), `marginal`
`qt_lo` beside `win` and its snapshots `qt_lo` (both skipped while empty).
Every state with a decay, or with no window, writes the bytes it wrote.
The checks refuse a low part that is not finite or of the wrong length,
and a snapshot's beside a live sum that keeps none (`Moments::low_part_follows`,
`AccSnap::lows_follow`, `marginal`'s snapshot check); a snapshot's left out
is one taken before the load, and loads (`state_repairs`'s
`a_low_part_of_the_wrong_length_is_refused` holds both).
Pairs are switched on by the model on each row (`keep_square_lo`), so a
state saved before them loads with none, keeps them from its next row at a
low part of 0, and snapshots taken from then hold them; a snapshot it held
at the load has none, and the window reads it as before (the plain
difference, the count where that keeps no digit) until it leaves. What
continues: every output of a decayed or unwindowed state to the bit, and of
a flat window's state to the bit while it reads the snapshots it held. What
moves: once a snapshot taken after the load is the window's boundary, every
read of the window's Kish size -- the `min_weight` floor's, `ew_cov`'s
unbiased variance (Bessel's factor at Kish's size), `marginal`'s `n_kish`,
`max_error_inflation` and the `pairwise` error sizes -- by the rounding
the plain difference carried, toward the exact sums: within 3 units in
the last place of the exact integer sums on a stream whose sums of squares
are past the doubles' integers, where the plain difference was up to 6
off (`the_window_kish_size_is_exact_where_the_squares_round`), and from the
count to the size past a heavy row (35.16 against 39,
`the_window_kish_size_is_exact_past_a_heavy_row`, heavy weights `7.5e7` to
`1e13`). The relaxation: none of a kept fixture's checks. No kept fixture's
state takes the new forms (the windowed cases decay, at half-life 10, and
no bank fixture's spec is a window without one: regenerating either
crate's current set rewrote none), so each kept set converts, continues
and re-saves as before; the layout is frozen by six
new current fixtures, `lasso_window_flat`, `ewridge_window_flat`,
`ew_cov_window_flat`, `ew_class_window_flat` (full), `_flat_diag` and
`marginal_window_flat` (weights 0.7 of the cases' so the squares round:
every low part present and some not 0, live and in a snapshot, held by
`a_flat_windows_low_parts_are_written_by_a_fixture`, which holds too that
the decayed windows write none). Cost, measured on a dev-wheel build
(200,000 rows, 5 features, window 200 with a snapshot every 10, uneven
weights, best of 5, load 4 to 14): the state 249 bytes more (`ew_cov`), 520
(`marginal`, two targets), 569 (`lasso`), 757 (`ew_class`, three classes)
and 758 (`ewridge`, two targets), 8 bytes a sum and 8 a snapshot a sum
and the keys' names; no time a row was measurable (`ewridge` 1,280 against
1,282 ns, `lasso` 1,090 against 1,094, against the same build with the
pairs switched off; `ew_cov` 222 against 220, `ew_class` 941 against 931,
`marginal` 174 against 178, against a half-life of `1e300`, whose factors
are 1 to the bit and which keeps no pair); a decayed model
pays a test of an `Option` a Kish add. `EwRidge` grows 32 bytes inline (912
to 944, `Acc` 440 to 456; the footprint test's caps raised). Tests:
`sqsum`'s `a_pair_is_the_plain_sum_and_its_rounding` (the high part `add`'s
to the bit, the pair the exact integer sum), `a_windows_sum_from_the_pairs_and_both_sides_of_its_bound`,
`a_pair_is_kept_at_the_sums_scale`; `kish_window.rs` in `model_contract`
(above, and `under_decay_a_heavy_rows_window_reads_the_count`); the CE6b
tests of `ew_cov` and `marginal` now hold the size from the pairs without
decay and the count under one.

A seventy-ninth, **granted by the user** (2026-12-17, in chat, relayed by
the coordinator: rule-5 exceptions 78, 79 and 80 granted, to ship in 2.2.0;
PLAN 779, the second half of the user's decision 1 of 2026-12-16). The
stamp form (`carry=False`) of `cross_rank(closed="left")` in a grouped stream
ranks a row in its group's place in the stamp before: among the other
groups' members there and the row, null where no other group has one
(`order::rank_in_place`), as the carried form already did. It ranked the row
as though added to every member, its own group's among them. A change of
definition (tier (c)) and a layout change inside schema 75 (unreleased, so
no bump): `Cross` gains `open_groups` (per `"left"` rank, each open row's
group, beside `open_rows`) and `prev_groups` (per `"left"` rank, the stamp
before's members as `(group, value)` sorted by group and value), both
`#[serde(default)]` and left out of the file where every operator's is
empty (every state without a grouped `"left"` rank writes the bytes it
wrote). A list is kept only while every row of the open stamp has its
group, so a stamp a state saved before was inside closes with no
`prev_groups`, and the stamp after it reads the old rule
(`left_rank` falls back to `order::rank_of`); an ungrouped stream keeps
none and reads the old rule always, where there is no place to take. The
check (`Cross::groups_kept`) refuses lists that are not the rows' (a group
not met, a member the table does not count, out of order, an open row's
group missing). Cost: 8 bytes an open row and 16 a stamp-before member more
in the state cap's count (`check_row`), and about 14 ns a row (+11%) on a
grouped `"left"` rank of 50 groups a stamp (133 against 120 ns a row,
dev-wheel build, the old rule timed on the same build by reading the stream
as ungrouped; 1,000,000 rows, best of 5, load 6 to 10). A zero-weight row
under `like=` is ranked in its group's place too, in both forms
(`Cross::query_zero_weight` and `Carry::peek` take its group; the carried
form's peek had read the row beside its group's carried value). What
continues: every other operator of a kept window state, to the bit, and the
rank's rows that the state held across the save (their values were read
before it). What restarts: the rank reads the new rule from the second
stamp after the load. The relaxation: a kept state's continuation of the
rank is held to its frozen frame through the first stamp after the load and
to the current fixture's from the next; and it re-saves bytes (tier (a):
they load back the same) that lack the two lists and differ from the current
fixture's, in a state of 74, only in the held rows' rank values (the old
rule's, read before the save) and the checksum. Which states:
`v72..v74/with_windows_cross` and `v73..v74/with_windows_like_weight`.
Current fixtures regenerated: `with_windows_cross` and
`with_windows_like_weight` (both lists non-empty, held by
`the_cross_fixture_freezes_every_form_of_its_state`).
`crates/rheon-polars/tests/state_fixtures_extra/cross_left_rank.rs`
(`tier_a`, `since`) holds it; the rule by
`a_row_in_its_groups_place_ranks_as_the_last_row_of_the_others_with_it`
(`order.rs`, against `read` on the other groups' members and the row, every
method and direction), `a_left_ranks_groups_are_its_rows_and_a_state_without_them_loads`
(`cross.rs`), and in Python `test_left_ranks_the_row_in_its_groups_place`,
`test_a_left_rank_replaces_its_groups_value_in_the_stamp_before` (the worked
example), `test_a_left_rank_without_a_group_ranks_the_row_beside_the_stamp_before`
and `test_a_zero_weight_row_reads_its_left_rank_in_its_groups_place`
(`tests/test_cross.py`, SciPy's `rankdata` of the other groups' values and
the row), and the carried zero-weight case in `tests/test_cross_carry.py`.

An eightieth, **granted by the user** (2026-12-17, in chat, relayed by the
coordinator: rule-5 exceptions 78, 79 and 80 granted, to ship in 2.2.0; PLAN
780, `hst-window/FABLE.md` D1). `half_space_trees`' `n_eff` (emitted as
`weight_sum`) and its `min_weight` floor read the weight of the profile a row
is scored against (hard rule 8): the reference profile's root mass, on the
row that finds a clock period closed the root mass of the working profile it
swaps in, and in the first window, before any reference, the weight learned
so far (`HalfSpaceTrees::reference_weight`). They read every learned row's
weight since the start, so a clock period that held one row scored the 250
rows after it against that row at a `weight_sum` past 600, which no floor
withheld. A change of definition (tier (c)) for every `half_space_trees`
state. No field changes: `w_sum` is kept (the first window's weight, the
scale its sampled buffer is replayed at, the share its out-of-range notice
reads), so no layout changes and no schema moves. What continues: every
score to the bit, wherever the floor is not met or missed by the two
readings alike (every kept fixture's case sets `min_weight = 0`, so every
score); the state bytes, to the bit. What restarts: `weight_sum` reads the
new definition from the first row after the load (16 of 16 rows in each kept
core case past its first window, 6 of 16 in each warming case). The
relaxation: a kept core state's frozen continuation holds the old
`weight_sum` (row 0 after the save: 17 against the frozen 41.5 in
`v72/half_space_trees`), so its `n_eff` is held to the current fixture's
rather than its own frozen frame; and a kept bank's `last_row.n_eff` of a
detector's group (the weight its last row reported, saved by the old build)
keeps the old number until that group's next row, so the bank re-saves
bytes that differ from the current fixture's there alone (and in the
checksum, and in a bank of 74 in the `kish` sums the seventy-sixth starts
from the weights). Which states: core `v72..v74/half_space_trees`,
`half_space_trees_warming`, `v73..v74/half_space_trees_clock`,
`v74/half_space_trees_learned` and `half_space_trees_learned_warming` (each
loads, re-saves the current fixture's bytes, goes on to the bit in its
scores and to the current fixture in `weight_sum`); bank
`v72..v74/bank_bandit_anomaly` and `v74/bank_pinned` (each loads, saves
bytes that load back the same (tier (a)), differs from the current
fixture's bytes only as above, and goes on to the bit in every field but
the detector spec `hst`'s `weight_sum`, held to the current fixture's).
Current fixtures regenerated: the five `half_space_trees` core cases
(`n_eff` alone; state bytes and scores unchanged) and `bank_bandit_anomaly`,
`bank_pinned` (`weight_sum` of `hst` and its last row's record).
`crates/rheon-core/tests/state_fixtures_parts/hst_reference_weight.rs` and
`crates/rheon-polars/tests/state_fixtures_extra/hst_reference_weight.rs`
(`since`, `tier_a`) hold it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`; the
rule itself is held by `n_eff_and_min_weight_read_the_reference_periods_weight`
(`hst/clock_tests.rs`, both sides of a floor of 20) and the contract's
`half_space_trees` probes (`probe_windowed` past the first window; inside
it, `probe_with` under `NO_DECAY`, the rows learned).

An eighty-first, **granted by the user** (2026-12-18, in chat, relayed by the
coordinator: "The rule-5 exception for the glm fixtures is GRANTED. It is
rule 5's 81st"; PLAN 782, `glm-gate-782/fable/FABLE.md`). Widened by the user on 2026-12-18, once the ridge in row units had moved the kept states by up to 0.099 where the first grant saw 3e-3: "Yes" to holding continuation within 0.15 of `1 + |frozen|`. `glm` reads its
rows at their weights over their own size `u = Q/d` (`Q = Σ λ^(2 age) w²`,
`d = Σ λ^(2 age) w`, so the rows sum to Kish's size): the identification
gate's `s²` and `se_eta`, the error inflation, the dispersion's count and
the degrees of freedom a refit hands it, the refit's precision check, the
observed events' bound, the Tweedie zero bound's mean and the second-order
term. Its ridge is `R` pseudo-rows of the same size, `R u` on each slope's
spread (`u` leaves the decay out, so at weights of 0 and 1 it is 1 and the
ridge `R`, to the bit, under any half-life). Read at the weights as
precisions, weights times `1e-3` withheld 2,518 to 3,000 rows of 3,000
where 15 to 51 were withheld at weights of 1; with the ridge in pseudo-rows
of weight 1, the same weights made the default ridge a thousand rows' worth
and `η̂ ± 1.96 se_eta` covered the true `η` 61% to 72% of the time. A change
of definition (tier (c)) for every `glm` state whose rows weighed other
than 0 and 1. One field: `w_target_sq` (`Squares`, `#[serde(default)]`,
skipped while off), `Q` kept from the first row whose weight is neither 0
nor 1, started from `d`; where the floor keeps Kish's sums (`kish`, schema
75) `Q` is read there and `w_target_sq` stays off, so one sum of squares is
kept, never two. No schema moves: a state without the field loads with it
off. What continues: every state whose rows all weighed 0 or 1, to the bit
(`weights_of_zero_and_one_keep_no_squares`, `glm/weight_scale_tests.rs`);
every state's `n_eff`, to the bit. What restarts: a state saved before,
with other weights, starts `Q` from `d` on its first such row after the
load, so `u` (and the ridge) reads 1 for its history and moves with the
rows after it; a state with the floor's `kish` sums reads its history's own
`u` from the first row after the load. Every fixture case's stream weighs
rows 0.5, 1, 2.5 and 0, at a half-life of 10 rows, where `u` comes to 1.39
and the ridge to 1.39 pseudo-rows against a Kish size of about 14, so every
`glm` case moves. The relaxation, on the kept states: each loads, re-saves
bytes that load back the same (tier (a)), goes on to the bit in `n_eff`, and
is held to its frozen continuation within 0.15 of `1 + |frozen|` in every
prediction (not to the bit, and not to the current fixture's, whose state
holds `Q` from the start), with at most one prediction a case withheld or
served anew beside those the seventy-second exception withholds. Measured
(`|got − frozen| / (1 + |frozen|)`, 16 rows after the load; the kept sets
are `v72/` and `v75/`, the set PLAN 763 copied before schema 76, since PLAN
791 deleted `v73/` and `v74/`, which held the same `glm` cases): `v72/glm_refit`
0.099, `v72/glm_adaptive` 0.099, `v75/glm_adaptive` 0.0079 and its
second target served on row 15 where the frozen frame withheld it,
`v75/glm_null_target` 0.084, `v72/glm_poisson` and `v75/glm_poisson` 0.082,
`v72/glm_refit_clock` and `v75/glm_refit_clock` 0.079, `v75/glm_refit`
0.078, `v75/glm_kish` (with the floor's sums) 0.065, `v72/glm_binomial` and
`v75/glm_binomial` 0.054, `v72/glm_refit_done` and `v75/glm_refit_done`
0.050, `v75/glm_cadence_first_period` 0.040, `v75/glm_adaptive_midway`
0.036, `v75/glm_raw_ridge` 0.022, `v75/glm_standardized_gamma` 0.018,
`v72/glm_gamma_draws` and `v75/glm_gamma_draws` 0.017,
`v75/glm_standardized` 0.016, `v72/glm_level` and `v75/glm_level` 0.015,
`v75/glm_cadence` 8.1e-6, `v72/glm_cap` and `v75/glm_cap` none (26 cases,
`RHEON_PRINT_MOVES=1`); re-measured 2026-12-19 when PLAN 788 moved the ridge from `R u`
to `R` rows of the rows' decayed mean weight `m = Σλ^a w / Σλ^a` (a kept
state reads `m` at 1 for its history, as it reads `u`): every case within
0.0257 (`v72/glm_refit`), no prediction withheld or served anew, `glm_cap`
none, and the bound held is 0.03 (`state_fixtures_parts/glm_own_size.rs`); from the first row
of weight 0.5 or 2.5 after the load (rows 1 to 5), 13 to 28 of each case's
32 predictions (one target in `glm_binomial`). The current set's frozen
continuations, before they were regenerated, moved the same way and from
the same rows, `glm_kish` (with the floor's sums) by 0.065 from row 2.
Current fixtures regenerated: all seventeen `glm` cases (`glm_adaptive`,
`glm_adaptive_midway`, `glm_binomial`, `glm_cadence`,
`glm_cadence_first_period`, `glm_cap`, `glm_gamma_draws`, `glm_kish`,
`glm_level`, `glm_null_target`, `glm_poisson`, `glm_raw_ridge`, `glm_refit`,
`glm_refit_clock`, `glm_refit_done`, `glm_standardized`,
`glm_standardized_gamma`); each but `glm_kish` now holds `w_target_sq`, and
against the fixtures before them their 16 continuation rows' predictions
moved by up to 0.35 relative (`glm_binomial`), the fit having learned its
whole stream under the new ridge. Released files: `tests/test_released_state.py`
declares `("full_glm", "2.2.0")`. `crates/rheon-core/tests/state_fixtures_parts/glm_own_size.rs`
(`kept`, `check`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`;
the rule by `glm/weight_scale_tests.rs` (weights times `2^±10` to the bit,
times `1e-3` and `1e3` the same nulls with predictions and `se_eta` within
1e-9, the ridge as given), `test_se_eta_is_the_weighted_fits_sandwich`
(statsmodels' `var_weights` HC0 sandwich) and the extended
`test_se_eta_covers_the_true_linear_predictor` in
`tests/test_second_opinion_glm.py`.

An eighty-second, **granted by the user** (2026-12-18, in chat: "Yes" to
keeping the old defaults and continuing to the bit in place of converting
to the new fixtures' bytes; drafted by PLAN 763's worker; the eighty-first
is `glm`'s, PLAN 782). The user decided
(2026-12-18, in chat, relayed by the coordinator) that `rls` and a
linear-Gaussian `kalman` gate by default on `ewridge`'s bound at `√2`
(`max_error_inflation`, `error_inflation_form = "bound"`), and that released states keep their pinned default and continue
to the bit, as 751's `refit_rule` did. A change of default and of layout
(schema 76). Since task 901 (2026-12-23) the gate is a start gate: once open
it stays open until a restart (the user, 2026-12-23: this gate counts all
data since the start and stays open once passed, an exception to rule 8,
which `min_weight` keeps). The bound is read at `n = max(min(N, M / w̄),
s₁² / s₂)`. `N = Σ min(1, w / w̄)` counts the rows learned since the fit
started, unaged, each at most once, `w̄` the decayed mean weight at the row's
own time. `M = Σ min(w, w̄)` over the mean weight now is the same rows at the
weight of now, so rows far lighter than those after them stop counting.
`s₁² / s₂` is Kish's size of the rows the fit holds at their decayed weights,
`main`'s gate before 901, so `rls` opens no later than that gate would, and
`kalman` no later at the same `e` on a covariance of the target's own.
`kalman` reads all of them on a target's own rows, under `share_p` too. The
default floor beside the gate is `k_total` rows on `rls`, and 0 on `kalman`,
whose weight fades at the noise estimate's memory and not the coefficients';
with the gate off or under `"per_row"` it is `k_total` on both. `rls` keeps
its gate's form and its start, `kalman` a start and the two sums of the rows
held a target and the rows' weight a covariance while one waits, each
written only under the bound; a start is two sums while closed (`N` and `M`),
and it and the rows held are nil once open. A
76 of a development build held two aged sums there and is refused: no
release carried it. What
continues: every saved state, to the bit. A bank of 74 or 75 holds its
specs' `max_error_inflation = inf` pin already and loads with the form it
read pinned beside it (`error_inflation_form = "in_sample"` on `rls`,
`"per_row"` on `kalman`; `spec::pinned`, `pin_released`,
`GATE_FORM_PINNED_FROM_SCHEMA`); one before 74 takes 2.1.0's pins, which
now include `rls`'s form (2.1.0 read the in-sample form without a key).
So the default floor stays, the gate stays off, an existing group's model
(no `inflation_form`, no `gate`) reads what it read, and a group met after
the load is built in the same form. A core state of 75 or earlier converts
exactly: its model reads the in-sample or per-row form, which is the
current fixture's of the same case (the bound's forms are new cases,
`rls_bound`, `kalman_bound`, `kalman_bound_root`, `kalman_bound_shared`
open, `rls_bound_start`, `kalman_bound_start`, `kalman_bound_shared_start`
closed, `kalman_bound_shared_late` one of each).
The relaxation: a kept bank fixture with an `rls` or a linear-Gaussian
`kalman` spec that leaves `error_inflation_form` to its default cannot save
the current fixture's bytes of the same case, which was built under the
bound's pins and gates those specs' rows otherwise. Which states (14 cases,
29 files, in the kept sets PLAN 791 left: 61 to 64, 67, 72 and 75):
`bank_reset`, `bank_reset_held` (v64, v67, v72, v75; spec `reset`);
`bank_drift_kinds` (v72, v75; `cusum`, `adwin`, `ddm`, `eddm`, `kswin`);
`bank_conformal_scores` (v72, v75; `p_clock`); `bank_constrained`
(`rls_con`); `bank_drift_ranges` (`fixed`, `window`, `ddm_sigma`);
`bank_kalman_extras` (`lin_extras`); `bank_label_clock` (`labelled_ts`);
`bank_since_2_0` (`state`, a `kalman` with an explicit `q`);
`bank_smoothed` (`smoothed`); `bank_smoothed_embargo` (`kalman_emb`), each
v72, v75; `bank_robust_se_warming` (v75; `warm_rls`); `bank_smooth_span`
(v75; `kalman_span`, `kalman_span_emb`); `bank_pinned` (v75; `clocked`).
Written with 69 files over v64..v75; the sets of 65, 66, 68 to 71, 73 and
74 went with 791 (counted from `gate_form_kept::specs` on the merged tree,
2026-12-18). Each
loads, saves bytes that load back the same (tier (a)), holds a released form
in its pins, and continues its frozen frames to the bit on every field, the
named specs' fields held to the kept frames rather than the current
fixture's. It supersedes, for those files, the "current bytes but for"
rules (`hac_review`, `robust_cover`, `kish_floor` and the like), which
compare with bytes the kept state can no longer reach. Current schema-76
fixtures regenerated: every bank case (the version); the cases above also
move their specs' pins and, where the gate now withholds, `pred_*` and
`withheld_reason`. `crates/rheon-polars/tests/state_fixtures_extra/gate_form_kept.rs`
(`specs`, `kept`, `tier_a`, `since`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`;
`spec/gate_form_tests.rs` holds the pins.

Task 793 (2026-12-18) adds no exception. It freezes, in the kept sets, the
files that released builds wrote of forms whose frozen copies were in the
sets PLAN 791 deleted (each made by the release's own build at its tag),
and holds each to an exception that already relaxes that model's check:
`v64/corrchange_window` (1.4.0's ring before the renumbering) to the
ninth (`RENUMBERED`, schema 65 or earlier); `v64/ew_class_diag` (1.4.0's
whole co-moments) converts to the current bytes exactly, under no
exception; `v64/hmm_diag` (1.4.0's) to the twenty-second, and
`v67/hmm_full` and `v67/hmm_full_narrow` (2.0.0's co-moments, the wide one
taken up as its factor) to the twentieth and twenty-second
(`UNDER_THE_PRIOR`);
and from 2.1.0's build, `v72/quantile_uneven` to the forty-ninth
(`SQUARES_FROM_LOAD`), `v72/hoeffding_tree_classifier_sparse` to the
fifty-sixth (`W2_SEEDED`, its bound of 3e-4) and the fifty-ninth (`brier`),
`v72/kalman_tied` to the seventy-third (`kalman_discount`),
`v72/corrchange_sequential_clock_monitoring` to the seventy-fifth
(`sequential_level`, the `_clock` bound of 0.09; it moves 6.58e-2) and
`v72/glm_null_target` to the eighty-first (`glm_own_size`; 8.4e-2 against
0.15). Six more files 2.1.0 wrote fail every existing relaxation and are not
kept, pending the user's decision (each loads and re-saves bytes that load
back the same; measured on macOS arm64): `ew_cov_lw_far` and `pca_far`
continue their frozen continuations to the bit but cannot convert to the
current bytes, their sums already past the doubles' range in 2.1.0's own
state (`ew_cov_lw_far`'s fourth moment is infinite); `gmm_tied_pair` goes
on 4.6e-15 of `1 + |pred|` from its frozen continuation; `spectral_ls_level`
and `spectral_window_level` go on with numbers on 56 and 28 slots where
2.1.0 went on with none, and the second's `weight_sum` moves;
`expectile_ridge_no_intercept`, under the fiftieth's definition, moves 0.134
against its bound of 1e-5 (a ridge of 0.3, not 1e-6).
Task 797 keeps four of the six under the exceptions below and the fiftieth
as widened above; `spectral_ls_level` and `spectral_window_level` stay out
(a defect in today's reading of a state at a level, PLAN 796; their
exception is not yet granted).

An eighty-third, **granted by the user** (2026-12-18, in chat: "Exception
granted, everything in the current project will go into the next minor
version"; PLAN 797, Fable's triage
`.claude/coord/released-forms-793/fable/TRIAGE.md`, items 1 and 2).
`v72/ew_cov_lw_far` and `v72/pca_far` (`rheon-core`) are 2.1.0's own files
of a case saved five rows after a value at the input bound, written by
2.1.0's build at its tag (PLAN 793). 2.1.0 kept the fourth moments as plain
sums, so that value's fourth power had left the doubles before the save:
`ew_cov`'s Ledoit-Wolf `shrink.fourth.f` is infinite and its `t` at
`1e298`, and `pca`'s `fourth` is `[f64::MAX; 3]`, 2.1.0's clamp (the bugs
PLAN 646 and 680 fixed by keeping the sums at a power of two of their own,
`s` and `fourth_scale`). The information is not in the state, so no loader
can give the current fixture's bytes. Each loads as it was and goes on as
2.1.0 did, to the bit: `ew_cov`'s first learned row finds `f` not finite
and restarts the fourth moments at a power `s > 0` (646's CHANGELOG entry: a
state whose `F` had already left the doubles restarts its fourth moments at
the next row), and its intensity reads 0, 2.1.0's own reading, until the
far row decays out of `C`, where the definition gives 1; `pca`'s plain step
runs from the clamped moments, 2.1.0's arithmetic (680's entry: one whose
moments were held at the largest double goes on from that moment). Tier
(b), kept to the letter. The relaxation is of the conversion check alone:
each state is held to loading, to re-saving bytes that load back the same
(tier (a)), to not being the current fixture's bytes, and to its frozen
continuation **to the bit** (unrelaxed); converted, `ew_cov_lw_far` is the
current fixture's but for `fourth` (`t`, `f`, and the absent `s`) and the
last refresh's decomposition of the shrunk matrix, `eig` and `loadings`
(2.1.0 read an intensity of 0 from its non-finite sums, the current fixture
1: every variance `tr/3`, loading arbitrary); `pca_far` is the current
fixture's on `cfg`, `moments`, `q_sum` and the envelope exactly, with
`fourth` and `fourth_scale` not compared, `vals[j]` and the `j`th row of
`rows` within 4 ulps for each component at or above `ε vals[0]` (here the
first: `rows[2]` one ulp apart, `vals[0]` equal), and the components below
the far one's rounding not compared (`vals` 2.32 and 0.13 against 0.70 and
0.087, both withheld as not separated in both continuations; 681's Jacobi
rows, whose CHANGELOG entry says so). Two guards keep the relaxation from
hiding a loader's fault: the kept sums must be the overflowed ones
(`ew_cov`'s kept `fourth.f` not finite; every kept `pca` `fourth[j]` equal
to `f64::MAX`), so a finite state can never use it; and `ew_cov`'s restart
must have run by the continuation's end (`fourth` finite with `s > 0`).
Measured 2026-12-18 on macOS arm64 (PLAN 797's build): both continue to
the bit; the converted states differ from the current fixtures in exactly
the fields named. Schema 72 only.
`crates/rheon-core/tests/state_fixtures_parts/far_sums.rs` (`kept`,
`check`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

An eighty-fourth, **granted by the user** (2026-12-18, in chat: "Exception
granted, everything in the current project will go into the next minor
version"; PLAN 797, Fable's triage, item 3). `v72/gmm_tied_pair`
(`rheon-core`) is 2.1.0's own file of a tied mixture of two components,
written by 2.1.0's build at its tag (PLAN 793). PLAN 641 changed how the
tied covariance is carried (`pooled`, each row adding each component's
step) and not what it is, the within-component scatter, which is the total
less the components' spread exactly: tier (b), no field read under another
meaning. The loader (`pool_total`) forms `pooled` once from the saved
`total` in 72's arithmetic, so the first read after the load is 2.1.0's to
the bit; from the first learned row's step the two arithmetics part by
their rounding. The relaxation: the state loads, re-saves bytes that load
back the same (tier (a)) and is not the current fixture's; converted, it is
the current fixture's field for field with every float within **1e-14** of
`1 + |x|` (measured 2.4e-16: six numbers of `pooled` a few ulps, one
component's `v[2]` one ulp, `m_lo` by `3e-21`); its continuation's row 0
(read before the first step; the case's first row after the save weighs
2.5) and `weight_sum` on every row are the frozen continuation's to the
bit, and every other number within **1e-13** of `1 + |frozen|` of it
(measured **4.6e-15**, 4.580667e-15, macOS arm64, 2026-12-18, PLAN 797's
build; 2.1.0's frozen continuation and the current fixture's, two
arithmetics of one quantity from row 0, part by 4.4e-15). 641's CHANGELOG
entry states the bound. Schema 72 only: `v75/gmm_tied_pair`, 2.2.0's
already `pooled`, continues to the bit and stays held to it.
`crates/rheon-core/tests/state_fixtures_parts/tied_pooled.rs` (`kept`,
`check`) holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

An eighty-fifth, **granted by the user** (2026-12-18, in chat: "Exception
granted", relayed by the coordinator; drafted by PLAN 795's worker; the
eighty-third and eighty-fourth are two 2.1.0 cases on another branch). From
795 a `kalman` re-map that cannot carry a slot -- its scale moved by more
than a factor of `REMAP_LIMIT` (1024) either way, its mean by more than 1024
of the anchor's scale, or one of its own numbers (`b_i a_i`, `P_ii a_i²`,
the factor's `a_i C_i·`) not finite -- re-opens that slot: its coefficient
and its row and column of `P` go to 0, the other slots are re-mapped, and
the next row that observes the target sizes it again at its prior. 2.2.0
refused such a re-map whole and kept `b` and `P` as numbers of the new
coordinates, which reads the slot's variance `a_i²` times too small and,
with no process noise, pinned the slope for good (a feature whose first two
values fell within about 2e-3 of its spread: -0.01 against a truth of 2
after 3,000 rows). A change of definition (tier (c)). What continues: every
saved state loads, re-saves its own bytes and goes on under the new rule; a
slot a released state already holds pinned stays as it was saved (a
collapsed variance cannot be told from a converged one by reading a state),
and any later re-map past the limit re-opens. The relaxation: the kept
fixture `v75/kalman_smooth_break` (its case steps a feature of 1e7 on
purpose, so its build passes through such a re-map) cannot save the current
fixture's bytes of the same case, whose slot this build re-opened on the
same rows. It loads, saves bytes that load back the same (tier (a)), and
goes on to its frozen continuation to the bit. `v72/kalman_smooth_break`
was already held to tier (a) alone (`kalman_discount::kept`). The current
schema-76 `kalman_smooth_break` is regenerated. `REOPENED_SLOT` in
`crates/rheon-core/tests/state_fixtures.rs` holds it, in
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

An eighty-sixth, **granted by the user** (2026-12-18, in chat, relayed by
the coordinator: "Exception granted, follow your reco"; PLAN 798, closing
PLAN 794's spectral items; Fable's triage, items 4, 5 and 9,
`.claude/coord/released-forms-793/fable/TRIAGE.md`; numbered 86th at merge (granted as the 87th, 2026-12-18)). Which states:
2.1.0's own files of `spectral_ls_level` and `spectral_window_level`, kept
in `v72/` since task 798. Both series sit at a level (`1e6`, `2e6`) with a
spread of a few units; 2.1.0 kept raw sums whose `S − B²/A` its guard read
as no spread, and withheld every read, though the state's own doubles hold
the spread to `6.6e-7` and `7.3e-6` of its value. Since PLAN 796 the
Lomb-Scargle `detrend` sums are anchored and read the spread, and since
PLAN 798 a spread the linear sums certify restarts rather than flattens: a
change of definition (tier (c)), under which what 2.1.0 read as null is the
power of the rows. What continues: the state loads and re-saves bytes that
load back the same (tier (a)); its `weight_sum` is the current fixture's
continuation's to the bit (2.1.0's frozen continuation's without a window;
under one the weight of the window cut at the row read, the fifty-seventh
exception's rule, which moves `spectral_window_level`'s on rows 0, 1, 2, 11
and 14). The relaxation: its predictions are held not to its frozen
continuation (null throughout) nor to the bit of the current fixture's, but
to the current fixture's null pattern, but for the rows before the first
read with a number, where 2.1.0's state has learned no row it can read
about an anchor (`spectral_ls_level`'s rows 0 and 1, 8 slots, null as
2.1.0's), and each number within a bound of `1 + |current|` of the current
fixture's: `2e-7` for `spectral_ls_level` (measured `1.14e-7`, `1.88e-6`
relative) and `5e-4` for `spectral_window_level` (measured `3.89e-4`,
`9.30e-4` relative, on the rows before the loaded blocks leave the window;
32 numbers, as the current fixture's), the rounding 2.1.0's raw sums
carried. Neither converts to the current bytes (2.1.0's sums are not
anchored). Measured on macOS arm64 on the build of task 798, the same
figures as task 796's build. `crates/rheon-core/tests/state_fixtures_parts/spectral_level_kept.rs`
holds it, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.

An eighty-seventh, **granted by the user** (2026-12-18, in chat, relayed by
the coordinator: "Switch", to the choice between keeping the old reading
for saved states and switching them to the new one; PLAN 788; widened the
same day by the coordinator's relay to `rls` and the models whose prior or
ridge moves the same way, and re-measured 2026-12-19 when the unit became
the plain mean on Fable's answer, `.claude/coord/prior-units-788/fable/ANSWERS.md`).
Every prior, ridge and step stated in rows reads a row at the stream's own
size, the rows' decayed mean weight `m = Σλ^a w / Σλ^a` over the rows that
carried (`pa`, `sgd`), taught (`ftrl`, sum-scale `ewridge`, `huber` and
`quantile`) or were learned by (`rls`, `krls`) the target, the row in:
`pa`'s `tau` takes `min(w/m, 1)` where it took `min(w, 1)`; `ftrl`'s
gradient is `(p − y)·z·w/m`, and its Fisher term `(z·w/m)²`; `sgd` reads
`w/m` in its gradient, its rate's cap, the level's running-mean switch
`lr·W/m < 1` and `inv_scaling`'s rate `lr/(1 + λW/m)^p`; `rls`'s prior is
`δ T m` (held in the factor at the mean it was last sized at, `sized`, and
re-sized when `√δ T |m − sized|/m > 0.001 √(W/m)`); `krls`'s ridge is `r m`
(added at the solve under a decay, held and re-sized by the same rule
without one and in a window); the sum scale's ridge is `ridge T m_j`. Read
at the weight itself, a factor on every weight was a factor on the
learning rate and on every prior's worth; read over `m`, weights times
`2^±10` move nothing to the bit, and times `1e-3` or `1e3` within 1e-9
(1e-4 where a lazy re-size can fall a row apart). A change of definition
(tier (c)) for every such state whose rows weighed other than 0 and 1.
Fields, each `#[serde(default)]` and written only while some mean is not
1: `own_size` (`pa`, `ftrl`, `sgd`, sum-scale `ewridge`, `huber`'s sum
unit; one per target), `prior_unit` (`rls`: `mean` and `sized`), `unit` and
`sized` in `krls`'s dictionary, `sized` in its window. `m` is kept as the
mean itself, `m ← m + (w − m)/(λW/m + 1)`, so it is exactly 1 at weights of
0 and 1. No schema moves: a state without the fields loads with every mean
at 1, the prior and ridge sized at 1. What continues: every state whose
rows all weighed 0 or 1, to the bit; every state's `n_eff` and Kish sums,
to the bit; an `sgd` state saved before its step's cap (`legacy`) keeps the
weight in its own units, to the bit. What restarts: a state saved before,
with other weights, reads the mean at 1 for its history and goes on under
the new reading from its fit as saved, the mean moving from its first
weighted row after the load. Every fixture case's stream weighs rows 0.5,
1, 2.5 and 0, so every case of these models moves but `sgd_unstable` (and
`sgd_tiny_weights`, until the hundred-and-thirteenth). The relaxation, on the kept core states (the kept sets
61 to 64, 67, 72 and 75): each loads, re-saves bytes that load back the
same (tier (a)), holds `cfg`, `w_sum`, `w_target` and (`pa`, `ftrl`,
`sgd`) `kish` as the current fixture's to the bit, goes on to the bit in
`n_eff`, withholds and serves every prediction as its frozen continuation
does, and is held to that continuation in every prediction (and `sgd`'s
Huber scale) within 0.1 of `1 + |frozen|` for `pa`, 0.15 for `ftrl`, 3.2e-2
for `sgd`, 3e-2 for `krls`, 1e-3 for sum-scale `huber`, and to the bit for
`rls`, but for the three cases the hundred-and-thirteenth names. Measured (`|got − frozen| / (1 + |frozen|)`, macOS arm64,
2026-12-19, `RHEON_PRINT_MOVES=1`, `.claude/coord/prior-units-788/fixtures_moves.log`):
`pa` at most 0.092 (`v61/pa_warming`), `ftrl` 0.149
(`v72/ftrl_standardized`), `sgd` 0.031 (`v61/sgd_warming`), `krls` 0.028,
`huber_sum` 6.8e-4, `rls` none (no row of the continuations is due a
re-size, but for `v75/rls_tiny_weights` since the hundred-and-thirteenth). The kept banks (`bank_regression_variants`, specs `pa_avg` and
`sgd_var`; `bank_krls`; `bank_label_clock`, `bank_constrained`,
`bank_robust_se_warming`, whose `rls` specs moved): each loads, re-saves
bytes that load back the same, differs from the current fixture's state
only in the moved specs' fits (`beta`, the averaged and elastic-net sums,
`own_size`; `rls`'s factor, solve and `prior_unit`; `krls`'s factor,
solve, `unit` and `sized`), the last row and residual variance they
persist, the checksum, and at v72 Kish's sums the seventy-sixth exception
starts, every weight, clock and setting to the bit; the stepping specs'
continued `pred_*`, `resid_*` and `coef` within 3e-3 of `1 + |frozen|`
(measured at most 5.4e-4), `krls`'s `pred_*`, `resid_*` and `sigma_*`
within 5e-2 (measured at most 4.5e-2, `win_clock`), the `rls` specs'
outputs and every other field, `weight_sum` and `withheld_reason` among
them, to the bit. Released files: `tests/test_released_state.py` declares
the moved specs of the probe at 2.2.0 (seventeen `pa`, `ftrl` and `sgd`
specs, `krls`, and `rls` and `full_rls`), all but the `rls` two held as `glm`'s
`OWN_SIZE` is: `weight_sum` and the clocks to the bit, `withheld_reason`
the release's, every float a number where the release's is, and the fit
moved; `rls` and `full_rls` go on as the release did, to the bit, from
every release's file: the probe's second half brings no re-size due after a
first half's weight, so the prior each holds is the release's. Current fixtures regenerated: every case of the moved
models in the core set (and a new `ewridge_sum`) and the five banks above.
`crates/rheon-core/tests/state_fixtures_parts/own_size_788.rs` and
`crates/rheon-polars/tests/state_fixtures_extra/own_size_788.rs` hold it,
called from `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`;
`state_fixtures_parts/own_size_forms.rs` holds that the current fixtures
write every new form; the rule by `model_contract/weight_scale.rs` and the
second opinions that hand scikit-learn, river and Vowpal Wabbit `w/m` row
by row.

An eighty-eighth, **granted by the user** (2026-12-18, in chat, relayed by
the coordinator: "Yes both", to Fable's Q2 in
`.claude/coord/spectral-anchor-796/fable/ZONES.md`, section 4: keep a count
of the roundings a target's sums have taken, a layout change; PLAN 800; the
eighty-seventh is on another branch at the time of writing). `spectral`
under Lomb-Scargle with `detrend` and no window keeps, within schema 76 (which no release carried; no bump, as 488 did at 72), each
target's `G = λ G + A` a learned row (8 bytes a target, `counts`), and the
tests of its level (the departure from rows of one value, the rounding
`R = 8 ε c S` and the linear sums' bound `16 ε c |m| A`) read `c = 2G/A`
where they read Kish's rows `A²/Q`, which count the roundings only at
weights of one size (the departure at 2.5 units of `ε |m| c`, twice its
worst case, where Kish's rows took 8). A change of layout and of definition. Which states:
the kept `v72/spectral_ls`, `v75/spectral_ls` and `v75/spectral_ls_level`
(every kept Lomb-Scargle `detrend` state without a window; `v72/spectral_ls_level`
is 2.1.0's file at a level, held by the eighty-sixth, which compares it with
the current fixture's continuation and still passes). What a state of 75
or earlier holds says nothing more of the roundings its sums took than its
`A` and `Q`, so the honest start is the count at weights of one size: it
loads with `G = A (n + 1)/2` a target, `n = A²/Q` Kish's rows (1 where that
is not a number or under 1; 0 where it has no weight), so that `2G/A` is
`n + 1`, exact at weights of one size with or without a decay, never under 2,
and formed so that neither end of the legal weights overflows (Fable's
review of 2026-12-19: the first form, `A³/(2Q)`, refused 700 rows of weight
`1e100` and loaded a count one short). Each row from the load is counted.
No start is exact at weights of very unequal size, where the true count is
bounded by neither `A` nor `Q`: in Fable's port, about 18 of 22,000 series
of one value saved by the previous build read a power after the load that
the previous build going on would not have read. What continues: the state
loads and re-saves bytes that load back the same (tier (a)); every field
but `counts` is the current fixture's of the same case; and it goes on to
the bit of its frozen continuation, every read and `weight_sum` (the count
moves no decision on those rows). What restarts: nothing; the count is
Kish's rows plus one at the load where the current fixture's is counted
from the stream's first row. The relaxation: these states do not save the
current fixture's bytes of the same case, but for `counts`, which is held
to be `A (n + 1)/2` of the kept sums to the bit. `crates/rheon-core/tests/state_fixtures_parts/spectral_counts.rs`
holds it (`kept`, `check`, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`),
and `spectral_keeps_each_targets_count` holds the form: the current
`spectral_ls` and `spectral_ls_level` write a count a target, at least its
`A`, and no other case and no kept state writes one. A development
build's 76 state without counts loads as a 75 does.

An eighty-ninth, **granted by the user** (2026-12-19, in chat, relayed by
the coordinator: "Switch", to the choice between keeping a released file's
first-try commit and switching it to the replay; PLAN 815). An adaptive
`glm` or `expectile` refit (no `refit_rows`, no `refit_span`) now commits at
a try only where its replay, the one-pass fit run from the last try, lands
within a quarter of a standard error of the try's batch fit
(`L² = Δ'(I + P)Δ/φ ≤ 1/4`), and never at its first try. Which files: a
released `glm` or `expectile` file (2.1.0 or 2.2.0) of a target whose
adaptive refit was still trying when it was saved; it loads with no frozen
rows and the replay's flags clear (`#[serde(default)]`), with no layout to
convert. What moves: such a target goes on under the replay from its next
try, so where the release would have committed it may wait a doubling or
more, and every field read from the fit after that try is its own.
Measured 2026-12-19 on macOS arm64 on the release probe's second half:
`full_expectile`'s coefficients by 1.2e-2 of `1 + |v|` (eight rows of the
coefficient table), its `pred_y` by 4.8e-3 and `zscore_y` by 3.6e-2 on one
row, the `z` target's by 6.2e-4 at most; a 2.1.0 `full_glm` withholds one
row more (row 196) by its identification gate (`not_identified`) where the
release served it, inside its eighty-first's own-size move. What continues
unchanged: a target whose refit had committed (or that runs under
`refit_rows` or `refit_span`) goes on to the bit, as do `weight_sum`, every
clock and every withheld reason but the identification gate's, and every
float stays a number, null or NaN where the release's is. Every released
file loads and re-saves bytes that load back the same (tier (a)). No
frozen fixture is relaxed: the layout gains (the frozen rows' sums, the
room flag) are inside schema 76, which no release carried, and the current
sets were regenerated with a `glm_slide` case. `tests/test_released_state.py`
holds it (`REPLAYED`, checked by `_own_size`; `full_glm` by its `OWN_SIZE`
entry, whose floor and break checks leave a row of `OWN_SIZE_GATES` to
`_own_size`). Since PLAN 827 (`expectile-cost-815`, the same day) a try at the
decay's plateau commits whatever its replay reads: the probe's
`full_expectile`, decayed, is on the plateau at its next try and goes on
as 2.2.0 did, so `REPLAYED` is empty and the measured move above is
`full_glm`'s alone among the probe's files.

A ninetieth, granted by the user 2026-12-19 ("Exception granted"; the
user's decision of the same day, "Adaptive everywhere", moves the default,
and this grants the relaxation of the frozen check below). A `hoeffding_tree_regressor` spec that leaves out
`leaf_prediction` now reads adaptive leaves on every surface (the command
line, a raw spec table, a raw base table), as the Python builder always
wrote; before schema 76 it read mean leaves. Which files: a released bank
(2.1.0 or 2.2.0) with such a spec, among the frozen sets
`v75/bank_hoeffding_tree` (and `v72/bank_hoeffding_tree`, already held by
the w2 seeding's exception, which compares it with no current bytes). The
model's own state is untouched: a tree with mean leaves writes no
`leaf_prediction` and reads a missing one as mean (the field's serde
default stays `Mean`; only the default a new config takes moved), so every
released tree state, alone or in a bank, keeps its leaves (tier (a)). A
bank's spec is pinned at its load to `leaf_prediction = "mean"`
(`pin_released`, from schema 76 on as `LEAF_PREDICTION_PINNED_FROM_SCHEMA`),
so a group met after the load grows the leaves its existing groups have.
What continues: everything, to the bit; the kept state loads, re-saves
bytes that load back the same, holds `"mean"` in each such spec's pins, and
goes on to the bit of its frozen continuation. What restarts: nothing. The
relaxation: such a kept state does not save the current fixture's bytes of
the same case, which was built with adaptive leaves.
`crates/rheon-polars/tests/state_fixtures_extra/leaf_prediction_kept.rs`
holds it (`kept`, `tier_a`, `since`, called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`
and its frames check). The current sets `bank_hoeffding_tree`,
`bank_pinned` and `bank_online_ensembles` were regenerated (schema 76,
which no release carried).

A ninety-first, **granted by the user** (2026-12-20, in chat, relayed by
the coordinator; the question: "Do you grant a 91st rule-5 exception so the
glm drift change can merge to main with the others, letting saved glm
states from 2.2.0 move by up to 0.04 (0.056 for one bank case) instead of
continuing exactly?"; the answer: "Yea"; PLAN 871,
`.claude/coord/glm-gap/fable/RECHECK.md` part B). Under the log link of the
Poisson, the Tweedie and the inverse Gaussian, whose Fisher weight is a
power of the mean, `glm` re-reads the past rows' curvature at the fit each
learned row's step moves to, once the target's start is over (its level
found and its refit run or given up): `σ = (1 + a)^(2−p)`, `a = s/G'₀₀`
the row's score on the intercept over the corner of `G' = λG + c x̃x̃'`,
`G ← σG'` before the row's one factorization, the solve of the state's own
`G + P` and the step `σ` times its solution (the Newton step at `G'` and
`P/σ`). Each row's curvature kept at the fit that scored it put the
one-pass level at the information-weighted mean of the past log-levels,
where the decayed maximum-likelihood fit's is the log of the mean of their
means, a second-order gap that does not shrink with the rows (5 to 8.5 of
the maximum's standard errors at long half-lives under a drifting
Poisson level; 0.15 to 0.46 re-read). A change of definition (tier (c));
no field and no schema move. Which files: the kept `glm` states of 72 and
75 and the kept banks with a `glm` spec under those families. What moves
past its earlier check: rheon-core `v75/glm_standardized` 0.0404,
`v75/glm_cadence_first_period` 0.0360 and `v75/glm_raw_ridge` 0.0331 of
`1 + |frozen|` (every other kept `glm` case stays within the eighty-first's
0.03); rheon-polars `v72/bank_refit_span` and `v75/bank_refit_span`, whose
continuation was held to the bit, 58 and 59 values of the `counts` spec,
at most 0.0318 of a prediction, 0.0561 of a residual and 0.0199 of a
coefficient (macOS arm64). What continues to the bit: every state loads
and re-saves bytes that load back the same (tier (a)); `n_eff` (the
emitted `weight_sum`); which rows are withheld and which served, and their
reasons; every other spec's output and every other field. What restarts:
nothing; a kept state's `G` holds the curvature as each row put it and is
re-read from its first learned row after the load on. The relaxation:
`glm_own_size::moved_871` (`crates/rheon-core/tests/state_fixtures_parts/glm_own_size.rs`)
holds the three core cases to 0.045, 0.040 and 0.037, and
`glm_reread::within` (`crates/rheon-polars/tests/state_fixtures_extra/glm_reread.rs`)
holds `bank_refit_span`'s `counts` predictions, residuals and coefficients
to 0.035, 0.062 and 0.022, each the measured move with about a tenth more,
both called from
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`.
The current sets `glm_standardized`, `glm_cadence`,
`glm_cadence_first_period`, `glm_raw_ridge`, `glm_poisson`,
`glm_null_target`, `bank_refit_span` and `bank_glm_offset` were
regenerated (schema 76, which no release carried).

A ninety-second, **granted by the user** (2026-12-21, in chat, relayed by
the coordinator; PLAN 873, `.claude/coord/decisions-fp/MEMO.md` §8.2).
Under decay, `glm`'s penalty re-solve (`Glm::rescale` and
`Glm::cadence_solve`) now re-solves only the rows' share `Λ ∈ [0, 1]` of
`(λG + P) β`, `β' = β − (λG + P' + H)⁻¹ Λ (P' − P) β`, leaving the
`(1 − Λ)` decay-pull anchored at `β`. Previously `(P' − P) β` read the
entire right-hand side as rows, so after a decayed stretch a drop in
feature spread (`P' < P`) treated decay pulls as information and amplified
slopes across 4–8 half-life gaps (`0.21..1.01` excursion, reduced to
`~0.000`). A new per-target field `rows_share: Vec<f64>`
(`#[serde(default, skip_serializing_if = "rows_share_is_unit")]`, compact
empty while all `1.0`, zero serialized bytes for undecayed models and
links undefined at 0) starts at `1.0`, decays by `λ` alongside `G` on each
decayed row (untouched by zero-weight `d_clock = 0` rows and by curvature
rescaling `curv`), and resets to `1.0` on commit, batch install, level
identification, and restart. No schema bump (unreleased schema 76); a
change of definition (tier (c)). Missing `rows_share` on kept `v72`/`v75`
and released `2.1.0`/`2.2.0` states defaults to `1.0` (exact for every
undecayed and pre-commit state, and decays exponentially from load on
post-commit decayed states). Which files: the kept `glm` states of 72 and
75 and the released `2.1.0`/`2.2.0` banks carrying a `glm` spec. What
moves past `glm_own_size`'s `BOUND = 0.03` (macOS arm64, of `1 + |frozen|`):
`v72/glm_gamma_draws` 0.0566, `v72/glm_refit` 0.0690,
`v72/glm_refit_clock` 0.0398, `v75/glm_cadence_first_period` 0.0647,
`v75/glm_gamma_draws` 0.0566, `v75/glm_kish` 0.0333,
`v75/glm_null_target` 0.0306, `v75/glm_raw_ridge` 0.0320,
`v75/glm_refit` 0.0366, and `v75/glm_refit_clock` 0.0398; in
`tests/test_released_state.py`, `2.1.0`'s `full_glm`'s residual-fed
`drift_hit` alarm fires at row 195 (`True` vs release's `False`). What
continues to the bit: every kept state loads and re-saves bytes that load
back the same (tier (a)); `n_eff` (`weight_sum`) and clocks; zero
withheld/served flips across all 27 kept core `glm` fixtures; every
undecayed `glm` case (`v72/glm_cap`, `v75/glm_cap`: `0e0`); and all kept
`rheon-polars` `v72`/`v75` fixtures pass unchanged. What restarts:
nothing; `rows_share` starts at `1.0` at load and decays from the first
decayed row after load. The relaxation: `glm_own_size::moved_after_own_size`
(`crates/rheon-core/tests/state_fixtures_parts/glm_own_size.rs`) holds the
ten core cases to their measured moves with about a tenth more (`0.063`,
`0.076`, `0.044`, `0.072`, `0.063`, `0.037`, `0.034`, `0.037`, `0.041`,
`0.044`), and `_own_size` in `tests/test_released_state.py` checks
nullity-alignment on residual-fed boolean `drift_*` alarms alongside float
predictions. The 18 moved current-schema `glm_*.rs` core fixtures and
`bank_glm_offset.rs` were regenerated (schema 76, which no release
carried).

A ninety-third, **granted by the user** (2026-12-21, in chat, relayed by
the coordinator; PLAN 821, `.claude/coord/decisions-fp/MEMO.md` §5 and
`CARBON-SECOND-OPINION.md` D8). `quantile` now uses (1) a centered MAD
residual scale `Q_0.5(|r - Q_0.5(r)|) / Phi^-1(3/4)` via a bounded signed
32-bins/octave, 6-octave-per-side sketch (`iqr: Vec<SignedEwQuantile>`,
`<= 6,368 B` worst-case vs `8,384 B` for `EwQuantile(64, 8)`, zero `libm`,
`O(1)` amortized tracked median and centered MAD window; exact `O(log^2 n)`
weighted centered MAD in `HeldMedian` while the signed refit buffer waits,
fixing `NOT_TAKEN = -1.0` collision via `SIGNED_NOT_TAKEN = f64::INFINITY`
and keeping 50% one-sided outlier breakdown where IQR broke at 25% on
seed 35), (2) the vanishing *conquer* bandwidth
`w_h = max(eps, min(1.0, ((k + ln max(n, 1)) / n)^0.4))` over true decayed
Kish effective sample size `n = (sum v_i)^2 / sum v_i^2` (`vsq: Vec<f64>`,
default `quantile_eps = None` -> numerical floor `1e-6`, explicit
`quantile_eps > 0` preserved as opt-in floor; `quantile_half` guarded when
`n < 3k`), and (3) unit-score Newton weighting (`w / (2 * w_h)` in-band,
`w * s * psi` out-of-band, raw in-band weight tracked in `wband: Vec<f64>`)
so shrinking `w_h` keeps every row at unit weight in the objective rather
than overweighting early rows by `h_t / h_n`. `huber` stays untouched on
unsigned `MAD(|r|)` with zero byte change (trailing fields skipped strictly
from the back in positional msgpack). No schema bump (unreleased schema 76);
a change of definition (tier (c)). On load of schema `<76` `quantile`
states: pre-76 `mad` sketches remain as fallback until the fresh `iqr`
sketches accumulate spread; open pre-76 refit buffers (`signed = false`)
keep reading stored unsigned `|e|` until their refit runs and populates
`iqr`; `vsq` seeds from `wsq` (empty when `wsq` is empty); `wband` seeds
from `wj`, and for post-warmup targets `wj` and `cov`'s total weight rescale
by `1 / (2 * width_at_load)` so post-load steps continue seamlessly without
a step-size jump. Which files: the 23 kept `v61..v75` core `quantile*`
fixtures, the kept `v61..v75` Polars banks carrying a `quantile` spec
(`bank_diagnosed`, `bank_calibration_clock_embargo`, `bank_robust_se_types`,
`bank_robust_se_warming`, `bank_breaks_factor`), and the released `2.1.0..2.2.0`
`quantile`/`full_quantile` probes in `tests/test_released_state.py` (`1.0.0..2.0.0`
saved `warm_by_variance = false`, remain in the `40*k = 160`-row OLS warm-up
throughout the 400-row probe, and continue as their release did). What
continues to the bit: every kept state loads and re-saves bytes that load
back the same (tier (a)); `n_eff` (`weight_sum`), `withheld_reason`, nullity,
and every non-`quantile` spec (`huber` included); `v75/quantile_uneven`
(`0.000e0`). Measured core moves (macOS arm64, of `1 + |frozen|`):
`v61..v67/quantile` `2.09e-3`, `v64/quantile_mad` `3.98e-3`,
`v67/quantile_mad` `3.97e-3`, `v64..v67/quantile_refit` `7.00e-3`,
`v64/quantile_refit_done` `1.49e-2`, `v67/quantile_refit_done` `1.44e-2`,
`v72/quantile` `6.74e-3`, `v72/quantile_mad` `3.24e-2`,
`v72/quantile_refit` `7.00e-3`, `v72/quantile_refit_done` `1.30e-2`,
`v72/quantile_refit_span` `1.53e-2`, `v72/quantile_uneven` `1.17e-2`,
`v75/quantile` `5.10e-3`, `v75/quantile_mad` `1.05e-2`,
`v75/quantile_refit` `1.11e-2`, `v75/quantile_refit_done` `5.42e-3`,
`v75/quantile_refit_span` `1.52e-2`. Relaxations: `quantile_conquer.rs` in
`crates/rheon-core/tests/state_fixtures_parts/` and
`crates/rheon-polars/tests/state_fixtures_extra/`, plus `QUANTILE_CONQUER`
in `tests/test_released_state.py`. The 6 schema-76 core `quantile*.rs`
fixtures and 5 schema-76 Polars bank fixtures were regenerated; zero
`v61..v75` fixture bytes were modified.

A ninety-fourth, the user's (2026-12-21, granting it; PLAN 828):
`expectile` and `glm` age their refit buffers' weights in O(1) via one
running decay factor `decay` (`Refit::decay` in `expectile.rs`,
`GlmRefit::decay` in `glm.rs`, mirroring `tobit`'s `Start::decay`),
serialized with `#[serde(default = "one", skip_serializing_if = "is_one")]`
so undecayed and post-commit states carry zero extra bytes. On each
decayed step with a non-empty buffer `decay *= lam`; arriving rows store
`weight / decay`; every buffer read multiplies by `decay`; and the buffer
renormalizes stored weights back to `decay = 1.0` when `decay * lam <
1e-150` (including `lam == 0`) or `weight / decay > 1e300` or non-finite.
No schema bump (unreleased schema 76); a change in rounding only (tier
(b)), verified under `CLAUDE.md`'s 3-step rule against 60-digit `mpmath`
(equal or tighter than per-row multiply across regular, irregular,
multi-renormalization, `lam == 0`, and extreme-weight streams; `0.00u` on
undecayed streams). Kept `v72/` and `v75/` states missing `decay` load
with `decay = 1.0` and re-save bytes that load back identically (tier (a)).
Which files: the five kept `v75/` `expectile` cases whose refit buffer aged
under decay (`v75/expectile_adaptive`, `v75/expectile_adaptive_midway`,
`v75/expectile_refit`, `v75/expectile_refit_clock`, and post-refit
`v75/expectile_ridge_no_intercept`, held by `refit_decay.rs` in
`crates/rheon-core/tests/state_fixtures_parts/`), plus `2.2.0`'s
`expectile` and `full_expectile` probes in `tests/test_released_state.py`
(held in `DECLARED` / `WITHIN` at `GOLDEN = 1e-12`). Kept `v72/`
`expectile` fixtures already route through `MOMENTS_SEEDED` /
`ridge_binding`, kept `v72/` and `v75/` `glm` fixtures stay within their
existing `glm_own_size` bounds, and every kept `v61..v75` Polars fixture,
`golden.rs`, and `oracle_hashes.toml` pass untouched. What continues to the
bit: `n_eff` (`weight_sum`), NaN-ness/nullity, `withheld_reason`, every
undecayed `expectile`/`glm` fixture, `v75/expectile_refit` and
`v75/expectile_ridge_no_intercept` continuations (`0 ulps`), and every `x`
and `y` stored in refit buffers. Measured moves (macOS arm64):
`v75/expectile_adaptive` state `2 ulps`, continuation `2 ulps`
(`2.14e-16`); `v75/expectile_adaptive_midway` state `3 ulps`, continuation
`24 ulps` (`2.40e-15`); `v75/expectile_refit` state `4 ulps`, continuation
`0 ulps`; `v75/expectile_refit_clock` state `4 ulps`, continuation `41 ulps`
(`1.71e-15`); `v75/expectile_ridge_no_intercept` state `1 ulp` in
`raw_moments`, continuation `0 ulps`; `2.2.0` probes against this build
`expectile` `1.8e-16` (held in `WITHIN` at `GOLDEN = 1e-12`) and
`full_expectile` `3.3e-13` (declaring `full_expectile` for `2.2.0` also
re-engaged exception #89's `REPLAYED` on `2.2.0` alone against 2.2.0's own
wheel where PLAN 829's `kept^0.65` plateau differs from 2.2.0's `kept^0.5`
on row 197, while `2.1.0` stays held to `2e-4`); schema-76 `bank_glm_offset.rs`
`1 ulp`.
The 24 affected schema-76 core `expectile*`/`glm*` fixtures and schema-76
`bank_glm_offset.rs` were regenerated; zero `v61..v75` fixture bytes were
modified.

A ninety-fifth, the user's (2026-12-21, granting it; PLAN 786): `sarima`'s
undecayed online RPEM step (`Run::slot` in `crates/rheon-core/src/sarima/est.rs`)
now steps in the parameters' own coordinates (`par = (beta, phi, theta, Phi,
Theta)`, `R = mean(psi psi')`, Ljung–Söderström projection into
`Shape::inside`) unified with the decayed step (`PLAN 767`), with an exact
Levinson–Szegő Fisher-metric congruence `R <- T R T'` (`T = W(new)^-1 W(old)`,
scalar `sqrt((1 - old^2) / (1 - new^2))` for `q = 1`, zero-allocation `MaWork`
scratch for `q >= 2`) applied to MA (`q > 0`) and SMA (`Q > 0`) blocks on
accepted undecayed steps. Pure autoregressions (`q = Q = 0`) match exact
recursive weighted least squares from their startup prior to machine precision
(`~2e-16`), decayed runs are unchanged to the bit, four dead `Work` buffers
(`par`, `jac`, `con`, `pu`) are removed, and state size is unchanged (0 extra
bytes; no schema bump beyond unreleased schema 76). **Tier (a)/(c) `<76`
pull-back loader:** `Sarima::restore` converts any undecayed started run saved
at `schema_version < 76` with active transforms (`shape.transforms()`) via
`Run::pull_back_unconstrained`, mapping `par = shape.params(u).0` and
`R_p = sym(J^-T R_u J^-1)` (column-wise `lu_solve` on `J^T`), refusing
corrupted states with non-finite `u`/`rm`/`par`/`jac`/`r_par`, singular `J`,
any transformed factor rounding onto/outside the unit circle
(`largest_partial >= 1.0`), or any negative diagonal entry `r_par[i,i] < 0`
(preserving bit-exact row-0 predictions and `< 1e-14` first-step linearized
pushforward, and schema-76 round-trip idempotence). **Which files:** every kept
`v72/` and `v75/` `sarima*` fixture in `rheon-core` (`sarima`,
`sarima_filling`, `sarima_buffering`, `sarima_decayed_buffering`,
`sarima_decayed_started`, and `sarima_estimated`, which uses
`enforce_stationarity=false`, `order=[1,0,0]`, so `J = I` and `q = Q = 0`) and
every `rheon-polars` fixture continue to the bit (`0 ulps`), and `oracle_hashes.toml`
is unchanged (`0` hashes moved); in `tests/test_released_state.py`, `2.1.0` and
`2.2.0`'s `sarima` states save while still buffering (opening in the second
half), so loading and continuing them matches this build's own bank to the bit
(`0.0`), while full-stream `sarima.pred_y` moves by `6.29e-2` relative to
`2.2.0`'s wheel (declared via `Moves: sarima.*` in `CHANGELOG.md`). A new
schema-76 constrained fixture `sarima_estimated_constrained.rs`
(`order=[1,1,0], seasonal=[0,0,1,4]`, both transforms on) was added; zero
`v61..v75` fixture bytes were modified.
A ninety-sixth, the user's (2026-12-22; PLAN 828, on the ninety-fourth's
fixtures): off the platform that wrote them, the five kept `v75/`
`expectile` states continue within 1e-14 of `1 + |x|` in their predictions
and 8 ulps in `n_eff`; on it, the ninety-fourth's limits and the exact
`n_eff` stand. The decay factor is the platform's `exp2`, and one ulp less in
`exp2(-0.9)` gives Windows' prediction to the bit. The worst over every
combination of one ulp either way in the factors of the two clock steps is
4.8e-15 and 8 ulps.

A ninety-seventh, **granted by the user** (2026-12-22, for `ewridge`'s
`prior_weight` and a `scale_free` `bandit`; PLAN 802, the priors the
eighty-seventh left): `ewridge`'s dynamic prior is `prior_weight` rows of the
decayed mean weight `m_j = Σλ^a w / Σλ^a` of the rows target `j`'s fit is read
from (its own rows, a window's own under one, its Gram's under
`ridge_scale`), and a `scale_free` `bandit` reads its arms' sums over the mean
weight of the rows that taught any arm, where each was a weight of that
size. A change of definition (tier (c)) for every such state whose rows
weighed other than 0 and 1. Fields, each written only while it is not 1 (or
not `prior_weight`), so no schema moves: `own_size` on `ewridge` (the
eighty-seventh's field, now under `prior_weight` too) and on each snapshot of
its window, `prior_tau` on a kept system (the prior it was solved at, which a
read between solves takes back out of it), and `equi.own_size` on `bandit`.
What continues: every state whose rows all weighed 0 or 1, to the bit and to
the byte; every state's `weight_sum`, clocks and withheld rows, to the bit; a
`bandit` saved before `scale_free` (2.1.0 and earlier), which keeps an
absolute ridge, to the bit. What restarts: a state saved before, with other
weights, reads the mean at 1 for its history, in the model, in its window's
snapshots and in its kept systems, and goes on under the new reading from its
sums as saved, the mean moving from its first weighted row after the load.
The relaxation, on the kept core states (`v72/` and `v75/`
`ewridge_parent_prior`, `v75/` `bandit_scale_free`): each loads, re-saves
bytes that load back the same (tier (a)), holds its configuration, running
sums and weights as the current fixture's to the bit, goes on to the bit in
`n_eff`, withholds and serves as its frozen continuation does, and is held to
that continuation within 1e-2 of `1 + |frozen|` (`v72/`, whose larger move is
the seventy-fourth's), 5e-3 (`v75/`) and 0.15 (`bandit`). Measured (macOS
arm64, 2026-12-22, `RHEON_PRINT_MOVES=1`): 8.91e-3, 4.76e-3 and 0.134. The
kept banks (`v72/` and `v75/` `bank_parent_prior`): the spec without a prior
and every prior spec's `weight_sum`, `settled_frac` and `withheld_reason` to
the bit, `child_all` within 2e-2 (measured 1.73e-2), `child_slopes` 5e-2
(4.60e-2) and `child_col` 5e-2 (4.71e-2). Every other kept fixture continues
and converts as before, `bank_held_prior`, `bank_stale_prior` and
`bank_bandit_anomaly` among them, whose rows weigh 1. Released files:
`tests/test_released_state.py` declares the probe's `bandit` specs at 2.2.0,
held as `glm`'s are; at 2.1.0 they go on to the bit. Current fixtures
regenerated: core `ewridge_parent_prior` and `bandit_scale_free`, and bank
`bank_parent_prior`; a new core `ewridge_prior_window` holds the snapshots'
means and a kept system's prior. No `v61` to `v75` fixture byte changed.
`crates/rheon-core/tests/state_fixtures_parts/prior_units_802.rs` and
`crates/rheon-polars/tests/state_fixtures_extra/prior_at_read.rs` hold it;
`state_fixtures_parts/own_size_forms.rs` holds that the current fixtures write
every new form.

A ninety-eighth, **granted by the user, 2026-12-23** (PLAN 886): `ewridge` fits
under `coef_min`, `coef_max` or `coef_sum` beside `prior_from`. 2.2.0's bank
read no noise gate for them and kept them no readiness: a saved fit has finite
coefficients, a NaN `edf` and no system (`system_of` at `usize::MAX`). This
build gates them as the same fit without bounds. A change of definition (tier
(c)). (a) Such a fit's predictions turn null, for the reason
`above_max_error_inflation`, on the rows where its error inflation reaches
`max_error_inflation`. (b) Everything computed from served rows may move on
later rows as a result: conformal intervals, metrics, calibration, residual
quantiles and the residual autocorrelation. The grant also allowed
`emit_selected`, `emit_averaged` and a drift reset to move on later rows, and
they do not: their scores, `sigma` and the drift detector fold every row's own
residual, withheld or not (`ungated_spread`, `ungated_drift`, schema 64 on), so
the selection and the average differ only on rows where a candidate is
withheld, and a reset falls on the same row
(`test_the_gate_moves_no_score_spread_or_drift`). (c) A 2.2.0 state continues
ungated for each slot until that slot's next solve, and is gated from it. The
slot is told by the readiness it lacks, with no field added and no schema moved
(`EwRidge::unjudged_slots`), and is read as the row finds the model: the row
whose own read runs the solve is the last one served so. `predict` keeps no
solve, so a state loaded only to predict stays ungated for good, and
`groups(at=)` says ready. A row of weight 0 keeps none either and leaves the
slot as it came. A next solve that fails to factorize ends the old reading too:
the slot names the system that failed and is withheld until a solve succeeds. A
state this build saves before that solve holds the slot as it came and goes on
the same way. What continues: every sum, weight, clock and coefficient of the
model. A `coef_prior` column's bounded fit lacks the same readiness, was
withheld by 2.2.0, and stays withheld until its next solve. No fit of this
build is taken for one of 2.2.0's: a solve that gives a fit records its `edf`,
or names the system it failed on. 2.2.0's own file, `v75/bank_bounded_prior`,
written by its released wheel, is held by
`crates/rheon-polars/tests/state_fixtures_extra/bounded_prior.rs`: fed a clock
at a time through a save and a load at each, every group is served while its
saved fit lacks a readiness (1 row a group; 3 under `solve_every=5`) and
afterwards exactly where the same state without its bounds is. The current set
gains the same case. No other `v61` to `v75` fixture byte changed.

**Granted by the user, 2026-12-23**, for a state of 2.1.0's too, on the
condition that 2.1.0 saved these fits in the same form. It did: in 2.1.0's own
file, `v72/bank_bounded_prior`, written by its test harness at the tag `v2.1.0`
from the same specs and rows, every such fit has finite coefficients and the
readiness 2.2.0's file has, byte for byte. (a), (b) and (c) hold of it as of a
2.2.0 state, and the same test holds it. Two things every `ewridge` state of
2.1.0's carries stay as they were: the default `min_weight` of a row a
coefficient, on the weight and with no reason given, so an ungated slot below
it is null, as 2.1.0 had it, and `groups(at=)` says not ready; and the
in-sample form of the error inflation, by which its slots are gated once
solved.

A ninety-ninth, **granted by the user** (2026-12-23, for the conformal
interval alone; PLAN 885): under `label_clock` a row learned behind a newer
one steps the interval's multiplier by its own weight `w` over the mean
weight, where it stepped by `w·λ^a`, `a` its age; and it counts as `λ^a` of a
row, where it counted as a whole one, in the mean weight `w_mean`, in the
mean of the rows waiting `held_mean` and in the count `w_rows` behind both. A
change of definition (tier (c)); no field is added and no schema moves.
What continues: every state whose labels come in order, to the bit and to the
byte, an `embargo`'s and one with no delay among them; and of any other, every
field but the bounds, the coverage and the metrics of the interval
(`lo_*`, `hi_*`, `coverage_*`, `width_*`, `winkler_*`), to the bit. What
restarts: nothing. The multiplier goes on from its saved value, and the three
means and counts from theirs, which the new rows replace as the old ones
decay. The multiplier has no decay of its own: each miss draws it toward the
new rule's, so it stays near that and does not come to equal it. Measured on
banks 2.2.0 saved (`ewridge`, one side, two sides and two levels, half-lives
3 to 100, weighted and not, labels 0 to 40 late), against this build's own
run of the whole stream: saved at row 300, the median offset of a bound over
the first 100 rows is 0.005 to 0.12 of `sigma` by setting, and 0.03 or less
from about row 700, with single rows up to 0.25 in the first 100 and 0.14 past
row 700; saved at row 30, before the tracker had started, none.
The relaxation, on the kept banks of schemas 72 and 75 with such a band
(`bank_label_clock`, `bank_conformal_auto`): each loads, re-saves bytes that
load back the same (tier (a)), and holds every leaf of the current fixture's
state to the bit but the tracker's `m`, `w_mean`, `w_rows`, `held_mean`,
`cov` and `cov_w`, the bounds of its last row, the radius each waiting row was
shown, the checksum, and in schema 72 what the fifty-first keeps. Its
continuation is its frozen one to the bit but for `lo_y` and `hi_y`, within
2.5e-4 of `1 + |frozen|` (`auto`) and 1e-4 (`waiting`, `labelled`). Measured
over whole continuations (macOS arm64, 2026-12-23, `RHEON_PRINT_MOVES=1`),
the same from both schemas: 2.02e-4, 7.41e-5 and 7.17e-5, and `coverage_y` to
the bit. `v67/` keeps the forty-second's bounds unwidened (0.188 of 0.19, and
0.121 of 0.21). Current fixtures regenerated: those two and no other; no `v61`
to `v75` fixture byte changed.
`crates/rheon-polars/tests/state_fixtures_extra/conformal_own_step.rs` holds
it, and `tests/test_late_rows.py` holds the definition.

A hundredth, **granted by the user, 2026-12-23** (PLAN 885's second half, with
`sigma` and what reads it, and the later refit of the start, named): under
`label_clock` and a decay, a row `glm` learns behind a newer one counts by its
age in the sums its identification gate reads. `w_target_d2`, `Σ λ^2a w`, took
it at `λ^a w` and takes it at `λ^2a w`; the Tweedie's `tweedie_pos`, its counts
of rows and of rows above 0, took it at 1 and take it at `λ^a`; and
`w_target_sq` is kept from the first row whose own weight is neither 0 nor 1,
where the aged weight of a late row of weight 1 started it. A change of
definition (tier (c)); no field is added and no schema moves.
What moves, first to last. (a) The gate's reading, `se_eta_*` and
`error_inflation_*`, on every row once a label has come out of order. (b) Which
rows are withheld as `not_identified`, or by a `max_error_inflation` that is
set: their nulls and `withheld_reason`. (c) On later rows, what is read from
the residuals, since a row the model refuses has none: `sigma_*`, `zscore_*`,
`lo_*` and `hi_*`, `width_*`, `winkler_*`, `coverage_*`, `conformal_p_*`,
`drift_*`, a grid's selection scores and so `selected_*` and the selected and
averaged predictions, the metrics, the residual quantiles, `autocorr_*`,
`calibration_*`, `spiegelhalter_*`, `studentized_*`, `cusum_*` and
`cusum_sq_*`. (d) Where the start's refit commits. Its test at each doubling of
the learned rows reads the weights' own size `Q / w_target_d2`, so a stream
near the test's line commits at another doubling, and until its rows have aged
away its fit, `pred_*` and `coef` are another start's. Of 960 streams of 3,000
rows (four families, half-lives 100 and 300, weighted and not, 2 and 6
features) 27 did so, each committing before at a doubling the new reading
passes over; `pred` moved by a median of 0.002 to 0.04 of its standard error
over the next 100 rows, by up to 0.81 on one row, and its mean squared error to
the truth, by setting, was within 2.5% of the old one's, either way. No
binomial did, nor any of 960 streams of 900 rows at half-lives 8 and 20. (e) By
rounding alone, in every other stream, a prediction served by both (at most 14
ulps) and `coef`, of the Poisson and the binomial: `w_target_d2` cancels out of
their second-order step. `sigma` stays the spread of the residuals of the rows
the model identifies: a floor withholds output only, so its rows are folded,
and a refused row has no prediction to fold.
What continues: every state whose labels come in order, one with no decay, an
`embargo`'s and one with no delay, to the bit and to the byte; and of any
other, every sum, coefficient and clock of the fit but the three above and the
sums weighed by the gate's reading (the dispersion's, and the probability
gate's), where the start is over, within the rounding of (e). What restarts:
nothing. A 2.2.0 state goes on from its sums as saved. Their excess decays at
`λ^2` a unit of clock (the Tweedie's counts at `λ`) and leaves nothing:
measured on 80 states saved at rows 30 and 300 without this change and
continued with it, against this build's own run of the whole stream (five
settings of family and features, half-lives 8, 20, 100 and a grid of the first
two, weighted and not, labels 0 to 40 late), no row past the 60th after the
load is served by one and not the other, and `sigma` is within 1e-6 from the
360th on. A state saved before its start's refit has committed is judged by the
new reading from its next try. Two things keep an offset for longer. The
conformal multiplier has no decay of its own (the ninety-ninth): `lo_*` and
`hi_*` stay up to 0.17 of `1 + |x|` apart on single rows past the 1,500th. And
the Gamma's and the Tweedie's dispersion has a floor, Pearson's estimate over
the rows the gate judged precise, whose two sums age together, so their ratio
stands until another precise row comes: on the Tweedie at a half-life of 8,
`se_eta` is up to 9% off on 8 to 12 of 5,700 rows, as late as the 5,243rd.
States written by 2.2.0's released wheel go on the same way beside what the
earlier exceptions move.
The relaxation: none. No kept or current fixture holds a `glm` under
`label_clock`, and no released file's workload does; no fixture was
regenerated. `crates/rheon-core/tests/model_contract/late_rows.rs` holds the
three sums to their definitions, and `tests/test_glm_se_gate.py` which rows the
spread, the scores and the detector fold.

A hundred-and-first, **granted by the user, 2026-12-23** (PLAN 890 and 898, a
`pa` or `sgd` of 2.0.0 or earlier keeping its old counts, named): under
`label_clock`, a row learned behind a newer one enters these sums at its own weight and age. It is handed over at
`λ^a w`, right for a sum that decays with the model and for no other. Undecayed
sums take its own weight `w`: `warmup.w` and `w2` of `pa`, `sgd` and `ftrl`
under `standardize`; `sgd`'s `level[].w` and `w2`, and the running mean's step
with them; `kmeans`'s `start_w`. Sums with a decay of their own take `w` at
that decay: `kmeans`'s `w_long`, `mean_long` and `var_long` (`λ^(a/8)`); a
grid's selection scores (`selection_half_life`); and `lasso`'s `sel_w` and
`sel_err` under a `select_half_life`, its window's snapshots with them. Those
two take it under `half_life=inf` too, where the row entered whole. Counts of
rows take `λ^a` of one, where they took 1: `warmup.rows`, Page-Hinkley's `w`
and `mean`, and the scores' `R` (at `selection_half_life`). The members of an
online bagging or boosting wrapper were not told a late row's age at all: each
now is, so the sums above, and those that a member of any kind already read by
a row's age on its own (its mean weight, and what its start and gates count
from it), are what the same model alone would hold. The classifiers'
calibration takes `λ^a w²` in `W2` where it took `(λ^a w)²`, and `η = λ^a
min(1, w W1 / W2)` in its exponent, its count `N` and its share, where `η` was
`min(1, λ^a w W1 / W2)` on the smaller `W2`. No release's bank has a wrapper
(they come with this one), so for them no released state is concerned. A change
of definition (tier (c)); no field is added and no schema moves.
What moves. (a) `pa`, `sgd`, `ftrl`: `pred_*`, `coef` and all that is read from
the residuals, on every row once a label has come out of order, and the rows
the residual diagnostics start on (nulls of `calibration_*`, `cusum*`, `skew`,
`kurtosis`, `jarque_bera`, `studentized`). At a half-life of 5 `ftrl`'s squared
error rises by 7% to 8% and the new sum is still the right one: the old count
read a row's weight of 1 at 0.53 on average, a lighter step that `ftrl` gains
from at so short a memory with its labels in order too. (b) `kmeans`, where a
feature's spread has collapsed: `cluster`, `dist`, `dist_second`, `dist_<j>`,
`inertia`, `radius`, `dist_scaled`, `cluster_weight`, `far` and the centers,
and then which label a cluster has. (c) `drift_*` of Page-Hinkley, through its
mean alone: a late row adds no excess and never flags, as before. A model that
starts over on a flag (`drift_action="reset"`) takes no `label_clock`, so none
restarts on another row. (d) `selected_*` and the selected and averaged
predictions of any kind with a grid. (e) `lasso` with a `select_half_life`:
`penalty_selected_*` alone, since every penalty's prediction is emitted:
another penalty on 3% to 30% of the rows at a memory of 60. (f) The wrappers,
against `main` before this change: `pred_*` and what is read from the
residuals, the class and its probabilities, over `glm` the rows withheld at a
half-life of 5, and in boosting under a drift detector `n_replaced`. The median
move at half-lives of 5, 20 and 200, in the prediction's standard deviation:
9%, 4% and 0.5% for a bag of `pa`; 4%, 0.7% and under 0.02% for one of `sgd` or
`ftrl`; at most 17%, 4% and 0.4% for a bagged classifier and 43%, 20% and 8%
for a boosted one. Against the truth (16 streams), at 5 and 20 a bag of `pa`
has 17% to 23% and 9% to 15% less squared error, one of `sgd` 6% to 12% and 3%
less, one of `ftrl` 6% to 7% and 2% to 3% more. A classifier's excess log loss
moves by 4% or less, but over `glm` at a half-life of 5 it rises by 31% to 43%
(at 20 it falls by 2% to 3%). That is mostly each member's own fit, which comes
nearer even odds: on the same rows and the same members the pool's loss goes
from 0.089 to 0.111, where the members now withheld account for 3 points of the
rise (8 streams, 20 members). A `glm` on its own does the same on the same
bootstrap weights, and starts over 21 to 28 times in 2,000 rows there against 6
or 7 at weights of 1 (PLAN 920). PLAN 915 subsequently removed that restart and
closed PLAN 920: on the rows every build serves at half-life 5 (24 streams, labels
`exp(15)` late), a 20-member `glm` bag's excess log loss moves from 0.0823 before
PLAN 890 (0.1142 with 890 alone) to 0.0757 with both (-8.0% vs before 890; 5
members 0.0975 -> 0.0881, 10-member boost 0.1236 -> 0.0981), with no member
starting over. No `weight_sum` moves, of any kind. One-time
decisions that read the sums: the row the scaler's warm-up ends on (up to 41
rows apart at a half-life of 5, 13 at 20 and 3 at 100, over 12 streams of
`pa`), the end of the level's running mean (not counted apart), and `kmeans`'s
merges.
What continues: every state whose labels come in order, an `embargo`'s, one
with no delay, and one with no decay unless it ranks a grid at a finite
`selection_half_life` or a `lasso`'s penalties at a finite `select_half_life`,
to the bit and to the byte; and the fit of a `pa` or `sgd` on the rules from
before schema 72 (a state of 2.0.0 or earlier, whether or not a later release
saved it again), which takes a late row as it did, to the bit. (`ftrl` had no
warm-up then, and 2.1.0 wrote schema 72.) The same miscount stays in such a
fit, kept so that it goes on under one set of rules; moving it to the new
counts is the real alternative. Its detector and its grid's scores move as any
other's. What restarts: nothing. Any other state goes on from its sums as
saved. Measured on states saved at rows 30 and 300 without this change and
continued with it, against this build's own run of the whole stream, in the
prediction's standard deviation (half-lives 5, 20 and 200, weighted and not,
labels 15 late on average). `pa`: within 1e-3 from the 100th row on. `ftrl`:
from the 415th (up to 0.15 before), though it keeps the count its warm-up ended
at in the floor of its scaler's history for the state's life. `sgd` under the
squared, Huber, Poisson and logistic losses and `schedule="optimal"`: up to 2
on single rows of the first 100, 0.04 to the 500th, and within 4e-3 after it
(0.01 without `standardize`). The selected and averaged predictions: from about
400 rows at the default memory, and as `selection_half_life` forgets otherwise.
`lasso`'s pick: from the 575th row at a memory of 60; at 1,000 a state goes on
to pick another penalty on up to 191 of its 5,700 rows, the last at the
4,479th. Three keep an offset for longer. AdaGrad's and `inv_scaling`'s
accumulated steps do not decay: up to 0.06, and 7e-3 past the 1,500th row. The
quantile and epsilon-insensitive losses step by a fixed size, so any nudge
lasts (0.01 on one feature of one row is still there 5,000 rows on, and has
grown to 0.6): up to 2. `kmeans`, where a feature has collapsed: its distances
to the 3,500th row, and its labels for good if a merge fell otherwise.
Known and not in this change, each a task: Page-Hinkley's and CUSUM's excess
reads only the rows learned in place, each for the whole clock since the last,
which raises false alarms (PLAN 911); `krls` reads the sample its scales come
from in the order learned (912); `huber_scale_half_life` ages a late row at the
fit's half-life (913); and a row more than about 1,074 half-lives late, whose
decay is 0 in doubles, enters none of these sums (921).
The relaxation: none. No kept or current fixture holds one of these under
`label_clock` with labels out of order; no fixture was regenerated.
`late_rows.rs` and `late_members.rs` in
`crates/rheon-core/tests/model_contract/`, `crates/rheon-core/src/drift.rs` and
`tests/test_late_rows.py` hold each sum to its definition,
`crates/rheon-core/src/warmup.rs` and `sgd/legacy_gate_tests.rs` the old rules.

A hundred-and-second, **granted by the user, 2026-12-24** (PLAN 923): one
step's decay on `rls` stops where it would take the rows the fit holds,
`n = W/m` (`W` `w_target`, `m` the decayed mean weight of `prior_unit`), through
`L = min((k - q)/4, (n_kish - 1)/2)`, `q` the equality constraints, and is
`L/n` there in place of `λ^d`. It was `λ^d` whatever it left, so a long gap took
the fit's precision and left its coefficients, and the rows after it were
fitted exactly. `w_sum`, which counts the rows of a null target too, goes on by
`λ^d` and is no less than `w_target`. A change of definition (tier (c)); no
field is added and no schema moves. A state already under `L`, as a release's
may be right after a gap, decays by `λ^d`.
What moves, from the first row after a step that reaches `L`: `w_target`,
`w_sum`, `s2`, `faded`, the factor and its right-hand sides, and so every
output: `pred_*`, `resid_*`, `coef`, `weight_sum`, `settled_frac`, `se_coef`,
`error_inflation`, which rows the default `min_weight` withholds and their
`withheld_reason`, and what is read from the residuals. A null target's row ages
the fit as before, so a run of them as long as such a gap reaches `L` too.
Measured on 200 groups of ten features, a half-life of 20,
states written by 2.2.0's wheel at row 150 and a gap at row 200, against the
build before this change: no gap and a gap of 3 half-lives, to the bit in
`pred_y` and `weight_sum` on every row, at weights of 1, log-normal weights and
those times `1e-3`, all 50 rows after the load; a gap of 20 half-lives, to the bit up to the row it ends
on. After that the predictions move by 5.4 to 5.6 of the noise's standard
deviation (rms) over the next 20 rows, 0.03 to 0.08 over rows 40 to 60 and
under 3e-4 from row 180 on. The squared error to the truth of the worst row
goes from 348-403 times the noise's variance to 0.87-1.15.
What continues: every state until a step reaches `L`, to the bit and to the
byte: one with no decay, one whose gaps stay above `L`, and one on an even clock
with equal weights at any half-life. From such a step on a state goes on under
the new rule from what it holds. What restarts: nothing, but for how a 2.2.0
state counts its rows. It holds no mean weight and reads 1 until its rows teach
it, so what it does near the load depends on the level of the weights:
- Near 1, as above.
- Far above 1, `n` is far above the rows held, so a step that should stop at `L`
  does not. The cure waits until the weight held at the load has aged to under a
  row of the new ones, about `log2(weight)` half-lives. At weights of `1e6` a gap
  of 20 half-lives 0, 5 or 30 rows after the load is, to the bit, what it was:
  the worst row reads 733, 288 and 1,200.
- Far below 1, `W` is under `L` at the load, and a gap right there decays by
  `λ^d`, to the bit as before (733 at `1e-6`). The first row learned brings the
  mean near `W`, so the count starts again at about one row and grows from there.
  Ordinary steps can then reach `L` as the count passes it, and a gap keeps up to
  all of the fit: five rows after the load it keeps 17.2 rows' weight where a
  stream fitted whole keeps 2.75 (`weight_sum` one row later 18.2 and 3.75), and
  the worst row reads 0.30. Log-normal weights times `1e-6` part from the build
  before at the third row after a gap of 3 half-lives at the load, by up to 0.02
  of the noise's standard deviation. The count is the rows' own again once the
  weight held at the load has decayed away beside theirs.
A better reading of such a state's mean weight is PLAN 953.
The relaxation: none. No kept or current fixture steps past `L`; no fixture was
regenerated. `crates/rheon-core/src/rls/floor_tests.rs` holds the rule on both
sides of it, `tests/test_second_opinion_long_gap.py` the fit it gives, and
`state_fixtures_parts/rls_long_step.rs` schema 75's states across such a step.

A hundred-and-third, **granted by the user, 2026-12-24** (PLAN 915): a `glm` target whose history
weighs less than one row keeps its features' scales at a memory of one row. A
row of weight `w` updates the scales `s_i` at the share `f = w / (H + w)`, `H`
the scales' weight aged to it. Where `H < w` and `H < m`, `m` the mean weight
of the target's rows, and some `s_i` is above 0, `H` is now read as `w`: `f` is
`1/2` and the weight after the row `2 w`. On the same row a Gamma's or a
Tweedie's dispersion under the gate judges the fit's precision at the curvature
aged to it. The deviance's two sums take the row whole, as before. Pearson's
two, the floor of the dispersion, took a row where `φ_U s² <= 1/16`, both read
before the row's decay `λ`; they now take such a row only where `φ_U s² <=
λ/16`, and never at `λ = 0`. A change of definition (tier (c)); no field is
added and no schema moves. What moves, of a state of 2.2.0 or before. (a) From
the first row that finds such a history, after a gap or a run of null targets
that leaves less than one row: the scales, and through the penalty `R m s_i`
every output of `glm` (`pred_*`, `coef`, `se_eta_*`, the nulls and
`withheld_reason`, and what is read from the residuals); and, for a Gamma or a
Tweedie under the gate, Pearson's two sums, and through them `se_eta_*` and
which rows are withheld. (b) The scales, and what is read from them, on the row
after a state saved at one row, under a decay, where no feature mean is kept
(`standardize=None`, or no intercept). (c) At a half-life of 1 to 1.44 rows on
a regular clock, the third row of a stream; at under 1 row, every row from the
third on. With `standardize=False` the scales reach no output and there is no
gate: nothing moves. What continues: every other state, to the bit; and in the
ones above the coefficients, the curvature, every sum and every clock, from
what the state holds: a Pearson sum that took such a row before the save keeps
it until it has decayed. What restarts: the latched targets below, at a load.
What it buys: carried as 2.2.0 carries it, a gap of 20 to 50 half-lives left
binomial, Gamma and Poisson targets withholding every later row, their
coefficients in the thousands; each now serves at least 95% of the last 1,000
rows, within one standard error of statsmodels' decayed fit. The dispersion's
part is for a level that rose over the gap. The row's Pearson residual is then
the square of how far the target lies above the old mean, and in the floor it
withheld the rows after it until it had decayed. Of the 3,000 rows after a gap
of 50 half-lives of 200 rows, 8 streams each, served with that row in the floor
and out of it: a Gamma that rose by `e^5`, 2,541 to 2,903 and 2,950 to 2,973;
by `e^10`, 35 to 1,310 and 2,664 to 2,869; a Tweedie that rose by `e^10`, 1,697
to 2,002 and 2,912 to 2,942. The served rows lie within 1.96 standard errors on
95.7%, 97.5% and 98.4%. On 64 streams with no gap (256,000 rows, half-lives of
2 to 2,000) no row's `pred` or `se_eta` moved by a bit, nor did a prediction of
the 96 states below. At half-lives under a row, where every row from the third
is such a row, a Gamma of shape 100 on one feature serves 441 and 3,206 of
6,000 rows at 0.7 and 0.9; with every row judged at 1/16 it served 441 and
3,209, and 2.2.0 serves 301 and 2,915. On the load of a state of schema under
76, a `glm` target of which, by its own means and spreads, less than one row
lies inside the link's range (`W/(1 + z²) < m`, `z` the clip's distance from
the fit at the features' means over `Σ|β_i|√s_i`) starts again once as a new
stream; every other target, and every state of schema 76, continues as before.
Such a target had latched before its state was saved. Its refit of the first
rows is given up as one past the budget is, since the loaded budget holds no
room for it, and `summary()` counts it in `refit_given_up`. The rule is not
read where no feature means are kept (`standardize=None` or `False`, or no
intercept). A binomial under `max_se = inf` that served a certain 0 or 1 waits
after it until the other class appears. Of 96 states of 2.2.0 saved 600 rows
after a gap of 20 or 50 half-lives (four families, half-lives of 50 and 200),
continued on this build without the rule, 48 served none (47 on 2.2.0 itself)
of the last 1,000 of 4,000 further rows; 44 of them start again, and 12 more
whose refit was pending, which served nothing until it ran, 448 rows on, and
now serve from the 20th to the 72nd row. Each of the 56 serves at least 99.9%
of its rows from the 100th, none more than 3 off in `η`. The other 4, two
Gammas and two Tweedies whose fit at the means lies inside the clip or whose
slopes are too steep for the rule, still serve nothing. Fourteen more, none
started again, all saved after the gap of 20 half-lives (8 Poisson, 3 Gamma, 3
Tweedie), go on serving rows more than 3 off in `η`: 14,922 of their 56,000
rows, 5,470 of them more than 10 off, from 36 to 3,546 of a state's 4,000, in
four of them to within the last 1,000. Their fit lies far off but inside the
clip, or past it with slopes too steep for the rule. 2.2.0 served such rows in
13 of them, 18,145 against 14,394 now: more in 9, the same within 5 rows in 4.
The fourteenth, a Poisson at a half-life of 200, serves 528 where 2.2.0 served
none; the build before this change does the same, and the rule reads 1.4 rows
inside the clip, where it acts under 1. A load does not mend such a state: fit
it again from new rows. A stream
begun on this build can come to meet the rule too, through a long run of one
class at a short half-life, where nothing is served; a state of schema 76 is
never started again for it. What it costs: after a rise of `e^10` (22,000-fold)
over a long gap a Gamma still withholds rows for 1 to 2.6 half-lives, on its
deviance alone; and where the gap leaves one row or more (at a half-life of
200, a gap under about 8 half-lives) the floor takes the row as it did, and the
same rise serves 35 to 1,310 rows of 3,000. Where the truth falls over the gap
the fit follows slowly, since a downward Fisher step under the log link is at
most `w / (H + w)` a row, `H` the information held. A Gamma at a half-life of
200 rows whose level fell by `e^5` took 188 to 263 rows to serve within 0.5 of
the truth, against 7 to 28 with a restart; by `e^10`, 1,318 to 1,663, with 188
to 417 rows served more than `e^3` too high. The same falls with no gap take
about 1,600 and 3,000. The alternative, not taken: start the target again as a
new stream on such a row. That forgets faster where the truth moved during the
gap and the counts are large: on a Poisson of mean `e^6` whose level and slopes
both moved, with 0.95 rows of history left the restart came back within twice
the steady error in a median of 123 rows and this form in 224, and at 1e-5 rows
left in 123 and 147. Against that it withholds more: over the 29 rows after the
gap a Poisson of mean `e` serves 69% to 77% of them and this form 75% to 94%;
and streams of bursts, whose every burst finds a short history, served 29% to
45% of their rows where 2.2.0 served 59% and this form 60%. The relaxation:
none. No released fixture moved. The current schema's `glm` fixtures, which no
release carries, were regenerated for (b).
`crates/rheon-core/src/glm/gap_tests.rs` holds the recursion and the
dispersion's sums to their definitions on both sides of each threshold, and
`tests/test_glm_gap.py` the fit against statsmodels.

A hundred-and-fourth, **granted by the user, 2026-12-24** (PLAN 888): a child
under `prior_from` reads its parent's coefficients only where the parent would
itself serve a row by them: beside its `min_weight` and `min_settled_frac`, its
noise gate, at its own `max_error_inflation`. Until the gate opens, and whenever
it shuts again, the child has no prior: null on a group's first row, and its
plain fit after. And a fit solved with no prior is gated as the same spec alone
is, by `sqrt(1 + edf / (n - edf - 1))` in place of `sqrt(1 + edf / n)`, its
spread deflated as that spec's. A change of definition (tier (c)); no field is
added and no schema moves.
What moves: every field of an `ewridge` under `prior_from` whose parent has a
finite limit, on the rows whose prior came from a parent that would not serve
it; every field of an `ewridge` whose prior is absent, a null in a `coef_prior`
column of a 2.2.0 state among them, on the rows the old ratio passed and the new
one does not; `sigma` on every row read with no prior, larger by the bound's
ratio even where both gates pass (2.6% to 3.1% at 3 coefficients and a
half-life of 20); and what is folded from the residuals (`sigma`, `zscore`, the
metrics, the intervals, the detector, the selection scores), on later rows too,
for its own memory. Where the parent was ready when the group last learned a
row, `pred` and `coef` keep every bit, but for a child on a rare `solve_every`
whose prior came or went since its last solve. With a half-life, that solve
stands until the next. With none nothing held says which kind it was, so the
row that brings or takes the prior solves again, for a `coef_prior` column with
nulls too. That solve restarts the schedule, so under a rare `solve_every`
every later row can move, not only those up to the next solve: one null at row
100 of a column moved all 299 later rows (solves at 100, 101, 113 and 125,
against 96, 108 and 120 without it), where 2.2.0 moved none.
What continues: every state whose parent's gate is open and stays open, off, or
absent, to the bit; and every other child's sums, clocks and `weight_sum`. A
child goes on with the fit it was saved with until its group's next solve, not
its next row, and `sigma` with what it had folded. What restarts: nothing. A
bounded fit of a 2.2.0 state saved with nothing for the gate to read is served
until its next solve (the ninety-eighth), and the middle of a chain hands its
coefficients down as long. Where that solve has no prior and too few rows for a
fit, the row is null and carries `above_max_error_inflation`.
A windowed `ewridge` parent's own gate reads the fit and the row's leverage. The
handover reads the fit's part alone, since coefficients belong to no row, so the
parent hands down on rows whose features alone withhold it. A windowed child
with no prior lacks the leverage rule the same spec alone has, as in 2.2.0
(PLAN 965).
The costs, in noise variances: a row 60 times heavier every 200th (8 groups, 4
features, half-life 4) leaves 23.5% of the rows without the prior they had, and
those still served go from 0.30 to 0.51; at half-life 20, a row 300 times
heavier in every 400 leaves 55% (4 features) and 89% (12), going from 0.08 to
0.09 and from 0.16 to 0.25. Where the parent seldom opens, keeping the last
prior would serve rows this build withholds: 10,232 of 16,000 at 6.44 (12
features, half-life 2, uneven weights, drifting coefficients), which 2.2.0
served at 2.79.
The choice: the prior is taken away when the parent's gate shuts again. The
alternative, not taken: a child keeps the last prior its parent gave (on the
same rows 0.24, 0.08 and 0.15; but 1.36 against 0.52 where the groups lie far
from the parent). One that fades with the parent's memory is PLAN 956. Keeping
the old handover for a state saved before would need a flag in the state.
The relaxation: two kept fixtures of schema 75. `bank_bounded_prior`: its child
`rare` is predicted at clock 26 in both groups by 2.2.0 and by this build before
the change, and is null now, withheld by name. The parent is itself withheld at clocks 24 to 28,
so its gate gives that row no prior. The check holds those two cells to null,
by that name, with the parent withheld beside them, and every other cell as
before. `bank_stale_prior`: `labelled`'s `coef_prior` is null on every
eleventh row, and the file's `sig2` and residual variance folded the residuals
after them unscaled, so its re-saved bytes differ from the current fixture's in
those two sums; every output the check compares after the load passes. On a
2.2.0 state of that shape `pred`, `coef`, the reasons and `weight_sum` equal a
fresh run's on every row, and `sigma` is 0.3% to 1.0% above it at the load. The
excess halves in variance each half-life; with no decay it shrinks as one over
the rows (3.8% to 0.8% over 400 rows). The check holds the four numbers (a sum
each for two targets) to at most 0.5% above the current fixture's, every other
field to the bit, and the state to re-saving bytes that load back the same.
Nothing else of the 215 kept fixtures moves. The current set (schema 76, in no
release) is regenerated for `bank_bounded_prior`, `bank_parent_prior` and
`bank_stale_prior`.
`crates/rheon-polars/tests/prior_handover.rs`,
`crates/rheon-polars/src/bank/prior_tests.rs`,
`bounded_prior.rs` and `held_prior.rs` in
`crates/rheon-polars/tests/state_fixtures_extra/`, and
`tests/test_prior_handover.py` hold the new definition.

A hundred-and-fifth, **granted by the user, 2026-12-24** (PLAN 909): an
`isotonic` state under `window_size` and `label_clock` continues at the batch
fit of the window's rows, where 2.2.0 took a younger equal row's weight out for
a late row's. `pred_*`, `resid_*` and what folds from them move, up to 0.8 at
unit spread. A state saved meanwhile, which 2.2.0 refused, takes its weights
from the window's rows. Every other `isotonic` state continues to the bit;
nothing restarts; no kept fixture's check is relaxed. `tests/test_isotonic.py`
and `crates/rheon-core/src/isotonic/tests.rs` hold the new definition.

A hundred-and-sixth, **granted by the user, 2026-12-24** (PLAN 908, SLV-02), for
a `lasso` state saved by 2.2.0 or by any earlier release that still loads, the
case of a penalty near 0 below put to them: the descent now reaches the optimum
it stopped short of on correlated features.
No field and no layout moves: every state loads, and re-saves bytes that load
back the same. The definition of the fit does not change; how near the solve
comes to it does (tier (b)). After the load, a solve over a correlation matrix
that tells every feature apart starts each penalty from that penalty's own
saved coefficients, where all but the first started from their neighbour's, and
steps straight to the minimum over the nonzero slopes where that costs less
than sweeping on. Over any other matrix it is the solve it was, but that under
a `window_size` the first penalty is reached from the one at which every slope
is 0, through penalties each 3 times the next, and reads nothing saved. What
continues to the bit: `weight_sum`, the running sums, the clocks, the withheld
rows, and every prediction up to the first solve after the load. What moves:
from that solve on, the coefficients, the predictions and what is read from
them. Where the state saved had converged, by what `tol` left. Where its sweeps
had run out, to the optimum, up to 11 of a slope's standard errors measured (50
features at a correlation of 0.9, no decay); under a window of fewer rows than
features at a lone small penalty, to the fit of the window's rows alone, up to
20 noise standard deviations measured at 1e-4 and 3.2 at 0.01.
The largest move of a saved model is at a penalty near 0 under a window that
holds as many rows as the model has parameters. 2.2.0 states of 50 features (51
parameters) at a penalty of 0 and `window_size=52`, which serves a fit of 51
rows, saved at row 750 and gone on with for 750 more (6 streams, correlation
0.7, noise variance 1): the squared error of a prediction averages 12 to 17
under 2.2.0 and 5,000 to 56,000 here (15,509 over the first 3 streams, where 0
ends a path and 2.2.0's is 11.9), its median goes from 6 to 52, and the worst
prediction is off by 4,628 where 2.2.0's is by 18. The true optimum there is
that bad: least squares of the same rows, solved exactly, averages 50,355 over
those 3 streams. The old sweeps stopped short of it, and that is what
the user gave up. With one row to spare (`window_size=53`) it is 11.5 to 342,
at 55 10 to 27 and at 60 7.7 to 8.0, each equal to the rows' least squares. What
to do about it, as the CHANGELOG and the model's page say: a larger penalty (4.6
at 0.1, unmoved), a longer window, or a path with selection (4.78 to 4.47).
Nothing restarts. The real alternative is to keep the old descent for an old
state, which would keep the wrong fit.
Measured on the frozen states against their frozen continuations, relative to
`1 + |pred|` (macOS arm64, 2026-12-24): `v64/` to `v75/` `lasso` 1.5e-10,
`lasso_first_period` 2.6e-11 and `lasso_floor` 4.5e-11, `v75/` `lasso_window`
1.5e-10 and `lasso_window_flat` 1.0e-10, `lasso_positive` to the bit, and
`v61/` to `v63/` `lasso` 1.2e-10. Every null and every `weight_sum` is the frozen one. A kept
state saved again holds the coefficients it was saved with, so it is not the
regenerated fixture of the same case: `v72/` and `v75/` `lasso_first_period`,
`lasso_floor` and `v75/` `lasso_window_flat` part from it in `beta` by at most
6.1e-11 and in the selection's error sums (`sel_err`, the window's snapshots'
too) by 3.0e-11, every other field equal.
Measured on the released files (`tests/test_released_state.py`), a file gone on
with against this build's own run of all the rows, relative to `1 + |v|`: 2.1.0
and 2.2.0 `lasso` 6.5e-12, `enet` 6.9e-12 and `lasso_split` 5.8e-10. 2.2.0's
`full_lasso` parts by 9.9e-4, in the residual spread and what is read from it at
a penalty of 0: the file's decayed sums hold the residuals of early solves on
few rows, which had stopped short, and those fade with the `half_life`. Against
the release's own continuation, `lasso` moves by 2.6e-10, `enet` by 2.8e-10 and
`full_lasso` by 1.3e-9 at most, for both releases, and 2.2.0's `lasso_split` by
5.6e-5 at a penalty of 0 and 6.3e-10 at 0.1.
The relaxation is 1e-9 throughout, ten times the `tol` the solves stop at
(1e-10 of the target's spread), which is what sets how far two starts can part;
x86 and Windows are not measured. `lasso_first_period`, `lasso_floor` and
`lasso_window_flat` are held to their frozen continuation within 1e-9 of
`1 + |frozen|` (`lasso` and `lasso_window` had that bound already), `n_eff` and
the nulls to the bit, and from schema 72 their re-saved `beta` and `sel_err` to
the current fixture's within 1e-9, every other field equal; the released files
to this build's own run within 1e-9. `full_lasso` has two bounds of its own. A
2.1.0 file against 2.1.0's continuation, 5e-9 on `ramsey_reset_*` and `zscore_*`
(1.3e-9 and 1.03e-9 measured) and 1e-9 on every other field: each divides by a
small spread, the regression of the residuals on powers of the prediction by its
own remainder, so a move of the residual at `tol` is a larger one there. A 2.2.0
file against this build's own run, 2e-3, no matter of `tol`, as above.
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`
(`state_fixtures_parts/lasso_optimum.rs`) holds the kept states;
`test_a_released_state_loads_and_goes_on_as_this_builds_own` (`OWN_WITHIN`) and
`test_a_moved_spec_goes_on_as_its_release_did` (`WITHIN`, `WIDER`) hold the
released files. Current fixtures regenerated: `lasso`, `lasso_first_period`,
`lasso_floor`, `lasso_window`, `lasso_window_flat` and `online_bagging_lasso`. No
kept fixture byte changed.

A hundred-and-seventh, **granted by the user, 2026-12-24, the heuristic start apart from the rest** (PLAN 908): `holt`'s trend
weighs a slope by the clock it was measured over. Each learned row reads a slope, the
level's move over its step, and the trend is the mean of those slopes. Through schema
75 each slope counted its row's weight whatever its step, so the trend's weight in the
state (`w_trend` under the warm start, the second number of each `gain_w` pair under a
known or heuristic start) is a decayed sum of row weights, `Σ λ^age·w`. From schema 76
it is the decayed clock those slopes were measured over, `Σ λ^age·s`, and the trend is
the level's total move over that clock: `V' = λ_b·V + s`,
`b' = (λ_b·V·b + (l' − l))/(λ_b·V + s)`. A row at the last row's stamp adds its move
and no clock. The layout is unchanged; the meaning of that one number is not.

What a state of schema 61 to 75 keeps, to the bit: the level, the trend, the level's
weight, the line fit, the season and its weights, the rows a heuristic start holds,
`weight_sum`. So the first forecast after the load is the one 2.2.0 would have served:
0 difference over 528 states saved by the 2.2.0 wheel after 2,000 rows (11 kinds of
clock and weight, 6 seeds, 8 targets).

What is converted: the trend's weight. The steps it was gathered over are not in the
state, so it is read from the clock the fit has seen (twice the line fit's mean age;
all of it where a state keeps no line fit) and the step of the target's next learned
row, `(1 − λ_b^span)·s/(1 − λ_b^s)`, which at a step of 0 is
`(1 − λ_b^span)·half-life/ln 2`. On even steps that is the weight a model of this
build has gathered, whatever the rows' weights. Until that row the old number stays in
its place below 0, and a state saved in between holds it so: a form of the field new
in schema 76, frozen by the fixture `[holt_slopes_by_rows]`.

How far the forecasts then move, against a model of this build that never stopped
(48 states a clock, level half-life 50, trend half-life 200, in noise standard
deviations; median, ninth decile, largest):

| clock | first 200 clock units | 200 to 600 | 600 to 1,000 | past 1,000 |
|---|---|---|---|---|
| even, one weight | 4e-16 / 2e-15 / 4e-15 | 1e-15 / 4e-15 / 1e-14 | the same | the same |
| uniform(0.5, 1.5) steps | 0.012 / 0.028 / 0.041 | 0.009 / 0.016 / 0.027 | 0.001 / 0.003 / 0.004 | under 0.0004 |
| lognormal steps, sigma 1 | 0.07 / 0.15 / 0.31 | 0.04 / 0.09 / 0.16 | 0.007 / 0.015 / 0.026 | under 0.003 |
| whole stamps, about 3 rows each | 0.014 / 0.033 / 0.049 | 0.009 / 0.022 / 0.036 | 0.001 / 0.003 / 0.006 | under 0.0005 |
| Poisson arrivals at 1 ms | 0.47 / 1.7 / 4.8 | 0.23 / 0.85 / 3.0 | 0.04 / 0.11 / 0.52 | under 0.06 |
| Poisson arrivals | 0.61 / 3.0 / 12 | 0.28 / 1.5 / 11 | 0.05 / 0.32 / 2.1 | under 0.2 |
| a fifth of rows 0.01 after the last | 0.67 / 1.8 / 5.9 | 0.51 / 1.7 / 5.6 | 0.10 / 0.29 / 1.1 | under 0.11 |

On even steps at one weight the state goes on as if it had never stopped, to rounding.
Elsewhere the difference is the slope the state brought with it: 2.2.0 had let short
steps throw it, this build keeps it as it finds it and forgets it at the trend's
half-life, a factor of two each half-life. Over the first trend half-life after the
load the forecast's error is about what 2.2.0's would have been had it gone on (0.86 to
1.4 times it; 1.0 to 5.9 times the exact filter's on these clocks), and it reaches the
never-stopped model's (1.00 times the exact filter's) in about five trend half-lives.
No forecast is null that 2.2.0 served, and none is NaN.

At uneven weights (lognormal, of log standard deviation 1; 2 in the third line) the definition
changes on even steps too, a heavy row's slope no longer outweighing the history. The same
measurement (48 states a line, other draws than the table above):

| clock | first 200 clock units | 200 to 600 | 600 to 1,000 | past 1,000 |
|---|---|---|---|---|
| even, one weight | 5e-16 / 2e-15 / 4e-15 | 1e-15 / 3e-15 / 6e-15 | 9e-16 / 4e-15 / 1e-14 | 2e-15 / 1e-14 / 1e-14 |
| even, sigma 1 | 0.047 / 0.12 / 0.18 | 0.025 / 0.086 / 0.14 | 0.004 / 0.014 / 0.023 | under 0.003 |
| even, sigma 2 | 7.9 / 220 / 730 | 6.3 / 140 / 480 | 0.72 / 15 / 50 | 0.07 / 0.92 / 3.1 |
| Poisson arrivals, sigma 1 | 1.2 / 4.2 / 7.8 | 0.83 / 3.4 / 7.0 | 0.14 / 0.79 / 1.7 | under 0.12 |
| whole stamps, about 3 rows each, sigma 1 | 0.039 / 0.065 / 0.13 | 0.020 / 0.041 / 0.066 | 0.003 / 0.005 / 0.010 | none that late |

The large ones are 2.2.0's own slopes, thrown by a heavy row and saved: over the first 200 clock
units its error going on would have been 165 times the exact filter's at sigma 2 on even steps, the
loaded state's is 205, and a model of this build that never stopped has 1.15. Medians over the draws; on
the other lines the three are 1.14, 1.15 and 1.01; 8.0, 13 and 1.03; 1.23, 1.23 and 1.05. The first
forecast after the load was 2.2.0's to the bit in all 432 states of this run and none was null.

And the level's weight under a known start, which a state of schema 75 or earlier holds as a count of rows
begun at one row of weight 1 a clock unit, and which is read from the load on as `A/u`, `u = A/W`: the
forecast at the load is the saved state's, and later ones move where the state's rows were not of weight 1
one first step apart. A `W` above `A/(1 − λ^T)`, more than the rows can hold over the clock since the start,
is cut to that. On the library (24 states a line, saved by 2.2.0 after 60 rows,
half-life 20 rows, 8 targets, the level's rms error over the next 200 rows for 2.2.0 going on, the loaded
state, and this build never stopped; then the largest move of a forecast against 2.2.0's):

| known start, rows | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| one row a unit, weight 1 | 0.174 | 0.174 | 0.174 | 4e-15 |
| hourly rows on a clock in seconds | 0.364 | 0.174 | 0.176 | 1.1 |
| sixty rows a unit | 0.339 | 0.339 | 0.190 | 3e-5 |
| every weight 1,000 | 0.195 | 0.195 | 0.174 | 2e-6 |
| every weight 0.001 | 0.361 | 0.180 | 0.174 | 1.0 |

And the trend's clock under that start, read young. A state of schema 75 counts its slopes by rows, and keeps
beside the count it holds, `V_n`, its rows' own, `n`. So `q = n/V_n` is the share of its slope that is the
rows', as `A/W` is of its level, and the slope is put on the clock at `(1 − λ_b^T)/q` of a settled one, at
most all of it, `T` the clock the rows covered, from that target's own first one: what is left of the count's start,
`V_n − n = λ_b^{T₁}/(1 − λ_b^{s₁})`, gives the step `s₁` it was learned over, leading nulls included. Past some 20 trend
half-lives that is lost in rounding, and the target's weight against the stream's and against `n` says it. The first row, whose slope was read over the clock unit before
it, stands for one of the rows' steps. On rows of weight 1 a unit apart `q = 1 − λ_b^T` and the clock is
settled, to rounding. `-q` is held in the state until the next learned row, and `1 − λ_b^T` in
`w_trend`, where `u = A/W` is formed again then (`holt_known_slopes_by_rows`). The
error of the forecast against the signal over rows 11 to 50, then 51 to 200, after the load
(level half-life 20 rows, trend 80, 120 series a cell; 2.2.0 going on, loaded):

| known start | saved after 1 row | 2 | 3 | 15 | 60 |
|---|---|---|---|---|---|
| unit steps, weight 1 | the same, moves 2e-15 | the same | the same | the same | the same |
| sixty rows a unit | 1.048, 0.480; 1.113, 0.505 | 0.908, 0.416; 0.936, 0.426 | 0.822, 0.367; 0.841, 0.373 | 1.017, 0.370; 1.018, 0.371 | 0.572, 0.231; 0.572, 0.231 |
| weight 1,000 | 0.676, 0.226; 0.705, 0.230 | 0.693, 0.222; 0.704, 0.223 | 0.661, 0.216; 0.667, 0.217 | 0.531, 0.210; 0.531, 0.210 | 0.237, 0.199; 0.237, 0.199 |
| weight 30 | 0.400, 0.212; 0.525, 0.229 | 0.381, 0.206; 0.441, 0.212 | 0.367, 0.188; 0.399, 0.190 | 0.323, 0.200; 0.324, 0.200 | 0.205, 0.190; 0.205, 0.190 |
| hourly rows in seconds | 0.125, 0.388; 0.147, 0.179 | 0.133, 0.343; 0.153, 0.179 | 0.144, 0.376; 0.148, 0.181 | 0.159, 0.364; 0.161, 0.184 | 0.267, 0.406; 0.194, 0.187 |
| weight 0.001 | 0.128, 0.340; 0.152, 0.181 | 0.143, 0.349; 0.148, 0.174 | 0.140, 0.296; 0.161, 0.186 | 0.185, 0.341; 0.150, 0.183 | 0.251, 0.318; 0.183, 0.179 |

Saved after 1,000 rows the largest move of a forecast is 7e-2 (hourly rows in seconds) and 2e-5 or less on the
first four lines. The first forecast after the load is 2.2.0's in every cell. A target that began with 60, 600 or
6,000 nulls at sixty rows a unit, saved 15 of its rows on: 1.263, 0.404 loaded and going on; 1.306, 0.422 the same;
1.111, 0.399 loaded and 1.085, 0.381 going on. The first four lines are worse
than 2.2.0 going on by at most 1.31 times, weight 30 after one row: its level is read at `u = A/W`, which goes
on as if as many such rows had come before the start.

And a seasonal value's weight under that start, which such a state holds, for a phase it has learned, as a
count begun at one row of weight 1 a visit, and for a phase it has not, as unset: an unset one begins at the
weight a bucket carries at the level's rate, and a learned one above that is cut to it where a bucket's rows
weigh less than one of weight 1; the forecast at the load is the saved state's, and later ones move where the
state's rows were not one of weight 1 a bucket.

On the library (six phases, level half-life 2 seasons, seasonal 3, 24 states a
line, saved by 2.2.0 after 3 seasons; the error of the forecast's signal over the next 3 seasons, then the
rest, for 2.2.0 going on, the loaded state, and this build never stopped; then the largest move of a forecast
against 2.2.0's). The first forecast after the load moved in no line, and none was null:

| known start, rows a bucket, weight | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| 1, 1 | 0.433, 0.446 | 0.433, 0.446 | 0.433, 0.446 | 7e-15 |
| 3, 1 | 0.357, 0.331 | 0.357, 0.331 | 0.340, 0.328 | 0.004 |
| 12, 1 | 0.253, 0.268 | 0.253, 0.268 | 0.258, 0.250 | 0.001 |
| 1, 1,000 | 0.777, 0.686 | 0.777, 0.686 | 0.433, 0.446 | 5e-5 |
| 1, 0.001 | 0.613, 0.738 | 0.456, 0.438 | 0.433, 0.446 | 2.5 |
| 3, 0.001 | 0.617, 0.903 | 0.387, 0.323 | 0.340, 0.328 | 2.9 |

The additive form; the multiplicative and the damped ones are within 0.02 of it but at weight 1,000, where the
damped one's figures are lower throughout (0.696, 0.565). Largest move of a fresh fit, all
forms: 4.5.

**The heuristic start, a part of its own.** Under `start="heuristic"` the fitted start is weighed by the rows
it was read from (the level by their weight, the trend by at most the clock its line spans, a seasonal value
by at most its visits' weight) in place of the weight of a long history, so every prediction after the first
served one moves, at one row of weight 1 a clock unit too, where it had been statsmodels'; a saved state's
values continue and its level's and trend's weights are read as its rows' own. The clock `T` since the start
is not in such a state, but the weight it began at is, `λ^T = (W − A)·(1 − λ)`. While that is above 1e-9 the
level is read at `W = A`, `u = 1`, the trend at the share `1 − λ_b^t` of a settled clock, `t = T` less the
first step, the clock from its first row (held below 0 until
the next learned row, a form frozen by `holt_heuristic_slopes_by_rows`), and light rows' seasonal weights are
cut as a known start's are; under it the state is a long history, read at `u = A/W`. The first forecast after
the load moved in no line and none was null. Measured as the known start was, 24 states a line, saved after 60 rows
without a season and after 6 seasons with one:

| heuristic start, rows | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| no season, one row a unit, weight 1 | 1.65 | 1.21 | 0.345 | 1.9 |
| no season, hourly rows on a clock in seconds | 13.7 | 1.86 | 0.298 | 34 |
| no season, sixty rows a unit | 0.410 | 0.407 | 0.284 | 0.021 |
| no season, every weight 1,000 | 0.361 | 0.361 | 0.345 | 0.008 |
| no season, every weight 0.001 | 12.5 | 2.14 | 0.345 | 37 |
| season, one a bucket, weight 1 | 0.905, 0.695 | 0.862, 0.585 | 0.712, 0.472 | 0.42 |
| season, three a bucket, weight 1 | 0.454, 0.433 | 0.446, 0.412 | 0.435, 0.365 | 0.10 |
| season, twelve a bucket, weight 1 | 0.332, 0.260 | 0.330, 0.257 | 0.363, 0.259 | 0.024 |
| season, one a bucket, weight 1,000 | 0.704, 0.592 | 0.703, 0.591 | 0.712, 0.472 | 0.008 |
| season, one a bucket, weight 0.001 | 3.72, 5.51 | 1.99, 0.568 | 0.712, 0.472 | 14 |

2.2.0's docs promised that every prediction under `start="heuristic"` is statsmodels'. That is
withdrawn: the fitted states and the first forecast are, and statsmodels' whole recursion is had by handing its
states to `start="known"`. The oracle grid `holtwinters_heuristic` narrows to those, its six cases retired in
`oracles.toml` and six new ones in their place. What it buys is above. What it costs
against 2.2.0: the first season served at 1.35 times the error with twelve rows of weight
1 a bucket, 1.17 with three, 1.25 at lognormal weights; 1.4 times over the first ten forecasts without a trend
at every weight 1,000; up to 3% over the first two seasons where the half-lives are short beside the held rows;
and a wild value just after the start moves the next forecast 3.4 times as far. Saved 15 rows in (rows 11 to 50
and 51 to 200 after the load; 2.2.0 going on, then loaded): unit steps 2.104, 1.543 and 0.964, 0.343; sixty
rows a unit 1.331, 0.459 and 1.244, 0.396; weight 1,000 0.849, 0.319 and 0.825, 0.306.

The choice: the trend is kept and its weight converted. The alternatives, not taken:
to start a loaded trend again from 0, which throws away a good slope on every even
clock to cure a bad one on uneven ones, and the state cannot say which it holds; and
to keep the old recursion for old states, which needs a flag in the state and keeps
the fault.

The relaxation: the kept `holt` fixtures of schemas 61 to 75 go on under the new definition in place of to
the bit. Each loads, serves the frozen first forecast to the bit, gives no null the frozen rows do not and
the same `weight_sum`, and re-saves bytes that load back the same and go on to the bit. The largest move
over the 16 rows after the save, absolute:

| case | 61, 62, 63 | 64, 67 | 72, 75 |
|---|---|---|---|
| `holt` | 5.9e-3 | 6.1e-3 | 6.1e-3 |
| `holt_inf` | | 0 | 0 |
| `holt_trending` | | | 2.7e-2 |
| `holt_known_horizons` | | | 4.9e-2 |
| `holt_season_add` | | | 7.3e-3 |
| `holt_season_mul_damped` | | | 4.1e-3 |
| `holt_heuristic` | | | 7.0e-3 |
| `holt_heuristic_holding` | | | 3.4e-3 |

The current set (schema 76, in no release) is regenerated for `holt` (3.4e-3),
`holt_trending` (2.2e-2), `holt_inf` (its forecasts 0; the trend's weight in its bytes) and
`holt_heuristic_holding` (3.4e-3), and for `holt_heuristic`, `holt_known_horizons`, `holt_season_add` and
`holt_season_mul_damped`, which this build refuses: they hold a count of rows where a share in `[0, 1]` is
kept now, and only a development build wrote that schema. Three fixtures are new, `holt_slopes_by_rows`,
`holt_known_slopes_by_rows` and `holt_heuristic_slopes_by_rows`: a trend weight of an earlier release, loaded
and saved before a row is learned.
`holt_golden` moves by up to 9.4e-2 and `the_arithmetic_is_pinned_to_the_bit` by its bits; both are
pinned again (their streams have uneven steps and weights). In `crates/rheon-polars` one fixture moves,
`bank_plan525`, whose `holt_kh` is a known start, in the current set and in schemas 72's and 75's: its predictions by up to 0.065 of
`1 + |pred|`, its first row after the save by nothing.
The rules are `state_fixtures_parts/holt_by_clock.rs` and `state_fixtures_extra/holt_by_clock.rs`.
`crates/rheon-core/src/holt/uneven_tests.rs`, `start_tests.rs`, `season_tests.rs` and `heuristic_tests.rs`,
`tests/test_holt_uneven_clock.py` and `tests/test_holt_seasonal_start.py` hold the new definition, and
`tests/test_released_state.py` has its entry.

**A long step's slope is capped.** A slope over a step `s` counts `c = min(s, √3·h_b/ln 2)`, about 2.5 trend
half-lives, `V' = λ_b·V + c`. The mean slope over `s` misses the slope at its end by `q_b·s/3 + q_l/s`, least at
`√(3·q_l/q_b)`, which is at most `√3` settled clocks for the drift any two half-lives are the steady state of.
A step up to the cap keeps every bit. Late after a gap of 30 or 100 trend half-lives the error over forecasts 201 to 600
is 1.01 and 1.04 times 2.2.0's. Where the trend drifted on through the gap the error over forecasts 51 to 600 is
0.9 times 2.2.0's after 300 half-lives, 1.4 after 1,000, 2.4 after 3,000 and 4.1 after 10,000 (192 series a line;
PLAN 1042); where the series stood still it is 1.00. The 50 forecasts
after a gap of 30 to 1,000 half-lives have about half 2.2.0's error or less.

A hundred-and-eighth, **granted by the user, 2026-12-25** (PLAN 982, a tree's perceptron leaf and the step a wild target throws): with
`leaf_model="perceptron"` and `leaf_standardize`, both defaults, a row whose step alone would carry the leaf's
prediction past the row's own target takes the step that would reach it:
`alpha = a min(1, s / (s' a (1 + |z|^2)))`, where it was `a`. `s` and `s'` are the target's spread in the leaf before
and after the row, and `a` the implicit step. The old step was taken in units of `s` and read in units of `s'`, so a
target `D` off moved the prediction by about `D^2`. A change of definition (tier (c)); no field is added and no
schema moves.
Which released states: those of 2.2.0 with a `hoeffding_tree_regressor` that serves linear leaves. `hat_regressor`,
`amrules`, `arf_regressor` and the online wrappers are in no released bank, and 2.1.0 has no linear leaf.
What moves, from the first row after the load on which a leaf's step is cut: the leaf's `bias` and `weights`, the
predictions served from it, and what is read from its errors: the choice between the leaf's mean and its model, the
leaf's residual spread and intervals, the drift tests on those residuals and so which subtree is replaced, and every
residual diagnostic of the spec.
What continues, to the bit and to the byte: a leaf until such a row; its means and spreads, which do not read the
step; unstandardized and ridge leaves; `leaf_prediction="mean"`. What restarts: nothing. A state goes on from the fit
it holds, one that a wild target has already thrown included: that fit comes back at the rate it did before.
The alternative: keep the old step for old states, behind a mark in the file. They would then go on as 2.2.0 does on
every row, and keep the fault: one target far off would still throw such a leaf by its square.
Measured on states that go on. 2,000 leaves each saved at row 5, 10, 30, 100, 300 and 1,000 of a clean stream (three
standard normal features, noise 0.5 on a signal of spread 2.3) under the old step, then fed 2,000 more rows under
each step: 12 of those saved at row 5 differ, by at most 0.78 of the target's spread, and none of the rest differs in
a bit. The nearest target that would have parted them on the next row, in the leaf's own spreads: for the first
hundredth of the states and for the median, 24 and 84 at row 30, 90 and 274 at row 300, 156 and 494 at row 1,000. The
review found the same on 8,000 leaf and 1,600 tree states of its own. The 2.2.0 wheel's file of the release probe
goes on under this build as under that wheel, to the bit (`tests/test_released_state.py`).
What a user may see worse: over a leaf's first 100 rows, 5.3% of 4,000 clean streams err by over 10% more than under
the old step and 4.5% by over 10% less (74% are equal); the review found 3 to 9%, 8 to 12% under unequal weights, and
14% of streams of the default tree worse over rows 20 to 100 after targets jump by 1,000 standard deviations and stay.
The relaxation: one kept file, `v75/bank_hoeffding_tree_leaves` (a 2.2.0 bank whose tree names its linear leaves).
It loads and continues to the bit against its own frozen frames, but it keeps the fit its leaves were saved with,
and the current fixture of the same case is written under the new step, so what it saves is no longer that
fixture's bytes. It is held to tier (a), saved bytes that load back the same, and to the current fixture to the bit in
every field but those read from the standardized leaves' fit: their `bias` and `weights`, their errors' mean, spread
and quantiles, and the stream's own last prediction, residual, interval and residual variance
(`state_fixtures_extra/leaf_step.rs`). The other kept files with a tree (`bank_hoeffding_tree` of 72 and 75,
`bank_pinned` of 75) are under the ninetieth already and need nothing more. Eight current fixtures are regenerated:
`amrules`, `arf_regressor`, `online_bagging_amrules` and `online_bagging_regressor_hat_draws` in `rheon-core`, and
`bank_hoeffding_tree`, `bank_hoeffding_tree_leaves`, `bank_online_ensembles` and `bank_pinned` in `rheon-polars`.
`crates/rheon-core/src/leaf_linear/overshoot_tests.rs` holds the step to its definition and the five models to an
error in proportion to the target.

A hundred-and-ninth, **granted by the user, 2026-12-25** (PLAN 908, CLS-02, with 1040): an `ew_class` state
under its Gaussian likelihood, saved before, goes on under the predictive densities: each class is scored by a Student t
over its own rows and the pooled matrix, in place of the Gaussian at its
moments, and a class not yet seen has `1/C` of one row's share in place of 0.
What moves: `class` and every `p_<class>`, on every row after the load.
What continues: every state's sums, to the bit and to the byte (the layout
does not change, and learning is not touched), so `coef`, `weight_sum` and the
withheld rows; every state under `reg_param` or `var_smoothing`, and every
discrete likelihood's, in every output.
A bagging or boosting classifier over an `ew_class` base goes on from its
saved members too, but learns from here by the new predictions: its drift
detectors, its members' votes and the weight a row is given by a member's error
all read them, so its sums after the load are not those the old build would
have reached. No released bank holds such an ensemble.
The default `min_weight` too: more than some 537 half-lives after the last label, `"full"` and `"tied"` states
read the labelled rows' size at a scale of their own and go on being served, where 2.2.0 withheld every row
(PLAN 1040). At every other age that size is the same to the bit.
What restarts: nothing. A prediction is a function of the saved sums alone, so
from its first row a loaded state predicts to the bit what a model that ran on
this build from the stream's start does.
Measured on 1,232 states written by the 2.2.0 wheel, at eleven rows from 0 to
399 of 112 specs (3 and 12 features; `"full"`, `"tied"`, `"diag"`; no decay, a
half-life of 20, that with a window of 40, with `shrinkage="oas"`, with
`reg_param=0.1`; classes steady, one late, one leaving, spreads of 0.5 to 2):
none refused, every one saved again to bytes that load and save the same, none
apart from the model that never stopped, no row null in one build only. The
first probability after the load moves by a median of 0.04 (`"full"`), 0.02
(`"tied"`) and 0.01 (`"diag"`) from row 80 on, and by at most 0.94, 0.32 and
0.16; before row 80 by a median of 0.18, 0.04 and 0.03 and at most 1.00, 0.69
and 0.18. Under `reg_param` by 0. The new probabilities have the lower log loss
in every one of the 22 cells (features, shape and setting) of that table.
Those medians mix the specs. The largest moves are under `"full"` at a
half-life of 20 with 12 features (rows 1,000 to 3,000 of four streams of three
classes, variances 0.5, 1 and 2, the features correlated at 0.3): the
probability moves by a median of 0.17 and the class named changes on 28.5% of the
rows; on classes half as far apart by 0.24 and on 31%. That is also where 2.2.0
was worst: a log loss of 2.99 and 56% right there, 0.76 and 69% now.
A saved state cannot be moved to `reg_param=0.0` to keep its old numbers: the
load refuses it, since its specs are not the bank's. Only a model started with
`reg_param=0.0` gives them.
The real alternative, scoring a loaded state by its old Gaussians for its life,
would keep the fault in the models that have run longest, and needs a mark in
the saved state.
The relaxation, of kept files under a Gaussian likelihood alone. In `rheon-core`: `ew_class` of schemas 61 to 75,
`ew_class_diag` of 64 to 75, `ew_class_full_oas` and `ew_class_tied_lw` of 72 and 75, and `ew_class_full_oas_diag`,
`ew_class_tied_lw_diag`, `ew_class_window_flat` and `ew_class_window_flat_diag` of 75. Each loads and saves the current
fixture's bytes, as before, which is every sum to the bit; goes on as the current fixture does, every output to the bit;
keeps the frozen continuation's `weight_sum` to the bit and its nulls; and its probabilities part from the frozen ones
by at most the case's largest move, rounded up:

| case | largest move of a probability |
|---|---|
| `ew_class` | 0.65 |
| `ew_class_diag` | 0.72 |
| `ew_class_full_oas` | 0.37 |
| `ew_class_full_oas_diag` | 0.36 |
| `ew_class_tied_lw` | 0.25 |
| `ew_class_tied_lw_diag` | 0.43 |
| `ew_class_window_flat` | 0.45 |
| `ew_class_window_flat_diag` | 0.19 |

The bounds were measured on 2026-12-27, on the prior that ships (the user granted the figures with it that day). It is
an inverse-Wishart of `ν₀ = 2d + 1` and scale matrix `(d + 2) τ_c P`, `d = k` under `"full"` and 1 under `"diag"`, `P`
debiased by `N / max(N − means, 1)`: the t of a class of `n` rows has `n + d + 1` degrees and an unbiased scale at any
`n` and `d`, and `"full"` and `"diag"` agree at one feature. `"tied"` keeps `ν₀ = k + 2`, and its two bounds with it.
The prior is a function of the saved sums and is in no state, so its constants touch no layout.

`ew_class_window` and `ew_class_fixed_window` are under the fifty-seventh already, and `ew_class_priors_reg` and
`ew_class_var_smoothing` go on to the bit. No kept file of `rheon-polars` moves. The current set is regenerated for
the ten Gaussian cases, whose saved states keep every byte, and for `online_bagging_leveraging_me` and, in
`rheon-polars`, `bank_online_ensembles`, whose members learn from the predictions.
The rule is `state_fixtures_parts/ew_class_predictive.rs`; `tests/test_released_state.py` holds a file of 2.1.0
or 2.2.0 to this build's own continuation to the bit in every field, and an older one to its release's own in every
field but `class` and `p_*`, with those two held to this build's own: within `1e-15` for `ew_class`, and within 0.014 for
`ew_class_window`, whose older sums were cut from the window at another row (the fifty-seventh).
`crates/rheon-core/src/ewclass/predictive_tests.rs`, `crates/rheon-core/tests/ewclass_first_rows.rs` and
`ewclass_long_gap.rs`, and `tests/test_ew_class_predictive.py` hold the new definition.

A hundred-and-tenth, **granted by the user, 2026-12-25** (PLAN 1019, where a bounded solve starts): `ewridge` under `coef_min`, `coef_max` or
`coef_sum` starts a solve from its last fit only where the Hessian, each coordinate scaled to a diagonal of 1, has
its smallest eigenvalue above `sqrt(4e-11) = 6.3e-6`, the square root of the solver's tolerance on its gradient.
Elsewhere it starts from the point the ridge and the priors pull to, or from zero. A singular system under
`ridge_scale="mean"` with a ridge of 0 already started from zero; `ridge_scale="sum"`, a prior, and a system that is
nearly singular did not, and kept a part of the last fit that the rows do not decide. A change of definition
(tier (c)): wherever the solve converges, the fit is now a function of the moments alone. A solve that fails still
serves the fit before it, and one stopped at its cap returns where it got to; both are counted, and neither is new. No
field is added and no schema moves.
What may move, from the first solve after the load: `coef`, `pred_*` and what is read from the residuals, where
features are collinear or nearly so. The start changes for two features correlated above about 0.99999 (or, under `ridge_scale="sum"` or
without an intercept, for features whose means are some hundreds of times their spreads); the answer changes only much
nearer to collinear, in the review's 5,280 pairs of solves at a smallest eigenvalue under about `1e-11`. Features are
collinear too while the rows are fewer than they are: of 86,400 solves at the merge, of 3 to 50 features over
their first 200 rows, 1,353 moved, every one at a smallest eigenvalue under `1e-15`. And under
`ridge_scale="sum"` with a ridge of 0 the count `solve_failures`, which now counts each solve of a singular
system, as `"mean"` does.
A second cause in the same fits (PLAN 1070): with a fixed sum and collinear features the solver now takes the sum out
about its largest coefficient, and so the first solve after the load may also split those features differently, toward
the equal split, while the predictions on the rows seen stay the same to rounding.
What continues: every other bounded fit, to the bit, and every fit without bounds or a fixed sum. One start above
the threshold did change, a target's first solve under `prior_from` with a ridge above 0: it began at the prior and
begins at the weighted mean of the ridge's point and the prior; its bits are expected to hold, since the answer is a
direct solve on the final working set, and no fixture moves. What restarts:
nothing. The saved coefficients are served until the next solve, which reads the saved moments. There is an
alternative, to keep the old start for old states, but it would need a mark in the file, and the old answer is one
that a second solve of the same moments does not give.
Measured: two equal features, `y = 2a` for 200 rows and then `0.1a` for 200, a half-life of 20, slopes at most
`[0.1, 10]`, `ridge_scale="sum"`: `(0.1, 0.0019)` before, `(0.0510, 0.0510)` now, as `gram.solve` reads. The
predictions of both are the same wherever the two features are equal. Of 28,800 solves of 3, 8, 20 and 50 features
correlated 0 to 0.75, warm-started along decayed streams, none differs in a bit from the solver before.
The relaxation: none. No kept or current fixture moves.
`crates/rheon-core/src/ewridge/bounded_start_tests.rs` solves one state from fits it never had, on every path;
`crates/rheon-core/tests/bounded_start.rs` holds the model to a fresh solve of moments summed from the rows.
`crates/rheon-core/src/qp_start_tests.rs` holds the condition on both sides of its turn, in any units of the features.

A hundred-and-eleventh, **granted by the user, 2026-12-25** (PLAN 1057):
`dist_fit`'s `lognormal`, `gamma` and `weibull` under a `resolution`. The
information of a rounded row is a sum over the bins. It was right only where the
first 81 bins above `floc` hold the law but for 1e-7. Elsewhere it is now summed
from the law's mode outwards. The `gamma` also reads a bin over
four of its spreads wide at more nodes, in a row's own score too.

What continues: every saved state loads and saves the same bytes, and goes on
to the bit where the first 81 bins hold the law and, for the `gamma`, no bin that
holds any of the law to 1e-15 is over `4/√a` wide in `ln(y − floc)`: four spreads at the mean,
and 3.5 for a bin 2.5 spreads under it at a shape of 400. From there up to four
spreads, where the bin was read by one 8-point panel and now is by two, a row's
score moves by at most 2.5e-6 of a spread within three spreads of the mean and
1.1e-5 at four, and an entry of the information by at most 2e-6 of itself, each
to the right value (the two rules side by side over shapes of 9 to 1e6;
`a_gamma_bin_up_to_four_spreads_moves_to_its_right_score`,
`crates/rheon-core/src/dist_fit/lattice/tests.rs`).
What moves, each to the right value:
- A law far above `floc` for its spread. 2.2.0 served nothing there, or held a
  `weibull` at its first fit.
- A law that starts at `floc` and is wider than 81 steps, as waiting times
  recorded to a hundredth of their mean are. 2.2.0 ran on information that
  was off: for an exponential at a step of 0.003 to 0.05 of its scale, 31 to
  38% too much for the scale. The fits served, and their steps and
  their test of convergence read it.
- A `gamma` whose step is over four of its spreads. 2.2.0's score of the bin
  that holds the law was off by 1e-3 of itself at 5 spreads and 3% at 6, and
  had the wrong sign and size from 8.
What restarts: nothing.
Measured on 27 states of 2.2.0, three families at levels of 50 and 100, saved
at rows 40, 1,000 and 2,300 of 4,000: all loaded, and all ended within 3e-3 of
the never-stopped model's parameters. The longest wait to the first served row
was 2,990 rows, a `weibull` that 2.2.0 had held at a wrong fit, saved at row 40.

The relaxation: the fixture `dist_fit_gamma_resolution` is not what this build
writes to the bit. `the_committed_fixtures_are_what_this_build_writes` trains the
model anew for 300 rows. The start's search ends where the likelihood stops
rising at the rounding, and its path now passes right information. The state
written is held within `10⁻⁶` of the fixture's, each double relative to its
frozen twin, and its layout to the letter (`RESOLUTION_START`,
`RESOLUTION_STATE` and `the_resolution_start_holds_its_bound`,
`crates/rheon-core/tests/state_fixtures_parts/per_node.rs` and
`state_fixtures.rs`), as the forty-eighth's are; a regeneration leaves the file
while it holds. The bound, measured on Linux x86-64 on 2026-12-25 and rounded
up: 12 of the state's 46 doubles differ, all one target's, a sum of slopes that
nearly cancels by 5.5e-7 of itself, the parameters by 4.5e-8 and 6.5e-9, the
information by 1.0e-8. On macOS arm64, where the file was written, the largest
is the same 5.5e-7 of the same sum (read at the merge, 2e009bb46). The next 16 rows of the state trained anew differ by at most
1.2e-8.
The file itself loads, goes on to the bit and saves its own bytes again, and
2.2.0's file of the case (`v75/`) converts to its bytes, so it stays as
committed: renewed, that conversion would fail instead. No layout changed and
there is no schema bump. Every other fixture of `dist_fit` stays to the bit.
The alternative, the former sum for saved states, would keep them from serving,
and needs a mark in the saved state.

A hundred-and-twelfth, **granted by the user, 2026-12-25** (PLAN 889): a
`quantile` state saved before schema 76 goes on under the served level, a
change of definition (tier (c)). *Which states*: every `quantile` target under
the MAD scale (schema 64 on). One under the RMS scale (1.0.0 to 1.3.0, schemas
61 to 63) keeps no residuals a level could be read from and goes on in its old
band with none. *What continues*: the coefficients, the Gram, the scale's
sketch, the weights and counts, the rows held for the refit and its clock, all
as the ninety-third says; `n_eff` to the bit; every other spec of a bank to the
bit. *What starts*: the store the
level is read from. Where the refit still waits, its rows are held, so the
level is read from their residuals at the standing fit, exactly as a stream
that never stopped reads it; and the one-pass sizes `|e|` those rows carry,
from which the warm scale is read, take the sign of the same residuals at load.
Without the signs the scale was the median of `|e|` about 0, grew with the
fit's own distance from its level, and with the new band's level fed back: a
state saved at row 20 to 200 at a half-life of 12 ran to predictions near
-2,000. Where the refit is past, or there is none, only
the sketch of `|e|` is left, sizes of residuals of which some were taken before
any fit stood. No level is read of those: the store starts empty and takes the
rows this build predicts. The rows it never had weigh `U` in the level served,
the weight the state holds, and are at the level they were served at, 0 at the
intercept of the fit as it was saved (`unread`, `stood`); so the first
prediction is 2.2.0's to the bit, and the level comes in as new rows outweigh
them: under a half-life with it, and with none only as they outnumber them. A
bet won against that level lets those rows go, and the store with them where
the store is the greater share. (A store built from the sizes, with guessed
signs, was tried first: 32 states outside the Cauchy streams then ran more than
20 noise deviations off, most of them saved at rows 5 and 20.) The features'
means and variances, which the slopes are read at, are the scale's where it
kept them and the Gram's otherwise. The rows read from the load on are taken by
those means, the store and the bet at one weight, their own cut to the inverse
of their leverage where that is past 1; the bet starts even, and the heaviest
weight it stakes against (`top`) is that of the first row after the load. A
target's count of rows (`nobs`, `wsq`) goes on as saved: late rows it counted
whole decay out as counted, and one that comes after the load counts by its age.
`Σv²` starts too, which Kish's size is read from and 2.2.0 did
not keep; it replaces the ninety-third's seed, `wsq`, whose rows decay once a
step where these decay twice, and which read a settled stream at half its size.
It is the rows' own, exactly, where the refit's held rows or the Gram hold every
row. (A state saved before schema 73 kept neither sum, and goes on reading its
rows' count.) Otherwise it is `wsq (1 + λⁿ) / (1 + λ)`, `n` the rows learned, exact for
rows of one weight a unit of the clock apart. *What cannot be known*: that sum
where the weights are uneven, or the steps are, and rows have left the Gram and
the refit's buffer. The same form is then right on average over weights drawn
alike, and for one state the size read is 0.16 to 1.93 of the true one under
log-normal weights and 0.01 to 1.6 with one row in a hundred a thousand times as
heavy. It is wrong for as long as those rows weigh. *What restarts*: nothing. *What moves*: the
band (its width by the rows in hand), so which rows are Newton steps; the
prediction, by the level; nulls, `not_identified` until Kish's size reaches
about two rows a coefficient, also in the middle of a stream under very uneven
weights; `coef`'s intercept; and the diagnostics fed by the residuals, of which
`cusum_*` is also divided, while the refit still waits, by a share that counts
what the band's smoothing leaves of a level, its sums going on as saved.
*A state that only predicts* moves where its refit still waits: 58 to 80% by
save row of the first predictions after the load move, by a median of 0.06 of
the noise's scale at the median level, 0.6 at 0.1 and 0.9, and 1.3 to 1.9 at
0.02 and 0.99, among those that move. Past the refit, or without one, it
predicts what 2.2.0 does to the bit. Of all the first predictions 2.2.0 gives,
12% are withheld, as a run of this build that never stopped withholds them,
until Kish's size reaches two rows a coefficient.
*Measured* on 60,750 states of 2.2.0 (135 streams of normal, Student-t(3),
exponential, heteroscedastic and Cauchy noise; weights equal, log-normal, or
with one row in a hundred a thousand times as heavy; 1, 3 and 10 features;
levels 0.02 to 0.99; half-lives of 5 rows to none; saved at rows 5, 20, 60, 200,
499, 500, 501, 1,500 and 3,000; the refit on and off), each of which re-saves
bytes that load back the same. The check loss over the 100 rows after the load,
geometric mean by save row and without the Cauchy streams, against 2.2.0's own
continuation and against a run of this build that never stopped:

| weights | over 2.2.0's | over a run that never stopped, refit on / off | worst stream over 2.2.0's |
|---|---|---|---|
| equal | 0.59 to 0.88 | at most 1.04 / 1.13 | 2.02 (0.99, half-life 5, saved at 1,500) |
| log-normal | 0.45 to 0.84 | at most 1.11 / 1.36 | 5.74 (0.99, heteroscedastic noise, half-life 1,000, saved at 500) |
| 1% heavy rows | 0.50 to 0.84 | at most 1.32 / 1.45 | 3.41 (0.99, normal noise, half-life 1,000, saved at 3,000) |

0.59% of the streams are past 1.5 times 2.2.0's. The worst from there on is 3.6
times over the next 200 rows (heavy rows, normal noise, 0.99, half-life 1,000,
saved at row 1,500) and 2.8 over the 700 after (heavy rows, heteroscedastic
noise, 0.99, no half-life, saved at 501). Over a run that never stopped the
worst is 3.7 times at equal weights, 8.2 at log-normal ones and 10.4 with heavy
rows, all at 0.99 over the first 100 rows. On the Cauchy streams the geometric
mean over the 1,000 rows is 0.85 of 2.2.0's and 1.01 of a run that never
stopped's, and the worst 8 times (0.02, heavy rows, no half-life, saved at 501) and
12 times (0.99, heavy rows, no half-life, saved at 1,500). 71 states are, on
some row, more than 20 noise deviations off and more than three times as far as
either other run: 66 on Cauchy streams, up to 1,787 deviations off where 2.2.0's
continuation is 20 and the run that never stopped 127; 5 not, up to 40, under
heavy rows, where one wild row is among the few the level is read from. 2.2.0's
own continuation is that far off, beyond both others, in 682 states, 151 of them
not Cauchy. The mean distance of the share of targets under the prediction from `τ`
in the first 100 rows is 0.052, against 2.2.0's 0.137 and 0.033 of a run that
never stopped. 329 states turn null on a row where neither 2.2.0 nor the run
that never stopped does: none at equal weights, 202 under log-normal ones (a
median of 1 row, at most 18) and 127 with heavy rows (a median of 20, at most
360).
*The relaxation asked for*: the kept fixtures of the
ninety-third exception are held to the moves below in place of its own
(`quantile_conquer.rs` in `crates/rheon-core/tests/state_fixtures_parts/` and
`crates/rheon-polars/tests/state_fixtures_extra/`). The core
files' predictions move by, at most, of `1 + |frozen|` (macOS arm64; the
ninety-third's bound in brackets): `v64..v67/quantile_mad` `8.11e-3`
(`4.4e-3`), `v64..v67/quantile_refit` `3.80e-2` (`7.8e-3`),
`v64..v67/quantile_refit_done` `1.72e-2` (`1.65e-2`), `v72/quantile_mad`
`5.29e-2` (`3.60e-2`), `v72/quantile_refit` `1.98e-2` (`7.8e-3`),
`v72/quantile_refit_span` `1.93e-2` (`1.70e-2`), `v75/quantile_refit` `1.81e-2`
(`1.23e-2`), `v75/quantile_refit_done` `8.5e-3` (`6.0e-3`),
`v75/quantile_refit_span` `2.14e-2` (`1.68e-2`: a row whose level is one step
of its read away, not a fault. Row 8 after the load has a leverage of 1.07 and
is taken at 0.936 of its weight. At row 14 the store holds 11.6 rows of weight
and 0.7181 of them are under the fit, where row 8 whole would make it 0.7193.
The level is 0 while that share is within half a row of `tau`, an edge at
0.7183, so row 14 is served a level of 0.0093 and would have had none; a row
later the two are 1.7e-4 apart); the others stay
within the ninety-third's, `quantile` and `quantile_uneven` (the RMS) moving as
it says and `v75/quantile_uneven` not at all. Of the banks', `bank_breaks_factor`
moves most (`v75`): predictions `5.04e-2`, residuals
`7.73e-2`, coefficients `7.68e-2`, `studentized_*` `0.66`, `cusum_sq_*` `0.39`,
`cusum_*` `1.07`; then `v72/bank_calibration_clock_embargo` (`3.20e-2`,
`4.55e-2`, `calibration_wald_*` `0.64`), `v72/bank_robust_se_types` (residuals
`2.99e-2`, coefficients `1.99e-2`, `support_coef` `1.31e-6`, `se_coef_*`
`2.45e-2`), `bank_robust_se_warming` (`v72` `warm_quantile`'s predictions
`8.77e-3`, residuals `2.07e-2` and `support_coef` `3.71e-7`; `v75` `se_coef_*`
`1.73e-2`) and `v75/bank_diagnosed` (coefficients `7.48e-4`,
`calibration_coverage_*` `1.68e-2`, `calibration_wald_*` `0.50`). No null moved in any.
`tests/test_released_state.py` reads the released wheels' own `quantile` files
of 1.4.0 to 2.0.0 as it does those of 2.1.0 and 2.2.0 under the ninety-third:
`weight_sum`, `withheld_reason` and every null the release's, the values the new
rule's. Those files are inside their least-squares warm-up, where the
ninety-third let nothing move, and now carry the level. `pred_*` parts from the
release's by up to `0.40` of `1 + |v|` in the files of 1.4.0 to 2.0.0 and 2.2.0
and `0.46` in 2.1.0's, held to half as much again. The five schema-76 core
fixtures under the MAD and four schema-76 bank fixtures were regenerated, and
`quantile_raw`, whose store keeps the features' means, is new; no `v61..v75`
file was touched.
A hundred-and-thirteenth, **granted by the user, 2026-12-25** (PLAN 1039; the window of
PLAN 1060 at the end): the mean weight that sizes a prior, a ridge or a step reaches the
rows' scale from any older one. The eighty-seventh gave a state saved before it a mean
of 1 for its history, moving from its first weighted row after the load. As the mean was
taken, `m + (w − m)/(λW/m + 1)`, it could not move for a state whose rows and history
both weigh under about 1e-16: the correction cancels `m` to 0, and the guard kept 1.
Those states read `w` over 1 for good: `sgd` took steps of nothing, `rls`'s prior stayed
worth rows of 1, and neither learned. Now, where that form leaves less than half of `m`,
the mean is `(λW + w)/(λW/m + 1)`, the same number with no subtraction, and they switch
as the eighty-seventh says every such state does. (tier (c).)

Which states: a `pa`, `sgd`, `ftrl`, `rls`, `krls`, or sum-scale `ewridge`, `huber`
or `quantile` state saved by 2.2.0 or before, whose rows weigh under about 1e-16; and an
`rls` state, or a `krls` one without decay, up to the weights given below, whose model
starts again. Every other saved state goes on as under the eighty-seventh, to the bit. One
live stream moves beside them, whatever saved it: `rls` under a decay, where a gap of
about 50 half-lives or more follows a fit that holds about one row and the next row
weighs under about 4.4e-16 of it (in 400,000 random streams of 1 to 6 rows before the
gap, 5,119 started again, each with one row before it). No schema and no field moves.

What continues. In `sgd` and the other models but `rls` and `krls`: the coefficients
saved, `n_eff`, `w_sum`, `w_target`, Kish's sums and `cfg`, so the same rows are served
and withheld; the predictions served move, as the steps are of another size. In `rls` and
`krls` where the model does not start again: the same.

What restarts, in `rls` and in `krls` without a decay. The prior is held in the factor
the rows were folded into, and taken down to the rows' own size by a downdate. The model
starts again under either of two conditions, `u = 2^-53`, `W` the weight held, `n` Kish's
size of the rows held, or, where that is below one row, `W` over the newest row's weight,
and `4u` what one fold rounds a pivot's square by at the most:

- the prior at one row's weight, `W/n`, is within the rounding of `n` folds at the size
  it was held at, `W/n <= 4 u n sized`, and it outweighs the rows in every pivot (for a
  state saved without a mean, weights under `4.4e-16 n`: 1.8e-14 for 40 rows, 4.4e-13
  for 1,000);
- a pivot is left with `4 u n` of its square or less.

It is then a new model from that row, which it learns as its first, to the bit: the
factor at the prior alone, the right-hand sides, the coefficients at `coef_prior`,
`weight_sum`, each target's weight, Kish's sums, the mean and its count, and the noise
gate; in `krls` the dictionary too. The bank restarts with it what a drift reset does:
the residuals' spread, `settled_frac`'s clock, the selection scores, the residual
quantiles, autocorrelation, metrics, conformal and drift sums, and the diagnostics. So
the floors withhold its first rows as a new model's. One thing stays: `krls`'s bandwidth
measured from the features (`gamma` left out), which holds no digit of the factor.

The second condition, and the first under about `4u` a row, are where digits are lost:
taking the prior out leaves its rounding under right-hand sides that were kept, and
coefficients of any size (up to 6,000 where the rows' own were 2, the same recursion run
in Python). The first reaches `n` times further, where the factor still reads its rows:
kept, 1,000 rows of 1e-14 give coefficients 0.022 off, of 3e-13 7.3e-4. The restart is
the conservative choice there. The line is the worst case of the rounding, above which
every pivot keeps the prior it is heading to whatever the features; the second condition
alone is not safe, as features collinear to 1% at 40 rows of 1e-15 gave 6.9 times the
targets' spread in 1 stream of 12; and each fit let go was at least half prior, 2.2.0
having it predict close to its prior. A finer test is PLAN 1107.

It makes three sentences of the eighty-seventh false, for the three kept cases below and
for no other:

- "every case of these models moves but `sgd_unstable` and `sgd_tiny_weights`":
  `sgd_tiny_weights` moves;
- "within ... 3.2e-2 for `sgd` ... and to the bit for `rls`": not in these three;
- "`rls` none (no row of the continuations is due a re-size)": `v75/rls_tiny_weights`
  has one.

The relaxation, on three kept core states and per case, the other cases of `sgd` and
`rls` staying at 3.2e-2 and at the bit. Largest `|got − frozen| / (1 + |frozen|)` of a
prediction over the frozen continuation (macOS arm64, 2026-12-25):

| kept state | bound before | measured | bound |
|---|---|---|---|
| `v72/sgd_tiny_weights` | 3.2e-2 | 0.2738 | 0.28 |
| `v75/sgd_tiny_weights` | 3.2e-2 | 0.2738 | 0.28 |
| `v75/rls_tiny_weights` | 0 (the bit) | 1.034e-2 | 1.04e-2 |

In none of the three does the model start again: `n_eff` is the frozen one to the bit on
every row. No kept state reaches the restart; tests hold it to a fresh model and a fresh
bank to the bit (`rls_resize_tests.rs` and `krls/ridge_tests.rs` in `rheon-core`,
`fit_restart.rs` in `rheon-polars`). Everything else the eighty-seventh holds of them is held as it was. `v72/rls_tiny_weights`
goes on to the bit. `bound` in
`crates/rheon-core/tests/state_fixtures_parts/own_size_788.rs` names the three.

The alternative, not taken: keep `m = 1` for these states. It keeps a fit that never
learns, for the weights under the rounding of 1 only; a state at weights of 1e-15
switches today and one at 1e-17 does not. After 2.3.0 the change would also move states
that release saves with a mean left behind by a gap, so it costs least now.

The window of PLAN 1060, granted the same day ("Load, stop predicting"): a bank saved by
2.0.0 or 2.1.0 whose `window_size` (`window_rows` of `krls` and the kinds that keep their
rows) is no longer than its `embargo`. Those releases dropped a row from the window that
long after it was learned, so they predicted from rows already older than the window; a
window holds a row by its own time since (time rule 4), so a row has left such a window by
the time it is learned. 2.2.0 refused the file, against tier (a). It loads, re-saves the
same, and goes on from the rows it holds until they have left the window; from there every
field read from the window is null, and `withheld_reason` names the gate or the fit that
held it, there being no reason of an empty window's own. A notice says that no prediction
will come and to build the bank again with a window longer than the embargo. The alternative,
not taken: a window of `window_size + embargo`, a setting its owner never gave, and near to
what those releases read but not the same: on the kept file's stream 2.2.0 under it holds
another weight than 2.1.0 on 55 of 120 rows. The relaxation: of
`v72/bank_window_within_embargo`, written by 2.1.0's released wheel, the continuation is not
held to 2.1.0's (`state_fixtures_extra/window_within_embargo.rs`): it is held to the load,
the re-save, the notice, and no number in a row once the rows held have left the window,
where 2.1.0 gave one in every row.

A hundred-and-fourteenth, **granted by the user, 2026-12-25** (PLAN 1053, `garch`'s projection onto its limits; tier (b),
a correction of a computed value).
A step that would leave the limits goes to the nearest point inside them in the metric of the fit's information. Where
the sweeps that find it do not settle, it is solved for exactly, and 2.2.0's exact solve could return another point, one
outside the limits included: it excused a multiplier against the largest, which is of another unit, and took sets of
limits that cannot all hold at once. No field is added, no schema moves, nothing saved is read under another meaning.
*Which states*: those of 2.1.0 and 2.2.0 with a `garch`. *What continues*, to the bit and to the byte: every state's
load and save, and every row until a step is solved exactly. *What moves*, from that row on: the fit's coefficients,
and the variances, forecasts and standard errors read from it. *What restarts*: nothing. A state goes on from the fit
it holds.
There is no bound on the move, because there is none on the old error: on 4,000 random projections it was over 1e-6 of
a standard error on 471, and up to thousands of standard errors.
Measured on states that go on, at the final code (macOS arm64, the released 2.2.0 wheel against this build, so with
PLAN 1027's stop and the start's changes below in it): 10,020 states, each of 3,340 streams saved by 2.2.0 at rows 260,
400 and 700 and fed the rest of 1,200 rows by both. Ten forms (GARCH normal, t with two inputs and skewed t with three;
GJR normal and t with one and three inputs; FIGARCH at `truncation=100`; EGARCH with none, one and three inputs), returns
of sizes `1e-4` to `1e4`, inputs of `1e-9` to `1e9`, `warm_rows=200`. At row 1,200 the coefficients of 368 differ, 326 of
them in fits that had started. The most is 2.2e-9 of a coefficient, with returns and inputs taken to size 1, and the
median 2e-14. No variance served moved by more than 3.6e-13 of itself, and none was served on another row. One FIGARCH
state still waiting gave `not_identified` for `not_converged` on six rows. Which of them reached an exact solve was not
counted. An earlier form of the solve moved 8 of 4,000 other states (Linux), by up to 6.0e-8 of a coefficient.
The alternative: keep 2.2.0's solve for old states, behind a mark in the file. They would keep points outside the
limits, where the variance need not be positive nor the process stationary.
*The relaxation*: four frozen files, `v72/garch_started`, `v72/garch_skewt`, `v75/garch_started` and
`v75/garch_skewt`, held to tier (a), saved bytes that load back the same, in place of the current fixture's bytes, which
they are but for `theta` (`crates/rheon-core/tests/state_fixtures_parts/garch_projection.rs`). Each loads, saves bytes
that load back the same, and continues to the bit over its own 16 frozen rows; but neither case's fit has been accepted
by then, so every prediction of those rows is null and `weight_sum` is the one number compared.
The two current fixtures of the same cases, regenerated on macOS arm64 at the final code, differ from the kept ones in
the schema and in these coefficients of a fit not yet served, and nowhere else.
`garch_started`, the second series: `theta[1]`, at its limit of 0, `7.668e-19` to `7.812e-19`.
`garch_skewt`, the first series: `theta[0]` 1.16813685919 to 1.16813691433 (4.7e-8 of itself), `theta[2]`
0.50278197474 to 0.50278195127 (4.7e-8), `theta[4]` by 1.3e-11 of itself; the second series: `theta[0]` to `theta[3]`
by 1.5e-13, 2.4e-12, 1.4e-12 and 3.4e-14 of themselves.
`crates/rheon-core/src/garch/exact_tests.rs` holds the solve to its definition.

Without a number, **granted by the user, 2026-12-25** (PLAN 1064, 1065 and 1077, what a start of `garch` is judged by;
tier (b)): no layout changes, no state is refused, no kept or current fixture moves and no check is relaxed. *Which
states*: a `garch` saved while it still waits for its start. One that has started reads none of this.
1064, with inputs: the check that the rows tell each input from `omega` scales the information to a unit diagonal
without a product of two diagonal entries that can leave the doubles. Where that product is an ordinary number the pivots
are the same to the bit. A model at returns times 1e50 or 1e-39, or times 1e18 at weights of 1e-100, waited for good; it
starts on the same row in every unit now.
1065, under `vol="figarch"`: a lag weight that rounding leaves below 0 is read as 0, as the filter reads it, at a point
inside the parameters' region and where the largest square of the start's rows makes it more than a part in 1e10 of
`omega`. Elsewhere it is read as 2.2.0 read it. A point on the face `beta = phi + d` was refused after a return 1e10
times the others at a weight of 1e-20, and misread after one of 1e8.
1077, under `vol="figarch"` with `warm_rows` or `warm_span` given: where the fit ends at `phi = beta` the rows cannot
tell `omega`, `phi` and `beta` apart along one direction, in which `d` has no part, and the error of `d` that the start
waits on is read with that direction left out. 2.2.0 inverted the whole information, singular but for its rounding, and
got the same error or an infinite one by the sign of the last pivot. `omega`'s own error need not be finite where it sits
on its floor, which is not tested. So a loaded model may start on a row where 2.2.0 would have kept waiting, and never
the other way. The default start also needs the errors of `phi` and `beta` to be at most 0.152, which are still read from
the whole information, so there it waits as it did.
Measured: 70 `garch` streams of 2,500 rows against the 2.2.0 wheel (the four processes, with an input and without on the
three that take one, the default start and `warm_rows=400`, five seeds each) give the same output to the bit in all 350
columns. On 1,063 tries of a start over 200 simulated FIGARCH streams at `truncation=100` the old and the new reading of
`d`'s error gave one decision. On 24 streams of 2,000 rows whose level falls to 1e-5 half way, at `truncation=100` and
`warm_rows` given, 2.2.0's reading started 13 and left 11 waiting, one of them otherwise on Linux than on macOS, and all
24 start now; at the default `truncation` of 1,000 none of the 24 ends at `phi = beta` and all start by either reading.
`crates/rheon-core/src/garch/start_units_tests.rs` and `start_d_tests.rs` hold them.

A hundred-and-fifteenth, **granted by the user, 2026-12-25** (PLAN 907, `pca`'s test of a gap; tier (c), a change of
definition). The user's choice among the alternatives below: a saved model takes the new rule once loaded.

2.2.0 withheld all four fields of a component until Anderson's ratio, its limit scaled by the
rows' kurtosis, told its variance from both neighbours'. The variance and the share are now
written once Kish's size passes `j + 1`, and the loadings and the score also need the gap to
be past its own error, read from the fourth moments. The moments are stepped after the
directions, and under `svd` carried with them as they turn. No field is added and no schema
moves. `fourth` keeps its name and changes its meaning in one respect. 2.2.0's was the decayed
mean of the rows' fourth powers along whatever direction each slot held before each row, left
at its slot when the directions changed order. It is now read as the moment along the direction
the slot holds. The two agree while a slot's direction is steady, and differ after a far row
takes a slot and in a direction's first rows.

*Which states*: every `pca` saved by 2.1.0 or 2.2.0, under any method.

*What continues*: the load, and the model's state saved again, to the byte but for the moments
that start again (a 2.2.0 file is schema 75 and re-saves as 76, as before this change); the
mean, the trace, Kish's size, the directions and the variances, and so every number both builds
write, to the bit. One case apart: under `ccipca` and `oja`, a row whose spread is over
`(k eps)^-2` of the whole history's (a deviation some 1e15 times the others) starts the
directions again.

*What moves*: which fields are null, and `withheld_reason` with them. Variances and shares
appear where 2.2.0 wrote null; loadings and scores go null where the gap is not past its
error, and may appear where the kurtosis factor alone withheld them. `fourth` takes its next
rows under the new step.

*What restarts*: a fourth moment below its variance squared. A mean of squares is at least the
square of the mean, so no direction's moment can be there (exactly so under `svd` and `oja`,
whose variances are such means; `ccipca`'s is an estimate of one). It starts at `N l^2`, what
one row among `N` of equal weight leaves when it holds the whole variance. The gap's squared `t`
is then at most `1/(8/9 - 1/N)`, about 1.1 against 9.21, and the direction is withheld until
rows give it a moment of its own. Where `N l^2` leaves the doubles, `fourth_scale` moves up and
every moment with it, by a power of 16. Two kinds of state hold such moments:

- One saved after a far row. On 108 files saved by the released wheel 20 rows after a row of
  100, 1e4 or 1e80 times the others, or none (three methods, three half-lives, three seeds):
  26 of the 27 `svd` files with a far row and 18 of the 18 `ccipca` files with one of 1e4 or
  more; no `oja` file, and none of the 27 without a far row. The far row's direction is then
  written after the load in 1 of the 54 `svd` and `ccipca` files with a far row (42 of 54
  without the restart; 0 where this build ran from the first row). In that one (`svd`, 100
  times, no decay; 533 of 2,000 rows; 2.2.0 writes it too) the stale moment is above its
  variance squared, nothing in the file tells it from a sound one, and it goes on as saved.
- One saved in its first rows, since 2.2.0 left out of a direction's moment the row that made
  it: a quarter to two thirds of directions at rows 4 to 30, and past row 60 up to 4% under
  `svd` and none under the others. Saved at row 5, 15 or 30, a loaded state writes its loadings
  on at most 1.0 point in 100 fewer of the 2,000 rows after than one this build ran from the
  first row (12 seeds, 20 columns, normal and t(5) rows, half-lives of 60, 250 and none).

Every other moment goes on from its saved value.

*The measured bound*: 0 on every number both builds write. 72 states saved by the released
2.2.0 wheel at row 500 (three methods, half-lives of 60, 250 and none, 8 seeds; 20 columns,
factors of variance 8 and 4, multivariate t(5) rows) and fed 1,000 more rows by both: all
4,002,911 numbers both write are the same to the bit; 39,828 are written by this build alone
and 407,295 by 2.2.0 alone. On the 108 files above, all 5,099,963. On the ten kept files, 16
rows each (`v72` and `v75` alike; macOS arm64):

| case | variances and shares, null to a value | value to null | loadings and scores, value to null | null to a value |
|---|---|---|---|---|
| `pca` | 34 of 64 | 0 | 8 of 60 (component 0, rows 9 and 10) | 0 |
| `pca_early` | 62 of 64 | 0 | 4 (component 0, row 15) | 0 |
| `pca_ccipca` | 32 of 64 | 0 | 12 of 64 (component 0, rows 4, 7 and 8) | 0 |
| `pca_far` | 32 of 64 | 0 | all 64 | 0 |
| `pca_oja` | 4 of 32 | 0 | 0 of 56 | 0 |

In the saved bytes the kept files, loaded and saved again, are the current fixtures' of the
same cases but for `fourth`. One moment starts again in each `pca_early` and one in
`v72/pca_far`, whose `fourth_scale` rises with it. `v72/pca_far` also differs elsewhere, as it
did before this change, and stays under the 83rd exception's rule for that.

*The alternatives*: let every saved moment go on as it is: a loaded file then writes the far
row's direction for as long as the row is remembered, for good without decay, in 8 of 9
`ccipca` files (1e4 times) where 2.2.0 itself wrote it in 2. Or start every moment of an old
file again: that cures the last file too, and withholds every direction of every old state until
the moments rebuild, without decay for at least the 2,000 rows measured. Or keep 2.2.0's test for
old states, behind a mark in the file: it keeps the fault, a direction that is not there written
on a third of rows on heavy tails.

*The relaxation*: in `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`, the ten files `v72`
and `v75` of `pca`, `pca_early`, `pca_ccipca`, `pca_far` and `pca_oja` are held by
`crates/rheon-core/tests/state_fixtures_parts/pca_gap.rs` to: tier (a); each fourth moment as saved, or `N l^2` where
it was below its variance squared; the current fixture's bytes but for `fourth` and `fourth_scale` (`v72/pca_far` by
the 83rd exception's rule); every number of the 16 rows that both write, to the bit; a component's loadings and score
written or null together; and no variance or share gone null. The 83rd exception's module, `far_sums.rs`, keeps
`ew_cov_lw_far` as it was and hands `v72/pca_far`'s continuation to this one.
`crates/rheon-core/src/streampca/restart_tests.rs` holds the restart on each side of its condition.

Without a number, **granted by the user, 2026-12-25** (PLAN 1017, the step of a `quantile` row outside its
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

**`hmm`'s transition counts** (PLAN 1059; the user, 2026-12-25; no number, since no
frozen file's check is relaxed; tier (c)). A learned row adds its weight to the
counts, split as the filtered joint of consecutive states. The joint was formed
about the largest density of all the states. Where the chain cannot enter that
state on the row (its predicted chance is 0 in doubles: a `transition` with
zeros, or `transition_prior=0`) and the row is likelier there by about 708 nats,
the densities of the states in reach fall out of the doubles beside it: the
joint loses digits from about 708 nats and is 0 from about 745, each less the
logarithm of a small weight or a small chance in reach. The counts then did not
take the row, while the states, the filter and `weight_sum` did. The densities
are now scaled about the largest among the states in reach.
Which states: those of `hmm` saved by any release from 1.0.0 to 2.2.0 whose
chain has a state it cannot enter.
What continues, to the bit and to the byte: every state's load and save, and
every row whose best-fitting state is in reach (each of 89,405 such rows of
random chains of 2 to 4 states, by a port of both forms).
What moves, from the first such row after the load: a row that a state out of
reach fits best. Under 708 nats by its last bits (8e-16 of the row); past it by
what the row teaches, to the right value (2.2e-17 of the row against the
definition in mpmath, where 2.2.0 is off by 4e-11 at 722 nats and 0.59 at 744,
and drops the row from 745). With the counts move `predicted_*`, the filter and
what is read from them.
What restarts: nothing. Rows lost before the save stay lost.
Measured on 2.2.0's own file (`crates/rheon-polars/src/bank/hmm_counts_tests.rs`):
states at 0, 1 and 1000, transitions 0.5, 0.5, 0 from each, rows 0, 0.4, 1000
saved, then 1000 and 0.7. `predicted_state1`: 2.2.0 gives 0.5, 0.4878, 0.4845,
0.4852, 0.4852; this build 0.5, 0.4878, 0.4845, 0.5424, 0.6308, the first three
to the bit.
The alternative: the old counts for old states, behind a mark in the file; they
would go on losing the rows.

Without a number, **granted by the user, 2026-12-25** (PLAN 1129, the first row that moves a feature a `quantile` fit has seen stand still; tier (c), a change of definition; the narrow rule; the wider one also moves the kept `v75/quantile_refit_done` past its bound at two rows, needs an exception of its own, and is PLAN 1146): "a state of any earlier release loads unchanged and takes the new rule from the first row it applies to". No layout changes, no field is added, no state is refused, no kept or current fixture moves and no check is relaxed.

*Which states*: a `quantile` state in which a feature has had one value on every row inside the smoothing band, so that its variance in the band (through the origin its mean square) is exactly 0. A state whose features all have a variance there goes on to the bit.

*The change*: a row that moves such a feature and lies outside the band enters the band's Gram as a least-squares row at its own target and the weight `w s |psi(r)| / |r|`, and its target is solved on it. It added to the cross-moments alone.

*Tier (a)*: holds. Every field is read under the meaning it had.

*What restarts*: the cross-moment of every feature with a variance of 0 in the band, at the first row that moves one of them. No row inside the band ever moved those features, so all that is there came from rows outside it, with no curvature beside it. *What continues*: everything else. Every prediction is 2.2.0's to the bit until that row (but for what 889 and 1017 move).

*What is not healed*: a state the fault has already thrown. Once a row inside the band has given the feature a sliver of variance, the rule does not read it, and the state goes on as 2.2.0 leaves it until it is refit. Saved 500 rows after an indicator turned on, at the 0.9 quantile and a half-life of 500: 136 off at worst under either rule. In the review's port, 176 at worst and 50 off a thousand rows later. PLAN 1144 is to find such states.

*The alternative*: a mark in the state that keeps a file saved before on the rule it was saved under. It needs a new schema, and it keeps the fault in every such file: an indicator that turns on after the load throws it by hundreds of the noise's deviations, or is never learned.

*Measured*: states saved by the build before the change, 0, 20, 200 and 500 rows after an indicator of effect 5 turned on at row 1,500 (three features, noise 0.5, 12 streams a cell), and gone on with to row 3,000. The largest error from 20 rows after the load on, in the worst of the 12:

| quantile, half-life, solved | saved | the old rule | the new | the new without the restart |
|---|---|---|---|---|
| 0.5, 500, default | 20 rows after | 243 | 1.0 | 22 |
| | 200 | 243 | 0.63 | 667 |
| | 500 | 243 | 2.9 | 676 |
| 0.9, 500, default | 20 | 168 | 1.3 | 86 |
| | 200 | 168 | 1.6 | 496 |
| | 500 | 136 | 136 | 136 |
| 0.5, none, every row | 20 | 5.5 | 0.63 | 4.7 |
| | 200 | 5.5 | 0.67 | 900 |
| | 500 | 5.5 | 0.54 | 2,230 |
| 0.9, none, every row | 20 | 446 | 0.58 | 86 |
| | 200 | 446 | 0.76 | 833 |
| | 500 | 446 | 1.1 | 1,920 |

So the restart is needed: with the rule and without it, a saved state is thrown harder than before.

`crates/rheon-core/src/robust/still_feature_tests.rs` holds the rule to its definition, and the restart on each side of its condition.

A hundred-and-sixteenth, **granted by the user, 2026-12-26** (completing PLAN 788 weight-scale invariance on `leaf_linear.rs`; tier (c), a change of definition): `RidgeLeaf` and `PerceptronLeaf` (used by `hoeffding_tree_regressor`, `hat_regressor`, `arf_regressor`, and `amrules`) now track each leaf's running mean row weight (`own_size`, `crate::own_size::after`, serialized with `#[serde(default = "default_unit_size", skip_serializing_if = "is_unit_size")]` and column-wise `#[serde(default, skip_serializing_if = "crate::own_size::unit")]` in `leaf_linear/columns.rs`). `RidgeLeaf::solve_fit` scales the ridge penalty by `own_size` (`cfg.ridge / (w_sum / own_size)` instead of `cfg.ridge / w_sum`), `PerceptronLeaf::std_of` divides by `w_sum - own_size` (guarded by `w_sum > own_size`), and `PerceptronLeaf::update` (both standardized and unstandardized) divides each step weight by `own_size` (`w / next_unit`). Scaling all row weights by any positive constant `c` (`1e-6`, `1e6`, `2^-20`, `2^20`) now leaves every leaf fit, prediction, and split inheritance invariant, while unit-weight streams (`w = 1`) omit `own_size` and stay bit-identical.

*Which states*: `v75` `hoeffding_tree_regressor` states with linear leaves (`leaf_prediction = "model"` or `"adaptive"`) trained on non-unit weights; schema-75 states hold no `own_size` and load with `own_size = 1.0` for their history, continuing under the normalized rules from the next row onward (tier (c)). Unit-weight states continue to the bit, at a binding `max_state_bytes` too, and mean-leaf trees continue to the bit, but for a tree on weights other than 1 whose cut leaves exactly `min_child_weight` rows of one weight on a side. 2.2.0 counted those a last bit under the floor in some units and refused the cut; this build takes it, as 2.2.0 does at unit weights (a tie of Kish's count is read within one part in 1e9). The floor's definition does not move, but the tree does: of twelve 2.2.0 states on weights all 0.1 nine went on otherwise, by up to 7.9 on a target of standard deviation 2.6, and none of 60 on log-normal weights. A leaf's `own_size`, 8 bytes, is never counted against the cap: it is written only where it is not 1, and a count of it there would give one stream other trees in other units of weight. (Counted for every leaf, as first built, it put other leaves to sleep: of 18 capped trees of 2.2.0, ridge and perceptron at caps of 20,000 to 24,000 bytes, eight went on otherwise, on 7 to 1,600 of the next 20,000 rows, and one was refused as damaged.) So a tree on other weights is past its `max_state_bytes` by 8 bytes a linear leaf, 3.6% of what is counted for a default leaf at three features and at most 5.6%. `hat_regressor`, `arf_regressor` and `amrules`, which no release has with linear leaves, reserve the 8 bytes always.

*What restarts*: nothing is dropped. The mean row weight of the rows before the save is not in the file, and is taken as 1; it reaches the stream's own as later rows outweigh them. *What continues*: every sum, every split and every observer.

*The alternative*: a mark in the state that keeps a file saved before on the raw weights. It needs a field of its own, and keeps in every such file the fault that is mended: a fit that depends on the unit the weights are written in, with a ridge penalty and a step that are too small or too large by that unit.

*What is held*: tier (a) holds strictly — every kept state loads and re-saves bytes that load back the same; every field of the tree but each linear leaf's fit, its `own_size` and what is read from the fit's errors (the fading error of the fit, the residual statistics, the leaf quantiles and conformal scores) matches the current fixture to the bit, the configuration, splits, feature observers, `w_sum`, `x_mean`, `x_s`, `y_mean`, `y_s`, `c_xx` and `c_xy` among them; `n_eff` matches to the bit; no prediction flips between withheld and served; and every continued output stays within its tight measured bound of `1 + |frozen|`. Measured on macOS arm64 (2026-12-26): `v75/hoeffding_tree_regressor_linear` moved by at most `1.50e-5` (bound `2e-5`), `v75/hoeffding_tree_regressor_local_conformal` by `5.19e-4` (bound `6e-4`), `v75/hoeffding_tree_regressor_perceptron` by `5.39e-4` (bound `6e-4`), and `v75/bank_hoeffding_tree_leaves` within `1e-2` across its three linear-leaf specs (`adaptive`, `model`, `ridge`).

`tests/test_released_state.py` holds four capped trees of 2.2.0 on unit weights to the bit, the refused one among them, and a mean-leaf tree on weights all 0.1 to 2.2.0's own at weights of 1; `crates/rheon-core/src/hoeffding_tree_regressor/own_size_bytes_tests.rs` holds a full tree the same in every unit, and `tests/test_unit_sweep.py` the learners at their caps. The rules are `crates/rheon-core/tests/state_fixtures_parts/leaf_linear_own_size.rs` and `crates/rheon-polars/tests/state_fixtures_extra/leaf_step.rs`; `crates/rheon-core/src/leaf_linear.rs` and `crates/rheon-core/tests/leaf_linear_oracle.rs` hold weight-scale invariance across `RidgeLeaf`, `PerceptronLeaf`, `HoeffdingTreeRegressor`, `AmRules`, and `ArfRegressor`.

A hundred-and-seventeenth, **granted by the user, 2026-12-26** (the residuals of a multi-target `holt` or `kalman` with `forecast_spans`; tier (c), a change of definition): loaded from a schema before 76, what such a state learned from the residuals of its targets after the first starts over.

*The fault*: 2.1.0 (schema 72) and 2.2.0 (75) read slot `s`'s target as `s / (n_slots / m)`, the forecasts counted in `n_slots`. The `m` predictions come first, so each of them after slot 0 read a target before its own: `y0 - pred1` for `y1 - pred1`. `forecast_spans` came in 2.1.0; schema 76 counts the predictions alone.

*Which states*: a `holt` or `kalman` with `forecast_spans` and two or more targets, of a schema below 76. One target, no `forecast_spans`, any other model and schema 76 go on as before. `dynamic_factor` is in no release.

*What restarts*, for each target after the first, to a new stream's: the spread and its weight; the drift detector; the residual quantiles; the autocorrelation; the metrics; the scores and interval scores; the conformal trackers and p-value rings; the selection score, which each slot keeps for itself; and of the checks the calibration, breaks, specification, ARCH LM, White, tails, influence and weighted influence. Each was fed the residual or the target by slot. In a row held under `embargo` or `label_clock`, the radius, offsets and `sigma` it was shown become null, as on a new stream's first rows: its release is no trial of an interval read from the old spread. In the last row, every value read from a residual becomes null and its drift flag false, its `resid` among them, whose target the file does not hold.

*What continues*: the fits and every prediction and forecast, to the bit; the first target, whose slot read its own value; a held row's prediction, inflation and deflator, so its label, when it comes, is folded with the right residual; the checks' twin fits, which read each target by its own index, so `break_wald` goes on without a horizon; the features' health; the clocks, weights and counts. The checks fold from the load on, since the fit they wait for is ready.

*What is seen*: the later targets' diagnostics are null after the load until they have rows, and with them `selected`, `pred_*__selected` and `pred_*__averaged`, which rank the instances by them. On a `kalman` stream saved by 2.2.0 with a half-life of 40, `sigma` where 3.6 is right on the first row: 41.4 without the restart, and with it null, then 1.9, 2.1 and 2.8 on rows 2, 3 and 5 (right 3.5, 3.4, 3.4), 4.6 on row 20 (4.3) and 3.29 on row 50 (3.30).

*What is not healed*: a fit that `drift_action = "reset"` restarted on a wrong residual, which restarts every target; and the evidence of a `seqtest` that compared such a spec's residuals. Neither is in this grant.

*What is held*: tier (a) holds. No kept or current fixture reaches such a state, none moves and no check is relaxed. *The alternative*: let the old spreads fade at the half-life: on a stream of the same kind, 9.6 where 3.4 is right after 190 clock units, and about right after 440.

`crates/rheon-polars/src/bank/later_targets_restart_tests.rs` holds every field on each side of each condition, and `tests/test_released_state.py` files the 2.1.0 and 2.2.0 wheels wrote.

A hundred-and-eighteenth, **granted by the user, 2026-12-29** (`ewridge`'s solve of a singular system; tier (c), a change of definition; no layout changes): the readiness shares a state holds from a solve that was raised are the old rule's, and this build writes other numbers for the same rows.

*The change*: a system the solve refused as given was raised by one amount on every column, `1e-12` (then `1e-9`, `1e-6`, `1e-3`) of the mean diagonal. It is now raised by that share of each column's own diagonal, and the first rung that passes the condition test is solved. A share is `1 - r_i (A + R)^-1_ii`, `r_i` the amount column `i` was raised by, so the degree of freedom a singular direction `v` loses is split over the columns by `v_i^2` before and by `a_ii v_i^2` now, the split that does not depend on a column's unit. A target whose fit so made the sums show to be over a tenth of a standard error from least squares is withheld from that solve on; that reads the sums a state already holds, and no field of its own.

*Which states*: an `ewridge`, or a model that fits through one (`ar`, `vector_ar`, a bagged member), saved after a solve of a system refused as given and before its next solve. Every other state is untouched.

*What continues*: everything the state holds: its sums, coefficients and counts, and from the next solve the new rule. *What restarts*: nothing. *What is seen*: `edf` and `support_coef` read between the load and the next solve are the old rule's; under `keep_factor`, the standard errors and leverages read there are of the system raised by the new rule.

*The fixture*: `vector_ar_window`, schema 76 as 2.3.0 wrote it, is saved where its window holds a Kish size of 5.86 for 7 unknowns. Its last solve is singular, the model has forgotten that solve's coefficients and withholds every output until a later solve identifies the fit, and the file still carries the solve's shares: `fit.ready.edf` twice (5.999652, now 5.999513) and `fit.ready.support` six a target (0.757, 0.378, 0.993, 0.952, 0.953, 0.966; now 0.666, 0.567, 0.978, 0.991, 0.804, 0.993). Nothing reads them. Its 16 continuation rows are the same to the bit.

*What is relaxed*: the current `vector_ar_window` fixture is regenerated, its state differing from 2.3.0's in those 14 numbers alone; no check is loosened. The grant also let the kept `v72` and `v75` states of the case part from the current fixture's bytes in those 14 numbers. Nothing needed it: the case has a window and is listed in `state_fixtures.rs`'s `MOVED`, and the converted state of such a case is not compared with the current bytes. As files, `v75` parts from the regenerated fixture in the 14 numbers and the schema's alone, by at most 0.1204 of `1 + |value|` on `support` and 2.0e-5 on `edf` (macOS arm64, 2026-12-29); `v72`, which 2.1.0 wrote, parts from it in 58 more, as it did before. `v76` keeps 2.3.0's own file, which parts in the 14 numbers and the schema's alone. *What is held*: tier (a) strictly; every kept state loads, goes on from its own frozen rows as before (within the fifty-fourth exception's 2e-15), and saves bytes that load back the same.

*The alternative*: read the shares under the old single amount while the solve uses the new one. The shares would not be those of the fit served, and would change with a column's unit, on every dependent `ewridge` fit.

A hundred-and-nineteenth, **granted by the user, 2026-12-30** (PLAN 1170, `tobit`'s sums about references; schema 78; tier (b), a change of coordinates that alters no definition): a kept `tobit` state of schema 77 or earlier whose target passes a test of its sums goes on within a measured bound, not to the bit, and need not save the current fixture's bytes.

*The change*: `tobit` kept its sums of products of the values as given, which lose `sigma` its digits where a target or a feature lies many of its spreads from 0. Each target now keeps them about references near its own rows: a level a column, moved where a mean passes 16 spreads, and a line in the features, moved where they leave the target under 1/257 of its sum of squares. The move is exact but for its roundings, so the likelihood, its maximum and every output are the same numbers, rounded otherwise.

*Which states*: a `tobit` of schema 77 or earlier with a target that passes a test. It loads with no references and moves its sums at the target's next learned row (`Tobit::take_up_sums_about_0`). A target that passes neither goes on to the bit.

*What continues*: everything the state holds. *What restarts*: nothing. *What is not healed*: the error a far target's sums gathered before the save. It fades with the half-life; without one it stays and is only diluted as rows come, so such a stream should be refit. On a target at 50,000 with a `sigma` of 5 on a tick of 0.25 and a million rows saved, `sigma` was 0.74 standard errors off at the load and 0.52 once as many rows again were learned, where 2.4.0 went on to 1.2.

*The fixtures*: `tobit` and `tobit_gap`, schemas 76 and 77, and no other. `tobit`'s features explain its two targets so well that both take a line. `tobit_gap`'s current file took a level from the first rows of its start and gave it up, so the last bits of its `gram` and `score` part from the kept files'. Its outputs do not.

*What is held*: tier (a) in full: the state loaded is the kept file but for the schema's number, every field under the meaning it had, and it saves bytes that load back the same, at the load and after the rows. No number becomes null or stops being null, and the weights are the frozen ones to the bit. `tobit_gap` goes on to the bit. `tobit` goes on within 1.7e-12, a mean or a spread in its target's `sigma`, a probability or a standardized residual as it is: a prediction moves by at most 6.7e-14, a latent mean by 2.3e-13, a spread by 1.4e-12 and a standardized residual by 1.61e-12 (macOS arm64, 2026-12-30). *Beyond the fixtures*, and held by no test: of 96 states 2.4.0 saved after 800 rows of streams at levels up to 45 `sigma`s, gone on with for 800 more, the 24 that passed no test kept every bit, and in the others a prediction moved by at most 2.6e-12 `sigma`, a latent mean by 7.2e-12 and a coefficient by 1.9e-11 of itself, with no null moved. The rule is `crates/rheon-core/tests/state_fixtures_parts/tobit_references.rs`.

*The alternative*: start a far target again at the load. That drops the old error at once, and with it the fit: the target is withheld until a new start, and no field tells a damaged state from a sound one, so sound fits would go too. (An order of sums kept for old states would continue to the bit and still not save the current fixture's bytes, and would keep two code paths.)

A hundred-and-twentieth, **granted by the user, 2026-12-30** (PLAN 1230, the bet against `quantile`'s served level; schema 77; tier (c), a change of definition): a `quantile` state of schema 76 or earlier keeps its store to the bit and serves the same first prediction, and its bet in progress starts over, at a design effect of 1.

*The change*: the bet that the level served is not the target's was on the side of the prediction a row falls on, each row counted as one. There are now two, one on that side and one on three cells, the side of the prediction and that of the quantile at the mirrored rank, and the level is let go on the mean of the two. A step of either is raised to one over the design effect of the rows that were in flight together. What was won with each row counted whole is no evidence at another count of the rows, on two cells or on three.

*Which states*: a `quantile`, alone or as the base of `online_bagging_regressor`, saved while a bet was in progress. A state saved at `W = 1` with no row counted has nothing to drop. It too goes on with new bets, where a model of this version that ran all along may have them in progress.

*What continues*: the store, its center, the weight of the rows it never had, the heaviest weight, the fit, and so the first prediction, all to the bit. *What restarts*: the bet's wealth, counts and weight; the sums over blocks of rows that the design effect and the share it is centered on are read from start empty, since no older state holds them. The weight past the ends of the store's buckets, which no older state counted, is taken to be the last bucket of a half that spans its whole band. *What is seen*: a level that moved shortly before the save is let go later by at most the rows that bet had counted. A bet wrongly near its bound on dependent rows, the fault that is mended, is dropped.

*What is relaxed*: of the kept fixtures, `v76/quantile_raw` and `v76/online_bagging_quantile` were saved with a bet in progress, and `v76/quantile_refit_done` with none, where the current fixture, of the same rows run in this version all along, has bets in progress: the same restart, seen from the other side. For these three the bets are left out of the comparison of the converted state with the current fixture's bytes, and held to be new ones; every other field is compared to the bit, and all three go on to the bit by their own frozen rows. The rule is `crates/rheon-core/tests/state_fixtures_parts/quantile_bet.rs`, which names them. *What is held*: tier (a) in full.

*The alternative*: go on with the old bet on two cells until it is won or starts over. That keeps two rules in the code, and lets the false win it was near happen once more after the load.
