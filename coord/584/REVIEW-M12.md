# REVIEW M12: `sarima` and `ar`

Code read at `rheon/main` 3d174eac1, every line: `crates/rheon-core/src/sarima.rs`, `sarima/{est,poly,series,transform}.rs`,
`sarima/{tests,est_tests}.rs`, `ar.rs`, `ar/tests.rs` (all new since v2.0.0); the wiring (`rheon-polars/src/spec.rs`'s
`Sarima` and `Ar` kinds, `spec/models.rs`, `spec/clock.rs`, `spec/readiness.rs`, `stream/model_cfgs.rs`,
`stream/any_model.rs`, `stream.rs`'s gates and reasons, `stream/state_cap.rs`, `bank.rs`'s cap check, `bank/refusals.rs`,
`bank/fields.rs`, `rheon-py`'s `sarima_filter`); `python/rheon/_spec_sarima.py` and `_spec_ar.py`; `tests/test_sarima.py`,
`tests/test_ar.py`, the outline of `tests/test_sarima_filter.py`; the two models' entries in `model_contract/*`,
`cases/mod.rs`, `state_fixtures.rs`, `rheon-polars/tests/zero_weight.rs`; `docs/records/ARIMA-DESIGN.md`; and the MODELS,
OUTPUTS, FEATURES and CHANGELOG text for both. `garch/optim.rs` and `garch/linalg.rs` were read as `sarima`'s start uses
them (they are M3's). No build was run. Numbers marked *replica* come from a numpy port of the Rust formulas
(`.claude/coord/584/M12-evidence/sarima_port.py`, run with `uv run --no-sync python -I`): the port opens `(1,0,1)` at row 243
and ends within 0.007 of `SARIMAX.fit`, the figures the repo's own test and record state (`e0_port_check.out`). Its start
is found by scipy's BFGS on the same likelihood, not by the Rust optimizer, so its rows are the gate's quantities at the
optimum, not the build's bits.

## Verdict

The mathematics that was written down is right: the transforms are statsmodels' to the bit, the filtered signals are the
exact derivatives, the Kalman filter and its stationary start are sound, the per-row step is Ljung and Söderström's, and
`ar`'s nested Cholesky gives every order on the same rows. What fails is what surrounds the estimator. Two defaults break
ordinary use: on a `Datetime` clock a `sarima` spec without `spacing` reads one slot a second, so hourly rows raise at the
sixth row and daily rows report nothing for ever; and a session change or a capped gap throws the fitted parameters away
and fits the start again, against `clear_lags`'s own contract and against `ar`, which keeps its fit. The start's gate holds
a quantity the prediction never reads (`sigma2`'s standard error, which is the binding condition on simple specs and never
passes on a buffer with one wild value), does not see the non-identification it was built for (white noise under `(1,0,1)`
is accepted at a cancelling pair near the unit circle), and when it never opens the run ends in an error whose words are
another model's, where `gmm`, new in the same release, withholds with a reason. `ar` has the opposite fault: its only early
guard is uniqueness, so it predicts from as many rows as it has coefficients (rmse 242 against a noise of 1 at three rows).
The exact filter, the part proven to 4 ulps, has no public entry. The estimator's tests are three simple specs at unit
weights; the contract probes it only as ARMA(0,0).

## Findings

### M12-1 BUG: on a temporal clock `spacing`'s default is one second
`crates/rheon-polars/src/stream/model_cfgs.rs:456` (`map_or(1.0, …)`), `spec/clock.rs:133-136, 593-595` (an absent
`spacing` leaves the spec `Free`, so a temporal clock reads it), `crates/rheon-core/src/sarima.rs:724-733` (`missing_slots`),
`:898-905`, `python/rheon/_spec_sarima.py:85-89`.

What is wrong. A temporal clock reaches the model in seconds. `spacing` absent is 1 clock unit, so a slot is one second
whatever the rows' cadence, and nothing refuses or infers it.

Failure. `rp.spec.sarima("s", targets=["load"], order=(1, 0, 1), clock="ts")` on hourly rows, the docstring's own use
case. Each row steps 3,600 slots: 3,599 are "not observed" and each is pushed into the start's buffer (18 bytes), so the
buffer holds 14,401 slots after five rows and the sixth passes the default cap's 14,526: the bank raises
`…its window would take its state to … bytes … Shorten the window` (M12-11). With a seasonal order the season is 24
seconds. On daily rows the step is 86,400 slots, past `MAX_GAP_SLOTS`, so every row restarts the series
(`sarima.rs:904`): every row null, `below_warm_rows`, for ever, with no error. On minute rows the buffer fills in 242 rows.

First principles. A default must mean the same thing on every clock or not exist. "One slot a row" is the meaning on a
row clock; on a clock with units there is no cadence the model can assume.

Fix. Refuse a `sarima` spec on a temporal clock without `spacing` when the bank first sees the clock's type (name the
parameter and give `spacing="1h"` as the form); or take the default from the data by a condition (the first steps' common
divisor) and say so. `spectral`'s `spacing` has the same default (pointer for M13).

### M12-2 BUG: a break throws the fitted parameters away
`crates/rheon-core/src/sarima.rs:737-752` (`restart`: `*e = est::Est::new()`), `:904` (a step past `MAX_GAP_SLOTS`),
`:1030-1032` (`clear_lags`); the contract at `crates/rheon-core/src/model.rs:983-995`; `sarima/est_tests.rs`
`a_break_fits_the_start_again` asserts it.

What is wrong. `OnlineModel::clear_lags` says "It is **not** a reset: means, co-moments, coefficients and `n_eff` are
untouched. Only the lags go." `sarima` at estimated parameters drops `x`, `R`, `V` and `sigma2` with the rings, and
buffers a new start. `ar` keeps its fit (`ar.rs:809-813`), and `sarima` at given parameters keeps its parameters.

Failure. Minute bars with `session="date"`, 390 rows a day, `order=(1,0,1)`: the start opens at 243 to 548 observed rows
(the record's own range), so each day reports nothing for its first 243 rows or for all of it, and no day's fit reaches
the next. Under `(1,1,1)(1,1,1,24)`, whose start needs 6,240 to 9,348 rows, no session ever reports. The same after any
gap past `gap_cap`, and, with no `gap_cap` set, after any clock step past 4,096 slots (a three-day weekend on a minute
clock).

First principles. A break says the rows on either side are not adjacent. That invalidates what is indexed by slots back:
the differencing ring and the recursion's rings, which go back to zero, the pre-sample the conditional likelihood starts
from. The parameters describe the process, not the adjacency.

Fix. On a break keep the run (`x`, `R`, `V`, `sigma2`) and zero its rings; for a target still buffering keep the buffer
and mark the break as a segment boundary (rings to zero there in `est::run`), since the likelihood of segments is their
sum. `MAX_GAP_SLOTS` (a fixed count of slots, lens 552) then costs only the rings.

### M12-3 PRINCIPLE: a start that never opens ends in an error, where `gmm` withholds
`crates/rheon-core/src/sarima.rs:787-801` (`HeldCap::admit`), `:924` (no target learns once `over` is set),
`crates/rheon-polars/src/bank.rs:1446-1451` (the bank raises), `sarima/est.rs:1089-1096` (every slot is buffered,
skipped ones too); `crates/rheon-core/src/cluster/gmm.rs:677-683` and `OwnWait::AboveMaxStateBytes` for the other answer.

What is wrong. The buffer grows until the gate opens. Where it does not open, the cap is the end state, and the cap is a
`ComputeError` for the run. Three things make that ordinary, not exceptional: the cap is the group's, shared by its
targets (256 KiB holds 14,526 slots at one target, no regressors); the record's own spec `(1,1,1)(1,1,1,24)` needs up to
9,348 slots a target, so two targets raise before they start (ARIMA-DESIGN, "The price is…"); and every slot the clock
skips is stored as a NaN triple, so the buffer is sized by the clock's span, not by the rows.

Failure. Any target the gate holds (M12-4, M12-6, M12-8, a constant series, whose likelihood has no finite value) raises
after 14,526 slots; in a grouped bank one such group stops the run for every group.

First principles. CLAUDE.md's rule is to withhold with a reason while the condition fails; a buffered start that cannot
open is that case, and `gmm` already answers it (`above_max_state_bytes`, "never forced"). Bounded state does not need an
error: a window of the newest slots is still a valid conditional likelihood.

Fix. At the cap drop the oldest slots (or stop buffering, as `gmm`), keep trying on the retry grid, and name the row
`above_max_state_bytes`; store a run of skipped slots as a count. Then `over` no longer stops the started targets.

### M12-4 PRINCIPLE: the gate holds `sigma2`'s standard error, which no prediction reads
`crates/rheon-core/src/sarima/est.rs:872-891`; `python/rheon/_spec_sarima.py:65-84`.

What is wrong. `pred` and the step read `x`, `R` and the rings; `sigma2` is concentrated out of the fit and enters
neither. Yet the start waits for `sqrt((kurt − 1)/n) ≤ max_se`, that is Kish's count past `100 (kurt − 1)`: 200 rows at
Gaussian tails. It is the binding condition on the simple specs (the record: "`sigma2`'s relative standard error the
last to pass"; `est_tests.rs`: "the last to come under 0.1"), so the measured openings of 148 to 548 rows are this
floor, a row count reached by another name (lens 552).

Failure (*replica*, `e1_gate_binding.out`). AR(1) at 0.95: the coefficient's standard error is 0.073 at 62 rows, the
start opens at 210. The same series with Student-t(3) innovations opens at 710 to 12,137 rows over eight seeds, the
coefficient's standard error 0.003 to 0.011 by then. With one innovation of 50 sigma at buffered row 60, `sigma2`'s
relative standard error is still 0.17 at 12,137 rows, the next try is past the cap, and the run raises. `order=(0,1,0)`
has no coefficient at all, predicts `y_{t-1}`, and waits the same 200 rows.

First principles. A gate holds what the output depends on. `sigma2` is a reported number: hold its own report on its own
uncertainty.

Fix. Gate `pred` and the step on the coefficients' conditions; write `sigma2` in `coef` from the start (or null it by its
own standard error). Then measure the record's table again, because its row for 0.1 was taken with this floor in force:
at a bound of 0.15, openings of 70 to 243 rows ended within 0.3 standard errors on three simple specs and 1.24 on
`(1,1,1)(1,1,0,24)`. If the recursion needs more rows than the coefficients' bound gives, that is a tighter bound on
the coefficients, not a condition on the tails of the innovations.

### M12-5 PRINCIPLE: `ar` predicts from as many rows as it has coefficients
`crates/rheon-core/src/ar.rs:364-416` (`definite`, `DEFINITE = 1e-10`), `:732-737`; `crates/rheon-polars/src/spec.rs:3441-3444`
(`min_weight` 0), `spec/readiness.rs:60-67` (no noise gate for `ar`); `python/rheon/_spec_ar.py:213-220` states it as
the design.

What is wrong. The only guard on the early rows is that the Gram has a Cholesky factor: the answer is unique. Unique is
not estimated. At as many learned rows as coefficients the fit passes through every row and its residuals are 0.

Failure (`e4_ar_first_predictions.out`, numpy least squares on the rows `ar` fits, 2,000 seeds). The docstring's series,
`lags=2` with the intercept, noise sd 1: the first prediction, from 3 learned rows, has rmse 242 (99th percentile of
`|error|` 922); from 4 rows 10.9; from 5 rows 1.85; from 12 rows 1.13. Those rows are written to `pred`, and their
residuals go to every diagnostic.

First principles. `ewridge`, whose fit this is, answers the same question with its noise gate: withhold while the
estimation variance exceeds the noise's (inflation `sqrt(2)`), which would hold 91% of the 3-row predictions, 62% at 4,
2% at 12. `ar` wraps `ewridge` and loses the gate; `max_error_inflation` is refused for it.

Fix. Give `ar` its fits' inflation (`error_inflation_into` from each target's `EwRidge`) and `ewridge`'s default gate;
keep `definite` for the exact singularity.

The same gap as M13-14 (`vector_ar`), checked here on the M13 reviewer's pointer. `ar`'s `OnlineModel` impl
(`ar.rs:696-951`) forwards its fits' window, stamp, target-weight and `coef_variance` hooks and none of the three
inflation hooks: `error_inflation_into`, `error_inflation_gate_into`, `row_error_inflation_into` all keep the trait's
default `false` (`model.rs:1161-1198`). So `has_error_inflation` and `has_row_error_inflation`
(`spec/readiness.rs:60-81`) leave `ar` out, `max_error_inflation` and `emit_error_inflation` are refused, and the refusal
gives the default arm's reason, "it keeps no measure of a prediction's uncertainty" (`readiness.rs:133`), which is false
for a model that keeps `ewridge`'s Gram and factor and reports `se_coef` from them. One fix serves both models: forward
each target's fit's statistic as that target's slot; under `select` form it at the chosen order (`edf` its `e + q`
coefficients, from the leading block `select_order` already factors, as M12-14 asks for the variances); default the gate
to `ewridge`'s `sqrt(2)`; add `ar` and `vector_ar` to the two `has_*` lists.

### M12-6 PRINCIPLE: the gate's standard errors are local, and accept a cancelling pair
`crates/rheon-core/src/sarima/est.rs:852-871`; the reasoning at `est.rs:109-129`.

What is wrong. The gate was set at 0.1 to keep the recursion from starting on a ridge of nearly cancelling factors. But
non-identification by cancellation is a ridge, and the curvature at a point of it is not small everywhere: for ARMA(1,1),
`var(phi) = (1 − phi²)(1 + phi·theta)² / (n (phi + theta)²)`, which falls under any bound as `|phi|` nears 1. The fit of
an unidentified buffer is a random point of the ridge; the gate opens when that point lands near the unit circle.

Failure (*replica*, `e3b_white_noise_accepted.out`). White noise under `order=(1,0,1)`, five seeds: accepted at rows
243, 2,775, 4,163, 9,368 and 14,052, at `(phi, theta)` = (0.81, −0.95), (−0.94, 0.95), (−0.98, 0.98), (0.95, −0.94),
(−0.95, 0.95), each with both standard errors under 0.07. `coef` then reports a near unit root on white noise as
identified, and when the start opens is chance. The Rust optimizer will land elsewhere on the ridge; the formula above is
why some landing passes.

First principles. Whether the rows support a factor pair is a comparison of two models, the test CLAUDE.md names and
`garch`'s start uses: the likelihood ratio of the fitted orders against the pair removed (`p − 1, q − 1`; `P − 1, Q − 1`).

Fix. Add that test to the gate (both fits are on the buffer already in hand); where it fails name it, or start from the
reduced fit with the pair at 0, since the predictions are the same.

### M12-7 DOC: "a row of weight 0 keeps its place" is false on a row clock
`python/rheon/_spec_sarima.py:44-46`, `docs/MODELS.md:3174-3176`, `crates/rheon-core/src/sarima.rs:47-56`; against
`crates/rheon-polars/tests/zero_weight.rs:230-246`.

What is wrong. The bank never steps a row of weight 0 (hard rule 9): it scores it by `predict` and it counts in no
clock. The bank's own test says of `sarima`: "a row of weight 0 counts in no clock, so it takes no slot". On a clock
column the next row's step covers it, so its slot is kept as a skipped one; on a row clock, the default, it is not, and
the series is spliced. The docstring and MODELS say the opposite ("it keeps its place in the series, so the seasonal
lags after it stay aligned"). The core's module doc and its two tests describe a path only a refused row takes.

Failure. A user marks missing hours with `weight=0` on a row clock under `seasonal_order=(0,1,1,24)`: every later row's
season is one slot off for each such row.

Fix. Say it as it is: on a row clock a row of weight 0 is no slot; a null target, or a clock column with `spacing`,
keeps the slot. Correct the core's module doc to say which rows reach `step` at weight 0.

### M12-8 PRINCIPLE: a feature with no spread after differencing holds the start for ever, and the docstring suggests one
`crates/rheon-core/src/sarima/est.rs:826-833, 855-871`; `python/rheon/_spec_sarima.py:46-47` ("a constant is a feature
of ones").

What is wrong. Features are differenced with the series. A column of ones under `d ≥ 1`, or a seasonal dummy of period
`s` under `D ≥ 1`, differences to exactly 0: its column of the information is 0, the Newton step has no solution
(`lu_solve` returns `None`, the decrement is infinite), and the start is `NotConverged` on every try, shown as
`not_identified`, until the cap raises (M12-3). Nothing names the feature. Under `d = 0` the ones column passes, but its
"standardized" standard error is `se · 0`, so the constant is never checked.

Failure. `rp.spec.sarima(…, order=(1,1,1), seasonal_order=(0,1,1,7), features=["is_monday", …])`, the usual
calendar regressors: no row is ever reported.

First principles. A regressor with zero spread carries no information; that is a condition the buffer shows exactly
(`sd_x == 0` after differencing), and the answer is to say which feature and why.

Fix. Refuse or drop such a feature by name at the first fit (its coefficient held at 0); correct the docstring: a
constant is a feature of ones only at `d = D = 0`, and under differencing a drift is a feature that counts slots.

### M12-9 PRINCIPLE: at estimated parameters a null target discards the row's features
`crates/rheon-core/src/sarima.rs:914-935` (`observed`, `fill`, `push_x(any.then_some(x))`), against `:939-950` (given
parameters keep them) and `SARIMAX` (`endog` NaN with `exog` known is predicted through).

What is wrong. A row with a weight above 0 and a null target has usable features. The estimated form treats it as a row
of weight 0: the features' ring takes NaN and the series' ring takes NaN, not the prediction. `est_tests.rs`
`a_null_target_leaves_the_state_a_zero_weight_row_leaves` holds this as the rule. The rule was written when a row of
weight 0 kept its slot; in the bank it no longer reaches `step` (M12-7), so the equivalence protects nothing.

Failure. `order=(1,1,0)` with one feature: after each null target the next row's `pred` is null (and under `D = 1` the
rows `s` and `s + 1` later), with no `withheld_reason`, where the fixed-parameter form and `SARIMAX` both predict.

Fix. Keep a null-target row's features and its prediction in the rings, as the fixed-parameter form does; keep "nothing
of its own" for a refused row only.

### M12-10 PRINCIPLE: rows withheld without a reason, and three conditions under one name
`crates/rheon-polars/src/stream/any_model.rs:650`, `stream.rs:4893` (the only reason `sarima` or `ar` can give);
`crates/rheon-core/src/sarima/est.rs:138-165` (`SarimaWait`, its `name()` read by no output). By reading; not run.

What is wrong. (a) A null `pred` has no `withheld_reason` in these cases: a started `sarima` target whose differencing
reads a slot not observed or a feature not known; every `ar` row before its ring is full, before its fit is definite,
and for `max(lags)` rows after each break. OUTPUTS says `pred` is null "while withheld" and the reason says "why the
row's predictions are null"; `tests/test_readiness.py` holds "each null row says why" for four other kinds. (b) `sarima`'s
`OnBound`, `NotConverged` and `NotIdentified` all read `not_identified`, though the enum has `not_converged` (used by
`gmm`) and the three have different remedies: difference the series or add its mean; wait; drop a factor or a feature.
The record promised each its name.

Fix. Name `ar`'s waits (`below_warm_rows` for the ring, `not_identified` for the Gram) and `sarima`'s unknown lag; map
`NotConverged` to `not_converged` and give the bound its own reason.

### M12-11 BUG: the cap's error and warning speak of a window `sarima` does not have
`crates/rheon-polars/src/bank/refusals.rs:204`, `stream/state_cap.rs:234` (the default arm; no `Sarima` arm in either).

Failure (M12-1's spec). `spec "s": its window would take its state to 262,156 bytes, above the default max_state_bytes … Shorten the
window, or raise max_state_bytes`, and at half the cap "it grows with the events inside its window". The state is the
start's buffer; there is no window to shorten.

Fix. A `Sarima` arm: "the slots its start has buffered, {reason it waits}", with the ways out that exist (raise
`max_state_bytes`, loosen `max_se`, set `spacing`).

### M12-12 PRINCIPLE: the exact filter at given parameters has no public entry
`crates/rheon-polars/src/spec.rs:2241-2265` (no `params`), `stream/model_cfgs.rs:450-461` (`estimate` always on);
`crates/rheon-py/src/lib.rs:1775-1835` (`_rheon.sarima_filter`, for the tests).

What is wrong. A large share of the part (the Kalman filter, its stationary start, `P` in the state, 449 lines of tests
to 4 ulps of a 40-digit reference) serves a form no spec can ask for. The form a user gets is the approximate one. The
common production case, parameters fitted offline by `SARIMAX.fit` and filtered online, is exactly what the built filter
does, and it needs no start, no gate and no buffer.

Fix. Add `params=` to `rp.spec.sarima` (statsmodels' flat vector per target), `estimate` off when given; or state in the
core's module doc that the filter is a test oracle. If it is exposed: `restart` solves the stationary covariance again
by `O(r³)` doubling at every break (`sarima.rs:742`), a function of the settings alone that should be kept beside `ssm`.

### M12-13 PRINCIPLE: slots are rounded step by step, so a jittered clock drifts
`crates/rheon-core/src/sarima.rs:724-733`.

What is wrong. Each row advances `max(round(d_clock / spacing), 1)` slots and the remainder is dropped. A step under half
a slot still takes a slot, a step of 1.5 takes two, and nothing takes the surplus back.

Failure (`e5_slot_rounding.out`). Stamps on a unit grid with uniform jitter of ±0.3: over 10,000 rows the model counts
10,140 slots, 141 of them slots that are not there, each a "missing" observation and a shift of every seasonal lag after
it; at ±0.4, 682. Up to ±0.25 it is exact.

First principles. A slot is a place on the clock's grid, `round((t − t0) / spacing)`, not a sum of rounded steps.

Fix. Carry the remainder in the state (`acc += d_clock / spacing; n = round(acc); acc −= n`): the count then never drifts
and no row is more than one slot from its place.

### M12-14 BUG: under `select`, `se_coef` is another fit's
`crates/rheon-core/src/ar.rs:818-832` (`coef_variance`, no `select` branch), against `:598-611` (`coefficients` at the
chosen order); `spec/readiness.rs:183-192` allows the pair.

Failure. `rp.spec.ar(…, lags=8, select="bic", emit_se_coef=True)` choosing order 2: `coef` is the order-2 fit with lags
3 to 8 at 0, `se_coef` is the order-8 fit's, so six coefficients read 0 with a positive standard error and the first two
carry the larger model's.

Fix. Form the chosen order's variances from the leading block of the factor `select_order` already has, zeros past the
order; or refuse the pair.

### M12-15 BUG: `ar`'s definiteness flag is stale where it is needed
`crates/rheon-core/src/ar.rs:289-293, 732-759`. By reading; not run.

What is wrong. (a) Under a window the check runs only while the ring is full (`self.cfg.window.is_some() && full`), and
a row's prediction reads the flag before the row's own check. After a break the ring refills for `max(lags)` rows with
no check while rows leave the window; the first full row is predicted on the flag from before the break, whatever the
window holds by then (after a gap longer than the window, nothing). One row a break breaks "a row older than this is in
no fit". (b) Without a window the comment says a definite Gram never returns to singular under decay. By the check's
own measure it does: `λ^t G_old + G_new` with new rows collinear (a feature that begins to copy a lag) has its relative
pivot fall as `λ^t`, under `1e-10` after 33 half-lives, and the fit goes on reporting a split the rows no longer
determine.

Fix. Check on every row under a window, before the prediction is read; under decay, check on each learned row as the
window form does (the factor is `O(k³)`, which `select` already pays).

### M12-16 PRINCIPLE: `max_se` is written to a state only when it is not the default
`crates/rheon-core/src/sarima.rs:242-246`.

What is wrong. `skip_serializing_if = is_default_max_se` makes a saved state's gate whatever the loading build's
`MAX_SE` is. Change the default and a waiting start saved before it loads with a different gate and no schema bump: the
state does not continue as it was saved (hard rule 5). It was done so two fixtures' bytes would not move on Linux.

Fix. Write it always, now, while schema 72 is unreleased and the fixtures are being regenerated anyway.

### M12-17 PRINCIPLE: one wrong value after the start stays in the estimate, and nothing says so
`crates/rheon-core/src/sarima/est.rs:1004-1023`; `model_contract/recovery_since_2_0.rs:138-145` (held only to finite).

Failure (*replica*, `e2_step_after_start.out`, ARMA(1,1) at (0.5, 0.3), start at row 243, one additive value at row
1,000; the clean run ends at (0.512, 0.288)). 30 sigma: (0.495, 0.337) becomes (0.18, 0.16) within two rows and is
(0.486, 0.275) at row 20,000. 100 sigma: `phi` changes sign, is −0.10 at row 5,000 and 0.31 at 20,000. 1,000 sigma (a 0 in a series whose level is 1,000 noise
deviations): (−0.88, 0.88) for good, the one-step error 1.81 against 0.98. The batch Gaussian fit of the same rows is
moved too; the difference is that this model has no decay, no window and no bounded loss, so it cannot forget.

First principles. A Gauss-Newton step is the quadratic model's; a row whose `e² / sigma2` is far outside the
innovations' law is outside that model. Its influence should be bounded by that condition, or the limitation stated.

Fix. Bound the row's influence (Huber's score on `e / sqrt(sigma2)` in the step and in `sigma2`), or at least say in the
docstring that the estimate keeps every value it learned and what a wrong one costs.

### M12-18 PRINCIPLE: `ar` and `sarima` answer "what is a lag" differently
`crates/rheon-core/src/ar.rs:38-53`, `python/rheon/_spec_ar.py:57-65`; `sarima.rs:18-20, 45-60`.

What is wrong. `ar` says a lag on a clock has no meaning, counts learned rows, and splices over a null target and over
any gap short of `gap_cap`. `sarima`, in the same release, gives the lag a meaning (`spacing`) and keeps a null or a
skipped slot as a hole; its record changed from `ar`'s rule "so a season stays aligned". The reason applies to `ar`'s
own example `lags=[1, 2, 24]`: after one null hour, 24 rows read lag 24 from 25 hours back and are learned so, with no
reason given.

Fix. Give `ar` an optional `spacing`: with it, lags are slots, a null or a skipped slot is a hole and a row whose lag is
a hole is not learned; without it, positions, as now (the right rule on a business-day calendar).

### M12-19 PRINCIPLE: `select` compares criteria through the platform's `ln`
`crates/rheon-core/src/ar.rs:535-546` (`kish.ln()`, `rss.ln()`; `libm::log` for HQIC only).

What is wrong. The order chosen is in the state (`chosen`). It is the minimum of values formed with `std`'s `ln`, whose
last bit differs between macOS and Windows; `est.rs:704-706` uses the `libm` crate for exactly this reason. Two orders a
last bit apart choose differently by platform, and the state then differs by a whole fit, not by ulps.

Fix. `libm::log` for all three.

### M12-20 TEST: thresholds held on one side
- `missing_slots`' rounding: only `0.75 + 1e-9` at `spacing = 0.25`. Add steps of 0.49, 0.51, 1.49 and 1.51 slots.
- `MAX_GAP_SLOTS`: only `MAX + 2` (restart). The code restarts when the skipped slots exceed 4,096, a step of 4,098; the
  doc says "a step of more than `MAX_GAP_SLOTS` slots" (`sarima.rs:61-63`). Add a step of 4,097 (predicted through) and
  settle the sentence.
- `BOUND_MARGIN` and `SOUND_DECREMENT`: `on_bound` is unit-tested at `u = 22` and 23, but no fit is shown accepted just
  inside the margin and withheld just outside, and no fit is shown on either side of the decrement's `1e-6`.
- `kish > floor`: tested at 2 against 7, not at 7 and 8.
- `ar`'s `DEFINITE`: both sides are held through an eigenvalue oracle at `1e-9`, not at the pivot ratio the code reads.

### M12-21 TEST: the estimator's oracle is three simple specs, and the contract runs it without an ARMA part
- `tests/test_sarima.py`: `(1,0,0)(0,0,1,4)`, `(1,0,1)`, `(0,1,1)`, unit weights, no features, no seasonal difference,
  no null or skipped slot, no clock, 3,000 rows. The spec that set `max_se` (`(1,1,1)(1,1,1,24)`) and the record's
  target (48 of 50 seeds at 10,000 rows, `s = 168` extended) are not tested. The grid is not in `oracles.toml`.
- No oracle for weights: the weighted conditional sum of squares minimized by scipy is one, on the same rows.
- No oracle for `pred` after the start (against `SARIMAX.filter` at the batch fit, past the transient).
- `model_contract/generated.rs:3308-3316`: the estimated form is probed at `order = [0,0,0]`, a regression with no
  recursion, so rule 2, 3, 8 and 9's probes never run the transforms or the signals. The fixture `sarima_estimated` is
  an AR(1) (`cases/mod.rs:5837-5846`); the bank's property tests run `(1,0,0)` at `max_se = 1e3`.
- No test through the bank of a session change, a capped gap, a clock with `spacing`, or a `Datetime` clock without it.
- No real series for either model. statsmodels ships `co2` (2,284 weekly rows, a season of 52) and `sunspots`
  (`ar_select_order`'s own example) inside the package, so neither needs a download.
- `ar`: no test of `select` with `emit_se_coef` (M12-14), of a break under a window (M12-15), of the first predictions'
  error (M12-5).

### M12-22 TEST: the fixtures do not freeze every form of `Sarima`'s layout
`crates/rheon-core/tests/state_fixtures.rs:2531-2573`. Not frozen: `over`, `warned` and `warning` set; `estimate.max_se`
present (it is written only when not the default, M12-16); `enforce_stationarity` or `enforce_invertibility` off; an
estimated run with a moving-average or seasonal factor and a non-empty differencing ring. The record left "a fixture
with a bound not the default … for the macOS regeneration at the merge"; it is not there.

### M12-23 DOC: smaller points
- CHANGELOG `[Unreleased]`, *Added*: no entry for `sarima` (`ar` has one at line 1277). Four later entries mention it.
- `_spec_sarima.py:150`: "`psi = -de/dx` and `J = dpar/dx`" beside `J'psi`: `psi` is `-de/dpar` (as `est.rs:17` and the
  code have it); MODELS writes it in `x` with no `J`, which is consistent.
- `_spec_sarima.py:200`: "The start is `SARIMAX`'s conditional fit": `SARIMAX` has none; it is the conditional sum of
  squares in `SARIMAX`'s parameters.
- `_spec_sarima.py:106-109` and OUTPUTS: `pred` is also null where the differencing reads a slot not observed or a
  feature not known.
- `structural_minimum` (`sarima.rs:301-305`) adds `d + sD` to a count of slots that already excludes the fill.
- `sarima.rs:1-3` introduces the module as "at fixed parameters", the form no spec reaches (M12-12).

## Checked and found sound

- `transform.rs`: `constrain_into` is statsmodels' `constrain_stationary_univariate` (gap 0.0 on a 3-vector), the MA sign
  as `SARIMAX.transform_params`; the Jacobian recursion is the derivative of each stage.
- `poly::stationary`: the step-down recursion derived from Levinson's; indices and the `(-1, 1)` test are right.
- `Ssm`: Harvey's form as `SARIMAX` builds it; `predict_cov`'s two in-place passes read only entries not yet written;
  Smith's doubling sums the defining series and stops on a relative increment.
- `Series::slot`: prediction before the value is read, `F = P_00 ≥ sigma2`, the update skipped where `w` reads an unseen
  slot, no NaN reaches `a` or `P` from a skipped slot's regressors.
- `est.rs`: `psi`'s five signals are `-de/dpar` (derived from `A z = C e`); the concentrated likelihood's gradient is
  `Σ w e psi / sigma2`; `Sens` is the forward-mode derivative with a filled `z_t`; `R = J'(H/W)J` and `V = W` hand the
  step the buffer's information; the step is Ljung and Söderström's with gain `w/V`, weights consistent with weighted
  least squares; `sigma2` and the kept residual as documented.
- The working space (`est::Work`, `Constrain`, `Polys::set`): every vector is cleared and resized before it is read; the
  two `params_into` calls a row leave nothing of the old parameters in the kept residual.
- Hard rule 2 (the prediction and the gate read the state before the row; the start is fitted inside the row that
  crosses the count and that row reports nothing), rule 3 (no chunk-dependent state; `warning` moves no output), rule 8
  (`n_eff` every row's weight before the row; each target's own weight gated before it is added), rule 9 in the bank
  (`zero_weight.rs` covers both clocks), the first-row divisions (`sw2 > 0`, `sums.w > 0`).
- `restore`: every ring, buffer and run is held to the settings' shape; the non-state fields are rebuilt.
- State bound (lens 537): the rings and the run are fixed by the orders and checked when built; the buffer is checked as
  it grows (M12-3 is about what happens at the cap, not about the bound). `ar`: the ring by `max(lags)`, the fits by
  `k`, the window by `window_budget`, all at build.
- Lens 552: no fixed row count in `ar`; in `sarima`, `MAX_GAP_SLOTS` (M12-2) and the `sigma2` gate's hidden 200 (M12-4).
- Over-differencing (*replica*, `e3_never_starts.out`): white noise under `(0,1,1)` opens at 210 to 315 rows at
  `theta` −0.89 to −0.99, not on the bound; with invertibility off `theta` ends at −1.0002 to −0.9985 with no divergence
  in 14,530 rows.
- `ar`: own-rows Grams under `TargetGaps::OwnRows` (a null target enters no Gram); the nested-Cholesky order selection
  and its criteria against `ar_select_order`; the intercept at each order; `min_weight` on the shared weight in the
  model and the target's own in the stream; a break keeps the fit; a zero-weight row moves no ring.
- No `unsafe`, f64 throughout, no libm result in either model's state (M12-19 is a choice, not a stored value).

Pointers: M13, `spectral`'s `spacing` on a temporal clock (M12-1); M13-14 and M12-5 are one gap and one fix. P3/P4, a spec-level rule that a null value field
carries a reason (M12-10). X1, the record's rulings re-derived here: the break (M12-2), the cap (M12-3), `sigma2` in
the gate (M12-4), null equal to weight 0 (M12-9).
