# REVIEW M18: drift, calibration, conformal and its variants, class_metrics, health_ks, breaks, scores

Code at `rheon/main` 3d174eac1, against v2.0.0. Read-only; nothing built. Every scratch script and its
output is in `.claude/coord/584/M18-evidence/` (run with `uv run python -I`; oracles: scipy 1.18.1,
scikit-learn 1.9.1, river 0.26.1). The Rust was not run: where a number decides a finding it comes from a
Python port of the lines cited, and the ADWIN port was first checked flag for flag against river.

## Verdict

The part is carefully built where it follows a published method: ADWIN, DDM, EDDM, Page's CUSUM and the
KS tails agree with river, scipy and the published tables, the restore checks are bound by bound, and the
states are capped at the call or as they run. The faults are where the code left the published method.
The conformal p-value adds the test row at weight 1 whatever the stream's weights are, so it is dead at
small weights and anti-conservative at large ones. `feature_ks_*` under a raised `max_state_bytes` saves
a state its own load refuses as damaged. The coverage Wald under a horizon (the 2026-11-23 fallback) still
reads 39 to 26,000 on calibrated streams where the null's variance is a small positive number, and a
ratio form is better on size, power and continuity, for `Breaks` too. Five keywords of this part
(`emit_metrics` as a list, `metric_quantiles`, `conformal` as a list, `conformal_symmetric`,
`emit_conformal_p` and its windows) are absent from the API reference. Two defaults are worse than their
alternative from first principles: ADWIN's `range = 1` and the conformal p-value's fixed 1,000 rows on a
clock column, which an ordinary grid refuses. The decisions that stand are listed at the end.

Counts: BUG 5, PRINCIPLE 6, TEST 2, DOC 4, USER 0 (17 findings; M18-9 is counted as a BUG).

## Findings

### M18-1 BUG: the conformal p-value depends on the weights' scale

`crates/rheon-core/src/conformal_variants.rs:693` (`p_value_at`), called at
`crates/rheon-polars/src/stream/score_rows.rs:455-461`.

`p = (Σ ω_i 1{a_i ≥ a_t} + 1) / (Σ ω_i + 1)`, `ω_i` the stored row weight times the decay. The test row
enters at weight 1 whatever weight the stream's rows carry. Evidence, `conformal_p_weights.py`, on
exchangeable scores with 200 rows in the ring and every row at one weight `c`:

| every weight | `P(p ≤ 0.05)` | smallest `p` seen |
|---|---|---|
| 0.01 | 0.0000 | 0.333 |
| 0.1 | 0.0049 | 0.048 |
| 1 | 0.0492 | 0.005 |
| 100 | 0.0493 | 0.00005 |

At weights of 0.01 no row can read below 0.33, so the field never flags anything. At a weight of 100 and
19 rows in the ring the largest score reads `p = 0.00053` with probability 1/20: the p-value is not valid
at its small values. `conformal` itself was made free of the weights' scale in 2.0 (`w / w̄`); this
field is not, and no test feeds it weights away from 1 (the weighted frame draws them from 0.3 to 2).

First principles: in weighted conformal prediction the test point enters the normalised weights with its
own weight (Tibshirani et al. 2019; Barber et al. 2023 at equal weights give `(count + 1)/(n + 1)`). So
the form is `(Σ ω_i 1{a_i ≥ a_t} + w_t) / (Σ ω_i + w_t)`, which is the code's at unit weights (crepes'
to 1e-13 still) and does not move when every weight is multiplied by a constant (the right column of the
script's output: 0.049 to 0.051 at every scale).

Fix: pass the row's weight to `p_value_at` and use it for both `+ 1`; a zero-weight row, which is still
scored, takes the ring's mean weight. Add a test that multiplies every weight by `2^k` and holds the
field to the bit, and the CHANGELOG entry for the moved output.

### M18-2 BUG: `feature_ks_*` under a raised `max_state_bytes` saves a state its load refuses

`crates/rheon-polars/src/spec/models.rs:2957-2968` against `crates/rheon-core/src/health_ks.rs:302-312`.

The spec check holds the rings to `self.max_state_bytes.unwrap_or(FEATURE_KS_MAX_STATE_BYTES)`. The
restore check, `FeatureHealthKs::has_shape`, holds them to the constant 256 KiB whatever the spec says.

Scenario: `rp.spec.ewridge(..., features=[x0, x1], feature_ks_window_rows=20_000,
feature_ks_recent_rows=10_000, max_state_bytes=1_048_576)`. The rings hold 320,000 bytes, under the
spec's cap, so the spec validates and runs. `save`, then `load` under the same spec: `Checks::fits`
(`checks.rs:499-504`) calls `has_shape`, 320,000 > 262,144, and the load fails with "it is damaged, since
its residual diagnostics ... are shaped for other features, lags or levels". The docs disagree with each
other on the same point: `python/rheon/spec.py:1192-1193` and `docs/DIAGNOSTICS.md:1077` say "Bounded to
256 KiB per group", the CHANGELOG (line 624) says "bounded by top-level `max_state_bytes`".

Fix: `has_shape` takes the cap the spec gives (as `ClockHac::has_shape` takes `cap_bytes`), and one
sentence in both docs. Test: save and load at a window between 256 KiB and a raised cap.

### M18-3 PRINCIPLE: the long-run variance's switch reads 39 to 26,000 on calibrated streams; a ratio form is better (re-derives the 2026-11-23 fallback, DIAG-1)

`crates/rheon-core/src/calibration.rs:591-616` (`Coverage::wald`, both the row lags and the clock kernel);
the same rule at `crates/rheon-core/src/breaks.rs:451-461` (`long_run_of`).

The variance is the null's lag 0 plus the empirical lag products where that is above 0, and the terms'
own lag 0 plus the products only where it is not. The switch removed the negative case and left the case
beside it: a null variance that the products cancel to a small positive number.

Scenario (`coverage_switch.py`): `quantile` at `q = 0.9` with `horizon_rows = 5` (10 lags). The first
two scored rows are a hit and a miss, in either order, which a calibrated stream gives with probability
0.18. Then `d = −0.8`, the null variance is `0.18 − 0.1636 = 0.0164`, and `calibration_wald = 39.1`
against `chi2(1)`'s 3.84. A third row, a hit, takes the variance below 0 and the fallback reads 0.94. At
40 lags the same two rows read 142.7; at `q = 0.95`, 346.6; at `q = 0.99` the script found 26,161 at the
sixteenth row. So about one group in five shows a `calibration_wald` of 39 on its second scored row, and
after every reset.

First principles: Bartlett's weights keep a long-run variance at or above 0 only when lag 0 and the lag
products come from the same terms. The null's level and the terms' own correlation can be kept apart:

```text
var = (null's lag 0) · (G + 2 Σ_l k_l P_l) / G        G = Σ (ω u)², the terms' own lag 0
```

The factor is the terms' own long-run factor, at or above 0 for any terms and continuous in the data; the
level is the null's, so a miscalibration or a break does not divide itself out of lag 0. Measured
(`coverage_ratio.py`, 60 streams of 2,000 rows each; `breaks_ratio.py`, 40 streams):

| case | the code | empirical lag 0 always | ratio form |
|---|---|---|---|
| coverage, calibrated, `h = 5`, half-life 200: share past 3.84 | 0.071 | 0.091 | 0.062 |
| coverage, calibrated, `h = 20`, half-life 200 | 0.094 | 0.118 | 0.032 |
| coverage, calibrated, `q = 0.95`, `h = 20`, half-life 400 | 0.138 | 0.173 | 0.039 |
| coverage, largest value on calibrated streams | 39 to 350 | 12 to 23 | 12 to 16 |
| coverage, prediction at the 0.8 quantile, `h = 20`: share past 3.84 | 0.269 | 0.242 | 0.552 |
| `cusum`, no break, `h = 5`, half-life 200: share past 1.96 | 0.082 | | 0.083 |
| `cusum`, no break, `h = 20`, half-life 200 | 0.063 | | 0.070 |
| `cusum`, 40 rows after a 1-sd shift, `h = 20` | 0.077 | | 0.202 |
| `cusum` on the row of a 1000-sd break, `h = 5` | 9.6 | | 84 |

The ratio form answers the user's objection to the empirical lag 0 (a break dividing itself out: 1.0 on
its row) better than the fallback does, and removes the cap near `sqrt(n / L)` the review saw in DIAG-1
(2). Its cost: `cusum`'s null share past 1.96 rises by 0.001 to 0.010 in the three cases measured.

Fix: read `long_run_of` and `Coverage::wald` (both kernels) as the null's lag 0 times `(G + 2B)/G`; the
state already holds `G` (`g`, `g1`, `gz`, `ClockCoverageHac::g`). Outputs under a horizon move, so it is
a CHANGELOG entry and a re-run of the horizon rates in `docs/DIAGNOSTICS.md`.

### M18-4 DOC: five keywords of this part are not in the API reference

`python/rheon/spec.py:301-320` (the list of diagnostics) and `:752-790` (the output table).

The `rheon.spec` docstring is the Sphinx reference and the place the guides send the reader for "each
key, its default and the update". It has no entry for: `emit_metrics` as a list (`"mae"`, `"pinball"`,
`"log_loss"`, `"coverage"`, `"width"`, `"winkler"`) and their fields; `metric_quantiles`; `conformal` as
a list and `lo_c<lvl>_<slot>`, `hi_c<lvl>_<slot>`, `coverage_c<lvl>_<slot>`; `conformal_symmetric`;
`emit_conformal_p`, `conformal_p_window_rows` and the `conformal_p_<slot>` field
(`conformal_p_window_size` appears once, in the list of clock parameters). `grep -n
"winkler\|pinball\|conformal_symmetric\|emit_conformal_p" python/rheon/spec.py` finds nothing. The
`emit_calibration` entry (`:929-960`) does not say that on a clock column with an `embargo` and no
`horizon_rows` the test keeps every residual inside `2 * embargo` in a ring, weighs pairs by
`1 − dt / (2 * embargo)`, and refuses the run past `max_state_bytes`. All of it is in
`docs/DIAGNOSTICS.md:384-386, 791, 1466-1488` only.

Fix: a table row for each, with the update equations (the asymmetric tracker's two recursions and that
its guarantee is per tail and per level before the sort; the p-value's formula and windows; each score's
`s_t`), and an API-surface test that every `CommonKwargs` name appears in the docstring.

### M18-5 PRINCIPLE (552): DDM's 30-row warm start does not guard the degenerate minimum

`crates/rheon-core/src/drift/ddm.rs:105-110`.

Past `warm_start` rows the minimum moves to `(p, s)` wherever `p + s` is least. After 31 rows with no
error that is `(0, 0)`, and the first error then flags, since `p + s > 0 + 3 · 0`. The detector starts
again and repeats until an error happens to fall inside a warm start. Evidence: with river's `DDM`, which
the code matches flag for flag, 31 clean rows then errors at rows 50 and 120 flag at 50 and 120. On
stationary streams of 100,000 rows (`ddm_degenerate.py`, 40 streams a rate; the port gives river's 38
flags on a check stream):

| error rate | errors a stream | flags a stream, as coded (mean, median, most) | minimum only where `s > 0` (mean, most) |
|---|---|---|---|
| 0.05 | 5,000 | 2.1, 1, 14 | 1.7, 6 |
| 0.01 | 1,000 | 5.5, 3, 22 | 2.2, 9 |
| 0.0027 | 270 | 26.0, 20, 101 | 2.1, 8 |
| 0.001 | 100 | 41.1, 28, 104 | 2.5, 11 |

At a rate of 0.0027, `|resid|` past three `sigma` on Gaussian errors, a tenth of the errors flag a drift
that is not there; at 0.001, four in ten. That is the regime a regression's `error_above` lives in.

First principles: `s = sqrt(p (1 − p) / n)` is the plug-in deviation of a binomial rate, which is 0 at
`p = 0` whatever `n` is. A count of rows does not make it an estimate; the condition is that the rate
has a deviation, an error and a non-error both seen. This is the "minimum of N rows" pattern the project
rule replaces by its condition.

Fix: the minimum moves only where `s > 0` (and the flag is read only once a minimum exists). The flags
then part from river's on streams that start clean, which the river test's streams do not; say so beside
`warm_start` in the docstring and add the two cases above as tests. `warm_start` stays as river's knob.

### M18-6 DOC: `ks_p` reads a persistent feature as a shift on most rows, and it is not always exact

`python/rheon/spec.py:1184-1193`, `docs/DIAGNOSTICS.md:1074-1081`,
`crates/rheon-core/src/health_ks.rs:1-22`.

(a) The two-sample KS null is two i.i.d. samples. On a stationary AR(1) feature
(`ks_feature_autocorr.py`, scipy's exact test on the windows the code compares):

| window, recent | i.i.d. | AR(1) 0.5 | AR(1) 0.9 | AR(1) 0.95 |
|---|---|---|---|---|
| 60, 20: share of rows with `ks_p < 0.01` | 0.016 | 0.103 | 0.516 | 0.659 |
| 600, 200 | 0.016 | 0.093 | 0.615 | 0.804 |

Most features of a time series are persistent. The entry beside it, `emit_feature_health`, states its
AR(1) rates; this one states nothing, and the guide calls the field a check of whether "a feature's
distribution shifted". The i.i.d. share of 1.6% at a 1% level is the rows' tests overlapping, also
unstated.

(b) Both docs say "exact". With unequal samples and `n1 · n2 > 250,000` (`health_ks.rs:257`) the p-value
is Smirnov's limit with Stephens' correction. Against scipy's exact value (`ks_asymptotic.py`): within 1
to 6% at p from 0.5 to 0.01 on balanced splits, 0.90 times at `p = 1e-4` for 800 against 400, and 1.6 to
3.5 times at `p ≈ 1e-5` for a reference of 20,000 to 32,000 against 8 to 13 recent rows.

(c) "Bounded to 256 KiB per group" is M18-2's contradiction.

Fix: state the null and the AR(1) rates in both places; say which sample sizes read the asymptotic form
and its measured error; correct the bound.

### M18-7 PRINCIPLE: ADWIN's default `range` should be the scale-free one (re-derives "Allow both by parameter", 2026-11-23)

`crates/rheon-core/src/drift/adwin.rs:110-122`, `crates/rheon-polars/src/spec/drift.rs:108-111, 203-207`.

The default is river's `R = 1`, which the module doc itself measures as blind at small units. Every other
drift default is unit-free (`|resid| / sigma`, ranks). Measured with the port (`adwin_port.py`; it agrees
with river's `ADWIN` on every flag of five settings over 30,000 rows each), false flags in 200,000
stationary rows and the median delay to a threefold rise in spread:

| `\|resid\|` | `range = 1` | `range = "window"` |
|---|---|---|
| `\|N(0,1)\|` | 0 flags, 39 rows | 0 flags, 55 rows |
| `\|N(0,1)\|` × 0.01 | 0 flags, 551 rows | 0 flags, 71 rows |
| `\|N(0,1)\|` × 100 | 0 flags, 7 rows | 0 flags, 71 rows |
| `\|t3\|` | 15 flags, 39 rows | 0 flags, 135 rows |
| `\|t3\|` × 100 | 26 flags, 39 rows | 0 flags, 119 rows |

A bank applies one spec to many targets and groups, whose residuals are in different units; one `R` in
target units cannot be right for all of them. The window's range gave no false flag on either
distribution and the same delay at every scale. Its cost is the paper's guarantee, which needs `R` known
before the data; for `|resid|`, which is unbounded, `R = 1` does not give that guarantee either.

Fix: default `range = "window"`; `range = 1` stays river's form, flag for flag, and the river tests pass
it explicitly. State in the docstring that the paper's bound holds for a range known beforehand. The
alternative with the same effect, reading ADWIN on `|resid| / sigma`, would move river parity further.

### M18-8 DOC: Page-Hinkley's false alarms depend on the clock's steps, as CUSUM's do, and only CUSUM's entry says so

`python/rheon/spec.py:813-830`, `docs/DIAGNOSTICS.md:689-705`, `crates/rheon-core/src/drift.rs:107`.

`m += d (e − mean − delta)` scales one row's noise by its step exactly as `d (z − k)` does. Measured
(`ph_irregular.py`, the defaults `delta = 0.5`, `threshold = 20`, 600,000 i.i.d. `|N(0,1)|` errors, no
decay, mean step 1): 0 flags at steps of 1, 0 at `Exp(1)` steps, 144 at steps of 0.1 nine times in ten
and 9.1 otherwise. The entry says "The detector counts the same burst the same whatever the rows'
density" and gives rates on a row clock only; under `drift_action = "reset"` each of those flags
restarts the model. The first row after a weekend on a clock in seconds is the same case unless
`gap_cap` bounds the step.

Fix: the CUSUM paragraph's sentence and these numbers under Page-Hinkley, in both docs, with the advice
to set `gap_cap` beside a temporal clock.

### M18-9 BUG and PRINCIPLE (552): the conformal p-value's default window on a clock column is a fixed 1,000 rows, which an ordinary grid refuses

`crates/rheon-polars/src/spec/conformal.rs:140-152, 398-414`,
`crates/rheon-core/src/conformal_variants.rs:50-57`.

Task 587's B15 made the default `ceil(10 * half_life)` rows on a row clock with a finite half-life,
shrunk to fit the cap. With a clock column, or an infinite half-life, it is still 1,000 rows, not shrunk:
`ConformalPRing::bytes_for(1000)` is 24,064 bytes, so 11 slots pass the default 256 KiB.

Scenario: `rp.spec.ewridge("m", ..., clock="t", half_life=["1h", "4h", "1d"], ridge=[0.1, 1, 10, 100],
emit_conformal_p=True)`, 12 slots. The spec is refused with "emit_conformal_p with
conformal_p_window_rows = 1000 holds up to 288768 bytes ... Lower conformal_p_window_rows", a key the
caller never set. A default should not be refused.

First principles: the window's reason is the one B15 states, the weight a score still carries. On a
clock that is a span of the clock, `10 * half_life`, which `ConformalPWindow::Clock` already expresses
and `HeldCap` already bounds as it runs. A row count on a clock column holds an hour of scores at one row
rate and a month at another.

Fix: with a clock column and a finite half-life, default to a clock window of `10 * half_life` (the
longest of a grid); with no decay, keep a rows window but shrink it to fit as the row-clock branch does.

### M18-10 TEST: the multi-level and asymmetric trackers and the unequal-size KS p-value have no Rust test a mutant would meet

- `Conformal::update_against_emitted` (`conformal.rs:454-523`) and `ConformalSlot` (`conformal_variants.rs:416-531`)
  have no Rust test at all; `SignedConformal` has one (unit weights, no delay). Untested in Rust: the
  step's `w / w̄`, the `shown` and `emitted` arguments, `held` and the delay-aware step, the hit rule at
  the bound (`>=`, `<=`), the start's wait, a zero-weight or non-finite row, the overflow reset. The
  Python tests cover behaviour through a bank, which CI's mutants pass does not run.
- `health_ks.rs`: `exact_unequal_p` is held to one value, total separation of 3 against 2; the strip's
  bounds at an interior `h`, the swap of the larger sample, and `asymptotic_two_sided_p` (monotone only)
  have no oracle in Rust. `crate::oracle::ks_equal_tail` exists for the equal case; add the unequal one
  (the exact count of lattice paths in integers) beside it.
- `ConformalPRing::matches_shape` (`conformal_variants.rs:623-635`) has no bound-by-bound test, and holds
  less than its siblings (M18-13).

### M18-11 TEST: the one check of the asymptotic KS branch cannot fail, and neither side of the 250,000 switch is held to an oracle

`tests/test_smaller_options_oracles.py:1016-1032`.

The test compares `ks_p` with scipy's `method="asymp"` to `abs(...) < 1e-3` at a point where the p-value
is `1.0e-7` (`ks_test_tolerance.py`): any value below 0.001 passes. The exact value there is `1.14e-7`,
rheon's form `9.9e-8`. Nothing compares the exact branch just under `n1 · n2 = 250,000` with the
asymptotic one just over it (625 against 400 and 626 against 400 differ by 1 to 2% at p of 0.05 to 0.5,
which a user sees as a step when a window is lengthened by one row).

Fix: compare in relative terms, at p near 0.5, 0.05 and 0.001, against scipy's exact value with the
tolerance the form earns (M18-6 (b)), on both sides of the switch.

### M18-12 PRINCIPLE: DDM and EDDM have no unit-free form of `error_above`

`crates/rheon-core/src/drift/detector.rs:82-83`, `crates/rheon-polars/src/spec/drift.rs:120-123, 455-472`.

`error_above` is in the target's units and required. For a 0/1 target and a probability that is the
natural unit (0.5). For a regression in a bank it is one number for every target and group, whatever
their scales, where Page-Hinkley and CUSUM read `resid / sigma` so that "`drift_delta` means the same
thing whatever the target's units" (`stream.rs:5223-5225`).

Fix: a second key, the error as a multiple of `sigma` (`|resid| / sigma > c`, the row unread while there
is no `sigma`), refused beside `error_above`; the required-key refusal names both.

### M18-13 BUG (low): a restored conformal p-value ring is held to less than the other rings

`crates/rheon-core/src/conformal_variants.rs:623-635`.

`matches_shape` checks the window, the cap and each score and weight. It does not check that the
entries fit the cap (`bytes_for(len) <= cap_bytes`), that `over` is past the cap when set, that each
stamp is finite or that the stamps are in order, all of which `ClockHac::has_shape`
(`calibration/clock_hac.rs:186-212`) checks for the same kind of ring. A damaged file with a NaN stamp
loads; `now.since(stamp).max(0.0)` then reads its age as 0, so the entry never decays and, under a clock
window, never expires.

Fix: the same four checks; a bound-by-bound test.

### M18-14 BUG (low): a crossed asymmetric interval is written crossed and scored un-crossed

`crates/rheon-polars/src/stream/score_rows.rs:304-310` against
`crates/rheon-core/src/conformal_variants.rs:358-368`.

With no clamp, `m_lo + m_hi` can fall below 0, and `lo_<slot> > hi_<slot>` is written as it is. The
tracker's `coverage`, the interval scores and `rp.eval.interval_metrics` all swap the bounds first. So a
reader who counts `lo <= y <= hi` disagrees with `coverage_<slot>` on those rows. Measured
(`signed_crossing.py`): where the scaled residual is nearly constant (a biased fit whose bias is 100
times its noise or more) 5% of rows are crossed at the default rate, and at `conformal_rate = 0.5` 0.7 to
5% where the bias is 20 to 100 times the noise; none on centred residuals.

Fix: write `min` and `max`, the interval the row is scored against, or say in the docs that the bounds
can cross and how they are scored.

### M18-15 DOC: KSWIN's false-alarm rate is not stated, and the default is not the paper's level

`python/rheon/spec.py:903-912`, `crates/rheon-core/src/drift/kswin.rs:13-14`.

A test at level `alpha` on every row is not a detector at level `alpha`. River's `KSWIN` at the defaults
(which the code's rule is) flagged 141 times in 100,000 i.i.d. `|N(0,1)|` rows, one per 709 rows
(`drift_false_alarms.py`). At `alpha / stat_size` the same rows gave 8 flags; that is the correction I
recall Raab et al. applying for the repeated test, which I could not check against the paper here. The
entry gives the rule and no rate; Page-Hinkley's and CUSUM's entries give theirs.

Fix: state the measured rate, and that `alpha` is one row's test; check the paper's correction and name
it if it is there.

### M18-16 PRINCIPLE (low): the exact KS branch is cut off by the samples' product, which is not its cost

`crates/rheon-core/src/health_ks.rs:33, 257`.

`exact_unequal_p` costs the larger sample times the strip's width, about `2 D` of the smaller, and less
on the lopsided splits where the asymptotic form is worst (M18-6 (b)): 32,000 against 8 is 290,000 steps
at any `D`. The product is that cost only at `D = 1`, where the p-value is 0 to any reader.

Fix: decide by the work the row's own `h` implies (known before the pass), so lopsided splits stay
exact; or, past the limit, read the one-sample law at the effective size as scipy's `asymp` does, which
was within 0.5% on the same cases.

### M18-17 PRINCIPLE (low): `rp.eval.interval_metrics` collects a `LazyFrame` whole and scores it in a Python loop

`python/rheon/polars/_eval_intervals.py:540-543, 430-470` (P7 owns the file; noted here because it is the
interval scores' only frame surface).

Coverage, width and Winkler are weighted means, which a lazy `group_by` computes in a pass, as
`rp.eval.metrics` does. Only `ssc` needs the widths' order. The docstring says "or a `LazyFrame` query
of one" with no word that it is collected; the project's claim is that every surface streams.

Fix: the three means as expressions over the lazy frame; `ssc` from a collected `(width, hit, weight)`
projection per key, documented as the one part that holds a key's rows.

## Decisions re-derived that stand

- **CUSUM on the clock, `d (z − k)`** (the user, 2026-11-23, DRIFT-3). Page's scheme is a likelihood
  ratio per observation, so only steps of 1 give the tables' run lengths; the code says so and measures
  it. It stands as documented; M18-8 asks for the same sentence under Page-Hinkley.
- **`break_wald`'s explicit `inf`** (review 2026-11-29): an infinite memory the spec wrote keeps a null
  `break_wald`; one that is only the kind's nature is refused, naming `breaks_half_life`. A field that
  would be null on every row is refused unless asked for, the rule `emit_feature_health` follows.
- **Rule 5's thirtieth and thirty-first exceptions** (the mean weight's share form; `g`, `g1`, `gz`
  seeded at the null's lag 0 in a state saved before them): each is the smallest change that keeps old
  states loading, and the seed decays with the horizon's weight. M18-3 changes how `G` is read, not what
  is stored.
- **River's names in `drift_options`**, `clock` (rows between scans) and `window_size` (rows) among
  them: they part from the library's own words, deliberately, so river's documentation applies.
- **ADWIN, KSWIN, DDM and EDDM count rows, and any weight above 0 is one row**: each statistic is
  defined on a count of observations; documented.

## Checked and found sound

- `drift.rs`: Page-Hinkley's recursion against its module doc; the `−∞` guard; `sound`; a non-finite
  error only ages.
- `drift/adwin.rs`: insert, compress, the pairwise re-sum on a drop, the scan and the bound, ported and
  run against river 0.26.1: the same flags on every row of five settings (`adwin_port.py`).
  `levels_bound`, `state_bytes` and the cap at the call; `sound` bound by bound; saturation of sums.
- `drift/ddm.rs`, `drift/eddm.rs`: line by line against river's Python source (apart from M18-5).
- `drift/kswin.rs`: the Gnedenko-Korolyuk tail and `h*`; `ks_h` with ties; Floyd's draw; the generator
  in the state; `D > 0.1` read in integers; a non-finite value is no row.
- `drift/cusum.rs`: the sums, the step of 0, the flag strictly past `h`.
- `drift/detector.rs`: the untagged file form (a Page-Hinkley map of seven keys against one-key tags)
  under `to_vec_named`, which every bank file uses; the ratio's clamp; `restores_as`. A state loads only
  under the spec it was saved with (`bank.rs:4888`), so saved settings need no comparison with the spec.
- `spec/drift.rs`: each range on both sides; the byte cap at the call; a key its kind does not read is
  refused. Detectors on forecast slots are never fed, so the cap's slot count is right in effect.
- `calibration.rs`, `calibration/clock_hac.rs`: the sandwich in centred coordinates and the null's `d_c`;
  the triangular kernel is positive definite on any stamps, and under decay the meat is the quadratic
  form of the decayed scores; unit steps equal Newey and West at `2E − 1` lags; the admit-then-commit
  order; a zero-weight row leaves the clock; the custom `Serialize` with named maps. (Compact encoding of
  a fresh `Coverage::new(q, lags > 0)` would misplace `g`; nothing uses it.)
- `conformal.rs`: `upper_z` near a coverage of 1; `has_shape`; the weight guard; `mean_weight`'s use.
- `conformal_variants.rs`: the signed recursions and the one-sided gain `½ g(α)`; the sort leaves each
  tracker stepping against its own offsets; the ring's row and clock windows and `HeldCap`.
- `class_metrics.rs`: ROC-AUC with ties, average precision as scikit-learn steps it, Brier, ECE and MCE;
  the per-key cap. Bins are closed on the left (`floor(p · B)`), scikit-learn's `calibration_curve` on
  the right; the rule is stated (`reliability_edges.py`). The reliability oracle in
  `tests/test_classification_metrics.py` is hand-written with the code's own `floor`; scikit-learn's
  `calibration_curve` computes the bin means for values off the edges.
- `health_ks.rs`: the statistic over `lcm`; the Horner form against scipy's loop; the lattice pass's
  bounds and mass; `libm` only, and no result in the state; the single-`h` cache is a pure function.
- `breaks.rs` (the diff): `g1`/`gz` and their seeding; the `lam == 0` and overflow guards; the scratch
  threshold counting the intercept. On overlapping (positively correlated) residuals the null variance
  never neared 0 in 670,000 simulated rows (`breaks_switch.py`), so M18-3's blow-up is `Coverage`'s in
  practice and `Breaks`' only under alternating signs.
- `scores.rs`, `spec/metrics.rs`, `stream/score_rows.rs`: the mean-form step; `log_loss` only on binary
  fits, so its mean stays at or above 0 as `matches_shape` requires; pinball levels; the delayed rows'
  packed records and their unpacking order; `need_sigma` is on for every conformal form and every drift
  kind.
- `checks.rs` (this part's lines): calibration and coverage built for the clock kernel or the lags;
  `fits`; the half-cap notice; an over-cap ring refuses the run with the cause named.
- `rheon-py/src/class_metrics.rs`, `_eval_classification.py`: chunked reads in arrival order, per-key
  accumulators, the label error's wording, `min_samples` on positive-weight rows.
- State (537): ADWIN's window, KSWIN's ring, the p-value ring, the clock kernel's rings and the KS rings
  are each named, capped and checked at the call or as they run; the rest is fixed in size. Each of the
  p-value rings, the clock kernel and the KS rings takes the whole of `max_state_bytes` separately, which
  the reference's "its budget" allows but does not spell out.
- Frozen fixtures exist for each new state: `bank_drift_kinds`, `bank_drift_ranges`,
  `bank_conformal_scores`, `bank_calibration_clock_embargo`, `bank_plan525` (the KS rings).

Not run here: mapie and crepes are not installed in this checkout's environment, so the interval scores'
and the unit-weight p-value's agreement with them rests on the in-tree tests.
