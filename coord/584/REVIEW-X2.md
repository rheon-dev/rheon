# REVIEW-X2: task 552, every fixed row count (rheon main 3d174eac1)

Method. Read every `REVIEW-*.md` (M1 to M22, P1a to P7) and `TRACKER.md` first and took their 552 findings and X2
pointers as given. Then four greps over the 411 non-test source files of `rheon-core`, `rheon-polars`, `rheon-bank`,
`rheon-py`, `rheon-cli` and `python/rheon` (375,810 lines; inline test modules cut): every numeric `const` (591), every
comparison of a count, weight or Kish size against a literal or an expression (98 + 313 hits), every literal default
(`unwrap_or(N)`, `.max(N)`, struct defaults, Python keyword defaults; 623 hits), and every phrase that names a number of
rows in a comment or docstring (158 hits). Each hit was read at its definition and its use and classed as a readiness or
early-data count, a structural size, a cadence, an iteration cap or a level. Scripts, hit lists and outputs are in
`.claude/coord/584/X2-evidence/` (`grep_counts.py`, `grep_defaults.py`, `grep_kish.py`, `consts_all.txt`,
`cmp_hits.txt`, `default_hits.txt`, `kish_hits.txt`, `phrase_hits.txt`; `numbers.py`, `noise_gate.py`,
`noise_gate_decay.py`, `eddm_port.py` with their `.out`). No build was run. Numbers marked *replica* come from those
scripts, each a transcription of the cited lines or of the docstring's equations; nothing here was run through rheon.

## Verdict

The code mostly keeps the 2026-11-22 rule where it was written after it: `garch`, `dcc`, `sarima`, `gmm`, `dist_fit`,
`pca`, the sketches and `hawkes` start on a condition, and the part reviewers filed the counts that remain inside their
models (31 findings, listed in the table by id). What they could not see is the layer above the models and four counts
inside models that no part owned as a count. Three things matter. First, `quantile`'s warm-up of three rows a
coefficient is read on a count that decays, so a half-life under about `2.1 k` rows (23 rows at ten features, 106 at
fifty) never leaves it: the model is ordinary least squares on every row, with a finite `pred` and no reason. Second,
the gate that replaced `ewridge`'s `k + 1` floor is that floor in another unit: `sqrt(1 + edf / n_kish) <= sqrt(2)`
opens at one Kish row an unknown, where on a young stream the observed estimation variance is 11 to 45 times the noise
(median) and not 1; the statistic is the in-sample leverage, and it equals the out-of-sample one only once the rows far
outnumber the unknowns or the stream has settled under a decay. Third, fifteen other kinds still default to
`min_weight = k` or `k + 1`, a count that is in weight units, so it is one row at weights of 100, 600 rows at weights of
0.01, and never at twenty features under a half-life of five; three of those kinds (`rls`, `lasso`, linear `kalman`)
already compute the statistic that would replace it. The remaining new items are smaller: the break diagnostics read a
`t` as a normal from ten Kish rows, EDDM's 30-row floor guards its flag and not the maximum the flag is read against,
`kmeans` has five counts, and two defaults (`bin_refit_rows`, the MI warm-up's five a cell) are tuned on seeds.

Counts: BUG 1, PRINCIPLE 8, TEST 1, DOC 1, USER 0.

## Findings

### X2-1 (BUG) `quantile` never leaves its least-squares warm-up at a half-life under about `2.1 k` rows

`crates/rheon-core/src/robust.rs:587` (`WARM_ROWS = 3.0`), `:1701` (`present < WARM_ROWS * k || aged < k`),
`:3171`, `:3198-3208` (`nobs` decays: `rows = lam_t * nobs`, then `+ 1`), `:3238` (the count handed in is the decayed
one, before the row); `robust/quantile_refit.rs:138` (the refit takes the same rule);
`python/rheon/_spec_robust.py:771-787`.

What is wrong. The warm-up is "three rows a coefficient" (`N9`, 2026-09-12: "three was stable at every bandwidth and
feature count tried"), and the count it reads is the target's rows counted one each and decayed. That count has a
ceiling: `lam / (1 − lam)` before a row. Where the ceiling is under `3 k_total`, every row of the stream is a
least-squares row, the refit of the first rows is "still the warm-up's least squares", and the fit reported as the
`tau` quantile is the mean fit. `pred` is finite and `withheld_reason` is null. The docstring's own
sentence, "the rule does not fire in steady state", is about the band's `aged < k` rule; nothing states the half-life
the first rule needs. The rule and the decayed count are in 2.0.0 (`robust.rs:1499`, `:2661-2666` there), so this is
a released defect, not one of this revision.

Failure, by reading (the bound is `half_life < ln 2 / ln(1 + 1/(3 k_total))`; `numbers.py` prints the ceilings):
`rp.spec.quantile("q", targets=["y"], features=[10 columns], quantile=0.9, half_life=20)` on a row clock: the count
tops out at 28.4, the rule needs 33, so every prediction is the conditional mean, about 1.28 residual spreads below the
0.9 quantile on Gaussian noise, and the pinball loss and `coverage` diagnostics read a miscalibrated model that is in
fact a different model. The bound is 4.5 rows at one feature, 12.8 at five, 23.2 at ten, 44 at twenty, 106 at fifty,
210 at a hundred. Fifty features at a half-life of 100 rows is an ordinary spec (`ewridge` reads it at
`edf / n_kish = 0.18`).

First principles. The count stands for "the smoothed check loss has a Hessian a Newton step can lean on": the band
around the fit holds enough rows to determine `k` directions. That is a condition on the band's own Gram, which the
model keeps: its factorization's pivots (identifiability), and the size of the Newton step against the band
(convergence by the decrement). A count of rows ever present says nothing about the band, and decayed it cannot be met
at all on a short memory. Where the data in memory cannot support the band, the honest outputs are a wider band (the
`(k/n)^(2/5)` floor already widens it) or a withheld row with a reason, never another estimand.

Fix. Leave the least-squares rows when the band's Gram is definite at the solve's pivot floor and its Kish size passes
`k_total` (the two numbers `aged` and the factor already give), not at `3 k` rows; and where a spec's decay puts the
band's ceiling below what that needs, refuse at the build naming the least half-life, as an output null on every row
is refused elsewhere. Tests: a short-half-life stream's `pred` against statsmodels' `QuantReg` on the same weights at
both sides of the bound (23 and 24 rows at ten features).

### X2-2 (PRINCIPLE) `ewridge`'s noise gate is the one-per-unknown floor in another unit, and at its threshold the estimation variance is not the noise's size but tens of times it

`crates/rheon-core/src/ewridge.rs:4631-4644`, `:3522-3534` (`sqrt(1 + edf / n_kish)`), `:1241-1259` (`own_floor`,
a row per unknown); `crates/rheon-polars/src/spec.rs:3462-3468`, `:3498-3511` (default `sqrt(2)`);
`python/rheon/spec.py:187-209`; `docs/WARMUP-AND-CONVERGENCE.md:83` ("withhold while the estimation variance of the
prediction exceeds the noise it is fitting (≈ today's one-per-unknown on average)"), `:151-152`, `:516` ("today's
one-per-unknown floor re-expressed in the unit of its purpose"). M9's X2 pointer (M9-7's last paragraph) and M10-7 rest
on this.

What is wrong. `edf / n_kish` is the mean of the leverage over the rows the fit was made from: the in-sample optimism.
The quantity the gate is named for, the estimation variance of the next prediction over the noise, is the leverage of
a row the fit has not seen. For unit weights and Gaussian features the two are `k_total / n` and
`k / (n − k − 2) + 1/n`. They agree once `n` is many times `k`, and they agree at a decayed steady state, where Kish's
size is a few times `k` but the Gram is a sum of many more rows than that. They part on a young stream, which is the
case a readiness gate is for. With any ridge above 0, `edf < min(n, k_total)`, so the default gate opens on the first
solve, at `n = k_total`: the "few rows later" of the guide's `:90` does not happen.

Evidence (*replica*, `noise_gate.py`, 4,000 fits a cell, default ridge `1e-6`, intercept, unit weights, no decay;
`h` = estimation variance of new rows' predictions over the noise):

| k | n | gate reads `h = edf/n` | gate | observed `h`, median (mean) | exact `k/(n−k−2) + 1/n` |
|---|---|---|---|---|---|
| 5 | 6 | 1.00 | opens | 11.4 (713) | ∞ |
| 5 | 9 | 0.67 | opens | 1.54 (2.8) | 2.61 |
| 5 | 12 | 0.50 | opens | 0.83 (1.18) | 1.08 |
| 5 | 30 | 0.20 | opens | 0.21 (0.26) | 0.25 |
| 20 | 21 | 1.00 | opens | 45.4 (798) | ∞ |
| 20 | 31 | 0.68 | opens | 1.94 (2.32) | 2.25 |
| 20 | 42 | 0.50 | opens | 0.95 (1.04) | 1.02 |
| 20 | 252 | 0.083 | opens | 0.087 (0.091) | 0.091 |

The stated purpose (`h <= 1`) is first met at `n = 2 k + 3` (13 rows at `k = 5`, 43 at 20, 103 at 50): two rows an
unknown, where the gate opens at one. At a decayed steady state (`noise_gate_decay.py`) the statistic is right, as the
guide measured: at `n_kish = 2.3 k_total` it reads 0.435 against an observed median of 0.43 to 0.48.

First principles. The condition is the one the guide states, and its exact statistic is in the library already: the
leverage of the row being predicted against the fit it is predicted from, `x' G⁻¹ G₂ G⁻¹ x` (`x' G⁻¹ x` at unit
weights), which is the conditional estimation variance at every sample size. `kalman`'s gate reads exactly that
(`z' P⁻ z / R`, "exact and per row", `spec.py:205`), and `ewridge` computes it for `emit_error_inflation`. The average
was taken for its `O(1)` cost; it is unbiased for the out-of-sample quantity only where the fit's rows far outnumber
its unknowns.

Fix. Gate on the row's own `h(x)` wherever the average is not yet a fair reading of it, and on the average after:
the switch is itself a condition, the two readings agreeing (for instance `edf / n_kish` under the level at which the
guide's own measurement has them within a tenth, about `1/12`, or the fit's rows since its start past the same
multiple of `edf`), so a settled spec with a short memory keeps the `O(1)` path its measurement supports and a young
stream pays `k²/2` a row for the few rows it is young. Correct `WARMUP-AND-CONVERGENCE.md:83, 90, 516` and
`spec.py:189-192` to what the default does. This moves the first reported rows of every default `ewridge` (later, by
about `k + 2` rows on unit weights): a CHANGELOG Moves entry, and the user's 0.9.0 decision ("the gate on by default at
`√2`") re-derived, not reversed: the level stays, the statistic becomes the one the level is about.

### X2-3 (PRINCIPLE) Fifteen kinds default to `min_weight = k` or `k + 1`, a row count that is not even a count of rows

`crates/rheon-polars/src/spec.rs:3384-3480` (`default_min_periods`: `k + fit_intercept` for `lasso`, `kalman`,
`huber`, `quantile`, `ftrl`, `sgd`, `pa`, `rls`, `glm`, `expectile` and bounded `ewridge`; `k + 1` for `ew_cov`,
`kmeans`, `micro`, `ew_class`, `holt`; 3 for `marginal` and `deco`; 1 for `bocpd`),
`crates/rheon-polars/src/stream.rs:4750-4771` (the gate compares the weight sum), `spec/readiness.rs:55-66`,
`python/rheon/spec.py:112-160` ("Units: `weight_sum` units, not rows"). P3's, M9's and M10's X2 pointers; M10-7 is the
bounded-`ewridge` case of it.

What is wrong. (a) The default is "a minimum of N rows", the pattern the rule names, and N is the number of unknowns:
the row at which a least-squares fit interpolates (X2-2's table at `n = k_total`). (b) It is compared with a sum of
weights, so it is N rows only at unit weights. (c) Under a decay the sum has a ceiling, `1 / (1 − lam)` at unit
weights.

Failure, by reading (`numbers.py`): `rp.spec.rls(features=5 columns, weight="notional")` with notionals near 100: the
floor of 6 is passed by the first row, and row 2 is predicted from a fit of one row. The same spec with weights near
0.01 withholds 600 rows. (The defaults are 2.0.0's, `spec.rs:2478` there.) `rp.spec.sgd(features=20 columns, half_life=5)` at unit weights: the weight tops out at 7.73,
the floor is 20 or 21, every prediction is null, and the stream says so only in a `ReadinessWarning` once it has
settled; `half_life = 14` tops out at 20.7 and is null for ever with an intercept and reported without one.

First principles, kind by kind. The count stands for three different conditions.
- `rls`, `lasso`, linear-Gaussian `kalman`: the fit's estimation variance against its noise. Each already has the
  statistic (`has_error_inflation`, `readiness.rs:55-66`) and the gate is off "so no default moves" (PLAN 116, D8).
  With the statistic in hand the default is the gate, in X2-2's form; `kalman`'s is exact per row today.
- `huber`, `quantile`, `glm`, `expectile`, bounded `ewridge`: the same question with another variance. `glm` and
  `expectile` keep the weighted Gram their Newton step solves, whose leverage is the estimation variance of `η`
  (M8-3 reads it for the adaptive refit); `huber` and `quantile` keep the reweighted Gram (the sandwich's bread);
  bounded `ewridge` is M10-7's projection argument. Each can gate on its own row's leverage in that Gram.
- `sgd`, `pa`, `ftrl`: no second moments, and a gradient fit is defined from its first row and is nowhere near its
  optimum after `k` of them, so `k` rows stands for nothing. The condition a one-pass fit can check is calibration:
  its own prequential loss against the loss of the level alone (both are out of sample by rule 2), told apart by a
  self-normalised statistic of their difference, which is valid at every sample size. Until the fit beats the level it
  has not learned a slope worth reporting.
- `ew_cov`, `ew_class`: `k + 1` rows is the rank a covariance needs before it can be definite. That is a necessary
  count, and the condition is the matrix's own: the factorization's pivots, which both models test. The gate should
  read Kish's size where it reads a size at all (rule 8 keeps `min_weight`'s meaning; the default is what changes).
- `marginal`, `deco` (3): "the first row a correlation has content". The statistic's own uncertainty says more:
  Fisher's `z` has variance `1 / (n_kish − 3)`, undefined at 3, and `marginal` already withholds `t_stat` at
  `n_kish <= 2` (`marginal.rs:1427`). Report the estimate with its standard error from the first row it is defined
  and let the default withhold nothing, or gate on the interval's half-width.
- `bocpd` (1), `holt` (1): definitions (a run-length posterior needs a run; a level needs a row), not tuned.

Fix. Per kind as above; where a kind keeps a count for now, compare it with Kish's size of the target's rows, not
their weight, so the default means the same thing at any weights, and refuse at the build a default that the spec's
decay can never reach. The user's D8 ("no default moves") is the decision this reverses for three kinds; the cost is
moved first rows, by a handful.

### X2-4 (PRINCIPLE) The break diagnostics read a Student's `t` as a normal from ten Kish rows

`crates/rheon-core/src/breaks.rs:98-104` (`SCALE_ROWS = 10.0`: "measured, 3, 10 and 30 flagged the same share ... from
10 on `t`'s tails are those of a normal to a few percent"), `:317-323` (`studentized`), `:1728`, module docs `:14-18`,
`:55-57` ("the first rows' `z` are read against a young scale and spread wider than 1"), `:73-75` ("a studentized
residual has variance 1").

What is wrong. `z = v / s` with `s²` a mean of `ν + 1` earlier squares (Kish's size) is `t_ν`. Its variance is
`ν / (ν − 2)`, not 1, and the CUSUM's denominator takes 1. The count of ten is where that was judged small enough on
the streams measured, and under a memory the spread's Kish size never grows past `(1 + lam)/(1 − lam)`, so the excess
is permanent, not a start-up effect.

Numbers (`numbers.py`, scipy): at Kish 10, `Var z = 1.286`, `P(|z| > 3) = 0.0150` against 0.0027, and a sum of such
terms read at unit variance passes 1.96 with probability 0.084; at Kish 14.45 (a break memory of five rows, for good)
1.175 and 0.071; at 30, 0.059. And a break memory under 3.454 rows has a ceiling under 10, so `cusum` and `cusum_sq`
are null on every row; I found no refusal for it. The constant and the rule are 2.0.0's (`breaks.rs:92`, `:255` there).

First principles. A statistic valid at every sample size exists and is one line: the probability integral transform
`z' = Φ⁻¹(F_{t,ν}(v / s))` with `ν = n_kish − 1` is exactly `N(0, 1)` under the null for every `ν > 0` (*replica*:
variance 0.9985 to 0.9995 and 4.95 to 5.03% beyond 1.96 at `ν` = 2, 9 and 13.45). `crate::special` has the incomplete
beta. Then no count is needed: `z'` is defined from the second row with a spread.

Fix. Studentize through the transform and drop `SCALE_ROWS`; the docs' "+0.1 to +0.4" run-once offset of `cusum_sq`
should go with it (measure it). Outputs of `emit_breaks` move on every row at a short memory and on the first rows
otherwise: a CHANGELOG Moves entry.

### X2-5 (PRINCIPLE) EDDM's 30 rows and 30 errors guard the flag, not the maximum the flag is read against

`crates/rheon-core/src/drift/eddm.rs:110-121`; `crates/rheon-polars/src/spec/drift.rs:264` (`warm_start` 30). The twin
of M18-5, which filed DDM alone.

What is wrong. Past 30 rows, `p' + 2s'` becomes the running maximum whenever it exceeds it, from the first distance
(one distance has `s' = 0`; two have a deviation with one degree of freedom). The flag then waits for 30 errors, and
is read against a maximum that the noisiest early estimates set and nothing lowers. After each flag the detector starts
again and repeats it.

Evidence (*replica*, `eddm_port.py`, a line-for-line port; 30 stationary streams of 100,000 rows a rate, nothing
changed): 39.9 flags a stream at an error rate of 0.2 (most 168), 45.6 at 0.05, 16.0 at 0.01. With the maximum moving
only once the floor has passed: 5.5, 8.9 and 6.0. So 62 to 86% of the flags on a stationary stream come from maxima set
before the estimate meant anything. (`eddm` is new in this revision; nothing released moves.)

First principles. As M18-5: a count of rows does not make `s'` an estimate. The maximum is a maximum of estimates, so
it should move only by more than the estimate's own standard error at the distances in hand (for geometric distances
the relative standard error of `s'` is about `sqrt(2/k)`, 0.26 at 30 and 0.14 at 100, `numbers.py`), and the flag
should compare a ratio whose numerator and denominator both carry that error.

Fix. Move the maximum only where `p' + 2s'` exceeds it by its standard error, and read the flag at the same margin;
or, keeping river's arithmetic for parity, state the false-alarm rate in the docstring beside `warm_start` and add the
stationary-stream case as a test. Decide with M18-5's fixer: one answer for both detectors.

### X2-6 (PRINCIPLE) `kmeans` has five counts, four of them inside the model

`crates/rheon-polars/src/stream/build.rs:664-670` (`warm_rows` default `max(k, 500)`),
`crates/rheon-core/src/cluster/kmeans.rs:670` (`BUF_CAP = 1000`), `:1281`; `:480` (`RADIUS_ROWS = 10`), `:1120`,
`:1178`; `:484` (`FAR_ROWS = 3`), `:1161`; `crates/rheon-core/src/cluster/summary.rs:395` (`START_ROWS = 5`);
`python/rheon/_spec_cluster.py:83-89`, `:313-314`. M19's and P4a's X2 pointers named the first two.

- `warm_rows = max(k, 500)`. Stands for "the buffer holds every cluster well enough to seed it" (the Notes measure
  seeding on 500 rows of Fränti's sets, `k` 15 to 50). It is M2-7's count with another number. The condition is in the
  buffer: seed when the seeding is stable, the same partition (to the centres' own standard errors, `r_j / sqrt(n_j)`)
  from the buffer at `n` and at `n/2`, each centre holding enough weight for its radius (next item), tried at each
  doubling as `gmm`'s start is, with `below_warm_rows` until then and the budget as the bound.
- `RADIUS_ROWS = 10`. A cluster's radius² enters the typical radius (the far cut's yardstick) after ten rows ever
  learned. The radius² is a mean of `R χ²_p / p`, so its relative standard error is `sqrt(2 / (p n))`: 0.45 at one
  feature and ten rows, 0.06 at fifty (`numbers.py`). And the count is of rows ever, undecayed and unweighted
  (`:530`, `:1036`): a cluster that learned ten rows a hundred half-lives ago is trusted at a weight of nothing. The
  condition is the estimate's own error at the weight it holds: `p · n_kish_j >= 2 / ρ²` for a stated `ρ`.
- `FAR_ROWS = 3` (beside `FAR_SHARE` of the window). "A component's worth" of far rows before a merge spends a
  cluster on them. Three rows cannot tell a component from strays; the far summary already keeps the rows' own mean
  and spread (Welford), so the condition is that their spread about their mean is a blob's (within the far cut of the
  typical radius) at the weight they hold.
- `BUF_CAP = 1000`. Under `init="first"` the seeding waits for `k` distinct rows and gives up at
  `max(warm_rows, 1000)`, taking duplicates: centres that coincide. It stands for "this stream will not show `k`
  distinct rows", which no count can know. Waiting needs no growing buffer: only the distinct rows (fewer than `k`)
  and their weights need holding, so the model can wait with a reason for as long as it takes at `O(k p)`.
- `START_ROWS = 5`. The metric's long reference starts from the medians of a feature's first five rows. A robust start
  is the right idea; five is a count. Its error is forgotten at eight half-lives where there is a decay and never
  where there is none. Low priority: start when the median's own interval (order statistics of the rows in hand) is
  inside a stated share of the spread.

Fix. As each item says; the first is one change with M2-7 (`hmm`'s 1,000). All five are in 2.0.0 (`kmeans.rs:297`,
`:301`, `:390` there), so each fix moves released outputs: CHANGELOG Moves.

### X2-7 (PRINCIPLE) Two warm-up defaults tuned on seeds: `bin_refit_rows` and the MI warm-up's five a cell

`crates/rheon-core/src/huber_refit.rs:125-141` (`BIN_REFIT_ROWS_PER_BIN = 30`, `max(500, 30 · bins)`; "50 seeds ...
at 31 none, the worst 0.07"), `python/rheon/_spec.py:4519`; `crates/rheon-core/src/dependence.rs:89-97`
(`max(ceil(62.5 B), 5 · b_x · b_y)`, "Cochran's 5 expected observations per 2D joint cell").

- `bin_refit_rows`. The same constant M19-8 and M6-9 filed for `huber` (500), with a per-bin term added from a second
  measurement at 20% spikes. It stands for "each bin's M-location is determined by its rows". The condition is per
  bin and is the estimate's own: a bin's refit is done when its location's standard error (its scale over the root of
  its Kish size, at the Huber weights) is under a stated share of the scale, and a bin that never gets there keeps
  buffering within the budget and says so. Equal-count bins make "30 a bin" hold on average and nothing else.
- Five a cell. Cochran's rule is for the χ² approximation of a contingency test, and it is on expected counts under
  independence; under dependence, which is what the model measures, cells are empty by design (at `ρ = 0.9` and
  16 x 16 bins the off-diagonal corner expects 0.0000 rows of 1,280, `numbers.py`). For a plug-in MI the quantity
  that matters is its bias, `(B_x − 1)(B_y − 1) / (2 n_kish)` nats (Miller-Madow), which `mi_mm` already computes.
  The condition is that bias against the estimate, or against a stated number of nats; it is M14-7's finding from the
  warm-up's side, and it removes the term here rather than tuning it.

Fix. One change with M19-8 for the refit rows; one with M14-3 and M14-7 for the MI warm-up.

### X2-8 (PRINCIPLE, low) ADWIN's `grace_period` and `min_window_length` are floors on a bound that was to hold at every width

`crates/rheon-core/src/drift/adwin.rs:113-117` (32, 5, 10), `:470-480`.

The cut test is a Bernstein bound, the kind of statistic the rule asks for, but it uses the window's plug-in variance,
which is not a bound at small widths; river's `grace_period = 10` and the `− min_window_length + 1` in the harmonic
term are the patches. At the default range of 1 they decide nothing (the bound is 9.2 at width 11 and 0.94 at 64 on
values in [0, 1], `numbers.py`, so nothing can cut before width 64 or so anyway); under M18-7's adopted
`range = "window"` they start to. The principled form is the empirical Bernstein bound (Maurer and Pontil 2009), valid
with the sample variance at every `n`, whose `7 R ln(2/δ) / (3 (n − 1))` term does what the floors do. Fix: with
M18-7, either take that bound for the scale-free default and keep river's knobs for `range = 1`, or say in the
docstring that the two counts are river's and what they stand for. `clock = 32` is a cadence.

### X2-9 (PRINCIPLE, low) Python: `check()`'s ten Kish rows a coefficient, and `rp.eval`'s `min_samples = 30`

`python/rheon/polars/_check.py:112`, `:865` (`KISH_PER_COEF = 10.0`); `python/rheon/polars/eval.py:796`, `:827-831`,
`:1141`, `:1452`, `:1583`, `:1962`, `:4113-4117` and `_eval_classification.py:357`, `:432` (`min_samples: int = 30`).
P7-8 filed `_ROWS_PER_LAG`, `LASSO_MIN_SOLVED_ROWS`, `RANDOM_WALK_MIN_ROWS` and `FEW_VALUES_ROWS`; P7-6 the gate's
size under `half_life`. These two were left.

- `KISH_PER_COEF`. The collinearity findings wait for ten Kish rows a coefficient: the events-per-variable rule of
  thumb. It stands for "the VIF is told from sampling noise". The VIF is `1 / (1 − R_j²)` and `R_j²` has an exact
  law: `(R²/(k − 1)) / ((1 − R²)/(n − k))` is `F(k − 1, n − k)` under no relation. A VIF of 30 is `F = 399` at the
  floor for five features and would be `p = 0.066` at `n = k + 2` (`numbers.py`): flag where the VIF passes its cut
  and its `F` passes a level, with no floor.
- `min_samples = 30`. Polars' name, not Polars' default, and "30" is the textbook's large sample. In `metrics`,
  `window_metrics`, `interval_metrics`, `classification_metrics`, `compare_specs` and `from_sums` it nulls a key's
  scores below 30 rows. Each score has a standard error from the sums already kept (the mean loss's from its second moment, a
  coverage's binomial, an IC's `1/sqrt(n − 3)`). A table that reports `n` and the error beside the score needs no
  default floor beyond "defined"; `min_samples` stays as the caller's knob, as in Polars, with a default of the
  score's definition. Low because it is a scoring table, in 2.0.0, and moving it changes which rows are null: the
  default's move is the user's to weigh once the standard errors exist (not a USER item yet: the principled half,
  emitting the errors, has no cost).

### X2-10 (TEST) The counts above have a test on one side or none

- X2-1: no test runs `quantile` at a half-life under `2.1 k` rows; `robust/tests.rs:864`, `:1027` pin the warm-up's
  length at no decay. Add the two half-lives either side of the bound against `QuantReg`.
- X2-2: `tests/test_readiness*.py` hold the gate to its own statistic. Add the out-of-sample check: the squared
  prediction error of the first reported rows over the noise, on unit weights, at `k` of 5 and 20.
- X2-3: no test feeds a default spec weights away from 1 and asserts the first reported row; add 0.01, 1 and 100.
- X2-4: the one test that reads `SCALE_ROWS` (`breaks.rs:1708-1728`) recomputes the definition with the same cut;
  none holds the level. Add the share of null streams past 1.96 at a memory of 5 and of 50, and the row either side
  of the cut.
- X2-5: the stationary-stream false-flag count for EDDM (and DDM, M18-5).
- X2-6: `RADIUS_ROWS` under a decay (a cluster that stops receiving rows); `BUF_CAP` is a loop length in two tests
  (`kmeans.rs:1888`, `:2469`), and none holds what the seeding is on either side of it.

### X2-11 (DOC) Reader-facing sentences that say a condition where a count decides

- `docs/WARMUP-AND-CONVERGENCE.md:83`, `:90`, `python/rheon/spec.py:189-192`: X2-2. "A few rows later" and "the
  estimation variance of the prediction exceeds the noise" are not what the default does on a young stream.
- `python/rheon/_spec_robust.py:783-785`: "the rule does not fire in steady state" is true of the band's rule and is
  read as covering the warm-up's (X2-1).
- `python/rheon/spec.py:112-116` ("a model should report only once it has seen enough data to have converged"):
  `k` rows is not convergence for any of the ten kinds it is the default of (X2-3).
- `python/rheon/spec.py:975` (the `emit_breaks` row): "rows of Kish's size" with no word that under a memory below
  3.45 rows the fields are null for good (X2-4).
- Already filed, listed so one pass can take them: M3-8 ("at least 50", "absent is 2,000"), M4-12 ("the 500-row
  start"), M7-5 (the bound `bin_warm_rows` does not deliver), M8-13 (`max(200, 10k)` as "the default"), M15-9 ("a few
  hundred rows" as the remedy).

## The table: every count, what it stands for, what replaces it, who filed it

Class: R = readiness or early-data count (the rule applies), S = structural size (a window, ring, lag order, memory
bound, or a definition's floor), C = cadence, I = iteration cap, L = a level or precision (not a count).

### Filed by a part (ids as in their files; not re-derived)

| id | where (3d174eac1) | the count | class | stands for | condition that replaces it |
|---|---|---|---|---|---|
| M2-7 | `rheon-polars/src/stream/model_cfgs.rs:1427-1433` | `hmm` `warm_rows = max(k, 1000)` | R | the buffer holds every regime | an LR/BIC test of `K` states against `K − 1` on the buffer, each state's weight enough for its shape |
| M3-3 | `garch/fit.rs:453-509` | five tuned SE cuts (levels, "one remove on") | L | the start is in the quadratic basin | one level, derived; the handoff measured |
| M4-1 | `realized.rs`, `lm_window_rows >= 3` | `lm_jump` read at the asymptotic threshold | R | `σ_i` is known | Student's `t` at Satterthwaite's `ν` |
| M5-4 | `dist_fit/*` start | moments or a fixed shape at the start row | R | the recursion starts near its optimum | buffer and fit by likelihood, start judged by its own SEs |
| M6-3, M6-9 | `warmup.rs:70`, `:212`; `sgd.rs:2028`, `:3414`, `:3987`; `pa.rs:2120` | `WARMUP_ROWS = 22` | R | the scaler's variance is known to 0.3 | Kish's count of the variance's own terms per feature, `(Σw d²)² / Σ(w d²)²` (tracker: by its condition, not 21.5) |
| M6-9, M19-8 | `huber_refit.rs:103-122` | `huber_refit_rows = max(500, 10 k)`, off past 100 features | R | the buffered rows determine the robust fit | refit at each doubling until no coefficient moves by its own SE |
| M19-8 | `robust.rs:2068-2074` | a span refit closes on `k` rows | R | the refit's scale is identified | more rows than coefficients and a scale above rounding |
| M7-5 | `margbins.rs:1803-1809`; `stream/build.rs:835-857` | `bin_warm_rows = ceil(62.5 B)` | R | every edge within a share of a bin | `n_kish >= B² / (4 ρ²)` on the worst edge |
| M7-6 | `lasso.rs:254-262`, `:643-670` | floor on rows ever learned `>= k + 1` | R | the Gram supports the selection | `n_kish >= k_total` of the target's Gram |
| M8-3, M8-14 | `glm.rs:249`, `:341`; `expectile.rs:152`, `:224` | `ADAPTIVE_MIN_INIT = 16`, checks at `max(16, 2k)` | R | the rows, not the ridge, hold the fit | leverage read against the data's Gram alone |
| M8-4, M8-5 | `glm.rs:266`, `:1149-1155`; `expectile.rs:1703-1706` | plateau ratio 1.15, `20 · hi_count <= n` | R | Kish's size has stopped growing; the tail has rows | as M8 states |
| M8-14 | `glm.rs:1779`; `expectile.rs:2002`, `:1515` | "a row per coefficient" before a span refit; `rows < k` at ridge 0 | S | rank | harmless (the pivot floor says it) |
| M9-7 | `stream/build.rs:257-261`; `ewridge.rs:1254-1265` | floor 0 under `prior_weight` | R | a prior stands behind the solve | the floor follows whether the last solve had a valid prior |
| M10-7 | `spec.rs:3460-3466`; `spec/readiness.rs:55-66` | bounded `ewridge`: `min_weight = k + fit_intercept` | R | the fit is usable | the unbounded fit's inflation bounds the projected fit's (see X2-2, X2-3) |
| M11-4 | `rcov.rs:1065` | `n < 2m` refuses a block | R | the block has a jittered return | the second clause alone |
| M12-2 | `sarima.rs:127` | `MAX_GAP_SLOTS = 4096` | S | a gap too long to pad | keep the fit, zero the rings |
| M12-4 | `sarima/est.rs:872-891` | `sigma2`'s SE gate (200 rows by another name) | R | the start is good | gate only what a prediction reads |
| M12-5 | `ar.rs:668`; `vector_ar.rs:595` | predicts from as many rows as coefficients | R | the fit is usable | the fit's error inflation (M12-5, M13-14) |
| M13-13 | `holt/ets.rs:77-88`, `:767` | heuristic start: 10 rows or 5 seasons | R | level, trend, season identified | full-rank design, each state's SE under a share of the residual spread |
| M14-3 | `dependence.rs:1930-1939` | warm-up closes on learned rows | R | each margin has its own values | freeze a margin on its own finite weight |
| M14-4 | `dependence.rs:1952-1985` | `rows_learned == 2` first rank | R | a rank is defined; staleness bounded | keep the held value's pair count; refresh by the gate |
| M14-7 | `dependence.rs:87` | 16 x 16 bins whatever the sample | R | the plug-in bias is small | bins from the sample (see X2-7) |
| M15-1 | `corrchange.rs` (sequential) | short histories; "a few hundred rows" as the remedy | R | `σ̂` is known | critical value at the history's own `ν̂`; withhold where `ν̂` is not identified |
| M15-9 | `corrchange.rs:584-604`, `:718-724` | `window_rows >= 8`, `n_perm >= 20` | R | a span can flag | refuse by the predicate (`max_j sqrt(j(T−j)/T) <` critical value; `perm_rejections >= 1`) |
| M16-6 | `bocpd.rs:389-400` | prior from `d + 2` rows (2 under `obs_var`) | R | the prior's scale is known | relative SE `sqrt(2/(n_kish − 1))` at a stated bound |
| M16-8 | `hawkes.rs:178-183`, `:889-903` | only a pivot floor; `min_weight` 0 | R | the events identify the fit | error inflation, terms a node over Kish's count of its events |
| M17-9, P7-8c | `python/rheon/polars/_check.py:153`, `:1177` | `RANDOM_WALK_MIN_ROWS = 25` | R | the column was shown to persist | slope told from 0 and not told from 1 |
| M17-9, P7-8 | `_check.py:149`, `:1164` | `FEW_VALUES_ROWS = 100` | R | the set of values is complete | Good-Turing share of unseen values |
| M18-5 | `drift/ddm.rs:105-110`; `spec/drift.rs:260` | DDM `warm_start = 30` | R | the rate has a deviation | the minimum moves only where `s > 0` |
| M18-9 | `spec/conformal.rs:140-152`; `conformal_variants.rs:53` | p-value window 1,000 rows on a clock | S/R | the weight a score still carries | a clock window of `10 · half_life` |
| M19-3 | `cluster/gmm.rs:677-689`, `:163-226` | buffer bound, tries at powers of two | R | the start can fit | refuse a buffer that cannot pass condition 1; try at the last row |
| M20-5 | `hoeffding_tree_regressor.rs:97`; classifier `:187` | `grace_period = 200` decides the first split | R/C | any split beats none | the exact `F` of the two sides' means at `delta` over the candidates |
| M20-17 | `python/rheon/_spec_tree.py:18-19`, `:455-464` | warning at 20 features | R | leaves that can hold observers | compute that number and warn on it |
| P7-6 | `python/rheon/polars/eval.py:4817-4840` | HAC tests gate on Kish's size of the mean | R | the reference law's degrees of freedom | the variance's own size `n₂`; refuse a gate that cannot open |
| P7-8a | `eval.py:4286-4297`; `_eval_compare.py:443-444` | `_ROWS_PER_LAG = 4`, `df_nw < max(q + 1, 4)` | R | the Bartlett variance has few df | `t(ν)`, `ν = 1.5 n / (lags + 1)`; Hotelling's `F` |
| P7-8b | `_check.py:98`, `:711` | `LASSO_MIN_SOLVED_ROWS = 20` | R | the rate is told from 5% | exact binomial tail |

### Found by X2

| id | where | the count | class | stands for | condition that replaces it |
|---|---|---|---|---|---|
| X2-1 | `robust.rs:587`, `:1701`; `robust/quantile_refit.rs:138` | `WARM_ROWS = 3` a coefficient, on a decayed count | R | the band's Hessian supports a Newton step | the band's Gram definite and its Kish size past `k`; refuse a decay that cannot reach it |
| X2-2 | `ewridge.rs:3522-3534`, `:1247-1259`; `spec.rs:3503-3511` | `sqrt(1 + edf/n_kish) <= sqrt(2)`: one Kish row an unknown | R | estimation variance no larger than the noise | the predicted row's own leverage (exact), the average once the two agree |
| X2-3 | `spec.rs:3384-3480` | default `min_weight`: `k + fit_intercept` (10 kinds), `k + 1` (5), 3 (2), in weight units | R | a usable fit | per kind: error inflation, the family's leverage, prequential calibration, the pivots; Kish's size where a size is read |
| X2-4 | `breaks.rs:104`, `:319`, `:1728` | `SCALE_ROWS = 10` Kish rows | R | `t` is near normal | the probability integral transform through `t_ν` |
| X2-5 | `drift/eddm.rs:110-121`; `spec/drift.rs:264` | EDDM `warm_start = 30` rows and errors | R | `p' + 2s'` is an estimate | the maximum and the flag move by the estimate's own SE |
| X2-6a | `stream/build.rs:664-670` | `kmeans` `warm_rows = max(k, 500)` | R | the buffer holds every cluster | a seeding stable between two doublings, each centre's weight enough for its radius |
| X2-6b | `cluster/kmeans.rs:480`, `:1120`, `:1178` | `RADIUS_ROWS = 10` rows ever | R | the radius² is known | `p · n_kish_j >= 2/ρ²` at the weight held now |
| X2-6c | `cluster/kmeans.rs:484`, `:1161` | `FAR_ROWS = 3` | R | the far rows are a component | their own spread within the far cut at their weight |
| X2-6d | `cluster/kmeans.rs:670`, `:1281` | `BUF_CAP = 1000` | R | `k` distinct rows will not come | hold the distinct rows only and wait with a reason |
| X2-6e | `cluster/summary.rs:395` | `START_ROWS = 5` | R | a robust start for the reference | the median's own interval within a share of the spread |
| X2-7a | `huber_refit.rs:134-141`; `_spec.py:4519` | `bin_refit_rows = max(500, 30 · bins)` | R | each bin's M-location is determined | per bin, the location's SE under a share of the scale |
| X2-7b | `dependence.rs:89-97` | `5 · b_x · b_y` rows (Cochran) | R | the table can be read | the Miller-Madow bias against the estimate |
| X2-8 | `drift/adwin.rs:113-117`, `:470-480` | `grace_period = 10`, `min_window_length = 5` | R | the plug-in variance is usable | the empirical Bernstein bound, valid at every `n` |
| X2-9a | `_check.py:112`, `:865` | `KISH_PER_COEF = 10` | R | the VIF is told from noise | the exact `F` of `R_j²` |
| X2-9b | `eval.py:796` and seven more; `_eval_classification.py:357` | `min_samples = 30` | R | the score means something | each score's standard error beside it |

### Read and classed as not a readiness count (no finding)

| where | the number | class | why |
|---|---|---|---|
| `garch.rs:231`, `:237-251`; `dcc.rs:144-153` | `MIN_START_ROWS = 1`; first try at `max(64, next_pow2(8 n_free))`, doubling | C | only places the tries; the LR test, the decrement and the SE gate decide (M3, M4 agree) |
| `garch/fit.rs:25-26`; `garch.rs:253` | backcast 75 rows; FIGARCH truncation 1,000 | S | `arch`'s definitions of the pre-sample and the lag polynomial |
| `sarima/est.rs:129-133`, `:1106` | `MAX_SE = 0.1`, `RETRY_GROWTH = 1.5`, `kish > floor` | L, C, S | a precision, a schedule, and more rows than parameters |
| `dist_fit/fit4.rs:78` and siblings | `START_SE = 0.25` | L | a precision (M5) |
| `kalman.rs:868` | `PRIOR_ROWS = 3` | R, dead | reached only by a state saved before `noise_units`; no spec builds it (M1; confirmed at `:1274`, `:3225`) |
| `sgd.rs:661-680` | `AWAKE_ROWS = 100`, `PROBE_ROWS = 8`, `REST_WEIGHT = 108` | C | when the rate gate rests and probes: a cost cadence, not a start (read, not measured) |
| `breaks.rs:1404` | `fresh_rows < 2k` | S | the difference's variance is singular below it; a necessary rank, with the Kish and pivot tests after |
| `calibration.rs:281`; `specification.rs:455`; `marginal.rs:1427`, `:1596`; `corrchange.rs:1896`; `audit.rs:552-656`; `python/rheon/corr.py:1507`, `:1640`, `:1892` | `n <= 2`, `n <= 4`, `n > 2`, `n > 3` | S | where the statistic's own degrees of freedom begin |
| `spec.rs:3384-3480` | default `min_weight` 1 (`bocpd`, `holt`), 0 (29 kinds) | S | a definition's first row, or the model's own condition is the gate |
| `psquared.rs:178` | five first values | S | P² has five markers |
| `rcov.rs:459-464`; `model_cfgs.rs:1511`, `:1518` | `θ n^0.6`, `θ sqrt(n)`, `jitter = 2`, `iv_stride = 20` | S | bandwidths of the estimator |
| `spec/anomaly.rs:100-102`, `:130-131`; `rcf.rs:745`; `hst.rs:298` | `window_rows = 250`, `tree_size = 256`, the shingle | S | the models' windows; null until the first is full is the definition |
| `drift/kswin.rs:65`; `spec/drift.rs:137-142` | `window_size = 100`, `stat_size = 30` | S | the two samples of an exact test |
| `spec_ext.rs:19`; `spec/diagnostics.rs:444`, `:1025` | ARCH LM and Ljung-Box lags 10; `NW_LAG_CAP = 64` | S | lag orders; a cost cap with a notice |
| `model_cfgs.rs:860`, `:1044` | `bocpd` hazard 250 rows, `max_run = 10,000` | S | a prior and a memory bound (M16-1 for the bound). The hazard is in rows on a clock column too, as M18-9's window was: worth a clock form, not a 552 item |
| `python/rheon/_spec_regimes.py:166`; `cluster/micro.rs` `beta_mu = 3` | `hmm` `prior_rows`, DenStream's core weight | S | prior strength; the density that defines a cluster |
| `conformal_variants.rs:57` | `MIN_CONFORMAL_P_WINDOW_ROWS = 10` | S | the least window the default rule yields (M18-9 owns the rule) |
| `lib.rs:1173`; `spec.rs:1029`; `stream/build.rs:720` | solve share `ln 2 / 50`; "every 100 learned rows" | C | schedules |
| `stream.rs:967` | `NOTICE_SETTLED = 0.95` | L | a share of steady state, bounded, not a count |
| `health_ks.rs:33` | `EXACT_PRODUCT_LIMIT = 250,000` | S | cost switch (M18-16) |
| `huber_refit.rs:81`; `robust.rs:1820`; `glm.rs:235`, `:1508`; `kmeans.rs:1430-1434`; `qp.rs:693`; `special/*` | pass and halving caps | I | each judged by a convergence test and counted in `solve_failures`, except the redescending refit's warm stage of `REFIT_PASSES / 2` passes (`robust.rs:1820`), which stops at its cap uncounted (M19's pointer: count it) |
| `ewcov/held.rs:7`; `ewm_moments.rs:256`; `bocpd/held.rs:118`; `bank.rs:455`; `windows/plain.rs:65-71` | 64, 16, 64, 4,096, 1,024 | S | buffers and parallel cuts, bit-identical on either side (P1a, P5) |
| `rheon-polars/src/formula.rs:278`, `:938`, `:1893`, `:2350`; `python/rheon/polars/ops.py` | `min_samples` 0, 1, 2 | S | Polars' parameter and defaults (P1a, P1b, P2) |
| `python/rheon/polars/_gbdt.py:686` | `sample_rows = 200,000` | S | the sample bin edges are built from, LightGBM's default |
| `hoeffding_tree_regressor.rs` (`min_child_weight = 5`, `min_branch_fraction = 0.01`, `max_share_to_split = 0.99`) | shares and a child's weight | R | M20-3, M20-5 subsume them; no separate finding |

No trimming fraction (a sup-Wald's 15%, a trimmed mean) exists in the code: the break tests are twin fits and CUSUMs,
and the only shares are `kmeans`' `FAR_SHARE`/`dead_frac` and the trees' two above.

## The X2 pointers, each answered

- M6 (`huber_refit_rows`): M19-8 filed it; X2-7a is its `marginal` sibling. The tracker's note on M6-3 stands: the
  warm-up's 22 goes by M6-9's condition.
- M9 (the default `min_weight` of `k_total`; the gate passing an interpolating fit at any ridge above 0): X2-3 and
  X2-2. Confirmed by reading and by the replica: with a ridge, `edf < n`, so the gate opens on the first solve.
- M10 (M10-7; `sandwich.rs:571`'s `folded >= p`): M10-7 is X2-3's bounded case and takes X2-2's statistic through
  M10's projection bound; `folded >= p` is a necessary rank read before the pivot test, class S.
- M13-13, M16-6, M17-9: filed; in the table. P7-8 settles M17-9 and adds the level.
- M19 (`kmeans`' 500 and `BUF_CAP`; the redescending warm stage): X2-6a, X2-6d; the warm stage is an uncounted
  iteration cap, in the table.
- P3 (`min_weight` 3, 1, `k + 1`, `k + fit_intercept`; `conformal_p_window_rows`; `NW_LAG_CAP`): X2-3; M18-9; class S.
- P4a (`kmeans` `max(k, 500)`, `hmm` `max(k, 1000)`): X2-6a and M2-7, one fix.

## Checked and found sound

- `garch`, `dcc`: no row count gates a start; the first try's 64 is a schedule (as M3 and M4 found).
- `sarima`, `gmm`, `dist_fit`: starts wait on Kish's count against the parameters, standard errors and a decrement.
- `pca` (eigengap at Kish's rows), `tdigest`/`ddsketch` (`level_identified`), `isotonic`, `krls`, the trees'
  `out_of_bounds`: each withholds by its own condition; `default_min_periods` says so kind by kind.
- `ewm_moments`, `realized`, `power_variation`, `spectral`, `seqtest`: defined from the first row their sums are;
  no count.
- `rheon-polars` windows, formula, bars, refresh, bank, checkpoint, runner; `rheon-bank`, `rheon-py`, `rheon-cli`:
  no readiness count; the numbers are buffers, parallel cuts and Polars' `min_samples`.
- `python/rheon` builders: every `*_rows` keyword defaults to `None` and resolves in Rust (traced: `warm_rows`,
  `bin_warm_rows`, `margin_warm_rows`, `refit_rows`, `huber_refit_rows`, `quantile_refit_rows`, `bin_refit_rows`,
  `monitor_rows`, `conformal_p_window_rows`, `prior_rows`); the Python-only numbers are `_check.py`'s and
  `rp.eval`'s (P7-8, X2-9) and the tree warning (M20-17).
- The `ReadinessWarning` for a `min_weight` the decay cannot reach exists and fires once the stream settles; it is a
  notice after the fact, which is why X2-3 asks for the refusal at the build.
