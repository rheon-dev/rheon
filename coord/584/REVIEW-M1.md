# REVIEW M1: kalman (state space, forms, horizons, innovation diagnostics, smoother, EKF/UKF)

Code read at 3d174eac1: `crates/rheon-core/src/kalman.rs` and every file under `kalman/` (source in full; tests by
name, with the ones a finding rests on read in full), `rheon-polars`' `spec/kalman.rs`, `spec/smooth.rs`,
`spec/horizons.rs`, `bank/smoothed.rs` and the stream's smoother call sites, `python/rheon/_spec_kalman.py`, the
Python tests' data and oracles, the state fixtures' case list, `docs/records/NONLINEAR-FILTERS-DESIGN.md`, the
MODELS/OUTPUTS rows. No build was run. Each number below comes from a short numpy re-implementation of the
recursion as coded, kept in `.claude/coord/584/M1-evidence/` (run with `uv run --no-sync python -I <file>`); none
was run through the crate itself, so a fix worker should re-derive each on the build first.

## Verdict

The linear filter's recursion, the two covariance forms, the anchor and re-map, the forecasts at horizons and the
fixed-lag smoother are sound: I re-derived each update (Carlson, the Givens rank-one update, the coupled transition,
the diffuse step and its factor form, the RTS step with `A = P Fᵀ` carried through the filter's own maps, the
arrowhead noise) and found no error in them, and they are held to third-party oracles. The part's defects are in
what was added around that core. The nonlinear filters take one unguarded linearized step from a start of 0 (or 1),
which is right only for targets near 1: on realistic counts and amounts they run to the clip for hundreds of rows,
and the inverse and power links die for the life of the stream, silently; every nonlinear test's data has a mean
near 1, so no test sees it. The noise estimate `σ²` that scales `se_coef`, `pred_var`, the forecasts' variances and
the new `loglik` and `mahal` is not the model's noise: it is too large by the mean leverage and wrong by the mean
weight under a weight column, and the two new fields have no value oracle where the noise is learned. `coef_prior`
puts the intercept in the wrong coordinates under `standardize` wherever the intercept's prior is proper (with
`obs_var`, and every nonlinear filter at its default). The rest are smaller: a weight column's scale moves
`coef_half_life`'s meaning, one serde skip breaks the crate's encoding rule, and four test gaps.

Counts: BUG 4, PRINCIPLE 4, TEST 4, DOC 1, USER 0.

## Findings

### M1-1 BUG (high): the EKF/UKF update has no guard, and its start is right only for targets near 1

`kalman/nonlinear.rs:1039-1065` (`ekf_gain`), `:1648-1667` and `:1617-1639` (the step applied whole),
`:1358-1365` (a row whose mean is undefined at `z'b` "observes nothing"), `kalman/innovation.rs:71-77` (the
intercept starts at 0, or 1 under the inverse and power links); `rheon-polars/src/stream/any_model.rs:636` (the
only kalman wait reported is `sizing()`).

What is wrong. The update is one Gauss-Newton step from the prior mean, `b += (m/s) P z (y − μ̃)`, taken in full
whatever it does to `η`. From `η = 0` and `p0 = 1` the first step for a log link is `0.5 (y − 1)` in `η`: linear in
`y` where the answer is `ln y`. Under the inverse and power links a step that lands on `η ≤ 0` leaves a state at
which no later row has a mean, so `y_ok` is `None` on every later row: the filter learns nothing again, ever. Neither
`q` nor `revert_half_life` brings it back (the reversion shrinks a negative intercept toward 0 from below). The UKF
falls back to the same EKF step when a sigma point crosses 0, which it does on the first row (`1 − √3·√p0 < 0`).

Failure scenarios (`M1-evidence/ekf_sim.py`, intercept-only state, `p0 = 1`, the default start):
- `family="gamma", link="inverse"`, targets Gamma(shape 2) of mean 5: 884 of 1,000 streams are dead after the first
  rows (every prediction null from then on); mean 2: 397 of 1,000; mean 50: 1,000 of 1,000. Any first `y > 3`
  kills it: `b0 = 1 − 0.5 (y − 1) ≤ 0`. `withheld_reason` is null on those rows (`sizing()` is false, `P` is sized).
- `family="poisson"`, counts of mean 50: the row-1 prediction is 4.4e10; with `q = 0` it is still 1.4e8 at row
  20,000; with `q = 1e-4` the first prediction within a factor 2 of 50 is row 46. Mean 1,000: `η` goes to 500, the
  clip holds `μ = 1.07e13`, and the prediction is 1.07e13 for 497 rows at `q = 1e-4` and for good at `q = 0`.
- `family="gamma", link="log"`, mean 100, `q = 1e-4`: 1.07e13 until row 3,988.
The residual variance takes `1e26` from those rows.

The design record's guard list (§2, §3.4) covers the clip and "the row learns nothing, as `glm` does"; `glm`
recovers because it re-solves, a filter does not. Its study found the EKF "lost" on 15 of 600 streams and took that
as the EKF's nature.

First-principles answer. (a) The start: the linear filter already has the right idea, a diffuse intercept whose
first observation sets the level exactly. Its analogue through a link is the Laplace posterior of a flat prior on
the intercept given one observation: `η = g(y)` at the slopes' prior (with `y` moved inside the link's domain, a
zero count or a 0/1 outcome being the cases to state), variance `R / m²`. (b) The update: every offered observation
reads `β` only through `η = z'β`, so the row's posterior mode lies along `P z` and is a one-dimensional problem,
`min_δ δ²/(2 z'Pz) − ℓ(y; η̃ + δ)`: iterate the scalar Newton step to its decrement (the iterated EKF; `O(1)` an
iteration after `P z`), with a line search that never leaves the link's domain since the likelihood is `−∞` there.
That is the condition, not a row count, and it cannot produce `η ≤ 0`. (c) A row withheld because the mean is
undefined needs its own `withheld_reason`.

Fix. Start a nonlinear filter's intercept from the first observation through the link (the diffuse step's
analogue), replace the single step by the scalar iterated step with a domain-keeping line search judged by the
decrement, and give the undefined-mean row a reason; then M1-5's tests.

### M1-2 BUG (high): `σ²` is not the model's noise, so `mahal`, `loglik`, `se_coef`, `pred_var` and the forecast variances are miscalibrated

`kalman.rs:3384-3394` (the estimate: `Σ w e² / Σ w` of the out-of-sample residuals), `kalman/innovation.rs:195-221`
(`S_abs = σ² (z'Pz + 1/w)`), `kalman/horizons.rs:64-91` (`variance_of`), `kalman.rs:2474-2489`
(`own_noise_ratio`, `se_coef` and the smoothed variances), `kalman.rs:1528-1541` (an explicit `q` is read over it,
the one place it reaches the gain); the same update at `nonlinear.rs:1670-1681` and `:1918-1928`.

What is wrong, in two parts.
1. Under the model the innovation is `e ~ N(0, σ² (z'P⁻z + 1/w))`. The estimate averages `e²`, so it reads
   `σ² (1 + w z'P⁻z)` averaged: too large by the mean leverage. The module doc knows it ("counts that error twice,
   0.96 at `coef_half_life` 50") but the size grows with `k / coef_half_life`. Measured under the model's own
   truth, a walk at the implied rate (`sig2_bias.py`): `σ̂²/σ²` = 1.16 at `k = 10, h = 50`; 1.28 at `k = 20, h = 50`;
   1.85 at `k = 20, h = 20`; 1.88 at `k = 50, h = 50`. The mean of `e² / pred_var`, 1 where calibrated, is 0.875,
   0.765, 0.525 and 0.528: at 20 coefficients and a half-life of 20 the predictive variance is 1.9 times too large.
2. Under a weight column no reading of a weight makes the pair consistent. The gain reads a weight as a precision
   (`s = z'Pz + 1/w`); the estimate `Σ w e² / Σ w` reads `σ²/w̄` of such data. Measured (`sig2_weights.py`, `k = 3`,
   no drift): every weight 4, mean `mahal²` = 4.01 and coefficient MSE over `se_coef²` = 3.4; weights 1 or 100, half
   each, mean `mahal²` = 50.7 and MSE/`se²` = 64; weights uniform on 0.3 to 3 (the distribution
   `tests/test_kalman_extras.py`'s `hetero_weights` draws), mean `mahal²` = 1.65. Read as replication counts (every
   row's noise the same), the estimate is right and `S` is wrong by the same factors.

First-principles answer. The module doc cites West and Harrison §4.5 for "the noise is a scale"; the same section
gives the scale's estimate: the mean of `e² / (z'P⁻z + 1/w)`, the squared standardized innovation, one draw of
`σ² χ²₁` a row whatever its weight. It is unbiased for the unit-weight noise under any weights, and it makes
`pred_var = σ̂² s` calibrated by construction whether or not the truth walks. Measured: mean `mahal²` 1.00 to 1.01
in every weight case above, `σ̂²` 0.975 to 1.044 under the model over the six `(k, h)` run (1.06 to 1.88 as
coded), MSE/`se²` 0.86 to 1.25 under precision weights. On a truth that does not move it reads below `σ²` (0.65 at `k = 20, h = 20`), which is what
offsets `P`'s documented overstatement there.

Fix. Learn `σ²_j` as the EW mean of `e_j² / s_j` (`s_j` the row's `z'P⁻z + 1/w`, already in hand), a row counting
once; `share_p` and the explicit-`q` path read it unchanged. It moves `se_coef`, `pred_var`, `forecast_var_*`,
`smoothed_se_coef`, `loglik_*`, `mahal_*` and any fit under an explicit `q`, well past 5 ulps, and a saved `σ²`
would continue under a new meaning: an output move and a continuation question to settle as `noise_units` was (a
configuration flag a spec sets and an old state lacks).

### M1-3 BUG (medium): `coef_prior`'s intercept is placed in the centred coordinates as if they were the caller's

`kalman/innovation.rs:63-69` (`initial_beta`: standardized, `b[0] = prior[0]`), `:137-172`
(`seed_standardized_slot_prior`: `b_i = prior_i s^a_i`, `b_0` unmoved unless another target had moved the anchor),
`kalman.rs:2145-2183` and `nonlinear.rs:1107-1143` (the callers). Reached wherever the intercept's prior is proper
under `standardize`: the linear filter with `obs_var`, and every nonlinear filter at the default `standardize=True`.

What is wrong. Under `standardize` `b_0` is the level at the features' means, and the caller's intercept is
`c_0 = b_0 − Σ c_i m_i`. The prior is documented "in the original feature units", so the centred intercept it
implies is `prior_0 + Σ prior_i m_i`. The code starts `b_0` at `prior_0`, lets the first rows (slopes unsized) teach
it as an intercept-only model, then seeds the slopes and leaves `b_0` alone: the reported intercept jumps by
`−Σ prior_i m_i` on the row the slopes are sized, and the prior the filter holds is not the one given.

Failure scenario (`prior_std.py`): `y = 2x + N(0, 0.1²)`, `x ~ N(10, 1)`, `coef_prior=[[0, 2]]` (the truth),
`obs_var=0.01`, `p0=0.01`. `standardize=False` predicts within 0.04 from row 1. `standardize=True` is 17.2 off at
row 1, 14.6 at row 3, 9.4 at row 100 and 1.5 at row 1,000. For a Poisson filter at the default `standardize`, a
feature of mean `m` with prior slope `c` starts `μ` off by the factor `e^(c m)`. The diffuse linear default is
unaffected (its intercept reads no prior), which is the only standardized case the tests run
(`tests/test_kalman_extras.py:320`, `kalman/tests/extras.rs:206`; both `obs_var=None`, and both priors' intercept 0).

First-principles answer. A prior mean is a function `x ↦ c_0 + Σ c_i x_i`; a change of coordinates must not move
it. While slot `i` is unsized its prior slope is a known offset, so the row's index is `b_0 + Σ_unsized c_i x_i`
(raw `x`); on the row slot `i` is sized at the anchor `m^a_i`, `b_i = c_i s^a_i` and `b_0 += c_i m^a_i`. Then
`coefficients()` reads `[prior_0, prior_i]` before any row and the prediction is the prior's from the first row.
With a proper prior and a `coef_prior` the first row's prediction is also defined, where `predicts()` withholds it
for `wj == 0`.

Fix. Carry unsized slopes' prior as an offset and move it into `b_0` at sizing (in `step`, `predict` and
`score_innovations_as` alike); add the standardized `obs_var` and nonlinear cases, features of mean far from 0,
against the unstandardized filter with the same prior.

### M1-4 PRINCIPLE (medium): `coef_half_life` is a half-life on the clock only at unit weight

`kalman.rs:1500-1515` (`q_into`: `(ln 2 / h)²` per unit of noise), `:3332-3333` (`s = z'Pz + 1/w`).

What is wrong. The derivation matches EW-RLS's gain at one unit of information a row. At a constant weight `w` the
steady state is `p² w / (1 + p w) = c²`, so the gain is about `c √w`: the memory is `h / √w`. Measured
(`weight_halflife.py`, `h = 50`, rows to half-learn a step): 51 at `w = 1`, 26 at `w = 4`, 6 at `w = 100`, 501 at
`w = 0.01`. EW-RLS, which the half-life is defined by, forgets at `2^(−1/h)` a row at every one of those. The
docstring promises the half-life "is the same whether rows come every unit or every hundredth, and whether the
target is seen on every row or one in ten", and says nothing of the weights' scale; a weight column of volumes or
inverse variances moves the memory by an order of magnitude with no notice. `p0` ("as uncertain as one
observation") has the same dependence.

First-principles answer. The matching, done at the information the rows carry, gives `Q = g² / (I (1 − g))` with
`I` the information of an observation: the drift is `(ln 2 · D / h)²` over the weight, not over 1. The filter keeps
each target's weight and count, so the scale is in hand.

Fix. Measure the derived process noise (and `p0`) against the noise at the stream's own weight scale, the EW mean
weight of the target's observed rows, so a weight column times a constant moves no prediction, as it moves none in
`ewridge` or `rls`; state the precision reading of a weight in the docstring. An output move under a weight column
whose mean is not 1; none without one.

### M1-5 TEST: every nonlinear test's target has a mean near 1

`tests/test_kalman_nonlinear.py:111-170` (`make_stream`: intercept 0.25, or 1.1 clipped to `η ∈ [0.4, 3]` under
the inverse and power links, "well-conditioned"), the 50-seed filterpy grid built on it,
`kalman/tests/nonlinear.rs:224` and `:670` (the dead state is reached by writing `beta` by hand), the four
nonlinear state fixtures. filterpy runs the same unguarded step, so agreement with it to 1e-12 cannot see M1-1.
Missing: counts of mean 50 and 1,000, Gamma amounts of mean 100, the inverse link at mean 5, each from the default
start, held to the exact posterior the file already builds (`_exact_grid_binomial`'s pattern, or statsmodels' GLM
fit on a static truth) and to "predicts a number on every row after the first". Both sides of the domain guard:
a step that would cross `η = 0` and one that stops short.

### M1-6 TEST: `loglik` and `mahal` have no value oracle where the noise is learned

`kalman/tests/extras.rs:273-365` checks, with `obs_var=None`, that `predict_with_weight` equals `step` and that
the values are finite; `tests/test_kalman_extras.py:218-281` and the 50-seed grid compare with filterpy only under
a fixed `obs_var`. So the default configuration's values are held to nothing. Missing: a calibration test under the
model (mean `mahal²` within its sampling error of 1, and the mean `loglik` against the Gaussian's at the true
`σ²`), at `k` of 10 and 20 and under the file's own `hetero_weights`. It fails today (M1-2: 1.65 under those
weights).

### M1-7 TEST: no frozen `kalman` state with `forecast_spans`, and the compact tripwire runs no smoother

`crates/rheon-core/tests/state_fixtures.rs` (the kalman cases: `kalman`, `_gap`, `_noise_units`, `_output_only`,
`_square_root`, `_smooth*`, `_ekf_*`, `_ukf_*`, `_prior_loglik_mahal`): none sets `horizons`, and the bank's
fixtures set `forecast_spans` only on `holt`. Rule 5 asks a fixture for every form a layout takes, and
`forecast_spans` is a written field of `KalmanCfg` whose presence moves the positions after it
(`nonlinear.rs:545-607`). `crates/rheon-core/tests/state_encoding.rs:495-530` round-trips kalman in both encodings
over `noise_units`, horizons, `obs`, the prior and the two emits, and never with a smoother (see M1-8). Add a
`kalman_horizons` fixture (and its decode check), and a smoother to the tripwire's grid.

### M1-8 BUG (low): the smoother's `next` skips in the middle of its struct

`kalman/smooth.rs:171-172` (`#[serde(default, skip_serializing_if = "Option::is_none")] next`, followed by
`clock`). `state_encoding.rs`'s header states the crate's rule: at most one field may skip and it must be last.
`next` is `None` at every save (`begin` takes it), so the compact form writes `[lag, se, rings, clock]` and the
derived reader takes `clock`'s float for `next: Option<ClockValue>`: a type error on load. Bank files are named, so
nothing shipped breaks; `rmp_serde::to_vec(&kalman_with_smoother.state())`, which the kalman tests use for every
other form, does not load. `next` is a hand-off within one call and never state: mark it `#[serde(skip)]` (no byte
of a named file moves, since it is never written), and M1-7's tripwire case holds it.

### M1-9 PRINCIPLE (low): the linear recursion is written three times and held equal by tests alone

`kalman.rs:3076-3449` (`step_as`), `kalman/innovation.rs:310-677` (`score_innovations_as`, "matching `step_as`
instruction-for-instruction" on copies: the noise, the basis, the arrowhead noise in both forms, the sizing and
seeding, the diffuse rules), and `kalman/nonlinear.rs:1375-1431`, `:1587-1602`, `:1736-1943` (the Gaussian
identity branches of the EKF/UKF path: the legacy sizing, the diffuse step, the shared `P`). `filter="ekf"` with a
Gaussian identity observation is the linear filter (the docstring: "agree with `"linear"` to rounding"), reached by
branches that exist for no other case, including a UKF prediction that differs from `z'b` by rounding and needs
the `pred_noise`/`same_noise` machinery to stay out-of-sample. A fourth edit to the step (M1-2 and M1-3 are two)
must be made in all three and is held only where a test happens to compare them.

First-principles answer. One recursion. `predict_with_weight` is the step's diagnostics on a state that does not
move: run `step_into` on a clone (`O(k²)` to copy, only on rows scored with `emit_loglik`/`emit_mahal` set) and
read its `Extra`, equal to the bit by construction. Route `filter != "linear"` with a Gaussian identity observation
to `step_as` (or refuse the pair: it offers nothing), and delete the Gaussian-identity branches of
`step_nonlinear`. No output moves for the linear filter; the EKF/UKF Gaussian-identity outputs move by rounding.

### M1-10 PRINCIPLE (low): the default covariance form goes on at a `p0` where its own docs measure it wrong

`kalman/forms.rs:18-26`, `_spec_kalman.py:116-123`, `docs/MODELS.md:1040-1047`: at `p0 = 1e12` the covariance form
is 6.7e-5 off in a coefficient, at `1e15` 1.3e-2, and against statsmodels' exact diffuse filter its predictions
are up to 0.78 off, where the square root agrees to 3.3e-13. The loss is `u · p0` against a posterior of order 1,
known from the spec before a row is read. A spec that asks for `p0` past where `u · p0` reaches the tolerance the
tests hold the filter to should be told at the call (a notice naming `covariance_form="square_root"`, or the form
chosen for it where no drift makes it `O(k³)`), not left to a paragraph of the docstring. No row count is involved.

### M1-11 PRINCIPLE (low): `smooth_lag` is a count of observations only

`spec/smooth.rs`, `kalman/smooth.rs`. PLAN 538's rule is that a lag takes a count or a span of the clock unless one
has no meaning; "the coefficients as known Δ later" has one, and is what a caller on an irregular clock wants. A
span holds as many slots as observations arrive in it, so it is checked as it runs against `max_state_bytes`
(`clock_span::HeldCap`), where the count is checked at the call. `docs/records/SPAN-INVENTORY.md`'s `kalman` row
(line 77) lists `coef_half_life` and `revert_half_life` only; at least file `smooth_lag` there with the reason it
is a count.

### M1-12 TEST: the forecasts' variance and coupled integral have no oracle in the default form

`tests/test_kalman_horizons.py:50-66` holds all three fields to filterpy and scipy's `quad` only at
`standardize=False` with `obs_var` and `q`. `kalman/tests/horizons.rs` holds, in the default form, that `predict`
reads what `step` writes, that the variance grows with the span, and the single-half-life integral unstandardized.
Nothing computes `forecast_var_*` independently under `standardize` (the arrowhead noise carried through
`T(Δ)`), under learned noise (`σ²_j (zᵀP(Δ)z + 1)`), or the mean and integral under per-slot reversion with the
coupling `g_i = c_i (φ_0 − φ_i)` (`horizons.rs:206-225`). Add the standardized case against the same filter run
unstandardized on features standardized at the anchor (the equivalence the module doc states), and the per-slot
integral against `quad` of the forecast's mean.

### M1-13 DOC: `kalman.rs`'s module doc states rule 9 as it was

`kalman.rs:150-172` ("a row that observes none, a null target or a weight of 0, only adds its `d` to it", "a row of
weight 0 inside a gap -- which must advance the clock and teach nothing (hard rule 9)") and `:290-298`
describe the core's zero-weight path, which since task 539 no bank row takes: the stream scores such a row with
`predict` and leaves every clock where it was, as `_spec_kalman.py:562-564` says. Say which is which: the model's
`step` at weight 0 (reached by a row with an unusable feature, and by direct callers) still adds its clock; a
zero-weight row of a stream never reaches it. Also `kalman.rs:2524-2532`: the doc comment of `a_number_or_none`
sits on `unobserved`, which leaves the first without one and the second with two.

## Checked and found sound

- Covariance update `take_the_row` and `matvec`: the symmetric rank-one downdate, each pair written once.
- Carlson's square-root update (`forms.rs:98-128`) against the recursion in the paper, its `r = 0` limit and the
  non-normal-product branch; `factor_add`'s Givens sweep keeps `C` upper triangular with `C Cᵀ + x xᵀ`.
- The diffuse intercept's exact step and its factor form (`C`'s row 0 `[√r, −f]`): the `κ → ∞` limit of the ordinary
  update, re-derived; the late target under `share_p` is the documented choice.
- The coupled transition in the anchor's coordinates (`g_i = c_i (φ_0 − φ_i)`), on `b`, on `P` (`transit_cov`) and
  on the factor; `Phi_aᵀ z` in `prior_quad`.
- The arrowhead process noise and prior carried into the anchor (`M⁻ᵀ Q M⁻¹`), in `add_process_noise`,
  `covariance_now`, `add_slot_as`, `factor_noise`, `add_noise_to` and the horizons: one formula in each.
- `gap_noise`'s bounded form `((1 − 2^(−D/r))/θ)²` from `db = (u − θ b) dt`; the `GapFactors` cache keyed by bits.
- The re-map `b ← Mᵀb`, `P ← MᵀPM`, its refusal past 1024 and its finiteness check made before anything moves;
  the map kept between rows equals a fresh one after a load (chunk invariance, rule 3).
- Out-of-sample (rule 2): the prediction, the forecasts, `error_inflation`, `loglik` and `mahal` read pre-row
  state only; the row's own innovation never reaches `S_abs` (it is NaN until `σ²_j > 0`); a seeded prior reads no
  target.
- `n_eff` (rule 8) is the standardizer's weight before the row; each target's own weight is offered to the gate.
- Rule 9 at the bank: a zero-weight row never reaches `step`; `moments_gap` and rule 5's thirty-fifth exception
  re-derived (the floor `H = max(λW, min(W, w))` is a condition, not a count, and a NaN `had` falls to the floor).
- The fixed-lag smoother: the RTS step, `K = P_n − A Gᵀ`, slots unsized in `P⁻` as zero columns, the three breaks
  (sized again, re-map refused, Cholesky fails), the anchor captured before the row's re-map, `min_weight` and
  unseen-target marks, emission after `L` complete slots; nothing is fed back.
- State bounds (537): `b`, `P`, anchor, clocks and at most three basis rows by shape; the ring by `smooth_lag`,
  checked at the call against `max_state_bytes` (`Kalman::smoother_bytes`), 64 MiB ceiling.
- Fixed row counts (552): `PRIOR_ROWS = 3` is reached only by a state saved before `noise_units` (no bank spec
  builds it); a slope waits on its scale being usable and `predicts` on the prior being sized, both conditions.
- EKF and UKF arithmetic as designed: Jacobians per link, the 3-point Gauss-Hermite rule and its exact
  cross-covariance `P z · Cov(η, μ)/s²`, Merwe's weights with unsized slots folded into the centre, `P ← P − s K Kᵀ`.
- `KalmanCfg`'s and `Kalman`'s trailing-field serializers (each later field forces the earlier ones);
  `KalmanV4`'s shape checks on load.
- Spec layer: every refusal of `spec/kalman.rs` matches `KalmanObs::validate`; the smoother's and horizons' checks.
- Names: `half_life`-style parameters as Polars'; `mahal` is a distance here as in `ew_cov`; docstrings state the
  updates and cite no plan, task or record.
- CHANGELOG, MODELS.md and OUTPUTS.md carry rows for the forms, horizons, smoother, nonlinear filters, prior and
  innovation fields.

Not checked (other parts'): whether a loaded kalman's smoother lag and covariance form are held to the spec's on
load (`Smoother::is_valid` accepts any lag of at least 1; P5), `row_gram_leverage_into`'s use by the influence
diagnostics beyond its algebra (M10), the stream's label hand-off under `embargo` (P4).
