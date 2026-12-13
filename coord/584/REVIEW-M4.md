# REVIEW M4: `dcc`, `realized`, `power_variation`

Code read at `rheon/main` 3d174eac1, every line of `crates/rheon-core/src/dcc.rs`, `dcc/{fit,mat,region,rows,tests}.rs`,
`realized.rs`, `realized/{series,paper,series_tests,tests,window_tests}.rs`, `power_variation.rs`,
`power_variation/{series,paper,series_tests}.rs` (its `tests.rs` read for coverage, the helpers and the first four tests
line by line); the wiring (`stream/model_cfgs.rs`, `spec/models.rs`, `stream/any_model.rs`, `bank/fields.rs`,
`clock_span.rs`); the three builders (`python/rheon/_spec_{dcc,realized,power_variation}.py`);
`tests/test_second_opinion_dcc.py`; the MODELS / OUTPUTS rows, the CHANGELOG entries, `budgets.toml` and the bench cases.
No build was run. Numbers marked *replica* come from small Python re-implementations of the Rust formulas (numpy/scipy, in
the session scratchpad), not from the Rust build.

## Verdict

The arithmetic of all three models is sound and well held: I re-derived DCC's score, expected information, sensitivity
recursion, admissible set and projection, the realized measures and their constants, the window take-backs of both
realized models and the kernel sums, and found no error in a recursion, no out-of-sample leak, no unguarded 0/0 and no
unbounded state. The weak parts are statistical, not numerical. Lee and Mykland's flag is read against the paper's
asymptotic threshold from the second return on, so a jump-free stream of 400 returns is flagged with probability 0.23 where
the docs promise a test at 1% (and one session in five under `session_gap="reset"`). DCC's start carries the `1 − P` Wald
gate that M3 found in `garch`, here against the code's own comment that `1 − P` does not set the scale in DCC: it withholds
fits with a likelihood ratio in the hundreds as `not_identified` when a correlation level shift puts the optimum near the
face. The docs tell the reader to divide a centered kernel sum by `n_kish` for the long-run variance, which is half the
right number under any decay. The default (`adaptive_start`) path of `dcc` has one Rust test and no fixture, and the gate
it runs differs from the one an explicit `warm_rows=64` runs. `dcc.rs`'s own module doc still describes the 500-row start.

## Findings

### M4-1 BUG: `lm_jump` is tested against the asymptotic threshold while few products stand behind `σ_i`
`crates/rheon-core/src/realized/series.rs:165-179` (the flag), `:422-430` (`σ_i²`), `realized.rs:221-226`,
`python/rheon/_spec_realized.py:89` ("It is no warm-up"), test `realized/window_tests.rs:312-315`.

What is wrong. `L_i = r_i/σ_i` is compared with the Gumbel threshold `C_n + S_n β*`, which is derived for a known `σ`.
`σ_i²` is the mean of `m` products, with relative variance `(π²/4 + π − 3)/m = 2.61/m`; at small `m` the ratio is far
heavier-tailed than a normal. The flag is emitted from `m = 1` (the third return), `min_weight` defaults to 0 for
`realized`, and `lm_window_rows` is accepted from 3 (one product). Nothing withholds or corrects.

Failure (replica, 200,000 jump-free streams of iid normal returns, the default spec: no `lm_window_rows`,
`half_life="inf"`, `lm_alpha=0.01`):
- the third return is flagged on 7.1% of streams, the fourth on 5.3%, the tenth on 0.55%; the nominal per-row rate there
  is 2e-6 to 1.3e-4;
- a stream of 400 returns has at least one flag with probability 0.227, against the 0.01 the docstring states; counting
  only rows from the 10th on, 0.064; from the 30th, 0.028; from the 100th, 0.011;
- steady state with `lm_window_rows = K` (400,000 draws, `n = 390`): per-row flag rate 0.081 at `K = 3`, 0.024 at 5,
  0.0034 at 10, 2.3e-4 at 30, 5e-5 at the paper's 78, against a nominal 1.3e-5. `K = 10` flags about three quiet days in
  four.
The same happens each time a window empties and at the start of every session under `session_gap="reset"`, which the
docs recommend for a day at a time. `the_flag_is_the_papers_test_on_either_side_of_its_critical_value` counts quiet flags
only from row 200 with `K = 200`, so it cannot see it.

First principles. This is the "no row counts" rule's own case: the statistic must be valid at the rows in hand, by its
own finite-sample uncertainty, not by a `min_weight` the user tunes. `σ_i²` is a mean of `m_eff` products, so by
Satterthwaite it is a scaled χ² of `ν = 2 m_eff / (π²/4 + π − 3)` degrees of freedom and `c L_i` is Student-t of `ν`.
Reading the per-row critical value from `t_ν` at the per-row level the Gumbel threshold implies (`p_n = 2 Φ̄(c (C_n + S_n
β*))`) gave, on the same simulation, a stream-wide rate of 0.012 and per-row rates at `K = 30, 78, 270` equal to the
nominal 1e-5; it tends to the paper's test as `m` grows.

Fix. In `lm_jump`, take the critical value from Student-t at `ν = 2 m_eff / 2.609`, `m_eff` Kish's count of the products
behind `σ_i` (the ring's `w_hi`, or `p²/Σw²` of the sums, which needs one more sum), and state it in the docstring; add a
null-size test from the first rows (both a short `K` and the default). `lm` itself is unchanged; its "reads as a z-score"
sentence needs the same caveat.

### M4-2 BUG: DCC's start withholds an identified fit near the stationarity face, and names it `not_identified`
`crates/rheon-core/src/dcc/fit.rs:184-203` (cuts), `:227-237` (gates), `:311-319` (`intercept_rel_se`),
`dcc.rs:884-891`.

What is wrong. Both gates require `SE(P)/(1 − P) ≤ 2`, `P = a + b + δ g`. The set already holds `P ≤ 1 − 10⁻⁴`, and
`fit.rs:199-200` says itself that "because `Q̄` is targeted separately, `1 − P` does not control the long-run scale as `ω`
does in free GARCH". So the gate tests the rows against a bound the projection enforces at every step, and it protects
nothing the report depends on. It is M3-2's defect in the second stage.

Failure (replica: two series, the batch quasi-likelihood with `Q̄` targeted, maximized by SLSQP, the gate's quantities by
the code's formulas; the correlation steps from 0.2 to 0.7 once, a level shift):
- shift at row 1,500, the try at 2,048 rows: `a + b = 0.99990`, LR 143 (cut 13.8), `SE(P)/(1 − P) = 9.6`: withheld;
- shift at row 3,000, the try at 4,096 rows: `a + b = 0.99990`, LR 346, ratio 4.1: withheld;
- a slow random walk in the correlation, 4,000 rows: `1 − P = 1.0e-4`, LR 1,273, ratio 2.4: withheld.
Three of fifteen tries over five seeds were stopped by this gate alone; in a first set of fifteen fits (shift at the
midpoint of 2,000, 4,000 and 8,000 rows, and the random walk) four were, with the largest parameter SE 0.001 to 0.004
against its cut of 0.152. Each costs a doubling (2,048 to 4,096 more rows
with every correlation null), reported as `not_identified` at a likelihood ratio ten to ninety times its cut. Once the
buffer is at its cap (8,184 rows for two series) a blocked try waits for a window that no longer holds the shift, which
then is a constant-correlation window and never starts. Interior truths are not affected: at `(0.04, 0.95)` to
`(0.01, 0.988)` the gate needs 35 to 570 rows (replica of the information at the truth).

First principles. An active or nearly active constraint has no Wald test; `projected_gain` already reads an optimum on a
face correctly ("an optimum on a bound is one", `fit.rs:21-24`, MODELS.md "including optima on a bound"), and the SE
gates contradict it. What the handoff to the recursive step needs is that the parameters are localized (the `max_se`
gate) and that there is feedback to step (`a + δ g > 0`).

Fix. Drop `intercept_rel_se` from both DCC gates (or evaluate it on the tangent space of the active constraints, as M3
proposes for `garch`); keep `max_se` and the feedback condition. Add a Rust test of a start whose optimum is on `P =
cap`, and a level-shift stream to the oracle tests.

### M4-3 DOC: the docs say to divide a centered kernel sum by `n_kish` for the HAC long-run variance; under a decay that is half of it
`python/rheon/_spec_power_variation.py:117-119` ("divide by `n_kish` for it"), `docs/MODELS.md:5292-5293` ("the HAC
long-run variance times `n`"), `crates/rheon-core/src/power_variation.rs:41-45, 63-66`.

What is wrong. A term is `Σ_j w_j [...]`, so at a constant long-run variance `V` it reads `W · V`, `W = Σ w` the
returns' weight. `n_kish = W²/Σw²`. They agree only at equal weights without a decay. At unit weights under a decay
`W = 1/(1 − λ)` and `n_kish = (1 + λ)/(1 − λ)`, so `term / n_kish = V/(1 + λ)`: half the long-run variance at any
half-life of more than a few rows. Under a window of weights from 0.1 to 1.9 the same division is off by `W/n_kish`.
This is the distinction the module already draws for `normalize` ("the factor is the weight, the period the sums are
of", after review W13 B1) and for `realized`'s `tq`; the `center` sentence was left on `n`.

Failure. `rp.spec.power_variation("m", targets=["r"], half_life=100, terms={"lrv": {"kernel": "bartlett", "bandwidth":
5, "center": True}})` on iid returns of variance `σ²`, then `lrv_r / n_kish_r` as the docstring says: `0.5017 σ²`.

First principles. The divisor of a weighted sum is its weight. The model does not report the target's weight: `weight_sum`
is every row's, equal to the target's only where the target is never null. So the right number cannot be formed from the
fields when a target has nulls.

Fix. Reword the three places to "divide by the returns' weight", and give the reader that weight: either a
`weight_<t>` field beside `n_kish_<t>`, or let `normalize` on a kernel term divide by `W` (today it is refused on kernel
terms, `stream/model_cfgs.rs:335-340`). The two-scale recipe in MODELS.md (`n̄_K = (n − K + 1)/K`) needs the same
sentence on which `n` it means. Add a decayed centered term against a weighted HAC in `tests/test_power_variation.py`.

### M4-4 PRINCIPLE: the start's gate depends on whether the caller spelled the default, and mixes three levels
`crates/rheon-polars/src/stream/model_cfgs.rs:842` (`adaptive_start: warm_rows.is_none() && warm_span.is_none()`),
`dcc.rs:187-191, 884-888`, `dcc/fit.rs:190-203`.

What is wrong. `rp.spec.dcc(...)` and `rp.spec.dcc(..., warm_rows=64)` buffer the same rows and then apply different
tests: the first the Bollerslev-Wooldridge gate (`max_se ≤ 0.076`, `SE(a + δg)/(a + δg) ≤ 0.608`), the second the Fisher
gate (`max_se ≤ 0.152`, no feedback test). A parameter that only sets where the first try happens also selects the
estimator's acceptance rule, which no reader of `warm_rows` would expect and the docstring states only in its Notes. The
cuts are at three unrelated levels: `α = 0.001` two-sided halved "for 4× information", a one-sided 95% Wald for
feedback, and the constant 2. M3 found the same in `garch`.

Failure. On Student-t(5) innovations the explicit-`warm_rows` gate uses expected information, which understates the
score's variance; the default path waits for the sandwich. The same data therefore starts at different rows, with
different first estimates, depending on whether `warm_rows` was typed. `explicit warm_rows and warm_span unchanged`
(CHANGELOG, PLAN 587) reads as a compatibility choice, not a statistical one.

First principles. Whether a fit is fit to step from is a property of the fit and its rows. If the sandwich gate is the
right one under heavy tails, it is right for every start; if the Fisher gate suffices, the adaptive one over-waits. One
gate, one stated level.

Fix. Remove `adaptive_start` from `DccCfg` (it is the last field and omitted when false, so the layout does not move)
and run one gate for every start, its cuts derived from one level; `warm_rows` then only places the first try. If the
two-tier rule is kept, state it in the `warm_rows` paragraph itself and test both tiers at their edges (M4-11).

### M4-5 PRINCIPLE: a start that is never identified costs 14 to 211 passes over its buffer every `bound` rows, for ever
`crates/rheon-core/src/dcc.rs:784-797, 941-948` (the cadence), `dcc/fit.rs:358-414` (grid, iterations, halvings).

What is wrong. At its cap the buffer is refitted from the grid once every `bound` rows, so each row is paid for once per
fit: the amortized cost a row is the number of passes a fit makes, each pass a row's factor and inverse (and, with the
gradient, `p` products more). The worst case by the constants is 9 (or 18) grid passes plus 100 iterations of up to 32
passes.

Measured (replica of the fit loop for two series, constant correlation 0.5, six seeds each at 512, 2,048 and 8,184
rows): 14 to 211 passes a try, median about 35; two of eighteen ran to the 100-iteration cap. A true DCC stream took 25
to 47. A running learned row is about one gradient pass. So a `dcc` on series with no correlation dynamics (unrelated
series, or any stream whose latest `bound` rows are quiet) costs roughly 10 to 100 times a running one, in one
synchronous block: for ten series (2,696 rows at the default cap, a row-likelihood near 2 µs by the CHANGELOG's own
5 µs a learned row) 0.2 to 1 s every 2,696 rows. `start()` also clones the buffer and copies `z` and the weights, three
times the buffer's bytes outside `max_state_bytes` while it runs.

First principles. Waiting on evidence must not cost more than having it. The wait's rule ("no count of tries ends it")
says nothing about what a try may cost.

Fix (no output of a started model moves). Start each later try from the last try's `θ` rather than the grid; stop the
iteration once the current point is sound, and before it where the likelihood gain still on offer (the Newton decrement)
cannot bring `2 (f − f₀)` to the cut. Consider spacing tries geometrically once the buffer is at its bound. Add the
`dcc` null-stream case to the benchmark: today both `dcc` budgets time only rows after a start.

### M4-6 PRINCIPLE (cost): a learned row factors and inverts `R` twice
`crates/rheon-core/src/dcc.rs:722-736` (`report`: `read`, `quad`), `:957-967` (`step_stage`: `read`, `quad` again on the
same `Q` and `z`).

`step_into` calls `report`, which runs `rows::read` (the `k × k` Cholesky, the full inverse, `k` logarithms) and `quad`,
then `learn` → `step_stage`, which runs both again on the same `Q` and the same `z` before `score_info`. Nothing between
the two touches `WORK`. The factor and inverse are about `4k³/3` of the roughly `(8/3 + p) k³` a learned row costs, so
the repeat is near a fifth of the stage's row at any `k` (`p = 3`), and about a tenth of `dcc_margins`' 26.3k
instructions a row. The second result is bit-identical to the first, so keeping the first (a flag in `Work` that
`report` sets and `step_stage` consumes, cleared where `report` returned early for `min_weight` or before the start)
moves no output. `report` alone (a `predict`) needs only the factor and `ln |R|`, not the inverse. This is the per-row
cost I would question behind the `dcc` and `dcc_margins` budgets.

### M4-7 PRINCIPLE: one margin with no GARCH effect silences every pair for good; the test's null is itself the estimate
`crates/rheon-core/src/dcc.rs:588-591, 685-689, 1110-1115`; `python/rheon/_spec_dcc.py` (no mention).

What is wrong. With `margins="garch"` (the default) a series whose start is `not_identified` reports no variance and no
`z`, so no row is usable to the stage and no correlation of any pair is ever reported. The same holds one level up: a
stage whose rows do not reject constant correlation reports nothing.

Failure. Ten daily return series, one of them homoskedastic over the sample (a pegged rate, a low-frequency macro
series, or simply monthly data, where GARCH effects are weak): `garch`'s likelihood-ratio test never passes for that
series, and all 45 correlations are null on every row, with `not_identified`. The docstring does not say that every
series must show a variance process.

First principles. A likelihood-ratio test that does not reject says the nested model is adequate; the nested model is
fully identified and already computed. For a margin it is a constant variance (the series' running mean square, which
`garch` holds as `mean_e2`); for the stage it is constant correlation, `R̄` from `Q̄`, which is `a = b = 0` in the same
recursion and inside the admissible set. Reporting the null's value keeps the "withhold what is not identified" rule for
the parameters while not discarding an estimate that is.

Fix. At least: let a margin that is `not_identified` standardize by its null (constant variance) so the stage can run,
and say so. For the stage, reporting `R̄` while `not_identified` changes the library's convention that a withheld row is
null, so that half is the coordinator's to weigh against the user's rule; the margin half does not touch that rule
(`var_<t>` can stay null). State the requirement in the docstring either way.

### M4-8 PRINCIPLE: `realized` and `power_variation` keep "the return before" across a session's edge and a capped gap
`crates/rheon-core/src/realized.rs` and `power_variation.rs` (no `clear_lags`); `docs/MODELS.md:5164-5166`,
`_spec_realized.py:51-54`, `_spec_power_variation.py:78-80` (documented as intended).

`rcov`, the HAC in `sandwich.rs`, `ar`, `vector_ar` and `spectral` drop their lag rings on the two events after which
"the row ℓ back" is no longer ℓ rows ago (EXTENDING.md, step 1). `realized` holds `a1`, `c1`, `c2` and Lee and Mykland's
ring, and `power_variation` its raw returns and `K`-step rings, and both keep them: the first product of a session
multiplies its first return by yesterday's last, a `K`-step return and every kernel lag up to `H` straddle the night,
and `σ_i` of the first rows is yesterday's close. Bipower variation's consistency rests on the two returns of a product
sharing a local volatility, and a kernel's lag-`h` product on being a lag-`h` autocovariance of the noise; neither holds
across the edge. The effect is one product in 390 for bipower at minute bars, and `H(H + 1)/2` products a session for a
kernel, so this is consistency more than size. Fix: implement `clear_lags` in both (drop the remembered returns and the
rings, keep every sum), which makes the papers' per-day sums (`Σ_{j≥2}` within the day) what a decay carries across
days; or state in MODELS.md why these two differ from `rcov`.

### M4-9 PRINCIPLE: the centered kernel's read cancels in plain doubles; "exactly" holds only near a zero mean
`crates/rheon-core/src/power_variation/series.rs:586-601`; `_spec_power_variation.py` ("exactly the sum about the mean
as it stands").

The six sums are compensated pairs, but `S − m̄ (A + B) + m̄² C` is formed from their rounded values. Replica (2,000 rows,
Bartlett `H = 5`, unit variance, the sums exact): relative error 2e-12 at mean/sd 1e2, 9e-8 at 1e4, 4e-4 at 1e6, 4% at
1e7, and 0 returned at 1e8. Returns have means near 0, so the realistic harm is small, but `center` exists for series
whose mean is not 0, and the tests read every kernel gap against `(2H + 1) Σ R²`, a scale that hides exactly this
(`power_variation/tests.rs:136-176`, on returns of mean 0). Fix: form the read in double-double from the pairs the state
already holds (`hi`, `lo`), and add a centered case at mean/sd 1e4 held to its own value.

### M4-10 TEST: `dcc` has no third-party oracle and no real data, though the R job already installs one
`tests/test_second_opinion_dcc.py:5-7`, `docs/MODELS.md` ("No Python library fits DCC"), `docs/records/HORIZONS.md:35-36,
56-58, 68`.

The oracle is the definition written by hand with scipy's optimizer, justified by "no library fits DCC". The repo's own
record says otherwise: R `rmgarch` (`dccfit`, `dccfilter` with `fixed.pars`, DCC and aDCC) is installed by the
`r-oracles` job, and `mvgarch` is listed for the dev group. `dccfilter` at fixed parameters is an exact oracle for the
recursion and `R_t` path (the given-parameters model), `dccfit` for the batch estimate the online one is held to. Every
`dcc` test stream is a simulated DCC at an interior truth (`P` from 0.95 to 0.99), so nothing exercises a fit near the
face (M4-2), a level shift, or a real return panel. Add `tests/r_oracle/test_dcc_rmgarch.py` (given parameters to the
rounding; the fit within its standard errors) and one public panel.

### M4-11 TEST: the default start and several thresholds are held on one side or not at all
- `adaptive_start = true` is what every default spec runs. It has one Rust test (one t(5) seed, `dcc/tests.rs:1188-1213`),
  no state fixture and no golden: every `DccCfg` in `cases/mod.rs`, `golden.rs` and the contract sets it false.
- `ADAPTIVE_PARAM_SE_CUT`, `ADAPTIVE_FEEDBACK_REL_SE_CUT` and `ADAPTIVE_INTERCEPT_REL_SE_CUT` are private to `fit.rs`;
  `each_cut_holds_on_both_sides` (`dcc/tests.rs:535-590`) tests `se_identified` only, so `adaptive_se_identified`'s three
  comparisons have no edge test.
- `n_kish > k` (`dcc.rs:845`) is tested only far below (`n_kish ≈ 1.0001`); nothing sits at `k` and just above it.
- `a_save_and_load_continues_to_the_bit` cuts at `[100, 499, 500, 1200, 2400, 2600]`, chosen for the 500-row start. With
  `warm_rows = 64` and doubling, 499 and 500 no longer straddle anything. Cut at the row the start fires and the one
  before it (read from `started()`), and add a cut in the ring phase (`head ≠ 0`, `dropped > 0`).
- `a_row_of_no_weight_or_a_missing_series_steps_nothing` feeds its two odd rows at `d_clock = 0` and compares `pred`
  only, so neither the decay such a row applies nor its effect on `weight_sum` is checked.
- `realized`: no test of the flag's size on jump-free streams from the first rows (M4-1); `power_variation`: no centered
  term on a non-zero mean (M4-9) and no weighted long-run variance against an oracle (M4-3).

### M4-12 DOC: `dcc`'s Rust docs and several reader-facing lines describe the start before PLAN 587
- `crates/rheon-core/src/dcc.rs:59-60` "(500 by default)" (it is `max(64, next_power_of_two(2k))`, doubling); `:92-94`
  "The GARCH margins buffer their own start first (2,000 rows by default)"; `:68-86` names the LR test, the information
  and soundness, and omits `n_kish > k`, the Fisher SE gate, the feedback and intercept conditions and the adaptive
  sandwich gate. `dcc/fit.rs:17-32` says "Two checks of the point it reached do"; there are four or five.
- `dcc.rs:326-331`: the refusal says "64 is the default", which is not the default for more than 32 series.
- `docs/MODELS.md:5091`: the example's comment "after the start of 500 rows".
- `CHANGELOG.md:886` "(500)" and `:909-910` "a start that fails waits for twice its rows, at most twice, then buffers
  afresh", in the entry that introduces `dcc` in this release; both were replaced before it shipped.
- `docs/MODELS.md` (the start): "The start first requires Kish effective sample size strictly above ... `k`" is said of
  every start and then again "for learned parameters"; the code applies it to learned parameters only (`dcc.rs:845`).
  First principles would hold `Q̄` to one condition whether or not `θ` is given, or say why given parameters need less.
- `dcc.rs:497, 535`, `_spec_dcc.py:155`: `weight_sum` is "the weight the model has learned", but a row with a null
  series adds its weight and learns nothing with `margins="none"` (`dcc.rs:1109`). `realized` words the same field
  "every row's weight"; use that.
- "No Python library fits DCC" (MODELS.md Notes, CHANGELOG:900) against HORIZONS.md's `mvgarch`; see M4-10.

## Checked and found sound

- DCC recursion, `R` from `Q`, the row's quasi-likelihood, score `½ (uᵀ∂R u − tr(R⁻¹∂R))`, expected information
  `½ tr(R⁻¹∂R_i R⁻¹∂R_j)`, `∂R` from `∂Q`, and the `∂Q` recursions (old `Q` read before it is overwritten): re-derived.
- The admissible set: `(1 − a − b) Q̄ − g N̄ ⪰ 0 ⇔ a + b + δ g ≤ 1`, `δ` by Cholesky and Jacobi; `inside` uses the cap,
  so the true intercept is at least `10⁻⁴ Q̄`; targets are updated before the set is checked and before `Q` advances.
- The projection: enumeration of faces gives the minimum of a convex quadratic over the polyhedron; the final clamp and
  rescale keep the point inside; a singular metric falls back to the Euclidean one.
- The recursive step: `W ← λW + w`, `r = w/W`, `H` a weighted mean, `θ ← Proj_H(θ + r H⁻¹ g)`; the start's replay builds
  the same `H`; weights decayed to the last row agree with the running recursion (`big_w = Σ ŵ`).
- Kish scaling of the gain, the LR statistic and the sandwich (`scale = Σw/Σw²`); the cuts `13.8155`, `16.2662`,
  `0.15195`, `1/1.64485` by scipy.
- Out of sample (rule 2): `report` reads the stage and the margins' pre-update variances; `predict_with` is the step's
  report. Rule 8: `n_eff` before the row and its decay. Rule 9: no division by a zero weight in the start or the step; a
  zero-weight first row leaves the targets at 0.
- The ring at the bound (oldest out, replay in order), `bound()`, the atomic cap checks before `place`, the margins and
  `w_sum` move; `HeldCap` used for all three models, never a check of their own.
- State (rule 5, 537): `has_shape` on restore; `adaptive_start` is the cfg's last field, so omitting it leaves the
  positional layout readable; fixtures exist for the buffer, started, withheld, bound (ring), given, margins and span
  forms. The buffer is bounded by `max_state_bytes`; the stage's fixed bytes are checked at the call.
- `realized`: RV, BV, TV, TQ, the ratio test with `ϑ = π²/4 + π − 5`, Lee and Mykland's `L`, `C_n`, `S_n`, `β*`; the
  constants against Γ; Kish's `n` in `√n` and the weight `W` in `TQ` (so `TQ/BV² = 1` at constant volatility); the window's
  `links` logic through every order of entries leaving and arriving, with a target absent; sums zeroed when a ring
  empties; the take-back and re-sum rules; terms and sums held at the largest double; no NaN stored (0/0 only in reads).
- `power_variation`: multipower and kernel definitions against the papers (realized kernel, flat-top, Newey-West, the
  subsampled `[Y, Y]^(K)`), `μ_p` and its recursion, ring depths `(m − 1)K + 1` and `HK + 1`, the `back` index of each
  term's oldest return, credits and their indices, the centered expansion `S − m̄(A + B) + m̄²C` algebraically,
  `product_past_range`, `normalize` with `W`.
- Fixed row counts (552) in the part: `DCC_WARM_ROWS = 64` only places the first try; the iteration and sweep caps
  decide nothing (`sound` does); `lm_window_rows ≥ 3` is the definition's floor but is not a validity condition (M4-1).
- No `unsafe`, `f64` throughout, `libm` for `ln`, `cbrt`, `pow`, `cos`; thread-local scratch carries nothing from row
  to row, so chunking cannot show (rule 3).
- Python builders: keys absent when default, refusals worded with the remedy, no plan or record reference in the three
  docstrings, the MODELS / OUTPUTS rows or the error messages I read.

The replica scripts behind the numbers marked *replica* are in `.claude/coord/584/M4-evidence/` (`lm.py`, `lm2.py`: M4-1; `dcc_face.py`,
`dcc_face2.py`, `dcc_se.py`: M4-2; `center.py`: M4-9; `fitcost.py`: M4-5); run each with `uv run python -I`.
