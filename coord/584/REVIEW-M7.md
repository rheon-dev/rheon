# REVIEW M7: `lasso`, `bandit`, `marginal`, `marglag`, `margbins`

Code read at `rheon/main` 3d174eac1: every line of `crates/rheon-core/src/bandit.rs` and `lasso/split.rs` (both new), and
every changed line of `lasso.rs`, `marginal.rs`, `marglag.rs`, `margbins.rs` and `marginal/tests.rs`
(`git diff v2.0.0 3d174eac1`), with the code around each change; the wiring (`rheon-polars/src/spec/bandit.rs`,
`stream/build.rs`, `bank/fields.rs`, `bank.rs`'s label column, `stream.rs`'s gates and reasons, `spec/models.rs`),
`python/rheon/_spec_bandit.py`, the `lasso` and `marginal` builders' changed text, `tests/test_bandit.py`, the changed
Python tests, `tests/test_regression_variants.py`'s positive-lasso grid, the bandit's cases in `tests/cases/mod.rs`,
`golden*.rs`, `model_contract/*`, the fixture harness (`state_fixtures.rs`), and the MODELS / OUTPUTS / CHANGELOG /
STATE-CONTINUATION text for the part. No build was run. Numbers marked *replica* come from small numpy ports of the Rust
formulas (`.claude/coord/584/M7-evidence/`: `bandit_port.py` with `bandit_count.py`, `bandit_count2.py` and `bandit_example.py`, `marg1.py`, `marg_cross.py`; run with `uv run python -I`), not from the Rust build.

## Verdict

`lasso`'s and `marginal`'s changes are sound in their mathematics: the split sweep is the plain definition term for term,
the positive constraint is scikit-learn's update, and MARG-1's four re-centred lag moments equal their definitions on a
stream with missing targets and breaks (replica, to 1e-6 of the value). The weak part is `bandit`, the one new model.
Two of its design choices fail on ordinary use: the random draws are indexed by the count of learned rows, so every row
scored between two learned rows gets the same coin and the same exploring arm (a `predict` batch under
`epsilon_greedy` explores all or nothing); and the ridge prior decays with the data, so an arm that stops being logged
is first recommended on every row, then nulls the whole output, then reads as certain for good. Its oracle tests all run
at `half_life = inf` with unit weights, and the one contract test that would have shown the second defect exempts
`bandit` with a reason that is not what the code does. In `marginal`, a windowed lag state saved before schema 72 and
loaded while its window still holds every row reads half-started sums, against what the code comment and the fixture
harness say. The new `bin_warm_rows` default states a bound it does not deliver.

## Findings

### M7-1 BUG: `bandit`'s draws are indexed by learned rows, so rows scored between two learned rows share one draw
`crates/rheon-core/src/bandit.rs:486` (LinTS reader at `n_learned`), `:528-535` (the coin and the exploring arm at
`n_learned`), `crates/rheon-core/src/philox.rs:21-22`, `python/rheon/_spec_bandit.py:215-220`, `:121-123` (`p_arm`).

What is wrong. `score_with` reads its uniforms and normals at counter `n_learned`, which moves only on a row of positive
weight that carries both a reward and an arm. Nothing of the row itself enters the counter. So every row scored while
`n_learned` stands still gets the same coin, the same exploring arm and the same Thompson draw: every row of a
`ModelBank.predict` call, every run of rows whose reward or arm is null, and the rows scored before an `embargo`'s first
release.

Failure. `rp.spec.bandit(policy="epsilon_greedy", epsilon=0.1)`, fitted, then `bank.predict(frame)` on 10,000 rows:
with probability 0.9 all 10,000 are greedy, with probability 0.1 all 10,000 are sent to the same uniformly drawn arm.
`p_arm` reads `1 − ε + ε/K` or `ε/K` on every row as if each row had been randomised; an inverse-propensity estimate
over the batch has the variance of one draw, not 10,000. `tests/test_bandit.py::test_policies_recover_optimal_contextual_arm`
predicts 150 rows this way and passes because seed 11's coin is above 0.05; a seed whose coin is below it scores about 1/3.
In a live stream where one row in ten carries a reward, exploration comes in runs of ten.

First principles. A policy "explores with probability ε" per decision; the draw index must move per decision. What the
design protected is real (a zero-weight row must leave the stream as if it were absent, `predict == step`, chunk
invariance), and each still holds with a per-decision index: count the rows of positive weight scored (learned or not)
in the state, and in `predict` add the row's position in the call (the state does not move, a one-row `predict` still
equals the step). A zero-weight row then shares the next row's draw, which is what "as if absent" means.

Fix. Key the lanes on a scored-row counter kept in the state, plus the batch offset in the bank's `predict`; say in the
docstring what `p_arm` is the probability of. If the learned-row index is kept by decision, the docstring and OUTPUTS
must say that rows between two learned rows share one draw and that `p_arm` is not a per-row propensity there.

### M7-2 BUG: the ridge prior decays with the data, so an arm that is not logged goes unbounded, then null, then certain
`crates/rheon-core/src/bandit.rs:240-252` (`scale`), `:661-667` (every arm, every row), `:303-337` (a zero or
overflowed pivot reads 0), `:472-475` and `:500-503` (one non-finite score nulls the row),
`crates/rheon-core/tests/model_contract/predict_is_the_step.rs:284-288` (the exemption),
`crates/rheon-core/tests/model_contract/recovery_since_2_0.rs:479-485` (arms alternated so both stay pulled).

What is wrong. Each row multiplies every arm's `R` by `√λ`, the prior `√ridge·I` included, so `A_a = λ^t·ridge·I + Σ…`.
Only the logged arm gets information back, so for any other arm `‖R⁻ᵀz‖` grows by `√2` a half-life with no bound.

Failure (replica: two arms, `half_life` 25 rows, `ridge` 1, arm `b` logged for 200 rows and never again):
- its width is 0.26 at row 199, 1.5 at row 300, 309 at row 700, 4.7e5 at row 1,200; LinUCB recommends `b`, the worse
  arm (mean reward 0.5 against 1.0), on every row from 300 to 51,000;
- about 2,050 half-lives on (rows 51,390 to 51,650) the width or `alpha·width` overflows: `arm`, `score`, every
  `score_<arm>` are null on 9 rows at `alpha = 1` and 89 at `alpha = 2`, with `withheld_reason` null (no reason in
  `stream.rs` covers it), against OUTPUTS.md's "null while withheld";
- from row 51,509 on, `forward_sub_t` reads the overflowed quotient as 0: `b`'s bonus is exactly 0 and its mean the
  stale 0.51, for good (recommended on 1 of the next 4,300 rows). `R` never reaches 0 (a subnormal times `√λ > 0.5` rounds back to itself; it sits at 1.8e-322),
  so `scale`'s "all zero, clear beta" never fires and every later row multiplies subnormals;
- one clock gap past 1,075 half-lives (`λ = 0`, 18 hours at a 1-minute half-life) zeroes every arm: all scores 0 where
  a fresh model reads 1.04, and after one row on arm `a` at `x = 2` the width at `x = −40` is 1.0, the same as at
  `x = 2`: the directions nothing is known about add no width.

The contract's `a_zero_weight_row_past_the_underflow_forgets` would have caught the last: `bandit` is in `NOT_COMPARED`
because "a half-life more of gap scales every unpulled arm's width by √2", but one side of that comparison has width 0.

First principles. `ridge·I` is the belief about an arm before any data, not an observation; forgetting data must return
an arm to that belief, as every other model here returns to its fresh state when its history is forgotten. The published
discounted LinUCB (Russac, Vernade and Cappé 2019, D-LinUCB) is `V_t = Σ γ^{t−s} a_s a_sᵀ + λI`: the regulariser is not
discounted, the width is bounded by `‖z‖/√ridge`, and a forgotten arm scores as a new one.

Fix. Keep `A_a = ridge·I + g_a·D_a` with only the data part decayed. Per arm keep the data factor and a scalar decay
since its last pull (which also removes the `O(K·k²)` rescale of every arm on every row); at a pull, fold the row and
take the eigen-decomposition of `D_a` once (`O(k³)` for the one pulled arm), so each score is
`Σ_i (v_iᵀz)² / (g·e_i + ridge)` in `O(k²)` at any `g`. Then compare `bandit` in the underflow contract test, and add a
test with an arm unlogged for 3,000 half-lives.

### M7-3 BUG: a windowed `marginal` lag state saved before schema 72 reads half-started sums until its first row ages out
`crates/rheon-core/src/marginal.rs:1505-1508` (the read's condition), `:3155-3162` (`start_matching` at load),
`crates/rheon-core/src/marglag.rs:190-195`, `crates/rheon-core/tests/state_fixtures.rs:633-643` (what the harness says).

What is wrong. The comment and the harness say a kept state "reads them once its window's boundary is a snapshot taken
after the load, and the old way until then". The condition is `self.boundary().is_none_or(|old| old matching)`. With no
boundary (the window still holds every row) it is true, and the live sums, started at 0 at the load, are read as if
they covered the whole window. They cover only the rows since the load.

Failure (replica, 200 rows, lag 1, no row unmatched, sums started at row 100, read with no boundary): a trend with
noise reads `lag_corr_yy` 0.29, where the definition is 0.958 and the old formula 0.971; a random walk 0.64 against
0.987; white noise −0.27 against −0.23. So a 2.0.0 state with `window_size`, `lags` and `window_lags=True`, saved
before `window_size` of clock had passed, moves on its first row after the upgrade and stays wrong until a row ages out.
It is also not "to the bit" (rule 5) and no exception covers it; the kept fixture `marginal_window_lags` was saved with
a boundary, so the harness does not see this form.

First principles. Sums are read only where they cover the rows the moment covers. Whether the live sums cover the whole
history is a fact of the state, so the state must hold it.

Fix. One `#[serde(default)]` flag on `LagOrigin` (true for a new model, false for a loaded one without `matched`); read
the matched sums when there is a matching boundary, or no boundary and the flag is true. Add a kept-state case saved
before its window fills (`without_matched` in the harness already strips a current state).

### M7-4 PRINCIPLE: `bandit`'s `min_weight` reads the weight of rows that taught nothing
`crates/rheon-core/src/bandit.rs:668-681`, `:452`; `docs/MODELS.md:7071-7077` and `_spec_bandit.py:170-176` say
`weight_sum` moves "on a learned row".

`w_sum` takes every row of positive weight, whether or not it carried a reward and an arm, and `min_weight` is checked
against it. A stream that opens with 1,000 scoring rows (reward null) passes `min_weight = 10` on row 11 with no arm
having learned anything. Rule 8 has `min_weight` read the weight the fit is read from, and each target's own weight
where the model keeps one; the bandit keeps none. Fix: keep the weight of the rows that taught an arm and gate on it
(emit the shared weight as every model does), and correct the two update blocks, which also say the decay happens only
on a learned row (it happens on every row).

### M7-5 PRINCIPLE: the default `bin_warm_rows = ceil(62.5·B)` does not bound what its doc says it bounds
`crates/rheon-core/src/margbins.rs:1803-1809`, `:1814-1830`; `crates/rheon-polars/src/stream/build.rs:835-857`;
CHANGELOG.md:170-172 (PLAN 587, A5).

The doc: "bounding the quantile-edge rank standard error at `rho = 1/√62.5` of one bin width". An edge at probability
`q` from `n` rows has rank error `√(q(1−q)/n)`; at `n = 62.5·B` that is `√(B·q(1−q)/62.5)` bin widths: 0.126 only for
the outermost edge (`q = 1/B`), and `√(B/250)` at the median edge: 0.25 at 16 bins, 0.51 at 64 (checked by simulation,
4,000 draws: 0.251 and 0.502). The linear form was fitted through the 2.0.0 default (16, 1000), which is the kind of
count the row-count rule asks to replace. It also counts rows where a weighted quantile's precision goes with Kish's
size, and under a tight `bin_budget` the default is cut silently, down to `B` rows, where an explicit value is refused.

First principles. The condition is on the worst edge: `n_kish ≥ B²/(4ρ²)`. With `ρ = 0.253` (a quarter bin at the
median) that is 1,000 at 16 bins, so the default and every 2.0.0 state are unchanged to the bit, 63 at 4 bins and
16,000 at 64. Fix: that form, counted in Kish's size; or keep the linear count and state what it gives (the outermost
edge within 0.13 of a bin, the median within `√(B/250)`). Either way a default that the budget cuts should say so in a
notice, since the edges never move again. (`dependence` uses the same helper.)

### M7-6 PRINCIPLE (552): `lasso`'s floor is a count of rows ever learned, where the condition is the fit's effective rows
`crates/rheon-core/src/lasso.rs:254-262` (`floor`), `:643-670` (`rows_in_fit`, `reaches_floor`), `:1668-1672`.
Present in 2.0.0; listed for the row-count lens.

The selection scores a target once `nj` (rows of positive weight ever learned, less the window's boundary count) reaches
`k + 1`. The count never decays and does not see weights. With 20 features and a half-life of 5 rows the Gram's Kish
size settles at `(1+λ)/(1−λ) = 14.5`, below the 21 unknowns, for good, yet the floor is met at row 21 and every later
row is scored; 21 rows of which 20 weigh `1e-6` meet it too. The quantity the module's own noise gate reads,
`n_kish` of the target's Gram, is scale-free as the count is, decays, and follows the window. Fix: floor on
`n_kish ≥ k_total` of the target's Gram (in the view under a window).

### M7-7 PRINCIPLE: `bandit` scores before the row's own decay, so a clock gap does not widen that row's exploration
`crates/rheon-core/src/bandit.rs:659-667`, `:688-698` (`predict` ignores `d_clock`).

On a clock column the information at decision time is the information decayed over the gap since the last row; the
code widens the bonus one row late. `predict`'s contract already has `ftrl` read its accumulators decayed by `d_clock`.
With M7-2's form the gap enters as `g_a`; with today's, multiply the bonus by `λ(d)^(-1/2)` in `score_with` and
`predict`. On a row clock this is a constant factor on `alpha` and changes no ranking of data.

### M7-8 PRINCIPLE: small ones in `lasso`
- `lasso.rs:1672-1679`: a row is scored only if every path point's squared error is a number, so one path point that is
  not a number on a row stops the selection for all of them; the starting choice is the last, least penalised point
  (`:582`), the likeliest to be the bad one. Score the points that are numbers and keep a point out of the argmin
  while its own error is not one.
- `lasso.rs:1186-1190`: under a window `young` is handed a scale of 0 for every Gram once any row has aged out, so a
  target that joins late has its warm-up cap hits counted in `solve_failures`. Its Gram is at its limit only when the
  boundary snapshot holds a row of it (`window_boundary_rows()[j] > 0`).
- `lasso.rs:183-230`: the hand-written `Serialize` lists 20 fields; a field added to the struct and not to the list is
  dropped from the state with no error. Destructure `let LassoCfg { .. } = self` without `..` so it does not compile.

### M7-9 TEST: `bandit` has no oracle under decay or weights, and no test of an arm that stops being logged
`tests/test_bandit.py` (every oracle case `half_life=float("inf")`; `_frame(weights=...)` at `:59` is never called with
`True`), `bandit.rs:781-797` (the module's `cfg` is `Halflife(INFINITY)`, so `scale` runs in no unit test).
Missing: (a) LinUCB and greedy means against the explicit inverse `A_a = Σ λ^{t−s} w z zᵀ + prior` with a finite
half-life and unequal weights (faer LU in Rust, numpy in Python); (b) an arm unlogged under decay, short and past the
underflow; (c) an `epsilon_greedy` `predict` batch and a run of null-reward rows, holding the exploration rate
(M7-1); (d) `weight_sum` on null-reward rows (M7-4); (e) refusals of `epsilon` outside `[0, 1]`, `alpha < 0`,
`ridge <= 0` from Python; (f) `ts_compatible_root` and `compatible_ts_bonus` (`bandit.rs:369-374`, `:570-635`) are 70
lines of test scaffolding used by one smoke assertion; a draw-for-draw check against MABWiser was never written, so
remove them or write it.

### M7-10 TEST: MARG-1 is held to its definition for `lag_corr_yy` at one lag only
`crates/rheon-core/src/marginal/tests.rs:5432-5476`. The corrections of `cxx`, `cxy` and `cyx` (`marginal.rs:1512-1541`,
reading `ax`, `axy`, `ayx`, `wx`) are checked against nothing but the sharded step's bits. `cxx` and `cyx` move only
where the ring does not reach (the first rows, the rows after a break inside the window), which the test stream has
none of. Add: all four correlations against the definition over the matched rows, with a missing target and a
`clear_lags` inside the window, at two lags; and M7-3's kept state.

### M7-11 TEST: the positive sweep has no bit or optimality test in Rust
`crates/rheon-core/src/lasso/split.rs:198` (`cd_sweep_split_plain` is `soft_over::<false>` only; every test in the
module calls `::<false>`), `crates/rheon-core/tests/regression_variants.rs:279-341` (signs only). The scikit-learn grid
is Python's, which the mutation pass does not see. Add the blocked-against-plain bit test at `POSITIVE = true`, and a
KKT check of a converged positive fit (`b_i > 0 ⇒ rho_i − l1 = b_i(c_ii + l2)`, `b_i = 0 ⇒ rho_i ≤ l1`).

### M7-12 DOC: `bandit`'s reader-facing text
- CHANGELOG.md:704: the policy word is `"lints"`, not `"thompson"`, and the draws are indexed by learned rows, not "step".
  `docs/records/ORACLE-COVERAGE.md:319` still has `"thompson"`, `"eps_greedy"`, `l2=` and names `EpsilonGreedy` where
  the test uses `LinGreedy`.
- docs/MODELS.md:7041-7043: "outputs are bit-exact across operating systems". The draws are; the scores pass through the
  platform's `hypot` (`bandit.rs:264`) and its decay factor. Say what holds, and take `hypot` out of the state with a
  scaled `sqrt`, which is exact on every platform, so that a bandit with no decay is.
- docs/MODELS.md:7081-7083: "guarantees positive definiteness under decay" does not hold once the prior has decayed (M7-2).
- `_spec_bandit.py:100-102`: "maximum serialized state size", but `state_bytes` (`bandit.rs:128-135`) leaves out each
  arm's `beta` (`8·K·k` bytes) and the weight. Count them.
- `_spec_bandit.py:186-204`: the example's two printed answers are both exact ties broken to the first arm (replica:
  1.4142135623730951 against itself on both rows). Print rows that the data decides.
- Neither docstring says the prior decays, nor that an unlogged arm's bonus therefore grows without bound.
- `BanditPolicy::parse` and `name` (`bandit.rs:64-82`) are called nowhere; `policy_of` in `spec/bandit.rs` is the parser.

### M7-13 DOC: smaller
- `crates/rheon-core/src/marginal.rs:496`: the snapshot's lag doubles are `6L·T + 3(L + C)·p·T` since MARG-1; the
  comment still says `2L·T + 2(L + C)·p·T`.
- `python/rheon/_spec.py` (`lasso`, *The update*) and `lasso.rs`'s module doc give `soft` only; under `positive` the
  update is `max(rho_i − l·l1_ratio, 0) / (C_ii + l(1 − l1_ratio))`.
- A 2.0.0 `lasso` state of 40 features or more continues within the split sweep's rounding (CHANGELOG.md:4167-4172: up
  to 61,000 ulps), not to the bit. `docs/records/STATE-CONTINUATION.md` has no numbered exception for it and no kept
  fixture is that wide. For X1: add the exception, and a kept-state test at 40 features with the bound written beside it.

## Checked and found sound

- `lasso/split.rs`: the blocked sweep's terms, per partial sum, are the plain definition's in the same order (initial
  pass and sweep, block edges, `k` not a multiple of 4); skipping a zero column changes only the sign of a zero sum,
  which `soft_over` maps to `0.0` for `l1 ≥ 0`; `finite` is reset once per Gram, where `c` changes.
- `soft_over::<true>` and the positive warm start are scikit-learn's `positive=True` update; the constraint in
  standardized units is the constraint in the features' (`s_i > 0`).
- `LassoCfg`'s `Serialize`: 18, 19 or 20 entries, the same bytes as the derive wrote when `positive` is false, and the
  positional form does not shift.
- `CORR_BUF`: every entry of `c` is written in both branches of `standardized_in`; a buffer lent out or over `CORR_KEEP`
  is handled; it is per thread and capped at 4 MiB, not state.
- LASSO-1 and LASSO-3 fixes: a descent that settles on non-finite moves is not converged; a warm start that is not a
  number starts at 0. `young(.., 0.0)` under a window matches its doc (but see M7-8).
- The selection's `scored` rule and the weight recursion it keeps (no NaN enters `sel_err`).
- MARG-1's algebra: `C − e_a·side_b − e_b·side_a + e_a·e_b·w_P` and its four uses (`cxx`, `cyy`, `cxy`, `cyx`) equal the
  definitions over the matched rows (replica with 15% missing targets and two breaks: agreement to print precision; the
  old form off by up to 3.7%). The `Matched` layout sums to `6L·T + 3(L + C)·p·T` with the old fields; the sharded path
  steps `ax` and `axy` with the same mix and origin as `step_sides`; `step_by`'s `NaN` stand-in is unreachable (a mix
  exists only for a present target of positive weight); `"shared"` moments take no window, so keep none.
- MARG-2 and MARG-3: the added restore checks, and `n_kish = NaN` where `Σw²` has faded and `W` has not.
- The refusal text and the `window_lags` table give the new snapshot size; `Footprint` counts `matched`.
- `bandit`: Givens fold and back-substitution against `A = RᵀR`, `u = R⁻ᵀb`; LinUCB's width and LinTS's
  `alpha·(R⁻ᵀz)ᵀε` (variance `alpha²·zᵀA⁻¹z`); `p_arm` for the greedy and other arms, `epsilon` 0 and 1; weights as
  `√w`; out-of-sample order; zero weight on the first row; `restore`'s shape and finiteness checks; unknown arm refused
  naming the row, null arm or reward predict-only; field names cannot collide; per-group and per-spec streams.
- State bounds (537): `bandit` is `K·(k(k+1)/2 + 2k)` doubles, checked at build (less the `beta` undercount above);
  `marglag`'s `matched` is fixed by shape; the bins' hold is `warm_rows` under `bin_budget`; nothing in the part grows
  with the stream.
- No plan, task or record reference in the part's docstrings or error messages.
