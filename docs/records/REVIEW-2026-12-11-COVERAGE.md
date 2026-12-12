<!-- kind: record -->
# Coverage of the 2026-12-11 Review

*Scope:* For each of the seventeen areas of [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md): what was read and what was not reached, what was checked and found sound, and the leads that were not followed to an end. The runs that are cited here are in [REVIEW-2026-12-11-RUNS.md](REVIEW-2026-12-11-RUNS.md). From [Update of 2026-12-12](#update-of-2026-12-12) on, the same three lists for the six areas of [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md), which reviews the 29 commits `main` gained after `47f0246`.

*Status:* As the reviewers wrote it on 2026-12-11, at commit `47f0246` of `main`; the sections from "Update of 2026-12-12" on were added on 2026-12-12, at commit `52bab89`, and nothing above them was changed but these two lines. Nothing here has been acted on.

## How to read this record

- **What was read** lists the files and line ranges a reviewer read in full, the ones read in part, and under "Not reached" the ones that reviewer did not get to. A file that no area lists was not reviewed.
- **Checked and found sound** lists what a reviewer tested or reasoned through and found correct. It is evidence that the thing was looked at, at the strength its own words give (read, derived, reproduced in numpy, or run on the library). It is not a proof.
- **Leads not confirmed** lists suspicions that a reviewer could not turn into a finding or rule out in the time. They are the places to look next. None of them is a finding.
- **Later results are in square brackets.** Fifteen of the seventeen areas were written before the built copy of the library was ready. Where a first-pass sentence said that nothing had been run, it now says so of the first pass, and a note in square brackets gives what a later run showed.
- `scratch/<area>/<name>` and `census/<name>` name the review's working files, which are not in the repository; the review's record says why.
- Finding ids such as `STR-01` are the review's. Each area's heading links to its findings there.

<a id="area-ewr"></a>
## EW-ridge and the linear solver (EWR)

Findings: [EWR-01 to EWR-05](REVIEW-2026-12-11.md#area-ewr).

### What was read

Read in full or in the parts named:

- `crates/rheon-core/src/ewridge.rs` (6380 lines): 1-860 (module docs, `EwRidgeCfg`, `validate`, the struct), 1500-1650 (`own_floor`, `capped`, first solve, `n_eff`), 1927-2346 (`solve_in`), 2781-3640 (`solve_standard_combo`, `run_solve`, `solve_raw`, `solve_scaled_through_origin`, `solve_centred`), 3700-4050 (`row_coords`, `gram_kish`, `error_sizes*`, `inflation_with_prior_into`), 4636-4875 (`Readiness`, edf shares), 5127-5246 (`predict_at_floor_into`), 5536-5600, 5755-6117 (`coef_variance`, `support_coef_into`, `step_row_into` and the solve schedule).
- `crates/rheon-core/src/ewridge/identify.rs` whole; `ewridge/evidence.rs` 1-120.
- `crates/rheon-core/src/solve.rs` 1-130 and 250-360 (the jitter ladder); `solve/condition.rs` 1-330 (the condition argument).
- `crates/rheon-core/src/sqsum.rs` 1-260; `ewcov.rs` 60-110 and 1560-1760 (the Gram update); `lib.rs` 1280-1360.
- `crates/rheon-polars/src/spec.rs` 3560-3700; `stream/build.rs` 330-470; `stream.rs` 5455-5640.
- `python/rheon/_spec.py` 1556-2330 (the `ewridge` docstring); `docs/models/regression.md` 38-147.
- Records: `docs/records/WARMUP-AND-CONVERGENCE.md` §2, §2.1, §5.8, §7.4; greps of `docs/records/PLAN.md`, the PLAN archives, `CHANGELOG.md`, `ENHANCEMENTS.md`, `REVIEW-2026-11-23*.md`; the 2026-12-05 master table.

Not reached, or only skimmed: `ewridge/prior.rs` (the THY-11 follow-up on `prior_weight`), `ewridge/unread.rs`, `ewridge/settle.rs`, `ewridge/bounded.rs`, `warmup.rs`, `gaps.rs`, `model.rs`, the blocked Gram (`gram_block_rows`, `GRAM_BLOCK_BUDGET`), the solver's blocked and SIMD kernels (`solve.rs` 670-1800), `condition.rs` after line 330.

Written before the built copy was ready (EWR-01 to EWR-04 were run later, by verifier v1). Every "reproduced" below is a numpy emulation of the formula the cited code computes, under `scratch/ewridge/`, run with `python3 -I`. They reproduce the arithmetic, not the binary.

### Checked and found sound

- **Solve cadence `DEFAULT_SOLVE_SHARE = ln 2 / 50`** (`lib.rs:1332`, `ewridge.rs:6077-6083`). Derived: between solves the new weight is at most a share `s` of the total, so the coefficients move by about `sqrt(2 s)` = 0.17 SE by the end of a period (rms 0.12 SE). In a stationary world the stale fit is an equally good draw, so the cost is not that move but the added lag, at most `h/50` rows: 1.4% of the mean information age `h/ln 2` (0.7% on average). `weight_since_solve` is not decayed across a gap, so solves come early after one, the safe side.
- **No exact rank-one update is being missed.** Under the mean-form ridge the solved matrix is `S' + rho I` with `S'` renormalised every row, so a row's change is a rank-one term plus a multiple of the identity; Sherman-Morrison does not apply. `rls` is the model for that trade.
- **Cholesky of the centred Gram with a condition test in equilibrated coordinates** (`solve/condition.rs:1-330`). The argument (backward error of Cholesky bounded in `H = D^-1 A D^-1`, withhold where `3k gamma_{3k+1} ||H^-1||_1 >= 1`, Hager-Higham estimate with a comparison-matrix screen) is the right one, and centring removes the intercept's column from the conditioning. QR on rows is not available to a model that keeps only moments.
- **`edf` as the trace of the hat matrix** (`ewridge.rs:4800-4875`): `edf0 + sum(1 - rho [A^-1]_ii)`; an upper bound on `tr(H^2)`, so conservative for a variance.
- **Kish size and its scaling** (`sqsum.rs`): `(sum w)^2 / sum w^2` with the square sum kept at its own power of two; invariant to the weights' unit, no overflow or cancellation found.
- **`se_coef`** (`ewridge.rs:5761-5880`, `stream.rs:5560-5640`): `sigma^2 [A^-1]_ii / (n_kish s_i^2)`, the collapse `G2 = G/n_kish`; ignores the ridge sandwich and so errs large, as its doc says.
- **Evidence path**: `n` is the Kish size; the relative tolerance and the zero default prior make the fit unit-free in the target.
- **Gram update** (`ewcov.rs:1560-1760`): packed lower triangle (symmetry is exploited), weighted Welford centring, compensated means; rule-9 guards on a zero-weight row present.
- **Invariance of the penalised problem**: rescaling the target rescales the coefficients; rescaling weights leaves the mean-form fit unchanged; `ridge_scale="sum"` and `prior_weight` are documented sum-scale exceptions.
- **The steady-state reading of the gate**: `gate_oos.py` confirms the record's figure (1.198 against 1.225-1.232 at `n_kish/k = 2.3`).

### Leads not confirmed

- **Kish `n` for every weight meaning.** Kish's size treats weights as importance weights. For precision weights (`w_i = 1/sigma_i^2`) the variance of the fit is `(X'WX)^-1` and the unit of `w` carries information that `n_kish` discards. Whether the library states which meaning `weight` has was not checked.
- **Size of the `sigma` contamination** from the early gate-open rows (EWR-01): estimated at about 8% on `sig2` at row 1000 for k = 10, not simulated.
- **Equal weights as the worst profile for a given `n_kish`**: supported by every profile tried (`gate_equiv.py`, `gate_o1.py`), not proved.
- **One Cholesky per ridge value** in a grid (`solve_in`, `ewridge.rs:1927-2346`): one eigendecomposition serves every ridge at `O(k^2)` each. It would pay only for grids past roughly 20 values, and it changes bits. Not measured.
- **`EwRidgeCfg`'s serialized field count** steps from 23 to 25; looked deliberate, not traced.
- **The gate with fewer rows than unknowns** (EWR-04, weights well above 1): the fit interpolates and `sqrt(1 + edf/n_kish)` sits at `sqrt(2)` to within the ridge's effect on `edf`. Whether those rows are served at the default limit was not traced through the comparison at `ewridge.rs:3940-3960` or run.
- **Whether the binary's Cholesky fails at rung 0 on an exactly duplicated column** (EWR-03): numpy's does; faer's pivot rounding may differ by platform, in which case the condition check withholds the fit instead and the jitter is never reached. The defect needs the rung to be taken.

<a id="area-lin"></a>
## The other linear models: `rls`, `lasso`, bounded fits, robust standard errors (LIN)

Findings: [LIN-01 to LIN-07](REVIEW-2026-12-11.md#area-lin).

### What was read

Read closely (all non-test code):
- `crates/rheon-core/src/rls.rs` (1-1290), `qp.rs` (1-1820), `constraint.rs`, `influence.rs`, `specification.rs`
- `crates/rheon-core/src/sandwich.rs` (1-610, 940-1466)
- `crates/rheon-core/src/lasso.rs` (1-520, 1125-1705, 1824-2120)
- `crates/rheon-core/src/gramfit/`: `mod.rs`, `cd.rs`, `system.rs`, `qp.rs`, `ridge.rs`
- `crates/rheon-core/src/lincon.rs` (1-300, 560-831)
- `python/rheon/_spec.py` `rls` and `lasso` builders; `python/rheon/gram.py` `coef_stats`
- `docs/GRAM.md` "A ridge and its t"; `docs/DIAGNOSTICS.md` "Can its t be trusted?"
- To follow calls only: `ewridge/bounded.rs` 30-135, `rheon-polars/src/spec/diagnostics.rs` 363-423 and 640-720, `rheon-polars/src/stream.rs` 4370-4400

Skimmed: `gramfit/merge.rs` (the Kish pooling), `gramfit/lars.rs` (thresholds and the factor), `sandwich.rs` 610-940, `qp_tests.rs` (by grep).

Not reached: `lasso/settle.rs`, `lasso/split.rs`, `gramfit/shard_merge.rs` and `shard_merge/open.rs` (about 3,600 lines), `gramfit/trisolve.rs`, `gramfit/colstats.rs`, `lincon.rs` 300-560, `rls/` tests, the body of `python/rheon/gram.py` beyond `coef_stats`, `docs/models/regression.md`. No finding below depends on them, and nothing here says they are sound.

### Checked and found sound

- `rls` is in square-root information form (packed `R` of `A`, `u = R^-T b`, Givens with the decay inside the fold and a `hypot` fallback): no covariance matrix to lose symmetry or definiteness, and a zero pivot reads as coefficient 0.
- `rls` wind-up under features that stop exciting, and `delta` (default 1.0, in units of `sum w z z'`, intercept included), are documented in the module and the builder with the measured sizes.
- The `THY-11` fix: `row_gram_leverage_into` now takes the constrained path and divides by the decay in both branches consistently (`rls.rs:974-1073`).
- Sandwich weights are consistent: bread by `lambda`, meat and lag products by `lambda^2`, ring scores by `lambda`; the `Cover` ratio scales a late-starting meat correctly.
- `se_coef_hc0` being HC3's number (out-of-sample residual) and `hc2` dividing by the model's own error inflation are derived correctly and documented.
- Hall-Sheather bandwidth and the Epanechnikov density for the quantile sandwich match the formulas.
- `influence.rs`: Cook's distance `w e^2 h / ((1+h) p s^2)` and the DFBETAS denominator `diag - w u^2/(1+h)` check out by Sherman-Morrison from the out-of-sample residual; DFFITS likewise.
- `specification.rs`: Box-Pierce at the Kish size under finite memory, Bartlett's covariance past an `MA(s)`, Koenker's `n R^2`, the RESET LM form.
- `constraint.rs`: projection on a box with a weighted sum by breakpoint search; the sum's slack is relative (`2^-40`).
- `lincon.rs`: the rank test (`max(q,k) eps`) and the whitened projection give a non-negative projected quadratic form.
- Lasso: intercept unpenalised and recovered from the model's own means; the stopping rule is dimensionless in the target; the warm-up excuse (Marchenko-Pastur edge) uses no row count; selection is on out-of-sample errors read before the row, inside the hard window when there is one, and survives zero-weight and non-finite rows.
- Lasso warm start (previous solve's fit, then along the path): the per-penalty restart was measured as no faster (PLAN 1597); closed.
- QP: Bland's rule after stalls, iteration cap, feasible start by projection, free of the features' scales by equilibration (tested).
- `gramfit::merge`: pooled Kish size `w^2 / sum Q` is exact for disjoint parts; within-pooling spends one intercept per part with rows.
- `gramfit::Scaling::of` and the online `variance_is_usable` use the same rule (`v > 0`).
- LARS thresholds (`TIE = 64 eps`, `COLLINEAR = 1e-12`) are measured and documented.

### Leads not confirmed

- No horizon means 0 HAC lags (`diagnostics.rs:393`), so `se_coef_hac` is absent unless the user sets lags. A data-driven default (`floor(4 (n_kish/100)^(2/9))`, about 5 lags at a 200-row half-life) would cover serially correlated scores from a misspecified fit. Recorded as by design; I did not measure the under-read on a realistic misspecification.
- `rheon.gram.coef_stats` uses `n - p` with `p` the count of live columns under a ridge; the ridge's effective count is `tr(A (A + rho I)^-1)`. Documented as least squares' numbers on purpose, so not reported; LIN-02's formula is the correction if the owner wants ridge-aware numbers there.
- Three different rank cut-offs meet in the QP (`64 eps a_ii` at `qp.rs:572`, `1e-13 max(1, diag)` at `:1702`, `1e-12 max_eig` at `:1591`). A pivot between them is "definite" for the warm-start decision and then takes the semidefinite path. I did not build a matrix that lands there.
- `leverage_in` (`rls.rs:831`) reads the packed factor by columns (stride `k - m - 1`) on every row with a leverage output. A row-oriented (axpy) substitution reads contiguously and vectorises; the order of subtraction changes, so outputs may move by ulps. Not measured (no builds).
- The lasso's selection is a plain argmin of the EW mean squared error on every row with no hysteresis; near a tie the chosen penalty can flip from row to row. I did not measure how often.
- `gramfit/shard_merge.rs`, `lasso/split.rs` and `lasso/settle.rs` were not read.

<a id="area-gap"></a>
## Priors, clocks and label timing (GAP)

Findings: [GAP-01 to GAP-03](REVIEW-2026-12-11.md#area-gap).

### What was read

Read closely
- `crates/rheon-core/src/ewridge/prior.rs`: 1-350 (the sum-scale system, `cold_start_beta`,
  `solve_with_prior`, `solve_centred_unstd_prior`), 1337-1519 (`prior_gram_read`,
  `prior_cold_read`); the other solve paths (350-1336) in outline only.
- `crates/rheon-polars/src/bank/prior.rs`: all 567 lines (`resolve_dag`, `known_no_earlier`,
  `check_delay_causality`, `row_embargo_passes_sooner`, `extract_prior_column`,
  `scatter_parent_captures`, `collect_live_parent_prior`).
- `crates/rheon-polars/src/stream/prior.rs` 1-180; `stream.rs` 2380-2500 (the schedule pass and
  the `behind` mark) and the three capture sites (4130-4140, 4352-4367, 5642-5661);
  `stream/held_rows.rs` 40-125 (a held row's own prior).
- `crates/rheon-core/src/ewridge.rs`: 1742-1793 (`blend_toward_long_run`, `learn_slow`),
  3893-3960, 5275-5400 (error inflation under a prior), 5581-5740 (`row_gram_leverage_into`).
- `crates/rheon-core/src/ewridge/settle.rs`, `unread.rs`, `bounded.rs`, `identify.rs`: all.
- `crates/rheon-core/src/gaps.rs`: module docs and the three `blend` bodies (the file is about
  target gaps and holds the session blend; it is not about clock gaps).
- `crates/rheon-core/src/ewcov.rs` 270-310, 1040-1075, 1925-1945 (the blocked Gram's `Pending`).
- `crates/rheon-core/src/clock.rs`: 120-315, 1036-1300, 1620-1700, 1890-1950 (policies,
  `advance*`, `step_any`, `not_a_step`, `step_back`), and the test names for integer clocks.
- `python/rheon/_spec.py` 1600-1720, 1890-1950, 2040-2075, 2195-2250; `python/rheon/spec.py`
  60-110, 244-320.
- Records: `docs/records/TIME-RULES.md` (all), `ZERO-WEIGHT-AUDIT.md` 1-80,
  `CLOCK-HEALTH-DESIGN.md` 1-70 and headings, `PLAN.md` tasks 575, 625, 626, 637 (by grep),
  `PLAN-ARCHIVE-2.md` task 145, `ENHANCEMENTS.md` E6, the 2026-12-05 review's THY-01, THY-11,
  IMP-01, IMP-02.

Covered by run, not by reading
- The stream reviewer's two waiting scripts (`chunk_inv.py`, `causality.py`), which that review
  says were never run, were run here unchanged (copies `stream_chunk_inv.py`,
  `stream_causality.py`), plus `chunk_inv_more.py` for the configurations they skip.

Not reached
- `crates/rheon-core/src/since.rs`, `clock_steps.rs`, `clock_span.rs`, `since/`, `gaps/`,
  `clock_span/`; `clock.rs` 316-1035 and 1300-1620 (stamps, the forward short cuts, the wire
  form); the rest of `CLOCK-HEALTH-DESIGN.md` (it describes a window operator, not the model
  clock).
- Stream files: `drain.rs`, `score_rows.rs`, `last_row.rs`, `unmet_floor.rs`, `weightless.rs`,
  `known_clock.rs`, `cuts.rs`, most of `label_delay.rs`, `stream.rs` 2072-2300 and 3330-3590.
  What is said about them rests on the runs only.
- `ewridge/prior.rs` 350-1336 (standardized, windowed and constrained prior solves) line by
  line; `qp.rs` (the linear reviewer's).
- `predict` (no learning) under a prior: read (`collect_live_parent_prior`), not run.

### Checked and found sound

- **THY-01 fix (the `behind` guard)**: `causal_prior2.py`. A frame sorted by group, pooled
  parent, grouped child, under `on_step_back="skip"`, `skip` with `restart_after_step_back=50`,
  and `restart_after_step_back=0`, with and without an embargo: 0 cells move early. The power
  check in the same script moves `pred_y` first at the row where the label becomes known.
- **IMP-01 fix under a shared `embargo`**: `causal_prior3.py`: column prior from an undelayed
  upstream `coef`, child with no delay, `embargo=7`, grouped and weighted: 0 cells; chunk
  invariance at chunks of 1 and 7.
- **IMP-02 / `prior_from` under delays**: `causal_prior.py`: pooled parent to grouped child
  with no delay, equal embargoes, a longer parent embargo, mismatched weight columns under a
  clock embargo, `label_clock` on both (three weight variants), different `gap_cap`s, a
  three-level hierarchy: 0 cells in every case.
- **THY-11 fix**: by reading, leverage, Cook's distance and DFBETAS under a prior read
  `prior_gram_read` with the data decayed and `tau` not (`ewridge.rs:5581-5740`). No value out
  of range was seen in `thy11_check.py`; see the lead on error inflation below.
- **Causality by perturbation and chunk invariance on the real library** (the two tests the
  stream review could not run): `stream_causality.py`: "no look-ahead" for 11 `ewridge`
  configurations and for `rls`, `krls`, `sgd`, `huber`, `ftrl`, `pa` under `embargo` or
  `label_clock`. `stream_chunk_inv.py`: 10 `ewridge` configurations and `rls`, `krls` identical
  bit for bit at chunks of 1, 7, 1000 (42 leaf columns for `ewridge`; `pa`, `ftrl`, `sgd`, `huber` differ
  in `coef` alone, the documented `coef_every` default). `chunk_inv_more.py`: window, window
  with `label_clock`, session gap, session reset, `session_shrink`, `prior_from` (three
  variants), `gram_block_rows`, `restart_after_step_back`, `on_step_back="skip"`: identical at
  chunks of 1, 7, 333 with `coef` on every row.
- **Hard rule 9 (rows of weight 0 move no clock)**: `zero_weight.py`. The stream with
  zero-weight rows against the same stream without them, positive-weight rows compared bit for
  bit: identical in all 16 cases (number, row and integer clocks, session gap,
  `session_shrink`, clock and row embargo, `label_clock`, window, grid selected and averaged,
  `prior_from` with embargo, `label_clock` and a `session_shrink` child,
  `restart_after_step_back`).
- **Clock origin and unit**: `clock_forms.py`. One stream with ties and gaps past `gap_cap`
  as float seconds from 0, `Int64` seconds, `Int64` nanoseconds at 1.79e18, the same as floats,
  `Datetime[ns]` and `Datetime[us]`, under an embargo: `pred_y` and `weight_sum` equal to the
  bit in all six. `step_any` takes an integer clock's step, cap and late-row tests on the
  integers (`clock.rs:1667-1680`, `:1920-1930`), with unit tests at `2^53`.
- **Blocked Gram**: `block_gram.py`. `gram_block_rows` 8, 64, 1024 against the per-row update,
  with weights of 0 and gaps: same null pattern, largest difference in `pred_y` 9e-14 of its
  spread at feature scales 1, 1e6, 1e-6, and 1e-9 with a level of 1e6 on every feature. The
  budget is a byte count.
- **`unread.rs`, `settle.rs` (windows), `bounded.rs`**: the skip margin is relative
  (`2^-16` of the weight, a share cap of 0.5), the window cut is by stamps, `bounded.rs` only
  dispatches. No absolute tolerance found.
- **`session_shrink`'s fixed share**: it is not an inverse-variance weight: `f` is fixed and
  the weight, Kish size and schedule stay the session's (task 145, recorded). I expected a
  share from the fast fit's own variance to do better in a bank and it does not:
  `session_share_sim.py` (numpy, a level that reverts overnight with persistence 0.3, five
  names from 5 to 1,280 rows a session) gives one `f` for the bank a mean squared error at the
  open of 0.984 against 0.983 for the best `f` per name and 1.199 for the inverse-variance
  share; at persistence 0.95 (`session_share_sim_rho95.py`) 0.298, 0.287 and 0.293. The best
  share is set mostly by overnight persistence, which a fixed `f` expresses. Two consequences
  to know, not defects: the standard errors after a blend are the session's own (wider than
  the blended fit deserves), and the blend reaches predictions only at the next solve, as the
  docstring says.
- **`prior_weight`'s units**: `tau` is on the weight-sum scale and fixed. That is the
  parametrization a hierarchical model gives (`tau = sigma^2 / omega^2`), independent of the
  half-life; the raw-unit dependence under `standardize=False` is stated in the docstring.
- **Step-back defaults**: `on_step_back` defaults to an error; `restart_after_step_back`
  restarts the model, so an accepted step back carries no later label forward; `gap_cap` has
  no default.

### Leads not confirmed

- **Error inflation under a prior.** `row_error_inflation_with_prior_into`
  (`ewridge.rs:5275-5400`) reads `h = (W v'A^-1 v + intercept) / n_kish` from the kept,
  undecayed system, while the leverage path reads the decayed one. My numpy reference
  `sqrt(1 + z'(W S + tau I)^-1 z)` differed by up to 23% (`thy11_check2.py`); with the Kish
  scaling the prior's share of the precision is counted at `W / n_kish` of its size in steady
  state, while the cold start uses the full `1/tau`. I did not derive which is right for the
  intended reading of the gate.
- **`tau` ignores the parent's own uncertainty.** A parent is handed over once `min_weight`
  and `min_settled` pass (`stream/prior.rs:137`). In the hierarchical model the pull should be
  `1 / (1/tau + v_parent)`. It matters only while the parent is young; not measured.
- **`gap_cap` as a model of closed hours.** A flat cap ages a weekend and a night alike once
  both pass it, and at full rate below it. Variance per closed hour is a fraction of that per
  open hour, so a second rate past the cap (or a business-time clock column, which the API
  already accepts, or `session_gap`) is the first-order model. TIME-RULES rule 7 records the
  cap as the decision; no measurement made.
- **`predict` under `prior_from`** takes the live parent with no `behind` check
  (`bank/prior.rs:491`, documented). Not run.
- **`causal_prior.py`'s last case** (a windowed parent) was refused for a missing `half_life`
  in my script; windowed parents were not tested for causality, only for chunk invariance.

<a id="area-str"></a>
## The streaming layer: how rows reach a model and how outputs leave it (STR)

Findings: [STR-01 to STR-05](REVIEW-2026-12-11.md#area-str).

### What was read

Read closely
- `crates/rheon-polars/src/stream.rs`: lines 1-2072 (types, `Embargo`, `Persisted`, gates, build,
  restore), 2300-3330 (`schedule`, `window_prepass`, `process_chunk_with_prior`, the start of
  `predict_chunk`), 3590-5676 (`RowPlan`, `Instance`, the whole of `run_instance`).
- `stream/label_delay.rs` (all), `stream/weightless.rs` (all), `stream/pre_row_sigma.rs`,
  `stream/conformal_rows.rs`, `stream/settled_weight.rs`, `stream/known_clock.rs` (all),
  `stream/model_cfgs.rs` 2160-2188 (`read_floor`).
- `bank/assembly.rs` 395-505 (`emit_selected`, `emit_averaged`).
- `checks.rs` 1026-1250 (`Checks::learn`) and 660-690 (`recursive`).
- `defaults.rs` (all); `spec.rs` 3095-3150 and 3560-3760 (the defaults); `spec/diagnostics.rs`
  (diagnostic memories, horizon, lag defaults).
- `rheon-core`: `conformal.rs` 1-130 and 270-460, `specification.rs` 1-100, 365-440, 570-612.
- Python: `polars/stream.py` 100-566 (`rp.stream.embargo`), `polars/_frame.py` 129-165, 596-640,
  1026-1160 (the lazy source, chunk size, morsels).
- Records: `TIME-RULES.md` (all), `docs/how-to/choose-among-a-grid-online.md` (all),
  `DIAGNOSTICS.md` 107-116, 471-482, 575-600, 676; the earlier review's master table.

Skimmed
- `resid_window.rs` 1-120, `checks.rs` outline, `rheon-core/src/breaks.rs` 300-335,
  `polars/_bank.py` outline, `runner.rs` 361-445.

Not reached
- `stream.rs` 2072-2300 (rest of restore, `check_steps`, `check_clock`) and 3330-3590 (rest of
  `predict_chunk`, `score`).
- `stream/drain.rs`, `held_rows.rs`, `score_rows.rs`, `cuts.rs`, `instance.rs`, `run_parts.rs`,
  `chunk_out.rs`, `prior.rs`, `emptied.rs`, `reasons.rs`, `unmet_floor.rs`, `state_cap.rs`,
  `counter.rs`, `any_model.rs`, `build.rs`, `last_row.rs`, `notified.rs`, `clock_dtype.rs`.
- `rows.rs`, `targets.rs`, `resolvers.rs`, `summary.rs`, `span.rs`, `age.rs`, `timing.rs`.
- `rheon-core/src/clock.rs`, `model.rs`, `stats.rs` (`EwAutoCorr`), `drift.rs`.
- `polars/_check.py`; the rest of `stream.py` (`merge`, `bars`, `refresh_time`, `with_windows`).
- `bank/prior.rs` (`prior_from`): the earlier review's THY-01, IMP-01 and IMP-02 fixes were not
  re-verified.

### Checked and found sound

All by reading in the first pass. [Run later: chunk invariance and causality were run on the built library by verifier v2 and by the GAP reviewer, and both held.]

- Release under `embargo` compares two stamps as a difference on the elapsed (uncapped) clock and
  is inclusive (`Embargo::passed`, `stream.rs:323`), as TIME-RULES rules 1 and 8 require; no
  `p + delay` is formed in Rust.
- Under `label_clock` held rows are kept in label-time order with ties in arrival order
  (`partition_point` insert), released while `!now.is_before(label)`, and a row older than the
  newest learned is learned at step 0 with weight `w * decay(age)`, which is rule 3's sum.
- A row of weight 0 is scored on a copy of the clock, moves no clock, releases no held row and is
  held for nothing (`weightless.rs`, `check_labels:1302-1306`). A row with unusable features
  releases nothing; its break events wait for the next learned row.
- A null label time is scored and never learned, and counted; a label time before its row's
  clock refuses the chunk before any stream learns (`check_labels`, run on a copy of the clock).
- Diagnostics under a delay fold the prediction the row was served with (`score_pred`), at
  release; `sigma` read on a row is the value before that row (`pre_row_sigma.rs`).
- The gates (`min_settled_frac`, `min_weight`, `max_error_inflation`) withhold output only, each
  with its own reason code, and learning continues. `settled_frac = 1 - 2^(-t/h)` is unit-free
  and counts the clock of rows still held.
- Pass 1 (`schedule`) runs on a copy of the clock, so a refused chunk leaves the stream as it
  was; `pending_clock` is a running sum kept across chunks, not rebuilt per chunk.
- `rp.stream.embargo` (THY-02 of the earlier review): a float clock whose `clock + delay` rounds
  back to the clock, overflows or is not finite is refused when the plan runs; integer clocks are
  widened before the add and cast back strictly; a weight a bank cannot use is passed through
  instead of being zeroed (`stream.py:137-157, 432-510`). The fix is complete as far as read.
- PERF-01 of the earlier review (held rows): `HeldRows` is a slab with a deque of 4-byte slots,
  so a `label_clock` insert moves slots, not rows (PLAN 659).
- The lazy source feeds `collect_batches(chunk_size, maintain_order=True)` and applies the three
  pushdowns itself in a stated order; the slice is applied to the input, so the saved state is
  the state after exactly the rows pulled (`_frame.py:1069-1141`).
- `coef` written at each group's last row of a chunk is chunk-dependent by design and documented
  (`docs/explanation/chunk-invariance-and-streaming.md:28`); `coef_every` and
  `max_rows_between_coefs` make it invariant.

### Leads not confirmed

- **Chunk invariance on the built library: not run in the first pass.** [Run later by verifier v2, on a corrected script with more specs: every comparison was bit-identical.] `scratch/stream/chunk_inv.py` feeds one
  3,000-row frame (duplicate clock values, gaps past `gap_cap`, 3% null targets, 2% null
  features, 15% zero weights, three groups, a session column, label times 0 to 40 ahead) to 32
  specs (`ewridge` plain, grid with selection and averaging, weights, groups, `embargo`,
  `embargo` with `drift_action="reset"`, `label_clock`, `label_clock` with `drop_oldest`,
  windows with each delay, sessions, `on_step_back="skip"`, `half_life=inf`, every diagnostic
  on; and `rls`, `lasso`, `pa`, `ftrl`, `kalman`, `holt`, `ar`, `krls`, `sgd`, `huber`,
  `quantile`, `marginal`, `ew_cov`) in chunks of 1, 7, 1,000 and all rows, and compares every
  leaf output column by its 64-bit pattern. Of these, the sharded `marginal` flush at the end of
  each run (`stream.rs:5666-5670`) is the one place read where a chunk boundary changes what the
  model does.
- **Causality by perturbation: not run in the first pass.** [Run later by verifier v2, on a corrected script: no output moved early.] `scratch/stream/causality.py` adds 100 to one row's
  target and lists every output field that moves at a row before that label's known time, over
  28 specs (`embargo`, `label_clock`, weights with zeros, groups, sessions, windows, grids with
  selection and averaging, `drift_action="reset"`, `prior_from` under each delay, and eleven other model
  kinds). `prior_from` (`bank/prior.rs`, the earlier review's THY-01, IMP-01, IMP-02) was not read here, so its fixes are unverified by this area. [Read and run later by the GAP reviewer: the three fixes hold, and GAP-01 is what that reading found.]
- `check_labels` (`label_delay.rs:1289-1294`) copies every held row's label time into a new deque
  for every stream on every chunk and runs a second `schedule` pass, although the deque is only
  read when `max_held_rows` is set with `held_overflow="refuse"` (`:1319`). Fed one row per call
  with many rows held, that is `O(held)` per row. `oldest()` (`label_delay.rs:488-498`) is a
  linear scan through the slab on every overflow under `drop_oldest`, so a stream that sits at a
  full buffer pays `O(max_held_rows)` per row. Neither is measured; `lab_rowcost.py` would, and it was not run.
- `max_held_rows` defaults to none (`spec.rs:3128-3136`). Under `label_clock` a label time far
  ahead (a group that stops trading, a sentinel date) holds its rows for good, so the held state
  is bounded by the data and not by a setting. A default bound with `refuse` would keep the
  bounded-state rule; whether the owner wants a default here is a design question.
- TIME-RULES rule 3 says `weight_sum` "leaves out the part of the age every learned row shares,
  because that part changes no fit". That holds for a pure weighted sum. Anything absolute beside
  the sum sees `2^(embargo/half_life)` more weight than the rule's ages give: a `ridge` under
  `ridge_scale="sum"`, `prior_weight`, an explicit `min_weight`. At `embargo = half_life` that is
  a factor of 2 in the relative strength of a prior. A recorded decision; noted, not measured.
- `ljung_box_lags = 10` whatever the memory: at a half-life of 10 rows Kish's `n` is 29, and ten
  lags leave three rows per lag. The module's own figures show the level holds there on
  independent residuals, so this is about power only; not pursued.
- Per-call cost when a bank is fed one row at a time (a live feed) against 1,000: not measured.
  The earlier review's PERF-13 covers the GIL crossings per morsel.

<a id="area-bank"></a>
## Model bank, spec layer, saved state and threading (BANK)

Findings: [BANK-01 to BANK-05](REVIEW-2026-12-11.md#area-bank).

### What was read

Read at commit `47f0246`, before the built copy was ready, so nothing in this section was run on the library. Scripts are under `scratch/bank/`. [Run later: BANK-01, BANK-03 and BANK-04, by verifier v2.]

Read in full: `crates/rheon-polars/src/pool.rs`, `defaults.rs`, `gramfit.rs`, `totals.rs`, `bank/total.rs`, `bank/inline.rs`, `spec/limits.rs`; `crates/rheon-core/src/hasher.rs`, `budget.rs`, `cap_shrink.rs`.

Read in the parts named:
- `bank.rs`: 236-295 (key hashing), 460-474 and 742-746 (thresholds), 1022-1249 (`process`), 3480-3830 (the call's flow), 4940-5340 (save and load).
- `bank/groups.rs` 1-480; `stream.rs` 100-260, 1660-1990, 2960-3030; `stream/chunk_out.rs` 624-667.
- `spec.rs` 100-136, 3183-3470, 3655-3730; `spec/count_caps.rs` 1-120; `spec/kind.rs` 300-355; `spec/drift.rs` 285-330; `spec/diagnostics.rs` 841-890.
- `checksum.rs` 1-260; `envelope.rs` 1-330; `atomic.rs` 1-520; `checkpoint.rs` 1-120; `arrow.rs` 820-845 and 1147-1275; `runner.rs` 355-436.
- `rheon-core`: `clock_span.rs` 1-110, `ewcov/par.rs` 1-140, `ewridge.rs` 1960-2130, `gramfit/merge.rs` 185-290, `gramfit/ridge.rs` 70-165.
- `crates/rheon-bank/src/lib.rs` 1-80 and the outline of `bank.rs`, `ops.rs`, `checkpoint.rs`.
- Python: `polars/_bank.py` 1816-1965, `polars/_frame.py` 600-640, `gram.py` 1882-1937 and 3040-3140.
- Records: `docs/records/STATE-CONTINUATION.md` 77-92, `docs/records/PLAN-ARCHIVE-4.md` 100-145 (task 253), `docs/GRAM.md` 247-272, `docs/how-to/set-the-chunk-size.md`, `docs/how-to/use-more-cores.md` (thread tables), `bank/threads_tests.rs` (test names only).

Not read, or only grepped: `column.rs`, `env.rs`, `spec_diff.rs`, `wrong_type.rs`; most of `spec/*.rs` (`values.rs`, `checks.rs`, `models.rs`, `clock.rs`) and of `bank/*.rs` (`assembly.rs`, `cap_prepass.rs`, `fields.rs`, `refusals.rs`, `file_encoding.rs`, `drain.rs`, `prior.rs`); `rheon-core` `cap_words.rs`, `encoded_len.rs`, `tagged.rs`, `refusals.rs`, `scratch.rs`, `spec_ext.rs`, `humanfloat.rs`; the bodies of `crates/rheon-bank/`; Python `spec.py`, `_spec.py`, `_spec_fields.py`, `_spec_words.py` and the rest of `_bank.py`; `docs/records/LINKING.md`; the threading sections of `PERFORMANCE-LOG.md`. The spec layer's field-by-field validation is therefore covered only for half-lives, `lam`, the byte caps and the thread counts.

### Checked and found sound

- Thread count moves no bit: the Gram's tiles and pieces are fixed by size, not by thread count (`ewcov/par.rs`), and `gram_threads`/`shards` are left out of the saved-spec comparison for that reason.
- `runs_inline` (`bank/inline.rs`): the crossover is in work units (rows x instances x outputs x (k+1)^2 <= 1500), measured, with a feature bound; a small call never pays a pool hand-off.
- `PAR_MIN_ENTRIES = 1 << 19` for splitting one Gram: measured, and consistent with the ~13 us hand-off `pool.rs` records.
- Default thread count is `available_parallelism()` (respects cgroup quotas and affinity), bounded by `RHEON_MAX_THREADS`; counts over 1024 are refused before a pool is built; pools are shared per count through weak references.
- Two pools with Polars: rheon's pool is separate from Polars' and the one pass that waits on Polars is documented (`pool.rs:4-15`); `POLARS_MAX_THREADS` is documented as the lever for read-ahead memory.
- `run_rows` (`chunk_out.rs:645`): internal runs are cut by a 2 MiB byte budget in an odd number of 128-byte lines; derived, not a round number.
- Envelope reading (`envelope.rs`): the head is read by a bounds-checked cursor (`checked_add`, `get`), the checksum is verified before anything is decoded, a short file is "cut short" and a flipped bit is "damaged"; an enveloped file without a seal, or a legacy file from schema 71 on without one, is refused.
- Lengths from the file are not trusted: per-spec lists are length-checked before indexing (`bank.rs:5244`), and a byte array arriving as a sequence reserves at most 4 KiB ahead (`checkpoint.rs:85-87`).
- The seal is xxh3-64 over every byte before it: right for corruption (not for tampering, and not claimed to be), one pass at memory speed, fed in 64 KiB blocks after a measured 27% cost of hashing each small write.
- Atomic write (`atomic.rs`): exclusive temporary beside the target, file synced, identity re-checked, rename; `commit_durable` syncs the directory and tolerates file systems that refuse; Windows uses a write-through replace with a bounded retry. The limits are written down.
- Byte caps: `DEFAULT_TOTAL_BYTES` 1 GiB is the owner's recorded decision (2026-12-01) and the group default and ceiling are fixed fractions of it; all size arithmetic I read is saturating; refusals come before work (`count_caps.rs`, `limits.rs`).
- `max_total_bytes` accounting (`bank/total.rs`, `totals.rs`): a fresh group's bytes are counted before it opens, notices at half and at the default, growing kinds re-counted (task 624).
- `FixedHasher`: fixed seed is a recorded trade (deterministic iteration against flooding); hits are confirmed by key comparison, and maps are sorted before they are written.
- Half-life grid validation (`spec.rs:3343-3470`): `!(h > 0)` refuses NaN, zero and negatives; `lam` must lie in (0, 1]; empty grids and duplicates by value are refused; `num_label` gives distinct round-trip labels.
- Sharing across a grid inside `ewridge`: one Gram per half-life (a centred, decayed Gram cannot be shared across decays), one Cholesky per ridge value on it; sharing an eigendecomposition would pay only past roughly 25-30 ridge values (Cholesky k^3/3 against about 9 k^3).
- One partition of the rows per distinct group column, shared by every spec that uses it (`shared_group_indices`, the fix of `PERF-08` (2)).
- Arrow access goes through offset-aware arrays; a no-null `f64` column is borrowed, not copied (`arrow.rs:820-845`); integers wider than 64 bits become text keys rather than being truncated.
- Python feed (`_bank.py:1816-1965`): batches are assembled in a list (linear, no repeated concat), the generator writes closed groups in `finally`, and the binding releases the GIL around native calls (32 sites in `rheon-py`).
- Checkpoint file (`checkpoint.rs`): each stage's state is stored byte for byte as a msgpack binary inside one sealed envelope, so stages cannot stop at different rows. There is no automatic save cadence in the library, so there is no default interval to test against Young/Daly.

### Leads not confirmed

- **Half-life instances always fan out.** `stream.rs:2990-3012` runs `insts.par_iter_mut()` whenever a stream has more than one instance and the call is not inline, even when the groups already fill the pool. This is the question `gram_share` answers for Grams; whether the extra hand-offs cost anything measurable at many groups x several half-lives needs a run.
- **`PAR_MIN_ROWS = 4096`** (`bank.rs:460-474`) is justified as "a 32 KB copy, about what a rayon dispatch costs"; a 32 KB copy is 1-3 us against the 13 us hand-off `pool.rs` records, so the stated reason is off by about 5-10x. The constant may still be right; the record says it was speed-neutral.
- **`fresh_group_bytes` for wide models.** If a wide `ewridge` allocates its Gram lazily, a fresh stream's encoded size undercounts what the group will hold. Needs `total_bytes()` against a saved size after a few chunks.
- **Logical cores.** The default counts SMT siblings and efficiency cores as full cores; the measurements behind `gram_share` were on 10 fast + 4 slow cores. Dense Gram updates gain little from SMT. Unmeasured.
- **Session change by hash alone.** `prev_session` keeps a 64-bit FNV hash, so two session values that collide are one session. Recorded (review 2026-09-12 D7); only adversarial inputs would show it.
- **Unsaturated products** at `spec/drift.rs:602` and `spec/diagnostics.rs:751-753` (`decays x targets x combos` and `8 x (k + prior width)` as `u64`): I found no reachable overflow at sizes the other caps allow, but did not prove it.
- **Wording:** `clock_span.rs:68` says "256 KB" for 256 KiB (262,144 bytes).
- **A checkpoint interval guide.** With no automatic cadence, a how-to could give the Young/Daly interval `sqrt(2 x save time x mean time between failures)`; the save time is measurable from `save_bytes`. An enhancement, not a defect.

<a id="area-gap2"></a>
## Data layer: saved state, spec validation, merges and bars, the Python boundary (GAP2)

Findings: [GAP2-01 to GAP2-06](REVIEW-2026-12-11.md#area-gap2).

### What was read

Tested by run, through the Python API (the main weight of this pass):

- **Saved state and resumption.** Save mid-stream, load, continue, compare bit for bit with a
  bank that was never saved, for 37 model settings (`resume.py`). Every truncation and every
  single-byte flip of a sealed bank state (`corrupt.py`). About 114,000 mutations placed
  *under a re-computed, valid checksum* so the decoders beneath the seal are exercised, each
  loaded in a child process with a 3 GiB address-space limit and a 20 s alarm (`xxh3.py`,
  `reseal_fuzz.py`, `fuzz_cases.py`, `state/_worker.py`). Windows, `refresh_time` and pipeline
  checkpoint states the same way on a sample (`refresh_windows_test.py`). The system calls of
  a save, by `strace` (`save_steps.py`).
- **Spec validation.** A bad-value matrix (NaN, +-inf, 0, negatives, 1e-300, 5e-324, 1e300,
  wrong types, bools, strings, lists) over the numeric fields of `ewridge`, `rls`, `kalman`,
  `ew_cov`, `garch`, `sgd`, plus list-valued fields and `tdigest`/`ddsketch`
  (`validate.py`, `validate2.py`, `validate3.py`, `validate_lists.py`, `durations.py`,
  `check_json.py`).
- **Merges, bars, refresh.** `merge_test.py`, `bars_test.py`, `refresh_windows_test.py`.
- **Python boundary.** `gil_test.py`, `gil2.py`, `pyargs.py`.
- **Window row loop.** Timing only (`win_pass.py`).

Read: `crates/rheon-polars/src/atomic.rs` (whole), `envelope.rs`, `checksum.rs`,
`runner.rs:1081-1225, 2190-2260`, `bank.rs:5052-5112, 5480-5508`, `defaults.rs:1-80`,
`crates/rheon-core/src/constraint.rs:1-60`, the `save`/`check` parts of
`python/rheon/polars/_bank.py` and `_check.py`, the `merge`/`bars`/`refresh_time` docstrings in
`python/rheon/polars/stream.py`, `docs/STATE-WORKFLOW.md:100-150`,
`docs/explanation/state-and-resuming.md:100-120`, and the outline of `crates/rheon-py/src/lib.rs`.

Not read closely (exercised by run only): `checkpoint.rs`, `merge.rs` and `merge/`, `bars.rs` and
`bars/`, `refresh.rs` and `refresh/`, `spec/*.rs`, `rheon-core`'s `tagged.rs` and
`encoded_len.rs`. Not read at all: the row loop in `windows.rs` and `windows/plain.rs` (priority 5;
one timing run only). `garch`'s validation matrix says little about outputs because the 600-row
test stream is shorter than its warm-up. No signal was sent to a running fit; the Ctrl-C finding is
from reading plus a timing.

### Checked and found sound

- **Resume is bit for bit.** Save at row 2500 and at 2501, through bytes and through a file,
  continue, and compare every output column with a bank that was never saved, and (coefficient
  columns aside) with one chunk: equal for `ewridge` (plain; half-life x ridge grid with two
  targets; `window_size`; `embargo`; `label_clock`; `group`; group + embargo + window; `session`
  with `session_gap` numeric and `"reset"`; `group_close="session"`; weight + conformal + metrics +
  `se_coef`; conformal + embargo), `rls` (plain; embargo + group), `kalman` (plain; `smooth_lag`),
  `sgd` (plain; Huber + averaging), `pa`, `huber`, `quantile`, `glm`, `ew_cov` (plain; window),
  `garch`, `holt`, `ddsketch` window, `marginal`, `ftrl`, `hoeffding`, `kmeans`, `bocpd`,
  `random_cut_forest`, `krls`, `amf_regressor`, `isotonic` window, `expectile`,
  `half_space_trees`. No difference anywhere. `load_bytes(save_bytes()).save_bytes()` gives the
  same bytes. Run (`resume.py`, `save_steps.py`). Not run for want of the right arguments:
  `lasso`, `tdigest`, `hmm`, `ewm_moments`.
- **A damaged sealed state is always refused cleanly.** On a 29,585-byte bank state: all 29,585
  truncations and all 88,755 single-byte flips (three masks per byte) raise `ValueError` naming the
  cause ("damaged (bytes do not match the checksum)", "the checksum it ends with is missing or
  cut", "not a rheon bank state file, or the file is cut short"). Also refused: an appended byte, a
  doubled file, empty input, all zeros, all 0xff, and headers claiming huge maps, arrays, strings
  and binaries. Slowest attempt 12 ms, peak resident memory 97 MiB. Run (`corrupt.py`).
- **The decoders under the seal do not trust lengths.** About 114,000 single-byte mutations with a
  re-computed valid checksum, over seven bank states (`rls` + group, `ewridge` embargo + window,
  `kalman`, `sgd`, `ew_cov`, `tdigest`, a Hoeffding tree): no panic, no hang, no child killed by
  the memory limit, slowest load 11 ms. Between 55% and 70% are refused with a worded
  `ValueError`; the rest are value changes in payload floats, which no decoder can tell from a
  real state, and load and continue. A handful load and are then refused at the next chunk with a
  clean error. One leniency: a top-level map whose count is raised by one still loads. Run
  (`reseal_fuzz.py`, `fuzz_cases.py`, `fuzz_summary.py`). This confirms by run what the bank
  reviewer marked sound by reading.
- **Other state kinds.** Windows (15,140 B), `refresh_time` (267 B) and checkpoint (19,066 B)
  states: every sampled truncation and flip refused with `ValueError`; a checkpoint's stages come
  back byte-identical; a truncated stage is refused at save; a file of the wrong kind is named for
  what it is; an empty stage set is refused; no temporaries left behind. Run
  (`refresh_windows_test.py`).
- **The atomic write does what it claims.** Temp in the destination's directory, exclusive create,
  file synced before the rename, destination never removed first; `save_checkpoint` also syncs the
  directory. Run (`strace`). The gap is GAP2-03.
- **Merge.** Output equals `pl.concat(how="diagonal").sort(clock, maintain_order=True)`; chunk
  sizes 1, 2, 7, 64, 1000 and lazy input all identical, with and without `group` and `carry`;
  `carry` equals a per-group forward fill; a resumed merge equals one run for cuts at and inside a
  tie; a step back is refused naming the row, or skipped under `on_step_back="skip"`; NaN clocks
  and mixed int/float clocks refused; `0.0` and `-0.0` tie; `i64` clocks past 2**53 order exactly
  and ages are exact. Run (`merge_test.py`).
- **Bars.** rheon's imbalance bars use a fixed or caller-supplied threshold; there is no built-in
  expected-imbalance estimate, so the known runaway/collapse cannot occur inside the library. On 2M
  balanced +-1 ticks at threshold 30: 2,209 bars, mean length 905 (theory, threshold squared: 900),
  stationary by tenth of the stream (909, 909, 856, 931, 889, 982, 894, 963, 870, 848). For
  contrast, the textbook adaptive rule simulated outside the library on the same kind of stream
  collapsed to one-tick bars within about 200 bars for three seeds; a user who feeds such a column
  as the threshold will get that, which the `bars` docstring could warn about. The tick that
  overshoots: sum bars carry the exact remainder (sum of `thresholds` equals `floor(total/50)` =
  6,617 exactly); imbalance bars restart at zero and report the multiples crossed in `thresholds`
  (mean overshoot 3.11 at threshold 100 on lognormal sizes), as documented. `time_known` equals
  `time_close` on complete bars. Chunk sizes 7, 1000, 99,999 identical; save/load mid-stream equals
  one run. Thresholds of 0, negative, NaN, infinite, past 1e100 and bool are refused. Run
  (`bars_test.py`).
- **`refresh_time` and `with_windows`.** Chunk sizes 1, 7, 1000 identical; save/load mid-stream
  equals one run, including forward-looking windows (part one holds back the rows still waiting).
  Run (`refresh_windows_test.py`).
- **GIL and threads.** The GIL is released during `fit_predict` and `load_bytes` (a second thread
  ran at 76% and 113% of its solo rate). A second thread that touches a bank in mid-call gets an
  immediate `RuntimeError` ("the bank is in use on another thread") and the bank is usable
  afterwards. `threads` of 0, negative, over 1024, float, bool and string are refused in words;
  spec integers past the JSON limits are refused with the limit named. Run (`gil_test.py`,
  `gil2.py`, `pyargs.py`).
- **Window operations share work.** 1M rows: one `ewm_mean` 0.082 s; four `ewm_mean` on four
  columns at one half-life 0.088 s; mean + std + var of one column 0.094 s; four half-lives on one
  column 0.138 s; sixteen (4 x 4) 0.427 s; one `rolling_max` 0.324 s, four windows on one column
  0.752 s. Columns at a shared half-life cost almost nothing extra; cost grows with distinct
  half-lives and windows, sub-linearly. Polars' own unclocked `ewm_mean` takes 0.023 s. Run
  (`win_pass.py`; dev-wheel build, 4 cores). The loop itself was not read.

### Leads not confirmed

- **`rolling_max` at about 320 ns per row** (against 80 ns for `ewm_mean`) on a window of 40
  steps: four times the exponential operator for what a monotonic deque should do in a few
  nanoseconds amortised. Timing only; the code in `windows/plain.rs` was not read, and the windows
  reviewer may already cover it.
- **Short truncations of windows and `refresh_time` states** are refused, but with decoder wording
  ("IO error while reading marker", "unknown variant `refresh_time`") instead of the envelope's
  "damaged" message that the bank loader gives. Cosmetic; seen on a sample only.
- **`kalman` in `covariance_form="square_root"` at `p0 >= 1e300`**: the warning for a large `p0`
  recommends the square-root form; whether that form also loses the fit at the far end was not
  run.
- **`snapshot_every`** moved output values in one validation run; likely by design (TIME-01 in the
  time reviewer's file covers snapshots) and not followed.
- **`garch` under bad values**: its numeric fields are mostly refused, but the 600-row stream was
  shorter than the warm-up, so accepted values were not judged by their output.
- **`solve_every >= 2**63`** resolves to `inf` without a word; harmless if `inf` means "never", not
  checked against the docstring.
- **A top-level state map whose entry count is one too high loads** (under a valid seal). No effect
  seen; it suggests the reader takes the seal's position, not the count, as the end.

<a id="area-time"></a>
## Time, decay, windows, weights and the model contract (TIME)

Findings: [TIME-01 to TIME-04](REVIEW-2026-12-11.md#area-time).

### What was read

Read closely (every non-test line of the parts named):

- `crates/rheon-core/src/sqsum.rs` (all)
- `crates/rheon-core/src/warmup.rs` (all)
- `crates/rheon-core/src/boundary.rs` (all)
- `crates/rheon-core/src/comp.rs` (all), `ewdiag.rs` (all), `ewlagcov.rs` (all),
  `clock_drift.rs` (all), `health.rs` (all), `health_ks.rs` (all non-test)
- `crates/rheon-core/src/model.rs` lines 700-1000 (input bound, weight floor, refused step)
- `crates/rheon-core/src/clock.rs` lines 1-480, 800-905, 1460-1660 (decay, clock values, stamps, forward step)
- `crates/rheon-core/src/window.rs` lines 1-330, 1060-1120, 1625-1870, 2018-2135, 2496-2506
  (cadence, budget, thinning, the subtraction and its guards)
- `crates/rheon-core/src/ewm_moments.rs` lines 1-270 (definitions and unbiased forms, checked on paper)
- `crates/rheon-core/src/stats.rs` lines 1-330, 980-1170
- `crates/rheon-polars/src/spec.rs` lines 2600-2640, 3530-3690 (defaults that feed these modules)

Skimmed (module docs and function list only): `window_moments.rs`, `exact.rs`,
`run_length.rs`, `runs.rs`, `held_median.rs`; records `WARMUP-AND-CONVERGENCE.md`
(by grep, plus section 5), `PLAN-ARCHIVE-5.md` section 13 (the hard window's design).

Not reached: `gaps.rs` (3,575 lines), `gaps/`, `since.rs`, `since/`,
`clock_steps.rs`, `clock_span.rs`, `clock_span/`, `window/flat.rs`,
`ewm_moments/layout.rs`, `stats/`, `clock.rs` lines 480-800, 905-1460 and
1660-1952 (the step-back policies and clock health), `stats.rs` lines 330-980
(`EwQuantile`, `EwAutoCorr`), most of `window.rs` between the ranges above, and
the records `TIME-RULES.md`, `ZERO-WEIGHT-AUDIT.md`, `SPAN-INVENTORY.md`,
`CLOCK-HEALTH-DESIGN.md`. Session gaps, step-back defaults and closed-edge
ties were therefore not examined beyond what the files above show. Nothing in
this report should be taken as a statement that those parts are sound.

### Checked and found sound

- `Decay::factor` (`clock.rs:23-117`): `exp2(-d/h)` never forms `1 - lambda`; for tiny `d/h` the steady-state weight sum's relative error is about `eps/(2*delta)` (1e-7 at `delta = 1e-9`), acceptable and inherent to a recursive sum. `Lam` special cases `d == 1` and `d == 0` are exact.
- Clock deltas (`clock.rs:800-905`): integer and nanosecond clocks are differenced in integers before conversion; `seconds_of_ns` rounds twice but every edge is decided on the integer `Stamp`.
- `sqsum.rs`: scaled-exponent Kish sum; the stuck `(0, s)` state of THY-05 is fixed at HEAD (`if held == 0.0 { *s = 0; }`).
- `ewdiag.rs` and `comp.rs`: mean-form weighted Welford with a compensated mean; `FORGOTTEN`, `RESOLUTION`, `SMALL_SHARE` are consistent with the rounding they guard. `EwDiag::var` is the population-weighted form, used only for standardizing.
- `ewm_moments.rs` unbiased forms: the coefficients of `E[c_2]`, `E[c_3]`, `E[c_4]`, `E[c_2²]` in the `r_k` ratios reduce to the classical unit-weight forms at `r_k = n^(1-k)` (checked on paper).
- `warmup.rs`: the switch rule `max(n_w/n_t - 1, 2)/(n - 1) <= 0.09` is the relative variance of a variance with estimated kurtosis; `level_unsettled` is the same rule at Gaussian kurtosis (threshold 23.2). The precision need not scale with k. The count is undecayed by recorded decision, so at short half-lives the stated precision is not literally reached; documented.
- `boundary.rs` gamma = 0 series and the PDE stop rule: the residual mass that could still cross after the stop is at most about 1e-15 for gamma up to 0.49; the log-nu table's interpolation error is at most about 1.4% of `inflation - 1`.
- `health_ks.rs` exact p-values: the Gnedenko-Korolyuk form for equal sizes, the lattice recursion for unequal sizes and the Smirnov series with Stephens' correction are correct for independent samples; my asymptotic re-implementation reproduces the nominal level at zero autocorrelation.
- `ewlagcov.rs`: both legs centred on the pre-row mean; the lag-one autocorrelation bias under independence is about `-1/n_kish`, the classical value.
- `clock_drift.rs`: West's weighted update with the forgotten branch; the THY-22 cancellation is fixed (`usable_clock`).
- `model.rs:782-822`: `INPUT_BOUND = 1e100` and `WEIGHT_FLOOR = 1e-100` leave `weight * feature²` at most 1e300, inside the double range; negative weights are refused at the bank (`crates/rheon-polars/src/bank/columns.rs:235`) and are a no-op in core release builds.
- `gap_cap` has no default and is required with a clock (`crates/rheon-polars/src/spec.rs:2600-2640`): the right decision, since no unit-free default exists.
- `health.rs`: fast and slow moments at h and 4h; `spread_ratio` and `mean_shift` are dimensionless as defined.

### Leads not confirmed

- `window.rs:1674` `EMPTY_FRACTION`: under `half_life=inf`, one earlier row whose weight is more than 1e12 times a later window's weight makes every later window read as empty for the rest of the stream (derived from the guard; not run; weights of that ratio are inside the accepted range). TIME-01's change removes the guard.
- `boundary.rs`: the variance-estimation inflation is derived at gamma = 0 and applied at every gamma; whether the ratio holds at gamma near 0.45 was not tested.
- `clock_drift.rs`: the drift slope is reported whenever `C_aa > 0`, with no gate on its own uncertainty; a slope from two or three rows is noise. Not followed to its consumers.
- `stats.rs:980-1170` `SlotMetrics`: `r2 = 1 - mse/var_y` compares out-of-sample error with an in-sample variance, an optimism of order `1/n_eff` in the benchmark's favour; small, not pursued.
- `model.rs` `refused_step` tests `usable(weight)` rather than `usable_weight`; the floor is applied by the plumbing before the core is reached, so a core-only caller could pass a weight of 1e-200. No reachable path was found.
- `min_weight` is compared with the weight sum, not the Kish count, so it depends on the weight column's scale and the arrival rate: on record in `docs/records/WARMUP-AND-CONVERGENCE.md` section 5.1 as a kept default; not reopened.
- The unread files listed under Coverage, in particular the step-back policy defaults (`on_clock_reset`, `min_backwards_jump = 0.0`) and session gaps in `gaps.rs`.

<a id="area-ts"></a>
## State-space and time-series models (TS)

Findings: [TS-01 to TS-05](REVIEW-2026-12-11.md#area-ts).

### What was read

Read closely:
- `crates/rheon-core/src/kalman.rs`: header 1-585, `KalmanCfg` and `validate` 597-905, `q_into`,
  `weight_scale`, `readout_weight`, `q_scaled_into` 1720-1830, `transition`, `add_process_noise`,
  `covariance_now` 2317-2410, sizing 2462-2595, `prior_quad` 2620, row helpers 2870-3040,
  `step_as` 3610-4047
- `kalman/horizons.rs` (whole), `kalman/innovation.rs` (whole), `kalman/smooth.rs` header, slot
  build, `pass_one`, `pass`, `smooth_observe_in`
- `kalman/nonlinear.rs` header, `KalmanObs` defaults and `validate` (1-680)
- `holt.rs` 1-200, `holt/ets.rs` 108-180, 600-700, 759-856
- `sarima.rs` 1-300, `sarima/est.rs` 1-330 and 995-1330 (the start's gate and the recursive step)
- `ar.rs` 1-180 and 397-705 (`select_order`, `chosen_variance`)
- `vector_ar.rs` 1-140, `vector_ar/fit.rs` 1-140 and 300-565, `vector_ar/reads.rs` (whole)
- `spectral.rs` 1-345, 695-935, 1240-1290
- `stl.rs` 1-260, `stl_ring.rs` (whole)
- `python/rheon/_spec_kalman.py` (parameters and Notes), signatures and defaults of the other
  five builders through the census
- records `FIXED-LAG-SMOOTHER-DESIGN.md` (section 3), `SEASONAL-DESIGN-489-490.md` (the kernel
  method), PLAN tasks 150 and 211 (in `PLAN-ARCHIVE-2.md` and `-3.md`), the census of constants

Skimmed: `NONLINEAR-FILTERS-DESIGN.md`, `docs/models/regression.md` (by grep), `CHANGELOG.md`,
`ENHANCEMENTS.md` and `WARMUP-AND-CONVERGENCE.md` (by grep for each finding).

Not reached: `kalman/forms.rs` (the square-root form), the body of `kalman/nonlinear.rs` past
line 680 (`eval_ukf`, the iterated step, `MAX_NEWTON_STEPS`), `sarima/poly.rs`, `series.rs`,
`transform.rs`, the optimizer and grid in `sarima/est.rs` 330-995, `ar/settle.rs`,
`vector_ar/settle.rs`, `spectral/settle.rs` and the windowed spectral code, `holt.rs` past line
200, the heuristic start in `holt/ets.rs`, the bodies of `_spec_trend.py`, `_spec_sarima.py`,
`_spec_ar.py`, `_spec_vector_ar.py`, the records `ETS.md`, `ARIMA-DESIGN.md`,
`VECTOR-AR-DESIGN.md`, and the guides under `docs/models/` other than by grep.

### Checked and found sound

- `kalman` at regular spacing: `q·D²` does match EW-RLS's gain (0.05394 against 0.05394 at
  `D=4, h=50`; 1.3% short at `D=h`, 4.2% at `D=5h`), as task 150 claims; TS-01 is about every
  other spacing.
- The covariance update `P − g(Pz)ᵀ` written pairwise is symmetric by construction, and the
  `lost_definiteness` check with a re-size is a sound repair for the plain form; the square-root
  form exists for those who need more.
- The diffuse intercept's first step is Durbin and Koopman's exact one (section 5.2), not a large
  finite variance.
- The calibrated noise is the EW mean of `e²/s` with `s = zᵀP⁻z + 1/w`, the consistent estimator
  under the noise-units form; the gain's `s` uses the pre-row variance, so `loglik` and `mahal`
  are out of sample.
- UKF defaults `α=1, β=2, κ=0`: exact for a quadratic at `n=1` (the covariance weight `β` on the
  centre restores the fourth moment, `β=2` for a Gaussian). The default scalar-index rule's three
  Gauss-Hermite nodes (`±√3σ`, weights 1/6, 2/3, 1/6) are exact to degree 5, which is the right
  cost for a scalar link. Nonlinear families require an explicit `q`, which is honest.
- AIC, BIC and HQIC with Kish's `n`: `E[RSS_w/W] = σ²(1 − k/n_kish)` under EW weights, so Kish's
  `n` is the sample size the optimism is written in (TS-02 is the next term, not this).
- `ar`'s `kish − k < 1` guard (THY-17's fix) and `vector_ar`'s `df < k` are in place.
- `vector_ar`: `Cov(vec B) = S⁻¹/n_kish ⊗ Σ_u` with `Σ_u = SSE·n/df`; the Wald, F and LR forms,
  the orthogonalised impulse responses, the delta-method standard errors (Lütkepohl 3.7.5 and
  3.7.8) and the variance decomposition follow the reference; stability is read from the
  companion's eigenvalues.
- `spectral`: the periodogram's scaling matches scipy's density; the generalised Lomb-Scargle
  form is Zechmeister and Kürster's; THY-27's fix (the anchored `yy`) is in place.
- `holt`/ETS: the damped forecast `l + φ_s·b` with `φ_s = φ(1−φ^s)/(1−φ)` is invariant to the
  clock's unit; the multiplicative guard refuses a level or factor at or below zero instead of
  clamping; warm-up gains are the line fit's, not a row count.
- `sarima`: the gate from the buffered start to the recursive step is written in uncertainty
  (Newton decrement, standardized standard error, distance from the bound, a likelihood-ratio
  test whose level is spent over the tries), not in rows; the statsmodels PACF transforms are the
  standard way to stay stationary and invertible.
- `stl`: defaults are Cleveland's and statsmodels'; the refit per emission is known, and the
  linear kernel method that would remove it is already designed in
  `SEASONAL-DESIGN-489-490.md` and recorded as not built.

### Leads not confirmed

- `sarima`'s recursive step with `enforce_invertibility=False` has no projection: if the MA
  polynomial leaves the invertible region the gradient filters `1/C(B)` diverge. Read in
  `sarima/est.rs:1257-1316`; I did not trace whether a guard elsewhere stops it.
- `sarima`'s recursive step has no bounded-influence form and no forgetting (the header says so);
  one outlier moves the parameters by `gain·e·ψ` unbounded. A Huber `ψ` on the standardized
  innovation is the usual answer. Documented limitation, not checked for size.
- `sarima/est.rs` solves the Gauss-Newton system by Cholesky on every row, `O(n³)`; a
  rank-one update of the inverse or the factor is `O(n²)`. `n` is small (p+q+P+Q), so the gain
  may be nothing.
- `kalman` under `share_p` with tied timestamps and staggered nulls: `same_instant` is kept per
  covariance and `wn` per target (`kalman.rs` around `:3955`); whether THY-10's repair is complete
  for a target that is null on the first row of a tied instant was not traced.
- `kalman`'s fixed dispersion (default 1) for the Gamma and Tweedie observation families could be
  estimated from Pearson residuals, as the Gaussian noise is; not checked what a wrong dispersion
  costs the intervals.
- `kalman`'s `loglik` and `mahal` are Gaussian in the estimated noise; with a young noise
  estimate the predictive is Student's t and the early `mahal` values are too large. Size not
  measured.
- `spectral`'s EW window has a Lorentzian main lobe with slow side-lobe decay (6 dB an octave of
  offset), and no peak test is offered (Fisher's g, or the Lomb-Scargle false-alarm level); a
  cascaded (two-pole) EW window would cut leakage at one more complex state a frequency. Not
  simulated.
- `vector_ar` writes Granger p-values on every row; read sequentially they are not level-α over
  the stream. The docs may already say so; not checked.
- `VectorArFit::mean` (`vector_ar/reads.rs`) refuses only an exactly zero pivot in `(I − ΣA)`;
  a near-unit-root system returns a huge mean silently. Not reproduced.
- The legacy `NoiseBasis` (median of the first three squared innovations over the χ²₁ median) is
  biased at three rows; it is reached only by states saved before the noise-units form.

<a id="area-glm"></a>
## GLMs, robust and quantile regression, gradient learners, calibration and conformal prediction (GLM)

Findings: [GLM-01 to GLM-05](REVIEW-2026-12-11.md#area-glm).

### What was read

Read closely
- `crates/rheon-core/src/family.rs` (whole).
- `glm.rs`: module header (1-495), constants, `predicted_mean`, `objective_with`, `score_along`,
  `refit_fit` (3063-3279), the ridge/penalty helpers; `glm/level.rs` (whole).
- `conformal.rs` (1-696), `conformal_variants.rs` (non-test code), `clock.rs` `Decay::factor`.
- `calibration.rs` (`Calibration`, `Coverage`), `scores.rs`, `class_metrics.rs`, `gw_metrics.rs`
  (`step_with`, `stat_with`).
- `robust.rs`: header, constants, `row_update`, `leans`, `solve_centred`, `band_system_into`,
  `band_scales_into`; `robust/norms.rs` (whole).
- `sgd.rs`: header, constants, schedule and step-cap helpers, the rate selection in
  `step_row_into`; `sgd/variants.rs` (whole non-test).
- `ftrl.rs`: header, `penalties`, `weight_of`, `teach`. `pa.rs`: header and the per-row step.
- `expectile.rs`: header and constants. `huber_refit.rs`: constants and the convergence rule.
- `isotonic.rs` header and constants, `isotonic/blocks.rs` header and `TIE`.
- Builders: `_spec_robust.py` (huber), `_spec_gradient.py` (sgd rate docs), `_spec_glm.py` (ridge
  and decay notes), `ftrl` in `_spec.py` (3056-3340). `tests/api_surface.txt` resolved defaults.
- Records: `CONFORMAL-STEP.md` (first 150 lines), `ISOTONIC-DESIGN.md` (the bound and the
  questions), PLAN entries 207, 215, 569, 607 and the 2026-09-29 FTRL decision (by grep).

Skimmed
- `ewclass.rs` (header, `score`, the ridge), `calibration/clock_hac.rs` (header only).

Not reached
- `glm/cadence.rs`; the bodies of `glm.rs` between about 1500 and 3000 other than those named
  (`learn`, `prox_learn`, `run_refit`, `guard_root`, `prox_root`); the body of `expectile.rs`;
  the bodies of `huber_refit.rs` and `robust/quantile_refit.rs`; `sgd.rs` `step_row_into` beyond
  the rate selection, and its gain gate (`GAIN_*`, `PROBE_*`, `REST_WEIGHT`, `WAKE_SPREADS`);
  `ewclass/settle.rs`; `isotonic/exact.rs`, `isotonic/fit.rs`; `_spec_expectile.py`,
  `_spec_class.py`, `_spec_isotonic.py`; `docs/records/HUBER.md`, `WARMUP-AND-CONVERGENCE.md`,
  `docs/CALIBRATION.md`, `docs/explanation/robust-scale.md`, `docs/models/`.
  Nothing is claimed about these.

### Checked and found sound

- `huber`: default `delta = 1.345` in units of `s`, `s = EW median|e| / 0.6744897501960817`
  (consistent at the Gaussian, 50% breakdown); the weight is read from the prior residual.
  Redescending norms' constants and weight formulas match their definitions (`norms.rs`).
- `quantile`: the in-band target `y + 2h(τ − ½)` and the out-of-band nudge solve the score
  equation of the uniform-kernel smoothed check loss; the band floor `(k/n)^(2/5)` is conquer's
  rate; the smoothing bias at `quantile_eps = 0.2`, `τ = 0.99`, Gaussian is about 0.016 σ.
- Refit stops are relative, not absolute: `huber_refit` `REFIT_TOL·s + REFIT_ROUNDING·|fitted|`,
  `expectile` `max(1e-12·s, 8ε·max|fitted|)`, `PIVOT_FLOOR` relative to the largest diagonal.
- `glm/level.rs`: Poisson is identified at `Σy ≥ 16`, binomial at `n·ȳ(1 − ȳ) ≥ 16`
  (`SE(g(ȳ)) ≤ 1/4`), by hand.
- `family.rs`: logit weight and score formed from `e^(−η)`; `ETA_CLIP = 30` is far inside what
  `exp` can hold.
- `sgd/variants.rs`: `optimal_rate` is scikit-learn's formula; the invariant step is
  Karampatziakis and Langford's closed form; Tsuruoka's cumulative clip as published.
- `ftrl` at `half_life = inf`: the closed form is McMahan's; `teach`'s overflow bound is sound.
- `conformal.rs`: the multiplier recursion's long-run coverage bound (telescoping) holds as
  stated; the delay-aware `auto` rate is the stability bound it claims. The weighted p-value with
  the row's own weight is weight-scale invariant.
- `calibration.rs`: the Mincer-Zarnowitz Wald `(n − 2)·[(ȳ − p̄)² + (b − 1)² c_pp]/s²` is the
  restricted-minus-unrestricted sum of squares over the residual variance; `Coverage`'s lagged
  products decay correctly (`λ²` on the sums, `λ` on the ring).
- `gw_metrics.rs`: `Γ_l` accumulates `ω_t ω_{t−l}/λ^l` and the statistic multiplies `λ^l` back;
  the Kish sizes for the mean and for the variance are the right ones.
- `scores.rs`: Winkler's `2/α`; pinball; `binary_log_loss` clamps at ε (its `log(1 − p)` in place
  of `log1p(−p)` costs at most 1e-16 absolute).
- `isotonic`: block repair argument (a block not holding the changed point never splits) and the
  exact tie-break at `16ε` relative.
- `pa`: steps are the three published formulas; a weight above 1 counted as 1 is right for a
  projection.

Recorded decisions seen and left closed: log-link predictions withheld past `|η| ≥ 30`
(review 584 M10-15); conformal default rate 0.05 and the rejection of AgACI/SAOCP
(`CONFORMAL-STEP.md`); PA-I `C` relative to the target's spread, built, measured and not merged
(task 207); `isotonic`'s refusal at the cap with rounding as the remedy (`ISOTONIC-DESIGN.md`
question 5); `ftrl`'s pace after a break (task 278).

### Leads not confirmed

- `SignedConformal` at the same `rate` has half the loop gain of the symmetric tracker (`φ(z)`
  against `2φ(z)`), so the asymmetric interval adapts at half the speed for the same noise; a
  trade rather than a defect, not measured.
- The conformal multiplier's time constant `1/(rate·2φ(z))` rows (97 at 90%, about 690 at 99%,
  about 5,600 at 99.9%) is independent of the model's half-life; the default was kept on
  measurement, and I have no new measurement.
- `sgd` `optimal` uses `alpha = l1 + l2` as the strong-convexity constant, though only `l2`
  supplies curvature, and its step counter never decays (scikit-learn's behaviour, copied).
- `sgd` `average` at `half_life = inf` averages from the first iterate (no burn-in).
- `pa` at its defaults (`pa1`, `C = 1`) is normalized LMS at step 1 whenever `loss/|z|² < C`,
  which is every row for a target of spread well under `k + 1`: excess error about equal to the
  noise (the `k ≥ 100` rows of `sgd_rate.py` show the same regime). Inherent to PA and adjacent
  to the closed task 207, so not reopened.
- `glm`'s level test uses Kish's (reliability) size while the fit treats weights as frequencies.
- `robust` `floor()` counts `k` rows a coefficient, necessary but not sufficient for a
  determined fit; THY-25 already covers the unweighted count.
- `Calibration`/`Coverage` under a horizon use Bartlett weights at `L = 2h`; for fully
  overlapping `h`-step errors (autocorrelation `1 − l/h`) the Bartlett taper recovers about 5/6
  of the long-run variance, so statistics run about 10% high. `Sandwich` is another area
  (THY-13); not checked against the code.
- `class_metrics`: ECE is the plug-in estimator on equal-width bins (biased upward at small bin
  counts); ROC-AUC treats t-digest centroids as point masses. Neither measured.
- `ewclass`: the pooled matrix is `Σ π_c C_c` at the classes' biased moments rather than the
  `(n − C)` pooled estimate; the difference is `O(C/n)` and was not followed further.

<a id="area-vol"></a>
## Volatility, point processes, distribution fits and special functions (VOL)

Findings: [VOL-01 to VOL-06](REVIEW-2026-12-11.md#area-vol).

### What was read

Read closely:
- `crates/rheon-core/src/garch/fit.rs`, `garch/filter.rs`, `garch/dist.rs`, `garch/math.rs`,
  `garch/series.rs`, most of `garch/horizons.rs`, `garch.rs` lines 1-700
- `crates/rheon-core/src/realized.rs` lines 1-330, `realized/series.rs` (learn and read paths)
- `crates/rheon-core/src/rcov.rs` lines 1-530 and 1040-1330 (noise, sparse IV, bandwidth, estimate)
- `crates/rheon-core/src/special/normal.rs`, `special/bessel.rs`, `special/gamma.rs` (most),
  `special.rs` lines 1-330
- `crates/rheon-core/src/root.rs` (design and constants), `tails.rs`, `dcc/rows.rs`
- `crates/rheon-core/src/dist_fit/t_fit.rs` lines 1-330, `student_t.rs` (ES), `ged.rs` (ES, info),
  `johnson_su.rs` (density, ppf, ES), `nig.rs` (density, scores)
- records `REALIZED.md`; PLAN tasks 548 and 587, CHANGELOG, ENHANCEMENTS and
  WARMUP-AND-CONVERGENCE by grep

Skimmed: `dcc.rs` (docs, cfg), `dcc/fit.rs` (header), `hawkes.rs` (docs and outline),
`power_variation.rs` (docs), `dist_fit.rs` (header, validation), census of constants and Python
defaults for the area.

Not reached: `garch/optim.rs`, `garch/guard.rs`, `garch/linalg.rs` (beyond the helpers the step
calls), `garch.rs` 700-1271, `dcc/region.rs`, `dcc/mat.rs`, the body of `hawkes.rs`,
`power_variation/series.rs`, `special/beta.rs`, `special/lanczos.rs`, `dist_fit/fit2.rs`,
`fit4.rs`, `skew_t.rs`, `skewt_fit.rs`, `start.rs`, `trusted`, `lattice`, `lognormal.rs`,
`gamma.rs`, `weibull.rs`, `ged/fit.rs`, the quadrature and quantile solve of `nig.rs`, the Python
builders line by line, and the records `GARCH-DESIGN.md`, `GED-GUARD.md`, `HAWKES.md`,
`POWER-VARIATION.md` (grepped only).

### Checked and found sound

- `rcov`: `c* = (144/0.269)^(1/5) = 3.5134` and `H = c* ξ^(4/5) n^(3/5)`; the mean of H over
  features; Parzen weights at `h/(H + 1)`; pre-averaging's residual noise bias at its `k_n`
  negligible.
- `realized`: `BNS_THETA = π²/4 + π − 5`; `PRODUCT_REL_VAR = π²/4 + π − 3` re-derived; `TV_SCALE`,
  `TQ_SCALE`; Lee-Mykland's local variance is a correctly normalised weighted mean; `TQ/BV²` is
  insensitive to the count factor to first order.
- `garch`: the Gaussian LR's χ²₂ reference with β unidentified is close and slightly
  conservative (Rice's formula over `atanh(1 − 1e-4)`: about 4.4e-4 against 5e-4 at 15.2);
  GJR with skew-t is refused where `E[z² 1(z<0)] ≠ ½`; the step with the row's own outer product
  in `H` is self-limiting (`a q /((1 − a) + a q) < 1`); EGARCH's closed-form forecast assumes
  normal z and EGARCH admits only normal; Hansen skew-t density and scores; the targeted branch's
  ARMA standard error allows for kurtosis.
- `dist_fit`: Student-t ES `−(1 + η t²)/(1 − η) · f(t)/α`; GED ES and information (finite
  location information needs ν > ½, bound 0.55); Johnson SU ES re-derived from
  `E[sinh((Z − γ)/δ) 1(Z ≤ a)]`; boundary laws `½χ²₀ + ½χ²₁` (2.7055) for t against normal and
  `½χ²₁ + ½χ²₂` (5.1384) for skew-t against normal; non-finite levels refused at validation.
- `special`: scaled Bessel K₀, K₁ within 6 ulp across 1e-6 to 1e9 (`bessel_check.py`);
  `student_t_sf`'s Cornish-Fisher branch is reached only at ν ≥ 5e5.
- `root.rs`: ITP with κ₁ = 0.2/(hi − lo), n₀ = 1; the evaluation bound follows from the
  tolerance; a root is withheld, never clipped, at the cap; no caller in the core uses the
  absolute default `2e-12`, so its scale dependence reaches no model.
- `tails.rs`: Pébay's weighted central updates; JB at Kish's size is the right variance scale for
  a weighted mean of iid terms.
- `hawkes`: the `G₀` integration-by-parts identity re-derived; negative excitation and the
  intensity's floor at 0 are recorded choices (`docs/records/HAWKES.md:124`).
- `dcc`: the admissible set `a + b + δg ≤ 1 − 1e-4` is where the intercept is positive
  semi-definite; the per-row `O(p k³)` is inherent to the expected information; the row's scratch
  is reused.

### Leads not confirmed

- `dcc`'s LR gate against constant correlation uses the same χ² cut; for elliptical heavy tails
  the score's variance is inflated by about κ/3, so VOL-02's argument likely carries over. Not
  simulated.
- The Gaussian LR's level at 64 rows still needs a run. [The full GARCH start's false-pass rate under heavy tails was measured later by verifier v4; see VOL-02's bold lines in the review.]
- `tails.rs`: JB against χ²₂ at small Kish sizes is known to be badly sized (the kurtosis term
  is skew and has mean −6/(n + 1)); whether a p-value is formed from it downstream was not
  traced.
- `garch/fit.rs:31-39`: the backcast ignores row weights (it matches `arch`); effect under
  non-unit weights not examined.
- `hawkes`: no branching-ratio bound on the unconstrained least-squares fit; whether any output
  (for example a long-run rate) divides by `1 − ‖α/β‖` was not traced.
- Not examined at all: `garch/optim.rs` stop constants (`RIDGE`, `UNSEEN`, `STALLED`),
  `garch/guard.rs`, the NIG quantile solve beyond THY-09, skew-t ES, `dist_fit/start.rs`
  (`START_SE = 0.25`), the trusted-share rule, `special/beta.rs`, `ln_gamma` against a
  high-precision reference, and agreement of the Python builders' defaults with the core's.

<a id="area-cov"></a>
## Covariance, shrinkage, PCA, dependence, correlation-change tests and kernel RLS (COV)

Findings: [COV-01 to COV-05](REVIEW-2026-12-11.md#area-cov).

### What was read

Commit `47f0246`. Written before the built copy was ready (COV-01, COV-02 and COV-03 were run later, by verifier v4), so every "reproduced" below is an
independent numpy re-implementation of the cited lines, run with `python3 -I`; scripts are under
`scratch/covariance/`.

Read closely, per-row update through to the emitted value:

- `crates/rheon-core/src/ewcov.rs` (update, bias factor, shrunk view, intensity, Mahalanobis and
  log-density, PCA refresh and cadence, config validation), `shrink.rs` (all).
- `krls.rs` (to line 1077), `krls/ald.rs` (all), `krls/kernel.rs` (all).
- `streampca.rs` (header, the three learners, the eigenvalue-separation gate, the Oja rate gate).
- `corrchange.rs` (header, config, constants, the three detectors' statistics and boundaries).
- `dependence.rs` (to 330), `dependence/ranks.rs` (Spearman, xi, tie averaging),
  `dependence/mi.rs` (`mi_from_slice`), `crates/rheon-polars/src/spec/dependence.rs` (bin default).
- `python/rheon/_spec.py` `ew_cov` docstring, `_spec_krls.py` (to 120), `_spec_dependence.py`
  (measures, bins, xi), `python/rheon/corr.py` (`shrink`, `mp_edge`, `mp_density`, `signal_share`,
  `fisher_se`).
- Records: `STUDY-505-502-PCA-KRLS.md` (KRLS cap rule, sparsification), `DEPENDENCE-DESIGN.md`
  (grep), `PLAN.md`, `CHANGELOG.md`, `ENHANCEMENTS.md` (grep only), the 2026-12-05 review table.

Read at header level only: `deco.rs` (the module header, 1-120).

Not reached: `deco.rs` body and `deco/level.rs`, `spread.rs`, `krls/window.rs`, `krls/digits.rs`,
the `ewcov/` submodules (`diag`, `held`, `lower`, `merge_bound`, `par`, `rounding`, `settle`),
`corrchange/crit_table.rs`, the rest of `dependence/mi.rs` (rings, resum), `_spec_pca.py`,
`_spec_deco.py`, `PCA-DESIGN.md`, `EWM-MOMENTS-DESIGN.md`. Nothing below speaks for those files.

### Checked and found sound

- EW covariance update (`ewcov.rs:1577-1673`): weighted Welford in mean form with the exact cross
  term `a b d d'`; symmetric by construction (packed triangle), PSD up to rounding.
- `unbiased_factor` (`ewcov.rs:812-828`): `W^2/(W^2 - Q) = n/(n-1)` at Kish's `n`, NaN inside a
  `64 eps` margin instead of a blown-up ratio; one row reads no variance.
- Shrinkage intensities read Kish's `n`, not `W` (`ewcov.rs:3277-3293`): free of the weights' units.
- Ledoit-Wolf `delta`, `beta`, the clamp `0 <= beta <= delta` and `s` in `[0, 1]`
  (`shrink.rs:165-181`) against the 2004 paper, by hand.
- OAS (`shrink.rs:188-207`) is Chen et al. Eq. 23 with the `2/p` terms, clipped at 1, by hand.
- `Fourth`'s recursions for `E|z|^4` and `E[|z|^2 z]` under a moving mean (`shrink.rs:338-389`):
  re-derived, exact.
- Precision by Cholesky with a trace-relative jitter ladder; `precision_prior` enters as
  `prior * scale` and fades with the data's weight (`ewcov.rs:3472-3503`).
- Partial correlations from the precision matrix; PCA sign continuity and descending order.
- Miller-Madow term with Kish's `N_e` (`mi.rs:174-186`): `-1/2 sum Var(p_i)/p_i` re-derived for
  weighted proportions.
- xi tie averaging (`ranks.rs:532-583`): the expectation over tie breaks re-derived by hand.
- Anderson's eigenvalue-equality gate in `streampca.rs:803-832` (df 2, `N - 1`, kurtosis scale)
  and the Oja rate gate `lr * gap / tr > 1/2` (`streampca.rs:837-842`).
- `sequential` detector's variance `b + b^2` of the Fisher-z CUSUM and the cap on `rho`
  (`corrchange.rs`): re-derived.
- Bonferroni as the default `alpha_adjust`: the `changed` flag is the same under Holm, which is
  offered for the per-pair reading.
- KRLS ALD admission (`krls/ald.rs:408-413`): relative threshold `max(nu, 1e-12) * k(x, x)` plus a
  rounding bound, in whitened coordinates; ridge is re-imposed at each decayed solve rather than
  decayed, which is the right reading of a fixed penalty.
- `deco` header: the level as a ratio of averaged numerator and denominator (not the mean of the
  biased per-row ratio) and the `n_e > 5` gate from the fourth moment of a Student-t.

### Leads not confirmed

- Miller-Madow under decay counts a cell as occupied while its decayed weight is above 0, which
  never ends, so the count grows with the length of the stream. Simulated
  (`scratch/covariance/mm_decay_occupancy.py`): the drift is at most 0.01 nats
  on a true 0.73 to 1.30 at `rho = 0.9` to `0.98`, 200-row half-life, 2,000 to 200,000 rows, and a
  thresholded count was no better. Not a finding.
- Ledoit-Wolf and OAS use `n` where the mean is estimated (`n - 1` centred rows). This matches
  scikit-learn and moves `s` by `1/n`; not pursued.
- `loglik` is a plug-in Gaussian density, not the predictive Student-t with `n_kish - k` degrees of
  freedom; it overstates the density of typical rows when `n_kish` is a small multiple of `k`.
  Read only, effect not measured.
- Refusal texts at `ewcov.rs:2633-2647` suggest `precision_prior` "such as 1e-6", an absolute
  number in the features' squared units; a share of the mean variance would be unit-free. Not
  checked against how the prior is scaled at use.
- Decayed KRLS refactors the dictionary Gram at `O(m^3/3)` on every learned row
  (`krls/ald.rs:320`; the guide measures 83 against 6.7 microseconds at 100 atoms). A cadence like
  `solve_every`, or a warm-started iterative solve, would recover most of it. The cost is
  documented and the cause (a fixed ridge is a full-rank change under decay) is real, so left as a
  lead.
- KRLS defaults `gamma = 1/n_features`, `nu = 1e-3`, cap by "stop admitting": the study record
  (`STUDY-505-502-PCA-KRLS.md`) shows the dictionary is then the first `max_atoms` rows and
  records the choice against replacing atoms; the docstring states gamma's unit dependence. On
  record, not reopened.
- `monitor`'s Bartlett bandwidth `floor(ln T)` is small against the usual `T^(1/3)` rules under
  serial dependence; the record gives the measured size inflation and the owner's decision.
- Windowed Spearman and xi re-sort the window at each refresh (`O(W log W)`); a maintained sorted
  order would make a refresh `O(W)`. Not measured.
- `krls/window.rs`, `krls/digits.rs`, `spread.rs`, `deco/level.rs` and the `ewcov/` submodules were
  not reached.

<a id="area-reg"></a>
## Regimes, clustering, change-point and drift detection, sequential tests (REG)

Findings: [REG-01 to REG-06](REVIEW-2026-12-11.md#area-reg).

### What was read

Read closely (the arithmetic re-derived or re-implemented):

- `crates/rheon-core/src/drift.rs` (Page-Hinkley), `drift/detector.rs`, `drift/cusum.rs`,
  `drift/ddm.rs`, `drift/eddm.rs`, `drift/kswin.rs`, the header and bound of `drift/adwin.rs`;
  the defaults in `crates/rheon-polars/src/spec.rs:3699-3713` and the call in
  `crates/rheon-polars/src/stream.rs:5130-5170`.
- `crates/rheon-core/src/seqtest.rs` (all non-test code).
- `crates/rheon-core/src/boundary.rs` (all non-test code) and its caller in `corrchange.rs:815-821, 959-990, 2014-2030`.
- `crates/rheon-core/src/bocpd.rs`: module doc, config, `DataPrior::of`, `scatter`, `log_predictive_student`,
  the read/learn step, `prune`; `bocpd/hazard.rs`; `python/rheon/_spec_changepoint.py`.
- `crates/rheon-core/src/cluster/gmm.rs`: update, pooled tied form, `read_checked`, `try_start`, `normalize`,
  `identified`; `python/rheon/_spec_cluster.py` (the gmm builder).
- `crates/rheon-core/src/hmm.rs` (module doc), `hmm/stabilized.rs` (first 200 lines and the constants),
  `hmm/smooth.rs`, `hmm/options.rs`; `python/rheon/_spec_regimes.py`.
- `crates/rheon-core/src/breaks.rs` (lines 1-130, 520-632, 1040-1170).
- Records: `docs/records/GMM-DESIGN.md` (1-140), `REVIEW-2026-11-23-OUTCOMES.md` (DRIFT rows),
  `PLAN.md` tasks 447, 508, 587, 641, 655, `docs/DIAGNOSTICS.md` (drift sections), `docs/how-to/detect-a-break.md`.

Skimmed only, or not read (no finding here should be taken as clearing them):

- `cluster/kmeans.rs`, `cluster/micro.rs`, `cluster/summary.rs` (constants listed, bodies not reviewed).
- `hat/` (only confirmed it uses ADWIN at `drift_delta = 0.002`; the tree logic is not this area's).
- `hmm/factor.rs`, `hmm/conjugate.rs`, `hmm/spherical.rs`, most of the `hmm.rs` body, the body of `drift/adwin.rs`
  (bucket compression), `bocpd/extras.rs`, `bocpd/held.rs`, the `seqtest` builder in `_spec.py`,
  `docs/records/CLUSTERING.md`, `REGIMES-EARLIER-FIGURES.md`.

### Checked and found sound

- `seqtest.rs`: the Krichevsky-Trofimov sign-betting e-process. Stakes are predictable (set before the row),
  clipped inside (−1, 1), wealth is never decayed, so Ville's inequality holds at any stopping time.
- `bocpd` Student-t predictive: degrees of freedom `νₙ`, scale² `ψₙ(κₙ+1)/(νₙκₙ)`, `ψₙ = ψ₀ + S + κ₀n/κₙ(x̄−μ₀)²`
  match the normal-inverse-gamma result; at the default `ν₀` the prior's mean variance is the warm rows'
  covariance as documented. Warm rows report nothing before they are read (out-of-sample holds).
- `bocpd` un-renormalised log joint and the per-run mass prune: no precision loss on any stream length that
  fits in memory.
- `bocpd/hazard.rs`: the negative-binomial hazard as a `k`-term ratio is algebraically the stated
  `P(L = r+1)/P(L ≥ r+1)`; `k = 1` reduces to the constant hazard.
- `hmm/stabilized.rs` winsor constants (a = 2.3761, κ = 0.9686): recomputed, 95% Gaussian efficiency.
- `hmm` filter-based online EM: the true parameters are a fixed point (tower property over the filtered joint).
- `gmm` `normalize` (max-shifted log-sum-exp) and the pooled tied update (`gmm.rs:411-458`): algebra checked;
  every term is a weight times a square, as the module doc says (the fix of THY-23 holds).
- `breaks.rs` `cusum_null`: the share `r = h_m/(h_m+h_c)` re-derived.
- `drift/cusum.rs`: the documented ARLs match Siegmund (469 two-sided at k = 0.5, h = 5).
- `drift/adwin.rs`: the cut bound is the paper's Bernstein form with `δ' = δ / ln(width)`.
- `drift/kswin.rs`: the exact critical count (per-test size 0.0025 ≤ 0.005 at the default).

### Leads not confirmed

- **`bocpd` run count.** Thinning old run lengths geometrically (`scratch/regimes/bocpd_grid.py`, `.out`) cut
  live runs from a mean of 1,338 (max 3,309) to 238 (ε = 0.02) or 124 (ε = 0.05) with a largest log-score
  error of 1.1e-2 and 2.1e-2 nats and `p_change` within 2e-3. My crude merge sums mass into bins, so `run_mode`
  jumps; it needs a per-length density before it is a proposal. Task 447 recorded the run count as the model's
  own behaviour and any harder prune as the owner's call, so this is a lead with a size attached, not a finding.
- **`hmm` and `kmeans` `warm_rows` (1,000 rows by count).** Against the project's "no row counts" rule, but task
  587 parked the breaking moves (B items) and `GMM-DESIGN.md` notes them; not re-reported.
- **`hmm` transition prior** ("pulls harder than its count suggests" in the docs): not derived.
- **`kmeans.rs`, `micro.rs`, `summary.rs` constants** (`FAR_SIGMAS` 4, `FAR_SHARE` 0.05, `LINK_FACTOR` 1.5,
  `LINK_QUANTILE` 0.9, `LONG_HALFLIVES` 8, `BUF_CAP` 1,000): listed, not reviewed.
- **REG-01 through the library.** [Closed: verifier v3 ran the staircase on the real `bocpd`, and it matched the re-implementation digit for digit.] The re-implementation follows `bocpd.rs:1027-1030, 1752-1790` for one feature, diagonal, default hazard and prune.

<a id="area-tree"></a>
## Online trees, ensembles, anomaly forests, bandits and sketches (TREE)

Findings: [TREE-01 to TREE-13](REVIEW-2026-12-11.md#area-tree).

### What was read

All paths are under `crates/rheon-core/src/` at commit `47f0246` unless a longer path is given.

Read closely (the decision rule and its inputs, line by line):
`philox.rs`; `hoeffding_tree_classifier.rs` (header, cfg, `best_candidate_of`, `attempt_split`, `step_row_into`) and `hoeffding_tree_classifier/observer.rs`; `hoeffding_tree_regressor.rs` (header, cfg, `means_differ`/`kish_t2`, `attempt_split`) and `hoeffding_tree_regressor/qo.rs`; `hat/classifier.rs` (`try_split`, bootstrap, subtree switch); `arf/classifier.rs` (split attempt); `sgt.rs` (`update_with_grad_hess`); `amrules.rs` (expansion rule); `amf.rs` and `amf/regressor.rs` (node cap, learn, prune, predict); `hst.rs` (build, `score_against`); `rcf.rs` (cut draw, CoDisp, step); `bandit.rs` (`score_with`) with `crates/rheon-polars/src/spec/bandit.rs` and `python/rheon/_spec_bandit.py`; `ddsketch.rs`, `ddsketch_model.rs`; `tdigest.rs`, `tdigest_model.rs`; `ensemble.rs`, `ensemble/bagging.rs` (regressor step), `ensemble/boosting.rs` (vote weight, lambda update); `arf.rs`. Builders `python/rheon/_spec_tree.py`, `_spec_anomaly.py`, `_spec_amf.py` (parameter text); guide `docs/models/bandits-anomalies.md` (HST section); records `docs/records/HOEFFDING-TREES-DESIGN.md`, `TREES-AND-ENSEMBLES-DESIGN.md` §3, PLAN 606/614.

Skimmed only (header and constants): `marginal.rs`, `margbins.rs`, `psquared.rs`, `audit.rs`, `audit/hll.rs` (function list), `leaf_linear.rs` (constants).

Not reached: `marglag.rs`, `pieces.rs`, `hat/regressor.rs`, `arf/regressor.rs`, `amf/classifier.rs` (beyond its defaults), `sgt/classifier.rs`, `sgt/regressor.rs`, `hst/clock_tests.rs`, the body of `audit.rs` and of the HLL (bias tables, sliding window), `drift/adwin.rs` (outside the file list; used by HAT/ARF), `_spec_audit.py`, `_spec_point.py`, `_spec_ddsketch.py`, `_spec_tdigest.py`. Nothing in this file speaks for those.

Written before the built copy was ready (TREE-01, TREE-02, TREE-03 and TREE-08 were run later, by verifier v5). "reproduced" means my own re-implementation of the cited rule in `python3 -I` with numpy; the scripts are in `scratch/trees/`.

HAT, ARF, SGT, AMRules and the bagging/boosting ensembles are core-only at this commit (no Python builder, no rheon-polars spec). Findings on them are marked so.

### Checked and found sound

- `philox.rs`: Philox4x64 with 10 rounds and the Random123 known-answer test; counter layout `[row, lane, n, slot]` with key `[seed, group hash]` gives chunk-invariant, group-separated streams; `u01` (top 53 bits, [0, 1)) and `u01_open` (odd multiples of 2^-53) are unbiased and never 0 where a log follows; `below` is Lemire's multiply-shift with rejection; Poisson is Knuth's product at rate 30 and under and PTRS above with numpy's constants; the normal is AS241.
- Hoeffding classifier: the bound's `n` is Kish's `W²/W2` and the decision is invariant to the weights' scale (PLAN 606), read and derived; info-gain range `log2(C)` and the Hellinger range `sqrt 2` are the merits' true ranges.
- Hoeffding regressor: the null test is a two-sample t at `delta` over the cuts tried with Kish degrees of freedom, required together with the ranking test (`chosen && differs`); QO prefix/suffix sums give exact left/right moments at each boundary.
- AMRules: the variance reduction is normalised by the rule's own variance (dimensionless), so its bound's range of 1 is right; the anomaly default `-ln(1 + e^0.75)` matches its stated derivation.
- AMF: split-time semantics (exponential in the range extension, compared with the child's time), the CTW recursion in log space, Dirichlet 1/2 (Jeffreys) with step 1 for log loss, and the residual-scaled step for squared loss are as the paper and first principles give.
- RCF: cut dimension drawn in proportion to side length, displacement and CoDisp as Guha et al. define them; predict and step read the same Philox counter, so scoring is the same out of sample and in the step.
- DDSketch: `gamma = e^(1/64)`, bucket representative `2 gamma^k / (1 + gamma)` gives the stated relative accuracy `tanh(1/128)`; collapse of the lowest buckets is reported (`level_collapsed`, NaN) rather than silently biased; the quantile rule is numpy's `inverted_cdf`.
- t-digest: `k1` scale function, merge trigger on a fixed count of buffered rows (chunk-invariant), level identification `1 <= p(n+1) <= n` at Kish n.
- Bagging: Poisson(1) draws per member per row from separate lanes; a member skipped by a zero draw carries its pending clock step, so rule 9 holds per member.
- Bandit: the width cap `||z|| / sqrt(ridge)` follows from `A >= ridge I`; epsilon-greedy's `p_arm` is the true propensity (`epsilon/K + (1 - epsilon)` for the greedy arm), usable for off-policy weights.
- P-square (`psquared.rs` header): kept out of the public surface for the stated reason (no error bound, no weights, no forgetting); agrees with the paper's recursion as written.

### Leads not confirmed

- **RCF: all trees share one FIFO ring** (`rcf.rs`), so 40 trees average only the randomness of the cuts over the same last 256 rows. Per-tree reservoir or staggered windows would extend the forest's memory at the same state; the paper's forest samples per tree. Not simulated; effect on detection unknown.
- **RCF score is raw CoDisp in [0, tree_size]**, not comparable across `tree_size`; same remedy as TREE-08(b). Not checked against the guide's wording.
- **DDSketch decay multiplies every bucket on every row** (O(buckets)), and a decayed bucket leaves only on underflow to exactly 0 (about 1,075 half-lives). Forward decay (one scale, as `margbins` does) plus dropping buckets under `ulp * total` would bound both; but reads already walk all buckets per row, so the gain may be a constant factor only. Not measured.
- **t-digest**: the merge pass always runs ascending, so the first centroid is always full and the last a remainder (tail asymmetry; the reference implementation alternates direction); each row is sorted-inserted into the buffer (memmove) and each per-row read merges a copy (about 900 centroids with a square root each at compression 100). Accuracy and cost effects not measured.
- **ADWIN in HAT/ARF**: `max_width = 2048`, `max_buckets = 5` (`arf.rs`) cap the detectable drift at about 9 points of error at a 20% base rate (derived from ADWIN's cut bound at delta 0.002, not checked against `drift/adwin.rs`, which is outside this area).
- **AMRules has no null test at all** (`amrules.rs:566-567`: `best - second > eps || eps < tau`): the same mechanism as TREE-01 for rule expansion, with `eps < tau` at `W` above 3,224. Not simulated, core-only.
- **AMF depends on the features' relative scales** (range extension sums raw side lengths); documented; standardising by the root box would remove it. Not weighed against the paper's invariance claims.
- **`leaf_linear.rs`**: `leaf_learning_rate = 0.01` is an absolute SGD step (same unit question as TREE-02/03), `CHOL_JITTER` ladder up to 1e-3 is absolute. Constants seen only; the file was not read.
- **Audit**: the Dickey-Fuller statistic and biased skew/kurtosis are described in the header; critical values, the HLL bias tables and any multiple-comparison handling were not read.

<a id="area-win"></a>
## Window operations, formulas, merges, refresh, bars, runner and CLI (WIN)

Findings: [WIN-01 to WIN-03](REVIEW-2026-12-11.md#area-win).

### What was read

Read line by line:

- `crates/rheon-polars/src/windows.rs` lines 1-1140 (module definitions, `Closed`, `Ties`, `Stat`, `KernelDef`, `OpDef`,
  `Stack`); `windows/acc.rs`, `windows/read.rs` (whole); `windows/held_mass.rs`, `windows/gap.rs`, `windows/exact_order.rs`,
  `windows/cross.rs`, `windows/profile.rs`, `windows/profile/harm.rs`, `windows/moments.rs` (first 60-210 lines each: the
  definitions, constants and the numerical core).
- `crates/rheon-polars/src/window_quantile.rs` 1-480, with `crates/rheon-core/src/stats.rs` (the `EwQuantile` bucket
  mapping it uses: lines 26-51, 86-181, 394-456).
- `crates/rheon-polars/src/merge.rs` 1-260, `refresh.rs` 1-225, `formula.rs` 1-120, `formula/scalar.rs`, `windows_frame/rows.rs`
  1-200, `gbdt/sample.rs` 1-200, `runner.rs` 405-440, `crates/rheon-cli/src/main.rs` 1-330, `crates/rheon-core/src/bars.rs`
  1-50 and 140-261.
- Python: `python/rheon/polars/ops.py` (the module table and the docstrings and defaults of `ewm_mean`, `ewm_rate`,
  `ewm_quantile`, `ewm_std`, `invert`, `stl`), `_basis.py` 1-520, `_fourier.py`, `_calendar.py` 1-120, `_formula.py` (the
  profile section), `stream.py` (the `merge` and `bars` docstrings).
- Records and guides: `docs/WINDOWS.md`, `docs/how-to/scale-a-feature-by-its-spread.md`, `docs/VALIDATION.md` section 6,
  `docs/records/BARS-DESIGN.md` 1-140, `DDSKETCH-DESIGN.md`, `SEASONAL-DESIGN-489-490.md` 120-215, the outline of
  `EWM-MOMENTS-DESIGN.md`, and greps of `PLAN.md`, the `PLAN-ARCHIVE-*` files, `ENHANCEMENTS.md`, `CHANGELOG.md` and
  `REVIEW-2026-11-23-OUTCOMES.md` for each candidate.

Skimmed or grepped only (not reviewed in depth, so no claim either way): the rest of `windows.rs` (the row loop and
`windows/plain.rs`, `windows/query.rs`), `windows_frame/` other than `rows.rs`, `bars/`, `merge/`, `refresh/`, `formula/` other
than `scalar.rs`, the `gbdt/` trainer glue, `crates/rheon-py/src/` (grep for where the GIL is released and how errors
cross), `_gbdt.py`, the STL operator's port, the save and resume paths of the runner.

Checks run (scripts in `scratch/windows/`): `q_location.py`, `zscore_self.py`, `held_convention.py`.

### Checked and found sound

- **No add-and-subtract in the bounded windows.** The two-stack queue with partial sums (`windows.rs:1082-1103`,
  `windows/acc.rs:197-219`) never subtracts an expired row, so a window's variance cannot go negative from cancellation and
  the rounding error does not grow with the stream; the variance merges are Chan-Golub-LeVeque with a compensated mean. A
  window holding one distinct value reads exactly 0. (The time area's TIME-01 notes that the snapshot models' hard windows
  do subtract; these do not.)
- **The unbiased variance** uses the pair-product sum `e = sum_{i<j} m_i m_j` so that `V1²/(V1² - V2)` is formed without the
  subtraction (`windows/read.rs:230-283`); it reduces to `n/(n-1)` at unit weights, is null with one weight, and is the
  reliability-weights correction. Cross moments (`windows/cross.rs`) follow the same form and withhold below two weighted
  rows.
- **Window-edge membership is decided on the raw clocks** (integers, or one subtraction for float clocks), with the mass of a
  row exactly on the edge set to 0 (`windows/gap.rs`, `windows/read.rs:84-131`), so a row a whole window old lands on the same
  side wherever the stretch began. `closed`'s default `"right"` and the four choices are Polars'.
- **Held masses** come from `exp_m1` below the cutover and from the discount's own `exp2` above it (`windows/held_mass.rs`),
  decided on the dimensionless `gap / half_life`; the cutover is recorded with its measurements (task 426).
- **Exact `rolling_quantile` and `rolling_rank`**: an order-statistic AVL tree, `O(log U)` per row, with Polars' interpolation
  and rank methods; no approximation (`windows/exact_order.rs`).
- **`ewm_quantile` on zero-centred data** (returns, residuals, `|r|` for a MAD) meets its stated bound: 0.008 sd on N(0,1) in
  `q_location.py`. The representative `2 lo hi/(lo + hi)` is the point that equalises the relative error at both bucket
  ends. WIN-01 is about levels only.
- **`ewm_rate`**: its three biases (the Palm bias of reading at an event, the grid bias, the stretch-start fencepost) are
  already stated in its docstring (`ops.py:937-961`); nothing to add.
- **The harmonic profile's pivot** (`PIVOT = 1e-12`) is relative to the Gram matrix's largest diagonal, so it is unit-free
  (`windows/profile/harm.rs`).
- **Bars** (`rheon-core/src/bars.rs`, `BARS-DESIGN.md`): the threshold is the user's (a number or a per-row expression), the
  running sum is exact (`Expansion`), a bar closes at `>=`, a sum bar carries its remainder and an imbalance bar resets to
  0; a bar is stamped with the row that closed it, so nothing later is read. No adaptive threshold is built in, which is a
  recorded choice.
- **Merge** (`merge.rs`): an N-way heap merge on `(restarts, clock, input)`; equal stamps resolve by input order, which is
  documented; one chunk per input is the watermark; `carry` forward-fills with an age column so staleness is visible.
- **Refresh-time sampling** (`refresh.rs`): Barndorff-Nielsen et al.'s rule, ties by row order.
- **Bases** (`_basis.py`, `_fourier.py`): B-splines by Cox-de Boor in exact rationals with the user's knots; the natural
  spline's constraint by Householder QR; Fourier phases reduced in exact integer arithmetic before the float division, so
  the phase does not lose digits on a long clock.
- **GBDT sampling** (`gbdt/sample.rs`): priority sampling (Duffield, Lund and Thorup) is the right bounded-memory,
  weight-proportional sample; `max_bin` and the tree defaults equal the wrapped libraries'.
- **`invert`**: ITP with a stop rule `b - a <= 2 eps + 8u max(|a|, |b|)`, `eps = abs_tol + rel_tol min(|lo|, |hi|)`; the
  absolute default `2e-12` is SciPy's `brentq` default and the relative term keeps the rule meaningful at large roots.
- **STL**: the defaults are statsmodels'; the default window `W = 2h + 1` read at its centre is a recorded, measured choice
  (`SEASONAL-DESIGN-489-490.md:163-168`), and `closed="left"` is the documented default with the leak explained
  (`ops.py:4111-4112`).
- **Forward windows**: the default `closed="right"` reads `(t, t + w]`, so a look-ahead target never holds its own row, and
  `partial` defaults to `"null"` looking ahead, so a target whose window runs past the data or a break is withheld, not
  computed over a shorter horizon (`ops.py:296-326, 515-520`).
- **Extension and CLI**: long calls run under `py.detach` (grep of `crates/rheon-py/src/`); the CLI's flags only override the
  config's fields and add no defaults of their own (`rheon-cli/src/main.rs:1-330`).

### Leads not confirmed

- **None of WIN-01 to WIN-03 was run against the built library in the first pass.** Each rested on a re-implementation of the documented arithmetic (the bucket index and representative; the `ewm_mean_by` recursion and the held-interval variance). [Run later by verifier v5: all three confirmed, and the two leads below settled.]

- **The recipe for the path's time average** (WIN-03): `ewm_mean(x - increment(x))` should equal the previous-tick-weighted
  mean, but how the first row of a stretch (where `increment` is null) and null rows are weighed was not run. [Run later by verifier v5: the recipe runs and equals the path's time average to 3e-10.]
- **`closed="left"` for the z-score** (WIN-02): read from the code as "the mean and spread as they stood at the previous
  stamp"; with a `window_size` the far edge moves with the row, which was not examined. [Run later by verifier v5 without a `window_size`: `closed="left"` gives the exact value. The case with a `window_size` was not run.]
- **`DEFAULT_CHUNK_SIZE = 100_000` rows** (`crates/rheon-polars/src/runner.rs:431-433`): the comment's reason is memory
  ("small enough to keep three frames of it in memory"), and memory is rows times row width, so a row count is the right
  size only for narrow frames (1,000 float columns at three frames is 2.4 GB). A byte target divided by the schema's row
  width would hold the stated reason at any width. Not measured; chunk invariance means the choice cannot move output.
- **`active_time`'s tie-break** (`python/rheon/polars/_calendar.py:8-10`): 1 ns is added per real millisecond so the clock
  stays strictly increasing while closed; over a 17.5 h close that is 63 ms of "active" time. Against a half-life of minutes
  it is nothing; against a half-life of milliseconds on an active-time clock a night's close would count as 63 ms of decay.
  Not examined whether such a setting is reachable in practice.
- **Heartbeat rows and the unbiased variance**: under held-interval weights the mean and the biased variance are unchanged
  when a value is re-stamped inside its own interval, but `V2` (and so the unbiased correction) is not. This follows from the
  reliability-weights reading and may be intended; not pursued.
- **Not reviewed in depth** (see Coverage): the row loop of `windows.rs` and `windows/plain.rs`, the runner's save and resume
  path, the bars, merge and refresh sub-modules, and the pyo3 argument conversions. Nothing was found in the parts read; no
  claim is made for the rest.

<a id="area-py"></a>
## Python statistics and toolkits: forecast evaluation, `gram`, `corr`, `sim` (PY)

Findings: [PY-01 to PY-10](REVIEW-2026-12-11.md#area-py).

### What was read

Commit `47f0246`. Written before the built copy was ready (PY-01 to PY-04, PY-06 and PY-07 were run later, by verifier v5), so every "reproduced" below is an
independent numpy re-implementation of the cited lines, run with `python3 -I`. Scripts are under
`scratch/python/`. Nothing was run against the library itself in the first pass.

Read closely:

- `python/rheon/polars/eval.py`: module docstring; `metrics` (844-1062); `interval_metrics`
  (1500-1626); `compare_specs` signature and notes (2016-2140); `_points`, `_time_series_folds`
  (2223-2367); `grid_search` (2509-2982); `seqtest` (3046-3311); `_sum_aggs`, `_merge`,
  `from_sums`, `_scores` (3711-4275); the whole HAC path (`_hac_test`, `_hac_query`,
  `_check_ew_gate_reachable`, `_ew_test`, `_ew_query`, `_ew_chunk`, 4341-4968);
  `diebold_mariano` (5087-5440); `clark_west` (5495-5646).
- `python/rheon/polars/_eval_compare.py`: 90-477 (`build_loss_diffs`, `check_dm_options`,
  `apply_hln_and_pvalue`, `hln_ew_factor_expr`), `giacomini_white` (550-869),
  `_mean_seqtest_chunk` (896-1060); `crates/rheon-core/src/gw_metrics.rs` 200-347 (the GW state
  and statistic).
- `python/rheon/polars/_eval_intervals.py` 674-907 (`compute_interval_metrics`).
- `python/rheon/gram.py`: `solve` (1432-1715), `_ridge_solves_constrained`, `_ridge_solves`
  (1812-1937), `coef_stats` (3372-3616), `vif` (3619-3730), `condition` (3733-3847).
- `python/rheon/corr.py`: `nearest` (270-476), `shrink` (479-694), `mp_edge` (1324-1397),
  `signal_share` (1456-1534).
- `python/rheon/polars/sim.py`: `_chain`, the body of `regimes` (420-612), its docstring.
- `crates/rheon-polars/src/defaults.rs` (whole); `tests/api_surface.txt` `[resolved defaults]`
  (865-2283) through a script that compares every builder keyword defaulting to `None` with the
  resolved value and the keyword's docstring paragraph (`defaults_check.py`).
- Records: `docs/records/PLAN.md` and `CHANGELOG.md` (grep), `PLAN-ARCHIVE-4.md` (grep, the
  `sim.regimes` truth), `docs/how-to/compare-two-models.md`, `docs/DIAGNOSTICS.md` 614 and
  700-712, the 2026-12-05 review table, and the other reviewers' files.

Skimmed: `_times.py` (function list; explanatory text and a look-ahead check, nothing numeric).

Not reached: `eval.py` `unpack`, `window_metrics`, `classification_metrics`, `reliability_bins`,
the bodies of `sums` and `merge_sums`; `_eval_classification.py`; `_warnings.py`; `gram.py`
`merge`, `subset`, `correlation`, `lasso_path`, `lars_path(s)`, `solve_subsets`; `corr.py`
`to_z`/`from_z`, `equicorr*`, `absorption*`, `spectral`, `block_means`, `loss`, `epps_invert`,
`fisher_se`; `docs/GRAM.md` and `docs/DIAGNOSTICS.md` beyond the lines named; the `stream.*`
half of `[resolved defaults]` beyond a sample. Nothing below speaks for those.

Several of the brief's questions have no code to apply to: the package has no Mincer-Zarnowitz
regression, no bootstrap, no Sharpe ratio, no Kupiec or Christoffersen coverage test, no
cross-validation, GCV, AIC/BIC or best-subset search in `gram.py`, and no clustering or
eigenvalue clipping in `corr.py`.

### Checked and found sound

- **The DM statistic's algebra** (`eval.py:4385-4399`): `mean * n / sqrt(S)` with `S` the Bartlett
  sum of centred products is the textbook statistic; the gate `n > 4 (lags + 1)` keeps the HLN
  radicand positive. Derived.
- **Chunked co-moment merge** (`_merge`, `eval.py:4089-4158`): the pairwise update of means and
  centred sums is the exact identity. Derived.
- **`seqtest`** (`eval.py:3046-3311`): the Krichevsky-Trofimov bet is a mixture over a fixed
  prior, so wealth is a nonnegative martingale under the null and Ville's bound gives the stated
  level. **`mean_seqtest`**: the bet uses only earlier rows and is clipped so that wealth stays
  positive; the two-sided threshold `ln(2/α)` is the union bound. Derived.
- **Winkler score** (`_eval_intervals.py`): `width + (2/α)(below + above)` is the proper interval
  score. Read.
- **`coef_stats` degrees of freedom** (`gram.py:3372-3616`): with Kish's `n`,
  `E[e'We] = σ² W (1 - k/n_kish)` for forgetting weights, so `resid_var · n/(n - k)` is unbiased.
  Derived. Its standard errors under a ridge are least squares', a documented choice
  (`gram.py:3493-3497`) that the linear reviewer also left alone.
- **`vif` and `condition`**: `1/(1 - R²)` from the inverse correlation with a rank tolerance, and
  Belsley's scaled condition indexes. Read.
- **`corr.nearest`'s iteration** (order of projections, Dykstra's correction, stopping test)
  follows Higham (2002); only the returned iterate is at issue (PY-06). **`mp_edge`** is the
  Marchenko-Pastur formula. **`signal_share`** uses an unbiased between-block variance against
  the mean Fisher floor. Read.
- **`giacomini_white`'s uncentred `Ω`** is the standard form under the null; its gates are
  reachable after task 642. Read.
- **`grid_search`**: folds are in time order with `gap`, and the "choice" row scores
  follow-the-leader honestly, which is the right answer to the winner's optimism. Read.
- **Builder defaults against the Rust resolution**: `defaults_check.py` compared every builder
  keyword that defaults to `None` with `tests/api_surface.txt`'s `[resolved defaults]` `model.*`
  values and with the keyword's docstring paragraph. It flagged 25 candidates; read one by one,
  all agree (for example `ewridge` `solve_every` 1.0 = `half_life/50`, `corrchange`
  `permute_every_rows` = `window_rows`, `holt` `trend_half_life` = `4 × half_life`).
  `defaults.rs` only reads values and chooses none. Limits: text matching, not execution; the
  `stream.*` defaults and the guides were sampled (`conformal_p_window_rows = ⌈10 · half_life⌉`
  matches `docs/DIAGNOSTICS.md:707-709`), not swept.

### Leads not confirmed

- **Marchenko-Pastur edge with no finite-size margin.** On pure noise the top eigenvalue was
  above `λ+` in 5% to 18% of draws (`misc_checks.py` section d: 0.07 at `n=400, m=100`, 0.18 at
  `n=2000, m=500`) and above a Tracy-Widom 95% edge in 1% to 3%. Whether `corr.py`'s callers
  treat `λ+` as a test or as a guide I did not establish. COV-03 covers the separate question
  of which `n` to pass.
- **The decayed per-row DM and CW statistics** are read against `N(0,1)`; their variance has
  about `W2²/W4` degrees of freedom, so a `t` or fixed-b reading should apply as in PY-02. Not
  simulated.
- **`corr.shrink` with a correlation matrix and raw `x`**: `γ` then compares matrices on
  different scales. The docstring has a caveat; I did not measure the effect on `alpha`.
- **`coef_stats` calls `np.linalg.inv` on the unequilibrated kept block** (`gram.py:3596`) where
  `solve` equilibrates. Columns on very different scales could lose digits in `se`. Not tested.
- **`signal_share` has no null law.** Cochran's `Q` on the same inputs would give a p-value at
  no cost, and the share is biased up with few blocks. Not measured.
- **`r2`'s benchmark is the evaluation sample's own mean**, which no forecaster could have used;
  the bias is of order `1/n` and matters only for short keys. Not measured.
- **`mean_seqtest`'s `rejects`** reports the current crossing, not whether the process has ever
  crossed; an anytime-valid rejection is normally latched. I read this in the betting path and
  did not check the `cm_eb` path or the documentation's wording.
- **A truncated-kernel `Ω` at `h - 1` lags for `giacomini_white`** (the authors' own) may hold
  the level better than Bartlett at `2h`; not tested, and it needs a positive-definite fallback.

<a id="area-perf"></a>
## Performance: where per-row time and memory go (PERF)

Findings: [PERF-01 to PERF-06](REVIEW-2026-12-11.md#area-perf).

### What was read

Read at commit `47f0246` (2.1.0): `CLAUDE.md`; the root `Cargo.toml` and `crates/rheon-core/Cargo.toml`; in `rheon-core`: `ewridge.rs` (configuration, `solve_in`, `solve_standard_combo`, `solve_centred`, readiness, `step_row_into`), `ewcov.rs` (the rank-one kernels, `update_by`, the blocked merge), `ewcov/held.rs`, `ewcov/par.rs`, `gaps.rs` (`Cross`, `Acc::learn_per_row`, `Grams`), `clock.rs` (`Decay::factor`), `comp.rs`, `pieces.rs` and the head of `solve.rs`; in `rheon-polars`: `pool.rs`, `bank.rs` (column extraction, `process`), `stream.rs` (`process_chunk_with_prior`, the head of `run_instance`), `stream/chunk_out.rs` (`run_rows`), `windows/exact_order.rs` (head); `budgets.toml` (every budget name, the `ewridge` and bank cases), `crates/rheon-bench/src/lib.rs` (the case specs), `scripts/benchmark.py`, `docs/PERFORMANCE.md`, `docs/VALIDATION.md` section 1, and `docs/records/PERFORMANCE-LOG.md` sections 14, 18, 26, 29, 30 plus greps. `private-gemm-x86-0.1.22/src/lib.rs` (the packing buffer) was read in the build machine's cargo registry. Outlines only: the rest of `solve.rs`, `kalman/`, `rls/`, the other window operators. Not read: `scripts/scaling_bench.py`, `parallel_bench.py`, `memory_bench.py`, `rheon-bank`.

The ids below are this review's. They are not the `PERF-01` to `PERF-14` of the 2026-12-05 review (branch `docs/review-2026-12-05`), none of which is repeated, and none repeats GLM-04, TIME-01, TIME-04, COV-04, LIN-06, LIN-07, TS-03, TS-04, REG-06 or VOL-04.

**Nothing was measured on the built library in the first pass**, which ended before the built copy was ready (PERF-01 was timed later, with CEN-04, by verifier v1). `scratch/perf/measure.py` holds the timing cases (solve share by k and half-life, targets sweep, block sizes, half-life by ridge grid, unit against irregular clock, batch sizes) and was not run. Every number below is either the tree's own published measurement (Apple M4 Pro, release build, as `docs/PERFORMANCE.md` states) re-arranged, or an independent numpy model run with `python3 -I` on the review machine (4-core Xeon at 2.1 GHz).

### Checked and found sound

- **One triangle, packed.** Only the lower triangle is kept and stepped; the solve reads it with one triangle copy, no `k^2` unpacking. Mirroring was measured and rejected (section 14).
- **Blocked merge.** Decay weights are folded into the rows (`sqrt(u_i)`), the product is one triangular call per piece with scale, product and corrections in one pass, tiles bounded at 512 KiB. Nothing to add at the kernel level.
- **A half-life grid cannot share one outer product exactly.** The Gram is kept centred on its own mean, so each half-life has its own deviations; sharing `x x^T` would mean raw moments (the cancellation `gaps.rs:106-110` removed) and saves at most a third of the flops and no memory traffic.
- **Readiness shares are lazy** (`Pending::shares`), taken only when read; the log measured the eager form at 21% (k=20) and 46% (k=50).
- **Ridge grid by one Cholesky per ridge value.** An eigendecomposition costs about `9 k^3` against `k^3/3` a factor, so it wins only past about 27 ridge values, and the leverage and standard-error paths want the factor.
- **Arrow to rows.** Features stay zero-copy until one run's rows are transposed into a reused row-major buffer sized to the 2 MiB run budget (`run_rows`); targets are one copy with NaN for null; clock, session and weight are shared across the specs of a partition. No per-element dynamic dispatch on the row path.
- **Run size.** `run_rows` budgets 2 MiB including the row plans and feature rows, with odd line counts against set aliasing; measured in the log (section 42).
- **Thread granularity.** `(spec, group)` tasks with `PAR_MIN_ROWS = 4096` and `PAR_MIN_CELLS = 65,536`; small calls run inline (13 us per hand-off measured); `gram_share` splits a wide Gram only into idle threads, by counts alone. Independent instances of a grid run in parallel over a whole run, not per row.
- **Solves are deterministic at any pool size** (pieces fixed by `k`), so the thread default changes no output.
- **Exact rolling quantile** is an order-statistic tree, `O(log U)` a row; the bound is right (see the lead on its constant).

### Leads not confirmed

- **Per-solve fixed overhead at small k.** From section 30's table a solve costs about 0.56 us at k=5 and 1.84 us at k=20, where the arithmetic of a 5 x 5 or 20 x 20 Cholesky and two triangular solves is under 0.05 and about 0.5 us. The log says "about twenty allocations a solve, not taken here"; task 436 took some since. Needs `measure.py solve_share` on the current build to size what is left.
- **`rolling_quantile` / `rolling_rank` nodes are `Box`ed** (`windows/exact_order.rs:142-149`): one allocation and one free per row and a pointer chase per level. An index arena, or a B-tree with counted leaves, would cut both. No bench, budget or log entry exists for it, so no number.
- **The bank's own per-row work** is as large as a narrow model's step (107 ns step against 217 ns through the bank at k=5, `docs/PERFORMANCE.md`). `run_instance` decides the model kind once per run already; what remains was not profiled here.
- **Run budget against L2.** 2 MiB is L2-sized on recent Intel server and Apple cores but 2 to 4 times L2 on Zen 3/4 and Skylake-X; the log's measurement is from the Mac. Not measured.
- **Timings on the test build.** The dev-wheel profile has no LTO, 256 codegen units and no AVX2 target features (the shipped x86-64 wheels have `+avx2,+fma`), so the test build's timings of rheon's own loops understate the wheels'.

<a id="area-cen"></a>
## Census of constants, tolerances and defaults (CEN)

Findings: [CEN-01 to CEN-05](REVIEW-2026-12-11.md#area-cen).

### What was read

Read: the three census files in full (`census/consts-core.txt`, 773 named
constants; `consts-polars-etc.txt`, 224; `py-defaults.txt`, 212 public Python signatures), plus two
greps of my own for what a census of named constants misses: long numeric literals and inline
`e-` tolerances in non-test Rust (`scratch/census/long_literals.txt`,
`inline_tols.txt`, `inline_nt.txt`). Every entry was put in one of the brief's classes; I did not
keep a per-class tally, so no counts are claimed. Roughly: most named constants are structural
sizes, version numbers and test fixtures (class b, skipped); about 50 are mathematical constants
(class a, all checked to 70 digits); the rest are tolerances, floors, row counts, levels and caps.

Opened in the code, about 60 sites: `pa.rs`, `family.rs`, `glm.rs` (link range), `ar.rs`,
`vector_ar/fit.rs`, `hawkes.rs`, `expectile.rs`, `breaks.rs`, `lincon.rs`, `leaf_linear.rs`,
`sgd.rs`, `garch/filter.rs`, `spectral.rs`, `window.rs`, `robust.rs`, `kalman.rs`,
`cluster/summary.rs`, `dcc.rs`, `huber_refit.rs`, `hmm/conjugate.rs`, `hmm/factor.rs`,
`hmm/options.rs`, `hoeffding_tree_regressor.rs` and `qo.rs`, `sgt.rs`, `hst.rs`, `bandit.rs`,
`corrchange.rs`, `dist_fit/t_fit.rs`, `dist_fit/gamma.rs`, `root.rs`, `lib.rs` (solve share),
`ewridge.rs:6060-6100` (the cadence test), `rheon-polars/src/spec.rs:3542-3775` (per-model
`min_weight` and cadence defaults), `stream/model_cfgs.rs` and `stream/build.rs` (every
`unwrap_or` default), and the Python builders `_spec.py` (ewridge, rls, lasso, pa),
`_spec_tree.py`, `_spec_anomaly.py`, `_spec_krls.py`, `_spec_bandit.py`, `_spec_kalman.py`,
`_spec_gradient.py`, `_spec_cluster.py`, `_spec_robust.py` (quantile band), `corr.py` (`nearest`),
`polars/ops.py` (`invert`).

Records searched for each candidate: `docs/records/PLAN.md` and its archives,
`WARMUP-AND-CONVERGENCE.md`, `STUDY-505-502-PCA-KRLS.md`, `CHANGELOG.md`.

Checks run in the first pass (numpy and the standard library only, before the built copy was ready; CEN-01 to CEN-05 were run on the library later, by verifiers v1 and v5): `consts_check.py`,
`zeta_check.py`, `nearest_core.py` with `nearest_iters.py` and `nearest_iters2.py`,
`bandit_scale.py`, `krls_scale.py`, `solve_inf.py`, all under `scratch/census/`.

Not reached: conformal defaults (`conformal_rate`, the p-window of 1,000 rows, `HELD_GAIN_BOUND`),
`realized` `lm_alpha`, `ew_class` `reg_param` and `var_smoothing`, Hawkes kernel decay defaults,
`rcov` strides, `holt`, `isotonic`, `deco` and `dcc` regions, `streampca`
`OJA_DEFAULT_LEARNING_RATE = 4.0`, `windows/profile/harm.rs:81` `PIVOT = 1e-12`, `NW_LAG_CAP`, the
parallel and chunk thresholds, GMM's EM cap behaviour, the special functions' `MAX_TERMS` behaviour
at the cap, `stl` defaults, GARCH's `BACKCAST_DECAY`/`BACKCAST_ROWS`.

Left to other reviewers and not repeated: the tree observer radius (TREE-03), half-space tree
limits (TREE-08), the bandit's `alpha` in reward units (TREE-02), `ewridge`/`huber`/`quantile`
raw-unit ridge (EWR-02, GLM-02), lasso `tol` and penalties (LIN-04, LIN-05), `sgd` learning rate
(GLM-03), GMM `reg_covar` (REG-05), drift and Page-Hinkley defaults (REG-02, REG-03), the cost of
the default cadence under a finite half-life (PERF-01), `ewm_quantile`'s accuracy relative to zero
(WIN-01). They appear in the two tables below by id only.

### Checked and found sound

- Readiness row counts (class d) all carry a derivation or a measurement and are Kish or weight
  quantities, not bare row counts used as a cure: `SCALE_ROWS = 10` (`breaks.rs:104`, task 221 (b)),
  `WARM_ROWS = 3` (`robust.rs:594`), `PRIOR_ROWS = 3` (`kalman.rs:957`), `START_ROWS = 5`
  (`cluster/summary.rs:395`), `DCC_WARM_ROWS = 64` (from `4 chi²_1(0.999) = 43.3`),
  `BIN_REFIT_ROWS_PER_BIN = 30`. The per-model `min_weight` defaults are decision D8 ("final for
  1.0", task 198, `WARMUP-AND-CONVERGENCE.md`); not reopened.
- Statistical levels (class e) differ by purpose and each is stated where used: 5% boundary-mixture
  tests in `dist_fit` (`WALD_95`, `WALD2_95`, `LM_95`), 1% for the PCA eigengap, 1e-3 with alpha
  spending for GARCH/DCC starts and SARIMA pairs. No case found where two tests of the same
  hypothesis use different levels. `corrchange` refuses an `n_perm` too small to reach `alpha`
  (`corrchange.rs:1261-1275`).
- Caps (class f) that say so when hit: Lloyd's run is counted; a log-link prediction outside
  `ETA_CLIP` is withheld with a reason; the Jacobi `MAX_SWEEPS` is documented as never met. The one
  silent cap found is CEN-03.
- `pa` (`eps` in target sds), `sgd` (`clip_gradient`, `REFIT_RIDGE`), `kalman` (`p0`), `kmeans`
  (`scale_floor`), `quantile` (`quantile_eps`), `expectile`: the unit-carrying settings are
  relative to a scale in state. These are the precedents CEN-01 and CEN-02 lean on.
- Evaluation `min_samples = 30` beside a Kish gate, and the `ewm_*` operators' `min_samples = 1`
  (`ewm_sum` 0): consistent within each family.

### Leads not confirmed

- `hmm/conjugate.rs:112, 127, 165, 212`: `(cvd0 + g_l).max(1e-5)` is hmmlearn's guard, where the
  denominator is a count of rows. Here it is decayed row weight, so the floor is in the user's
  weight units: with weights normalized to about 1e-9 a row, or a state not visited for about 17
  half-lives, the variance is the numerator over 1e-5 instead of over the weight. Only on the
  conjugate-prior path, with the weight offset 0 by default (`hmm/options.rs:253-268`). I did not
  trace what the numerator holds in that regime, so no wrong answer is shown. The scale-free form
  would be a share of the total decayed weight. Same family as EWR-04.
- `dist_fit/gamma.rs:489-490`: the start value of the scale is floored at 1e-12 in data units
  although `mean > 0` and the shape is clamped to at most 1e4, so the floor can bind only for data
  of mean under 1e-8. Not shown that the fit then fails to converge to the right scale.
- `invert(abs_tol = 2e-12)` (`root.rs:134-137`): the tolerance is `abs_tol + rel_tol * min(|lo|,
  |hi|)`, so an unknown near 1e-9 (a variance of returns, a rate per nanosecond) is resolved to
  about three digits at the defaults. Documented as "in the unknown's units" and equal to scipy's
  `brentq` default. A bracket-relative default (`rel * (hi - lo)` of the starting bracket) would be
  unit-free; not measured.
- Whether the identification levels (5%, 1%, 0.1%) should share one rule: they test different
  things, and I found no case to demonstrate.
- `nearest` at `k = 200` and above, and the actual gain from Anderson acceleration on these
  matrices: not run.
- [Closed by a later run: CEN-01 and CEN-02 were run through the Python API by verifier v5 and confirmed.]

## Update of 2026-12-12

The six areas of [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md), each with the same three lists as the areas above, as its reviewer wrote them on 2026-12-12. Paths and line numbers in these sections are those of `52bab89`. "Old build" and "new build" are the builds at `47f0246` and at `52bab89`. The two reviewers who re-ran the review's own scripts list what they did not run in the runs record.

<a id="upd-area-hsp"></a>
## Update: The horizon on a clock: `horizon_span` and `robust_se_span` (HSP)

Findings: [HSP-01 to HSP-09](REVIEW-2026-12-11-UPDATE.md#area-hsp).

### What was read

Read in full at 52bab89: `crates/rheon-core/src/clock_kernel.rs` (the exact ring, the 64
buckets, the enum over the two), `crates/rheon-polars/src/spec/horizon_span.rs` (defaults,
bandwidths, refusals, notices), and the diffs of 47f0246..52bab89 in `sandwich.rs`,
`specification.rs`, `breaks.rs` (only where it builds, ages, weighs and pushes the ring; the
long-run factor itself is another reviewer's), `calibration/clock_hac.rs`, `clock_span.rs`,
`clock.rs` (`Stamp`), `checks.rs`, `spec/diagnostics.rs`, `spec/diagnostics_ext.rs`,
`spec/count_caps.rs`, `spec/counter.rs`, `stream/counter.rs`, `stream/state_cap.rs`,
`bank/cap_prepass.rs`, the Python spec layer, `docs/DIAGNOSTICS.md` ("The horizon on a clock"),
the CHANGELOG entries, PLAN 538 part 8, `docs/records/STATE-CONTINUATION.md` (exceptions 61 to
63) and `tests/test_horizon_span.py`.

Derived from first principles before running: the autocovariance of an `H`-span forward sum
and what a triangle at `cH` reads of its long-run variance; the bucket form's weights; an
`O(d)`-a-row form of the ring.

Run on the built library (new build, and both builds where a comparison is the point):
levels on clean look-ahead streams under three arrival patterns, the taper's bias by bandwidth,
gaps past `gap_cap`, states saved by the old build and loaded by the new, the ring at its cap,
cost a row, the two settings at the Python boundary, the unit-clock claim, chunk invariance and
weight-0 rows on an awkward clock, and the earlier findings' own scripts. Three of the project's
tests in `tests/test_horizon_span.py` were run on the new build and pass.

Scripts, all in the scratch folder `scratch/upd-horizon-span/`: `taper_bias.py`, `level_sim.py`,
`buckets.py`, `incremental.py` (own re-implementations, no library); `level_lib.py` with `gen.py`,
`taper_lib.py`, `gap_clear.py`, `migrate.py`, `cap_atomic.py`, `cap_atomic2.py`, `cap_live.py`,
`timing.py`, `timing3.py`, `timing4.py`, `ring_rss.py`, `boundaries.py`, `small_checks.py`,
`chunk_inv.py`, `delay_only.py` (the built library).

Not done: the breaks' long-run factor and its reads (another reviewer's); a state saved by a
released wheel (only the old build at 47f0246 was available to save with); `label_clock`
with delays that vary by row (a lead below); Windows.

### Checked and found sound

- **The bucket form** (`buckets.py`): equals `u'Wu - u'u` with `W` the triangle on bucket
  indices to 1e-10; all rows on one stamp give `(sum u)^2 - sum u^2` exactly; a gap of exactly
  `B` weighs 0; on a regular clock it is exact when the bucket width divides the step. 64 is
  tied to nothing but the error bound and the state (`8 (64 d + d^2)` bytes); the measured error
  does not ask for more. A step back in the stamps would move the grid back
  (`clock_kernel.rs:530-545` sets `newest` unconditionally), but the stamps handed to the checks
  do not step back.
- **Eviction and the weight at the edge**: a row exactly `B` old leaves (`cmp_span_ns`), and
  `1 - dt / B` for `dt` one unit in the last place under `B` is positive at `B` of 1e-300, 1 and
  1e100. A negative `dt` is clamped to 0 (`dt_ratio`).
- **Refusal leaves the core sums alone**: `Sandwich::fold`, `Specification::update` and
  `Breaks::update_studentized` return before ageing when the ring does not admit a row
  (`sandwich.rs:1093`, `specification.rs:363`, `breaks.rs:458`), which is right as long as the
  chunk is then refused; where it is not, the bank stops (HSP-02) and does not go on half
  updated.
- **The Python boundary** (`boundaries.py`): negative, NaN and infinite spans, a bool, a
  string without a unit, a duration on a number clock and a number on a datetime clock,
  `horizon_span` beside `horizon_rows`, with no reader, with no clock, `robust_se_span` of 0,
  beside `robust_se_lags`, without `emit_robust_se`: each is refused with a message that names
  the setting. `horizon_span=0` and `-0.0` read no horizon; a duration on a datetime clock and
  the same number of seconds on a number clock give the same figures. The two soft spots are
  HSP-07.
- **The default `horizon_span = embargo` when the embargo is only a label delay**
  (`delay_only.py`, 400 streams, independent residuals, `embargo=5`; default against
  `horizon_span=0`): the level is not harmed (`cusum` 4.8% against 6.0%, `break_wald` 4.2 / 5.5,
  `breusch_pagan` 5.0 / 6.8, `ramsey_reset` 1.0 / 5.2) and the break tests keep their power
  (a 1 sd shift: `cusum` 100% / 100%, `break_wald` 98.8 / 99.8; a doubled spread: `cusum_sq`
  99.8 / 99.8). What the default costs such a user is Breusch-Pagan's power (a missing
  quadratic term: 1.2% against 29.2%), a conservative RESET, `ljung_box`, the three refused
  tests, and the cost a row. That is the recorded choice (the owner's, PLAN 538 part 8) and
  the refusal's message names the way out; it is not reopened here.
- **Refusing ARCH LM, White and Spiegelhalter, and withholding `ljung_box`**: right in
  substance. Each reads its terms as independent in the order scored; under an overlap its
  null variance is a long-run variance no built form supplies, and skipping pairs closer than
  `H` on an irregular clock does not leave the rest uncorrelated through shared neighbours. The
  defect is only what happens to a saved state (HSP-01).
- **`robust_se_span`'s default**: twice the horizon on the clock unless `robust_se_lags` is
  given, in which case the standard error stays in rows while the other readers use the clock
  (`horizon_span.rs:56-70`); given, it is the bandwidth itself. Consistent with the guide.

### Leads not confirmed

- **Resident memory a ring row**: by layout an entry is a 32-byte stamp and a vector header
  (64 bytes with alignment) plus a heap block for 3 to 5 doubles, so 90 to 110 bytes against
  the 56 to 72 accounted. `ring_rss.py` measured resident growth of 91 to 94 bytes a row with a
  ring against 31 without, about 60 net, on 40,000 rows; too noisy to separate the two figures.
  The saved state grows 61 bytes a row.
- **`label_clock` with `horizon_span`**: the checks are handed the learn-order stamp
  (`stream.rs:5425`), so under `label_clock` the kernel weighs separations between label times.
  With one delay for every row these equal the rows' own separations. With delays that vary by
  row neither clock gives the overlap, which is the intersection of the two label windows. Not
  run.
- **RESET at 1.0% on clean independent residuals under the default** (`delay_only.py`):
  conservative where 5% is nominal. Not traced; it may be the reading of the Wald statistic at
  the kernel's degrees of freedom.
- **The `t` of `se_coef_hac` by regime**: 7.0% then 10.2% here against the guide's 10.1% then
  7.6%, two standard errors each way on 400 streams with a generator written from the guide's
  description. Not pursued.
- **A session change** empties the clock forms as a capped gap does. Whether a session should
  cut a look-ahead overlap depends on what the target is; not examined beyond HSP-03.

<a id="upd-area-brk"></a>
## Update: The breaks' normal score and the shrunk kurtosis (BRK)

Findings: [BRK-01 to BRK-05](REVIEW-2026-12-11-UPDATE.md#area-brk).

### What was read

Area: PLAN 596's first part. The studentized residual read through Student's t as a normal score
(`z = Phi^-1(F_nu(v/s))`), `cusum_sq` over the shrunk scale-free kurtosis, and the special
functions behind them. Commits 6954825, c789cb2, d173832, 2bfd8cc, 52bab89.

Read in full at 52bab89: `crates/rheon-core/src/breaks.rs` (lines 1-720), `breaks/pit.rs`,
`special.rs:1-200`, `special/beta.rs:1-300`, `special/normal.rs` (`ndtri_ln`),
`crates/rheon-polars/src/checks.rs` (the recursive residual, the read and the update of the
breaks), the `special_function` export in `crates/rheon-py/src/lib.rs`, the two CHANGELOG entries,
the PLAN 596 record, `STATE-CONTINUATION.md` on the sixty-second exception, the `emit_breaks`
text in `python/rheon/spec.py`, `docs/how-to/detect-a-break.md` and the break tables of
`docs/DIAGNOSTICS.md`. The old `breaks.rs` was read from 47f0246.

Read only as far as the boundary: `breaks/read.rs` (`through_t`, `hill`). Not reviewed:
`breaks/factor.rs`, the rest of `breaks/read.rs`, and every branch taken under a horizon or a
clock ring (another reviewer's). Not read: `breaks/pit_tests.rs`, the project's Python tests of
the diagnostics, `crates/rheon-polars/tests/young_cusum.rs`.

Run, all under `scratch/upd-breaks-pit/`:

- On the built library, both builds: `lib_null_rates.py` (null rates by breaks memory and age;
  Gaussian, Student's t(5), a target on a grid of 1 and of 2 standard deviations a tick),
  `lib_young_streams.py` (share of clean streams flagged), `lib_power.py` (level shifts, one
  outlier), `lib_state.py` (a state saved by the old build, loaded by the new),
  `lib_invariance.py` (chunks, scale of the target and of the weights, zero-weight rows),
  `lib_timing.py`, `e13_huge_row.py`, `e12_side_switch.py`.
- On the built library, new build only: `e6b_transform_accuracy.py` (the transform against
  mpmath at 40 digits, read through `studentized_y` with the breaks run once, so `nu` is a row
  count and `v/s` is recomputed from the outputs; the old build confirms the recomputation to
  the bit on 2,902 of 2,902 rows, `e6_transform_lib.py`), `lib_var_fall.py`, `e14_beta_cost.py`.
- Replicas and ports in numpy, scipy and mpmath: `e1_pit_law.py`, `e1b_pit_moments_heavy.py`,
  `e3_rounded_replica.py`, `e4_b2_constants.py`, `e5_score_power.py`, `e7_cf_terms.py`,
  `e7b_cf_terms_large_nu.py`, `e8_far_tail_port.py`, `e9_kurtosis_rules.py`,
  `e10_cusum_sq_skew.py`, `e10b_skew_memory.py`, `e11_changelog_table.py`.

Limits. `t_as_normal`, `ndtri_ln` and `ln_student_t_sf` are not exported to Python, so the far
tail's log branch was tested by a port, not on the library. The machine was under a load of 9 to
25 throughout, so the timings resolve a factor, not 200 ns. The old state came from the build
at 47f0246 only, not from each release.

### Checked and found sound

- The normal score loses no power on small shifts. Efficacy for a small mean shift, raw ratio
  against normal score (`e5_score_power.py`): 0.635 / 0.861 at `nu` = 3, 0.849 / 0.911 at 5,
  0.939 / 0.952 at 10, equal from 58. What it gives up is a far row's unbounded weight (drift
  a row at a 5 sd shift: 2.97 against 4.61 at `nu` = 5, 4.55 against 4.98 at 58), which is the
  recorded trade.
- The shrink rule is not dominated by any alternative tried (`e9_kurtosis_rules.py`, 40,000
  streams): no kurtosis at all reads t(5) past 1.96 on 7 to 15% of rows; the unshrunk estimate
  reads Gaussian rows at 5.5 to 6.4%; a one-sided `max(3, beta)` is more conservative (4.0%
  Gaussian, 5.7 to 6.5% t(5)) and gives up four points of power (35.0 / 57.9% against 39.0 /
  62.1%). The code's rule reads 4.5 to 4.7% and 6.5 to 7.7%.
- The transform's branches tile every `(x, nu)` with no gap, and each hand-off is continuous to
  rounding: expansion to incomplete beta at `x^2 = 2e-5 nu`, three-term normal form to
  incomplete beta at `128 x^4 = nu`, tail to log tail at the smallest normal double
  (`e6b_transform_accuracy.py` planted rows on each side; `ndtri_ln`'s Newton step and its
  hand-off at -708 by reading). Planted rows up to 1e100 spreads keep their order and read
  finite `z` (21.4 at `nu` = 1, 261 at 150).
- A huge row no longer poisons the sums (`e13_huge_row.py`, both builds). One target of 1e100:
  the old build read `z` = 1.1e100 and `cusum_sq` was NaN 300 rows later; the new build reads
  162 and every later value is finite. Targets from 1e150 up are dropped by the bank before
  the breaks see them, in both builds.
- Invariance (`lib_invariance.py`, both builds): 7 and 131 chunks against one, bit-equal;
  target times 2^20 and weights times 2^30, bit-equal; target times 1e6 and 1e-6, within
  6.3e-15; 200 zero-weight rows interleaved at the same clock leave every other row bit-equal
  and read a finite `studentized` themselves.
- The new sum's ageing and seeding order is consistent with the fourth moment's
  (`breaks.rs:479`, `:615-623`), and a state without it reads `m2 = 1` until its first scored
  row. The old sums hold raw ratios whose second moment is `nu / (nu - 2)`, so the first
  kurtosis after a load is a little high (4.8 for 3.6 at a half-life of 5): conservative, and
  gone within a few slow half-lives (the 0.44 above).
- The continued fraction's term count does not grow with `nu` (`e7_cf_terms.py`,
  `e7b_cf_terms_large_nu.py`): a lead I expected to confirm and did not.
- Heavy tails read no worse than before on `studentized`: t(5) past 1.96 on 5.3 to 6.3% of rows
  new against 5.6 to 9.8% old; past 3 on at most 1.2% against 1.3 to 2.7%
  (`lib_null_rates.py t5`, both builds).

### Leads not confirmed

- The spread's `sum(w^2)` after several hundred idle half-lives becomes subnormal before
  `sum(w)` does, which would make `nu` unreliable; not built into a test.
- Weights multiplied by 1e-6 change which rows are null in both builds (the bank's weight
  floor, not the breaks); `lib_invariance.py` prints `nan` for that case. Not followed.
- `student_t_sf` itself (exported to Python) still returns the three-term form beyond
  `x^4 > nu / 128` at `df >= 5e5` and 0 for `t^2 > 1400`; the transform routes round it, other
  callers were not checked.
- Whether the chi-square score of BRK-01 keeps its size under a horizon, where the factor's
  Student's t read follows it, was not examined.

<a id="upd-area-fac"></a>
## Update: The breaks' long-run factor under a horizon (FAC)

Findings: [FAC-01 to FAC-07](REVIEW-2026-12-11-UPDATE.md#area-fac).

### What was read

Read closely (at 52bab89):
- `crates/rheon-core/src/breaks/factor.rs` (whole file), `crates/rheon-core/src/breaks/read.rs`
  (whole file), `crates/rheon-core/src/breaks.rs` lines 1-720, 1040-1155, 1500-1660 and the test
  at 4874-4907.
- `crates/rheon-polars/src/checks.rs` 351-356, 543-640, 786-830, 1280-1298;
  `crates/rheon-polars/src/bank.rs` 5340-5395; `crates/rheon-polars/src/stream.rs` 1985-2015;
  `crates/rheon-polars/src/spec/diagnostics.rs` 393-400, 636-648;
  `crates/rheon-polars/src/spec/horizon_span.rs` 73-101.
- `CHANGELOG.md` 37-124 (the entry) and 213-240 (the clocked horizon's entry);
  `docs/DIAGNOSTICS.md` 113, 289, 461-471, 505-511; `python/rheon/spec.py` 1270-1290;
  `tests/test_breaks_factor.py`.
- Commits 334868e, e996bda, a488f1b in full for the files above; 2bfd8cc and 52bab89 for the
  parts that touch the reads.

Skimmed: `crates/rheon-core/src/breaks/pit.rs`, the `special/beta.rs` diff (`BetaPair`),
`crates/rheon-core/src/clock_kernel.rs` (the ring; another reviewer's area), the Rust unit tests
of the factor.

Not reached: the mutation and budget listings, the frozen state fixtures (they need `cargo`), the
arm64 timing records.

Could not test: the per-row cost. The machine ran at a load of 15 to 18 throughout; the same
script gave 4,000 to 8,000 ns a row on the new build and 3,800 on the old one where the entry
reports about 1,000 (`lab_time.py`, dev-wheel build, 4 cores), so no ratio from here is worth
printing.

### Checked and found sound

- **The ratio cannot cross 0.** The pair weights form a matrix that is a diagonal congruence of
  the entrywise product of two positive semi-definite kernels (the exponential in `|i - j|`
  from the two memories and Bartlett's triangle), so `G + 2B >= 0` for any terms, and
  `1 + 2 Be / Ge <= L + 1`. No steady row of the nine cells run on the new build was null.
- **`nu` is the right number on steady rows.** The delta-method degrees of freedom of the
  centred ratio on independent terms, from the dense forms, against the code's `nu`: 24.9 and
  25.4 (memory 9, 4 lags), 51.3 and 50.7 (20, 4), 10.5 and 11.0 (20, 20), 47.6 and 46.4 (50, 10),
  90.1 and 88.4 (200, 20).
- **Four times the memory is about the largest multiple at which that stays true.** With the
  level in the centring, the ratio's real degrees of freedom stop growing with the multiple
  while `nu` goes on: at 20/20, multiples 4, 8, 16 give `nu` 11.0, 27.9, 64.7 against a real 10.5,
  10.6, 9.9; at 9/4, 25.5, 57.6, 124.7 against 24.9, 31.0, 31.7; at 50/10, 46.7, 99.6, 208.6
  against 47.8, 71.4, 81.4 (`dense_memory.py`). On the replica the size at 20/20 rises to 6.1 to
  6.3% at multiples of 8 and 16. So the level costs the factor the gain a longer memory would
  have bought, and "four" is where the two meet. This is what the level centring loses; the
  entry's 0.1 to 0.6 point is the visible part.
- **Student's t at the Kish size is the standard answer.** It is the fixed-bandwidth
  approximation for a Bartlett variance (degrees of freedom about `1.5 n / (L + 1)`), with `phi`
  in the place of its mean correction. With no overlap the new build holds 4.5 to 5.1% where
  the old held 1.5 to 3.8%.
- **Boundaries on the new build.** The target's scale (`x 1e6`, `x 1e-6`, `x 1e-150`) moves the
  fields by under 7e-12; `x 1e150` gives nulls on both builds (`studentized` included, so not the
  factor's doing). A constant
  target and a target of zeros give nulls, an exactly linear one finite values; no NaN and no
  infinity in any field (`lab_misc.py`). On a clock with gaps 25 times the bandwidth, where no
  pair is inside it, the three fields equal the no-horizon run's; tied stamps give finite
  fields, null where `studentized` is null (`lab_clock.py`).
- **The old and new builds agree where they should.** With no horizon nothing in these fields
  moves between the builds in the runs made here.

### Leads not confirmed

- **A `quantile` fit with a long run of equal indicators.** The centred lag 0 of the indicators
  falls under `RESIDUAL * G` (`factor.rs:140, 371`) once the level fit absorbs a run of one
  sign, and `cusum` goes null at the moment the break is largest. Derived from the cut; needs a
  run of about 66 half-lives of one sign to reach 1e-10, so it may never bite. Not run.
- **Under the overlap `nu` is conservative** (the real degrees of freedom are 1.4 to 2.1 times
  it; FAC-01). A `nu` that used the estimated factor would give a little power back. Not tried.
- **The clock form of FAC-01.** The inversion needs the rows inside one bandwidth for `M`. Not
  tried on a clock.
- **A closed form for the `F` to `chi2` map at large `nu`** (a shrinking-factor form from the
  literature on the `F` tail) is within 2e-4 of a `chi2` standard deviation at `nu = 480` and
  off by 0.01 to 1 at `nu` of 11 to 47 in the far tail (`li_martin.py`). Not a replacement for
  Halley's steps as it stands.
- **The factor weighs the newest rows most**, which are the rows a break is in. Lagging the
  pairs' weights behind the CUSUM's would separate them further than centring does. Not tried.
- **`update_studentized` returns before ageing where the clock's ring does not admit a row**
  (`breaks.rs:428-495`), and the ring's `push` copies the row's terms into a new vector each row
  (`clock_kernel.rs`). Read only; the ring is another reviewer's area.
- **The per-row cost.** Not measured (see Coverage). The entry's figures are the only ones.

<a id="upd-area-ssp"></a>
## Update: The smoother on a clock: `smooth_span` (SSP)

Findings: [SSP-01 to SSP-09](REVIEW-2026-12-11-UPDATE.md#area-ssp).

### What was read

Commits: `2a547b7` (the feature), `6ea8a8a` (CLI cases), `2031262` (scoring instances), and the
parts of `1d2a5b2` and `2b3c8ec` that touch the smoother's files.

Read closely at `52bab89`:
`crates/rheon-core/src/kalman/smooth/span.rs` (whole), `kalman/smooth.rs` (whole),
`kalman.rs` (the trait additions, `step_as`, `gap_noise`, the weight scale),
`hmm/smooth.rs` (whole), `hmm.rs` (step entry, `smooth_advance`, `smooth_close`, `clear_lags`,
state-cap hooks), `hmm/options.rs`, `model.rs:1806-1820`, `clock.rs:316-420`,
`clock_span.rs:199-235`; `crates/rheon-polars/src/stream/span_smooth.rs` (whole),
`spec/smooth.rs` (whole), `stream.rs` (every site that names `span_sm`, `clear_lags`, the
weightless copy and its restore, the reset), `stream/state_cap.rs`, `bank/cap_prepass.rs`
(header and `at_risk`), `bank/refusals.rs` (the cap's words), `bank/smoothed.rs`,
`stream/build.rs:544-556`, `stream/weightless.rs`; the two builders' docstrings,
`python/rheon/_times.py`, `docs/OUTPUTS.md`, the two how-to pages' new paragraphs,
`docs/records/SPAN-INVENTORY.md`, PLAN task 538, the CHANGELOG entries, and
`tests/test_smooth_span.py`.

Skimmed: `kalman/tests/smooth/span.rs` (doc comments only), `stream/label_delay.rs`,
`spec/counter.rs`, the state fixtures (names only).

Not reached: the Rust tests and fixtures were not run (no build tool allowed);
`tests/test_cli_every_kind.py` (excluded by the brief); `hmm` under `tvtp_coef` with
`smooth_span` (read, not run); the non-Gaussian `kalman` filters with `smooth_span` (not run);
`Date` and `Duration` clock dtypes (only `Datetime` in ms and µs was run); a grid of half-lives
beyond the chunk and save/load checks.

Run on the built library at `52bab89` unless a line says "both builds". All scripts are in the
scratch folder `scratch/upd-smooth-span/`; each `.py` has its output beside it as `.out`. Timings are
from a dev-wheel build on one thread and are for comparing rows of one table, not absolute.
The project's own `tests/test_smooth_span.py` was run against the new build without its
conftest: 28 passed.

### Checked and found sound

- The slot algebra: `G_n = P_n Fᵀ (P⁻_{n+1})⁻¹` uses the prior the filter itself formed, so the
  smoother is exact for whatever the filter charged a gap, a weight or a tie. The independent
  oracle confirms it wherever the oracle models the filter (no ties, weights 0 or 1).
- Equal stamps: rows at the carrier's own stamp that come before it are in the value, the
  carrier and later ties are not; a tie never closes an observation at the same stamp.
- A row of weight 0 closes nothing and carries nothing (`kalman` always; `hmm` outside SSP-01).
  A row with a null target and positive weight does close spans, with and without `embargo`.
- Why `D <= E` is refused: at `D = E` no row is released inside a span before it closes, so the
  value would be the filter's. `D` slightly above `E` gives a real lag of `D − E`.
- Under `embargo` the value is read from rows already released, before the carrier is scored,
  so no ordering of releases can put an unknown label into it.
- `hmm` applies the transition once a learned row whatever the gap; the smoother matches the
  filter in this (the oracle agrees at irregular stamps). This is the recorded decision of PLAN
  task 146 and is not reopened here.
- The cap: a refused call leaves the state as it was; the bank is not stuck (rows that close
  spans are taken); a burst of more rows inside `D` than the cap holds is refused until the cap
  is raised, which is PLAN 537's recorded rule and is not reopened here. What the user sees is a
  warning past half and then a refusal that names the bytes and the three ways out.
- Refusals at the boundary: 0, negative, NaN, infinite, a bool, a string with no unit, both
  smoothers at once, a number on a temporal clock, a duration on a numeric one,
  `covariance_form="square_root"`, a cap below one observation. Each names the setting and the
  fix.
- Save and load inside an open span, and any chunking, to the bit.

### Leads not confirmed

- `hmm` while learning reads the newest transition matrix for every backward step
  (`hmm/smooth.rs:254-258`), not each row's own. It is the same in the rows form (the two agree
  to the bit on a row clock) and older than this change; whether it is the better estimate was
  not examined.
- `hmm`'s `smooth_advance` learns a row before the ring admits it, and once the cap is passed
  later rows are rejected (`hmm.rs:839`, `:2730`). Through the bank the pre-pass refuses the
  chunk first, so no half-updated state was reached; a direct user of the core crate might
  reach it. Not run (no Rust build).
- `write` returns early when its row index is past the frame (`span_smooth.rs`), leaving closed
  values in the model. No input was found that reaches it with values pending.
- `D` on the capped clock beside `E` on the elapsed clock under both `embargo` and a small
  `gap_cap`: reasoned to be causal (values come only from released rows), not run as its own
  case.
- The ring's memory in the process (heap blocks a slot) against the counted bytes: only the
  saved state's growth was measured.

<a id="upd-area-mem"></a>
## Update: Bank memory, the build and test cycle, budgets and CI (MEM)

Findings: [MEM-01 to MEM-03](REVIEW-2026-12-11-UPDATE.md#area-mem).

### What was read

Read closely at `52bab89`: `crates/rheon-polars/src/stream/scratch_pool.rs`, `stream/shared.rs`,
the changed parts of `stream.rs`, `stream/build.rs`, `stream/instance.rs`, `stream/drain.rs`,
`stream/label_delay.rs`, `stream/known_clock.rs`, `stream/weightless.rs`, `stream/counter.rs`,
`bank.rs` (group creation, resets, load), `bank/total.rs`, `bank/inline.rs`; in the core
`ewridge.rs` (the boxed window ring, the shared configuration, the out-of-line rule reads, the
stack row), `ewridge/identify.rs`, `ewridge/settle.rs`, `ewridge/footprint_tests.rs`,
`hoeffding_tree_regressor.rs` (the read path), `marginal.rs`, `gramfit/shard_merge.rs`,
`tests/golden.rs`; `crates/rheon-testkit/`; `crates/rheon-bench/tests/group_footprint.rs`,
`stream/footprint_tests.rs`; `budgets.toml` (every changed number and every new `[[raised]]`
entry), `oracles.toml` (every new `[[raised]]` entry), `scripts/budgets.py` (the raise checks),
`scripts/gate.sh`, `.config/nextest.toml`, `.github/workflows/ci.yml` (diff),
`tests/cargo_build.py`, `tests/test_scaling.py`, the CHANGELOG entries for these commits.

Commits: f5b1c59 (PLAN 665, bank part), 8e2e496 and 871cb30 (PLAN 592), e9551a3, 1d2a5b2,
2b3c8ec (fixes to main and CI), b304e0d (scaling tests), 6662b7a (arm64 timings: records only).

Skimmed: `scripts/quick.py`, `mutants.yml`, `oracle_hashes.toml`, the 48 new oracle cases and 33
tightenings (belong to the breaks diagnostics).

Not reached: nothing could be compiled, so the Rust tests that hold the sizes
(`size_of::<Stream>() <= 2368`, `size_of::<EwRidge>() <= 912`, 59 allocations a group) were read,
not run; the arm64 timings of 6662b7a; the source distribution (see Leads).

### Checked and found sound

- The scratch pool. A lent set is cleared to the state of a fresh one with its capacity kept,
  and the clearing destructures every field, so a new field cannot be forgotten. Scratch was
  never state, so a restored stream already began with fresh scratch at `47f0246`: any read
  before write would have been a save/load defect then. A run nested on the same thread (a group
  task stolen while the outer run waits on its instances) finds the thread's list empty, makes
  its own sets, and the outer run's sets replace them when it ends: allocation, never shared
  data. The lease returns its sets on drop, so a panic or an early return loses only a read copy
  that is cut again. What a thread keeps is its last run's sets at their high-water size:
  bounded by threads times the widest run, and smaller than what every group kept before.
  Confirmed by the bit comparisons above, including nested runs on four threads.
- The shared configuration. Everything behind the shared pointer is a pure function of the spec;
  at `47f0246` nothing mutated it per group. A model adopts the shared copy only when its own
  compares equal and encodes to the same bytes (so a NaN or a signed zero keeps its own), and
  every later write goes through copy-on-write. Bit for bit under both builds as above.
- `ewridge`'s stack row. The buffer is 32 numbers, zeroed each row; a wider row takes the heap
  buffer. `stack_row.py`: 29 to 35 and 40 features, pooled and grouped: predictions match a
  noise-free target to 8e-14 on both sides of the boundary and are bit-equal across chunkings.
- The identification rule moved out of line (`ewridge.rs:5223-5244`, `identify.rs`): the same
  conditions and arithmetic behind one test; EWR-01's and EWR-04's scripts give identical output
  under both builds.
- `hoeffding_tree_regressor.rs` (a fast read when no leaf interval is asked), `marginal.rs` (a
  named struct in place of a twelve-part tuple; the span work out of line) and
  `gramfit/shard_merge.rs` (field names for tuple indices, mapped one to one): no behaviour
  change; the generic sweep's tree and `marginal` cases are bit-equal across builds.
- `stream/label_delay.rs`, `stream/drain.rs`: renames and boxes only.
- The dev-dependency cycle (core, test kit, core): sound for integration tests, which link the
  one compiled core.
- The scaling check's stopping rule. `scaling_sim.py`: with least-of-rounds times, stopping at
  the first passing round after the minimum lets a cost just past the limit (a true reading of
  9.1 to 10 against the allowed 8) through in at most 16% of runs under very heavy disturbance
  (90% of readings inflated) and under 3% otherwise, a true reading of 12.6 or more in at most
  0.3%, and a linear cost passed every time. The order of the rounds matters little
  to a least-of-rounds estimator; the short runs are what help.
- The `known_clock`, `sarima` and resident-memory budgets: new cases and two tightenings.

### Leads not confirmed

- The source distribution. `rheon-testkit` is the first path dev-dependency in the closure of the
  crates the wheel is built from, and it depends back on the core. The source distribution is
  built and installed only in the release workflow, and PLAN 592's record does not mention it.
  Either the packer includes the crate (then test-only source ships in the sdist, against the
  manifest's "ships in nothing") or it leaves it out (then the workspace names a member that is
  absent and the build from source may not resolve). Not tested: nothing may build here. A CI
  step that builds and installs the sdist would settle it before a release does.
- The shared configuration is found the long way: each new group builds and validates a private
  copy for every instance, both copies are encoded to compare, and the private one is dropped
  (`stream/shared.rs:59-83`, `stream/build.rs:226`), though the core has a constructor that takes
  the shared pointer (`ewridge.rs:1227`). An instance rebuilt by a drift reset or a restart
  (`stream/instance.rs:243-256`) gets a private copy that is not shared again. Opening a group
  did not measure dearer than before, so the cost is small; the reset case was not measured.
- The read-only path (`stream.rs:3454`) still builds a fresh scratch set for every group on
  every call; it could borrow the same lease. Older, not measured.
- After the change a group still costs about 6 KB of fixed memory beyond its numbers (a
  `seqtest` group's 249 bytes ride on 6.7 KB). One allocation a group sized from the spec, in
  place of about 59, is the next step in the same direction; the gain was not estimated.

<a id="upd-area-inv"></a>
## Update: Invariants and "nothing else moved", tested by run (INV)

Findings: [INV-01 to INV-03](REVIEW-2026-12-11-UPDATE.md#area-inv).

### What was read

Run under both builds (Part A, C, D) or under the new build (Part B):

- All 49 spec builders at their smallest call, 35 fuller specs, the first review's 111 chunking
  and resume specs, a matrix over 19 model variants, 9 diagnostic sets and 11 time settings
  (rows, row embargo, `horizon_rows`, clock, clocked `embargo`, both, `label_clock`, groups and
  weights; 846 cases), 55 specs for models whose source the update touched or with rarer
  options, and 52 specs that only the new build can build (`horizon_span`, `robust_se_span`,
  `smooth_span`, `emit_breaks` under each horizon). 1,148 cases in all; 149 are refused at build
  by both builds with the same message (a diagnostic a model does not take) and are not counted
  below.
- Data: five frames of 1,500 to 2,400 rows with tied clock values, gaps past `gap_cap`, steps
  back, NaN targets and features, rows of weight 0, a label clock, groups, and a look-ahead
  target.
- Source read only to place a finding: `crates/rheon-polars/src/checks.rs`,
  `crates/rheon-polars/src/stream.rs` (the load check), `crates/rheon-polars/src/stream/state_cap.rs`,
  `crates/rheon-polars/src/bank/refusals.rs`, `crates/rheon-polars/src/stream/span_smooth.rs`,
  the top of `CHANGELOG.md`, `docs/records/STATE-CONTINUATION.md` (the sixty-third
  exception), `python/rheon/_spec_glm.py` (`refit_budget`).
- Not reached: the released wheels (no network), so "a release's state" below means a state
  written at `47f0246`, which writes schema 73 as the newest release does; the lazy path at one
  row per chunk; thread counts above 8; `drain_to`.

### Checked and found sound

- Chunk invariance of every new option, down to one row per chunk and across a save and load
  inside a ring, a bucket or a span: no field differs.
- No look-ahead through `emit_breaks` under `horizon_rows`, a clocked `embargo` or
  `horizon_span`, through `emit_specification` and `emit_robust_se` under `horizon_span` and
  `robust_se_span`, or through the smoothed fields of `kalman` and `hmm`.
- Rows of weight 0 change nothing on the other rows, to the bit, under every new option.
- The per-group row scratch lent by the thread: no value of one group reaches another at 1 to 8
  threads, in repeated calls, in chunks, in another group order or against a group run alone,
  at 1,500 and 4,000 groups.
- `predict()` and `fit()` under `smooth_span` and the rings: the state is untouched by a
  predict, equal after a fit and a fit-predict, and bounded.
- Damaged new-build states are refused or load as ordinary states; none crashes or hangs.
- The new build's own resume, and the old build's refusal of a newer file.

### Leads not confirmed

- `glm` in a grouped bank gave different `coef` lists on 59 of 33,205 rows when 1,500 groups
  were fed in another order, under both builds (`g_glm.py` to `g_glm6.py`). It is the
  documented `refit_budget`: past about 1,400 groups waiting on their refit at once, a new
  group gives its refit up, and which groups do depends on the order of the rows. With
  `refit_budget=inf` the orders agree to the bit. A recorded decision, not a leak.
- `total_bytes()` reads 1,326 bytes a group where the process holds about 9,700 (new) or
  15,100 to 15,700 (old). Seen in passing in `d_mem.py`; the bank-memory part covers it
  (MEM-01).
- `seqtest` timed 1.41 times faster under the new build in one session (2,885k against 4,079k
  rows a second), with ranges that overlap; not pursued.
- `kalman` with `emit_breaks` wrote its first `studentized` value near row 1,300 of the 2,400
  in the matrix frame under both builds, which is why its cross-build resumes at row 1,285
  match to the bit. Not looked into.
