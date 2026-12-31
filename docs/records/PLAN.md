<!-- kind: record -->
# rheon: design, open tasks and decisions

This file holds what is in force: the design (§1–§10, §12, §13), the open
tasks (§11, §25–§27) and the decisions that bind new work (§11a, §11b). The
rules for a change are in [CLAUDE.md](../../CLAUDE.md); a model's equations
are in its Rust module comment and in the guides.

A finished task leaves this file: one line in [PLAN-INDEX.md](PLAN-INDEX.md)
keeps its number and title, the CHANGELOG says what it changed, and a design
record, a test or the code beside it says why. Discussion, review findings and
measurements in progress stay in `.claude/coord/`. The numbers of closed
sections are listed under [Closed sections](#closed-sections), so a citation
of one still resolves.

## 1. Goal

Online regression, classification, covariance, clustering and time-series
models over data that does not fit in memory: ordered event streams, one per
group, with a clock, and equally a plain table in any row order, where decay
off (`half_life=inf`) is exact least squares in memory of the state's size.
One bank of models is used three ways with the same numbers:

1. **`ModelBank`** in Python, fed a chunk at a time, or handed a `LazyFrame`
   that it reads in chunks.
2. **A plan**: `lf.online.fit_predict(specs)` is the bank as a Polars
   IO-plugin source, a `LazyFrame` that streams when it runs.
3. **The `rheon` command**: files in, files out, configured in TOML, no
   Python.

Memory is the state plus a chunk on each. A surface that cannot stream does
not belong in the library (§6).

## 2. Core contract (`rheon-core`)

A model implements `OnlineModel`. `step` takes one row (the features without
the intercept, a target that may be missing, the clock step already capped,
the row's weight) and returns what it predicted; `predict` returns what `step`
would for that row and leaves the state alone. `rheon-core` knows nothing of
Polars, Python or a clock as a column.

- A prediction uses the state before the row's own target is learned.
- A model is deterministic given its rows in order.
- Nothing is allocated a row once the buffers have grown to their size
  (`rheon-bench`'s allocation tests hold it).
- The emitted `weight_sum` means the same in every model (CLAUDE.md rule 8),
  and a row of weight 0 learns nothing (rule 9).
- A withheld prediction carries its reason.

## 3. Common parameters

The parameters every model shares, with one name on every surface, are
documented in `python/rheon/_spec.py` and in the guides. What the design fixes:

### Clock semantics

- `0.5 ** (step / half_life)`, or `lam ** step`, is a row's decay.
- The clock is per group, numeric or temporal. Stamps are compared exactly, as
  integers where the column holds integers or a temporal type; only the
  difference becomes a float. The first row of a group has a step of 0.
- `gap_cap` bounds one step. It is required with a clock, because no default
  is right for every unit.
- A step back within a session is refused by default, naming the row, and the
  bank is left as it was. `restart_after_step_back` starts the model over past
  a threshold, and `on_step_back="skip"` drops the late rows. Every policy
  that carried on with an invented step was removed.
- A change of `session` applies `session_gap`, whatever the clock says.
- When a row is known, when it is learned and what it weighs:
  [TIME-RULES.md](TIME-RULES.md).

### Null policy

- A missing feature or weight skips the row. Its clock step is folded into the
  next accepted row's.
- A missing target is predicted and not learned; the row's other targets are.
- NaN, an infinity, and a magnitude past `INPUT_BOUND` (1e100) are missing.
  Inside the bound a model stays finite and keeps learning.

### Output

One struct column a spec. A model's own fields are declared in one place, and
the guides list them. `coef` is written on each group's last row in a chunk by
default, so that field alone follows the chunking; `coef_every` puts it on the
clock.

Three gates withhold a prediction: `min_weight` (an amount of data),
`min_settled_frac` (how far the decay window has filled) and
`max_error_inflation` (the estimation error against the noise, a default of
√2 where the model has the variance it needs).

## 4. Models

The first designs, which later models build on. Each later model's design is
its own record or row in [ENHANCEMENTS.md](ENHANCEMENTS.md).

### 4.1 `ewridge`: sufficient statistics

Decayed weighted means and centred co-moments (Welford's update), with the
intercept eliminated rather than solved for. An update is O(k²) and a solve is
a Cholesky factorization, on a schedule: the clock (`solve_every`), or by
default the weight learned since the last solve reaching `ln 2 / 50` of the
weight the fit holds. The schedule reads weight because a clock cadence never
comes due under a half-life much longer than the stream.

`ridge`, `feature_sets` and the lasso path are read from one accumulator at
the solve. Each entry of a `half_life` list is an accumulator of its own.
Under the default `target_gaps="own_rows"` each target is fitted from the rows
where it is present.

### 4.2 `rls`: solved exactly at every row

Square-root (QR) form: the state is the triangular factor and the rotated
right-hand side, updated by Givens rotations. The textbook recursion on the
covariance `P` is not used, because it drifts (after about 60 half-lives `P`
holds garbage) and can freeze.

### 4.3 `lasso`: a path

Coordinate descent on the standardized moments of 4.1, warm-started along the
path. The penalty each target is scored with is the one with the least decayed
out-of-sample error, as it stood before the row's own error joined.

### 4.4 `kalman`: random-walk coefficients

The process noise comes from a half-life for each coefficient, `(ln 2 · d /
h)²` in units of the noise for a row `d` clock units after the last, so the
steady-state gain matches 4.1's at any spacing. `half_life=inf` pins a
coefficient. The covariance is per target, since its recursion depends on the
target's noise; `share_p` shares one as an approximation, off by default.

### 4.5 `huber` and `quantile`

Reweighted least squares on 4.1's update, where a row's weight comes from its
residual before it is learned. `quantile` takes a Newton step on the check
loss smoothed over a band: inside the band a row is a least-squares row,
outside it only the score enters. The reweighting of iterated least squares
was dropped there because its weight is unbounded near a zero residual, and
frozen at that value it holds the fit near its own past. Under `standardize`
the scales are read from every row learned, not from the band's rows (the
user, 2026-11-23).

### 4.6 `ftrl`

FTRL-proximal for a logistic or squared loss, its accumulators decayed on the
same clock as everything else.

### 4.7 `EwCov`

The decayed weighted mean and centred co-moments behind the models above, and
`rp.spec.ew_cov` on its own. A precision matrix is solved for when it is read,
never tracked: the tracked form drifts as 4.2's does.

## 5. Model bank

- The specs are independent, so a chunk fans out over spec × group on the
  bank's own thread pool (`RHEON_MAX_THREADS`), and the numbers do not depend
  on its size.
- Chunks are ordered on the clock within a group. Without a clock the row
  order is the clock.
- A state file is versioned msgpack read by field name; what it is owed across
  versions is CLAUDE.md rule 5 and
  [STATE-CONTINUATION.md](STATE-CONTINUATION.md).

## 6. Why there is no expression

Polars hands a stateful user expression its whole column in both engines, so
an expression form of a model holds the data in memory, where every other
surface holds the state. It measured 7.3 GB on 12 million rows where the plan
measured 1.35 GB. It was removed (task 85). A Polars contract that runs a user
expression per morsel, in order, with state would reopen the question; nothing
less does.

## 7. Numerics

- f64 everywhere; `faer` factors and solves.
- Moments are weighted means, not sums, so they stay bounded on a long run.
- A factorization that fails is retried with a growing jitter on the diagonal,
  relative to the trace, and counted in `solve_failures`. A NaN is never
  written silently.
- A feature with no usable variance is dropped from that solve, with a
  coefficient of 0.

## 8. Evaluation

`rp.eval` scores the output columns with Polars expressions: metrics by spec,
group, target and clock window, comparisons between specs, and calibration.

## 9. Test plan

Tests download or generate their own data (CLAUDE.md rule 1), and
[TESTING.md](../TESTING.md) has the methods and the tiers. The classes, cited
by number:

1. **Oracle**: a model against an independent computation of its definition.
2. **Chunk invariance**: any chunking, and a save and load anywhere, gives the
   same bits.
3. **Out of sample**: a target of pure noise scores nothing.
4. **Clock semantics**: §3's rules, group by group.
5. **Null policy and warm-up**: §3's.
6. **Query ≡ bank**: the plan and the bank give the same output.
7. **State across systems**: a state written on one OS loads on the others.
8. **Benchmark**: rates by width, targets and half-lives; not a test.

## 10. Packaging and CI

One Cargo workspace; `maturin` builds the wheel from `crates/rheon-py`. The
Rust Polars version is pinned and py-polars has a measured range, so a
scheduled canary runs the newest Polars and a release runs the floor. The
release builds the wheels and the command for each platform, loads one OS's
state on another, and publishes after an approval.

## 11. Open tasks

Every open task is here, in §25, in §26 or in §27, whole. A task ends with its
tests, a commit naming its number, and one line in
[PLAN-INDEX.md](PLAN-INDEX.md) in place of its entry.

- [ ] 86. **The bank on Arrow, with Polars as an adapter** -- the bank is done,
      two pieces deliberately are not (2026-09-17). Parked by the user on
      2026-09-25 with everything that integrates Arrow or a new library.
      Goal: the bank takes and returns Arrow, so Polars is one way to use the
      library, and the boundary stops riding on py-polars' private
      `_export`/`_import`. Done, released in 0.7.0: the output path builds
      Arrow arrays and reaches Python through `__arrow_c_array__`, the bank
      reads an `ArrowChunk`, and every polars-shaped input decision is in
      `crate::arrow`. Open, in increments, each proven against the golden
      streams:
      - **The input direction from Python** still arrives as `PyDataFrame`. It
        is unbuilt, not blocked: `std::ptr::replace(ptr, ArrowArray::empty())`
        takes a producer's struct with public API (proven on the pinned
        `polars-arrow` in `tests/arrow_capsule_import.rs`;
        `docs/ARROW-SOURCES.md` §4). Prototype the input cast and multi-chunk
        handling first: that is the work.
      - **The accessor frame builders** were judged not worth rewriting:
        `closed_frame` is some forty columns on three polars list builders,
        and no second copy of polars is in the process where they run.
      - It would open any Arrow producer as a source and make Polars optional;
        the latter needs the Python side restructured too.

- [ ] 117. **Python versions.** S–L. A 3.15 CI leg when it ships
      (recommended); free-threaded builds (non-`abi3` wheels; not yet); a floor
      below 3.12 (no). Measured 2026-10-10 on 3.15.0: polars 2.0.0 passes
      where every 1.x still returns `None` from `struct.field`, `fill_nan`,
      `is_null` and `abs`, so the classifier needs `polars>=2.0.0` under a
      `python_version` marker (the user's call when it lands; recommended over
      raising the floor everywhere). duckdb, adbc-driver-manager and
      vowpalwabbit have no cp315 wheel; built from source the whole suite
      passes. When they ship: refresh the lock (pyarrow 26), add the marker,
      the leg and the classifier together. Until then CI's `lint` and
      `benchmark` name `UV_PYTHON: "3.12"`.

- [ ] 118. **Ideas waiting on a need** — kept so they are not lost; none is
      to be built without one, *each the user's call*: `log_loss` in
      `eval.sums`; the data summary stored column-wise, and an opt-out;
      `gram_block_rows` on `lasso`; an O(k) simplex projection; square-root-
      free Givens for `rls`; `sgd`'s iterate average; cohesion-gated
      re-placement in `kmeans`; boosted trees (after the real-data trial of
      BOOSTED-TREES §8); in clustering a second pass, DBSCAN over a retained
      sample, k chosen by EW SSQ, clusterwise regression, the prototyped
      clusterers; BEYOND-O-STATE's B3 (frequent directions), B4 (a
      fixed-lag smoother) and B5 (multi-lag residual checks); state as data
      and `save_state=callable`; E63's `weight_from`; a clock per window
      operator, Polars' `by=`: about two days' work, with one clock state and
      policy per clock in the windows' state (a new state version) and a
      second clock advance a row (expected under 5%, not measured). It
      cannot give a forward target off the spec's clock, and on a volume
      clock the rule for equal stamps holds a quote row until the next
      trade. Two composed calls give the column form today.

- [ ] 230. **Online-EM imputation for missing features -- an idea, the
      user's call** (from task 228's research, 2026-10-08). Impute
      `E[x_M | x_O] = μ_M − Λ_MM⁻¹ Λ_MO (x_O − μ_O)` from the Gram's own
      precision matrix `Λ`, refreshed on a schedule, and add `Λ_MM⁻¹` to the
      missing block (Cappé and Moulines 2009): a plain Gram of imputed
      rows, PSD by construction, unbiased under MAR in the limit. A Python
      replica measured risk 1.0-1.2 at p 200 (unguarded pairwise 885) but a
      warm-up bias of 0.5-3.9 sd; `Λ` in the state is `k²` more, and the
      refresh a cadence to choose. Next step if wanted: a measured Rust
      replica (warm-up bias, cadence, cost at k 1,000-2,000) before any
      design.

- [ ] 252. **No number changes without a test noticing** (the user, 2026-10-11:
      areas where numbers can change unnoticed, added as tentative items since
      a tolerance may have a reason; every untested path gets a test).
      **Order (the user, 2026-11-20): (a) is built before the Fable code
      review, in the simpler form**: CI runs `scripts/compare_release.py`'s
      bit-level comparison on every push, on each OS, against the last
      release's wheel from PyPI (both sides on one OS, so libm cannot differ),
      over a workload extended to the risky paths (the fold, a compensation
      with a non-zero low part, a clock crossing a session, a temporal clock
      at a decade's age, a state saved and loaded mid-stream, zero-weight and
      null first rows); the job fails when a field moves without a CHANGELOG
      entry declaring it. (c) is task 527. Also open: the tentative (a) as
      first written, a committed bit digest of every output field on that
      workload, where a field through libm (`exp`/`ln`) is left out, held per
      platform or to a tolerance, decided field by field.
      *Done 2026-10-13*: every reachable untested line has a test (lines left
      are listed by reason: defensive arms, `unreachable!`, debug
      assertions), and every tolerance in `clock.rs`, the bank's clock
      readers, `bocpd.rs`, `comp.rs` and `cluster/` has its reason beside it
      or became a bit pin. Measure coverage per test binary and union: merged
      llvm-cov profiles lose counts.

- [ ] 261. **Fit and predict in one bank** -- requested by the user
      2026-10-14 ("Add a plan item to allow fit and predict in one bank").
      Today a bank serves `predict` or learns, never both at once:
      `fit_predict`, `fit` and `fit_predict_batches` take the bank
      exclusively for each native call (one chunk; `try_borrow_mut` in
      `crates/online-py/src/lib.rs`), and a `predict` arriving meanwhile
      from another thread is refused with "the bank is in use on another
      thread", not made to wait. Between chunks the borrow is free, so a
      `predict` succeeds or fails on timing alone. Serving while learning
      takes a second bank, refreshed by save and load. (Task 260 is held
      by the faer kernel branch.)
      **Requirement:** (a) `predict` (and `predict_arrow`) on a bank that
      is learning returns, scored against a consistent state: the state
      as of a chunk boundary, never a chunk half learned. Learning order
      and every number `fit_predict` writes stay as they are, to the bit
      (hard rules 2 and 3), and concurrent `predict` calls still never
      wait on each other. (b) In one call, some specs learn while others
      only score, frozen: a per-spec choice rather than the whole call's
      `learn_only` -- or a documented reason not to, if (a) and a second
      bank cover it.
      **Options for (a), cheapest first:** 1. wait, do not refuse: a
      blocking lock taken per chunk with the GIL released, so a `predict`
      waits for the chunk in flight (at most one chunk's time) and sees
      the state after it; 2. publish a snapshot at each chunk boundary
      that `predict` reads while the next chunk learns (no wait, one
      chunk stale), copy-on-write per group so only the groups a chunk
      touches are copied; 3. both, chosen per bank. Each option's
      memory and per-chunk cost measured before choosing (CLAUDE.md:
      a per-row or layout change carries its cost), on a wide `ewridge`
      and on many small groups.
      **Check:** a thread scoring in a loop while another streams a
      LazyFrame through `fit`: no refusal; every `predict` result equal,
      to the bit, to `predict` on a copy of the bank saved at some chunk
      boundary of that stream; the stream's own output equal to a run
      with no scoring beside it; under (b), a frozen spec's state the
      same bytes before and after the call, its output equal to
      `predict`'s.
      **Potential gain:** one process serves and learns from one bank:
      no second bank in memory, no save/load refresh loop, and no
      refusal to retry on timing.

- [ ] 1167. **`ewridge`'s condition test asks whether the solve keeps a digit,
      not whether the sums hold one** (as in 2.3.0). A direction inside the
      sums' rounding can pass `3k γ ‖H⁻¹‖₁ < 1`, is solved as given and the
      guard never sees it: a target needing a difference is 0.10-0.17 residual
      sd off on every row with a pair `3e-7` apart and no decay, 0.5-47 off
      with `1e-6` apart under a 40-row window. Refuse such a system as given,
      from `‖H⁻¹‖₁` and the rounding the guard reads (`√(2n+5) u`; a window's
      subtracted sums and means), cut by the error in standard errors, so the
      ladder and guard judge it; then the window's sums at its rows
      (`g √n u`), the clause read along the step, and a target with gaps under
      `pairwise`. No exact dependence may be withheld. Measure moved solves,
      oracle grids and solve time. Outputs move; no new state.

- [ ] 1168. **Hold the schema 75 and 76 `vector_ar_window` fixtures field by
      field**: their checks are relaxed for 14 `fit.ready` numbers, so every
      other field there should be compared on its own. Tests only.

- [ ] 1169. **Say that `ar` withholds a design whose lags are exact copies**
      where `ewridge` now serves (`ar.rs`, `DEFINITE = 1e-10`): it reads orders
      and standard errors from the same system, so it stays. Docs only.

- [ ] 1170. **`tobit` keeps its sums about references near its rows** (built,
      schema 78, `crates/rheon-core/src/reference.rs`, for 1179 to use). A level a column moved past 16 spreads, and a line in the features
      moved where they leave the target under 1/257 of its diagonal. The
      user, 2026-12-30: a saved far state carries its sums over
      (`Tobit::take_up_sums_about_0`), and rule 5's 119th exception for the
      kept `tobit` and `tobit_gap` fixtures. Lands after 2.4.0 is tagged at
      schema 77. What is left out is 1210.

- [ ] 1171. **`kalman`'s definition under unequal `coef_half_life` makes
      correlated coefficients over-certain** on ordinary rows (slow one's rms z
      2.0 at feature correlation 0.9, half-lives 60 and 1440). Build the
      sequential rule: slots slowest first, `P = LL'`, `A = L diag(2^(d/h_i)) L'`,
      cap `X = P + pmin(A − P, (cap·I − P)₊)`; equal half-lives to the bit.
      Unequal steps go O(k³), costing about 0.7, 1.8 and 4.4 times the row's
      update at k = 3, 8, 20. No layout change; four goldens move. First the user: old states
      switch, and where a slow group is pinned it departs from West and
      Harrison (both recommended).

- [ ] 1172. **`kalman`'s discount, left over**: one half-life with unstandardized
      scales 1e6 apart and more goes through the eigensolver (0.15 off at 1 and
      1e8 after a gap of 30); `summary()` should count the per-slot fallback
      (`apply_discount_per_slot_fallback`); unequal half-lives take 1.5 to 1.7
      times 2.3.0's time at k = 20 on rows that reach the cap (1.25 to 1.56 on
      streams with a night gap long against the half-lives), to tune after 1171, whose
      uncapped step needs no eigen-solve.

- [ ] 1175. **`check()` and `docs/DATA-QUALITY.md` state no level limit for
      `multinomial` without an intercept**: add it to `_check.py`'s limits at
      1e4 spreads, where the ridge reads 1e-6 of the mean square and pulls a
      slope. With an intercept, and for `ordinal`, there is none since 1173.
      No outputs move.

- [ ] 1176. **`multinomial` without an intercept keeps the ridge rule and
      faults 1173 cured beside one**: a shift is no change of coordinates
      there. Measure from which row or ridge a constant feature stops the fit,
      and cure or state it; one form is a level held by the constraint
      `b_c = β_c'ρ`.

- [ ] 1178. **Floors far from 0, unmeasured**: `sarima` forms a regressor's
      spread as `m2/sw − m²` (`sarima/est.rs`, 0 past 6.7e7 spreads), and fits
      with regressors of sd 1e-4 to 3e-4 differ, untraced; `garch`'s `ω` floor
      is a share of the input's mean square.

- [ ] 1179. **`glm` far from 0**: a feature's level puts the fit 0.042 standard
      errors off at 1e6 spreads and 0.66-2.1 at 1e7, served with no reason
      (raw Gram; it already keeps the features' means). Also measure `hmm`'s
      switching regressions, the `sandwich`, `breaks` and `clock_hac` sums and
      `bandit` without an intercept. Outputs move.

- [ ] 1180. **`glm`'s refit runs all its passes at the rounding floor beside
      frozen rows** (from 1e3 spreads): under `max_state_bytes` it counts false
      solve failures and a slide becomes a commit. Give it `tobit`'s rounding
      bound. Outputs may move; no state.

- [ ] 1181. **The other lattices form `y ± h/2` too** (normal, gamma, lognormal,
      t, skewt, ged): `log_score` 1e-6 off at 1e11 ticks, the normal's location
      0.12 SE at 1e14, where t's null pattern flips. Pass the cell's lower edge
      and step, as `weibull` does. Outputs move far out only.

- [ ] 1182. **The outlier option, left after the bank form**: a fused read for
      the hot models (B's two calls are the measured cost; bit-identical); the
      GLM family's target part (on the Pearson residual); `garch`'s cap on the
      news, then `dcc` and `deco`; and the moment models, measured first
      against `MinCovDet`. Lags are 1183.

- [ ] 1183. **A wild or light value read back as a lag** is not judged. In `ar`
      and `vector_ar` a light row's value moves later fits by 6e3 spreads; the
      outlier option leaves `sarima`'s next row 8e5 spreads off, and
      `vector_ar` withholds most of a stream as `below_warm_rows` after targets
      of 1e8, option or not. Recommended: an equation weighs, and takes the
      factor of, the least of the rows it reads (rings, a later schema; equal
      weights keep their bits), and `holt`'s seasonal ring with it. Keeping it
      and documenting a null target is the other: the user's.

- [ ] 1184. **`outlier_threshold` is refused under a log or identity link**:
      `glm` and `kalman` poisson, tweedie, gamma and inverse_gaussian, `glm`
      identity, and `ordinal` other than logit, since a far feature moves the
      fit on a row of little weight (poisson and tweedie: 9 to 15 times the
      clean error). Bound the
      feature under the link, then lift each refusal. New settings only.

- [ ] 1185. **A node or rule made by one row takes its target whole at any
      weight**: `amf_regressor` (one row of weight 1e-12 and target 1e5 makes
      it predict 14,160 there; wild targets, 1,780 times the clean error) and `amrules`' new
      default rule (5 predictions up to 9e5 spreads off). Let the say grow with
      the weight, e.g. shrink to the parent by `w/(w+u)`; underived. Outputs
      move; `amf_regressor` then takes the option.

- [ ] 1186. **Tree classifiers take structure from a value at any weight**:
      `hat_classifier`'s error goes 0.039 to 0.106 from rows of weight 1e-10
      (`hoeffding_tree_classifier`'s does not); under wild features its log
      loss is 0.515 clean, 0.644, and 0.565 with the option at 5.

- [ ] 1187. **A light wild row still moves three kinds at any weight**:
      `isotonic` (on the lowest or highest feature it becomes a level), `glm`'s
      one-time refit (taken or skipped by it), and `knn_regressor` where every
      neighbour is light.

- [ ] 1188. **`realized`, `power_variation`: a product takes its latest row's
      weight**, so a far return of weight 1e-100 enters the next product whole
      (9e6 and 3e9 spreads). Take the least weight of the rows in it; equal
      weights keep their bits. Check fixtures with uneven weights.

- [ ] 1189. **`dynamic_factor`'s filter does not read the row's weight** (a move
      of 3.8e4 spreads). Update at noise `R_i·u/w`, as `kalman` does, so weight
      to 0 is the predict-only step; check the smoother and M-step. Outputs
      move on uneven weights.

- [ ] 1190. **`fm` learns a far value whole where its feature's scale is in use
      and too few rows bear on it** (`N·mad²/s²` under `1/0.3²`): the 2nd to
      17th row after a gap of 4 half-lives, and every row at a half-life of 5-7:
      3.8e3 times the weight-0 error, 2.7e7 with `fields`. Try the bound
      wherever the scale is in use, or widened by the scale's uncertainty, on
      seeded streams against truth, counting rows passed over. Closes 21 of
      2,520 returning-target families, up to 14% worse than 2.3.0; `gap_cap` of 3 half-lives
      avoids them. Then turn over
      `a_wild_light_row_that_no_bound_holds_starts_the_returning_target_again`
      and drop `Scaler::span`'s one-row reading. Outputs move.

- [ ] 1191. **`tobit`'s target part judges the clamped prediction** past a
      censoring limit: under the option the censored side stays 23.8 times the
      clean error (1.6 the other). Judge the latent residual on uncensored rows.

- [ ] 1192. **`ordinal` probit's score of a contradicted label grows as
      `β·x²`**: 4.0-5.4 times the clean error at `outlier_threshold=5`, 1.0
      under logit. Bound it as `glm` probit clamps its mean. Outputs move on
      wild rows.

- [ ] 1193. **Outlier scale, follow-ons**: `outlier_half_life` (a real shift
      believed sooner); the farthest value kept beside each range and cut again
      (features first; two rules failed, so Fable first); more than one kept
      slot a side (32 bytes each, for masked values). State in the option, a
      schema.

- [ ] 1194. **When the extreme value came**: `min_row`/`max_row` in
      `ColumnStats`, two ordinals a column (measure in Budgets first), so
      `dominant_value` can say the row. Also its "one value but one" line still
      shows on 279 of 2,000 groups of three rows and two values.

- [ ] 1195. **Judge and learn the scale's residual as `e²/(1+h)`** in the Gram
      kinds (`rls`, `kalman` hold `h`): exact recursive residuals, no state; a
      wide fit's early residuals hold the cut wide. Outputs move with the
      option on.

- [ ] 1196. **Two option limits the docs should state**: `pa` at a level of 100
      needs a half-life, and `sarima` at a level other than 0 gives the
      target's scale no row (cause untraced).

- [ ] 1197. **The Windows memory check asks for a tightening on one read**
      (`rss.ewridge_window.windows` 111.66 against 141.629 MiB, one low sample).
      Take a second read before saying "tighten".
- [ ] 1201. **`quantile`'s variance while its Gram mixes two kinds of row**
      (from 1166). The warm-up's rows are least-squares ones, whose part of
      the variance is `σ²`, not `s²`; at 90% errors of sd 0.03 and 10% of 0.9,
      `s²` is about 1/75 of it, and a pair `3e-7` apart that the target does
      not need (k = 10) is withheld on 0.55 of the rows at the median and 0.61
      at 0.9, `ewridge` on 0.23, until the refit. Hold `L`, the decayed Gram
      weight of the least-squares rows, one f64 a target, at `Robust`'s next
      layout change, and judge by `V = (L σ̂² + Q s² τ(1 − τ)) W_obs / W_J²`,
      `Q` the raw weight of the rest. `σ̂²` cannot be `sig2`: it is the mean
      square about the predicted quantile, one step ahead. Tried for the pure
      warm-up in 1166, on 40 seeds of each of 12 designs at two levels, it
      served 839 rows whose target needed the difference, at 2.11 rms where
      a fit handed the difference misses by 0.57, to free 145 rightly.
- [ ] 1202. **A residual scale for `expectile`'s one pass** (from 1166). It
      holds none, so at `ridge=0` it withholds every near pair, needed or not:
      a float32 copy of a float64 column on every row, one rounded to 9
      decimals on 0.99, where a window, `huber`, `quantile` and `ewridge`
      serve them. Hold the target's weighted second moment, one f64 a target,
      at the next `expectile` layout change, and judge by a tenth of a
      standard error as the others do.
- [ ] 1203. **`expectile`'s adaptive refit never commits on dependent
      features at `ridge=0`** (from 1166): `refit_rule::leverage` has no factor
      and answers `None`, so every try is thrown away, the rows are held to
      `max_state_bytes`, and the one pass stands, its rows before the first
      fit at least squares' weight. With a copy, k = 5, 1,500 rows, no decay:
      0.058 rms from scipy's batch fit at 0.02 and 0.056 at 0.98, 0.014
      without the copy; `refit_rows=200` gives 0.017 with and without it, and
      with the refit off both are at 0.054 to 0.058. Read the leverages from
      the judged, raised system. `huber`'s check answers the same; its fit
      with a copy was no worse (0.0084 against 0.0088).
- [ ] 1204. **The ridge's `O(k)` shortcut for `expectile`'s centred one pass**
      (from 1166). On strongly correlated features (0.95, 0.999) the condition
      is estimated on every row, 7 to 9% of a row at k = 30, the default ridge
      included. `solve::condition::ridge_holds` settles it from the diagonal:
      about 15 lines and an unsaved flag, true while the Gram is built row by
      row; not for a slid buffer's sums or a fit through the origin.

- [ ] 1210. **`tobit`: a line at the start, and a line the factor cannot see**
      (left out of 1170; both as in 2.4.0). (a) The start reads its rows about
      their levels but not about a line, so a target that swings along its
      features by many `sigma`s is `not_identified` or starts late. Rows
      withheld of 3,000 (one feature, no decay, one stream a cell), by the
      share censored and the swing in `sigma`s: with none, 8 up to 10,000 and
      all at 20,000; with 50%, 26 up to 6,000 and all at 10,000; with 90%, 155
      at 1,000, 1,028 at 3,000 and all at 6,000; with 99%, 936 at 1,000 and
      all at 3,000.
      Over ten streams a cell, all ten start up to 10,000 `sigma`s at 0%
      censored, 6,000 at 50%, 3,000 at 90%, 1,000 at 97% and 500 at 99%. At 8
      features and 90% censored, a line of 1,000 `sigma`s gave one stream its
      first fit at row 330, the same rows without the line at 50. Read the start's
      rows about their least-squares line, with a guard at the rounding that
      tells a near line from an exact one, which today's refusal gives for
      free: a derivation and a review of its own. (b) `off_its_line` needs a
      factor (`fac_ok`), and there is none where the pivot is under 1e-12 of
      its diagonal. A feature that stands still for 100 half-lives and then
      varies with the target running along it by 1e7 `sigma`s takes the pivot
      from above 1/257 to under 1e-12 in one row: 3,000 of 3,000 later steps
      fail to solve, the fit stays where it was (5e7 standard errors off) and
      no row is withheld. At 1e6 `sigma`s it is right within 3.3e-6. A factor
      that fails at `theta`'s pivot alone is itself what the test looks for,
      and its rows before that pivot give the line.

- [ ] 1215. **`multinomial` and `ordinal`: an undecayed state saved by 2.4.0 or
      earlier from 1e4 spreads on heals only as new rows outweigh its own**
      (left out of 1173): its slope is where the ridge on the mean square
      pulled it, its information is sound or stated again from the spread
      (`restate_lost`, past 5.6e6 spreads at 20,000 rows and 2.1e6 at a
      million), and no step reads that the ridge changed. Setting that
      information to 0 heals it to 0.02 to 0.05 of the old loss within some
      thousand rows, but the first 10 to 100 rows after the load were up to 3.4
      times (`multinomial`, three far features) and 4.2 times (one, ten million
      rows) worse than 2.4.0 going on, and some of them were withheld. One Newton step at the load on the known
      change, `θ += (G' + P_new)⁻¹ (P_old − P_new) θ`, cut the gap 7 to 17
      times in a prototype without a decay, and made it worse under a
      half-life, where the prior's age was likely misread. For the undecayed
      case alone, with the model's own `Prior`.

- [ ] 1216. **`multinomial` at `ridge=1e-6` turns on a feature's last bits**:
      moving one feature by 1e-9 moves the slope of another, back after 45
      half-lives stood still, by 1% and a probability by 0.02 with the gate off
      (2e-15 at the default ridge, 7e-8 at 1e-3), in 2.3.0 as now. Find what
      amplifies it, and cure or state it.

- [ ] 1217. **`multinomial` and `ordinal`: a feature that first varies after
      the start has committed** is learned one step a row, and a probability
      sits up to a quarter of its standard error from the batch fit's for the
      first hundred such rows (0.013 on average in `ordinal`, 0.024 in
      `multinomial`; 0.003 and 0.004 over the next 400), whatever value the
      column stood at (found with 1173). Before 1173 a column standing away
      from 0 held the start open and hid it. Find a form that reads a feature's
      first varying rows as the start reads its own, within the buffer's room
      and with no count of rows, or state it in the docstrings.

- [ ] 1211. **Remove a line that does nothing in `EwRidge::run_solve`** (after
      2.4): `sol.resize(k * m, f64::NAN)`, where no rung could be solved. Every
      caller takes a solve without a factor as ill and does not read `sol`, and
      `record_solved_into` writes its own NaN. Delete with it its two entries
      in `scripts/mutants_equivalent/rheon-core-ewridge.toml`. No output moves.
- [ ] 1212. **Drop the window guard that no accepted spec needs** (after 2.4):
      the filter `is_finite() && > 0.0` on `memory_window()` in
      `Spec::outlier_decay` (`spec/outliers.rs`), and the same guard in
      `Spec::fit_memory` and in the match on `memory_window()` further down
      `spec/diagnostics.rs`. `Spec::check` refuses such a window first. For the
      kinds that take `outlier_threshold`, `bank/new_bank_tests.rs` holds this
      at every door; before the two in `diagnostics.rs` go, hold it for the
      other kinds with a window too. Delete with the first its two entries in
      `scripts/mutants_tolerated/rheon-polars-spec.toml`. No output moves.

## 11a. Decisions in force

Dates are the user's decision unless a line says otherwise. A decision that
[CLAUDE.md](../../CLAUDE.md) or [VERSIONS.md](../VERSIONS.md) states is not repeated here.

**Scope**

- Nothing that integrates a new library, imports Arrow, or tests against a
  licensed library is built until the user lifts it (2026-09-25; task 86).
- No patch is proposed to Polars (2026-10-06). Anything filed upstream is the
  user's to file. Three findings nobody has filed: py-polars 2.1.0's lazy
  `merge_sorted` breaks ties across frames in no fixed order; Polars'
  `timezones` feature does not compile without `dtype-date`; `rrcf` 0.4.4's
  leaf cut picks dimension 0 for 64% of insertions.
- The tree models' XGBoost and LightGBM adapter stays private until its passes
  over the data are fixed (2026-11-18; task 470).
- New state, log results included, is welcome while its size is bounded by the
  model's shape or a window, and one pass still fits it (2026-11-20).
- A decayed form and a windowed form come with every new model where feasible
  and checkable (2026-11-19). Checkable means an oracle settles it: the
  library's fit with the decay's weights, or on exactly the window's rows. A
  form with no oracle is not built until one exists.
- `audit` remembers the whole history by design, and `half_space_trees` and
  `random_cut_forest` forget by window or eviction, as their definitions do
  (2026-12-16; task 776 is the opt-in decayed form).
- The library offers building blocks, not a finished business calculation
  (2026-11-23): option pricing, order-flow toxicity and the like are
  compositions of its operators.
- A new option defaults to off, so no existing output moves (2026-11-20).
- A guide rewrite, a README pass or a restructure of the docs is discussed
  with the user first; a new component's section and basic upkeep are not
  (2026-11-24).
- When a task needs data, ask the user (2026-11-23). A test in the repo still
  generates or downloads its own.

**Interface**

- Everything that makes a feature lives in `rheon.polars.ops` (2026-11-24),
  and each wave's new public names are reviewed before its push (task 580).
- A window or a span is taken in rows and on the clock wherever it can be
  (2026-11-21; task 538). A count of rows says so in its name (`*_every_rows`,
  2026-10-06), and `closed` names a window's edge as Polars does.
- A cadence that refreshes a readout counts every row; one that acts on what
  was learned counts learned rows (2026-10-06).
- An optional or provisional surface is marked unstable rather than frozen
  (2026-10-06): the Arrow export, `rp.sim`, `rheon.corr`.
- The key column's dtype is recorded in a bank's state, and a chunk in another
  form is converted or refused, never read as a new group (2026-10-06).
- `coef` stays a `List`, not a fixed-width `Array`: a null row of an `Array`
  still holds its k values, about 200 times the memory at the default cadence
  (2026-10-11; task 725).
- `target_gaps="own_rows"` is the default (2026-09-14), `share_p` is off
  (2026-09-28), and a target relative to a level was removed (2026-10-07): the
  caller subtracts the level first.
- `smooth_lag` is refused beside `label_clock` (the coordinator, 2026-11-24).

**Memory budgets**

- `window_budget` is 256 MiB (2026-09-28) and `refit_budget` 320 MiB
  (2026-11-05). Every cap on memory is one the caller can raise (2026-12-12).

**Numerics and tests**

- No blanket epsilon in a test (2026-10-24). A build compared with itself is
  exact. A test pinned to the bits of a value that went through a platform's
  `exp` or `ln` changes its stream, not its tolerance. A comparison with an
  oracle gets a derived bound in ulps, measured on every platform and written
  beside it. The reason: on Windows those functions come from a system
  library that changes with the OS build, and one CI label is a pool of
  different processors.
- An outside crate for special functions must be stable, widely used, and give
  the same bits everywhere (2026-11-23). `statrs` and `puruspe` call the
  platform's `ln` and `exp`, so the special functions are the library's own.
- The default x86-64 wheel needs x86-64-v3; `rheon-compat` is the build for
  older processors (2026-11-18).
- `lasso` sweeps with the split form from 40 features everywhere
  (2026-11-20): at 32 it was slower on x86-64 with three penalties.
- "Worse on one platform" is judged over two code layouts, the build and the
  same build with functions aligned (2026-11-01). A time that moves under
  about 3% with an unmoved instruction count is layout. Aligning every
  function in the release was measured and refused: it narrows some spreads,
  widens others, moves unchanged cases by −4.4% to +5.1% and adds 2.65% to
  the text.
- Instructions are not time. `holt` once grew 17.6% in instructions and 52% in
  time, because its new divisions sat on the chain carried from row to row. A
  speed claim is timed ([AGENT-WORKFLOW.md](AGENT-WORKFLOW.md), "Speed claims").

**Agents**

- A cloud session whose container restarts may push an untested head to
  `vm/wip-<task>` and nowhere else (2026-11-24).
- A Fable review runs when the user triggers it (2026-11-23).

**Closed on correctness or measurement; reopen only with new evidence**

- AgACI and SAOCP under a delayed label
  ([CONFORMAL-STEP.md](CONFORMAL-STEP.md) §6), momentum optimizers, PA-II,
  `Q·d` in `kalman`'s predictive variance, and standard errors on `lasso`
  after selection (2026-11-20).
- **A ridge that acts as a floor on the slopes' information** in `glm`,
  `ordinal` and `multinomial` (tasks 844, 863). A diagonal floor misses the
  direction two collinear features leave open, takes a strong slope for an
  unplaced one where the curvature is small, and is the gradient of no
  penalty. A ridge that never ages biases a decayed fit for good.
- **An absent class's prior rows at the average probability**, not at the mean
  row (tasks 843, 862). The average's log has an indefinite Hessian, so the
  fit is no longer unique, and no bounded recursion carries it. No served row
  is affected at the defaults: a class without rows withholds them.
- **An exact re-linearising recursion for the log link** in O(k²) state (task
  820). It exists only for a Gaussian design; the third-order expansion is
  unbounded below. The replay and the curvature re-read stand in its place.
- **A correction in one pass for `tobit`'s lag under drift** (task 850). A
  common rescaling of past curvature exists only where the curvature is an
  exponential of the linear predictor, as under `glm`'s log link, where it is
  built. A censored row's is not.
- **Taking a returned refit reservation again in the middle of a grouped
  stream** (task 874). Whether a group arms its refit again depends on its own
  state, so the order of admissions would need every group to wait on every
  other, or would depend on the chunking. No model asks for it: `glm` goes on
  past a gap with its refit run (task 915).
- **`multinomial`'s gate on the probability's expected error** (task 864),
  the form `glm` has as `se_gate="probability"`. On steady streams the rows it
  adds must err by less than the limit, 0.0937 nats. With 3 classes, 3
  features, slopes of length 1 and a half-life of 10 rows, the 0.22% of rows it
  added erred by 0.132 (standard error 0.0065). Where the signal is strong it
  added 8% to 65% of rows at 0.009 to 0.028, and for three half-lives after a
  signal dies 4% to 7% of rows at 2.6 to 4.4.
- **A robust M-estimator inside `rcov`** (task 769). `rcov` corrects a block's
  realised covariance for noise in the prices and starts over at each block.
  Its decayed form is `spot_bandwidth` (task 789), a robust scatter model task
  790. The bandwidth is given and has no default: Figueroa-López and Wu's rule
  estimates the variance and its own variance from a first pass over the
  period, and a one-pass plug-in came out at 0.09 to 9.7 times the best
  bandwidth by its pilot.

### Known limits, found in review and left

- A window span of more than about 97 days in nanoseconds is held to the
  nearest nanosecond of an f64, so it can be 1 ns off. An exact integer span
  would touch every windowed model's state.
- `merge` with a saved state that holds a tie, followed by a slice of its
  output, can drop a held row: the slice does not say how many rows of each
  input it read.
- The leakage check compares pairwise-complete moments with variances over all
  rows where targets have gaps, since per-target feature variances are not
  kept.

Open, for the user, none blocking: whether `holt`'s decays should use the
library's own `exp2`, which would make its state the same bits on every OS at
about 1.4 times the cost of that call; whether `ewm_profile` should withhold a
harmonic's variance when its fit passes through every row; and what
`break_wald` should report under `half_life=inf`.

## 11b. Measured and left out

Speed proposals that lost, kept because each looks worth trying. Where an open
task re-checks one, it is named.

| proposal | what the measurement said |
|---|---|
| Fat link-time optimization, or building for the host's processor | −2.1% to +3.2%, and about 3% at 20 features; the second is not portable (task 741) |
| Hand-written SIMD in the models | from 5 to 50 features the arithmetic grows 72 times and the time 6.0 times: the compiler vectorizes it already |
| A GPU, or batching solves into BLAS | a solve takes microseconds up to 50 features, less than the hand-off |
| Splitting one stream's recursion over threads | row i needs the state after row i − 1; any split changes the numbers |
| Another global allocator | the extension must share Polars' (CLAUDE.md, "Linking") |
| `rls`: column-oriented back-substitution, interleaved sums, the decay folded into the rotations | no gain |
| Scanning files in Rust for the Python bank | about 6 times slower on CSV |
| A `filter` applied inside the plan's source | 0.81 GB against 2.54 GB at 12 million rows, but a predicate that is not elementwise means something else there |
| Fewer pipelines in a scan | 2.7 s to 3.9 s and 7.1 s |
| Two-pass moments in the data summary | the chunk decides the bits |
| Updating half of a symmetric Gram | 49% to 107% slower for the mirror store, and other bits, since `((a·b)·d_i)·d_j` is not symmetric in i and j (task 740) |
| Forking `marginal`'s pairs over threads at every row | 0.6 to 1.7 times the speed; batches of rows are used instead |
| Larger tiles for `marginal` | +16% at 10 targets, −5% at one (task 737) |

## 12. Questions the first design left open

1. A session change that is neither a gap nor a reset: `session_shrink` with a
   long half-life mixes the state toward a slow-moving twin.
2. Targets that need different amounts of data: `min_weight` takes one entry a
   target.
3. A public dataset for tests: Binance's daily files, fetched on demand and
   cached.
4. A row of weight 0 after a gap so long that the decay is exactly 0 (from
   1,075 half-lives on) forgets the history, as the decay alone would
   (2026-09-28).

## 13. A hard cutoff on a decayed accumulator

An exponential weight never reaches 0: after three half-lives 12.5% of a row
is left. `window_size` adds a cutoff.

### 13.1 The identity

For an accumulator that is a decayed sum, the rows after `u` are
`A_window(t) = A(t) − λ^(t−u) · A(u)`. So a window needs one old copy of the
accumulator rather than the rows. It is exact for a model that is a function
of such sums, and refused by name for one that is not: it is not a common
parameter.

### 13.2 The ring

The model keeps a ring of snapshots of its accumulator, which are state. The
boundary is the oldest snapshot still inside the window, so a fit never holds
a row older than promised; a coarse cadence (`window_every`) discards slightly
more. Snapshots are spaced on the clock or by rows, never by chunk, or the
numbers would follow the chunking. A row that finds no snapshot inside the
window takes one whatever the cadence says.

### 13.3 Reading it

The subtraction makes a view; the live accumulator is not edited, so rounding
does not build up. Edges are decided on exact stamps. `closed="right"` drops a
row exactly one window old and `"both"` keeps it. An empty window withholds
with a reason.

Inside the window the weights still decay. The subtraction loses digits when
the window is short against the half-life. `weight_sum` levels off at the
window's weight.

### 13.4 What holds it

1. A direct sum over the window's rows, for every windowed model.
2. The guarantee: rows older than the window replaced by huge values move
   nothing.
3. Chunk invariance.
4. A save and load in the middle of a window.
5. A window longer than the stream is the ordinary accumulator.
6. Refusal, naming the model, where the identity does not hold.

## 25. Open tasks: tests across platforms

- [ ] 281. **Task 278's follow-ups, after 1.4.0** -- recorded 2026-10-26. **Order (the user, 2026-11-20): item (3), `kalman`'s square-root or Joseph form, is done before the Fable code review**; the case registries (item 4's remainder) are dropped: branches conflict there only when two append at one spot.
      (1) The stream's own anchored MAD sketch is anchored at its first
      residual, so with the refit off a tiny first residual carries the
      level's rounding into the scale (none of 50 streams hit it; the refit,
      on by default, re-anchors at the residuals' median size); an anchoring
      rule over a few values needs state. (2) `refresh_time(pairs=True)` with
      a `head(n)` ending among one tick's pairs loses the rest of that tick
      on resume (documented, pinned); keeping them is a layout change. (3)
      `kalman`'s covariance form loses digits at a huge prior (4.2e-6 off
      least squares at `p0=1e12`; documented): a square-root or Joseph form.
      (4) The fixture index and shared test-case registry generated rather
      than appended to, so new fixtures stop conflicting between branches.
      (5) `spec.rs` sits at 249.9 KB of the 250 KB cap: split a seam.
      *(4) and (5) built 2026-11-04 (W45, `task-281-followups`); (2)
      became task 321 (built); (1) became task 323 (built); (3) awaits
      the user* (measured and
      proposed, not built:
      `.claude/coord/W45-281-scratch/PROPOSALS.md`). [x] (5): `spec.rs`
      249,960 -> 216,675 bytes, a pure move of two seams, re-exported from
      `spec` so no path, API or serialized form moves: the value types a
      parameter is written in (`spec/values.rs`) and the spec's clock --
      `CLOCK_FIELDS` and its sibling tables, `ClockScale`, `ClockPolicy`,
      `clock_cfg_of`, `Spec::clock_spans`/`clock_scale` (`spec/clock.rs`).
      [x] (4): the state fixtures are discovered, not listed. Each crate's
      `build.rs` (one file in both, a test holds the copies equal) writes
      `$OUT_DIR/state_fixtures_index.rs` from every `<case>.rs` under
      `tests/state_fixtures/` and under each `v<N>/`; the generated
      `index.rs` files and `previous![..]` are gone, so a branch adding a
      fixture adds a file and edits no shared list, and a kept schema is a
      `v<N>/` directory. Counted at run time: the current set compiled in
      equals the `.rs` files on disk, the fixtures' names equal the cases'
      (as sets), each kept set is non-empty and every fixture in it of its
      directory's schema. `PRINT_STATE_FIXTURES=1` rewrites both crates'
      fixtures byte-identically. Not done, and what remains of the
      conflict: the case registries themselves (`tests/cases/mod.rs`'s
      `all()`, the bank harness's `kinds()`) are hand-written code a new
      case appends to; two branches conflict there only where they append
      at the same spot. Discovering them would mean a file per case (78 +
      13), splitting each family's cases and the comments that relate them
      -- more than a tidy refactor, so left for the user. CLAUDE.md rule 5
      named `previous![..]`; corrected to the `build.rs` discovery 2026-11-04.

## 26. Open tasks: models, operators and performance

- [ ] 379. **Fewer reads of the files for `po.gbdt.xgboost_matrix`: replay XGBoost's passes from a cache of bins** -- the user, 2026-11-09 ("Yes"), after 1.5.0. *On hold (the user, 2026-11-16): boosting is picked up after the raw performance work is done.* Measured on 3.4.1 with the native engine's `_LAST_STATS`: XGBoost's `XGQuantileDMatrixCreateFromCallback` iterates the callback three times with a `ref` (counting, indexing, the column matrix) and four without; `sample_rows` (the default) replaces XGBoost's sketch pass with our own sample pass, so the files are read 4 times either way, 3 with a given `ref`. The three passes are XGBoost's and fixed; what each pass reads is ours. (1) **Bin cache:** once the cuts are known (after the sample pass), the iterator bins each value on XGBoost's first pass into one byte a value (`max_bin` <= 256; a wider index above it), keeping label, weight and margin exact, and hands the later passes each value's bin as a float inside that bin (the bin's lower cut; the first bin a value below the first cut; missing stays missing), so XGBoost re-bins it to the same index. Files read twice (sample, bin) instead of four times; peak grows by about a byte a value during the build (about XGBoost's own matrix). **Prove before keeping:** XGBoost's bin rule (upper_bound over the cuts, the last bin clamped) read from its source at the pinned versions 2.1-3.x, and trees, predictions and `save_raw` bytes identical to the bit with and without the cache over weights, margins (one and several a row), missing values, `max_bin` 2/16/256/1024, categoricals refused as now, several chunkings; reads, time (Arrow IPC and parquet, 1e7 x 50) and peak memory measured; the explanation guide's pass counts and the highlights page's "four for XGBoost" corrected. (2) **The ridge's pass draws the sample:** a way to take the cut sample (the same SplitMix64 priority sample, so the same cuts) in the pass that writes the predictions -- e.g. a `po.gbdt` sampler a query sinks through, returning the `ref` -- so the files are read once after it. (3) **When the data fits** (the LightGBM rule: features as float32 at most a quarter of available memory): cache float32 instead, one read. **Then the highlights page gets the trees task back** (the user, 2026-11-09: highlight trees only if the library builds them in one pass; taken off in d4ca0719), as a one-pass recipe: data that fits, with the ridge's query fed straight to `po.gbdt` (LightGBM's in-memory route; XGBoost by (3)), or cuts from an earlier matrix's `ref` (XGBoost by (1)). LightGBM keeps its own sample unless the user decides otherwise (an open question: bins from our sample would let LightGBM's two passes become one after the ridge's, but would change every LightGBM model's bins).
- [ ] 445. **Research R1: compiled chunk accumulators** (the user, 2026-11-06: "enabling dynamic iteration logic over polars/parquet data, for example a custom accumulator that is applied to a lazy frame one chunk at a time ... a numba compiled (or cython or similar) function to iterate over chunks, producing output in rows, that can be streamed to the rest of polars, with no python in the execution"; recorded until now only in `.claude/coord/RESUME-2026-11-05-queue.md`). Research, no build: what exists (Polars' Rust plugins and why a stateful expression sees the whole column; the IO-source plugin this library streams through; `map_batches`; numba `@cfunc` / Cython giving a C function pointer callable from Rust without the interpreter; the Arrow C data interface; DuckDB's and DataFusion's UDF/UDAF models; libraries already doing it); where state lives between chunks; chunk invariance and ordering; here or a separate package; a prototype measured against a pure-Python loop. Ends in a record under `docs/records/` with a recommendation (build here, a separate package, or an existing library). After the performance work unless the user says sooner. Worker: deep research. *Framing* (the user, 2026-11-16: "These features technically do not belong in the library, they are not related to most of the work. But we can add them as features that may eventually make their way into polars."): not core to this library; built as candidate Polars features, with Polars' names, dtypes, lazy and streaming behaviour and `rolling`/`join_asof` conventions, kept apart from the models (own module or package); the research says what an upstream contribution would look like. Any upstream proposal or PR is the user's to file.
- [ ] 446. **Research R2: a window join** (the user, 2026-11-06: "like an as of join but for each left hand row processes a contiguous window from the right hand table ... minimize the amount of data from the right hand table that is materialized to memory"; refined: "typically aggregate the window using polars expressions or the previously mentioned stateful accumulator system to return one row per left hand row ... read the window columns only for the chunks where the times match"). Research, no build: Polars' `join_asof`, `join_where`, `rolling`/`group_by_dynamic`; DuckDB's range/IEJoin and ASOF; kdb+'s `wj`; their memory behaviour; a streaming design over sorted inputs holding only the right rows between the oldest open window's start and the newest's end (a deque per key); what the window operators and `with_windows` already hold in bounded memory; the aggregates it allows (associative or invertible in O(1) a row; a general function per window costs the window); two-phase reads (the time column first, then the window columns only for row groups or pages whose times fall in a window: parquet min/max statistics and the page index, Polars' predicate pushdown, arrow-rs's RowSelection, DuckDB), bytes read against a full scan when windows are sparse, and non-file right sides. Depends on R1 for the accumulator half. A new library or Arrow integration found necessary is the user's call (parked 2026-09-25). Ends in a record with a recommendation. After the performance work unless the user says sooner. Worker: deep research. *Framing* (the user, 2026-11-16: "These features technically do not belong in the library, they are not related to most of the work. But we can add them as features that may eventually make their way into polars."): not core to this library; built as candidate Polars features, with Polars' names, dtypes, lazy and streaming behaviour and `rolling`/`join_asof` conventions, kept apart from the models (own module or package); the research says what an upstream contribution would look like. Any upstream proposal or PR is the user's to file.
- [ ] 470. **Trees (`gbdt`) stay out of rheon until fixed** (the user, 2026-11-18: "The [trees] code doesn't work as I want only removes some but not all passes. Let's not export it in the new package until we fix it", correcting an earlier "clustering": "Clustering stays in, trees out until we fix"). `python/polars_online/gbdt.py` (XGBoost/LightGBM training inputs, built in two passes) and anything only it uses are left out of rheon's public API; `kmeans` stays in. The fix: it removes some but not all of the extra passes; the intended behaviour is the user's to state before a design. Part of the 2.0 breaking-change inventory; `.claude/coord/rheon-module-audit.md` has the note.
- [ ] 479. **The per-row factorizations, after 1.6** (the user, 2026-11-18: "Add the per row factorization to the plan after 1.6"). The slowest models at their usual settings are those that factor a `k x k` matrix every row (release benchmark, Apple M4 Pro, 2026-11-18, k=20): `hmm` (2 states, full covariance) 466k rows/s, `ew_class` full 610k and tied 636k, `ew_cov` with `mahal` 828k, `bocpd` gaussian (full covariance) 1.42M, against `ewridge` 3.5M. Each refactors from scratch on a learned row. Study, per model: a rank-one Cholesky update/downdate of the factor in place of the refactor (`ewridge`'s was not taken: it moves bits and on x86 was slower than a refactor at k <= 8, so measure both platforms and the crossover order); factor every few rows where the read allows it; share one factor across a tied covariance. Output-moving variants go to the user by the 5-ulp rule. Then `lasso` at wide widths (781 rows/s at 500 features, 3 penalties). Not before 1.6.
  *Done: `lasso`'s split sweep* (the user, 2026-11-20). `src/lasso/split.rs`: the same cyclic descent, each `rho_i` the same terms in another order, all of it vector updates. It runs from 40 features (`SPLIT_MIN_K`) on every platform at any number of penalties: under that width x86 gains nothing (32 features, 3 penalties: 1.03 of the old time). Split over old time with 1 and 3 penalties: x86 0.98 and 0.96 at 40, 0.67 and 0.55 at 500; arm64 0.43 at 500 with 3. A matrix is read for finiteness once, and only when a zero coefficient is met.

- [ ] 485. **Time-series models, the oracle-library scan first** (the user, 2026-11-19: "Add them all to the plan ... All should first scan oracle libraries and include every feature and parameter that is found that can be done online"; after the rename). Before any of 486-493 is designed: list every model, feature and parameter that the third-party libraries offer for each family below. The libraries: `statsmodels.tsa` (`AutoReg`, `ARIMA`, `SARIMAX`, `ExponentialSmoothing`, `ETSModel`, `STL`, `MSTL`, `UnobservedComponents`, `DeterministicProcess`/`CalendarFourier`, `acf`/`pacf`); `arch` (every volatility process, distribution and mean model); `scipy.signal` (`periodogram`, `welch`, `spectrogram`, `stft`, `lombscargle`); and, as catalogues of what users expect, `sktime`, `darts` and `river`'s time-series module. Classify each item: *online exactly* (a recursion that equals the batch answer on the same rows), *online approximately* (a recursive estimator that converges to the batch fit: say how fast and what it gives up), *online with an embargo* (exact after a stated delay, as STL), or *not online* (and why). Keep every item that can be done online. The scan is a record in `docs/records/` with one table per family; each later task takes its feature and parameter list from it, and its tests take the library as the oracle (`tests/test_second_opinion.py`, CLAUDE.md's oracle rule; where no Python library computes a quantity, the definition written from the paper, as the rule says). Worker: Opus, high (the classification is the judgement).
- [ ] 494. **More online models, the oracle-library scan first** (the user, 2026-11-19: "Add them all to the plan as with the others"; after the rename, beside 485). As 485 does for time series: for each family in 495-509, list every model, feature and parameter the named libraries offer (`statsmodels`, `scikit-learn`, `river`, `filterpy`, `tick`, `arch`, `scipy`, and the others each task names); classify each item as online exactly, online approximately (and what it gives up), online with an embargo, or not online and why; and check it against what the library already has (`drift`, `seqtest`, `audit`, `marginal`, `ew_cov`, `kalman`, `rcov`, `kmeans`, `micro`, `corr`), so nothing is built twice and an overlap becomes an extension of the existing model. A record in `docs/records/`, one table per family; each task takes its feature and parameter list and its oracle from it. Worker: Opus, high.
- [ ] 527. **Mutation testing over `rheon-polars`** (task 252 (c); the user, 2026-11-20: approved, to start after the Fable code review): add `crates/rheon-polars/src/**` to CI's changed-lines pass on push (today only `span.rs`) and to the weekly pass. Each survivor gets a Rust test, or a written reason where only pytest exercises the line (cargo-mutants cannot run pytest). The 2026-10-13 pilot found 3 real survivors in a 36th of `bank.rs`; the whole crate is about 48 CPU-hours over 96 shards. `rheon-py` stays out. *CI proposal filed (delegate/2026-12-06):* module/mutant audit (`173` files, `70,244` prod LoC, `30,303` ops -> `~11.5k–13.5k` mutants, `~105–140` CPU-hours over 96 shards at `-j 2`), phased rollout plan, and ready-to-apply unified diffs for `.github/workflows/mutants.yml`, `scripts/mutants_report.py`, `scripts/mutants_tolerated/`, `tests/test_mutants_report.py`, and `tests/test_ci_cost_policy.py` filed in `docs/records/MUTANTS-POLARS-PROPOSAL-527.md` and the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6 (zero `.github/workflows/` edits per §4; awaiting coordinator workflow merge).
- [ ] 530. **Kafka integration** (the user, 2026-11-20: "It seems like [rheon] could be integrated with stream processors like Kafka since it can checkpoint and update its state", then "Yes"). Partition the topic by the group key: Kafka orders rows within a partition, which is the only order rheon needs, so consumers own disjoint groups and scale out as task 528's group sharding does. A consumer reads a batch, runs the bank on it as an Arrow/Polars frame, writes predictions to an output topic, and checkpoints `save_state` with the partitions' offsets; the state is saved before the offset is committed, and on replay `ModelBank.skip_learned` drops rows at or before each group's last clock, so a crash between the two learns nothing twice (exactly-once learning without Kafka transactions). `predict` serves from the latest checkpoint apart from the learner. First the Python adapter (`rheon.kafka` or a recipe, over `confluent-kafka` as a test-and-extra dependency, never the package's own), with rebalance handling (save a partition's state on revoke, load it on assign) and atomic checkpoint writes; tests with a containerized Kafka in CI, a crash-and-replay run bit-identical to an uninterrupted one, and rebalances. A Rust CLI consumer comes after and is raised first: `rdkafka` links `librdkafka` statically (hard rule 12). Beside tasks 483 and 484. **Deprioritized (the user, 2026-11-20): no stream-processor integration is built this round; the research (531) continues and its results are discussed first (533).** *Blocked/Gated (delegate/2026-12-06):* respected explicit hold (`docs/records/STREAM-PROCESSORS.md` from task 531 does not exist on this base; nothing built ahead of task 533); verified `ModelBank.skip_learned` + `rp.stream.save_checkpoint` crash-and-replay and rebalance bit-identity (`35/35` existing tests + 4-partition simulation), recorded boundary-tie and dependency/Rule 12 audit in the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 531. **Research: which other stream processors to support** (the user, 2026-11-20: "we should research other stream processors to support"). Read-only, before any build beyond 530: for each candidate, how rheon would run inside or beside it, and what it would cost. Candidates: Apache Flink (PyFlink, and its Arrow-based Python UDFs), Kafka Streams (JVM: a sidecar or a service), Spark Structured Streaming (`applyInPandas`/Arrow with state), Bytewax, Quix Streams, Faust, Redpanda (Kafka-compatible), Apache Pulsar, NATS JetStream, Amazon Kinesis, Google Pub/Sub, RisingWave and Materialize (streaming SQL with UDFs), Arroyo, Fluvio, and Polars' own streaming engine. For each: whether it keys and orders data per partition the way rheon's groups need; how its own state and checkpoints would hold or point at a rheon state (and whether the two can be made atomic); its Arrow or Python path and the per-batch overhead; replay and exactly-once semantics; whether a dependency would be linked statically (hard rule 12); its adoption. Output: a record ranking them, and proposed tasks for the user to choose.
- [ ] 533. **Review the stream-processor research with the user** (the user, 2026-11-20: "add an item to review the results of the research for later discussion"). When 531's record (docs/records/STREAM-PROCESSORS.md) is done, the coordinator summarizes it for the user: the ranking, what each integration would cost, what it would need from rheon (task 532's resumable features, atomic checkpoints), and which, if any, to build. Nothing in 530 or a sibling is built before that discussion.
- [ ] 534. **.NET wrappers for the model bank** (the user, 2026-11-20: "Could we implement .net wrappers for the model bank and other core features if we have to? Considering that we have neither windows dev envs or paid Microsoft licenses", then ".net adds deprioritized"). Feasible with free tools: the .NET SDK is free and MIT-licensed, it builds and tests on macOS, and GitHub's Windows runners test it on Windows, so no Windows machine or paid licence is needed. Shape: a C ABI layer over `rheon-polars`'s bank (create from a spec's JSON, feed Arrow C Data Interface batches, read predictions as Arrow, save and load state bytes), a `cdylib` per OS, and a thin C# package over it (P/Invoke, Apache.Arrow for .NET for the batches) published to NuGet. Raise before building: hard rule 11 prefers Rust-native linking, and a C ABI shim is exactly what it warns against, which .NET cannot avoid (it loads only a C ABI); the `cdylib` links Polars statically as the wheel does (rule 12: no new static library, but a new artifact that carries it); the Arrow FFI crosses one more boundary. Tests: a C# suite against the same oracle cases the Python tests use, chunk invariance and save/load continuation across the C boundary, on macOS and Windows runners. **Deprioritized (the user, 2026-11-20): planned, not scheduled.** *Blocked/Gated (delegate/2026-12-06):* design record and explicit CLAUDE.md Rule 11/12 raise filed in `docs/records/DOTNET-DESIGN.md` and the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6 (minimal C ABI over `rheon-bank`, Arrow C Data Interface ownership/compat, split NuGet RID packaging, free MIT `.NET SDK` + GitHub Actions macOS/Windows/Linux parity suite); zero product code built pending schedule and Rule 11/12 sign-off.
- [ ] 536. **Longer approximate lags: "the value a day ago"** (the user, 2026-11-21: "Add to the plan to enable longer approximate lags - one day etc"). An exact lag of k rows must hold the last k values, so the bank offers exact lags only up to a small cap, and nothing keeps a window of rows (the user, 2026-11-21). For long lags on a time clock (an hour, a day, a week back), lag a summary instead of a row: cut the clock into fixed buckets (a bucket width the user names, for example five minutes), keep per bucket only what the lagged statistic needs (last value, mean, count, min, max), and read "a day ago" as the bucket that held that instant, so the state holds one value per bucket of the lag's span, not one per row. State: bytes against span / bucket width, columns and groups, raised with the user if a default exceeds the caps. Out-of-sample by construction (a bucket is read only once closed). Oracle: Polars (`group_by_dynamic` and `join_asof` on the bucketed frame) to the bit where the quantities match, and the gap to the exact row lag stated. Follows PLAN 532's study of window-free rolling forms (C9 on the cloud). **Exact lags stay in the bank (the user, 2026-11-21: "We do not want to send larger lags to polars but we can warn or fail the call if the window would be large. Remembering that windows can be on clock and of unknown size").** A lag held exactly keeps the values it will return, so its size is checked: a row lag of k (size known at the call) is refused at validation when k times the columns' bytes passes the per-group state cap, and warned of above half of it; a lag on the clock (an hour or a day back, exactly) holds as many rows as arrive in that span, which is unknown at the call, so it is checked as it runs: a warning (once per group) when the held rows pass half the cap and a refusal with the bytes and the group named when they would pass it, the message pointing to the approximate bucketed lag above. The cap is the per-group `max_state_bytes` (default 256 KB, settable, as for trees).
- [ ] 537. **Review every new model for state that can grow without bound** (the user, 2026-11-21: "We want to review every new model for the possibility to keep arbitrarily large state"). A standing gate on every model built from tasks 485-536 and after: before it merges, a review (the coordinator's, with the worker's numbers) names every part of its state whose size depends on the data rather than the spec (rows inside a clock span, events inside a time window, dictionary atoms, tree nodes, buckets, sketch levels, held rows awaiting a label or a refit) and shows each is bounded by a cap the spec states, checked at the call where the size is known and as the model runs where it is not (warn at half, refuse at the cap, naming the group and the bytes), the default cap the per-group 256 KB unless the user set another. A model that cannot bound such a part does not merge until the user decides. Known cases from the studies to hold to it: Hawkes' time window (events in the span), exact clock lags (PLAN 536), ADWIN (levels grow with the stream unless `max_width`), Hoeffding trees and half-space trees and random cut forests (node caps), kernel RLS (dictionary cap), pre-averaged Hayashi-Yoshida and the full quadratic-spectral kernel (unbounded queues: not built without a cap), MSTL's embargo ring at long periods, a GLM or expectile window of rows (decay preferred). docs/EXTENDING.md gains a step for it, and a test per model drives the size past the cap. **A bank-wide total cap too (the user, 2026-11-21: "Bank wide cap with an option for inf"):** the bank's state across all groups has a settable total, checked as groups are added and as state grows: a warning at half and a refusal at the cap naming the largest groups and specs; it can be set to infinity. *Part audited & hardened (delegate/2026-12-06):* comprehensive audit across all 47 `v2.1.0` models, all 12 Wave 3 (`615–621`) core models, diagnostics, and window/stream operators filed in `docs/records/STATE-BOUNDS-AUDIT-537.md` (zero per-group unbounded state); fixed Wave 3 `OnlineModelMember::member_state_bytes` (`ensemble.rs:222`), added 5 missing in-module tight-cap growth+shrink unit tests (`sgt/{classifier,regressor}.rs`, `amrules.rs`, `ensemble/{bagging,boosting}.rs`), and added the `#### Bounded state` checklist step to `docs/EXTENDING.md`; left unticked awaiting coordinator `v73` `state_cap_contract.rs` wiring for Wave 3 models and two newly surfaced findings (`dist_fit` `takes_model_max_state_bytes`/`model_state_cap` wiring and `Bank::total_bytes()` `dynamic_state_bytes()` for self-capping models) logged in the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 538. **Every model works on rows and on the clock where it can** (the user, 2026-11-21: "All models should work on rows and clock if possible"; "All clocks should work the same way, if the clock is a time then 5m should work"). Wherever a model takes a span, it accepts a count of rows and a duration on the clock, unless the quantity has no meaning in one of them (the docs say which). A clock span holds a number of rows the data decides, so it is checked as it runs (`rheon_core::clock_span`: `span_reached`, the end on the exact stamps; `HeldCap`, a warning at half the cap and a refusal at it). Every span of every model, what it takes and its status: `docs/records/SPAN-INVENTORY.md`. Built but for: the lags (536; the autocorrelation tests stay rows), and `smooth_span` of `kalman` and `hmm` under `label_clock` and formula targets, refused for now (null and a count, or the filtered value with a mark).
- [ ] 543. **Chained models in one bank** (the user, 2026-11-21: "For streaming we also have to discuss the state of multiple chained models, for example one on the past whose error estimates the future"). **To discuss with the user before a build, beside 533.** Today a spec's diagnostics read only its own errors, and a chain (model A on the past, model B on A's errors) runs as two banks in sequence: two checkpoints that can part on a crash (542), timing left to the user (A's `pred` at t is out of sample and usable at t; A's `error` at t needs that row's target, so B may use it from the next row or after the label delay -- a forgotten shift leaks the future, and Polars' `shift` does not resume across batches, 532), and chunk invariance only if both stages are wired right. Proposal: a spec may take another spec's outputs (`pred`, `error`, `sigma`, an interval) as features or target; the bank orders specs as a graph and refuses a cycle; the timing rule is enforced (same-row `pred`, target-dependent outputs only once the target has arrived, honouring `label_delay`/`embargo`); one state holds every stage, written in full or not at all, so a chain checkpoints atomically and resumes; zero-weight rows pass through (B reads A's `pred` on them, neither learns). Oracle: two banks in sequence with the correct shift, equal to the bit, under any chunking and a save and load at any row.
- [ ] 552. **No fixed row counts as fixes: guard by the condition itself** (the user, 2026-11-22: "You are presenting me with lots of proposals to set row counts into the model but this just makes the model depend on your test data. Each time we need to have an answer that checks for lack of convergence or similar problem rather than fixing row counts."). A standing rule for every build, fix and review: when a fit, test or estimate misbehaves on early, short or degenerate data, the guard checks the actual condition (convergence by the Newton decrement or gradient, identifiability by the information matrix or a likelihood-ratio test against the null model, the estimate's own finite-sample uncertainty, calibration) and withholds with a reason while it fails; a hard-coded row count tuned on test data is not an answer. `garch`'s start is the pattern: it reports a fit only once the Newton decrement is at most 1e-6 nats and the likelihood-ratio statistic against constant variance is at least 13.8 (chi-square, 2 degrees of freedom, 0.999). Audit (part of 546's Fable review): list every existing default or guard that is a fixed row count (warm-ups, minimum rows, refit starts, floors) and, for each, whether a condition check should replace it, with the measurement; bring the replacements as one list. *Audit list* (2026-12-15): `docs/records/AUDIT-FIXED-ROWS.md` (task 744), replacements filed as 751-757.
- [ ] 558. **Building block B2: online distribution fit** (the user, 2026-11-22; see 554). Fit a chosen family (normal, t, skew-t, GED, Beta-t, ...) by exponentially weighted maximum likelihood or moments; output parameters, quantiles and tail measures; share family code with garch and glm. Oracle scipy.stats fits on the weighted window. Motivation: the review's items 2 and 8. The rules in 554 apply.
- [ ] 570. **Holding served predictions until their labels arrive, inside the state** (the user, 2026-11-23, from the MTA workload report on 2.0.0: "we want the building blocks and not the final business implementation"). Design with the user before a build: pending rows keyed by an id, the prediction and interval actually served kept with them, settled when the label arrives (in causal order, expired after a bound), so conformal and calibration diagnostics score the served prediction, not a later re-prediction. A state-layout change (rule 5). Relates to `embargo`, `label_delay` and 543.
- [ ] 580. **An API review of each wave's additions before its push** (the user, 2026-11-24; standing). After the merge and before the full gate, every public name the wave adds or changes relative to main is checked: functions, classes, keywords, defaults, output columns, withheld reasons, spec and CLI keys. Each is checked for:
  - **Placement:** feature calls in `rheon.polars.ops`.
  - **Polars first:** Polars' name, values, default and semantics wherever Polars has the concept.
  - **Consistency** with existing rheon names.
  - **Docstrings** that state the math.
  - **No plan citations** in reader-facing text.
  - **No renames of released names** without a deprecation alias.
  Fixes land before the gate. Naming trade-offs go to the user.

- [ ] 596. **CC-D's leftovers from review 584** (2026-12-02): X5-9's twin grid for `gmm`, and the items defined only in `.claude/coord/584/` (X5-11 (c) and (d), X2-2, X2-3, X2-6, X2-7, M2-7, P7-8a, M15-9, M8-4, M8-5: check each against the code first). X5-7, the other five twin grids and X2-4 (`cusum_sq`'s young size, with the long-run factor of `breaks`) have landed; their definitions are in `breaks/pit.rs`, `breaks/factor.rs` and rule 5's sixty-second and sixty-third exceptions. Two faults found on the way are open: `pit.rs`'s `t_as_normal` cancels in the far tail (x = 8.526, nu = 400: z 8.1607 for 8.1676), and `ln_student_t_sf` past nu = 5e5 is 4e-5 off at z = 37.
- [ ] 597. **The libm audit (X1-8)** (2026-12-02, after the release): each of the about 30 modules that call the pure-Rust `libm` copy names its case under the libm rule (a rounding comparison decides a discrete outcome, the difference accumulates with the rows, bytes are compared, or no platform counterpart) or moves to the platform's function, under one table test. *Part (delegate/2026-12-06):* the audit, `crates/rheon-core/tests/libm_audit.rs` and two files moved to platform math done (`robust/norms.rs` kept on `libm` at the merge, case 1); left: six files and two mixed per-row calls to move with a fixture refresh, and eight coordinator-owned files; record: the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 598. **X4's leftovers from review 584** (2026-12-02, after the release): X4-3 (the comparison script's scope), X4-10 to X4-13 and X4-16 to X4-18 (code and naming), X4-5's keyword test; and the docstring that puts the incomplete gamma's core within 4 half-ulps near a = 1/2, where 34 ulps were measured at x = 1.8498 against mpmath. *Part (delegate/2026-12-06):* the incomplete-gamma docstring and pin, X4-5's keyword test and X4-3 done; left: X4-10 to X4-13 and X4-16 to X4-18, defined only in `.claude/coord/584/`; record: the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 599. **A target seen on every row reports the shared weight exactly** (the user, 2026-12-03, after the release): `holt` (branch `rel-holt`, d640b5d14: an `in_step` flag a target, a new fixture, `weight_sum_*` moving by rounding), then `power_variation`, `realized`, `ew_class` and the windowed `ddsketch`, whose target weights are sums the shared weight is not; then holt's `step` allocation bound goes back to 1. *Part (delegate/2026-12-06):* windowed `ddsketch`, `power_variation` and `realized` done; left: `holt`, unwindowed `power_variation`/`realized`, `ew_class` and `allocations.rs`'s 1.02 back to 1.0, each a layout change; record: the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 667. **Review the release and decay times of windows, `embargo` and `label_clock`** (2026-12-05, the user, after review 2026-12-05 THY-02, THY-07 and the U2 answer: label time stays, documented). For every path that holds or delays rows (`embargo`, `label_clock`, `rp.stream.embargo`, `window_size` in rows and clock units, `with_windows` and the window operators, `merge`, `prior_from` children, the pre-pass replays), write down for each row: the instant it is predicted, the instant it is released to learn, the clock it is stamped with, the clock its decay is computed from, and the clock that trims it from a window; then check each against hard rules 2, 3, 8 and 9 and against each other across models and surfaces (bank, IO plugin, CLI). Cover ties, step-backs under each `on_step_back`, gaps past `gap_cap`, zero-weight rows, float clocks too coarse to hold the delay, and a chunk boundary between release and maturity. Deliverable: a table per path in a record, each disagreement as a failing test plus a fix task (or a stated reason it is right), and the user-facing docs updated to state the times plainly. Review first; no behaviour change without its own task. **Widened (the user, 2026-12-05: "Yes widen 667 and have fable on high give an opinion of how it should work to be the most intuitive and least error prone without losing functionality").** After the review: (1) a design for the times, from first principles, by Fable (high): one stated rule for which time each operation uses (predict, learn/release, decay, window trim, diagnostics, priors, chained outputs per 543), as few user-facing time parameters as keep every present capability, and how a user sees the times; Fable's opinion goes to the user before any build, with each departure from today's outputs named; (2) refusals for the combinations that cannot be made safe, at the build; (3) optional per-row time columns (the instant a row was learned, the clock its window and decay read); (4) a leak test across every spec and surface: a target shifted into the future must not improve any prediction, in CI and offered as a diagnostic; (5) one guide stating the times plainly, from first principles; (6) U2 (windows by label vs arrival time) re-opened only if the design shows arrival-keyed windows affordable, with their measured cost. Rule 5 for any layout change (schema 73's single bump while it is open). Outputs that move settle by oracle first.
- [ ] 668. **`po.gbdt`: fewer reads of the source, no disk copies, fewer boosting rounds — measure first** (2026-12-05, the user: "reduce the number of iterations required by xgboost and lightgbm and also avoid disk copies out of parquet for large data even if we cannot prevent multiple iterations by the libraries"). Today XGBoost reads the source 4 times (our bottom-k sample pass + its 3 with `ref`) and LightGBM 2 (sample rows, push); each pass re-runs the query (no spill: 105 s vs 160 s at 1e8 x 50, GBDT-ADAPTER §5). Measure, on 1e7 x 50, 1e8 x 50 (larger than memory) and 2e6 x 500, a plain `scan_parquet` and a query that joins/computes features, arm64 and x86, before building: (1) **sample without a full pass**: selective page/row-group reads through the parquet indexes, many small slices across every row group (sorted-by-time data must not sample eras), LightGBM's `LGBM_SampleIndices` rows fetched exactly; accuracy of the trees against today's sample by the §4.5 spread; a query that cannot be read selectively keeps the full pass. (2) **in-memory bin-code cache**: the first read stores each value as its u8 bin code under the planted cuts, and XGBoost's later passes read the codes (5 GB at 1e8 x 50 vs a 41 GB spill); peak memory against XGBoost's own binned matrix, freed after its last pass; trees identical to today's by hash. (3) cheapest remaining passes: projection and predicate pushdown checked per pass; derived features computed once into (2). (4) **fewer boosting rounds**: `base_margin`/`init_score` from a rheon bank's out-of-sample predictions (no target leak by construction) plus early stopping on a later-in-time validation set; rounds and accuracy against a cold start. Deliverable: a results section in GBDT-ADAPTER.md and a ranked build proposal to the user with measured time, memory and accuracy; nothing built before that. Not again without new evidence: feeding bin codes to the library, external memory, LightGBM forced bins. *Part (delegate/2026-12-06):* x86-64 measurements and a ranked build proposal done; left: the live `1e8 x 50` and `2e6 x 500` runs and arm64, then the user's build approval; record: the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 684. **Test reorganization** (the user, 2026-12-07, after the study `.claude/coord/test-reorg/PROPOSAL.md`; brief `.claude/coord/test-reorg/BRIEF.md`; branches `tr-infra`, `tr-glm-opt1`, `tr-rust`, `tr-python`). A core survivor in `mutants.yml` took about 55 minutes (3,060 s of test time, 200-300 s of build: run 47731520965, shard 6), and the 20 slowest of 6,034 tests are 59% of the per-test time. *Decisions (binding):* (1) the mutants selection (3.3) is adopted, with the true duplicates deleted (3.1, D1-D11); (2) opt-level 1 applies to the mutants run (with incremental builds), CI's Rust tests and `scripts/gate.sh`, and `scripts/quick.sh`'s loop stays at opt-level 0, with the mutants run waiting for T8 (the glm to-the-bit test) to hold at opt-level 1; (3) statistical tests move, they are not shrunk: no seed, draw, rep or stream count is cut in S12, S8's draws, S20, S21's seeds or PY2, and the slow ones leave the essentials and the mutants selection for the extended tier (Rust) or `oracle_grid` (Python), every seed kept; a deterministic case list whose dropped cases coverage shows equivalent is duplicate removal and goes ahead (S1-S7, S9, S10, S13, S14); (4) the weekly mutants pass runs the selection over all of `rheon-core`, and the full set monthly and on dispatch. *Tasks:* `tr-infra`: T6 (the nextest `mutants` and `mutants-full` profiles, and `tests/test_tiers.py`'s check that every named test exists), T7 (`mutants.yml` on that profile), T9 (`[profile.mutants]`, opt-level 1 and incremental; live with T8), S11 (`PROPTEST_CASES=32`) and `--max-fail=1:immediate`, opt-level 1 (`[profile.test-opt]`) for `ci.yml`, `polars-canary.yml` and `scripts/gate.sh`, the weekly pass redesigned (96 shards of the selection weekly; 192 of the full set monthly or `-f tests=full`), and the moves of S12's tests, S8's draws, S20, S21's seeds and PY2; `tr-glm-opt1`: T8; `tr-rust`: T1-T5, W2-W5, S1-S7, S9, S10, S13, S14; `tr-python`: P1, P2, P3 (D9-D11, S22), P5 (S23), PY1. M6 (read the first push's Mutants run, update `mutants.yml`'s comments with the measured baseline, survivor and caught times) follows the merge.
  M6 (the user, 2026-12-07, on CI's measurements): the mutants run goes back to opt-level 0 (`[profile.mutants]` = dev, incremental, no debuginfo). At opt-level 1 a mutant cost the same on a runner (282 s rebuild + 83 s test against 62 s + 311 s), its baseline build twice as long (1,410 s against 685 s), and the 12G scope OOM-killed rustc with debuginfo and ran at 13-14 GB without; CI's tests and the gate keep opt-level 1.

- [ ] 686. **Investigate, not now: a window that puts out-of-order rows back in clock order within a delay** (the user, 2026-12-09: "Add it as an item to investigate, not to look into now"). Hold each group's rows until a watermark (the newest clock seen less a stated delay) passes them, then release them sorted, as a stream operator in front of the bank beside `merge` (541) and `refresh_time`. Rows behind the watermark need a stated policy (refuse, drop and count, or keep). Open points when it is taken up: the late-row policy; sharing 567's watermark and stamp-close signal; memory under the held-rows cap; `save_state`/`load_state` and chunk invariance; the oracle (Polars' stable `sort` on the same rows). It would reverse ENHANCEMENTS E27's "not a late-arrival policy". Today the bank refuses or restarts on a step back (task 120) and `merge` refuses a stream that steps back. Not scheduled.
- [ ] 701. **Analysis: kriging (Gaussian-process regression) concepts in rheon** (the user, 2026-12-12: "Add an analysis of kriging concepts to the plan"). An analysis first, no code: a written study (`docs/records/STUDY-701-KRIGING.md`), with model-behaviour questions to Fable (high) before the user. *Where we stand:* `krls`'s point prediction is the simple-kriging (GP posterior mean) predictor: its `rbf` and `laplacian` kernels are the Gaussian and exponential covariance models, `ridge` the nugget-to-sill ratio; window mode is exact kernel ridge on the window's rows (scikit-learn's `KernelRidge`), ALD dictionary mode is close to a sparse/inducing-point GP. `kalman` with random-walk coefficients is a GP in time with a predictive variance. Nothing named kriging, variogram, Matérn or GP exists. *Questions for the study, each with the literature, an oracle (scikit-learn `GaussianProcessRegressor`, PyKrige, GPy/GPyTorch where needed), a bounded-state account (bytes as a function of atoms/window, k and groups) and a cost estimate:* (1) the kriging variance `k(x,x) - k_x' (K + rI)^-1 k_x` at each row from the factor `krls` already holds (O(m^2) a row), emitted pre-target, and how it composes with `sigma` and the conformal intervals (a distance-aware interval that widens where data is sparse); (2) Matérn (nu = 1/2, 3/2, 5/2) and anisotropic (ARD, one length scale per feature) kernels; (3) ordinary and universal kriging: an unknown mean, or a trend in the features, estimated jointly with the kernel weights (today an unpenalized intercept only); (4) hyperparameters (length scale, sill, nugget) learned online without breaking hard rule 2: the empirical variogram from a bounded sketch, prequential marginal likelihood on a grid of length scales (`choose-among-a-grid-online`), or gradient steps on the log marginal likelihood of the window; what each costs and which keeps predictions out-of-sample; (5) space-time kriging: a separable or non-separable kernel over the features and the row clock, beside decay and windows, and how it relates to `kalman` (state-space GP, Särkkä's spectral form for Matérn in time); (6) scalable forms that fit one pass and bounded state: inducing points (FITC/VFE) against ALD, random Fourier features into `ewridge` (ENHANCEMENTS' kernel-ridge-in-`ewridge` idea), local kriging over a moving neighbourhood; (7) co-kriging across targets (multi-output GP), against `vector_ar` and the multi-target banks; (8) where kriging users come from (geostatistics, sensor fields, spatial econometrics) and which of (1)-(7) they would need first. *Deliverable:* the study with a ranked list of candidate features (value, cost in memory and speed, oracle, out-of-sample handling), for the user to choose from. Not scheduled before the release.
- [ ] 702. **Audit: calibrations that should be settings** (the user, 2026-12-12, after `glm`'s dispersion bound's 95% became a setting). Find every fixed confidence, quantile, cut, tolerance or trade-off constant a user could reasonably want to move (e.g. `glm`'s c² = 1 cut, chi-square and conformal levels, sign-off z's, tie thresholds), and for each say whether it is a principle (keep fixed, say why) or a taste/cost trade (a setting with today's value as the default). Each setting: config-only (no state), its default bit-identical, both sides of the default tested, a refusal naming the keyword, docs stating the trade from first principles. Not before the release. Review-1211 entries: `ridge_factor` (default `1e-6` on `ewridge`, `huber`, `quantile`, shipped as a keyword parameter with domain/exclusivity refusals); `scale_precision` (default `0.25` on `krls`, shipped as a keyword parameter with domain/exclusivity refusals); `RUN-05` undecayed mean-scale support-notice chi-squared UCB spending level `alpha = 1e-4` (to audit); `TS-02` `ar`/`vector_ar` `select="aicc"` Hurvich–Tsai / Bedrick–Tsai finite-sample correction (principle: exact finite-sample KL bias correction with no tunable constant, shipped as an opt-in `select` value leaving `"aic"` bit-identical); `ewm_quantile` `center` (default `0.0`, accepting a finite float or `"first"`, shipped with domain refusals and stretch-local anchoring); `shrinkage_target` (default `"diagonal"` on `ew_cov` and `ew_class`, `"identity"` for same-unit eigenvalue shrinkage, custom PSD matrix for fixed intensity; shipped as a keyword parameter with domain/exclusivity refusals); `half_space_trees` `limits` (already a keyword; default moved to `None` = learned from the withheld first window with `0.5 * span` symmetric workspace expansion, explicit `limits` preserves `river` parity and warns once on out-of-range first-window values; workspace expansion factor `0.5`, constant-feature half-span `0.5`, node split padding `0.15`, and mass-stop ratio `0.1` to audit); drift settings already exposed with calibrated defaults: `drift_options["false_alarm_rate"]` (default target `1e-4` per row on Gaussian for CUSUM/KSWIN, Wald derivation for Page-Hinkley, `delta` for ADWIN), `drift_options["cap"]` (Page-Hinkley Huber cap, default `4.0`, `inf` for uncapped), `drift_threshold` (Page-Hinkley default `8.0`, CUSUM derived `h ≈ 8.05`), `drift_delta` (`0.5`), KSWIN `drift_options["alpha"]` (`1e-4`), ADWIN `drift_options["delta"]` (`0.002`); `bandit` `linucb` default `alpha = "auto"` (`sqrt(2 ln(1 + W))`) and `lints` default `alpha = 1.0` (both exposed via `alpha`, with the `"auto"` schedule `sqrt(2 ln(1 + W))` to audit); `TREE-03` adaptive quantization observer span `8` standard deviations (`±4 sd`, giving `c = 8 / max_slots` on `hoeffding_tree_regressor`, `amrules`, `arf`, `hat`, and `sgt` root, to audit); `split_test` (default `"class_means"` on `hoeffding_tree_classifier`, shipped as a keyword parameter with `"class_means"`/`"hoeffding"` and `merit_preprune=False` refusals, pinned in schema 74); `hoeffding_tree_classifier` pooled candidate cut half-width `CUT_SPAN_SD = 3.0` (`mean ± 3 sd` clipped to observed `[min, max]` under `merit_preprune`, to audit).
- [ ] 703. **Ensemble calibrator, form B** (the user, 2026-12-12: after the release). Give the pool calibrator a second source, the members' own-read pool (`weighted_sum / total_w`; seam in `score_into`'s docs), per Fable's DESIGN-BOOST-CALIBRATION.md: recovers 0.005-0.022 log loss on imbalanced streams; twice the state and work; the class can move, so test accuracy as well as calibration, on real streams.
- [ ] 704. **Test selection by the code each test runs, and the static checks first** (the user, 2026-12-12, option "a": build the selection for workers' `quick.sh` and the coordinator's wave merges; `scripts/gate.sh --extended` stays before every push to `main`, unchanged; after a week the coordinator measures how often CI's full run catches what the selection missed, and the user decides whether it may replace the pre-push gate; branch `test-impact`, logs `.claude/coord/test-impact/`). *Step 1:* the checks that need no build (`tests/static_checks.py`) run first in `gate.sh`, both tiers, and in every `quick.sh`, with the extension unimportable in their process and every child (`tests/_site/without_extension.py`), and the gate stops when they fail; the gate's collected set is unchanged (node ids listed before and after, both tiers). Then, each measured: `gate.sh`'s pytest beside the still-running nextest once the release wheel is built; a shared prebuilt wheel per `main` sha (`scripts/main_wheel.sh`); `quick.sh`'s Rust test profile per mode. *Step 2:* a map from each test to the functions it runs (Rust tests per test under `cargo llvm-cov`'s instrumentation through nextest; Python tests per test by coverage.py contexts and per file for the Rust the extension runs), built by a CI workflow nightly and on each push to `main` and kept as an artifact keyed by its commit; `quick.py` selects the tests that ran the changed functions, with the static checks, the paths no map sees, today's name map as a floor, and every test for a central path, a function most tests run, or a stale map; every run appends to `.claude/coord/test-impact/selections.jsonl`, and `scripts/test_impact_misses.py` lists the failures it did not select. Validated by replaying the last 30 merged commits and five injected bugs.
- [ ] 705. **Recipe: arrival intensity and burstiness** (requirements 2026-12-13, 2.2; after the release; user decision: recipe first, operator only if awkward). How-to over `ewm_sum` and `ewm_rate` of ones per group, `ties="prefix"`, `closed="left"` for the rates. Contents: the decayed intensity and that it equals `λ_i = λ_{i-1} e^{-αΔ} + 1` within a stretch (a gap past `gap_cap` starts it over); the ratio of `ewm_rate`s as the descriptive burstiness (1 on a steady stream and on a new one; not `α·λ`); the alarm `z = (S_f - r_s M_f) / sqrt(r_s (V_f + (M_f/M_s)² V_s - 2 (M_f/M_s) C))` from five kernels (`h_f`, `h_s`, `h_f/2`, `h_s/2`, `h_f h_s/(h_f+h_s)`), null where its variance is not above 0, no floor and no gate; the read at `t >= t_last` for the sum and for the rate, cut at `gap_cap`; ties and steps back. Oracles: the direct sum, Polars `ewm_sum_by` on distinct stamps, a probe row for the read, a Poisson simulation for `z`, tick's tracked intensity for the read on a grid. If the recipe needs the five kernels as written, report that as the case for an operator. S. No deps.
- [ ] 709b. **Flag close beside `label_clock` and `embargo`** (requirements 2026-12-13, 2.1; after 709, later group): at the flagged row, held rows known at or before it are learned, the rest are counted and dropped; the closed row is the sums then. Design first. M. After 709.
- [ ] 711. **Measure per-tick latency of `rheon_bank::Bank`** (requirements 2026-12-13, 2.1; after the release): one-row and small batches against 1,000-row batches, arm64 and x86, a `docs/PERFORMANCE.md` line; no code change unless it shows a fixed cost worth removing. S. No deps.
- [ ] 713. **Recipe: a cross-sectional regime stream into change detection** (requirements 2026-12-13, 2.3; after 712): 712's output, one row a stamp, into a `holt` level with `emit_drift` and into `bocpd` (first confirm an intercept-only spec runs on this build). States which bank fields are known at the row's clock and which at its known time, re-clocks the second kind, and reads `closed="left"` for a feature. Test: changing any target at or after a stamp leaves that stamp's value unchanged. S. After 712.
- [ ] 714. **Recipe: regress each entity on shared anchor streams** (requirements 2026-12-13, 2.4; after the release): `merge(carry=anchors)` without `group`, per-entity `increment`, `rls`/`ewridge(group=)` with `emit_sigma`, loadings from `coef()`. States the attenuation `r_a/(r_a+r_e)` and holds it against a simulation's true loading at several rate ratios; gates anchor age against the entity's own step; gives the next-interval regressor with summed coefficients where anchors are not much faster. Memory at N k² stated. Oracles: `join_asof` plus per-entity statsmodels WLS and padasip RLS for the arithmetic, chunked and resumed; the simulation for the bias. S-M. No deps.
- [ ] 715. **`merge(carry_shared=)`** (requirements 2026-12-13, 2.4; after 714 shows the need): carry listed columns across every group while `group=` scopes the rest; one shared row in the merge state, fixtures. S-M. After 714.
- [ ] 717. **Recipe: cluster entities by their stream features** (requirements 2026-12-13, 2.5; after 716): per-entity bank outputs into one `kmeans`, `dist_scaled` as the anomaly score, each entity's latest cluster by `group_by().last()`, plus a pointer to `gmm` for clusters that are not round, and 707/718 for churn. S. After 716.
- [ ] 719. **Research: loadings on shared anchors in O(N k)** (requirements 2026-12-13, 2.4; later group, after 714). One anchor Gram for the pool, k cross-moments an entity, `β_i = Σ_AA⁻¹ c_i`; first as a composition of `marginal`, `ew_cov` and one solve at the snapshot, held to per-entity WLS on synchronous data; then the Hayashi-Yoshida pairing for ticks at their own times, held to a simulation's true loadings. Report state and time against 714 at N = 10^5, k = 20. No build without the report. S (research). After 714.
- [ ] 720. **Re-check FAC-02's per-coefficient breaks factor within its bound** (left-out-for-cost rule of 2026-12-13): the `D^1/2 V D^1/2` form measured 5.1-5.9% a row at 40 lags against a 5% bar and `8(L+8)` B a tested feature. Try the AR(1) lag-product form `f_j = 1 + 2 sum rho_xj(l)(1 - l/h)` (one product a feature, no per-channel kernel ring); measure per-row and bytes at k=1, 20 and L=10, 40; size and power per FABLE-C's test; adopt if under 5% and the bytes are bounded.
- [ ] 721. **Re-check the exact per-row leverage for sigma within its bound** (rule of 2026-12-13): `1+h_t` was declined at O(k^2) a row (538 Q6) and the mean form shipped. Measure computing it from the factor already held, only on rows whose `eps` is read (emitted, gated or folded); report cost at k=5, 20, 50 against the ewridge row; if within the budget, move `se_coef` to `sqrt(S)` as FABLE-A:195 allows.
- [ ] 722. **Re-check the S3 deflator within its bound** (rule of 2026-12-13): one f64 per decay instance, deferred "until such a spec appears". Build it behind the gate, measure the byte and per-row cost, and test both readers (gate safe when over-stating, noise scale safe when under-stating, FABLE-C:441) before deciding the band `0.44 < H/edf < 0.69`.
- [ ] 723. **Re-check CEN-04's one share schedule within its bounds** (rule of 2026-12-13): `half_life=inf` solves at the same schedule as `lam`; 2.4-8.7x faster at 5-50 features, predictions within 0.09 rms; held out for moving outputs and RLS parity. Measure the move against the oracles and the 5-ulp rule; keep parity under `max_rows_between_solves=1`.
- [ ] 724. **Re-check PERF-01's solve cadence within its bounds** (rule of 2026-12-13): factor every 8th refresh plus one refinement step, 2.5-4.3x at half-life 100, k 20-50, with a state counter (a layout change, rule 5). Measure staleness SE and the per-row cost on arm64 and x86; decide with 723 as one schedule.
- [ ] 725. **Re-check coef-as-Array within its bound** (rule of 2026-12-13): the 2026-10-11 layout cost 200x the memory. It was to give `coef`, `support_coef` and `se_coef*` a fixed-width dtype in the output, `Array(Float64, k)`, and was reverted because a null row of an `Array` still holds its k values. Test a borrowed/lazy form of the same output; the bar is no more bytes a row than today.
- [ ] 726. **Re-check the NB `"two_part"` prior as the Hoeffding default within its bound** (rule of 2026-12-13): 2.3-5.4x row cost; flips at ~1.2x on sparse streams. Keep `ln m_1` and step it by `B(a+1,b)=B(a,b) a/(a+b)` at unit weights; measure on the sparse bench streams; decide the default on the measured cost (Q4's two flip conditions).
- [ ] 727. **Re-check the shared refit buffer (E76) within its bounds** (rule of 2026-12-13): shared copy saves 62-84% at 3-10 aligned targets, costs 2% on disjoint, 12-14% on the refit through a row index. Try the contiguous-scratch-at-refit variant; bar: refit time within 3% and disjoint targets +0%; needs a state loader if the buffer layout changes.
- [ ] 728. **Re-check the per-operator window anchor (WIN-8) within its bound** (rule of 2026-12-13): +8 B per operator per held row; try anchoring only operators on a nullable column, or one anchor per column; measure bytes against the `window_budget` count.
- [ ] 729. **Re-check the particle filter under the raisable cap** (rule of 2026-12-13): dropped because the 256 KB cap allowed 5,461 particles at k=5 against 50,000 needed. With PLAN 700 the cap is the caller's; measure `O(N k)` a row and the bytes at N = 50,000 and decide whether an opt-in `particle` model on `kalman`'s family is within a stated bound.
- [ ] 730. **Re-check per-row `SuperAcc` for exact merge within its bound** (rule of 2026-12-13): Option B was 34x state bytes. Measure a merge-only exact accumulator plus a compensated per-row sum (about 2x bytes?) against the 34x; the merge contract test decides.
- [ ] 732. **Re-check the chunk default by a byte budget (BANK-03) within its bound** (rule of 2026-12-13): `rows = clamp(64 MiB/(8 cols), 10k, 100k)` against peak 1.4-2.9 GiB at 500-1,000 columns; measure throughput at 10k-row chunks per width (Polars read-ahead) and the `coef` cadence move.
- [ ] 733. **Re-check counting a group's fixed bytes in the cap (MEM-01) within its bound** (rule of 2026-12-13): count the fixed bytes per group in the bound; measure the extra work per group open and the change in `max_total_bytes` refusals.
- [ ] 734. **Re-check GARCH's three-best-points start within its bound** (rule of 2026-12-13): fixed 1 of 2 short starts at 2.5x a start's cost; try it only when the Newton decrement test fails; measure the start cost on the 50-seed grid.
- [ ] 736. **Re-check `huber` re-weighting passes within their bound** (rule of 2026-12-13): at 12.5% contamination one pass leaves 2.183 vs 2.124; try one extra pass on a row cadence over the refit buffer; bar: bytes within `max_held_rows`, chunk-invariant.
- [ ] 737. **Re-check the L1 tile for `marginal` (T >= 10) within its bound** (rule of 2026-12-13): +16% at T>=10, -5% at T=1, tuned for a 128 KB L1. Select the tile by T and a detected L1; time on arm64 and x86 (VM).
- [ ] 738. **Re-check hot-first group layout for windows (F7) within its bound** (rule of 2026-12-13): 10,000 keys cost 133 vs 63 ns a row (41-48 L1D misses); propose a layout with hot fields adjacent; carry the memory and speed measurement before it goes to the user.
- [ ] 739. **Re-check Accelerate for wide `ew_cov`/Gram products within its bounds** (rule of 2026-12-13): a 10x gap to numpy at k=1,000; bits differ from other OSes and rule 12 applies. Measure on the Mac whether a cfg-guarded path is within chunk and cross-platform invariance; raise to the user before linking.
- [ ] 740. **Re-check a packed Gram for wide `ew_cov` within its bound** (rule of 2026-12-13): 860 -> 430 MB at k=10,000; the symmetric-half update was +49-107% slower (mirror store). Measure a packed triangle with the deviations-form update bit-identically, as `rls`'s packed factor (450) did.
- [ ] 741. **Re-check `fat` LTO / x86-64-v3 for `rheon-core` within its bound** (rule of 2026-12-13): measured -2.1% to +3.2% against a 3% bar; recheck per crate and with a v3 wheel on x86.
- [ ] 742. **Re-check holt's `exp2` memo and `take_line` on today's models** (rule of 2026-12-13): memo +5% on an irregular clock, `take_line` -6% to +31% on x86; low value, one measurement on arm64 and x86.
- [ ] 745. **Post-v2.2.0 follow-ups from `REVIEW-2026-12-11-UPDATE-2`, `EXTENSION`, and Intel `§6.7.3`** (triaged 2026-12-13, deferred past v2.2.0):
  - *`UPDATE-2` deferred items:* `RDG-02` (per-row `1 + h_t` `sigma` deflator under material ridge/unequal weights), `RDG-04` (cubed-weight `V` inflation bound under decay, +8 B/Gram), `RDG-05` (support notice on exact duplicate pair), `GRD-01` (infinite-memory grid catch-up gain `min(1, a/n)`), `GRD-02` (mixed finite+infinite half-life grid scoring), `GRD-03` (missing label reaching reader via `coef_prior`), `GRD-04` (delay-clock refusal equality vs ordering), `DRF-05` (`gmm` `reg_covar="scale"` within-component floor for >2,000-sd cluster separation), `SPL-04` (empirical Bernstein bound for skewed/rare-class ANOVA), `ENS-02` (re-learn HST box at each swap + constant-feature 0-side), `ENS-05`/`ENS-06`/`ENS-07` (core-only ensemble `PoolLean` forgetting & calibrator class-term/grid ceiling), `ENS-08` (HST minimum warm-buffer validation `min(window_rows, 256)`), `RVL-03` (`realized.tv` weight-ratio scaling `NW / TW` and `power_variation` parity), `RVL-05` (`realized` uneven-grid `(a+b)/(2 sqrt(ab))` weighting for stale/gapped returns), `PY-01`/`PY-02` (`giacomini_white` uncentred fixed-b critical-value table).
  - *`EXTENSION` deferred items:* `KISH-04`/`KISH-05`/`KISH-06`/`KISH-07` (changelog note, core-only HAT/ARF bootstrap weight, linear-leaf internal weight scaling, separate `merit_preprune`/SGT option), `LEAF-02`..`LEAF-07` (child leaf interval scale restart, adaptive child parent-prediction warmup, weighted vs row-share coverage, two-part prior noise-column penalty, `O(W)` score window per row, window default vs level under 744), `AMF-02`/`AMF-03`/`AMF-04`/`AMF-06` (width-scaled default cap, forest default held to `max_total_bytes`, 56 B/node accounting under 733, forest-full indicator), `CAP-03`/`LIM-01`/`LIM-03`/`LIM-04`/`LIM-05` (1.4–2.2× real memory accounting, per-group vs total consistency, chunk-size `max_total_bytes` overshoot, refusal wording, 4–6× build-time peak memory), `GATE-06` (2 refactorizations/row outside cache), `HARD-01` (zero-inflated adaptive leaf tie noise), `EWR-03` (jitter ladder at explicit `ridge=0`), `SSP-03` (`hmm` `ModelBank.smoothed_tail`), `SSP-04` (non-temporal clock rounding), `HSP-08` (`2h` vs `2h+1` Bartlett floor 0.25% diff), `TIME-03` (effective-size KS p-value under serial dependence).
  - *Intel `§6.7.3` (`6386673f6`) x86-64 follow-up (beside 586):* `holt` (`42a573447`, split horizon pass) saved `-4%` on arm64 (`0.96x`) but runs `+12.9–13.6%` (`+3.9–4.2 ns/row`) slower without horizons and `+17.9–18.2%` (`+7.1–7.5 ns/row`) slower with 3 horizons on Linux x86-64 (`EPYC 9B14`, both default and aligned-64); re-evaluate loop fusion vs split across arm64 + x86-64 in 586.

- [ ] 747. **A wide `ewridge`'s warm-up under the bound gate: the rest after 2.2.0** (2.2.0 release prep, 2026-12-14). 2.2.0 skips the O(k^3) inverse-diagonal read where `min_weight` withholds the row (bit-identical); k=1000 stays at about 0.35x of 2.1.0 over 2,000 rows (0.64x at 6,000), k=500 0.76x. Left: (1) a parallel triangular inverse for the exact diagonal, about 3x cheaper at k=1000 but up to 20 ulps on edf, `support_coef`, `error_inflation` -- an output move, oracle check first; (2) a certified cheap lower bound on edf to decide the gate without the read between `min_weight` and n_kish = 2p+2 (none tight found: comparison-matrix and Cholesky-diagonal bounds point the wrong way or are loose under correlation); (3) not solving below `min_weight` under the bound (saves about 28% of the k=1000 gap but reverses part of RUN-03: the user's or the strongest model's call). Evidence: `.claude/coord/release-2.2.0/perf-wide/`.
  - *(1) done 2026-12-15.* From 256 features the shares' inverse diagonal is the squared column norms of `L^-1` (`solve/inverse_columns.rs`), `k^3/6` multiply-adds for `k^3`; its error against exact floats is no larger. arm64: the read 7.7 -> 2.2 ms at k = 1000, 2,000 rows 0.559 -> 0.448 s. **x86 not timed.** Left on the full solve, each its own output move if taken: `se_coef` and the influence fields' diagonal (`ewridge.rs`, `CachedInvDiag`), the projected (bounded / fixed-sum) shares, `robust` and `prior`.
  - *(2) derived, not built (2026-12-15).* No certified bound from one factor in O(k^2) decides: the Cholesky diagonal bounds edf from above (the pass side only), the moment bound `T^2/(S + rho T)` is about `kn/(n + k)` and decides only under `n = k`, Gershgorin needs a dominance a sample correlation has not (row sums of `k/sqrt(n)`), the comparison matrix is exponentially loose, and Demmel, Diament and Malajovich (2001) show a certified condition bound for a triangular factor costs a matrix product; a Hutchinson or Lanczos interval holds with probability `1 - delta`, so the verdict, an output, would depend on the probes' seed. What does decide is a bound chained between solves: rows only add PSD mass, so `C_now >= alpha C_prev` (Loewner) with `alpha = lam^gap W_prev/W_now`, hence `(A_now^-1)_ii <= (A_prev^-1)_ii C_now,ii/(alpha C_prev,ii)` in correlation form: one exact read gives a certified lower bound on edf at every later solve in O(k), and the Cholesky diagonal the upper one. Prototype (`.claude/coord/747/chain_bound.py`, numpy, the model's recursion): 46-49 zone solves read exactly today, 1 with the chain (2 at a relative ridge of 1e-3), at k = 300-1000 on iid, factor, lagged and drifting-scale streams, the bound never under the truth. **Left:** the floating-point margin (the read's forward error, up to `c k u cond(A)`, and the rounded updates' Loewner slack) written and held by a test on both sides of the threshold; the guards by condition (no window, session blend, prior, constraint or projection; same kept columns and ridge; dropped at a restart; an exact read wherever the value itself is emitted). Measured prize after (1): the zone's 19 reads of 20 are 0.04 s of the 0.448 s k = 1000 run (9%; 11% of the original gap). No output moves if sound, so no decision is needed; no saved state.
  - *(3) measured only, the user's call (2026-12-15).* Prototype in the scratch build: a due solve is passed while `n_eff < min_weight (1 - solve_share)`. k = 1000, 2,000 rows: 72 solves -> 24 (53 below `min_weight` -> 4), 0.448 -> 0.238 s on top of (1) (0.559 -> 0.356 s without it): 56% of the gap to 2.1.0 alone, 88% with (1), leaving 0.82x of 2.1.0; 6,000 rows 1.64 -> 1.42 s; k = 500, 5,000 rows 0.473 -> 0.437 s. What it changes (k = 1000, 6,000 rows, `emit_sigma`): `sigma` is null on the 613 rows from the first solve to the floor's first, starts from one residual there and runs 2.0% above today's over the first 530 served rows (0.2% by row 6,000); every later solve falls on another row, so every served `pred` moves by 0.03 rms (0.05 sigma) with the same error (resid rms 0.6381 / 0.6133 / 0.5988 against 0.6395 / 0.6131 / 0.5988 over three spans); `coef` and `support_coef` are null below the floor; `weight_sum`, `settled_frac`, `withheld_reason` and the served rows' null pattern do not move.

- [ ] 752. **`kmeans` and `hmm` seed by `gmm`'s condition start** (744's audit, rank 2). Replaces the default `warm_rows = max(k, 500)` (`kmeans`, `stream/build.rs:955-961`) and `max(k, 1000)` (`hmm`, `stream/model_cfgs.rs:1526-1532`), during which every row is withheld. Seed at each doubling of the buffer, bounded by `max_state_bytes`; open when each cluster's or state's Kish count is above its parameters, `k` beats `k − 1` by BIC by `delta_bic` and on held-out rows at a spent level, and the new seeding scores the rows since the last try within `3p/n` of the last (`cluster/gmm.rs`, "The start"). `kmeans` uses the spherical-Gaussian likelihood of its objective. Also stop the `first` rule's wait (`BUF_CAP = 1000`) by the Good-Turing unseen mass, not a count. An explicit `warm_rows` / `warm_span` keeps today's meaning. Expected cost: buffer bounded by the group cap instead of the 256 MiB warm budget; batch Lloyd / EM at each doubling, `O(n·k·p·iters·restarts)`, amortized under 2x the last try. Moves the first served row and the seeds: oracle scikit-learn `KMeans` / `GaussianMixture` and `hmmlearn` on the buffer.
- [ ] 754. **`sgd`'s stability gate as a sequential test** (744's audit, rank 4). Replaces the fixed 100-stepped-row memory `GAIN_DECAY` and the rest schedule's counts `REST_WEIGHT = 108`, `AWAKE_ROWS = 100`, `PROBE_ROWS = 8` (`sgd.rs:591-680`), all set from measured withhold shares, with a test of the margin `E[q̂² − 2q̂] > 0`: withhold once the margin's lower confidence bound passes 0 at a spent level, serve once its upper bound is below 0, with the margin's variance read from a decayed `Σq̂⁴` under the model's own decay. Rest while the upper bound is well below 0. Expected cost: +16 B a target (one sum and a flag); O(1) a row, but it may cut into the rest schedule's saving (0.7 of 36 ns at 20 features): measure on arm64 and x86. Moves only the withhold pattern. Oracle: the exact divergence rate of a simulated rate against the bound.
- [ ] 755. **`kmeans`' radius and far-summary counts, and the bin warm-ups, as precision rules** (744's audit, ranks 5 and 8). `RADIUS_ROWS = 10` and `FAR_ROWS = 3` (`cluster/kmeans.rs:496-500`) become: a radius counts once its relative standard error `sqrt(2/(p·n_kish))` (with the measured tail, as `warmup.rs`) is at most `WARMUP_PRECISION`, and a far summary places a centre once its mean's standard error is under a fraction of its distance. `default_bin_warm_rows` (`margbins.rs:1896`, `dependence.rs:124`) holds until Kish's size of the held rows, not their count, meets `B²/(4ρ²)`, and `dependence` replaces Cochran's five a cell with MI's plug-in bias under a fraction of its standard error. Expected cost: 8 B a cluster and a feature (`Σw²`); O(1) a row. Output: `kmeans`' split-merge rows move (oracle scikit-learn `KMeans` on the final partition); bin edges move only under uneven weights or decay.
- [ ] 757. **The small seeds: `sgd`'s target-level tail, `kalman`'s prior noise, `krls`' drift floor** (744's audit, ranks 6, 9 and 11). (1) `warmup.rs:128` `level_unsettled` assumes a normal tail (about 23.2 rows); read the target's tail from its own terms as the feature switch does beside it, so a heavy-tailed target under `quantile` or `huber` loss waits until its spread is known to 0.3. (2) `kalman.rs:990` `PRIOR_ROWS = 3`: size the prior's noise from an upper confidence bound at the rows in hand (`Σe²/χ²_n(α)`, robustified), so no count is needed and a small draw cannot pin the fit. (3) `krls/scale.rs:822` `n_kish.max(64.0)`: set the drift EWMA's half-life from the notice's false-alarm rate at `scale_drift_factor`. Expected cost: one or two decayed sums each, O(1) a row; (2) changes `kalman`'s state only where `obs_var` is absent (rule 5). Output: early rows of each; settle against the true parameters of simulated streams before the user sees any move past 5 ulps.
- [ ] 759. **`refit_budget` reserves a default refit's room by doubling** (751 (d)/(e), the coordinator 2026-12-16). Today a default `huber` / `sgd(loss="huber")` group reserves its whole room against `refit_budget` at its first row (256 KiB a group: the default 320 MiB holds about 1,280 groups' refits pending at once where 2.2.0's 500 rows held about 3,100; 2.2.0 admitted 3,107 / 2,706 / 1,823 groups at 1 / 5 / 20 features). Reserve instead the next try's bytes at each try, and where the budget cannot grant a doubling, make the try at hand the group's last (it commits, where today the group past the budget loses its refit). Not done in 751: admission is a decision on rows (hard rule 3), resolved today only at a group's first row (`refit_release.rs`: `Deferral` waves and `RefitWatch`'s row-at-a-time runs); a grant at every doubling needs the same row-ordered resolution at every try of every group, a hook by which the bank makes a `rheon-core` model's try its last, and the cut room saved (a layout question: rule 5). Test both sides of the budget threshold on a threaded pool; measure admitted groups at defaults for 1, 5 and 20 features against 2.2.0's.
- [ ] 760. **A Newton-row update form for `huber`'s one pass** (Fable's second review of 751, 2026-12-16, `review/b2.py`). The one pass enters each row by the secant (the IRLS weight `u = psi(e)/e` in the Gram and the cross-moment); the tangent (a Newton row: `psi'(e) z z'` in the Gram, `psi(e) z + psi'(e) z z'b` in the cross-moment) keeps the stream near the batch fit after a refit. Fable's model, refit at 256 rows then one pass, 60 clean seeds, gap to the batch fit in its standard errors: 0.108 / 0.145 / 0.159 se at 500 / 2,000 / 8,000 rows (secant) against 0.027 / 0.024 / 0.016 (tangent); at 10% outliers 0.14 / 0.23 / 0.28 against 0.09 / 0.14 / 0.16. Moves every `huber` output after the refit row: settle by `RLM` on the rows to the row and the yardstick; cost per row measured on arm64 and x86; rule 5 tier (c) for saved states.
- [ ] 762. **The adaptive refit's cost on short groups** (751; the rule that what is left out for its cost becomes a task, the user 2026-12-13). Measured (`.claude/coord/robust-refit-751/timing2.py`, 400 groups of 2,000 rows, 5 features, `fit_predict` wall time a row, macOS arm64, load 5-8): `huber` 579 -> 924 ns a row (+60%), `sgd(loss="huber")` 297 -> 582 (+96%), against 2.2.0's count of 500 (`quantile` measured +87%, 608 -> 1,137, and keeps its count since 751 (g)); one feature `huber` 394 -> 431 (+9%); 200,000-row streams unchanged. Each group pays its tries (up to `log2(room / first)`) and each try's two halves. The bound: 2.2.0's cost a row on the same workload (no case slower than the last release without a named cause; budgets only tighten). Find a form within it: 761's cheaper halves, halves read from sums the try already holds, or tries spaced by the information they add rather than by doubling. **Part done (branch `refit-cost-761`, 2026-12-16): the bound is not reached without a change the user decides.** Taken back, to the bit (761): ns a row, 2.2.0 / as first built / now (release builds, two interleaved runs, best of 3, arm64, load 4-5): `huber` k5 570 / 893 / 849 clean, 590 / 986 / 925 at 10% outliers; `sgd(loss="huber")` k5 292 / 586 / 501 and 314 / 711 / 586; k1 `huber` 388 / 412 / 404 and 397 / 461 / 445, `sgd` 243 / 284 / 263 and 259 / 339 / 300; `quantile` level. x86 not timed (the Gram's fixed widths replace AVX2's 4 × 4 lanes up to 8 features there too): the VM before the merge. **Where the rest goes** (`sample` profiles, k5 at 10% outliers): of `huber`'s 943 ns a row the refit is 527 (the tries' passes 240, the halves 105, the rest about 180), of `sgd`'s 590 it is 413 (the tries' IRLS 205, cold each try, the halves 112). 2.2.0's one refit of 500 rows costs about 175 and 140 there: the tries sum to about twice the committed try's rows, each converged. **Measured options, each the user's** (dev-wheel builds, same harness): the halves' stop at `1e-6` 2-4% a row and 4 of 1,020 commits moved (761 (1)); `REFIT_TOL` at `1e-6` for the tries and the halves 13-15% (`huber` k5 867 -> 738, `sgd` k5 504 -> 429), every output moving by about `1e-6` of the scale (about `1e-5` of a standard error at these rows: cosmetic on the yardstick; settle by `RLM`), and still 25-35% over 2.2.0. Not measured: a score test of the split at the try's fit in place of the halves (one pass; a new statistic for the gate, Fable then the user); `sgd`'s tries warm-started from the stream's fit as `huber`'s are; a try's passes by `wls` with the stream's sums replayed once at the end (both move outputs at the tolerance, settle by `RLM`); tries spaced by the information they add (moves commits, and 751's gain on early rows). Even with the halves free, the tries alone stay over the bound (`huber` k5 about 840, `sgd` about 480 against 570 / 314): a form within it changes how many tries there are or what each converges to.
- [ ] 765. **Carried cross-sections on x86, and a cheaper exact read** (from 712, 2026-12-16; left-out-for-cost rule). Time the cases of 712's record (`.claude/coord/cross-sections-712/bench.py`) on x86 against arm64's. Then profile the carried std's read (about 1.1 µs a stamp at 1,000 groups on arm64: `ExactSum::value`'s copy and carry over 115 digits, four `Big` products, the exact division) for a cheaper form with the same once-rounded result: a running trimmed span of each accumulator's live digits, products of the trimmed values only, a cached read for a stamp with no change. Bound: no output moves (to the bit, `tests/test_cross_carry.py`), no state layout change.
- [ ] 770. **Analysis: a change-detection mode for `seqtest` instead of a decay** (2026-12-16, as 766). Decaying the evidence breaks the anytime-valid error guarantee that is `seqtest`'s point; the principled forgetting form is Page's CUSUM (a repeated SPRT) or Shiryaev-Roberts, which forget by restarting. A written comparison first (guarantee kept, average run length vs detection delay, overlap with `bocpd`, `corrchange` and the drift tools), then a task only if it adds something they do not. Oracle candidates: an R package for CUSUM run lengths (e.g. `spc`; confirm).
- [ ] 774. **The way back to sixteen codegen units, for when GitHub retires its Intel macOS runners** (dropped for cost in 773, CLAUDE.md's rule on what is left out; the original task, 2026-12-16, was to recover the split's slowdowns by `#[inline]` and was stopped by the user the same day for 773 (d)'s change). Release builds are at one unit and the Apple-silicon wheel is built on the Intel runner for its memory (773 (d)); when `macos-15-intel` goes, the arm64 runner (about 7 GB) needs a build whose every rustc stays under about 5 GB, and the split of 773 (b) and (c) is the way there (link 5.31 GB with `rheon-codec` and `rheon-load` and every dependency but faer, gemm, pulp, `libm` and rayon at 16 units, and `rheon-load` at `opt-level = "s"`), which cost, against one unit everywhere and interleaved: a bank load 3% (1% with `rheon-load` at `opt-level` 3, but a 6.7 GB link), the JSON export 2%, `window_ewm_mean_w10k`/`window_ewm_sum_w10k` about 1.3% in both layouts (half of it with only the dependencies at 16). The task: a split that costs nothing, or a build that needs no split. *Found so far, by an inline hunt that was stopped (scratch `.claude/coord/inline-774/`, macOS arm64):* (1) the two window cases cannot be told from their layout noise by time (one binary ran 53 to 76 us a block between runs). In instructions retired in the block (`proc_pid_rusage`'s `ri_instructions`, minimum of 30 setups) they are +0.3% at most, so the 1.3% may be layout. (2) A `sample` profile of `window_ewm_mean_w10k` in both builds has its time in `rheon-polars`' own code, one unit in both, and system `exp2`: no call in our crates stopped inlining, and an `#[inline]` cannot reach inside Polars' crates. (3) The load and the export were not profiled. `rheon-load` at `"s"` inlines less, so the candidates are `#[inline]` on the hand-written `Deserialize` helpers of `rheon-core`, and a decoder with fewer instantiations, measured in instructions retired as above. Also to measure for the way back: the wheel's link at 16 units is 5.31 GB, and each of the crate-split rustc's compiles at one unit is under 3.5 GB.
- [ ] 775. **`garch` under decay: the recursion's lag behind the exact weighted fit** (768's left-out-for-cost task, Fable 2026-12-16). The exact refit from a ring kept for good would take a group from 184 B to its `max_state_bytes` share (16 B a row; 256 KB by default) and a batch fit at intervals. Measured: after a dynamics break (persistence 0.98 -> 0.85) QLIKE x1000 10.1 against the exact fit's 4.1 over rows +1,000..3,000 at half-life 1,000 (`.claude/coord/garch-decay-768/sim4.py`), and reports after a gap of 4-8 half-lives 5.7-14.3 against a restart's 4.9 (`sim2.py`). Find a form within 184 B a target and one pass, or a condition that withholds those rows (a running score test on the stepped scores did not see it, `sim3.py`). After 768.
- [ ] 776. **`half_space_trees`' decayed form, opt-in** (the user, 2026-12-16: a PLAN task, later; Fable's answer, `.claude/coord/hst-window/FABLE.md`). `half_life` (or `lam`) in place of a window, refused beside one: one mass profile `m`, a learned row adds `w g` along its path, `g` grows by `2^(Δ/h)` a clock step (forward decay, as 766), the score reads `m[node]/m[root]` so the scale cancels; a node is rescaled only by an exact power of two when `g` passes `2^64`. `n_eff` the decayed root mass, Kish from a decayed `Σw²`. State one mass array, 40,880 B at the default forest against 81,785 today; tumbling bytes do not move (extend the schema as 766 did, a new fixture for the decayed form). Measured by Fable (`sim.py`, river's trees, 40 seeds): at equal Kish size it matches the tumbling window stationary and under drift and re-adapts in under half the rows (123 against 271), but absorbs a 40-row burst (recall 28% against 85%) unless `embargo` holds new rows back (125 rows: 86%), so the docstring pairs `half_life` with `embargo`. Oracles: (a) each node's mass against `Σ w_j 0.5^(age_j/h) 1[x_j in node]` by `numpy.bincount` on river's trees; (b) the score by river's `_walk_score` on those masses; (c) a node's mass share against the cell's probability (`scipy.stats.norm.cdf` differences) with variance `p(1-p)/Kish`; (d) weights 1 on the previous window and 0 elsewhere reproduce river's tumbling score to the bit. No published decayed Half-Space Trees was found (not exhaustive): rheon's own estimator, definitional oracles only. M. Later.
- [ ] 790. **A decaying robust scatter model (Tyler / Maronna M-estimator)** (the user, 2026-12-18: yes; the model 769 assumed `rcov` was). A new model, not a change to `rcov`: the M-estimator's fixed point with exponential row weights, so it forgets. Online form: one fixed-point step a row on the decayed weighted sums (the stochastic-approximation form), the shape matrix normalised by its trace (Tyler) or by a Huber-type scale (Maronna). Guard the start by the condition (the scatter's conditioning and the fixed point's step size), never a row count. Oracle: the weighted fixed point solved to convergence with numpy/scipy in the test, and the undecayed limit against a reference implementation where one exists. State O(k²). L.
- [ ] 878. **Approximate / truncated PCG per-row solve for `multinomial` at large `f` (`< 10× glm` bound at `C = 10, k = 20`)** (860's left-out-for-cost follow-up under the cost rule, 2026-12-21). Piece left out of 860: option (b) — truncated block-preconditioned conjugate gradients (preconditioned by the `(C − 1)` diagonal blocks, `O(f²)` per iteration, 5–12 iterations to 1% of the step in Fable's `.claude/coord/multinomial-807/fable/e13_pcg.out`, `0.19..0.22×` Cholesky multiply-adds at `C = 10, k = 20`) plus an approximate or amortized serving-gate contrast-SE read that avoids forming an `O(f³)` dense Cholesky factor every row above a crossover order `f`. Measured cost of 860's exact dense Cholesky on arm64: `138.51 µs/row` median (`137.81 µs` best) at `C = 10, k = 20` (`f = 189`), i.e., `34.9× glm` (`3.97 µs/row`; interleaved ABBA release wheels, `POLARS_MAX_THREADS=1`, load `3.50..8.24` median `4.33`, 8 runs each across 2 symmetric rounds, identical-binary control `0.970–1.024` `main` / `0.977–1.026` branch median `1.001`, `half_life = 5000`, post-commit steady state, `.claude/coord/wave2-slot2/bench_860.py`, `.claude/coord/wave2-slot2/abba_860_final.out`). Bound missed: 860's target of `C = 10, k = 20` within `10× glm` (`~40 µs/row` on arm64) with the `0.25` SE gap tests and `second_opinion_multinomial.mnlogit` oracle ledger grid unmoved. Investigate whether a truncated PCG step + factor-free or amortized gate SE fits within `10× glm` on both arm64 and x86-64 without regressing the gap tests or oracle ledger.
  A form measured on 2026-12-22 and left out: the second-order bias solves as
  column loops up to order 128, 146.60 to 136.84 million instructions a
  1,000-row block on arm64 (20 features, 3 classes), the correction's cost over
  116.50 million. It moves probabilities by up to 568 ulps (1.3e-14 absolute),
  past the 5 ulps taken without a check, so compare both forms with an exact
  evaluation of the same doubles first; it regenerates 7 schema-76 fixtures.
- [ ] 882. **Cook's distance and DFBETAS free of the weights' unit** (802's review, 2026-12-22). A factor `c` on every weight multiplies `emit_cooks_d` by `c` and `emit_dfbetas` by `sqrt(c)`, with or without a prior: `influence.rs` reads the noise as `Q/W`, where a mean square over a count of rows is `Q/(W/m)`, `m` the decayed mean weight. Oracle: statsmodels' WLS influence. A change of definition of a released output (tier (c)) on streams of weights other than 0 and 1; state the bytes `m` adds where a model does not keep it. S.
- [ ] 883. **The nonlinear `kalman` free of the weights' unit** (802's review, 2026-12-22; derived, not simulated). Read an observation's weight over the stream's decayed mean weight, as `glm` does for count families; `P0` and `q` stay as given. Trial counts passed as weights are exact today, so it needs a trials or exposure input beside it. A change of definition (tier (c)) with its own rule 5 exception, the user's to grant. M.
- [ ] 891. **Fixtures that a decay's last bit moves past their tolerance** (from the Windows failure of 8edf9e250's CI, 2026-12-23). Moving each decay by up to an ulp, as another platform's `exp2` may, also failed `vector_ar_window`, `tobit_brackets`, `hmm_switching` and `fm`, which Windows passes today. First `vector_ar_window`: `ready.edf[0]` came out NaN in place of 6.0 for three of eight seeds, which may be a fault of the model and not of the comparison. S.
- [ ] 893. **The error inflation of an `ewridge` fit under equality constraints, read exactly** (Fable's review of 886, 2026-12-23). `coef_min == coef_max` on a slope and `coef_sum` are equalities whatever the data, so the fit is the least-squares fit in the directions they leave free, and its estimation variance is lower than the unbounded fit's, which the gate reads today: a fit with every slope fixed estimates the intercept alone and is withheld as one of `k + 1` coefficients. Measured at `half_life=8` on 12 features and 20,000 rows, slopes fixed at the truth: no row served, where the prediction's error is 0.21 of the noise's standard deviation, against 0.82 for the free fit (`.claude/coord/task-886/eq.py`; `coef_sum` alone 0.78). Read the `edf` in the free directions (`ConstraintProj` in `lincon.rs` already projects the inverse so for `constraints`), leave the inequalities on the unbounded reading, and hold it to an oracle: the constrained fit's exact variance from the reduced design. It serves more rows of a released configuration (tier (c)), so its rule 5 exception is the user's. S.
- [ ] 894. **The noise gate does not tell rows apart within a steady state at a short half-life** (Fable's review of 886, 2026-12-23; with bounds and without). It separates warm-up rows from later ones and one configuration from another. Past warm-up at `half_life=4` its ratio follows the last few weights, and the rows it withholds are no worse than those it serves: excess squared error over the noise 0.50 against 0.50, 0.72 against 0.68 and 2.18 against 1.94 (12 features, three spreads of the groups about their parent, rows from clock 100 on, `.claude/coord/fable-886/exp_sep.py`), with 7,872 of 9,600 rows withheld. Settle whether the ratio should be read on a slower memory, whether such a configuration should be told of once rather than row by row, or whether this is the gate as meant, documented. A change of released output (tier (c)) if it moves rows. M.
- [ ] 895. **`glm`'s gate reads its error too high when label delays differ** (from 885, 2026-12-23; 2.2.0 has it). On simulated streams the squared error of the fit over the squared error the gate reads is 0.32 to 0.80 with labels learned out of order, where 1 is right, so the gate withholds fits it should serve. The counts of 885 do not explain it; the cause is unknown. Start from the same stream learned in order. S.
- [ ] 896. **What `coverage_*` means under `label_clock`** (from 885, 2026-12-23; 2.2.0 has it). It is the decayed share of hits among the labels in hand, and the labels in hand are the early ones, so where the delay goes with the error it is not the share of rows covered: it read 0.91 on a stream where 0.80 of the rows were. Decide what it should estimate, or say in the docs what it does. S.
- [ ] 897. **Selection between slots withheld on different rows** (Fable's review of 885's `glm` half, 2026-12-23; 2.2.0 has it). A row `glm` does not identify is in no slot's score, and a short half-life refuses its noisiest rows, so its score leaves out the errors a longer slot's takes in and it is picked too often. On simulated steady Tweedie streams over half-lives 8, 20 and 100, the selected prediction's squared error against the true mean is 0.074 of the noise's variance, where scoring every row the fit has a number for gives 0.053. That is no remedy: an unidentified fit can predict billions, and one such error held a score over 100 times too high on 0.4% of the Poisson rows. A score for each pair of slots, on the rows both identify, gives 0.057 and has no such row in it. Settle its state (a score a pair of slots, where one a slot is kept) and what `emit_averaged` reads. A change of released output (tier (c)). M.
- [ ] 906. **Defaults in the data's units** (SLV-01 `rls`'s `delta`, GRA-01 and GRA-02 `sgd`'s step off the squared loss, CHG-02 `hmm`'s seeding, SKT-02 `ewm_profile`'s buckets, with SLV-03, CLS-03, GRA-03, GRA-06, SKT-04, FRS-08; in 2.2.0). With ARC-05 and TST-01: the equivariance and weight-scale tests take every kind from the registry, not a list kept by hand. Each moves released output. L, in parts. **CHG-02 is an option, not a default (2026-12-25):** `init_metric="spread"` reads each feature in units of its weighted spread over the warm-up rows; `"raw"`, 2.2.0's start, stays. The measurements, and what a default would need, are 1139.
- [ ] 907. **Starts that test the parameters and not the forecast** (GAR-01 to GAR-05, ARM-02, ARM-03, SKT-01, GRA-04, with GAR-06, GAR-08, ARM-06, MOM-04; in 2.2.0). Whole streams are withheld whose forecast would be sound. The principle (Fable, 2026-12-23): gate each output on its own expected excess loss; choose between a model and its null by a penalised robust likelihood, since the delta method alone reads 3 to 10 times low under a break; keep `coef` null until today's identification tests pass; and a gate withholds only what more rows cure. `pca` is built (its variances and shares without a gap test, its directions behind the gap's own error); what it leaves is 1111. Order of the rest: `garch` with GAR-08, `dcc`, `sarima` with ARM-06, `gmm` (score on interleaved rows), `krls` (measure first). Open for the user before `garch`: the tolerance of a variance forecast, and whether a constant variance is served, marked, before the evidence chooses. L, in parts. A panel with a series the factors fit exactly (`dynamic_factor`) waits whole: leaving that series out of the filter and predicting it by its own regression on the factors held five parts beside their total at 1.001 to 1.005 times the true filter's error, but left a near copy at up to 1.49 and took two of 30 sound panels from 1.00 to 1.14 and 1.16.
- [ ] 909. **The review's Medium and Low findings** (63 and 31; review of 2026-12-23, branch `docs/review-2026-12-23`). Triage each by a rerun. L, in parts.
- [ ] 970. **`lasso` where the Gram cannot tell every feature apart, and what the test for it costs** (left out of 908, 2026-12-24). No exact step is taken there; each penalty is swept from the one before it, and under a window the first is walked to from where every slope is 0. (a) One near-duplicate pair (1e-5 apart) leaves a correlated block beside it short of its optimum: 0.2 to 0.5 noise sd in the prediction at 50 features, correlations 0.7 and 0.9, as 2.2.0. (b) In a window whose fit holds no more rows than features 100 sweeps a penalty stop 0.6 sd short at 0.01 over 50 features, lone or at the end of a path of threes; a path of 20 points stops 0.3 short. (c) The test is a factorization a solve, half of a solve at 500 uncorrelated features: 1.18 times 2.2.0's instructions over the first 500 rows, 1.31 over 5,000. (d) The walk to a small first penalty under a window costs a descent a point: 3.4 to 3.8 times 2.2.0 at a lone 0.01 over 50 features at `window_size` 30 and 50, 6.4 to 7.8 at 1e-4, 16 to 20 at 0 (1018). On (c): steps are 11% of a solve there, so keeping the test's factor for a step over every feature saves at most that; a cheaper test is what is wanted (a bound that needs no factorization, or the last one's factor carried over). Tried for (a) and (b): the step over a maximal set of features told apart, the rest held. It cured both, at 2 to 5 times the cost on 200 and 500 features; at penalties of 1e-4 and under in windows near the feature count its error ran to thousands of noise variances, and rounding chose its fit by up to 0.6 sd. Find a form within 1.2 times 2.2.0's cost that reads nothing but the rows. M.
- [ ] 1018. **A cheaper walk to `lasso`'s first penalty under a window** (left out of 908 for the reviewer's second look, 2026-12-24). The walk (`lasso/walk.rs`) descends at every `l1 * 3^j`, which costs 16 to 20 times 2.2.0's solve at a lone 0 (970 d). Skip a walked penalty that is under the largest move of the last sweep before it: a descent that far from settled cannot tell the two apart. Measured on a numpy copy at 100 sweeps a descent, sweeps a solve as built and with the skip: 50 features at a correlation of 0.7, `window_size=30`, 412 and 412 at 0.01, 827 and 712 at 1e-4, 1,936 and 994 at 0; `window_size=50`, 404 and 404, 814 and 500, 2,103 and 522; 30 features and a full one-hot set, `window_size=300`, 309 and 309, 713 and 360, 2,020 and 323. The squared error stays or falls (at `window_size=50` 11.8 to 8.5 at 1e-4 and 25.8 to 8.6 at 0) but for 6.55 to 6.65 at 0 and `window_size=30`, where 71 of 300 solves settle and 300 did. To settle first: whether the skip, a comparison on the rows, makes the fit jump from one row to the next, and that a long run still agrees with the window's rows alone and with itself in chunks. S.
- [ ] 971. **`rheon.gram.lasso_path` is still on plain sweeps** (left out of 908, 2026-12-24). It stops short on correlated features as `lasso` did before 908. Give it `lasso`'s test and step (`lasso/face.rs`), against scikit-learn's path and `lars_path`. S.
- [ ] 972. **`giacomini_white` under `half_life` keeps the ceiling of a variance about zero** (left out of 908, 2026-12-24). The per-row `gw_<target>` stops near `(Σw)² / Σw² / (lags + 1)` however far apart the specs are. Centring it is the same line as the summary's, but the centred statistic spreads wider than `χ²(q)` and no published law at a fixed bandwidth covers decayed weights: derive one or simulate it over `half_life`, `lags` and `q` first. A row has no `p_value` today, so what it is to be read against is part of the design. M.
- [ ] 910. **A held median whose MAD is exactly 0 walks every row held** (found by 546's sweep, 2026-12-23). In `Tree::centered_mad` (`held_median.rs`) `w_lt` at `d = 0` gives the weight equal to the median, not 0, so the check fails and the definition is walked: 75 us a read at 10,000 rows with 60% zeros, against 0.21 us. Read once a learned row by a `quantile` that waits for its refit. 889 edits the file: fix it after that merges. S.
- [ ] 934. **`sgt_regressor` and `sgt_classifier`: leaf values that follow their rows instead of waiting for a tested step** (from 903's review, 2026-12-23). A leaf holds its value until its own step passes at `delta`. Stepping at every attempt cut the excess log loss on a rare class from 0.0024 to 0.0002 (20,000 rows, 20 seeds), but breaks under drift and on weak signals, because nothing says how much the value a child inherits from its parent's cut weighs against its own rows. Design first: the inherited value's weight (its variance from the parent's side of the cut), carried in the leaf and merged with the leaf's mean; then the streams of 903, drifting ones among them. The step's test also passes on rows that are all alike: at a 1% share a first block of 200 rows has none of the rare class 13% of the time, and the leaf then takes a small step that nothing supports; the design should give those rows the uncertainty they have. A change of state: free only until a release carries the models. M.
- [ ] 911. **Page-Hinkley and CUSUM alarm falsely where label delays differ** (Fable's review of 890, 2026-12-23; 2.2.0 has it). Both sum an excess over the clock's steps, `d (e - mean - delta)` and `d (z - k)`. A row learned behind a newer one brings no step, so it adds nothing, and each row learned in place stands for the whole clock since the last: at delays drawn from `exp(15)` on a clock of rows, 32% of the rows, for 3.2 units each on average and up to 17. False alarms in 6,000 rows of a stationary stream (`ewridge`, half-life 50): Page-Hinkley at a threshold of 8 and `delta` 0.5 raises none with labels in order or a constant delay, 9.2 at `exp(15)` and 19.9 at `exp(60)` (30 streams); CUSUM at `k = 0.5`, `h = 5` raises 8 in order, 11 at a constant delay, 156 and 164 (20 streams, `.claude/coord/task-890/cusum.py`), and at `h = 8` 0.2, 0.5, 71 and 102. Give each row its own clock step in arrival order, which the bank knows as it holds the row: a number more in a held row's record, so a layout change, and a change of released output with its own rule 5 exception. M.
- [ ] 912. **`krls` reads the sample its scales come from in the order learned, not the order the rows arrived** (Fable's review of 890, 2026-12-23; 2.2.0 has it). The sample's size is judged by the correlation of neighbouring rows. Under `label_clock` neighbours in learning are not neighbours in time, so a persistent feature looks independent and its scale is set too soon, for the state's life. Two AR(1) features of true standard deviation 1, 40 streams, half-life 20, the root mean square of `ln(scale / truth)` against a target of 0.25: at a correlation of 0.98 between rows 0.28 with labels in order and 0.53, 0.39 and 0.54 at delays `exp(15)`, `exp(60)` and uniform to 40. Counting a late row there at its own weight, as 890 does elsewhere, reads 0.59, 0.61 and 0.72 (scales about 0.6 of the truth, the drift notice on 36% to 60% of streams against 5%), so 890 left `krls`'s sample as it was: its count is too low by the decay a late row has taken, which delays the freeze by accident. The sample is of features alone, known as each row is predicted, so read it then, in arrival order: no row in it is late and its own weight is its weight. It needs a hook that hands the model a held row's features on arrival; the scalers of `sgd`, `pa` and `ftrl` could read through it too. The fallback is to refuse `label_clock` without `gamma`, as `spectral` does. Moves released output, so a rule 5 exception. M.
- [ ] 913. **`huber_scale_half_life` ages a late row at the fit's half-life** (from 890, 2026-12-23; 2.2.0 has it; `huber` and `sgd`). The scale's sums decay at a rate of their own and add the weight a late row is handed, decayed at the fit's: `wsig` reads 131.5 where the rows in their places give 176.5, at a scale half-life of 200 beside a fit of 20, and the MAD's sketch takes the same weight. The sums alone are not the fix: the refit's buffer holds a row as `[y, w, lam, lam_s]` (`huber_refit.rs`) and forms both weights from one `w`, and a refit writes over `wsig`. A late row needs a second weight there, a fifth number a row held (schema, fixtures; state its size), or to be put into the buffer at its own place. Each row's age in clock units already reaches the model (`hold_row_age`). Its own rule 5 exception. M.
- [ ] 914. **`ftrl` under `standardize`, its default in a bank, is far off at short half-lives** (Fable's review of 890, 2026-12-23; 2.2.0 has it, labels in order too). Squared error against the true mean, features of unit scale, coefficients that drift, 16 streams of 4,000 rows: at a half-life of 5, 0.99 against 0.162 without `standardize`, and 2.38 against 0.202 with every label 15 late; about twice at 20 (0.34 against 0.17, 8 other streams). `ftrl` holds its sums in standardized coordinates for good, so a scale estimated from a handful of rows moves the fit under it; `sgd` and `pa` hold theirs in the caller's units once the scaler has warmed up. It answers to a lighter read of each row (-2.4% at half the weight) and to a smaller `alpha`, and both only shrink coefficients held in noisy coordinates. Settle whether the fit should be held in the caller's units after the warm-up, as theirs is, or the scaler given a longer memory than the fit. Moves released output, so a rule 5 exception. M.
- [ ] 921. **A row so late that its decay is 0 is lost to the sums with a longer memory** (N2 of Fable's final review of 890, 2026-12-23; 2.2.0 has it). Past about 1,074 half-lives `0.5 ** (age / half_life)` underflows, so the row is handed over at a weight of 0 and the model takes it as weightless: `lasso`'s `sel_w` at a half-life of 4 and a `select_half_life` of 5,000 reads 2,923 with every other label 4,400 late, where the rows give 4,199; 4,200 late it is right (`.claude/coord/task-890/under.py`). The undecayed warm-up sums and `kmeans`'s slow variance lose the row too. The model has to be handed the row's own weight beside its age, and each path a weight of 0 takes has to let such a row through to those sums alone, so it is not a line in `RowAge`. Rare: a label later than 1,074 half-lives. S to M.
- [ ] 919. **A target with `refit_rows=0`, or past `refit_budget`, serves nothing at a short half-life** (916's diagnosis, 2026-12-23; 2.2.0 has it). `glm`'s level waits for a standard error of 1/4 (`LEVEL_SE_CUT`, `glm/level.rs`), which the Kish size of a short memory never reaches: a binomial at even odds serves no row of 6,000 at half-lives of 5, 10 and 20, where the default serves 0.34, 0.79 and 0.99. A gate withholds only what more rows cure, so it is designed with 904 and 907. M.
- [ ] 954. **`fm`: latents too long after a feature's unit changes** (902's review, 2026-12-24; before 902 too). One feature times 100 at one row is not absorbed on two of six streams, on any draw: 180 half-lives on, the squared error is 0.067 where a fresh start has 0.00094. The feature's latents are 100 times too long in its spreads, which divides its partners' rates by 1e4, and the restart's bar for lost digits is far above. 902's bound covers a target's outliers only. Find the condition on the feature's side (its spread against the one its latents were learned at), no row count. S-M. 983 found why such a latent stays long: its own divisor is about `s_y`, so `σ_0 |v|² s²` falls by about `2 ρ² g² σ² / s_y` a row, whatever its length. It also tried two cures on jumps (a level 1e4 to 1e6 spreads off, a unit times 100 or 1e4; 8 seeds, half-lives of 30 and 100). Fading what is past `s_y` at one row's share of the memory brings every jump back to the clean error, but is 2.5 to 4.5 times worse where the pairs' rank needs a long latent (`x0 (x1 + x2)` at one factor, 0.41 against 0.11 at 100). `max(s_y, √ν |e|)` as the divisor's base helps some jumps and hurts others. A target whose spread falls for good leaves such latents too: by 1e4, pairs in the truth, 0.35 against 0.26 at a half-life of 100; by 1e8, no pairs, a median of 0.36 against 0.12 and one stream of 8 at 268. Past the digits' bar the restart cures it (983).
- [ ] 956. **A kept prior that fades with the parent's memory** (888's review, 2026-12-24; with 894). A parent whose gate shuts again takes its prior away, and its children fall back to their own rows. Keeping the last prior is better near the parent (0.24 noise variances against 0.51; 4 features, half-life 4, every 200th row 60 times heavier) and worse far from it (1.36 against 0.52). Compare a kept prior whose weight fades with the parent's memory. The user chose to take the prior away (888, 2026-12-24); this would replace that. S.
- [ ] 957. **Null rows with no reason where a target has no fit for want of a row per unknown** (888's review, 2026-12-24; 2.2.0 has it). A child with its gate off and no prior names nothing on those rows, and a lone `ewridge` with the gate off does the same: 380 of 4,800 rows and 480 of 4,800 in the review's stream. Name them `Reason::WarmRows`. S.
- [ ] 958. **Parents whose gate reads the row, or which withhold for reasons of their own** (888's review, 2026-12-24). The handover asks whether the parent would serve a row by its coefficients, and these answer by the row: a windowed `ewridge` (18 of 240 first rows served where the parent withheld) and `glm` with its gate off (112 of 240 where the parent was null). Since 889 a `quantile` parent too, until its Kish's size is about two rows a coefficient (read, not measured). Decide what such a parent hands down. S.
- [ ] 959. **Read the parent at the row when the stored prior is absent** (888's review, 2026-12-24). A group reads its parent when it learns, so one that last learned while the gate was shut stays without a prior until it learns again, though the parent serves the row itself: 344 of 10,320 rows null with one group holding 60% of the rows, 287 of 19,247 with 32 sparse groups. Reading the parent at the row, as a group with no rows does, would serve them; measure the error and the cost. S.
- [ ] 965. **A windowed child without a prior lacks the lone spec's row-leverage rule** (888's second review, 2026-12-24; 2.2.0 has it). Under a `window_size` a spec alone withholds a row whose own leverage reaches the limit, and no spec under a prior does. With the parent always shut, over 12,000 rows (4 features, 3 groups), the child served 62 rows at a window of 60 and 1,206 at 20 that the lone spec withheld, at 1.26 and 1.23 noise variances, the worst 14.6; 2.2.0 served 762 and 1,906, the worst 43.6. Design: keep each solve's system while the fit is read with no prior, and apply the rule there. Cost: about `4k² + 28k` bytes a group and Gram (200 B at 4 features, 16 KB at 60) plus 16 B, no schema change, and 31% to 115% more a row by the note in `stream/build.rs`. Whether to pay it is the user's call. S.
- [ ] 922. **`rls` with no decay under weights that grow without end** (Fable's review of 901, 2026-12-23; not traced). At `half_life=inf`, weights growing 5% a row and noise of variance 1/w, its error settles at 1e4 to 4e9 of the row's own noise variance with every gate off. Find whether it is the definition or the arithmetic. S.
- [ ] 924. **`ordinal` and `multinomial` after a history of less than one row** (Fable's study for 915, 2026-12-23; on `main` only). Both start again there, about 6 to 7 rows lost a burst, at the same error. Compare no restart, with a floor on their `spread`, as `glm`'s scales have. S.
- [ ] 929. **A start gate under `share_p` that reads the target's own error covariance** (left out of 901). The gate counts a target's own rows and does not see that the shared gain has shrunk on the rows it missed: a target of 10 features seen on 40% of the rows opens on 24 of its own at 5.0 to 12.2 noise variances over the first ten served (two draws of 200 streams, `coef_half_life` 20 and `inf`), against 0.9 to 1.0 with a `P` of its own, and one first seen after 150 rows with pinned coefficients at 16. Two more to measure it on, undecayed: one first seen at row 150 with weights rising 5% a row reads 2.87 (17.8 before 901), and one seen on 40% of the rows after 15 rows of weight 1e-6 reads 56 (97 before). The gate's two sizes both fail there for the one reason: each takes the gain to be built from the target's own rows. The form (Fable, 2026-12-23, `.claude/coord/fable-901-final/q2_share.py`): keep the target's own covariance `S` by the Joseph form at the shared gain, `S <- (I - Kz')S(I - Kz')' + KK'` on a row it takes, unchanged on one it misses, and open where `z'Sz` at an average row is under the limit. In simulation it reads 2.70 against a realized 2.47 (40% seen, no decay) and 7.67 against 7.59 (first seen after 150 rows); under `coef_half_life = 20` it reads 1.6 to 4 times the realized error, the walk the model assumes on a truth that stands still. Cost: `k²` numbers and an `O(k²)` update a closed target, nothing once open. Measure the state and the row, and what a target that never comes costs. M.
- [ ] 931. **Streams whose weights grow for ever faster than the gate can count are never served** (left out of 901; the same on `main` before it). The default noise gate of `rls` and `kalman` reads the larger of the rows since the start, which growth of a share `g` a row holds at about `1/g`, and Kish's size of the rows held, `(2 + g)/g` with no decay. Both stay at `2e + 1` or under once growth and decay together pass about `1/e` a row (9% at ten features with no decay, 5.4% at a half-life of 20), so nothing is served, though the fit settles near the noise: 0.6 of its variance at 10% a row with no decay, 0.9 at a half-life of 20. The count alone stops at `1/(2e + 1)`. To decide: whether such a fit is to be served once it has settled, by what test of convergence, or whether the withholding is told as `ewridge`'s unreachable gate is. S to M.
- [ ] 935. **One store for `quantile`'s scale and its level** (left out of 889 for its risk; it would undo most of 889's growth). The scale is the centred MAD of the residuals as scored, the level is read from the same ones moved with the fit. A MAD of the moved ones is within 5% of today's on 60 to 70% of settled reads, but 0.07 to 0.8 of it after a drop of 20 noise deviations. Decide by check loss on 889's grids (`fable-889-final/grids.py`), `shift` and `brk` above all. M.
- [ ] 936. **A coarser sketch for `quantile`'s level** (left out of 889). The store has 32 buckets an octave over a band of 12 octaves, as the scale's has. The level's own noise in rank is several times a bucket at the sizes where it is served. Find the coarsest that leaves 889's losses where they are, with an origin's move spreading each bucket's weight. S.
- [ ] 937. **A wide-band fit for the slopes at a tail** (left out of 889). Where no band holds the rows a fit needs, `quantile`'s lines at every `quantile` are parallel, so under noise whose spread varies with the features the level is wrong at each end. A fit over a band as wide as the rows call for has slopes of its own, biased toward the mean's: measure which costs less. M.
- [ ] 938. **`quantile` with a level per feature set** (left out of 889). `quantile` takes no `feature_sets`; each set's fit would need a store of its own. S once 935 settles the store's size.
- [ ] 939. **`quantile`'s first rows with `quantile_refit_rows=0`** (left out of 889). With no row held, the level is read from residuals as fits on barely a row a coefficient scored them, and the first predictions are up to several times worse than 2.2.0's on single cells. Try dividing a stored residual by `sqrt(1 + leverage)`. S.
- [ ] 940. **A `F(0)` for `quantile`'s level whose slope is bounded** (left out of 889 for its loss). `F` is as steep as one row's weight over the gap to the next residual, so with two residuals within 1e-4 of the fit the level moves 54 to 62 times what the fit does, and so does the input's rounding. `F` averaged over the ranks of its standard error brings the slope to 6 to 18 at 0.990 to 1.000 of the check loss on four families, but 1.021 with 2% contamination. Find a form that is neutral and bounded. S.
- [ ] 941. **A cheaper read of the rows `quantile` holds** (left out of 889 for its cost). Until the refit's commit every prediction reads each held row's residual at the standing fit and selects over them: 35,338 to 109,812 instructions a row over a group's first 480, 2.7 to 8.7 times 2.2.0's and 4 to 17 times its time (CHANGELOG, *Performance*; bench case `quantile_start`). The bound: the count before 889. Try: move the residuals by the step's own product only where the band's edges can pass them, or keep them in order with running weights between solves. After 2.3.0. S.
- [ ] 942. **Fewer passes for `quantile`'s refit by extrapolating its band's width** (left out of 889). The width converges linearly: at worst 78 passes on `the_refit_converges_on_hard_short_streams` (mean 8.1), and at 0.99 over 100 such rows 8 of 400 reach pass 100, where the width freezes. Aitken's step took 23 (7.7) and the same fits, but at 0.99 2 of 400 end at another and it does not settle there by pass 2,000. Open: a form that settles, whether the fixed point is unique, and whether the freeze should come later. S.
- [ ] 943. **Whether `expectile` and `sgd(loss="quantile")` serve the mean at a short half-life** (left open by 889). `expectile`'s warm-up is least squares, as `quantile`'s was, and `sgd` starts from a level of 0. Measure the share of targets under the prediction, and the expectile condition, at half-lives of 0.5 to 3 rows a coefficient before proposing a level. S.
- [ ] 979. **A far tail `quantile`'s windowed `cusum` has a mean** (left by 889, which took most of it away). At a half-life of 200 and `breaks_half_life=800` it is -0.19 to -0.29 at 0.9 and -0.66 to -0.71 at 0.98, `|cusum|` past 1.96 on 7 to 9% and 15 to 16% of rows (before: -0.82, 19% at 0.9). The statistic is right: 0.979 of targets are under the 0.98 prediction. Serve the level a little further out, or centre the CUSUM on the coverage such a fit is expected to have. S to M.
- [ ] 1091. **`quantile`'s level from a memory longer than its fit's** (left out of 889). Read from 8 times the fit's memory it lowered the settled check loss over the truth's from 1.130 to 1.098-1.106, and from 1.41 to 1.24 at a half-life of 5 (emulated, 889's design cells), but broke after a change of level or slope under every fade tried. The final one, by a bet, was not tried: try it there. S to M.
- [ ] 1092. **A bet that sees a drop at a tail** (left out of 889 for its cost). The bet reads only the side of the prediction a target falls on. At 0.9 a drop puts every target on the side nine in ten were on, so it takes about 100 rows to notice where a rise takes 8 (20 noise deviations, no half-life). A second bet at the store's median would see both within 20 rows, for one more walk of the sketch a row and three numbers a target, and twice the false alarms or half the bound each. S. *After 1230*: a second bet has a third cell, past the mirrored quantile, and the prediction is back within one about 55 to 75 rows after such a drop (230 to 450 before). What is left is the 8 of a rise.
- [ ] 1093. **A centre for `quantile`'s level whose stored rows are in two places** (left out of 889 for its state; after 2.3.0). Each stored residual is moved by the fit's move at one place, the mean of the rows taken. After a lasting move of the features, or a run of far rows the fit follows, the rows stand in two: a prediction is over twice 2.2.0's distance from the true quantile in 7 of 27 cells at a half-life of 100 (worst 4.97) and 2 of 27 at 500, all at 0.1 and 0.9. It wants a second reading, `k` values a target. M.
- [ ] 1094. **A weight for `quantile`'s stored rows by what the slopes' steps leave unknown of them, that cannot empty the store** (889's first form, dropped: a run of wild rows emptied it; after 2.3.0). It is worth 8.4 to 3.8 of 2.2.0's distance on Cauchy tails at a half-life of 12 (loss 3.25 to 2.4), 2.2 to 1.9 on Student-t(2) there, and 1.0-1.6 after a wild run. The newest rows are never to be left to speak alone. M.
- [ ] 1104. **The far side of a break for `quantile`'s level** (given up by 889 to keep a false alarm from leaving one row; after 2.3.0, beside 1092). A won bet leaves the old rows the weight of the new, so at 0.9 a drop needs four or five wins: 0.94 of 2.2.0's distance in rows 100 to 500 with no half-life where an emptied store had 0.06. Tell a break from a false alarm by where the bet's rows lie in the old store. M. *After 1230*: a bet on three cells sees that drop, and the prediction is first back within one after about 75 rows; see what is left on rows 100 to 500. A win keeps the rows since its bet last began, those before the change among them; ageing to the rows since the wealth's last minimum was tried there and dropped.
- [ ] 1103. **`quantile`'s level served as far as it tells from none** (mixed where tried in 889; after 2.3.0). The fit alone is nearer the truth than fit and level at central levels on symmetric noise (0.88 for 0.91 of 2.2.0's distance on normal noise at the median, 0.93 for 1.04 on Student-t(2) at 0.9) and 13 to 25 times worse by loss at 0.02 and 0.99. S. The quiet rows of uneven noise are a case for it: where some rows' noise is a third of the average row's and targets are learned late, the level is mostly the noisy rows', and those rows' check loss at 0.9 is 29.8% over the truth's where 2.2.0's is 23.4%, 4 to 5% of its loss.
- [ ] 1084. **The split add for `quantile`'s two sketches** (left by 889). A residual within the rounding of a bucket's edge is counted in the next bucket, and the level or the scale moves by up to a bucket's width: at a target near -1e9, 10 of 400 streams, 0.025 of a standard error at worst. Split each row's weight over its two nearest buckets by its place, and take both allowances out of `test_a_quantile_absorbs_a_level_over_50_streams`: 128 units at `L = -1e9` with neither. State its cost a row; rule 5. S.
- [ ] 1085. **A bet for `quantile`'s level that is fair where rows are alike for longer than they wait** (left by 889; the wait itself was taken by 1230). The bet counts the rows in flight together by their design effect, read inside blocks. What a block shares with the next is not counted. With shocks that keep 0.72 from one run to the next, targets learned a run late, 59%, 69% and 55% of the rows' weight is held at 0.1, 0.5 and 0.9, and the prediction is 1.8, 1.45 and 2.0 times as far from the truth as the quantile of all the rows; with shocks new in each run it is 99% to 100% and as near (each row counted as one: 2% to 3%, 6 to 7 times). With no wait and noise that keeps 0.8 of the last value, a prediction is 1.2 to 5.5 times 2.2.0's distance from the long-run quantile, its check loss 0.1% to 1.9% lower. Find a bet that allows for it and answers a level shift as fast. M.
- [ ] 1231. **`embargo` and `label_clock` of `clock + delay` to the bit under a
      window** (found by the review of `outlier_threshold`'s late rows,
      2026-12-30). On a windowed `ewridge` and `lasso` the two differ by up to
      1e-12 of the value after a gap. The cause: a held row already
      `window_size` old when it is released is learned and then cut out under
      `embargo`, and never learned under `label_clock`. Skip it under
      `embargo` too, counted in `labels_outside_window`, if solves and saved
      states allow it. It moves last digits, and under `outlier_threshold` the
      ranges too, which such a row now teaches under `embargo` alone. The row's
      clock step, and a break that waits with it, must then reach the next row
      learned: mark the row `outside` at both release sites
      (`stream/label_delay.rs`, `stream/drain.rs`), and settle what a
      `drain_to` that leaves no row held does with the step. S to M.
- [ ] 1232. **`quantile`'s design effect read as the bet goes** (left by 1230). A bet keeps the `D` it began with, because read as it goes a level that has moved puts every row of a block on one side and `D` holds back the bet that should see it. After a jump the bets begun just after a win then run at a `D` from before. Read it live, with a win that keeps the rows of its own bet out of the sums. With it, a target with a share of its rows at one value: at 0.9 with 60% of the rows at one value and no half-life the check loss is 0.111% over the true quantile's for 2.3.0's 0.102%, at a half-life of 1,000 rows 0.257% for 0.257% (85%: 0.219% for 0.316%, and 0.375% for 0.282%), and 50 to 160 of 1,275 to 3,100 rows are held in three of the four. S to M.
- [ ] 1233. **What `quantile`'s two bets give up on a moving level** (left by 1230; accepted there, known-limit tests in `tests/test_quantile_dependent.py`). Percent of the check loss over the true quantile's, for 2.2.0 / 2.3.0 / 1230. (a) A fast drift toward the side most targets are on, no runs, at 0.9 and half-lives of 100 and 200: 8.6 / 14.0 / 14.4 and 7.9 / 10.5 / 11.1 at 0.35 of a deviation a half-life, 18.7 / 33.9 / 35.5 and 17.6 / 22.8 / 24.0 at 0.69; with an embargo of 10 up to 1.8 points over 2.3.0 there too. Two bets share one chance of a false win. (b) Drifts with errors in runs of ten and an embargo of 20, half-life 500: at one deviation a half-life the median costs 49 / 6.4 / 26 and the long side 26 / 12 / 22, at a quarter of one the long side 5.2 / 5.0 / 6.7 at 0.1 and 5.0 / 3.8 / 6.4 at 0.9. A run counts as one row. On the short side `D` reads 12.2 where the rows are alike at 5.4, since the variance it is over stands at `p0 (1 - p0)` while the share under the prediction has moved: try `max(p0 (1 - p0), c (1 - c))`, which brought that cell to 215 / 11.0 / 35.4. (c) A jump back to the level before, errors in runs of ten, an embargo of 10, the 200 rows after it: with no half-life 5 / 72 / 175 at 0.1, 24 to 31 / 55 to 63 / 225 to 244 at the median, 11 / 91 / 185 at 0.9; at a half-life of 1,000 rows 207 / 51 / 215 and 224 / 59 / 238 at the median. M.
- [ ] 1234. **A `quantile` fit with no half-life moves with the unit of the weights** (found in 1230's review; a fault, older than it). All weights 0.001 in place of 1 move a prediction by up to 0.10 on 2.2.0 and 0.19 on 2.3.0 and since. Weights of 3, and of any power of two, leave it. A weight's unit is nothing to a weighted quantile, so something compares a weight, or a sum of them, with a number of its own. Find it, and hold the fit to a change of unit in a test. S to M.
- [ ] 1086. **`quantile`'s heaviest weight is never forgotten without a half-life** (left by 889). The bet's stake is `v/max(top, v)`, `top` the heaviest weight taken, decayed as the rows are. With no half-life one row of weight 1,000 slows the bet a thousandfold for good. Try a scale that falls with that row's share of the store. S.
- [ ] 1087. **`quantile`'s row leverage from the fit's own factor** (left by 889). The share of a row its level takes reads the leverage feature by feature, from the Gram's diagonal, which is too low for correlated features: a row far out across their common direction is taken whole. The fit's factor gives it whole, for one solve a row. Measure the loss on correlated features and the cost. S.
- [ ] 1088. **`quantile`'s level after a constant feature moves for good** (left by 889). A feature that had not varied and changes value has no variance to judge the row by, so the level takes no row until the fit has it: about 500 rows on the review's `switch10` stream. Find when to take such a row and not one wild value. S.
- [ ] 1089. **Three failures of `quantile`'s fit under wild features** (found by 889; 2.2.0 has them). The slope is lost after a followed run of rows at 1e6; one row at 30 in a feature that had been still leaves predictions about 1,000 deviations off for 100 rows; a lasting shift of a feature by 100 or 1e6 under a half-life is followed badly. Streams `run20` (seed 4) and `const30` in `.claude/coord/task-889-level/r3/r1.py`. M.
- [ ] 1090. **`quantile` at 0.99 and a half-life of 6 rows** (left by 889). A settled row costs 27,978 instructions against 9,593 in 2.2.0 and 18,923 before 889 (4 features), where other settled forms cost 14 to 49% more than 2.2.0. Cause not looked at: profile both builds. S.
- [ ] 952. **`rls`'s `se_coef_hc0` should age as the fit does** (Fable's review of 923, 2026-12-24; left out of 923). Its bread and its meat are kept beside the model and decay by `λ^d` where the fit stops at `L`, so after a long gap the sandwich is that of a fit to the new rows alone, near singular at as many rows as unknowns. Five features, half-life 20, a gap of 20 half-lives, 400 streams, the reported error over the coefficients' true one (root mean squares; `.claude/coord/task-923/hc0.py`): 0.98 with one row learned since the gap, 15.5 with six, 2.4 with nine, 1.4 with 21; medians 0.45, 4.7, 1.8 and 1.3. Before 923 its worst was 8.6, with nine rows, and 4.2 with 21. The model has to hand its step's own decay to both sums (`crates/rheon-polars/src/stream/robust_se.rs`); look at `se_coef_hac` and at what else ages beside the fit (the residual variance under `se_coef`, 2.9 times too large on the first row). State the cost a row. Rule 5: a change of definition, its own exception. S to M.
- [ ] 953. **A 2.2.0 `rls` state's mean weight on load** (Fable's review of 923, 2026-12-24; left out of 923). Such a state holds no mean weight and reads 1, so at weights far from 1 the stop at `L` misjudges the rows held near the load: at `1e6` a gap in the first 20 half-lives or so still takes the fit (the worst row 288 to 1,200 noise variances), at `1e-6` one five rows after the load keeps 17.2 rows' weight against 2.75. Candidate, not built: the state holds `Σw` (`w_target`) and `Σw²` (`s2`), each decayed with its rows, and `Σw²/Σw` is the weight itself within a factor of 2 at equal weights, whatever their level (`w/(1 + λ)` on a settled even clock). Uneven weights put it higher, towards the heavy rows. To settle: the prior held in the factor was sized at a unit of 1 and has to stay as it is (`sized` apart from the mean), a state at weights of 1 has to go on to the bit, and whether the loader or the first step reads it. Rule 5: its own exception. S.
- [ ] 925. **`glm`'s exact proximal root on downward rows too** (Fable's review of 915, 2026-12-23). Under the log link a downward Fisher step is at most `w/(H + w)` a row, `H` the information held, so a level that falls is followed slowly: a Gamma at a half-life of 200 rows took 188 to 263 rows after a fall of `e^5` over a gap and 1,318 to 1,663 after `e^10`, about 1,600 and 3,000 with no gap, where a rise takes 2 to 10 over a gap. The row's proximal root, taken today on upward rows alone, would step as far as the row says. It moves every output of the log link, so it needs an oracle (the decayed batch fit's error on level shifts and on steady streams) before it lands. M.
- [ ] 926. **A negative binomial row far out takes the start's cap and not its root while its refit is pending** (Fable's review of 916, 2026-12-23). In `Glm::learn` the row's exact step is read only where the start's cap does not hold (`guard.filter(|_| !waiting)`), so until the refit commits a row far out moves `η` by the cap of 1, wherever its root lies. S.
- [ ] 927. **`glm`'s dispersion reads a row's `1 + h` before the row's decay, on every row** (Fable's review of 915, 2026-12-23). `h = W s²` is read at `G` as it stood after the last row, where the row's own predictive variance is at the aged `G`. 915 changed only whether Pearson's floor takes the first row after a gap that leaves less than one row (judged at the aged curvature, `φ_U s² <= λ/16`); that row's `1 + h`, in the deviance's sums and in the floor's, is still read before the decay, as every row's is. Read at the aged `G` the factor is right on every row, and every Gamma and Tweedie reading moves: it needs an oracle (coverage of `se_eta` on simulated streams with gaps of every length). M.
- [ ] 928. **`glm`'s outward step at a row scored at the clip** (Fable's review of 915, 2026-12-23). A long run of one class at a short half-life carries a binomial's intercept past the link's clip without bound: every row is scored at the clip, its gradient still points outward, and `G` decays beside it. At a half-life of 20 rows a logit target passes 30 after about 1,500 such rows and a Poisson of zeros after about 870. Nothing is served there and the fit comes back only as slowly as it went. A row whose `η` is already at the clip has nothing to say about how far past it the fit lies, so an outward step from it might be refused. It moves the fit of every such stream, so it needs an oracle (the decayed batch fit after the class returns, and separable data, whose estimate is at infinity). With it, a state of 2.2.0 that 915's rule on load does not start again: a Poisson, half-life 200, saved 600 rows after a gap of 20 half-lives, its fit near `e^155`, serves 528 far-off rows where 2.2.0 served none. S.
- [ ] 932. **`glm`'s Pearson floor judged at the aged curvature on every row** (Fable's review of 915, 2026-12-23). 915 asks `φ_U s² <= λ/16` of a row whose history is less than one row; every other row is still judged at the curvature before its decay, `φ_U s² <= 1/16`. A gap of 4 to 8 half-lives of 200 rows leaves more than one row, and there a Gamma whose level rose by `e^10` serves about 500 of the 3,000 rows after it, where the aged condition on every row serves 1,900 at 4 half-lives and 2,700 at 8 (means of 4 streams). On ordinary streams that condition moves `se_eta`: by up to 18% on 15% of a Gamma's rows at a half-life of 20, up to 1% on 0.2% of them at 200, and up to 44% on 5% of a Tweedie's at 20; at a half-life of 5 a Gamma serves 738 rows of 24,000 it did not and loses 343. So it needs an oracle first: the coverage of `se_eta` against the simulated truth, at half-lives of 5 to 2,000 and gaps of 1 to 10 half-lives. To be read with 927, which ages the same `s²` in `1 + h`. S.
- [ ] 933. **`glm`'s Pearson floor after a jump with no gap** (Fable's review of 915, 2026-12-23). The floor takes a row wherever the fit was precise at it, and a level that jumps under a precise fit gives it rows whose mean was wrong: their squared residuals read the jump and not the noise. On a jump of `e^10` with no gap, at a half-life of 200 rows, a Gamma serves 35 to 1,306 of the next 3,000 rows and a Tweedie 1,713 to 2,005 (8 streams each); of `e^5`, 2,506 to 2,849 and 2,952 to 2,990. The Gamma's served rows are within 1.96 standard errors on 99.8%, so its reading is far too wide. A robust estimate of the dispersion would bound one row's say (a bounded score of `r̃`, or a decayed median of the unit deviances), but the floor is also there to see one far target whose damage to the fit is real, and to be consistent where the family's shape is wrong (log-normal amounts fit as a Gamma). It needs a derivation that keeps both, and an oracle: the coverage of `se_eta` after level shifts, after single outliers and under a wrong family. M.
- [ ] 951. **`glm`'s exact step under Tweedie's power link** (left out of 916, 2026-12-24). An upward row takes the exact step of its own deviance under the log link; a Tweedie under a power link still takes the Fisher step. S.
- [ ] 960. **`glm` at a rare class serves little at a short half-life** (from 904's design, 2026-12-24; simulated). At a 1% rate and a half-life of 20 rows a binomial `glm` serves 2.8% of the rows, where `multinomial` under 904's gate would serve 97.8%. S.
- [ ] 964. **`dependence` under a clock window: `target_n_eff` counts rows that have left** (from the survivors' work, 2026-12-24). `measures=[mi]`, a window of 5 clock units, `bin_warm_rows=50`: three rows a unit apart, then one 100 later, read `n_eff` 0 and `target_n_eff` `[3.0, 1.5]` while the bins warm up. Rule 8 asks for the window's own weight in both. S. A second example: `window_size=5`, `bin_warm_rows=50`, rows of weight 1 at t = 1, 2, 3, 7, 8 report `n_eff` 1 and `target_n_eff` [3] at t = 7, 1 and [4] at t = 8 (`target_n_eff_into` reads `live_weights(None, ..)`, which trims by no stamp).
- [ ] 966. **`glm`'s exact step for the negative binomial under the identity link takes the worse of two minima** (from the survivors' work, 2026-12-24). At `alpha` past 1e16, or `alpha y` past 1e22, `y ln(y/mu) - (y + 1/alpha) ln(...)` cancels: alpha 1e18, eta 1, c 2e17, y 0.01 gives u = 0.7297 where 0.010551 is lower. No realistic `alpha` is near it. S.
- [ ] 969. **`EwCov::shrunk_into` with rows held** (from the survivors' work, 2026-12-24). It shrinks the model's own co-moments and takes the flushed copy's means and weights. No caller holds rows there today. S.
- [ ] 974. **`dynamic_factor`: one factorization for the series of one null history** (905's review, 2026-12-24; for speed, moves no bit). Each series keeps its own Gram `G_i` of the factors and factors it on every learned row. On a full panel all the `G_i`, `f̄_i` and `V_i` are equal to the bit, and series null on the same rows form such a class (measured, 12 series); `H_i` differs, and is read after. Factor and invert once a class. Measured on arm64, 100 series, order 1, instructions a row before and after 905: 5 factors 299,141 after, 6 factors 467,022 and 990,552, 8 factors 691,509 and 1,822,476. Keep the classes as an index a series, split where a row observes part of a class, never joined again; about 8 bytes a series, or none where they are found by comparing bits. S to M.
- [ ] 1205. **A two-stack window that never subtracts, for every model with a `Snapshots<S>` ring** (left out of 981; design chosen 2026-12-30): a front of suffix sums and a back sum, merged by the pooling identity, so a row that leaves takes its rounding with it, where today a far column's own variance is lost past about 1e8 spreads, for good without a half-life, and the fault also grows with the stream's length with no far value (a row-counting feature under a 200-row window at `half_life=inf` moves `ewridge`'s prediction by 1.2e-10 of the residual's sd at 20,000 rows and 1.5e-3 at 2,000,000, and it is withheld at 20,000,000; a held target gets slopes where the window's weight is a small share of the live weight). Measured in a kernel benchmark, it costs 1.4 to 1.6 times the accumulate-and-read part of a row, 0 to 1 snapshot more memory a model and group, and one slow row a window (18 us at k = 16 and 200 rows, 2 ms at k = 64 and 2,000). An old state's snapshots are each converted once at load by today's guarded subtraction, so the first read is the same bits and one window later nothing of the old sums is left, which needs a rule-5 exception from the user. L.
- [ ] 984. **`gmm` and `hmm` lose a component or state for good after one wild value** (975; in 2.2.0). Half-life 30, 1e6: adjusted Rand index 0.57 against 1.00 and 0.00 against 0.86. The captured component is never seeded again (reasoned). M.
- [ ] 985. **`sgd` under the sign-valued losses, a wild target in the first 24 rows or so** (975; in 2.2.0). Half-life 30, the fifth target 1e6 off: error 43,439 at rows 3,000 to 4,000 against 0.25. The starting mean takes the value whole and the steps are then bounded. With 906. S to M.
- [ ] 986. **`kalman` with a `coef_half_life` alone loses a slope for good after one wild feature** (975; in 2.2.0): 59,000 rows at 2.03 against 0.22. The scaler does not decay where the fit forgets; `standardize=False` or a half-life recovers. S to M.
- [ ] 987. **`bocpd`'s default prior after one wild value** (975; in 2.2.0). At 1e9 a shift of 3 sd 1,500 rows later is missed on 6 seeds of 6; `prior_level="fixed"` and `robust_beta` are immune. S.
- [ ] 988. **What lingers under a window without a half-life** (975; in 2.2.0). `r2`, `ic`, `autocorr` and `resid_quantiles` keep a wild value the window has dropped (`r2` 0.02 against 0.84 after 8,000 rows), where DIAGNOSTICS.md promises the window's memory. `dcc` withholds an untouched pair for over 15,000 rows, since its margins never decay: document or cure. S.
- [ ] 989. **`page_hinkley_wald_exponent` at a small `delta`** (from the survivors' work, 2026-12-24). The function whose root it seeks is a difference taken below its own rounding: the relative noise of the exponent is about 2e-17 / delta^2, so 2e-5 at `delta` 1e-6 and no digit near 1e-9, and a threshold is divided by it. A series for small arguments, against a high-precision value. S.
- [ ] 990. **`dist_fit`'s gamma on a lattice is inaccurate at its far ends** (from the survivors' work, 2026-12-24; check 2.2.0). (a) `gamma_positive_bin_gl` takes panels of 0.5 in ln z whatever the shape: (1000, 500, 2000) returns ln P = -0.148 where it is 0; reached by a bin wider than about twice the data's sd from a shape of a few hundred. (b) `left_bin_series` stops at 400 terms: (1e5, 100001) gives ln P = -0.922 where it is -0.690; reached where one bin covers the whole mass. (c) `GammaLattice::info` near a shape of 1 with a step far under the scale is up to 31% high. The scores are wrong with it: (1000, bin [900, 1900]) -1.19 and -1.25 for 0.059 and 0.062, (1e5, bin to 2e5) -174.8 for -252.1; and (d) at `zb = a + 1` the bin returns None and the row is not learned; and (e) `Fit2::learn`'s 64 iterations end short after one far row: normal lattice, y = 8 from (1, 0.5) at equal weights, 0.004 off in both parameters. In 2.2.0 too. S to M.
- [ ] 991. **`marginal`'s `bin_budget` is not applied to the learned histogram under `bin_warm_span`** (from the survivors' work, 2026-12-24; check 2.2.0). 16 bins, 10,000 features, 60 targets: refused at 368 MiB under `warm_rows`, accepted under a warm clock, though the size is fixed by the spec. Refuse it when the spec is read. S.
- [ ] 992. **`student_t_sf`'s comment claims more than its expansion gives** (from the survivors' work, 2026-12-24). From df = 5e5 it says under 5e-13 relative at |t| <= 10; against mpmath, t = 10 at df = 5e5 is 2.0e-11 low, 1.3e-12 at 1e6. Raise the switch, add the fourth term, or state the bound. S.
- [ ] 993. **Dead code in `dependence`** (from the survivors' work, 2026-12-24): in `read_into_with_scratch` `skip` is always 0, so the reads past skipped rows (`read_pair_from_bin_ring`, `_value_ring`, `kendall_slice`) and `freeze_mi`'s replay without a window are never reached. Remove them with their entries in the equivalents list. S.
- [ ] 995. **A windowed `ewridge`'s notices after a gap, and a gate read from the last step** (from the review of 978, 2026-12-24). (a) Half-life 12, `window_size` 10, a gap of 13 and `min_weight=2.5`: "min_weight has not been met" is raised two rows after the gap, and the floor is met two rows later; decide whether a refilling window should notify (`coord/fable-968-review/dbg3.py`). (b) A label too late for the window leaves `step.n_eff`, `target_n_eff` and `withheld` from the last step in `run_instance`; benign today because the row's `d_clock` is 0. Fill them from the model. S.
- [ ] 996. **`deco`'s `level_of` bisects at an exact root** (from the survivors' work, 2026-12-24): the bracket test is strict, so f = 0 takes a bisection where Newton's step is the root. With `>=` 1,414 solves took 23,173 evaluations against 53,221 and moved by at most 2.1e-15 (its tolerance is 1e-15). A speed change: judge it by the three steps. S.
- [ ] 997. **A null in one target of `rls` or `krls` starves the others** (ARC-07 of the review of 2026-12-23, rerun 2026-12-24; in 2.2.0 too). One factor (`rls`'s `R`, `krls`'s dictionary and its factor) serves every target, so a row with any target null is learned by none. Error of `pred_y` against the true mean, 12,000 rows, 4 features, unit noise, no decay, rows from 2,000 on, two seeds: `rls` alone 0.018 and 0.038, beside a target seen on 1 row in 25 0.173 and 0.220, on 1 in 4 0.065 and 0.056; beside a target that starts at row 6,000 no row before it is served (5,500 alone). `ewridge` keeps a Gram for each null pattern and reads as alone in every case. No cure fits the present state. Sharing the factor and keeping each target's own cross-moments, rescaled, takes the sparse target from 0.150 to 0.542 (1.998 at a target level of 10); filling the null with the model's own prediction takes it to 1.959. The cure is `ewridge`'s: a factor for each null pattern, copied at the first parting, so a stream with none pays nothing. A pattern costs `rls` 8(k+1)(k+2)/2 bytes, 10.6 KB at 50 features, and `krls` about 100 KB, and a row about the time of a second spec (`rls` at 50 features 1.2 us to about 2.2). It changes the saved layout and moves 2.2.0's numbers wherever targets are null on different rows. One spec a target gives the same fit today. To the user after 2.3.0: build it, or say so at the run when targets part. L.
- [ ] 1001. **`window_rows` under `label_clock` holds the last N rows learned, not the N newest by their clock** (from 909's review, 2026-12-24; in 2.2.0 too). The time rules place a row in a window by its own `p` whatever order the labels come in; a window counted in rows is not named there. Decide which rows it should hold, from first principles, then state it in the rules and the guide, or cure it. S to M.
- [ ] 1007. **`deco`'s `level_of` stops too early near a correlation of 1** (from the reading of the survivors' lists, 2026-12-24; not run against the crate). The tolerance is absolute in the correlation, where the log determinant reads one minus it: 1.57e-12 for 1.17e-11. Stop on the relative size of that difference. With 996. S.
- [ ] 1009. **The negative binomial's prox can return the higher of two minima at huge counts** (from the reading of the survivors' lists, 2026-12-24; not run against the crate). `prox_unit_deviance` cancels once `alpha * y` passes 1e14, so `pick_global_min` compares rounding: 98 of 296 cases with two minima above it, none of 223 below. At alpha 1, eta 1.771944439620899e17, c 3.5495791462576224e33, y 4537487280691419 it returns 6.68e15 where the minimum is 1.55e17. S.
- [ ] 1012. **`holt`'s seasonal weights: a phase's own rate of rows** (left out of the change to its start weights, 2026-12-24). A phase takes its first weight from the level's pooled rate, which costs up to 1.15 times the forecast's error in phases with ten times or a tenth of the average rows, until the seasonal half-life forgets it. A weight a phase learns by itself (`A / u`) needs one more array, `m` doubles a target, and is worse in the ordinary cases: 1.44 against 1.18 at several rows a bucket, 2.01 against 1.35 at lognormal weights (numpy simulations, 400 series). Find a form that has both, within the state held today. S to M.
- [ ] 1014. **`solve_ridge_qp` answers `MaxIter`, not `Failed`, on an unbounded problem** (from 967's review, 2026-12-24). H = 1.5378838538454358 times ones(2, 2), rhs [-2.178007712356595, -2.175831880476119], coef_min [-inf, -0.1], coef_max [0.1, inf], coef_sum -0.5, no ridge: `MaxIter` at [-0.4, -0.1]. It takes identical columns whose moments differ by 1e-3, which no data gives; 8 of 120,000 such problems ran all 200 iterations. The point is served and counted as a failure. XS.
- [ ] 1015. **`dist_fit`'s log probability of a wide interval far in a tail is off by nats** (from the review of the survivors' tests, 2026-12-24; in 2.2.0 too). `interval_log_prob` puts one 8-point panel on the whole interval, and past `Phi`'s underflow the density falls through it by many orders: [38, 80] reads about -754.2 where it is -726.557. `normal_interval_ll_score`'s panels of width 2 miss 1.7 nats on [100, 116], 15 on [-501.9, -500], 35 on [1000, 1002] and 0.16 on [38, 40]. It is the score of a row under a `resolution`, dozens of standard deviations out. Put the panels at the near end, or take the closed form (`ln phi` and the difference of the two Mills' ratios). With 990. The tests `a_wide_deep_tail_bin_has_a_finite_log_probability` and `a_wide_bin_far_out_is_read_at_its_near_end` hold today's error, and `dist_fit/lattice/mutant_tests.rs` allows 40 below on [1000, 1002]: tighten them. S.
- [ ] 1020. **`glm`'s adaptive installation passes on a row count** (from the review of the survivors' tests, 2026-12-24). `glm/refit.rs` installs the batch fit whatever its rows' leverages while `n_rows <= 2 * k`, and only past it asks that the rows of low leverage hold half the fit. A row count is not a condition (CLAUDE.md, *No row counts*): find what the bypass is for, and state it as one on the leverages or on the fit's own information, or show that the leverage test is vacuous there. Compare the same gate in the other models with an adaptive refit. A test in `glm/survivor_tests.rs` pins today's form. S.
- [ ] 1021. **`ew_class`'s factors, kept over rows that teach nothing** (left out of 908's CLS-02 for its cost, 2026-12-24). The predictive densities factorize every class's matrix at every row: 1.9 times 2.2.0's time a row under `full` at 20 features, 4.4 times at 50 or on a stream mostly without labels (arm64, wall time; 97.3 against 37.0 million instructions in the budgeted case). No exact update of the factors exists, since every class's prior moves with the pooled matrix. On a row of weight 0, and on an unlabelled row without decay, nothing moves and the factors could be kept: they are derived, not saved, so a loaded model must form the same bits, which is why it was left. The bound: `ew_class.full`'s budget before the change. S to M.
- [ ] 1022. **`dist_fit`'s four-parameter row recursion amplifies last-bit changes of its input** (seen in the survivors' work, 2026-12-24; not investigated). With every value one ulp up, theta moves by more than 1e-3 standard errors on 11 of 68 streams of 1,500 rows, by a median of 1.2 on the worst (NIG, resolution 0.25, lognormal data), and whether a skewed t at a resolution of 1e-7 is identified at rows 325 to 375 turns on one ulp. A move of a standard error from a last bit says the fit there is not determined and is served as if it were, or that a branch is taken at the rounding. Measure the served outputs (quantiles, log score, PIT) and not theta, on both platforms; find the branch or the flat direction; withhold by a condition where the fit is not determined. M.
- [ ] 1023. **`multinomial` and `ordinal` serve reads at twice the gate's limit where a rare class's true probability is near a quarter** (from 904's review, 2026-12-24; documented). Half-life 100, 2 / 5 / 10 features: 30% / 27% / 19% of reads at 0.20 / 0.23 / 0.27 nats against 0.125; `ordinal` at two classes 44% to 48% at 0.27 to 0.31. In `multinomial` most of it is the information banked at the fit before each row: read at the served fit, 31.4% at 0.198 becomes 24.8% at 0.142 (2 features), 0.307 becomes 0.169 (10). `ordinal`'s cause is not found (51.8% at 0.292 to 35.8% at 0.278). The one constant-free condition tried, level information at most `n_c (1 - n_c / W)`, also withholds good rows (92.7% to 84.0% of the stream's at 5 features). Find a recursion that corrects the banked information, within the row's cost. M.
- [ ] 1025. **`fm` learns far values that recur among ordinary rows** (from 983's last review, 2026-12-24; documented). A run of far rows teaches nothing, but single ones among ordinary rows are learned, since a rare category looks the same. Rms over clean in blocks of 10 half-lives after the last: 20 feature values 1e6 off at half-life 30: 3, 96, 22, 1; 5 at 100 sd with no decay: 20 to 36 for good. Mostly no worse than before 983. Find a condition that tells the two apart, or show that none can; beside 976. M.
- [ ] 1042. **`holt`'s trend after a very long gap** (from the last review of 908, 2026-12-24). Past about 300 trend half-lives of gap, with a trend that drifts through it, the new form is worse than 2.2.0 from the 51st forecast on: 1.4 times its error after 1,000, 2.4 after 3,000, 4.1 after 10,000, about as the square root of the gap; the exact filter stays at 0.2. The cap bounds how long the gap's slope is held, not how wrong it is. Learn the trend again after such a gap with the gains of a stream's start, judged against the exact filter and on clocks whose long steps recur. After 2.3.0. M.
- [ ] 1046. **`Sandwich::wald` gives a statistic for a singular block** (from the reading of the survivors' tests, 2026-12-24). Its doc promises `None` where the picked block does not factorize, but a singular block often factorizes by rounding: one coefficient picked twice, 49 random values in 100, and at unequal distances the statistic was then 1e13 to 1e17. A direct caller reaches it; no model is known to. `positive_definite`'s relative pivot rule is the likely cure. Not before 2.3.0 unless a model reaches it.
- [ ] 1051. **`ewridge`'s evidence fit is withheld at large units where the same rows in small units have one** (from the
  second reading of `mackay_fixed_point`'s tests, 2026-12-24; 2.2.0 to be checked). With `evidence=True,
  standardize=False` and a weak signal, `lambda` grows by a factor each pass and `lambda / alpha` overflows, so the
  fixed point returns `None`: at 100 rows and a correlation of 0.05, x near 1e60 and y near 1e90 give no fit, where
  units of 1 converge to a slope of 0. A ratio of `+inf` with `lambda` finite and `alpha` above 0 is the limit `c = 0`,
  `gamma = 0`: return that fit; a NaN or negative ratio stays `None`. Low: the units are extreme.
- [ ] 1061. **`ew_class` with `diag` covariance withholds after 540 half-lives without a label** (left by 1040, 2026-12-24): `EwCovDiag` keeps no scale of its squared weights, so the cure needs state. After 2.3.0. S.
- [ ] 1063. **`dcc`'s fit on the ridge `a = g = 0` reads the score of `a` at one `b`** (from 1031's review, 2026-12-24). Every `b` is the same model there, but the score of `a` depends on it, so a fit can end on the ridge where another `b` would rise. A start comes late, none is wrong. After 2.3.0. S.
- [ ] 1067. **What a bounded `ewridge` solve pays to know where to start** (left out of 1019 for its cost, 2026-12-24). The elimination that decides it is still run with a ridge above 0 and under 1.3e-5 of a feature's variance, and with any ridge under a window: 12 to 29% of a warm solve at 3 to 20 features, 23 to 123% at 50 (one target, release, x86-64), and of a whole row on arm64 up to 26% and 43%. The bound is 2.2.0's time. Not tried: the diagonal of the unbounded solve's factor. S.
- [ ] 1069. **`krls`'s `scale_precision` on skewed or persistent rows** (the same review): asked 0.25, the frozen scale's error is 0.29 on lognormal rows and 0.39 on AR(1) rows at 0.9. After 2.3.0. S.
- [ ] 1072. **`holt`'s `read_young_start` reads the clock as 0 at a trend half-life near 1e18 steps** (batch BP; by reading), on states saved before schema 76 with the heuristic start only; `-exp_m1` keeps it. After 2.3.0. XS.
- [ ] 1078. **`Fm::coefficients` leaves the intercept about the features' means where its shift overflows** (batch BO; by reading). Two features constant for some 1,060 half-lives have spreads near 1e-159 and weights near 1e155. Withhold the row. After 2.3.0. XS.
- [ ] 1081. **`hmm`'s transition counts from the read's own posterior**, `post_l p_k Π_kl / p̃_l`: exact where the best-fitting state in reach has a chance under 1e-316 (`coord/fable-1057-review`). Every count moves by last bits. After 2.3.0. S.
- [ ] 1082. **Read before the window's cut on a step with no stamp** (found by fix-holt with 1075; no bank meets either). `Step::target_n_eff` in `lasso`, `ew_class`, `ewridge`, `ar`, `vector_ar` and `spectral`, and `predict_reported` with it, reads a target's weight before the step's own cut: 19 for the rows' 18. `predict_reported` fills `Step::target_kish` from the uncut model too, in `lasso`, `ew_cov`, `ew_class` and `marginal`; `same_bits` in `tests/model_contract/unusable_values.rs` does not compare that field, so no contract test sees it. `vector_ar`'s withheld reason is read before the solve the row brings due, so a served row is named NotIdentified. After 2.3.0. S.
- [ ] 1083. **A `kalman` row whose posterior has two minima** (left by 1028 to 1030; 2.2.0 does the same): Tweedie of power above 2 under the log link, the Gaussian under the log and the logit. The step ends at the one downhill of the prior, which need not be the lower, and the cosmetic stop's decrement is as small at the maximum between them. After 2.3.0. S.
- [ ] 1095. **`dynamic_factor`'s `weight_sum` after a gap on trial** (from 961's review): where the evidence reaches its level after a long gap in the trial, and the refit of the buffer fails, the fit on trial starts the model. Its statistics stopped their decay at the floor (`step_decay`), where the clock's weights took it whole, so `weight_sum` reads below the weight of the rows the fit is read from until new rows outweigh them (rule 8). A corner; XS.
- [ ] 1098. **`glm`'s proximal deviance loses digits at magnitudes no target has** (batch DM): a subnormal `y / mu` (alpha 1e25, y 1e-15, mu 1e307), and `alpha y` past the doubles with `alpha mu` past them. After 2.3.0. XS.
- [ ] 1099. **`ordinal`'s batch fit never converges at a tiny ridge beside a class no row has taken** (from 1080's review). The gap coordinates leave a pivot of about `1.3e-6 ridge / rows` of its diagonal against a floor of 1e-12: refused at a ridge of 1e-10 from 256 rows. The default is 1. After 2.3.0. S.
- [ ] 1100. **Under the cloglog `ordinal`'s own risk withholds most rows beside an untaken top class** (same review) from a ridge of 1e-2 down: safe, and more than it need. A design task with a simulation. After 2.3.0. S.
- [ ] 1101. **What `solve_qp` still leaves** (1070's review): `Converged` on an unbounded problem where cancellation makes the gradient's terms 1e5 larger, open boxes only; 49 of 3.2 million uneven problems cut off; an optimum of a few least doubles missed in 8%. After 2.3.0. S.
- [ ] 1102. **`glm`'s outlier check watches the first of two rows tied on Cook's distance** (batch DR), though deleting one moves the fit by 0.12 and the other by 16.4. Should a tie take the larger move? After 2.3.0. XS.
- [ ] 1106. **Far ends found by the survivors' readings**: `glm`'s bisection gives no root past a Tweedie power of about 340 (batch DL); a tree's `has_shape` overflows on a damaged file's `i32::MIN` link in a debug build (DF); `dynamic_factor`'s `Stats::decay` and `Start::push` square a decay as 1073's did, and underflow (961). After 2.3.0. S.
- [ ] 1109. **`rls`'s re-size may be lost at the least `delta`** (from batch DE, 2026-12-25). `Rls::resize` is passed `(delta * t) * (m - sized)`: at a `delta` near the smallest double the first product is 0 while the whole is a double, and a re-size that is due does nothing. XS, after 2.3.0.
- [ ] 1111. **What `pca`'s gap test leaves** (from 907, 2026-12-25). (a) A far row whose own variance falls slowly past a factor's still has its direction written: a row 100 times the others at row 1,000, factors 8 and 4, 6 columns, in 11 of 12 seeds without decay (850 to 2,350 of the next 5,000 rows; 2.2.0: 11 of 12, 125 to 3,580) and in 7 of 12 at a half-life of 250 (66 to 543; 2.2.0: 8). The factor that took its slot then holds the far row's moment and can stay withheld long after: 6, 3, 3 over 50 columns, t(5), no decay, seed 0, a first direction 7 degrees from the truth at row 7,980 written on none of the 7,500 rows past 500 (2.2.0: 90%), its moment 29.5 times the rows' own. One cause: the carry `sqrt(F_j) <- sum (e_j' . e_i)^2 sqrt(F_i)` adds the squares of the mixing coefficients where the rows' moments add the coefficients, so a turn made in many small steps changes the directions' places and not the moments'. Keep a `q x q` root of the fourth moments, turned with the directions so the turns compose as rotations (`8 q^2` bytes a group, a layout change); it also gives the pair's cross moment `E[p_l^2 p_m^2]` in place of the elliptical identity, which reads `V` up to 1.5 times low on other laws. (b) Wide heavy-tailed panels have no first direction to write under a short decay (200 columns, one factor of variance 6, t(5), half-life 250: under 1% of rows): an estimate of bounded influence, a weight on `|d|^2 / tr`, as an option of the model. (c) One far row withholds every direction for twice as many half-lives as its variance lasts, 33 at 1e4 times the others; (b) would cure it. (d) A close pair flickers at the threshold (8, 6.5, 3 on normal rows, half-life 250: 39% of rows): serve a direction by the angle its error gives it, against a tolerance the user sets. (e) Without decay the truncated SVD reads the last kept neighbour's variance low, so a tie with it is written: 6, 3, 3 over unit noise, two components, 8 seeds of 8,000 rows, the tied direction on 9.4% of normal rows at 50 columns and 5.4% at 20, on 29% and 18% of t(5) rows, in three seeds of 8 at 59 to 100% (2.2.0: 9.5%, 5.5%, 61%, 22%); at a half-life of 250, 0.5 to 2.3%. (f) `T` measures the error of the gap and not of the direction, so sound directions are withheld where a factor's own draws are heavy-tailed: a sign statistic, the decayed share of rows with `p_l^2 > p_m^2` (`q - 1` doubles), is `(2/pi) atan(sqrt(l/m))` for an elliptical law whatever its tails, and each row counts once (derived, not measured). L, in parts; (a) first.
- [ ] 1125. **`pca`'s gap statistic as an output field, and a setting for its level** (the review of 907, 2026-12-25). The gap test withholds sound first directions on heavy tails. Two factors over 50 columns, t(4), 8 seeds of 8,000 rows, the share of the withheld first-factor rows past 500 whose direction is within 20 degrees of the truth: 70% at a half-life of 250 (8% of rows withheld) and 80% at 60 (41% withheld) with one draw a row; 98% at 60 (18% withheld) where each column has its own tails. With one factor of 6 over 199 unit columns at 250 it is 3% at t(5) and none at t(4), so no default level suits both. `N g^2 / V` is computed on every row: emit each component's least over its two neighbours, and let a user set the level that 9.21 holds now. A lower level trades false ties for served rows one for one (at 5.99 the second factor is served on 65% of rows from 51%, and a tie on 6.1% from 0.0%). The names, and whether a component below the default level is marked, are the user's. After 2.3.0. S.
- [ ] 1117. **`expectile` moves with the target's level by more than rounding** (the unit sweep's reading, 2026-12-25). A target lifted by about `2^10` of its deviations moves some fields by up to 9e-9 of their range on a few streams of 40, past the 1.2e-10 the sweep allows, at one row each. Find the cause: a convergence stop that reads the level, or a branch at the rounding. S, after 2.3.0.
- [ ] 1120. **The incomplete beta function is wrong at enormous shapes** (the review of 955, 2026-12-25; in 2.2.0 too). `student_t_sf` at `t > 10` gives 0.5 from `df = 1e20`, is off by 0.8% at 1e16 and 8e-7 at 1e12: `x = df/(df + t^2)` rounds to 1 and the side is chosen by rounding. `betainc(a, a, 1/2)` is 0.5045 at 1e14: the fraction stops at its cap and says nothing. A `df` is a weight sum, so weights in tiny units reach it. The normal tail with its `1/df` terms from `df = 5e5` at every `t`; the side read from `y` where `x` is near 1; the cap reported. After 2.3.0. S.
- [ ] 1121. **`either_side_of_0`'s two sentences disagree** (the reading of batch DV, 2026-12-25). `quantile`'s served level: one far row of a thousandth of the others' weight moves half of ten tied rows' weight across 0, by the definition's "or of all there is", while the doc says a row long forgotten does not set how far a value is spread. Settle which is meant, then a test. After 2.3.0. XS.
- [ ] 1122. **`sgt_classifier` with three or more classes: a need that counts what the other trees move** (1076's review, 2026-12-25). Where a step by the mean Hessian could raise the loss it goes by `2q`, `q` the rows' mean of `b` (the bound's curvature; `h` for a step away from a margin of 0), since the trees step together. `2q` is the least of the worst case (two classes in play, `p = (1/2, 1/2, 0)`), and it leaves a certain leaf of two even classes at 1e-16 of excess loss after 60 attempts at `lambda_value` 0 where `2q - h` is at 3e-3. It costs elsewhere: `2q - h` is ahead at five classes in 5 cells of 6, by 0.0025 to 0.0076 of log-loss (at most 6.6%), the rule before 1076 by 0.0006 to 0.0016 at the default, and a first step from an even start is about half as long at `lambda_value <= 0.02`. Find a need between `b/2` and `b` that reads what the other trees move, and wins the five-class loss back without losing the bound. After 2.3.0. S.
- [ ] 1123. **`sgt_classifier` under a softmax: bins that outlasted a long step** (1076's review, 2026-12-25; by reading, how often it bites is not measured). A cut's sides are read from bins whose gradients a step moved to first order (`g += v h`, `h` next to 0 for a certain row) and whose `up` and `down` are of the score the rows came at. After a leaf has gone from a margin of 12 to 1, a side of 80/20 steps about five times too far; its children then correct on their own rows. The bins before 1076 had the same. Start a leaf's bins again when its travel since they were filled moves what the rows ask, by a condition on `c` at the two scores, not by a count. After 2.3.0. S.
- [ ] 1124. **`dist_fit`'s `gamma` under a `resolution`: skip the bins far under the law** (left out of 1057 for its cost's sake, 2026-12-25). At a level of 50 spreads a row went from 75 to 90 microseconds; at a mean of 50 and a spread of 1 the sum over the first 81 bins takes 116 panels where 2.2.0 took 83, the extra ones in empty lower-tail bins `k=1..15`. Arm64 `sample` CPU profiling (`prof_220` vs `prof_wave`, `29.41 -> 32.97 µs/row`, `+12.1%`; Python 5-round ABBA `27,990 -> 31,951 ns/row`, `+14.2%`) confirmed `gamma_positive_bin_gl` inside `GammaLattice::info` jumped `30.5% -> 40.1%` (`libm::exp` `28.0% -> 36.4%`) on those bins. Skipping them ends "the former sum to the bit", so it is a change of its own under rule 5. After 2.3.0. XS.
- [ ] 1128. **`glm`'s re-solve at a moved penalty that has no factor leaves the row's change of penalty out for good** (1115's reading, 2026-12-25; in 2.2.0 too). Where `rescale`'s matrix `λG + P' + H` has no factor (`glm.rs`, counted in `solve_failures`), the fit stays, the row's step is taken from it at `P'`, and `Λ(P' − P)β` is in no later re-solve, which starts from the penalty the state then holds: the pull to the fit before that the inverse and power links take on every row. By a model of the recursion (Poisson, 3 features, `R = 1`, 20 streams) one such row moves the fit by a median 3.5e-3 of a standard error at row 20, 2e-4 at row 200 where a feature goes to 3 times its size, 1e-5 at row 1,000, fading with the half-life. Not measured: how often the factor fails, and the fit where it does. Count the failures on the oracle streams first; a cure keeps the penalty the fit was last solved at, a saved field. After 2.3.0. XS.
- [ ] 1107. **`rls` and undecayed `krls` start again on fits their factor still reads** (from 1039's second review, 2026-12-25). `own_size::hidden` restarts where a row's prior is under the worst-case rounding of the rows' folds, `held / rows <= 4u rows sized`. Wanted: a pivot against the rounding of the prior as it stood when the rows were folded, typical and not worst case, with the prior's share under a decay. The pivot test alone is no answer: features collinear to 1%, 40 rows at 1e-15, gave 6.9 times the targets' spread in 1 stream of 12. The coefficients' error under it (three, one target; the median of 12 streams, 8 under a decay) where today's line restarts: 40 rows at 1e-14 0.016, at 1e-15 0.18; 1,000 at 3e-13 7.3e-4, at 1e-14 0.022, at 1e-15 0.23; 1,000 under a half-life of 200 at 3e-14 2.2e-4, of 20 at 1e-18 3.4e-12; 100,000 with scales 300 and 0.03 at 1e-13 1e-4 of the spread. Kept by both: 40 at 3e-14 5.7e-3; 1,000 at 1e-12 8.2e-5. Restarted by both: 1e-16 and under. After 2.3.0. S.
- [ ] 1132. **`dist_fit`'s gamma misreads a wide bin deep in the upper tail** (from the reading of batch EY, 2026-12-25; in 2.2.0 too). `gamma_positive_bin_gl` lays its panels by the bin's width and the law's spread, not by the slope `z - a` of the log density, so at shape 1 a bin from 50 to 80 scales has a scale score 8.4e-4 off of 50, one from 100 to 150 is 0.05 off of 100, and past 745 scales `ln P` is wrong too (2.4 at 700 to 1,000). It takes a lattice step of tens of scales and a row that far out; the information does not move. To try: cut the bin by `bulk_within` wherever that is narrower than the bin, and count panels by the slope too. Moves outputs. After 2.3.0. S.
- [ ] 1134. **`sarima`'s start does not converge where a constant's coefficient is far under 1** (1108's review, 2026-12-25; in 2.2.0 for a constant with a spread of exactly 0, every constant since 1108). Level 0.5, sigma 1: a constant from `2^28` to `2^31` (to `2^27` and `2^33` at another seed), or a constant of 1 beside a target scaled by `2^-29` or `2^-30`, reads `not_converged` to row 6,000; scaling both opens at 2,775. `curvature` steps by `1e-5 max(|theta|, 1e-2 unit)`, 200 times the coefficient at a unit of 1. Give a constant the unit a varying regressor has, `sd_w` over its root mean square. It moves the bits of every start with a constant feature, an intercept of 1 among them: check the fixtures that start after their load. S.
- [ ] 1130. **`glm` past a shift of 100 deviations** (seen by 1017, 2026-12-25; after 2.3.0). A lasting shift of 10,000 in one feature, half-life 500, the feature's slope small enough that the mean stays in range: the Poisson fit's largest error on the link's scale is 28, at the default cadence and at 2, 10 and 50 rows a solve, and it comes back by a few hundred rows on; the gamma's predictions are null on 64% to 78% of the rows after. It is at every cadence, so not 1017's fault, and nobody has looked at it: whether the null is the gate's or the fit's, and whether the error is the clip's (`max_step`, the link's bounds) or a wrong fit. S.
- [ ] 1131. **A `quantile` step held to its target carries no level** (from 1017's review; after 2.3.0). After a lasting shift the fit lands among the rows' targets and reaches a tail quantile at the memory's pace: 2.2.0 solved on every row serves the 0.99 quantile 0.58 low over the first 20 rows, 0.15 over rows 50 to 100, level by 200 to 400 (60 streams, half-life 500, a shift of 100 deviations at row 1,500, the noise's deviation 0.5). Try a bound that keeps the ratio of the two sides' steps, `tau` to `1 - tau`; measure against the true quantile and against a solve on every row. S.
- [ ] 1136. **The row after a feature first moves is predicted from one row's slope** (906's review, 2026-12-25; `ewridge` in 2.2.0, and `rls` without a prior). A feature held for 200 rows and then moving, 400 streams: that row is 10.3 noise deviations off rms (50 at the 99th percentile, 125 at worst), the next 1.4, the third 0.83, the tenth 0.34. The row's own leverage is above 1 in 55% of the streams on that row and in 30% on the next; rows with a leverage of at most 1 read 0.49. Withhold, or bound, a row whose leverage says the fit does not reach it, by that condition and not by a count of rows. Beside 1129, the same data on `quantile`. After 2.3.0. S to M.
- [ ] 1138. **`hmm`'s transition counts lose a row of small weight beside a small chance** (the review of 1059, 2026-12-25; in every release). `*a += weight * j / z` forms `weight * j` first: under about 2e-292 the row is lost, as at a weight of 1e-50 whose best state in reach has a chance of 1e-282. At weights of 1 none of 45,966 random rows was off by 1e-9. `weight * (j / z)` keeps it and moves the last bit of weighted streams, so it wants its own `Moves:`. After 2.3.0. S.
- [ ] 1139. **`hmm`'s default start depends on the features' units** (the review of 906's `hmm` part, 2026-12-25). `init_metric="spread"` cures it and is clearly worse on 21 of 82 simulated families (several noise features in one unit, a rare regime, a 0/1 feature), so the default stays `"raw"`. A start emulated there, not built: take as candidates the partition under the spread and the partition by each feature alone, and keep the one whose mixture gives the warm rows the highest likelihood; against 2.2.0 it is clearly better in 29 families and worse in 13. It still loses on a 0/1 feature, a far value in a quiet feature and at low separation. Build and judge on the same families; it would move the default once. After 2.3.0. M.
- [ ] 1140. **`hmm`'s filter at a feature constant but for rounding** (the same review; in 2.2.0 too). A feature at 100 +- 1.4e-14 takes the accuracy from 0.97 to 0.52 though the start is right: the variance read is a rounding of the level. A rounding's variance should count as none. After 2.3.0. S.
- [ ] 1142. **`sarima`: a gate that reads the row's own leverage** (review of 1133, 2026-12-25). The start holds each coefficient against a move of its feature by its own size, so a feature far from 0 beside a constant opens late or never (5 deviations off: row 1,065; 29: never) though the predictions do not depend on the shift. The standard error of the row's own prediction, read each row as `ewridge`'s `max_error_inflation` is, would withhold only the rows that leave what was learned. After 2.3.0. M.
- [ ] 1112. **A cheaper test of a feature that never moves, in `rls` without a prior** (taken on with 906, 2026-12-25). `rls/absent.rs` tests each rotated entry against its column's rounding, and for a column with no pivot that is the exact test on every row: a pass over the column, `O(k)`, and the rotations left and entered again. Measured by Callgrind on the step alone, x86-64, half-life 1,000, against 2.2.0's `delta = 1`: +30%, +21% and +9% at 2, 5 and 20 features, where the same fit with every feature moving costs +5.6%, +3.7% and +1.1%. The bound is 1% a row. Look for a column norm carried from row to row while a pivot is absent, or a test that spares the re-entry; it must decide the same, to the bit, in a model just loaded. S.
- [ ] 1113. **`ewm_profile`'s quantile about each bin's first value by default, in a bounded state** (from 906, SKT-02, 2026-12-25). At `center = 0.0` a bin's quantile is within 0.78% of the values' level, so a profile of 0.2 at a level of 100 comes out flat; `center="first"` cures it and is an option in 2.3.0, not the default, because its state grows. A sketch holds 512 bytes for each power of two its distances span on each side, and distances from a value among the data span about `log2(rows) + 2` of them. Bytes a group for 24 bins, against the operator's default cap of 262,144, past which a row is refused: at 0.0, 13,824 at any length; with `"first"`, 172,032, 233,472, 294,400 and 372,224 at 20, 100, 500 and 2,000 days of 96 rows (100 + 0.2 sin + 0.05 e), 199,680 to 394,240 on lognormal delays (97,792 to 152,064 at 0.0), 134,656 to 174,080 on prices in ticks of 0.01 at 100. So as the default it would stop a pipeline of 24 hourly bins after some 60 to 125 days. Fold the octaves nearest the anchor, those under 2^-8 of the farthest, into the zero bucket: a bin is then at most about 9 KB, and the error added is under half the bucket's own. Derive it for the windowed front, whose rows leave (the farthest octave can empty, and what was folded cannot be parted again), hold it to the exact weighted quantile, then make `"first"` the default behind a pin for saved states. M.
- [ ] 1144. **A `quantile` state a still feature has already thrown stays thrown, and a refit's final rebuild still fills zero-variance cross-moments** (from 1129's review, 2026-12-25; after 2.3.0). A file saved once the feature that stood still has its first sliver of variance in the band goes on as 2.2.0 leaves it: at the 0.9 quantile and a half-life of 500, saved 500 rows after an indicator of effect 5 turned on, 136 off at worst on the build (12 streams) and 176 in the review's port, 50 off a thousand rows on. The same fault stands behind a slope whose variance the ridge has come to outweigh. In addition, a refit's final rebuild (`replay_rows`) still adds unbounded nudges into zero-variance columns of `cross`, giving a still feature a spurious slope `c / ridge` under an absolute ridge between refit and its first moving row. Look for a condition a load can read, a slope standing on a variance the ridge outweighs, and for what to do then: a warning that names the feature, or its cross-moment started again (which would be a change of definition and the user's), and consider skipping zero-variance columns during `replay_rows`'s final pass. S.
- [ ] 1145. **`huber_scale="mad"` reads too large on skewed residuals** (reviews of 2026-12-25 and -26, as 1146-1153; in 2.2.0 too, after 2.3.0). 1.2x on lognormal, 1.9x on a heavier one, 10x where 60% of targets are 0; within 4% on normal and t(3). `stats/signed.rs` folds about 0.
- [ ] 1146. **`quantile`: the wider rule for a feature that stood still** (left out of 1129; the user's exception is needed). Built and unmerged at `vm/survivors-y:handover-1129/wider.patch`. A flag on 1 row in 200 at half-life 20 goes from 4.4 off to 0.4; 109 of 240 cells up to 18% nearer, 5 up to 3% further; 85 of 495 saved states end further off; moves `v75/quantile_refit_done` rows 14-15 by 1.9e-2 against a bound of 9.4e-3. Rerun the oracle ledger first.
- [ ] 1147. **`sarima`: an exact likelihood at the start** (the level of a column of ones at AR 0.95 is 2.46 innovations off, 1.43 by `SARIMAX.fit`). Leave the first `max(p+sP, q+sQ)` residuals out of the start's sum and information. Moves every start.
- [ ] 1148. **`lasso` with one tiny penalty serves at k+2 rows**, 3 noise sds off, where `ewridge` waits until its fit is no worse than the mean.
- [ ] 1149. **Uneven label delays trip the detectors**: ADWIN, KSWIN and DDM flag falsely, `emit_autocorr` changes sign, the calibration test reads 1.58x low (911 covers Page-Hinkley and CUSUM only).
- [ ] 1150. **Drift detectors that read the row's weight**: `amrules`,
      `hat_regressor` and both `online_bagging_*` feed ADWIN each error at unit
      weight, so 200 wild rows of weight 1e-12 replace a member or subtree with
      one that has seen only them. An observation should carry its weight in
      the stream's unit; ADWIN's bound counts observations, so that needs a
      derivation. Outputs move; until then the docs say so.
- [ ] 1151. **Banks**: `check_lookahead` passes over an `rp.target` spec in silence; `drain_to` drops a parent in another group; `skip_learned` keeps a learned row; closed groups hold `refit_budget`; `max_total_bytes` depends on the chunking; `knn`'s `window_rows` drops a late row uncounted.
- [ ] 1152. **`realized` with sessions reads `tv` low for good** (0.85 of `rv` at 13 bars a session, 0.97 at 78).
- [ ] 1153. **Tooling**: rheon-py's mutant verdicts keyed by function text; six missed mutants in `spec/pinned.rs`'s `d_drift_options`; `huber` pays 3-4% for `quantile`'s checks in `step_row_into`; the 204 s memory test on an optimised CLI.
- [ ] 1154. **`ew_class`'s `"tied"`: factorize the pooled matrix from its packed triangle** (left out 2026-12-27 for its cost at 4 features, when `"full"` went to packed blends). Built as `"full"`'s is (`FactorWork::factor_ridged`, the pooled shrinkage taking either layout), bit-identical: 4-6% off a row at 20 features and 11% at 50 (arm64, time and cycles), but 1-2% on at 4 features over three runs (cycles 1.012 to 1.021, where one binary against itself read 1.002). The bound is no width slower. The same route gained `"full"` nothing at 4 features either, so look at `factorize_ridged_into`'s fill at small orders (a `fill(0.0)` and a bounds-checked run a column). S.
- [ ] 1155. **`lasso`: reuse the definiteness test's factor in the face step** (left out 2026-12-27 for memory). With no L2 part and every coefficient active, `face::step` factorizes the matrix `face::definite` just factorized: 51 of 366 systems and 5.3% of the run at 500 features (penalties 0.1, 0.01, 0.0; 2,000 rows; `Instant` around each). Each comes after smaller systems of the same solve, so the factor needs a second `k x k` matrix at the step's peak (2 MB at 500 features, a thread; no state). Wants a way to hold it at no peak, or the user's word. S.
- [ ] 1156. **`hmm(targets=)`: an accelerated start** (the user, 2026-12-27: after 2.3.0). EM closes slowly where regimes share an intercept: 11 of 640 simulated starts end at the 1,000 passes, 8 counted as solve failures and up to 0.69 of a standard error out; K = 3 at 1,000 rows takes 78 ms (arm64). SQUAREM or the like, no change of names or state.
- [ ] 1157. **`hmm(targets=)`: a well-conditioned form of a shared intercept beside a switching slope** (with 1156). Against 50 digits the start is off by 4e-8 of a standard error at a feature 1e3 of its spreads from 0, 2e-6 at 1e4 and 8e-5 at 1e5; at 1e6 every start reaches the cap.
- [ ] 1158. **`hmm(targets=)`: a stopping tolerance free of the target's unit** (with 1156). `1e3 eps (1 + |ll|)` is 10 times larger with the target times 1e6; cosmetic. And an origin that can move.
- [ ] 1159. **Trees tie on the unit of the weight** (2.2.0 has the first; its fix needs a rule 5 exception). `hoeffding_tree_classifier`'s `clip_span_sd` at three equal rows, and its splits on grid features; `hoeffding_tree_regressor`, `hat_regressor`, `arf_regressor` and `amrules` on noiseless steps; `hat_classifier` at whole weights.
- [ ] 1160. **`ew_class`: the strength of a class's prior read from the data** (left out of 908).
- [ ] 840. **`dynamic_factor`: idiosyncratic AR(1) errors** (left out of 811 for cost): `DynamicFactorMQ`'s `idiosyncratic_ar1` adds n states, so the update no longer collapses to r; measure state and row cost against 811's. The start's null (961) changes with it: the model with no factors is then independent AR(1) series, and against today's white null eight independent AR(0.9) series start on 150 streams of 150. The level is then no theorem: a series' level and unit do not move its AR coefficient, so no invariance removes it, and dividing by the null's maximized likelihood costs about `(3/2) ln(rows)` nats a series, some 55 at 8 series and 100 rows against a level of 6.9. Nats of evidence a row at the true parameters (8 series, 1 factor) over the white null, over each series' own AR(1) and over its own state-space form: 0.98 strong 10.7, 2.9, 2.2; 0.98 weak 1.8, 1.1, 0.36; 0.9 weak 1.8, 1.1, 0.75; 0.6 strong 3.2, 2.5, 2.5; 0.5 weak 1.9, 1.6, 1.6. State: a lagged value and five sums a series for today's three numbers.
- [ ] 962. **A series null from the first row holds `dynamic_factor`'s start for every series** (found by 905's design, 2026-12-23; on `main` only). The start fits the whole panel, so it waits until every series has rows: on a panel whose first series enters at row 4,000, the other seven are first predicted at row 4,096. Decide whether to start on the series that are there and let the rest enter as a late series does after the start (its own sums, its line once its rows span the factors). S to M.
- [ ] 963. **`dynamic_factor`: fixed-lag smoothed moments for the statistics** (left out of 905 for cost, 2026-12-23). The M-step reads the filtered moments. Smoothed over a lag `L` they gain nothing on a strong factor (1.000 to 1.001 times the filter's error at the truth, with or without). On a weak persistent one (coefficient 0.98, unconditional variance 1, 12 seeds) the median excess error is 4.3e-3 filtered, 2.1e-3 at a lag of 8 and 2.5e-3 at 30: at most 0.2%. Cost: a ring of `L (m + m² + n)` numbers and `O(L m²)` a row. Find a form whose cost is worth 0.2% in that corner, or close it. S.
- [ ] 816. **An equities how-to from order book and trades, all from a lazy frame -- and the clunky parts it finds** (the user, 2026-12-19). An exercise first, a how-to at the end: build the whole pipeline the way a user would, record every step that is clunky, slow or impossible in Polars or rheon, and turn each into a task (a fix, an operator, or a documented limit) before the how-to is written.
- [ ] 823. **The replay and a slide for `huber`'s and `quantile`'s refit** (815's remainder). Built and measured in 815, the replay alone (`L² = Δ'(Σ v z z')Δ/(u ρ S²)`) was taken out: it moved no fit on `t(4)` streams with labels 10-1,000 rows late, and on the oracle grids' heavy-tailed iid streams it reached the room unpassed and loosened `convergence.huber.*_at_8000.worst` and `huber_scale` cuts 5-8%, so its calibration on heavy tails needs a look too. No slide yet: the scale is a weighted median (MAD) of the rows held, which no frozen sum keeps, and the refit replays rows into `EwCov` sums that take no frozen block. Find a form: freeze the M-estimate's quadratic (`Σ v ψ' z z'`, `Σ v (ψ' z z' b + ψ z)`) into a block the replay seeds `EwCov` with, the scale read from the rows held alone; measure on Fable's `e8.py` over 500 (huber 1.81, quantile(0.5) 1.12 SE today) against RLM/QuantReg.
- [ ] 830. **`local_poly`, 563's unbuilt half** (from 743, 2026-12-19): a fixed-bandwidth local polynomial (design record part B) on 810's window search. Open: bandwidth, oracle.
- [ ] 817. **Hamilton's mean-form switching autoregression (`MarkovAutoregression`)**, left out of 806 for its cost: `K^(p+1)` joint states, no closed-form M-step (the mean and the AR coefficients are bilinear), and Cappé statistics of `8·K^(2(p+1))·(p+2)²` bytes, 295 KB at `K = 2, p = 4` against the 256 KiB `max_state_bytes` default (counted from the statistics' shape, not run). Find a form within the bound: an ECM step on the sufficient statistics of the joint states' pairs only, a moment-matched reduction to `K` states, or the MSI-AR fit mapped to the mean form where `φ` does not switch.
- [ ] 824. **`window_size` on an online bagging or boosting wrapper** (618; Fable's answer 3, `.claude/coord/trees-wiring-615/fable/ANSWERS.md`). Refused today. Under a window rule 8 reads the weight inside the window, so the wrapper would hold its rows' weights and each member a window of its own: `M` windows under one cap. To do: the memory beside today's (bytes in `M`, the base's window and `k`), to the user before it lands; then the windowed `weight_sum`, a fixture of each windowed form, and the contract test of the window's weight.
- [ ] 546. **What "the active round is complete" means** (the user, 2026-11-21: "Be sure all mutants have been killed before the current working round is considered complete. Before the performance review run fable review of all changes code, theory, missing tests. Also be sure all new models and features are tested by oracles across every data set and test case."). The round (tasks 485-544 and every change since 2.0.0) is complete only when all three hold, and PLAN 545 starts only after them: (1) **every mutant killed** -- CI's changed-lines Mutants is green on every pushed wave, and every survivor or timeout from any wave since 2.0.0 is fixed by a test (checked locally only with `--in-diff`, alone, under `.claude/coord/mutants.lock`), with a ledger of each wave's Mutants run and its outcome; (2) **a Fable review of all changes** -- code, theory (each model's math against its sources) and missing tests, at high effort, its findings ranked and each must-fix fixed before 545; (3) **oracle coverage** -- every new model and feature is checked against its third-party oracle (PLAN 499's and C12's search: a library wherever one computes the quantity, the paper's definition only as a tie-breaker) on every data set and test case the suite uses for it (synthetic seeds, the cached public data, the microstructure data, edge cases: zero-weight and null first rows, gaps past the cap, a step back, a save and load, chunkings), filed as a table in docs/records/ORACLE-COVERAGE.md with no empty cell left unexplained.
  **Amended twice (the user, 2026-11-23): Fable reviews run only when the user triggers them; another agent reviews meanwhile (578). Superseded first amendment: the Fable review runs through the round, not only at its end.** "Fable should review tasks as is efficient, one at a time or in blocks. Don't wait on the reviews; they can come in after a push." Each finished task (or a block of them) gets Fable's review of code, theory and missing tests once it is queued or merged; no push waits for one; findings go back as fix tasks. The end-of-round pass keeps only what shows across tasks: the 552 row-count audit, consistency of naming and withholding across kinds, the docs, and recurring findings.

- [ ] 545. **A performance round over everything new, after the active plan** (the user, 2026-11-21: "After the current working plan is complete run every new model and feature and change through a full round of performance, instruction count, branch prediction and cache usage across m4 and intel as we did in the previous round of performance analysis"). Not started until every open task in the active plan is done and PLAN 546's three conditions hold. Method: measure only first, then plan the fixes with the user. Scope: every model, feature and change since 2.0.0 (tasks 485-544 as built, schema 71's checksum, 539's zero-weight path, the state caps, the merge and the pipeline checkpoint, the new window operators). Per case, on Apple M4 Pro and on Intel x86-64: wall time per row (`scripts/parallel_bench.py` and the bench cells, load logged), instruction counts (Valgrind on Linux x86, as CI's Budgets), branch misprediction and cache misses (Xcode Instruments' CPU counters and Processor Trace on the M4, task 303; `perf stat`/Valgrind's cachegrind and branch simulation on x86), allocations per row (task 303's Allocations sweep), and memory at the fullest state against `max_state_bytes`. Each slowdown counts only if it persists across two layouts (the default and aligned), and no platform may get worse (the no-platform-worse rule). Output: a ranked findings table per model with the cause read from the counters, and the budgets tightened to the measured values (`scripts/budgets.py apply`). x86 runs go to the cloud sessions or GitHub's runners, Mac runs when no worker is timing.
- [ ] 532. **Lag operators whose buffer lives in the state** (the user, 2026-11-20: "we may want to add our own lag functions that checkpoint in the state so they can integrate with stream processing"). Today a Polars `shift` (and a cumulative or row-counted rolling function) is refused inside a window formula, because its value would depend on where a chunk ended; so a lagged feature must be computed before rheon sees the rows, which a stream (task 530) cannot do across batches. Add rheon's own operators, beside `rp.ewm_mean` and the rest, that keep each group's last values in the state and so give the same numbers for any chunking and continue across `save_state`/load and across stream batches: `lag(x, n)` (the value n rows back in the group), `diff` and `pct_change` over n rows, and clock lags (the value as of `t - Δ` on the group's clock, with an as-of rule for a gap). Usable as model features and targets and in `with_windows` formulas. Bounded state by construction: n values per group and lagged column, or the rows inside `Δ` (a hard cap, with its memory stated, per the user's bounded-state rule). Polars' `shift`, `diff`, `pct_change` and `join_asof` are the oracle on a single chunk. The clock rules (a step back, `gap_cap`, a session change) need a stated meaning for each: whether a session change clears the buffer, what a step back does. The state layout change follows rule 5. **Widened (the user, 2026-11-20: "Let's follow your suggestion but ... we will not try to eliminate polars expressions chained before our bank, rather we will provide features ourselves so the user can do it the resumable or non resumable way").** The task is every feature a stream needs, resumable from the bank's own state, offered beside Polars, not instead of it: (1) the lag operators above; (2) window features (`rp.ewm_mean` and the rest, today in a separate `with_windows` run with its own state file) usable as a spec's features and held in the bank's state, as formula targets already are, so one checkpoint carries the model and its features and can be made atomic with a stream's offsets (task 530); (3) that state versioned under rule 5, where a window run's state today is not promised across releases. Polars expressions chained before the bank stay fully supported and are the non-resumable way: the guides say which way resumes, and why (Polars keeps no state across runs). **Widened (the user, 2026-12-05, "Yes" to corporate actions):** a resumable `cum_prod`/`cum_sum` over a group, and an adjust-by-factor operator (`f_t = (P_t * split_ratio_t + D_t) / P_{t-1}`, a forward total-return index `I_t = I_{t-1} f_t` and the price-only variant), each carrying its last values in the state so a split or dividend leaves an EW mean or window untouched across batches and a save/load; oracle Polars `shift`/`cum_prod().over(group)` on one chunk.

## 27. Open tasks: the road to a release

The order the user set (2026-11-24): the build-out, no slowdown, the review, the
release, then profiling the new code.

- [ ] 582. **The build-out closes** (the user, 2026-11-24, 17:50 and 18:40). Every planned feature and every known bug has landed, merged, gated and green on every workflow, with no open bug. The scope is every new feature and every bug ("Let's finish all the new features plus bugs before the release"). 2.1.0 and 2.2.0 have been released since, so whether 582, 583 and 585 are closed is the user's call.
- [ ] 583. **No slowdown of existing code** (the user, 2026-11-24, 17:50).
      Every model and operator that was in 2.0.0 timed against 2.0.0 on arm64
      and x86-64, each with an identical-binary control and both code layouts;
      each slowdown fixed or raised to the user with its cause, by
      `scripts/benchmark.py`, `scripts/wide_benchmark.py` and the budgets.
      x86-64 timings not known to be done: `glm`'s exact row step and log-link
      guard (arm64: +34% for a Tweedie power link at 2 features), `hawkes`'
      window rebase (+3.1% on arm64), `marginal`'s exact lag re-centring (1.13
      times with a window). Known and accepted: the exact mass of a windowed
      mean costs about 10% over 100 groups, for an error of 7e-17 where it was
      0.25. Also owed (1057): `dist_fit`'s `gamma` row under a `resolution`,
      +14% at a level of 50 spreads on arm64 against 2.2.0 (1124); a quiet
      x86-64 timing is open.
- [ ] 584. **The big code review** (the user, 2026-11-24, 17:50). The coordinator tells the user when 582 and 583 are done; the user triggers the review, and the coordinator never starts it.
- [ ] 585. **The release** (the user, 2026-11-24, 17:50). Dispatch of `release.yml` with `publish=true` on the user's word; the PyPI approval is the user's click; `docs/contributing/cut-a-release.md` has the steps.
- [ ] 586. **Profile the new code** (the user, 2026-11-24, 17:50: "a deep dive
      on profiling all the new code"). Task 545's performance round, started
      after the release. Done: `isotonic` repairs its fit by blocks
      (ISOTONIC-DESIGN.md), and the native x86-64 counts and timing of that
      wave. The rest is open.

## Closed sections

Numbers that code, tests and the CHANGELOG still cite. Their tasks are in
[PLAN-INDEX.md](PLAN-INDEX.md).

| section | what it was, and where its result is |
|---|---|
| §11c | simplifying the code: [SIMPLIFICATION.md](SIMPLIFICATION.md) |
| §11d | release readiness and API stability: [RELEASE-READINESS.md](../RELEASE-READINESS.md) and [VERSIONS.md](../VERSIONS.md) |
| §11e | what a looser memory bound would buy: [BEYOND-O-STATE.md](BEYOND-O-STATE.md) |
| §11f | improvements C1 to T5: [IMPROVEMENTS.md](IMPROVEMENTS.md) |
| §11g | boosted trees: [BOOSTED-TREES.md](BOOSTED-TREES.md) |
| §11h | the clustering models: [CLUSTERING.md](CLUSTERING.md) and the module comments of `kmeans` and `micro` |
| §14 | review of tasks 104–150 |
| §15 | review of the commits after 0.13.0 |
| §16 | whole-project review, 2026-10-05 |
| §17 | parameters counted in rows: the rule is in §11a |
| §18 | review before 1.0. D1, what a saved state is owed from 1.0, is CLAUDE.md rule 5; the version rules (D2, D3, D12) are in [VERSIONS.md](../VERSIONS.md); the names (N1–N24) are in `python/rheon/_spec.py` and the rename tables of `crates/rheon-polars/src/spec/renamed.rs` |
| §19–§23 | review rounds 5 to 9, 2026-10-08 to 2026-10-23 |
| §24 | Huber regression from first principles: [HUBER.md](HUBER.md) |
