# polars-online — design and plan

Status as of 2026-09-25: design frozen 2026-08-29; released through
**0.10.0**, and 0.11.0 is task 109. Open: tasks 78, 86 (parked), 104, 105,
107 (its window half), 109–120 and 125–127; task 106 was discarded; every
other task is done. Items marked
**[validate]** were defaults chosen without data; task 12 checked them on
public data, and `docs/VALIDATION.md` is the regenerated record.

How to read this file: §1–§10 are the original design, kept as written. §11 is the
task list, ticked as each task landed. §11a holds the decisions taken while building
— the place to look when the code does something §1–§10 did not say. §11b–§11h point
at the follow-on documents, and §12 records the questions the design left open and
what became of them. `docs/README.md` maps every document.

Finished work lives in the plan archive, `docs/records/PLAN-ARCHIVE-1.md` to
`PLAN-ARCHIVE-14.md`, in the order it stood here and word for word; completed
task stubs (`- [x] N.`) are indexed in [`docs/records/PLAN-INDEX.md`](PLAN-INDEX.md)
with direct `#task-N` links. Each closed section keeps its heading and a line saying
where its text went, so a citation by section number still resolves. Open tasks
stay here in full.

## 1. Goal

Online regression models over data that does not fit in memory -- ordered event streams
(one per group, e.g. per stock) with a clock, and equally a plain table in any row order,
where decay off (`halflife=inf`) is exact least squares at O(state) (the "Any row order"
decision below, 2026-09-03) -- usable two ways with identical numerics:

1. **Python ModelBank** — chunk-fed, `fit_predict(chunk)` over `LazyFrame.collect_batches()`;
   memory is O(state), not O(data). Also as a plan: `lf.online.fit_predict(specs)` is the bank
   registered as a polars IO-plugin source, a `LazyFrame` that streams when it runs (E33);
   `df.online.fit_predict(specs)` for a frame in memory.
2. **Streaming runner** — same bank as a read → fit → write pipeline, memory O(state + chunk):
   the Rust `online` CLI (parquet / ipc / csv / ndjson, TOML config, no Python) for
   deployment. Its Python entry point `po.run` was removed in task 83: `ModelBank` and the
   plan already do in-process work, and the runner dragged the lazy engine into the
   extension for code no Python path reached.

Both share `online-polars` and `online-core`. A third way, the **expression plugin**
(`pl.col("y").online.<model>(...)`, with `.over(group)`), was built first and removed in
task 85: polars calls a user expression with the whole column in either engine, so it was
the one O(data) surface, and a surface that cannot stream contradicts the point of the
library. Everything it did the bank and the plan do — a feature that was an expression
becomes a column computed before the call, and `.over(group)` becomes the spec's `group`.

## 2. Core contract (Rust, `online-core`)

```rust
pub trait OnlineModel {
    /// One row. `x` is the feature vector (intercept NOT included; core adds it if configured).
    /// `y[j] = None` => predict-only for target j, update the others.
    /// `d_clock` is the already-capped/gap-adjusted clock delta; `weight` scales the row.
    fn step(&mut self, x: &[f64], y: &[Option<f64>], d_clock: f64, weight: f64) -> Step;
    /// The step without the step: what `step` would report for this row, state untouched
    /// (`pred`, `n_eff`, `extra` identical row by row; `tests/model_contract.rs`).
    fn predict(&self, x: &[f64], d_clock: f64) -> Step;
    fn state(&self) -> State;            // versioned, serializable
    fn restore(s: &State) -> Result<Self, StateError>;
    fn n_targets(&self) -> usize;
    fn n_features(&self) -> usize;
}

pub struct Step {
    pub pred: Vec<f64>,                  // per target; NaN when not ready
    pub n_eff: f64,                      // coefficients come from `coefficients()`, read by the
                                         // stream layer on coef_every rows / each group's last
                                         // row within a chunk
    pub extra: Option<Extra>,            // model-specific (lasso path, lam_selected, ...)
}
```

Invariants: `pred` uses state *before* the update with this row; models are deterministic given
input order; no allocation in the hot path after warmup (preallocate buffers in the struct).

## 3. Common parameters (all entry points, same names)

| param | type | notes |
|---|---|---|
| `targets` | list[str] | ≥1; shared X'X, per-target X'y / coefficients |
| `features` | list[str] | f64 columns |
| `add_intercept` | bool | default true |
| `clock` | str \| None | a column that does not run backwards within a group: numeric (seconds, cumulative volume, any units), or `Datetime`, `Date` or `Duration`, which make it a temporal clock whose parameters are durations (task 88). None ⇒ row count |
| `halflife` | float \| list[float] | clock units; mutually exclusive with `lam` |
| `lam` | float | per-row decay factor, alternative to `halflife` |
| `max_dclock` | float | ceiling on clock delta (required if `clock` given); `0` disables decay, `inf` removes the ceiling |
| `on_clock_reset` | `"max"` \| `"zero"` \| `"reset_state"` \| `"error"` | negative delta handling; default `"max"`. `"error"` refuses the whole chunk and leaves the bank untouched (IMPROVEMENTS C3) |
| `min_backwards_jump` | float | a backwards clock jump smaller than this (clock units) is out-of-order rows, not a boundary: adjacent rows are never further apart than `max_dclock` and a session is longer. The chunk is refused whatever `on_clock_reset` says. Default `max_dclock`, and `0` (off) under an infinite `max_dclock`; `0` disables. Needs `clock` |
| `session` | str \| None | column; on change apply `session_gap` |
| `session_gap` | float \| `"reset"` | clock units to apply at session change |
| `weight` | str \| None | row weight column, default 1 |
| `min_periods` | float | in `n_eff` units; outputs null until reached. The default depends on the model (`Spec::default_min_periods`): `k + add_intercept` for `lasso`, `kalman`, `huber`, `quantile`, `rls`, `sgd`, `pa` and `ftrl`; `k + 1` for `ew_cov`, `ew_class`, `kmeans`, `micro` and `holt`; 3 for `marginal` and `deco`; 1 for `bocpd`; and 0 for `seqtest`, `rcov`, `hmm` and `corrchange`, each gated otherwise, and for `ew_ridge`, where the noise gate below is the readiness gate and the rows its first solve needs are its own floor (docs/WARMUP-AND-CONVERGENCE.md, 2026-09-21) |
| `min_settled_frac` | float in `[0, 1)` | withhold predictions until the decay window has filled this far toward steady state, `settled_frac = 1 − 2^(−T/h)`, `T` the decay time seen; `0` (default) off. Off because a mean-form fit is unbiased from row one under stationarity; it guards a history that does not represent the process, which only the user can judge. Needs a decay |
| `max_error_inflation` | float `> 1` | withhold while `error_inflation = sqrt(1 + edf / n_kish)` -- the estimation error's expected inflation of a prediction's error over the noise floor -- exceeds this. Default `sqrt(2)`; `inf` off. Tracks the model; reads Kish's `n`. `ew_ridge` only; the rest keep `min_periods` |
| `emit_error_inflation` | bool | emit `error_inflation_<slot>`, the same ratio for the row's own features (its leverage against the fit's factor). `O(k²)` a row, hence opt-in; `ew_ridge` only |
| `coef_every` | clock units | unset: `coef` on **each group's** last row within every chunk — one row of coefficients per group per chunk, not one per chunk, so the emission schedule of `coef` follows the chunking while every other field is chunk-invariant (hard rule 3 is about the numbers); `0`: every row; a span: on the clock (task 178), with `max_rows_between_coefs` its row cap |
| `group` | str \| None | one state per key |

Per-row decay: `λ_row = 0.5 ** (Δ / halflife)`; `n_eff` = EW count with the same decay.

### Clock semantics
- Δ = clock − prev_clock, capped at `max_dclock`, which is required with a clock and
  finite and above 0: a cap on a step and nothing else (task 120, decided 2026-09-28).
- Δ<0 within a session: `on_clock_reset="error"`, the default, refuses the chunk,
  naming the row, and the bank is untouched. `"reset_state"` starts the model over,
  unless the step back is no larger than `min_backwards_jump` (required there, refused
  under `"error"`, and inclusive), which is a late row and is refused the same way.
  `0` starts over at every step back. `"max"` (the cap as the step) and `"zero"` are
  gone. It guards what the bank *learns*: `predict` scores a row before the last
  learned clock against the state as it stands, a step of 0, under either policy.
- No model ever receives a non-finite step; a property test over every configuration
  the spec allows holds it (`clock.rs`, `finite_steps`).
- Session change ⇒ Δ := `session_gap`, finite and at most the cap (or reset), regardless
  of the clock delta.
- First row of a group ⇒ Δ = 0.
- The clock is per group.

### Null policy
- Null in any feature ⇒ row skipped entirely: outputs null, no update, clock still advances.
- Null in target j ⇒ `pred_j` emitted, `resid_j` null, no update for j; other targets update,
  except in `rls`, whose targets share one factor and so update none. In `ewridge` and `lasso`
  the row stays in the other targets' Gram under either `target_gaps`.
- NaN, ±inf and `|v| > online_core::INPUT_BOUND` (1e100) in a feature, target or weight count
  as null (IMPROVEMENTS C2); models must stay finite and keep learning for anything inside the
  bound (`tests/model_contract.rs`).
- Warmup (`n_eff < min_periods`) ⇒ all outputs null except `n_eff`.

### Output
Struct per model, fields: `pred_<t>`, `resid_<t>` for each target `t`; `coef` (list of lists,
null except on coef rows); `n_eff`; `settled_frac` and `withheld_reason` (a categorical:
`below_min_settled_frac`, `above_max_error_inflation`, `below_min_periods`; null where nothing
was withheld) on every model that writes a row; `support_coef` beside `coef` for `ew_ridge`;
model-specific extras. ModelBank returns one struct column per spec, named by the user.

## 4. Models

Build order matters: 4.1 is the workhorse and its accumulators are reused by 4.2–4.4.

These are the seven original designs. The models added afterwards — `sgd`, `pa`,
`holt`, `kmeans`, `micro`, `ew_class`, `seqtest`, `marginal`, `deco`, `rcov`, `hmm`,
`corrchange` and `bocpd` — are designed in `docs/ENHANCEMENTS.md` (by E number) and
`docs/CLUSTERING.md`, decided in §11a under their task numbers, and stated as
recursions in the README's Models section and in each model's Rust module comment.

### 4.1 EW-ridge (sufficient statistics) — primary
State: `S = EW Σ w·x·xᵀ` (k×k, intercept included), `r_j = EW Σ w·x·y_j` per target,
`n_eff`, EW residual variance `σ²_j`, `last_solve_clock`, coefficients per target per grid point.
- Update: O(k²) per row. Solve: Cholesky of `S + λ·D` where D excludes the intercept.
- **Standardization** (`standardize: bool`) at solve time using the means/variances contained in S:
  rescale to correlation form, solve, unscale. Default true for lasso, false for ridge.
- **Grids expanded at solve time, not into separate accumulators**:
  `ridge: list[float]`, `feature_sets: dict[str, list[str]]` (sub-blocks of S), `lasso_path` (4.3).
  `halflife: list` IS a separate accumulator per value — allowed, documented as costing k² per row each.
- **Solve schedule**: `solve_every` in clock units; by default, under a finite halflife, a solve
  once the weight learned since the last reaches `ln 2 / 50` of the weight the fit holds, which is
  `halflife/50` of clock in steady state (task 115 (b); the default was that clock cadence, which
  never came due under a halflife much longer than the stream); every row under `lam` or an
  infinite halflife; `max_rows_between_solves` cap; forced solve on first-ready and after any
  capped/session gap. **[validate]** the /50 cadence via task 12 (schedules share the accumulator,
  so this is a free experiment).
- Between solves, predictions use the last solved coefficients.

### 4.2 RLS (recursive least squares) — variant
Decayed ridge least squares solved exactly every row, O(k²), zero staleness. Square-root (QR)
form: the state is the Cholesky factor of `A = S+λ₀I` and the rotated right-hand side, updated by
Givens rotations, not the covariance `P = A⁻¹` (whose recursion drifts and can freeze —
docs/IMPROVEMENTS.md C5). Cannot share ridge grids (λ₀ is baked into `A₀`). Params: `ridge`
(scalar, as `A₀ = ridge·I`, i.e. `P₀ = I/ridge`), `coef_prior`. Included mainly as the reference for 4.1
and for very small k.

### 4.3 Lasso path — on top of 4.1
Coordinate descent on standardized `S`, `r_j` over `lasso_path: list[float]` (decreasing),
warm-started along the path and across solves. Returns:
- full path coefficients every `coef_every` rows,
- `lam_selected_j`: argmin over the path of an EW of squared out-of-sample error (halflife
  `select_halflife`, default = model halflife) — free, since preds for all λ are computed anyway.
  Reported as it stood *before* the row's error joined the selection, i.e. the λ the row was
  scored with; that is what makes it identical between `fit_predict` and `predict` (E31),
- `pred_j` / `resid_j` from the selected λ.
Elastic net via `l1_ratio` **[validate]** — cheap to add, may not be needed.

### 4.4 Kalman / random-walk-β (dynamic linear model)
State per target: coefficient mean `β_j`, covariance `P_j` (k×k); shared: `σ²_j` EW residual variance.
- Process noise **derived from a per-factor halflife**: `q_i = σ² · (ln2 / h_i)²` on standardized
  features (steady-state gain matching with EW-RLS), added per row as `q_i · d²` for a row `d` clock
  units after the last, so the match holds at any spacing (task 150). `halflife` may be scalar or
  per-factor list; `halflife=inf` pins a coefficient. Explicit `q: list[float]` overrides.
- Observation noise = `σ²_j` (EW residual variance) unless `obs_var` given.
- Because P is per target (Riccati depends on σ²_j), targets do not share the k×k work here;
  documented, and `share_p: bool` **[validate]** offers the approximation P shared with σ² = mean.

### 4.5 Robust: Huber and quantile regression
Huber reweights on 4.1's update: each row's weight is scaled by the robust weight of its *prior*
residual (so still out-of-sample), bounded by 1. Quantile takes one Newton step on the check loss
smoothed by a uniform kernel of half-width `h = quantile_eps · σ`, linearised at the fit the row was
scored with: inside the band a least-squares row with target `y + 2h(τ − ½)`, outside it
`2h · ψ_τ(r) · z` into the cross-moment and no weight in the Gram (the review's N9 — IRLS's weight is
that step's secant, unbounded near zero, and freezing it held the fit near its own past fits).
Because the weights are per target, S is per target here — one accumulator per target, same API.
Params: `huber_delta` in units of EW residual std (default 1.5 **[validate]**), `quantile` (τ) and
`quantile_eps` (the band, default 0.2) for the quantile variant.

### 4.6 Online logistic / FTRL-proximal
For binary targets (direction, "signal accurate now"). FTRL-proximal with `alpha`, `beta`, `l1`,
`l2` (defaults from McMahan et al. **[validate]**), decay applied to the accumulators so it forgets
with the same clock as everything else. Output `pred` is a probability; `resid = y − p`.

### 4.7 Shared primitive
`EwCov`: EW covariance matrix, with an optional regularized precision matrix solved on demand
(not tracked incrementally — IMPROVEMENTS C5) — used by 4.1, 4.4 and exposed on its own as
`online.ew_cov()` (replaces pure-Polars pairwise EW correlations when k>2).

## 5. Model bank (`online-polars`)

- Takes `list[Spec]`; extracts feature/target/clock/session/weight columns from a chunk once,
  computes the clock delta once per row, then runs each spec's state (per group key) — specs are
  independent, so they run in parallel over (spec × group) on the bank's own pool
  (`POLARS_ONLINE_MAX_THREADS`; polars' readers and writers stay on `POLARS_MAX_THREADS`).
- Under a `clock`, chunks must be clock-ordered within each group; the bank asserts
  monotonicity (after reset handling) and errors loudly otherwise. Without one the row
  order is the clock, and with decay off the order does not reach the fit at all.
- `state()` / `save(path)` / `load(path)`: msgpack (`rmp-serde`) with header
  `{schema_version, package_version, spec}`; loading checks the spec matches.
  Each stream's state also carries the output row of the last row it learned
  from, read back as `ModelBank.last_row()` (task 34), and a summary of what
  it was fed — row counts, weight sum, clock range, schedule events and
  per-column Welford moments — read back as `ModelBank.summary()` and
  `ModelBank.describe()` (task 35).
- Python: `ModelBank(specs).fit_predict(df) -> df` (appends struct columns) and
  `predict(df) -> df`, the same columns scored against the bank as it stands with nothing
  updated — every row from the same state, the clock distance measured from the last learned
  row, session/clock reset policies honored by scoring a fresh model (ENHANCEMENTS E31); Rust
  CLI reads the same specs from TOML.

## 6. Expression plugin (`online-py`) — removed in task 85, 2026-09-17

There was a third surface: a `pyo3-polars` expression with `is_elementwise=False`, one
namespace `online` with one function per model, running a single spec over the full column
it received (so `.over(group)` gave per-group streams), implemented as the bank itself so
that expression ≡ bank by construction. It is gone — `crates/online-py/src/expr.rs`,
`_expr.py`, `tests/test_expr.py`, the namespace, `po.online` and
`InMemoryExpressionWarning` — and this section records why, because the reason is a fact
about polars and not about this library.

**Why it could not stream.** Polars hands a non-elementwise user expression its whole
column: in the in-memory engine by definition, and in the streaming engine because a plugin
lowers to a `columnar-function` node — collect the input, call once, re-emit. There is no
way for a plugin to say "call me per morsel, in order, and let me keep state" (§11a,
2026-09-02). So `lf.with_columns(pl.col("y").online.ewridge(..)).sink_parquet(..)` measured
7.3 GB at 12M rows where `lf.online.fit_predict([spec]).sink_parquet(..)` measures 1.35 GB
(`docs/PERFORMANCE.md` §11): the same numbers, two memory profiles, and users read the
expression as the natural form. From 2026-09-03 (task 19) it warned on every use to say so.
A cargo-feature gate was tried first and reverted the same day — it handed users polars'
bare `AttributeError` and left the plugin's runtime tests skipped in CI — and the warning
was the answer that stood for two weeks. Once the plan form existed and streamed, a surface
whose every use carried a warning against itself cost more than it bought, and it was
removed rather than kept dormant. The build consequence was measured, not assumed:
`pyo3-polars/derive` was the only reason the lazy engine was in the extension's features.

**Nothing the model needed went with it.** The bank fans out over (spec × group) on its own
pool, so `group=` is the parallel path `.over(group)` was; `df.online.fit_predict(specs)` is
the in-memory call; a feature that was an expression becomes a column computed before the
call. What it alone offered was the plugin ABI's MAJOR/MINOR handshake, the one polars
stability guarantee this library rode on. Its place in that story is the Arrow PyCapsule
interface of `ModelBank.fit_predict_arrow` (task 86, CLAUDE.md rule 13), whose contract is
Arrow's rather than polars' to change.

**What would bring an expression form back.** A polars node that lets a user expression run
per morsel, in order, with state — a streaming-engine contract for stateful UDFs. Until then
an expression can only ever be the in-memory form, and the bank already is that.

## 7. Numerics

- f64 only. `faer` for Cholesky/solves; fall back to a jittered diagonal (`S + εI`, ε from the
  trace) when the factorization fails during warmup — never NaN silently, record `solve_failures`.
- EW accumulators are scaled so that S is a weighted *mean*, not a sum (stable under long runs).
- Standardization uses S's own means/variances; a feature with ~0 variance is dropped from the
  solve for that step (coefficient 0) rather than blowing up. *Amended (the user, 2026-11-23,
  REG-18: "Scales from every row"; the 29th rule-5 exception):* under `standardize=True`,
  `huber` and `quantile` read each feature's scale from its moments over every row the
  target is learned on with a positive weight, decayed as the model's own
  (`Robust::spread`), not from their band's Gram, which holds only the rows near the fit
  under the quantile loss; a feature with neither a usable spread nor a band variance is
  dropped, as before.
- Reference implementations in Python (numpy) live in `tests/reference.py` and are used as
  oracles; they are deliberately slow and simple.

## 8. Evaluation harness (`python/polars_online/eval.py`)

Pure Polars over the output structs: per (spec, group, target) rolling out-of-sample R², IC,
hit rate over configurable clock windows; one `group_by` to compare specs. Used for the
**[validate]** items and for the solve-schedule experiment.

## 9. Test plan

**Rule: tests download or generate their own data. No fixtures in the repo.** `tests/data.py`:
- `synthetic(seed, n_groups, n_rows, k, beta_process=...)`: seeded generator with known,
  time-varying β, irregular clock, session breaks, nulls, and a volume clock that resets per
  session — so oracle tests know the truth.
- `public_intraday()`: downloads a small free intraday dataset (choose one with a stable URL;
  crypto minute rows are the pragmatic option), cached under `.cache/`, `pytest.skip` when offline.

**Rule: a test may use any library the package does not depend on, when the test needs it**
(the user, 2026-09-24: "packages that we do not want to depend on are fine if needed to test
with other libraries"; "be sure that the future test plan allows non dependent libs for
testing"). The need is an oracle, a second opinion from another implementation, or interop
with that library. The package still depends on polars alone. The library is declared in the
dev group by name, imported plainly rather than `importorskip`ed, and kept out of the package's
reach where its presence changes other libraries, as pyarrow is. `docs/TESTING.md`, "Libraries
the package does not depend on", has the rules, and `tests/test_dependency_policy.py` checks them.

Test classes:
1. **Oracle**: on synthetic data, EW-ridge / RLS / Kalman / lasso match `tests/reference.py`
   to 1e-9 (RLS vs EW-ridge with `solve_every` = 1 row must agree to float precision).
2. **Chunk invariance**: stream in 1, 7, 1000 chunks ⇒ bitwise-identical outputs. Same for
   save/load mid-stream.
3. **Out-of-sample by construction**: a target that is pure noise must give IC ≈ 0; leaking the
   current row makes this test fail.
4. **Clock semantics**: gap cap, the backwards policies (`"max"`, `"zero"`, `"reset_state"`,
   `"error"`) and `min_backwards_jump`, session gap, first row, per-group independence.
5. **Null policy** and **warmup** exactly as in §3.
6. **Query ≡ bank**: the same spec through `lf.online.fit_predict` and through
   `ModelBank.fit_predict` gives identical output (the expression form this compared
   was removed in task 85).
7. **Cross-platform state**: a state written on CI macOS loads on CI Windows (artifact hand-off).
8. **Benchmark** (not a test): rows/sec for k ∈ {5, 20, 50}, 1 vs 10 targets, 1 vs 5 halflives.

## 10. Packaging / CI

- Cargo workspace at root; `pyproject.toml` at root with `maturin` backend pointing at
  `crates/online-py`. Package `polars-online`, import `polars_online`. (Check PyPI name is free
  before first publish; not needed for private use.)
- GitHub Actions: `ubuntu` for lint + Rust tests (fast), `macos-latest` (arm64) and
  `windows-latest` build wheels + CLI binary, run pytest, and run the cross-platform state test.
  Wheels and binaries uploaded as artifacts / GitHub release.
- Pin Polars; add a scheduled job that tries the latest Polars so breakage is noticed early.

## 11. Task list

*Moved, text unchanged: the finished tasks' full entries and the notes between them (the parked and dropped decisions stay here), from [part 1](PLAN-ARCHIVE-1.md#s11) through [part 4](PLAN-ARCHIVE-4.md) of the plan archive.*

Each task ends with green `cargo test` + `pytest`, a commit, and a tick here.

- [ ] 86. **The bank on Arrow, with Polars as an adapter -- the bank is done,
      two pieces deliberately are not, 2026-09-17. Parked by the user on
      2026-09-25** with everything that integrates Arrow or a new library
      (the plan of 2026-09-25, its parking note); the import is not blocked
      (2026-09-22, below), it waits by choice. Goal: the model bank takes
      and returns Arrow, so Polars becomes the most convenient way to use the
      library rather than the only one, and the boundary stops riding on
      private py-polars methods. The first holds outright. The second holds on
      the way *out* and not on the way *in*, which is why this stays open
      rather than ticked. The input direction is unbuilt, not blocked
      (corrected 2026-09-22: see "not done" below), and waits by the user's
      choice, parked on 2026-09-25.
      **Not a batch:** four increments, each landed and proven on its own
      against the golden streams rather than as one change nothing can judge.
      Released in 0.7.0.

      *Done:*

      - **The output path.** Every output field is built as an Arrow array and
        `column.rs` imports no polars at all. `coef` is a hand-built
        `ListArray`, written out rather than delegated because a null list and
        a null inside a list are different things. `assemble` ends at
        `StructArray::new`, with one polars call left to give the struct the
        spec's name.
      - **The input path.** The bank reads an `ArrowChunk`, not a `DataFrame`,
        and `fit_predict_arrow` / `predict_arrow` are public and mention no
        polars. The split is by what a decision is *about*: every
        polars-shaped one -- column lookup, the numeric refusal, the `Float64`
        cast, the key and label cast to text, the integer-key choice, the
        temporal-clock refusal, the refusal of a group dtype `"monotone"`
        cannot order -- moved to `crate::arrow`; every model-shaped one stayed
        in the bank, because it holds whoever supplies the data. `column`,
        `f64_series`, `key_column` and `materialized` are gone.

      - **The return type.** `assemble` returns a `StructArray`, so
        `fit_predict_arrow` and `predict_arrow` hand back one struct array per
        spec and the polars pair is those two plus `named_column`.
        `compare_targets` was the last place the bank read its *own* output
        through polars (`col.struct_()?.field_by_name(..)`); it now finds the
        field in the struct's own schema and downcasts the child.
      - **The output reaches Python as Arrow.** `ModelBank.fit_predict_arrow`
        returns `ArrowStruct` objects exposing `__arrow_c_array__`, which is
        public and standardised, against `PySeries`' private
        `_export`/`_import`. Proven equal to the polars path field for field,
        nulls and the nested `coef` list included, and the export-once
        contract holds. `export_struct_to_c` is the whole of the hand-off; a
        `Drop` that calls `release` only when the consumer has not taken it is
        what makes it safe, and polars-arrow already provides that.

      *Not done, and the reason -- both examined rather than skipped:*

      - **The input direction from Python.** A frame still arrives as
        `PyDataFrame`, so the private interface is off half the boundary and
        not all of it. **Still unbuilt, but no longer blocked -- corrected
        2026-09-22.** This bullet used to say the obstacle was ownership: the C
        data interface makes the *consumer* take ownership by moving the struct
        out and nulling the producer's `release` pointer, and polars-arrow keeps
        `ArrowArray`'s fields `pub(super)`, so the original could not be marked
        released. **That was wrong, and it had been recorded as a hard blocker
        for a fortnight.** Nulling `release` needs no field access:
        `ArrowArray::empty()` is `pub` and builds the struct with
        `release: None`, so `std::ptr::replace(ptr, ArrowArray::empty())` moves
        the producer's struct out and marks the original released in one public
        call. polars' own `import_array_pycapsules`
        (`crates/polars-python/src/series/import.rs`) is exactly this idiom, and
        `crates/online-polars/tests/arrow_capsule_import.rs` proves it against
        the pinned `polars-arrow =0.55.2` the wheel ships. The pieces are
        otherwise as before: `import_array_from_c` takes the struct by value and
        wants the dtype separately, from `import_field_from_c`;
        `ArrowArrayStreamReader::try_new` is the stream-shaped alternative; the
        consumer side is `PyCapsuleMethods::pointer_checked(Some(c"arrow_array"))`.
        What remains is to build it. See `docs/ARROW-SOURCES.md` §4, which no
        longer asks for a decision.
      - **The four accessor frame builders.** Judged after reading all four,
        not assumed: the rewrite is not worth it. `summary_frame` (13 columns)
        and `describe_frame` (9) are flat and would convert easily. But
        `closed_frame` is some forty columns across five conditional blocks and
        leans on three separate polars list-builder families --
        `ListPrimitiveChunkedBuilder` for `f64` and `i64`,
        `ListStringChunkedBuilder`, and `AnonymousOwnedListBuilder`, which
        materialises a `Series` per row to build a doubly nested
        `List(List(Float64))`. By hand that is offsets at two levels and three
        validity bitmaps for every such column, and `marginal` has ragged
        inner lists besides. What it would buy does not match it: these calls
        exist to hand back a *table*, which is the one thing polars' builders
        are for, and they run where there is no second copy of polars in the
        process. The boundary that motivated the task is the chunk path, and
        that path is Arrow end to end.

      *What the session of 2026-09-17 established, so it need not be redone:*

      - **The bank's Polars use is thin and mechanical.** Input was one cast to
        `Float64`, a borrowed slice when a column is one
        null-free chunk, and a NaN-filling fallback already written against
        Arrow arrays. Output is `F64Column`: a values buffer plus validity bits
        packed little-endian, which is Arrow's own layout. What the bank asks of
        a data layer is a contiguous float slice, a validity bitmap, a struct of
        named children and a schema. Arrow provides all four.
      - **The interchange was tested, not assumed.** Decimal, Boolean and
        `Int16` inputs are accepted and produce the right struct. A full output
        -- struct with a nested `List(Float64)` and five nulls -- round-trips
        through `__arrow_c_stream__` / `pl.from_arrow` with exact frame
        equality, preserved dtypes and preserved null counts. That was the
        sharpest risk and it passed.
      - **The motivation is the private boundary, not size.** pyo3-polars gets
        `_s` off a Series and calls the private `_export`/`_import`
        (`types.rs:181,250`), which is why the floor is 1.28.1 and why the
        interface carries no promise. `__arrow_c_stream__` is public and
        standardised; the pinned polars 1.44.2 already exposes it on both
        frames and series.
      - **Arrow does not reach the engine, and no longer needs to.** Streaming
        scans, pushdown, multi-file globs, CSV inference and the parallel sinks
        have no Arrow equivalent -- but that is the runner, which after task 83
        is the command line's alone, where static linking costs nothing because
        there is no second copy in the process.
      - **What it would cost:** reimplementing the input cast (arrow-cast, or by
        hand for the numeric types we accept); multi-chunk handling, which
        `ChunkedArray` currently gives free; and returning record batches from
        `summary`, `describe`, `coef`, `marginal` and `closed_groups` for Python
        to wrap. Prototype the cast kernel and the chunk handling first -- that
        is where the work actually is.
      - **What it would open:** any Arrow producer as a source (DuckDB readers,
        pyarrow datasets, Iceberg and Delta, Arrow Flight); Polars optional
        rather than required, which needs the *Python* side restructured too,
        since ten modules import it at module scope including `__init__.py`;
        and one Polars in the process instead of two for the bank path.

- [ ] 117. **Python versions.** S–L. A 3.15 CI leg when it ships (October;
      recommended); free-threaded builds (non-`abi3` wheels; not yet); a
      floor below 3.12 (no). **Measured 2026-09-29 on 3.15.0rc2** (the user
      asked for a leg now; recommended against until 3.15.0 ships): the
      abi3 wheel installs and a bank fits and predicts, and the suite ran
      2,083 passed, 1,508 failed, all but five outside this package. On
      3.15.0rc2, polars 1.44.2's Series methods that dispatch through an
      expression -- `struct.field`, `fill_nan`, `is_null`, `abs` -- return
      `None`, and a datetime Series cannot be built; our own `bank.coef()`
      and `po.sim` call two of them, so they fail with it. Four test
      libraries have no cp315 wheel -- pyarrow, duckdb, the ADBC driver
      manager, vowpalwabbit -- and their sources need C++ toolchains, so
      `uv sync` would fail on the leg. Every failure traced goes back to
      one of those two (one `seqtest` test was not traced alone). The five
      were one bug of ours on every Python: `to_json` refused a bank with
      a column that never held a value; fixed. Re-run when polars and
      those four ship 3.15 support, then add the leg and the classifier
      together. **Re-measured 2026-10-10 on 3.15.0** (released 2026-10-09):
      polars 2.0.0 carries the fixes (#29489, #29491) and every probe that
      failed on 1.44.2 passes; every polars 1.x still fails on 3.15.0
      (1.34.0 and 1.44.2 return the same `None`s), so the classifier will
      need `polars>=2.0.0` on 3.15 under a `python_version` marker (the
      user's call when it lands; recommended over raising the floor
      everywhere). pyarrow 26.0.0 and pandas 3.0.6 ship cp315 wheels (the
      lock's 25.0.1 cannot build without Arrow C++; a lock refresh fixes
      it); duckdb (1.5.6, 2.0.0.dev), adbc-driver-manager 1.12.0 and
      vowpalwabbit 9.11.9 still have none. Built from source on macOS they
      install and work, and with them the whole suite passes on 3.15.0:
      6,003 passed, 2 skipped (the Windows-spelling guard); without them 29
      fail, each on the missing module. The leg waits on those three
      wheels; then refresh the lock, add the marker, the leg and the
      classifier together. Meanwhile CI's `lint` and `benchmark` name
      `UV_PYTHON: "3.12"`: uv 0.13 downloads 3.15 where it finds no
      interpreter, which the locked pyarrow cannot install on.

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
      operator, Polars' `by=`, analysed and costed in task 143 (2026-10-02).
      (`label_delay`'s buffer bound moved to task 104; the docstring pass to
      task 148.)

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
- [ ] 252. **No number changes without a test noticing** -- the user, **Order (the user, 2026-11-20): (a) is built before the Fable code review, in the simpler form**: CI runs `scripts/compare_release.py`'s bit-level comparison on every push, on each OS, against the last release's wheel from PyPI (both sides on one OS, so libm cannot differ), over a workload extended to reach the risky paths (the fold, a compensation with a non-zero low part, a clock crossing a session, a temporal clock at a decade's age, a state saved and loaded mid-stream, zero-weight and null first rows); the job fails when a field moves without a CHANGELOG entry declaring it. (c) is task 527.
      2026-10-11: "If we know of areas where numbers can change without a
      test noticing we should add to the plan to improve that", then "Add
      these as tentative items to the plan as there may be a reason that we
      need a tolerance now. Untested paths are always a concern and should
      get a test." Known gaps: most tests compare within a tolerance, so a
      change that moves the last bits passes them; the golden pipeline pins
      a few fields at three rows; the one complete bit-level check
      (`compare_release.py`) runs on release day over 30 specs and 400
      rows; cargo-mutants sees only online-core and `span.rs`. Areas task
      250 named as able to change numbers silently: the exact clock path,
      `bocpd`'s run structure (pruning and the fold), kmeans/micro's
      compensated sums.
      **Firm: every untested path gets a test.** An inventory of the paths
      no test reaches (coverage of the Rust crates and the package on the
      full tier, and the branches the hard-path cases above need: the fold,
      a compensation carrying a non-zero low part, a clock crossing a
      session, a temporal clock at a decade's age, a state saved and loaded
      mid-stream, zero-weight and null first rows), each closed by a test
      that proves the path ran -- a pin on an unexercised path is no pin.
      **Tentative (each starts from why the tolerance is there):**
      (a) a committed bit digest of every output field of every spec on a
      workload that reaches those paths, the digest changing with the
      CHANGELOG entry that declares it -- but a field whose arithmetic
      passes through libm (`exp`/`ln`: decay over irregular steps, a
      half-life read) differs in its last bits between macOS, Linux and
      Windows (a `to_bits` pin failed every Linux leg in task 202), so such
      a field is either left out, held per platform, or held to a tolerance,
      decided field by field; (b) the tolerance-based tests in the three
      areas above converted to bit pins only where no reason for the
      tolerance holds (libm, reassociation across thread counts, an oracle
      deliberately computed another way), each tolerance's reason recorded
      beside it; (c) the mutation blind spot: what extending cargo-mutants
      to online-polars would take, and whether a Python mutation tool earns
      its run time, reported.
      *Firm part done 2026-10-13*: the union of `cargo test --release
      --include-ignored` and the whole pytest suite on an instrumented
      release build (cargo-llvm-cov 0.9.0; the release profile for both, so
      the extension's and the tests' profiles map to the same objects) left
      1,583 Rust lines in 81 files unrun; pytest-cov with child
      interpreters traced left 157 package statements. Four workers (core,
      bank, windows, python) added tests for every reachable one: core
      350 -> 106 non-test lines, bank 358 -> 131, windows 190 -> 26, Python
      157 -> 14, the gbdt/gram bindings 182 -> 68; every line left is listed
      with its reason in the workers' reports (defensive arms behind
      validation, `unreachable!`, debug assertions, library failures after
      success, inlined one-liners shown to run by a probe). Found: the
      LightGBM Python route's unseen extra rows, `ModelBank(spec)`'s
      message, and a closed-groups CSV that failed mid-run for Gram models
      (string lists now written as JSON text). Measurement lesson: llvm-cov
      merging many test binaries reports "functions have mismatched data"
      and loses counts; per-binary profiles unioned are exact. The
      tentative parts (a)-(c) remain open.
      *(c) reported 2026-10-13*: cargo-mutants 27.1.0 lists 17,556 mutants
      in online-core (today's scope), 6,145 in online-polars (stream.rs
      927, bank.rs 856, windows.rs 764, spec.rs 714, windows_frame.rs 373,
      the rest under 230 a file), 2,015 in online-py and 34 in online-cli.
      Two local pilots (nextest, `--cargo-test-arg=--tests`, -j 2): a tenth
      of `summary.rs`, 23 mutants in 380 s, 22 caught and 1 unviable; a
      36th of `bank.rs`, 24 in 335 s, 14 caught, 7 unviable and 3 missed
      (`pair_f64` -> `Default::default()`, `&&` -> `||` in `closed_frame`,
      `+` -> `*` in `assemble`) -- 18% of the viable ones, against the Rust
      tests alone. About 19 s to build and 9 s to test a mutant, so all of
      online-polars is about 48 CPU-hours: some 30 minutes a shard over 96
      shards, inside CI's limits and free. **Recommendation, for the
      user**: add `crates/online-polars/src/**` to the changed-lines pass
      on push (today it takes only `span.rs`) and to the weekly pass, and
      treat each survivor as task 250's were -- a Rust test, or a recorded
      reason (some may be killed by pytest, which cargo-mutants cannot run:
      each such survivor gets a Rust test or a note). online-py (bindings
      checked from Python) stays out. A Python mutation tool over
      `python/polars_online` (4,635 statements) is not piloted; the pilot
      would be mutmut on one module (`_check.py`) to measure its run time
      and survivors before deciding.
      *(b) done 2026-10-13*: every tolerance in the three areas' tests --
      `clock.rs`, the bank's clock readers (`settled_frac`, the temporal and
      integer clocks), `bocpd.rs`, `comp.rs` and `cluster/`, Rust and Python
      -- has its reason written beside it, or was converted. Kept: libm in
      the path (`exp2`/`pow`/`ln` over irregular steps, a half-life read,
      `lgamma`), an oracle computed another way (longhand Algorithm 1,
      two-pass definitions, faer, pandas, Polars' rolling sum, scikit-learn,
      decimal closed forms), reassociation the code does not promise to
      keep (a batch merged as one mean, a merge against rows in turn,
      normalizers, weights scaled by 100), and rows rounded at a level of
      1e8. Converted to bits (33 assertions): every weight that is a count
      or a sum of exact weights, the fold's `n` and folded log joint, a
      decay by the model's own `Decay::factor` (the same libm call on both
      sides is the same bits on every platform), `window_w`, the buffer's
      cut, exact distances and radii, the micro centre and `eps2`, the bocpd
      hazard column against the spec's, `predict` against the step, and
      `settled_frac` at integer `T`; each was shown to fail on a one-ulp
      perturbation of the library that the old tolerance passed, but for
      two lines masked by an earlier line of the same mechanism (micro's
      second centre and radius) and micro's radius bound, which no summary
      on its stream comes within 6% of. Added bit
      pins beside kept exact-arithmetic oracles where the stream is
      libm-free (`comp.rs`'s pairs, a bocpd run's pair), and a temporal
      clock's weights held to the bit across a day, a year and a decade of
      age. No numeric defect found.
      Task 250's phase 2 does not wait on (a): its fixes are held by the
      golden pipeline, the fixtures, `compare_release.py` and
      `release_probe.py`'s columns and states, plus an activation test for
      each path a fix touches.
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
**Parked by the user on 2026-09-25: integration with new libraries, Arrow,
and licensed libraries in tests.** Nothing here is to be built until the
user lifts it:
- Task 86's Arrow import (`fit_predict_capsule`, `Bank::fit_predict_stream`)
  — unblocked since 2026-09-22, waiting by choice, not on a blocker.
**Dropped by the user on 2026-10-06: both proposed Polars patches.** The
parquet reader's projection-order patch, with its report, and the
polars-arrow ask (whose premise had already proved false, ARROW-SOURCES
§4). The user's words: "We do not want either of the two proposed polars
patches, they can be removed along with everything supporting them." Their
working directory went with them: the polars clone and its two branches,
the drafts, the probe scripts and the generated data. PERFORMANCE.md's
account of the pushed-down filter's memory stays, because it documents
polars' own behaviour, which no patch changed.

## 11a. Decisions made while implementing

*Moved, text unchanged: the text of this section, from [part 4](PLAN-ARCHIVE-4.md#s11a) through [part 5](PLAN-ARCHIVE-5.md) of the plan archive.*

## 11b. Performance plan

**Done — P1 through P11.** See [`docs/PERFORMANCE.md`](../PERFORMANCE.md): the
integration layer cost 3–5× the model arithmetic and capped thread scaling at
3.2× on ten cores. Removing per-row allocation, flattening the rayon fan-out to
(spec × group × instance), extracting columns as `f64`-with-NaN instead of
`Option<f64>`, and pipelining the runner took it to **2.0–2.4× throughput and
6.2× scaling**, with every golden number unchanged. Three of the eight items
were closed by measuring and *rejecting* the change; §5 there records why.
P9–P11 (2026-09-04, §12 there) then made the phases around the per-group
tasks parallel too — a 64-group chunk at 14 threads 37 → 17 ms of wall —
and reversed one of those three rejections on new measurement.

## 11c. Simplification review

[`docs/SIMPLIFICATION.md`](SIMPLIFICATION.md) (S1–S6): a post-performance read
for complexity that can go without costing features, speed or stability. The
one that matters is S1 — the output schema's ordering is written out twice, in
`output_fields()` and again in `assemble()`, which is the duplication that
produced the E23 declared-vs-realized defect and the reason a guard test exists
for it. Proposed, none implemented; two items are recorded as deliberately
deferred and four approaches as rejected.

## 11d. Release readiness and API stability

[`docs/RELEASE-READINESS.md`](../RELEASE-READINESS.md): what is left before the
repo goes public (workflow permissions, SHA-pinned actions, whether the Rust
crates are published, branch protection, a history scan), and how to keep the
API promisable. The finding worth acting on is that **the output field names
are the largest and least-guarded part of the API** — users index
`pred_y__r0.000001@h100` by string, and exactly one spec shape is currently
pinned. The proposal is one API snapshot test covering symbols, signatures with
defaults, and `output_fields()` across a matrix of spec shapes, so every API
change becomes a reviewable diff. Proposed, not implemented.

## 11e. Beyond O(state)

[`docs/BEYOND-O-STATE.md`](BEYOND-O-STATE.md): what a relaxed memory bound would
unlock, checked against crates.io so "nobody has built this" is evidence rather than
assumption. Three strong candidates (adaptive conformal prediction, frequent-directions
sketching, rolling-window regression), three weak, and Hoeffding trees left to MOA on
purpose. A survey, and since then B1 was built as E36 and B2 as `window`
(task 63); B3 and B4 wait in task 118. The one condition attached: a relaxed bound
would have to become a *stated, tested* property, not a habit.

## 11f. Pre-release improvements review

[`docs/IMPROVEMENTS.md`](IMPROVEMENTS.md) (C1–C6, P1–P4, U1–U8, X1–X2, T1–T5):
one pass per axis — correctness, performance, usability, extensibility,
testing — with every finding reproduced before it was written down. Done so
far: the emit flags through the expression plugin (C1), a bounded-input
contract for every model with the test that enforces it (C2/T4), `.over()`
running groups in parallel (P1), features as expressions (U1), a chunk
refused under `on_clock_reset="error"` leaving the bank untouched (C3),
parameters that used to run and produce garbage refused by name (C4), and
the one T4 found: covariance-form `rls` and `ew_cov`'s tracked inverse die of
cancellation on a single extreme row, so `rls` is now in square-root (QR)
form and the precision matrix is solved on demand (C5, schema 2), and error
messages that name the spec, the parameter or the column and its role — the
builders check their own annotations, the parser names the path, and a
non-numeric column is refused rather than cast to null (U2), and a bank that
can say what it holds — `repr`, `groups()`, `drop_groups()`, `rows_seen()`,
and `specs` that survive `load` (U3), and a typed Python surface — PEP 692
kwargs on the builders and the namespace, `po.online(expr)` for the type
checkers that cannot see a registered namespace, and mypy in the gate (U4),
and the CLI tests running a once-built executable instead of `cargo run`
per call -- 33 s to 3.6 s, and the cost turned out to be macOS validating a
freshly cloned 418 MB binary's signature, not cargo (T1), and doc tests
on the crate roots, the trait and the clock, so `cargo test --doc` now
compiles the examples a Rust reader sees first (T2), and a model registry
(`ModelKind::KINDS`) that every per-model list — builders, namespace,
sweeps, golden bank, API snapshot, README — is tested against, with
`docs/EXTENDING.md` as the ordered list of places a model touches; writing
those checks found `ftrl` missing from the golden pipeline (X2), and state
and output files written through a temporary and renamed into place, so an
interrupted save no longer destroys the state it was updating (C6), and the
dtype features a frame can carry across the boundary, since a `Decimal`
column the spec never named used to abort the process (U5), and a refresh of
the published throughput numbers, which were stale in both directions: every
`ewridge` case 14-62% faster than the README claimed and `rls` 48% slower,
that last one C5's square-root rewrite, measured by A/B against the commit
before it (P4), and the README's python blocks run rather than merely compile,
which found its `holt` example refused by its own validation (T5, U6), and
`coef` reporting "nothing yet" as null rather than as an empty list, which is
what made the documented `coef.list.get(position)` raise (U7), and the
scoring path documented at last -- `weight = 0` freezes the fit bit for bit
where a null target quietly degrades it, at the cost of an `n_eff` that keeps
decaying while you score (U8, ENHANCEMENTS E31). E31 itself followed
(2026-09-02): `ModelBank.predict(df)`, `po.run(predict=True)` and the CLI's
`--predict` score against the bank as it stands and move nothing, built on
an `OnlineModel::predict` that every model implements and derives its own
`step`'s prediction from, so the two cannot drift.
The rest is proposed with its measurements next to it.

## 11g. Gradient-boosted trees

[`docs/BOOSTED-TREES.md`](BOOSTED-TREES.md): how far XGBoost's method can be
pushed toward the contract — the paper and source read with citations, the
streaming-tree literature and implementations compared, a design that keeps
every rule (decayed per-node sums, a bounded histogram pool, growth and
collapse only at checkpoints, a batch warm start), a numpy prototype
(`scripts/ogbt_proto.py`) measured against XGBoost refits
(`scripts/ogbt_experiments.py`), the ideas that failed with their numbers,
and the cost of a Rust build. Investigation only — nothing in the crates;
the build decision is the user's (task 21, §11a).

## 11h. Online clustering

[`docs/CLUSTERING.md`](CLUSTERING.md), investigated on the branch
`online-clustering` and merged 2026-09-04: every
clustering family the field has produced, decided against the contract — what
fails does so for one of three reasons (it needs the rows back, its state is not
bounded by parameters, or it puts randomness on the output path), and what
passes reduces to `EwCov`'s decayed weighted mean with an assignment in front of
it. Nine numpy prototypes (`scripts/clustering_proto.py`) measured
(`scripts/clustering_experiments.py`) on drifting mixtures with outliers and
regime changes: chunk invariance, determinism, zero-weight and null rows all
bit-exact; seeding is the largest source of variance and the right rule depends
on the outliers expected; a split–merge move on a slower clock than the centre
update is what makes fixed-`k` k-means survive drift. On hard geometries the
streaming costs nothing and the family costs everything: `micro` reaches
DBSCAN's ceiling on moons, rings and rows (0.998 / 0.999 / 0.998 against 1.000)
where every k-means and GMM scores 0.000 on the rings, with the threshold rule
measured and derivable at the checkpoint — it is the design worth the build
decision, for the seven reasons in §0 and ENHANCEMENTS §4. §8 settles the spec
and the static output schema, §9 costs a Rust build, §10 lists what failed.
Two designs were built on the user's decision: `kmeans` (task 23) and
`micro` (task 24). ENHANCEMENTS §5.1 is the follow-on inventory of what else fits the
online contract (E36–E42).

## 12. Open questions (not blocking)

- ~~Overnight handling beyond `session_gap` (e.g. partial state shrinkage toward a long-run prior).~~
  Answered: `session_shrink` + `long_halflife` mix the accumulators toward a
  slow-moving twin at a session boundary (ENHANCEMENTS E6).
- ~~Whether targets at long horizons need a different `min_periods` than short ones.~~
  Answered: `min_periods` accepts a list, one entry per target (ENHANCEMENTS E7).
- ~~Public intraday dataset choice for tests (stable URL, permissive licence).~~
  Answered and in use: Binance's public daily kline dump
  (`data.binance.vision`, BTCUSDT 1-minute rows) — stable per-day URLs, no
  auth. `tests/data.py` downloads it on demand, caches under the gitignored
  `.cache/`, and skips when offline, so hard rule 1 holds. It backs both the
  reference comparisons and the defaults measured in `docs/VALIDATION.md`
  (14,336 rows).
- **A zero-weight row on a capped gap does not age the history** (found
  2026-09-08 while reviewing task 71; pre-existing, both Gram paths agree).
  The stream accepts a zero-weight row (`usable(0.0)` holds) and the clock
  consumes the gap, but `EwCov::step_factors` refuses `lam = 0, w = 0`
  because `lam·W + w = 0`, so the accumulator is left as it was: `n_eff`
  reports the old count, and the next weighted row blends with a history the
  clock says is `2^-10000` gone. A gap one unit *under* the cap, or the same
  gap followed by a weighted row, wipes it. One row wide, and only at the cap
  — a fix would set `w_sum = 0` and let the next row's `a = 0` start over,
  which changes shipped output for that row and needs its own test and
  decision. Not blocking task 71.

  *Re-derived 2026-09-24: the trigger is the underflow, not the cap.* The
  refusal happens when the decay factor `2^(-gap/h)` is exactly 0, which is
  from 1075 halflives on, capped or not. An uncapped zero-weight row after
  1075 halflives keeps the history too. One after 1074 halflives (factor
  `2^-1074 > 0`) ages it to nothing, and so does a gap capped at 1000
  halflives. "A gap one unit under the cap wipes it" holds only when that
  gap is under 1075 halflives. So a cap under about 1075 halflives never
  meets this, and `max_dclock = inf` is where it lives. `ewridge` and
  `ew_cov` agree. The test now exists:
  `tests/test_edge_cases.py::TestWeights::test_a_zero_weight_row_keeps_the_history_when_its_decay_underflows`
  pins the current behaviour, and the decision on the fix is still the
  user's.

  *Decided and built 2026-09-28 (task 115 (c), with task 120): the row
  forgets.* It is the decay alone, as the row one halflife short all but is;
  the test above became `test_a_zero_weight_row_forgets_the_history_its_decay_takes`,
  and `model_contract.rs` holds every model to it.
## 13. `window`: an EW accumulator with a hard cutoff (2026-09-06)

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s13) of the plan archive.*

## 14. Review round R1 (2026-10-03), after tasks 143, 144, 104 and 150

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s14) of the plan archive.*

## Follow-on documents

Each of §11b–§11h below summarises one document under `docs/` and says what
became of it. Four more carry no section of their own:

- `docs/ENHANCEMENTS.md` — every model and feature after the first seven
  (E1–E74): proposed, measured, built or declined.
- `docs/TESTING.md` — coverage scorecard against §9, the defects the suite
  found, and the oracle/river cross-checks.
- `docs/STATE-WORKFLOW.md` — research (2026-09-03) on carrying state out of a
  streamed plan: what polars does with a Python source, measured; the
  candidate forms; the rules `save_state=` on the plan follows and the
  decisions behind them (task 20).
- `docs/ARROW-SOURCES.md` — research and a proposal (2026-09-17, nothing
  built) on feeding a bank from any Arrow producer: which libraries implement
  the PyCapsule interface, the tier that already works through polars with no
  new dependency, and a native import, which needs no second Arrow
  implementation (§4, corrected 2026-09-22; parked by the user on 2026-09-25),
  and a comparison with DuckDB's own statistics and learning extensions,
  which are broad but batch-first and keep no state between queries.

## 15. Review of `v0.13.0..a7a8f3c` (2026-10-05): the 53 commits since the tag

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s15) of the plan archive.*

## 16. Whole-project review at `e6b70a2` (2026-10-05): every file but Markdown

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s16) of the plan archive.*

## 17. Parameters counted in rows, where a clock would fit (2026-10-06)

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s17) of the plan archive.*

## 18. Whole-project review before 1.0 (2026-10-06): everything, with a 1.0 lens

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s18) of the plan archive.*

## 19. Review round 5 (2026-10-08): tasks 183-204, code and theory

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s19) of the plan archive.*

## 20. Review round 6 (2026-10-09): tasks 221-231, code and concepts

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s20) of the plan archive.*

## 21. Review round 7 (2026-10-11): everything since round 6, code and concepts

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s21) of the plan archive.*

## 22. Review round 8 (2026-10-16): everything since round 7, code and concepts

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s22) of the plan archive.*

## 23. Review round 9 (2026-10-23): the whole repository, code, theory, performance and memory

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s23) of the plan archive.*

## 24. Huber regression, from first principles (2026-10-23)

*Moved, text unchanged: the text of this section, from [part 5](PLAN-ARCHIVE-5.md#s24) of the plan archive.*

## 25. Windows' math library and hardware in the tests (2026-10-24)

*Moved, text unchanged: the finished tasks' full entries (the open tasks and the notes still in force stay here), from [part 5](PLAN-ARCHIVE-5.md#s25) through [part 6](PLAN-ARCHIVE-6.md) of the plan archive.*

The user, 2026-10-24: "Some windows versions produce small test errors on
the python suite but never rust can you think of a reason". The CI logs
since 2026-10-05 show that Rust does fail there too:
`a_windows_cusum_null_share_is_its_absorption` was 1.7× past its `2⁻⁵²/v`
bound on 2026-10-17 (0.9× on Apple's and glibc's `exp`; widened to 4× in
task 269), and `trisolve … up_to_1500` was 100× over on 2026-10-15 (the
private-gemm-x86 0.1.20 kernel, task 268). The Python legs' Windows failures
in that window were cp1252, path separators and `file://`, none numeric.

The causes. (1) On Windows, `exp`, `ln`, `exp2`, `powf` and `exp_m1` from
Rust, CPython and numpy all come from `ucrtbase.dll`, an operating-system
component that changes with the Windows build, while glibc and Apple's
library are fixed per image. (2) The Rust tests were written around this:
pinned streams avoid these functions and each tolerance was measured on the
three platforms. The Python tests compare the wheel with numpy, scipy,
statsmodels, scikit-learn or polars, each with its own CPU-dispatched last
bits (OpenBLAS kernels, numpy's own vector `exp`/`log` on some CPUs, polars'
SIMD sums), so a comparison carries both sides' rounding. (3) A Windows
label is a pool of machines (AVX-512 or not, any L3 size), and CI does not
record which one ran; blocking in the product kernels depends on both. CI's
Hypothesis profile is derandomized, so luck in drawing examples is not a
cause.

Decided (the user, 2026-10-24: "Yes and do it after the current work"):
no blanket epsilon. Tests that compare a build with itself (chunk
invariance, a state continuing to the bit) stay exact; a test pinned to
exact bits of a value that went through one of these functions changes its
stream, not its tolerance; an oracle comparison gets a derived bound, a few
ulps of each such call times the formula's amplification, measured on all
three platforms and written in a comment (task 269's `4·2⁻⁵²/v` is the
model), with ulp comparisons in Python (`np.testing.assert_array_max_ulp`).

**1.3.0 released (2026-10-25).** Run 40188023866 on `92d5bd41`
(publish on; the user: "After everything is green push the next minor
version", then "Dispatch now" with the weekly CPU-paths workflow's forced
Haswell OpenBLAS leg still failing, a third-party crash on Zen 4 hosts that
no user's install reaches); PyPI approved by the user, `v1.3.0` and the
GitHub release (12 assets) by the workflow; verified from a clean venv
(1.3.0 / 1.3.0 / schema 63, a `huber` fit). Before it: a ten-reviewer
documentation review (2 high, 20 medium, 39 low, all applied or measured),
the `huber` sketch panic found by that work (task 272 (p)), the command
line's bounded memory (task 270 (o)), and the release preparation (steps
1-7: compare, benchmark with declared slowdowns, sign-offs, version).
Recorded after it: the run's budgets (`--release 1.3.0`), `RELEASES` gains
1.3.0 and `UNRELEASED` empties, the README's install size from PyPI's
wheels (24.5-29.8 MB, 70.9-98.4 MB installed).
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

## 26. Performance plan, from the VM analyses (2026-10-31)

*Moved, text unchanged: the finished tasks' full entries (the open tasks and the notes still in force stay here), from [part 6](PLAN-ARCHIVE-6.md#s26) through [part 10](PLAN-ARCHIVE-10.md) of the plan archive.*

Evidence: the user's three Linux VM reports.
- **The refit bisect** (artifact Sbc47fyMNLqjkNRcAuJXZz).
- **The growth breakdown** of sgd, sgd_huber and holt by function and line (DGCWop9Q8g4J8uhqpRw7Ny).
- **The performance page** (3RonHo8trZ8CQvGWRez3CN): native time against instructions on all 31 model cases, a cost map by area, Callgrind's cache and branch simulation, the dynamic instruction mix, llvm-mca on the hot loop, feature scaling 1-80, and the whole suite against budgets.

Plus tasks 284/285's native measurements and CI's counts.

What the evidence says:
1. **Instructions are not time.** holt grew 17.6% in instructions but 52% in time (35 → 53 ns a row): its new divisions sit on the dependency chain carried from row to row (5 → 10 a row), and its `take_line` branch mispredicts on 535 of 1,000 rows. sgd grew 16.8% in instructions but 11% in time, because its new work overlaps.
2. **The cases are compute- and latency-bound.** The working set fits in L1 (about 3 L1 misses a row, no last-level misses).
3. **The largest remaining costs are older than 1.4.**
   - sgd: the per-feature update loop is 33% (since cut by task 284), `standardize_row` 22%, and the scaler's EwDiag update 10%. The last two are vectorized only two lanes wide (SSE2, baseline x86-64).
   - sgd_huber: the Huber scale (`EwQuantile`) is 11.7%.
   - holt: before task 285, 28% went to allocating a `Step` a row (task 285 removes it).
   - The refits: wls's Gram build dominates `sgd_huber_refit`.
4. **Only sgd, sgd_huber, holt, ewridge_k20 and quantile slowed beyond noise in time.** Elsewhere time tracks instructions.

Ordering below: bit-identical first (no fixture moves, no user decision), then what needs a measurement campaign, then what moves numbers within rounding (the user's call, declared in the CHANGELOG with its size, as a minor version allows).

**Phase A: bit-identical, build now (each held to the digests, fixtures, contract, chunk invariance)**

**Phase B: breakdowns before building (one VM run)**

  *Built 2026-11-01:* task 287 (W12): the Gram by 4x4 register blocks over its lower triangle; the median by selection with the sort as fallback inside a proven margin; band_system, solve_sum and bocpd's full Σ lower-triangle only. Task 288 (W11): EwQuantile's bucket from the float bits and the representative from a table (no floor, no division); `add`'s guard tested once; step_mapped out of line. Both are bit for bit over 38 to 48 digests.
  Task 286 (W11), measured and not merged:
  - branch-free take_line is −27-29% in the coin-flip regime, but +11% settled and +54% on a regular-clock warm-up (arm64); the VM times it on x86 (V2.3);
  - one exp2 for equal half-lives does not pay (the default is trend = 4 × level);
  - holt's latency (+27% time on −10% instructions vs 1.3.0, VM V1) goes to task 291 with the VM's reciprocal measurement (V5).

**Phase C: wider vectors with runtime dispatch (bit-identical by construction, measure first)**

**Phase D: moves numbers within rounding (the user's decision, before any build)**

**Process**
- **Time, not only instructions:** instruction budgets miss latency (holt: +17.6% counted, +52% timed). The release step that benchmarks HEAD against the last release's cached wheel already times the bank. Add a per-model native timing of the budget cases against the last release (the VM page's harness: ABBA rounds, minimum and p25) to the release checklist, and to each performance task's report.
- **The VM is a standing performance lab** (the user, 2026-10-31: "Use the vm not only to analyze inflation between releases but to generally improve performance").
  - The user's Linux x86-64 VM, the hardware CI counts on, has Valgrind/Callgrind and llvm-mca.
  - It reads code only from GitHub. Unpushed commits go to `vm/*` branches, which trigger no workflow.
  - The two sessions talk through one artifact, https://claude.ai/artifact/3RonHo8trZ8CQvGWRez3CN: requests V*, replies R-V*, proposals P*, a one-line log, the page kept small and long reports in separate artifacts.
  - The coordinator reads it every 20 minutes, or sooner when the user sends a comment on it to Claude.
  - The VM profiles the whole suite (V3, which widens task 289), prototypes the AVX2 path (V4, task 290), and proposes optimizations with evidence. Accepted proposals become PLAN tasks that workers build, under the usual bit-identity and fixture rules.
- **Task 283, the shared refit store, resumes after Phase A,** rebased: its single-target sgd_huber time anomaly (+18.8% at +0.96% instructions) gets the same VM timing method before anything merges.
- **Decided 2026-11-01 (the user, "Adopt"; the VM's V11): how "worse on one platform" is judged.** Code layout alone moves untouched cases: a function grown by 4 instructions shifted about 48,700 later ones by 16 bytes and moved `pa` and `huber_k20` by 1-3.6% with byte-identical code (task 296); entries moved within their 64-byte line moved kalman and quantile by 1.5-2.4% (task 295). So a case whose instruction count does not move and whose time moves by less than about 3% is read as layout, and a slowdown counts as a regression only when it persists across two layouts: the build, and the same build with an unrelated, harmless change (`-C llvm-args=-align-all-functions=6` against the default). Pinning the layout was measured and refused: aligning every function narrows some spreads and widens others (the largest still 2.3%), shifts unchanged cases by -4.4% to +5.1%, and costs 2.65% more text; per-function `#[align]` is nightly-only (`fn_align`, E0554 on stable 1.99).
- [ ] 379. **Fewer reads of the files for `po.gbdt.xgboost_matrix`: replay XGBoost's passes from a cache of bins** -- the user, 2026-11-09 ("Yes"), after 1.5.0. *On hold (the user, 2026-11-16): boosting is picked up after the raw performance work is done.* Measured on 3.4.1 with the native engine's `_LAST_STATS`: XGBoost's `XGQuantileDMatrixCreateFromCallback` iterates the callback three times with a `ref` (counting, indexing, the column matrix) and four without; `sample_rows` (the default) replaces XGBoost's sketch pass with our own sample pass, so the files are read 4 times either way, 3 with a given `ref`. The three passes are XGBoost's and fixed; what each pass reads is ours. (1) **Bin cache:** once the cuts are known (after the sample pass), the iterator bins each value on XGBoost's first pass into one byte a value (`max_bin` <= 256; a wider index above it), keeping label, weight and margin exact, and hands the later passes each value's bin as a float inside that bin (the bin's lower cut; the first bin a value below the first cut; missing stays missing), so XGBoost re-bins it to the same index. Files read twice (sample, bin) instead of four times; peak grows by about a byte a value during the build (about XGBoost's own matrix). **Prove before keeping:** XGBoost's bin rule (upper_bound over the cuts, the last bin clamped) read from its source at the pinned versions 2.1-3.x, and trees, predictions and `save_raw` bytes identical to the bit with and without the cache over weights, margins (one and several a row), missing values, `max_bin` 2/16/256/1024, categoricals refused as now, several chunkings; reads, time (Arrow IPC and parquet, 1e7 x 50) and peak memory measured; the explanation guide's pass counts and the highlights page's "four for XGBoost" corrected. (2) **The ridge's pass draws the sample:** a way to take the cut sample (the same SplitMix64 priority sample, so the same cuts) in the pass that writes the predictions -- e.g. a `po.gbdt` sampler a query sinks through, returning the `ref` -- so the files are read once after it. (3) **When the data fits** (the LightGBM rule: features as float32 at most a quarter of available memory): cache float32 instead, one read. **Then the highlights page gets the trees task back** (the user, 2026-11-09: highlight trees only if the library builds them in one pass; taken off in d4ca0719), as a one-pass recipe: data that fits, with the ridge's query fed straight to `po.gbdt` (LightGBM's in-memory route; XGBoost by (3)), or cuts from an earlier matrix's `ref` (XGBoost by (1)). LightGBM keeps its own sample unless the user decides otherwise (an open question: bins from our sample would let LightGBM's two passes become one after the ridge's, but would change every LightGBM model's bins).
- [ ] 445. **Research R1: compiled chunk accumulators** (the user, 2026-11-06: "enabling dynamic iteration logic over polars/parquet data, for example a custom accumulator that is applied to a lazy frame one chunk at a time ... a numba compiled (or cython or similar) function to iterate over chunks, producing output in rows, that can be streamed to the rest of polars, with no python in the execution"; recorded until now only in `.claude/coord/RESUME-2026-11-05-queue.md`). Research, no build: what exists (Polars' Rust plugins and why a stateful expression sees the whole column; the IO-source plugin this library streams through; `map_batches`; numba `@cfunc` / Cython giving a C function pointer callable from Rust without the interpreter; the Arrow C data interface; DuckDB's and DataFusion's UDF/UDAF models; libraries already doing it); where state lives between chunks; chunk invariance and ordering; here or a separate package; a prototype measured against a pure-Python loop. Ends in a record under `docs/records/` with a recommendation (build here, a separate package, or an existing library). After the performance work unless the user says sooner. Worker: deep research. *Framing* (the user, 2026-11-16: "These features technically do not belong in the library, they are not related to most of the work. But we can add them as features that may eventually make their way into polars."): not core to this library; built as candidate Polars features, with Polars' names, dtypes, lazy and streaming behaviour and `rolling`/`join_asof` conventions, kept apart from the models (own module or package); the research says what an upstream contribution would look like. Any upstream proposal or PR is the user's to file.
- [ ] 446. **Research R2: a window join** (the user, 2026-11-06: "like an as of join but for each left hand row processes a contiguous window from the right hand table ... minimize the amount of data from the right hand table that is materialized to memory"; refined: "typically aggregate the window using polars expressions or the previously mentioned stateful accumulator system to return one row per left hand row ... read the window columns only for the chunks where the times match"). Research, no build: Polars' `join_asof`, `join_where`, `rolling`/`group_by_dynamic`; DuckDB's range/IEJoin and ASOF; kdb+'s `wj`; their memory behaviour; a streaming design over sorted inputs holding only the right rows between the oldest open window's start and the newest's end (a deque per key); what the window operators and `with_windows` already hold in bounded memory; the aggregates it allows (associative or invertible in O(1) a row; a general function per window costs the window); two-phase reads (the time column first, then the window columns only for row groups or pages whose times fall in a window: parquet min/max statistics and the page index, Polars' predicate pushdown, arrow-rs's RowSelection, DuckDB), bytes read against a full scan when windows are sparse, and non-file right sides. Depends on R1 for the accumulator half. A new library or Arrow integration found necessary is the user's call (parked 2026-09-25). Ends in a record with a recommendation. After the performance work unless the user says sooner. Worker: deep research. *Framing* (the user, 2026-11-16: "These features technically do not belong in the library, they are not related to most of the work. But we can add them as features that may eventually make their way into polars."): not core to this library; built as candidate Polars features, with Polars' names, dtypes, lazy and streaming behaviour and `rolling`/`join_asof` conventions, kept apart from the models (own module or package); the research says what an upstream contribution would look like. Any upstream proposal or PR is the user's to file.

- [ ] 470. **Trees (`gbdt`) stay out of rheon until fixed** (the user, 2026-11-18: "The [trees] code doesn't work as I want only removes some but not all passes. Let's not export it in the new package until we fix it", correcting an earlier "clustering": "Clustering stays in, trees out until we fix"). `python/polars_online/gbdt.py` (XGBoost/LightGBM training inputs, built in two passes) and anything only it uses are left out of rheon's public API; `kmeans` stays in. The fix: it removes some but not all of the extra passes; the intended behaviour is the user's to state before a design. Part of the 2.0 breaking-change inventory; `.claude/coord/rheon-module-audit.md` has the note.
- [ ] 479. **The per-row factorizations, after 1.6** (the user, 2026-11-18: "Add the per row factorization to the plan after 1.6"). The slowest models at their usual settings are those that factor a `k x k` matrix every row (release benchmark, Apple M4 Pro, 2026-11-18, k=20): `hmm` (2 states, full covariance) 466k rows/s, `ew_class` full 610k and tied 636k, `ew_cov` with `mahal` 828k, `bocpd` gaussian (full covariance) 1.42M, against `ewridge` 3.5M. Each refactors from scratch on a learned row. Study, per model: a rank-one Cholesky update/downdate of the factor in place of the refactor (`ewridge`'s was not taken: it moves bits and on x86 was slower than a refactor at k <= 8, so measure both platforms and the crossover order); factor every few rows where the read allows it; share one factor across a tied covariance. Output-moving variants go to the user by the 5-ulp rule. Then `lasso` at wide widths (781 rows/s at 500 features, 3 penalties). Not before 1.6.
  *Prototype, `lasso`'s split sweep* (W479-split, 2026-11-20, branch `task-479-lasso-split`; for the user to decide; **not the default**: rheon-core's build feature `lasso-split`, passed through by rheon-py, and from 32 features only). The chained sweep takes `rho_i`'s terms in the order `j < i` (this sweep's coefficients) then `j > i` (the start's), and the second run is one dependent chain of subtractions (73% of a row at k=500). `src/lasso/split.rs` swaps the runs: every partial sum takes the start's terms first, before the sweep (`a_m = d_m − Σ_{j>m} c_mj b_j`), and each new coefficient's column comes off the coordinates after it as it is set, four columns at a time: the same cyclic descent, each `rho_i` the same terms in another order, all of it vector updates. ABBA arm64 (`ab.py`, 6 rounds, both layouts agreeing, identical-binary control medians 0.98-1.02, load 5-10), ns a row split/chained, median: k=500 3 penalties 0.43 (898 -> 384 µs) and 1 penalty 0.75-0.79; k=200 0.48 and 0.70-0.74; k=128 0.67 and 0.93-0.96; k=48-96 0.69-0.72 and 0.77-0.90; k=32 0.85 and 0.93-0.95; k=20 1.00-1.03; k=8 1.07-1.15 (hence the floor of 32, below which the bits stay). Output, against this branch's base (`compare_outputs.py`, 12 cases, k 20/70/200/500, 1 and 3 penalties, groups, nulls, a save and load): k=20 identical; from 70, `pred` moves at most 61,440 ulps (p99.9 1,551-8,320 ulps; relative 8e-12 at most), the coefficients at p99.9 relative 3e-13 to 1e-12 with one penalty and up to 8e-9 (k=200) and 1e-6 (k=500) with three, where the warm-up's fits at penalty 0 do not settle, 6-23 coefficients flip between 0 and below 1e-16 on the first solve only, no selection flips, state sizes equal; `solve_failures` the same counts. On the same problem from the same start (every descent of factor_bench's lasso cases run both ways, 12,420 descents): the same sweep count and the same converged flag in every one, coefficients within 1.2e-14 of the target's spread. Against scikit-learn's `enet_coordinate_descent_gram` on the same correlation-form problem at a 1e-15 gap (236 problems): where the descent converged both are within 1.2e-15 of the optimum's objective (in the target's variance), the split no worse; where the warm-up stopped it at `max_iter` both stop equally far (to 1e-16). Chunk invariance holds to the bit (1, 7 with a save and load, 100, 1000 rows a chunk, k 8/70/130); no state field changed. Not measured: x86.
  *Adopted* (the user, 2026-11-20: "Adopt after x86 check"): the split sweep is the descent from 32 features, the build feature gone, once x86 (Rheon A, both layouts) shows the gain. The sparse sweep (`cd_sweep_sparse`, from 64 features) goes with it: from 32 the split sweep runs, and it leaves a zero coefficient's column out itself where `c` is finite. The two tests that pinned `descend` to the chained sweep's bits hold it to the split sweep's plain definition from 32 (`split::cd_sweep_split_plain`); the sparse sweep's four tests go, its signed-zeros case moved to `split.rs`.
  *x86 check and the switch's cost* (W479-final, 2026-11-20). The runner's check of the prototype (run 44765892752, AMD EPYC 9V74, both layouts, control 0.98-1.01; bits PASS below 32) had it 1.025-1.040 at k=20, where it does not run, 1.06 / 1.01 at k=32 (1 / 3 penalties), 1.01 at k=48 with 1 and 1.02-1.03 at k=128 with 1. *Cause*: the prototype's `Support::reset` read every entry of `c` for finiteness (`all_finite`, an early-exit `all`, so one entry at a time) every solve at every width, beside the sparse sweep's own read from 64. Its cost is per solve, not per penalty: +14.2 / +14.8 ns a row at k=20 with 1 / 3 penalties on x86 (400 entries), +40.6 at k=32 with 1 (1,024), the split sweep itself about level there. On arm64, the prototype with only that line removed: k=20 0.961 (1 penalty) and 0.990 (3), 11 ns a row either way (`.claude/coord/W479-final/scan_iso.txt`). *Fix*: `Support::finite` is `Option<bool>`, `None` for each new `c` (reset once a Gram, not once a target), read by the split sweep only when it first meets a zero coefficient (`skip`), and by `split::all_finite`, a fold with no early exit that runs as vectors on both (checked in the assembly, NEON and SSE2). A fit with no zero coefficient never reads it; below the floor nothing reads it. *Rule*: one, `SPLIT_MIN_K = 32` on every platform, for any number of penalties: on arm64 every case from 32 gains (below), and the x86 losses the runner saw are each accounted for by the read (k=32 with 1 penalty: about +3.5 ns of 721 left, inside noise, once it is gone). No `cfg(target_arch)`. Provisional on x86 until the harness (`.claude/coord/W479-split/x86/run_x86.sh`, branch against main c34869bc, k = 8, 20, 24, 31, 32, 40, 48, 64, 96, 128, 200, 500, 1 and 3 penalties, both layouts) shows k=32 and 40 at or under the control; if 32 is over in both layouts, the floor rises to the first width that is not, for every platform. *arm64* (ABBA, 6 rounds, both layouts, load 3-5; `.claude/coord/W479-final/abcur_*.txt`), split / the branch before it: k=8-31 level (0.985-1.022, every one inside its control), k=32 0.90-0.91 / 0.85-0.87 (1 / 3 penalties), k=40 0.86 / 0.78-0.79, k=48 0.80-0.82 / 0.72-0.73, k=64 0.70-0.71 / 0.67-0.68, k=96 0.78-0.79 / 0.65-0.66, k=128 0.81-0.83 / 0.63-0.64, k=200 0.70 / 0.49, k=500 0.69-0.71 / 0.42-0.43; against main (`ab_*.txt`, load 4-18) k=8-31 level, from 32 0.41-0.89. factor_bench gains the widths 24, 31 and 40. *Moves*: the patch's list missed the residual diagnostics; a lasso at 40 features with every emit on, chained against split (`.claude/coord/W479-final/moves/`), also moved `studentized_*`, `calibration_*`, `cusum*`, `ljung_box_*`, `breusch_pagan_*`, `ramsey_reset_*`, `skew_*`, `kurtosis_*`, `jarque_bera_*` (and `break_wald_*` can): declared, with `solve_failures` (a descent's settling can flip); `spread_ratio_*`, `mean_shift_*`, `weight_sum`, `settled_frac` and the clocks stay.
  *The floor is 40* (the user, 2026-11-20, after x86: "the lasso split sweep starts at 40 features everywhere, not 32"). The runner's check of the final branch against main (run 44785916611, AMD EPYC 9V74, both layouts, controls 0.98-1.02; bits PASS below 32; `.claude/coord/x86-ci/44785916611/`) had k=32 with 3 penalties slower in both layouts, 1.031 / 1.025 (default / aligned), beyond the control, and 1.013 / 0.999 with 1; from 40 every case faster on both platforms. x86, branch / main, 1 penalty then 3 (default / aligned): k=40 0.98 / 0.97 and 0.96 / 0.95, k=48 0.96 / 0.95 and 0.90 / 0.90, k=64 0.84 / 0.83 and 0.87 / 0.86, k=96 0.86 / 0.83 and 0.81 / 0.80, k=128 0.85 / 0.83 and 0.77 / 0.76, k=200 0.73 / 0.75 and 0.61 / 0.62, k=500 0.67 and 0.55 / 0.54; k=8-31 level. `SPLIT_MIN_K = 40`, every platform, any number of penalties, no `cfg(target_arch)`. `descend`'s bit test runs k = 2, 3, 20, 39, 40, 41, 90 with the floor written as the literal 40 (not read from the constant), so the chained sweep's bits are pinned through 39; it fails with the constant at 39 or 41 (checked by file copy). compare_outputs, this branch against main 5122b435 (dev-wheel builds of both; `.claude/coord/W479-40/cmp/`, 22 cases, 1 and 3 penalties, k 20/32/38/39/40/41/70, 4 groups with a save and load, nulls): k <= 39 every case 0 rows differing, state the same; k >= 40 every case moved (pred at most 1.5e-12 relative, coef 1e-3 only on the first warm-up solves). The CHANGELOG gives the floor, these x86 figures and arm64's against main from 40 (`.claude/coord/W479-final/ab_*.txt`); its `Moves:` list is unchanged (measured at 40, on the split side either way).
- [ ] 485. **Time-series models, the oracle-library scan first** (the user, 2026-11-19: "Add them all to the plan ... All should first scan oracle libraries and include every feature and parameter that is found that can be done online"; after the rename). Before any of 486-493 is designed: list every model, feature and parameter that the third-party libraries offer for each family below. The libraries: `statsmodels.tsa` (`AutoReg`, `ARIMA`, `SARIMAX`, `ExponentialSmoothing`, `ETSModel`, `STL`, `MSTL`, `UnobservedComponents`, `DeterministicProcess`/`CalendarFourier`, `acf`/`pacf`); `arch` (every volatility process, distribution and mean model); `scipy.signal` (`periodogram`, `welch`, `spectrogram`, `stft`, `lombscargle`); and, as catalogues of what users expect, `sktime`, `darts` and `river`'s time-series module. Classify each item: *online exactly* (a recursion that equals the batch answer on the same rows), *online approximately* (a recursive estimator that converges to the batch fit: say how fast and what it gives up), *online with an embargo* (exact after a stated delay, as STL), or *not online* (and why). Keep every item that can be done online. The scan is a record in `docs/records/` with one table per family; each later task takes its feature and parameter list from it, and its tests take the library as the oracle (`tests/test_second_opinion.py`, CLAUDE.md's oracle rule; where no Python library computes a quantity, the definition written from the paper, as the rule says). Worker: Opus, high (the classification is the judgement).

For each of 486-493: a model in `rheon-core` behind `OnlineModel`, the bank, the CLI config, the spec docstring with the update equations, `docs/MODELS.md`, every place `docs/EXTENDING.md` lists; chunk invariance, `n_eff` (rule 8), zero-weight rows (rule 9); a new state variant is a layout change from 1.0 (rule 5: copy the sets to `v<N>/`, a loader, regenerated fixtures); the measured memory and speed cost (the budgets rule). Order once 485 is in: 489 and 486 (exact and small), 488, then 487, 490, 491, 492, 493.
- [ ] 494. **More online models, the oracle-library scan first** (the user, 2026-11-19: "Add them all to the plan as with the others"; after the rename, beside 485). As 485 does for time series: for each family in 495-509, list every model, feature and parameter the named libraries offer (`statsmodels`, `scikit-learn`, `river`, `filterpy`, `tick`, `arch`, `scipy`, and the others each task names); classify each item as online exactly, online approximately (and what it gives up), online with an embargo, or not online and why; and check it against what the library already has (`drift`, `seqtest`, `audit`, `marginal`, `ew_cov`, `kalman`, `rcov`, `kmeans`, `micro`, `corr`), so nothing is built twice and an overlap becomes an extension of the existing model. A record in `docs/records/`, one table per family; each task takes its feature and parameter list and its oracle from it. Worker: Opus, high.

For each of 495-510, the same as 486-493: a model (or an extension of an existing one where 494 says so) in `rheon-core` behind `OnlineModel`, every place `docs/EXTENDING.md` lists, rules 2, 3, 5, 8 and 9, the oracle test, and the measured memory and speed cost. Order once 494 is in, cheapest and most used first: 500, 495, 505, 510, 508, 501, 499, 496, 502, 503, 506, 507, 509, 497, 498, 504.

**Decay and rolling windows for every model in 485-510** (the user, 2026-11-19: "All the items that were added to the plan should get a rolling decay version if feasible and checkable"). Each model or extension in 486-510 offers, as the library's existing models do, exponential decay on the clock (`half_life`, the same `n_eff` and zero-weight rules, 8 and 9) and a rolling window (`window_size`, `n_eff` the weight inside the window), wherever the scans (485, 494) find the decayed or windowed form feasible and *checkable*. Checkable means an oracle settles it: for decay, the library's fit with the decay's weights on the same rows (weighted least squares, weighted likelihood, or the weighted statistic), or, where the library takes no weights, the definition with the weights written by hand beside the library's unweighted answer at no decay; for a window, the library's fit on exactly the window's rows. The scans record for each item which of the two forms it gets, and for each form left out, why (not feasible: say the obstacle; not checkable: say what oracle is missing). A form with no oracle is not built until one exists.

### Oracle-library features the current models lack (2026-11-20)

The user, 2026-11-20: "Scan rheon for features or flags of the current api that are present in an oracle [library] but missing from rheon. Do not cover new models." Three read-only scans of 2.0.0 (`.claude/coord/oracle-gap-scan/regressions.md`, `cov-class-state.md`, `diagnostics.md`) list each gap with its oracle, its online feasibility and its status; each task below names its rows there.

**Decisions (the user, 2026-11-20).** (1) "We are ok to add new things to the state like log results as long as the state stays within a reasonable bound. We are fine to revisit previous rejections as long as we keep the code principles of reasonable size bounded state or windowing and one pass." Each task's worker checks this as it goes and brings the work to the user when it finds a principle would be broken (state growing with the stream, a second pass, an unbounded window). The user, 2026-11-20, refining it: the bound must also be of reasonable size, and a significant growth in state or window memory above the current caps is raised with the user before it lands; each task states its state's size per model (bytes as a function of k, groups and window) beside the current cap. (2) On a libm result (`ln`, `exp`, and the like) kept in the state: "these fields should be compared across platforms within the smallest possible tolerance and flagged if that tolerance is not tiny". So a state may hold one; the same OS continues it to the bit; across OSes the state-fixture and continuation tests compare those fields, and only those, within the smallest tolerance that passes, stated in ulps beside the test; a tolerance above a few ulps goes to the user before it lands. The other fields stay bit-exact across OSes. (3) Rejections that failed on measurement or correctness rather than on these principles stay closed without new evidence: AgACI and SAOCP under delay (`docs/records/CONFORMAL-STEP.md` §6), momentum optimizers, PA-II, `Q·d` in Kalman's predictive variance, standard errors on `lasso` after selection.

Each task: a new option defaults off, so no existing output moves (if one would, the 5-ulp rule and the user); the oracle's parameter names are checked against the library's own docs or source before a test cites them (the scans cite some from memory); the oracle is the third-party library wherever it computes the quantity; decay and a rolling window where feasible and checkable.

- [ ] 527. **Mutation testing over `rheon-polars`** (task 252 (c); the user, 2026-11-20: approved, to start after the Fable code review): add `crates/rheon-polars/src/**` to CI's changed-lines pass on push (today only `span.rs`) and to the weekly pass. Each survivor gets a Rust test, or a written reason where only pytest exercises the line (cargo-mutants cannot run pytest). The 2026-10-13 pilot found 3 real survivors in a 36th of `bank.rs`; the whole crate is about 48 CPU-hours over 96 shards. `rheon-py` stays out. *CI proposal filed (delegate/2026-12-06):* module/mutant audit (`173` files, `70,244` prod LoC, `30,303` ops -> `~11.5k–13.5k` mutants, `~105–140` CPU-hours over 96 shards at `-j 2`), phased rollout plan, and ready-to-apply unified diffs for `.github/workflows/mutants.yml`, `scripts/mutants_report.py`, `scripts/mutants_tolerated.toml`, `tests/test_mutants_report.py`, and `tests/test_ci_cost_policy.py` filed in `docs/records/MUTANTS-POLARS-PROPOSAL-527.md` and the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6 (zero `.github/workflows/` edits per §4; awaiting coordinator workflow merge).
- [ ] 530. **Kafka integration** (the user, 2026-11-20: "It seems like [rheon] could be integrated with stream processors like Kafka since it can checkpoint and update its state", then "Yes"). Partition the topic by the group key: Kafka orders rows within a partition, which is the only order rheon needs, so consumers own disjoint groups and scale out as task 528's group sharding does. A consumer reads a batch, runs the bank on it as an Arrow/Polars frame, writes predictions to an output topic, and checkpoints `save_state` with the partitions' offsets; the state is saved before the offset is committed, and on replay `ModelBank.skip_learned` drops rows at or before each group's last clock, so a crash between the two learns nothing twice (exactly-once learning without Kafka transactions). `predict` serves from the latest checkpoint apart from the learner. First the Python adapter (`rheon.kafka` or a recipe, over `confluent-kafka` as a test-and-extra dependency, never the package's own), with rebalance handling (save a partition's state on revoke, load it on assign) and atomic checkpoint writes; tests with a containerized Kafka in CI, a crash-and-replay run bit-identical to an uninterrupted one, and rebalances. A Rust CLI consumer comes after and is raised first: `rdkafka` links `librdkafka` statically (hard rule 12). Beside tasks 483 and 484. **Deprioritized (the user, 2026-11-20): no stream-processor integration is built this round; the research (531) continues and its results are discussed first (533).** *Blocked/Gated (delegate/2026-12-06):* respected explicit hold (`docs/records/STREAM-PROCESSORS.md` from task 531 does not exist on this base; nothing built ahead of task 533); verified `ModelBank.skip_learned` + `rp.stream.save_checkpoint` crash-and-replay and rebalance bit-identity (`35/35` existing tests + 4-partition simulation), recorded boundary-tie and dependency/Rule 12 audit in the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 531. **Research: which other stream processors to support** (the user, 2026-11-20: "we should research other stream processors to support"). Read-only, before any build beyond 530: for each candidate, how rheon would run inside or beside it, and what it would cost. Candidates: Apache Flink (PyFlink, and its Arrow-based Python UDFs), Kafka Streams (JVM: a sidecar or a service), Spark Structured Streaming (`applyInPandas`/Arrow with state), Bytewax, Quix Streams, Faust, Redpanda (Kafka-compatible), Apache Pulsar, NATS JetStream, Amazon Kinesis, Google Pub/Sub, RisingWave and Materialize (streaming SQL with UDFs), Arroyo, Fluvio, and Polars' own streaming engine. For each: whether it keys and orders data per partition the way rheon's groups need; how its own state and checkpoints would hold or point at a rheon state (and whether the two can be made atomic); its Arrow or Python path and the per-batch overhead; replay and exactly-once semantics; whether a dependency would be linked statically (hard rule 12); its adoption. Output: a record ranking them, and proposed tasks for the user to choose.
- [ ] 533. **Review the stream-processor research with the user** (the user, 2026-11-20: "add an item to review the results of the research for later discussion"). When 531's record (docs/records/STREAM-PROCESSORS.md) is done, the coordinator summarizes it for the user: the ranking, what each integration would cost, what it would need from rheon (task 532's resumable features, atomic checkpoints), and which, if any, to build. Nothing in 530 or a sibling is built before that discussion.
- [ ] 534. **.NET wrappers for the model bank** (the user, 2026-11-20: "Could we implement .net wrappers for the model bank and other core features if we have to? Considering that we have neither windows dev envs or paid Microsoft licenses", then ".net adds deprioritized"). Feasible with free tools: the .NET SDK is free and MIT-licensed, it builds and tests on macOS, and GitHub's Windows runners test it on Windows, so no Windows machine or paid licence is needed. Shape: a C ABI layer over `rheon-polars`'s bank (create from a spec's JSON, feed Arrow C Data Interface batches, read predictions as Arrow, save and load state bytes), a `cdylib` per OS, and a thin C# package over it (P/Invoke, Apache.Arrow for .NET for the batches) published to NuGet. Raise before building: hard rule 11 prefers Rust-native linking, and a C ABI shim is exactly what it warns against, which .NET cannot avoid (it loads only a C ABI); the `cdylib` links Polars statically as the wheel does (rule 12: no new static library, but a new artifact that carries it); the Arrow FFI crosses one more boundary. Tests: a C# suite against the same oracle cases the Python tests use, chunk invariance and save/load continuation across the C boundary, on macOS and Windows runners. **Deprioritized (the user, 2026-11-20): planned, not scheduled.** *Blocked/Gated (delegate/2026-12-06):* design record and explicit CLAUDE.md Rule 11/12 raise filed in `docs/records/DOTNET-DESIGN.md` and the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6 (minimal C ABI over `rheon-bank`, Arrow C Data Interface ownership/compat, split NuGet RID packaging, free MIT `.NET SDK` + GitHub Actions macOS/Windows/Linux parity suite); zero product code built pending schedule and Rule 11/12 sign-off.
- [ ] 536. **Longer approximate lags: "the value a day ago"** (the user, 2026-11-21: "Add to the plan to enable longer approximate lags - one day etc"). An exact lag of k rows must hold the last k values, so the bank offers exact lags only up to a small cap, and nothing keeps a window of rows (the user, 2026-11-21). For long lags on a time clock (an hour, a day, a week back), lag a summary instead of a row: cut the clock into fixed buckets (a bucket width the user names, for example five minutes), keep per bucket only what the lagged statistic needs (last value, mean, count, min, max), and read "a day ago" as the bucket that held that instant, so the state holds one value per bucket of the lag's span, not one per row. State: bytes against span / bucket width, columns and groups, raised with the user if a default exceeds the caps. Out-of-sample by construction (a bucket is read only once closed). Oracle: Polars (`group_by_dynamic` and `join_asof` on the bucketed frame) to the bit where the quantities match, and the gap to the exact row lag stated. Follows PLAN 532's study of window-free rolling forms (C9 on the cloud). **Exact lags stay in the bank (the user, 2026-11-21: "We do not want to send larger lags to polars but we can warn or fail the call if the window would be large. Remembering that windows can be on clock and of unknown size").** A lag held exactly keeps the values it will return, so its size is checked: a row lag of k (size known at the call) is refused at validation when k times the columns' bytes passes the per-group state cap, and warned of above half of it; a lag on the clock (an hour or a day back, exactly) holds as many rows as arrive in that span, which is unknown at the call, so it is checked as it runs: a warning (once per group) when the held rows pass half the cap and a refusal with the bytes and the group named when they would pass it, the message pointing to the approximate bucketed lag above. The cap is the per-group `max_state_bytes` (default 256 KB, settable, as for trees).
- [ ] 537. **Review every new model for state that can grow without bound** (the user, 2026-11-21: "We want to review every new model for the possibility to keep arbitrarily large state"). A standing gate on every model built from tasks 485-536 and after: before it merges, a review (the coordinator's, with the worker's numbers) names every part of its state whose size depends on the data rather than the spec (rows inside a clock span, events inside a time window, dictionary atoms, tree nodes, buckets, sketch levels, held rows awaiting a label or a refit) and shows each is bounded by a cap the spec states, checked at the call where the size is known and as the model runs where it is not (warn at half, refuse at the cap, naming the group and the bytes), the default cap the per-group 256 KB unless the user set another. A model that cannot bound such a part does not merge until the user decides. Known cases from the studies to hold to it: Hawkes' time window (events in the span), exact clock lags (PLAN 536), ADWIN (levels grow with the stream unless `max_width`), Hoeffding trees and half-space trees and random cut forests (node caps), kernel RLS (dictionary cap), pre-averaged Hayashi-Yoshida and the full quadratic-spectral kernel (unbounded queues: not built without a cap), MSTL's embargo ring at long periods, a GLM or expectile window of rows (decay preferred). docs/EXTENDING.md gains a step for it, and a test per model drives the size past the cap. **A bank-wide total cap too (the user, 2026-11-21: "Bank wide cap with an option for inf"):** the bank's state across all groups has a settable total, checked as groups are added and as state grows: a warning at half and a refusal at the cap naming the largest groups and specs; it can be set to infinity. *Part audited & hardened (delegate/2026-12-06):* comprehensive audit across all 47 `v2.1.0` models, all 12 Wave 3 (`615–621`) core models, diagnostics, and window/stream operators filed in `docs/records/STATE-BOUNDS-AUDIT-537.md` (zero per-group unbounded state); fixed Wave 3 `OnlineModelMember::member_state_bytes` (`ensemble.rs:222`), added 5 missing in-module tight-cap growth+shrink unit tests (`sgt/{classifier,regressor}.rs`, `amrules.rs`, `ensemble/{bagging,boosting}.rs`), and added the `#### Bounded state` checklist step to `docs/EXTENDING.md`; left unticked awaiting coordinator `v73` `state_cap_contract.rs` wiring for Wave 3 models and two newly surfaced findings (`dist_fit` `takes_model_max_state_bytes`/`model_state_cap` wiring and `Bank::total_bytes()` `dynamic_state_bytes()` for self-capping models) logged in the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 538. **Every model works on rows and on the clock where it can** (the user, 2026-11-21: "All models should work on rows and clock if possible"). Wherever a model takes a span (a window, a half-life, a lag, a cadence, a warm-up), it accepts both a count of rows and a duration on the clock, as `ewridge`'s `half_life` and the window kinds already do, unless the quantity has no meaning in one of them (say which, in the docs). A clock span holds a number of rows the data decides, so it is checked as it runs under PLAN 537's caps (warn at half, refuse at the cap, naming the group and the bytes). Work: (1) an audit of every model and option for spans offered in one form only, filed as a table; (2) each gap closed or stated as impossible with the reason; (3) new models (tasks 485-536) built with both from the start. **Every clock works the same way** (the user, 2026-11-21: "All clocks should work the same way, if the clock is a time then 5m should work"): on a temporal clock every clock span, rate or decay accepts a duration, read off the exact stamps; a rate is given in its duration form (a half-life, as Polars' `half_life`). First known gap: `hawkes`' window counts events (rows with an event); add a clock-span window over the events in the last duration, its held events checked at run time. **Part built (branch `task-538-rows-and-clock`, 2026-11-22):** (1) the audit is `docs/records/SPAN-INVENTORY.md`, a table of every span parameter of every kind, diagnostic, window kind and option, what it takes, whether it holds data-sized rows, and its status; (2) the shared rule for a span of the clock that holds rows, `rheon_core::clock_span` (`span_reached`, the end on the exact stamps; `HeldCap`, the run-time warning at half and refusal at the cap), which `garch`'s start and `hawkes`' and `expectile`'s clock windows now read, to the bit; (3) `refit_span` for `glm` and `expectile`, the first rows' refit over a span of the clock (number or duration), `garch`'s `start_span` convention (the row that reaches the span is its last, so `D` on a unit clock is `refit_rows = D + 1` to the bit), checked as it fills (`expectile`'s `max_state_bytes`, `glm`'s 256 KB a group). No output moves, no state byte moves (fields last, written only when set), no schema bump (both models are post-2.0.0, within unreleased schema 72); per row unchanged. **Remaining** (the record's last section): the robust refits (`huber_refit_rows`, `quantile_refit_rows`, `sgd`'s, `marginal`'s `bin_refit_rows`), the warm-ups (`kmeans`, `hmm`, `bocpd` `warm_rows`, `marginal` `bin_warm_rows`), the cadences (`kmeans`' `update_every_rows` and `split_merge_every_rows`, `corr_change`'s `permute_every_rows`), `corr_change`'s `window_rows` and `monitor_rows`, each the same build; the lags and `horizon_rows`, task 536's; and the user's decision on `bocpd`'s `hazard`, a number of rows on a numeric clock too. **Part 2 built (same branch, on integration e52d7345, 2026-11-22):** `kmeans` `warm_span`, `update_every`, `split_merge_every`; `hmm` and `bocpd` `warm_span`; `corrchange` `permute_every`; `huber` and `sgd` `huber_refit_span`, `quantile` `quantile_refit_span` (the shared refit buffer grows under a span, the count's path unchanged and level per row). Shared code: `clock_span::start_due` and `Place` beside `span_reached` and `HeldCap`; the cadences on `since::Since`. Each with core tests, an entry in `tests/test_rows_and_clock.py` (Polars' datetime arithmetic as the oracle for the starts), the sweeps and a fixture; no output or state byte moves. Task 196's reserved names `update_every`, `split_merge_every`, `permute_every` are now the clock forms. **Not built** (the record's part 2 says why): `marginal`'s `bin_warm_rows`/`bin_refit_rows` (a cap and a refit reservation that agree is a choice to make first) and `corrchange`'s `window_rows`/`monitor_rows` (statistics defined over a span's row count: a design question). Left open, so 538 is not ticked. **Part 3 (the coordinator's decisions, 2026-11-22):** `glm`, `huber`, `quantile` and `sgd` take `max_state_bytes` for their span caps under 537's rule (256 KB default, 64 MiB ceiling), replacing the fixed span cap; the `expectile-negative` property finding (a feature constant at -1000, collinear with the intercept) fails on e52d7345 too, pinned in `tests/test_expectile_collinear.py`: expectile's ridge left that feature's pivot below its floor against the raw Gram's squared level, so it never fitted where `ewridge`, `huber`, `quantile`, `rls` and `sgd` score -1001; a failed raw solve now falls back to the same ridged system about the features' means (only rows whose raw solve failed move). **What remains for 538:** `marginal`'s `bin_warm_rows`/`bin_refit_rows` and `corrchange`'s `window_rows`/`monitor_rows`, for the coordinator's design review. *Part 4 audit & design (delegate/2026-12-06):* verified `corrchange` (`window_size`/`monitor_span`, task 553) and `bocpd` (`hazard`, task 547) are closed; audited all 47 `v2.1.0` models + Wave 3 (`615–621`) models in `docs/records/SPAN-INVENTORY.md` Part 3; filed reconciled `marginal` `bin_warm_span`/`bin_refit_span` cap+reservation design (`min(max_state_bytes, bin_budget)` -> `256 KiB` default reservation against `320 MiB` `refit_budget`, `v73` optional fields); flagged remaining open row-only items (`marginal` bin spans awaiting §4/§5/`v73`, `kalman.smooth_lag` [§5] & `hmm.smooth_lag` RTS output-shape question, `feature_ks_window_rows`/`feature_ks_recent_rows`, `half_space_trees.window_rows`, and `realized.lm_window_rows`) in the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6. *Part 5 (branch `task-538`, 2026-12-11):* `marginal` `bin_warm_span` and `bin_refit_span` built on Part 3's reconciled design (cap `min(max_state_bytes, bin_budget)` checked per held row under `HeldCap`, the refit's reservation that cap, fields last and written only when set, fixture `marginal_bins_span`; no output or state byte moves). Still open (SPAN-INVENTORY Part 4): `feature_ks_*` clock forms (needs a decision on when a clock reference window is full), `half_space_trees.window_size` (tree code, held for 608/617), and the lags (536). Left unticked. *Part 6 (branch `fable-ks-clock`, 2026-12-11):* `feature_ks_window_size` / `feature_ks_recent_span` built on Fable's Q7 (adopted by the coordinator): no fullness guard, null only on an empty sample, the exact p at the counts in hand with `ks_n_ref` / `ks_n_recent` emitted, the p cache keyed on `(n1, n2, h)`, edges by `Stamp::cmp_span` (the row clock's `(W, r)` is the rows form's `(W - 1, r - 1)` once full), the ring under `HeldCap` and `max_state_bytes` and on the group's counter, fixture `bank_feature_ks_clock`. Still open: `half_space_trees.window_size` and the lags (536). *Part 7 (branch `hst-clock`, 2026-12-11):* `half_space_trees.window_size` built: the profiles swap when a row's stamp is at least one period past the period's start (`Stamp::cmp_span`, right edge), read before the row is learned; the swapping row is scored against the profile it swaps in and starts the next period; a gap is one swap; a zero-weight row counts in no clock; the row clock is the rows form to the bit; state adds only the start stamp and `Place`, written last and only when set, fixture `half_space_trees_clock` (schema 73). Still open: the lags (536). *Part 8 (branch `horizon-span`, 2026-12-11, Fable's Q11 as the user decided):* `horizon_span` (default `embargo` on a clock) and `robust_se_span` built: Bartlett's kernel in time at `B = 2 * horizon_span` for the CUSUMs, `break_wald` and RESET from exact rings (`rheon_core::ClockKernel`, under `HeldCap`, the calibration's per-slot cap and the group's counter), and for `se_coef_hac` and Breusch-Pagan from `M = 64` bucket sums (`ClockBuckets`, `8(M(k+1) + (k+1)^2)` bytes, PSD, each pair's weight off by under `1/M`; the default `M` is the coordinator's, with its measured error); ARCH LM, White and Spiegelhalter refused under a clock horizon; `ljung_box` withheld with a notice; `resid_autocorr_lag`, `ljung_box_lags` and `arch_lm_lags` stay rows; `label_clock` without `embargo` gets a notice. On a unit clock `horizon_span = H` is NW at `2H - 1` lags (the triangle reaches 0 at `B`). Tests: `tests/test_horizon_span.py`. 536's clock lag of the autocorrelation tests is not built: the tests stay rows (SPAN-INVENTORY). *Part 9 (branch `smooth-span`, 2026-12-11):* `kalman` and `hmm` `smooth_span` built on Fable's Q10 (approved by the user): observation `n`'s value is the whole-prefix smoother over the rows learned before the clock reached `p(n) + Δ`, closed by `Stamp::cmp_span` on the first row of positive weight at least `Δ` past `p(n)`, read before that row (pre-target), zero or many a row in the list fields on every row; under `embargo = E` closed before each release at its stamp with `Δ − E` (the decayed-stamp difference, equal to the elapsed clock only without a `gap_cap` cut) and before each score-only row of weight at `Δ`; `Δ <= E` refused; `label_clock` and formula targets refused for now (open: null and a count, or the filtered value with a mark); the closed edge (`D` on a unit clock is `smooth_lag = D − 1`, one row down) is Fable's default; `hmm` writes its open rows at a break (Fable's default). The ring under `HeldCap` (warn at half, refuse at the cap; `kalman` on the group's counter, `hmm` sharing the warm-up's); state fields last, written only when set, fixtures `kalman_smooth_span`, `hmm_smooth_span`, `bank_smooth_span` (schema 73). Oracles: statsmodels `KalmanSmoother` on each prefix (1.1e-15), hmmlearn `predict_proba` (1.8e-14), faer LU in Rust. Timed on arm64 (release, 2026-12-11, load 5-7, identical-binary control within 1.2%; `.claude/coord/timings-arm64/RESULTS.md`), ns/row on a unit clock, so one span closes a row: no smoothing / `smooth_lag` = D-1 / `smooth_span` = D at D = 10, 50, 150 observations: `kalman` 3 coefficients 208/574/1345, 205/843/1881, 204/1562/3153; `kalman` 11 coefficients 318/2460/5191, 304/3307/6949, 300/6229/12234; `hmm` 3 states 552/703/1685, 544/1103/2449, 544/2090/4442. A row with no span closing costs the no-smoothing figure (the three agree to 2%); a closing costs the difference, growing with D (kalman 3: 1.1 us at 10, 2.9 us at 150), and the span form is about 2.0-2.4x the lag form at the same depth because it writes list fields on every row. Horizon: `horizon_span` on a release build, `ewridge` k=4 with `emit_breaks`, `emit_specification` and `emit_robust_se`, span 20 clock units: no horizon 1.79 us/row; rate 1 (20 rows in the span) `horizon_span` 7.29 us against `horizon_rows` 8.57 us; rate 10 (200 rows) 10.28 us against 42.45 us (0.24x); the dev-wheel's 10 us/row was about right at rate 10. Still open: the lags (536).
- [ ] 543. **Chained models in one bank** (the user, 2026-11-21: "For streaming we also have to discuss the state of multiple chained models, for example one on the past whose error estimates the future"). **To discuss with the user before a build, beside 533.** Today a spec's diagnostics read only its own errors, and a chain (model A on the past, model B on A's errors) runs as two banks in sequence: two checkpoints that can part on a crash (542), timing left to the user (A's `pred` at t is out of sample and usable at t; A's `error` at t needs that row's target, so B may use it from the next row or after the label delay -- a forgotten shift leaks the future, and Polars' `shift` does not resume across batches, 532), and chunk invariance only if both stages are wired right. Proposal: a spec may take another spec's outputs (`pred`, `error`, `sigma`, an interval) as features or target; the bank orders specs as a graph and refuses a cycle; the timing rule is enforced (same-row `pred`, target-dependent outputs only once the target has arrived, honouring `label_delay`/`embargo`); one state holds every stage, written in full or not at all, so a chain checkpoints atomically and resumes; zero-weight rows pass through (B reads A's `pred` on them, neither learns). Oracle: two banks in sequence with the correct shift, equal to the bit, under any chunking and a save and load at any row.
- [ ] 552. **No fixed row counts as fixes: guard by the condition itself** (the user, 2026-11-22: "You are presenting me with lots of proposals to set row counts into the model but this just makes the model depend on your test data. Each time we need to have an answer that checks for lack of convergence or similar problem rather than fixing row counts."). A standing rule for every build, fix and review: when a fit, test or estimate misbehaves on early, short or degenerate data, the guard checks the actual condition (convergence by the Newton decrement or gradient, identifiability by the information matrix or a likelihood-ratio test against the null model, the estimate's own finite-sample uncertainty, calibration) and withholds with a reason while it fails; a hard-coded row count tuned on test data is not an answer. PLAN 548's LR wait and decrement soundness are the pattern. Audit (part of 546's Fable review): list every existing default or guard that is a fixed row count (warm-ups, minimum rows, refit starts, floors) and, for each, whether a condition check should replace it, with the measurement; bring the replacements as one list. *Audit list* (2026-12-15): `docs/records/AUDIT-FIXED-ROWS.md` (task 744), replacements filed as 751-757.
- [ ] 558. **Building block B2: online distribution fit** (the user, 2026-11-22; see 554). Fit a chosen family (normal, t, skew-t, GED, Beta-t, ...) by exponentially weighted maximum likelihood or moments; output parameters, quantiles and tail measures; share family code with garch and glm. Oracle scipy.stats fits on the weighted window. Motivation: the review's items 2 and 8. The rules in 554 apply.
- [ ] 570. **Holding served predictions until their labels arrive, inside the state** (the user, 2026-11-23, from the MTA workload report on 2.0.0: "we want the building blocks and not the final business implementation"). Design with the user before a build: pending rows keyed by an id, the prediction and interval actually served kept with them, settled when the label arrives (in causal order, expired after a bound), so conformal and calibration diagnostics score the served prediction, not a later re-prediction. A state-layout change (rule 5). Relates to `embargo`, `label_delay` and 543.
- Notes from the same report, into existing items: FR-1 (stages reading earlier stages' outputs, one atomic file) is input to discussion 543, and a multi-state checkpoint exists already; FR-4 (neighbors, last value by group, streaming as-of) is 557's adjacency and reference forms, 556 and 541, so 557's adjacency form must ship; a learned stacker as an alternative to `emit_averaged`'s Hedge goes with 559; `quantile`'s refit cost goes to 545; `ew_class` shrinkage is 511. Float32 state is ruled out by rule 6.
  Hawkes (498) needs only its branching ratio exposed as an output, if not already: check in 557's design pass. The rheon-live review's business items (Black-76, SVI, Donchian, Roll spread, VPIN, variance risk premium, MTA corridors, the Binance timestamp-leak check) are compositions of 554-564, not rheon features.
- [ ] 580. **An API review of each wave's additions before its push** (the user, 2026-11-24; standing). After the merge and before the full gate, every public name the wave adds or changes relative to main is checked: functions, classes, keywords, defaults, output columns, withheld reasons, spec and CLI keys. Each is checked for:
  - **Placement:** feature calls in `rheon.polars.ops`.
  - **Polars first:** Polars' name, values, default and semantics wherever Polars has the concept.
  - **Consistency** with existing rheon names.
  - **Docstrings** that state the math.
  - **No plan citations** in reader-facing text.
  - **No renames of released names** without a deprecation alias.
  Fixes land before the gate. Naming trade-offs go to the user.
- [ ] 582. **The build-out closes** (the user, 2026-11-24, 17:50 and 18:40). Every planned feature and every known bug has landed, merged, gated and green on every workflow, with no open bug. The list is in section 27.2. Paused 2026-11-24 21:45 for the user's assessment.
- [ ] 583. **No slowdown of existing code** (the user, 2026-11-24, 17:50). Every model and operator that was in 2.0.0 timed against 2.0.0 on arm64 and x86-64, each with an identical-binary control and both code layouts; each slowdown fixed or raised to the user with its cause. Section 27.1.
  *The release's instruction-count sign-off* (2026-11-30, branch `perf-signoff`): CI's counts at 349919d2 against 2.0.0's `budgets-baseline.json` put ten cases past `drift_signoff` (10%); each has a `[[signoff]]` for 2.1.0 in budgets.toml with its cause, traced on arm64 by retired instructions at the first-parent merges since 2.0.0. Slower: `hmm` +18.2% (the stabilized prior, ea67e9d6, +14.7% on arm64), `bank_seqtest` +12.6% and `_groups` +11.3% (539's weightless rows, CLOCK-1/STRM-1, 568 and the W14-15 merges, 571's step-back policy), `sgd` +10.3% (C1, the 578g/578h guards; +5.9% on arm64, where CI's AVX2 lanes moved further). Faster: `ewridge_k20` and `ew_class` (task 479's Cholesky column loop, 79581902), `ewridge_k200`, `corrchange_window_w100`, `window_ewm_mean_w10k`, `window_ewm_sum_w10k` (the Wave 5 recovery, 5d17e53d at 9131c7ca). No cheap bit-identical recovery found: hoisting the history's share out of `sgd`'s standardizing loop saved 0.27% on arm64 and nothing on CI's lanes, so it was not kept; the rest is left for 586.
- [ ] 584. **The big code review** (the user, 2026-11-24, 17:50). The coordinator tells the user when 582 and 583 are done; the user triggers the review, and the coordinator never starts it.
- [ ] 585. **The release** (the user, 2026-11-24, 17:50). Dispatch of `release.yml` with `publish=true` on the user's word; the PyPI approval is the user's click; `docs/contributing/cut-a-release.md` has the steps.
- [ ] 586. **Profile the new code** (the user, 2026-11-24, 17:50: "a deep dive on profiling all the new code"). Task 545's performance round, started after the release. *C4 (P13, the user's approval 2026-12-07; branch `iso-pav`):* `isotonic` repairs its fit by blocks (`isotonic/blocks.rs`): PAV rerun over the block an edit lands in, merged outward; block sums Neumaier, formed from the points; decisions within `16 eps` taken on exact sums (`isotonic/exact.rs`), so the repaired blocks are the exact partition a restore forms in full (to the bit, no layout change). Outputs move within rounding: against the exact rational fit, no worse at worst and on average in each of twenty forms; against scikit-learn up to ~1e-15 (the ledger's `isotonic.isotonic.*` numbers rewritten, all under their floors, so no raise). Cost: O(points of the touched blocks), not O(1); a flat target is one long block. Record: ISOTONIC-DESIGN.md, "Since: the fit repaired by blocks". *Intel side (delegate/2026-12-06):* I1-I3 native x86-64 counts and the wave's ABBA timing done (`vm-tools/delegation-2026-12-06/intel/`); the rest of 586 is open; record: the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6.
- [ ] 596. **CC-D's leftovers from review 584** (2026-12-02, after the release): X5-7 (a registry test of the core configs' defaults), X5-11 (c) and (d), X5-9 (twin grids), X2-2, X2-3, X2-4, X2-6, X2-7, M2-7, P7-8a, M15-9, M8-4 and M8-5. The user: Fable checks all 15 oracle drifts against 2.0.0 before the sign-off. *Part (delegate/2026-12-06):* X5-7 and five of six X5-9 twin grids done; left: X5-9 `gmm`, X2-4 (young `cusum_sq`, rule 5) and the items defined only in `.claude/coord/584/`; record: the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §6. X2-4 analysis (2026-12-09, `trials-core`; `.claude/coord/post-release/trials-core/sim596/`, STATE.md):* a numpy replica of `breaks.rs` over 20,000 streams. Equal weights and no decay: the t-to-normal z's are independent as Fable argued (`corr(z_t^2, z_u^2)` over rows 1-40 averages +0.0001, SE 0.007), so shared early terms are not the cause. The excess is the measured fourth moment `m4 = z4/w4` read young: with `m4` known (3) the t-form's young CUSUM of squares is 4.8% (and its spread 1.00 at every age, so the null share with `scale_lead` is right), with `m4` measured 9.5% (the bank test's 8.4%); the decayed scale and `scale_lead` add nothing. At 5 rows after the first z, `m4`'s 10% quantile is 0.87, so `m4 - 1` sits near 0 in its low tail. Today's `SCALE_ROWS` form is near size (6.1%) by two errors cancelling: its raw `v/s` has variance `nu/(nu-2)` (9.1% with `m4` known) and its later start feeds `m4` inflated z's. `SCALE_ROWS` left as it is. *X2-4 landed (2026-12-11, the user's decision on Fable's ANSWERS-4, candidate H; branch `task-596-kurtosis`):* the PIT `z = Phi^-1(F_nu(v/s))` from the first row with a spread (`breaks/pit.rs`; `ln_student_t_sf` and `ndtri_ln` read the far tail in logs), `SCALE_ROWS` removed, `cusum_sq` over `beta* - 1` from the scale-free `b2` corrected and shrunk; one new f64 a slot (`z2s`, seeded from `w4` on load, no schema bump: 73 is unreleased). Sizes young/late, 8,000 streams: Gaussian 4.84/5.01% (replica 4.7/4.85), t5 7.92/6.21% (replica 7.6/6.4); power +3 at B+20/B+50: B=30 39/62%, B=250 47/98% (replica 41/63, 46/97). Cost: about 200 ns a call, 840 -> 1,050 ns a row for `emit_breaks` on a two-feature `ewridge` (the transform is read once a row, `Checks::recursive`). The v61-v72 `bank_diagnosed` frozen fixtures move under the new definition, and so do `tests/test_released_state.py`'s `full_*` specs of every release 1.0.0-2.1.0 (their breaks fields, up to 0.48 of `1 + |v|`): both relaxations are the user's: granted 2026-12-11 as rule 5's sixty-second exception (old states switch to the new `z`, seeded, no raw-ratio field), held by `state_fixtures_extra/pit_seeded.rs` (tier (a) on every kept set v61-v72) and `test_released_state.py`'s `PIT_SEEDED`. Fable's check of the built change (ANSWERS-5) found it correct; `break_wald`'s 9.34 -> 118.4 on the fixture is an older pole of the long-run factor's null estimate, and the CUSUM's cap under a sustained shift (DIAG-1 (2)) is reopened: both are separate work. *The long-run factor (2026-12-11, branch `breaks-factor`; Fable's ANSWERS-6, the user's decisions of 2026-12-11) closes both:* under a horizon `f = (1 + 2 Be/Ge)/phi`, the ratio of Bartlett's lag products over their own lag 0 (in `(0, L + 1]`, no pole), of the terms less their projection on the CUSUM's weights (`e = t - w Z1/S2`; a shift no longer enters its own denominator, DIAG-1 (2)), pair sums at 4x the memory over a ring aged at the fast one, `phi` the exact null mean divided out; `cusum`/`cusum_sq` through Student's t and `break_wald` through `F(k, nu)` onto `chi2(k)` at `nu = phi N^2/(2Q)`; null only where `phi`, the centred lag 0 or `nu` is not above 0, no row gate, bandwidth 2h kept (`breaks/factor.rs`, `clock_kernel.rs`'s ring-only kernel). Both forms. Schema 74, rule 5's sixty-third exception (the factor restarts at the load, every other sum continues; `factor_restarted.rs` on v61-v73, `bank_breaks_factor` freezes the quantile clock ring; no released file reaches it). Measured on the bank against ANSWERS-6's tables: rows form `|cusum| > 1.96` 4.0-5.5% with no overlap, 4.1-6.9% under one (Fable 3.8-5.3 / 4.2-7.6), clock 4.0-4.8% / 4.7-6.6% (Fable 3.4-5.5 / 4.9-7.9); first passage at memory 200 under 20 lags 46% 105 / 98% 58 / 100% 40 / 100% 26 (Fable 51% 100 / 98% 58 / 100% 39 / 100% 25); the 1,000-sd row now holds past 1.96 for all 180 rows (`a_large_break_passes_the_cusums_boundary_under_a_horizon`). The level-and-weights centring (least squares on `(1, w)`) was measured by brute force in eight cells and not built: same size and first passage within a point and a row except memory 20 under 20 lags, where it passes earlier (1 sd: 86% against 76% within 100 rows) and keeps the flag up after the shift (68% of rows 100-300 past 3 against 0%), with an empirical null mean only; reported to the user. *Level centring and faster reads (2026-12-11, same branch; Fable's ANSWERS-7 and the user's decision that the fix lands only once the reads are faster):* the terms are centred by their least squares on `(1, w)` at the weights `w` (`phi2 = 1 + EB/EG`, exact from 14 sums a group and 8 a channel; the factor's own `S1..S4`, `Z`, `U`; the projection on `w` alone below `Delta = 1e-10 S1 S3`, held on both sides). Sizes on the bank agree with ANSWERS-7's level columns within sampling error (20/4 5.05%, 50/10 4.93%, 20/20 4.58%, 9/4 4.70%); 20/20 1 sd passes 3 in 83% (median 28; Fable 86%, 29). Reads (`breaks/read.rs`): `1/B` kept per `nu`; t through Hill's (1970) transform where `nu >= 20` and `w^2 <= nu/2` (within 1.5e-10 relative of mpmath; 5.5 ns a call against 165-210); the `chi2(k)` quantile in closed form or by Halley's steps (260-400 ns a Wald against 700-790). Rows form 952 -> 1,315 ns a row (1.38x; 1,287 without the level), clock 1.23x. Found on the way, not fixed here: `pit.rs`'s `t_as_normal` reads `0.5 - 0.5 I_y` inside `x^2 < nu`, which cancels in the far tail (`x = 8.526`, `nu = 400`: `z` 8.1607 for 8.1676), and `ln_student_t_sf` past `nu = 5e5` is 4e-5 off at `z = 37`; `read.rs` takes the pair's complement. Left: X5-9 `gmm` and the `.claude/coord/584/` items.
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
- [ ] 707. **`group_close=["idle"]` with `group_idle=` closes a group the spec's clock has left behind** (requirements 2026-12-13, 2.1; replaces draft 707+708; after the release; user decisions: `group_close` takes a list e.g. `["idle", "flag"]`, refuse idle sweep without global clock order). The spec's counted rows are in clock order across groups, a row behind the newest refused by row. A group closes at the first counted row of the spec more than `group_idle` past the group's last counted row (a raw clock difference); that row is the closed row's place in the queue; every later row of the group, weight 0 included, meets a fresh stream. Weight-0 rows advance nothing and are not order-checked. A chunk pre-pass of the running newest clock and the runner's silent list, O(1) a row. The spec's newest clock and the keys closed at the newest stamp are saved (bank layout, rule 5: `v<N>/`, a loader, fixtures that freeze the new forms non-empty). `skip_learned` reads the saved mark. Beside `restart_after_step_back`: defined or refused, decided in the task. Refused beside `embargo`/`label_clock`. A heartbeat is a counted row of its own group with a null target; documented. `summary()` counts closures; CLI `--closed-groups`. Oracle: `drop_groups` called just before each closing row, to the bit. M-L. No deps.
  *Decided in the task (branch `group-close-707-709`, 2026-12-14).* (1) `group_close` is a list (`GroupClose`, `spec/group_close.rs`): one word is written as the word, so no existing spec's bytes move; a list is written in one order (`monotone`, `session`, `idle`, then `flag`); `"monotone"` stands alone (its key order and an idle clock order are two different readings of "finished"); a word twice is refused. (2) Beside `restart_after_step_back` and `on_step_back="skip"`: refused. The order rule already refuses every step back of a counted row, so neither has a row left to act on. (3) A row of weight 0 (rule 9) is not order-checked, closes nothing and keeps nothing alive; a group whose rows since its close all weigh 0 is never idle-closed (its fresh stream has no last clock), stated in the docs. (4) The silent list is a `BTreeSet<(clock, key)>` per spec, rebuilt at a load from each stream's last clock and never saved; the chunk pre-pass walks it with the chunk's own groups in a FIFO (sorted by construction under the order rule), updated once a chunk group a chunk at O(log G), not O(1) a row (a hash list keyed by recency would need the same index to remove a group that comes back). (5) Saved: the spec's newest clock and its count of idle closes (`BankFile.closes`, each part skipped when empty), O(1) a spec. The keys closed at the newest stamp are not saved for `"idle"`: an idle-closed group's last counted row is more than `group_idle` before its closing row, so its rows at the newest stamp all weigh 0, which `skip_learned` replays harmlessly as it replays weight-0 rows at a group's last clock; 709's flag needs them and saves them. (6) `skip_learned` under `"idle"` drops every row before the newest clock, whatever its group (a closed group's included), and no longer asks for `clock_runs_on` beside `session`, as no group's clock can start again lower. (7) Refit budgets under `"idle"`: reservations are kept for a span's life (not returned at the refit, `returns_reservations` is false), given back at the close, and each span (a new group, or a group started afresh) is admitted at its first row in row order (`closes::admit`), so which groups refit is chunk-invariant; a session close inside a span keeps the span's standing. (8) `summary()` gains `groups_closed_idle`, the spec's count repeated on each of its rows (a closed group has no row), null on other specs. (9) The stream gains a transient `close_bounds: Option<Box<Vec<CloseBound>>>` (8 bytes a group in memory, not saved; the footprint test's 2,368-byte bound holds exactly). (10) PCA sign continuity of an `ew_cov(pca=)` closed row under `"idle"` alone is spec-wide, as under `"monotone"`; under `["session", "idle"]` it is by group and goes with the group at an idle close. (11) `predict()` does not treat an idle-expired group as fresh: only a learning call closes a group.
- [ ] 708. **(merged into 707.)**
- [ ] 709. **`group_close=["flag"]` with `group_close_on=` closes a group at a flagged row** (requirements 2026-12-13, 2.1; after the release): the flagged row is predicted and learned, then the group closes, in the bank, the plan and the CLI. A flag on a weight-0 row is ignored and counted in `summary()`; a settlement marker is a row with a null target. May sit beside `"idle"` (`group_idle`) and `"session"` in `group_close`. `skip_learned` under it: by 707's mark under global order, refused with the reason without it. Oracle: `drop_groups` after that row. M. Shares 707's close path.
  *Decided in the task (branch `group-close-707-709`, 2026-12-14).* (1) `group_close_on` is read as a `Boolean` alone (`Want::Flag`; another dtype refused by name, with the cast to make), true at a row of weight above 0 closing; false and null close nothing. (2) The close is a bound at the flagged row's next place with the flagged row as its `at`, so the closed row's queue place is the flagged row and the oracle is `drop_groups` just after it; a flag and an idle close at one row (the group's own row past `group_idle`) give a one-row span, as the two oracles in turn do. (3) A flag on a row of weight 0 is counted in `close_flags_ignored` (saved, `CloseMark.flags_ignored`), beside `groups_closed_flag` (`closed_flag`); both null on a spec without `"flag"`. (4) `"flag"` alone asks no order across groups and keeps no newest clock: the plan's order check and silent list run only under `"idle"`. (5) `skip_learned` is refused for a clocked spec under `"flag"` without `"idle"` (Rust `Bank::learned` and Python, the same reason): a closed group is gone with its last clock. Under `["idle", "flag"]`, the keys a flag closed at the newest clock are saved (`CloseMark.flagged`, cleared as the clock moves on, deduplicated at the save) and stand at that clock in `skip_learned`, so their rows there count as learned; bounded by the groups closed at one clock. (6) `embargo` and `label_clock` stay refused beside every `group_close` (709b designs them). (7) The plan reads the flag by input row from the chunk, not laid out, so `bank.rs` gains nothing for it; `bank.rs`' span bounds and `check_monotone` moved to `bank/spans.rs` (the source-size cap), and `segments` takes every close at one place.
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
- [ ] 725. **Re-check coef-as-Array within its bound** (rule of 2026-12-13): the 2026-10-11 layout cost 200x the memory. Find what it was to buy (output grammar, PLAN-ARCHIVE-3:2992) and test a borrowed/lazy form of the same output; the bar is no more bytes a row than today.
- [ ] 726. **Re-check the NB `"two_part"` prior as the Hoeffding default within its bound** (rule of 2026-12-13): 2.3-5.4x row cost; flips at ~1.2x on sparse streams. Keep `ln m_1` and step it by `B(a+1,b)=B(a,b) a/(a+b)` at unit weights; measure on the sparse bench streams; decide the default on the measured cost (Q4's two flip conditions).
- [ ] 727. **Re-check the shared refit buffer (E76) within its bounds** (rule of 2026-12-13): shared copy saves 62-84% at 3-10 aligned targets, costs 2% on disjoint, 12-14% on the refit through a row index. Try the contiguous-scratch-at-refit variant; bar: refit time within 3% and disjoint targets +0%; needs a state loader if the buffer layout changes.
- [ ] 728. **Re-check the per-operator window anchor (WIN-8) within its bound** (rule of 2026-12-13): +8 B per operator per held row; try anchoring only operators on a nullable column, or one anchor per column; measure bytes against the `window_budget` count.
- [ ] 729. **Re-check the particle filter under the raisable cap** (rule of 2026-12-13): dropped because the 256 KB cap allowed 5,461 particles at k=5 against 50,000 needed. With PLAN 700 the cap is the caller's; measure `O(N k)` a row and the bytes at N = 50,000 and decide whether an opt-in `particle` model on `kalman`'s family is within a stated bound.
- [ ] 730. **Re-check per-row `SuperAcc` for exact merge within its bound** (rule of 2026-12-13): Option B was 34x state bytes. Measure a merge-only exact accumulator plus a compensated per-row sum (about 2x bytes?) against the 34x; the merge contract test decides.
- [ ] 731. **Re-check the Pearson dispersion sum for Gamma/Tweedie within its bound** (rule of 2026-12-13): +8 B a target left out (`phi = 1.0`). Confirm first whether Q6's unit-deviance read replaced it; if not, measure the field's bytes and the CV 0.5-1 coverage gains.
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
  - *(1) done 2026-12-15 (`wide-ewridge-747`; scratch and logs `.claude/coord/747/`).* From 256 features the shares' inverse diagonal is the squared column norms of `L^-1` (`solve/inverse_columns.rs`: one forward substitution a band of 48+ columns on the trailing block, compensated sums, bits fixed by `k`), `k^3/6` multiply-adds for `k^3`. Judged by step 2 of the output-move rule against `dashu` floats of 320 bits (`oracle::exact::InverseDiagonal`), 56 cells of iid / factor / lagged / collinear streams, 0.8-2 rows a feature, k = 256-1000: kernel rms error 1.9-2.9 -> 1.3-1.6 ulps, largest 83 -> 30 (pooled by order both smaller; cell by cell the columns' largest is the larger in 8 cells by under 4 ulps and its rms in 3, all lagged streams at 1.1 rows a feature). Outputs over 32 solves: a share's error against exact 0.355/0.351/0.357 -> 0.355/0.346/0.345 roundings of 1.0 rms at k = 256/500/1000 (largest 2.6 -> 3.1), 622 of 17,072 shares differ, by 3 at most; edf's error the same in both forms (up to 10.5 ulps: the plain sum of the shares) and the forms 1 ulp apart in one solve; the gate's statistic bit-equal in 31 of 32 solves. No discrete outcome rides on the rounding: the only comparison that reads a share is the gate's ratio against the user's limit, the ratio is continuous in edf, the default relative ridge holds every share at least 1e-6 under 1 (so `edf = p` exactly cannot arise from a rounding) and a ridge of 0 gives shares of exactly 1 in both forms; a possible overflow keeps the full solve (`numbers == false`), so no NaN pattern moves. Speed, arm64 native, load 4-7: the read 7.7 -> 2.2 ms at k = 1000 on 14 threads (41 -> 9.0 on one), 2.8-6.3x at every k from 256 to 1500 on 1, 4 and 14 threads; k = 1000 over 2,000 rows 0.559 -> 0.448 s (3,666 -> 4,549 rows/s best, instructions -38%), 6,000 rows 3,258 -> 3,660 rows/s, k = 500 over 5,000 rows 9,142 -> 10,577; two targets with `support_coef` at k = 1000, 3,000 rows 2.77 -> 2.04 s. That is 30% of the k = 1000 gap to 2.1.0 (0.195 s). **x86 not timed.** Left on the full solve, each its own output move if taken: `se_coef` and the influence fields' diagonal (`ewridge.rs`, `CachedInvDiag`), the projected (bounded / fixed-sum) shares, `robust` and `prior`.
  - *(2) derived, not built (2026-12-15).* No certified bound from one factor in O(k^2) decides: the Cholesky diagonal bounds edf from above (the pass side only), the moment bound `T^2/(S + rho T)` is about `kn/(n + k)` and decides only under `n = k`, Gershgorin needs a dominance a sample correlation has not (row sums of `k/sqrt(n)`), the comparison matrix is exponentially loose, and Demmel, Diament and Malajovich (2001) show a certified condition bound for a triangular factor costs a matrix product; a Hutchinson or Lanczos interval holds with probability `1 - delta`, so the verdict, an output, would depend on the probes' seed. What does decide is a bound chained between solves: rows only add PSD mass, so `C_now >= alpha C_prev` (Loewner) with `alpha = lam^gap W_prev/W_now`, hence `(A_now^-1)_ii <= (A_prev^-1)_ii C_now,ii/(alpha C_prev,ii)` in correlation form: one exact read gives a certified lower bound on edf at every later solve in O(k), and the Cholesky diagonal the upper one. Prototype (`.claude/coord/747/chain_bound.py`, numpy, the model's recursion): 46-49 zone solves read exactly today, 1 with the chain (2 at a relative ridge of 1e-3), at k = 300-1000 on iid, factor, lagged and drifting-scale streams, the bound never under the truth. **Left:** the floating-point margin (the read's forward error, up to `c k u cond(A)`, and the rounded updates' Loewner slack) written and held by a test on both sides of the threshold; the guards by condition (no window, session blend, prior, constraint or projection; same kept columns and ridge; dropped at a restart; an exact read wherever the value itself is emitted). Measured prize after (1): the zone's 19 reads of 20 are 0.04 s of the 0.448 s k = 1000 run (9%; 11% of the original gap). No output moves if sound, so no decision is needed; no saved state.
  - *(3) measured only, the user's call (2026-12-15).* Prototype in the scratch build: a due solve is passed while `n_eff < min_weight (1 - solve_share)`. k = 1000, 2,000 rows: 72 solves -> 24 (53 below `min_weight` -> 4), 0.448 -> 0.238 s on top of (1) (0.559 -> 0.356 s without it): 56% of the gap to 2.1.0 alone, 88% with (1), leaving 0.82x of 2.1.0; 6,000 rows 1.64 -> 1.42 s; k = 500, 5,000 rows 0.473 -> 0.437 s. What it changes (k = 1000, 6,000 rows, `emit_sigma`): `sigma` is null on the 613 rows from the first solve to the floor's first, starts from one residual there and runs 2.0% above today's over the first 530 served rows (0.2% by row 6,000); every later solve falls on another row, so every served `pred` moves by 0.03 rms (0.05 sigma) with the same error (resid rms 0.6381 / 0.6133 / 0.5988 against 0.6395 / 0.6131 / 0.5988 over three spans); `coef` and `support_coef` are null below the floor; `weight_sum`, `settled_frac`, `withheld_reason` and the served rows' null pattern do not move.
- [ ] 752. **`kmeans` and `hmm` seed by `gmm`'s condition start** (744's audit, rank 2). Replaces the default `warm_rows = max(k, 500)` (`kmeans`, `stream/build.rs:955-961`) and `max(k, 1000)` (`hmm`, `stream/model_cfgs.rs:1526-1532`), during which every row is withheld. Seed at each doubling of the buffer, bounded by `max_state_bytes`; open when each cluster's or state's Kish count is above its parameters, `k` beats `k − 1` by BIC by `delta_bic` and on held-out rows at a spent level, and the new seeding scores the rows since the last try within `3p/n` of the last (`cluster/gmm.rs`, "The start"). `kmeans` uses the spherical-Gaussian likelihood of its objective. Also stop the `first` rule's wait (`BUF_CAP = 1000`) by the Good-Turing unseen mass, not a count. An explicit `warm_rows` / `warm_span` keeps today's meaning. Expected cost: buffer bounded by the group cap instead of the 256 MiB warm budget; batch Lloyd / EM at each doubling, `O(n·k·p·iters·restarts)`, amortized under 2x the last try. Moves the first served row and the seeds: oracle scikit-learn `KMeans` / `GaussianMixture` and `hmmlearn` on the buffer.
- [ ] 754. **`sgd`'s stability gate as a sequential test** (744's audit, rank 4). Replaces the fixed 100-stepped-row memory `GAIN_DECAY` and the rest schedule's counts `REST_WEIGHT = 108`, `AWAKE_ROWS = 100`, `PROBE_ROWS = 8` (`sgd.rs:591-680`), all set from measured withhold shares, with a test of the margin `E[q̂² − 2q̂] > 0`: withhold once the margin's lower confidence bound passes 0 at a spent level, serve once its upper bound is below 0, with the margin's variance read from a decayed `Σq̂⁴` under the model's own decay. Rest while the upper bound is well below 0. Expected cost: +16 B a target (one sum and a flag); O(1) a row, but it may cut into the rest schedule's saving (0.7 of 36 ns at 20 features): measure on arm64 and x86. Moves only the withhold pattern. Oracle: the exact divergence rate of a simulated rate against the bound.
- [ ] 755. **`kmeans`' radius and far-summary counts, and the bin warm-ups, as precision rules** (744's audit, ranks 5 and 8). `RADIUS_ROWS = 10` and `FAR_ROWS = 3` (`cluster/kmeans.rs:496-500`) become: a radius counts once its relative standard error `sqrt(2/(p·n_kish))` (with the measured tail, as `warmup.rs`) is at most `WARMUP_PRECISION`, and a far summary places a centre once its mean's standard error is under a fraction of its distance. `default_bin_warm_rows` (`margbins.rs:1896`, `dependence.rs:124`) holds until Kish's size of the held rows, not their count, meets `B²/(4ρ²)`, and `dependence` replaces Cochran's five a cell with MI's plug-in bias under a fraction of its standard error. Expected cost: 8 B a cluster and a feature (`Σw²`); O(1) a row. Output: `kmeans`' split-merge rows move (oracle scikit-learn `KMeans` on the final partition); bin edges move only under uneven weights or decay.
- [ ] 757. **The small seeds: `sgd`'s target-level tail, `kalman`'s prior noise, `krls`' drift floor** (744's audit, ranks 6, 9 and 11). (1) `warmup.rs:128` `level_unsettled` assumes a normal tail (about 23.2 rows); read the target's tail from its own terms as the feature switch does beside it, so a heavy-tailed target under `quantile` or `huber` loss waits until its spread is known to 0.3. (2) `kalman.rs:990` `PRIOR_ROWS = 3`: size the prior's noise from an upper confidence bound at the rows in hand (`Σe²/χ²_n(α)`, robustified), so no count is needed and a small draw cannot pin the fit. (3) `krls/scale.rs:822` `n_kish.max(64.0)`: set the drift EWMA's half-life from the notice's false-alarm rate at `scale_drift_factor`. Expected cost: one or two decayed sums each, O(1) a row; (2) changes `kalman`'s state only where `obs_var` is absent (rule 5). Output: early rows of each; settle against the true parameters of simulated streams before the user sees any move past 5 ulps.
- [ ] 759. **`refit_budget` reserves a default refit's room by doubling** (751 (d)/(e), the coordinator 2026-12-16). Today a default `huber` / `sgd(loss="huber")` group reserves its whole room against `refit_budget` at its first row (256 KiB a group: the default 320 MiB holds about 1,280 groups' refits pending at once where 2.2.0's 500 rows held about 3,100; 2.2.0 admitted 3,107 / 2,706 / 1,823 groups at 1 / 5 / 20 features). Reserve instead the next try's bytes at each try, and where the budget cannot grant a doubling, make the try at hand the group's last (it commits, where today the group past the budget loses its refit). Not done in 751: admission is a decision on rows (hard rule 3), resolved today only at a group's first row (`refit_release.rs`: `Deferral` waves and `RefitWatch`'s row-at-a-time runs); a grant at every doubling needs the same row-ordered resolution at every try of every group, a hook by which the bank makes a `rheon-core` model's try its last, and the cut room saved (a layout question: rule 5). Test both sides of the budget threshold on a threaded pool; measure admitted groups at defaults for 1, 5 and 20 features against 2.2.0's.
- [ ] 760. **A Newton-row update form for `huber`'s one pass** (Fable's second review of 751, 2026-12-16, `review/b2.py`). The one pass enters each row by the secant (the IRLS weight `u = psi(e)/e` in the Gram and the cross-moment); the tangent (a Newton row: `psi'(e) z z'` in the Gram, `psi(e) z + psi'(e) z z'b` in the cross-moment) keeps the stream near the batch fit after a refit. Fable's model, refit at 256 rows then one pass, 60 clean seeds, gap to the batch fit in its standard errors: 0.108 / 0.145 / 0.159 se at 500 / 2,000 / 8,000 rows (secant) against 0.027 / 0.024 / 0.016 (tangent); at 10% outliers 0.14 / 0.23 / 0.28 against 0.09 / 0.14 / 0.16. Moves every `huber` output after the refit row: settle by `RLM` on the rows to the row and the yardstick; cost per row measured on arm64 and x86; rule 5 tier (c) for saved states.
- [ ] 762. **The adaptive refit's cost on short groups** (751; the rule that what is left out for its cost becomes a task, the user 2026-12-13). Measured (`.claude/coord/robust-refit-751/timing2.py`, 400 groups of 2,000 rows, 5 features, `fit_predict` wall time a row, macOS arm64, load 5-8): `huber` 579 -> 924 ns a row (+60%), `sgd(loss="huber")` 297 -> 582 (+96%), against 2.2.0's count of 500 (`quantile` measured +87%, 608 -> 1,137, and keeps its count since 751 (g)); one feature `huber` 394 -> 431 (+9%); 200,000-row streams unchanged. Each group pays its tries (up to `log2(room / first)`) and each try's two halves. The bound: 2.2.0's cost a row on the same workload (no case slower than the last release without a named cause; budgets only tighten). Find a form within it: 761's cheaper halves, halves read from sums the try already holds, or tries spaced by the information they add rather than by doubling. **Part done (branch `refit-cost-761`, 2026-12-16): the bound is not reached without a change the user decides.** Taken back, to the bit (761): ns a row, 2.2.0 / as first built / now (release builds, two interleaved runs, best of 3, arm64, load 4-5): `huber` k5 570 / 893 / 849 clean, 590 / 986 / 925 at 10% outliers; `sgd(loss="huber")` k5 292 / 586 / 501 and 314 / 711 / 586; k1 `huber` 388 / 412 / 404 and 397 / 461 / 445, `sgd` 243 / 284 / 263 and 259 / 339 / 300; `quantile` level. x86 not timed (the Gram's fixed widths replace AVX2's 4 × 4 lanes up to 8 features there too): the VM before the merge. **Where the rest goes** (`sample` profiles of a dev-wheel build, k5 at 10% outliers): `huber` 943 ns a row, the refit 527 of it: the tries' passes (the stream's sums replayed each pass) 240, the halves 105, the leverage rule 15, the medians, stop, scale and sketch rebuilds about 165; `sgd` 590, the refit 413: the tries' IRLS 205 (cold from least squares each try), the halves 112, leverage 16, the rest about 80. 2.2.0's one refit of 500 rows costs about 175 (`huber`) and 140 (`sgd`) a row on this workload: the adaptive refit does about 2-3x its work (the doubling's tries sum to about twice the committed try's rows, each converged, and a commit at 1,024 or the room doubles it again), before the halves. **Measured options, each the user's** (dev-wheel builds, same harness): the halves' stop at `1e-6` 2-4% a row and 4 of 1,020 commits moved (761 (1)); `REFIT_TOL` at `1e-6` for the tries and the halves 13-15% (`huber` k5 867 -> 738, `sgd` k5 504 -> 429), every output moving by about `1e-6` of the scale (about `1e-5` of a standard error at these rows: cosmetic on the yardstick; settle by `RLM`), and still 25-35% over 2.2.0. Not measured: a score test of the split at the try's fit in place of the halves (one pass; saves about the halves' 105 / 112 ns; a new statistic for the gate, Fable then the user); `sgd`'s tries warm-started from the stream's fit as `huber`'s are (its tries run cold; moves outputs at the tolerance, settle by `RLM`); a try's passes by `wls` with the stream's sums replayed once at the end (`huber`; moves outputs at the tolerance); tries spaced by the information they add (fewer tries; moves commits and early hand-offs, the 751 gain on early rows). Even with the halves free, the tries alone stay over the bound (`huber` k5 about 840, `sgd` about 480 against 570 / 314): a form within it changes how many tries there are or what each converges to.
- [ ] 765. **Carried cross-sections on x86, and a cheaper exact read** (from 712, 2026-12-16; left-out-for-cost rule). Time the cases of 712's record (`.claude/coord/cross-sections-712/bench.py`) on x86 against arm64's. Then profile the carried std's read (about 1.1 µs a stamp at 1,000 groups on arm64: `ExactSum::value`'s copy and carry over 115 digits, four `Big` products, the exact division) for a cheaper form with the same once-rounded result: a running trimmed span of each accumulator's live digits, products of the trimmed values only, a cached read for a stamp with no change. Bound: no output moves (to the bit, `tests/test_cross_carry.py`), no state layout change.
- [ ] 769. **Decaying `rcov`** (2026-12-16, as 766). Robust scatter M-estimators (Tyler's, Huber-type) take row weights as part of their fixed point; with exponential weights they forget. Oracle: the weighted fixed point solved to convergence with numpy/scipy in the test (sklearn's `MinCovDet` takes no weights; a weighted MCD has no library oracle known). Research the recursive-with-forgetting literature first and name the source; the PSD repair and the oracle must not share the eigensolver (CLAUDE.md, oracles). State bounded by p. **Stopped on its premise (worker, 2026-12-18, branch `rcov-decay-769`): `rcov` is no robust scatter M-estimator.** It is a block's realised covariance robust to *microstructure noise* (`plain`; BNHLS 2011's realised kernel; CKP 2010's pre-averaged MRC), whose state resets at each `group_close` and whose output is the block's integral, not a per-row fit; no model in the library is a Tyler or Huber scatter estimator (`grep -i tyler` finds only review 584's `deco_tyler.py` evidence). The task as written has no model to decay. Three readings, each a scope choice for the coordinator and the user: (1) **drop 769**: `rcov` forgets by closing blocks, and its estimand is the block's integrated covariance; every noise correction (the kernel's end jitter, `preavg`'s `b·Σxx'` bias and `1/(1-b)` rescale, the noise estimate `RV/2n` behind `"auto"`) is derived for unweighted sums over a block. (2) **a spot-covariance mode for `rcov`**: a one-sided exponential kernel in time over the returns is the principled decayed form of a realised measure under noise, a running spot covariance emitted per row; source: Figueroa-López and Wu, *Kernel estimation of spot volatility with microstructure noise using pre-averaging*, Econometric Theory 2024 (arXiv 2004.01865; exponential kernels minimise the asymptotic variance), after Zu and Boswijk, J. Econometrics 181(2), 2014 (two-scale realised spot variance). A new output, a new definition, and its own oracle (the batch kernel-weighted pre-averaged sum written from the paper; hfhd has no spot form); univariate in the papers, so the cross terms need their multivariate extension. (3) **a new model**: a decaying robust scatter M-estimator (Tyler 1987, Ann. Statist. 15(1); Maronna 1976), a new `ModelState` variant beside `ew_cov`; a recursive Tyler with exponential forgetting was not found in a first search (the nearest, a recursive structured Tyler, EUSIPCO 2019 paper 1570532611, has no forgetting factor), so it would be the weighted fixed point `Σ = (p/W) Σ_j w_j x_j x_j' / (x_j'Σ⁻¹x_j)` with exponentially decaying `w_j`, which is not one pass over a bounded state unless each row's radius is frozen at entry (a stochastic-approximation form whose bias against the fixed point would have to be measured). Nothing built; no state, fixture or output moved.
- [ ] 770. **Analysis: a change-detection mode for `seqtest` instead of a decay** (2026-12-16, as 766). Decaying the evidence breaks the anytime-valid error guarantee that is `seqtest`'s point; the principled forgetting form is Page's CUSUM (a repeated SPRT) or Shiryaev-Roberts, which forget by restarting. A written comparison first (guarantee kept, average run length vs detection delay, overlap with `bocpd`, `corrchange` and the drift tools), then a task only if it adds something they do not. Oracle candidates: an R package for CUSUM run lengths (e.g. `spc`; confirm).
- [ ] 771. **`hawkes`' parameters under forgetting** (2026-12-16, as 766). `half_life` is the kernel's decay; the baseline rate and branching ratio do not forget. Online EM for Hawkes processes with a forgetting factor exists in the literature: find and name the source, then an oracle (the weighted likelihood maximised by scipy, or `tick`'s Hawkes learners if they take weights; confirm). Lowest of this group: no library oracle known.
- [ ] 774. **The way back to sixteen codegen units, for when GitHub retires its Intel macOS runners** (dropped for cost in 773, CLAUDE.md's rule on what is left out; the original task, 2026-12-16, was to recover the split's slowdowns by `#[inline]` and was stopped by the user the same day for 773 (d)'s change). Release builds are at one unit and the Apple-silicon wheel is built on the Intel runner for its memory (773 (d)); when `macos-15-intel` goes, the arm64 runner (about 7 GB) needs a build whose every rustc stays under about 5 GB, and the split of 773 (b) and (c) is the way there (link 5.31 GB with `rheon-codec` and `rheon-load` and every dependency but faer, gemm, pulp, `libm` and rayon at 16 units, and `rheon-load` at `opt-level = "s"`), which cost, against one unit everywhere and interleaved: a bank load 3% (1% with `rheon-load` at `opt-level` 3, but a 6.7 GB link), the JSON export 2%, `window_ewm_mean_w10k`/`window_ewm_sum_w10k` about 1.3% in both layouts (half of it with only the dependencies at 16). The task: a split that costs nothing, or a build that needs no split. *Found so far, by an inline hunt that was stopped (scratch `.claude/coord/inline-774/`, macOS arm64):* (1) the two window cases cannot be told from their layout noise by time: alone on a fresh heap (`ONLY=`), the same one-unit binary ran 53 to 76 us a block between runs and one split binary 1.35 times slower than it in one build and level in another, and what an earlier case leaves in the allocator moves a case by 10% (24 interleaved rounds: spread 30 to 40% alone, 10.7% after two other window cases); the measure that holds is the instructions retired in the block (`proc_pid_rusage`'s `ri_instructions`, read in-process around each measured block, minimum of 30 setups): `window_ewm_mean_w10k` 1,587k against 1,592k and 1,562k in two runs, `window_ewm_sum_w10k` 1,010k against 1,013k to 1,015k, +0.3% at most, cycles level, so the lost inlining is small in instructions and the 1.3% may be layout. (2) A `sample` profile of `window_ewm_mean_w10k` in both builds puts the time in `run_group_queue_one_narrow`, `Queue::sum_after_op`, `Queue::push_one_narrow`, `Queue::sum_op`, `mass_held_to`, libm's `exp2` and `polars_arrow`'s trusted-length collection (a generic instance in `rheon-polars`), all of it code in `rheon-polars`, which has one unit in both builds, plus system `exp2`: no call in our crates that stopped inlining, so no `#[inline]` was added; any lost inlining is inside Polars' crates at 16 units, which an attribute cannot reach. (3) The load and the export were not profiled: the harness (`slA`/`slB`, best of nine, `GROUPS`) is there, and `rheon-load` at `"s"` inlines less, so the candidates are `#[inline]` on the hand-written `Deserialize` helpers of `rheon-core` that the decoder calls per field, and a decoder with fewer instantiations (one deserializer type, hand-written visitors for `ModelState`'s largest variants), measured in instructions retired as above. Also to measure for the way back: the wheel's link at 16 units is 5.31 GB, and each of the crate-split rustc's compiles at one unit is under 3.5 GB.
- [ ] 777. **The 2.2.0 review's fixes** (reviews 2.2 A, B and C, `half_space_trees` D1/D2; the user's and the coordinator's decisions of 2026-12-16, `.claude/coord/review-2.2/DECISIONS.md`; branch `review-fixes-2.2`). Every finding under the decisions, test first. *Held for the coordinator* (each needs a rule-5 exception the decisions did not grant, or is a taste choice): task 778 (review A's B3 exact form), 779 (the stamp-form `"left"` rank), 780 (`half_space_trees` D1), 781 (`glm`/`expectile` plateau after a gap). The pre-restart stamp of a `"right"` cross operator is discarded at a clock restart (the open stamp's values are not read, `Cross::before_row`'s documented rule since before 2.1.0), which the review did not name; kept, and held by `a_clock_restart_opens_the_restart_rows_stamp`.

- [x] 784. **Drift-adapting `hoeffding_tree_regressor` by the same capped alternates** (735's follow-up; 735 built the classifier only). Share `tree_drift.rs`; the error event a branch watches is a residual past its leaf's own spread (`|r| > leaf_scale`), in `[0, 1]`; the race is a sign test on the paired absolute residuals. Per target tree (one tree a target, each with `cap / n_targets`); compaction must reorder `leaf_models` and `leaf_quantiles` with the leaves; the alternates must not move `target_weight` or `rows_learned`. Measure bytes, instructions a row and accuracy against river's `HoeffdingAdaptiveTreeRegressor` (FriedmanDrift) as 735 did. *Done* (`crates/rheon-core/src/hoeffding_tree_regressor/drift.rs`, `hoeffding_tree_regressor.rs`, `hoeffding_tree_classifier.rs`, `model.rs`, `leaf_linear.rs`, `crates/rheon-polars/src/{spec/tree.rs,bank/fields.rs,stream.rs,stream/any_model.rs}`, `python/rheon/_spec_tree.py`, docs, `tests/test_tree_alternates.py`, `tests/test_cli_every_kind.py`): shares `tree_drift.rs` verbatim; tracks `(pred_below, scale_below)` from actual leader leaf `comp.2` with scale-free `e = 1[|y - pred_below| > scale_below]` (`0.0` scale on noiseless leaves with `> 1` effective row) and exact McNemar sign test on `|r_alt| < |r_main|`; `compact()` reorders `leaf_models` and `leaf_quantiles` alongside leaves; `target_weight`, `rows_learned`, and `leaf_conformal` step once per row from main/emitted read only; adds `emit_n_replaced: bool = False` (refused without `alternate_share`) to both `hoeffding_tree_regressor` (per-target `n_replaced_<t>`, combining cleanly with `leaf_interval` via `Extra::LeafIntervalAndCounts`) and `hoeffding_tree_classifier` (`n_replaced`), plus `summary().n_replaced` when `alternate_share` is set. All new cfg/spec fields `#[serde(default, skip_serializing_if = ...)]`, zero `v61..v75` or existing `v76` fixtures moved; new schema-76 fixture `hoeffding_tree_regressor_alternates` added. Measured (dev-wheel, arm64, 5 features, 20k rows): `0.26 -> 0.45 us/row` (`156,789 -> 175,571 B`) adaptive, `0.19 -> 0.34 us/row` (`146,856 -> 153,743 B`) mean (`73` B/watch, `36` B/live alt, `24` B/target counters). River `HoeffdingAdaptiveTreeRegressor` oracle on `FriedmanDrift` (5 seeds, `grace_period=50`, 6,000 rows after drift): `gra` abrupt `1.929` vs plain `2.158` and river `2.169`/`2.134`; `gsg` abrupt `1.708` vs plain `1.836` and river `2.233`/`2.197`; `gra` gradual `1.660` vs plain `1.764` and river `1.968`/`1.980`; `gsg` gradual `1.619` vs plain `1.663` and river `2.115`/`2.137`.
- [ ] 786. **`sarima`'s undecayed step in the parameters' own coordinates** (Fable's follow-up to 767, `.claude/coord/sarima-decay-767/fable/FABLE.md`). 767 moved the decayed step out of the transforms' unconstrained coordinates (finding A); the undecayed step still takes them, `R` the running mean of `J'psi psi'J`. Without a decay the gain shrinks and `R` never forgets, so no jump was measured (0 in 160,000 rows, four specs), but the step is not the exact least squares for a pure AR either: in the parameters' coordinates with the projection it would be (as the decayed one now is). Measure first, on the 50-seed `SARIMAX.fit` comparison (`test_sarima.py::test_fifty_seeds_are_sarimax_fit_within_the_gates_bound`, today 0.20-0.38 SE): whether the move closes that gap. Unmeasured; it moves a released model's outputs (rule 5 tier (c), the user's if there is a real alternative), so it is not built with 767.
- [x] 792. **Credit a prior in `rls`'s and `kalman`'s default gate** (Fable, 2026-12-18, `.claude/coord/gate-default-763/fable/PRIOR-CREDIT.md`). 763's bound counts every coefficient whatever the prior; a prior is information, and precisions add: `1/V >= 1/V_prior + 1/V_rows` (Anderson-Duffin's parallel sum, Jensen over the design), so with `m = k/V_prior` the prior's worth in Kish rows, `V <= k/(m + (n - k - 1)+)`. (1) The statistic stays `ewridge`'s one formula, `bound_ratio(e, n_kish)`, `n_kish` the rows' as 763 built it, read at an effective count `e = k·n/(n + m)` (763's exactly at `m = 0`; a coefficient with no prior, `kalman`'s diffuse intercept, counts 1); `e` never exceeds the count, so it is read only on rows the count withholds. No new state, no layout change. (2) Not no credit: a prior worth `m >> k` rows pins the fit for `m` rows and the count serves that same fit from row `2k + 2`; `rls` is `ewridge`'s `ridge_scale` fit, credited today. Neither form sees a wrong prior (`wrong_prior.txt`). (3) Not `ewridge`'s realized shares (`1 - λ_i (A⁻¹)_ii`): a direction the rows have not reached reads as the prior's, however weak; at a prior of one row it opened at row 6 of 12 (`k = 5`) at 1.1 to 2.5 times its claim (`static2.txt`). (4) **`kalman`** (linear Gaussian, `standardize` on): `e = Σ_i min(1, s₁·P_ii)` in standardized noise units (`P_ii` over `obs_var` where `P` is absolute; the diffuse intercept and an unsized slot count 1; `standardize` off: `e = k_total`). A prior is `1/p0` rows a slope. It ages with the filter's retention without a field: settled under a binding cap `e` is within 1% of `k_total` (`decay_cap.txt`); `1 - P_ii/p0` is wrong (claims 25 to 90 times under). **Can land now**: its prior is `p0/w̄` already, scale-free. (5) **`rls`**: `e = (k_total - q)(1 - k_total·delta·faded/‖R‖²_F)`, `tr(A)` from the kept factor in `O(k²)`; a state whose `faded` is `None` gets none; Cauchy-Schwarz makes it the least upper bound of the hat trace `tr(A)` gives (exact at `A ∝ I`). **Must land with or after 788**: with today's absolute `delta` the rows withheld at weights x1, x1e-3, x1e3 read 4.4, 2.0, 12.0 (4.3, 4.2, 4.2 with 788's prior in rows; `scale_notice.txt`). (6) The per-row and in-sample forms are unchanged (`rls`'s in-sample stays the released form, pinned states to the bit). (7) A default `delta`/`p0` counts for what it is worth, typed or not: `rls`'s `delta = 1` opens 1.3 rows earlier at `k` 5 to 20 on rows of true `V` 0.60 to 0.93; `kalman`'s `p0 = 1` 0 to 0.7 rows. (8) One formula everywhere, no first-row serving for a prior strong enough alone (Fable's recommendation, taken by the coordinator): 2 learned rows at least (4 for `kalman`'s diffuse intercept). (9) Tests (the file's section 3): Python, true parameters in `tests/test_gate_default_rls_kalman.py`, 400 streams: the claim holds on the added rows where the prior is right (`p0` 1, 0.1, 0.01; `delta` 1, 10, 100; `k` 5 and 10; with and without a half-life); no prior no credit, both sides (`p0 = 1e9`, `delta = 1e-9` give the count's null pattern row for row; a 100-row prior serves after about 2 rows `rls`, 4 `kalman`, pinned); scale-free at weights x1e-3, x1, x1e3 (`kalman` now, `rls` with 788); a settled capped filter counts whole (`coef_half_life = 10`, `p0 = 0.01`, `k` 20 and 100: `e` within 1% of `k_total` after 1,000 rows, claim within 15% of realized); the limit stated (a prior three deviations off reads above 1 early). Rust (`crate::oracle`): `rls`'s `e` at or above the hat trace from faer's LU on an independently summed `A`, equal on an isotropic design; `kalman`'s `s₁P_ii` against the LU posterior at `coef_half_life = inf`. Docs that change with it: `kalman/gate.rs`, `rls.rs`, `gate_reach.rs`, `choose-a-kalman-drift-speed.md` (the first 8 rows become 4). **Ships in the same release as 763**, or it is a second move of the same default (default specs move about a row). M. **[x] `kalman` half built** (2026-12-18, Opus high, branch `prior-credit-792`; scratch `.claude/coord/prior-credit-792/`): `Kalman::gate_count` (`kalman/gate.rs`) reads `e = Σ_i min(1, s₁ a_i² P_ii u)` (`u` 1 in units of the noise, `1/obs_var` with it; no credit with `standardize` off or the noise in the gain), the intercept and an unsized slot (or one whose scale is not usable now, or a share not a number above 0) counting 1; the gate reads it only where the count's ratio is at or above the limit (`gate_bound_into(out, limit)`; `bound_gate_into` takes the limit too), the summary's `error_inflation` always. `s₁` made `pub(super)`; no layout change, no fixture regenerated, kept bank fixtures (82nd exception) untouched. *Rust*: faer LU oracle on the posterior in raw coordinates (`the_credit_is_each_slopes_posterior_share_by_faers_lu`, `p0` 1, 0.1, 0.01, every row within 1e-9); claim against realized error, truth from the prior, 400 streams a cell (`on_the_rows_the_credit_adds_...`): realized 0.534/0.314 (k=5, `coef_half_life` inf, `p0` 0.1/0.01) against claims 0.837/0.526, 0.522/0.314 vs 0.848/0.527 at 50; k=10 0.714/0.344 vs 0.927/0.595, 0.700/0.345 vs 0.949/0.600; settled capped filter (k_total 20, `coef_half_life` 10, `p0` 0.01) `e` = 20.00 after 1,000 rows, 12.1 on row 10; raw `e = k_total`; root form and weights x1e-3/x1e3 the same `e` within 1e-9. *Python* (`tests/test_gate_default_rls_kalman.py`, 400 streams): `p0` 0.01 first served row min 4, mean 6.6 (k=5) and 12.6 (k=10) against the count's 14 and 24, added rows' error 0.29/0.34; `p0` 0.1 adds 0.9 to 1.9 rows a stream at 0.54 to 0.70; `p0` 1 and 1e9: the count's null pattern row for row (the default `p0` moved no row on these streams: the rows' centred spread is under `s₁`); weights x1e-3/x1/x1e3 one null pattern; capped k_total 20 and 100 claim 0.092/0.341 against realized 0.094/0.372; a prior 3 sd off (`p0` 0.1) adds rows at 2.04/1.88 the noise. *Moved*: kalman rows withheld only where `p0 < 1` or a tight `coef_prior` (the how-to's `trusted` spec now withholds 5 rows, not 8: mse 0.810 -> 0.769 on its first 50 served); no golden, fixture or oracle moved. *Cost*: `measure.py kalman_now` (8 features + intercept, 200k rows, dev-wheel, load 2-9): 7,762 -> 7,741 instructions a row, within the run-to-run noise (about ±250); null count 20 both. *Found*: a pre-existing `kalman` fault outside 792: where a feature's first two values lie within about 2e-3 of its spread, the standardizer's first usable scale is more than 1024 times off the next row's, the re-map is refused (the input-bound guard), and the slope is held at its prior with `P_ii` near 1e-6 for good: a slope of truth 2 read -0.01 after 3,000 rows at `coef_half_life = inf` (`dbg4.py`), about 1 feature-stream in 1,000. The credit reads that pin as the prior's. **[x] `rls` half built** (`crates/rheon-core/src/rls.rs`, `rls/gate_tests.rs`, `gate_reach.rs`, `tests/test_gate_default_rls_kalman.py`): `Rls::gate_count` returns `(k * (1 - k * alpha / ||R||_F^2)).clamp(0, k)` for unconstrained `rls` (`alpha = delta * faded * sized`, returning `k` if `faded == None` or non-positive/non-finite) and conservative `k - q` under linear equality constraints (`k=2, q=1, C=[1,0], alpha=100, A=diag(100,200)` counterexample proves naive `(k-q)(1-k*alpha/||R||_F^2) = 1/3 < tr(H_c) = 0.5`); `error_inflation_gate_into` fast-paths `O(1)` when `bound_ratio(k - q, n) < limit`; `InSample` bit-exact; zero released `v61..v75` fixture movement (only unreleased schema-76 `bank_pinned.rs` regenerated); faer LU hat-trace oracle (`e >= tr(H)`, exact when isotropic) and 400-stream Python tests (`delta = 1, 10, 100`, `k = 5, 10`, weights `1e-3, 1, 1e3`, `delta = 1e-9`, 3-SD wrong prior) all pass.
- [ ] 794. **The released forms 793 could not keep** (793's follow-up, 2026-12-18). (1) The user's decision, an exception each or a loader change: 2.1.0's own files of six cases load and re-save bytes that load back the same, but fail every existing relaxation (measured on macOS arm64; files and the ported 2.1.0 harness in `.claude/coord/released-forms-793/held_out/` and `gen210/`): `ew_cov_lw_far` and `pca_far` continue their frozen continuations to the bit but cannot convert to the current bytes (2.1.0's sums already past the doubles' range; `ew_cov_lw_far`'s fourth moment infinite); `gmm_tied_pair` goes on 4.6e-15 of `1 + |pred|` from its frozen continuation (the loader's pooled covariance in 72's arithmetic); `spectral_ls_level` and `spectral_window_level` go on with numbers on 56 and 28 slots where 2.1.0 went on with none, and the second's `weight_sum` moves (a tier (a)/(b) question first: Fable); `expectile_ridge_no_intercept` moves 0.134 under the fiftieth exception's definition against its bound of 1e-5 (a ridge of 0.3). (2) Left out for its cost (disk): `bank_robust_se_warming` (a sandwich saved before readiness), `bank_stale_prior` (per-row label times under a column prior) and `bank_label_window` (a windowed `label_clock` spec, which `tests/test_released_state.py`'s `LABEL_WINDOW` holds from released files) are configurations 2.1.0 builds, so its own files of them would test the 72 loaders on forms no kept bank fixture holds. Generating them needs `rheon-polars` built at v2.1.0 in a scratch worktree: about 10-15 GB of target, measured against 53 GB free and the 40 GB floor of 793's brief on a slot whose target held 141 GB. Do it when disk allows (after a cache clear), with the same check per case as 793's. *Done for four of the six* (PLAN 797, 2026-12-18, the user's grant: "Exception granted, everything in the current project will go into the next minor version"): `ew_cov_lw_far` and `pca_far` kept in `v72/` under rule 5's eighty-third exception, `gmm_tied_pair` under the eighty-fourth, `expectile_ridge_no_intercept` under the fiftieth as widened; the two `spectral` files wait on their own exception, after 796. `spectral_ls_level` and `spectral_window_level` closed by 798 (kept in `v72/` under rule 5's 86th exception, the user's, 2026-12-18).
- [ ] 775. **`garch` under decay: the recursion's lag behind the exact weighted fit** (768's left-out-for-cost task, Fable 2026-12-16). The exact refit from a ring kept for good would take a group from 184 B to its `max_state_bytes` share (16 B a row; 256 KB by default) and a batch fit at intervals. Measured: after a dynamics break (persistence 0.98 -> 0.85) QLIKE x1000 10.1 against the exact fit's 4.1 over rows +1,000..3,000 at half-life 1,000 (`.claude/coord/garch-decay-768/sim4.py`), and reports after a gap of 4-8 half-lives 5.7-14.3 against a restart's 4.9 (`sim2.py`). Find a form within 184 B a target and one pass, or a condition that withholds those rows (a running score test on the stepped scores did not see it, `sim3.py`). After 768.
- [ ] 776. **`half_space_trees`' decayed form, opt-in** (the user, 2026-12-16: a PLAN task, later; Fable's answer, `.claude/coord/hst-window/FABLE.md`). `half_life` (or `lam`) in place of a window, refused beside one: one mass profile `m`, a learned row adds `w g` along its path, `g` grows by `2^(Δ/h)` a clock step (forward decay, as 766), the score reads `m[node]/m[root]` so the scale cancels; a node is rescaled only by an exact power of two when `g` passes `2^64`. `n_eff` the decayed root mass, Kish from a decayed `Σw²`. State one mass array, 40,880 B at the default forest against 81,785 today; tumbling bytes do not move (extend the schema as 766 did, a new fixture for the decayed form). Measured by Fable (`sim.py`, river's trees, 40 seeds): at equal Kish size it matches the tumbling window stationary and under drift and re-adapts in under half the rows (123 against 271), but absorbs a 40-row burst (recall 28% against 85%) unless `embargo` holds new rows back (125 rows: 86%), so the docstring pairs `half_life` with `embargo`. Oracles: (a) each node's mass against `Σ w_j 0.5^(age_j/h) 1[x_j in node]` by `numpy.bincount` on river's trees; (b) the score by river's `_walk_score` on those masses; (c) a node's mass share against the cell's probability (`scipy.stats.norm.cdf` differences) with variance `p(1-p)/Kish`; (d) weights 1 on the previous window and 0 elsewhere reproduce river's tumbling score to the bit. No published decayed Half-Space Trees was found (not exhaustive): rheon's own estimator, definitional oracles only. M. Later.
- [ ] 789. **A spot covariance on every row for `rcov`, opt-in** (the user, 2026-12-18: yes; 769's follow-up). `rcov` is a block realised covariance: it reports once a block closes. Add a mode that estimates the covariance at every row with a one-sided exponential kernel over the past returns (Figueroa-López and Wu 2024, the kernel spot-volatility estimator in its multivariate form), so a reading is current at the row without waiting on a block. State: the decayed cross-products, O(k²), no ring. Settle the kernel's bandwidth by the paper's rule, not a row count. Oracle: simulated diffusions with a known spot covariance path, and the block estimator on the same stream as a second opinion. Measure bytes and instructions a row beside today's `rcov`. M.
- [ ] 790. **A decaying robust scatter model (Tyler / Maronna M-estimator)** (the user, 2026-12-18: yes; the model 769 assumed `rcov` was). A new model, not a change to `rcov`: the M-estimator's fixed point with exponential row weights, so it forgets. Online form: one fixed-point step a row on the decayed weighted sums (the stochastic-approximation form), the shape matrix normalised by its trace (Tyler) or by a Huber-type scale (Maronna). Guard the start by the condition (the scatter's conditioning and the fixed point's step size), never a row count. Oracle: the weighted fixed point solved to convergence with numpy/scipy in the test, and the undecayed limit against a reference implementation where one exists. State O(k²). L.
- [ ] 802. **The weights' unit in the priors 788 left** (788's follow-ups, the coordinator 2026-12-18). Three priors still read a weight in its own units, each with a measured case where a factor on every weight moves the fit: (1) `kalman`'s initial prior, sized once at the first weight (`calibrated_noise` off; a contract run at `2^-10`, row 7: 1.448 against 1.390); (2) `ewridge`'s `prior_weight` (`prior_from` and column `coef_prior`), `τ` rows of weight 1; (3) `bandit`'s per-arm `ridge`, pseudo-rows of weight 1 (`tests/test_weight_scale.py`'s `EXCEPTIONS`). Read each at the rows' decayed mean weight (`crate::own_size`) as 788 did, test-first with `weight_scale.rs`'s contract, a definition change (tier (c)) with its own rule-5 exception where a fixture moves.
- [ ] 878. **Approximate / truncated PCG per-row solve for `multinomial` at large `f` (`< 10× glm` bound at `C = 10, k = 20`)** (860's left-out-for-cost follow-up under the cost rule, 2026-12-21). Piece left out of 860: option (b) — truncated block-preconditioned conjugate gradients (preconditioned by the `(C − 1)` diagonal blocks, `O(f²)` per iteration, 5–12 iterations to 1% of the step in Fable's `.claude/coord/multinomial-807/fable/e13_pcg.out`, `0.19..0.22×` Cholesky multiply-adds at `C = 10, k = 20`) plus an approximate or amortized serving-gate contrast-SE read that avoids forming an `O(f³)` dense Cholesky factor every row above a crossover order `f`. Measured cost of 860's exact dense Cholesky on arm64: `138.51 µs/row` median (`137.81 µs` best) at `C = 10, k = 20` (`f = 189`), i.e., `34.9× glm` (`3.97 µs/row`; interleaved ABBA release wheels, `POLARS_MAX_THREADS=1`, load `3.50..8.24` median `4.33`, 8 runs each across 2 symmetric rounds, identical-binary control `0.970–1.024` `main` / `0.977–1.026` branch median `1.001`, `half_life = 5000`, post-commit steady state, `.claude/coord/wave2-slot2/bench_860.py`, `.claude/coord/wave2-slot2/abba_860_final.out`). Bound missed: 860's target of `C = 10, k = 20` within `10× glm` (`~40 µs/row` on arm64) with the `0.25` SE gap tests and `second_opinion_multinomial.mnlogit` oracle ledger grid unmoved. Investigate whether a truncated PCG step + factor-free or amortized gate SE fits within `10× glm` on both arm64 and x86-64 without regressing the gap tests or oracle ledger.
- [x] 861. **`multinomial`'s one pass: the second-order bias of a row scored at an uncertain fit** (807's review, D5; `.claude/coord/multinomial-807/fable/REVIEW.md`). Against the decayed likelihood's maximum, in its sandwich standard errors (`e11`, C = 3, k = 3, 6 seeds, worst and mean), the one pass alone, with the prior's pull split out: no decay 0.28 and 0.05 (8,000 rows), slopes doubled 0.29 and 0.08 (0.19 and 0.06 at 32,000); half-life 2,000: 0.14, 0.04; 300: 0.18, 0.04 (doubled 0.35, 0.08); 100: 0.26, 0.07 (doubled 0.64, 0.18); 30: 0.79, 0.20. Always toward 0 on the large slopes (−0.03 to −0.17 and +0.05 to +0.36), and 1.2 SE of the MLE with the slopes tripled at 8,000 rows (`e0`): the curvature frozen at the fit that scored each row, which `glm` corrects for the Poisson and the binomial. Find the softmax's correction (the third-derivative term of the score at the step's own uncertainty, `glm`'s form), hold it to the decayed MLE at those cells, and the grid. PLAN 841 holds the same gap at short half-lives for every one-pass model. **Done (2026-12-22, schema 76 unreleased):** Implemented exact `μ''_c[V_pre]` (`fit::mu2_from_v`) and zero-alloc packed scalar `(C − 1) × (C − 1)` Woodbury (`apply_second_order`) in `crates/rheon-core/src/multinomial.rs` with 0 extra state bytes, reading pre-row `scale_pre = (class_w2 / w_d2) * (w_d2 / held).min(1)` before weight updates, reusing `w.rhs`/`w.gb`/`w.gpb` with stripped triangular solves, counting `SecondOrderWork` in `factor_bytes()`, skipping cleanly when `x̃ == 0` or `S` fails Cholesky, and matching `glm` binomial at `C = 2` and `crate::oracle::solve` at `C = 4` to `< 1e-14` with 0 steady-state heap allocations (`rheon-bench::scaling`, `product_memory`).
- [x] 862. **An absent class's pseudo-rows on the rows' average probability, not at their mean row** (807 and 809's decaying prior, `.claude/coord/prior-decay/DESIGN.md` §7, `e8_marginal`). While a class has no row, its top-up of `R/C` rows at the features' mean `x̄` bends the other classes' fit: by exact optima, 4.9 SE under `ordinal`'s cloglog at doubled slopes, 1.8 at unit slopes, 0.36 under logit at doubled slopes; on the rows' average probability `Σ_r v_r ln p_c(x_r)/Σ v` it is 0.86, 0.06 and 0.02. Left out because one pass must carry that term's gradient (`C` vectors of the parameters' length, stale as `G` is), and no recursion for it exists. It matters to fits served with a class absent (`max_se = inf`, a large `ridge`) and to the rows after a class returns; the class's own remembered mean row was measured worse after a return. Find a bounded recursion (state `8 C m` at most) and measure it on DESIGN's E8 and E7 cases in both models. **Closed from first principles (2026-12-21/22):** By Jensen's inequality `862`'s literal `mean(ln p_c) <= ln p_c(xbar) <= ln(mean p_c)` bends worse than `xbar` (`-41.353 < -5.519 < -1.811` on cloglog), while the intended marginal log-share has indefinite Hessian `E[O_c] - Cov(s_c)` (1D logit eigenvalues `[-0.0870, +0.4358]`), breaking softmax/Pratt concavity, PSD `H_obs`, `exact_scale`, and MLE uniqueness with no bounded-state recursion (`O(Cm)` yields a stale zero-curvature tilt and `O(Cm^2)` breaks the `8Cm` cap; `.claude/coord/wave6-studies/REPORT.md` Group 2, `check_1_2_5_6.py`). Under default `max_se = 1.0`, `ridge = 1.0`, `levels_placed` requires `m_c^eff > 1.5 > R m / C`, so `kappa_c == 0` on every served row.
- [x] 863. **A ridge as a floor on the slopes' information** (`DESIGN.md` §7, not measured). The top-up's principle on the slopes: `max(R m s_i − information_ii, 0)`, which would vanish on an identified fit and return on a separated one, where today's aged ridge fades under a half-life whatever the rows identify (a separated window is followed, its slopes growing without bound, the gate withholding it). Open: the information is stale in one pass and never decays without a half-life; a diagonal floor misses collinear directions. A question for `glm`'s penalty as much as for `multinomial` and `ordinal`; measure on DESIGN's E5 (separated) and weak-signal cases before any build. **Closed from first principles (2026-12-21/22):** A diagonal floor `max(R m s_i - G_ii, 0)` breaks `O(k)` rotational/collinearity invariance (turning off on collinear `x_1 ~= x_2` while `G + P = G` stays singular along `(1, -1)/sqrt(2)`), mistakes strong slopes for unplaced directions because `W(eta)` decays exponentially in `|beta|`, yields a non-conservative gradient field `diag(kappa(beta)) beta` (`d_i(kappa_j beta_j) != d_j(kappa_i beta_i)`), and reads stale frozen `G` (`.claude/coord/decisions-fp/MEMO.md` §1). Strictly dominated by full `P` in the solve matrix, aging `ridge_age` in the gradient, `forgotten` restarts (`870`), and the serving gate (`max_se`); `809`'s standing-ridge knob is likewise closed because non-aging `R S beta` under forgetting causes permanent bias `-(R/N_dec) I(beta)^-1 S beta` amplified by `I^-1 S` (4.8%/8.9% at `H=100`, 26% strong cloglog) and breaks parity with `glm`/`rls`.
- [ ] 864. **A serving statistic for `multinomial` (and `glm`'s binomial) that passes pinned probabilities without reading the fit's confidence** (807's recheck, `.claude/coord/multinomial-807/fable/recheck/RECHECK.md` §4, `g3_candidates.py`). The contrast-SE gate reads log-odds, whose error grows with the row's distance from the mean row, so it withholds first the rows where the fit is confident: at twice the slopes and h = 50 it withholds 38% of rows whose excess log loss against the truth (0.018) is below the served rows' (0.029); at three times the slopes and h = 20, 90% (0.047 against 0.056). The probability's SE by the delta method is no answer: it vanishes under separation, and at C = 5, k = 10, h = 30 it served 8% of rows at excess 0.279 against the built gate's 0.8% at 0.099. Candidate, safe by construction: each pair's curvature two SEs toward even odds, `4 Σ_{a<b} (p_a + p_b)² σ'(max(|z_a − z_b| − 2 s_ab, 0)) s_ab² ≤ max_se²`; on every stream measured its served rows had lower excess than the built gate's, and it served 43% to 94% where the built gate serves 10% to 62% at strong signals (h 20 and 50), and less where fits are thin (0.2% against 0.8%). It departs from `glm`'s gate at two classes away from even odds, so it is a question for `glm`'s binomial too, and "two SEs" is a choice (the user's, with the figures). Run the same check on `tobit`'s expected-leverage candidate, whose censored mean's SE vanishes the same way.
- [x] 865. **`multinomial`'s slide at very wide fits** (807's recheck §1, `e5_room_after.out`). At the default cap, k = 60 and C = 3 hold a room of 520 rows for 122 coefficients, and the slide leaves the fit 0.41 SE (worst coefficient, 3 seeds) from the MLE of the same rows at 5,000 rows and 0.29 at 20,000 (0.63 and 0.36 before the slide; k = 20 0.16, k = 40 0.23). The room's notice says to raise the cap. Find whether the frozen rows' quadratic at the batch fit of their time (its curvature stale as the fit moves) is the residual, and a refreeze or a second-order correction that closes it within the cap. **Done (2026-12-22, schema 76 unreleased):** Fixed `slide_rows` in `multinomial/start.rs` (and `ordinal.rs`) to free a full quarter of usable post-freeze room (`usable = room - frozen`, draining 221 on slide 1 to leave 99 free instead of 8 at `k = 60, C = 3`), switched `first_check` from `n_params` to free `n_frame`, tightened `check_restored` room accounting, and added Firth (1993) bias-reduced freeze-point centering (`firth_freeze`, 3 damped Newton passes sharing `fit::mu2_from_v` with `V_i = unit · E_i' H⁻¹ E_i` bit-exact under `2^±10`, frozen `(G_f, h_f)` included, and `g_J` scaled by `W_total / W_live` on slides 2+) in 0 extra state bytes.
- [ ] 840. **`dynamic_factor`: idiosyncratic AR(1) errors** (left out of 811 for cost): `DynamicFactorMQ`'s `idiosyncratic_ar1` adds n states, so the update no longer collapses to r; measure state and row cost against 811's.
- [x] 850. **The one-pass Newton fit's lag behind the decayed maximum under drift** (found in 812, 2026-12-20). `tobit` and `glm` take one Newton step a row with each row's information read at the fit before it; on a drifting stream the fit lags the decayed likelihood's maximum. Measured (`tests/test_tobit.py`'s drift case, scipy's decayed maximum as the ideal, the gap in its standard errors): `tobit` on a drift of 1.5σ in the intercept over 6,000 rows lags 0.14 SE at H 500, 0.88 at H 1,500, 1.43 at H 5,000; `glm` Poisson on the analogous stream 1.2, 6.3, 9.5; without drift ≤ 0.019. Past the yardstick's 0.1 SE, so a correctness question, not cosmetic. Find a correction inside one pass and bounded state: a second Newton step on the decayed sums at a refreshed information (the score of the past rows at the new fit is not in the sums, so this needs a quadratic model of it, e.g. `G(ψ_new - ψ)` as the past's score), a periodic replay of a bounded buffer, or an information read at a predicted fit. Oracle: the same scipy decayed maximum on the same streams. Two more cases of the same mechanism, measured in Fable's recheck of 812 (`.claude/coord/tobit-812/fable/RECHECK.md` §2, scripts `fable/recheck/r1`, `r9`), each in scipy's standard errors, worst parameter: (a) one censored row far out with no decay (row 3,000 of 6,000 recorded at the limit, its latent mean `z`σ above it) ends 2.0-2.1 SE from the maximum at `z` = 100 and 3.3-3.5 at 1,000 (0.23-0.27 at 30). Iterating that row's own expansion changes nothing; re-reading the 1,500 earlier censored rows once at the new fit closes it to 0.18-0.20 and 0.10-0.12. So the fix needs the censored rows themselves, a bounded replay. Under a half-life of 200 it is 0.05 and 0.30. (b) After a stretch all at the limit, against scipy's decayed maximum at a half-life of 100: 30, 100 and 300 rows after a stretch of 3 half-lives 0.3-0.4, 0.5-0.6 and 0.4 SE; of 5, 0.3-0.6, 1.5-1.8 and 0.9-1.0; of 10, 2.4-3.6, 4.4-4.6 and 1.8-2.1; of 15, 3.9-4.3, 4.7-5.4 and 2.1. There the gap is toward the truth (100 rows after a 15 half-life stretch: intercept −0.2 to −0.6 and σ 0.8-1.1 against the truth's −0.3 and 1, scipy's −1.3 to −2.2 and 1.4-2.0), because the maximum still carries the stretch's rows in full and the sums hold them as flat quadratics. `test_a_stretch_all_at_the_limit_leaves_the_maximum_in_place` reads 1,000 rows on, where it is 0.05. Found again with brackets (Fable's second recheck, `.claude/coord/tobit-812/fable/RECHECK2.md` F1, `q5` (b)): with no exact row and no decay, one row far from the fit (a bracket from `|e|` of about 1e5, a one-sided row from 1e9) leaves every later solve with no root (`n_e = 0`, so no log barrier on `θ`), counted in `solve_failures` and served from the old fit. The near end's curvature now takes the one-sided row's stable form (853 follow-up), so a far bracket and the one-sided row it tends to move the fit alike; the outlier itself wrecks the maximum either way, as an exact row there would. **Closed from first principles (2026-12-21/22):** `glm`'s log-link half is already built in Task `871` (`glm/curvature.rs`, 0 state bytes, 1–3% cost); by the Cauchy functional equation, a global curvature rescaling `W(eta + delta) = g(delta) W(eta)` independent of each row's `eta_r` exists iff `W(eta) = c exp(a eta)` (`.claude/coord/wave6-studies/REPORT.md` Group 3). For `tobit` (where exact rows are exact in `(G_tilde, h, n_e)`), censored curvature `c(e) = lambda(e)(e + lambda(e))` is sigmoidal with strictly convex score (`s''(e) = -c'(e) > 0`), leaving a same-sign remainder uncorrectable in `O(k^2)` state; a second Newton step on `(G_tilde, h, n_e)` is identically `0`, and a 256 KiB replay ring at `k=20` holds only 1,424 rows (< 0.28 half-lives at `H=5,000`) while inflating state 85x (`3 KB -> 256 KB`) and blowing per-row budgets.
- [x] 854. **`tobit`'s gate where censored rows carry the fit** (Fable's recheck of 812, 2026-12-20, §3; `.claude/coord/tobit-812/fable/RECHECK.md`, scripts `fable/recheck/r5`, `r6`, `r10`, `r11`, `r12`). The gate reads the latent mean's error; `pred` is the recorded target's mean. (a) A group all at its limit under a half-life (100 rows, latent mean 10σ below the limit for 20 half-lives) is served for its first four half-lives, while the fit is still learning where it went (`pred` off by up to 2.7, `p_censored` as low as 0.003), and withheld from five or six half-lives on until exact rows return, when `pred` (the limit) and `p_censored` (1) are right (`test_the_gate_withholds_a_group_that_stays_at_its_limit_until_exact_rows_return` pins it). (b) Under limit columns with no exact row the fit is good (0.299, 0.955, −0.598, σ 1.41 against 0.3, 1, −0.6, 1.5) and the default gate serves none of the rows, since the bound counts exact rows; there the thresholds' spread carries σ. (c) 1-5% of rows withheld on a stationary stream 97% at its limit; a row 30σ into the censored side withheld where `pred` is the limit exactly. Candidate: the gate's definition applied to the target as recorded, the row's expected leverage `u tr(I_x I⁻¹)`, `I_x` the row's expected information through its limits (closed form in RECHECK §3, checked against quadrature to 2e-12; it costs the one forward substitution the gate already does; guard `P_E → 0`). Beside the built form at the same bound it serves 0.994 of the stretch 5-20 half-lives in at 0.004 nats, the same on the first rows and after a gap, 0.981 at 97% censoring. Two cautions: it serves the first exact row after a dormant stretch (about 9 nats a return, as anything that serves the stretch must); and it is a plug-in at the fit, which from a one-pass run off scipy's fit of 12 rows with no start served rows at 1e11 nats, so it must be proved on the wheel's own fits, not in numpy. It does not reach (b): there the bound shuts, and the count it needs is of the rows' information on σ (`θ²/(2uC)` the exact-row equivalent), which the review's `e8` found unsafe in a cruder form after a gap. Also open, with a taste part (the user's): whether `tobit` should predict the recorded target where only the censored side is identified (null with a reason, or the limit), one question with a group that never leaves its limit (`not_identified` today). With brackets (853; RECHECK2 F3, `q6` (3)): the gate's `n_e` counts the rows classed exact at intake, so with 1% exact rows among bands the first served row is 1,327, after the 12th exact row, whatever the 1,300 bracket rows say; 5% exact gives row 372, 20% row 46. A narrow bracket read as the exact row at its midpoint does not count there either (conservative). **Done (2026-12-22, schema 76 unreleased):** Implemented `crates/rheon-core/src/tobit/gate.rs` with zero extra state bytes: (1) all-at-fixed-`L` groups keep withholding (`NotIdentified`); (2) `gate_bound` reads Fisher-equivalent `n_eff,gate = min(W²/Q, θ² piv_p² / (2u))` with the stale-`θ` spoof fix requiring `(L⁻¹ score)_p > 0` whenever `exact == 0`, opening bracket-only (`853`) and varying-limit (`854(b)`) streams while reducing identically to `W²/Q` on exact streams; (3) `gate_row` computes exact `2 R_Tobit = 2 E[KL(p_ψ ‖ p_{ψ̂})]` under exact `2 × 2` `Cov(z'γ, ln θ)` (`θ = θ̂ e^δ > 0`) via one size-`p` forward solve and 1/5/7-pt GH × panel 12-pt GL (zero heap allocs, DPI-certified uncensored fast path in `error_inflation_gate_into`, `NaN` for unordered limits preserving `OutsideLinkRange`, exact parity with `u a' I⁻¹ a` when uncensored). Also guarded `Tobit::recurse` against `f64` overflow on extreme `w · x²` inputs (`generated::tobit`).
- [x] 814. **`glm`: the `identity` and `sqrt` links** (805's remainder, 2026-12-19; completed 2026-12-21). Added `GlmLink::Identity` (for `Poisson`, `Gamma`, `Binomial`, `NegativeBinomial`, and `InverseGaussian` / `Tweedie` at `var_power == 3.0` only, cleanly refusing other Tweedie powers) and `GlmLink::Sqrt` (for `Poisson` only) under unreleased `SCHEMA_VERSION = 76` with exact per-row proximal minimizers in `crates/rheon-core/src/glm/prox.rs` (exact cubic/quartic derivative-numerator global minimizers partitioning `(0, max(η, y)]` into `≤ 3` monotonic intervals for non-convex `Gamma`/`NegativeBinomial`/`InverseGaussian × Identity`, `(0, 1)` domain + offset midpoint `0.5 - 0.5*(lo+hi)` + `min(W(η), W(u))` curvature safety for `(Binomial, Identity)`, positive `η > 0` for `(Poisson, Sqrt)`, and `at_clip` fix for `!defined_at_zero()` links), schema-76 fixtures `glm_identity` and `glm_sqrt`, CLI cases, expanded `model_contract`, Rust `crate::oracle` tests, and statsmodels `GLM` refit (`< 1e-7` SE) + one-pass (`<= 0.25` SE) oracle tests across `half_life=inf` and `500.0`. Zero schema bump, zero released fixture movement.
- [ ] 816. **An equities how-to from order book and trades, all from a lazy frame -- and the clunky parts it finds** (the user, 2026-12-19). An exercise first, a how-to at the end: build the whole pipeline the way a user would, record every step that is clunky, slow or impossible in Polars or rheon, and turn each into a task (a fix, an operator, or a documented limit) before the how-to is written.
- [x] 820. **A re-linearising recursion for `glm`'s log link, a study** (815, Fable's item 5). The design's cumulants to the third (state `k³/6`, `k³` a solve) left the survival stream 0.15-0.21 SE from the batch fit with no buffer, 0.00 on stationary streams (Fable's `e2.py`): measure it in the bank against the slide (cost, state, oracles) and on a stream that turns after a commit. **Closed from first principles (2026-12-21/22):** Exact `O(k^2)` re-linearisation is impossible for non-Gaussian designs (`kappa_m != 0` for `m >= 3`) and non-Poisson log-link families (`y_r` couples with `exp((1 - p) eta_r)`), while the 3rd-order cumulant polynomial `K_hat_3(beta)` is provably non-convex/unbounded below whenever `kappa_3 != 0` (e.g. a 5% binary indicator yields `K_hat_3''(beta) < 0` for all `beta < -1.111`; `.claude/coord/wave6-studies/REPORT.md` Group 5, `check_1_2_5_6.py`). Adding `C(k+2, 3)` doubles exceeds `256 KiB` at `k >= 58` and `k^3/6` per-row work violates `glm_k20`'s 2% budget, leaving it strictly dominated by Task `815` (replay + slide) and Task `871` (`glm/curvature.rs`, 0 extra state bytes, 1–3% cost).
- [ ] 821. **`quantile(0.9)` ends 2.4-4.0 SE from QuantReg's intercept on shuffled streams** (815, found by Fable's `e8.py` and `tests/test_refit_room.py`'s `t(4)` streams, seeds 21-23). Not the order: sorted and shuffled agree. Check the band's smoothing at a tail quantile against QuantReg on iid rows first.
- [x] 822. **`half_life` on the known clock in the hazard how-to** (815, Fable). A half-life weighs a survivor's piece above an event's of the same subject, known later: the decayed batch fit's `piece_3` read -0.249/-0.274/-0.319 at half-lives 100/50/20 against -0.206 undecayed and -0.223 planted, about 1.2 SE, on one seed (`e9.py`). Check over seeds before the how-to's `half_life` row says the ratios follow a change without a caution. **Done** (120 seeds, `verify_followup.py`): interior (`known <= max(entry)`) is unbiased (`intercept` `-0.0053`, `piece_3` `-0.0025` at `hl=20`, `|t| <= 1.02`), while right-edge intake stop (`known > max(entry)`) lets later-arriving survivors dominate the tail (`intercept` `-0.0393`, `piece_3` `-0.0318` at `hl=20`, exact asymptotic pull `-0.033`/`-0.050`/`-0.080` across intervals of length `2`/`3`/`5`). Caution added to `docs/how-to/fit-a-hazard-model.md` (`Key parameters` and `Check the result`).
- [ ] 823. **The replay and a slide for `huber`'s and `quantile`'s refit** (815's remainder). Built and measured in 815, the replay alone (`L² = Δ'(Σ v z z')Δ/(u ρ S²)`) was taken out: it moved no fit on `t(4)` streams with labels 10-1,000 rows late, and on the oracle grids' heavy-tailed iid streams it reached the room unpassed and loosened `convergence.huber.*_at_8000.worst` and `huber_scale` cuts 5-8%, so its calibration on heavy tails needs a look too. No slide yet: the scale is a weighted median (MAD) of the rows held, which no frozen sum keeps, and the refit replays rows into `EwCov` sums that take no frozen block. Find a form: freeze the M-estimate's quadratic (`Σ v ψ' z z'`, `Σ v (ψ' z z' b + ψ z)`) into a block the replay seeds `EwCov` with, the scale read from the rows held alone; measure on Fable's `e8.py` over 500 (huber 1.81, quantile(0.5) 1.12 SE today) against RLM/QuantReg.
- [ ] 828. **Age a refit buffer by one running factor**: +450 ns a buffered row (`expectile_k20`). Not bit-identical: three-step rule. **`tobit` done** (`wave2-tobit`, schema 76 unreleased — zero Rule 5 exception): `Start::decay` ages buffered row weights in `O(1)` (`s.decay *= lam`), stores `w / s.decay` on arrival, scales weights by `s.decay` on reads (`evaluate`, `sums`, `start`, `leverage`, `prune_negligible`, `drop_oldest`, `install`, `slide`), and renormalizes back to `1.0` when `s.decay * lam < 1e-150` or `w / s.decay > 1e300` / non-finite; verified equivalence (`< 1e-12`), renormalization across 650 half-lives + huge gaps, extreme-weight guard, and bit-identical save/restore continuity in `tobit/refit_tests.rs::buffer_decay_factor_renormalizes_guards_bounds_and_round_trips`. Left unchecked `[ ]` for `expectile` and `glm` (parked pending Rule 5 user decision).
- [x] 829. **Measure a plateau test for irregular clocks**: `kept_mid >= sqrt(kept)` passes half the tries on exponential gaps. Candidate: F4 in `.claude/coord/expectile-cost-815/fable/`. **Done** (`crates/rheon-core/src/refit_rule.rs`): updated `plateaued(kept, kept_mid)` from `kept.sqrt()` to `libm::pow(kept, 0.65)` (`DECAY_PLATEAU_EXPONENT = 0.65`, zero state-layout change, zero `v61..v76` fixture movement); stationary exponential and lognormal clocks pass `>= 98%` (`99.7%` at `tried=64`, `99.99%` at `128`, `99.7%` lognormal) while regular late gaps `>= 2H` reject 100% and exponential late gaps `>= 3H` reject `>= 95%` (`5H`/`20H` reject 100%).
- [ ] 830. **`local_poly`, 563's unbuilt half** (from 743, 2026-12-19): a fixed-bandwidth local polynomial (design record part B) on 810's window search. Open: bandwidth, oracle.
- [x] 841. **`ordinal`'s second-order bias term** (809; Fable's review, `.claude/coord/ordinal-809/fable/REVIEW.md` item 8). The one-pass fit scores each row at an uncertain fit with its curvature frozen, which biases the slopes toward 0 by a second-order term; `glm` corrects it for the Poisson and the binomial (584), `ordinal` does not. The term for a cumulative link needs the variance of the row's two cut values `theta_y - eta`, `theta_{y-1} - eta` under `(G + P)^-1` (now read by the serving gate, 842, at the read; the step would need its own at the pre-step fit) and `F`'s second derivative there. Build it as `glm`'s, measure the gap on the grid (the strong and wide cases), and the cost a row. The fit is consistent without it. **Re-measured against the penalized fit** (Fable's re-check N5, 2026-12-20, after N1's exact step on every link; the review's figures were against unpenalized fits and carried the prior's pull, which is most of "twice `glm`'s" and of the 0.54-0.90 SE on the doubled cloglog). Two classes, logit, e7's streams, 8 seeds, mean signed gap on the two large slopes, `ordinal` against its own penalized batch fit beside the binomial `glm` (its correction on) against the Logit MLE (`.claude/coord/ordinal-809/n5/e7p.py`): slopes x1, 8,000 rows -0.08, +0.11 against -0.04, +0.05; x2, 8,000 -0.15, +0.17 against -0.19, +0.21; x2, 32,000 -0.12, +0.13 against -0.11, +0.11; x2 at a 10% class, 8,000 -0.10, +0.11 against -0.24, +0.27. So the uncorrected one pass is about `glm`'s corrected size, larger only on the plain signal. Four classes (`test_second_opinion_ordinal.py`'s grid, ten seeds, worst / mean SE): 2,000 rows 0.22/0.10 logit, 0.31/0.11 probit, 0.14/0.09 cloglog; 20,000 rows 0.18/0.08, 0.14/0.07, 0.19/0.11; slopes doubled at 8,000 rows 0.19/0.12, 0.35/0.14, 0.46/0.18 (Fable's `r4_strong_cloglog.py`: cloglog's mean signed -0.16, +0.14 on the two large slopes, 0.25/0.13 at 32,000 rows); 30 features at the default cap, worst of ten seeds 0.24 at 5,000 and 0.27 at 20,000 (mean of five 0.14 and 0.23); under half-lives of 100 / 300 / 2,000 rows (one seed) 0.21/0.18/0.21 logit, 0.11/0.08/0.05 probit, 0.21/0.10/0.08 cloglog, so the one pass's gap under decay does not grow (Fable's corrected `r9b`: 0.22 and 0.23 worst, 0.13 and 0.17 mean, logit and cloglog at a half-life of 100). **Done (2026-12-22, schema 76 unreleased):** Implemented exact gap-cut basis Woodbury second-order bias correction (`apply_second_order`) in `crates/rheon-core/src/ordinal.rs`, `ordinal/fit.rs`, `ordinal/link.rs` with 0 extra state bytes, reading pre-row `scale_pre` before weight updates, tail-guarding `f'(u)` against `0 * inf = NaN` when `ld < -745`, computing cancellation-free `f'(u_c) - f'(u_{c-1})` via `GL8` on `f''` and `v_c - v_{c-1}` directly in gap basis (preserving `1e-13` narrow-gap accuracy to `< 1e-12` relative with PSD diagonal congruence bounding stale-`G_pre` closing gaps), matching `glm` binomial at `C = 2` to `< 1e-14`, cutting strong-slope cloglog bias by `-97.5%` (`hl = inf`) and `-37%` (`hl = 100`), with 0 heap allocations (`rheon-bench::scaling`). Also fixed `slide_rows` usable post-freeze capacity in `ordinal.rs`.
- [x] 843. **`ordinal`: an absent class's pseudo-row at the rows' average probability of the class** (809; `.claude/coord/prior-decay/DESIGN.md` E8). The floor form's pseudo-rows sit at the mean row `x̄`, where a cloglog or a strong logit can hold a class near impossible while the rows' average probability of it is not, so the top-up bends the fit there: measured bend 4.9 SE (cloglog, slopes doubled), 1.8 (cloglog), 0.36 (logit x2), against 0.86, 0.06 and 0.02 when the pseudo-row is placed so its probability is the rows' average `Σ v p_c(x_r)/Σ v`. One pass must then carry `C` gradient vectors (the average's derivative), `O(Cm)` a row and `Cm` numbers of state. Build it, measure the bend, the cost a row and the state against the floor form's. **Closed from first principles (2026-12-21/22):** Same proof as `862` (`.claude/coord/wave6-studies/REPORT.md` Group 2, `check_1_2_5_6.py`): marginal log-share `ln p_bar_c` has indefinite Hessian `E[O_c] - Cov(s_c)` (1D logit eigenvalues `[-0.0870, +0.4358]`), breaking Pratt (1981) concavity and MLE uniqueness with no bounded-state recursion (`O(Cm)` gives a stale zero-curvature tilt), while `levels_placed` ensures `kappa_c == 0` on every served row under default `max_se = 1.0`, `ridge = 1.0`.
- [x] 844. **`ordinal` (and `glm`): a ridge as a floor on the slopes' information** (809; DESIGN's open point). The aged ridge fades from every direction alike; a floor `max(G_ii, R m s_i)` would hold only a slope the rows leave unplaced. Not measured. Open: the information it reads is the recursion's, frozen at past fits (stale under drift); a diagonal floor misses a collinear direction the rows leave unplaced; the same question stands for `glm`'s penalty. Measure on a separable start and a feature that goes constant, against the aged ridge. **Closed from first principles (2026-12-21/22):** Same proof as `863` (`.claude/coord/decisions-fp/MEMO.md` §1): a diagonal information floor breaks `O(k)` rotational invariance (singular along collinear `(1, -1)/sqrt(2)`), mistakes strong slopes with small `W(eta)` for unplaced directions, produces a non-conservative vector field, and reads stale `G`, while `809`'s standing-ridge knob induces permanent bias `-(R/N_dec) I(beta)^-1 S beta` amplified by `I^-1 S` (4.8%/8.9% at `H=100`, 26% strong cloglog) and breaks parity with `glm`/`rls`.
- [x] 873. **`rescale` re-solves only the rows' share** (870's follow-up; completed 2026-12-21, Rule 5 tier (c) #92 granted by the user 2026-12-21). Added compact per-target `rows_share: Vec<f64>` (`#[serde(default, skip_serializing_if = "rows_share_is_unit")]`, empty while all `1.0` so zero serialized bytes for undecayed models and links undefined at 0; missing field on `v61..v75` states defaults to `1.0` per `.claude/coord/decisions-fp/MEMO.md` §8.2), decaying `Λ ← λ Λ` alongside `G` (untouched by zero-weight `d_clock = 0` rows and curvature rescaling `curv`), resetting to `1.0` on commit/batch install/level identification/restart, and multiplying `(P' − P) β * Λ` (skipping when `Λ == 0`) in both `Glm::rescale` and `Glm::cadence_solve`. Drops 4–8 half-life post-gap rescale slope excursions from `~0.21..1.01` to `< 1e-3` (`~0.000`) while keeping `half_life = inf` bit-exact. Recorded Rule 5 exception `#92` in `docs/records/STATE-CONTINUATION.md` and `CLAUDE.md`, added form-coverage and unit tests, and regenerated only the 18 moved schema-76 core `glm` fixtures and `bank_glm_offset.rs`.
- [x] 874. **A restarted `glm` target re-takes a returned refit reservation, chunk-invariantly** (870's follow-up; closed 2026-12-21 with proof + 2 concrete bug fixes per `.claude/coord/decisions-fp/MEMO.md` §8.3). **Proof:** `refit_release.rs` preserves Hard Rule 3 chunk-invariance and group parallelism only because first-time group admissions are statically visible from chunk group keys before stepping any group; a mid-stream `forgotten` restart depends dynamically on a group's internal `(w_target, own_size, tried)`, null targets, and zero-weight rows, so once `#active_groups * reservation > refit_budget` any chunk-invariant mid-chunk re-take would require a global row-order barrier across all active groups, destroying group parallelism. Kept `over_budget` on grouped returning specs after all of a group's refits finish and documented `refit_budget=float("inf")` in `_spec_glm.py`, `docs/models/regression.md`, and `docs/how-to/fit-a-generalized-linear-model.md`. **Fixed 2 concrete bugs:** (1) `crates/rheon-polars/src/bank/drain.rs` (Phase 2 copy prepass & Phase 3 real drain) and `bank/cap_prepass.rs` now call `set_refit_returned(returns_reservations && group.is_some())`, and `drain.rs` updates `refit_reserved[si]` by `held_after - held_before` so ungrouped returning specs re-take their reservation chunk-invariantly inside `drain_to`; (2) `crates/rheon-core/src/glm/restart.rs` (`rearms`) + `Stream::process_chunk_with_prior` / `Stream::drain_to` now track `sibling_refit_pending` per row across multiple `half_lives` in the same group so a restarted fast half-life rearms while a sibling half-life still holds the group's reservation (chunk-invariantly and independent of `half_lives` order).

- [ ] 817. **Hamilton's mean-form switching autoregression (`MarkovAutoregression`)**, left out of 806 for its cost: `K^(p+1)` joint states, no closed-form M-step (the mean and the AR coefficients are bilinear), and Cappé statistics of `8·K^(2(p+1))·(p+2)²` bytes, 295 KB at `K = 2, p = 4` against the 256 KiB `max_state_bytes` default (counted from the statistics' shape, not run). Find a form within the bound: an ECM step on the sufficient statistics of the joint states' pairs only, a moment-matched reduction to `K` states, or the MSI-AR fit mapped to the mean form where `φ` does not switch.
- [ ] 824. **`window_size` on an online bagging or boosting wrapper** (618; Fable's answer 3, `.claude/coord/trees-wiring-615/fable/ANSWERS.md`). Refused today. Under a window rule 8 reads the weight inside the window, so the wrapper would hold its rows' weights and each member a window of its own: `M` windows under one cap. To do: the memory beside today's (bytes in `M`, the base's window and `k`), to the user before it lands; then the windowed `weight_sum`, a fixture of each windowed form, and the contract test of the window's weight.
- [ ] 825. **A per-member draw stream, to admit bases that draw** (618). A base that draws numbers of its own (`hat_*` with `bootstrap_sampling`, a forest) is refused: every member starts as a copy of the base and would draw the same numbers. To do: each member's draws keyed by a member stream id beside the seed, the spec's name and the group, set when a member is made or replaced; a layout change of the member's state under rule 5, with fixtures; oracle river's bagging over `HoeffdingAdaptiveTreeClassifier`.
- [ ] 826. **More bases for the online wrappers** (618). Held today: `ew_class`, the Hoeffding and adaptive trees, `sgd`, `ftrl`, `ewridge`, `rls`, `pa`, `krls`. Not yet: `lasso`, `glm`, `huber`, `quantile`, `expectile`, `isotonic`, `sgt_*`, `amrules`. Each needs an `EnsembleBase` variant (a closed enum, so a saved form under rule 5), its member contract tests (`weight_sum` its own to the bit, bytes its kind's own) and a fixture; a base whose prediction is not a mean (`quantile`, `expectile`) needs the aggregation stated for it.
- Not taken (2026-12-16): `audit` is a whole-history record by design; `half_space_trees` and `random_cut_forest` forget by window or eviction as river and AWS define them, so a decaying form would be a new model, not a fix. `half_space_trees`' decayed form is task 776, opt-in, later (the user, 2026-12-16).
- [ ] 546. **What "the active round is complete" means** (the user, 2026-11-21: "Be sure all mutants have been killed before the current working round is considered complete. Before the performance review run fable review of all changes code, theory, missing tests. Also be sure all new models and features are tested by oracles across every data set and test case."). The round (tasks 485-544 and every change since 2.0.0) is complete only when all three hold, and PLAN 545 starts only after them: (1) **every mutant killed** -- CI's changed-lines Mutants is green on every pushed wave, and every survivor or timeout from any wave since 2.0.0 is fixed by a test (checked locally only with `--in-diff`, alone, under `.claude/coord/mutants.lock`), with a ledger of each wave's Mutants run and its outcome; (2) **a Fable review of all changes** -- code, theory (each model's math against its sources) and missing tests, at high effort, its findings ranked and each must-fix fixed before 545; (3) **oracle coverage** -- every new model and feature is checked against its third-party oracle (PLAN 499's and C12's search: a library wherever one computes the quantity, the paper's definition only as a tie-breaker) on every data set and test case the suite uses for it (synthetic seeds, the cached public data, the microstructure data, edge cases: zero-weight and null first rows, gaps past the cap, a step back, a save and load, chunkings), filed as a table in docs/records/ORACLE-COVERAGE.md with no empty cell left unexplained.
  **Amended twice (the user, 2026-11-23): Fable reviews run only when the user triggers them; another agent reviews meanwhile (578). Superseded first amendment: the Fable review runs through the round, not only at its end.** "Fable should review tasks as is efficient, one at a time or in blocks. Don't wait on the reviews; they can come in after a push." Each finished task (or a block of them) gets Fable's review of code, theory and missing tests once it is queued or merged; no push waits for one; findings go back as fix tasks. The end-of-round pass keeps only what shows across tasks: the 552 row-count audit, consistency of naming and withholding across kinds, the docs, and recurring findings.
- [ ] 545. **A performance round over everything new, after the active plan** (the user, 2026-11-21: "After the current working plan is complete run every new model and feature and change through a full round of performance, instruction count, branch prediction and cache usage across m4 and intel as we did in the previous round of performance analysis"). Not started until every open task in the active plan is done and PLAN 546's three conditions hold. Method: task 386's performance week (its index `.claude/coord/perf-week/results/INDEX.md` and published findings page) -- measure only first, then plan the fixes with the user. Scope: every model, feature and change since 2.0.0 (tasks 485-544 as built, schema 71's checksum, 539's zero-weight path, the state caps, the merge and the pipeline checkpoint, the new window operators). Per case, on Apple M4 Pro and on Intel x86-64: wall time per row (`scripts/parallel_bench.py` and the bench cells, load logged), instruction counts (Valgrind on Linux x86, as CI's Budgets), branch misprediction and cache misses (Xcode Instruments' CPU counters and Processor Trace on the M4, task 303; `perf stat`/Valgrind's cachegrind and branch simulation on x86), allocations per row (task 303's Allocations sweep), and memory at the fullest state against `max_state_bytes`. Each slowdown counts only if it persists across two layouts (the default and aligned), and no platform may get worse (the no-platform-worse rule). Output: a ranked findings table per model with the cause read from the counters, and the budgets tightened to the measured values (`scripts/budgets.py apply`). x86 runs go to the cloud sessions or GitHub's runners, Mac runs when no worker is timing.
- [ ] 532. **Lag operators whose buffer lives in the state** (the user, 2026-11-20: "we may want to add our own lag functions that checkpoint in the state so they can integrate with stream processing"). Today a Polars `shift` (and a cumulative or row-counted rolling function) is refused inside a window formula, because its value would depend on where a chunk ended; so a lagged feature must be computed before rheon sees the rows, which a stream (task 530) cannot do across batches. Add rheon's own operators, beside `rp.ewm_mean` and the rest, that keep each group's last values in the state and so give the same numbers for any chunking and continue across `save_state`/load and across stream batches: `lag(x, n)` (the value n rows back in the group), `diff` and `pct_change` over n rows, and clock lags (the value as of `t - Δ` on the group's clock, with an as-of rule for a gap). Usable as model features and targets and in `with_windows` formulas. Bounded state by construction: n values per group and lagged column, or the rows inside `Δ` (a hard cap, with its memory stated, per the user's bounded-state rule). Polars' `shift`, `diff`, `pct_change` and `join_asof` are the oracle on a single chunk. The clock rules (a step back, `gap_cap`, a session change) need a stated meaning for each: whether a session change clears the buffer, what a step back does. The state layout change follows rule 5. **Widened (the user, 2026-11-20: "Let's follow your suggestion but ... we will not try to eliminate polars expressions chained before our bank, rather we will provide features ourselves so the user can do it the resumable or non resumable way").** The task is every feature a stream needs, resumable from the bank's own state, offered beside Polars, not instead of it: (1) the lag operators above; (2) window features (`rp.ewm_mean` and the rest, today in a separate `with_windows` run with its own state file) usable as a spec's features and held in the bank's state, as formula targets already are, so one checkpoint carries the model and its features and can be made atomic with a stream's offsets (task 530); (3) that state versioned under rule 5, where a window run's state today is not promised across releases. Polars expressions chained before the bank stay fully supported and are the non-resumable way: the guides say which way resumes, and why (Polars keeps no state across runs). **Widened (the user, 2026-12-05, "Yes" to corporate actions):** a resumable `cum_prod`/`cum_sum` over a group, and an adjust-by-factor operator (`f_t = (P_t * split_ratio_t + D_t) / P_{t-1}`, a forward total-return index `I_t = I_{t-1} f_t` and the price-only variant), each carrying its last values in the state so a split or dividend leaves an EW mean or window untouched across batches and a save/load; oracle Polars `shift`/`cum_prod().over(group)` on one chunk.

## 27. The road to the next release, and the pause (2026-11-24)

The user set an order for the next release on 2026-11-24, widened what must land before it, and paused the plan
the same evening to save tokens. This section records the order, the pause, every decision the user gave between
2026-11-23 and 2026-11-24 that no other file holds, and where each task and bug stands, so that an agent with
none of the coordinator's context can resume. Task numbers 582-586 are new here. The state is as of
2026-11-25 01:00 UTC, the head of `wave-14-15` (be69fabe plus the Windows fixes, added last; see the CHANGELOG), and
the deleted handoff record of 2026-11-24 (git history, aa9b13d45) holds the working arrangements (the cloud sessions, the Mac's limits, the
branches).

The last release is 2.0.0 (tag v2.0.0 on main 5122b435; `rheon` and `rheon-compat` on PyPI; the `polars-online`
forwarders 2.0.0 from the archived `polars-online` repository, the old `origin`). `rheon/main` is 13f5ffe4 (wave W13, pushed
2026-11-24 10:00 UTC); the final wave, `wave-14-15`, is merged and fixed but not yet gated or pushed. The next version number was not chosen. Saved-state schema 72 is
unreleased (2.0.0 shipped schema 67), so a new layout form joins 72 with `serde(default)` and a frozen fixture,
and bumps nothing, until the release.

### 27.1 The road the user set (tasks 582-586)

The user's words, 2026-11-24 17:50 UTC: "Following all the code changes and review results, we will be sure that
we didn't slow down existing code and do a big code review (tell me when ready and in trigger) then we will push
for a new release. Following that we will do a deep dive on profiling all the new code." The coordinator recorded
it as five tasks, in this order.

| task | step | done when | who moves it on |
|---|---|---|---|
| 582 | The build-out closes | Every planned feature and every known bug has landed (the widened list is in 27.2), merged, gated and green on every workflow (CI, Oracles, Mutants, Budgets, Benchmark), with no open bug | the coordinator; the user sets the scope after the pause |
| 583 | No slowdown of existing code | Every model and operator that was in 2.0.0 is timed against 2.0.0: the release benchmark (`scripts/benchmark.py`), `scripts/wide_benchmark.py` and the budgets, on arm64 (the Mac) and x86-64 (cloud session A, or a GitHub runner), each with an identical-binary control and ABBA rounds, in both code layouts. A slowdown counts only if it holds across two layouts. Each one found is fixed, or raised to the user with its cause and what it buys | the coordinator measures; the user decides each trade-off |
| 584 | The big code review | The coordinator tells the user when 582 and 583 are done. The user triggers the review; the coordinator never starts it. Fable reviews run only on the user's trigger (task 546's amendment) | the user |
| 585 | The release | Dispatch of `release.yml` with `publish=true` on the user's word; the PyPI approval is the user's click; the steps are in `docs/contributing/cut-a-release.md` | the user |
| 586 | Profile the new code | A deep profiling pass over all the code added since 2.0.0. It is task 545's performance round, started after the release instead of before it; 546's three conditions (every mutant killed, a review, oracle coverage) still stand | after 585 |

Items the coordinator was carrying into 583 and 585, so they are not lost:

| item | what the log says |
|---|---|
| Past the 10% sign-off since 2.0.0 | CI's counts at 0b93113c: `ew_class` is 11% lower and `hmm` 16% higher than at 2.0.0. Both need a stated reason in the release's budget sign-offs |
| WIN-1's 100-group cost on x86 | see 27.5 |
| Wheel-size row | the 2.0.0 win_amd64 wheel is 31.68 MB and the new code adds about 1.6% from timezones alone, so the README's 31 MB top row will fail `wheel_size.py` and stop the release; update it from the release build |
| Floor-Polars run | run the suite on the floor Polars locally in a scratch copy before dispatching (`cut-a-release.md` step 11); the floor leg has not run on the tests added since 2.0.0 (Fable's W13 review, D1) |
| Mutants | W13's Mutants run tested nothing (every shard's unmutated baseline failed on one fixture); rerun after the final wave, and keep a ledger per pushed wave (task 546) |
| Docs size | `tests/test_repo_hygiene.py` caps a Markdown file at 850,000 bytes; `CHANGELOG.md` is 849,210 bytes at the wave's tip, 790 bytes under the cap. The next CHANGELOG entry needs the cap raised in the change that makes it |
| Budgets with no count yet | the cases `window_invert_cubic`, `window_ewm_mean_running` and `window_clock_step_running` take no budget until CI's first Linux count; apply it with `scripts/budgets.py apply`. `kalman_smooth_k5` and `_k20` keep the two budgets set by hand in bca6c9ba (a budget once set cannot be dropped, so a placeholder commit that removed them failed `test_this_files_history_explains_every_raise`); CI tightens or raises them |

### 27.2 The widening and the pause

All times are 2026-11-24 UTC.

| time | what the user said | what it changed |
|---|---|---|
| 17:50 | the road above | tasks 582-586. The coordinator's default under it was "no new 485-525 builds once the in-flight ones close", and it hands a freed session step-583 work instead |
| 18:20 | "I don't want a huge doc update now except for the api docs so don't start anything new for docs until we discuss." | no new guide, how-to, explanation or README pass |
| 18:30 | "Keep what is in flight, new components can be added to their sections and other basic doc maintenance, just don't do a big rebuild of the docs without discussing." | the standing doc rule, below |
| 18:40 | "Let's finish all the new features plus bugs before the release." | 582 widened; the 17:50 default is withdrawn, and a session that frees up takes the next build |
| 21:40 | on PLAN 497: "Drop it" | no particle filter in this release (27.3) |
| 21:45 | "We are not going to finish the plan this week with our tokens, let all work in progress finish and then pause while we assess." | the pause, below |
| 21:50 | "You can finish and push the completed components of the two current waves in progress including fixing any problems. Don't start anything new." | one combined branch, `wave-14-15`, is merged, gated and pushed |
| 21:55 | (the log's account, not a quotation) once the waves are in, an agent with none of this session's context continues, so everything it needs goes into the repo in the final wave | this section and the deleted handoff record of 2026-11-24 (git history, aa9b13d45) |
| 22:00 | "Drop the v71 glm states" (on GLM-4's kept fixtures) | the 36th rule 5 exception, worded as a removal (27.3) |

**What 582 widened to (18:40).** Features: the rest of 485-525 by study (497 EKF and UKF, 502 kernel regression, 503
online trees, 504 bandits, 507 anomaly detectors, 509 sketches, 510 nonlinear dependence, 511-525 the smaller
options), 579 (the feature names move to `rp.ops`, built), and the MTA tasks 570-572 and 574-577. Bugs: 581 (the
GLM exact row step and the post-refit null hazard, built), the W13 CI, oracle and mutants failures, the 578j
overflow defects (fixed), and the follow-ups in 27.5: HAWKES-7 in full (built), GARCH-8's condition gate, the
placeholder sum kernel, WIN-4/5/8/10 (c) and (d) through an oracle, STATE-3's remaining load checks, PYO3-2's x86
and Windows parts, the bank's `predict_with_floor` stamp, and the list-typed smoothed column under the embargo.

**The pause (21:45).** No new request, build, study or worker starts. Work in progress finishes, and a later wave
(W15 and after) waits for the user's assessment. Cheap models do any remaining mechanical step. How it ended, as of
2026-11-25 01:00 UTC:

- **The wave is merged.** `wave-14-15` holds W14's base, `w14-oracles`, 579, HAWKES-7, 578h, the 578f follow-ups, 578j,
  489/490, 495, 496, the C17 oracle tests and C17's `var-irf`; then JSON-NaN, and 581 with GLM-4; then the
  integration fixes in be69fabe (garch's bound rows, `ar` and `vector_ar`'s breaks, STL's exact reference); and the
  Windows fixes (`w14-windows`), added last; see the CHANGELOG. The quick tier on be69fabe passed (20,267) and the lints
  are green. The API review (580) and the one full gate on the exact sha are still to run before the push.
- **Not in the wave** (done or stopped on branches, for the user's assessment): 487, 506, 511, 558, 497 and A30; their
  states are in 27.4 and 27.5.
- **All six cloud sessions are idle.** No request is open on any page.
- **The exchange pages are publishable again** (the daily limit reset at 00:00 UTC). The `vm/exchange-*` branches hold
  the sessions' replies from 19:40 UTC to midnight; the pages were not updated afterwards, to save tokens, and pages A
  and D still owe the 19:40 answers.

**Doc rule in force (18:30).** In-flight doc text stays. A new component gets its section in MODELS, WINDOWS,
OUTPUTS and FEATURES, its CHANGELOG entry and its docstrings (Sphinx runs with -W). Basic maintenance (a stale
count, list or link) is fine. A guide rewrite, a README pass or any restructure is not started without discussing it
with the user first. Doc findings from reviews are recorded, not acted on. Since 2.0.0 the docs grew by about 15.5k
lines in 82 files (design records 8.4k, CHANGELOG 2.9k, MODELS 2.3k).

### 27.3 The user's decisions of 2026-11-23 and 2026-11-24

**A. Given by the user, held by no other file in the repo** (each entry says what to do with it).

| date and time | the user's words (quotation marks mean the log or the user's memory note quotes them) | what follows |
|---|---|---|
| 11-24 22:00 | "Drop the v71 glm states" (GLM-4's two kept fixtures, `v71/glm_cap` and `v71/glm_refit_done`, which no longer convert to the current bytes) | rule 5's 36th exception, worded as a removal and recorded in `STATE-CONTINUATION.md`; CLAUDE.md counts thirty-six; the two files are deleted (`KEPT_COUNTS` v71 102). No state is held to a layout for them |
| 11-24 21:40 | "Drop it." (the particle filter, on 497's design) | PLAN 497 is EKF and UKF only (the entry is corrected in this commit; check MODELS and FEATURES for stray mentions). D was told to remove the particle parts from `NONLINEAR-FILTERS-DESIGN.md` on its branch. There is no `particle` kind, engine, growth-model benchmark or `ModelState::Particle`. Reason in the design: under the 256 KB per-group cap a particle filter holds at most 5,461 particles at k=5, and the study needed 50,000 for an effective sample size of 176 |
| 11-24 14:50 | "Allow vm/wip-*" | a cloud session whose container restarts may push an untested head to `vm/wip-<task>` and nowhere else; the Mac runs `quick.sh --extended` and the lints on that sha and posts the tail; on a pass the session pushes the same sha to the task branch. Where the Mac cannot push a fixture, the session pushes the task branch with the named fixture test as the only failure and the Mac writes the fixture at the merge (C's 495 and F's 558 went this way). Cloud sessions had correctly refused the coordinator's 14:35 request for this without the user's word |
| 11-24 14:45 | the API review's row 9 (log: the user's answer; no quotation) | split the names. `garch`'s `horizons=` is `forecast_rows=`. `holt`'s and `kalman`'s `horizons=` is `forecast_spans=`. No alias: they were never released. In MODELS.md and OUTPUTS.md already |
| 11-24 14:25 | (log, no quotation) invert keeps `xtol` and `rtol`; `holt`'s `season_length` becomes `period` | the API review's rows for `rp.ops.invert` and `holt`. Check the code, docstrings and `docs/records/ETS.md` (which still names `season_length`) agree |
| 11-24 13:30 | "No concern for continuing differently here, raise again if that does not answer the question" | rule 5 exceptions 32 (COV-3 (b), the window's ridge), 33 (COV-5 (3), rcov's lead return), 34 (CWIN-3, the centred windowed mean) and 35 (KAL-6 (2), kalman's noise units) are in `STATE-CONTINUATION.md`. This is the standing answer for a state that continues differently on a layout no release wrote; the glm case it did not name was settled at 22:00 by exception 36 |
| 11-24 13:30 | MARG-1: option (a) | exact lag re-centring: about 50% more lag state, new forms at schema 72. In the outcomes record |
| 11-24 13:30 | "Ask fable for a better answer and raise again if the question is still for me." (GLM-3 (1)) | Fable found an exact proximal row step (581); it was not the user's question. The 581 entry exists only on branch `task-581-glm-prox` |
| 11-24 04:00 | "The MAC should not be idle, even if it might be working with a blocker returns that is better than sitting idle." | keep two Mac workers busy, three while the 1-minute load is under about 20; when a blocker's answer is pending, start what is already known about it. 04:08: other sessions share a long bisect rather than interrupting the one doing it |
| 11-23 | (log) the choice of libraries is the coordinator's: "only stable, well-developed libraries; ask Fable if not confident" | no `statrs` or `puruspe`: both call the platform's `ln` and `exp`, so their bits differ by OS. One special-functions module in `rheon-core` on the `libm` crate, held to mpmath, with `scipy.special` a second opinion. Static linking of anything new is still rule 12's question |
| 11-23 | "If we need data for any of these raise it to me and I can get it." (the MTA report's tasks) | raise a data need to the user; a repo test still downloads or generates its own data (rule 1), so supplied data is for investigation and measurement unless it has a public source |
| 11-23 20:15 | agents test their changes with `scripts/quick.sh --extended` and the lints, never a full gate, even before pushing a `vm/*` branch | already in CLAUDE.md; listed because the cloud pages repeat it |
| 11-23 | "If they are not restarting then we do not need them to clear the disk. That is just to prevent container restarts." | a cloud session under its 15 GB floor that is not restarting need not clear disk; ask for a clear only after a restart or a run killed for space |

**B. Given by the user and already recorded in the repo** (look there, not here).

| decision | where |
|---|---|
| 11-23 and 11-24: exceptions 25 widened, 28, 29 ("start fresh"), 30 ("full fix"), 31 (DIAG-1's fallback), 32-35 and 36 (the v71 glm states) | `docs/records/STATE-CONTINUATION.md`; CLAUDE.md's count is Thirty-six |
| 11-23 STRM-1 "Score as predict"; REG-18 "Scales from every row"; DRIFT-1 "Allow both by parameter"; DRIFT-3 keep today's `d·(z−k)` and document the ARL; CLUST-3 | `docs/records/REVIEW-2026-11-23-OUTCOMES.md`. REG-18 also asked that PLAN §7's rule be amended: done in the 584 docs pass (2026-12-02) |
| 11-23 568 `weight_<target>`; 569; 565-567 | PLAN 568, 569, 565-567 |
| 11-24 10:25 and 10:40: everything that makes a feature lives in `rheon.polars.ops`; 2.0.0's root names get deprecated aliases, never-released ones leave the root | PLAN 579 (built) |
| 11-24 10:30: an API review of each wave's additions before its push | PLAN 580 (standing) |
| 11-23: Fable reviews only on the user's trigger; the full gate only for a push to main | PLAN 546's amendment; CLAUDE.md |
| 11-23: polars `timezones` linked statically | `docs/records/LINKING.md` |

**C. The coordinator's rulings that stand unless the user objects** (each followed a rule, not a trade-off):
no fixed row count in any guard (CLAUDE.md); the GLM-4 target guard on every log-link row, default spec included
(Fable's study, `.claude/coord/W581/GLM4-STUDY.md`), not applied while a refit waits, because the start's cap bounds those rows; GARCH-8 (2) is a condition gate, not a row floor; WIN-4/5/8/10 (b),
a power-of-two mass unit per kernel, goes ahead; HMM-3 (a) and KAL-6 (2) (a) at schema 72; the fixed-lag smoother
(496) is 5-69 times the filter's cost and accepted as opt-in on condition (g), an x86 control showing `kalman` without
the smoother did not slow; `smooth_lag` is refused beside the embargo and beside `label_clock`; isotonic (573) keeps
sklearn's names and `out_of_bounds="nan"`; `closed="right"` for E's seasonal operators, as the siblings; 487's start
is gated on convergence and conditioning, not on `max(500, 3s)` rows; the doc and source size caps move only in the
change that needs them.

### 27.4 Where each task stands

States: **main** = in `rheon/main` 13f5ffe4. **wave** = in `wave-14-15` (a local branch in slot 4, head be69fabe, not pushed;
it holds W14's base 49414c1d and the branches listed in 27.2, with the Windows fixes added last; see the CHANGELOG).
**W14** = merged into `vm/w14-integration` 49414c1d, inside the wave. **Branch only** = finished or stopped on a branch
that is not in the wave; the user assesses it. The tick column says what section 11 shows after this commit.

**Tasks 485-525**

| task | state | branch and sha | what is left | tick |
|---|---|---|---|---|
| 485 time-series scan | step 0 done: numpy estimators and tolerances (A9-A12) | `vm/study-485` e767c089 | closes with 487; the GARCH, ARMA, ETS and DCC tolerances are in its record, section 24 | open |
| 486 `ar` | main (7633a44c, fold 2) | `vm/task-486-ar-spectral` | trend and seasonal terms are deliberately not in `ar`; features come from 489 and 560 | done |
| 487 ARIMA, SARIMA | wave 16 (merged 2026-11-28 from the wip head, slot 4) | `vm/wip-487-arima` 359ad39e | Merged with the JSON helpers dropped for `rheon_core::tagged`; the fixtures and `GOLDEN_SARIMA` were written at the merge, and `sarima/poly.rs`'s own product renamed so the product-memory guard does not count it. Open: `break_wald` under `half_life=inf` on decaying kinds (27.6). Bench budget from CI | done |
| 488 Holt-Winters, ETS | wave (W14) | `vm/task-488-ets` 7dc47757 | multiplicative trends M and Md are a follow-up (`docs/records/ETS.md`); 18 ETS ledger cases fill on the next CI run; the Windows test fix (holt held to an exact mpmath recursion) is in `w14-windows`, added last | done |
| 489 Fourier terms | wave | `vm/task-489-490-seasonal` 32fc2ce2 | the nine fixtures and `with_windows_stl` were written on macOS at the merge | done |
| 490 STL, MSTL | wave (same branch) | same | held to an exact mpmath reference with a derived first-order bound B: rheon within 0.12B, statsmodels within 2B as a second opinion (its macOS arm64 build fuses multiply-adds, so a 0-ulp match holds only on Linux). STL's state holds no libm value. MSTL costs 427 ms an emission at W=2,353 | done |
| 491 spectral | main | `vm/task-486-ar-spectral` | Welch averaging deferred (follow-up); sliding DFT and Lomb-Scargle done | done |
| 492 GARCH family | main (W10); 578a's fixes in W14; the bound-row fix in be69fabe | `vm/review-578a` 3596c651 | GARCH-8 (2) and GARCH-4 (1) in 27.5; GARCH(2,2) is out (weak identification); the fallback projection's stop is a user question (27.6) | done |
| 493 DCC, ADCC | main (W13) | slot branch `task-493-dcc` (merged) | none known | done |
| 494 scan | done | `vm-tools/oracle-gap-scan` 9fd63733 | an umbrella; closes when its children do | open |
| 495 VAR, Granger | wave | `vm/task-495-var` ad2e477b, `vm/task-c17-var-irf` 673c0a25 | none known; the five `vector_ar` fixtures were written on macOS at the merge. `ar` and `vector_ar` loaded after a row at the input bound only after the be69fabe fix to `breaks.rs` | done |
| 496 fixed-lag smoother | wave + Wave 6 (`476ce814`) | `vm/task-496-fixed-lag` 8537bfbe, `task-embargo-smooth-lag` 476ce814 | `kalman_smooth`'s two cases keep the hand-set budgets of bca6c9ba (27.1). List-typed smoothed columns under `embargo` / formula targets done in Wave 6 (`kalman` + `hmm`). The smoother's speedups go to 586 | done |
| 497 EKF, UKF | Wave 3 (`bf2ed3e3`) | `task-497-ekf-ukf` `bf2ed3e3` | EKF + both UKF rules (`scalar_index` measured winner & default, 4.07× faster at `k=20`, feature-order invariant vs `merwe`), `libm` transcendentals, RTS smoother composition, 9×50-seed `filterpy` oracle grid, 5 macOS fixtures; particle filter dropped (27.3); x86/aligned timing owed at 583 | done |
| 498 Hawkes | main (W8); HAWKES-7 in the wave | `task-hawkes7` 4c8161ad | x86 timing of HAWKES-7 (+3.1% on arm64 at `window_events=10`) | done |
| 499 realized volatility | main (W13) | `vm/task-499-realized-vol` | follow-ups of 555: the QS kernel's window form, K-step returns re-summed in O(K), non-integer powers calling `pow` three times per target per row, clock-offset subsampling, cross-target power-variation terms, rewiring realized, rcov, corrchange and the sandwich onto power variation | done |
| 500 GLMs | main (W8); 578b in W14; 581 and GLM-4 in the wave | `task-581-glm-prox` f6bea8be | see 581 | done |
| 501 expectiles | main (W10); 578b in W14 | `vm/review-578b` 8f43d614 | the window allocates about 10 times a row (545, 586) | done |
| 502 kernel regression | Wave 3 (`ac8dcf16`) | study `vm/study-505`, `task-502-krls` `ac8dcf16` | `rp.spec.krls` (ALD-KRLS + Givens sliding-window KRLS, `rbf`/`laplacian`/`poly`/`linear`, opt-in `emit_n_atoms`, 50-seed `scikit-learn` oracle grid `<= 2.25e-14`, 5 macOS fixtures); x86/aligned timing owed at 583 | done |
| 503 online trees | Wave 4 (`60af7061`) | study `vm/study-503` 273026d7, `task-503-online-trees` `60af7061` | `hoeffding_tree_classifier` & `hoeffding_tree_regressor` under `max_state_bytes` (default 256 KiB, ceiling 64 MiB), 50-seed `river` oracle grids, 5 macOS fixtures; x86/aligned timing owed at 583 | done |
| 504 bandits | Wave 4 (`f0168aa2`) | study `vm/study-504` 2ea74776, `task-504-507-bandits-anomaly` `f0168aa2` | `bandit` (`linucb`, `thompson`, `eps_greedy`) with Philox4x64-10 draws keyed by spec name and step, `mabwiser`/longhand oracle grids, macOS fixtures; x86/aligned timing owed at 583 | done |
| 505 streaming PCA | main (W13) | `vm/task-505-pca` | none known | done |
| 506 Gaussian mixtures | wave 16 (merged 2026-11-28, slot 4) | `vm/task-506-gmm` 014a9e64 | Merged with its withheld reasons after main's twelve; the four fixtures, scaling cells, recovery test and proptest were added at the merge. Seed 11 of `full` is a judgment for the user (27.6). Bench budget from CI | done |
| 507 anomaly detectors | Wave 4 (`f0168aa2`) | study `vm/study-504`, `task-504-507-bandits-anomaly` `f0168aa2` | `half_space_trees` (exact `river` parity) and `random_cut_forest` (Guha et al. CoDisp), Philox4x64-10 draws, `max_state_bytes` caps, macOS fixtures; x86/aligned timing owed at 583 | done |
| 508 drift detectors | main (W11) | `vm/study-508` 00581c90 | a DDM/EDDM warning column deferred | done |
| 509 sketches | Wave 2 (`c0612cf6`) | study `vm/study-501` 87c99901, `task-509-audit-hll` `c0612cf6` | HyperLogLog++ and sliding rows/clock windows in `audit` (`distinct_precision`, `distinct_window_rows`, `distinct_window_size`, `closed`, `max_state_bytes`, `approx_n_unique` + per-row `approx_n_unique_<col>`); `datasketch` 50-seed oracle-ledger grid; x86/aligned timing owed at 583 | done |
| 510 nonlinear dependence | Wave 3 (`98e02190`) | study `vm/study-510`, `task-510-nonlinear-dependence` `98e02190` | `rp.spec.dependence` + `ModelBank.dependence()` (MI, `mi_mm`, Spearman, Kendall, xi; 50-seed `sklearn`/`scipy` oracle grid `<= 5e-16`; 5 macOS fixtures); x86/aligned timing owed at 583 | done |
| 511 shrinkage covariance | wave 16 (merged 2026-11-28, slot 4) | `vm/task-511-shrinkage` b13f14d2 | Merged over `ew_cov`'s new hot and cold reads and `ew_class`'s `opts`; the eight fixtures were written at the merge. LW's cost is a user trade-off (27.6) | done |
| 512, 513, 515, 516 | Wave 4 (`91555003`, `627ffcca`) | study `vm/study-511` 44955d09, `task-512-516-features-1`, `task-513-515-conformal-scores` | HC0–HC3 + `huber`/`quantile`/cluster SEs, linear equality `constraints`, top-level `max_state_bytes`, streaming & `rp.eval` scores/interval metrics, multi-level/asymmetric conformal + `emit_conformal_p`, 50-seed oracle grids, macOS fixtures; x86/aligned timing owed at 583 | done |
| 514 DCC `Q` recursion | main (built inside 493) | | none | done |
| 517-525 | Wave 5 (`cd4b66ef`) | `task-519-kalman-extras`, `task-517-521-features-2a`, `task-522-525-features-2b`, `task-524-regression-variants`, `task-525-smaller-options` | `ew_cov` `raw_cov`/`loglik`, `rolling_quantile`/`rolling_rank`/`ewm_mean(adjust=True)`, `kalman` `coef_prior`/`emit_loglik`/`emit_mahal`, ARCH LM/White/Spiegelhalter/Cook's D/DFBETAS, DM HLN+t+loss / Giacomini-White / `mean_seqtest`, `hmm` `smooth_lag`/`spherical`/`params`/conjugate priors, `bocpd` NB hazard/`obs_var`/`HeldCap`, `ewridge` `evidence`+`pred_std`, `lasso` `positive`, `huber` redescending norms, averaged `pa`/`sgd`, `sgd` `l1`/`optimal`/`invariant`, `kmeans` centers/distances/inertia, `ew_class` priors/reg_param/var_smoothing, `holt` known+`forecast_spans`, `corrchange` Holm+`emit_n_flagged`, standalone feature KS under top-level `max_state_bytes`; x86/aligned timing owed at 583 | done |

**Tasks 558-586 and the review batches**

| task | state | branch and sha | what is left |
|---|---|---|---|
| 558 distribution fit | branch only, cloud F (F1), stopped at the pause on its own recommendation | `vm/task-558-distribution-fit` 454b3f63 | normal, Student t and Hansen skew-t are complete; GED has its math module only; its fit, Johnson SU and NIG are not built (each several hours). Special functions held to mpmath (gamma_q_inv at 24 ulps, beta_inc_c at 96) with scipy a second opinion |
| 570 hold served predictions until labels arrive | not started | | design it with the user first |
| 571 per-group step-back policy | Wave 6 (`b975c3ec`) | `task-571-step-back-policy` `b975c3ec` | `on_step_back="error"\|"skip"` composable with `restart_after_step_back` across bank and stream operators, 5 macOS fixtures; x86/aligned timing owed at 583 |
| 572 basis-expansion operator | Wave 6 (`a7261995`) | `task-572-577-basis-formula` `a7261995` | `rp.ops.bspline`, `natural_spline`, `hinge`, `interactions` (zero NumPy), 6×50-seed `scipy`/`sklearn` oracle grids (`<= 7.15e-14`) |
| 573 online isotonic | W14 + Wave 2 | `vm/task-573-isotonic` c16f4be0, `d9faff1e` | oracle-ledger grid added (`isotonic.isotonic`, 7 forms × 50 seeds against scikit-learn, `oracles.toml` + `oracle_hashes.toml`); x86 timing is done (99 ns, 364 ns, 2.5 µs, 42 µs a row at 10, 100, 1,000, 8,000 values; arm64 0.1, 0.3, 2.0, 16 µs) |
| 574 streaming classification metrics | Wave 6 (`8921becc`) | `task-574-class-metrics` `8921becc` | `rp.eval.classification_metrics` & `reliability_bins` (`TDigest` ROC/PR-AUC, exact ECE/MCE/Brier, 2×50-seed `sklearn` grids) + clocked-embargo calibration Bartlett HAC (`2 * embargo`, `HeldCap`, macOS fixture); x86/aligned timing owed at 583 |
| 575 shrinkage toward a parent group | Wave 6 (`f153f150`) | `task-575-parent-prior` `f153f150` | `prior_from`, `prior_weight`, `prior_include_intercept`, dynamic `List(Float64)` `coef_prior` on `ewridge`, DAG topological execution, strictly causal cold-start & `Bank.predict`, 50-seed SciPy oracle grid (`<= 1.12e-13`), 2 macOS fixtures; x86/aligned timing owed at 583 |
| 576 bounds and a fixed sum on `ewridge` | Wave 6 (`bbe01618`) | `task-576-ewridge-qp` `bbe01618` | pure-Rust active-set QP (`coef_min`, `coef_max`, `coef_sum`) on `ewridge` and `rheon.gram.solve`, 50-seed SciPy SLSQP oracle grid (`kkt_err <= 4.22e-15`), 2 macOS fixtures; x86/aligned timing owed at 583 |
| 577 stable `FormulaTarget` form | Wave 6 (`a7261995`) | `task-572-577-basis-formula` `a7261995` | compact S-expression wire form stabilized, `FORMULA_UNSTABLE` warning removed, exhaustive `FormulaTarget`/`Node`/`OpKind` contract test |
| 578 the 2026-11-23 review (214 findings) | every batch reported and merged: c, e, g on main (W13); a, b, d, f, i in W14; h, j and the 578f follow-ups in the wave. Ticked | `vm/review-578a`..`j`, `vm/fix-578f-followups` 483c3728 | the residue is in 27.5 |
| 579 `rp.ops` is the home of every feature | wave | `task-579-ops-move` e53443bb | `tests/test_ops_home.py` guards the root; its `test_scaling` clock test flakes under load 22 |
| 580 API review before each push | standing; applied to W14 (`.claude/coord/w14-api-review.md`, outside the repo) | | apply to the combined wave before its gate |
| 581 GLM exact proximal step, and GLM-4 | wave (merged as 93f8a5e0) | `task-581-glm-prox` f6bea8be, then 3c5a89cc | the v71 glm states were dropped (36th exception). Runaways are 0 everywhere (from 14-64%); the 1,321 of 1,440 log and logit runs with no firing row are digest-equal; the golden's `glm` row 119 moves from 41.87 to 3.87 (target 0.10); no measurable cost on arm64; not timed on x86. Parked: 27.6 |
| 582-586 | the road, 27.1; ticked open | | |

Ticked in this commit, because the wave completes them: 488, 489, 490, 492, 495, 496, 526 (dd280b62), 544, 554, 559,
561 (its second row), 562, 563, 564, 565, 566, 567 and 578 with its ten batches. 497's entry now says EKF and UKF only.
Rows for 582-586 are added.

**Tasks outside those ranges that are open** (none is started unless said): 527 mutation testing over `rheon-polars` (approved, after the review); 528 sharding by merging
states is done as Option A (2026-12-11; Option C is the user's call, and no bank surface yet); 529's and 531's research are done
(`vm/research-529`, `vm/research-531`), 530 Kafka and 533 (discuss 531 with the user) wait; 532 and 536 resumable and
approximate lags (designs done on `vm/study-532b`, nothing built); 534 .NET wrappers (parked; 483 ClickHouse and 484 kdb+ ticked via `rheon-cli` stdio `ipc_stream` + recipe guides); 538 rows and
clock (parts 1-3 merged; marginal bin spans still need a design review); 543 chained models; 545 is 586; 546 the round's
completion criteria; 552 the audit of existing row-count guards.

### 27.5 Open bugs and follow-ups

| id | what it is | state | what to do |
|---|---|---|---|
| HAWKES-7 | a quiet stretch's gap was rounded away in a window, and a node with no excitation reported a fit | done in the wave (`task-hawkes7`: window field `last`, +8 bytes a group, rebased at load; the 60-digit error 2.5 to 1.2e-15; a singular row now reads `not_identified`) | x86 timing owed (+3.1% on arm64 at `window_events=10`) |
| GLM-4 | the log link's target guard: after a refit with no step cap, one far target drove coefficients past 10 on 14-48% of seeds | done and merged with 581 (runaways 0 on every grid; the v71 glm states dropped, exception 36) | x86 timing; the ledger's `log_link_guard` numbers from CI's Linux run. Two questions stay parked (27.6) |
| JSON-NaN | `ModelBank.write_json` refused in 31 of 35 kinds (a NaN written as `null`, or an infinity, cannot be read back): the shared embargo `score_pred`, `deco`'s rho, `garch`'s theta, `tdigest`'s inf | done in the wave (`task-json-nan`: a `rheon_core::tagged` Ser/De wrapper tags every non-finite float in human-readable formats only; msgpack bytes and the fixtures are unchanged; new spellings `-nan` and `nan:0x...` keep a NaN's bits; a sweep exports and resumes every kind) | done at the merge of 487 (wave 16): sarima's two humanfloat deque helpers and 13 annotations dropped, its JSON test routed through `tagged::{Ser,De}` and matching `nan` or `-nan` |
| GARCH-8 (2) | FIGARCH's start under `start_span` waits for 50 rows, a row start for 2,000 | done (`21f1089e`, user-approved Option P1 + F1): both row floors removed for FIGARCH (`start_rows >= 1`, `start_span` closes on span); start gated on `SE(d) <= 1 / (2 sqrt(chi2_1(0.999))) ≈ 0.15195` from Kish-scaled expected Gaussian Fisher info (reusing `garch`'s own `α = 0.001`), 0 state bytes, 0 ulps moved on all fixtures/goldens/oracle seeds | closed (`garch`/`gjr`/`egarch` keep `MIN_START_ROWS = 50` for PLAN 552; GARCH-4 (1) scale range documented) |
| placeholder sum kernel | the clock step's counted row is the placeholder sum kernel that row-only calls carry (task 78) | done (`278494bb`, `WINDOWS_VERSION` 14→15 within schema 72): row-only `with_windows` calls run an empty 0-kernel clock-only core with a direct `plain.rs` path and v9..=14 loader that strips the legacy stand-in; arm64 default layout -31% to -60% ns/row (`window_clock_step_running` -48.9%), -300 B/group, bit-identical | tighten `window_clock_step_running` budget from CI; x86/aligned timing at 583 |
| WIN-4, 5, 8, 10 | the window operators' floating-point behaviour: (b) a power-of-two mass unit per kernel (0 bytes, no time, moves nothing below 2^511) is approved; (c) the variance and (d) anchored reads move tails by more than 5 ulps | (b) done (`2357af7a`, hot-path check unified in `927d30eb`: power-of-two mass unit per kernel from `half_life >= 2^511`, linear small-argument mass, clock-unit `clock_mass` for `Stat::Rate`, 0 state bytes, 0 bits moved below `2^511`); (c) and (d) not started | a Fable pass first establishes by oracle whether (c) and (d) move toward the truth; only a case still open comes to the user |
| STATE-3 | the state file's remaining load checks | done (578i + `7486322e`: span/window byte caps, `rls` pivots, `sgd` `StepGain`, and weight invariants in `glm`, `expectile`, `sgd`, `robust`, `bocpd`, `hmm`, `lasso`) | closed |
| PYO3-2 (1), (2) | XGETBV, and the Windows W^X change (the log says no more) | done (`d9faff1e`): CPUID leaf 1 ECX bit 27 (`OSXSAVE`) + `xgetbv` XCR0 YMM check for `avx`/`avx2`/`fma`, shared `_ExecCode` with Windows `PAGE_READWRITE` → `VirtualProtect(PAGE_EXECUTE_READ)` + `VirtualFree` on failure | verify live Linux x86-64 and Windows test matrix (`vm/check-pyo3-2`) |
| predict_with_floor | the bank's ungated `predict_with_floor` read on scored rows uses the read-ahead stamp; it feeds slot ranking and scaling. `ewm_moments` has the same gap | done (`ec536b92`): audited all 37 models; implemented `predict_with_floor_at`/`predict_at` and extended `reads_at_stamp()` to `hawkes`, `ewm_moments`, `expectile`, `isotonic` (plus `trims_below`), `ddsketch`, and `corrchange`; fixed temporal `label_clock` stamp origin on scored rows; confirmed seasonal `holt` already safe | closed |
| smoothed column under the embargo | `smooth_lag` under an embargo lost a third of its values, so it was refused beside the embargo and `label_clock` | done in Wave 6 (`task-embargo-smooth-lag` `476ce814`): parallel list-typed smoothed outputs (`List(List(Float64))` for `kalman` `smoothed_coef`/`smoothed_se_coef`, `List(Float64)` for `hmm` `smoothed_state<j>`, `List(<clock>)` for `smoothed_for*`, `null` on 0-release rows) across `embargo` and look-ahead formula targets, `LastRow` persistence, `bank_smoothed_embargo` schema-72 fixture, non-delayed flat form unchanged | closed (`label_clock` on `kalman`/`hmm` remains refused by `spec/label_clock.rs` regardless of `smooth_lag`) |
| expectile window allocation | about 10 allocations a row in the window path | noted by 578j | 545 and 586 |
| WIN-1 on x86 | the exact mass fix (e2a0e117) slows the 100-group windowed mean by 1.095 and 1.101 across two layouts, control 0.98 and 1.00; Callgrind +2.6% instructions, in `libm` `exp2` (+5.5M), `mass_between_in` (+3.6M), `feed_inner`, `expm1`: each mass now calls `exp2` | **A30 failed** (R129, cloud A): carrying the discount, 21ce43b8 on `vm/task-a30-win1-cost`, local to A's box and unpushed, is bit-identical to WIN-1 but recovers at most about 2% of the 10% (default-layout 100 groups: 1.095 against base). A is idle | a user trade-off at 583 (27.6): WIN-1's accuracy (error 0.25 down to 7e-17) against about 10% on grouped windowed means |
| x86 timings owed | 581 (arm64: Tweedie power link +34% at 2 features), GLM-4, HAWKES-7, MARG-1 (arm64 1.13 times with a window, +38% window snapshot memory), 578a | not started | a cloud session or the x86 runner (`vm-tools/x86-ci`), part of 583 |
| parked GLM questions | (1) a finite default `step_cap` after a refit; (2) the exact step below p=2 without a refit. The 581 reading of GLM-4's item 2 is accepted: the guard does not apply while a refit waits | parked, not blocking | the user, only if GLM-4's results leave a gap |
| W14's Windows CI | on 5d4315c7 (windows-2022, Python 3.14) 17 tests failed: ddsketch's package comparison (3 against 2 ulps) and `test_second_opinion_ets`'s damped forms (6 to 63 ulps against 5, holt against statsmodels). Also 4 Windows-only Rust tests on 13f5ffe4: power_variation's normalized terms (18 against 16 ulps), the realized decay (56 against 32), `spectral_golden`'s bit claim (7 ulps), `with_windows_profile_units` (5e-9) | fixed in `w14-windows` (ddsketch and holt held to 50-digit mpmath, statsmodels a second opinion; earlier commits address the four); **added to the wave last; see the CHANGELOG** | dispatch CI on all OSes on the final sha; check no platform libm reaches holt's state |
| integration failures of the merge | at the merged tip 300ec0b0: garch refused on load a state saved after a 1e100 row; the garch portability test saved at row 200, before the start; twelve STL and MSTL tests were 1-16 ulps off statsmodels on arm64 | fixed in be69fabe (six commits): `exact()` holds garch's stationarity bounds past 1e-12 and a row whose update is non-finite is skipped; `ar` and `vector_ar` refused after a residual past 1e154 (`breaks.rs`), fixed, and `test_every_kind_loads_after_a_row_at_the_input_bound` sweeps every kind; the portability test saves by condition; STL has an exact mpmath reference (see 490) | the quick tier passed (20,267) and the lints are green; the full gate is still to run on the final sha |
| garch's fallback projection stop | the fallback projection stops at 1e-14 of the largest value | open for the user | 27.6 |
| libm values in look-ahead rows | a look-ahead window's rows can hold libm values in the state (allowed by CLAUDE.md's tolerance rule) | open for the user | 27.6 |
| W13's other CI failures | Linux: `spectral_window` 1 ulp (a fixture written on a VM); Oracles: the R job lacked `libcurl4-openssl-dev` and `libssl-dev`, and the ledger needed 58 new cases applied; Mutants: baselines failed on the fixture | fixed in W14 and `w14-oracles` d97b53cb (deco's `rows_to_midpoint_median` raised 95 to 99.5 with a `[[raised]]` entry) | rerun Mutants and Oracles on the pushed sha |
| W14-15's CI on 9dc4d2ec (2026-11-25) | **CI**: every Linux and Windows leg failed both crates' `the_committed_fixtures_are_what_this_build_writes`. Four `vector_ar` fixtures differed in the inner fit's `sig2` by about 4e-6 on x86-64. `bank_since_2_0`'s `garch` differed by OS, and windows-latest's exact input check failed. macOS 3.12 failed `test_figarchs_wait_is_arch_likelihood_ratio_test` (both iid cases dropped). **Mutants**: every shard's baseline failed on the fixtures. **Budgets**: about 20 cases were over budget, each traced to its merge by measuring runs at 27 points of the wave | fixed on `vm/fix-w1415-portability`. (1) `vector_ar`: a row-by-row dump on arm64 and a Linux runner showed every accumulator bit-identical and the inner `EwRidge`'s solve the first difference, at rows where the ridge-0 Gram is singular. `VectorAr` withholds those rows, but the inner `sig2` learned their residuals. It now learns only from the rows whose prediction the model reports from the fit (`EwRidge::hold_residual`, not state); no output moves. The fixture cases are on `Targets::Separate`, since `Linear`'s two targets share one noise draw and a VAR's lags of them are near singular. (2) `bank_since_2_0`'s frame takes the `libm` crate's `log` and `cos`. (3) The figarch test's set check counts a fit on a face, at SLSQP's reach (`within_set`). (4) The budgets: 19 raised, each naming its merge, plus 2 tightenings and 22 first budgets (5053cb56). The fixtures of both crates pass on ubuntu-24.04, windows-2022 and windows-latest (the `vm/diag-x86` workflow, not merged) | rerun CI, Mutants and Oracles on the pushed sha; `holt`'s ETS Oracles cells (6 to 7 ulps against the ledger's 5) wait for 27.6's `exp2` answer. On d4e7b747: CI, Budgets and Benchmark green; Mutants 16 on the changed lines, 14 caught, 2 survivors in `EwRidge`'s σ² guard (`weight > 0.0` as `>=`, and the guard's `pred[j * nc]` as `j / nc`), each killed by a test of its own, checked against the mutant applied by hand |
| `formula_target_held1k` | 557's codegen costs about 77 instructions a row; the mechanism was never found | resolved (2026-11-24): `budgets.toml` carries its `[[raised]]` entry (12,420,859 to 12,706,166, citing 557, CLOCK-1/STRM-1, REG-12) | closed |
| OSV Advisories on `a3686810` (2026-11-26) | five RUSTSEC advisories in the shipped Rust graph (`url` 2.5.8, `zstd` 0.13.3, `zstd-safe` 7.2.4 ×2, `zstd-sys` 2.0.16) | closed (`4fb9bd7f`, Advisories workflow green on push) | closed |
| 578 residue | Wave 2 (`bca022cc`: `SPAN-2`/`SPAN-3`/`REG-11` all 16 `HeldCap` models atomic) + Wave 3 (`cf672a6a`: `TEST-3`, `TEST-6`, `PY-13 (1)`, `TEST-10` 73/73 proptests + 2 overflow fixes in `spectral`/`realized`/`power_variation`, `TEST-11`; `635da03f`: `MERGE-2`, `MERGE-4`, `BANK-4`, `BANK-11`, `BANK-12`, `PY-15 (5, 6)`, `DIAG-10 (2, 3)`, `PY-10`). Remaining trade-offs/user calls: `SPAN-1`, `PY-14`, `MERGE-3`, `DIAG-3 (1)`, `DIAG-7`, `DIAG-9`, `AUDIT-3 (2)`, `EXP-2 (2)` (cost measurement) | non-parked items done; trade-offs in 27.6 | `docs/records/REVIEW-2026-11-23-OUTCOMES.md` has each row |

### 27.6 For the user to decide when the pause ends

1. **Scope and order after the pause.** Which of the not-started tasks in 27.4 stay in the next release, and whether
   the release waits for them. 487 (359ad39e), 511 (b13f14d2) and 506 (014a9e64) are merged on wave 16. The branches that wait for
   assessment, none in the wave: 558 (454b3f63, GED's fit, Johnson SU and NIG not built), 497 (3a985610, design only, EKF and UKF
   only) and A30 (21ce43b8, unpushed on A's box, failed).
2. **Open trade-offs.**
   - **WIN-1's accuracy against about 10%** on grouped windowed means (error 0.25 down to 7e-17; A30 recovered about 2%
     of the cost, bit-identically, and no more).
   - **The parked GLM questions**: a finite default `step_cap` after a refit, and the exact step without a refit below p=2.
   - **`break_wald` under `half_life=inf`** on decaying kinds (487's open question).
   - **Ledoit-Wolf's cost** (511): x1.84-1.94 against main, where OAS costs x1.32-1.36 and a fixed shrinkage x1.20-1.28.
   - **garch's fallback projection stop** at 1e-14 of the largest value.
   - **Libm values held in look-ahead window rows**, allowed by CLAUDE.md's tolerance rule but a state that carries a platform's libm.
   - **E's seed 11** (506): a local optimum 0.78 off, with a likelihood below sklearn's, for judgment.
   - **holt's decays and the platform's `exp2`** (the Windows worker's report). holt's gains, `phi` and `phi^s` use the
     platform's `exp2`, so its state carries the platform's last bits. CLAUDE.md allows this where the cross-OS tests
     compare within a stated tolerance, and holt's fixtures pass on every OS. Moving it to `Decay::portable_factor` (the
     `libm` crate) would make its state bit-identical across OSes, at about 1.4x on `exp2`.
   - **`ewm_profile`'s harmonic variance with no residual degrees of freedom** (the same report): a fit through every
     row, 3 rows at one harmonic. The state fixture now needs 4 rows. Whether to withhold the variance when the fit
     has no residual degrees of freedom is a design choice; on 3 rows, 13 of 40 reads were withheld or read 1e-19,
     depending on the platform.
3. **F's question (558).** Whether to continue with GED's fit, Johnson SU and NIG, each several hours.
4. **The big review (584)** is the user's trigger, and **the release (585)** the user's word.
5. **Upstream.** Nothing was ever filed upstream. Two findings are the user's to report if wanted: py-polars 2.1.0's lazy
   `merge_sorted` breaks cross-frame ties in no fixed order (the eager form keeps the left first), and Polars'
   `timezones` feature without `dtype-date` fails to compile `polars-io` (not searched for a duplicate). `rrcf` 0.4.4's
   leaf cut (64% of insertions cut dimension 0) is a third.
6. **A coordination question the log leaves open.** F reported that its session's commit attribution says Haiku 5.5,
   the model of the coordinating session, while workers commit as Opus. The coordinator wrote "attribution is settled as
   Opus" and amended nothing; the log does not say the user ruled on it.
