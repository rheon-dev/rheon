<!-- kind: reference -->
# rheon cheatsheet

Quick copy-paste reference of the eighteen most common rheon streaming patterns. Every snippet uses lazy Parquet scans (`pl.scan_parquet`) and the canonical imports `import polars as pl` and `from rheon import polars as rp`. For model formulas and defaults, see [MODELS.md](MODELS.md). For error diagnosis, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Core streaming loop and surfaces

These four patterns cover lazy Parquet pipelines, reading fields and coefficients, manual chunk loops, and state lifecycle workflows.

### 1. Stream Parquet to Parquet in bounded memory

Chain `pl.scan_parquet`, `.rheon.fit_predict`, and `sink_parquet` so RAM never grows with dataset length. See [Run a bank in a query](how-to/run-a-bank-in-a-query.md) and [Bound a run's memory](how-to/bound-memory.md):

```python
import polars as pl
from rheon import polars as rp

spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=50.0)
(
    pl.scan_parquet("ticks.parquet")
    .rheon.fit_predict([spec], save_state="bank.state", chunk_size=100_000)
    .sink_parquet("out.parquet")
)
```

### 2. Unnest output fields and read final coefficients

Flatten each spec output column into scalar columns with `.rheon.unnest`, then pivot `bank.coef()` to inspect final slopes. See [Read the coefficients](how-to/read-the-coefficients.md) and [Find an output field](how-to/find-an-output-field.md):

```python
flat = pl.scan_parquet("out.parquet").rheon.unnest([spec], separator="_").collect()
bank = rp.ModelBank.load("bank.state")
wide_coef = bank.coef("ridge").pivot(on="term", index=["spec", "group", "target"], values="coef")
```

### 3. Drive a bank in a chunked Python loop

Iterate `collect_batches` when you need custom per-chunk feature work or side effects between chunks. See [Run a bank in a Python loop](how-to/run-a-bank-in-a-python-loop.md):

```python
bank = rp.ModelBank([spec])
for chunk in pl.scan_parquet("ticks.parquet").collect_batches(chunk_size=100_000):
    scored = bank.fit_predict(chunk)
```

### 4. Save, resume on overlapping input, and serve frozen

Reload a saved state, drop already-learned rows with `bank.skip_learned`, and serve frozen predictions with `.rheon.predict` or `weight=0`. See [Save a state](how-to/save-a-state.md), [Resume from a saved state](how-to/resume-from-a-saved-state.md), [Serve from a saved state](how-to/serve-from-a-saved-state.md), and [Hold a row back](how-to/hold-a-row-back.md):

```python
bank = rp.ModelBank.load("bank.state")
unseen = bank.skip_learned(pl.scan_parquet("ticks.parquet"))
bank.fit(unseen)
served = pl.scan_parquet("ticks.parquet").rheon.predict("bank.state").collect()
w0 = rp.spec.ewridge("w0", targets=["y"], features=["x0", "x1"], weight="w", half_life=100.0)  # w == 0 predicts only
```

## Clocks, decay, groups, and windows

These six patterns control irregular clocks, feature clocks, group isolation, hard windows, streaming features, and causal forward targets.

### 5. Temporal clock with half-life, gap cap, and sessions

Match duration strings (`"10m"`, `"30m"`) to `Datetime`, `Date`, or `Duration` clocks, and set `session_gap` (or `"reset"`) across trading-day boundaries. See [Handle sessions, gaps and steps back](how-to/handle-sessions-gaps-and-steps-back.md):

```python
daily = rp.spec.ewridge(
    "daily", targets=["y"], features=["x0", "x1"],
    clock="ts", half_life="10m", gap_cap="30m", session="day", session_gap="5m",
)
```

### 6. Numeric clock or local regression along a feature

Pass plain numbers for a numeric clock such as cumulative volume or a sorted feature column. See [Fit locally along a feature](how-to/fit-locally-along-a-feature.md):

```python
local_vol = rp.spec.ewridge(
    "local_vol", targets=["y"], features=["x1"],
    clock="vol", half_life=0.5, gap_cap=2.0,
)
```

### 7. Per-group models and bounded group eviction

Isolate state per group key with `group=`, and close completed ascending keys automatically with `group_close="monotone"` (or `"session"`). See [Fit one model per group](how-to/fit-one-model-per-group.md) and [Close groups and read each one's row](how-to/close-groups.md):

```python
by_day = rp.spec.ewridge(
    "by_day", targets=["y"], features=["x0", "x1"],
    clock="t", half_life=100.0, gap_cap=50.0, group="day", group_close="monotone",
)
grp_bank = rp.ModelBank([by_day])
grp_bank.fit(pl.scan_parquet("ticks.parquet"))
closed = grp_bank.closed_groups("by_day")
```

### 8. Hard cutoff window with snapshot budget

Drop every row older than `window_size` to exact zero weight and bound stored copies with `snapshot_every` and `window_budget`. See [Forget rows past a window](how-to/forget-rows-past-a-window.md):

```python
hard_win = rp.spec.ewridge(
    "hard_win", targets=["y"], features=["x0", "x1"],
    clock="t", half_life=50.0, gap_cap=20.0,
    window_size=100.0, snapshot_every=10.0, window_budget={"thin": 64.0},
)
```

### 9. Backward streaming features, cross-ranks, and splines

Build spline basis columns in `with_columns`, then stream irregular-clock EWMAs and cross-group ranks with `.rheon.with_windows`. See [Make window features](how-to/make-window-features.md), [Compare each group with the others](how-to/compare-each-group-with-the-others.md), and [Fit a curve with splines](how-to/fit-a-curve-with-splines.md):

```python
features_lf = (
    pl.scan_parquet("ticks.parquet")
    .with_columns(rp.ops.natural_spline("x0", knots=[-1.0, 0.0, 1.0]))
    .rheon.with_windows(
        x0_ema=rp.ops.ewm_mean("x0", half_life="2m", window_size="10m"),
        x0_rank=rp.ops.cross_rank("x0"),
        clock="ts", gap_cap="5m", group="stock_id",
    )
)
```

### 10. Forward-looking target with causal embargo or late target arrival

Pair any `reverse=True` formula target with `embargo >= window_size` so future rows never leak into predictions. Pass `label_clock=` when target arrival times vary per row. See [Make a target that looks ahead](how-to/make-a-target-that-looks-ahead.md) and [Learn targets known late](how-to/learn-targets-known-late.md):

```python
y_fwd = rp.ops.ewm_mean("y", half_life=5.0, window_size=10.0, reverse=True).alias("y_fwd")
fwd = rp.spec.ewridge("fwd", targets=[y_fwd], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=50.0, embargo=10.0)
late = rp.spec.ewridge("late", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=50.0, label_clock="known_t")
```

## Grids, priors, constraints, and Grams

These three patterns fit parameter grids in one pass, share strength across groups with constraints, and pool exported Grams offline.

### 11. Shared-Gram ridge and half-life grid with online selection

Pass lists for `half_life` and `ridge` to share one Gram per half-life. Switch or blend online with `emit_selected` and `emit_averaged`, or score sequentially with `rp.eval.grid_search`. See [Choose among a grid's settings](how-to/choose-among-a-grid-online.md) and [CALIBRATION.md](CALIBRATION.md):

```python
grid = rp.spec.ewridge(
    "grid", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=50.0,
    half_life=[50.0, 200.0], ridge=[0.0, 0.1, 1.0],
    emit_selected=True, emit_averaged=True,
)
scores = rp.eval.grid_search(pl.scan_parquet("ticks.parquet"), grid, n_splits=2)
```

### 12. Hierarchical shrinkage and box, sum, or linear constraints

Shrink sparse groups toward a pooled parent spec with `prior_from` and `prior_weight`. Enforce box, sum, or linear equality constraints with `coef_min`, `coef_max`, `coef_sum`, and `constraints`. See [Shrink each group's fit toward a parent](how-to/shrink-each-groups-fit-toward-a-parent.md) and [Bound the coefficients](how-to/bound-the-coefficients.md):

```python
parent = rp.spec.ewridge("parent", targets=["y"], features=["x0", "x1"], half_life=float("inf"))
child = rp.spec.ewridge(
    "child", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
    group="stock_id", prior_from="parent", prior_weight=20.0, prior_include_intercept=False,
)
bounded = rp.spec.ewridge("bounded", targets=["y"], features=["x0", "x1"], half_life=float("inf"), coef_min=0.0, coef_sum=1.0)
linear_eq = rp.spec.ewridge("eq", targets=["y"], features=["x0", "x1"], half_life=float("inf"), constraints=([[1.0, 1.0]], [1.0]))
```

### 13. Offline Gram pooling, ridge solves, and LARS path

Export per-group Grams with `bank.gram()`, pool them via `rp.gram.merge`, and solve ridge grids or trace LARS knots offline. See [Fit weekly Grams in one pass](how-to/fit-weekly-grams-in-one-pass.md), [Fit a ridge from a Gram](how-to/fit-a-ridge-from-a-gram.md), [Choose columns on the lasso path](how-to/choose-columns-on-the-lasso-path.md), and [GRAM.md](GRAM.md):

```python
g_spec = rp.spec.ewridge("g", targets=["y"], features=["x0", "x1"], half_life=float("inf"), group="stock_id")
g_bank = rp.ModelBank([g_spec])
g_bank.fit(pl.scan_parquet("ticks.parquet"))
pooled = rp.gram.merge(g_bank.gram("g"))
coefs = rp.gram.solve(pooled, ridge=[0.0, 0.1])
path = rp.gram.lars_path(pooled, target="y")
```

## Diagnostics, intervals, data quality, and command line

These two patterns combine readiness gates, robust standard errors, conformal intervals, break tests, audits, stream alignment, and the command line.

### 14. Warm-up gates, HC2 and HAC standard errors, conformal intervals, and breaks

Enable readiness gates alongside HC2 and Newey-West HAC standard errors, conformal intervals, and CUSUM/Wald break tests in one spec. See [Decide when a model is ready](how-to/decide-when-a-model-is-ready.md), [Check a coefficient's standard error](how-to/check-standard-errors.md), [Put an interval on a prediction](how-to/put-an-interval-on-a-prediction.md), and [Detect a break](how-to/detect-a-break.md):

```python
diag = rp.spec.ewridge(
    "diag", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=50.0,
    min_weight=20.0, max_error_inflation=1.2,
    emit_se_coef=True, emit_robust_se=True, robust_se_types=["hc2"], horizon_rows=5,
    conformal=0.9, emit_breaks=True,
)
```

### 15. Data quality audit, stream alignment, atomic state bundles, and command line

Audit columns with `rp.spec.audit` and `bank.check()`, align or bar raw ticks with `rp.stream.*`, and bundle multi-stage states with `save_checkpoint`. See [Check data quality](how-to/check-data-quality.md), [Align series that tick at their own times](how-to/align-series-that-tick-at-their-own-times.md), [Merge streams by the clock](how-to/merge-streams-by-the-clock.md), [Aggregate ticks into bars](how-to/aggregate-ticks-into-bars.md), and [Checkpoint a pipeline of stages](how-to/checkpoint-a-pipeline-of-stages.md):

```python
aud = rp.spec.audit("aud", columns=["x0", "x1", "y"], clock="t", gap_cap=50.0)
aud_bank = rp.ModelBank([spec, aud])
aud_bank.fit(pl.scan_parquet("ticks.parquet"))
findings = aud_bank.check()
bars = rp.stream.bars(pl.scan_parquet("ticks.parquet"), clock="ts", kind="count", threshold=10, last_y=pl.col("y").last())
rt = rp.stream.refresh_time(pl.scan_parquet("ticks.parquet"), series="stock_id", names=["A", "B"], clock="ts", value="y")
merged = rp.stream.merge(pl.scan_parquet("a.parquet"), pl.scan_parquet("b.parquet"), clock="ts")
rp.stream.save_checkpoint("pipe.checkpoint", {"bank": aud_bank})
```

Run the same TOML bank directly from disk without Python via the standalone command line. See [Run a bank from the command line](how-to/run-a-bank-from-the-command-line.md) and [RUNNER.md](RUNNER.md):

```sh
rheon --config bank.toml --save-state bank.state
```

## Classification, nonlinear models, and time-series structure

These three patterns show generalized linear, multiclass, ordinal, censored, and factorization-machine models, online trees, forests, rules, and ensembles, and dynamic factors, Markov-switching regimes, and spot realized covariance.

### 16. GLMs with exposures, multiclass, ordinal, censored, and factorization machines

Fit Poisson hazard exposures or binomial `glm` under `se_gate="probability"`, multiclass `multinomial`, ordered-class `ordinal`, censored `tobit`, and field-aware `fm` in one bank. See [Fit a generalized linear model](how-to/fit-a-generalized-linear-model.md), [Fit a hazard model](how-to/fit-a-hazard-model.md), [Regression models](models/regression.md), and [Clustering and classification](models/clustering.md):

```python
haz = rp.spec.glm("haz", targets=["died"], features=["x0", "x1"], family="poisson", exposure="at_risk", half_life=float("inf"))
prob = rp.spec.glm("prob", targets=["died"], features=["x0", "x1"], family="binomial", se_gate="probability", half_life=200.0)
mc = rp.spec.multinomial("mc", features=["x0", "x1"], label="cls", classes=["a", "b", "c"], half_life=200.0)
ord_fit = rp.spec.ordinal("ord", features=["x0", "x1"], label="grade", classes=["low", "mid", "high"], half_life=200.0)
tob = rp.spec.tobit("tob", targets=["y"], features=["x0", "x1"], left=0.0, half_life=200.0)
fm = rp.spec.fm("fm", targets=["y"], features=["x0", "x1", "x2"], n_factors=4, fields=["user", "user", "item"], half_life=200.0)
```

### 17. Online trees, forests, rules, nearest neighbors, and ensembles

Combine adaptive random forests (`arf_*`), Hoeffding adaptive trees (`hat_*`), stochastic gradient trees (`sgt_*`), `amrules`, windowed `knn_*`, and `online_bagging` or `online_boosting` wrappers over any allowed base spec. See [Forecasting, kernels, and trees](models/forecasting-and-trees.md) and [Clustering and classification](models/clustering.md):

```python
arf = rp.spec.arf_regressor("arf", targets=["y"], features=["x0", "x1"], n_models=10, seed=0)
hat = rp.spec.hat_classifier("hat", features=["x0", "x1"], label="cls", classes=["a", "b"])
sgt = rp.spec.sgt_regressor("sgt", targets=["y"], features=["x0", "x1"])
rules = rp.spec.amrules("rules", targets=["y"], features=["x0", "x1"])
knn = rp.spec.knn_regressor("knn", targets=["y"], features=["x0", "x1"], n_neighbors=15, window_rows=500)
bag = rp.spec.online_bagging(rp.spec.hoeffding_tree_regressor("bag", targets=["y"], features=["x0", "x1"]), method="adwin", n_models=10)
boost = rp.spec.online_boosting(rp.spec.hoeffding_tree_classifier("boost", features=["x0", "x1"], label="cls", classes=["a", "b"]), method="bole", n_models=10)
```

### 18. Dynamic factors, Markov-switching regimes, decaying ARIMA/GARCH, and spot covariance

Extract common factors with `dynamic_factor`, fit Markov-switching regressions with `hmm(targets=[...])`, let `sarima` or `garch` forget older dynamics via `half_life`, and track per-row noise-robust `rcov` with `spot_bandwidth`. See [Forecasting, kernels, and trees](models/forecasting-and-trees.md), [Sequential tests and regimes](models/regimes.md), [Volatility, distributions, and sketches](models/volatility-and-distributions.md), and [Covariance, moments, and dependence](models/covariance-and-moments.md):

```python
dfm = rp.spec.dynamic_factor("dfm", targets=["y0", "y1", "y2", "y3"], n_factors=1, factor_order=1, smooth_lag=5, half_life=500.0)
ms = rp.spec.hmm("ms", targets=["y"], features=["x0"], n_components=2, order=1, precision_prior=0.1, half_life=500.0)
sar = rp.spec.sarima("sar", targets=["y"], order=(1, 0, 1), half_life=500.0)
vol = rp.spec.garch("vol", targets=["y"], vol="gjr", half_life=500.0)
spot = rp.spec.rcov("spot", features=["r0", "r1"], clock="t", gap_cap=60.0, spot_bandwidth=300.0, spot_kind="lag1")
```

## Top-10 gotchas

Check this summary whenever a pipeline refuses input, grows in RAM, or emits unexpected nulls.

| # | gotcha | quick fix | troubleshooting anchor |
|---|---|---|---|
| 1 | `clock=` set without `gap_cap=` | always pass a finite positive `gap_cap=` matching the clock's unit | [Spec and schema refusals](TROUBLESHOOTING.md#spec-and-schema-refusals) |
| 2 | plain numbers passed on a `Datetime` clock (or durations on a float clock) | use `"10m"` / `pl.duration(...)` for temporal clocks and floats for numeric clocks | [Spec and schema refusals](TROUBLESHOOTING.md#spec-and-schema-refusals) |
| 3 | forward `reverse=True` target under `fit_predict` without enough `embargo` | set `embargo >= window_size`, or use `ModelBank.fit` / `rheon --no-output` | [Spec and schema refusals](TROUBLESHOOTING.md#spec-and-schema-refusals) |
| 4 | unsorted input or overlapping resume causing a clock step-back refusal | sort by clock with `maintain_order=True`, or drop prior rows with `bank.skip_learned` | [Clock ordering, step-backs, and `bank.is_broken`](TROUBLESHOOTING.md#clock-ordering-step-backs-and-bankis_broken) |
| 5 | `OrderNotGuaranteedWarning` after a Polars `join` or `group_by` | pass `maintain_order="left"` on `join` and `maintain_order=True` on `group_by` / `sort` | [Clock ordering, step-backs, and `bank.is_broken`](TROUBLESHOOTING.md#clock-ordering-step-backs-and-bankis_broken) |
| 6 | high OS RSS while `bank.total_bytes()` stays tiny | move `filter`/`with_columns` after `.rheon.fit_predict`, set `POLARS_ROW_GROUP_PREFETCH_SIZE=1`, cap `POLARS_MAX_THREADS` | [Memory caps, budgets, and unexpected RSS growth](TROUBLESHOOTING.md#memory-caps-budgets-and-unexpected-rss-growth) |
| 7 | unbounded `group=` keys (such as dates or order IDs) hitting `max_total_bytes` | enable `group_close="monotone"` / `"session"` or call `bank.drop_groups(...)` | [Memory caps, budgets, and unexpected RSS growth](TROUBLESHOOTING.md#memory-caps-budgets-and-unexpected-rss-growth) |
| 8 | `weight_sum >= min_weight` yet predictions stay null with `below_min_weight` | sparse targets gate on per-target weight; enable `emit_target_weight=True` to inspect `weight_sum_<target>` | [All-null predictions and `withheld_reason` codes](TROUBLESHOOTING.md#all-null-predictions-and-withheld_reason-codes) |
| 9 | plain `se_coef` far too small on overlapping forward targets or daily shocks | enable `emit_robust_se=True` with `horizon_rows=` (for HAC) or `robust_se_types=["cluster"]` with `session=` | [Statistical, numerical, and operational traps](TROUBLESHOOTING.md#statistical-numerical-and-operational-traps) |
| 10 | `bank.is_broken` set `True` after a mid-chunk cap refusal | reload the last saved state under larger caps (`max_state_bytes` / `max_total_bytes`) and replay the chunk | [Clock ordering, step-backs, and `bank.is_broken`](TROUBLESHOOTING.md#clock-ordering-step-backs-and-bankis_broken) |
