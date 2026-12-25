<!-- kind: how-to -->
# Evaluate an output frame

Score a bank's out-of-sample predictions after a run — by spec, by group, or across clock windows — or online row by row during streaming. Evaluate outputs larger than RAM directly from lazy queries with `rp.eval`, score renamed or forward-looking targets, and audit predicted probabilities.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A [bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) output containing each spec's [output column](../GLOSSARY.md#what-a-bank-writes) and target columns — or, when the output exceeds RAM, the lazy query producing it (or scanning it from Parquet).

## Score the output by spec, group and window

`rp.eval` aligns each [slot](../GLOSSARY.md#grids)'s [out-of-sample](../explanation/out-of-sample.md) prediction against its realized target to compute `R²`, `IC` (correlation), `hit_rate` (sign accuracy), and `mse` ([Is another model better?](../DIAGNOSTICS.md#is-another-model-better)).

Every `rp.eval` scorer enforces the same [range of numbers](../DATA-QUALITY.md#the-range-of-numbers) as the bank itself:

- Only rows where both prediction and target are finite and within `1e100` in magnitude are scored (excluding warm-up nulls, skipped rows, NaNs, ±inf, and out-of-range values).
- Weighted evaluations (such as `weight=` in `rp.eval.sums`) skip rows whose weight is outside exact `0` or `1e-100` to `1e100` in magnitude.
- Windowed evaluations (`rp.eval.window_metrics`) skip rows whose float clock exceeds `1e100` in magnitude.

1. **Collect into memory or pass the lazy query directly.** Every scoring helper accepts either an eager frame or a lazy query, streaming lazy queries chunk by chunk ([Score an output too large to hold](#score-an-output-too-large-to-hold)).
2. **Compare multiple specs at once with `rp.eval.compare_specs(out, [...])`,** returning one row per spec and slot.
3. **Break scores down by group with `rp.eval.metrics(out, spec, group=...)`.**
4. **Track performance over tumbling clock windows with `rp.eval.window_metrics(out, spec, clock=..., every=...)`,** starting each window at `window_start`.
5. **Check whether differences exceed noise** via `rp.eval.diebold_mariano` or `rp.eval.seqtest` ([Compare two models](compare-two-models.md)).

For a custom Polars `group_by`, call `rp.eval.unpack(out, "ridge")` to melt every slot into long form (`target`, `pred`, `y`). This script fits a ridge and a Kalman filter across three drifting stocks and scores them every way:

<details>
<summary>Generate synthetic input data (<code>stocks.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 3 stocks (20,000 rows each) with independent random-walk slopes on x0.
rng = np.random.default_rng(13)
n = 20_000
x0, x1, e = rng.standard_normal((3, 3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.01, (3, n)), axis=1)
pl.DataFrame(
    {
        "t": np.tile(np.arange(n, dtype=float), 3),
        "stock": np.repeat(["A", "B", "C"], n),
        "x0": x0.ravel(),
        "x1": x1.ravel(),
        "y": (b * x0 + 0.5 * x1 + e).ravel(),
    }
).sort("t", "stock").write_parquet("stocks.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

stocks = pl.scan_parquet("stocks.parquet")

# 1. Fit ridge and drifting-coefficient Kalman filter side by side per stock.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, group="stock")
ridge = rp.spec.ewridge("ridge", half_life=500.0, **common)
kalman = rp.spec.kalman("kalman", half_life=500.0, coef_half_life=100.0, **common)  # adapting slopes
out = stocks.rheon.fit_predict([ridge, kalman]).collect()

# 2. Score both specs in one summary table.
for spec, n_, r2, ic, hit, mse in rp.eval.compare_specs(out, [ridge, kalman]).select("spec", "n", "r2", "ic", "hit_rate", "mse").iter_rows():
    print(f"{spec:7} {n_} rows: R² {r2:.4f}, IC {ic:.4f}, hit rate {hit:.4f}, mse {mse:.4f}")
# 3 and 4. Break ridge scores down by stock and by 5,000-unit clock windows.
for stock, r2 in rp.eval.metrics(out, "ridge", group="stock").select("stock", "r2").iter_rows():
    print(f"ridge on {stock}: R² {r2:.4f}")
for start, r2 in rp.eval.window_metrics(out, "ridge", clock="t", every=5_000.0).select("window_start", "r2").iter_rows():
    print(f"ridge from t = {start:>6.0f}: R² {r2:.4f}")
# 5. Test statistical significance of kalman's lead via Diebold-Mariano and seqtest.
dm, p = rp.eval.diebold_mariano(out, a="kalman", b="ridge").select("dm", "p_value").row(0)
log_e = rp.eval.seqtest(out, a="kalman", b="ridge").select(pl.col("seqtest").struct.field("log_e_a_y")).max().item()
print(f"kalman against ridge: dm {dm:.2f}; the betting evidence peaked at log_e_a {log_e:.2f} (ln 20 = 3.00)")
```

```text
ridge   59976 rows: R² 0.7900, IC 0.8890, hit rate 0.8256, mse 1.0337
kalman  59976 rows: R² 0.7928, IC 0.8904, hit rate 0.8265, mse 1.0197
ridge on A: R² 0.8089
ridge on B: R² 0.8527
ridge on C: R² 0.5587
ridge from t =      0: R² 0.6809
ridge from t =   5000: R² 0.7853
ridge from t =  10000: R² 0.8200
ridge from t =  15000: R² 0.8240
kalman against ridge: dm 11.55; the betting evidence peaked at log_e_a 9.49 (ln 20 = 3.00)
```

`kalman` lowers MSE from `1.0337` to `1.0197`. Over the 59,976 rows both predict, that margin yields `dm = 11.55` and peak `log_e_a = 9.49` (well above `ln 20 = 3.00`). Per-stock `R²` differs because each stock's slope drifted to a different magnitude against fixed unit noise, and the opening window sits lowest (`0.6809`) because it includes warm-up rows.

## Score each row as the stream runs

Enable `emit_metrics` to record exponentially weighted out-of-sample metrics directly on each output row at the model's half-life, letting live services track error in real time. `emit_metrics=True` emits `ic_<t>`, `r2_<t>`, and `hit_rate_<t>`. Passing a list selects specific metrics:

| name | output field | per-row score |
|---|---|---|
| `"mae"` | `mae_<t>` | `\|y − pred\|` |
| `"pinball"` | `pinball_<t>` (on a quantile fit) or `pinball_q<τ>_<t>` (for each level in `metric_quantiles`) | `max(τ (y − pred), (τ − 1)(y − pred))` |
| `"log_loss"` | `log_loss_<t>` (on a logistic fit) | `−y ln p − (1 − y) ln(1 − p)`, a label `y` past 0 or 1 read as that end, as the fit learns it |
| `"coverage"`, `"width"`, `"winkler"` | `coverage_<t>`, `width_<t>`, `winkler_<t>` (with `conformal`) | interval hit indicator, width `hi − lo`, and Winkler score |

1. **Pass the desired metric names to `emit_metrics`** (such as `["mae", "pinball"]`) and add `metric_quantiles` when evaluating pinball loss on non-quantile specs.
2. **Run the query and inspect the metric fields on live rows** (such as the latest row).
3. **Compute the same losses post-run with `mae=True` and `quantiles=[...]` in `rp.eval.metrics`.** This adds `mae`, `pinball_q<τ>`, and `d2_pinball_q<τ>` (fractional pinball reduction relative to a constant target `τ`-quantile baseline).

Pinball loss evaluates quantile accuracy directly and ranks a quantile fit ahead of a mean fit that wins on MAE. This script compares `ewridge` (with a 90% conformal interval) against `quantile(quantile=0.9)`:

```python
# Generate 20,000 rows of y = 1.0 x0 + 0.5 x1 + noise.
rng = np.random.default_rng(14)
n = 20_000
x0, x1 = rng.standard_normal((2, n))
pl.DataFrame({"x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + rng.standard_normal(n)}).write_parquet("scored.parquet")

# 1. Track online MAE, pinball, and interval scores on ridge alongside a 90% quantile fit.
common = dict(targets=["y"], features=["x0", "x1"], half_life=1_000.0)
mean_fit = rp.spec.ewridge(
    "ridge", conformal=0.9, **common,
    emit_metrics=["mae", "pinball", "coverage", "width", "winkler"], metric_quantiles=[0.5, 0.9],
)
q90_fit = rp.spec.quantile("q90", quantile=0.9, emit_metrics=["mae", "pinball"], **common)
out = pl.scan_parquet("scored.parquet").rheon.fit_predict([mean_fit, q90_fit]).collect()

# 2. Print streaming metrics from the final row.
for name in ("ridge", "q90"):
    last = out[name].struct.unnest().row(-1, named=True)
    scores = {k: v for k, v in last.items() if k.startswith(("mae", "pinball", "coverage", "width", "winkler"))}
    print(name, ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))

# 3. Verify against post-run rp.eval.metrics over the second half of the stream.
for spec in (mean_fit, q90_fit):
    row = rp.eval.metrics(out.slice(10_000), spec, mae=True, quantiles=[0.9]).row(0, named=True)
    print(f"{spec['name']:5} after the run: mae {row['mae']:.3f}, pinball_q0.9 {row['pinball_q0.9']:.3f}, "
          f"d2_pinball_q0.9 {row['d2_pinball_q0.9']:+.3f}")
```

```text
ridge coverage_y 0.901, mae_y 0.795, pinball_q0.5_y 0.398, pinball_q0.9_y 0.404, width_y 3.245, winkler_y 4.069
q90 mae_y 1.348, pinball_y 0.173
ridge after the run: mae 0.798, pinball_q0.9 0.402, d2_pinball_q0.9 -0.534
q90   after the run: mae 1.374, pinball_q0.9 0.174, d2_pinball_q0.9 +0.335
```

`ridge` wins on MAE (`0.795` vs. `1.348`), while `q90` wins decisively on 0.9 pinball loss (`0.173` vs. `0.404`). `ridge`'s `d2_pinball_q0.9` of `−0.534` shows that its mean prediction performs worse at the 90th percentile than a constant target quantile. Final-row online metrics agree within `0.03` with second-half post-run metrics, and `ridge`'s conformal interval holds `90.1%` coverage at width `3.245`.

## Score an output too large to hold

When an output frame exceeds RAM — such as 50 slots across a billion rows — pass the lazy query directly to `rp.eval.metrics`. It streams chunks once, keeping only ten centered sufficient sums per slot and group.

Total memory equals one chunk, those sums, and Polars' scan read-ahead buffer (which scales with thread count). Scoring a 20-slot Parquet output held `494 MiB` at one million rows and `1,012 MiB` at four million under Polars defaults. Cutting threads to four and read-ahead to one block held memory flat at `205` and `208 MiB` ([Cut what Polars reads ahead](bound-memory.md#cut-what-polars-reads-ahead)).

1. **Build a lazy query** via `query.rheon.fit_predict([spec])` or `pl.scan_parquet(...)` on saved output files.
2. **Pass the lazy query directly to `rp.eval.metrics(query, spec, group=...)`.** Results match in-memory evaluation to floating-point rounding. Every other `rp.eval` scorer (`window_metrics`, `compare_specs`, `diebold_mariano`, `clark_west`, `seqtest`, `unpack`, and weighted `sums(..., weight=...)`) accepts lazy queries identically.
3. **Combine multiple output files without re-scanning all of them together** using `rp.eval.sums` per file, `rp.eval.merge_sums` to add them, and `rp.eval.from_sums` to compute final metrics identically regardless of file splits.

Because `rp.eval` maintains centered sums, targets with huge offsets preserve full variance accuracy (where naive `Σy` and `Σy²` suffer catastrophic cancellation). This script verifies streamed, in-memory, and merged-halves scoring on targets centered around `1e8`:

```python
# Generate 30,000 rows across 3 stocks with target offset near 1e8 and unit spread.
rng = np.random.default_rng(15)
n = 30_000
x0, x1, e = rng.standard_normal((3, n))
pl.DataFrame(
    {"stock": rng.choice(["A", "B", "C"], n), "x0": x0, "x1": x1, "y": 1e8 + 1.0 * x0 + 0.5 * x1 + e}
).write_parquet("far.parquet")
far = pl.scan_parquet("far.parquet")

ridge = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=500.0, group="stock")

# 1 and 2. Stream metrics lazily chunk by chunk without materializing the output frame.
streamed = rp.eval.metrics(far.rheon.fit_predict([ridge]), ridge, group="stock")

# Compute the exact same metrics in memory to verify centered-sum accuracy.
held = rp.eval.metrics(far.rheon.fit_predict([ridge]).collect(), "ridge", group="stock")
for (stock, n_, r2, mse), (r2_held, mse_held) in zip(
    streamed.select("stock", "n", "r2", "mse").iter_rows(), held.select("r2", "mse").iter_rows()
):
    print(f"{stock}: {n_} rows, R² {r2:.6f} streamed and {r2_held:.6f} held, mse {mse:.6f} and {mse_held:.6f}")

# 3. Sink to Parquet, reduce two halves separately with rp.eval.sums, and merge them.
far.rheon.fit_predict([ridge]).sink_parquet("far_out.parquet")
written = pl.scan_parquet("far_out.parquet")
halves = [rp.eval.sums(written.head(n // 2), ridge, group="stock"), rp.eval.sums(written.tail(n // 2), ridge, group="stock")]
added = rp.eval.from_sums(rp.eval.merge_sums(*halves))
print(", ".join(f"{stock} R² {r2:.6f}" for stock, r2 in added.select("stock", "r2").iter_rows()), "from the two halves")
```

```text
A: 10156 rows, R² 0.545611 streamed and 0.545611 held, mse 1.015989 and 1.015989
B: 9797 rows, R² 0.552604 streamed and 0.552604 held, mse 1.004840 and 1.004840
C: 10023 rows, R² 0.552632 streamed and 0.552632 held, mse 1.016486 and 1.016486
A R² 0.545611, B R² 0.552604, C R² 0.552632 from the two halves
```

Streamed scoring, in-memory scoring, and merged half-file sums match to every printed decimal place while keeping only one chunk (plus Polars read-ahead) resident in memory.

## Score a target that is renamed or looks ahead

When you pass a spec's string name to `rp.eval`, it expects a target column matching the slot name (`pred_<name>` → `<name>`). Targets renamed via `rheon.target(column, name=...)` have no column under that alias, and forward-looking formula targets are not written out by the bank.

1. **Pass the spec dict instead of its string name** to `metrics`, `window_metrics`, `sums`, or `unpack` (and a list of spec dicts to `compare_specs`) so `rp.eval` resolves each target's underlying column automatically.
2. **For a forward-looking [formula target](../GLOSSARY.md#fitting-a-model), materialize its target column first via `rp.stream.with_windows(out, expr, like=spec)`** where `expr` is the target expression aliased to the slot's target name (`pred_<name>` without `pred_`).

This script renames `y` to `ret` using `rp.target`, showing the error raised by passing `"renamed"` versus the clean result from passing `renamed`. It reuses `stocks` from [Score the output by spec, group and window](#score-the-output-by-spec-group-and-window):

```python
# 1. Fit a target aliased as "ret" (sourced from column "y") and test scoring by name vs. spec dict.
renamed = rp.spec.ewridge(
    "renamed", targets=[rp.target("y", name="ret")], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=500.0,
    group="stock",
)
out = stocks.rheon.fit_predict([renamed]).collect()
try:
    rp.eval.metrics(out, "renamed")  # fails: output frame has no column named "ret"
except ValueError as e:
    print(f"{type(e).__name__}: {e}")
# Passing the spec dict maps slot pred_ret back to source column y automatically.
slot, n_, r2 = rp.eval.metrics(out, renamed).select("slot", "n", "r2").row(0)
print(f"{slot}: {n_} rows, R² {r2:.4f}")
```

```text
ValueError: rp.eval.metrics: no column of the frame is named after slot 'pred_ret', so its target column is not known. Add the target column to the frame, or, for a target named with rheon.target(name=), pass the spec itself as spec.
pred_ret: 59976 rows, R² 0.7900
```

Passing the spec dict scores `pred_ret` against `y` and reproduces the exact `0.7900` R² of the opening example.

## Score predicted probabilities

For binary 0/1 probability models (such as logistic `ftrl`), `rp.eval.classification_metrics` measures both ranking quality and calibration in bounded memory using per-class digests, streaming large lazy queries just like `metrics`.

1. **Collect the output or pass the lazy query directly.**
2. **Call `rp.eval.classification_metrics(out, spec)`** for `roc_auc`, `pr_auc`, `brier` (mean squared probability error), `ece` (row-weighted expected calibration error across `bins`, default 10, equal bins of `[0, 1]`), and `mce` (maximum bin error). Pass `pred=` and `target=` instead of `spec` to evaluate plain columns.
3. **Call `rp.eval.reliability_bins(out, spec, bins=)`** for each bin's `mean_pred` and `mean_actual` to build a reliability diagram.

This script fits logistic `ftrl` to 20,000 simulated binary events and evaluates both summary scores and 5-bin reliability:

```python
import numpy as np

# Generate 20,000 binary outcomes with P(up = 1) = sigmoid(1.5 x0 - x1).
rng = np.random.default_rng(5)
n = 20_000
x0, x1 = rng.standard_normal((2, n))
p_true = 1 / (1 + np.exp(-(1.5 * x0 - 1.0 * x1)))
pl.DataFrame({"x0": x0, "x1": x1, "up": (rng.random(n) < p_true).astype(float)}).write_parquet("clicks.parquet")

# 1. Fit logistic FTRL emitting out-of-sample probabilities.
clf = rp.spec.ftrl("clf", targets=["up"], features=["x0", "x1"], half_life=2_000.0)
out = pl.scan_parquet("clicks.parquet").rheon.fit_predict([clf]).collect()

# 2. Compute ROC AUC, Brier score, and ECE.
s = rp.eval.classification_metrics(out, clf).row(0, named=True)
print(f"roc_auc {s['roc_auc']:.3f}, brier {s['brier']:.3f}, ece {s['ece']:.3f}")
# 3. Print predicted vs. realized positive rate across 5 probability bins.
for b in rp.eval.reliability_bins(out, clf, bins=5).iter_rows(named=True):
    print(f"predicted {b['mean_pred']:.2f}, realized {b['mean_actual']:.2f}")
```

```text
roc_auc 0.846, brier 0.160, ece 0.007
predicted 0.10, realized 0.10
predicted 0.30, realized 0.28
predicted 0.50, realized 0.50
predicted 0.70, realized 0.71
predicted 0.90, realized 0.90
```

Every reliability bin sits within `0.02` of the realized positive rate, matching the `0.007` `ece`.

## Key parameters

Control post-run scoring slices, loss functions, probability bins, and online metric fields with these parameters:

| parameter | default | effect |
|---|---|---|
| `spec` / `specs` (`rp.eval.*`) | required | Spec name or spec dict; pass the spec dict whenever targets were aliased via `rheon.target(..., name=)`. |
| `group` (`rp.eval.*`) | `None` | Column name breaking metrics down per group (such as per symbol) while streaming in bounded memory. |
| `min_samples` (`rp.eval.*`) | `30` | Minimum finite scored rows required before reporting summary statistics for a group or window. |
| `mae` / `quantiles` (`metrics`, `window_metrics`) | `False` / `None` | Adds `mae`, `pinball_q<τ>`, and `d2_pinball_q<τ>` alongside default `r2`, `ic`, `hit_rate`, and `mse`. |
| `bins` (`classification_metrics`, `reliability_bins`) | `10` | Number of equal probability bins across `[0, 1]` used for `ece`, `mce`, and reliability curves. |
| `emit_metrics` / `metric_quantiles` (spec) | `False` / `None` | Emits exponentially weighted online metrics directly on every row (`True` for `ic`, `r2`, `hit_rate`, or a list such as `["mae", "pinball"]`). |

## Check that it worked

Verify that row counts, window metrics, and sign scores match expectations:

| what you see | what it means | what to do |
|---|---|---|
| error reporting no column named after a slot or formula target | target was renamed via `rheon.target(..., name=)` or computed from a forward formula not emitted by the bank | pass the spec dict (or list of spec dicts to `compare_specs`) for renamed targets; materialize formula targets with `rp.stream.with_windows` first ([Score a target that is renamed or looks ahead](#score-a-target-that-is-renamed-or-looks-ahead)) |
| two specs report different scored row counts `n` | specs cleared warm-up on different rows (or skipped different out-of-range rows) | compare on shared rows using `rp.eval.diebold_mariano` |
| opening window's `R²` sits far below later windows | opening window includes early warm-up predictions | inspect subsequent windows or tighten readiness gates ([Decide when a model is ready](decide-when-a-model-is-ready.md)) |
| `hit_rate` stays `1.0` regardless of accuracy | target is strictly positive (such as a raw price ratio near `1`), so signs always agree | center the target around zero (for example, `ratio − 1` or `.log()`) |

To test whether one model's accuracy lead exceeds random noise, use `rp.eval.diebold_mariano`, `rp.eval.clark_west`, or `rp.eval.seqtest` in [Compare two models](compare-two-models.md); to audit prediction interval coverage and width, switch to `rp.eval.interval_metrics` in [Put an interval on a prediction](put-an-interval-on-a-prediction.md).

## Next steps

Extend this workflow with these related guides and references:

- [Compare two models](compare-two-models.md) — test whether one spec beats another with Diebold-Mariano, Clark-West, and sequential betting.
- [Put an interval on a prediction](put-an-interval-on-a-prediction.md) — score adaptive conformal bounds with `rp.eval.interval_metrics`.
- [Cut what Polars reads ahead](bound-memory.md#cut-what-polars-reads-ahead) — keep peak memory flat when streaming `rp.eval` over multi-million-row Parquet outputs.
- [Is another model better?](../DIAGNOSTICS.md#is-another-model-better) — exact definitions of `R²`, `IC`, `hit_rate`, and comparison tests.
