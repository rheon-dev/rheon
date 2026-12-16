<!-- kind: how-to -->
# Weight rows by a robust scale of the target

Down-weight volatile periods without letting extreme outliers distort the scale or leak future targets. Compute a causal exponentially weighted MAD with `rp.ops.ewm_quantile`, read `huber`'s built-in `huber_scale_<target>`, or choose a redescending `norm` on `huber`.

## Prerequisites

Prepare the library, NumPy, and a clocked stream:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipes read `trades` (interleaved quotes and trades) and `df` (saved as `ticks.parquet`, where `ret` equals `±0.8·signal_a` plus noise of spread `0.5` on rows 0–99 and 200–299 and `2.0` on rows 100–199 and 300–399).
- NumPy 2.0 or newer (for `np.quantile(..., weights=)` in the hand-verification steps).
- A [clock](../GLOSSARY.md#time) column and its required [`gap_cap`](../GLOSSARY.md#time). Clock steps exceeding `gap_cap` close open windows and cap model decay.
- The arrival timing of each row's target: available by the next row, or delayed by a fixed clock span matching [`embargo`](../GLOSSARY.md#time).

## Make a robust scale with `rp.ops.ewm_quantile`

**Divide the exponentially weighted median of `|x|` by `Φ⁻¹(3/4)` (`0.6744897501960817`) for a scale immune to outliers: the exponentially weighted MAD (EW-MAD) about zero.** Because `Φ⁻¹(3/4)` is the MAD of a standard normal variable, dividing by it matches standard deviation on normal data. It tolerates up to half the window weight being wild, whereas a single `1e6` outlier blows up `ewm_std`. See [Quantiles and a robust scale](../WINDOWS.md#quantiles-and-a-robust-scale) for how `rp.ops.ewm_quantile` weights observations by clock age.

1. **Ensure the series is centered near zero.** Residuals and returns are already centered around zero. For a column with a non-zero level, compute its trailing median in one `.rheon.with_windows` call. Then take the EW-MAD of deviations from that median in a second chained call, because window operators cannot nest.
2. **Compute `rp.ops.ewm_quantile(pl.col("...").abs(), quantile=0.5, ..., center=0.0) / 0.6744897501960817`** inside `.rheon.with_windows` before your [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) using matching clock settings. Passing `center=0.0` preserves relative accuracy near zero on non-negative magnitudes even if the stream opens on a spike.

This recipe injects a `1.00` spike into every 40th trade print in `trades` ([Example data](../EXAMPLE-DATA.md), true print spread `0.02`), compares `ewm_quantile`-based MAD against `ewm_std`, and verifies the final row against NumPy's weighted median:

```python
# Build print deviations from mid with a +1.00 outlier injected every 40th trade.
prints = trades.filter(pl.col("price").is_not_null()).with_row_index("i").with_columns(
    dev=pl.col("price") - pl.col("mid") + pl.when(pl.col("i") % 40 == 0).then(1.0).otherwise(0.0),
)
spread = dict(half_life="2m")
scales = rp.stream.with_windows(
    prints,
    mad=rp.ops.ewm_quantile(pl.col("dev").abs(), quantile=0.5, center=0.0, **spread) / 0.6744897501960817,  # robust EW-MAD about 0
    std=rp.ops.ewm_std("dev", **spread),                                                         # sensitive to spikes
    clock="ts", gap_cap="5m", group="symbol",
)
# Recompute the final row's EW-MAD directly with NumPy's weighted median.
last = scales.row(-1, named=True)
mine = scales.filter(pl.col("symbol") == last["symbol"])
minutes = (last["ts"] - mine["ts"]).dt.total_microseconds().to_numpy() / 6e7
by_hand = np.quantile(mine["dev"].abs(), 0.5, weights=0.5 ** (minutes / 2), method="inverted_cdf") / 0.6744897501960817
print(f"last row: mad {last['mad']:.5f}, by hand {by_hand:.5f}, apart by {abs(last['mad'] / by_hand - 1):.4f}")
print(f"medians over the prints: mad {scales['mad'].median():.4f}, std {scales['std'].median():.4f}; the prints' spread is 0.02")
```

```text
last row: mad 0.02126, by hand 0.02132, apart by 0.0027
medians over the prints: mad 0.0204, std 0.1815; the prints' spread is 0.02
```

`rp.ops.ewm_quantile` tracks the exact weighted median within `0.27%` (inside its `0.78%` relative bucket guarantee). One outlier in 40 inflates `ewm_std` ninefold (`0.1815`) while moving EW-MAD by only `2%` (`0.0204`).

## Leave out the targets not yet known

**Never compute a row's weight from its own target or from targets that have not yet arrived.** Feeding row `t`'s target into `1 / scale²` or `min(1, c · scale / |y − m|)` lets an extreme target skew its own weight. On delayed targets, reading unarrived labels leaks future data into the backtest. Pick the causal lag that matches target arrival:

| when row `t`'s target becomes known | rows included in row `t`'s scale | implementation |
|---|---|---|
| by the next row | rows strictly before `t` | pass `closed="left"` so row `t`'s own clock value sits outside its window |
| `d` clock units later (matching spec `embargo`) | rows whose targets arrived by `t` (at or before `t − d`) | double the stream via `rp.stream.embargo(lf, clock=, delay=d)`, feed targets into `ewm_quantile` only on `"learn"` rows via `pl.when(pl.col("_online_role") == "learn").then(...)`, then filter back to `"predict"` rows |

Polars' `pl.col("y").shift(k).over("symbol")` lags by row count rather than elapsed clock time and is only causal when target delay is a fixed number of rows. `rp.stream.embargo` lags strictly by clock time and matches spec `embargo` tie ordering (targets maturing exactly at row `t`'s clock count on row `t`).

For a target delayed by `d` clock units:

1. **Double the stream with `rp.stream.embargo(query, clock=, delay=d)`** to emit a `"predict"` copy at `t` and a `"learn"` copy at `t + d` tagged in `_online_role`.
2. **Mask the target to `"learn"` rows** inside `rp.ops.ewm_quantile` with `pl.when(pl.col("_online_role") == "learn").then(...)`.
3. **Filter back to `"predict"` rows** via `.filter(pl.col("_online_role") == "predict")`.

This recipe computes a causal 5-unit delayed EW-MAD of `ret` on `ticks.parquet` ([Example data](../EXAMPLE-DATA.md)) and verifies row 250 against NumPy over rows 0–245:

```python
# Delay ret by 5 clock units using rp.stream.embargo so only matured targets enter the EW-MAD.
doubled = rp.stream.embargo(pl.scan_parquet("ticks.parquet"), clock="t", delay=5.0)
known = pl.when(pl.col("_online_role") == "learn").then(pl.col("ret").abs())   # expose target only upon arrival
scaled = (
    doubled.rheon.with_windows(
        ret_scale=rp.ops.ewm_quantile(known, quantile=0.5, half_life=20.0, center=0.0) / 0.6744897501960817,
        clock="t", gap_cap=10.0,
    )
    .filter(pl.col("_online_role") == "predict")                               # restore one row per original observation
    .collect()
)
# Verify row 250 by hand against rows 0..245 (the targets arrived by t = 250).
arrived = df["ret"].abs().to_numpy()[:246]
weight = 0.5 ** ((250 - (np.arange(246) + 5)) / 20.0)                          # decay from each target's arrival time
by_hand = np.quantile(arrived, 0.5, weights=weight, method="inverted_cdf") / 0.6744897501960817
got = scaled["ret_scale"][250]
print(f"row 250: ret_scale {got:.4f}, by hand from rows 0 to 245 {by_hand:.4f}, apart by {abs(got / by_hand - 1):.4f}")
print(f"null on the first {scaled['ret_scale'].null_count()} rows, before any target has arrived")
print("in the calm and the volatile stretches:", ", ".join(f"{scaled['ret_scale'][i]:.2f}" for i in (90, 190, 290, 390)))
```

```text
row 250: ret_scale 1.1409, by hand from rows 0 to 245 1.1362, apart by 0.0041
null on the first 5 rows, before any target has arrived
in the calm and the volatile stretches: 0.91, 2.30, 0.77, 1.66
```

True spread of `ret` alternates between `~0.94` (calm stretches) and `~2.15` (volatile stretches), and `ret_scale` tracks both regimes cleanly.

## Use the scale as the row's weight

Turn the causal scale into inverse-variance weights (`1 / scale²`) and match the model's `embargo` to the scale's delay:

1. **Compute the weight column with `with_columns`,** such as `1 / ret_scale²`. Keep nonzero weights within `[1e-100, 1e100]` ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)). Weights outside that range (including `inf` from a zero scale) are treated as null and skipped.
2. **Pass `weight="w"` to the spec.** Rows with null weight — such as the opening rows before any target arrives — become [skipped rows](../GLOSSARY.md#the-model-bank-and-what-it-reads) (neither predicted nor learned).
3. **Pass the matching `embargo` on the spec** so the model delays learning by the exact same horizon.

This recipe fits `ewridge` on `scaled` from [Leave out the targets not yet known](#leave-out-the-targets-not-yet-known) and checks the skipped-row count:

```python
weighted = scaled.with_columns(w=1.0 / pl.col("ret_scale") ** 2)            # 1. inverse-variance weight (null on first 5 rows)
by_scale = rp.spec.ewridge("by_scale", targets=["ret"], features=["signal_a"], weight="w",
                           clock="t", gap_cap=10.0, half_life=100.0, embargo=5.0)   # 2 & 3. matching embargo
bank = rp.ModelBank([by_scale])
bank.fit_predict(weighted)
print(f"rows skipped for a null weight: {bank.summary()['rows_skipped'][0]}")
```

```text
rows skipped for a null weight: 5
```

## Use a model's own scale of its residuals

**To weight by residual volatility instead of raw target volatility, enable `emit_huber_scale=True` on `rp.spec.huber` and read `huber_scale_<target>`.** The emitted scale is read strictly before the current row and folds in each residual only when that row is learned, so spec `embargo` delays it automatically. All residuals entering it are [out-of-sample](../GLOSSARY.md#fitting-a-model) except during the initial refit (`huber_refit_rows`; by default the first rows until their leverages settle the fit and its two halves agree, within `max_state_bytes`). See [The robust scale and the refit of the first rows](../explanation/robust-scale.md).

This recipe reads `huber_scale_y` from `huber` on `ticks.parquet` ([Example data](../EXAMPLE-DATA.md), noise spread `0.5`) to weight a second model by `1 / huber_scale_y²`:

```python
# Emit Huber's pre-row robust residual scale and use 1 / scale^2 to weight a second model.
robust = rp.spec.huber("robust", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=10.0,
                       half_life=100.0, emit_huber_scale=True)
residual_scale = pl.col("robust").struct.field("huber_scale_y")
rows = (pl.scan_parquet("ticks.parquet").rheon.fit_predict([robust])
          .with_columns(w=1.0 / residual_scale ** 2)               # null during Huber's warm-up rows
          .collect())
# Fit a weighted ewridge using Huber's emitted residual scale.
by_residual = rp.spec.ewridge("by_residual", targets=["y"], features=["x0", "x1"], weight="w",
                              clock="t", gap_cap=10.0, half_life=100.0)
bank = rp.ModelBank([by_residual])
bank.fit_predict(rows)
print(f"huber_scale_y on the last row: {rows['robust'].struct.field('huber_scale_y')[-1]:.3f}; the noise's spread is 0.5")
print(f"rows skipped for a null weight: {bank.summary()['rows_skipped'][0]}")
```

```text
huber_scale_y on the last row: 0.499; the noise's spread is 0.5
rows skipped for a null weight: 4
```

## Give a wild residual no weight in the model's own fit

**Select a redescending `norm` on `rp.spec.huber` when asymmetric outliers all pull in one direction.** `huber` weights each residual by a function of `u = |e| / s`. The default `"huber"` norm caps influence without ever reaching zero, so one-sided bad prints still bias the intercept. Four redescending norms—`"tukey"`, `"andrews"`, `"hampel"`, and `"ramsay"`—reduce influence past their cutoff (dropping strictly to zero for all except `"ramsay"`, which decays toward zero). All match `statsmodels.robust.norms` ([`rheon.spec.huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber)).

1. **Pass a redescending `norm` (such as `norm="tukey"`)** when extreme errors skew to one side. Keep each norm's default `huber_delta` (`4.685` for `"tukey"`) unless you need a tighter or looser cutoff.
2. **Set `huber_scale_half_life` if the underlying level can shift permanently.** Rows past a redescending cutoff carry zero weight in the regression yet still enter the scale. A shorter scale half-life lets the scale expand quickly after a genuine regime shift so the fit catches up.
3. **Inspect coefficients and `huber_scale_<t>`** as usual.

This self-contained recipe generates `1 + 2·x` with noise spread `0.5` and 10% of rows shifted up by `+10.0`, comparing `ewridge` against all five `huber` norms after the first `2,000` rows:

```python
import numpy as np

# Generate y = 1 + 2*x + 0.5*e with 10% asymmetric +10.0 outliers.
rng = np.random.default_rng(14)
n = 10_000
x, e = rng.standard_normal((2, n))
bad = rng.random(n) < 0.1
pl.DataFrame({"x": x, "y": 1.0 + 2.0 * x + 0.5 * e + np.where(bad, 10.0, 0.0), "bad": bad}).write_parquet("prints.parquet")

# 1. Fit least squares alongside all five Huber norms in one bank.
norms = ["huber", "tukey", "andrews", "hampel", "ramsay"]
common = dict(targets=["y"], features=["x"], half_life=2_000.0)
bank = rp.ModelBank([rp.spec.ewridge("least_squares", **common)]
                    + [rp.spec.huber(norm, norm=norm, emit_huber_scale=True, **common) for norm in norms])
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("prints.parquet")))

# 3. Compare final intercepts, clean-row MSE after warm-up, and final residual scales.
intercepts = dict(bank.coef().filter(term="intercept").select("spec", "coef").iter_rows())
good = out.with_row_index().filter(~pl.col("bad"), pl.col("index") >= 2_000)
for name in ["least_squares", *norms]:
    line = f"{name:>13}: intercept {intercepts[name]:.3f} (planted 1)"
    line += f", mse on the good rows {(good[name].struct.field('resid_y') ** 2).mean():.4f} (noise 0.25)"
    if name != "least_squares":
        line += f", scale {out[name].struct.field('huber_scale_y')[-1]:.3f}"
    print(line)
```

```text
least_squares: intercept 2.028 (planted 1), mse on the good rows 1.2502 (noise 0.25)
        huber: intercept 1.103 (planted 1), mse on the good rows 0.2581 (noise 0.25), scale 0.563
        tukey: intercept 1.004 (planted 1), mse on the good rows 0.2474 (noise 0.25), scale 0.550
      andrews: intercept 1.004 (planted 1), mse on the good rows 0.2474 (noise 0.25), scale 0.550
       hampel: intercept 1.003 (planted 1), mse on the good rows 0.2474 (noise 0.25), scale 0.552
       ramsay: intercept 1.012 (planted 1), mse on the good rows 0.2475 (noise 0.25), scale 0.547
```

One-sided outliers pull least squares' intercept up by `~1.0` and default `"huber"` by `0.10`, while the four redescending norms reject the spikes and stay within `0.012` of the planted intercept `1.0`.

## Key parameters

Control causal scale estimation, target embargoing, and robust loss clipping across `rp.ops.ewm_quantile`, `rp.stream.embargo`, and `rp.spec.huber` with these core parameters:

| parameter | default | effect |
|---|---|---|
| `quantile` / `half_life` (`ewm_quantile`) | required | Sets the quantile level (`0.5` for median) and decay span; divide `ewm_quantile(\|x\|, 0.5)` by `0.67448975` for EW-MAD. |
| `center` (`ewm_quantile`) | `"first"` | Bucketing center: `"first"` keeps general series shift-equivariant; pass `0.0` for non-negative magnitudes such as `\|x\|` so accuracy stays relative near zero. |
| `closed` (`ewm_quantile`) | `"right"` | Pass `"left"` for next-row targets so row `t`'s own target stays outside its scale window. |
| `delay` / `role` (`rp.stream.embargo`) | required / `"_online_role"` | Doubles the stream by `delay` clock units into `"predict"` and `"learn"` rows so delayed targets enter the scale only upon arrival. |
| `norm` (`huber`) | `"huber"` | Residual weighting loss: `"huber"` caps influence, while `"tukey"`, `"andrews"`, `"hampel"`, and `"ramsay"` redescend toward zero on one-sided spikes. |
| `huber_delta` / `huber_scale` (`huber`) | norm-specific (`1.345` for `"huber"`, `4.685` for `"tukey"`) / `"mad"` | Cutoff in units of residual scale (`"mad"` or `"rms"`). |
| `huber_scale_half_life` / `emit_huber_scale` (`huber`) | `None` (model `half_life`) / `False` | Shortens scale memory so redescending norms recover after level shifts, and emits pre-row `huber_scale_<target>`. |

## Check the result

**Verify your causal scale against NumPy's `np.quantile(x, 0.5, weights=w, method="inverted_cdf")` over only targets known by that row.** Weight each arrived target by `0.5 ** (age / half_life)` from its arrival time, as shown in [Make a robust scale with `rp.ops.ewm_quantile`](#make-a-robust-scale-with-rpopsewm_quantile) and [Leave out the targets not yet known](#leave-out-the-targets-not-yet-known). Both agree within `rp.ops.ewm_quantile`'s `0.78%` relative bound. Finally, confirm that the scale stays null until the first target arrives and that `bank.summary()["rows_skipped"]` reflects those skipped opening rows.

| what you see | what it means | what to do |
|---|---|---|
| `rows_skipped` increases mid-stream when weighting by `1 / scale²` | a flat stretch produced `scale = 0`, yielding `inf` weights that the bank skips | floor the scale with `pl.max_horizontal(scale, eps)` before squaring |
| backtest performance looks unrealistically strong | `ewm_quantile` used `closed="right"` or omitted `rp.stream.embargo` on a delayed target, leaking future targets into row weights | pass `closed="left"` for immediate targets or `rp.stream.embargo` matching `embargo=` |
| a redescending `huber` norm stalls after a permanent level shift | shifted residuals exceed the redescending cutoff and get zero weight while the MAD scale stays narrow | shorten `huber_scale_half_life` (for example, one-fifth of `half_life`) so scale widens faster |
| early `huber_scale_<t>` differs slightly from manual out-of-sample EW-MAD | `huber` refits its opening `huber_refit_rows` rows in batch once at startup | compare past `huber_refit_rows` or set `huber_refit_rows=0` if you want pure online startup |

When rows carry known exogenous weights (such as volume or sample counts) instead of an estimated volatility scale, see [Weight rows](weight-rows.md). To model dynamic conditional variance directly, switch to `garch` in [Forecast a return's variance](forecast-a-returns-variance.md).

## Next steps

Extend this workflow with related guides and references:

- [Weight rows](weight-rows.md) — pass exogenous weights and combine them with exponential decay.
- [Learn targets known late](learn-targets-known-late.md) — align `embargo`, `label_clock`, and `rp.stream.embargo` on delayed targets.
- [The robust scale and the refit of the first rows](../explanation/robust-scale.md) — how Huber's MAD scale behaves under outliers and level shifts.
- [`huber` model reference](../models/regression.md#huber--robust-regression) — all five norms, default cutoffs, and refit rules.
