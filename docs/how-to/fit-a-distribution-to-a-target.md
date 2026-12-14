<!-- kind: how-to -->
# Fit a distribution to a target

Model the full conditional distribution of a streaming column — beyond just its mean — to compute value-at-risk quantiles, expected shortfall, probability integral transforms (`pit_<t>`), and log-likelihood scores (`log_score_<t>`). Use `dist_fit` to fit parametric families online by exponentially weighted maximum likelihood, evaluating every metric strictly out-of-sample before learning each row.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which builds and writes its own Parquet input).
- A numeric target column ordered by its [clock](../GLOSSARY.md#time). To fit one distribution per series, pass a `group` column ([Fit one model per group](fit-one-model-per-group.md)).
- Familiarity with [`rp.spec.dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit) parameters and each family's density and startup logic in [MODELS.md](../models/volatility-and-distributions.md#dist_fit--what-values-will-the-target-take).

## Fit a distribution and read its tail

`dist_fit` fits each target independently by exponentially weighted maximum likelihood so recent observations carry more weight under decay. Every output field on a row is evaluated from the prior fit before learning that row.

1. **List target columns in `targets`.**
2. **Choose `family` to match the support and the tail shape.** Keep `"normal"` for Gaussian tails. Use `"t"` (Student's t) for symmetric heavy tails — its learned degrees of freedom `df_<t>` shrink as tails thicken. Use `"skewt"`, `"johnsonsu"`, or `"nig"` for skewed heavy tails, and `"ged"` when tails may be lighter than normal. For positive series such as durations, volumes, or spreads, use `"lognormal"`, `"gamma"`, or `"weibull"`, whose lower bound is `floc` (`0.0` by default).
3. **Request tail levels with `quantiles` and `es_levels`.** Passing `quantiles=[0.01]` writes the 1% quantile `q0.01_<t>`, and `es_levels=[0.01]` writes the lower-tail expected shortfall `es0.01_<t>` (mean of values below that quantile).
4. **Fix location with `floc=0.0` when the true mean is known to be `0`** (such as daily asset returns), focusing estimation on scale and tail shape. On `"lognormal"`, `"gamma"`, and `"weibull"`, `floc` is the lower bound of the support: a row of positive weight at or below it is refused, except that `y == floc` is legal under `resolution`.
5. **Give `resolution` for targets on a tick grid.** `resolution=tick` fits the interval likelihood `F(y + tick/2) − F(y − tick/2)` instead of a continuous density. It writes the mid-PIT to `pit_<t>` and the interval's log probability to `log_score_<t>` (not comparable with a continuous fit's log density), and keeps `quantiles` and `es_levels` on the continuous scale.
6. **Set `half_life` in rows or clock units** so the fitted distribution adapts when volatility or tail shape shifts.
7. **Run the query and inspect per-target fields.** Every family fitted by iterated likelihood (`"t"`, `"skewt"`, `"ged"`, `"johnsonsu"`, `"nig"`, `"weibull"`, or any family under `resolution`) buffers startup rows (roughly `30` to `50` equal-weight rows, bounded by `max_state_bytes`) and withholds outputs as `not_converged` until the start converges. While the data cannot separate the tails from Gaussian, shape fields stay withheld as `shape_unidentified` and `loc_<t>`/`scale_<t>` report the exact normal fit.

This recipe simulates `20,000` returns from Student's t with `4` degrees of freedom whose scale doubles at row `10,000`, comparing `family="normal"` against `family="t"` at a `1,000`-row half-life:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 Student-t(4) returns whose scale doubles from 0.01 to 0.02 at row 10,000.
rng = np.random.default_rng(11)
n = 20_000
scale = np.where(np.arange(n) < 10_000, 0.01, 0.02)
pl.DataFrame({"ret": scale * rng.standard_t(4, n)}).write_parquet("returns.parquet")

# Fit normal and Student-t distributions with 1% quantile, expected shortfall, and fixed zero mean.
levels = dict(quantiles=[0.01], es_levels=[0.01], floc=0.0, half_life=1_000.0)
specs = [
    rp.spec.dist_fit("normal", targets=["ret"], **levels),
    rp.spec.dist_fit("t", targets=["ret"], family="t", **levels),
]
out = pl.scan_parquet("returns.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Compare withholding counts before and after the scale jump, plus final tail estimates.
reason = out["t"].struct.field("withheld_reason_ret")
print(out.with_columns(reason=reason, after_change=pl.col("row") >= 10_000)
      .group_by("after_change", "reason").len().sort("after_change", "len"))
for name in ("normal", "t"):
    last = out[name].struct.unnest().row(-1, named=True)
    df = f"df {last['df_ret']:.2f}, " if name == "t" else ""
    print(f"{name}: {df}1% quantile {last['q0.01_ret']:.4f}, mean below it {last['es0.01_ret']:.4f}")
```

```text
shape: (6, 3)
┌──────────────┬────────────────────┬──────┐
│ after_change ┆ reason             ┆ len  │
│ ---          ┆ ---                ┆ ---  │
│ bool         ┆ cat                ┆ u32  │
╞══════════════╪════════════════════╪══════╡
│ false        ┆ no_weight          ┆ 1    │
│ false        ┆ shape_unidentified ┆ 2    │
│ false        ┆ not_converged      ┆ 39   │
│ false        ┆ null               ┆ 9958 │
│ true         ┆ not_converged      ┆ 3526 │
│ true         ┆ null               ┆ 6474 │
└──────────────┴────────────────────┴──────┘
normal: 1% quantile -0.0680, mean below it -0.0779
t: df 3.61, 1% quantile -0.0776, mean below it -0.1115
```

At the end of the stream, true Student-t(4) risk figures at scale `0.02` are `−0.0749` (`0.02 × −3.75`) for the 1% quantile and `−0.1044` for expected shortfall. `family="t"` lands within `7%` of both (`df=3.61`), whereas `family="normal"` understates expected shortfall by a quarter because Gaussian tails decay too quickly.

## Understand post-change recovery and choose between `dist_fit` and sketches

**Expect `not_converged` recovery after a regime change to span several half-lives rather than one.** Startup took only `39` rows in the Student's t example, yet after the scale doubled at row `10,000`, `family="t"` withheld `3,526` rows — roughly `3.5` half-lives.

- **Unchanged distribution after an outlier move:** Once new rows pass `50%` of decayed weight after a trust-region reset, recovery finishes in about one half-life.
- **Genuine regime shift (such as a scale jump):** Newer rows follow the new distribution while older decayed rows still follow the old one. At the combined likelihood maximum, scores from the new rows pull against the old rows. The convergence guard stays active until older rows decay out of that pull — around `1.6` half-lives for a `1.5×` scale shift, `3.5` for a `2×` shift, and `4.8` for a `4×` shift.
- **Bridging transition stretches:** Run `family="normal"` alongside your heavy-tailed spec inside one bank for uninterrupted baseline quantiles while the heavy-tailed family recovers. Alternatively, shorten `half_life`, keeping it well above `20` rows where sampling noise alone triggers `not_converged`.

Choose between parametric `dist_fit` and nonparametric quantile sketches based on what you need from the tail:

| model | assumptions | forgets old rows | best used for |
|---|---|---|---|
| `dist_fit` | parametric family (`normal`, `t`, `skewt`, `ged`, `johnsonsu`, `nig`, `lognormal`, `gamma`, `weibull`) | exponentially by `half_life` | deep tail extrapolation, expected shortfall, `pit_<t>`, and `log_score_<t>` under decay |
| `tdigest` | distribution-free rank sketch | never (entire stream) | signed values (returns, spreads, residuals) when rank accuracy across the whole history matters |
| `ddsketch` | distribution-free relative-error sketch | `window_rows`, `window_size`, `half_life`, or never | positive skewed values (latencies, sizes, losses) needing fast adaptation to sudden shifts |

See [Track a column's quantiles](track-a-columns-quantiles.md) for `tdigest` and `ddsketch` recipes.

## Key parameters

Select the parametric tail family, requested risk levels, fixed location, tick resolution, and startup memory on `rp.spec.dist_fit` with these parameters:

| parameter | default | effect |
|---|---|---|
| `family` | `"normal"` | Parametric distribution: `"normal"`, `"t"`, `"skewt"`, `"ged"`, `"johnsonsu"`, `"nig"`, `"lognormal"`, `"gamma"`, or `"weibull"`. |
| `quantiles` | `None` | Probability levels in `(0, 1)` emitting out-of-sample `q<level>_<t>` columns (such as `[0.01]` for 1% value at risk). |
| `es_levels` | `None` | Lower-tail levels emitting expected shortfall `es<level>_<t>` (mean conditional on falling below `q<level>_<t>`). |
| `floc` | `None` (`0.0` for positive families) | Fixes location on real-line families (such as `floc=0.0` on zero-mean returns) or sets the lower support bound on positive families. |
| `resolution` | `None` | Tick spacing for discretized targets, switching to interval likelihood `F(y + tick/2) − F(y − tick/2)` and mid-PIT. |
| `half_life` | required (or `lam`) | Exponential decay horizon for weighted maximum likelihood; keep well above 20 rows for non-normal families. |
| `max_state_bytes` | `262144` (256 KiB) | Per-group cap on the startup row buffer used by non-normal families before convergence. |

## Check the result

**Verify tail calibration using `pit_<t>` and compare families with mean `log_score_<t>`.** Because each row's quantile is computed before learning that row, roughly `1%` of rows should have `pit_<t> < 0.01` under a calibrated family. Higher mean `log_score_<t>` indicates a closer fit to the full density:

```python
# Compare empirical 1% tail breach rate (pit < 0.01) and mean log score across shared ready rows.
late = out.filter(pl.col("t").struct.field("pit_ret").is_not_null())   # rows where both families report
for name in ("normal", "t"):
    fit = late[name].struct.unnest()
    print(f"{name}: share below its 1% quantile {(fit['pit_ret'] < 0.01).mean():.4f}, "
          f"mean log score {fit['log_score_ret'].mean():.3f}")
```

```text
normal: share below its 1% quantile 0.0186, mean log score 2.561
t: share below its 1% quantile 0.0121, mean log score 2.645
```

`family="t"` achieves a `1.2%` breach rate (`0.0121`, versus `1.9%` / `0.0186` for `normal`) and beats `normal` in mean log score (`2.645` versus `2.561`).

| what you see | what it means | what to do |
|---|---|---|
| breach rate below `q0.01_<t>` substantially exceeds `1%` | the chosen family has tails too light for the stream | switch to `family="t"`, or `"skewt"` / `"johnsonsu"` / `"nig"` when tails are asymmetric |
| `withheld_reason_<t>` reports `shape_unidentified` on most rows | the data cannot be distinguished from Gaussian | read `family="normal"` (or the normal `loc_<t>`/`scale_<t>` already emitted alongside the reason) |
| `not_converged` persists for several half-lives after a regime shift | older pre-shift rows still pull against post-shift scores until decay clears them | run `family="normal"` alongside the spec for continuity, or shorten `half_life` |
| `not_converged` flickers intermittently across calm stretches | `half_life` is too short, so sampling noise keeps tripping the convergence guard | increase `half_life` (at `20` rows `t` withholds roughly a tenth of rows; at `200`, almost none) |
| `es<level>_<t>` is null with `withheld_reason_<t>` `infinite` | under `t` at `df_<t> = 1`, the tail expectation diverges | read the quantile instead, or choose a lighter-tailed family |
| `degenerate_variance` | every learned value was identical (or equal to `floc`), giving zero scale | inspect the input column for constant stretches, or omit `floc` |
| an error saying a value is outside a positive family's support | a row of positive weight has `y <= floc` (or `y < floc` under `resolution`) | set `floc` below the data, give the row weight `0` to predict it without learning it, or set `resolution` when values are rounded to `floc` |

When you want distribution-free quantiles without assuming a parametric family or waiting through `not_converged` recovery, switch to `tdigest` or `ddsketch` in [Track a column's quantiles](track-a-columns-quantiles.md), or use [`ewm_moments`](../models/covariance-and-moments.md#ewm_moments--moments-to-any-order-lagged-or-not) for raw streaming skewness and kurtosis.

## Next steps

Extend this workflow with these related guides and references:

- [Track a column's quantiles](track-a-columns-quantiles.md) — estimate nonparametric quantiles and expected shortfall with `tdigest` and `ddsketch`.
- [Measure heavy tails](measure-heavy-tails.md) — calibrate drift thresholds from residual kurtosis and compare tail monitors.
- [`dist_fit` reference](../models/volatility-and-distributions.md#dist_fit--what-values-will-the-target-take) — density parameterizations, trust-region startup, and recovery behavior.
- [Output fields for `dist_fit`](../OUTPUTS.md#dist_fit) — exact field names and dtypes for `pit_<t>`, `log_score_<t>`, quantiles, and expected shortfall.
