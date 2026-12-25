<!-- kind: how-to -->
# Forget rows past a window

Give rows older than a fixed span zero weight—instead of letting exponential decay carry a long tail—by setting `window_size` on a model that maintains snapshots of its running sums.

Exponential decay never drops old data completely: three [half-lives](../GLOSSARY.md#time) back, a row still holds 12.5% of its original weight. Setting `window_size=w` on a [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) adds a [hard window](../GLOSSARY.md#fitting-a-model) so every row older than `w` [clock units](../GLOSSARY.md#time) carries weight zero.

This guide covers the eight models that cut a hard window from snapshots of their running sums: `ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal`, and `spectral`. See [A hard window](../MODELS.md#a-hard-window) for all models accepting `window_size` and five nuances to keep in mind (including how `weight_sum` reflects only the window). See [A hard window](../explanation/time-and-decay.md#a-hard-window) for how snapshot subtraction works under the hood.

## Prerequisites

Make sure you have the library and a supported spec ready:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipes read `ticks.parquet` (400 rows spaced 1 unit apart on numeric clock `t`), where the true slope of `ret` on `signal_a` flips from `0.8` to `−0.8` at row 200.
- A spec for `ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal`, or `spectral`. With a [clock](../GLOSSARY.md#time), `window_size` uses the clock's units (numbers or durations like `"1h"`). Without a clock, `window_size` counts rows.

## Give the spec a hard window

**Add `window_size` whenever a relationship can reverse or shift abruptly and pre-break rows must count for nothing.** Two common examples:

- **Screening features with `marginal`:** When a factor's sign flips mid-stream, an unbounded history averages positive and negative regimes to zero. A hard window truncates every pair moment so `corr`, `beta`, and `t_stat` reflect only the active span.
- **Classifying drifting groups with `ew_class`:** When class means move, a hard window drops stale class history instead of averaging old and new centers together ([Give `window_size` when the classes move](choose-a-covariance-type.md#give-window_size-when-the-classes-move)).

Configure a hard window in four steps:

1. **Set `window_size` in clock units,** such as `window_size=100.0` to retain the last 100 units of `t`. By default, the model keeps a snapshot ring of its [running sums](../GLOSSARY.md#fitting-a-model) on every row so expired rows subtract out cleanly.
2. **Choose `closed` for rows exactly `window_size` old,** matching Polars' `rolling_*_by(closed=)`:

   ```text
   weight(age) = 0.5 ** (age / half_life)   if age < window_size   (closed="right", default)
                                            or age <= window_size  (closed="both")
               = 0                          otherwise
   ```

   Under `"right"` (default), a row exactly `window_size` old drops out (matching [window operators](make-window-features.md) and `rolling_sum_by`). Under `"both"`, it stays. Because a model always evaluates after learning its current row, `"left"`, `"none"`, and `"both"` without `window_size` are refused.

   After a halt longer than `window_size`, every row learned has left the window, so the next row's prediction is withheld with `weight_sum` 0, named `not_identified` (or `below_min_weight` under a `min_weight`). The row after it reads the rows learned since. A halt that `gap_cap` caps below `window_size` counts as `gap_cap` long and empties nothing.
3. **Pass `half_life=float("inf")` alongside `window_size` for equal weights.** A finite `half_life` continues to decay weights inside the window, placing the most weight on the newest rows.
4. **Space snapshots with `snapshot_every` to reduce memory,** analogous to `solve_every` on regressions. Pass a clock number or duration (such as `"1m"`), plus optional `max_rows_between_snapshots` so whichever arrives first records a snapshot. Spaced snapshots give an effective window width inside `[window_size − snapshot_every, window_size]` regardless of arrival rate. Thinning via `window_budget` doubles that spacing ([Cap the snapshots' memory](#cap-the-snapshots-memory)).

This recipe screens `signal_a` and `signal_b` against `ret` in `ticks.parquet` (from [Example data](../EXAMPLE-DATA.md)), comparing an unbounded fit against a 100-unit hard window after the sign flip to `-0.8`:

```python
# Compare an equal-weighted screen over all rows against a 100-unit hard window.
common = dict(targets=["ret"], features=["signal_a", "signal_b"], clock="t", gap_cap=300.0,
              half_life=float("inf"))                      # equal weights inside the window
whole = rp.spec.marginal("whole", **common)
recent = rp.spec.marginal("recent", window_size=100.0, **common)
bank = rp.ModelBank([whole, recent])
bank.fit(pl.scan_parquet("ticks.parquet"))                  # fit state without materializing per-row output
# Compare estimated slope and t_stat on signal_a against the planted -0.80 slope.
for name in ("whole", "recent"):
    row = bank.marginal(name).filter(pl.col("feature") == "signal_a").row(0, named=True)
    print(f"{name:<6} beta {row['beta']:+.2f}, t_stat {row['t_stat']:+.1f}, weight_sum {row['weight_sum']:.0f} (planted beta -0.80)")
```

```text
whole  beta +0.10, t_stat +1.2, weight_sum 400 (planted beta -0.80)
recent beta -0.78, t_stat -3.7, weight_sum 100 (planted beta -0.80)
```

Across all 400 rows, the opposite-sign regimes cancel to `+0.10`. The 100-unit hard window drops the pre-break half and recovers `−0.78`.

## Know what each model keeps inside the window

Each snapshot-based model truncates its own statistics under `window_size`, and several refuse incompatible options:

| model | truncated inside the window | refused alongside `window_size` |
|---|---|---|
| `ewridge` | Gram sums plus `sigma` and `zscore`; coefficients match the window as of the last solve | `ridge_scale="sum"`, `session_shrink`, `gram_block_rows` |
| `lasso` | same as `ewridge`, plus penalty-selection error; features that stay constant inside the window shrink to `0` | none |
| `ar`, `vector_ar` | target and lag sums (a row's lag vector travels with that row, so individual lag values may predate the window edge); predictions are withheld if remaining rows lose required spread | none |
| `ew_cov` | all covariance moments plus `mahal`, `partial_corr`, and principal components derived from them | `lags`, `mahal_quantiles` |
| `ew_class` | per-class moments so boundaries follow moving class means | none |
| `spectral` | transform blocks; each closed block drops whole once its first row ages past `window_size` | none |
| `marginal` | pair weights, means, and second moments (`corr`, `beta`, `t_stat`); under `window_lags=True`, lag correlations reflect the window's rows and means (pairing the first `l` rows with prior rows) | `bins`, `bin_edges`, `feature_moments="shared"`, and `lags` unless `window_lags=True` |

**To bin `marginal` features beside a hard window, run binning in a separate spec without `window_size`.** To retain `marginal` lag correlations inside a hard window, pass `window_lags=True` (see its docstring for snapshot memory sizing). `ew_cov` refuses `lags` alongside `window_size`.

## Expect a window to begin again after a wild value

**A value some `1e8` times its column's spread empties the window as it leaves.** While it is inside, the running sums are at its scale, and a `float64` keeps none of the other rows' digits beside it: they cannot be recovered by subtracting it. So on the row after it leaves, the window begins again, for every column of the spec: `weight_sum` counts from 1, and predictions are null until the model's warm-up gates open. A smaller value costs no rows. Past about `1e5`, in a window of 200, the sums are rebuilt at the window's own scale as it leaves, and the fit is unchanged. The digits it cost the rows beside it are back once those rows have left too. `marginal` does neither, and keeps a wild value's rounding.

To keep the window through such a value, give its row a weight of 0 or a null, so the model never learns it. [Data quality](../DATA-QUALITY.md) covers how to find them.

## Cap the snapshots' memory

**Use `window_budget` to bound snapshot-ring memory per `(spec, group)` pair in MiB.** Snapshot memory scales linearly with stored snapshots: for a 20-column `ew_cov`, a 1,000-row window with per-row snapshots takes about `3 MB` per group, shrinking proportionally as snapshot spacing increases.

1. **Set `window_budget` to a policy-and-limit dictionary,** such as `window_budget={"thin": 64}`:

   | `window_budget` | behavior when a chunk would exceed the cap |
   |---|---|
   | unset (default) | refuses the chunk past `256 MiB` |
   | `{"refuse": 64}` | refuses the chunk before learning any row, leaving the bank intact and reporting ring size, spacing, and remedies |
   | `{"thin": 64}` | drops every other snapshot and doubles snapshot spacing (in clock units or rows), slightly narrowing the effective window just like `snapshot_every` |
   | `{"refuse": float("inf")}` | disables the snapshot cap |

2. **Recover cleanly after a refusal.** Standard budget refusals occur before learning any row of the chunk, so increasing the cap or switching to `{"thin": ...}` lets you replay that chunk. Two overruns can only be detected mid-chunk: a spec with `drift_action="reset"` ([Act on a break](detect-a-break.md#act-on-a-break)), and a snapshot that expands mid-chunk (as `ewridge` or `lasso` does when targets first go missing on different rows). After a mid-chunk overrun, the bank refuses further calls and must be reloaded from its last saved state with `rp.ModelBank.load`.

## Key parameters

Control hard-window span, boundary inclusion, snapshot cadence, and snapshot-ring memory with these core parameters:

| parameter | default | effect |
|---|---|---|
| `window_size` | `None` | Hard cutoff age in clock units (or rows without a clock) past which rows carry weight `0`. |
| `closed` | `"right"` | Boundary rule for rows aged exactly `window_size`: `"right"` drops them; `"both"` keeps them. |
| `half_life` | required | Decay pace inside the hard window; pass `float("inf")` for equal weights across the window. |
| `snapshot_every` | `None` | Clock spacing between stored snapshots; unset stores one snapshot per row unless capped by rows. |
| `max_rows_between_snapshots` | `None` | Maximum rows between snapshots; whichever limit hits first records a snapshot. |
| `window_budget` | `None` (`{"refuse": 256}` MiB) | Per-`(spec, group)` snapshot cap in MiB using `"refuse"` or `"thin"` (which halves snapshots and doubles spacing). |

## Check the result

**Compare a fit under a hard window against an unwindowed spec fitted solely to the rows inside the final window.** With per-row snapshots (default) and no thinning, both agree to floating-point rounding. Under default `closed="right"`, filter the slice with `pl.col("t") > last_t - window_size`. This recipe checks a flat 100-unit `ewridge` window on `ticks.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
# Compare a 100-unit hard window on all rows against an unwindowed fit on the last 100 units alone.
common = dict(targets=["ret"], features=["signal_a"], clock="t", gap_cap=300.0,
              half_life=float("inf"), coef_every=0)          # emit coefficients on every row
windowed = rp.spec.ewridge("windowed", window_size=100.0, **common)
alone = rp.spec.ewridge("alone", **common)
in_window = pl.scan_parquet("ticks.parquet").rheon.fit_predict([windowed]).collect()
last_t = pl.scan_parquet("ticks.parquet").select(pl.col("t").max()).collect().item()
# Filter the tail slice directly for this small check (avoid pre-filtering giant streams in production).
last_rows = pl.scan_parquet("ticks.parquet").filter(pl.col("t") > last_t - 100.0).rheon.fit_predict([alone]).collect()
# Compare [intercept, signal_a] on the final row.
a = in_window["windowed"].struct.field("coef")[-1]
b = last_rows["alone"].struct.field("coef")[-1]
print(f"hard window: {a[1]:+.4f}; the last 100 units' rows alone: {b[1]:+.4f}")
print(f"the same within 1e-12: {(a - b).abs().max() < 1e-12}")
```

```text
hard window: -0.7815; the last 100 units' rows alone: -0.7815
the same within 1e-12: True
```

Because hard-window cuts subtract expired snapshots from running sums, precision gradually declines as the discarded share of historical weight grows very large.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` refusing an option beside `window_size` | the model forbids options such as `session_shrink`, `ridge_scale="sum"`, or `ew_cov`'s `lags` on a hard window | remove the incompatible option, or run it in a separate unwindowed spec |
| chunk refused past `256 MiB` snapshot memory | per-row snapshots exceeded the default `window_budget` | set `snapshot_every`, increase `window_budget`, or switch to `window_budget={"thin": ...}` |
| bank refuses further calls after a mid-chunk budget overrun | a `drift_action="reset"` or expanding per-target snapshot exceeded the cap mid-chunk | reload the bank from its last saved state with `rp.ModelBank.load` |
| effective window slightly narrower than `window_size` | `snapshot_every` or `{"thin": ...}` spaced snapshots apart | tighten `snapshot_every` or increase the thinning budget |

When gradual forgetting is enough and snapshot ring memory is unnecessary, omit `window_size` and tune `half_life` in [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md). To build rolling feature columns ahead of a bank, use `rp.stream.with_windows` in [Make features that look back over the stream](make-window-features.md).

## Next steps

Extend this workflow with related guides and references:

- [A hard window in MODELS.md](../MODELS.md#a-hard-window) — complete list of models supporting `window_size` and snapshot behavior.
- [A hard window explanation](../explanation/time-and-decay.md#a-hard-window) — how snapshot subtraction keeps hard windows exact and fast.
- [Bound a run's memory](bound-memory.md) — cap bank-wide state, snapshot rings, and Polars read-ahead memory together.
- [Make features that look back over the stream](make-window-features.md) — compute rolling window features with `rp.stream.with_windows`.
