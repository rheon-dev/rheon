<!-- kind: how-to -->
# Fit on factor residuals

Chain first-stage factor regressions into a second-stage regression on their out-of-sample residuals—predicting a forward-looking target in one streaming Polars query.

Each first-stage factor ridge regresses a dependent variable on its inputs and writes `resid_<target>`, the part its inputs leave unexplained. Because every residual comes from a prediction made before learning that row, it stays strictly [out-of-sample](../GLOSSARY.md#fitting-a-model) ([Why every prediction is out-of-sample](../explanation/out-of-sample.md)). The second-stage ridge takes those residuals as features and predicts a forward exponentially weighted mean minus the current level, waiting under an embargo until each target's forward window closes before learning from it.

## Prerequisites

The recipe generates its own synthetic data, so you only need:

- rheon installed with Polars, plus NumPy for generating the synthetic stream.
- A clock-ordered Parquet file read as a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) holding a [clock](../GLOSSARY.md#time), each factor's dependent and input columns, and the target series. Here a [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) column `g` identifies each instrument so every spec fits one model per instrument.

## Build the pipeline

Run both stages in a single lazy query: fit the factor ridges, extract their residuals, and feed those residuals into the second-stage embargoed ridge.

1. **Create one `ewridge` spec per factor**, with its dependent in `targets` and its inputs in `features`, sharing the stream's `clock`, `gap_cap`, and `group`.
2. **Extract each factor's residual** with `pl.col("fac0").struct.field("resid_d0")` inside `with_columns` right after the first `fit_predict`. Each expression creates a column named `resid_d0`.
3. **Define the forward-looking target with a [window operator](../GLOSSARY.md#fitting-a-model)** using `reverse=True`, such as `rp.ops.ewm_mean("y", half_life=5.0, window_size=10.0, reverse=True) - pl.col("y")`. Under the default `closed="right"`, the forward window includes rows strictly after the current row up to `window_size` clock units ahead, excluding the current row itself.
4. **Configure a [hard window](../GLOSSARY.md#fitting-a-model) on the second ridge** by passing `window_size` together with `half_life=float("inf")` (equal weights across the window) or a finite `half_life` (exponential decay inside the window). Specifying `window_size` without `half_life` is refused with an error naming both options.
5. **Set [`embargo`](../GLOSSARY.md#time) to at least the target's `window_size`.** The bank holds each row until both its forward window and embargo have elapsed before learning from it, and `fit_predict` refuses any `embargo` shorter than the window ([A target that looks ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead)).
6. **Enable `emit_robust_se=True` and set `horizon_rows` to the forward window length in rows.** Because rows separated by fewer than `window_size` units share overlapping future moves, their residuals are serially correlated. Newey-West standard errors (`se_coef_hac`) account for this overlap over `2 × horizon_rows` lags by default. With a `clock` column, `horizon_rows` defaults to 0 unless set explicitly because `embargo` is measured in clock units rather than rows.
7. **Chain both `fit_predict` calls and unnest with `separator="."`.** Calling `.rheon.unnest` expands each spec's output fields (splitting list fields such as `se_coef_hc0`, `se_coef_hc2`, and `se_coef_cluster` into per-coefficient columns). Because specs share field names like `weight_sum`, `separator="."` prefixes every column with its spec name, such as `stage2.coef_fwd_resid_d0`.
8. **Write results lazily with `sink_parquet`** so the output streams directly to disk without materializing the full frame in memory.

This example simulates two instruments (`a` and `b`) of 3,000 rows each. Each factor's dependent equals the sum of its three inputs plus an idiosyncratic shock `e`, and the next step of `y` equals `0.5 e0 − 0.3 e1` plus noise. Because every row inside the forward window lies after the current row, the true stage-2 slopes on the residuals are `+0.5` and `−0.3`:

<details>
<summary>Generate synthetic input data (<code>factors.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate two interleaved instruments with planted stage-2 slopes (+0.5 on e0, -0.3 on e1).
rng = np.random.default_rng(3)
n = 3_000
parts = []
for g in ["a", "b"]:
    x = rng.standard_normal((2, 3, n))                   # 3 observed inputs for each of 2 factors
    e = rng.standard_normal((2, n))                      # unobserved factor residuals
    d = x.sum(axis=1) + e                                # observed factor dependents
    # Next step of y loads +0.5 on e0 and -0.3 on e1 plus observation noise.
    step = np.r_[0.0, 0.5 * e[0, :-1] - 0.3 * e[1, :-1]] + 0.1 * rng.standard_normal(n)
    parts.append(pl.DataFrame({"t": np.arange(n, dtype=float), "g": g, "y": np.cumsum(step)}
                 | {f"d{f}": d[f] for f in range(2)}
                 | {f"x{f}_{j}": x[f, j] for f in range(2) for j in range(3)}))
# Interleave instruments in clock order and write to Parquet.
pl.concat(parts).sort("t", maintain_order=True).write_parquet("factors.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 & 2. Configure stage-1 factor ridges and expressions extracting their out-of-sample residuals.
clock = dict(clock="t", gap_cap=10.0, group="g")
factors = [rp.spec.ewridge(f"fac{f}", targets=[f"d{f}"], features=[f"x{f}_{j}" for j in range(3)],
                           half_life=500.0, **clock) for f in range(2)]
residuals = [pl.col(f"fac{f}").struct.field(f"resid_d{f}") for f in range(2)]
# 3-6. Configure stage-2 embargoed ridge predicting a 10-unit forward bounded EWMA move.
forward = rp.ops.ewm_mean("y", half_life=5.0, window_size=10.0, reverse=True) - pl.col("y")
stage2 = rp.spec.ewridge(
    "stage2", targets=[forward.alias("fwd")], features=["resid_d0", "resid_d1"],
    window_size=1_000.0, half_life=float("inf"),   # 4. equal weights over trailing 1,000 clock units
    embargo=10.0,                                  # 5. match forward target's window_size
    emit_robust_se=True, horizon_rows=10,          # 6. Newey-West HAC lags for 10-row overlap
    min_weight=500.0, **clock,
)
# 7 & 8. Run both stages lazily in one query, unnest outputs, and sink directly to Parquet.
(pl.scan_parquet("factors.parquet")
   .rheon.fit_predict(factors)
   .with_columns(residuals)
   .rheon.fit_predict([stage2])
   .rheon.unnest([*factors, stage2], separator=".")
   .sink_parquet("fitted.parquet"))
```

## Key parameters

Configure forward formula targets, embargo alignment, hard-window memory, robust HAC errors, and unnesting with these parameters:

| parameter | default | effect |
|---|---|---|
| `targets` (`stage2`) | required | Accepts forward `rp.ops.*(..., reverse=True)` expressions aliased with `.alias("name")` to compute look-ahead targets without leakage. |
| `window_size` (`ewridge`) | `None` | Sets a hard clock window on the stage-2 Gram; pair with `half_life=float("inf")` for equal weights or a finite `half_life` for decay inside the window. |
| `embargo` (`ewridge`) | `None` | Holds each row until `embargo` clock units pass before learning; must be at least the forward target's `window_size`. |
| `emit_robust_se` / `horizon_rows` | `False` / `None` | Enables `se_coef_hac` over `2 × horizon_rows` Newey-West lags; set `horizon_rows` explicitly whenever a `clock` is present. |
| `snapshot_every` (`ewridge`) | `None` (every row) | Thins hard-window Gram snapshots to trade a small coverage band for proportionally lower per-group memory. |
| `separator` (`.rheon.unnest`) | `None` | Prefixes every unnested field with `<spec><separator>` (such as `"."`) so shared field names like `weight_sum` never collide. |

## Check that it worked

**Compare each instrument's final stage-2 coefficients and `se_coef_hac` against the planted values.** Because `coef` is emitted on each group's last row per chunk by default, filter to non-null rows and take each instrument's final entry. This code reads `fitted.parquet` written in [Build the pipeline](#build-the-pipeline):

```python
fitted = pl.read_parquet("fitted.parquet").filter(pl.col("stage2.coef_fwd_resid_d0").is_not_null())
for row in fitted.group_by("g", maintain_order=True).last().iter_rows(named=True):
    for f, planted in [(0, 0.5), (1, -0.3)]:
        print(f"{row['g']}, resid_d{f}: planted {planted:+.3f}, estimated {row[f'stage2.coef_fwd_resid_d{f}']:+.3f}"
              f" (se_coef_hac {row[f'stage2.se_coef_hac_fwd_resid_d{f}']:.3f})")
```

```text
a, resid_d0: planted +0.500, estimated +0.503 (se_coef_hac 0.031)
a, resid_d1: planted -0.300, estimated -0.296 (se_coef_hac 0.023)
b, resid_d0: planted +0.500, estimated +0.504 (se_coef_hac 0.030)
b, resid_d1: planted -0.300, estimated -0.285 (se_coef_hac 0.019)
```

**Expect `se_coef_hac` to remain null during warm-up.** Diagnostics fold residuals only once the model is [ready](../GLOSSARY.md#warm-up-and-readiness) and the stream has reached 95% of steady state on the model's longest memory. Under a hard window with `half_life=float("inf")`, that equivalent half-life is roughly `window_size / 2.885`, so 95% takes about 1.5 hard windows (`t` around 1,500 here).

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` refusing `embargo` shorter than the target window | learning a row before its forward window closes would leak future values | set `embargo` to at least the forward target's `window_size` |
| `ValueError` naming `window_size` and `half_life` | a hard window requires an explicit `half_life` | pass `half_life=float("inf")` for equal weights or a finite `half_life` |
| `se_coef_hac` stays null on early rows or warns of horizon 0 | diagnostics wait for 95% steady state, and clocked specs default `horizon_rows` to `0` | inspect rows past ~1.5 hard windows and pass `horizon_rows` explicitly |
| `DuplicateError` from `.rheon.unnest` | multiple specs share field names like `weight_sum` | pass `separator="."` or extract needed fields via `.struct.field(...)` |
| high RAM on millions of rows with `with_columns` between stages | Parquet read-ahead outpaces stage 2 | run both banks inside a `collect_batches` loop or thin hard-window snapshots with `snapshot_every` |

When all factor inputs can enter one regression directly without stage-1 residualization, fit a single `ewridge` with `feature_sets` ([Choose a ridge and a half-life](choose-a-ridge-and-half-life.md)) or compare subsets offline from a saved Gram ([Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md)). See [Check a two-stage fit](check-a-two-stage-fit.md) for calibration and standard-error diagnostics across both stages.

## If `rheon.unnest` refuses the output

**`.rheon.unnest` raises Polars' `DuplicateError` at query-build time when unnested columns collide.** Collisions occur whenever two specs share field names (such as `weight_sum`) or match an existing input column. The error names the conflicting fields and offers two fixes: pass `separator="."` to prefix columns by spec name, or select specific fields with `pl.col("<spec>").struct.field("<field>")`. This example triggers that error using `factors` and `factors.parquet` from [Build the pipeline](#build-the-pipeline):

```python
import textwrap

try:
    pl.scan_parquet("factors.parquet").rheon.fit_predict(factors).rheon.unnest(factors)
except pl.exceptions.DuplicateError as err:
    print(textwrap.fill(str(err), 100))
```

```text
rheon.unnest: weight_sum, settled_frac and withheld_reason are fields of specs "fac0" and "fac1", so
the columns unnested would share a name. Pass separator="." to name each column after its spec, or
take the fields you need with pl.col("fac0").struct.field("weight_sum").
```

## Keep the memory bounded

**Two chained `fit_predict` calls keep memory bounded** because each hands Polars output slices of at most 1 MiB ([Why memory stays bounded](../explanation/chunk-invariance-and-streaming.md#why-memory-stays-bounded)).

**However, a `with_columns` placed between `pl.scan_parquet` and a slower `fit_predict` can let the file reader run ahead of the bank.** Across 4,000,000 rows, running the stage-2 ridge over `pl.scan_parquet(...).with_columns(...)` peaked at 848 MB even with immediate page release and single-block Parquet read-ahead. Running both banks in a Python loop over `collect_batches` peaked at 279 MB (measured 2026-11-06 by `scripts/factor_residuals_bench.py`). Place derived columns that the bank does not read after `fit_predict`, or compute columns needed between stages inside a `collect_batches` loop. This example runs the loop version and verifies identical predictions against `fitted.parquet`:

```python
# Run both stages chunk by chunk via collect_batches and verify identical predictions.
factor_bank, second = rp.ModelBank(factors), rp.ModelBank([stage2])
outs = []
for chunk in pl.scan_parquet("factors.parquet").collect_batches(chunk_size=1_000):
    outs.append(second.fit_predict(factor_bank.fit_predict(chunk).with_columns(residuals)))
looped = pl.concat(outs)["stage2"].struct.field("pred_fwd")
print(f"the loop's predictions are the query's: {looped.equals(pl.read_parquet('fitted.parquet')['stage2.pred_fwd'])}")
```

```text
the loop's predictions are the query's: True
```

**By default, a hard window keeps one running-sum snapshot per row inside the window**, so memory scales with rows per window per group. Pass `snapshot_every` on the second ridge to thin snapshots: setting `snapshot_every=10` stores one-tenth as many snapshots, keeping window coverage between `window_size` minus 10 and `window_size`. Measured on an Apple M4 Pro, each snapshot adds roughly 1.3 KB to peak memory, so a two-hour hard window at one row per second (7,200 snapshots) uses about 9 MB per group.

## Next steps

Extend this workflow with these related guides and references:

- [Check a two-stage fit](check-a-two-stage-fit.md) — audit calibration, influence, and robust standard errors across chained banks.
- [Make a target that looks ahead](make-a-target-that-looks-ahead.md) — build causal forward formula targets with `reverse=True` and `embargo`.
- [Check a coefficient's standard error](check-standard-errors.md) — choose between plain, HC0, HC2, HAC, and session-clustered SEs.
- [Bound memory](bound-memory.md) — control Polars read-ahead, snapshot thinning, and bank-wide byte caps on multi-stage queries.
