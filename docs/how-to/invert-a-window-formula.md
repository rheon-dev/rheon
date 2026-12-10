<!-- kind: how-to -->
# Invert a window formula

Solve a monotonic per-row equation `f(x) = equals` directly in Rust inside `.rheon.with_windows` using `rp.ops.invert` and `rp.ops.unknown`. Use this workflow to recover roots such as Black-76 implied volatility or threshold values over prior window columns with certified error bounds and zero per-row Python calls.

## Prerequisites

Prepare the environment and check that your equation is strictly monotonic on its bracket:

- rheon installed with Polars, plus NumPy for generating synthetic Parquet streams.
- A closed-form left-hand side `f(x)` built from `rp.ops.unknown()`, input columns, constants, arithmetic (`+`, `-`, `*`, `/`, `**`), `abs`, `exp`, `log`, `sqrt`, `rp.ops.norm_cdf`, or `Float64` casts.
- A target value (`equals`) and bracket endpoints (`lo`, `hi`) as constants, column names, or element-wise expressions without `rp.ops.unknown()`.
- Known direction over `[lo, hi]`: `increasing=True` where `f` rises with `x`, or `increasing=False` where `f` falls with `x`.

## Invert a pricing formula and smooth the root

`rp.ops.invert` compiles the expression tree once when the query is built and solves each row in Rust using the ITP bracketing method. Because `rp.ops.invert` returns a regular window-stage expression, you can emit the root directly or pass it straight into a trailing operator such as `rp.ops.ewm_mean` in the same `.rheon.with_windows` pass.

1. **Create the unknown placeholder with `rp.ops.unknown()`.** Treat it like a `pl.col(...)` expression inside `f(x)`.
2. **Write the left-hand side `f(x)`** using supported element-wise Polars operators and `rp.ops.norm_cdf` where needed.
3. **Wrap `f(x)` in `rp.ops.invert(f, equals, lo, hi, increasing=...)`.** Specify the target column (`equals`), search bracket `[lo, hi]`, and required `increasing` direction.
4. **Evaluate the expression inside `.rheon.with_windows`**, standalone or nested inside another window operator like `rp.ops.ewm_mean`.

This recipe generates 60 option quotes whose true volatility jumps from `0.20` to `0.35` at row 30, recovers every implied volatility in Rust, and smooths the inverted series in one streaming pass:

<details>
<summary>Generate synthetic input data (<code>options.parquet</code>)</summary>

```python
from math import erf, log, sqrt

import numpy as np
import polars as pl

# Define undiscounted Black-76 call pricing to generate synthetic quotes.
def black76_call(f, k, t_yr, vol):
    d1 = (log(f / k) + 0.5 * vol * vol * t_yr) / (vol * sqrt(t_yr))
    cdf = lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0)))
    return f * cdf(d1) - k * cdf(d1 - vol * sqrt(t_yr))

# Write 60 option quotes whose true volatility shifts from 0.20 to 0.35 at row 30.
rng = np.random.default_rng(12)
n = 60
t_sec = np.arange(n, dtype=float)
true_vol = np.where(np.arange(n) < 30, 0.20, 0.35) + 0.01 * rng.standard_normal(n)
# Price every synthetic quote and save the stream to Parquet.
forward = np.full(n, 100.0)
strike = rng.choice([95.0, 100.0, 105.0], size=n)
years = np.full(n, 0.5)
prices = [black76_call(f, k, ty, v) for f, k, ty, v in zip(forward, strike, years, true_vol)]
pl.DataFrame({
    "ts": t_sec, "forward": forward, "strike": strike,
    "years": years, "price": prices, "true_vol": true_vol,
}).write_parquet("options.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 3. Express Black-76 in terms of rp.ops.unknown() and wrap it in rp.ops.invert.
vol = rp.ops.unknown()
root_t = pl.col("years").sqrt()
d1 = ((pl.col("forward") / pl.col("strike")).log() + 0.5 * vol * vol * pl.col("years")) / (vol * root_t)
call_price = pl.col("forward") * rp.ops.norm_cdf(d1) - pl.col("strike") * rp.ops.norm_cdf(d1 - vol * root_t)
iv_expr = rp.ops.invert(call_price, "price", 0.01, 3.0, increasing=True)

# 4. Solve every row and compute an inline trailing EW mean of the roots in one pass.
inv = (
    pl.scan_parquet("options.parquet")
    .rheon.with_windows(
        iv=iv_expr,
        iv_ewm=rp.ops.ewm_mean(iv_expr, half_life=5.0),
        clock="ts", gap_cap=10.0,
    )
    .collect()
)
max_err = (inv["iv"] - inv["true_vol"]).abs().max()
print(f"recovered {inv['iv'].count()} of {inv.height} rows; max |iv - true_vol| = {max_err:.2e}")
for i in (0, 29, 30, 59):
    r = inv.row(i, named=True)
    print(f"row {i:2d}: true {r['true_vol']:.4f}, iv {r['iv']:.4f}, iv_ewm {r['iv_ewm']:.4f}")
```

```text
recovered 60 of 60 rows; max |iv - true_vol| = 1.93e-12
row  0: true 0.1999, iv 0.1999, iv_ewm 0.1999
row 29: true 0.1840, iv 0.1840, iv_ewm 0.1975
row 30: true 0.3582, iv 0.3582, iv_ewm 0.2183
row 59: true 0.3725, iv 0.3725, iv_ewm 0.3559
```

Every quote recovers its planted volatility within the default `abs_tol = 2e-12` (`1.93e-12` worst case), and `iv_ewm` tracks the regime jump smoothly without writing an intermediate file.

## Chain window columns and inspect withheld roots

Window operators such as `rp.ops.ewm_mean` cannot sit directly inside `f(x)`, `equals`, `lo`, or `hi`. Instead, emit the window feature in a first `.rheon.with_windows` call and reference that column inside a chained second `.rheon.with_windows` call. Passing `detail=True` returns a record with `root`, final bracket `[lo, hi]`, `evaluations`, ITP evaluation `bound`, and `withheld_reason`—never clipping an out-of-range root to the bracket boundary.

1. **Compute any trailing window quantity in the first `.rheon.with_windows` call** (here, trailing liquidity `liq`).
2. **Pass column names or expressions for `lo` and `hi`** when brackets vary per row.
3. **Add `detail=True`** during development or auditing to inspect why any row returned null (`above_range`, `below_range`, `input_missing`, `wrong_direction`, `bracket_invalid`, `not_finite`, `not_monotone`, or `not_determined`).

This example computes trailing decayed liquidity `liq`, then solves `x + (x / liq)² = target` over per-row brackets `[lo, hi]`. Three trailing rows intentionally test above-range, null, and below-range targets:

```python
# Write a stream with valid targets plus above-range, null, and below-range rows.
pl.DataFrame({
    "ts": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    "qty": [10.0, 12.0, 15.0, 14.0, 16.0, 18.0],
    "target": [10.1, 15.2, 20.0, 200.0, None, 0.5],
    "lo": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "hi": [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
}).write_parquet("impact.parquet")

# 1. Compute the trailing window feature in the first with_windows stage.
x = rp.ops.unknown()
step1 = pl.scan_parquet("impact.parquet").rheon.with_windows(
    liq=rp.ops.ewm_mean("qty", half_life=3.0),
    clock="ts", gap_cap=10.0,
)

# 2 and 3. Chain invert over the window column with per-row brackets and detail=True.
cost = x + (x / pl.col("liq")) ** 2
solved = step1.rheon.with_windows(
    diag=rp.ops.invert(cost, "target", "lo", "hi", increasing=True, detail=True),
    clock="ts", gap_cap=10.0,
).collect()
for r in solved.select("ts", "liq", "target", pl.col("diag").struct.unnest()).iter_rows(named=True):
    root_s = "null" if r["root"] is None else f"{r['root']:.4f}"
    print(
        f"t={r['ts']:.0f}: liq={r['liq']:.2f}, target={r['target']}, "
        f"root={root_s}, evals={r['evaluations']}/{r['bound']}, reason={r['withheld_reason']}"
    )

# Verify that declaring the wrong monotonicity direction withholds with wrong_direction.
wrong = step1.head(1).rheon.with_windows(
    diag=rp.ops.invert(cost, "target", "lo", "hi", increasing=False, detail=True),
    clock="ts", gap_cap=10.0,
).collect()
print("wrong direction:", wrong["diag"].struct.field("withheld_reason").to_list())
```

```text
t=0: liq=10.00, target=10.1, root=9.2453, evals=12/49, reason=None
t=1: liq=10.41, target=15.2, root=13.5153, evals=13/49, reason=None
t=2: liq=11.36, target=20.0, root=17.5994, evals=13/49, reason=None
t=3: liq=11.90, target=200.0, root=null, evals=2/49, reason=above_range
t=4: liq=12.75, target=None, root=null, evals=0/0, reason=input_missing
t=5: liq=13.83, target=0.5, root=null, evals=2/49, reason=below_range
wrong direction: ['wrong_direction']
```

Valid rows converge in `12` to `13` evaluations—well below the guaranteed ITP worst-case bound of `49` derived from `[lo, hi]` and `abs_tol` (no manual iteration limit is needed). Out-of-bracket targets exit after just `2` endpoint evaluations and report `above_range` or `below_range` instead of returning clipped boundary values.

## Key parameters

`rp.ops.invert` derives its worst-case evaluation bound automatically from the bracket width and tolerances. Configure these six parameters to match your equation:

| parameter | default | effect |
|---|---|---|
| `f` | required | Left-hand side as a `pl.Expr` containing `rp.ops.unknown()`, or a callable returning one. Evaluated once at query build time and run in Rust per row. |
| `equals` | required | Target value (`f(x) = equals`) as a column name, number, or element-wise expression without `unknown()`. |
| `lo`, `hi` | required | Search bracket endpoints as numbers, column names, or expressions. Rows where `lo >= hi` withhold with `bracket_invalid`. |
| `increasing` | required (`bool`) | Declares whether `f` increases (`True`) or decreases (`False`) with `x` over `[lo, hi]`. Catches reversed signs via `wrong_direction`. |
| `abs_tol`, `rel_tol` | `2e-12`, `8.88e-16` | Stopping tolerance `abs_tol + rel_tol * min(\|lo\|, \|hi\|)` (or `abs_tol` if the bracket holds `0`). Also sets the ITP worst-case evaluation `bound`. |
| `detail` | `False` | When `False`, emits a `Float64` root column. When `True`, emits a record with `root`, `lo`, `hi`, `evaluations`, `bound`, and `withheld_reason`. |

## Check the result

Evaluate `f(root) - equals` on solved rows and verify that residuals sit near floating-point rounding while withheld rows show the expected `withheld_reason` under `detail=True`.

| what you see | what it means | what to do |
|---|---|---|
| `root` is null with `below_range` or `above_range` | Target lies outside `[f(lo), f(hi)]` so no root sits inside the bracket | Widen `lo` or `hi` (or compute per-row bracket columns) if extreme roots are valid |
| `root` is null with `wrong_direction` | Endpoint signs flip opposite to the declared `increasing` setting | Flip `increasing=True` or `False`, or check if `f` changes monotonicity across rows |
| `root` is null with `not_determined` | Function is too flat near the root for floating-point rounding to certify sign separation | Relax `abs_tol`, reformulate `f` to avoid cancellation, or filter ill-conditioned rows (such as deep out-of-the-money options) |
| `root` is null with `not_finite` | An intermediate expression hit `NaN` (such as `log` of a non-positive value) | Keep `[lo, hi]` strictly inside the function's domain (for example, `lo > 0` before `log` or `sqrt`) |
| `ValueError` when building the query | A window operator sits directly inside `f`, `equals`, `lo`, or `hi`, or `unknown()` appears outside `invert` | Compute window columns in a prior `.rheon.with_windows` call and reference them by `pl.col(...)` |

When you do not need root-finding and only want trailing averages, weighted ratios like VWAP, or rolling quantiles, use standard window operators directly in [Make features that look back over the stream](make-window-features.md).

## Next steps

Extend this workflow with these related guides and references:

- [Make features that look back over the stream](make-window-features.md) — combine trailing `rp.ops` expressions, VWAPs, and tied-timestamp rules in `.rheon.with_windows`.
- [How a window operator weighs the rows near each row](../WINDOWS.md) — exact window semantics, supported formula nodes, and save/resume rules.
- [Output fields reference](../OUTPUTS.md) — field types and null rules across all specs that consume your inverted features.
- [Resume a window run](resume-a-window-run.md) — persist and resume `.rheon.with_windows` pipelines across Parquet chunks.
