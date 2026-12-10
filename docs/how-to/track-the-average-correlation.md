<!-- kind: how-to -->
# Track the average correlation

Track a single dynamic average correlation across many series—or within and between sector blocks—row by row with `deco` (Engle and Kelly's dynamic equicorrelation). Running `deco` takes `O(m)` time per row for `m` series, compared with `O(m²)` for maintaining every pairwise correlation.

## Prerequisites

Prepare the environment and series before tracking equicorrelation:

- rheon installed with Polars, plus NumPy to generate the example stream.
- Two or more numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) passed to [`deco`](../models/covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix).
- A finite [half-life](../GLOSSARY.md#time), which `deco` requires: both the standardizing means and variances and the reported correlation level decay along this half-life ([Time and decay](../explanation/time-and-decay.md)).

## Read the level, and one per block

On each row, `deco` computes a single-row equicorrelation estimate `u` and maintains the smooth level `rho`. Always use `rho` rather than averaging `u`: because `u` is a per-row ratio, it is systematically biased downward—often by a third or more at high correlations—no matter how many rows you average. `rho` instead tracks the exponentially weighted numerator and denominator separately and divides once. When you need individual pairwise correlations (at `O(m²)` per row), pair `deco` with [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) (`stats=["corr"]`).

1. **List the series in `features` and exclude any column that is constant from row 0.** A zero-variance column has no standardized value and is omitted from its block (a block left with fewer than two non-constant columns produces no `u`). Because `loglik` evaluates the joint density across all columns, any constant feature keeps `loglik` null on every row.
2. **Pass `blocks` to track intra-block and cross-block correlations,** such as equity sectors. Assign every feature to exactly one block, with at least two features per block. Output fields become `rho_<A>` per block and `rho_<A>_<B>` per block pair (with matching `u_*` fields).
3. **Optionally add an `ew_cov` spec with `stats=["corr"]`** over one block's series (such as `banks`) to benchmark `rho` against the mean of all pairwise correlations.
4. **Chain `rheon.fit_predict([eq, pairs])` onto the query.**
5. **Run the query with `collect()`.** Every row's `rho` is emitted before learning that row, making it safe to feed directly as an out-of-sample feature on the same row.
6. **Average `ew_cov`'s `corr_*` columns with `pl.mean_horizontal`** to verify agreement.

This example simulates two five-series sectors: intra-sector correlation rises from `0.2` to `0.6` at row 2,000 for `banks`, stays at `0.4` for `miners`, and remains `0.0` between sectors:

<details>
<summary>Generate synthetic input data (<code>sectors.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate two five-series sectors: banks jump from 0.2 to 0.6 at row 2,000; miners stay at 0.4.
rng = np.random.default_rng(4)
n = 4_000
banks_truth = np.where(np.arange(n) < 2_000, 0.2, 0.6)
fa, fb, own = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal((10, n))
# Load five bank series onto factor fa and five miner series onto independent factor fb.
banks = [f"bank{i}" for i in range(5)]
miners = [f"miner{i}" for i in range(5)]
cols = {s: np.sqrt(banks_truth) * fa + np.sqrt(1 - banks_truth) * own[i] for i, s in enumerate(banks)}
cols |= {s: np.sqrt(0.4) * fb + np.sqrt(0.6) * own[5 + i] for i, s in enumerate(miners)}
pl.DataFrame(cols).write_parquet("sectors.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit blocked deco across all 10 series alongside pairwise ew_cov on banks.
banks = [f"bank{i}" for i in range(5)]
miners = [f"miner{i}" for i in range(5)]
eq = rp.spec.deco("eq", features=banks + miners, half_life=100.0,       # 1. all 10 series
                  blocks={"banks": banks, "miners": miners})             # 2. per-sector and cross-sector levels
pairs = rp.spec.ew_cov("pairs", features=banks, half_life=100.0, stats=["corr"])   # 3. all bank pairs
out = pl.scan_parquet("sectors.parquet").rheon.fit_predict([eq, pairs]).collect()  # 4 and 5. run both specs

# 6. Average ew_cov's bank correlations and compare against blocked deco levels.
rho = out["eq"].struct.unnest()
mean_corr = out["pairs"].struct.unnest().select(pl.mean_horizontal(pl.selectors.starts_with("corr_"))).to_series()
for row in (1_999, 3_999):
    print(f"row {row}: banks truth {banks_truth[row]:.1f}, rho {rho['rho_banks'][row]:.2f}, mean corr {mean_corr[row]:.2f}; "
          f"miners truth 0.4, rho {rho['rho_miners'][row]:.2f}; between truth 0.0, rho {rho['rho_banks_miners'][row]:+.2f}")
```

```text
row 1999: banks truth 0.2, rho 0.25, mean corr 0.25; miners truth 0.4, rho 0.38; between truth 0.0, rho -0.01
row 3999: banks truth 0.6, rho 0.61, mean corr 0.61; miners truth 0.4, rho 0.42; between truth 0.0, rho +0.00
```

`rho_banks` tracks the shift from `0.2` to `0.6` and matches the exact mean of `ew_cov`'s pairwise correlations (`0.25` and `0.61`), while `rho_miners` stays near `0.4` and `rho_banks_miners` stays near `0.0`.

## Key parameters

Configure block partitioning, decay speed, equicorrelation dynamics, and level scaling on `rp.spec.deco` with these parameters:

| parameter | default | effect |
|---|---|---|
| `features` | required | Two or more non-constant numeric columns tracked in `O(m)` time per row. |
| `half_life` | required (finite) | Decays both the standardizing means/variances and the equicorrelation level; must exceed `1.71` rows so warm-up completes. |
| `blocks` | `None` (one global block) | Dict assigning every feature to exactly one block (at least 2 per block), emitting `rho_<A>` and cross-block `rho_<A>_<B>`. |
| `dynamics` | `"ew"` | `"ew"` tracks equicorrelation exponentially at `half_life`; `"linear"` applies Engle-Kelly GARCH-style recursion with `alpha` and `beta`. |
| `alpha` / `beta` | `None` / `None` | Non-negative persistence weights (`alpha + beta < 1`) required only under `dynamics="linear"`. |
| `level` | `"ratio"` | `"ratio"` divides exponentially weighted numerator by denominator (unbiased); `"bounded"` caps per-row leverage under heavy outliers. |

## Check that it worked

**Verify that `rho` matches the mean of `ew_cov`'s `corr_*` fields over a known segment and tracks shifts cleanly.** See [Regimes §7](../REGIMES.md#7-deco-an-equicorrelation-that-moves) for accuracy and switch-tracking benchmarks.

| what you see | what it means | what to do |
|---|---|---|
| `u` and `rho` null on early rows | `deco` is in [warm-up](../GLOSSARY.md#warm-up-and-readiness): `u` requires non-zero variance (at least two rows), and `rho` starts once the standardizing moments exceed five effective rows (`withheld_reason` reads `below_warm_rows`) | read rows after warm-up |
| `loglik` null on every row | at least one column has zero variance (constant) | remove the constant column from `features` |
| `u` sits around two-thirds of `ew_cov`'s mean `corr`, while `rho` matches | expected downward ratio bias of per-row `u` noted by Engle and Kelly | use `rho` rather than `u` |
| `rho` stays null on every row | a half-life under `1.71` rows never accumulates more than five effective rows in the standardizer | increase `half_life` |

When individual pairwise correlations matter rather than one level per block, switch to `ew_cov` (`stats=["corr"]`) or `dcc` in [Forecast the correlation between returns](forecast-the-correlation-between-returns.md); to test for structural breaks across the whole correlation matrix, switch to [`corrchange`](../models/regimes.md#corrchange--has-the-correlation-structure-changed).

## Next steps

Extend this workflow with these related guides and references:

- [Forecast the correlation between returns](forecast-the-correlation-between-returns.md) — estimate full pairwise GARCH-DCC conditional correlations.
- [Repair and score a correlation matrix](repair-and-score-a-correlation-matrix.md) — project noisy matrices to positive definite and evaluate shrinkage.
- [`deco` reference](../models/covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix) — Engle-Kelly equations, `dynamics="linear"`, and `level="bounded"`.
- [Output fields for `deco`](../OUTPUTS.md#deco) — exact field names and dtypes for `rho_*`, `u_*`, and `loglik`.
