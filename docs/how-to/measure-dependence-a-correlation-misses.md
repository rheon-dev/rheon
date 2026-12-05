<!-- kind: how-to -->
# Measure dependence a correlation misses

This how-to is for anyone screening features against a target where the
relation may be a curve, a cycle or a threshold, which a correlation of
about 0 can hide. It fits `dependence` to read mutual information,
Spearman's rho, Kendall's tau-b and Chatterjee's xi for every feature and
target pair, and follows a dependence that appears partway through the
stream.

## Prerequisites

These steps need the library and the columns to screen:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- Numeric features and one or more targets, one row an observation in
  [clock](../GLOSSARY.md#time) order.
- The parameters of
  [`rp.spec.dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#dependence--nonlinear-dependence-mutual-information-and-rank-correlations)
  gives each measure's formula.

## Read every pair's dependence

`dependence` keeps, for every feature and target, a binned joint table
for mutual information and the rows of a window for the rank measures.
Each row reads the measures of the rows before it.

1. **Name the targets in `targets` and the columns to screen in
   `features`.** Every feature is paired with every target.
2. **Choose the measures in `measures`.** `"mi_mm"` is mutual information
   in nats with the Miller-Madow correction for its upward bias, and
   `"mi"` is the uncorrected value. `"spearman"` and `"kendall"` are rank
   correlations, which see a monotone curve but not a parabola. `"xi"`,
   Chatterjee's xi, is near 0 for independent columns and near 1 where the
   target is a function of the feature, monotone or not.
3. **Give `window_rows` or `window_size`.** The rank measures need one,
   and a window also lets mutual information follow a relation that
   changes. Without one, mutual information reads every row since the
   start, or a decay under `half_life`.
4. **Leave `bins` unset.** It is chosen from the window, the largest up to
   16 with five rows a joint cell. The first rows are held while each
   column's bin edges are learned, and read `below_warm_rows`.
5. **Run the query, or fit a bank and call `bank.dependence(spec)`** for
   one row a pair.

This code builds a target from a line in one feature, a parabola in
another and a sine in a third. A fourth feature plays no part. It reads
every pair over the last 2,000 rows:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# y = 0.5 linear + parabola^2 + sin(3 cycle) + noise; it does not depend on "noise".
rng = np.random.default_rng(51)
n = 10_000
f = {name: rng.uniform(-2, 2, n) for name in ("linear", "parabola", "cycle", "noise")}
y = 0.5 * f["linear"] + f["parabola"] ** 2 + np.sin(3 * f["cycle"]) + rng.normal(0, 0.5, n)
pl.DataFrame({**f, "y": y}).write_parquet("pairs.parquet")

# 1 to 4. Three measures over a window of 2,000 rows.
spec = rp.spec.dependence("dep", targets=["y"], features=list(f), measures=["mi_mm", "spearman", "xi"], window_rows=2_000)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("pairs.parquet"))

# 5. One row a pair, beside the Pearson correlation of the same 2,000 rows.
pearson = {k: float(np.corrcoef(v[-2_000:], y[-2_000:])[0, 1]) for k, v in f.items()}
print(bank.dependence("dep").select("feature", "mi_mm", "spearman", "xi").with_columns(pearson=pl.col("feature").replace_strict(pearson)))
```

```text
shape: (4, 5)
┌──────────┬──────────┬───────────┬───────────┬───────────┐
│ feature  ┆ mi_mm    ┆ spearman  ┆ xi        ┆ pearson   │
│ ---      ┆ ---      ┆ ---       ┆ ---       ┆ ---       │
│ str      ┆ f64      ┆ f64       ┆ f64       ┆ f64       │
╞══════════╪══════════╪═══════════╪═══════════╪═══════════╡
│ linear   ┆ 0.092642 ┆ 0.382773  ┆ 0.087795  ┆ 0.38556   │
│ parabola ┆ 0.388381 ┆ 0.010946  ┆ 0.338843  ┆ 0.023279  │
│ cycle    ┆ 0.126776 ┆ -0.192049 ┆ 0.129578  ┆ -0.19537  │
│ noise    ┆ 0.004835 ┆ -0.003932 ┆ -0.009902 ┆ -0.005169 │
└──────────┴──────────┴───────────┴───────────┴───────────┘
```

The parabola carries the most of the target, and both correlations put it
beside the feature of no use. Mutual information and xi rank it first, and
put `noise` near 0.

## Follow a dependence that appears

Each column's bin edges are learned once, from the rows of its warm-up.
Without a window, a column whose values later move outside those edges
lands in one bin, and its mutual information stays low however strong the
dependence. Under a window with a rank measure, the edges are learned
again from the window as the ranks refresh, and the measures follow the
rows the window holds.

1. **Give `window_rows`, and a rank measure beside `"mi_mm"`**, such as
   `"xi"`.
2. **Read the per-row fields, `<measure>_<feature>_<target>`**, to see
   when the dependence appears.

This code makes the target depend on `x²` only from row 5,000, and reads
a window of 1,000 rows beside mutual information over every row:

```python
# y is noise until row 5,000, then x^2 plus noise.
rng = np.random.default_rng(52)
x = rng.uniform(-2, 2, n)
y = np.where(np.arange(n) >= 5_000, x ** 2, 0.0) + rng.normal(0, 0.5, n)
pl.DataFrame({"x": x, "y": y}).write_parquet("onset.parquet")

# 1. A window of 1,000 rows with mi_mm and xi, and mi over every row.
specs = [
    rp.spec.dependence("window", targets=["y"], features=["x"], measures=["mi_mm", "xi"], window_rows=1_000),
    rp.spec.dependence("all_rows", targets=["y"], features=["x"], measures=["mi"]),
]
out = pl.scan_parquet("onset.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 2. The fields on five rows around the onset.
print(out.filter(pl.col("row").is_in([4_999, 5_250, 5_500, 6_000, 9_999])).select("row", pl.col("window").struct.field("mi_mm_x_y", "xi_x_y"), all_rows_mi=pl.col("all_rows").struct.field("mi_x_y")))
```

```text
shape: (5, 4)
┌──────┬───────────┬──────────┬─────────────┐
│ row  ┆ mi_mm_x_y ┆ xi_x_y   ┆ all_rows_mi │
│ ---  ┆ ---       ┆ ---      ┆ ---         │
│ u32  ┆ f64       ┆ f64      ┆ f64         │
╞══════╪═══════════╪══════════╪═════════════╡
│ 4999 ┆ -0.008167 ┆ 0.01302  ┆ 0.021875    │
│ 5250 ┆ 0.095288  ┆ 0.02058  ┆ 0.022643    │
│ 5500 ┆ 0.254249  ┆ 0.123585 ┆ 0.024583    │
│ 6000 ┆ 0.799878  ┆ 0.60358  ┆ 0.032447    │
│ 9999 ┆ 0.804966  ┆ 0.597787 ┆ 0.095515    │
└──────┴───────────┴──────────┴─────────────┘
```

The window reads the dependence in full once its 1,000 rows all come
after the onset. Over every row, mutual information reads 0.1 at the end
although half the rows depend on `x`. The target's edges were learned on
the first rows, where it was noise near 0, and `x²` runs past them.

## Check the result

**Hold a column the target does not depend on beside the others**, as
`noise` above. Its mutual information is the floor the others are read
against: plug-in MI is biased up by about `(bins - 1)² / (2 N)`, and
`"mi_mm"` takes most of that bias off.

| what you see | what it means | what to do |
|---|---|---|
| every measure null on the first rows, `below_warm_rows` | each column's bin edges are being learned | wait; the warm-up is set by `bins`, or by `bin_warm_rows` |
| an error that a rank measure needs a window | `"spearman"`, `"kendall"` and `"xi"` are read from the rows of a window | give `window_rows` or `window_size` |
| mutual information well above 0 on a column of noise | the plug-in bias of too many bins for the rows | use `"mi_mm"`, or fewer `bins` |
| mutual information that stays low after a strong dependence appears | the column's values have moved outside the edges learned at the start | give a window and a rank measure, or fixed `bin_edges` that span the range |
| a column's measures null for good | it was constant when its edges were learned | check the column, as [Check data quality](check-data-quality.md) shows |

Every parameter, among them `bin_rule`, `bin_edges` and `rank_every`, is in
`dependence`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence),
and each field in [OUTPUTS.md](../OUTPUTS.md#dependence). For a linear
correlation, a slope and lags across many features, `marginal` reads them
in one pass.
