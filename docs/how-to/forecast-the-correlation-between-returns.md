<!-- kind: how-to -->
# Forecast the correlation between returns

This how-to is for anyone who hedges one series with another, or holds a
portfolio, and needs each pair's correlation for the next row rather than
an average over a past window. It fits `dcc`, dynamic conditional
correlation, to two or more return series, reads each pair's correlation
from the rows before each row, and holds the result against a correlation
that moves.

## Prerequisites

These steps need the library and the returns:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- Two or more columns of returns on the same rows, one row a period in
  [clock](../GLOSSARY.md#time) order. A row with any of them null is read
  and not learned.
- The parameters of
  [`rp.spec.dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#dcc--how-do-the-correlations-move-from-row-to-row)
  gives the recursion and how its start is fitted.

## Forecast each pair's correlation

`dcc` divides each series by its own GARCH variance, the margin, and runs a
recursion on the products of the results. The recursion's two parameters,
`alpha` for how far one row's shocks move the correlation and `beta` for
how much of the last row's it keeps, are learned one row at a time.

1. **Name the returns in `targets`.** Each pair writes `corr_<a>_<b>`, in
   the order the targets are listed.
2. **Give `half_life=float("inf")`,** or a finite half-life to let the
   correlation's long-run level drift. `dcc` requires one of the two.
3. **Give `asymmetric=True` where joint falls lift the correlation** more
   than joint rises do. A third parameter, `gamma`, is then learned.
4. **Leave `alpha` and `beta` out to learn them,** or give both to hold
   them, as a desk that fixes them from a longer history would.
5. **Run the query, and read `corr_<a>_<b>`.** The first rows are null:
   each margin gathers its start, then the correlation gathers its own,
   and it waits as `not_identified` until the rows tell a moving
   correlation from a constant one.

This code plants a pair whose correlation moves between about -0.25 and
0.75 by the DCC recursion itself, with each series' variance a GARCH(1,1).
It fits `dcc`, and, for comparison, `ew_cov`'s correlation over a half-life
of 20 rows:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two returns: each a GARCH(1,1), their correlation a DCC at alpha 0.04, beta 0.93, level 0.4.
rng = np.random.default_rng(11)
n = 20_000
qbar = np.array([[1.0, 0.4], [0.4, 1.0]])
q, s = qbar.copy(), np.full(2, 2.5)
r, true_corr = np.zeros((n, 2)), np.zeros(n)
# Each row's correlation and its returns, given the rows before it.
for i in range(n):
    d = np.sqrt(np.diag(q))
    corr = q / np.outer(d, d)
    true_corr[i] = corr[0, 1]                              # row i's correlation, given the rows before it
    z = np.linalg.cholesky(corr) @ rng.standard_normal(2)
    r[i] = np.sqrt(s) * z
    # The next row's variances and DCC matrix.
    s = 0.05 + 0.08 * r[i] ** 2 + 0.9 * s
    q = 0.03 * qbar + 0.04 * np.outer(z, z) + 0.93 * q
pl.DataFrame({"a": r[:, 0], "b": r[:, 1], "true_corr": true_corr}).write_parquet("pair.parquet")

# 1 to 5. DCC with its parameters learned, beside an EW correlation of the raw returns.
specs = [
    rp.spec.dcc("dcc", targets=["a", "b"], half_life=float("inf")),
    rp.spec.ew_cov("ew", features=["a", "b"], half_life=20.0),
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(specs).collect().with_row_index("row")
print(out.select(pl.col("dcc").struct.field("withheld_reason")).group_by("withheld_reason").len().sort("len"))

# Each correlation against the true one, over the second half.
late = out.filter(pl.col("row") >= 10_000)
for name in ("dcc", "ew"):
    corr = late[name].struct.field("corr_a_b")
    print(f"{name}: mean |corr - true correlation| {(corr - late['true_corr']).abs().mean():.3f}")
```

```text
shape: (3, 2)
┌─────────────────┬───────┐
│ withheld_reason ┆ len   │
│ ---             ┆ ---   │
│ cat             ┆ u32   │
╞═════════════════╪═══════╡
│ below_warm_rows ┆ 128   │
│ not_identified  ┆ 2944  │
│ null            ┆ 16928 │
└─────────────────┴───────┘
dcc: mean |corr - true correlation| 0.012
ew: mean |corr - true correlation| 0.065
```

`dcc` reported its first correlation after 3,072 rows of starts, and then
stayed within about 0.01 of the truth. The EW correlation, which reads
the raw returns over a fixed half-life, is five times as far off: a
half-life short enough to follow the correlation is too short to measure
it.

## Read the parameters

**Read `alpha` and `beta` with `bank.coef()`.** Their sum is how long a
shock to the correlation lasts: at a sum of 0.98, half of it is gone after
about 35 rows.

```python
bank = rp.ModelBank(specs[:1])
bank.fit(pl.scan_parquet("pair.parquet"))
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term}: {coef:.3f}")
```

```text
alpha: 0.041
beta: 0.935
```

Both are near the planted 0.04 and 0.93.

## Check the result

**Read `loglik`, the row's log-density under the correlation forecast.**
Its mean over the same rows, beside another model's, says which forecast
the returns bear out. A constant correlation, `dcc` with `alpha=0.0` and
`beta=0.0`, is the baseline to beat:

```python
# The same margins with the correlation held at its running mean, beside the learned recursion.
check = [
    rp.spec.dcc("constant", targets=["a", "b"], half_life=float("inf"), alpha=0.0, beta=0.0),
    rp.spec.dcc("dcc", targets=["a", "b"], half_life=float("inf")),
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(check).collect().with_row_index("row")
late = out.filter(pl.col("row") >= 10_000)
for name in ("constant", "dcc"):
    print(f"{name}: mean loglik {late[name].struct.field('loglik').mean():.4f}")
```

```text
constant: mean loglik -2.7623
dcc: mean loglik -2.7449
```

The learned recursion gains 0.017 nats a row over the constant correlation.

| what you see | what it means | what to do |
|---|---|---|
| `corr_<a>_<b>` null for the first thousands of rows, `not_identified` | the start's rows do not yet tell a moving correlation from a constant one | wait; where the correlation does not move, it waits for good, and `ew_cov` with `half_life=float("inf")` measures the constant one |
| `var_<t>` null on one series and `corr_<a>_<b>` reported | that margin found no GARCH process, and the series is divided by its mean square instead | nothing; the pair's correlation still reports |
| an error that `features` is refused | `dcc` reads the targets alone | fit inputs in a `garch` of each series, and give its standardized residuals with `margins="none"` |
| an error that `half_life` is required | `dcc` needs a decay for its long-run level | give `half_life=float("inf")` for none |

To give `dcc` series that are standardized already, by margins fitted
elsewhere, give `margins="none"`. Every parameter is in `dcc`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc),
and each field in [OUTPUTS.md](../OUTPUTS.md#dcc). [Forecast a return's
variance](forecast-a-returns-variance.md) fits each margin alone.
