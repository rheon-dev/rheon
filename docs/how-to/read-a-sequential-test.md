<!-- kind: how-to -->
# Read a sequential test

Test whether a streaming column tends to be positive—and act the very first row evidence crosses your threshold—without inflating false positives from continuous peeking, using `seqtest`.

## Prerequisites

Prepare the environment and target column before running a sequential test:

- rheon installed with Polars, plus NumPy to generate the first example's data. The grouped example uses `lf` (built over `df`) from [Example data](../EXAMPLE-DATA.md).
- A clock-ordered stream containing the column whose sign you are testing, passed as a [target](../GLOSSARY.md#the-model-bank-and-what-it-reads) of [`seqtest`](../models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting). Each non-null target row counts as one trial. Set a target value to null to skip that row.

## Reject the first time the evidence is enough

Checking a standard p-value repeatedly as rows arrive inflates the Type I error rate. `seqtest` maintains an *e-process* instead—the wealth `E⁺` of a sequential bettor staking on the next row's sign. Under the conditional null hypothesis (given all past rows, the next row is no more likely positive than negative), `E⁺` is a nonnegative supermartingale. By Ville's inequality, `P(E⁺ ever reaches 1/α) ≤ α` holds simultaneously across every row of the stream. This conditional null tests each row's sign given history rather than just the overall average. Alternating runs of positive and negative signs balance to zero on average yet break the null, letting a sequential bet grow.

1. **Build a `seqtest` spec naming your columns in `targets=`.**
2. **Chain `rheon.fit_predict([sign])` onto the query.**
3. **Run the query with `collect()`.** Each target `<t>` emits `log_e_pos_<t>` (log evidence that signs tend positive) and `log_e_neg_<t>` (log evidence that signs tend negative).
4. **Reject for positive tendency on the first row where `log_e_pos_<t> ≥ ln 20`.** That threshold controls Type I error at the `5%` level regardless of how often you check. Apply the same cutoff to `log_e_neg_<t>` for the negative side.
5. **For a two-sided test, average the two wealth processes—`(exp(log_e_pos_<t>) + exp(log_e_neg_<t>)) / 2`—and reject when the average reaches `20`.** Averaging e-values preserves the e-value property (always average raw wealth rather than log wealth).

Because `seqtest` is distribution-free and inspects only signs, it ignores magnitudes: a series with 60% tiny gains and 40% large losses is detected as positive even though its arithmetic mean is negative. This example compares such a `skewed` series against a `fair` zero-edge series at the `5%` level:

<details>
<summary>Generate synthetic input data (<code>signs.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Create a skewed column (60% small +0.1 gains, 40% large -1.0 losses; mean -0.34) and a fair normal column.
rng = np.random.default_rng(9)
n = 3_000
pl.DataFrame({
    "skewed": np.where(rng.random(n) < 0.6, 0.1, -1.0),   # positive on 60% of rows despite negative mean
    "fair": rng.normal(0.0, 1.0, n),                      # symmetric around zero (no sign edge)
}).write_parquet("signs.parquet")
```

</details>

```python
import math

import polars as pl
from rheon import polars as rp

# 1 to 3. Run sequential sign tests on both columns.
sign = rp.spec.seqtest("sign", targets=["skewed", "fair"])
out = pl.scan_parquet("signs.parquet").rheon.fit_predict([sign]).collect().unnest("sign").with_row_index("row")


def first(rows):
    return f"at row {rows[0]}" if len(rows) else "never"


for col in ("skewed", "fair"):
    # 4 and 5. Find the first row crossing the 5% one-sided (ln 20) and two-sided (average wealth >= 20) thresholds.
    two_sided = (pl.col(f"log_e_pos_{col}").exp() + pl.col(f"log_e_neg_{col}").exp()) / 2
    one = out.filter(pl.col(f"log_e_pos_{col}") >= math.log(20))["row"]
    two = out.filter(two_sided >= 20)["row"]
    print(f"{col}: mean {out[col].mean():+.2f}; positive at the 5% level {first(one)}, two-sided {first(two)}")
```

```text
skewed: mean -0.34; positive at the 5% level at row 275, two-sided at row 288
fair: mean -0.01; positive at the 5% level never, two-sided never
```

The two-sided test crosses `20` slightly after the one-sided test (`288` vs. `275`) because the losing side stays near or below `1`, requiring the winning side's wealth to approach `40` before the average hits `20`.

## Test each group

Add `group=` when testing independent series—such as individual equities keyed by `stock_id`—in one pass.

1. **Pass `group=` to `seqtest`** so each group maintains its own independent e-process.
2. **Filter rows satisfying `log_e_pos_<t> ≥ ln 20`** to locate every crossing at the per-group `5%` level.
3. **Extract each group's first crossing** with `group_by(..., maintain_order=True).first()`.

Each group is tested at `5%` individually. To control family-wise error at `5%` across `k` groups simultaneously, apply the Bonferroni cutoff `ln(20 k)`.

Using `lf` over `df` from [Example data](../EXAMPLE-DATA.md):

```python
import math

signs = lf.rheon.fit_predict([rp.spec.seqtest("signs", targets=["y"], group="stock_id")]).collect().unnest("signs")   # 1. independent test per stock
rejected = (signs.filter(pl.col("log_e_pos_y") >= math.log(20))         # 2. rows crossing the 5% threshold
            .group_by("stock_id", maintain_order=True).first())         # 3. earliest crossing per stock
print(f"stocks whose y tends positive at the 5% level: {rejected.height} of {signs['stock_id'].n_unique()}")
```

```text
stocks whose y tends positive at the 5% level: 2 of 4
```

## Key parameters

Configure single-column sign tests, live two-spec comparisons, grouping, and trial counters with these `seqtest` parameters:

| parameter | default | effect |
|---|---|---|
| `targets` | required | Columns whose row-by-row sign is tested (or residual targets shared by `a` and `b`); null entries skip that trial. |
| `a` / `b` | `None` | Names of two peer specs in the same bank to compare live via `\|resid_b\| - \|resid_a\|` (`a_suffix` / `b_suffix` select grid points). |
| `group` | `None` | Run an independent e-process per group; apply the Bonferroni cutoff `ln(20 k)` to control family-wise error across `k` groups. |
| `min_weight` | `0.0` | Minimum non-null trial count before emitting log-evidence fields. |
| `emit_target_weight` | `False` | Add per-target trial counts `weight_sum_<t>` alongside `log_e_pos_<t>` and `log_e_neg_<t>`. |

## Check that it worked

Run `seqtest` alongside a simulated zero-edge column like `fair`: its log-wealth should stay below `ln 20` on at least 95% of streams regardless of stopping time.

| what you see | what it means | what to do |
|---|---|---|
| test rejects positive on a column with a negative mean | `seqtest` inspects signs alone, ignoring magnitude | pass the exact quantity whose sign answers your question (or test signed loss differences) |
| log-evidence stays at `0` on the opening rows | each bettor wagers zero until empirical counts favor its side | continue streaming; stakes begin once one sign leads |
| `ValueError` naming `weight`, `half_life`, or `lam` | `seqtest` treats each non-null observation as one unweighted trial | omit those parameters, and null a target entry to skip a row |
| `ValueError` when comparing specs (`a=`, `b=`) on a formula target | a formula target emits no residual on prediction rows until its look-ahead window closes, leaving zero trials | materialize the target column with `rp.stream.with_windows` and compare on that column |

When effect magnitudes matter or you want a live loss comparison between two models, use `seqtest(a=..., b=...)` or `rp.eval.compare_specs` in [Compare two models](compare-two-models.md). To detect an abrupt regime or correlation break instead, switch to `bocpd` or `corrchange` in [Detect a break](detect-a-break.md).

## Next steps

Extend this workflow with these related guides and references:

- [Compare two models](compare-two-models.md#read-the-comparison-on-every-row) — run live head-to-head sequential tests between two specs with `seqtest(a=..., b=...)`.
- [`seqtest` reference](../models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) — betting martingale construction, Ville's inequality, and conditional null guarantees.
- [Output fields for `seqtest`](../OUTPUTS.md#seqtest) — exact field types and null rules for `log_e_pos_<t>` and `log_e_neg_<t>`.
- [`rp.eval.seqtest`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.seqtest) API reference — run the same sequential sign test on an in-memory frame without a bank.
