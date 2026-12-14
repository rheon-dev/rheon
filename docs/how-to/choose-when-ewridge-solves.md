<!-- kind: how-to -->
# Choose when `ewridge` solves

Control how often `ewridge` recomputes its coefficients with `solve_every` and `max_rows_between_solves`, balancing prediction freshness against runtime.

## Prerequisites

Prepare the following before configuring the solve schedule:

- rheon, Polars, and NumPy installed (each script writes its own synthetic Parquet file).
- An `ewridge` [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) with a [clock](../GLOSSARY.md#time) and finite half-life, or with `half_life=float("inf")` or `lam`.
- Familiarity with how a [solve](../GLOSSARY.md#fitting-a-model) works: `ewridge` folds every row into its [Gram](../GLOSSARY.md#fitting-a-model) (running means and co-moments) and solves for coefficients on a schedule. **Every prediction uses the most recently solved coefficients,** so sparser solves run faster while lagging recent changes.

See [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) (*The solve schedule* in Notes) for the exact edge-case rules for `solve_every` and `max_rows_between_solves`.

## Choose a schedule under a finite half-life

**By default under a finite half-life, `ewridge` solves whenever newly learned weight reaches `ln 2 / 50` (about 1.4%) of the fit's total weight.** Near steady state, that fires roughly once every `half_life/50` clock units. It triggers more often during warm-up and right after a clock gap, when coefficients move fastest.

| goal | setting |
|---|---|
| current coefficients on every row | `max_rows_between_solves=1`: every ready row predicts from all prior rows, while skipping solves below the readiness floor |
| solves spaced on the clock | `solve_every` in clock units (for example, `solve_every=100.0` on a clock in seconds) |
| one initial solve per target, then row-capped solves only | `solve_every=float("inf")` paired with `max_rows_between_solves` |
| a hard upper bound on row staleness under any schedule | `max_rows_between_solves`, capping rows between solves regardless of the clock |

**Setting a finite `solve_every` still solves by weight during the first period.** That first period ends once `solve_every` elapses from the group's first row or last [reset](../GLOSSARY.md#time), or once `max_rows_between_solves` weighted rows arrive. This avoids holding an early noisy fit across an entire first interval. Across five seeds of a five-feature stream at `half_life=1000`, `solve_every=500` with `min_weight=50` achieved `3.1e-6` MSE over the first 600 rows, versus `5.6e-4` when holding the initial fit. The same weight-driven first period applies under `half_life=float("inf")` and `lam`, where the default solves on every row.

**On wide regressions, set `solve_every=float("inf")` with a row cap to skip early weight-driven solves.** Each solve factors a matrix sized to the coefficient count. On 1,000 features over 20,000 rows (`min_weight=50`), `solve_every=1e9` with `max_rows_between_solves=1000` triggered 185 early solves in the first 1,000 rows and ran at 5,400 rows per second. Switching to `solve_every=float("inf")` solved only at rows 50, 1,050, and every 1,000 rows after, reaching 16,800 rows per second (measured 2026-11-08 on an M4 Pro, two threads, system load near 10).

**Both `solve_every=float("inf")` and any value at or above `1e18` never trigger clock solves and skip the first-period rule.** The model still folds every row into its Gram, solving only for each target's initial fit and whenever `max_rows_between_solves` comes due.

1. **Pick a schedule** from the schedule table.
2. **Run it alongside `max_rows_between_solves=1` in one model bank** over identical rows.
3. **Compare each spec's `pred_<target>` field** against the every-row baseline.
4. **Benchmark each schedule in its own model bank**, as shown in [Space the solves under `half_life=float("inf")` or `lam`](#space-the-solves-under-half_lifefloatinf-or-lam).

Compare four schedules at a 200-row half-life where `x0`'s slope jumps from `1` to `3` at row 10,000, using `coef_every=0` to count every solve where the slope changes:

<details>
<summary>Generate synthetic input data (<code>jump.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate y = slope * x0 - x1 + 0.5 * x2 + noise; x0's slope jumps from 1 to 3 at row 10,000.
rng = np.random.default_rng(7)
n = 20_000
x = rng.standard_normal((3, n))
slope = np.where(np.arange(n) < 10_000, 1.0, 3.0)
y = slope * x[0] - x[1] + 0.5 * x[2] + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x[0], "x1": x[1], "x2": x[2], "y": y}).write_parquet("jump.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Define one spec per solve schedule, writing coefficients on every row.
common = dict(targets=["y"], features=["x0", "x1", "x2"], clock="t", gap_cap=10.0, half_life=200.0, coef_every=0)
schedules = {
    "max_rows_between_solves=1": rp.spec.ewridge("every_row", max_rows_between_solves=1, **common),
    "the default, by weight": rp.spec.ewridge("by_weight", **common),
    "solve_every=100": rp.spec.ewridge("on_clock", solve_every=100.0, **common),
    "solve_every=inf, a row cap of 2,000": rp.spec.ewridge("capped", solve_every=float("inf"), max_rows_between_solves=2000, **common),
}
out = pl.scan_parquet("jump.parquet").rheon.fit_predict(list(schedules.values())).collect()

# Count solves, measure mean squared difference from every-row predictions, and check post-jump MSE.
current = out["every_row"].struct.field("pred_y")
print("the slope on x0 jumps from 1 to 3 at row 10,000; the noise's variance is 0.25")
for label, spec in schedules.items():
    # A change in the reported slope marks a solve.
    fields = out[spec["name"]].struct.unnest()
    slope0 = fields["coef"].list.get(1)
    solves = int((slope0.is_not_null() & (slope0 != slope0.shift(1)).fill_null(True)).sum())
    gap = float(((fields["pred_y"] - current) ** 2).mean())
    after = float(((fields["pred_y"] - out["y"]) ** 2)[10_000:10_200].mean())
    print(f"{label}: {solves} solves; gap from every row's fit {gap:.5f}; error over the 200 rows after the jump {after:.2f}")
```

```text
the slope on x0 jumps from 1 to 3 at row 10,000; the noise's variance is 0.25
max_rows_between_solves=1: 19996 solves; gap from every row's fit 0.00000; error over the 200 rows after the jump 2.52
the default, by weight: 4194 solves; gap from every row's fit 0.00003; error over the 200 rows after the jump 2.54
solve_every=100: 286 solves; gap from every row's fit 0.00185; error over the 200 rows after the jump 3.23
solve_every=inf, a row cap of 2,000: 10 solves; gap from every row's fit 0.53284; error over the 200 rows after the jump 3.88
```

The default weight schedule cuts solves by nearly 80% while keeping predictions within `0.00003` mean squared difference of solving every row. Solving every 100 rows (half a half-life) visibly lags the jump, and a 2,000-row cap leaves the fit frozen across ten half-lives.

## Space the solves under `half_life=float("inf")` or `lam`

With decay off (`half_life=float("inf")`) or configured via `lam`, **the default schedule solves on every row.**

1. **Set `solve_every` whenever per-row solves are unnecessary.** Coefficients stay within `solve_every` clock units of the latest row.
2. **Time the spaced spec against the default**, putting each in its own model bank over the same file.
3. **Verify coefficient accuracy** against the every-row fit or planted truth.

Benchmark both schedules on one thread across 200,000 rows and 20 features, then check maximum slope error:

```python
import time

# Generate 200,000 equally weighted rows across 20 features.
rng = np.random.default_rng(8)
n, k = 200_000, 20
x = rng.standard_normal((n, k))
beta = np.linspace(-1.0, 1.0, k)
frame = pl.DataFrame({f"x{j}": x[:, j] for j in range(k)}).with_columns(y=pl.Series(x @ beta + rng.standard_normal(n)))
frame.write_parquet("flat.parquet")
features = [f"x{j}" for j in range(k)]
# Benchmark default per-row solves against solving every 1,000 rows.
for label, extra in [("every row (the default under half_life=inf)", {}), ("solve_every=1000", {"solve_every": 1000.0})]:
    spec = rp.spec.ewridge("flat", targets=["y"], features=features, half_life=float("inf"), **extra)
    bank = rp.ModelBank([spec], threads=1)
    # Fit lazily on one thread and compare recovered slopes to ground truth.
    start = time.perf_counter()
    bank.fit(pl.scan_parquet("flat.parquet"))
    took = time.perf_counter() - start
    coef = bank.coef().filter(pl.col("term") != "intercept")["coef"].to_numpy()
    print(f"time {label}: {took:.2f} s")
    print(f"{label}: largest slope error {np.abs(coef - beta).max():.3f}")
```

```text
time every row (the default under half_life=inf): 0.40 s
every row (the default under half_life=inf): largest slope error 0.006
time solve_every=1000: 0.06 s
solve_every=1000: largest slope error 0.006
```

## Keep the solves a group's warm-up skips

Short-lived groups whose weight never reaches the readiness floor can end with no `coef` rows at all. **Under a finite half-life, the default schedule skips solves whenever a group sits more than 1.4% below its readiness floor.** Even when `max_rows_between_solves` triggers, no solve runs while every prediction stays withheld. By contrast, an explicit `solve_every` runs every scheduled clock or row-cap solve because future weight growth before the next solve is unbounded. See *The solve schedule* in `rheon.spec.ewridge`'s Notes for the exact floor rules.

1. **Inspect `bank.coef()` for small groups.** A group that never reaches its readiness floor (such as two rows over two features) has no `coef` entry, and `bank.solve_failures()` counts only solves that ran.
2. **Force those solves with `min_weight=0` or `solve_every=0`.** Setting `min_weight=0` removes the weight floor (and stops withholding predictions on weight), while `solve_every=0` solves on every row via the clock schedule.

## Key parameters

Control solve cadence, staleness caps, wide-matrix batching, and coefficient output frequency with these `ewridge` parameters:

| parameter | default | effect |
|---|---|---|
| `solve_every` | `None` (weight schedule under finite `half_life`; every row under `inf`/`lam`) | Clock interval between solves; `0` solves every row, and `float("inf")` (or `>= 1e18`) disables clock and first-period weight solves. |
| `max_rows_between_solves` | `None` (off) | Hard upper bound on learned rows between solves regardless of the clock; `1` solves every ready row. |
| `min_weight` | model default (`0` under finite `half_life` with default `max_error_inflation`) | Readiness floor; under the default schedule, solves pause while a group sits more than 1.4% below its floor. Set `0` to force early solves. |
| `coef_every` | `None` (chunk ends) | Clock cadence for writing `coef` into output rows; `0` writes coefficients on every row so individual solves are directly visible. |
| `gram_block_rows` | `0` (off) | Buffer rows and update the `k × k` Gram via one matrix product on wide regressions; requires a spaced solve schedule. |

## Check the result

**Compare your chosen schedule against `max_rows_between_solves=1` in one model bank** and compute the mean squared difference between their `pred_<target>` fields. That gap measures staleness directly. Measure speedup separately by timing each schedule in its own bank, as in [Space the solves under `half_life=float("inf")` or `lam`](#space-the-solves-under-half_lifefloatinf-or-lam).

| what you see | what it means | what to do |
|---|---|---|
| large gap from the every-row fit, or sluggish tracking after a change | solves are too far apart for the half-life | lower `solve_every` or add `max_rows_between_solves` |
| slow runs under `half_life=float("inf")` or `lam` | the default solves on every row | set a finite `solve_every` |
| missing `coef` rows for groups with few observations | the group stayed below its readiness floor, so no solve ran | set `min_weight=0` or `solve_every=0` |

When you need exact per-row updates at `O(k²)` work instead of re-factoring a Gram on every row, switch to [`rls`](../models/regression.md#rls--recursive-least-squares), or accumulate block Grams offline in [Fit weekly Grams in one pass](fit-weekly-grams-in-one-pass.md) when streaming predictions are unnecessary.

## Next steps

Extend this workflow with these related guides and references:

- [`ewridge` reference](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) — full solve schedule edge rules, Gram updates, and complexity bounds.
- [Fit hundreds of features](fit-hundreds-of-features.md) — pair spaced solves with `gram_block_rows` and `gram_threads` on wide regressions.
- [Decide when a model is ready](decide-when-a-model-is-ready.md) — tune `min_weight`, `min_settled_frac`, and `max_error_inflation` floors.
- [Where the time and memory go](../explanation/where-the-time-and-memory-go.md) — compare Gram accumulation work against per-solve factoring work.
