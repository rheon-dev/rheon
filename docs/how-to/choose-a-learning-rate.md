<!-- kind: how-to -->
# Choose a learning rate

Tune step sizes for per-row online models (`sgd`, `ftrl`, and `pa`) to balance adaptation speed against steady-state variance. Set `sgd`'s `learning_rate`, `ftrl`'s `alpha`, and `pa`'s `mode` and `c`, and see when `average`, `schedule="optimal"`, and `invariant` reduce sensitivity to the learning rate.

## Prerequisites

Prepare the following before tuning per-row step sizes:

- rheon installed with Polars, plus NumPy for the synthetic Parquet examples.
- The parameter definitions in [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd), [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl), and [`rheon.spec.pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa), and the update equations in MODELS.md for [`sgd`](../models/regression.md#sgd--stochastic-gradient-descent), [`ftrl`](../models/regression.md#ftrl--online-logistic-regression), and [`pa`](../models/regression.md#pa--passive-aggressive-regression).

## Choose `sgd`'s learning rate

**Under a finite `half_life`, leaving `schedule` and `learning_rate` unset matches `sgd`'s step size to the half-life automatically (`schedule="inv_scaling"`, `power=1.0`, `learning_rate=1.0`), remembering roughly `1 / (1 − f)` rows.** Without decay (`half_life=float("inf")`), or whenever you pass an explicit `learning_rate` without `schedule`, `sgd` uses `schedule="constant"` (default `learning_rate=0.01`), where each constant step remembers roughly `1 / (learning_rate · E[z²])` rows regardless of clock spacing. Here `z` is the feature vector entering each step and `f = 0.5 ** (1 / half_life)`.

1. **Leave `schedule` and `learning_rate` unset on decaying streams when you want memory tied to `half_life`.** The default step gain `1 / (1 + f · W)` starts near `1` on row 1 and levels off at `1 − f` in steady state, matching exponentially weighted least squares without a separate rate to tune.
2. **Pass an explicit `learning_rate` to fix a constant memory in rows.** With `standardize` enabled (the default), features have unit variance (`E[z²]` near `1`), so a constant step remembers roughly `1 / learning_rate` rows (`100` rows at `0.01`).
3. **Set `half_life` for the auxiliary state even under constant rates.** `half_life` decays [`weight_sum`](../GLOSSARY.md#warm-up-and-readiness), the feature scaler, the effective step count of `"inv_scaling"`, and (under `schedule="adagrad"`) the running squared gradients so step sizes open back up after long gaps.

Plant a slope jump from `1` to `3` and count how many rows each rate needs to cover 63% (`1 − 1/e`) of the jump beside `1 / learning_rate`:

<details>
<summary>Generate synthetic input data (<code>jump.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate y = slope * x + noise where the slope jumps from 1 to 3 at row 3,000.
rng = np.random.default_rng(3)
n = 6_000
x, e = rng.standard_normal((2, n))
slope = np.where(np.arange(n) < 3_000, 1.0, 3.0)
pl.DataFrame({"x": x, "y": slope * x + 0.3 * e}).write_parquet("jump.parquet")
```

</details>

```python
import math

import numpy as np
import polars as pl

from rheon import polars as rp

# Compare three constant learning rates, emitting coefficients on every row.
rates = [0.003, 0.01, 0.03]
specs = [rp.spec.sgd(f"lr_{r:g}", targets=["y"], features=["x"], half_life=float("inf"),
                     learning_rate=r, coef_every=0) for r in rates]
out = pl.scan_parquet("jump.parquet").rheon.fit_predict(specs).collect()

# Count rows after the jump until each fitted slope covers 1 - 1/e (63%) of the shift.
for r in rates:
    path = out[f"lr_{r:g}"].struct.field("coef").list.get(1).to_numpy()[3_000:]
    rows = int(np.argmax(path >= 1.0 + 2.0 * (1 - math.exp(-1))))
    print(f"learning_rate {r:<5g}: {rows:>3} rows to cover 63% of the jump (1 / learning_rate = {1 / r:.0f})")
```

```text
learning_rate 0.003: 324 rows to cover 63% of the jump (1 / learning_rate = 333)
learning_rate 0.01 :  82 rows to cover 63% of the jump (1 / learning_rate = 100)
learning_rate 0.03 :  28 rows to cover 63% of the jump (1 / learning_rate = 33)
```

Every rate closes 63% of the jump in roughly `1 / learning_rate` rows. Larger rates adapt faster after breaks while absorbing more per-row noise during quiet periods.

### Search the rate from the stream's own errors

Because every prediction happens strictly before learning its row, out-of-sample errors rank learning rates fairly in a single pass.

1. **Bind shared spec parameters with `functools.partial`.**
2. **Pass the query, builder, and `param_grid` of learning rates to `rp.eval.grid_search`.** All specs run together in one model bank over one pass of the Parquet file.
3. **Select the rank-1 rate** from `table.filter(kind="candidate")` where `rank == 1`.
4. **Report the out-of-sample choice error** from `table.filter(kind="choice")`, since every choice stretch is evaluated on future rows.

Search six `learning_rate` values on a slowly wandering slope:

```python
import functools

import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = b * x0 + 0.5 * x1 + noise with b following a slow random walk.
rng = np.random.default_rng(10)
n = 30_000
x0, x1, e = rng.standard_normal((3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.01, n))
pl.DataFrame({"x0": x0, "x1": x1, "y": b * x0 + 0.5 * x1 + e}).write_parquet("slow.parquet")

# Search six learning rates in a single streaming pass.
sgd = functools.partial(rp.spec.sgd, targets=["y"], features=["x0", "x1"], half_life=1_000.0)
table = rp.eval.grid_search(pl.scan_parquet("slow.parquet"), sgd, {"learning_rate": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]})

for rate, mse, rank in table.filter(kind="candidate").select("learning_rate", "mse", "rank").iter_rows():
    print(f"learning_rate {rate:<6g} (about {1 / rate:>4.0f} rows): mse {mse:.4f}, rank {rank}")
print(f"chosen from earlier rows: mse {table.filter(kind='choice')['mse'].item():.4f}")
```

```text
learning_rate 0.0003 (about 3333 rows): mse 1.4051, rank 6
learning_rate 0.001  (about 1000 rows): mse 1.0749, rank 4
learning_rate 0.003  (about  333 rows): mse 1.0263, rank 2
learning_rate 0.01   (about  100 rows): mse 1.0262, rank 1
learning_rate 0.03   (about   33 rows): mse 1.0584, rank 3
learning_rate 0.1    (about   10 rows): mse 1.2008, rank 5
chosen from earlier rows: mse 1.0262
```

A 100-row memory (`0.01`) wins here, closely matching the 100-row half-life (about 144 rows of weight) chosen on the same drift speed in [Choose a model's settings](../CALIBRATION.md#choose-a-half-life-with-rpevalgrid_search). Faster rates chase noise, while slower rates lag the random walk.

### Average the steps, and let the half-life set the memory

**Set `average=True` to predict from the exponentially weighted average of recent iterates rather than the raw latest step.** Both `sgd` and `pa` support Polyak-Ruppert averaging. Because the spec's `half_life` sets the averaging decay, sensitivity to `learning_rate` drops sharply. With `half_life=float("inf")`, this matches scikit-learn's `SGDRegressor(average=True)`.

1. **Enable `average=True` and set `half_life` to the desired tracking window.** Choose a short enough half-life to follow moving slopes.
2. **Pick a generous `learning_rate` (such as `0.1`).** Averaging smooths out the noise from larger per-row steps.
3. **Tune `half_life` instead of `learning_rate`** whenever you search settings.

Compare raw versus averaged `sgd` across six rates at `half_life=100.0` on `slow.parquet`:

```python
# Compare unaveraged vs. Polyak-Ruppert averaged SGD across six learning rates at half_life=100.
rates = {"learning_rate": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]}
for average in (False, True):
    sgd = functools.partial(rp.spec.sgd, targets=["y"], features=["x0", "x1"], half_life=100.0, average=average)
    table = rp.eval.grid_search(pl.scan_parquet("slow.parquet"), sgd, rates)
    mse = " ".join(f"{m:.4f}" for m in table.filter(kind="candidate")["mse"])
    print(f"average={average!s:<5}: mse {mse}")
```

```text
average=False: mse 1.0762 1.0265 1.0260 1.0578 1.1987 1.6615
average=True : mse 1.0955 1.0375 1.0241 1.0229 1.0248 1.0281
```

Without averaging, `learning_rate=0.3` degrades MSE by over 60% (`1.6615`). With `average=True`, every rate from `0.01` to `0.3` stays within 1% of the optimum while improving the best MSE overall.

### Let the rate fall on a stream that holds still

**When true coefficients are stationary, use `schedule="optimal"` so the step size decays over time and error approaches the noise floor.** It implements Bottou's schedule `1 / (α·(t0 + t))` with `α = l1 + l2`, matching scikit-learn's `SGDRegressor(learning_rate="optimal")`. Because the penalty determines the schedule, `sgd` refuses an explicit `learning_rate` alongside it. Adding `l1` drives irrelevant slopes to zero like an elastic net.

1. **Set `schedule="optimal"` with positive regularization (`l1`, `l2`, or both so `α > 0`)** and omit `learning_rate`.
2. **Size `α` so the schedule stabilizes promptly.** The step size drops below `0.26` (stable for five standardized features) only after roughly `1 / (α · 0.26)` rows: 385 rows at `α = 0.01`, versus 38,000 rows at scikit-learn's `1e-4` default. Earlier steps stay capped.
3. **Set `half_life=float("inf")`.** A shrinking rate stops tracking drifting parameters.

Fit six stationary features (only two active) under a constant rate and two Bottou penalties:

```python
# Simulate stationary y = x0 + 0.5 * x1 + unit noise with four pure-noise features (x2..x5).
rng = np.random.default_rng(11)
n = 30_000
X, e = rng.standard_normal((n, 6)), rng.standard_normal(n)
names = [f"x{j}" for j in range(6)]
pl.DataFrame({**dict(zip(names, X.T)), "y": X[:, 0] + 0.5 * X[:, 1] + e}).write_parquet("still.parquet")

# Compare default constant rate against Bottou's optimal schedule at l2=1e-4 and l1=1e-2.
common = dict(targets=["y"], features=names, half_life=float("inf"), coef_every=0)
specs = [
    rp.spec.sgd("constant", **common),
    rp.spec.sgd("optimal_l2_1e-4", schedule="optimal", l2=1e-4, **common),
    rp.spec.sgd("optimal_l1_1e-2", schedule="optimal", l1=1e-2, **common),
]
out = pl.scan_parquet("still.parquet").rheon.fit_predict(specs).collect()

# Evaluate tail MSE over the final 10,000 rows and inspect recovered slopes.
for spec in specs:
    fit = out[spec["name"]].struct
    mse = (fit.field("resid_y")[-10_000:] ** 2).mean()
    slopes = ", ".join(f"{c:.2f}" for c in fit.field("coef")[-1][1:])
    print(f"{spec['name']:>15}: mse {mse:.4f} (noise 1); slopes {slopes}")
```

```text
       constant: mse 1.0284 (noise 1); slopes 0.99, 0.47, -0.03, 0.02, 0.11, 0.09
optimal_l2_1e-4: mse 2.2390 (noise 1); slopes 0.83, -0.12, 0.60, 0.09, -0.51, 0.12
optimal_l1_1e-2: mse 0.9964 (noise 1); slopes 0.96, 0.49, 0.00, 0.00, 0.00, 0.00
```

At `α = 0.01`, the decaying rate hits the unit noise floor and `l1` zeroes all four noise slopes cleanly. At `α = 1e-4`, steps remain capped even after 30,000 rows, doubling MSE.

### Take a heavy row's step in one piece

**When rows carry wide weights, set `invariant=True` so heavy rows apply the exact limit of many small steps instead of overshooting.** This uses Karampatziakis and Langford's importance-invariant step `-expm1(-η·w·‖z‖²) / ‖z‖²` along the residual (matching Vowpal Wabbit's `--invariant`). It works with the default squared loss and every schedule except `"adagrad"`.

1. **Pass your `weight` column alongside `invariant=True`.**
2. **Choose `learning_rate` as usual.** Invariant scaling prevents overshoot on heavy rows while keeping unit-weight memory intact.

Compare plain versus invariant steps across three rates on log-normal weights (mostly `0.05` to `20`):

```python
# Simulate y = 1 + 2 * x0 - x1 + noise (variance 0.09) with log-normal row weights.
rng = np.random.default_rng(21)
n = 20_000
x0, x1, e = rng.standard_normal((3, n))
w = rng.lognormal(0.0, 1.5, n)
pl.DataFrame({"x0": x0, "x1": x1, "w": w, "y": 1 + 2 * x0 - x1 + 0.3 * e}).write_parquet("weighted.parquet")

# Compare plain vs. importance-invariant steps at three learning rates.
common = dict(targets=["y"], features=["x0", "x1"], half_life=float("inf"), weight="w")
specs = [rp.spec.sgd(f"lr_{r:g}_{'invariant' if inv else 'plain'}", learning_rate=r, invariant=inv, **common)
         for r in (0.01, 0.1, 0.5) for inv in (False, True)]
out = pl.scan_parquet("weighted.parquet").rheon.fit_predict(specs).collect()

# Compare post-warm-up MSE (after row 1,000) against the 0.09 noise floor.
for spec in specs:
    mse = (out[spec["name"]].struct.field("resid_y")[1_000:] ** 2).mean()
    print(f"{spec['name']:>17}: mse {mse:.4f} (noise 0.09)")
```

```text
    lr_0.01_plain: mse 0.1029 (noise 0.09)
lr_0.01_invariant: mse 0.1057 (noise 0.09)
     lr_0.1_plain: mse 0.1026 (noise 0.09)
 lr_0.1_invariant: mse 0.0994 (noise 0.09)
     lr_0.5_plain: mse 0.1231 (noise 0.09)
 lr_0.5_invariant: mse 0.1131 (noise 0.09)
```

Importance-invariant steps cut error by 3% at `0.1` and by 8% at `0.5`, where the heaviest rows' plain steps overshoot. At `0.01` no step overshoots, and the invariant step's shorter heavy steps cost 3%.

## Choose `ftrl`'s `alpha`

`alpha` sets `ftrl`'s learning-rate scale (default `0.1`). For logistic loss, `alpha` is in log-odds units per standardized feature (or raw feature when `standardize=False`). For squared loss, `ftrl` scales each coordinate's adaptive denominator by the target's running spread `s_y`, making `alpha` dimensionless so rescaling `y` leaves learning speed unchanged.

**Under a finite half-life, `ftrl` closes on a break faster under squared loss as `s_y` expands to match the jump.** Each coordinate scales its gradient by the root of decayed squared gradients (which decay by `f²` each row so the root decays by `f` alongside `z`). Without target-spread scaling, a raw jump of `D` would move by roughly `alpha·√(2·(1 − f))` per row, where `f = 0.5 ** (1 / half_life)` at unit row spacing. With squared-loss `s_y` scaling, the step expands alongside the target's spread during the jump, closing in roughly `D / (s_y · alpha · √(2 · (1 − f)))` rows. Each coordinate's per-row step is also bounded by `max_step` (default `1.0`). See *Breaks* in [`ftrl`'s docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl) for benchmarks against decayed least squares.

1. **Start at the default `alpha=0.1`.** Under squared loss, `s_y` scaling adapts step sizes automatically to the target's scale.
2. **Decide how many rows you can afford to wait after a break.** Larger `alpha` closes on breaks faster, while steady-state coefficient jitter rises.
3. **Compare a few `alpha` values (`0.1`, `0.3`, `1.0`) on a planted break** and measure both recovery rows and stationary spread.

Higher `alpha` tracks breaks sooner while adding steady-state jitter.

Plant a level jump of `20` and compare actual rows to cover 90% of the jump against the unscaled pace `D / (alpha·√(2·(1 − f)))` and pre-jump steady-state spread (over 2,000 stationary rows):

```python
# Simulate y = level + x + noise where the level jumps from 0 to 20 at row 4,000.
rng = np.random.default_rng(4)
n = 8_000
x, e = rng.standard_normal((2, n))
level = np.where(np.arange(n) < 4_000, 0.0, 20.0)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": level + x + 0.3 * e}).write_parquet("level.parquet")

# Compare three FTRL alpha values under squared loss and a 200-row half-life.
alphas = [0.1, 0.3, 1.0]
specs = [rp.spec.ftrl(f"alpha_{a:g}", targets=["y"], features=["x"], loss="squared", clock="t", gap_cap=10.0,
                      half_life=200.0, alpha=a, coef_every=0) for a in alphas]
out = pl.scan_parquet("level.parquet").rheon.fit_predict(specs).collect()

# Measure rows to cover 90% of the jump vs. the unscaled pace formula, plus pre-jump intercept spread.
root = math.sqrt(2 * (1 - 0.5 ** (1 / 200)))           # sqrt(2 * (1 - f)), where f is one-row decay
for a in alphas:
    intercept = out[f"alpha_{a:g}"].struct.field("coef").list.get(0).to_numpy()
    rows = int(np.argmax(intercept[4_000:] >= 18.0))
    print(f"alpha {a:<3g}: {rows:>4} rows to cover 90% of the jump (D / (alpha·√(2·(1 − f))) = {20 / (a * root):.0f}), "
          f"steady-state spread {intercept[2_000:4_000].std():.3f}")
```

```text
alpha 0.1:  146 rows to cover 90% of the jump (D / (alpha·√(2·(1 − f))) = 2404), steady-state spread 0.042
alpha 0.3:   54 rows to cover 90% of the jump (D / (alpha·√(2·(1 − f))) = 801), steady-state spread 0.066
alpha 1  :   16 rows to cover 90% of the jump (D / (alpha·√(2·(1 − f))) = 240), steady-state spread 0.124
```

At `alpha=0.1`, target-spread scaling closes 90% of the jump in `146` rows (more than `15×` faster than the `2,404`-row unscaled pace), while keeping steady-state spread at `0.042`. Increasing `alpha` to `0.3` or `1.0` shortens recovery to `54` or `16` rows while increasing stationary spread to `0.066` or `0.124`. For tuning `ftrl`'s regularization terms alongside `alpha`, see [Choose `ftrl`'s penalties](choose-ftrl-penalties.md).

## Choose `pa`'s `mode`

On each row, `pa` takes the smallest step needed to bring its prediction within a margin of the target. `mode` controls outlier resistance, while `c` sets the step cap (`"pa1"`) or damping (`"pa2"`).

**Keep a capped or damped `mode` whenever outliers can occur:**

| `mode` | step behavior |
|---|---|
| `"pa"` | uncapped; one wild row can pull the entire fit |
| `"pa1"` (default) | caps step size at `c` |
| `"pa2"` | damps step size via `c` instead of hard-capping |

1. **Use the default `mode="pa1"` when wild targets can appear.** Its cap `c` bounds step size `τ` in target units divided by squared feature length `q`. With `standardize` enabled (the default), `q` is dimensionless, so `c=1` caps every step at one target unit per unit of `q`.
2. **Alternatively, use `mode="pa2"` with a small `c`.** Adding `1 / (2c)` to `q` yields `τ = loss / (q + 1/(2c))`, where `loss` is margin violation. Smaller `c` damps more strongly, though unlike `"pa1"` the step still grows linearly with extreme residuals.
3. **Reserve `mode="pa"` for clean streams without outliers.** It refuses `c`.

Inject a single 500-unit target spike at row 2,500 and check intercept displacement (planted `1`) plus MSE across the next 100 rows (noise variance `0.09`):

```python
# Simulate y = 1 + 2 * x0 - x1 + noise (variance 0.09) with one +500 outlier at row 2,500.
rng = np.random.default_rng(7)
n = 5_000
x0, x1, e = rng.standard_normal((3, n))
y = 1.0 + 2.0 * x0 - 1.0 * x1 + 0.3 * e
y[2_500] += 500.0
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("spike.parquet")

# Compare uncapped PA, default capped PA-I, and damped PA-II (c=1 and c=0.01).
common = dict(targets=["y"], features=["x0", "x1"], half_life=float("inf"), coef_every=0)
specs = [
    rp.spec.pa("pa", mode="pa", **common),             # uncapped
    rp.spec.pa("pa1", **common),                       # default: capped at c=1
    rp.spec.pa("pa2", mode="pa2", **common),           # damped by 1/(2c) at c=1
    rp.spec.pa("pa2_small", mode="pa2", c=0.01, **common),
]
out = pl.scan_parquet("spike.parquet").rheon.fit_predict(specs).collect()

# Inspect the intercept immediately around the outlier and MSE over the following 100 rows.
for s in ("pa", "pa1", "pa2", "pa2_small"):
    intercept = out[s].struct.field("coef").list.get(0)
    after = (out[s].struct.field("resid_y")[2_501:2_601] ** 2).mean()
    print(f"{s:>9}: intercept {intercept[2_499]:.2f} before the bad row, {intercept[2_500]:>6.2f} after it "
          f"(planted 1); mse over the next 100 rows {after:>7.2f} (noise 0.09)")
```

```text
       pa: intercept 1.09 before the bad row, 484.70 after it (planted 1); mse over the next 100 rows 6927.40 (noise 0.09)
      pa1: intercept 1.09 before the bad row,   2.09 after it (planted 1); mse over the next 100 rows    0.17 (noise 0.09)
      pa2: intercept 1.09 before the bad row, 326.66 after it (planted 1); mse over the next 100 rows 3129.07 (noise 0.09)
pa2_small: intercept 1.03 before the bad row,  10.80 after it (planted 1); mse over the next 100 rows   27.34 (noise 0.09)
```

Uncapped `"pa"` absorbs nearly the entire spike (`484.70`). Default `"pa1"` caps the displacement to `1` target unit (`2.09`), while `"pa2"` at `c=0.01` still jumps to `10.80` and recovers slowly because subsequent steps stay heavily damped.

## Key parameters

Control per-row step sizes, iterate averaging, weight scaling, and outlier caps across `sgd`, `ftrl`, and `pa` with these six parameters:

| parameter | default | effect |
|---|---|---|
| `learning_rate` (`sgd`) | `None` (`1.0` under decay; `0.01` otherwise) | Base gradient step scale; when both `schedule` and `learning_rate` are omitted under finite `half_life`, resolves to `1.0` with `schedule="inv_scaling"`, `power=1.0`; otherwise defaults to `0.01` (memory ~`1 / learning_rate` rows under `standardize=True` and `schedule="constant"`). |
| `schedule` (`sgd`) | `None` (`"inv_scaling"` under decay; `"constant"` otherwise) | Step schedule: `"constant"`, `"inv_scaling"` (`power=1.0` under the decay-matched default, `0.5` when set explicitly), `"adagrad"`, or Bottou's `"optimal"` (requires `l1 + l2 > 0` and omits `learning_rate`). |
| `average` (`sgd`, `pa`) | `False` | Serve an exponentially weighted Polyak-Ruppert average of iterates controlled by `half_life`, cutting step-size sensitivity. |
| `invariant` (`sgd`) | `False` | Apply importance-invariant steps on weighted squared-loss streams (refused with `"adagrad"`). |
| `alpha` (`ftrl`) | `0.1` | Per-coordinate learning-rate scale: dimensionless under squared loss (scaled by target spread `s_y`) and log-odds per standardized feature under logistic loss. |
| `max_step` (`ftrl`) | `1.0` | Per-row bound on each coordinate's weight update, matching `glm`. |
| `mode`, `c` (`pa`) | `"pa1"`, `1.0` | Step guard: `"pa1"` caps step size at `c`, `"pa2"` damps by `1 / (2c)`, and `"pa"` leaves steps uncapped (refuses `c`). |

## Check the result

**Inspect coefficient paths across known regime shifts with `coef_every=0`.** A rate that is too small lags changes for hundreds of rows. A rate that is too large jitters at steady state or jumps wildly on outliers.

**Rank step settings on shared out-of-sample rows via `rp.eval.grid_search`.** Pass one spec per value in a single bank, as [Search the rate from the stream's own errors](#search-the-rate-from-the-streams-own-errors) shows for `sgd`'s `learning_rate`. Use the same pattern to tune `pa`'s `c` and `ftrl`'s `alpha`.

| what you see | what it means | what to do |
|---|---|---|
| coefficients lag behind shifts for hundreds of rows | `learning_rate` or `alpha` is too small for the jump size | increase the step size, or search candidates with `rp.eval.grid_search` |
| steady-state MSE climbs at larger `learning_rate` values | per-row gradient noise dominates raw iterates | set `average=True` on `sgd` or `pa` and tune `half_life` instead |
| `schedule="optimal"` increases MSE on stationary data | `l1 + l2` is too small, leaving opening steps capped for thousands of rows | increase `l1` or `l2` (such as `1e-2`) so the decay stabilizes promptly |
| weighted rows cause MSE spikes on `sgd` | heavy row weights overshoot linear gradient steps | set `invariant=True` (squared loss, non-AdaGrad schedules) |
| a single target outlier wrecks `pa` predictions | `mode="pa"` is uncapped, or `"pa2"` still scales linearly with extreme residuals | keep the default `mode="pa1"` and tune `c` |

For closed-form updates with no learning rate to tune on narrow or medium feature sets, switch to [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) or [`glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) ([Choose a ridge and a half-life](choose-a-ridge-and-half-life.md)).

## Next steps

Extend this workflow with related guides and references:

- [Choose `ftrl`'s penalties](choose-ftrl-penalties.md) — balance `l1`, `l2`, and `beta` alongside `alpha` for sparse streams.
- [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md) — use closed-form ridge solves when `O(k)` gradient steps are unnecessary.
- [Choose among a grid online](choose-among-a-grid-online.md) — select or average competing step settings online row by row.
- [Regression models reference](../models/regression.md#sgd--stochastic-gradient-descent) — exact update equations for `sgd`, `ftrl`, and `pa`.
