<!-- kind: how-to -->
# Choose a Kalman filter's drift speed

Configure how fast each `kalman` coefficient drifts by tuning `coef_half_life` or `q` against out-of-sample errors or innovation log-likelihood. Smooth past coefficients with `smooth_lag`, let intermittent features revert with `revert_half_life`, and initialize from known fits with `coef_prior`. For count, binary, or positive targets needing an extended or unscented filter, see [Track a count's or a probability's drifting coefficients](filter-counts-or-probabilities-with-kalman.md).

## Prerequisites

Prepare the following before tuning a linear Kalman filter:

- rheon installed with Polars, plus NumPy for the synthetic Parquet examples.
- A [clock](../GLOSSARY.md#time) column paired with `gap_cap` (every script here uses a numeric clock `t` stepping by `1` per row).
- The parameter definitions in [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) and the update equations in [MODELS.md](../models/regression.md#kalman--random-walk-β-dynamic-linear-model).

## Give each coefficient its own drift speed

`coef_half_life` controls how rapidly each [coefficient](../GLOSSARY.md#fitting-a-model) may drift, expressed as a [half-life](../GLOSSARY.md#time) in clock units on features scaled by `standardize` (enabled by default). Short values adapt quickly to moving slopes, while long values average more observations for stable slopes.

**Pass a list to `coef_half_life` (intercept leading) to set a separate drift speed per coefficient.** Setting an entry to `inf` freezes that coefficient's drift so the filter treats it as constant and averages every row.

1. **Order one entry per coefficient, intercept leading.** When only `x0`'s slope moves, pass `coef_half_life=[float("inf"), 30.0, float("inf")]` (intercept, `x0`, then `x1`).
2. **Check that the features are uncorrelated before splitting their speeds.** If `x0` and `x1` are correlated, `x1`'s `se_coef` reads too small under this list, more so the stronger the correlation and the longer the stream. Compare with one finite half-life for both slopes before relying on it; the `coef_half_life` entry of [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) gives the sizes.
3. **Set `half_life` on the spec for noise and scaling.** In `kalman`, `half_life` decays the observation-noise estimate and feature standardization rather than coefficient drift.

## Choose the speeds from the stream's own errors

Every [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) prediction is strictly [out-of-sample](../GLOSSARY.md#fitting-a-model), computed before learning that row. Comparing out-of-sample errors ranks every drift speed fairly in one streaming pass.

1. **Create one spec per drift setting.** Because a list in `coef_half_life` assigns one speed per coefficient rather than building a [grid](../GLOSSARY.md#grids), each speed needs its own spec.
2. **Evaluate all specs together with `rp.eval.grid_search`.** It fits every spec in one bank, evaluates them on identical rows, and tests every out-of-sample choice on future stretches ([Choose a half-life with `rp.eval.grid_search`](../CALIBRATION.md#choose-a-half-life-with-rpevalgrid_search)).
3. **Deploy the rank-1 spec** (`table.filter(kind="candidate", rank=1)["spec"]`) on new data, and report the `choice` row's error because the rows evaluating the choice were held out from picking it.

Simulate a wandering slope on `x0`, a constant slope on `x1`, and unit-variance noise (`1.00` theoretical floor, though finite samples can land slightly under it):

<details>
<summary>Generate synthetic input data (<code>drift.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate y = 2 + b * x0 + 0.5 * x1 + noise (variance 1), with b following a random walk.
rng = np.random.default_rng(5)
n = 20_000
x0, x1, e = rng.standard_normal((3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.02, n))
y = 2.0 + b * x0 + 0.5 * x1 + e
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": y}).write_parquet("drift.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Compare four shared drift speeds against two specs that let only x0's slope drift.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=500.0)
inf = float("inf")
specs = [rp.spec.kalman(f"all_{h:g}", coef_half_life=h, **common) for h in (10.0, 30.0, 100.0, 300.0)]
specs += [rp.spec.kalman(f"x0_only_{h:g}", coef_half_life=[inf, h, inf], **common) for h in (30.0, 100.0)]
table = rp.eval.grid_search(pl.scan_parquet("drift.parquet"), specs)

# Print each spec's out-of-sample MSE and rank alongside the unit noise floor.
for spec, mse, rank in table.filter(kind="candidate").select("spec", "mse", "rank").iter_rows():
    print(f"{spec:>11}: mse {mse:.4f}, rank {rank}")
print(f"chosen from earlier rows: mse {table.filter(kind='choice')['mse'].item():.4f} (the noise alone: 1.00)")
```

```text
     all_10: mse 1.0884, rank 6
     all_30: mse 1.0199, rank 4
    all_100: mse 1.0131, rank 3
    all_300: mse 1.0589, rank 5
 x0_only_30: mse 0.9968, rank 1
x0_only_100: mse 1.0063, rank 2
chosen from earlier rows: mse 0.9968 (the noise alone: 1.00)
```

Allowing only `x0`'s slope to drift hits the `1.00` noise floor because adding drift to constant coefficients injects estimation noise. To search a single scalar speed shared across every coefficient, pass a builder with `param_grid` ([Choose a setting that takes no list](../CALIBRATION.md#choose-a-setting-that-takes-no-list)).

### Score the speeds by their log-likelihood

**To evaluate predictive spread alongside point accuracy, enable `emit_loglik=True` and pass `scoring="loglik"`.** Each row's `loglik_<t>` records the out-of-sample Gaussian innovation log-density. Excessive drift inflates variance while sluggish drift misses the mean, penalizing both extremes.

1. **Enable `emit_loglik=True` on every spec** (supported on the default linear Gaussian filter).
2. **Run `rp.eval.grid_search(..., scoring="loglik")`,** where the highest mean `loglik` per row ranks 1.

Rank four `x0` drift speeds on `drift.parquet` by innovation log-likelihood:

```python
# Compare four drift speeds on x0 using out-of-sample Gaussian innovation log-likelihood.
scored = dict(common, emit_loglik=True)
speeds = [rp.spec.kalman(f"x0_only_{h:g}", coef_half_life=[inf, h, inf], **scored) for h in (3.0, 30.0, 300.0, 3_000.0)]
table = rp.eval.grid_search(pl.scan_parquet("drift.parquet"), speeds, scoring="loglik")
for spec, loglik, rank in table.filter(kind="candidate").select("spec", "loglik", "rank").iter_rows():
    print(f"{spec:>12}: loglik {loglik:.4f} a row, rank {rank}")
```

```text
   x0_only_3: loglik -1.4667 a row, rank 3
  x0_only_30: loglik -1.4174 a row, rank 1
 x0_only_300: loglik -1.4465 a row, rank 2
x0_only_3000: loglik -1.6432 a row, rank 4
```

Log-likelihood selects the same rank-1 speed (`30`) as squared error.

## Read the coefficients again with later rows

While the filter's `coef` uses only past rows up to each timestamp, historical analysis can incorporate look-ahead observations. Setting `smooth_lag=L` runs a fixed-lag Rauch-Tung-Striebel smoother beside the filter. Once `L` subsequent target observations arrive, the smoother emits the revised coefficient estimate for the row `L` observations back while leaving every filter prediction identical to the bit. Under `embargo` or a formula target, one arriving row can release multiple held rows, so smoothed fields become parallel lists (`null` when nothing releases). `smooth_lag` is refused under `covariance_form="square_root"`.

1. **Set `smooth_lag=L`** to the number of subsequent target observations to incorporate.
2. **Read `smoothed_coef` beside `smoothed_for_<t>`**, which gives the clock value of the smoothed row.
3. **Call `bank.smoothed_tail(spec)` after the stream ends** to retrieve the final `L` observations still waiting in the smoother buffer.

On an irregular clock, pass `smooth_span=D` instead of `smooth_lag` to count hindsight in clock units. Each observation uses every row learned before the clock moves `D` past it. The smoother writes each completed estimate on the first positive-weight row at least `D` later, before learning that row. Because a row ending a long gap can close several observations while a dense stretch closes none, `smooth_span` emits per-target list fields (`smoothed_coef_<t>`, `smoothed_se_coef_<t>` when `emit_smoothed_se=True`, and `smoothed_for_<t>`). Call `.list.last()` when you want one element per row.

The smoother ring buffers observations from the last `D` clock units and enforces `max_state_bytes` as rows arrive, warning past half the cap and refusing the call past the cap. One observation of a target with 3 coefficients uses about 345 bytes, so the default 256 KiB cap holds about 750 observations per span. Under `coef_half_life`, information decays by `2 ** (-g / coef_half_life)` across a gap `g` regardless of step splitting. A later row's correction across span `D` therefore shrinks roughly as `2 ** (-D / coef_half_life)` until silence hits `p0`, so a few half-lives capture most of the gain. Under explicit `q`, process variance grows linearly as `q · g` across gap `g` (or follows the exact Ornstein–Uhlenbeck variance under finite `revert_half_life`), so smoother reach also depends on elapsed clock time.

Compare filtered versus 50-step smoothed `x0` slopes on `drift.parquet` against the planted trajectory:

```python
# Attach a 50-observation fixed-lag smoother to the x0-only filter.
smoothed = rp.spec.kalman("smoothed", coef_half_life=[inf, 30.0, inf], smooth_lag=50,
                          coef_every=0, **common)                    # emit filtered coef on every row
bank = rp.ModelBank([smoothed])
out = bank.fit_predict(pl.read_parquet("drift.parquet")).select("t", pl.col("smoothed").struct.unnest())

# Align filtered slopes, smoothed slopes, and planted truth by clock t.
filtered = out.select(t="t", filtered=pl.col("coef").list.get(1))
later = out.select(t="smoothed_for_y", smoothed=pl.col("smoothed_coef").list.get(1)).drop_nulls()
truth = pl.DataFrame({"t": np.arange(len(b), dtype=float), "truth": b})          # planted slope path
both = filtered.join(later, on="t").join(truth, on="t")
for col in ("filtered", "smoothed"):
    print(f"{col}: mean |slope - truth| {both.select((pl.col(col) - pl.col('truth')).abs().mean()).item():.4f}")
print(f"the last observations, which no later row smoothed: {bank.smoothed_tail('smoothed').height} rows of smoothed_tail")
```

```text
filtered: mean |slope - truth| 0.1051
smoothed: mean |slope - truth| 0.0799
the last observations, which no later row smoothed: 50 rows of smoothed_tail
```

Incorporating 50 future observations cuts mean absolute slope error by nearly a quarter (`0.1051` to `0.0799`).

## Forget a feature that is active only now and then

**Assign a finite `revert_half_life` to any coefficient whose feature fires only in bursts.** Between active rows, an AR(1) prior pulls that coefficient exponentially toward zero instead of carrying stale slopes across quiet stretches or null targets. Leave persistently active features at `inf`, because reversion pulls a permanent slope slightly toward zero.

**Under `standardize` (enabled by default), reversion acts in standardized coordinates.** Slopes pull toward zero effect and the intercept pulls toward a zero target mean, so keep the intercept at `inf` (such as `[float("inf"), 50.0, 50.0]`) unless your target is zero-mean.

1. **Pass a list to `revert_half_life`, intercept leading.** Keep the intercept at `inf` and assign a finite clock-unit reversion half-life to intermittent slopes (for example, `[float("inf"), 200.0]`).
2. **Fit both specs over the stream** via `pl.scan_parquet(...).rheon.fit_predict(specs)` so the reverting slope decays back toward zero between bursts.

In this simulation, `x` turns on for 100 rows out of every 1,000, drawing an independent slope of `+2` or `−2` per burst:

```python
# Simulate bursts where x is active for 100 of every 1,000 rows with random slope +2 or -2.
rng = np.random.default_rng(11)
n = 19_100                                         # ends right at the close of a burst
t = np.arange(n)
burst = (t % 1_000) < 100
slopes = rng.choice([-2.0, 2.0], n // 1_000 + 1)
x = np.where(burst, rng.standard_normal(n), 0.0)
y = 1.0 + np.where(burst, slopes[t // 1_000], 0.0) * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": t.astype(float), "x": x, "y": y}).write_parquet("bursts.parquet")

# Compare a random-walk slope against a slope reverting with a 200-unit half-life.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=500.0,
              coef_half_life=[inf, 20.0], coef_every=0)
specs = [
    rp.spec.kalman("walk", **common),
    rp.spec.kalman("revert", revert_half_life=[inf, 200.0], **common),   # keep intercept non-reverting
]
out = pl.scan_parquet("bursts.parquet").rheon.fit_predict(specs).collect()

# Measure average |slope| entering each burst and at the end of each burst.
for name in ("walk", "revert"):
    slope = out[name].struct.field("coef").list.get(1)
    carried = np.mean([abs(slope[b * 1_000 - 1]) for b in range(1, 20)])
    reached = np.mean([abs(slope[b * 1_000 + 99]) for b in range(19)])
    print(f"{name:>6}: carried into a burst {carried:.2f}, at a burst's end {reached:.2f} (planted 2)")
```

```text
  walk: carried into a burst 2.04, at a burst's end 2.00 (planted 2)
revert: carried into a burst 0.65, at a burst's end 1.83 (planted 2)
```

The random-walk filter drags the previous burst's slope (`2.04`) into the next burst, risking the wrong sign. Reversion pulls it back to `0.65` before each burst and still reaches `1.83` (just shy of the planted `2` from the steady pull toward zero).

## Let a prediction far past the data return to the target's level

**To let distant future predictions revert toward the target's baseline, keep the intercept's `revert_half_life` at `inf` and set `gap_cap` to several slope reversion half-lives.** During `predict`, each slope shrinks by `2^(−d/κ)`, where `d` is elapsed clock time since the last learned row (capped at `gap_cap`) and `κ` is its `revert_half_life`. Every slope therefore retains at least `2^(−gap_cap/κ)` of its value.

Under `standardize`, reversion shrinks standardized slopes so far-ahead predictions converge to the target's mean at average feature values. That level equals `bank.coef()`'s unstandardized intercept only when features average `0`.

To emit multi-horizon predictions directly on every streaming row (`forecast_h<Δ>_<t>`, integral `forecast_sum_h<Δ>_<t>`, and variance `forecast_var_h<Δ>_<t>`), pass `forecast_spans` to `kalman` (see [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) and [Forecast several spans ahead](choose-holts-smoothing.md#forecast-several-spans-ahead)).

1. **Set a finite `revert_half_life` on the slopes and `inf` on the intercept**, as in [Forget a feature that is active only now and then](#forget-a-feature-that-is-active-only-now-and-then).
2. **Size `gap_cap` to several slope reversion half-lives.** At `κ = 200`, `gap_cap = 1000` leaves `2^(−5)` (about 3%) of each slope. Because `gap_cap` caps every clock step during learning, increasing it changes the fit whenever the stream has real gaps wider than your old cap.
3. **Predict future timestamps with `bank.predict`.** It leaves state untouched while projecting every coefficient across elapsed time up to `gap_cap`.

Fit `bursts.parquet` under `gap_cap=10` and `gap_cap=1000`, then predict 1,000 clock units ahead at `x = 0` and `x = 1`. Because the stream steps by `1` per row, `gap_cap` leaves learning unchanged:

```python
# Fit the reverting filter under a short (10) and long (1,000) gap_cap.
banks = {}
for cap in (10.0, 1_000.0):
    spec = rp.spec.kalman("k", targets=["y"], features=["x"], clock="t", gap_cap=cap, half_life=500.0,
                          coef_half_life=[inf, 20.0], revert_half_life=[inf, 200.0])
    banks[cap] = rp.ModelBank([spec])
    banks[cap].fit(pl.scan_parquet("bursts.parquet"))

# Predict 1,000 clock units past the final row at x = 0 and x = 1 to measure the decayed slope.
ahead = pl.DataFrame({"t": [n - 1 + 1_000.0] * 2, "x": [0.0, 1.0]})
for cap, bank in banks.items():
    pred = bank.predict(ahead)["k"].struct.field("pred_y")
    intercept, slope = bank.coef()["coef"]
    print(f"gap_cap {cap:>6g}: slope read {pred[1] - pred[0]:.4f}, "
          f"2^(-gap_cap/200) x {slope:.4f} = {2 ** (-cap / 200) * slope:.4f}; "
          f"prediction at x = 1 {pred[1]:.3f}, intercept {intercept:.3f}")
```

```text
gap_cap     10: slope read 1.7499, 2^(-gap_cap/200) x 1.8117 = 1.7499; prediction at x = 1 2.766, intercept 1.014
gap_cap   1000: slope read 0.0566, 2^(-gap_cap/200) x 1.8117 = 0.0566; prediction at x = 1 1.120, intercept 1.014
```

With `gap_cap=10`, the slope stays nearly unchanged (`1.7499`) even 1,000 units ahead. With `gap_cap=1000`, it decays to 3% (`0.0566`), pulling the prediction at `x = 1` back toward the intercept (`1.014`).

## Set the process noise outright

**Pass `q=` instead of `coef_half_life` to specify process-noise variance directly.** On every row separated by `D` clock units, each entry `q_i` adds `q_i·D` to coefficient `i`'s variance (or the exact Ornstein–Uhlenbeck variance `q_i·(1 − 2^(−2D/κ_i)) / (1 − 2^(−2/κ_i))` when `revert_half_life = κ_i` is finite). Its units are squared coefficient units per clock unit (under `standardize`, target units per feature standard deviation). Because the filter compares `q` against the estimated observation variance, this is the one setting where estimated noise affects Kalman gains.

1. **Provide one finite non-negative value in `q` per coefficient, intercept leading.** Setting `0` holds a coefficient constant.
2. **Omit `coef_half_life`.** `kalman` requires either `q` or `coef_half_life`, never both.

Test three `q` values on `drift.parquet`, where `x0`'s slope takes random-walk steps of standard deviation `0.02` (variance `0.0004` per row against unit noise):

```python
# Allow only x0's slope to drift and test three explicit process-noise variances.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=500.0)
specs = [rp.spec.kalman(f"q_{q:g}", q=[0.0, q, 0.0], **common) for q in (4e-5, 4e-4, 4e-3)]
table = rp.eval.grid_search(pl.scan_parquet("drift.parquet"), specs)
for spec, mse, rank in table.filter(kind="candidate").select("spec", "mse", "rank").iter_rows():
    print(f"{spec:>8}: mse {mse:.4f}, rank {rank}")
```

```text
 q_4e-05: mse 1.0084, rank 2
q_0.0004: mse 0.9962, rank 1
 q_0.004: mse 1.0131, rank 3
```

The planted process variance (`0.0004` per clock unit) ranks first, matching the scale-free discount filter at `coef_half_life=30` (`0.9968`) closely.

## Start the coefficients from a prior

**Initialize `kalman` from known coefficients (such as yesterday's fit) with `coef_prior` and control prior confidence with `p0`.** Pass one list per target (intercept leading) in the features' original units. Even under `standardize`, `coef_prior` acts exactly in your original units without coordinate distortion, while `revert_half_life` continues reverting toward `0`. On the default linear filter without `obs_var`, the intercept prior is diffuse and initialized directly by the first target observation. `p0` sets each slope's starting variance as a multiple of observation noise (`1` by default). Without `coef_prior`, slopes start at `0`.

1. **Set `coef_prior=[[intercept, slope_1, ...]]`** with one finite list per target.
2. **Choose `p0` below `1` (such as `0.01`) for a high-confidence prior**, or above `1` for a diffuse prior.
3. **Add `covariance_form="square_root"` when `p0` is `1e8` or larger.** The default covariance form loses half its precision at large `p0` and warns above `7e7`. The square-root form preserves precision with extra per-row arithmetic.

Run 300 fresh rows with `no_prior`, a tight prior (`p0=0.01`), and a very diffuse prior (`p0=1e9`, square-root form):

```python
# Generate 300 rows with planted coefficients [2, 1, 0.5] and unit noise.
rng = np.random.default_rng(6)
x0, x1, e = rng.standard_normal((3, 300))
pl.DataFrame({"t": np.arange(300, dtype=float), "x0": x0, "x1": x1, "y": 2.0 + x0 + 0.5 * x1 + e}).write_parquet("new.parquet")

# 1 to 3. Compare no prior, a tight prior (p0=0.01), and a diffuse square-root prior (p0=1e9).
start = dict(common, coef_half_life=[inf, 30.0, inf])
known = [[2.0, 1.0, 0.5]]
specs = [
    rp.spec.kalman("no_prior", **start),
    rp.spec.kalman("trusted", coef_prior=known, p0=0.01, **start),
    rp.spec.kalman("barely_trusted", coef_prior=known, p0=1e9, covariance_form="square_root", **start),
]
out = pl.scan_parquet("new.parquet").rheon.fit_predict(specs).collect()

# Compare MSE over the first 50 predictions and the remaining rows against unit noise.
for spec in specs:
    resid = out[spec["name"]].struct.field("resid_y").drop_nulls()
    print(f"{spec['name']:>14}: mse {(resid[:50] ** 2).mean():.3f} on the first 50, {(resid[50:] ** 2).mean():.3f} after (noise 1)")
```

```text
      no_prior: mse 0.896 on the first 50, 0.972 after (noise 1)
       trusted: mse 0.769 on the first 50, 0.967 after (noise 1)
barely_trusted: mse 0.889 on the first 50, 0.972 after (noise 1)
```

The tight prior (`0.769`) cuts early error sharply over the first 50 rows it serves, after which all three filters settle near `0.97` as data outweighs the prior. By default the noise gate withholds a filter's first rows until a fresh row's estimation error is expected under the noise, and it counts a prior for the rows it is worth. `no_prior` and `barely_trusted` are withheld for their first 8 rows, until more than `2k + 1 = 7` rows stand behind their 3 coefficients. `trusted`, whose `p0 = 0.01` is worth about 100 rows on each slope, is withheld for its first 5. The gate takes a prior at its word, as a ridge penalty is taken: a confident prior that is wrong is served early all the same, so give `coef_prior` a `p0` you would trust on those rows.

## Key parameters

Control per-coefficient drift, mean reversion, fixed-lag smoothing, priors, and covariance numerics with these parameters:

| parameter | default | effect |
|---|---|---|
| `coef_half_life` | `None` | Scalar or per-coefficient list (intercept first) of information half-lives in clock units (`inf` freezes a coefficient); scales covariance by `2^(D/h_i)` up to `p0`. Mutually exclusive with `q`. |
| `q` | `None` | Direct process-noise variance per coefficient (intercept first), adding `q_i·D` over a step of `D` clock units (or the exact Ornstein–Uhlenbeck step variance under finite `revert_half_life`). Mutually exclusive with `coef_half_life`. |
| `half_life` | required (or `lam`) | Decays observation-noise estimation and feature standardization rather than coefficient drift. |
| `revert_half_life` | `inf` | Exponential reversion half-life pulling intermittent slopes toward zero between active rows (keep intercept at `inf` for non-zero targets). |
| `smooth_lag` | `None` | Fixed-lag Rauch-Tung-Striebel smoother look-ahead count `L` emitting `smoothed_coef` and `smoothed_for_<t>` without altering online predictions. |
| `smooth_span` | `None` | Fixed-span smoother look-ahead `D` in clock units, emitting per-target list fields (`smoothed_coef_<t>`, `smoothed_se_coef_<t>`, and `smoothed_for_<t>`). |
| `coef_prior` / `p0` | `None` / `1.0` | Initial coefficients per target (in original units) and prior slope variance as a multiple of observation noise; set `covariance_form="square_root"` when `p0 >= 1e8`. |

## Check the result

**Inspect every coefficient trajectory with `coef_every=0`**, which writes `coef` on every row. Constant coefficients should stay flat, while drifting coefficients should follow known regime shifts cleanly.

**Compare every spec on shared rows via `rp.eval.grid_search`.** A wide margin identifies a clear winner. Near-ties like `x0_only_30` and `x0_only_100` perform similarly, and the `choice` row reports realistic out-of-sample error ([Why the best error over a grid is optimistic](../explanation/grids-and-instances.md#why-the-best-error-over-a-grid-is-optimistic)).

**Verify innovation calibration with `emit_mahal=True` (linear Gaussian filter only).** `mahal_<t>` reports the unsigned out-of-sample Mahalanobis distance (`|residual| / sqrt(predictive variance)`). When drift and noise are well specified, roughly 10% of rows exceed `1.645` and the mean of `mahal_<t>²` sits near `1`. A share far from 10% flags miscalibrated uncertainty. Because estimated noise adapts to wrong drift speeds, rank speeds by `scoring="loglik"` rather than `mahal_<t>` alone.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` passing both `coef_half_life` and `q` | only one process-noise parameterization is allowed | specify either `coef_half_life` or `q`, never both |
| far-ahead `predict` barely reverts toward the target level | `gap_cap` caps elapsed clock time during prediction | increase `gap_cap` to several multiples of `revert_half_life` |
| `RheonWarning` about `p0` precision loss | `p0` exceeded `7e7` under the default `"covariance"` form | set `covariance_form="square_root"` for very diffuse priors |
| `ValueError` combining `smooth_lag` with `covariance_form="square_root"` | fixed-lag RTS smoothing requires `"covariance"` form | lower `p0` so `"covariance"` stays accurate, or omit `smooth_lag` |
| `mahal_<t>` exceeds `1.645` far more or less than 10% of rows | drift speed or noise memory is miscalibrated | compare candidate speeds with `emit_loglik=True` and `rp.eval.grid_search(..., scoring="loglik")` |

When one shared exponential half-life fits every coefficient equally well, switch to [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) ([Choose a ridge and a half-life](choose-a-ridge-and-half-life.md)). For count, binary, or positive targets, use [Track a count's or a probability's drifting coefficients](filter-counts-or-probabilities-with-kalman.md).

## Next steps

Extend this workflow with these related guides and references:

- [Track a count's or a probability's drifting coefficients](filter-counts-or-probabilities-with-kalman.md) — run EKF and UKF filters for Poisson, binomial, and Gamma targets.
- [Start from a prior fit](start-from-a-prior-fit.md) — seed streaming regressions from offline or previous-period coefficients.
- [`kalman` reference](../models/regression.md#kalman--random-walk-β-dynamic-linear-model) — state-space equations, smoother details, and `forecast_spans`.
- [Output fields for `kalman`](../OUTPUTS.md#kalman) — exact field names and dtypes for `pred_<t>`, `loglik_<t>`, `mahal_<t>`, and smoothed outputs.
