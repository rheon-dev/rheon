<!-- kind: how-to -->
# Choose an action with a contextual bandit

Select one action (arm) per row from context features when you observe only the reward of the action taken. Fit `bandit` to a logged decision stream, evaluate policies offline via replay, and serve recommendations on new contexts.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- A [clock](../GLOSSARY.md#time)-ordered decision log containing context features, the logged action (`arm`), and its observed `reward`.
- Reference documentation for [`rp.spec.bandit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit) and policy scoring formulas in [MODELS.md](../models/bandits-anomalies.md#bandit--linear-contextual-bandits).

## Fit the arms and measure a policy on the log

`bandit` fits one linear ridge regression of reward on context per arm using only the rows where that arm was taken. On every row, it scores all arms and emits a recommendation before learning from the row.

1. **Map your columns to `features`, `arm`, `arms`, and `reward`.** Any row with an arm outside `arms` is refused by row.
2. **Select an exploration `policy`.** `"linucb"` (default) adds `alpha` times prediction uncertainty to each arm's predicted reward. `"lints"` samples each arm's coefficients from its posterior distribution. `"epsilon_greedy"` picks the highest-predicted arm and explores uniformly at random with probability `epsilon`.
3. **Specify `half_life`.** It is required: set `float("inf")` for stationary rewards, or a finite `half_life` to track drifting rewards.
4. **Run the query and inspect `arm` (recommended action) and `score_<arm>`.**
5. **Evaluate offline by replay.** Filter to rows where the policy's recommended arm matches the logged arm and average their rewards. When the log chose arms uniformly at random, this replay mean is an unbiased estimate of the policy's expected reward.

This example simulates 30,000 uniformly logged decisions across three arms (`red`, `green`, `blue`), each with a distinct linear reward function in `x0` and `x1`, then replays all three policies:

<details>
<summary>Generate synthetic input data (<code>logged.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 30,000 uniformly random decisions across 3 arms with linear reward functions.
rng = np.random.default_rng(41)
n = 30_000
x0 = rng.normal(0, 1, n)
x1 = rng.normal(0, 1, n)
arms = ["red", "green", "blue"]
theta = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.5], [0.3, 0.0, -0.5]])
# Compute expected rewards for each arm and draw one uniformly logged arm per row.
means = theta @ np.vstack([np.ones(n), x0, x1])          # shape (3, n): expected reward per arm
taken = rng.integers(0, 3, n)                             # uniform 1/3 exploration logging policy
reward = means[taken, np.arange(n)] + rng.normal(0, 1, n)
pl.DataFrame({"x0": x0, "x1": x1, "arm": np.array(arms)[taken], "reward": reward}).write_parquet("logged.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1-4. Fit LinUCB, Thompson sampling, and epsilon-greedy without decay.
common = dict(features=["x0", "x1"], arm="arm", arms=arms, reward="reward", half_life=float("inf"))
specs = [
    rp.spec.bandit("linucb", **common),
    rp.spec.bandit("lints", policy="lints", **common),
    rp.spec.bandit("greedy", policy="epsilon_greedy", epsilon=0.1, **common),
]
out = pl.scan_parquet("logged.parquet").rheon.fit_predict(specs).collect()

# 5. Estimate each policy's expected reward via replay against the random log and optimal baseline.
print(f"the log: {reward.mean():.3f}; the best arm every row: {means.max(axis=0).mean():.3f}")
for s in specs:
    name = s["name"]
    matched = out.filter(pl.col(name).struct.field("arm").cast(pl.String) == pl.col("arm"))
    print(f"{name}: {matched.height} rows matched, replayed reward {matched['reward'].mean():.3f}")
```

```text
the log: 0.100; the best arm every row: 0.993
linucb: 10031 rows matched, replayed reward 1.002
lints: 10059 rows matched, replayed reward 0.999
greedy: 10002 rows matched, replayed reward 0.917
```

Random logging earns `0.100` per decision, whereas LinUCB and Thompson sampling match the optimal baseline near `1.0`. Epsilon-greedy forfeits roughly a tenth of that gain to uniform `epsilon=0.1` exploration (`0.917`).

## Choose an arm for a new row

Serve recommendations on unseen contexts from a fitted model bank without modifying its state.

1. **Fit the model bank on historical logs**, as in [Fit the arms and measure a policy on the log](#fit-the-arms-and-measure-a-policy-on-the-log).
2. **Call `bank.predict` on new rows with null `arm` and `reward` columns.** Rows with null `arm` or `reward` receive recommendations without altering any arm's fit.
3. **Record the chosen `arm` (and `p_arm` under `"epsilon_greedy"`).** Saving `p_arm` — the probability assigned to the chosen arm — supplies the exact propensity required for future inverse-propensity evaluation of new policies.
4. **Log the executed arm and realized reward once observed**, then feed those rows into subsequent `fit` or `fit_predict` calls.

This example fits epsilon-greedy on `logged.parquet` and serves recommendations for three new contexts:

```python
# 1. Fit epsilon-greedy on the full logged stream.
bank = rp.ModelBank([specs[2]])
bank.fit(pl.scan_parquet("logged.parquet"))

# 2 & 3. Request recommendations for three unseen contexts with null arm and reward.
new = pl.DataFrame({"x0": [1.5, -1.5, 0.0], "x1": [0.0, 1.0, -1.0], "arm": [None, None, None], "reward": [None, None, None]},
                   schema_overrides={"arm": pl.String, "reward": pl.Float64})
print(bank.predict(new).select("x0", "x1", pl.col("greedy").struct.field("arm", "score_red", "score_green", "score_blue", "p_arm")))
```

```text
shape: (3, 7)
┌──────┬──────┬───────┬───────────┬─────────────┬────────────┬──────────┐
│ x0   ┆ x1   ┆ arm   ┆ score_red ┆ score_green ┆ score_blue ┆ p_arm    │
│ ---  ┆ ---  ┆ ---   ┆ ---       ┆ ---         ┆ ---        ┆ ---      │
│ f64  ┆ f64  ┆ enum  ┆ f64       ┆ f64         ┆ f64        ┆ f64      │
╞══════╪══════╪═══════╪═══════════╪═════════════╪════════════╪══════════╡
│ 1.5  ┆ 0.0  ┆ red   ┆ 1.479479  ┆ -1.492401   ┆ 0.281179   ┆ 0.933333 │
│ -1.5 ┆ 1.0  ┆ green ┆ -1.489962 ┆ 2.01664     ┆ -0.203101  ┆ 0.933333 │
│ 0.0  ┆ -1.0 ┆ blue  ┆ -0.011545 ┆ -0.500673   ┆ 0.802088   ┆ 0.933333 │
└──────┴──────┴───────┴───────────┴─────────────┴────────────┴──────────┘
```

Each row selects the highest-scoring arm with `p_arm` equal to `1 - 0.1 + 0.1 / 3` (`0.933333`). Random draws use a deterministic stream keyed by `seed`, making runs reproducible.

## Key parameters

Control arm exploration, regularization, and reward forgetting with these core `rp.spec.bandit` parameters:

| parameter | default | effect |
|---|---|---|
| `policy` | `"linucb"` | Arm-selection rule: `"linucb"` (upper confidence bound), `"lints"` (Thompson sampling), or `"epsilon_greedy"`. |
| `alpha` | `"auto"` (`"linucb"`) / `1.0` (`"lints"`) | Exploration scale in posterior standard deviations (`0.0` recovers greedy scoring). `"auto"` sets the simultaneous Student-$`t`$ upper quantile across arms at `confidence` for `"linucb"`. Refused with `"epsilon_greedy"`; `"auto"` refused with `"lints"`. |
| `confidence` | `0.95` (`"linucb"` with `alpha="auto"`) | Simultaneous two-sided confidence level in `(0, 1)` governing `"auto"` exploration width under `"linucb"`. Refused beside numeric `alpha` or on other policies. |
| `epsilon` | `0.1` | Uniform random exploration probability under `policy="epsilon_greedy"`. Refused with `"linucb"` or `"lints"`. |
| `ridge` | `1.0` | Undecayed per-arm ridge prior precision in pseudo-rows of the learned rows' mean weight, applied in standardized context coordinates. |
| `half_life` | required | Decay memory for arm rewards; pass `float("inf")` for stationary rewards or a finite span for drifting rewards. |
| `seed` | `None` (`0`) | Deterministic Philox seed governing random draws under `"lints"` and `"epsilon_greedy"`. |

## Check the result

**Inspect per-arm reward slopes via `bank.coef()`** (one row per arm and term) and compare against expected behavior:

```python
print(bank.coef().select("arm", "term", "coef").filter(pl.col("term") != "intercept"))
```

```text
shape: (6, 3)
┌───────┬──────┬───────────┐
│ arm   ┆ term ┆ coef      │
│ ---   ┆ ---  ┆ ---       │
│ str   ┆ str  ┆ f64       │
╞═══════╪══════╪═══════════╡
│ red   ┆ x0   ┆ 0.991215  │
│ red   ┆ x1   ┆ 0.004202  │
│ green ┆ x0   ┆ -1.000172 │
│ green ┆ x1   ┆ 0.508528  │
│ blue  ┆ x0   ┆ -0.00814  │
│ blue  ┆ x1   ┆ -0.508699 │
└───────┴──────┴───────────┘
```

Every recovered slope sits within `0.01` of the true parameter planted for that arm.

| what you see | what it means | what to do |
|---|---|---|
| error reporting missing `half_life` | `bandit` requires an explicit `half_life` | pass `half_life=float("inf")` for no decay, or a finite duration |
| error refusing `targets` | `bandit` takes `arm` and `reward` instead of `targets` | specify `arm`, `arms`, and `reward` |
| noisy replay reward from very few matched rows | logging policy rarely picked the recommended arm | collect exploratory logs covering all arms across contexts |
| neglected arm drifts back toward the pooled average reward | under finite `half_life`, an unlogged arm decays back to the pooled mean reward with full prior width so exploration revisits it | set `half_life=float("inf")` when arm rewards are stationary |

When you observe the target on every row without partial arm feedback, fit a supervised regression or classifier with [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) or [`ftrl`](../models/regression.md#ftrl--online-logistic-regression) instead of `bandit`.

## Next steps

Extend this workflow with related guides and references:

- [`bandit` model reference](../models/bandits-anomalies.md#bandit--linear-contextual-bandits) — exact LinUCB, Thompson sampling, and epsilon-greedy equations.
- [Output fields for `bandit`](../OUTPUTS.md#bandit) — field dtypes and null rules for `arm`, `score_<arm>`, and `p_arm`.
- [Serve from a saved state](serve-from-a-saved-state.md) — predict unseen contexts from a frozen bank file in Python or from the command line.
- [Read the coefficients](read-the-coefficients.md) — inspect and reshape per-arm slopes returned by `bank.coef()`.
