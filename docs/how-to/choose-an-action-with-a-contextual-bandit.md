<!-- kind: how-to -->
# Choose an action with a contextual bandit

This how-to is for anyone who picks one of a few actions for each row,
such as which offer to show a visitor, and sees the reward of the action
taken alone. It fits `bandit` to a log of contexts, actions and rewards,
and measures how well a policy would have done on that log. Then it asks
the fitted bank which action to take for a new row.

## Prerequisites

These steps need the library and a log of actions and their rewards:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A log with one row a decision in [clock](../GLOSSARY.md#time) order: the
  context features, the action taken (the arm), and its reward.
- The parameters of
  [`rp.spec.bandit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#bandit--linear-contextual-bandits) gives each
  policy's score.

## Fit the arms and measure a policy on the log

`bandit` fits one ridge regression of the reward on the context for each
arm, from the rows that logged that arm. On every row it scores each arm
and recommends one, before it learns the row.

1. **Name the context in `features`, the logged arm's column in `arm`,
   every arm in `arms`, and the reward's column in `reward`.** An arm
   outside `arms` is refused, naming the row.
2. **Choose the policy.** `"linucb"`, the default, adds `alpha` times the
   arm's uncertainty to its predicted reward. `"lints"` draws each arm's
   coefficients from their posterior. `"epsilon_greedy"` takes the best
   arm, and a random one with probability `epsilon`.
3. **Give `half_life`.** It is required: `float("inf")` weighs every row
   alike, and a finite one lets each arm's fit follow rewards that move.
4. **Run the query, and read `arm`, the recommended arm, and
   `score_<arm>`.**
5. **Measure the policy by replay.** Keep the rows where the recommended
   arm is the arm the log took, and average their reward. Where the log
   chose its arms uniformly at random, that average is an unbiased
   estimate of the policy's mean reward.

This code logs 30,000 decisions among three arms, each chosen at random,
whose mean reward is a different line in two context features. It fits
the three policies and replays each:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Three arms, each with a mean reward linear in x0 and x1: (intercept, x0, x1).
rng = np.random.default_rng(41)
n = 30_000
x0 = rng.normal(0, 1, n)
x1 = rng.normal(0, 1, n)
arms = ["red", "green", "blue"]
theta = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.5], [0.3, 0.0, -0.5]])
# Each arm's mean reward on each row, and the arm the log took.
means = theta @ np.vstack([np.ones(n), x0, x1])          # one row an arm, one column a decision
taken = rng.integers(0, 3, n)                             # the log chose each arm with probability 1/3
reward = means[taken, np.arange(n)] + rng.normal(0, 1, n)
pl.DataFrame({"x0": x0, "x1": x1, "arm": np.array(arms)[taken], "reward": reward}).write_parquet("logged.parquet")

# 1 to 4. The three policies, every row weighed alike.
common = dict(features=["x0", "x1"], arm="arm", arms=arms, reward="reward", half_life=float("inf"))
specs = [
    rp.spec.bandit("linucb", **common),
    rp.spec.bandit("lints", policy="lints", **common),
    rp.spec.bandit("greedy", policy="epsilon_greedy", epsilon=0.1, **common),
]
out = pl.scan_parquet("logged.parquet").rheon.fit_predict(specs).collect()

# 5. Each policy's replayed reward, beside the log's own and the best arm's on every row.
print(f"the log: {reward.mean():.3f}; the best arm every row: {means.max(axis=0).mean():.3f}")
for s in specs:
    name = s["name"]
    matched = out.filter(pl.col(name).struct.field("arm").cast(pl.String) == pl.col("arm"))
    print(f"{name}: {matched.height} rows matched, replayed reward {matched['reward'].mean():.3f}")
```

```text
the log: 0.100; the best arm every row: 0.993
linucb: 10037 rows matched, replayed reward 1.002
lints: 10060 rows matched, replayed reward 0.999
greedy: 10002 rows matched, replayed reward 0.918
```

The log's random choices earn 0.1 a decision. LinUCB and Thompson
sampling earn about what the best arm on every row would, near 1.0.
Epsilon-greedy gives up about a tenth of that to its random choices, as
`epsilon=0.1` asks.

## Choose an arm for a new row

A fitted bank recommends an arm for a row it has not seen, from what it
has learned of every arm so far.

1. **Fit a bank on the log**, as above.
2. **Call `bank.predict` on the new rows, with `arm` and `reward` null.**
   A row with a null arm or reward gets a recommendation, and no arm
   learns from it.
3. **Take the arm in `arm`.** Under `"epsilon_greedy"`, keep `p_arm`, the
   probability the policy gave the arm it chose, beside the decision. It
   is the propensity a later evaluation of another policy on this log
   divides by.
4. **Append the row with the arm taken and its reward once it is known**,
   and the next fit learns it.

This code fits epsilon-greedy on the log and asks for three new contexts:

```python
# 1. Epsilon-greedy, fitted on the whole log.
bank = rp.ModelBank([specs[2]])
bank.fit(pl.scan_parquet("logged.parquet"))

# 2 and 3. Three new contexts, with no arm taken yet.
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
│ 1.5  ┆ 0.0  ┆ red   ┆ 1.47947   ┆ -1.492412   ┆ 0.281169   ┆ 0.933333 │
│ -1.5 ┆ 1.0  ┆ green ┆ -1.489974 ┆ 2.016631    ┆ -0.20311   ┆ 0.933333 │
│ 0.0  ┆ -1.0 ┆ blue  ┆ -0.011555 ┆ -0.500682   ┆ 0.802077   ┆ 0.933333 │
└──────┴──────┴───────┴───────────┴─────────────┴────────────┴──────────┘
```

Each row goes to the arm with the highest predicted reward, and
`p_arm` is `1 - 0.1 + 0.1 / 3`, the greedy arm's probability. The draws
come from a stream keyed by `seed`, so a run repeats its choices.

## Check the result

**Read each arm's coefficients with `bank.coef()`**, one row a term and an
arm, and set them against what you know of the arms:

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

Each slope is within 0.01 of the line planted for its arm.

| what you see | what it means | what to do |
|---|---|---|
| an error that `half_life` is missing | `bandit` needs one | give `half_life=float("inf")` for no decay, or a finite one |
| an error that `targets` is refused | the bandit reads `arm` and `reward` in its place | name the two columns in `arm` and `reward` |
| a replayed reward from few matched rows | the log rarely took the arm the policy picks | read the estimate as noisy; it needs a log that tried every arm in every context |
| an arm that stopped being logged drifts back to a score near 0 | under a finite `half_life` its data decays and its prior, at `ridge`, does not | give `half_life=float("inf")` where rewards do not move |

Every parameter, among them `alpha`, `ridge` and `seed`, is in `bandit`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit),
and each field in [OUTPUTS.md](../OUTPUTS.md#bandit).
