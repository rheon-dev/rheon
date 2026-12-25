# 1029: what a saved 2.2.0 `kalman` reads otherwise

**The change.** Under `standardize` a target's slopes are given their prior on its first observed row. On a
nonlinear filter that no longer gives the intercept a variance too, so the level starts from the observation.

**Which saved models.** `kalman` with `filter="ekf"` or `"ukf"`, `standardize=True`, an intercept and two targets
or more, saved by 2.2.0 before one of them has its first observation. A target already observed when the state was
saved continues to the bit: the change acts on the one row that starts a level. One target alone did not
meet the fault in the tests: its features' coordinates are set on the row that starts it. The layout is unchanged.

**What moves.** The late target alone, from its first observed row on. A Poisson target of mean 60 first observed at
row 300 beside one of mean 5 (medians of 20 streams):

| | row 320 | 400 | 600 | 1,000 |
|---|---|---|---|---|
| `ekf`, 2.2.0 | 1.7 | 14 | 58 | 59.6 |
| `ekf` now | 59.0 | 59.2 | 58.6 | 59.6 |
| `ekf`, `standardize=False`, both | 59.0 | 59.2 | 58.6 | 59.6 |
| `ukf`, 2.2.0 | 1.0 | 13 | 58.5 | 59.6 |
| `ukf` now | 58.6 | 59.1 | 58.6 | 59.6 |

**What gets worse.** Nothing found. A late target whose mean is near 1 started at the right level by luck, and now
starts from one observation, as every other target does.

**Fixtures.** No `kalman` fixture of `rheon-core` moves. No fixture of `rheon-polars` moves (59 of 59 pass, the kept set of
schema 75 included).
