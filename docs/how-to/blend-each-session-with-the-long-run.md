<!-- kind: how-to -->
# Blend each session with the long run

When fitting a short-half-life `ewridge` across distinct sessions (such as trading days), a new session often resembles the long-run average more than the end of the previous session. Setting `session_shrink` and `long_half_life` blends the [Gram](../GLOSSARY.md#fitting-a-model)'s means and co-moments with a slower twin at every session boundary.

For a fixed or row-varying coefficient prior (`coef_prior`), see [Start from a prior fit](start-from-a-prior-fit.md). To shrink each group toward a pooled parent spec (`prior_from`), see [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md).

## Prerequisites

Prepare the following before configuring a session blend:

- rheon, Polars, and NumPy installed (the script writes its own synthetic Parquet file).
- A [session](../GLOSSARY.md#time) column whose value changes at each boundary, paired with a numeric `session_gap` in clock units. Blending is refused beside `session_gap="reset"` (which resets the model), beside `group_close="session"` (which closes the group), and beside `window_size`.
- An `ewridge` spec with a clock and a [half-life](../GLOSSARY.md#time) short enough to adapt within one session.

See [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) (*The session blend* in Notes) for the exact definitions and equations of `session_shrink` and `long_half_life`.

## Start each session from a blend

Use a session blend when per-session shifts fluctuate around a stable long-run relationship, making the long-run fit a stronger opening estimate than yesterday's close.

1. **Pass the boundary column in `session=` and set `session_gap` in clock units.**
2. **Set `long_half_life` to the slow twin's half-life.** `ewridge` keeps a second Gram decaying at `long_half_life`. Pass `float("inf")` to retain the entire history.
3. **Set `session_shrink=f` in `[0, 1]` to choose the long run's share.** At every session change, the model replaces its means and co-moments with `1 − f` of the current session's moments plus `f` of the slow twin's. Setting `0` disables blending, while `1` resets the moments completely to the long run.
4. **Set `max_rows_between_solves=1` when the new session's first rows must reflect the blend right away.** Coefficients stay at their last [solved](../GLOSSARY.md#fitting-a-model) values until the next scheduled solve reads the blended moments. Solving on every row incorporates the blend on row 1 of the new session so row 2 predicts from it immediately.

**Blending changes only the moments, leaving all weights and readiness counters intact.** The session keeps its `weight_sum`, [Kish's effective sample size](../GLOSSARY.md#the-model-bank-and-what-it-reads), and ridge decay factor (`p` in [`ewridge`'s update](../models/regression.md#the-update)), so warm-up gates and solve schedules stay fixed. A small `f` therefore shifts predictions smoothly by a small amount.

Simulate 40 sessions of 300 rows each, drawing per-session slopes independently around a long-run slope of `2` with a 50-row half-life. After 10 warm-up sessions, compare opening slope distance from `2.0` and early-session MSE (first 20 rows of each session) across three blend shares:

<details>
<summary>Generate synthetic input data (<code>sessions.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 40 sessions of 300 rows with per-session slopes drawn around a long-run slope of 2.
rng = np.random.default_rng(5)
days, per_day = 40, 300
day_slope = 2.0 + 0.6 * rng.standard_normal(days)
day = np.repeat(np.arange(days), per_day)
x = rng.standard_normal(days * per_day)
y = day_slope[day] * x + 0.5 * rng.standard_normal(days * per_day)
pl.DataFrame({"t": np.arange(days * per_day, dtype=float), "day": day, "x": x, "y": y}).write_parquet("sessions.parquet")
```

</details>

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Compare no blend (0.0), half blend (0.5), and full long-run blend (1.0) in one model bank.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=50.0,
              session="day", session_gap=1.0, max_rows_between_solves=1, coef_every=0)
blends = {f: rp.spec.ewridge(f"blend_{i}", session_shrink=f, long_half_life=3000.0, **common) for i, f in enumerate([0.0, 0.5, 1.0])}
out = pl.scan_parquet("sessions.parquet").rheon.fit_predict(list(blends.values())).collect()

# After 10 sessions, measure opening slope distance from 2.0 and MSE on each session's first 20 rows.
starts = np.arange(10, days) * per_day
early = np.concatenate([np.arange(s, s + 20) for s in starts])
print(f"the long-run slope 2.0; the sessions' slopes spread by {day_slope.std():.2f}")
for f, spec in blends.items():
    fields = out[spec["name"]].struct.unnest()
    first_slope = fields["coef"].list.get(1).to_numpy()[starts]
    err = float(((fields["pred_y"] - out["y"]) ** 2).to_numpy()[early].mean())
    print(f"session_shrink={f}: slope off the long run after the first row {np.abs(first_slope - 2.0).mean():.2f}; error over the first 20 rows {err:.3f}")
```

```text
the long-run slope 2.0; the sessions' slopes spread by 0.49
session_shrink=0.0: slope off the long run after the first row 0.42; error over the first 20 rows 0.691
session_shrink=0.5: slope off the long run after the first row 0.26; error over the first 20 rows 0.560
session_shrink=1.0: slope off the long run after the first row 0.14; error over the first 20 rows 0.511
```

Noise variance accounts for `0.25` of the MSE, while the remainder comes from opening slope mismatch. Because each session draws an independent slope around `2`, `session_shrink=1.0` predicts the first 20 rows best (`0.511` versus `0.691`). When session slopes persist from day to day, a smaller `f` retains useful carryover.

## Key parameters

Configure session blending and immediate opening-row solves with these core `ewridge` parameters:

| parameter | default | effect |
|---|---|---|
| `session` | `None` | Column marking session boundaries; every change triggers a moment blend. |
| `session_gap` | `None` | Numeric decay span applied at each session change (cannot be `"reset"` beside blending). |
| `session_shrink` | `None` | Long-run share `f` in `[0, 1]` blended into each new session's moments; `0` disables blending and `1` resets moments to the slow twin. |
| `long_half_life` | `None` | Decay half-life of the slow twin Gram in clock units; set `float("inf")` to retain full history. |
| `max_rows_between_solves` | `None` | Maximum rows between solves; set `1` so the first row of a new session reflects the blend immediately. |

## Check the result

**Compare opening-row MSE across two or three values of `session_shrink` (including `0`) in one model bank.** A helpful blend lowers early-session error while letting the session's own rows dominate once enough observations arrive.

| what you see | what it means | what to do |
|---|---|---|
| predictions stay unchanged right after a session boundary | coefficients keep their previous values until the next solve runs | set `max_rows_between_solves=1` |
| early-session error climbs as `f` grows | consecutive sessions carry over their slopes, so yesterday's close beats the long-run average | lower `session_shrink`, or omit it |
| `ValueError` naming `session_shrink` or `long_half_life` | one parameter is missing, `session_shrink` lies outside `[0, 1]`, `session` is missing, or it conflicts with `session_gap="reset"`, `group_close="session"`, or `window_size` | supply both parameters alongside a `session` column and a numeric `session_gap` |

For a full reset between sessions instead of a blend, set `session_gap="reset"` in [Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md). For fixed or row-varying coefficient priors use `coef_prior` in [Start from a prior fit](start-from-a-prior-fit.md), or use `prior_from` in [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md) to shrink groups toward a pooled parent.

## Next steps

Extend this workflow with related guides and references:

- [Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md) — configure `session`, `session_gap`, `gap_cap`, and clock policies across boundaries.
- [Start from a prior fit](start-from-a-prior-fit.md) — anchor a model toward a fixed or time-varying `coef_prior`.
- [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md) — borrow strength across groups with `prior_from`.
- [`ewridge` in MODELS.md](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) — full parameter specification, session-blend equations, and update rules.
