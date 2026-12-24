<!-- kind: how-to -->
# Handle sessions, gaps and steps back

Configure how a clocked model responds to session boundaries, quiet intervals, late-arriving rows, and stream replays using `gap_cap`, `session`, `session_gap`, `restart_after_step_back`, and `on_step_back`.

## Prerequisites

Prepare the library and a clocked stream before configuring a clock policy:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The first recipe reads `df` (400 rows spaced 1 minute apart on timestamp column `ts`, with `session` set to `"m"` for rows 0–199 and `"a"` for rows 200–399).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) with a [clock](../GLOSSARY.md#time): `clock=`, `half_life=`, and the required `gap_cap=`. Temporal clocks (such as `ts`) take durations like `half_life="30m"`. Numeric clocks (such as `t`) take numbers in the clock's own units, such as `half_life=600.0, gap_cap=300.0`, and accept `lam` (per-unit weight retained) in place of `half_life`. Float clock values must be finite and at most `1e100` in magnitude ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)), and any larger value is refused per row.

## Set the clock's policy

Market streams regularly encounter overnight session boundaries, quiet gaps, and backward clock jumps. Each event maps to dedicated parameters on the [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) that together define the clock's policy:

| stream event | parameters | effect on the model |
|---|---|---|
| **session** boundary (such as a new trading day where elapsed wall time is not trading time) | `session` (column whose value changes at boundaries) and `session_gap` (required with `session` unless `group_close="session"` closes the group instead — see [Close groups](close-groups.md)) | applies `session_gap` in place of the raw jump, capped at `gap_cap`; `session_gap="reset"` resets the model instead |
| **gap** in arrivals (such as an hour with no trades) | `gap_cap` (required with any `clock`, finite and above `0`) | caps the decay step between consecutive learned rows (including across runs of skipped rows) so a quiet spell never empties the fit at once |
| **step back** (such as a late packet or replayed session) | `restart_after_step_back`, `on_step_back` | steps back strictly larger than `restart_after_step_back` reset the model; steps back at or below it (or any step back when unset) refuse the chunk under `on_step_back="error"` or drop the late row under `on_step_back="skip"` ([Choose what a step back means](#choose-what-a-step-back-means)) |

**A [clock break](../GLOSSARY.md#time) occurs whenever `gap_cap` shortens a step or `session` changes.** Models that keep position-indexed history (such as lags) and [window operators](../GLOSSARY.md#fitting-a-model) start over at every clock break because the previous row no longer represents the immediately preceding moment. A fit keeps what it learned across the break and ages by `gap_cap`, because it describes a relation that outlasts a halt. See [Gaps, sessions and steps back](../explanation/time-and-decay.md#gaps-sessions-and-steps-back) for the full timing model.

Each event along the clock follows one strict causal timeline from prediction to learning, with `embargo` or `label_clock` delaying target learning until the target is known:

```text
clock t:    09:30   09:31  [2h quiet]   11:31   11:30 (-1m)    Day 2 09:30
event:      row 0   row 1  gap > cap    row 2   step back      session change
              |       |                   |        |              |
row order:  predict(t) -> learn(t)  (each row predicts before learning itself)
decay:      dt=1m   dt clamped to gap_cap          |              dt = session_gap
                                                   |              ("reset" -> W=0)
step back:  step <= restart_after_step_back: refuse ("error") or drop row ("skip")
            step >  restart_after_step_back: reset group state (weight_sum = 0.0)

embargo = E or label_clock = L (prevents future target leakage):
  at t:     predict(t) now --> hold in buffer --> learn(t) when clock >= t + E (or L)
```

Configure the policy in four steps and verify its effect on `weight_sum`:

1. **Set `gap_cap` to the longest single step a quiet spell may decay the fit by,** such as `gap_cap="5m"`. Any longer gap decays as `gap_cap`.
2. **If the stream has session boundaries, set `session=` and `session_gap=`,** such as `session="session", session_gap="1m"`. Use `session_gap="reset"` to start fresh at each boundary.
3. **If the clock can step back, configure `on_step_back` and `restart_after_step_back`** ([Choose what a step back means](#choose-what-a-step-back-means)). Leaving both at their defaults refuses every backward step.
4. **Fit the stream and inspect `weight_sum` across a boundary.**

This recipe shifts the afternoon session of `df` (from [Example data](../EXAMPLE-DATA.md)) forward by two days to insert a weekend between rows 199 and 200, then runs four policies side by side:

| spec | policy | how the weekend is treated |
|---|---|---|
| `capped` | `gap_cap="5m"` | decays as 5 minutes, aging the fit slightly |
| `uncapped` | `gap_cap="3d"` | decays in full across 2 days (~100 half-lives), emptying prior weight |
| `one_minute` | `session="session"`, `session_gap="1m"` | applies the explicit 1-minute boundary step |
| `reset` | `session="session"`, `session_gap="reset"` | resets the model with zero prior weight |

```python
# Insert a two-day weekend between the morning and afternoon sessions of df.
afternoon = pl.col("session") == "a"
df.with_columns(ts=pl.when(afternoon).then(pl.col("ts") + pl.duration(days=2)).otherwise(pl.col("ts"))) \
  .write_parquet("weekend.parquet")

# Define four clock policies over the same Datetime clock.
common = dict(targets=["y"], features=["x0", "x1"], clock="ts", half_life="30m")   # Datetime clock uses durations
policies = [
    rp.spec.ewridge("capped", gap_cap="5m", **common),                             # cap weekend decay at 5m
    rp.spec.ewridge("uncapped", gap_cap="3d", **common),                           # let full 2-day gap decay
    rp.spec.ewridge("one_minute", gap_cap="5m", session="session", session_gap="1m", **common),   # apply 1m at session change
    rp.spec.ewridge("reset", gap_cap="5m", session="session", session_gap="reset", **common),  # reset at session change
]
# Stream weekend.parquet and print weight_sum around row 200.
fitted = pl.scan_parquet("weekend.parquet").rheon.fit_predict(policies).collect()
print("row" + "".join(f"{p['name']:>12}" for p in policies))
for row in [199, 200, 201, 202]:
    print(f"{row:<3}" + "".join(f"{fitted[p['name']].struct.field('weight_sum')[row]:>12.2f}" for p in policies))
```

```text
row      capped    uncapped  one_minute       reset
199       43.34       43.34       43.34       43.34
200       43.35       43.35       43.35        0.00
201       39.62        1.00       43.36        1.00
202       39.72        1.98       43.37        1.98
```

## Check the result

**Verify each policy by checking `weight_sum` on the rows immediately crossing the boundary.** `weight_sum` reports the weight accumulated *before* a row's own decay and learning step. In [Set the clock's policy](#set-the-clocks-policy), a reset appears on row 200 itself, whereas decay across the boundary appears on row 201:

- `capped` dips slightly on row 201 because the weekend aged the fit by 5 minutes.
- `uncapped` drops to `1.00` on row 201 because 2 days of decay wiped out the morning session, leaving only row 200.
- `one_minute` barely changes because the session boundary applied a 1-minute step.
- `reset` drops to `0.00` on row 200 because the model started over at the boundary.

Use these checks when `weight_sum` or clock diagnostics look unexpected across a boundary:

| what you see | what it means | what to do |
|---|---|---|
| `weight_sum` collapses near `1.0` after an overnight gap | `gap_cap` was wide enough to let the idle interval decay prior weight away (on `rls`, down to a quarter row a coefficient; on `dynamic_factor`, to the rows its loadings need) | lower `gap_cap` to active trading spacing, or set `session=` with a small `session_gap` |
| chunk fails with a backward-clock error | a timestamp stepped back while `on_step_back="error"` (the default) | sort input by clock, or set `on_step_back="skip"` and `restart_after_step_back` |
| rows emit all-null fields and a `ReadinessWarning` | `on_step_back="skip"` dropped late rows behind the group's latest clock | inspect `clock_backwards` and `rows_skipped` in `bank.summary()`, or fix upstream feed ordering |
| lag-based models emit nulls right after a quiet gap | clamping a step at `gap_cap` triggered a clock break and cleared position lags | widen `gap_cap` only if lags remain valid across that gap, or expect warm-up after breaks |
| forward-horizon target accuracy looks unrealistically high | targets were learned at row time `t` before the future horizon elapsed | set `embargo=` or `label_clock=` so rows learn only once the target is known ([Learn targets known late](learn-targets-known-late.md)) |

To pause decay outside fixed daily hours without causing clock breaks, use `rp.ops.active_time` and `rp.ops.in_periods` ([Learn only during fixed hours](learn-only-during-fixed-hours.md)). To close and emit each group's final row at session boundaries rather than resetting in place, use `group_close="session"` ([Close groups](close-groups.md)).

## Choose what a step back means

**Combine `on_step_back` and `restart_after_step_back` to distinguish late rows from true stream replays.** Both defaults are strict (`on_step_back="error"`, `restart_after_step_back=None`) because only your data pipeline knows how late a row can arrive versus how far back a replay jumps. Setting `restart_after_step_back=0` resets on every backward step.

| step-back condition | interpretation | bank behavior |
|---|---|---|
| any size, `restart_after_step_back` unset, `on_step_back="error"` (default) | unsorted input | refuses the chunk before learning any row |
| any size, `restart_after_step_back` unset, `on_step_back="skip"` | late row for that group | skips the row (all-null output; group state and clock unchanged) |
| `<= restart_after_step_back` (inclusive) | late row (such as a transposed pair or a delayed packet) | refuses the chunk under `on_step_back="error"`, or skips the row under `on_step_back="skip"` |
| `> restart_after_step_back` | new start (such as a replayed day or feed reset) | resets that group's model (`weight_sum` drops to `0.0`) |
| any size on a `session` change | new session | applies `session_gap`, or resets under `session_gap="reset"` |

1. **Set `restart_after_step_back` above the largest expected late-row jitter and below any replay jump,** such as `restart_after_step_back=1.0` when late rows lag by at most `1.0` unit while replays jump further back.
2. **Add `on_step_back="skip"` if late rows should be dropped instead of failing the run.**
3. **Inspect `bank.summary()` afterward:** `clock_backwards` counts every backward step (both skipped rows and resets), `rows_skipped` counts skipped rows, and `resets` counts resets.

### Skip late rows or reset on replays

**Use `on_step_back="skip"` standalone to discard every backward step for a lagging group, or compose it with `restart_after_step_back` so small lags skip while large jumps reset.** A skipped late row produces an all-null output record for that spec, leaves the group's model state and clock untouched, never enters an `embargo` or `label_clock` buffer, and does not disturb other groups. Each chunk that skips at least one row emits one summary `ReadinessWarning`, and `bank.check()` reports per-group `step_back` findings. The same `on_step_back="skip"` option is supported on `rp.stream.with_windows`, `rp.stream.merge`, `rp.stream.refresh_time`, and `rp.stream.bars`.

This recipe feeds a 7-row stream whose clock steps back by `3.0` (row 2), `5.0` (row 3), and `6.0` (row 5) to two specs: `skip_only` (standalone `on_step_back="skip"`) and `composed` (`restart_after_step_back=5.0` plus `on_step_back="skip"`):

```python
import warnings

# Clock steps: 10 -> 15 -> 12 (-3) -> 10 (-5) -> 16 -> 10 (-6) -> 12.
late_stream = pl.DataFrame({
    "t": [10.0, 15.0, 12.0, 10.0, 16.0, 10.0, 12.0],
    "x": [1.0, 2.0, 99.0, 88.0, 3.0, 4.0, 5.0],
    "y": [2.0, 4.0, -99.0, -88.0, 6.0, 8.0, 10.0],
})
# Compare standalone skip against skip (<= 5.0, inclusive) + reset (> 5.0).
base = dict(targets=["y"], features=["x"], clock="t", half_life=5.0, gap_cap=50.0, min_weight=0.0)
skip_only = rp.spec.ewridge("skip_only", on_step_back="skip", **base)
composed = rp.spec.ewridge("composed", restart_after_step_back=5.0, on_step_back="skip", **base)
# Suppress the per-chunk ReadinessWarning that summarizes skipped late rows.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", rp.ReadinessWarning)
    bank = rp.ModelBank([skip_only, composed])
    out = bank.fit_predict(late_stream)
# Report backward-step counts and rows that received null outputs for each policy.
for name in ("skip_only", "composed"):
    s = bank.summary(name).row(0, named=True)
    null_rows = [i for i, v in enumerate(out[name].struct.field("weight_sum").to_list()) if v is None]
    print(f"{name}: clock_backwards={s['clock_backwards']}, rows_skipped={s['rows_skipped']}, "
          f"resets={s['resets']}, null_rows={null_rows}")
print(f"composed weight_sum at reset row 5: {out['composed'].struct.field('weight_sum')[5]:.1f}")
```

```text
skip_only: clock_backwards=4, rows_skipped=4, resets=0, null_rows=[2, 3, 5, 6]
composed: clock_backwards=3, rows_skipped=2, resets=1, null_rows=[2, 3]
composed weight_sum at reset row 5: 0.0
```

Under `skip_only`, row 4 advances the clock to `16.0`, so rows 5 (`10.0`) and 6 (`12.0`) both remain behind `16.0` and are skipped. Under `composed`, steps of `3.0` and `5.0` (`<= 5.0`) are skipped cleanly. The step of `6.0` at row 5 exceeds `5.0`, resets the model (`weight_sum = 0.0`), and sets the clock back to `10.0` so row 6 (`12.0`) is learned normally.

For the exact refusal message when `on_step_back="error"` rejects a chunk—and a full decision table for fixing it—see [Fix a chunk the bank refused](put-rows-in-clock-order.md#fix-a-chunk-the-bank-refused).

## Key parameters

Six spec parameters control how a clocked stream handles gaps, sessions, backward steps, and delayed targets:

| parameter | default | effect |
|---|---|---|
| `gap_cap` | required whenever `clock` is set | caps the elapsed decay step between consecutive learned rows and triggers a clock break when it clamps |
| `session` | `None` | names a column whose value changes mark session boundaries within each group |
| `session_gap` | `None` (required with `session` unless `group_close="session"`) | replaces the elapsed jump at a session change (capped by `gap_cap`), or resets the group when `"reset"` |
| `on_step_back` | `"error"` | refuses the chunk on backward steps (`"error"`), or drops stale rows as all-null outputs (`"skip"`) |
| `restart_after_step_back` | `None` | resets a group when a backward step strictly exceeds this threshold; `0` resets on every step back |
| `embargo`, `label_clock` | `None` | holds each row in a buffer after predicting until `clock >= t + embargo` (or `label_clock`) before learning |

## Next steps

Extend this clock policy workflow with these related guides:

- [Put rows in clock order](put-rows-in-clock-order.md) — fix unsorted chunks and read step-back refusal messages.
- [Learn targets known late](learn-targets-known-late.md) — hold forward-horizon targets with `embargo` and `label_clock`.
- [Learn only during fixed hours](learn-only-during-fixed-hours.md) — pause decay outside scheduled trading windows using `rp.ops.active_time`.
- [Time and decay](../explanation/time-and-decay.md) — read the full timing and decay rules behind clock breaks.
