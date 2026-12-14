<!-- kind: how-to -->
# Learn targets known late

Predict every row at its arrival time and delay learning until its target becomes known — preventing future leakage on forward-horizon or late-arriving targets — using `embargo`, `label_clock`, or `rp.stream.embargo`.

Learning a row before its target is actually observed leaks future data into every subsequent prediction and diagnostic ([A target that looks ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead)). Choose the delay mechanism that matches how your targets arrive:

| target arrival pattern | mechanism | configured on |
|---|---|---|
| same fixed delay for every row | `embargo` (delay in clock units) | spec |
| per-row arrival timestamp | `label_clock` (column of target arrival times) | spec |
| fixed delay materialized as rows (for inspection or external models) | `rp.stream.embargo` | query before the bank |

## Prerequisites

Prepare the library, a clocked stream, and your delay settings:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipes read `df` (400 rows spaced 1 minute apart on timestamp column `ts`) and `lf` (a lazy [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `ticks.parquet` with row-index clock `t`).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads). With a [clock](../GLOSSARY.md#time) column, delays use clock units. Without one, delays count rows within each [group](../GLOSSARY.md#the-model-bank-and-what-it-reads).
- Either a fixed delay duration/count or a column recording when each row's target becomes known.

## Give every row the same delay

**Set `embargo` on the spec when every target becomes known after the same elapsed delay,** such as a 5-minute forward return. Every model prediction and diagnostic — `sigma`, `zscore`, online metrics, break tests, conformal intervals, `weight_sum`, and `min_weight` — then sees strictly the targets that have already matured. Classifiers such as `ew_class` accept `embargo` identically ([Give `embargo` when the classes arrive late](choose-a-covariance-type.md#give-embargo-when-the-classes-arrive-late)).

1. **Pass a finite positive `embargo` in clock units,** such as `embargo="5m"`. The bank predicts each row immediately and buffers it until the clock advances by 5 minutes.
2. **Add `emit_clocks=True` to audit timing row by row.** It writes `scored_clock` (the row's own clock) and `learned_clock` (the newest row already learned when predicting this row), both in the clock column's dtype (or per-group row index without a clock).
3. **Fit the stream** via `ModelBank.fit_predict` or `.rheon.fit_predict`.

This recipe fits `df` (from [Example data](../EXAMPLE-DATA.md)) under `embargo="5m"` and prints five rows. Because rows are spaced 1 minute apart and release happens once elapsed time reaches `>= 5m`, rows 0–4 learn nothing and row 5 learns row 0:

```python
fwd = rp.spec.ewridge("fwd", targets=["y"], features=["x0", "x1"],
                      clock="ts", gap_cap="1h", half_life="30m",
                      embargo="5m",      # 1. hold each row 5 minutes before learning its target
                      emit_clocks=True)  # 2. record scored_clock and learned_clock on every row
rows = rp.ModelBank([fwd]).fit_predict(df).unnest("fwd")   # 3. fit and expand fields
for row in [0, 4, 5, 6, 300]:
    r = rows.row(row, named=True)
    learned = f"the rows up to {r['learned_clock']:%H:%M}" if r["learned_clock"] else "no row yet"
    print(f"row {row}: predicted at {r['scored_clock']:%H:%M}, having learned {learned}, weight_sum {r['weight_sum']:.2f}")
```

```text
row 0: predicted at 09:30, having learned no row yet, weight_sum 0.00
row 4: predicted at 09:34, having learned no row yet, weight_sum 0.00
row 5: predicted at 09:35, having learned the rows up to 09:30, weight_sum 1.00
row 6: predicted at 09:36, having learned the rows up to 09:31, weight_sum 1.98
row 300: predicted at 14:30, having learned the rows up to 14:25, weight_sum 43.74
```

Key `embargo` rules across clocks, boundaries, and memory caps:

| behavior | rule under `embargo` |
|---|---|
| elapsed-time accounting | tracks raw clock elapsed time (skipped rows included), substituting `session_gap` at session changes rather than `gap_cap`, so release timing depends solely on the rows and is chunk-invariant |
| prediction horizon step | predicts over the gap from the newest learned row to the current row (including held rows' span), capped at `gap_cap`. Models like `holt` and `kalman`'s `error_inflation` propagate across that horizon, matching `predict` against the same state |
| boundary release | releases a row as soon as elapsed time equals or exceeds `embargo`, compared exactly in integer nanoseconds on temporal clocks and by exact subtraction on numeric/integer clocks (for example, 1 ms spacing under `embargo="2s"` releases exactly 2,000 rows later) |
| without a `clock` column | counts rows within the group (skipped rows included), so `embargo=20` holds each row for 20 rows |
| clock breaks and resets | clock breaks never release rows early; break side effects (such as clearing lag rings or `session_shrink`) wait until the post-break row is learned. A reset discards waiting rows |
| stream end and saved state | waiting rows remain unlearned at stream end, and `save_state` preserves them per group so a resumed run releases them without interruption; `bank.drain_to(clock)` advances the clock past their wait without a new row |
| memory cap and `max_held_rows` | waiting rows count toward each group's `max_state_bytes`. Without `max_held_rows`, held rows split remaining cap space evenly with the model (half each beside one model). Setting `max_held_rows` caps waiting rows per group and reserves them `max_held_rows` times the maximum bytes per held row so the model keeps the rest; exceeding `max_held_rows` refuses the chunk whole with bank state untouched. `held_overflow="drop_oldest"` is refused under `embargo` because every row waits the same duration and the oldest row is always next to be learned |
| audit fields | `emit_clocks=True` works on every model and writes `scored_clock` and `learned_clock` |

## Give each row its own target time

**Set `label_clock=` to a column of per-row target arrival timestamps when delays vary across rows,** such as flight delays known only when each plane lands. The column must share the `clock` column's dtype. A constant `embargo="5m"` corresponds to `label_clock = clock + 5m` and gives identical results wherever clock addition is exact (always true on temporal clocks).

1. **Create the column of target arrival times** with `with_columns` before the bank (or when writing Parquet).
2. **Pass `label_clock="<col>"` to the spec.** Each row is predicted immediately, buffered, and learned at the first row whose clock reaches its `label_clock` time. Its residual and conformal interval are evaluated against the prediction and interval originally served on that row.
3. **Fit the bank.**

On a float clock, check the column before you fit: `label_clock` is not guarded, and a `clock + delay` that rounded below the true instant is read as a target known early. Print `label - clock` (`pl.scan_parquet("flights.parquet").select(pl.col("label") - pl.col("t"))`, in your column names) and compare it with the delay you meant. [When a row is known, learned and aged](../explanation/time-and-decay.md#when-a-row-is-known-learned-and-aged) shows the check on a float clock with its output.

This self-contained recipe generates 20,000 flights departing every 10 minutes whose delays become known at landing, then verifies 90% conformal coverage:

<details>
<summary>Generate synthetic input data (<code>flights.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# 1. Generate 20,000 flights every 10 minutes with distance-dependent landing times.
rng = np.random.default_rng(3)
n = 20_000
distance = rng.uniform(200.0, 2_000.0, n)                            # miles
start = datetime(2024, 1, 1)
pl.DataFrame({
    "departed": pl.datetime_range(start, start + timedelta(minutes=10 * (n - 1)), "10m", eager=True),
    "distance": distance,
    "delay": 0.01 * distance + 10.0 * rng.standard_t(3, n),         # heavy-tailed delay in minutes
}).with_columns(
    landed=pl.col("departed") + pl.duration(minutes=pl.col("distance") / 8.0 + 20.0),  # target arrival time
).write_parquet("flights.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 2. Fit lazily, releasing each flight's target at its landing time with a 90% conformal interval.
late = rp.spec.ewridge(
    "late", targets=["delay"], features=["distance"],
    clock="departed", gap_cap="1h", half_life="2d",
    label_clock="landed",   # learn each row when its flight lands
    conformal=0.9,          # emit lo_delay and hi_delay targeting 90% coverage
)
rows = pl.scan_parquet("flights.parquet").rheon.fit_predict([late]).unnest("late").collect()   # 3. fit
# Measure empirical coverage and mean half-width across all served intervals.
given = rows.filter(pl.col("lo_delay").is_not_null())
covered = given.select(((pl.col("delay") - pl.col("pred_delay")).abs() <= pl.col("hi_delay") - pl.col("pred_delay")).mean()).item()
print(f"{given.height} intervals given, {covered:.3f} of them held the delay that landed,",
      f"half-width {given.select((pl.col('hi_delay') - pl.col('pred_delay')).mean()).item():.1f} minutes")
```

```text
19946 intervals given, 0.900 of them held the delay that landed, half-width 23.7 minutes
```

Key `label_clock` semantics and constraints:

| behavior | rule under `label_clock` |
|---|---|
| learning order and arrival dating | rows release in ascending `label_clock` order (ties broken by arrival order), so a short flight landing early is learned before an earlier long-haul flight. Each released row is dated by its own arrival clock rather than its `label_clock`: a row newer than all previously learned rows advances the model's clock to its arrival, while an older arrival is learned with no clock step at weight `× 0.5 ** (age / half_life)` (where `age` is its capped-clock distance behind the newest learned row). Shared delay therefore never shrinks `weight_sum` |
| `resid` field | equals the target minus the prediction originally served on that row |
| weight `0` rows | predicted like `predict` from already-learned rows and never buffered: they release no waiting rows, leave the clock untouched, and consume zero `max_held_rows` slots (same as under `embargo`) |
| missing or out-of-range `label_clock` | a null, NaN, or float `label_clock` past `1e100` in magnitude predicts the row without buffering it (counted in `labels_missing` in `bank.summary()`). Use null `label_clock` to predict rows whose targets will never arrive |
| `label_clock` before `clock` | refused upfront, naming the offending row |
| buffer limits (`max_held_rows` and `held_overflow`) | `max_held_rows` bounds waiting rows per group and reserves their share of `max_state_bytes`. Past the cap, `held_overflow="refuse"` (default) refuses the chunk, while `held_overflow="drop_oldest"` evicts the earliest-arriving waiting row and increments `labels_dropped` |
| resets and stream end | a clock reset drops waiting rows (counted in `labels_dropped`); rows still waiting at stream end are saved in state for resumption, and otherwise remain unlearned until `bank.drain_to(clock)` advances the clock past their `label_clock` times |
| incompatible options and models | refused alongside `embargo`, a [formula target](../GLOSSARY.md#fitting-a-model), `group_close`, `session`, and `drift_action="reset"` ([Act on a break](detect-a-break.md#act-on-a-break)); also refused on horizon-stepping and lag models (`holt`, `kalman`, `hmm`, `micro`, `hawkes`, clocked `bocpd`, `ar`, `vector_ar`, `sarima`, `garch`, `dcc`), and on models that read rows in the order they are learned (`realized`, `power_variation`, `marginal` with `window_lags=True`, `ewm_moments` with a lagged term, `corrchange`'s `"monitor"` and `"sequential"` kinds, `spectral`); give `embargo` for a delay shared by every row |
| a window in a bank saved by 2.1.0 or earlier | such a file kept its window's rows by their label time, which cannot be keyed again by row time; the bank loads and learns on, and every field that reads the window is withheld (`withheld_reason` `inherited_label_window`, `summary()`'s `label_window_inherited`) until those rows have left the window, after which its outputs match a new run's |
| overhead | inserts each held row into arrival-ordered storage via bisection: `0.006 µs`/row with ~100 rows waiting and `0.38 µs`/row with ~800 waiting (Apple M4 Pro) |

**When hundreds of targets wait concurrently, keep `conformal_rate` at `"auto"`, its default.** Delayed misses arrive in bursts, causing a fixed `0.05` step size to overshoot and widen intervals unnecessarily. `"auto"` automatically scales the step down based on the live count of waiting rows (matching `0.05` when none wait). On New York 2013 flights under an 8-hour `embargo` (~338 rows waiting), `0.05` gave a 203-minute half-width at 90% coverage while `"auto"` held 90% at 48 minutes. To set a manual rate for a 90% interval with `n` waiting rows, use `0.05 / (1 + n / 48)` ([DIAGNOSTICS.md](../DIAGNOSTICS.md#conformal-intervals)).

## Release held rows at the end of a stream

**Call `bank.drain_to(clock)` when the stream stops or before serving from a saved state, and waiting rows have already matured.** It moves each selected stream's clock forward to `clock`, learns every held row whose `embargo` or `label_clock` has elapsed, and learns nothing else. No dummy row is buffered, and `rows_fed` does not change.

```python
from datetime import timedelta

# 1. Fit df under a five-minute embargo; the last five rows remain held.
held = rp.spec.ewridge(
    "held", targets=["y"], features=["x0", "x1"],
    clock="ts", gap_cap="1h", half_life="30m", embargo="5m",
)
bank = rp.ModelBank([held])
bank.fit_predict(df)

# 2. Advance the clock five minutes past the last row to learn those held rows.
end = df["ts"][-1] + timedelta(minutes=5)
released = bank.drain_to(end)
print(f"released {released} held rows; rows_fed is still {bank.rows_fed}")
```

```text
released 5 held rows; rows_fed is still 400
```

Pass `spec=` or `group=` to drain one spec or a subset of groups. Any refusal — a clock before a stream's last clock, a mismatched clock type or time zone, or a state cap exceeded while learning — leaves the bank unchanged.

## Write the delay out as rows

**Use [`rp.stream.embargo`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.embargo) when you want delayed rows visible in the frame or when feeding an external engine.** It duplicates each row into a zero-weight `"predict"` row at `t` and a full-weight `"learn"` row at `t + delay`, merged back into clock order.

1. **Sort the input globally by `clock`, as `lf.sort("t", maintain_order=True)`,** before calling `rp.stream.embargo`. Per-group ordering is insufficient because the two copies merge on `clock` alone.
2. **Call `rp.stream.embargo(lf, clock=..., delay=...)`.** It adds `_online_role` (`"predict"` or `"learn"`) and `_online_role_weight` (`0` on predict rows, `1` on learn rows).
3. **Pass `weight="_online_role_weight"` to the spec.**
4. **Filter to `pl.col("_online_role") == "predict"`** after the bank.

**When every `t + delay` lands on another row's clock (such as evenly spaced steps), `rp.stream.embargo` matches spec `embargo` to the bit on `pred`, `resid`, and `weight_sum`.** On irregular clocks they differ slightly because the doubled stream decays targets from `t + delay` whereas spec `embargo` releases at the next arriving row. Horizon-dependent models (`holt`, `hmm`, `micro`, `kalman`'s `error_inflation`, and `sgd`/`pa`/`ftrl` scalers) always differ because the doubled stream dates its last learned row `delay` clock units ahead of the original row.

**A hard window holds one delay more under `rp.stream.embargo`.** The doubled stream dates each learn row at its known time, `t + delay`, so a `window_size` of `w` keeps rows whose own clock is within `w + delay` of the predicted row. Spec `embargo` ages a row from its own clock, so give it `window_size = w + delay` for the same rows ([When a row is known, learned and aged](../explanation/time-and-decay.md#when-a-row-is-known-learned-and-aged)).

**Residual diagnostics always differ between the two forms.** Spec `embargo` evaluates each residual against the prediction originally served on that row, whereas the doubled stream re-predicts the `"learn"` copy at `t + delay` using a newer fit.

This recipe compares `rp.stream.embargo` against spec `embargo=5.0` on `lf` (from [Example data](../EXAMPLE-DATA.md)), where unit clock spacing makes both match to the bit:

```python
# 1 & 2. Duplicate lf (already globally sorted by t) into predict rows at t and learn rows at t + 5.
doubled = rp.stream.embargo(lf, clock="t", delay=5.0)
predicted = doubled.rheon.fit_predict(
    [rp.spec.ewridge("m", targets=["y"], features=["x0"], clock="t", gap_cap=10.0,
                     half_life=50.0, weight="_online_role_weight")]   # 3. zero weight on predict copies
).filter(pl.col("_online_role") == "predict").collect()               # 4. keep predict rows only

# Compare against built-in spec embargo=5.0 on the identical stream.
built_in = lf.rheon.fit_predict(
    [rp.spec.ewridge("m", targets=["y"], features=["x0"], clock="t", gap_cap=10.0, half_life=50.0, embargo=5.0)]
).collect()
for field in ["pred_y", "weight_sum"]:
    a, b = predicted["m"].struct.field(field), built_in["m"].struct.field(field)
    print(f"{field}: {a.count()} rows, {(a == b).sum()} equal to the bit")
```

```text
pred_y: 390 rows, 390 equal to the bit
weight_sum: 400 rows, 400 equal to the bit
```

## Key parameters

Control fixed embargoes, per-row target arrival timestamps, buffer limits, and conformal step scaling with these six parameters:

| parameter | default | effect |
|---|---|---|
| `embargo` (spec) | `None` | Fixed positive delay in clock units (or rows without a clock) between predicting a row and learning its target. |
| `label_clock` (spec) | `None` | Column of per-row target arrival times matching `clock`'s dtype (refused beside `embargo`, `session`, `group_close`, and lag or horizon models). |
| `emit_clocks` (spec) | `False` | Emit `scored_clock` and `learned_clock` on every row to audit causal release timing. |
| `max_held_rows`, `held_overflow` (spec) | `None`, `"refuse"` | Per-group limit on buffered waiting rows; under `label_clock`, `held_overflow="drop_oldest"` evicts the earliest arrival instead of refusing the chunk. |
| `conformal_rate` (spec) | `"auto"` beside `conformal` under `embargo` or `label_clock` | Adaptive conformal step size; `"auto"` shrinks the step as rows wait so bursty misses do not widen intervals, and a number fixes it. |
| `rp.stream.embargo(lf, clock=, delay=)` | `role="_online_role"` | Materializes zero-weight `"predict"` rows at `t` and full-weight `"learn"` rows at `t + delay` on a globally clock-sorted query. |

## Check that it worked

**Under `embargo`, verify that `scored_clock − learned_clock` is at least the embargo on every non-null row.** (`learned_clock` stays null until the first row releases.) This check reruns `fwd` from [Give every row the same delay](#give-every-row-the-same-delay) on `df` (from [Example data](../EXAMPLE-DATA.md)):

```python
rows = rp.ModelBank([fwd]).fit_predict(df).unnest("fwd")
gap = rows.select((pl.col("scored_clock") - pl.col("learned_clock")).min()).item()
print(f"the shortest time from the newest row learned to the row predicted: {gap}")
```

```text
the shortest time from the newest row learned to the row predicted: 0:05:00
```

**Under `label_clock`, inspect `labels_missing` and `labels_dropped` in `bank.summary()`.** Because a lazy query discards its bank upon completion, run through a `ModelBank` directly (`bank = rp.ModelBank([late])`, then `bank.fit(pl.scan_parquet("flights.parquet"))`) to confirm how many rows had missing target times or overflowed `max_held_rows`.

| what you see | what it means | what to do |
|---|---|---|
| `scored_clock − learned_clock` falls short of your forward horizon | `embargo` is too small or `label_clock` precedes true target availability | increase `embargo` or fix the `label_clock` column before re-running |
| refusal naming a row where `label_clock` precedes `clock` | a target arrival timestamp sits earlier than the row's own prediction clock | inspect and repair the offending row's timestamps before the bank |
| chunk refused at `max_held_rows` or `max_state_bytes` | waiting rows exceeded the per-group buffer limit | increase `max_held_rows` or `max_state_bytes`, or set `held_overflow="drop_oldest"` under `label_clock` |
| conformal intervals grow far wider than expected | a fixed `conformal_rate`, such as `0.05` or a spec loaded without the key, overshoots when delayed misses arrive in bursts | set `conformal_rate="auto"` |
| `labels_missing` is non-zero in `bank.summary()` | rows had null, NaN, or out-of-range `label_clock` values and were predicted without buffering | verify whether those rows intentionally lack targets or repair null timestamps |
| `labels_outside_window` is non-zero in `bank.summary()` | under a `window_size`, those labels came when their row had already left the window, so the rows were never learned | lengthen `window_size` past the delays you expect, or accept that the slowest labels never enter the fit |

To construct forward-looking returns or window targets directly in the stream before applying `embargo`, see [Make a target that looks ahead](make-a-target-that-looks-ahead.md). To predict selected rows without ever learning them, pass weight `0` ([Hold a row back](hold-a-row-back.md)).

## Next steps

Extend this workflow with related guides and references:

- [Make a target that looks ahead](make-a-target-that-looks-ahead.md) — build causal forward-horizon targets in Polars or formula targets paired with `embargo`.
- [Hold a row back](hold-a-row-back.md) — predict rows without updating bank state using weight `0`.
- [Put an interval on a prediction](put-an-interval-on-a-prediction.md) — configure `conformal` and `conformal_rate="auto"` on delayed streams.
- [A target that looks ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead) — why forward horizons require explicit embargoes to prevent future leakage.
