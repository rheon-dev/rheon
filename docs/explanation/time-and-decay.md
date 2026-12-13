<!-- kind: explanation -->
# Time and decay

Setting `half_life` controls how quickly a streaming model forgets old observations along a clock. This guide explains how exponential decay works along temporal, integer, or feature clocks, and how `gap_cap` and sessions tame overnight breaks. It also covers why a huge finite half-life differs from `inf`, and how hard windows cut history off cleanly.

**Exponential decay halves every learned row's weight after each `half_life` elapsed along the clock.** A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) names its [clock](../GLOSSARY.md#time) via `clock=`. On every row, the model scales everything learned so far by the decay factor:

$$
w(\Delta t) = 2^{-\Delta t / H}
$$

where $\Delta t$ is the elapsed clock step since the previous non-[skipped](../GLOSSARY.md#the-model-bank-and-what-it-reads) row in that [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) and $H$ is `half_life`. A row one half-life old carries 50% weight, and one three half-lives old carries 12.5%. You can pass the same rate via `lam` (the weight kept over one clock unit, $\lambda = 2^{-1/H}$). Without a clock column, every row advances the clock by 1 unit within its group.

Comparing exponential decay against a hard window ($H = 50$, `window_size=150`) and single-step `gap_cap` clamping illustrates how each rule shapes past-row weights and steady-state `weight_sum`:

![Row weights under exponential decay, hard windows, and gap_cap](../assets/decay-vs-window.svg)

## Decay along the clock

**Clock-based parameters measure clock span, not row count, so forgetting stays consistent across bursts and lulls.** A burst of 100 trades inside one second ages prior history by one second — the same decay as a single trade — while adding 100 rows of new weight. Parameters measured in [clock units](../GLOSSARY.md#time) include `half_life`, `gap_cap`, [`embargo`](../GLOSSARY.md#time), [hard window](../GLOSSARY.md#fitting-a-model) `window_size`, and cadences like `solve_every`. Only a few settings count rows directly, such as `warm_rows`. See [The clock and its units](../MODELS.md#the-clock-and-its-units) for every clock parameter and accepted duration syntax (such as `"10m"`).

**Temporal clocks compute every step in exact integer nanoseconds.** For `Datetime`, `Date`, and `Duration` columns, rheon subtracts integer nanoseconds before converting to seconds. Nanosecond resolution therefore never degrades over multi-year streams, and identical timestamps stored in milliseconds, microseconds, or nanoseconds give identical outputs. Because Polars stores `Datetime` in UTC, time zones and daylight-saving transitions never stretch or fold the clock. Integer nanoseconds restrict `Datetime`/`Date` clocks to years 1677 through 2262, and `Duration` clocks to under ~292 years.

**Integer clocks also evaluate steps and comparisons in exact integers.** Columns typed `Int8` through `Int64` or `UInt8` through `UInt64` compute every clock step, step-back check, `gap_cap`, cadence, hard-window edge, and embargo release in integers before casting to float. An `Int64` epoch-nanosecond clock keeps full nanosecond resolution where a float near 1.8e18 resolves only 256 nanoseconds. Fractional parameters like `gap_cap=0.5` compare at their exact numeric value.

**Invalid clock values raise an error rather than being skipped or rounded.** Because every future decay depends on the clock, a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) cannot skip a bad clock row the way it skips a null feature. Null, NaN, infinite, and out-of-range float clock values (magnitude past `1e100`) are refused by row ([The clock and its units](../MODELS.md#the-clock-and-its-units)).

## The running sums that decay

**Most models compress history into [running sums](../GLOSSARY.md#fitting-a-model), decaying every past row at once with a single multiplication.** For example, `ewridge` stores weighted means and centered co-moments and solves coefficients directly from them. Multiplying the total weight (or decayed sums) by the decay factor ages every prior row simultaneously without storing raw rows. Running statistics take three forms across the library:

| running sum | used by | reason |
|---|---|---|
| exponentially weighted **mean** | most models | stays numerically bounded over streams of any length |
| decayed **sum** | `A` and `b` in `rls`, gradient sums in `ftrl`, and AdaGrad squared-gradient sums in `sgd` | matches each model's native update equations |
| **centered** second moment (weighted Welford) | models storing second moments as means | prevents catastrophic cancellation when features sit far from zero |

**First-order gradient models (`sgd`, `pa`) do not decay their coefficients directly.** Because they step coefficients row by row rather than solving from sums, their `half_life` decays `weight_sum`, feature standardization moments, residual spreads, and AdaGrad gradient sums (for `sgd`), leaving coefficients intact ([Regression models](../models/regression.md)).

## Local fits

**Under a finite half-life, running-sum models track a moving local window that shifts continuously.** With `half_life="10m"`, the fit reflects mainly the past few tens of minutes. Its final [state](../GLOSSARY.md#saving-and-serving) summarizes only the tail of the stream rather than the whole run. Set `coef_every=0` on regressions like `ewridge` to record the drifting coefficient vector on every row (as shown in step 4 of [A first fit](../../README.md#a-first-fit)).

**Total decayed weight levels off at a steady-state ceiling determined by arrival rate and half-life.** For unit-weight rows spaced one clock unit apart with $\lambda = 2^{-1/H}$, total weight $W_\infty$, Kish's effective sample size $n_{\text{kish}}$, and `settled_frac` over elapsed clock span $T$ satisfy:

$$
W_\infty = \frac{1}{1 - \lambda} \approx 1.443\,H, \qquad
n_{\text{kish}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2} = \frac{1 + \lambda}{1 - \lambda} \approx 2.885\,H, \qquad
\text{settled\_frac}(T) = 1 - 2^{-T / H}
$$

At `half_life=50`, `weight_sum` converges to 72.6 while `settled_frac` reaches 0.5 after one half-life and 0.75 after two ([Warm-up gates](../MODELS.md#warm-up-gates)).

### A feature as the clock

**Any sorted numeric feature can serve as `clock=`, turning exponential decay into a one-sided kernel regression.** When $x$ is the clock (and consecutive steps stay below `gap_cap`), a prior row at $x'$ carries weight $2^{-(x - x') / H}$ at $x$. Here `half_life` acts as kernel bandwidth in $x$'s units. Because clocks cannot step back, sort the stream by $x$ before feeding the bank.

**Because the kernel is strictly one-sided, estimates lag where the true curve bends.** Only rows with smaller `x` inform each prediction. Narrower bandwidths track sharp curvature with less lag, while wider bandwidths smooth out more noise ([Fit locally along a feature](../how-to/fit-locally-along-a-feature.md)).

## Gaps, sessions and steps back

Real market feeds include overnight closures, weekends, day boundaries, and late replays where raw clock jumps do not reflect elapsed trading time. Dedicated clock controls handle each case cleanly ([Handle sessions, gaps and steps back](../how-to/handle-sessions-gaps-and-steps-back.md)):

```text
  Day 1 close (16:00)  ═════ 17.5h overnight gap ═════►  Day 2 open (09:30)
   • gap_cap="5m" only:              decays as 5 minutes (carries Day 1 weight)
   • session="day", session_gap="1m": decays as 1 minute across the boundary
   • session="day", session_gap="reset": clears state cleanly at 09:30
```

**`gap_cap` limits single-step decay so long outages or weekends never wipe out history.** Every clocked spec requires `gap_cap`. At a 30-minute half-life, a two-day weekend spans nearly 100 half-lives and would reduce prior weight to zero. Setting `gap_cap="5m"` caps that weekend's decay to five minutes — and caps the step following any stretch of skipped rows too.

**A [session](../GLOSSARY.md#time) column marks deliberate boundaries where raw clock jumps should be overridden.** Whenever the session value changes, rheon replaces the raw clock delta with `session_gap` (still capped by `gap_cap`). Passing `session_gap="reset"` [resets](../GLOSSARY.md#time) model state cleanly at each new session, while `group_close="session"` closes the group on the change without stepping. For fixed daily exchange hours, pair `clock=rp.ops.active_time(...)` with `weight=rp.ops.in_periods(...)`. That strictly increasing open-hours clock avoids tied overnight timestamps while letting the model learn and decay only inside open sessions (and predict without aging outside them).

**Lag-based models flush their row buffers at every [clock break](../GLOSSARY.md#time).** A clock break occurs whenever `gap_cap` truncates a step or the session changes. Flushing buffered lags prevents pairing a row right after an outage or overnight open with a stale pre-break observation. [Window operators](../GLOSSARY.md#fitting-a-model) start over at a break for the same reason: they describe the last few rows or minutes, which a halt interrupts. A fit describes a relation that outlasts a halt, so it keeps what it learned and ages by `gap_cap`.

**Negative clock steps cannot be decayed, so the bank rejects, resets, or skips them.** Running sums hold no row array for inserting out-of-order arrivals, and a negative $\Delta t$ yields $2^{-\Delta t / H} > 1$, amplifying past weights instead of shrinking them. Within a session, any [step back](../GLOSSARY.md#time) causes the bank to refuse the [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) by default. You can override that policy with `restart_after_step_back` (resetting the model on jumps larger than the threshold) or `on_step_back="skip"` (dropping late rows with null outputs and no learning). Clock values that move backward *across* a session change are allowed because `session_gap` replaces the clock delta ([Why you set the row order](chunk-invariance-and-streaming.md#why-you-set-the-row-order)).

## Without a decay

**With decay disabled (`half_life=float("inf")` or `lam=1.0`) and no hard window, solving and accumulating models match full batch fits.** Because their running sums weight every row solely by its row weight, they converge to the exact batch estimate over all rows seen ([The models at a glance](../MODELS.md#the-models-at-a-glance)).

**Without decay, solving and accumulating models produce order-invariant coefficients.** Because addition is commutative, permuting rows leaves their sums unchanged up to floating-point rounding. By contrast, reweighting, stepping, filtering, and testing models still depend on row order even without decay ([the model table](../MODELS.md#the-models-at-a-glance) lists each category and order-sensitive outputs like lags or `lasso`'s `penalty_selected`). Certain spec settings also depend on row order — including hard windows, sessions, weights, and embargoes ([Why you set the row order](chunk-invariance-and-streaming.md#why-you-set-the-row-order); `ModelBank.fit`'s docstring lists all of them). Without a clock column or those settings, forward, reversed, and shuffled streams yield identical coefficients. With a clock column, backward steps are still refused unless `restart_after_step_back` or `on_step_back="skip"` handles them.

**Always use `half_life=float("inf")` — never a huge finite number — to disable decay.** Under `half_life=1e12`, decay still ticks slowly and `settled_frac` stays near zero until ~10¹² clock units pass, keeping any `min_settled_frac` gate permanently closed ([Warm-up gates](../MODELS.md#warm-up-gates)).

The example below verifies order invariance against `numpy.linalg.lstsq` on `df` ([Example data](../EXAMPLE-DATA.md)) and contrasts `inf` with `half_life=1e12`:

```python
# Compare undecayed least squares across three row orders against NumPy's lstsq.
batch = rp.spec.ewridge("batch", targets=["y"], features=["x0", "x1", "x2"],
                        half_life=float("inf"),   # disable clock and decay
                        ridge=0.0)                 # plain OLS instead of the default 1e-6 ridge
for order, rows in [("in order", df), ("reversed", df.reverse()), ("shuffled", df.sample(fraction=1.0, shuffle=True, seed=1))]:
    coef = rp.ModelBank([batch]).fit_predict(rows)["batch"].struct.field("coef")[-1]   # final coefficients
    print(f"{order:<9}", " ".join(f"{c:9.6f}" for c in coef))
design = np.column_stack([np.ones(df.height), df["x0"], df["x1"], df["x2"]])
print(f"{'numpy':<9}", " ".join(f"{c:9.6f}" for c in np.linalg.lstsq(design, df["y"], rcond=None)[0]))

# Contrast inf with a huge finite half-life: settled_frac stays near zero.
huge = rp.spec.ewridge("huge", targets=["y"], features=["x0"], clock="t", half_life=1e12, gap_cap=300.0)
print(f"settled_frac after 399 units of t under half_life=1e12: {rp.ModelBank([huge]).fit_predict(df)['huge'].struct.field('settled_frac')[-1]:.1e}")
```

```text
in order   0.992088  1.994121 -1.007945 -0.026134
reversed   0.992088  1.994121 -1.007945 -0.026134
shuffled   0.992088  1.994121 -1.007945 -0.026134
numpy      0.992088  1.994121 -1.007945 -0.026134
settled_frac after 399 units of t under half_life=1e12: 2.8e-10
```

## A hard window

**Exponential decay never drops a row to zero, whereas a [hard window](../GLOSSARY.md#fitting-a-model) evicts rows completely once they expire.** Three half-lives back, a row still retains 12.5% weight. Setting `window_size` to $W$ assigns exact weight `0` to rows at least $W$ clock units old under the default `closed="right"` (or strictly older than $W$ under `closed="both"`). Age is measured along the post-cap clock (after `gap_cap` and `session_gap`), so a capped weekend ages history by the cap. Snapshot-based hard windows work on `ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal`, and `spectral` (see [A hard window](../MODELS.md#a-hard-window) for models with native `window_size`). Inside the window, rows still decay by `half_life` — or stay equally weighted under `half_life=float("inf")` ([Forget rows past a window](../how-to/forget-rows-past-a-window.md)).

**Hard windows recover cleanly from structural breaks that pure exponential decay drags out.** In `df` ([Example data](../EXAMPLE-DATA.md)), the slope of `ret` on `signal_a` flips from `0.8` to `−0.8` at row 200 (0-indexed). Comparing a 100-row half-life against a flat 100-row hard window shows the hard window locking onto `−0.78` by row 300 while exponential decay still sits at `0.00`:

```python
common = dict(targets=["ret"], features=["signal_a"], clock="t", gap_cap=300.0, coef_every=0)   # record coefficients every row
decayed = rp.spec.ewridge("decayed", half_life=100.0, **common)                              # exponential decay (half-life 100)
windowed = rp.spec.ewridge("windowed", half_life=float("inf"), window_size=100.0, **common)  # flat 100-row hard window
fitted = rp.ModelBank([decayed, windowed]).fit_predict(df)
print("row  decayed  windowed")
for row in [199, 250, 300, 399]:
    beta = [fitted[name].struct.field("coef")[row][1] for name in ("decayed", "windowed")]   # [intercept, signal_a]
    print(f"{row:<4} {beta[0]:7.2f}  {beta[1]:8.2f}")
```

```text
row  decayed  windowed
199     0.77      0.83
250     0.29      0.01
300     0.00     -0.78
399    -0.39     -0.78
```

**Hard-window eviction is exact because decayed sums are linear and subtractable.** Rows learned at or before time $u$ contribute the snapshot $S(u)$ scaled by all subsequent decay factors, so subtracting that scaled snapshot from the running sum $S(t)$ leaves strictly the rows in $(u, t]$:

$$
S_{(u, t]} = S(t) - 2^{-(t - u) / H} S(u)
$$

Models keep a ring buffer of snapshots (every row by default) and evict up to the oldest snapshot inside the window. Setting a coarser `snapshot_every` trades tiny extra eviction for lower memory (discarding slightly more than $W$, never less). Note that subtraction loses floating-point precision when discarded weight dominates retained weight: precision loss is negligible for windows around three half-lives, and grows as `window_size` shrinks toward `half_life`.

**Under a hard window, `weight_sum` counts only active weight inside the window, capping below the unbounded ceiling.** Any `min_weight` gate checks that lower windowed ceiling. The example below compares `ew_cov` with and without a 150-unit hard window at `half_life=50` and `snapshot_every=10` on `df` ([Example data](../EXAMPLE-DATA.md)). Unbounded weight approaches 72.6, while the window retains fraction $1 - 2^{-\text{edge} / 50}$ for an active edge between 140 and 150 units back:

```python
# Compare steady-state weight_sum with and without a 150-unit hard window.
cut = rp.spec.ew_cov(
    "cut", features=["x0", "x1"], clock="t", gap_cap=300.0, half_life=50.0,
    window_size=150.0,             # evict rows 150+ clock units old completely
    snapshot_every=10,             # store one snapshot every 10 clock units
    window_budget={"refuse": 64},  # cap snapshot ring memory at 64 MiB
)
whole = rp.spec.ew_cov("whole", features=["x0", "x1"], clock="t", gap_cap=300.0, half_life=50.0)
# Compare final weight_sum against the theoretical unbounded and windowed bounds.
last = rp.ModelBank([cut, whole]).fit_predict(df).tail(1)
ceiling = 1 / (1 - 0.5 ** (1 / 50))
print(f"no hard window: weight_sum {last['whole'].struct.field('weight_sum')[0]:.2f}, the ceiling {ceiling:.2f}")
print(f"inside the hard window: weight_sum {last['cut'].struct.field('weight_sum')[0]:.2f}, "
      f"between {ceiling * (1 - 0.5 ** (140 / 50)):.2f} and {ceiling * (1 - 0.5 ** (150 / 50)):.2f}")
```

```text
no hard window: weight_sum 72.35, the ceiling 72.64
inside the hard window: weight_sum 63.43, between 62.21 and 63.56
```

## When a row is known, learned and aged

A row carries three times. Its **predict time** is its own clock value: the model predicts the row there, from the rows it has learned. Its **[known time](../GLOSSARY.md#time)** is when its target may be used: the predict time when nothing delays it, the predict time plus [`embargo`](../GLOSSARY.md#time), or the row's `label_clock` value. Its **learn time** is when the bank folds it into the model: just before the first row of weight above 0 at or after the known time is predicted. With no delay a row is learned right after its own prediction. A row's **[age](../GLOSSARY.md#time)**, when another row is predicted, is the clock between the two, where a step longer than `gap_cap` counts as `gap_cap`. The known time and the learn time are never part of an age.

**A delay decides when a row is learned, and nothing else.** Every spec follows eight rules:

1. **Known.** A prediction uses a row's target only if that row has been learned, and no row is learned before its known time. A known time equal to the predicted row's clock counts as known. A row's own target never counts.
2. **Order.** Rows are learned in order of their known times, and rows with equal known times in the order they arrived. With no delay, each row of one instant is learned before the next row of that instant is predicted.
3. **Decay.** A learned row counts `weight * 0.5 ** (age / half_life)`. `weight_sum` leaves out the part of the age every learned row shares, because that shared factor cancels out of every fit whose terms all scale with the data weight. When `ewridge` carries a non-decaying `prior_weight` beside a finite `half_life` or `lam < 1`, the data weight decays to the predicted row's clock while the prior weight does not, so the fit shifts toward the prior across clock gaps and delays.
4. **Window.** A [hard window](../GLOSSARY.md#fitting-a-model) holds the learned rows whose age is under `window_size` (or equal to it under `closed="both"`), and `weight_sum` is their weight. When it holds no row, the prediction is withheld with a reason.
5. **Weight 0.** A row of weight 0 is predicted by the decay and the window at its own clock. It teaches nothing, releases no held row, and moves no clock.
6. **Reach.** A model that forecasts ahead, such as `holt` or `kalman`, forecasts from the newest learned row's clock to the predicted row's clock.
7. **Breaks.** A step longer than `gap_cap`, or a session change, is a [clock break](../GLOSSARY.md#time). Across it a fit keeps what it learned and ages by `gap_cap`. Lags and [window operators](../GLOSSARY.md#fitting-a-model), which describe the last few rows, start over.
8. **Floats.** A delay is checked as a difference of two clock values, never by adding the delay to a clock. On a float clock a sum such as `t + 0.1` rounds, and the rounded value could come before the true instant, so the bank never forms it. A `label_clock` column you build as `clock + delay` on a float clock has already rounded: print `label - clock` and check it is the delay, or give one shared delay as `embargo`.

**The bank does not guard a `label_clock` on a float clock, so check the column you build.** The rounding happens in your column, and to the bank a label that rounded below `clock + delay` is a label known early, which it learns early. A guard would also hold back a correct label that equals a clock value. Print `label - clock` and compare it with the delay you meant:

```python
import polars as pl

# 1. A float clock, and a label time built as clock + 0.1 in a column.
pl.DataFrame({"t": [0.1 * i for i in range(1, 2_001)]}).with_columns(
    label=pl.col("t") + 0.1,
).write_parquet("rows.parquet")

# 2. The delay each row really has, as the bank reads it: label - clock.
delay = pl.scan_parquet("rows.parquet").select(d=pl.col("label") - pl.col("t")).collect()["d"]
print(f"shortest {delay.min()!r}, longest {delay.max()!r}, {(delay != 0.1).sum()} of {delay.len()} not exactly 0.1")
```

```text
shortest 0.09999999999999432, longest 0.10000000000000142, 1999 of 2000 not exactly 0.1
```

Differences in the last digits, as here, are the rounding of float addition and move a fit by nothing a test could see. A difference that is larger, or a label that falls before its own clock, means the column is wrong: the bank refuses a label before its clock, and learns one that is too early before its target is known. For one shared delay, give `embargo` and no column is needed.

For a model that is a sum over rows, the rules fit in one sentence: the fit under any delay is the fit with no delay, less the rows not yet learned.

**Under an embargo, a hard window holds the rows aged from the embargo to `window_size`.** The newest rows are not yet learned, and the oldest have aged out. A `window_size` no longer than the embargo would hold nothing. Each row keeps its own age, so a row whose label time comes late enters the window already old, and a label that arrives after its row is `window_size` old never enters. Where how late a label arrives depends on the target, the fit leans toward the targets that arrive fast, as it does under a `half_life`.

**Windows cut from running sums are cut at the row predicted.** `ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal` and `spectral` keep snapshots of their running sums and read a window as today's sums less the oldest snapshot still inside it. Each read drops the snapshots that have left the window at the row predicted, so the rows read are the learned rows under `window_size` old there, as rule 4 says, and a window with none withholds. A learned row brings a fit's solve due on its cadence (`max_rows_between_solves`, `solve_every`, `ew_cov`'s components under `pca_every`), as without a window. The solve runs at the next read, from the window that read cuts. A read that finds the cut moved since the last solve, with no row learned since, solves again. A row of weight 0, and every row `predict` scores, reads a copy cut at its own time and keeps nothing.

**A non-decaying `prior_weight` under a finite decay solves its fit at the row predicted.** Because `prior_weight` stays fixed while the data weight decays with the clock, the balance between data and prior shifts across clock gaps and embargoes. A learned row still brings solves due on its usual cadence, and the solve runs at the next read with the data weight decayed to that row's clock (while `weight_sum` still reflects the weight before the row's own decay). When the clock alone moves the data share $W / (W + \tau)$ by more than the schedule's share since the last solve, the read solves again at the decayed weight. A row of weight 0, and every row `predict` scores, reads a copy solved at its own clock and leaves the state unchanged.

**Under `label_clock`, rows are learned in the order their labels arrive, and a window still holds them by their own clock.** Where delays differ, a row can be learned after rows younger than it. The window takes it in at its own age, as if it had been learned in its place, and lets it go when that age reaches `window_size`. With one shared delay, `embargo` and a `label_clock` of `clock + delay` give the same outputs to the bit, window or not. A row whose label arrives when the row is already `window_size` old is never learned, and `bank.summary()` counts it in `labels_outside_window`; its served prediction is still scored by the residual diagnostics that keep no window, such as the metrics and the quantiles. The residual spread under a window (`sigma`, and `zscore` and the conformal interval, which read it) holds a row's residual by the row's own clock in the same way. So it describes the rows the fit reads and is empty when the fit's window is. So does `conformal_p`'s window of past scores. A model that keeps sums takes a late row into each snapshot of its window that is younger than the row. On a stream whose delays differ a lot, each late row costs a little more to learn, in proportion to the snapshots it passes.

**A spec that reads another reads a target no earlier than both specs know it.** A `prior_from` parent hands its coefficients to its child as it learns, so the parent's known time must be at or after the child's: the same `embargo` or longer, on the same clock, or the same `label_clock` column. A `seqtest` counts a side's residual when it learns the row itself, so the test's known time must be at or after each side's. The bank compares the two delays directly, never two sums, and refuses a pair that breaks the rule when it is built.

**Each output field is known at its row or at the row's known time.** A pre-target field, such as `pred`, an interval or `weight_sum`, uses nothing from the row's target and may be read on the same row. A post-target field, such as `resid`, `zscore` or the `coef` written after the row is learned, reads the row's target and may be used only from its known time. [What each model writes](../OUTPUTS.md) classes every field.

**Three tools show the times.** `emit_clocks=True` writes each row's `scored_clock`, `learned_clock` and `known_clock`. `bank.explain()` states, for each spec, when a row is predicted, known, learned and aged, in the spec's own columns and units. `bank.check_lookahead(frame)` changes the targets of a sample of rows, one at a time, and reports whether any output moved before that row's known time. `bank.summary()`'s `label_max_age` is the largest age at which a row was learned since the bank was built or loaded, which tells you how old the slowest targets are against `window_size`. It is not saved with the state, so a loaded bank counts from its load.

A target known later than its spec says is a leak none of these can see: a column of forward returns given as a target with no `embargo` reads as known at its row. Build a forward target as a [formula target](../GLOSSARY.md#fitting-a-model), which carries its own known time, or give the embargo its horizon ([Learn targets known late](../how-to/learn-targets-known-late.md)).
