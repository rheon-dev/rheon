<!-- kind: how-to -->
# What you can do with rheon

These four end-to-end recipes show rheon handling realistic streaming workflows on synthetic data with known ground truth, so you can compare every printed result directly against the true values built into the stream.

| task | what it shows |
|---|---|
| [Automate a round of model selection](#automate-a-round-of-model-selection) | Fits exponentially weighted ridge regressions across many factor sets, targets, and [half-lives](GLOSSARY.md#time) (in both clock time and traded volume) alongside a regime detector in one bounded-memory pass. Writes [out-of-sample](GLOSSARY.md#fitting-a-model) residuals, coefficients, online model selections, and regime flags to disk, then scores every slot without loading the output into RAM. |
| [Build a forward-looking signal and resume it](#build-a-forward-looking-signal-and-resume-it) | Computes a forward 5-minute bounded reverse-EWMA target and a backward 5-minute EWMA feature as rows stream past, feeds a first-stage ridge residual into a second-stage robust Huber fit under an [embargo](GLOSSARY.md#time), saves state mid-run, and resumes bit-for-bit in a fresh Python process. |
| [Prediction intervals on late-arriving residuals](#prediction-intervals-on-late-arriving-residuals) | Builds adaptive 90% conformal prediction intervals when targets arrive ~30 seconds late, while flagging significant shifts in both regression coefficients and feature correlations in the same pass. |
| [Measure correlations on tick data](#measure-correlations-on-tick-data) | Estimates correlations across asynchronous tick feeds with unaligned timestamps using refresh-time sampling, avoiding fixed time grids that attenuate true correlation. |
| [Capabilities](#capabilities) | Index of every capability used across the four tasks, linking the step that demonstrates it and its dedicated guide. |

Every recipe reads its input from Parquet files, typically through a lazy [query](GLOSSARY.md#the-model-bank-and-what-it-reads) (a chain of Polars steps that executes only when you collect or sink results). Each query feeds rows through a [model bank](GLOSSARY.md#the-model-bank-and-what-it-reads), which fits a collection of model [specs](GLOSSARY.md#the-model-bank-and-what-it-reads) together in a single pass. Every model predicts each row before learning from it, so every prediction, residual, and diagnostic on this page is strictly [out-of-sample](GLOSSARY.md#fitting-a-model).

## Prerequisites

Each task generates its own synthetic Parquet files locally, so you only need:

- rheon installed with Polars and NumPy via `pip install "rheon[polars,numpy]"`.

## Automate a round of model selection

This workflow fits exponentially weighted ridge regressions across many combinations of factors, targets, and half-lives (measured in both wall-clock time and traded share volume) alongside a factor regime-change detector. Everything executes in one bounded-memory pass over Parquet files that can easily exceed RAM. That single pass writes one output file containing every fit's out-of-sample residuals and coefficients, the best model chosen online on each trade (using only prior trades), and markers showing where factor regimes shifted. From that file, you can check model stability, selection frequency, and regime timing:

- **Many factor sets and targets fitted in one pass:** Five named subsets drawn from ten factors, fitted to two targets across two half-lives on each of two clocks. That produces 20 [grid points](GLOSSARY.md#grids) (parameter combinations), each fitted to both targets from a single read of the input files.
- **Local fits on two different clocks:** Each row's weight halves every [half-life](GLOSSARY.md#time) along its [clock](GLOSSARY.md#time): either elapsed time (30 minutes and 2 hours) or cumulative traded volume (200,000 and 800,000 shares).
- **Online out-of-sample model selection:** On every trade and for each target, rheon selects the grid point with the lowest exponentially weighted out-of-sample squared error on earlier trades.
- **Break and regime monitoring in the same pass:** A coefficient-break test (`emit_breaks`), the online selection history, and a Bayesian changepoint detector (`bocpd`) track stability without extra passes.
- **Bounded-memory streaming and evaluation:** Input spans multiple daily Parquet files with overnight session breaks. Afterward, a **single streaming call** evaluates every [slot](GLOSSARY.md#grids) (each prediction column a spec writes) chunk by chunk, keeping only running totals in memory instead of loading the full output file.

Here is the ground truth planted in the synthetic data:

- `ret_a` has a true coefficient of `0.5` on `f0` throughout all four days, while its coefficient on `f1` jumps from `0` to `0.6` at the market open on `2024-01-04`.
- `ret_b` has constant coefficients throughout: `0.4` on `f3` and `−0.3` on `f4`.
- The remaining six factors (`f2` and `f5` through `f9`) are pure noise.
- At noon on `2024-01-03`, the standard deviation of all ten factors triples.

Follow these steps to build the data, run the model bank, and inspect the results:

1. **Generate four days of synthetic trades, one Parquet file per day.** Each day is a [session](GLOSSARY.md#time) (`day`) containing timestamps, ten factors, two returns, and cumulative daily share volume.
2. **Define two grid specs: one on time and one on volume.** Passing a dictionary of named column lists in `feature_sets`, a list of `half_life` values, and two `targets` builds a [grid](GLOSSARY.md#grids) fitted in one pass. Setting `emit_selected=True` records the online winner for each target on every row. On the time clock, `session="day"` and `session_gap="1m"` treat each overnight break as a 1-minute decay step instead of decaying across the whole night. On the volume clock (`cum_volume`), `half_life`, `gap_cap` (the maximum single-step decay), and `session_gap` are measured in shares, with `session_gap` bridging each day where cumulative volume resets to zero.
3. **Add the stability monitors.** Add a plain ridge spec with `emit_breaks=True` (emitting `break_wald_<target>` to test whether coefficients shifted) and a `bocpd` spec to track how long the current factor regime has persisted.
4. **Stream all files through one lazy query.** Scan `days/*.parquet` with `pl.scan_parquet`, chain `.rheon.fit_predict`, select the columns you need, and write directly to disk with `.sink_parquet("fitted.parquet")` so the output never has to fit in memory.
5. **Summarize selections, break flags, and regime starts by day** using streaming Polars queries over `fitted.parquet`.
6. **Score every slot across both grid specs** with `rp.eval.compare_specs` on a lazy scan of `fitted.parquet`. It reads the file once, chunk by chunk, keeping only per-slot running sums in memory. To cap how many Parquet blocks Polars decodes ahead, see [Cut what Polars reads ahead](how-to/bound-memory.md#cut-what-polars-reads-ahead).

```python
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Four days of trades, one file per day, with the answers planted.
rng = np.random.default_rng(1)
Path("days").mkdir(exist_ok=True)
n = 5_000                                                          # trades a day
for k in range(4):
    # A day of trades at uneven times, 9:30 to 16:00, and the shares each one traded.
    day = date(2024, 1, 2 + k)
    ts = [datetime(2024, 1, 2 + k, 9, 30) + timedelta(seconds=float(s))
          for s in np.cumsum(rng.exponential(23_400 / n, n))]
    volume = np.round(rng.lognormal(6.0, 0.8, n))                  # shares per trade
    # Ten factors, three times as large from noon on 2024-01-03, and two returns on them.
    calm = (k == 0) | ((k == 1) & (np.array(ts) < datetime(2024, 1, 3, 12)))   # True on day one, and on day two before noon
    f = rng.standard_normal((10, n)) * np.where(calm, 1.0, 3.0)    # f[i] is factor f{i}'s value on each trade
    ret_a = 0.5 * f[0] + (0.6 if k >= 2 else 0.0) * f[1] + rng.standard_normal(n)   # f1 joins from 2024-01-04
    ret_b = 0.4 * f[3] - 0.3 * f[4] + rng.standard_normal(n)       # the same loadings every day
    # One row per trade; cum_volume starts again from zero each day, and is the volume spec's clock.
    pl.DataFrame({"ts": ts, "day": day, "volume": volume, "cum_volume": np.cumsum(volume), "ret_a": ret_a, "ret_b": ret_b}
                 | {f"f{i}": f[i] for i in range(10)}).write_parquet(f"days/{day}.parquet")

# 2. The grid: two targets, five named sets of the ten factors, two half-lives in time and two in traded volume.
factors = [f"f{i}" for i in range(10)]
# Each named set is one candidate feature list; its name tags the slots it writes, e.g. pred_ret_a__f0+f1@h30m.
sets = {"f0": ["f0"], "f0+f1": ["f0", "f1"], "f3+f4": ["f3", "f4"], "f0-f4": factors[:5], "f0-f9": factors}
# Shared by both specs: every set is fitted to both targets, and emit_selected adds each row's chosen grid point.
grid = dict(targets=["ret_a", "ret_b"], features=factors, feature_sets=sets, emit_selected=True)
# The time clock: rows age by the time between trades, a step capped at five minutes, and a new day ages them one minute.
on_time = dict(clock="ts", gap_cap="5m", session="day", session_gap="1m")   # a new day ages a fit by one minute
by_time = rp.spec.ewridge("by_time", half_life=["30m", "2h"], **on_time, **grid)   # 5 sets x 2 half-lives = 10 points
# The volume clock: rows age by the shares traded between them, so the half-lives and caps are in shares.
by_volume = rp.spec.ewridge("by_volume", clock="cum_volume", half_life=[200_000.0, 800_000.0],   # in shares
                            gap_cap=20_000.0, session="day", session_gap=1_000.0, **grid)

# 3. The watchers: a test for a break in the coefficients, and the age of the factors' regime.
# A plain ridge on the four planted factors whose break_wald_<target> field tests for moved coefficients.
breaks = rp.spec.ewridge("breaks", targets=["ret_a", "ret_b"], features=["f0", "f1", "f3", "f4"],
                         half_life="30m", emit_breaks=True, **on_time)
regime = rp.spec.bocpd("regime", features=factors[:5], hazard_rows=20_000.0)   # a prior of one change in 20,000 rows

# 4. One streaming query over every file: the bank's output, with the readings to count, written to a file.
field = lambda spec, name: pl.col(spec).struct.field(name)   # each spec writes one column of fields, named after it
(pl.scan_parquet("days/*.parquet")                                # all four days, read in order
   .rheon.fit_predict([by_time, by_volume, breaks, regime])     # every spec fitted in one pass over the rows
   # Keep the two grid specs whole for step 6, and reduce the watchers to the readings counted in step 5.
   .select("ts", "day", "ret_a", "ret_b", "by_time", "by_volume",
           # the grid point the time spec chose on each trade, for each target
           pick_a=field("by_time", "selected_ret_a"), pick_b=field("by_time", "selected_ret_b"),
           # chi2(5)'s 0.01% value: four factors and the intercept
           break_a=field("breaks", "break_wald_ret_a") > 25.7, break_b=field("breaks", "break_wald_ret_b") > 25.7,
           # a regime younger than ten rows, once the detector has read a hundred
           new_regime=(field("regime", "run_mode") < 10) & (field("regime", "weight_sum") > 100))
   .sink_parquet("fitted.parquet"))

# 5. Each day's most chosen sets, and the break test's flags, read from the file as queries.
fitted = pl.scan_parquet("fitted.parquet")
for target in ("a", "b"):
    # Count each day's choices, sort the most chosen first within each day, and keep that one.
    top = (fitted.group_by("day", f"pick_{target}").len().sort("day", "len", descending=[False, True])
           .group_by("day", maintain_order=True).first().collect(engine="streaming"))
    # The break test's flags for the target, by day.
    flags = fitted.group_by("day").agg(pl.col(f"break_{target}").sum(), pl.col("ts").filter(f"break_{target}").min()).sort("day")
    flags = flags.collect(engine="streaming")
    # One line per day: the set chosen most, on how many trades, and the first break flag if any.
    for (day, pick, held), (_, n_flagged, first) in zip(top.iter_rows(), flags.iter_rows()):
        flag = f"flagged from {first:%H:%M:%S}" if n_flagged else "no break"
        print(f"ret_{target} {day}: {pick} on {held:,} trades; {flag}")
# The first young-regime row of each day: where the detector saw a new regime begin.
starts = fitted.filter("new_regime").group_by("day").agg(pl.col("ts").min()).sort("day").collect(engine="streaming")
print("a new regime from " + ", ".join(f"{t:%Y-%m-%d %H:%M:%S}" for t in starts["ts"]))

# 6. Every slot's score in both specs, read from the file's query in one pass, a chunk at a time.
# One row per spec, slot and target with its mse and other scores; sorted so each group's best slot comes first.
scores = rp.eval.compare_specs(fitted, ["by_time", "by_volume"]).sort("spec", "target", "mse")
# Each spec's best grid point for each target, beside the selection made as it ran.
for (spec, target), rows in scores.group_by("spec", "target", maintain_order=True):
    # The lowest mse over the grid (known only after the fact), and the slot that followed each row's choice.
    best, chose = rows.row(0, named=True), rows.filter(slot=f"pred_{target}__selected").row(0, named=True)
    print(f"{spec}, {target}: best {best['slot']} at mse {best['mse']:.3f}, the selection made as it ran {chose['mse']:.3f}")
```

```text
ret_a 2024-01-02: f0@h2h on 2,002 trades; no break
ret_a 2024-01-03: f0@h30m on 2,104 trades; no break
ret_a 2024-01-04: f0+f1@h30m on 3,914 trades; flagged from 09:31:57
ret_a 2024-01-05: f0+f1@h30m on 4,276 trades; flagged from 09:30:02
ret_b 2024-01-02: f3+f4@h2h on 3,419 trades; no break
ret_b 2024-01-03: f3+f4@h2h on 2,051 trades; no break
ret_b 2024-01-04: f3+f4@h2h on 2,754 trades; no break
ret_b 2024-01-05: f3+f4@h2h on 3,111 trades; no break
a new regime from 2024-01-03 12:00:07
by_time, ret_a: best pred_ret_a__f0+f1@h30m at mse 1.043, the selection made as it ran 1.087
by_time, ret_b: best pred_ret_b__f3+f4@h2h at mse 1.007, the selection made as it ran 1.008
by_volume, ret_a: best pred_ret_a__f0+f1@h200000 at mse 1.040, the selection made as it ran 1.082
by_volume, ret_b: best pred_ret_b__f3+f4@h800000 at mse 1.007, the selection made as it ran 1.008
```

**Every planted change shows up right where expected.** On `ret_a`, online selection picks `f0` alone most often during the first two days, then switches to `f0+f1` on `2024-01-04` when `f1`'s true loading jumps to `0.6`. On `ret_b`, it picks `f3+f4` on all four days. The coefficient-break test stays quiet on the first two days, flags `ret_a` at `09:31:57` on `2024-01-04` (less than two minutes after the open), and never false-alarms on `ret_b`. Meanwhile, `bocpd` detects the new volatility regime 7 seconds after noon on `2024-01-03`, and nowhere else.

**Report the online selection's MSE rather than the hindsight-best grid point.** Online selection has slightly higher error than the single best grid point, because the best grid point is known only after the entire stream ends ([Why the best error over a grid is optimistic](explanation/grids-and-instances.md#why-the-best-error-over-a-grid-is-optimistic)). By contrast, `pred_ret_a__selected` picks a model on each trade using strictly earlier trades, giving a realistic measure of live performance. Each grid spec writes 22 slots in total: 20 grid-point predictions (10 points × 2 targets) plus the 2 online selections.

**Individual pieces exist in other libraries, but rheon runs them together in one streaming pass.** scikit-learn evaluates feature subsets in memory (`SequentialFeatureSelector`), statsmodels runs break tests on in-memory arrays (`breaks_cusumolsresid` and `RecursiveLS` CUSUM), and river selects among online models by error (`GreedyRegressor`). Here, all 20 grid points across two targets, online selection, break testing, and regime detection execute inside one lazy query over Parquet files. Every piece runs out-of-sample on both time and volume clocks, respects daily session boundaries, and uses bounded memory regardless of file size.

## Build a forward-looking signal and resume it

This workflow builds both features and forward-looking targets on the fly while data streams from disk. The target is a bounded reverse EWMA of the mid-price over the next five minutes minus the current mid-price. One feature is the current mid-price minus its bounded EWMA over the past five minutes. A first-stage ridge regression predicts an intermediate factor from its inputs, and its out-of-sample residual feeds into a second-stage regression that predicts the forward target. That second stage learns under a 5-minute embargo. Any prediction at time `T` has learned only from rows whose five-minute forward window closed by `T`, never from an unfinished target such as `T − 1`. To handle sudden jumps in price, a robust `huber` regression runs alongside standard `ewridge`. Finally, we save the bank's state partway through the stream and resume in a fresh Python process, verifying that predictions and state continue identically:

- **Forward and backward bounded EWMAs:** A [bounded EWMA](GLOSSARY.md#fitting-a-model) decays weights exponentially along the clock while dropping any row older than `window_size` instead of letting ancient rows linger forever. It runs backward for features and forward (`reverse=True`) for targets over uneven timestamps. Polars' `ewm_mean_by` has no hard cutoff window, and `rolling_mean_by` has no exponential decay. See [How a window operator weighs the rows near each row](WINDOWS.md) for the exact weighting formula.
- **Strict leakage prevention via [embargo](GLOSSARY.md#time):** Holding each row for five minutes before learning guarantees that no model ever learns from a future price move before it has occurred.
- **Two-stage residualization in the same pipeline:** The first-stage ridge fits a factor `d` on its inputs. Its out-of-sample residual captures the factor's independent move unexplained by those inputs and passes directly into the second stage as a feature.
- **Robust estimation alongside ridge:** Comparing `huber` and `ewridge` side by side shows how Huber loss handles rare large price jumps.
- **Bit-for-bit resume across processes:** A separate Python process loads the saved state, skips rows already read (whether learned or still waiting in the embargo buffer), and finishes the run identically to an uninterrupted pass.

Here is the planted ground truth in the synthetic trades:

- Right after each trade, the mid-price (`mid`) moves by `0.5 × flow + 0.3 × e` plus small noise. Here `flow` is the trade's signed size and `e` is the independent component of factor `d`. Because the forward EWMA captures that move, the true coefficients on `flow` and the first-stage residual `resid_d` are `0.5` and `0.3`.
- Factor `d` is the sum of its three observed inputs (`x0`, `x1`, `x2`) plus `e`. Only `d` and `x0`–`x2` are stored on disk, so the first-stage residual recovers `e`.
- The rest of the mid-price path is a random walk, so `stretch` (how far `mid` sits from its past 5-minute bounded EWMA) has zero predictive power (true coefficient `0`).
- Roughly 1 trade in 1,000 is followed by a ±50 jump.

Follow these steps to run the pipeline, save mid-stream, and verify exact resume:

1. **Generate three days of synthetic trades, one Parquet file per day.**
2. **Compute the backward feature and forward target with `.rheon.with_windows`.** `rp.ops.ewm_mean("mid", half_life="1m", window_size="5m")` computes the past 5-minute bounded EWMA; adding `reverse=True` computes the next 5 minutes instead.
3. **Chain the first-stage ridge regression** onto the same lazy query with `.rheon.fit_predict` to regress `d` on `x0`, `x1`, and `x2`.
4. **Extract the first-stage out-of-sample residual** (`resid_d`) from the `factor` output column via `pl.col("factor").struct.field("resid_d")`, then drop the `factor` column.
5. **Stream the engineered features and target to `features.parquet`** using `.sink_parquet` so nothing has to fit in memory.
6. **Build a second-stage model bank with two specs:** `robust` (`huber`) and `ridge` (`ewridge`), both predicting `fwd` from `flow`, `stretch`, and `resid_d` with `embargo="5m"` and `coef_every=0` (emitting coefficients on every row).
7. **Fit the bank on all rows up to noon on day two.**
8. **Save the state with `bank.save("signal.state")`.** The saved file stores both the learned model parameters and the rows still buffered inside the 5-minute embargo.
9. **In a new Python process, load `signal.state` and skip already-processed rows** with `bank.skip_learned`, which drops both rows already learned and rows already buffered for their embargo.
10. **Resume over the remaining rows** with `.rheon.fit_predict(load_state=..., save_state=...)` and sink the output to `served.parquet`.
11. **Run one uninterrupted query over all rows and compare** predictions, saved state bytes, and recovered coefficients against the resumed run and the planted ground truth.

```python
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Three days of trades, one file per day, with the answer planted.
rng = np.random.default_rng(2)
Path("trades").mkdir(exist_ok=True)
n = 4_000                                                          # trades a day
for k in range(3):
    # A day of trades at uneven times, each with its signed size and the factor's inputs and own move.
    day = date(2024, 1, 2 + k)
    ts = [datetime(2024, 1, 2 + k, 9, 30) + timedelta(seconds=float(s))
          for s in np.cumsum(rng.exponential(23_400 / n, n))]
    flow = rng.standard_normal(n)                                  # each trade's signed size
    x = rng.standard_normal((3, n))                                # the factor's three inputs
    e = rng.standard_normal(n)                                     # the factor's own move
    # The mid's move after each trade.
    jumps = np.where(rng.random(n) < 0.001, rng.choice([-50.0, 50.0], n), 0.0)
    step = 0.5 * flow + 0.3 * e + 0.1 * rng.standard_normal(n) + jumps
    mid = 100.0 + np.concatenate([[0.0], np.cumsum(step)[:-1]])    # each trade sees the mid before its move
    # The factor d is the sum of its inputs plus its own move e; e itself is not written, only d and the inputs.
    pl.DataFrame({"ts": ts, "day": day, "flow": flow, "mid": mid, "d": x.sum(axis=0) + e}
                 | {f"x{j}": x[j] for j in range(3)}).write_parquet(f"trades/{day}.parquet")

# 2. The feature and the target, bounded EWMAs over five minutes, back and ahead.
recent = dict(half_life="1m", window_size="5m")                    # weights halve each minute; rows past 5 minutes drop out
# with_windows adds each expression as a column, computed as the rows stream past.
windows = pl.scan_parquet("trades/*.parquet").rheon.with_windows(
    stretch=pl.col("mid") - rp.ops.ewm_mean("mid", **recent),                 # the mid against its last five minutes
    fwd=rp.ops.ewm_mean("mid", **recent, reverse=True) - pl.col("mid"),       # the next five minutes against the mid
    clock="ts", gap_cap="5m",                                             # the windows' clock, and its longest step
)
# 3. The first stage: a ridge of the factor on its inputs, in the same query.
factor = rp.spec.ewridge("factor", targets=["d"], features=["x0", "x1", "x2"], clock="ts", gap_cap="5m", half_life="1h")
staged = windows.rheon.fit_predict([factor])                    # still a query: nothing has run yet
# 4 and 5. Its out-of-sample residual as a column, and the columns written to a file, a chunk at a time.
# resid_d is d minus the ridge's prediction made before learning that row, so it is out-of-sample.
staged.with_columns(pl.col("factor").struct.field("resid_d")).drop("factor").sink_parquet("features.parquet")

# 6. A robust regression and a ridge, each learning a row once its five minutes are known.
common = dict(targets=["fwd"], features=["flow", "stretch", "resid_d"], clock="ts", half_life="2h", gap_cap="5m",
              embargo="5m",       # a row is learned once its five minutes are known
              coef_every=0)       # each fit's coefficients on every row
bank = rp.ModelBank([rp.spec.huber("robust", **common), rp.spec.ewridge("ridge", **common)])   # same settings, two losses
# 7 and 8. Fit up to noon on the second day, and save the state.
bank.fit(pl.scan_parquet("features.parquet").filter(pl.col("ts") < datetime(2024, 1, 3, 12)))   # learns, writes nothing
bank.save("signal.state")                                        # the fits, and the rows still waiting out their embargo
```

Steps 9 through 11 run in a separate Python process, just as they would on another machine that only has the state file and Parquet inputs:

```python
from pathlib import Path

import polars as pl
from rheon import polars as rp

# 9. Load the state, and keep only the rows it has not read.
bank = rp.ModelBank.load("signal.state")
kept = bank.skip_learned(pl.scan_parquet("features.parquet"))   # still a query
# 10. The rest of the rows through the state, which is saved again at the end.
kept.rheon.fit_predict(load_state="signal.state", save_state="signal.state").sink_parquet("served.parquet")
# Row counts of the two files: the resumed run's rows, and all rows; the difference is what the state had read.
resumed, read = (pl.scan_parquet(f).select(pl.len()).collect().item() for f in ("served.parquet", "features.parquet"))
print(f"resumed on {resumed:,} rows, after {read - resumed:,} the state had read")

# 11. One unbroken run over every row, with the same specs, as a query of its own.
(pl.scan_parquet("features.parquet").rheon.fit_predict(bank.specs, save_state="whole.state")
   .sink_parquet("whole.parquet"))
# Each spec's prediction from both runs, lined up row for row: the unbroken run's last rows are the resumed run's.
preds = dict(robust=pl.col("robust").struct.field("pred_fwd"), ridge=pl.col("ridge").struct.field("pred_fwd"))
served = pl.scan_parquet("served.parquet").select(**preds)
whole = pl.scan_parquet("whole.parquet").tail(resumed).select(**{f"{k}_whole": v for k, v in preds.items()})
differ = pl.concat([served, whole], how="horizontal").select(   # rows where the two runs differ, counted as a stream
    sum((~pl.col(k).eq_missing(pl.col(f"{k}_whole"))).sum() for k in preds)).collect(engine="streaming").item()
print(f"the same predictions to the bit: {differ == 0}")
print(f"and the same state, byte for byte: {Path('signal.state').read_bytes() == Path('whole.state').read_bytes()}")
# Each fit's coefficients averaged over the last two days, against the planted 0.5, 0.3 and 0.
last_two_days = pl.scan_parquet("whole.parquet").tail(8_000)      # 4,000 trades a day
for s in ("robust", "ridge"):
    coef = pl.col(s).struct.field("coef")                          # [intercept, flow, stretch, resid_d] on every row
    on_flow, on_stretch, on_resid = (coef.list.get(i) for i in (1, 2, 3))
    # The mean of each coefficient over those rows, and how far the one on flow typically sits from 0.5.
    flow, rms, resid, stretch = last_two_days.select(
        flow=on_flow.mean(), rms=((on_flow - 0.5) ** 2).mean().sqrt(), resid=on_resid.mean(), stretch=on_stretch.mean(),
    ).collect(engine="streaming").row(0)
    print(f"{s}: on flow {flow:.3f}, {rms:.3f} from 0.5 (root mean square); on resid_d {resid:.3f}; on stretch {stretch:.3f}")
```

```text
resumed on 6,494 rows, after 5,506 the state had read
the same predictions to the bit: True
and the same state, byte for byte: True
robust: on flow 0.506, 0.023 from 0.5 (root mean square); on resid_d 0.305; on stretch -0.016
ridge: on flow 0.521, 0.079 from 0.5 (root mean square); on resid_d 0.325; on stretch -0.029
```

**The resumed run matches an uninterrupted run bit for bit.** The second process loads the noon state, skips the 5,506 rows already processed, and reproduces both the exact floating-point predictions and the exact final state bytes of a single continuous pass. State files are portable across macOS, Windows, and Linux. When resumed on a different OS, predictions match within `1e-12 × (1 + |value|)` because platform math libraries can round the final bit differently ([Resume from a saved state](how-to/resume-from-a-saved-state.md#check-that-it-worked)).

**Huber regression stays close to the true coefficients through jumps, while ridge gets pulled off course.** Averaged across the final two days, `huber` estimates `0.506` on `flow` and `0.305` on `resid_d` (versus the planted `0.5` and `0.3`). Its root-mean-square distance from `0.5` on `flow` is `0.023`, compared to `0.079` for `ewridge`. Because a single ±50 jump falls inside the 5-minute forward window of roughly fifty trades, squared error pulls the ridge coefficients sharply away, whereas `huber` down-weights large residuals.

**Combining these pieces in one streaming pipeline avoids fragile glue code.** Both Polars (`rolling_mean` with `weights=`) and pandas (`rolling(n, win_type="exponential")`) bound exponential averages by row count rather than elapsed time. Pandas rejects `win_type` on time windows, and Polars requires writing a custom weighted aggregation inside `rolling`. Meanwhile, river's `progressive_val_score` supports delayed targets (`delay=`), but lacks time-bounded EWMAs. With rheon, the forward and backward bounded EWMAs, embargo, two-stage residualization, robust regression, and exact resume all run in one disk-to-disk streaming workflow.

## Prediction intervals on late-arriving residuals

When a model's target is not revealed until ~30 seconds after prediction time, standard online prediction intervals tend to oscillate and widen unnecessarily. This workflow builds a 90% conformal prediction interval that adapts to delayed feedback. In the same pass, it also flags statistically significant breaks in regression coefficients and shifts in feature correlation, checked against planted changes:

- **Adaptive conformal intervals under delayed feedback:** Setting `conformal=0.9`, `label_clock`, and `conformal_rate="auto"` updates intervals as each target arrives and scales the step size automatically based on how many predictions are still waiting for targets.
- **Per-row coefficient break testing:** `emit_breaks=True` tests on every row whether the regression coefficients have shifted.
- **Feature correlation monitoring:** `corrchange` watches the feature pair and flags when their correlation changes.
- **Simulated ground truth for detector validation:** `rp.sim.regimes` generates multi-regime feature streams with known transition points so you can verify detections directly.

Here is the planted ground truth in the synthetic stream:

- Trades arrive every ~0.1 seconds on average, with heavy-tailed target noise (scaled Student-t with 3 degrees of freedom).
- Each row's target becomes known 25 to 35 seconds after prediction time (`known`).
- The correlation between `x_1` and `x_2` alternates between `0` and `0.7` every 5,000 rows (four blocks across 20,000 rows).
- The regression slope on `x_2` flips from `+0.5` to `−0.5` at row 10,000.

Follow these steps to simulate the stream, fit the models, and verify interval width and detector accuracy:

1. **Simulate feature levels with `rp.sim.regimes`**, which returns both the rows and each row's ground-truth regime block.
2. **Convert levels to first differences with `diff()`**, because correlation change detectors operate on increments.
3. **Add trade timestamps (`ts`), the heavy-tailed target (`y`), and per-row target arrival times (`known`).**
4. **Write the stream to `live.parquet`.**
5. **Configure two `ewridge` specs with `label_clock="known"` and `conformal=0.9`:** `model` uses `conformal_rate="auto"` plus `emit_breaks=True`, while `fixed` keeps the default step size (`0.05`) for comparison.
6. **Add a `corrchange` spec** watching `x_1` and `x_2` sequentially.
7. **Run the model bank lazily over `live.parquet`** and write coverage flags, interval half-widths, break flags, and correlation flags to `watched.parquet` with `.sink_parquet`.
8. **Measure empirical coverage and mean half-width** for both conformal specs after the first five half-lives (`t >= 10_000`).
9. **Count coefficient-break flags** before row 10,000 (false alarms) and find the first detection after the slope flips.
10. **Find the first correlation flag in each regime block.** Block 0 has no change (any flag there is a false alarm); blocks 1 through 3 each begin with a planted shift.

```python
from datetime import datetime

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. The features' levels, and the regime of each row.
sim = rp.sim.regimes(2, states=[0.0, 0.7], transition=[[0.0, 1.0], [1.0, 0.0]],
                     n_blocks=4, rows_per_block=5_000, seed=4)   # the correlation takes turns every 5,000 rows
rng = np.random.default_rng(4)
n = sim["rows"].height                                             # 20,000 rows: four blocks of 5,000
slope = pl.when(pl.col("t") < 10_000).then(0.5).otherwise(-0.5)   # x_2's slope flips at row 10,000
# Attach each row's block, then build the stream's columns one step at a time.
(sim["rows"].join(sim["truth_rows"].select("t", "block"), on="t")
   .with_columns(pl.col("x_1", "x_2").diff().fill_null(0.0))        # 2. the levels' changes
   # 3. A trade every 0.1 s on average, the target with heavy-tailed noise, and when each target becomes known.
   .with_columns(ts=pl.lit(datetime(2024, 1, 2, 9, 30)) + pl.duration(microseconds=pl.lit(np.cumsum(rng.exponential(1e5, n)).astype(np.int64))))
   .with_columns(y=pl.col("x_1") + slope * pl.col("x_2") + pl.lit(rng.standard_t(3, n) / np.sqrt(3.0)),
                 known=pl.col("ts") + pl.duration(milliseconds=pl.lit(rng.uniform(25_000, 35_000, n).astype(np.int64))))
   .write_parquet("live.parquet"))                                  # 4.

# 5. The model, its intervals and its break test; and the same model at the default step.
live = dict(targets=["y"], features=["x_1", "x_2"], clock="ts", gap_cap="1s", half_life="200s",
            label_clock="known",                  # each row is learned when its target is known, 25 to 35 s later
            conformal=0.9)                        # an interval meant to cover 90% of the targets
model = rp.spec.ewridge("model", **live, conformal_rate="auto",   # a step that shrinks as more targets wait
                        emit_breaks=True)                         # a per-row test of whether the coefficients moved
fixed = rp.spec.ewridge("fixed", **live)          # the default step, 0.05
# 6. A watcher of the features' correlation.
watch = rp.spec.corrchange("watch", features=["x_1", "x_2"], kind="sequential",
                           window_rows=300,       # the history the rows after it are monitored against
                           monitor_rows=2_000)    # the rows monitored after each history
# 7. The query, run a chunk at a time, with the readings to count written to a file.
field = lambda spec, name: pl.col(spec).struct.field(name)   # each spec writes one column of fields, named after it
(pl.scan_parquet("live.parquet").rheon.fit_predict([model, fixed, watch])
   # Per spec: did the interval [lo_y, hi_y] cover the target, and its half-width.
   .select("t", "block",
           **{f"covered_{s}": pl.col("y").is_between(field(s, "lo_y"), field(s, "hi_y")) for s in ("model", "fixed")},
           **{f"width_{s}": (field(s, "hi_y") - field(s, "lo_y")) / 2 for s in ("model", "fixed")},
           broke=field("model", "break_wald_y") > 21.1,   # chi2(3)'s 0.01% value: two features and the intercept
           flag=field("watch", "flag"))                    # True on a row where corrchange flags a change
   .sink_parquet("watched.parquet"))
watched = pl.scan_parquet("watched.parquet")

# 8. Each interval's coverage and mean half-width, past the first five half-lives.
for s in ("model", "fixed"):
    # The share of rows whose target fell inside the interval, and the interval's mean half-width.
    covered, width = watched.filter(pl.col("t") >= 10_000).select(f"covered_{s}", f"width_{s}").mean().collect(engine="streaming").row(0)
    print(f"{s}: covered {covered:.3f} of the targets, half-width {width:.2f}")
# 9. The break test's flags before the slope flipped, and its first after.
# Of the flagged rows: how many fell before the flip (false alarms), and the first one after it.
before, first = watched.filter("broke").select(
    before=(pl.col("t") < 10_000).sum(), first=pl.col("t").filter(pl.col("t") >= 10_000).min()).collect(engine="streaming").row(0)
print(f"break test: {before} flags before row 10000, the first after it at row {first:.0f}")
# 10. Each block's first row and first correlation flag: the first block holds no change.
# Per block: its first row (where the planted change is), its first flag, and its number of flags.
blocks = watched.group_by("block").agg(start=pl.col("t").min(), flagged=pl.col("t").filter("flag").min(), flags=pl.col("flag").sum())
for block, start, flagged, flags in blocks.sort("block").collect(engine="streaming").iter_rows():
    if block == 0:
        print(f"flags before any change: {flags}")
    else:
        print(f"correlation changed at row {start:.0f}: " + (f"flagged at row {flagged:.0f}" if flagged is not None else "missed"))
```

```text
model: covered 0.904 of the targets, half-width 1.56
fixed: covered 0.889 of the targets, half-width 3.50
break test: 0 flags before row 10000, the first after it at row 10474
flags before any change: 0
correlation changed at row 5000: flagged at row 5110
correlation changed at row 10000: flagged at row 10074
correlation changed at row 15000: missed
```

**Both intervals achieve ~90% coverage, but the adaptive step is less than half as wide (`1.56` vs. `3.50`).** At any instant, roughly 300 trades (the past 30 seconds) are waiting for their targets. With a fixed `0.05` step, delayed misses cause the interval width to overshoot and swing back and forth, inflating its average width. Setting `conformal_rate="auto"` shrinks the step size as more predictions queue up for feedback. See [Keep the coverage when targets arrive late](how-to/put-an-interval-on-a-prediction.md#keep-the-coverage-when-targets-arrive-late) for measurements across more streams.

**Neither detector triggers a false alarm, and the one missed correlation shift comes down to baseline alignment.** Because post-flip targets arrive ~30 seconds late (~300 trades), the break test triggers at row 10,474 (474 rows after the slope flips at row 10,000), with zero false alarms beforehand. `corrchange` catches the shifts at rows 5,000 and 10,000 with zero false alarms in block 0, and misses row 15,000. That third shift landed just 25 rows into a new 300-row baseline window. Because that was too brief for the baseline's constancy check to catch it, the monitoring window that followed sat entirely inside the new regime. See [Test a detector on known truth](how-to/test-a-detector-on-known-truth.md) to benchmark false-alarm rates across many simulated streams.

**Existing conformal libraries do not scale step size by pending delayed targets.** MAPIE's adaptive conformal inference uses a fixed user-chosen `gamma`, Salesforce's `online_conformal` (FACI) learns a step per horizon from misses, and river's `RegressionJackknife` uses quantiles of past residuals. Checked on `2026-11-08`, none of the three adapts its step size to the count of targets currently in flight. In rheon, delay-aware intervals, coefficient break testing, and correlation monitoring all run inside the same pass as the model itself.

## Measure correlations on tick data

Estimating correlation from asynchronous tick feeds with unaligned timestamps is tricky. Sampling onto a fine fixed time grid introduces artificial zeros whenever an asset did not trade, washing out real correlation. Refresh-time sampling handles asynchronous timestamps automatically:

- **Streaming refresh-time alignment:** `rp.stream.refresh_time` emits a new *refresh time* whenever every tracked series has ticked at least once since the previous refresh time, and an `ew_cov` model computes correlations directly on those aligned moves.

In this synthetic example, three assets share a common random walk plus equally sized independent random walks, so the true return correlation between every pair is `0.5`.

Follow these steps to compare refresh-time sampling against a fixed `0.1`-unit grid:

1. **Generate asynchronous trade ticks for three assets** (`AAA`, `BBB`, `CCC`) and write them to a single clock-ordered Parquet file (`ticks.parquet`).
2. **Align the stream onto refresh times** with `rp.stream.refresh_time`.
3. **Compute each asset's price change** between consecutive refresh times.
4. **Estimate pairwise correlations** with an `ew_cov` spec (`half_life=float("inf")` weights every aligned interval equally).
5. **Compare against a fixed grid** that snapshots each asset's last price every `0.1` clock units via as-of joins and correlates those grid changes.

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Three prices that share one move, each traded at times of its own, about once a clock unit.
rng = np.random.default_rng(1)
shared = np.cumsum(rng.normal(0.0, 0.1, 200_000))           # a hidden path, 0.01 clock units a step
names = ["AAA", "BBB", "CCC"]
frames = []                                                      # one frame of trades per series
for s in names:
    # The series' price, plus a move of its own as large, and the times it trades.
    price = shared + np.cumsum(rng.normal(0.0, 0.1, 200_000))
    t = np.cumsum(rng.exponential(1.0, 2_100))                   # trade times, about one per clock unit
    t = t[t < 2_000]
    # Each trade's price is the series' price at that time on the 0.01-unit grid.
    frames.append(pl.DataFrame({"symbol": s, "t": t, "px": price[(t * 100).astype(int)]}))
pl.concat(frames).sort("t").write_parquet("ticks.parquet")      # one stream: every series' trades in time order

# 2 to 4. The series on refresh times, their changes, and the changes' correlations.
# One row per refresh time, with each series' last price by then in <symbol>_value.
refresh = rp.stream.refresh_time(pl.scan_parquet("ticks.parquet"), series="symbol", names=names, clock="t", value="px")
# Each series' change since the previous refresh time.
moves = refresh.select("time_refresh", *(pl.col(f"{s}_value").diff().alias(s) for s in names))
# The changes' correlations over the whole stream: an infinite half-life weighs every row alike.
comove = rp.spec.ew_cov("comove", features=names, stats=["corr"], clock="time_refresh", gap_cap=10.0, half_life=float("inf"))
last = moves.rheon.fit_predict([comove]).select(pl.col("comove").last()).collect().item()   # the last row's struct
pairs = [("AAA", "BBB"), ("AAA", "CCC"), ("BBB", "CCC")]
print("planted 0.5; on the refresh times: " + ", ".join(f"{last[f'corr_{a}_{b}']:.2f}" for a, b in pairs))
# 5. Each series' last price every 0.1 clock units, and the correlations of its changes there.
every = pl.LazyFrame({"t": np.arange(0.0, 2_000.0, 0.1)})        # a regular grid of times
for s in names:                                                  # builds the query: one as-of join per series
    every = every.join_asof(pl.scan_parquet("ticks.parquet").filter(symbol=s).select("t", pl.col("px").alias(s)), on="t")
# The changes between grid times, and their correlations; most grid steps see no trade, so most changes are 0.
corr = (every.select(pl.col(names).diff()).drop_nulls()
        .select(pl.corr(a, b).alias(f"{a}_{b}") for a, b in pairs).collect(engine="streaming").row(0))
print("read every 0.1: " + ", ".join(f"{c:.2f}" for c in corr))

```

```text
planted 0.5; on the refresh times: 0.34, 0.32, 0.36
read every 0.1: 0.01, 0.02, 0.02
```

**Refresh-time sampling recovers two-thirds of the true `0.5` correlation (`0.32`–`0.36`), whereas sampling every `0.1` clock units collapses it to `0.01`–`0.02`.** At that high fixed frequency, most intervals contain no trade for a given asset, filling the series with zero changes that rarely align across assets. See [Series that tick at their own times](explanation/asynchronous-series.md) for why asynchronous sampling biases correlation downward and [the two ways out](explanation/asynchronous-series.md#the-two-ways-out).

**Refresh-time sampling runs directly as a streaming Parquet query.** Neither Polars nor pandas provides refresh-time alignment; Python's `hfhd` and R's `highfrequency` packages do, but require loading series into memory first. With rheon, both the refresh grid and the correlations on those aligned rows run lazily over Parquet files.

## Capabilities

Look up any capability here to jump straight to the step that demonstrates it or the dedicated guide that documents it. For a one-line reference to every model, function, and parameter in rheon, see [the feature index](FEATURES.md).

| capability | what it gives you | shown in | guide |
|---|---|---|---|
| forward-looking bounded EWMA target | exponentially weighted mean of future rows up to a hard clock cutoff, minus the current value | [build a signal](#build-a-forward-looking-signal-and-resume-it), step 2 | [Make a target that looks ahead](how-to/make-a-target-that-looks-ahead.md) |
| backward-looking bounded EWMA feature | distance from a recent weighted mean with observations older than the window dropped | [build a signal](#build-a-forward-looking-signal-and-resume-it), step 2 | [Make features that look back over the stream](how-to/make-window-features.md) |
| `embargo` | predicts each row immediately and waits to learn until its target is known, preventing future leakage | [build a signal](#build-a-forward-looking-signal-and-resume-it), step 6 | [Learn targets known late](how-to/learn-targets-known-late.md) |
| two-stage regression | feeds a first-stage model's out-of-sample residual directly as a feature into a second-stage model | [build a signal](#build-a-forward-looking-signal-and-resume-it), steps 3 to 6 | [Fit on factor residuals](how-to/fit-on-factor-residuals.md) |
| half-lives in time or traded volume | local fits decaying along any sorted clock, with sessions and gap caps in that clock's units | [model selection](#automate-a-round-of-model-selection), step 2 | [Handle sessions, gaps and steps back](how-to/handle-sessions-gaps-and-steps-back.md) |
| multi-spec factor and target grids | fits every feature set and half-life across multiple targets and specs in a single read | [model selection](#automate-a-round-of-model-selection), step 2 | [Grids, instances and slots](explanation/grids-and-instances.md) |
| single-pass break and regime monitoring | runs coefficient break tests, online selection tracking, and regime age alongside the models | [model selection](#automate-a-round-of-model-selection), steps 2 to 5 | [Detect a break](how-to/detect-a-break.md) |
| online out-of-sample model selection | selects the grid point with the lowest exponentially weighted prior error on every row | [model selection](#automate-a-round-of-model-selection), step 2 | [Choose among a grid's settings as the stream runs](how-to/choose-among-a-grid-online.md) |
| streaming evaluation of large outputs | scores every slot in one lazy pass chunk by chunk without loading the output file into RAM | [model selection](#automate-a-round-of-model-selection), step 6 | [Score an output too large to hold](how-to/evaluate-an-output-frame.md#score-an-output-too-large-to-hold) |
| robust regression | down-weights large residuals so sudden jumps do not pull coefficients off course | [build a signal](#build-a-forward-looking-signal-and-resume-it), step 6 | [The robust scale](explanation/robust-scale.md) |
| exact process-to-process resume | loads saved state in a new process, skips already-read rows, and continues identically | [build a signal](#build-a-forward-looking-signal-and-resume-it), steps 8 to 11 | [Resume from a saved state](how-to/resume-from-a-saved-state.md) |
| prediction intervals for delayed targets | conformal intervals whose step size adapts to the number of pending targets | [intervals](#prediction-intervals-on-late-arriving-residuals), steps 5 and 8 | [Put an interval on a prediction](how-to/put-an-interval-on-a-prediction.md) |
| per-row coefficient break tests | tests on every row whether regression coefficients have shifted significantly | [intervals](#prediction-intervals-on-late-arriving-residuals), steps 5 and 9 | [Detect a break](how-to/detect-a-break.md) |
| feature correlation change detector | flags shifts in how features co-move over time | [intervals](#prediction-intervals-on-late-arriving-residuals), steps 6 and 10 | [Detect a break](how-to/detect-a-break.md#watch-the-features-correlations-with-corrchange) |
| detector validation against known truth | simulates streams with planted regime switches and checks detections against ground truth | [intervals](#prediction-intervals-on-late-arriving-residuals), steps 1 and 10 | [Test a detector on known truth](how-to/test-a-detector-on-known-truth.md) |
| correlations from asynchronous ticks | aligns unaligned tick feeds on refresh times before estimating correlations | [tick data](#measure-correlations-on-tick-data), steps 2 to 4 | [Align series that tick at their own times](how-to/align-series-that-tick-at-their-own-times.md) |
