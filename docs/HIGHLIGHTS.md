<!-- kind: how-to -->
# What you can do with rheon

These four end-to-end recipes show rheon solving realistic streaming workflows on synthetic Parquet data with planted ground truth, so you can verify every printed number directly against the true values.

| task | what it demonstrates |
|---|---|
| [Automate a round of model selection](#automate-a-round-of-model-selection) | Fits 20 ridge [grid points](GLOSSARY.md#grids) across two targets on both time and volume [clocks](GLOSSARY.md#time) alongside break and regime monitors in one bounded-memory pass, then evaluates every [slot](GLOSSARY.md#grids) lazily from disk. |
| [Build a forward-looking signal and resume it](#build-a-forward-looking-signal-and-resume-it) | Computes forward and backward 5-minute [bounded EWMAs](GLOSSARY.md#fitting-a-model) on the fly, chains a first-stage ridge residual into an embargoed second-stage `huber` vs. `ewridge` fit, and resumes bit-for-bit in a fresh Python process. |
| [Prediction intervals on late-arriving residuals](#prediction-intervals-on-late-arriving-residuals) | Builds adaptive 90% conformal intervals under ~30-second target delays alongside coefficient-break tests and feature-correlation monitoring in one pass. |
| [Measure correlations on tick data](#measure-correlations-on-tick-data) | Aligns asynchronous tick feeds via streaming refresh-time sampling and estimates pairwise correlations lazily, avoiding fixed-grid attenuation. |
| [Capabilities](#capabilities) | Index of all 16 capabilities exercised across the four recipes, linking each code step and its dedicated guide. |

Every recipe scans Parquet files lazily through a Polars [query](GLOSSARY.md#the-model-bank-and-what-it-reads) and feeds rows through a [model bank](GLOSSARY.md#the-model-bank-and-what-it-reads) of one or more [specs](GLOSSARY.md#the-model-bank-and-what-it-reads). Because every model predicts each row before learning from it, all predictions, residuals, and diagnostics stay strictly [out-of-sample](GLOSSARY.md#fitting-a-model).

## Prerequisites

Each recipe writes its own synthetic Parquet files locally, so you only need:

- rheon installed with Polars and NumPy via `pip install "rheon[polars,numpy]"`.

## Automate a round of model selection

This workflow fits 20 exponentially weighted ridge [grid points](GLOSSARY.md#grids) across two targets in one bounded-memory pass over multi-day Parquet files. It pairs 5 factor subsets with 2 [half-lives](GLOSSARY.md#time) on wall-clock time (`30m` and `2h`) and 2 on cumulative volume (`200,000` and `800,000` shares), crossing overnight [session](GLOSSARY.md#time) breaks along each [clock](GLOSSARY.md#time). In the same pass, `emit_selected`, `emit_breaks`, and `bocpd` switch factors when `f1` activates, flag the break in under two minutes (`09:31:57`), and catch a 3× volatility jump in 7 seconds (`12:00:07`). Afterward, `rp.eval.compare_specs` scores every [slot](GLOSSARY.md#grids) lazily chunk by chunk without loading `fitted.parquet` into RAM (to cap Parquet decoding ahead, see [Cut what Polars reads ahead](how-to/bound-memory.md#cut-what-polars-reads-ahead)).

| series / event | planted ground truth |
|---|---|
| `ret_a` | `0.5 × f0` across all 4 days; `f1` jumps from `0` to `0.6` at the `2024-01-04` open |
| `ret_b` | constant `0.4 × f3 − 0.3 × f4` across all 4 days |
| `f2`, `f5`–`f9` | pure noise (zero true loading) |
| factor volatility | standard deviation of all 10 factors triples at `2024-01-03 12:00` |

```python
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Generate four days of synthetic trades (one Parquet file per day) with planted ground truth.
rng = np.random.default_rng(1)
Path("days").mkdir(exist_ok=True)
n = 5_000                                                          # trades per day
for k in range(4):
    # Simulate irregular trade timestamps (09:30 to 16:00) and share volumes.
    day = date(2024, 1, 2 + k)
    ts = [datetime(2024, 1, 2 + k, 9, 30) + timedelta(seconds=float(s))
          for s in np.cumsum(rng.exponential(23_400 / n, n))]
    volume = np.round(rng.lognormal(6.0, 0.8, n))                  # shares per trade
    # Ten factors whose standard deviation triples at 2024-01-03 12:00, plus two target returns.
    calm = (k == 0) | ((k == 1) & (np.array(ts) < datetime(2024, 1, 3, 12)))   # True before noon on day 2
    f = rng.standard_normal((10, n)) * np.where(calm, 1.0, 3.0)    # shape (10, n): one row per factor
    ret_a = 0.5 * f[0] + (0.6 if k >= 2 else 0.0) * f[1] + rng.standard_normal(n)   # f1 turns on at the 2024-01-04 open
    ret_b = 0.4 * f[3] - 0.3 * f[4] + rng.standard_normal(n)       # constant loadings across all 4 days
    # Write one file per day; cum_volume resets daily and serves as the volume clock.
    pl.DataFrame({"ts": ts, "day": day, "volume": volume, "cum_volume": np.cumsum(volume), "ret_a": ret_a, "ret_b": ret_b}
                 | {f"f{i}": f[i] for i in range(10)}).write_parquet(f"days/{day}.parquet")

# 2. Define two grid specs: 5 factor subsets x 2 targets x 2 half-lives on time and volume clocks.
factors = [f"f{i}" for i in range(10)]
# Named feature subsets tag their output slots (for example, pred_ret_a__f0+f1@h30m).
sets = {"f0": ["f0"], "f0+f1": ["f0", "f1"], "f3+f4": ["f3", "f4"], "f0-f4": factors[:5], "f0-f9": factors}
# Shared grid settings; emit_selected records each row's online winner for each target.
grid = dict(targets=["ret_a", "ret_b"], features=factors, feature_sets=sets, emit_selected=True)
# Time clock: cap single-step decay at 5m and treat overnight session breaks as 1m.
on_time = dict(clock="ts", gap_cap="5m", session="day", session_gap="1m")   # overnight break decays as 1m
by_time = rp.spec.ewridge("by_time", half_life=["30m", "2h"], **on_time, **grid)   # 5 sets x 2 half-lives = 10 grid points
# Volume clock: half-lives, gap_cap, and session_gap are measured in traded shares.
by_volume = rp.spec.ewridge("by_volume", clock="cum_volume", half_life=[200_000.0, 800_000.0],   # in shares
                            gap_cap=20_000.0, session="day", session_gap=1_000.0, **grid)

# 3. Add stability monitors: a coefficient-break test and a Bayesian changepoint detector.
# Plain ridge emitting per-row Wald statistics (break_wald_<target>) for coefficient shifts.
breaks = rp.spec.ewridge("breaks", targets=["ret_a", "ret_b"], features=["f0", "f1", "f3", "f4"],
                         half_life="30m", emit_breaks=True, **on_time)
regime = rp.spec.bocpd("regime", features=factors[:5], hazard_rows=20_000.0)   # prior: one regime change per 20,000 rows

# 4. Stream all four daily files through the model bank and sink outputs directly to disk.
field = lambda spec, name: pl.col(spec).struct.field(name)   # helper to extract one field from a spec's output column
(pl.scan_parquet("days/*.parquet")                                # scan all four daily files in order
   .rheon.fit_predict([by_time, by_volume, breaks, regime])     # fit all four specs in a single pass
   # Keep full grid outputs for step 6 and extract monitor flags for step 5.
   .select("ts", "day", "ret_a", "ret_b", "by_time", "by_volume",
           # online grid point chosen on each trade for each target
           pick_a=field("by_time", "selected_ret_a"), pick_b=field("by_time", "selected_ret_b"),
           # 0.01% chi2(5) threshold (4 factors + intercept)
           break_a=field("breaks", "break_wald_ret_a") > 25.7, break_b=field("breaks", "break_wald_ret_b") > 25.7,
           # flag regime age < 10 rows once bocpd has passed 100 rows of warm-up
           new_regime=(field("regime", "run_mode") < 10) & (field("regime", "weight_sum") > 100))
   .sink_parquet("fitted.parquet"))

# 5. Summarize daily top selections, break flags, and regime shifts lazily from disk.
fitted = pl.scan_parquet("fitted.parquet")
for target in ("a", "b"):
    # Find the most frequently selected grid point per day.
    top = (fitted.group_by("day", f"pick_{target}").len().sort("day", "len", descending=[False, True])
           .group_by("day", maintain_order=True).first().collect(engine="streaming"))
    # Count break flags and find the first flagged timestamp per day.
    flags = fitted.group_by("day").agg(pl.col(f"break_{target}").sum(), pl.col("ts").filter(f"break_{target}").min()).sort("day")
    flags = flags.collect(engine="streaming")
    # Print each day's dominant grid point and first break timestamp.
    for (day, pick, held), (_, n_flagged, first) in zip(top.iter_rows(), flags.iter_rows()):
        flag = f"flagged from {first:%H:%M:%S}" if n_flagged else "no break"
        print(f"ret_{target} {day}: {pick} on {held:,} trades; {flag}")
# Find the first timestamp where bocpd flags a new regime.
starts = fitted.filter("new_regime").group_by("day").agg(pl.col("ts").min()).sort("day").collect(engine="streaming")
print("a new regime from " + ", ".join(f"{t:%Y-%m-%d %H:%M:%S}" for t in starts["ts"]))

# 6. Score every slot across both grid specs in one streaming pass over fitted.parquet.
# Compute per-slot MSE lazily and sort best-first within each spec and target.
scores = rp.eval.compare_specs(fitted, ["by_time", "by_volume"]).sort("spec", "target", "mse")
# Compare the hindsight-best grid point against online selection for each spec and target.
for (spec, target), rows in scores.group_by("spec", "target", maintain_order=True):
    # Lowest overall MSE (known only in hindsight) vs. online out-of-sample selection MSE.
    best, chose = rows.row(0, named=True), rows.filter(slot=f"pred_{target}__selected").row(0, named=True)
    print(f"{spec}, {target}: best {best['slot']} at mse {best['mse']:.3f}, the selection made as it ran {chose['mse']:.3f}")
```

```text
ret_a 2024-01-02: f0@h2h on 2,774 trades; no break
ret_a 2024-01-03: f0@h2h on 2,883 trades; no break
ret_a 2024-01-04: f0+f1@h30m on 4,980 trades; flagged from 09:31:57
ret_a 2024-01-05: f0+f1@h30m on 4,132 trades; flagged from 09:30:02
ret_b 2024-01-02: f3+f4@h2h on 4,696 trades; no break
ret_b 2024-01-03: f3+f4@h2h on 3,474 trades; no break
ret_b 2024-01-04: f3+f4@h2h on 4,984 trades; no break
ret_b 2024-01-05: f3+f4@h2h on 4,902 trades; no break
a new regime from 2024-01-03 12:00:07
by_time, ret_a: best pred_ret_a__f0+f1@h30m at mse 1.043, the selection made as it ran 1.044
by_time, ret_b: best pred_ret_b__f3+f4@h2h at mse 1.007, the selection made as it ran 1.007
by_volume, ret_a: best pred_ret_a__f0+f1@h200000 at mse 1.040, the selection made as it ran 1.041
by_volume, ret_b: best pred_ret_b__f3+f4@h800000 at mse 1.007, the selection made as it ran 1.007
```

**Every planted change shows up right where expected.** On `ret_a`, online selection picks `f0` alone on the first two days, then switches to `f0+f1` on `2024-01-04` when `f1` activates, while `ret_b` stays on `f3+f4` throughout. The coefficient-break test stays quiet on days 1 and 2, flags `ret_a` at `09:31:57` on `2024-01-04`, and never false-alarms on `ret_b`. Meanwhile, `bocpd` detects the 3× volatility shift 7 seconds after noon on `2024-01-03` and nowhere else.

**Report the online selection's MSE rather than the hindsight-best grid point.** Online selection's error sits at or just above the best grid point's (within `0.001` here). The comparison favors the grid point, because the best grid point is known only after the entire stream ends ([Why the best error over a grid is optimistic](explanation/grids-and-instances.md#why-the-best-error-over-a-grid-is-optimistic)). By contrast, `pred_ret_a__selected` picks a grid point on each trade using strictly prior trades, giving a realistic measure of live performance. Each grid spec writes 22 slots in total: 20 grid-point predictions (10 points × 2 targets) plus 2 online selections.

**Individual pieces exist in other libraries, but rheon runs them together in one streaming pass.** scikit-learn evaluates feature subsets in memory (`SequentialFeatureSelector`), statsmodels runs break tests on in-memory arrays (`breaks_cusumolsresid` and `RecursiveLS` CUSUM), and river selects among online models by error (`GreedyRegressor`). Here, all 20 grid points across two targets, online selection, break testing, and regime detection run inside one lazy query over Parquet files on both time and volume clocks in bounded memory.

## Build a forward-looking signal and resume it

This workflow computes a backward 5-minute [bounded EWMA](GLOSSARY.md#fitting-a-model) feature (`stretch`) and a forward 5-minute reverse-EWMA target (`fwd`) on the fly ([WINDOWS.md](WINDOWS.md)). A first-stage ridge residualizes factor `d` into `resid_d`. That residual feeds a second-stage `huber` versus `ewridge` comparison under a 5-minute [embargo](GLOSSARY.md#time), so predictions at time `T` never learn from unfinished targets such as `T − 1`. Saving mid-run and resuming in a fresh Python process reproduces an uninterrupted pass bit-for-bit in predictions and byte-for-byte in state, while `huber` resists ±50 jumps (`0.023` versus `0.079` RMS error on `flow`).

| column / event | planted ground truth |
|---|---|
| post-trade `mid` move | `0.5 × flow + 0.3 × e` plus noise (true coefficients `0.5` on `flow`, `0.3` on `resid_d`) |
| factor `d` | `x0 + x1 + x2 + e` (`e` is omitted from disk and recovered by stage-1 `resid_d`) |
| `stretch` | `mid` minus its past 5-minute bounded EWMA (random walk; true coefficient `0`) |
| price jumps | ~1 in 1,000 trades followed by a ±50 jump |

The workflow splits cleanly across two separate Python processes:

1. **Process 1 (steps 1–8):** Generate daily trade files, compute streaming windows and stage-1 residuals (`features.parquet`), and fit the embargoed stage-2 bank up to day-2 noon. Save `signal.state` with both learned parameters and embargo-buffered rows.
2. **Process 2 (steps 9–11):** Load `signal.state`, skip already-processed rows with `bank.skip_learned`, and resume via `rheon.fit_predict(load_state=..., save_state=...)`. Compare predictions, saved bytes, and recovered coefficients against an uninterrupted run.

```python
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Generate three days of synthetic trades (one Parquet file per day) with planted ground truth.
rng = np.random.default_rng(2)
Path("trades").mkdir(exist_ok=True)
n = 4_000                                                          # trades per day
for k in range(3):
    # Simulate irregular timestamps, signed trade flow, factor inputs, and idiosyncratic move e.
    day = date(2024, 1, 2 + k)
    ts = [datetime(2024, 1, 2 + k, 9, 30) + timedelta(seconds=float(s))
          for s in np.cumsum(rng.exponential(23_400 / n, n))]
    flow = rng.standard_normal(n)                                  # signed trade size
    x = rng.standard_normal((3, n))                                # three observed factor inputs
    e = rng.standard_normal(n)                                     # unobserved idiosyncratic factor move
    # Mid-price move after each trade, including rare +/-50 jumps.
    jumps = np.where(rng.random(n) < 0.001, rng.choice([-50.0, 50.0], n), 0.0)
    step = 0.5 * flow + 0.3 * e + 0.1 * rng.standard_normal(n) + jumps
    mid = 100.0 + np.concatenate([[0.0], np.cumsum(step)[:-1]])    # mid-price observed before each trade's move
    # Write d = sum(x) + e along with x0..x2; e itself is omitted from disk.
    pl.DataFrame({"ts": ts, "day": day, "flow": flow, "mid": mid, "d": x.sum(axis=0) + e}
                 | {f"x{j}": x[j] for j in range(3)}).write_parquet(f"trades/{day}.parquet")

# 2. Compute backward feature and forward target as 5-minute bounded EWMAs (dropping rows older than 5m).
recent = dict(half_life="1m", window_size="5m")                    # halve weight every 1m; hard cutoff at 5m
# with_windows evaluates both expressions lazily as rows stream past.
windows = pl.scan_parquet("trades/*.parquet").rheon.with_windows(
    stretch=pl.col("mid") - rp.ops.ewm_mean("mid", **recent),                 # mid minus past 5m bounded EWMA
    fwd=rp.ops.ewm_mean("mid", **recent, reverse=True) - pl.col("mid"),       # next 5m bounded EWMA minus mid
    clock="ts", gap_cap="5m",                                             # window clock and maximum step cap
)
# 3. Chain stage-1 ridge regression to residualize factor d against x0..x2.
factor = rp.spec.ewridge("factor", targets=["d"], features=["x0", "x1", "x2"], clock="ts", gap_cap="5m", half_life="1h")
staged = windows.rheon.fit_predict([factor])                    # lazy query; nothing executed yet
# 4 and 5. Extract stage-1 out-of-sample residual (resid_d) and sink features to disk lazily.
# resid_d equals d minus the stage-1 prediction made before learning that row.
staged.with_columns(pl.col("factor").struct.field("resid_d")).drop("factor").sink_parquet("features.parquet")

# 6. Configure stage-2 robust Huber and ridge specs under a 5-minute embargo.
common = dict(targets=["fwd"], features=["flow", "stretch", "resid_d"], clock="ts", half_life="2h", gap_cap="5m",
              embargo="5m",       # hold each row 5m until its forward target window closes
              coef_every=0)       # emit current coefficients on every row
bank = rp.ModelBank([rp.spec.huber("robust", **common), rp.spec.ewridge("ridge", **common)])   # identical specs, two losses
# 7 and 8. Fit through day-2 noon and save both learned parameters and embargo-buffered rows.
bank.fit(pl.scan_parquet("features.parquet").filter(pl.col("ts") < datetime(2024, 1, 3, 12)))   # fit only, no output frame
bank.save("signal.state")                                        # includes rows still waiting in the embargo buffer
```

Steps 9 through 11 run in a separate Python process using only `signal.state` and `features.parquet`:

```python
from pathlib import Path

import polars as pl
from rheon import polars as rp

# 9. Load saved state and drop all rows already processed (learned or buffered in embargo).
bank = rp.ModelBank.load("signal.state")
kept = bank.skip_learned(pl.scan_parquet("features.parquet"))   # lazy filter over remaining rows
# 10. Resume streaming over the remaining rows and save final state.
kept.rheon.fit_predict(load_state="signal.state", save_state="signal.state").sink_parquet("served.parquet")
# Count resumed rows vs. total rows to verify how many rows the saved state had already read.
resumed, read = (pl.scan_parquet(f).select(pl.len()).collect().item() for f in ("served.parquet", "features.parquet"))
print(f"resumed on {resumed:,} rows, after {read - resumed:,} the state had read")

# 11. Run one uninterrupted pass over all rows and verify bit-for-bit agreement.
(pl.scan_parquet("features.parquet").rheon.fit_predict(bank.specs, save_state="whole.state")
   .sink_parquet("whole.parquet"))
# Align predictions from the resumed pass against the tail of the uninterrupted pass.
preds = dict(robust=pl.col("robust").struct.field("pred_fwd"), ridge=pl.col("ridge").struct.field("pred_fwd"))
served = pl.scan_parquet("served.parquet").select(**preds)
whole = pl.scan_parquet("whole.parquet").tail(resumed).select(**{f"{k}_whole": v for k, v in preds.items()})
differ = pl.concat([served, whole], how="horizontal").select(   # count any differing float bits lazily
    sum((~pl.col(k).eq_missing(pl.col(f"{k}_whole"))).sum() for k in preds)).collect(engine="streaming").item()
print(f"the same predictions to the bit: {differ == 0}")
print(f"and the same state, byte for byte: {Path('signal.state').read_bytes() == Path('whole.state').read_bytes()}")
# Compare mean recovered coefficients over the final two days against planted truth (0.5, 0.3, 0).
last_two_days = pl.scan_parquet("whole.parquet").tail(8_000)      # 4,000 trades per day
for s in ("robust", "ridge"):
    coef = pl.col(s).struct.field("coef")                          # [intercept, flow, stretch, resid_d]
    on_flow, on_stretch, on_resid = (coef.list.get(i) for i in (1, 2, 3))
    # Compute mean coefficients and RMS distance of the flow coefficient from 0.5.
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

**The resumed run matches an uninterrupted run bit for bit.** The second process loads the noon state, skips the 5,506 rows already processed, and reproduces both the exact floating-point predictions and the exact final state bytes of a single pass. State files are portable across macOS, Windows, and Linux. Across operating systems, predictions agree within `1e-12 × (1 + |value|)` because platform math libraries can round the last bit differently ([Resume from a saved state](how-to/resume-from-a-saved-state.md#check-that-it-worked)).

**Huber regression stays close to the true coefficients through jumps, while ridge gets pulled off course.** Over the final two days, `huber` estimates `0.506` on `flow` and `0.305` on `resid_d` (versus the planted `0.5` and `0.3`), with an RMS distance of `0.023` from `0.5` compared to `0.079` for `ewridge`. Because one ±50 jump falls inside the 5-minute forward window of roughly fifty trades, squared error pulls ridge sharply away, whereas `huber` down-weights large residuals.

**Combining these pieces in one streaming pipeline avoids fragile glue code.** Polars' `ewm_mean_by` has no hard cutoff window, and `rolling_mean_by` has no exponential decay. Both Polars (`rolling_mean` with `weights=`) and pandas (`rolling(n, win_type="exponential")`) bound exponential averages by row count rather than clock time. Pandas rejects `win_type` on time windows, Polars requires custom weighted aggregations inside `rolling`, and river's `progressive_val_score` supports delayed targets (`delay=`) without time-bounded EWMAs. With rheon, bounded forward and backward EWMAs, embargoed two-stage fits, robust loss, and exact resume all run in one disk-to-disk pass.

## Prediction intervals on late-arriving residuals

When targets arrive ~30 seconds after prediction time (`label_clock="known"`), standard online prediction intervals overshoot and widen while waiting for feedback. This workflow pairs `conformal=0.9` with its default `conformal_rate="auto"` on a delayed spec (scaling step size automatically by pending delayed targets), `emit_breaks=True` (per-row coefficient-break testing), and `corrchange` (feature-correlation monitoring) in one pass on simulated regimes from `rp.sim.regimes`. Adaptive step scaling holds ~90% coverage (`0.904`) at nearly half the half-width of a fixed `0.05` step (`1.56` vs. `2.99`), with zero false alarms from either detector.

| stream property | planted ground truth |
|---|---|
| arrivals & noise | trades every ~0.1 s (20,000 rows); heavy-tailed scaled Student-t (df = 3) target noise |
| feedback delay | each target becomes known 25–35 s after prediction time (`known`) |
| feature correlation | `corr(x_1, x_2)` alternates `0` ↔ `0.7` every 5,000 rows (4 blocks; shifts at rows 5,000, 10,000, 15,000) |
| regression slope | coefficient on `x_2` flips from `+0.5` to `−0.5` at row 10,000 |

```python
from datetime import datetime

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Simulate 4 regime blocks (20,000 rows) where feature correlation alternates between 0 and 0.7.
sim = rp.sim.regimes(2, states=[0.0, 0.7], transition=[[0.0, 1.0], [1.0, 0.0]],
                     n_blocks=4, rows_per_block=5_000, seed=4)   # correlation switches every 5,000 rows
rng = np.random.default_rng(4)
n = sim["rows"].height                                             # 20,000 rows across 4 blocks
slope = pl.when(pl.col("t") < 10_000).then(0.5).otherwise(-0.5)   # slope on x_2 flips at row 10,000
# Join ground-truth block IDs and build increments, timestamps, targets, and arrival times.
(sim["rows"].join(sim["truth_rows"].select("t", "block"), on="t")
   .with_columns(pl.col("x_1", "x_2").diff().fill_null(0.0))        # 2. convert levels to first differences
   # 3. Add irregular trade timestamps (~0.1 s spacing), heavy-tailed targets, and target arrival times.
   .with_columns(ts=pl.lit(datetime(2024, 1, 2, 9, 30)) + pl.duration(microseconds=pl.lit(np.cumsum(rng.exponential(1e5, n)).astype(np.int64))))
   .with_columns(y=pl.col("x_1") + slope * pl.col("x_2") + pl.lit(rng.standard_t(3, n) / np.sqrt(3.0)),
                 known=pl.col("ts") + pl.duration(milliseconds=pl.lit(rng.uniform(25_000, 35_000, n).astype(np.int64))))
   .write_parquet("live.parquet"))                                  # 4. write input stream to disk

# 5. Configure adaptive vs. fixed-step 90% conformal intervals and per-row break testing.
live = dict(targets=["y"], features=["x_1", "x_2"], clock="ts", gap_cap="1s", half_life="200s",
            label_clock="known",                  # learn each row when its target arrives (25 to 35 s later)
            conformal=0.9)                        # target 90% prediction interval coverage
model = rp.spec.ewridge("model", **live,          # default conformal_rate="auto": step scales by pending targets
                        emit_breaks=True)         # per-row Wald test for coefficient breaks
fixed = rp.spec.ewridge("fixed", **live, conformal_rate=0.05)   # fixed conformal step
# 6. Add a sequential correlation-change detector on (x_1, x_2).
watch = rp.spec.corrchange("watch", features=["x_1", "x_2"], kind="sequential",
                           window_rows=300,       # baseline history length for each monitoring window
                           monitor_rows=2_000)    # rows monitored after each baseline
# 7. Stream live.parquet through all three specs and sink evaluation flags to disk.
field = lambda spec, name: pl.col(spec).struct.field(name)   # helper to read one field from a spec's output column
(pl.scan_parquet("live.parquet").rheon.fit_predict([model, fixed, watch])
   # Extract interval coverage, half-width, coefficient-break flags, and correlation flags.
   .select("t", "block",
           **{f"covered_{s}": pl.col("y").is_between(field(s, "lo_y"), field(s, "hi_y")) for s in ("model", "fixed")},
           **{f"width_{s}": (field(s, "hi_y") - field(s, "lo_y")) / 2 for s in ("model", "fixed")},
           broke=field("model", "break_wald_y") > 21.1,   # 0.01% chi2(3) threshold (2 features + intercept)
           flag=field("watch", "flag"))                    # True where corrchange flags a shift
   .sink_parquet("watched.parquet"))
watched = pl.scan_parquet("watched.parquet")

# 8. Compute empirical coverage and mean half-width after five half-lives (t >= 10,000).
for s in ("model", "fixed"):
    # Share of targets falling inside [lo_y, hi_y] and average half-width.
    covered, width = watched.filter(pl.col("t") >= 10_000).select(f"covered_{s}", f"width_{s}").mean().collect(engine="streaming").row(0)
    print(f"{s}: covered {covered:.3f} of the targets, half-width {width:.2f}")
# 9. Count false alarms before row 10,000 and find the first break flag after the slope flip.
# Separate pre-flip flags (false alarms) from the earliest post-flip detection.
before, first = watched.filter("broke").select(
    before=(pl.col("t") < 10_000).sum(), first=pl.col("t").filter(pl.col("t") >= 10_000).min()).collect(engine="streaming").row(0)
print(f"break test: {before} flags before row 10000, the first after it at row {first:.0f}")
# 10. Report false alarms in block 0 and the first correlation flag in each shifted block.
# Aggregate each block's start row, earliest flag, and total flags.
blocks = watched.group_by("block").agg(start=pl.col("t").min(), flagged=pl.col("t").filter("flag").min(), flags=pl.col("flag").sum())
for block, start, flagged, flags in blocks.sort("block").collect(engine="streaming").iter_rows():
    if block == 0:
        print(f"flags before any change: {flags}")
    else:
        print(f"correlation changed at row {start:.0f}: " + (f"flagged at row {flagged:.0f}" if flagged is not None else "missed"))
```

```text
model: covered 0.904 of the targets, half-width 1.56
fixed: covered 0.899 of the targets, half-width 2.99
break test: 0 flags before row 10000, the first after it at row 10474
flags before any change: 0
correlation changed at row 5000: flagged at row 5109
correlation changed at row 10000: flagged at row 10074
correlation changed at row 15000: missed
```

**Both intervals achieve ~90% coverage, but the adaptive step is nearly half as wide (`1.56` vs. `2.99`).** At any instant, roughly 300 trades (the past 30 seconds) are waiting for their targets. With a fixed `0.05` step, delayed misses make interval width oscillate and inflate, whereas `"auto"`, the default `conformal_rate` on a delayed spec, shrinks the step as pending targets accumulate ([Keep the coverage when targets arrive late](how-to/put-an-interval-on-a-prediction.md#keep-the-coverage-when-targets-arrive-late)).

**Neither detector triggers a false alarm, and the one missed correlation shift comes down to baseline alignment.** Because post-flip targets arrive ~30 seconds late (~300 trades), the break test triggers at row 10,474 (474 rows after row 10,000) with zero prior false alarms. `corrchange` catches rows 5,000 and 10,000 with zero false alarms in block 0, and misses row 15,000. That third shift landed just 25 rows into a new 300-row baseline window, passing the baseline constancy check. The subsequent monitoring window therefore sat entirely inside the new regime ([Test a detector on known truth](how-to/test-a-detector-on-known-truth.md)).

**Existing conformal libraries do not scale step size by pending delayed targets.** MAPIE's adaptive conformal inference uses a fixed user-chosen `gamma`, Salesforce's `online_conformal` (FACI) learns a step per horizon from misses, and river's `RegressionJackknife` uses quantiles of past residuals. Checked on `2026-11-08`, none of the three adapts its step size to targets currently in flight. With rheon, delay-aware intervals, coefficient-break tests, and correlation monitoring all run in one pass.

## Measure correlations on tick data

Sampling asynchronous tick feeds onto a fine fixed grid injects artificial zero changes whenever an asset did not trade, attenuating measured correlation. `rp.stream.refresh_time` emits a *refresh time* whenever every tracked series has ticked at least once since the previous refresh time, letting `ew_cov` correlate aligned moves lazily over Parquet files. On three asynchronous assets (`AAA`, `BBB`, `CCC`), a common random walk plus equal-variance independent noise gives a true pairwise correlation of `0.5` (~1 trade per clock unit). Refresh-time sampling recovers `0.32`–`0.36`, whereas sampling every `0.1` clock units via as-of joins collapses correlation to `0.01`–`0.02`.

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Simulate three asynchronous price streams sharing a common factor (true correlation 0.5).
rng = np.random.default_rng(1)
shared = np.cumsum(rng.normal(0.0, 0.1, 200_000))           # latent common random walk on a 0.01-unit grid
names = ["AAA", "BBB", "CCC"]
frames = []                                                      # collect per-asset tick frames
for s in names:
    # Add equal-variance idiosyncratic noise and sample independent trade times.
    price = shared + np.cumsum(rng.normal(0.0, 0.1, 200_000))
    t = np.cumsum(rng.exponential(1.0, 2_100))                   # Poisson trade times (~1 per clock unit)
    t = t[t < 2_000]
    # Sample each trade's price from the 0.01-unit path.
    frames.append(pl.DataFrame({"symbol": s, "t": t, "px": price[(t * 100).astype(int)]}))
pl.concat(frames).sort("t").write_parquet("ticks.parquet")      # merge into one clock-ordered Parquet file

# 2 to 4. Align ticks on refresh times, take price changes, and fit pairwise correlations with ew_cov.
# Emit a refresh row once all three assets have ticked; stores last price in <symbol>_value.
refresh = rp.stream.refresh_time(pl.scan_parquet("ticks.parquet"), series="symbol", names=names, clock="t", value="px")
# Price change per asset between consecutive refresh times.
moves = refresh.select("time_refresh", *(pl.col(f"{s}_value").diff().alias(s) for s in names))
# Equal-weighted correlation across the full aligned stream (infinite half-life).
comove = rp.spec.ew_cov("comove", features=names, stats=["corr"], clock="time_refresh", gap_cap=10.0, half_life=float("inf"))
last = moves.rheon.fit_predict([comove]).select(pl.col("comove").last()).collect().item()   # final output record
pairs = [("AAA", "BBB"), ("AAA", "CCC"), ("BBB", "CCC")]
print("planted 0.5; on the refresh times: " + ", ".join(f"{last[f'corr_{a}_{b}']:.2f}" for a, b in pairs))
# 5. Baseline: sample each asset's last price every 0.1 clock units via as-of joins.
every = pl.LazyFrame({"t": np.arange(0.0, 2_000.0, 0.1)})        # fixed 0.1-unit grid
for s in names:                                                  # align each asset's latest price to the fixed grid
    every = every.join_asof(pl.scan_parquet("ticks.parquet").filter(symbol=s).select("t", pl.col("px").alias(s)), on="t")
# Correlate fixed-grid changes (most intervals see no trade, producing zeros).
corr = (every.select(pl.col(names).diff()).drop_nulls()
        .select(pl.corr(a, b).alias(f"{a}_{b}") for a, b in pairs).collect(engine="streaming").row(0))
print("read every 0.1: " + ", ".join(f"{c:.2f}" for c in corr))

```

```text
planted 0.5; on the refresh times: 0.34, 0.32, 0.36
read every 0.1: 0.01, 0.02, 0.02
```

**Refresh-time sampling recovers two-thirds of the true `0.5` correlation (`0.32`–`0.36`), whereas sampling every `0.1` clock units collapses it to `0.01`–`0.02`.** At that high fixed frequency, most intervals contain no trade for a given asset, filling the series with zero changes that rarely align across assets. See [Series that tick at their own times](explanation/asynchronous-series.md) for why asynchronous sampling biases correlation downward and [the two ways out](explanation/asynchronous-series.md#the-two-ways-out).

**Refresh-time sampling runs directly as a streaming Parquet query.** Neither Polars nor pandas provides refresh-time alignment. Python's `hfhd` and R's `highfrequency` packages do, but require loading series into memory first. With rheon, both the refresh grid and the correlations on those aligned rows run lazily over Parquet files.

## Capabilities

Look up any capability here to jump straight to the step that demonstrates it or the dedicated guide that documents it. The same streaming bank, clock, embargo, and resume machinery powers all sixty-six models across seven families. Those families span regression, GLMs, censored and factorization-machine models, multiclass and ordinal classification, online trees, forests, rules, ensembles, dynamic factors, Markov-switching regimes, volatility, and spot covariance ([MODELS.md](MODELS.md) and [Choose a model](how-to/choose-a-model.md)). For a one-line reference to every model, function, and parameter in rheon, see [the feature index](FEATURES.md).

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
