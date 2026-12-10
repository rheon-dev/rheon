<!-- kind: how-to -->
# Test a detector on known truth

Validate any correlation or regime detector—such as `corrchange`, `hmm`, `bocpd`, or `deco`—on multi-regime streams with known switch points. Simulate ground-truth regimes with `rp.sim.regimes`, stream returns through your detector, and measure detection latency and false-alarm rates directly.

## Prerequisites

Because the examples generate their own streams, you need only:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`), which `rp.sim.regimes` uses for random draws.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) for the detector you want to benchmark: correlation breaks (`corrchange`), regime age (`bocpd`), discrete hidden state (`hmm`), or moving equicorrelation (`deco`). See [Choose a model](choose-a-model.md#detect-changes-and-regimes) to compare all four.

## Simulate a stream whose truth is known

Call `rp.sim.regimes` to build a multi-series stream whose correlation matrix switches across regimes, returning both the simulated observations and exact row- and block-level truth tables.

1. **Specify the series count, regime correlations (`states`), `transition` matrix, and block structure (`n_blocks`, `rows_per_block`).** Passing a fixed `seed` reproduces the exact same bytes under a given NumPy version.
2. **Add realistic stream imperfections** via optional arguments: `phi` for return autocorrelation, `noise` for observation noise on levels, and `async_rates` for asynchronous missing observations.
3. **Unpack the three returned frames:** `rows`, `truth_rows`, and `truth_blocks`.

This script simulates four imperfectly observed series across eight blocks and prints each table's schema:

```python
from rheon import polars as rp

sim = rp.sim.regimes(                                  # 1. configure regimes and block structure
    4, states=[0.2, 0.7],                     # four series alternating between 0.2 and 0.7 equicorrelation
    transition=[[0.98, 0.02], [0.02, 0.98]],  # Markov transition probabilities across blocks
    n_blocks=8, rows_per_block=500,
    durations=None,                           # optional fixed block durations per state
    design="step", smooth_rows=0,             # or "smooth" to interpolate over smooth_rows at boundaries
    phi=0.3, noise=0.01,                      # 2. return autocorrelation and observation noise
    async_rates=[1.0, 1.0, 0.4, 0.4],         # 2. two series observed on 40% of rows (null otherwise)
    seed=0,                                   # reproducible bytes under the same NumPy version
)
rows, truth_rows, truth_blocks = sim["rows"], sim["truth_rows"], sim["truth_blocks"]   # 3. unpack outputs
for name, frame in [("rows", rows), ("truth_rows", truth_rows), ("truth_blocks", truth_blocks)]:
    print(f"{name}: {frame.height} rows; {', '.join(frame.columns)}")
```

```text
rows: 4000 rows; entity, t, clock, session, x_1, x_2, x_3, x_4, activity
truth_rows: 4000 rows; t, block, state, scale_mult, mix
truth_blocks: 8 rows; block, state, n_rows, corr
```

| frame | contents |
|---|---|
| `rows` | simulated input stream: `entity`, row index `t`, `clock`, `session`, price levels `x_1` .. `x_m`, and `activity` (null unless `activity=(mean, shape)` is set). Take `.diff()` for returns; under `async_rates`, `unpivot` into [`refresh_time`](align-series-that-tick-at-their-own-times.md) before calling `.diff()` |
| `truth_rows` | per-row ground truth at `t`: `block`, `state`, volatility multiplier `scale_mult`, and interpolation weight `mix` |
| `truth_blocks` | per-block mean true correlation matrix stored as upper triangle including diagonal (`[1, rho, 1]` for two series) |

See the [`rp.sim.regimes` docstring](https://rheon-dev.github.io/rheon/sim.html#rheon.polars.sim.regimes) for every parameter and validation rule.

## Score the detector against the truth

Once simulated, align each planted switch against the detector's flags to compute detection delay and false-alarm counts.

1. **Join `truth_rows` onto `rows` by `t`** so ground-truth block and state travel with each row.
2. **Write the joined frame to Parquet.**
3. **Scan it lazily as a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) and apply `.diff()` to the level columns.** Correlation detectors operate on returns, not levels.
4. **Fit the detector via `.rheon.fit_predict`.**
5. **Keep only the first row of each contiguous run of flags** so detectors that emit multi-row runs (such as `corrchange(kind="window")`) count once per detection.
6. **Match each planted switch to the earliest flag following it.** Rows elapsed give detection delay. Any flag in a block without a preceding switch counts as a false alarm.

This script alternates correlation between `0.0` and `0.7` every 1,000 rows and benchmarks sequential `corrchange`:

```python
import polars as pl

# Simulate two series switching correlation between 0.0 and 0.7 every 1,000 rows.
sim = rp.sim.regimes(2, states=[0.0, 0.7], transition=[[0.0, 1.0], [1.0, 0.0]],
                     n_blocks=6, rows_per_block=1_000, seed=4)
truth = sim["truth_rows"].select("t", "block", "state")
sim["rows"].join(truth, on="t").write_parquet("known.parquet")                           # 1 and 2. join and write
returns = pl.scan_parquet("known.parquet").with_columns(pl.col("x_1", "x_2").diff())   # 3. convert levels to returns

# 4 and 5. Run sequential corrchange and extract the start row of each flag run.
watch = rp.spec.corrchange("watch", features=["x_1", "x_2"], kind="sequential",
                           window_rows=300, monitor_rows=1_000)
out = returns.rheon.fit_predict([watch]).collect().unnest("watch")
found = out.filter(pl.col("flag") & ~pl.col("flag").shift(1, fill_value=False))["t"].to_list()
# 6. Pair each planted switch with its first detection and count unmatched false alarms.
planted = out.filter(pl.col("state") != pl.col("state").shift(1))["t"].to_list()
for change in planted:
    after = [f for f in found if change <= f < change + 1_000]
    print(f"planted at row {change}: " + (f"found at row {after[0]}, {after[0] - change} rows later" if after else "missed"))
false = [f for f in found if not any(c <= f < c + 1_000 for c in planted)]
print(f"false alarms: {len(false)}")
```

```text
planted at row 1000: found at row 1124, 124 rows later
planted at row 2000: found at row 2172, 172 rows later
planted at row 3000: found at row 3203, 203 rows later
planted at row 4000: found at row 4162, 162 rows later
planted at row 5000: found at row 5222, 222 rows later
false alarms: 0
```

## Key parameters

Configure regime correlations, block transitions, boundary smoothness, and realistic stream imperfections in `rp.sim.regimes` with these parameters:

| parameter | default | effect |
|---|---|---|
| `m` | required | Number of simulated level columns (`x_1` through `x_m`); take `.diff()` before feeding correlation detectors. |
| `states` | required | Sequence of equicorrelation scalars or full `m × m` correlation matrices, one per hidden regime. |
| `transition` | required | Markov transition matrix governing regime switches across consecutive blocks. |
| `n_blocks` / `rows_per_block` | required | Number of blocks and rows per block (override per-state block lengths with `durations`). |
| `design` / `smooth_rows` | `"step"`, `0` | Boundary shape: `"step"` for abrupt jumps or `"smooth"` interpolating linearly over `smooth_rows`. |
| `phi` / `noise` / `async_rates` | `0.0`, `0.0`, `None` | Stream perturbations: return autocorrelation (`phi`), level observation noise (`noise`), and per-series observation rates (`async_rates`). |
| `seed` | `0` | Random seed reproducing identical simulated frames under the same NumPy version. |

## Check that it worked

**Evaluate false alarms on stationary null streams across multiple random seeds.** Because false alarms are rare, one run is too noisy to judge calibration. This script runs `watch` across ten 6,000-row streams held constant at `0.35`, reusing `watch` and `pl` from [Score the detector against the truth](#score-the-detector-against-the-truth) and `rp` from [Simulate a stream whose truth is known](#simulate-a-stream-whose-truth-is-known):

```python
# Measure total false alarms across ten stationary 6,000-row streams (correlation fixed at 0.35).
flags = 0
for seed in range(10):
    quiet = rp.sim.regimes(2, states=[0.35], transition=[[1.0]], n_blocks=6, rows_per_block=1_000, seed=seed)
    quiet["rows"].write_parquet("quiet.parquet")
    out = pl.scan_parquet("quiet.parquet").with_columns(pl.col("x_1", "x_2").diff()).rheon.fit_predict([watch]).collect()
    flags += out["watch"].struct.field("flag").sum()
print(f"flags on 60,000 rows with no change: {flags}")
```

```text
flags on 60,000 rows with no change: 5
```

| what you see | what it means | what to do |
|---|---|---|
| planted switch missed | baseline (`window_rows` or `window_size`) or monitoring span (`monitor_rows` or `monitor_span`) misaligned with the switch, or shift is too small | lengthen `monitor_rows` (or `monitor_span`) so each cycle spans switches, or test larger shifts / longer blocks to find minimum detectable size |
| detection delay too slow to act on | baseline history is long, requiring more post-switch rows to cross | shorten `window_rows` (or `window_size`) and re-measure null false alarms, since shorter baselines fire more easily |
| excess flags on stationary streams | `alpha` is too loose, or autocorrelation / noise / asynchrony breaks detector assumptions | turn on `phi`, `noise`, and `async_rates` one at a time to isolate the cause; see [Detect a break](detect-a-break.md#watch-the-features-correlations-with-corrchange) for `corrchange` boundaries and reset behavior |

To compare two predictive models on real streams rather than validating a regime detector on synthetic truth, use [Compare two models](compare-two-models.md); once your benchmark harness is ready, tune detector parameters directly in [Detect a break](detect-a-break.md) or [Choose a changepoint hazard](choose-a-changepoint-hazard.md).

## Next steps

Extend this workflow with these related guides and references:

- [Regime benchmarks](../REGIMES.md) — multi-seed benchmarks comparing `hmm`, `corrchange`, `bocpd`, `deco`, and `rcov` across perturbations.
- [Detect a break](detect-a-break.md#watch-the-features-correlations-with-corrchange) — tune `corrchange` window, monitor, and sequential modes.
- [Choose a changepoint hazard](choose-a-changepoint-hazard.md) — calibrate `bocpd` run-length priors and hazard spans.
- [Keep HMM states on their regimes](keep-hmm-states-on-their-regimes.md) — stabilize online `hmm` emission covariances and warm-up buffers.
