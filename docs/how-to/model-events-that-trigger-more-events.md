<!-- kind: how-to -->
# Model events that trigger more events

Measure self-excitation and cross-excitation in bursty event streams—such as trades, alert cascades, system failures, or social activity—where each event lifts the arrival rate of subsequent events. Use `hawkes` to fit a multivariate Hawkes process in closed form by exponentially weighted least squares, read branching ratios (`alpha`) and base rates (`mu`), and evaluate instantaneous event intensity at every timestamp.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which simulates events and saves Parquet files).
- Event rows ordered by a numeric [clock](../GLOSSARY.md#time) column, with one numeric column per event type holding that row's event count (`1` for a single event, `0` or null for none).
- Familiarity with [`rp.spec.hawkes`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes) parameters and the exact least-squares formulation in [MODELS.md](../models/regimes.md#hawkes--how-much-does-each-event-excite-the-next).

## Fit the process to the events

Each event type acts as a node. Its intensity equals its base rate `mu` plus a sum of exponential kernels `α β exp(−β t)` over prior events from every node (`t` being time elapsed since each event). Here `α` is the expected number of triggered events per triggering event, and `1/β` is the kernel's characteristic timescale. Because the exponential-kernel estimator solves an exact least-squares problem, it requires neither startup buffering nor a learning rate.

1. **List each event count column in `targets`.**
2. **Pass the timestamp column in `clock` alongside `gap_cap`.** `gap_cap` limits how much clock time a single row step advances. Set a cap larger than any real quiet period (such as `1e9`) unless the process pauses during closed sessions.
3. **Provide decay rates in `kernel_decays`** (in units of inverse clock). Spacing two or three rates a decade apart (such as `[0.2, 2.0, 20.0]`) spans both fast and slow excitation. On temporal clocks, pass durations in `kernel_half_lives` (such as `"500ms"`) instead.
4. **Set `half_life=float("inf")` for equal weighting across all events**, or choose a finite half-life when base rates or branching ratios evolve over time.
5. **Read fitted rates from `ModelBank.coef()`.** For each node, `mu` gives its base rate and `alpha_<j>_beta<β>` gives how many events of that node one event of node `j` triggers via decay `β`.

This recipe simulates correlated `buy` and `sell` order arrivals by Ogata's thinning algorithm (`mu = [0.3, 0.3]`, branching matrix `[[0.4, 0.1], [0.2, 0.5]]`, decay `2.0`) and recovers every parameter online:

<details>
<summary>Generate synthetic input data (<code>events.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate coupled buy/sell Hawkes events (mu=[0.3, 0.3], alpha=[[0.4, 0.1], [0.2, 0.5]], decay=2.0).
mu, alpha, beta = np.array([0.3, 0.3]), np.array([[0.4, 0.1], [0.2, 0.5]]), 2.0
rng = np.random.default_rng(4)
t, excite, rows = 0.0, np.zeros(2), []
# Draw event times sequentially with Ogata's thinning algorithm.
while t < 20_000.0:                                  # Ogata's thinning
    bound = (mu + excite).sum()
    step = rng.exponential(1 / bound)
    excite *= np.exp(-beta * step)
    t += step
    rate = mu + excite
    # Accept drawn event with probability rate / bound and add its excitation.
    if rng.uniform() * bound <= rate.sum():
        node = int(rng.uniform() * rate.sum() > rate[0])  # 0 = buy, 1 = sell
        rows.append((t, float(node == 0), float(node == 1)))
        excite += alpha[:, node] * beta
pl.DataFrame(rows, schema=["t", "buy", "sell"], orient="row").write_parquet("events.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit a bivariate Hawkes process with kernel decay 2.0 and equal weighting across events.
spec = rp.spec.hawkes("flow", targets=["buy", "sell"], kernel_decays=[2.0], clock="t",
                      gap_cap=1e9, half_life=float("inf"))
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("events.parquet"))

# Print total simulated events and fitted base rates and branching ratios.
print(f"{len(rows)} events")
print(bank.coef().select("target", "term", "coef"))
```

```text
30143 events
shape: (6, 3)
┌────────┬──────────────────┬──────────┐
│ target ┆ term             ┆ coef     │
│ ---    ┆ ---              ┆ ---      │
│ str    ┆ str              ┆ f64      │
╞════════╪══════════════════╪══════════╡
│ buy    ┆ mu               ┆ 0.308662 │
│ buy    ┆ alpha_buy_beta2  ┆ 0.390216 │
│ buy    ┆ alpha_sell_beta2 ┆ 0.104583 │
│ sell   ┆ mu               ┆ 0.304296 │
│ sell   ┆ alpha_buy_beta2  ┆ 0.208312 │
│ sell   ┆ alpha_sell_beta2 ┆ 0.485032 │
└────────┴──────────────────┴──────────┘
```

Every base rate lands within `0.01` of `0.3`, and every branching coefficient lands within `0.02` of its planted value (`0.4`, `0.1`, `0.2`, `0.5`). For instance, `sell` / `alpha_buy_beta2 = 0.208` means each `buy` arrival triggers an average of `0.21` subsequent `sell` arrivals.

## Read the intensity between events

On every row, `intensity_<t>` reports each node's predicted arrival rate per clock unit immediately prior to that row's events. To inspect intensity continuously during quiet stretches (such as once per quarter-second), interleave zero-count probe rows at the desired timestamps:

1. **Merge probe rows with all event columns set to `0`** at the timestamps you want to evaluate.
2. **Run `.rheon.fit_predict`.** Zero-event rows report current intensity and integrate the elapsed quiet duration into the likelihood without adding any excitation jump.

This recipe interleaves a `0.25`-unit probe grid with `events.parquet` and watches `intensity_buy` spike and decay over `3` clock units after a `sell` arrival:

```python
# Interleave zero-event probe rows every 0.25 clock units into the simulated event stream.
grid = pl.DataFrame({"t": np.arange(0.0, 20_000.0, 0.25), "buy": 0.0, "sell": 0.0})
both = pl.concat([pl.read_parquet("events.parquet"), grid]).sort("t")
both.write_parquet("events_and_grid.parquet")

# Trace intensity_buy over 3 clock units starting from the first event after t = 10,000.
out = pl.scan_parquet("events_and_grid.parquet").rheon.fit_predict([spec]).collect()
start = both.filter((pl.col("t") > 10_000) & ((pl.col("buy") + pl.col("sell")) > 0))["t"][0]
window = out.filter(pl.col("t").is_between(start, start + 3.0))
print(window.select("t", "buy", "sell", pl.col("flow").struct.field("intensity_buy")))
```

```text
shape: (13, 4)
┌──────────────┬─────┬──────┬───────────────┐
│ t            ┆ buy ┆ sell ┆ intensity_buy │
│ ---          ┆ --- ┆ ---  ┆ ---           │
│ f64          ┆ f64 ┆ f64  ┆ f64           │
╞══════════════╪═════╪══════╪═══════════════╡
│ 10000.876759 ┆ 0.0 ┆ 1.0  ┆ 0.330656      │
│ 10001.0      ┆ 0.0 ┆ 0.0  ┆ 0.515529      │
│ 10001.25     ┆ 0.0 ┆ 0.0  ┆ 0.432347      │
│ 10001.5      ┆ 0.0 ┆ 0.0  ┆ 0.381894      │
│ 10001.75     ┆ 0.0 ┆ 0.0  ┆ 0.351289      │
│ …            ┆ …   ┆ …    ┆ …             │
│ 10002.75     ┆ 0.0 ┆ 0.0  ┆ 0.310463      │
│ 10003.0      ┆ 0.0 ┆ 0.0  ┆ 0.30794       │
│ 10003.25     ┆ 0.0 ┆ 0.0  ┆ 0.306404      │
│ 10003.5      ┆ 0.0 ┆ 0.0  ┆ 0.305468      │
│ 10003.75     ┆ 0.0 ┆ 0.0  ┆ 0.304896      │
└──────────────┴─────┴──────┴───────────────┘
```

Immediately before the `sell` arrives at `10000.877`, `buy` intensity stands at `0.33`. The `sell` lifts it to `0.52` at `t = 10001.0` (`0.12` units afterward), and within `3` clock units it decays back toward the `0.3` base rate at decay `2`.

## Key parameters

Configure excitation timescales, memory decay, and hard event windows on `rp.spec.hawkes` with these core parameters:

| parameter | default | effect |
|---|---|---|
| `targets` | required | Event-count column per node (`1` for one arrival, `0` or null for none); each node excites every other node. |
| `clock` / `gap_cap` | required | Event timestamp column and maximum quiet step before capping; set `gap_cap` above every legitimate quiet interval. |
| `kernel_decays` / `kernel_half_lives` | one required | Exponential decay rates `β` (in inverse clock units) or durations on temporal clocks; spacing 2–3 rates a decade apart spans fast and slow bursts. |
| `half_life` / `lam` | required | Forgetting memory for `mu` and `alpha`; pass `half_life=float("inf")` for stationary rates or pair with a hard window. |
| `window_events` / `window_size` | `None` | Restricts estimation to the last `window_events` event rows or trailing `window_size` clock span, evicting older events cleanly. |
| `closed` | `"right"` | Sets whether events sitting exactly one `window_size` back drop (`"right"`) or stay (`"both"`). |

## Check the result

**Compare implied long-run arrival rates against observed event rates and check spectral stability.** For a stationary Hawkes process with branching matrix `A`, theoretical long-run rates equal `(I − A)⁻¹ mu`, and the largest eigenvalue magnitude of `A` must stay strictly below `1`:

```python
# Compare implied steady-state rates (I - A)^(-1) mu against empirical arrival rates and check stability.
fit = {(r["target"], r["term"]): r["coef"] for r in bank.coef().iter_rows(named=True)}
mu_hat = np.array([fit[("buy", "mu")], fit[("sell", "mu")]])
a_hat = np.array([[fit[(i, f"alpha_{j}_beta2")] for j in ("buy", "sell")] for i in ("buy", "sell")])
implied = np.linalg.solve(np.eye(2) - a_hat, mu_hat)
events = pl.read_parquet("events.parquet")
span = events["t"].max() - events["t"].min()
print(f"implied rates {implied.round(3)}; observed {(np.array([events['buy'].sum(), events['sell'].sum()]) / span).round(3)}")
print(f"largest eigenvalue of A {max(abs(np.linalg.eigvals(a_hat))):.3f}")
```

```text
implied rates [0.653 0.855]; observed [0.653 0.855]
largest eigenvalue of A 0.593
```

Implied rates match observed rates to three decimals (`0.653` and `0.855`, close to the theoretical `0.643` and `0.857`), and the spectral radius `0.593 < 1` confirms that bursts die out rather than exploding.

| what you see | what it means | what to do |
|---|---|---|
| `intensity_<t>` stays null with `withheld_reason` `not_identified` | a node only fired on a single timestamp, or two nodes always fire simultaneously | gather more events, or give distinct timestamps to distinct arrivals |
| `above_max_error_inflation` | the node has seen fewer events than fitted parameters | wait until event counts exceed the parameter count |
| largest eigenvalue of `A` reaches or exceeds `1` | the fit appears supercritical, often because the underlying base rate drifted | pass a finite `half_life`, or bound history with `window_size` or `window_events` |
| a negative `alpha` coefficient | arrivals on one node inhibit arrivals on another | interpret as inhibition; predicted intensities remain clamped at `0` or above |
| `mu` sits far above the true quiet arrival rate | `gap_cap` clipped genuine quiet stretches, shrinking integrated quiet time | increase `gap_cap` above every legitimate quiet interval |

When event counts arrive on a regular bar grid driven by external features rather than self-exciting irregular timestamps, switch to `glm(family="poisson")` in [Fit a generalized linear model](fit-a-generalized-linear-model.md) or `sgd(loss="poisson")` in [Fit a count target](fit-a-count-target.md).

## Next steps

Extend this workflow with related guides and references:

- [`hawkes` model reference](../models/regimes.md#hawkes--how-much-does-each-event-excite-the-next) — exact least-squares normal equations, inhibition handling, and API docstring links.
- [Output fields for `hawkes`](../OUTPUTS.md#hawkes) — field dtypes and null rules for `intensity_<t>` and `loglik`.
- [Fit a generalized linear model](fit-a-generalized-linear-model.md) — model exogenous count rates on fixed intervals with Poisson GLM.
- [Forget rows past a window](forget-rows-past-a-window.md) — tune hard clock windows and compare them against exponential decay.
