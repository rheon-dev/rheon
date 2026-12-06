<!-- kind: how-to -->
# Model events that trigger more events

This how-to is for anyone whose events come in bursts, where each event
makes the next likelier for a while: trades, messages, failures, posts. It
fits `hawkes`, a self-exciting point process, to a stream of events. It
reads how many events each event causes and how fast its effect fades,
and each row's intensity, the rate of events expected just before the row.

## Prerequisites

These steps need the library and a stream of events:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- One row an event, or one row a tick of the clock, in
  [clock](../GLOSSARY.md#time) order, with a numeric clock column. Each kind of event
  is a column whose value on a row is that row's count of it: 1 for one
  event, 0 or null for none.
- The parameters of
  [`rp.spec.hawkes`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#hawkes--how-much-does-each-event-excite-the-next)
  gives the intensity's equation and how the fit is solved exactly.

## Fit the process to the events

Each kind of event is a node. A node's intensity is its base rate `mu`
plus a kernel `α β exp(−β t)` for each earlier event of each node, `t` the
time since that event. The kernel integrates to `α`, the events one event
causes, and `1/β` is how long its effect lasts. The fit is exact least
squares, so it needs no start and no learning rate.

1. **Name each kind of event in `targets`.** Each column's value is the
   row's count of that event.
2. **Give the clock in `clock`, and `gap_cap`.** `gap_cap` is required
   with a clock. It caps how far one step of the clock runs the process.
   Give a cap past every real gap, such as `1e9`, unless the clock ran
   with the process stopped, as over a market's close.
3. **Give the decays in `kernel_decays`,** each a rate per unit of the
   clock. Two or three a decade apart, such as `[0.2, 2.0, 20.0]`, cover a
   short and a long memory. On a temporal clock give `kernel_half_lives`
   instead, as durations such as `"500ms"`.
4. **Give `half_life=float("inf")` to weigh every event the same,** or a
   finite one for a fit that follows a process whose rates change.
5. **Read the fit with `ModelBank.coef()`.** For each node, `mu` is the
   base rate, and `alpha_<j>_beta<β>` is the events of that node one event
   of `j` causes through the kernel at decay `β`.

This code simulates buys and sells where a buy sets off more buys and some
sells, and a sell more sells and a few buys, and fits the process:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Buys and sells: base rates 0.3 each; alpha[i][j] is the events of i one event of j causes; kernel decay 2.
mu, alpha, beta = np.array([0.3, 0.3]), np.array([[0.4, 0.1], [0.2, 0.5]]), 2.0
rng = np.random.default_rng(4)
t, excite, rows = 0.0, np.zeros(2), []
# The events, drawn one at a time by Ogata's thinning.
while t < 20_000.0:                                  # Ogata's thinning
    bound = (mu + excite).sum()
    step = rng.exponential(1 / bound)
    excite *= np.exp(-beta * step)
    t += step
    rate = mu + excite
    # An accepted event: its node, its row, and the excitation it adds.
    if rng.uniform() * bound <= rate.sum():
        node = int(rng.uniform() * rate.sum() > rate[0])  # 0 a buy, 1 a sell
        rows.append((t, float(node == 0), float(node == 1)))
        excite += alpha[:, node] * beta
pl.DataFrame(rows, schema=["t", "buy", "sell"], orient="row").write_parquet("events.parquet")

# 1 to 4. Both nodes, one kernel at the decay 2, every event counting the same.
spec = rp.spec.hawkes("flow", targets=["buy", "sell"], kernel_decays=[2.0], clock="t",
                      gap_cap=1e9, half_life=float("inf"))
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("events.parquet"))

# 5. The fit, beside the planted rates.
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

Each base rate is within 0.01 of the planted 0.3, and each `alpha` within
0.02 of the planted 0.4, 0.1, 0.2 and 0.5. The row `sell`,
`alpha_buy_beta2` says one buy causes 0.21 sells.

## Read the intensity between events

Each row reports `intensity_<t>`, each node's rate of events per unit of
the clock just before the row's own events. To read it at times with no
event, such as once a second, add rows with the event columns at 0:

1. **Add a row at each time to read,** with every event column 0.
2. **Run the query.** A row with no event is read and learns the time it
   covers, but adds no event.

This code reads the buys' intensity on a grid of 0.25 units of the clock
after one sell:

```python
# 1. A row every 0.25 units of the clock, with no event, among the events.
grid = pl.DataFrame({"t": np.arange(0.0, 20_000.0, 0.25), "buy": 0.0, "sell": 0.0})
both = pl.concat([pl.read_parquet("events.parquet"), grid]).sort("t")
both.write_parquet("events_and_grid.parquet")

# 2. The buys' intensity over 3 units of the clock from the first event past 10,000, a sell.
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

The sell's row reads the intensity just before the sell, 0.33. The sell
lifts it to 0.52 by the next row, 0.12 later, and the lift fades at the
decay 2: within 3 units of the clock the intensity is back near the base
rate.

## Check the result

**Hold the rate the fit implies against the rate the stream had.** A
stationary process's long-run rates are `(I − A)⁻¹ mu`, `A` the matrix of
each `alpha`. Where the fit is right, they match each node's count of
events over the span of the clock:

```python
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

The implied rates match the observed ones to three digits, and stand
near the planted process's 0.643 and 0.857.

The largest eigenvalue of `A` below 1 says the process is stationary:
each burst dies out.

| what you see | what it means | what to do |
|---|---|---|
| `intensity_<t>` null, `withheld_reason` `not_identified` | a node has events at the row's own clock alone, or two nodes' events fall on the same rows | wait for more events; give one row a distinct time per event |
| `above_max_error_inflation` | the node has fewer events than parameters to fit | wait; the gate opens once its events outnumber its parameters |
| the largest eigenvalue of `A` at or above 1 | the fit says bursts never die out, often a base rate that changed | give a finite `half_life`, or a window with `window_size` |
| a negative `alpha` | that node's events hold the other's back | read it as inhibition: the intensity is held at 0 or above |
| `mu` well above the quiet rate | `gap_cap` cut quiet stretches that were data | give a `gap_cap` past every real gap |

Every parameter, among them `window_events` and `window_size`, is in
`hawkes`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes),
and each field in [OUTPUTS.md](../OUTPUTS.md#hawkes).
