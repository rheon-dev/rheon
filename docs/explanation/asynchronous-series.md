<!-- kind: explanation -->
# Series that tick at their own times

When estimating correlations, covariances, or regressions across asynchronous streams — such as trades from different stocks — standard high-frequency returns systematically underestimate correlation. This guide explains why asynchronous observations pull measured correlation toward zero, and how rheon's two remedies recover it.

**Correlations measured over short intervals collapse toward zero when series tick asynchronously.** Epps (1979) documented this behavior in stock prices, where it is known as the *Epps effect*. Two series can move in lockstep underneath yet appear nearly uncorrelated at high frequency simply because their trades occur at different timestamps.

## Why the correlation falls

**A series that has not ticked records zero change, splitting shared moves across different rows.** Under previous-tick sampling, each series carries its last observed price forward to every timestamp. When series `x_1` ticks on a row where `x_2` stays quiet, `x_1` records the shared move immediately while `x_2` records zero. Series `x_2` records that same shared move later, when it next ticks:

```text
true shared move arrives at t = 1:
  t:              0      1      2      3      4
  x_1 ticks:     [X]--->[X]           [X]
  x_2 ticks:     [X]           [X]           [X]

previous-tick changes:
  Δx_1:                  +m     0      ...        (move shows up at t = 1)
  Δx_2:                  0     +m      ...        (same move shows up at t = 2)
  product Δx_1·Δx_2:     0      0                 (lag-0 covariance misses it!)

refresh-time intervals (close once BOTH series have ticked):
  refresh times:  t=0 --------> t=2 --------> t=4
  Δx_1, Δx_2:            both include +m          (move aligns inside [0, 2])
```

**Return variances stay intact while lag-0 covariance leaks into lagged cross-terms.** Every move of each series still appears in some return, so each series' variance stays unbiased in expectation (independent increments have zero cross-products). However, the same-row product $\Delta x_1 \cdot \Delta x_2$ captures a shared move only when both series tick in the same interval. All remaining shared variation migrates into lagged cross-covariances between one series' return and the other's later return. Dividing that shrunken lag-0 covariance by the full variances pulls measured correlation toward zero.

**Coarser intervals reduce bias at the expense of sample size.** Over a wider interval spanning $k$ rows, most shared moves occur inside the same bin for both series, leaving only edge effects near bin boundaries. Correlation therefore climbs toward the true value as $k$ grows, but $k$ times fewer returns remain, increasing estimation variance.

## The two ways out

**Refresh-time sampling waits until every tracked series has ticked at least once.** `rp.stream.refresh_time` implements the refresh-time rule of Barndorff-Nielsen, Hansen, Lunde, and Shephard (2011), placing each refresh time $t_k$ at the earliest instant by which every series $j$ has observed a new tick since $t_{k-1}$:

$$
t_k = \max_j \min\bigl\{\tau > t_{k-1} : \text{series } j \text{ ticks at } \tau\bigr\}
$$

Because no series ever sits silent across an entire refresh interval, most shared moves land in the same interval for both series.

Some attenuation still remains. Each series' value at a refresh time is its latest tick, which can lag the refresh instant by up to one of its own inter-tick intervals. A shared move occurring right before a refresh time can therefore show up in the current interval for one series and the next interval for the other. Refresh-time sampling also runs at the pace of the slowest series and discards intermediate ticks from faster series. See [Align series that tick at their own times](../how-to/align-series-that-tick-at-their-own-times.md) to build refresh grids and fit models on them.

**Lag inversion keeps every one-row return and sums back the displaced covariance across lags.** Because asynchronous sampling shifts covariance from lag 0 into nonzero lags, `ew_cov(lags=...)` tracks those lagged cross-covariances $C_\ell$ online (with $C_{-\ell}[a, b] = C_\ell[b, a]$). Calling `rheon.corr.epps_invert` sums them up to lag $L - 1$ using the triangular weights of Tóth and Kertész (2009), matching a scale of $L$ rows:

$$
\rho_L(a, b) = \frac{\displaystyle\sum_{\ell = -(L-1)}^{L-1} (L - \lvert \ell \rvert)\, C_\ell[a, b]}{\sqrt{\left(\displaystyle\sum_{\ell = -(L-1)}^{L-1} (L - \lvert \ell \rvert)\, C_\ell[a, a]\right)\left(\displaystyle\sum_{\ell = -(L-1)}^{L-1} (L - \lvert \ell \rvert)\, C_\ell[b, b]\right)}}
$$

Those weights effectively average overlapping $L$-row return covariances (and variances) over every possible starting row rather than sampling on a coarse grid. Choosing $L$ trades bias against variance: too small an $L$ misses moves separated by more than $L - 1$ rows, while too large an $L$ accumulates estimation noise across many lags. See the [API docstring](https://rheon-dev.github.io/rheon/corr.html#rheon.corr.epps_invert) for full implementation details.

## The effect and both ways out on one stream

The example below uses `rp.sim.regimes` to simulate two series with a planted correlation of 0.8, where each series ticks independently on roughly 25% of rows. It compares previous-tick sampling across three step sizes against refresh-time sampling and lag inversion at `L = 64`:

```python
import polars as pl
from rheon import polars as rp

# Simulate two series with true return correlation 0.8, each ticking on ~25% of rows.
sim = rp.sim.regimes(2, states=[0.8], transition=[[1.0]], n_blocks=1, rows_per_block=40_000,
                     async_rates=[0.25, 0.25], seed=7)
sim["rows"].select("t", "x_1", "x_2").write_parquet("own_ticks.parquet")
own_ticks = pl.read_parquet("own_ticks.parquet")
# Previous-tick sampling: forward-fill each series and measure returns every `step` rows.
last = own_ticks.select(pl.col("x_1", "x_2").forward_fill()).drop_nulls()
for step in (1, 10, 100):
    moves = last.gather_every(step).select(pl.all().diff()).drop_nulls()
    print(f"previous tick, every {step:>3} rows: corr {moves.corr()['x_1'][1]:.3f} from {moves.height} returns")
# Refresh grid: emit an aligned row whenever both series have ticked since the prior refresh.
long = own_ticks.unpivot(index="t", variable_name="series", value_name="px").drop_nulls().sort("t")
grid = rp.stream.refresh_time(long, series="series", names=["x_1", "x_2"], clock="t", value="px")
moves = grid.select(pl.col("x_1_value", "x_2_value").diff()).drop_nulls()
print(f"refresh grid:              corr {moves.corr()['x_1_value'][1]:.3f} from {moves.height} returns")
# Lag inversion: keep every 1-row return and sum lagged cross-covariances up to lag L - 1.
ones = last.select(pl.all().diff()).drop_nulls()
L = 64
lagged = rp.spec.ew_cov("c", features=["x_1", "x_2"], half_life=float("inf"), stats=[], lags=list(range(1, L)))
bank = rp.ModelBank([lagged])
bank.fit_predict(ones)
print(f"lag inversion, L = {L}:      corr {rp.corr.epps_invert(bank.gram('c')[0], lags=L)[0, 1]:.3f} from {ones.height} returns")
```

```text
previous tick, every   1 rows: corr 0.099 from 39989 returns
previous tick, every  10 rows: corr 0.514 from 3998 returns
previous tick, every 100 rows: corr 0.719 from 399 returns
refresh grid:              corr 0.531 from 6294 returns
lag inversion, L = 64:      corr 0.727 from 39989 returns
```

At 1-row resolution, previous-tick sampling recovers just one-eighth of the planted 0.8 correlation (`0.099`). Coarsening to every 100 rows recovers 0.72, but throws away 99% of the returns. Refresh-time sampling recovers two-thirds of the true correlation (`0.531` from 6,294 aligned intervals), while lag inversion recovers 0.73 using all 39,989 returns. See [REGIMES.md](../REGIMES.md#6-the-epps-effect-and-the-two-ways-out) for a multi-seed sweep across `L` on a longer stream.

## Sources

The refresh-time rule, Epps effect, and lag-inversion weights follow three papers:

| source | for |
|---|---|
| Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A. and Shephard, N. (2011). Multivariate realised kernels: consistent positive semi-definite estimators of the covariation of equity prices with noise and non-synchronous trading. *Journal of Econometrics* 162(2), 149–169. | the refresh-time rule |
| Epps, T. W. (1979). Comovements in stock prices in the very short run. *Journal of the American Statistical Association* 74(366), 291–298. | correlation collapse over short intervals |
| Tóth, B. and Kertész, J. (2009). The Epps effect revisited. *Quantitative Finance* 9(7), 793–802. | lagged co-moments and triangular inversion weights |
