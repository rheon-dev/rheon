<!-- kind: explanation -->
# How a window operator weighs the rows near each row

The window operators in [`rp.ops`](https://rheon-dev.github.io/rheon/ops.html) build streaming features and forward targets over unevenly spaced clocks. Understanding exactly which rows enter each window — and how each operator weights them across irregular intervals, ties, gaps, and sessions — lets you choose the right operator without silent lookahead or weighting surprises.

**Each window operator returns a Polars expression (a column computation like `pl.col("x") + 1`) evaluated over neighboring rows along the [clock](GLOSSARY.md#time).** Backward windows build features such as the past minute's decayed mean of a mid-price. Forward windows — enabled with `reverse=True` and a required `window_size` — build targets such as the next minute's VWAP (volume-weighted average price). Rather than re-gathering every window from scratch like Polars' `rolling`, rheon updates running sums or compact sketches incrementally as rows arrive ([What a window operator costs](PERFORMANCE.md#what-a-window-operator-costs)).

**Adding `window_size` to `rp.ops.ewm_mean` produces a *bounded EWMA*:** an exponentially weighted moving average with a hard age cutoff. Row weights still decay smoothly along the clock, while rows farther than `window_size` drop out completely instead of lingering forever.

For hands-on recipes, see [Make features that look back over the stream](how-to/make-window-features.md) (`rp.stream.with_windows`), [Make a target that looks ahead](how-to/make-a-target-that-looks-ahead.md), and [Scale a feature by its spread](how-to/scale-a-feature-by-its-spread.md) (z-scores built from `rp.ops.ewm_mean` and `rp.ops.ewm_std`). Every operator's full parameter list, defaults, and error conditions live in the [`rp.ops`](https://rheon-dev.github.io/rheon/ops.html) API reference.

## A row's weight on an uneven clock

**Exponential weights depend on elapsed clock distance from the current row, never on row count.** A row at clock age $\Delta t$ carries decay weight $2^{-\Delta t / H}$ (where $H$ is `half_life`), halving every $H$ clock units, while `half_life=float("inf")` weights every row in the window equally. Both `half_life` and `window_size` use the clock's native units: plain numbers on numeric clocks, and Polars duration strings like `"10s"` on temporal clocks. Each operator aggregates weighted rows in its own way:

| operator | how it weights rows in the window | reference benchmark |
|---|---|---|
| `rp.ops.ewm_mean` | under default `adjust=None`, each value holds over the interval ending at its row and weighs by that interval's decayed duration, preventing bursts from outweighing quiet periods and preventing repeated stamps from shifting the mean. Looking ahead (`reverse=True`), each value holds until the next row. With `adjust=True`, each row is a point mass weighted $2^{-\Delta t / H}$ | `ewm_mean_by` (`adjust=None`); Polars' `ewm_mean(adjust=True)` on a row clock (`adjust=True`) |
| `rp.ops.ewm_sum` | point-mass sum $\sum_i 2^{-\Delta t_i / H} x_i$, counting each row once at its clock value. Every row at a tied stamp receives the stamp's total (unless `ties="prefix"`). Empty windows return 0.0 under default `min_samples=0`, or null when `min_samples` is 1 or more | `ewm_sum_by` on distinct stamps (Polars runs row by row on ties); `rolling_sum_by`, including empty windows |
| `rp.ops.ewm_rate` | `ewm_sum` divided by the window's decayed clock duration (quantity per clock unit). Because each row is a point mass, it is unbiased on Poisson arrivals under `closed="left"`, and reads roughly $1 \pm \frac{\Delta \ln 2}{2 H}$ times the true rate on a regular grid of step $\Delta$ (high under `"right"`, low under `"left"`). When values represent interval totals since the prior row, use `rp.ops.ewm_mean(x / rp.ops.increment(clock))` (unbiased on grids, ~28% high on Poisson arrivals) | `ewm_sum` divided by exact decayed duration |
| `rp.ops.ewm_quantile` | point-mass weights matching `rp.ops.ewm_sum` ([Quantiles and a robust scale](#quantiles-and-a-robust-scale)) | NumPy weighted quantile (`inverted_cdf`), within 0.78% of `\|x - center\|` |
| `rp.ops.rolling_quantile` | exact unweighted quantile over a required `window_size`, backed by an order-statistic tree supporting all six Polars `interpolation` rules (`"nearest"`, `"higher"`, `"lower"`, `"midpoint"`, `"linear"`, `"equiprobable"`) | Polars' `rolling_quantile_by`, bit for bit (treating NaN/infinity as missing) |
| `rp.ops.rolling_rank` | exact unweighted rank of the current row within a required `window_size` (`closed="right"` or `"both"`, method `"average"`, `"min"`, `"max"`, or `"dense"`) | Polars' `rolling_rank_by`, bit for bit (treating NaN/infinity as missing) |
| `rp.ops.rolling_max`, `rp.ops.rolling_min` | unweighted extremum (no `half_life`); without `window_size`, tracks every row since stretch start or the latest `since` event ([The largest and smallest value, and since an event](#the-largest-and-smallest-value-and-since-an-event)) | `rolling_max_by` and `rolling_min_by`, bit for bit (rheon treats NaN/infinity as missing whereas Polars propagates NaN and keeps infinity) |
| `rp.ops.ewm_var`, `rp.ops.ewm_std` | weighted variance or standard deviation around `rp.ops.ewm_mean` (backward only). Default `bias=False` applies frequency-weight correction so a single-row window returns null, while constant multi-row windows return exact 0 | `ewm_var` and `ewm_std` (`adjust=False`) on unit-step clocks with no nulls (rheon holds the last value across null rows, unlike Polars' `ignore_nulls`; Polars before 1.44 returned 0.0 on row 1 under `bias=False`, now null as in rheon) |
| `rp.ops.ewm_moments` | single multivariate or lagged central moment term (`{"x": 3}`, `{"x": 1, "x@1": 1}`), weighted by held-interval decayed duration like `rp.ops.ewm_var` (backward only). Merged via Pébay's online rule to preserve digits far from zero. Under `window_size`, each included row contributes its full held interval (unlike `ewm_var`, which clips the oldest row at the window edge). Lags pair each row with the latest row at or before $t - k$ within `lag_tolerance` | NumPy weighted deviation products; scipy `moment`, `skew`, `kurtosis`, and `kstat` under equal weights; `rp.spec.ewm_moments` bit for bit |

Two stateless-window helpers prepare inputs for window operators inside `with_windows`:

- **`rp.ops.increment`** computes $x_t - x_{t-1}$ back to the previous present value in the same group and session (in seconds for temporal columns). It returns null on the first row of each group or session, on null inputs, and immediately after a reset.
- **`rp.ops.tick_sign`** applies the tick rule to price steps: `+1` when price rises, `-1` when it falls, and carries the last nonzero direction across zero-change steps (covering most trades on a discrete price grid). It is null whenever the step is null and on initial flat prices until the first move (chain `.fill_null(1.0)` to sign the opening trade `+1`). Multiplied by trade size, it produces signed order flow or imbalance-bar inputs.

For a row $j$ at timestamp $t_j$ evaluated at clock time $t$ with half-life $H$, point-mass operators and held-interval operators weight that row as:

```math
w_j^{\text{point}}(t) = 2^{-(t - t_j)/H}, \qquad
w_j^{\text{held}}(t) \propto \int_{t_{j-1}}^{t_j} 2^{-(t - u)/H}\,du
```

Under a forward window (`reverse=True`), each value holds forward over $[t_j, t_{j+1})$ instead of backward over $(t_{j-1}, t_j]$, with the decay exponent mirrored to $2^{-(u - t)/H}$.

See [Check the result](how-to/make-window-features.md#check-the-result) for a direct comparison of `rp.ops.ewm_mean` and `rp.ops.ewm_sum` against Polars' `ewm_mean_by` and `rolling_sum_by`.

**Rows with a missing input add nothing to a window while still receiving the window's current output.** Null, NaN, infinity, and magnitudes above `1e100` all count as missing. Unlike Polars' `ewm_mean_by` and `ewm_sum_by` (which output null on null rows), rheon evaluates the window cleanly at every row.

**A time-weighted mean weights values by duration held rather than tick frequency.** In the next snippet, `x` holds `1` across ten clock units and then prints `0` ten times inside a single clock unit. Counting rows equally lets the burst of zeros dominate, whereas `rp.ops.ewm_mean` weights each value by the time it held (with a [stretch](#which-rows-a-window-holds)'s first value anchored from before the stretch begins). This snippet builds its own data:

```python
# Construct a stream where x holds 1 from t = 0 to t = 10, then prints ten zeros in one clock unit.
burst = [10.1 + 0.1 * i for i in range(10)]
rows = pl.DataFrame({"t": [0.0, 10.0, *burst], "x": [0.0, 1.0, *[0.0] * 10], "one": 1.0})
# Compare an equal-count mean against a time-weighted mean over the last 10 clock units.
even = dict(half_life=float("inf"), window_size=10.0)
out = rp.stream.with_windows(
    rows,
    rows_in=rp.ops.ewm_sum("one", **even),                                  # count of rows inside the window
    by_count=rp.ops.ewm_sum("x", **even) / rp.ops.ewm_sum("one", **even),       # equal weight per row
    by_time=rp.ops.ewm_mean("x", **even),                                   # weight proportional to duration held
    clock="t", gap_cap=20.0,
)
last = out.row(-1, named=True)
print(f"at t = {last['t']:.1f}: {last['rows_in']:.0f} rows in the window, x = 1 on one of them, for 9 of its 10 clock units")
print(f"mean by count {last['by_count']:.3f}, time-weighted mean {last['by_time']:.3f}")
```

```text
at t = 11.0: 11 rows in the window, x = 1 on one of them, for 9 of its 10 clock units
mean by count 0.091, time-weighted mean 0.900
```

At `t = 11`, the window covers `(1, 11]`. The row at `t = 10` holds `x = 1` over `(0, 10]`, contributing 9 clock units inside `(1, 11]`, while the ten zero rows occupy only the final unit. Time-weighted averaging therefore yields 0.9, whereas counting rows equally collapses to 1 in 11 (`0.091`).

**The backward operator credits each value with the interval before its row, which is not how a quote stands.** That reading, which is Polars' `ewm_mean_by`, suits a value that describes the time before it, such as a return or an interval total. A quote stands from its own row until the next one, so the interval ending at a row was held by the previous value. For the average of a quote's path, read the previous value: `rp.ops.ewm_mean(pl.col("x") - rp.ops.increment("x"), ...)`, null on a stream's first row. A quote at `100` for 59 seconds of each minute and at `101` for the last one, read with a 60-second half-life at a row where it returns to `100`, has a decayed path average of `100.023`. `rp.ops.ewm_mean("x")` reads `100.977`, the previous-value form reads `100.023` (to `3e-8` on 20 minutes of rows).

**Looking ahead holds each value from its row to the next, but the default window leaves out the row's own stretch.** The forward window at `closed="right"` is `(t, t + w]`, so a row's own value, which stands from `t` to the next row, is not in it, and on sparse rows the window starts at the next row's value. With `closed="left"` or `"both"` the window starts at the row. Take rows at `t = 0, 1, 3` with `x = 1, 2, 4`, and a forward `rp.ops.ewm_mean("x", half_life=float("inf"), window_size=3.0, reverse=True)`. At `t = 0` it reads `2.0` at the default. Under `closed="left"` it reads `1.667`, which is `(1 + 2 + 2) / 3`: one unit of `1` and two of `2`. The two directions are therefore not mirror images: for the average of a held value over the next window, use `closed="left"`, and over the last one, use the previous-value form.

## Which rows a window holds

**Window membership matches Polars' `rolling_*_by` semantics over timestamps.** By default (`ties="instant"`), every row sharing the same clock value (*stamp*) receives the exact same window, including later rows at that stamp. Passing `ties="prefix"` restricts each row to same-stamp rows up to itself in input order:

```text
backward windows (past from stamp t, span W):
  closed="right" (default): (t - W -------- t]  includes stamp t (waits for next stamp)
  closed="left":            [t - W -------- t)  excludes stamp t (resolves immediately)

forward windows (reverse=True, ahead from stamp t, span W):
  closed="right" (default): (t -------- t + W]  excludes stamp t, includes t + W
  closed="both":            [t -------- t + W]  includes both stamp t and t + W

tied timestamps at t = 1.0: [row A (t=1.0), row B (t=1.0)] (backward, closed="right")
  ties="instant" (default): row A sees {A, B}; row B sees {A, B} (waits for next stamp)
  ties="prefix":            row A sees {A};    row B sees {A, B} (strictly causal)
```

With window span $W =$ `window_size`, `closed` controls which interval endpoints enter the window and therefore when a backward window becomes known:

| `closed` | backward window for row $t$ | when backward value is known | forward window (`reverse=True`) |
|---|---|---|---|
| `"right"` (default) | $(t - W, t]$: includes rows at stamp $t$ | at the next distinct stamp (immediately under `ties="prefix"`) | $(t, t + W]$: includes rows exactly $W$ after $t$ |
| `"left"` | $[t - W, t)$ | immediately as stamp $t$ arrives | $[t, t + W)$: includes stamp $t$ (and row $t$ itself) |
| `"both"` | $[t - W, t]$ (both endpoints) | at the next distinct stamp (immediately under `ties="prefix"`) | $[t, t + W]$ (both endpoints) |
| `"none"` | $(t - W, t)$ (neither endpoint) | immediately as stamp $t$ arrives | $(t, t + W)$ (neither endpoint) |

Summing a column of ones with infinite half-life counts rows in every window directly. On five rows — two sharing stamp `1.0` — with `window_size=2.0`:

```python
stamps = pl.DataFrame({"t": [0.0, 1.0, 1.0, 2.0, 3.5], "one": 1.0})
# Count rows in backward and forward windows under closed="right" and closed="left".
counts = rp.stream.with_windows(
    stamps,
    **{f"back_{c}": rp.ops.ewm_sum("one", half_life=float("inf"), window_size=2.0, closed=c) for c in ["right", "left"]},
    **{f"ahead_{c}": rp.ops.ewm_sum("one", half_life=float("inf"), window_size=2.0, closed=c, reverse=True) for c in ["right", "left"]},
    clock="t", gap_cap=10.0,
)
# Print the per-row window counts as an aligned table.
show = lambda v: "null" if v is None else f"{v:.0f}"
print("   t  back_right  back_left  ahead_right  ahead_left")
for r in counts.iter_rows(named=True):
    print(f"{r['t']:4.1f}  {show(r['back_right']):>10}  {show(r['back_left']):>9}"
          f"  {show(r['ahead_right']):>11}  {show(r['ahead_left']):>10}")
```

```text
   t  back_right  back_left  ahead_right  ahead_left
 0.0           1          0            3           3
 1.0           3          1            1           3
 1.0           3          1            1           3
 2.0           3          3         null        null
 3.5           2          1         null        null
```

Both rows at `t = 1.0` share identical windows under default `ties="instant"`. Looking backward with `"right"` covers `(−1, 1]` (row `0.0` plus both rows at `1.0`), whereas `"left"` covers `[−1, 1)` (row `0.0` only, leaving row `0.0` empty with sum `0`, matching `rolling_sum_by`). Any window with fewer non-missing rows than `min_samples` returns null (`ewm_sum` defaults to `min_samples=0`). Looking forward from `0.0` under `"right"` covers `(0, 2]` (both rows at `1.0` and row `2.0`). The final two rows return null because their forward windows remain open when the stream ends.

**Set `ties="prefix"` when tied timestamps must stay strictly causal in arrival order.** Supported on every window operator, `ties="prefix"` includes only same-stamp rows up to and including the current row for backward windows, and the current row plus later same-stamp rows for forward windows. Under default `ties="instant"`, the first of twenty fills stamped in the same millisecond reads the nineteenth and twentieth fills and must wait for the millisecond to end — impossible in live feature generation. With `ties="prefix"`, backward windows resolve immediately as each row arrives. Whenever `closed` excludes the row's own stamp, or timestamps never repeat, `"instant"` and `"prefix"` produce identical results:

```python
stamps = pl.DataFrame({"t": [0.0, 1.0, 1.0, 2.0, 3.5], "one": 1.0})
count = lambda ties: rp.ops.ewm_sum("one", half_life=float("inf"), window_size=2.0, ties=ties)
both = rp.stream.with_windows(
    stamps, instant=count("instant"), prefix=count("prefix"), clock="t", gap_cap=10.0
)
print(both["instant"].to_list())
print(both["prefix"].to_list())
```

```text
[1.0, 3.0, 3.0, 3.0, 2.0]
[1.0, 2.0, 3.0, 3.0, 2.0]
```

Under `"prefix"`, the first row at `1.0` counts only `0.0` and itself (`2.0`), while the second counts `0.0` and both rows at `1.0` (`3.0`).

**Window membership checks timestamps, while `ewm_mean` weights only the portion of each held interval inside the window.** Under `"left"` or `"both"`, a row sitting exactly `window_size` behind still counts toward `min_samples` (minimum non-missing observations), yet contributes zero weight to `ewm_mean` because its held interval ends at its own timestamp.

**Forward `ewm_mean` holds each row's value forward to the next row, weighting intervals inside the window.** On a regular grid of step `s`, a forward window of `window_size=s` under `closed="right"` contains only the row on the far edge whose interval begins outside the window, returning null. A window of `3 * s` averages the next two intervals. To average future rows with equal point weights of 1 instead, divide `rp.ops.ewm_sum("x", ...)` by `rp.ops.ewm_sum(pl.lit(1.0), ...)` over the same window.

**Without `window_size`, a backward operator spans every row since the start of the current stretch.** A *stretch* runs between clock breaks — beginning at row 0, after any gap exceeding `gap_cap`, after any session change, or after a reset — weighted purely by decay. Equal-weighted means, variances, and standard deviations (`half_life=float("inf")`) require a finite `window_size` and are refused without one.

**`with_windows` always emits rows in input order as soon as every operator on a row resolves.** Under default `closed="right"` and `ties="instant"`, backward windows trail by one distinct clock step, and forward windows trail by the longest look-ahead `window_size`. A silent group stalls subsequent rows by at most `gap_cap` of stream time. Only a clock column defines `gap_cap`, so combining a forward window with `group` requires `clock`. Omitting `clock` raises `ValueError`, because per-group row counters would stall every later row until EOF whenever one group went silent.

## Why a formula around the operators is element-wise

**Because `with_windows` evaluates formulas chunk by chunk, Polars expressions surrounding window operators must be strictly element-wise.** Operations that cross rows — such as `shift` — would produce different answers at chunk boundaries than mid-chunk. Rejecting them upfront guarantees chunk invariance:

| | in a formula |
|---|---|
| allowed, around at least one operator | columns, literals, arithmetic, negation, comparisons, `&` and `\|`, `log`, `exp`, `abs`, `sqrt`, `pow`, `clip`, `fill_null`, `is_null`, `is_not_null`, `is_nan`, `not`, `when/then/otherwise`, `cast` and `alias` |
| refused when building the [query](GLOSSARY.md#the-model-bank-and-what-it-reads) because results would depend on chunk boundaries | `shift`, cumulative or rolling functions, `over`, or aggregations |
| refused when building the query (compute with Polars `with_columns` instead) | any expression containing no window operator |

This snippet triggers both refusals on `trades` (interleaved quotes and trades where `mid` is always present and `side`, `quantity`, and `price` appear on trades only).
It uses `trades` from [Example data](EXAMPLE-DATA.md):

```python
clock = dict(clock="ts", gap_cap="5m", group="symbol")
lagged = rp.ops.ewm_mean("mid", half_life="5s").shift(1)       # invalid: shift crosses chunk boundaries
spread = pl.col("price") - pl.col("mid")                    # invalid: contains no window operator
for formula in [lagged, spread]:
    try:
        rp.stream.with_windows(trades, out=formula, **clock)
    except ValueError as e:
        print(str(e).split(". ")[0])
```

```text
with_windows: a formula over window operators reads each row alone, but its expression (a column computation, such as pl.col("x") + 1) holds the method shift, which it cannot read
with_windows: 'out' holds no window operator, so it reads only its own row
```

**An operator's input expression may use any allowed element-wise expression — including `rp.ops.increment` and `rp.ops.tick_sign` — but not another window operator.** To window an operator's output, materialize it in one `with_windows` call and apply a second `with_windows` call afterward ([Window an operator's output](how-to/make-window-features.md#window-an-operators-output)).

## The edges of a window: gaps, sessions and resets

**`with_windows` accepts the same clock policy keywords as a spec once for all formulas in the call:** `clock`, `gap_cap` (required with `clock`), `restart_after_step_back`, `on_step_back`, `session`, `session_gap`, and `group`. A [formula target](GLOSSARY.md#fitting-a-model) inherits these directly from its spec, and `group` isolates sessions and windows per group. Under `on_step_back="skip"`, any backward-stepping row within its group (at or below `restart_after_step_back` if set) stays in the output with null formula columns. It neither advances the clock nor enters any window, and one `ReadinessWarning` summarizes skipped rows.

**Because every window ends at a session boundary, `with_windows` does not require `session_gap` beside `session`.** Passing a numeric or duration `session_gap` is refused because no window ever decays across sessions. Only `session_gap="reset"` takes effect, discarding any forward windows still open across the boundary.

**To pause decay outside fixed daily trading hours without triggering gaps or off-hours ties, pair `rp.ops.active_time` with `rp.ops.in_periods`.** Both are stateless per-row Polars expressions requiring no `with_windows`. `rp.ops.active_time` returns an integer `Duration` counting real nanoseconds inside your schedule's daily periods plus 1 nanosecond per real millisecond. That tiny tie-break keeps off-hours rows distinct so windows never leak next-morning rows and runs resume across midnight cuts. `rp.ops.in_periods` returns the matching boolean flag to zero out off-hours learning weights ([Learn only during fixed hours](how-to/learn-only-during-fixed-hours.md)).

**Gaps exceeding `gap_cap`, session boundaries, and stretch starts truncate open windows, with output controlled by `partial`.** Backward windows reaching before row 0 or before a gap or reset are truncated the same way. A [reset](GLOSSARY.md#time) (a backward step past `restart_after_step_back`, or `session_gap="reset"`) always discards open windows as null rather than dropping rows:

| `partial` | truncated window output | formula-target behavior | default for |
|---|---|---|---|
| `"keep"` | value computed over available rows up to the boundary | row is learned from the partial target | backward windows |
| `"null"` | null | row is not learned | forward windows |
| `"drop"` | row omitted from output | target skipped (like `"null"`), while other targets still learn | |

Setting `partial` requires `window_size`, since unbounded stretches cannot be truncated. On `trades`, a 1-minute backward window is partial across each symbol's opening minute (102 rows total).
This code uses `trades` from [Example data](EXAMPLE-DATA.md):

```python
for partial in ["keep", "null", "drop"]:
    out = rp.stream.with_windows(
        trades,
        mid_mean=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m", partial=partial),
        clock="ts", gap_cap="5m", group="symbol",
    )
    print(f'partial="{partial}": {out.height} rows, {out["mid_mean"].null_count()} null')
```

```text
partial="keep": 3000 rows, 0 null
partial="null": 3000 rows, 102 null
partial="drop": 2898 rows, 0 null
```

**A forward window under `closed="right"` or `"both"` is complete — under any `partial` — if its far edge lands exactly on the final row before a gap, reset, or stream end.** Because that boundary row sits inside the window and no future row could enter it, the window is whole. Any window whose far edge extends beyond the end of the input returns null because unseen future rows could still enter it. For a formula target, a reset always clears the model and drops every pending row waiting to learn, including completed ones.

## Quantiles and a robust scale

**`rp.ops.ewm_quantile` computes weighted quantiles using the same point-mass decay weights as `rp.ops.ewm_sum`.** Each row $j$ at clock age $\Delta t_j$ carries weight $w_j = 2^{-\Delta t_j / H}$ measured from the current row. At `quantile=q`, the operator returns the smallest value whose cumulative weight share reaches $q$ — matching `np.quantile(x, q, weights=w, method="inverted_cdf")`. With `half_life=float("inf")`, every row weighs equally and it reduces to the unweighted window quantile.

**Logarithmic DDSketch bucketing keeps every quantile within 0.78% relative error at any scale.** A positive value $x = m \cdot 2^{e}$ with $m \in [1, 2)$ maps to an integer bucket index (64 buckets per power-of-two octave), with negative values mirrored below zero:

```math
b(x) = \lfloor 64 (e + m - 1) \rfloor, \qquad \text{relative error} \le \tanh\!\left(\frac{1}{128}\right) \approx 0.0078
```

Each bucket spans a ratio of at most $e^{1/64}$, bounding error to `0.78%` of $|x - c|$ around the anchor $c$ across arbitrary magnitudes and signs. At the default `center="first"`, each stretch of each group anchors at its first finite positive-weight observation, subtracting $c$ before bucketing and adding $+ c$ back on read. That keeps the quantile shift-equivariant for interval-scale and location-scale quantities far from zero relative to their spread, such as prices, yields, or indices. Uncentered buckets at `100` are `1` wide (eight to ten standard deviations on a spread of `0.05`), whereas anchoring holds error under `0.01` standard deviations. Gaps past `gap_cap`, session changes, and clock resets clear the anchor so each new stretch re-anchors on its first valid observation.

Pass `center=0.0` for ratio-scale quantities where zero is meaningful and relative accuracy near zero matters (volumes, durations, absolute returns, and residuals near zero), especially at low quantiles of skewed positive series. Pass a finite `center=c` near a known series level when a series wanders far from its starting value or may open on an outlier. Distances below the smallest normal float64 (`~2.2e-308`) map to `0`. This is the DDSketch layout (Masson, Rim, and Lee, 2019), also used for `rheon.spec.huber`'s MAD scale.

**Bounded `ewm_quantile` evicts expired rows without floating-point subtraction.** All bounded window operators maintain a two-stack queue: incoming rows push onto the front stack, and whenever the back stack empties, the front stack reverses into it. Subtracting an expired row's weight from a bucket would accumulate rounding residue over long streams. Instead, during reversal each row records three prefix weights (newest first): its bucket, its octave, and total sketch weight over newer rows. Popping an expired row restores those exact three weights in 24 bytes per row (versus ~11 KB per row for storing full textbook sketches in a 1,000-row window). Queries walk occupied octaves and then scan one 64-bucket octave, scaling only with the value range's octave span.

| window mode | internal state | typical buckets (standard normal) | relative per-row runtime |
|---|---|---|---|
| no `window_size` | one decayed sketch per stretch, rescaled every 64 half-lives and pruning tail octaves below `1e-12` weight share | 1,985 buckets (~16 KB) at half-life 500 rows | 1.9× `rp.ops.ewm_mean` |
| bounded `window_size` | active window rows, three saved weights per row, and two sketches | 1,345 buckets for a 1,000-row window | 1.7× `rp.ops.ewm_mean` |
| `reverse=True` | same as bounded `window_size` | same as bounded `window_size` | 1.9× `rp.ops.ewm_sum` |

Timings reflect the best of five interleaved passes over 2,000,000 rows (single group) through `rp.stream.with_windows`, measured on 2026-10-24 on a shared laptop at load average 8 to 12.

See [Weight rows by a robust scale of the target](how-to/weight-rows-by-a-robust-scale.md) for building a causal MAD scale with `rp.ops.ewm_quantile` without leaking future targets.

**Use `rp.ops.rolling_quantile` and `rp.ops.rolling_rank` for exact unweighted quantiles or ranks over bounded windows.** Both require `window_size` and maintain a per-group order-statistic tree supporting `O(log W)` updates and queries. `rp.ops.rolling_quantile` implements all six Polars `interpolation` methods (`"nearest"`, `"higher"`, `"lower"`, `"midpoint"`, `"linear"`, and `"equiprobable"`), matching `rolling_quantile_by` bit for bit while treating NaN, infinity, and magnitudes beyond `1e100` as missing. `rp.ops.rolling_rank` supports `"average"`, `"min"`, `"max"`, and `"dense"` under `closed="right"` or `"both"`, matching `rolling_rank_by` bit for bit. Per-group window memory is bounded by `max_state_bytes` (default 256 KB, at most `max_total_bytes`).

## Across groups at one stamp

**Cross-sectional operators aggregate across all groups sharing one timestamp and broadcast the result to each row.** `rp.ops.cross_mean`, `rp.ops.cross_std`, `rp.ops.cross_rank`, and `rp.ops.cross_quantile` compute the weighted mean, spread, rank, or quantile across each stamp's cross-section. They match whole-frame Polars expressions such as `pl.col("r").mean().over("t")` while streaming in arbitrary chunks. Subtracting the cross-sectional mean produces a *cross-sectional residual* — isolating each symbol's move relative to the market. This snippet builds its own panel:

```python
# Create a three-symbol return panel over three timestamps in clock order.
panel = pl.DataFrame(
    {
        "t": [1, 1, 1, 2, 2, 2, 3, 3, 3],
        "symbol": ["a", "b", "c"] * 3,
        "r": [0.010, 0.030, -0.010, 0.020, 0.000, 0.040, 0.000, -0.030, 0.030],
    }
)
out = rp.stream.with_windows(
    panel,
    resid=pl.col("r") - rp.ops.cross_mean("r"),                         # demean against current stamp
    rank=rp.ops.cross_rank("r"),                                        # 1 = smallest return at this stamp
    resid_before=pl.col("r") - rp.ops.cross_mean("r", closed="left"),   # demean against prior stamp (causal)
    clock="t", gap_cap=10, group="symbol",
)
print(out.select("t", "symbol", pl.col("resid", "resid_before").round(3), "rank"))
```

```text
shape: (9, 5)
┌─────┬────────┬───────┬──────────────┬──────┐
│ t   ┆ symbol ┆ resid ┆ resid_before ┆ rank │
│ --- ┆ ---    ┆ ---   ┆ ---          ┆ ---  │
│ i64 ┆ str    ┆ f64   ┆ f64          ┆ f64  │
╞═════╪════════╪═══════╪══════════════╪══════╡
│ 1   ┆ a      ┆ 0.0   ┆ null         ┆ 2.0  │
│ 1   ┆ b      ┆ 0.02  ┆ null         ┆ 3.0  │
│ 1   ┆ c      ┆ -0.02 ┆ null         ┆ 1.0  │
│ 2   ┆ a      ┆ 0.0   ┆ 0.01         ┆ 2.0  │
│ 2   ┆ b      ┆ -0.02 ┆ -0.01        ┆ 1.0  │
│ 2   ┆ c      ┆ 0.02  ┆ 0.03         ┆ 3.0  │
│ 3   ┆ a      ┆ 0.0   ┆ -0.02        ┆ 2.0  │
│ 3   ┆ b      ┆ -0.03 ┆ -0.05        ┆ 1.0  │
│ 3   ┆ c      ┆ 0.03  ┆ 0.01         ┆ 3.0  │
└─────┴────────┴───────┴──────────────┴──────┘
```

**Default `closed="right"` waits until the stamp completes, whereas `closed="left"` is strictly causal.** Because rows arrive in clock order across groups, each stamp closes on the first row of a later stamp (or at EOF), and any backward stamp raises an error naming the row. Under `closed="left"`, each row reads the previous stamp's cross-section immediately upon arrival — avoiding contemporaneous lookahead so models can learn from it safely. In that output, `resid_before` at `t = 2` subtracts the `t = 1` mean (`0.01`), leaving `t = 1` null.

**Rows with zero weight, unusable weights (outside `1e-100..1e100`), or missing inputs are excluded, and cross-sections require at least two weighted rows.** A single row has no spread or relative rank, so fewer than two rows return null. Stamps containing no valid cross-section are skipped under `"left"`, leaving the prior valid stamp active. Gaps exceeding `gap_cap`, session changes, and resets clear the previous stamp just like any window.

**Pass `neighbors=` to restrict each row's cross-section to a per-row list of group keys, or use `rp.ops.cross_ref` to broadcast one reference row.** For example, a transit stop can average adjacent stops, or a stock can average peers in its sector. A row's own group enters only if listed in `neighbors`, duplicate keys count once, and absent keys are ignored. `rp.ops.cross_ref` selects the single row matching `where=` at each stamp (such as a benchmark index return) and raises an error naming the second row if more than one row matches:

```python
# Four transit stops reading neighboring delays alongside the opening stop's delay.
delays = pl.DataFrame(
    {
        "t": [0, 0, 0, 0, 1, 1, 1, 1],
        "stop": ["s1", "s2", "s3", "s4"] * 2,
        "delay": [2.0, 4.0, 6.0, 9.0, 3.0, 3.0, 7.0, 11.0],
        "beside": [["s2"], ["s1", "s3"], ["s2", "s4"], ["s3"]] * 2,
    }
)
out = rp.stream.with_windows(
    delays,
    beside_mean=rp.ops.cross_mean("delay", neighbors="beside"),          # null when fewer than 2 neighbors exist
    first_stop=rp.ops.cross_ref("delay", where=pl.col("stop") == "s1"),
    clock="t", gap_cap=10, group="stop",
)
print(out.select("t", "stop", "beside_mean", "first_stop"))
```

```text
shape: (8, 4)
┌─────┬──────┬─────────────┬────────────┐
│ t   ┆ stop ┆ beside_mean ┆ first_stop │
│ --- ┆ ---  ┆ ---         ┆ ---        │
│ i64 ┆ str  ┆ f64         ┆ f64        │
╞═════╪══════╪═════════════╪════════════╡
│ 0   ┆ s1   ┆ null        ┆ 2.0        │
│ 0   ┆ s2   ┆ 4.0         ┆ 2.0        │
│ 0   ┆ s3   ┆ 6.5         ┆ 2.0        │
│ 0   ┆ s4   ┆ null        ┆ 2.0        │
│ 1   ┆ s1   ┆ null        ┆ 3.0        │
│ 1   ┆ s2   ┆ 5.0         ┆ 3.0        │
│ 1   ┆ s3   ┆ 7.0         ┆ 3.0        │
│ 1   ┆ s4   ┆ null        ┆ 3.0        │
└─────┴──────┴─────────────┴────────────┘
```

Because `s1` and `s4` each list only one neighbor, their `beside_mean` is null. Meanwhile `s3` averages `s2` and `s4`, giving `(4 + 9) / 2 = 6.5` at `t = 0`.

**Pass `carry=True` to read each group's latest row rather than the stamp's rows alone.** Groups rarely all print at one instant: a quote updates one symbol at a time, a sensor reports when it changes. With `carry=True` a stamp's cross-section is each group's latest row at or before it (`"right"`) or before it (`"left"`), as an as-of join gives it, so a group with no row at the stamp still counts with its last row's value. A group whose latest row has a null value (or, with `weight=`, no weight above 0) counts with nothing, where `forward_fill` on the values would fill it, so a value is never carried past a row of its group saying it is unknown. Carrying needs `group=`: without it every row is one group, and the call is refused. A session is a group's own, so a group's new session replaces that group's value alone. `max_age=` sets the age at which a carried value leaves (an age of `max_age` or more counts with nothing). A value older than `gap_cap` leaves as its group's own windows would start over. A clock break or a reset of the stream drops every value carried. Under `"left"` a carried rank ranks the row in its group's place. The group's value before the stamp leaves the cross-section, so ranks run from 1 to the number of groups. Ranked beside its own earlier value instead, a group holding 1 among groups holding 2 and 3 would rank 1.5 while it held still and 2 once it rose a little. `rp.ops.cross_min` and `rp.ops.cross_max` read the least and greatest value of the cross-section, carried or not:

```python
# Quotes that arrive one symbol at a time; each row reads every symbol's latest quote.
quotes = pl.DataFrame(
    {
        "t": [1, 2, 3, 4, 9],
        "symbol": ["a", "b", "c", "a", "b"],
        "q": [10.0, 12.0, 11.0, 10.5, 12.5],
    }
)
out = rp.stream.with_windows(
    quotes,
    mean=rp.ops.cross_mean("q", carry=True),
    fresh_low=rp.ops.cross_min("q", carry=True, max_age=5),   # a quote 5 units old has left
    clock="t", gap_cap=10, group="symbol",
)
print(out.with_columns(pl.col("mean").round(2)))
```

```text
shape: (5, 5)
┌─────┬────────┬──────┬───────┬───────────┐
│ t   ┆ symbol ┆ q    ┆ mean  ┆ fresh_low │
│ --- ┆ ---    ┆ ---  ┆ ---   ┆ ---       │
│ i64 ┆ str    ┆ f64  ┆ f64   ┆ f64       │
╞═════╪════════╪══════╪═══════╪═══════════╡
│ 1   ┆ a      ┆ 10.0 ┆ null  ┆ null      │
│ 2   ┆ b      ┆ 12.0 ┆ 11.0  ┆ 10.0      │
│ 3   ┆ c      ┆ 11.0 ┆ 11.0  ┆ 10.0      │
│ 4   ┆ a      ┆ 10.5 ┆ 11.17 ┆ 10.5      │
│ 9   ┆ b      ┆ 12.5 ┆ 11.33 ┆ null      │
└─────┴────────┴──────┴───────┴───────────┘
```

At `t = 9` the mean still reads all three symbols, while `fresh_low` has only `b`'s new quote: `a`'s (5 old) and `c`'s (6 old) have left, and one value is no cross-section.

**A carried mean and standard deviation are held exactly.** Values come and go as groups update, so a running sum in doubles would gather the rounding of every value that ever passed through it. The carried sums of weights, values and squares are kept as exact integers, each product a whole integer product of the mantissas, with no rounding. A value that leaves takes away exactly what it added, and the mean and the variance are each formed from the exact sums and rounded once. The quantile, rank, minimum and maximum read an order tree of the carried values. Their state is each group's latest row, about 104 bytes a group (152 for an ordered statistic), plus up to about 2 KB of exact sums for a mean or a deviation. It counts against `max_state_bytes`, whose default of 256 KB carries about 2,500 groups (1,700 ordered). `carry=True` takes no `neighbors=`, a carried quantile or rank no `weight=`, and a carried rank no `method="ordinal"`, since the cross-section keeps each group's value and not the order its tied values came in.

**Cross-section state buffers only the active stamp, bounded by `max_state_bytes`.** Memory scales solely with rows per stamp, never with total stream length. Reaching half of `max_state_bytes` emits one `RheonWarning`, and exceeding the cap refuses the offending row. Ranks, quantiles, and neighbor lookups retain each row's value (and the previous stamp's values under `"left"`). Check each operator's docstring for exact bytes per row.

**Cross-sectional operators require all groups' rows for a stamp in one stream.** If a message broker such as Kafka partitions rows by group key, timestamps are split across partitions. Merge groups into a single ordered consumer (such as a single-partition topic) before running cross-sectional operators.

## A profile by the phase of a period

**`rp.ops.ewm_profile` tracks a column's recurring seasonal pattern across a fixed cycle such as hour of day or day of week.** For each group, it maintains either binned decayed statistics (mean, variance, or quantile per phase bin) or a smooth periodic Fourier curve (`harmonics=`), emitting each row's expected value at its own phase. Wrapping it in element-wise expressions gives additive (`x - profile`) or multiplicative (`x / profile`, `x / std_profile`) seasonal adjustment. Under `closed="left"`, each row reads only prior cycles with zero contemporaneous leakage:

```python
from datetime import datetime, timedelta

# Simulate 6-hourly Amsterdam delays over three days (including spring DST), peaking at 06:00.
start = datetime(2026, 3, 27)
delays = pl.DataFrame(
    {
        "t": [start + timedelta(hours=6 * i) for i in range(12)],
        "delay": [1.0, 8.0, 3.0, 2.0, 2.0, 10.0, 4.0, 2.0, 1.0, 9.0, 3.0, 3.0],
    }
).with_columns(pl.col("t").dt.replace_time_zone("Europe/Amsterdam"))
out = rp.stream.with_windows(
    delays,
    usual=rp.ops.ewm_profile("delay", period="1d", bins=4, half_life="7d", closed="left"),
    clock="t", gap_cap="1d",
)
out = out.with_columns(excess=pl.col("delay") - pl.col("usual"))  # subtract historical level for this time of day
print(out.tail(4).select(pl.col("t").dt.strftime("%m-%d %H:%M"), "delay", pl.col("usual", "excess").round(2)))
```

```text
shape: (4, 4)
┌─────────────┬───────┬───────┬────────┐
│ t           ┆ delay ┆ usual ┆ excess │
│ ---         ┆ ---   ┆ ---   ┆ ---    │
│ str         ┆ f64   ┆ f64   ┆ f64    │
╞═════════════╪═══════╪═══════╪════════╡
│ 03-29 00:00 ┆ 1.0   ┆ 1.52  ┆ -0.52  │
│ 03-29 06:00 ┆ 9.0   ┆ 9.05  ┆ -0.05  │
│ 03-29 12:00 ┆ 3.0   ┆ 3.52  ┆ -0.52  │
│ 03-29 18:00 ┆ 3.0   ┆ 2.0   ┆ 1.0    │
└─────────────┴───────┴───────┴────────┘
```

At `06:00`, the baseline is roughly `9`, so a delay of `9` shows near-zero excess (`-0.05`), whereas the same reading at midnight would stand out sharply.

**Phases follow local wall-clock time in the column's time zone, matching Polars' `dt` namespace.** In the Amsterdam example, the third day springs forward for daylight saving time — `06:00` arrives five elapsed hours after midnight yet still aligns with the `06:00` rush-hour phase. Formally, phase equals `w − w.dt.truncate(period)` minus any `offset`, where `w` is wall time (`t.dt.replace_time_zone(None)`). Any whole-week period (`"1w"`, `"7d"`, or `"168h"`) aligns to Monday (whereas Polars aligns `"7d"` to the Thursday epoch). Variable-length calendar periods like `"1mo"` have no fixed cycle duration and are refused.

**Each phase emits once it has seen `min_samples` rows (default 1), and profiles persist across gaps and session changes.** Because a phase's weighted average is a ratio, uniform aging cancels out — an unvisited bin retains its last estimate until new rows arrive or a `window_size` expires old rows. Gaps past `gap_cap` and overnight session boundaries preserve the profile because phases anchor to the absolute clock. Only an explicit reset clears it. Under `window_size`, each phase evicts old rows through a two-stack queue without floating-point subtraction, matching `rp.ops.ewm_mean`.

Harmonic profiles (`harmonics=`) emit null whenever fewer than $2K + 1$ distinct phases (for $K =$ `harmonics`) have been observed or when predicting outside observed phases where extrapolation blows up variance. Their variance estimate smooths squared residuals divided by local leverage (matching binned variance correction), returning null whenever the curve interpolates a single weighted point exactly.

**Per-group profile memory is fixed by cycle structure and window bounds, enforced against `max_state_bytes`.** Binned profiles use 56 bytes per bin plus active rows under `window_size` (see the docstring for exact figures). Configurations whose fixed bins exceed `max_state_bytes` are refused upfront, while data-dependent buffers (window rows or quantile sketches) warn once at half capacity and refuse any row exceeding the cap.

## Seasonal terms, and STL and MSTL read late

**`rp.ops.fourier` and `rp.ops.calendar_fourier` generate stateless sine and cosine phase features directly in Polars.** Fixed periods (`"1d"`, `"1w"`) and calendar periods (`"1mo"`, `"1y"`) require no `with_windows` and feed straight into linear models. Both evaluate on wall-clock time for zoned columns. They match statsmodels' `Fourier` and `CalendarFourier` bit for bit at the same reduced phase, avoiding the phase drift statsmodels accumulates over long runs (`1.8e-12` after 400 daily periods of hourly rows).

**`rp.ops.stl` and `rp.ops.mstl` run exact statsmodels-equivalent `STL` and `MSTL` decompositions over a trailing ring of $W$ rows, emitted `lag` rows late.** Because seasonal-trend smoothers revise their newest estimates as future rows arrive, rheon emits row $t - \text{lag}$'s finalized decomposition at row $t$ once it stops moving. By default $W = 2h + 1$ and the lag is $h + 1$, with $h = \max_p p(s - 1)/2$ as the seasonal smoother's reach. That gives 145 rows and a lag of 73 for hourly daily seasonality, or 2,353 rows and a lag of 1,177 for hourly daily-plus-weekly MSTL:

```python
# Simulate three weeks of hourly load with a daily cycle, linear trend, and one +25 shock at t = 300.
hours = 21 * 24
load = pl.DataFrame({"t": range(hours)}).with_columns(
    load=100 + 0.05 * pl.col("t") + 10 * ((pl.col("t") % 24 - 12).abs() < 4).cast(pl.Float64)
    + pl.when(pl.col("t") == 300).then(25.0).otherwise(0.0)
)
out = rp.stream.with_windows(
    load,
    rp.ops.stl("load", period=24, component="trend").alias("level"),
    rp.ops.stl("load", period=24, component="resid").alias("surprise"),
    clock="t", gap_cap=1.0,
)
# Outputs lag by 73 hours, so the t = 300 shock appears at t = 373.
print(out.filter(pl.col("t").is_in([372, 373, 374])).select("t", pl.col("level", "surprise").round(2)))
```

```text
shape: (3, 3)
┌─────┬────────┬──────────┐
│ t   ┆ level  ┆ surprise │
│ --- ┆ ---    ┆ ---      │
│ i64 ┆ f64    ┆ f64      │
╞═════╪════════╪══════════╡
│ 372 ┆ 118.83 ┆ -0.67    │
│ 373 ┆ 118.87 ┆ 17.15    │
│ 374 ┆ 118.93 ┆ -0.67    │
└─────┴────────┴──────────┘
```

**Default `closed="left"` excludes the current row from its own decomposition.** Switching to `closed="right"` includes the current row, which leaks the target if you decompose a series and immediately use the result to predict itself. Treat `resid` as a retrospective diagnostic after `lag` rows, not as a live feature for the next tick.

**Null inputs are skipped without advancing the lag counter, while gaps, session boundaries, and resets clear the ring buffer.** Because STL indexes phases purely by row position, a missing gap shifts every subsequent seasonal phase. Each group's ring requires $8W + 24$ bytes, checked against `max_state_bytes` (default 256 KB) when building the query. For example, daily-plus-weekly minute-level MSTL needs 1,128,992 bytes and is refused unless you increase `max_state_bytes`.

Choose among the three seasonal tools by how you plan to use the output:

| goal | operator | why |
|---|---|---|
| feed seasonal basis columns into a regression | `rp.ops.fourier`, `rp.ops.calendar_fourier` | stateless, zero lag, supports calendar months, quarters, and years; the model learns weights jointly with other features |
| normalize a live series by its typical level, spread, or quantile at this phase | `rp.ops.ewm_profile` | online per-phase estimate with zero delay; supports arbitrary shapes, variance profiles, and quantile profiles |
| recover exact statsmodels-style trend, seasonal, and residual components | `rp.ops.stl`, `rp.ops.mstl` | standard LOESS decomposition, requiring regular spacing and arriving `lag` rows late |

## Basis expansions: splines, hinges and interactions

**`rp.ops.bspline`, `rp.ops.natural_spline`, `rp.ops.hinge`, and `rp.ops.interactions` build smooth nonlinear and interaction features as stateless Polars expressions.** Because they hold no state and never read across rows, they require no `with_windows`, stream lazily in any `LazyFrame` query, and stay chunk-invariant.

- **`rp.ops.bspline(input, knots, *, degree=3, include_bias=False, extrapolation="constant")`** constructs clamped B-spline basis columns over strictly increasing knots $[k_0, \dots, k_{K-1}]$ (repeating boundary knots `degree + 1` times), matching `scipy.interpolate.BSpline.design_matrix` and R's `splines::bs`. Omitting the first column under default `include_bias=False` avoids collinearity with an intercept.
- **`rp.ops.natural_spline(input, knots, *, include_bias=False)`** projects the clamped cubic B-spline basis onto the orthonormal nullspace of its boundary second-derivative constraints via Householder QR, matching R's `splines::ns`. Basis functions have zero second derivative at $k_0$ and $k_{K-1}$ and extrapolate linearly outside them. Paired with `rheon.spec.sgd(loss="logistic")`, it yields an online spline probability calibrator.
- **`rp.ops.hinge(input, knots)`** emits piecewise-linear hinge columns $\max(0, x - k)$ at each knot $k$ (pass `input` itself in `features` if you also want a baseline slope).
- **`rp.ops.interactions(inputs, *, degree=2, include_self=False, separator="_x_")`** emits all polynomial interaction products of degree `2` through `degree` in lexicographic order, matching the nonlinear terms of scikit-learn's `PolynomialFeatures`.

Null inputs produce null outputs and NaN inputs produce NaN outputs across all four builders.

Each spline basis function is piecewise polynomial across knot intervals. Rheon precomputes exact polynomial coefficients at expression construction time (folding in the QR projection for `natural_spline`), rounds once, and compiles each column into a single `when/then` chain evaluated via Horner's rule.

## The largest and smallest value, and since an event

**`rp.ops.rolling_max` and `rp.ops.rolling_min` track exact window extrema matching Polars' `rolling_max_by` and `rolling_min_by` bit for bit.** Under tied signed zeros (`0.0` vs `-0.0`), backward windows keep the earliest row (matching Polars) and forward windows keep the latest row so reversing a stream mirrors backward and forward results identically. As across all rheon operators, NaN, infinity, and magnitudes past `1e100` count as missing — unlike Polars' `rolling_max_by`, which propagates NaN across the window and retains infinity.

**Pass `since=` to reset an extremum at any row-level boolean event** (such as `pl.col("new_period")`). If any row at a given stamp satisfies `since`, the window begins at that stamp: every row at that stamp enters and every earlier row leaves, preventing split outputs within one stamp. Under `closed="left"` or `"none"`, the event stamp itself returns null because its own rows lie outside the window. When combined with `window_size`, windows shortened by a `since` event follow `partial`. Events are scoped to their own operator and group. Gaps exceeding `gap_cap` and session boundaries also reset running extrema (use a wide `gap_cap` to preserve high-water marks across long gaps). Combining `since` with `reverse=True` is not yet supported because forward event-bounded windows have no standard completion rule.

**Subtracting a running `rolling_max` from the current value computes streaming drawdown directly:**

```python
import polars as pl
import rheon.polars as rp

rows = pl.DataFrame({
    "t": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    "equity": [1.0, 3.0, 2.0, 4.0, 1.0, 2.0],
    "new_period": [False, False, False, False, True, False],
})
peak = rp.ops.rolling_max("equity", since="new_period")
out = rp.stream.with_windows(
    rows, peak=peak, drawdown=pl.col("equity") - peak, clock="t", gap_cap=10.0
)
print(out["drawdown"].to_list())
```

```text
[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]
```

To compute running maximum drawdown, pass the materialized `drawdown` column to `rp.ops.rolling_min` in a second `with_windows` call (since window operators cannot nest directly).

**Memory footprint stays O(1) without `window_size` and bounded by `max_state_bytes` with it.** Unbounded running extrema store only one value and count per group. Bounded windows keep active window rows plus one extra double per row. A standalone extremum uses 112 bytes per row (32 for the row, 72 for operator value, sums, and anchor time, plus 8 for the extremum). Additional operators sharing the same window add 72 bytes per row (80 for another extremum). Because clocked windows buffer every row within their span, bursts fill the buffer up to `max_state_bytes` (default 256 KB per group, at most `max_total_bytes`). Row-count windows exceeding the cap are refused when building the query, while clocked windows refuse the specific row that crosses the cap.

## A stream's health: run lengths and two clocks

**`rp.ops.run_length` counts consecutive rows holding the same value, surfacing frozen feeds or stuck sensors.** Each row emits its 1-based index inside the current run — a streaming form of Polars' `rle`. Consecutive nulls form one run, a null next to a number breaks the run on both sides, and `0.0` equals `-0.0`. NaN, infinity, and magnitudes above `1e100` count as missing and join null runs. Setting `abs_tol` treats adjacent values within `abs_tol` as continuing the run (allowing gradual creep). Runs reset on session boundaries and resets (matching `rp.ops.increment`) while persisting across clock gaps because a value held across silence is still frozen.

**`rp.ops.clock_lag` and `rp.ops.clock_drift` monitor feed freshness whenever rows carry both an event timestamp and an arrival timestamp.** Defining lag as $d_i = t_{\text{arrival}, i} - t_{\text{event}, i}$, `rp.ops.clock_lag` computes its exponentially weighted mean with weights $w_i = 2^{-(t - t_i)/H}$ along the stream clock. `rp.ops.clock_drift` computes the weighted least-squares slope of lag against arrival time: `0` for constant latency, or `0.001` for a feed slipping one millisecond per second. Drift is null until at least two distinct arrival times appear. Both operators reset at clock breaks and resets.

Neither operator buffers a window — `run_length` stores three numbers per group and `clock_drift` stores six — keeping state constant for streams of any length:

```python
feed = pl.DataFrame({
    "arrival": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    "event": [-0.1, 0.85, 1.8, 2.7, 3.6, 4.5],
    "x": [1.0, 2.0, 2.0, 2.0, 2.0, 3.0],
})
# Track a 4-row freeze on x = 2.0 alongside lag growing from 0.1 to 0.5.
out = rp.stream.with_windows(
    feed,
    held=rp.ops.run_length("x"),
    lag=rp.ops.clock_lag("arrival", "event", half_life=float("inf")),
    drift=rp.ops.clock_drift("arrival", "event", half_life=float("inf")),
    clock="arrival", gap_cap=10.0,
)
print(out.select("held", pl.col("lag", "drift").round(3)))
```

```text
shape: (6, 3)
┌──────┬───────┬───────┐
│ held ┆ lag   ┆ drift │
│ ---  ┆ ---   ┆ ---   │
│ f64  ┆ f64   ┆ f64   │
╞══════╪═══════╪═══════╡
│ 1.0  ┆ 0.1   ┆ null  │
│ 1.0  ┆ 0.125 ┆ 0.05  │
│ 2.0  ┆ 0.15  ┆ 0.05  │
│ 3.0  ┆ 0.187 ┆ 0.065 │
│ 4.0  ┆ 0.23  ┆ 0.075 │
│ 1.0  ┆ 0.275 ┆ 0.081 │
└──────┴───────┴───────┘
```

The freeze on `2.0` climbs to `4.0` before `3.0` ends it. Drift is null on row 0 (a single arrival time defines no slope) and then tracks the rising latency equally across rows under `half_life=float("inf")`.

**`rp.ops.clock_step` summarizes inter-arrival spacing, duplicate stamps, and out-of-order events.** On each row, it computes the step from the group's prior timestamp and applies decay weights $w_i = 2^{-(t - t_i)/H}$ along the stream clock. Supported statistics are `stat="mean"` (default), `"var"`, and `"std"` (corrected for weight inequality like Polars' `ewm_var` unless `bias=True`), plus `"zeros"` (decayed weight of zero-step ties) and `"backs"` (decayed weight of negative steps). Applied to the stream clock, it tracks cadence regularity. Applied to an event timestamp on an arrival-clocked stream, `"backs"` counts out-of-order arrivals. Centered moment updates (matching `rp.ops.ewm_moments`) preserve full precision even on 16-digit epoch timestamps. Missing timestamps emit null without bridging across the gap, and state clears at clock breaks and resets while storing only a handful of numbers per group:

```python
feed = pl.DataFrame({"t": [0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 5.0]})
out = rp.stream.with_windows(
    feed,
    step=rp.ops.clock_step("t", half_life=float("inf")),
    repeats=rp.ops.clock_step("t", half_life=float("inf"), stat="zeros"),
    clock="t", gap_cap=10.0,
)
print(out.select(pl.col("step").round(3), "repeats"))
```

```text
shape: (7, 2)
┌───────┬─────────┐
│ step  ┆ repeats │
│ ---   ┆ ---     │
│ f64   ┆ f64     │
╞═══════╪═════════╡
│ null  ┆ 0.0     │
│ 1.0   ┆ 0.0     │
│ 0.5   ┆ 1.0     │
│ 0.667 ┆ 1.0     │
│ 0.5   ┆ 2.0     │
│ 0.4   ┆ 3.0     │
│ 0.833 ┆ 3.0     │
└───────┴─────────┘
```

## Saving and resuming a window run

**A saved window-run state preserves every buffered row waiting for a forward window to close, emitting those rows first when resumed.** Backward windows waiting only for the next distinct timestamp flush at EOF instead of staying open. A resumed run therefore refuses any new file starting at that final stamp, preventing later rows from retroactively joining it. Chained runs therefore match a single uninterrupted pass bit for bit. See [Resume a window run](how-to/resume-a-window-run.md) for saving, resuming across file cuts or slices, and understanding boundary refusals.
