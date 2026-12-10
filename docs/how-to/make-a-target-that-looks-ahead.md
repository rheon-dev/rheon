<!-- kind: how-to -->
# Make a target that looks ahead

Predict a forward-looking quantity computed from future rows—such as the next minute's VWAP minus the current mid-price—either as a [formula target](../GLOSSARY.md#fitting-a-model) resolved inside the bank or as a precomputed column paired with an `embargo`.

## Prerequisites

Make sure you have the library, a clocked stream, and a regression spec ready:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipes read `trades.parquet` (interleaved quotes and trades where `mid` is always populated and `side`, `quantity`, and `price` are null on quotes).
- A [clock](../GLOSSARY.md#time) column (`ts` here) sorted in clock order ([Put rows in clock order](put-rows-in-clock-order.md)), plus the required [`gap_cap`](../GLOSSARY.md#time). Clock steps longer than `gap_cap` close open windows and cap model decay.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) for a regression model. Formula targets are refused on four model groups: feature-only models, `ew_class`, `seqtest`, and `ftrl`/`sgd` with probability or count losses.

## Give the target as a formula in the spec's targets

A [formula target](../GLOSSARY.md#fitting-a-model) is a Polars expression (a column computation such as `pl.col("x") + 1`) containing at least one forward-looking [window operator](../GLOSSARY.md#fitting-a-model) (`reverse=True`). The bank evaluates each [group](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s forward window internally on the spec's clock while groups interleave freely. It predicts each row immediately, then waits until both the look-ahead window closes and the spec's [`embargo`](../GLOSSARY.md#time) elapses before learning from it ([A target that looks ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead)).

1. **Build the target expression with `reverse=True` and name it via `.alias()`.** Eight `rp.ops` operators support `reverse=True` (each requiring `window_size`): `rp.ops.ewm_mean`, `rp.ops.ewm_sum`, `rp.ops.ewm_rate`, `rp.ops.ewm_quantile`, `rolling_max`, `rolling_min`, `rolling_quantile`, and `rolling_rank`. The alias sets the output field names (`.alias("fwd_edge")` creates `pred_fwd_edge`). Expressions with no forward operator are refused with `ValueError` ([Make a target known at its own row](#make-a-target-known-at-its-own-row)).
2. **Pass the expression directly inside `targets=[...]`.**
3. **Set `embargo` to at least the longest `window_size` among your formula targets.** `fit_predict` refuses any shorter embargo before reading a row. To fit without emitting predictions (where a shorter or zero embargo is allowed), use `bank.fit` or `--no-output` on the command line.
4. **Match `clock`, `gap_cap`, and `group` with your feature windows.** As in `with_windows`, `group` requires `clock`, and `group_close` is refused beside formula targets.
5. **Run the query.** `pred_<name>` populates once warm-up gates clear, while `resid_<name>` stays null on every row because the future target is unknown at prediction time. Diagnostics still consume each delayed residual when the row is learned ([Learn targets known late](learn-targets-known-late.md)). Both `pred` and `resid` stay on the target's scale.

This recipe fits the next minute's exponentially weighted VWAP minus `mid` on two backward trends from `trades.parquet` ([Example data](../EXAMPLE-DATA.md)) and confirms that an embargo shorter than `window_size` is refused:

```python
# Build backward mid trends on a clock policy shared with the spec.
clock = dict(clock="ts", gap_cap="5m", group="symbol")             # shared clock settings
trends = pl.scan_parquet("trades.parquet").rheon.with_windows(    # trailing mid trends
    trend_5s=pl.col("mid") - rp.ops.ewm_mean("mid", half_life="5s", window_size="2m"),
    trend_30s=pl.col("mid") - rp.ops.ewm_mean("mid", half_life="30s", window_size="2m"),
    **clock,
)
# 1. Define the forward target: next minute's VWAP minus current mid.
notional = pl.col("price") * pl.col("quantity")
next_minute = dict(half_life="10s", window_size="1m", reverse=True)
fwd_edge = (rp.ops.ewm_sum(notional, **next_minute) / rp.ops.ewm_sum("quantity", **next_minute) - pl.col("mid")).alias("fwd_edge")
# 2 to 4. Pass fwd_edge in targets under a 2-minute embargo (>= 1m window_size).
edge = rp.spec.ewridge("edge", targets=[fwd_edge], features=["trend_5s", "trend_30s"],
                       half_life="30m", embargo="2m", **clock)
fitted = trends.rheon.fit_predict([edge]).collect()      # 5. stream through the bank
expression = fitted["edge"].struct
print(f"rows {fitted.height}, of which predicted {fitted.height - expression.field('pred_fwd_edge').null_count()}")
print(f"resid_fwd_edge null on {expression.field('resid_fwd_edge').null_count()} rows")

# Verify that fit_predict rejects any embargo shorter than the 1m forward window.
short = rp.spec.ewridge("short", targets=[fwd_edge], features=["trend_5s"], half_life="30m", embargo="30s", **clock)
try:
    trends.rheon.fit_predict([short])                    # rejected when building the query
except ValueError as e:
    print(str(e).split(". ")[0])
```

```text
rows 3000, of which predicted 2761
resid_fwd_edge null on 3000 rows
spec "short": fit_predict needs an embargo of at least 1m, the longest window_size among the look-ahead window operators of its formula targets, but it is 30s
```

See [Make features that look back over the stream](make-window-features.md) for how the trailing `trends` features work.

### Tied timestamps on look-ahead targets

**Check `ties` whenever your stream has repeated timestamps and your forward window uses `closed="left"` or `"both"`.** Under the default `closed="right"` (`(t, t + w]`) or `closed="none"`, the row's own timestamp lies outside the forward window, so `ties="instant"` and `ties="prefix"` produce identical targets. Under `closed="left"` (`[t, t + w)`) or `closed="both"` (`[t, t + w]`), the row's own timestamp is included:

- **`ties="instant"` (default)** includes every row sharing the current timestamp, including rows preceding the current row at that timestamp.
- **`ties="prefix"`** holds only the current row and subsequent rows at that timestamp in frame order (mirroring backward `"prefix"`), so a forward target never reads preceding rows of the same timestamp.

On streams with distinct timestamps, both settings agree bit-for-bit ([Control tied timestamps with `ties`](make-window-features.md#control-tied-timestamps-with-ties)).

## Check the targets the model learned

**Materialize the exact targets the bank learned using `.rheon.with_windows(fwd_edge, like=edge)` on the feature query.** Passing `like=edge` copies the spec's clock settings (refusing duplicate clock keywords) and nulls the target on every row the spec would skip.

**Passing that column in `targets` under the same `embargo` matches the formula target row for row, with one boundary case.** When `embargo == window_size` under default `closed="right"` and a row lands exactly `window_size` after another, the column form learns at that boundary row while the formula form waits for the next distinct timestamp. With `embargo="2m"` (past the 1-minute window), both agree to `0.0`. This check reuses `trends`, `clock`, `fwd_edge`, `edge`, and `fitted` from [Give the target as a formula in the spec's targets](#give-the-target-as-a-formula-in-the-specs-targets):

```python
# Materialize fwd_edge as a column with like=edge and fit the identical model on it.
as_column = trends.rheon.with_windows(fwd_edge, like=edge).collect()   # exact targets learned by edge
by_column = rp.spec.ewridge("by_column", targets=["fwd_edge"], features=["trend_5s", "trend_30s"],
                            half_life="30m", embargo="2m", **clock)     # same spec reading the column
column_form = as_column.rheon.fit_predict([by_column])

# Verify bit-for-bit agreement in predictions across both forms.
expression, column = fitted["edge"].struct, column_form["by_column"].struct
print(f"largest difference between the two forms: {(expression.field('pred_fwd_edge') - column.field('pred_fwd_edge')).abs().max()}")
```

```text
largest difference between the two forms: 0.0
```

## Make the target a column before the bank

**Precompute the forward target with `rp.stream.with_windows` before the bank whenever you want `resid_<target>` populated on every row whose window has closed—and always pair it with an `embargo` of at least `window_size`.** Because the target value already sits on the row at prediction time, the bank computes `resid_<target>` immediately. Its predictions match the formula form outside the exact boundary case in [Check the targets the model learned](#check-the-targets-the-model-learned). Omitting the matching `embargo` would leak future observations into the model immediately, just as with any precomputed forward column ([Learn targets known late](learn-targets-known-late.md)).

1. **Compute the target column via `rp.stream.with_windows(query, target, like=spec)`** so clock settings and skipped-row masks match automatically.
2. **Pass the column name in `targets` with the same `embargo`.**
3. **Execute the query.** Every row whose forward window closed before stream end receives a residual.

This recipe compares formula-target and column-target runs for the next 5 minutes' mean trade price minus `mid` on `trades.parquet` ([Example data](../EXAMPLE-DATA.md)). Because `pred` sits on the target's scale, `pred + mid` predicts the future mean price:

```python
# Define signed trade flow and a 5-minute look-ahead mean price move.
flows = pl.scan_parquet("trades.parquet").with_columns(                   # lazy query adding signed trade flow
    flow=pl.when(pl.col("side") == "buy").then(pl.col("quantity")).otherwise(-pl.col("quantity"))
)
fwd_move = (
    rp.ops.ewm_mean("price", half_life=float("inf"), window_size="5m", reverse=True)       # next 5m unweighted mean trade price
    - pl.col("mid")                                                        # minus current mid
).alias("fwd_move")                                                        # output target name
ahead_5m = rp.spec.ewridge("ahead_5m", targets=[fwd_move], features=["flow"],
                           clock="ts", gap_cap="5m", half_life="30m", embargo="5m", group="symbol")
moves = flows.rheon.fit_predict([ahead_5m]).rheon.unnest([ahead_5m]).collect()   # formula-target run

# Run the identical spec with fwd_move precomputed via with_windows(..., like=ahead_5m).
as_column = {**ahead_5m, "targets": ["fwd_move"]}                      # copy spec dict targeting the column
made = rp.stream.with_windows(flows, fwd_move, like=ahead_5m).rheon.fit_predict([as_column])   # match clock policy via like=
column = made.rheon.unnest([as_column]).collect()

# Compare predictions and non-null residual counts across both forms.
same = (moves["pred_fwd_move"] == column["pred_fwd_move"]).sum()
print(f"rows predicted: {moves['pred_fwd_move'].count()} by the expression, {column['pred_fwd_move'].count()} by the column, {same} equal")
# Formula targets leave resid null; precomputed columns emit residuals except in the final 5 minutes.
print(f"residuals: {moves['resid_fwd_move'].count()} from the expression, {column['resid_fwd_move'].count()} from the column")
```

```text
rows predicted: 733 by the expression, 733 by the column, 733 equal
residuals: 0 from the expression, 556 from the column
```

**Choose the column form for throughput or the formula form for lower peak RAM.** Polars pipelines the column form's window and bank stages concurrently, whereas the formula form resolves windows sequentially inside the bank. On 16M rows, the column form ran in `5.87 s` at `1.23 GB` peak memory versus `9.37 s` at `1.09 GB` for the formula form ([What a window operator costs](../PERFORMANCE.md#what-a-window-operator-costs)).

## Write a ratio target to sit about zero

**Center ratio targets around zero using `ratio − 1` or `.log()` instead of raw `price / mid`.** Directional metrics such as `hit_rate` test whether predictions and targets share the same sign ([Is another model better?](../DIAGNOSTICS.md#is-another-model-better)). A positive price ratio hovers near `1`, causing `hit_rate` to read `1.00` regardless of skill. Differences and log ratios center at zero—for example, `(rp.ops.ewm_mean("price", half_life=float("inf"), window_size="5m", reverse=True) / pl.col("mid")).log().alias("fwd_log")`, mapped back to price units via `mid * exp(pred)`.

This recipe contrasts all four target forms on `trades.parquet` ([Example data](../EXAMPLE-DATA.md)):

```python
flows = pl.scan_parquet("trades.parquet").with_columns(
    flow=pl.when(pl.col("side") == "buy").then(pl.col("quantity")).otherwise(-pl.col("quantity"))
)
# Build raw ratio, excess return, log return, and price difference targets.
returns = flows.with_columns(
    ratio=pl.col("price") / pl.col("mid"),                              # centered near 1.0
    fwd_return=pl.col("price") / pl.col("mid") - 1,                     # centered near 0.0
    log_ret=(pl.col("price") / pl.col("mid")).log(),                    # log ratio centered near 0.0
    diff=pl.col("price") - pl.col("mid"),                               # raw difference centered near 0.0
)
vs_mid = rp.spec.ewridge("vs_mid", targets=["ratio", "fwd_return", "log_ret", "diff"], features=["flow"],
                         clock="ts", gap_cap="5m", half_life="30m", group="symbol", emit_metrics=True)
against_mid = returns.rheon.fit_predict([vs_mid]).rheon.unnest([vs_mid]).collect()
# Compare each target form's directional hit rate.
for target in ["ratio", "fwd_return", "log_ret", "diff"]:
    print(f"hit_rate of {target}: {against_mid[f'hit_rate_{target}'].drop_nulls()[-1]:.2f}")
```

```text
hit_rate of ratio: 1.00
hit_rate of fwd_return: 0.51
hit_rate of log_ret: 0.51
hit_rate of diff: 0.51
```

## Make a target known at its own row

**For targets already known on the current row, derive them with `with_columns` before the bank and pass their column names in `targets`.** Formula targets require a forward-looking operator (`reverse=True`). Passing an ordinary expression raises a `ValueError` naming `with_columns`. On the command line, add the target column to the input file before running `rheon`. If the target uses backward windows, build it with `.rheon.with_windows` ([Make features that look back over the stream](make-window-features.md)).

This recipe fits absolute trade distance from `mid` on trade `quantity` in `trades.parquet` ([Example data](../EXAMPLE-DATA.md)) with no embargo—quotes carry null `quantity` and are skipped automatically:

```python
edges = pl.scan_parquet("trades.parquet").with_columns(edge=(pl.col("price") - pl.col("mid")).abs())   # contemporaneous target, null on quotes
by_size = rp.spec.ewridge("by_size", targets=["edge"], features=["quantity"],
                          clock="ts", gap_cap="5m", half_life="30m", group="symbol")
printed = edges.rheon.fit_predict([by_size]).rheon.unnest([by_size]).collect()   # fit on trades only
is_trade = printed["quantity"].is_not_null()
print(f"trades predicted: {printed.filter(is_trade)['pred_edge'].count()} of {is_trade.sum()}")
print(f"quotes predicted: {printed.filter(~is_trade)['pred_edge'].count()} of {(~is_trade).sum()}")
```

```text
trades predicted: 893 of 899
quotes predicted: 0 of 2101
```

## Key parameters

Control forward window spans, tie-breaking rules, embargo delays, and spec alignment with these parameters:

| parameter | default | effect |
|---|---|---|
| `reverse` (`rp.ops.*`) | `False` | Set `True` on any of the eight supported window operators to look ahead from each row instead of looking back. |
| `window_size` (`rp.ops.*`) | `None` (required with `reverse=True`) | Forward horizon span on the clock (such as `"1m"` or `"5m"`). |
| `embargo` (spec) | `None` | Minimum clock delay before learning a row; `fit_predict` requires `embargo >= window_size` on every formula target. |
| `closed` (`rp.ops.*`) | `"right"` | Endpoint inclusion for forward windows: `"right"` is `(t, t + w]`, `"left"` is `[t, t + w)`, `"both"` is `[t, t + w]`, and `"none"` is `(t, t + w)`. |
| `ties` (`rp.ops.*`) | `"instant"` | Controls repeated timestamps when `closed` includes `t` (`"left"` or `"both"`): `"instant"` reads all rows at `t`, while `"prefix"` reads only the current and later rows at `t`. |
| `like` (`with_windows`) | `None` | Copies clock, `gap_cap`, `session`, and `group` settings from a spec and nulls forward targets on every row that spec skips. |

## Check the result

Compare predictions from a formula target against its precomputed column form via `.rheon.with_windows(target, like=spec)` under the same `embargo`; outside the exact `embargo == window_size` boundary under `closed="right"`, both agree to `0.0`.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` saying `fit_predict` needs an embargo of at least `window_size` | `embargo` is missing or shorter than a formula target's forward window | set `embargo` to at least the longest `window_size`, or use `bank.fit` when predictions are unnecessary |
| `resid_<target>` is null on every row | formula targets are unknown when a row is predicted | precompute the column via `rp.stream.with_windows(..., like=spec)` paired with the same `embargo` |
| `ValueError` naming `with_columns` on a formula target | the expression has no forward operator (`reverse=True`) | derive contemporaneous targets with `with_columns` or backward targets with `.rheon.with_windows` |
| `hit_rate_<target>` reads `1.00` on a price ratio | raw ratios stay positive near `1.0`, giving every row the same sign | center the target around zero via `ratio - 1` or `.log()` |
| `ValueError` naming `group_close` or unsupported model | formula targets cannot pair with `group_close`, feature-only models, `ew_class`, `seqtest`, or count/probability `ftrl`/`sgd` | precompute the target column with `with_windows` and pass `embargo` explicitly |

When a future target column already exists with per-row arrival times instead of a fixed window span, pass `label_clock=` as in [Learn targets known late](learn-targets-known-late.md). To build trailing features from past rows only, see [Make features that look back over the stream](make-window-features.md).

## Next steps

Extend this workflow with these related guides and references:

- [Learn targets known late](learn-targets-known-late.md) — pair `embargo`, `label_clock`, and `max_held_rows` with delayed outcomes.
- [Make features that look back over the stream](make-window-features.md) — build causal trailing features and control `ties` on repeated timestamps.
- [A target that looks ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead) — how forward windows and embargoes keep every prediction strictly out-of-sample.
- [What a window operator costs](../PERFORMANCE.md#what-a-window-operator-costs) — compare runtime and peak memory between formula targets and precomputed columns.
