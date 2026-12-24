<!-- kind: how-to -->
# Compare two models

Use this guide to test whether one streaming model genuinely predicts better than another — or only appears to by chance. You will run Diebold-Mariano tests for non-nested specs, Clark-West tests for nested specs, Giacomini-White tests for conditional superiority across regimes, and always-valid sequential tests (`seqtest` and `mean_seqtest`) that can be checked on any row.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- [Example data](../EXAMPLE-DATA.md) available for examples that read `df` (where `ret`'s slope on `signal_a` is `0.8` on rows 0 to 199 and `−0.8` from row 200 onward).
- Two [specs](../GLOSSARY.md#the-model-bank-and-what-it-reads) fitted together in the same [bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) so their outputs sit side by side on identical rows. Every comparison uses strictly [out-of-sample](../explanation/out-of-sample.md) residuals, judging models only on rows neither has learned.

## Test whether one model's error is lower

Use Diebold-Mariano when neither spec's feature set contains the other, and Clark-West when the larger spec nests the smaller one. On nested models, Diebold-Mariano biases against the larger spec because estimation noise in its extra coefficients inflates squared error. Clark-West corrects for that noise ([Comparing two models](../DIAGNOSTICS.md#comparing-two-models)).

1. **Put both specs in the same bank.**
2. **Run the query.**
3. **For non-nested models, call `rp.eval.diebold_mariano(out, a=, b=)`.** Positive `dm` favors `a`, paired with a two-sided `p_value`. Pass `alternative="greater"` for a one-sided test that `a` beats `b` (`p_value < 0.05`).
4. **For nested models, call `rp.eval.clark_west(out, big=, small=)`.** It returns a one-sided `p_value`. Values below `0.05` support the larger model at the 5% level.
5. **Set `lags=` for Newey-West variance whenever loss differentials are serially correlated.** The default (`0`) assumes uncorrelated differentials. When both specs omit a persistent factor, `lags=0` falsely rejected equal accuracy on `24%` to `32%` of simulated streams at 5%. For targets looking `h` rows ahead, set `lags = min(max(2 * h, ceil(1.3 * sqrt(n))), (n - 1) // 4 - 1)` so Bartlett taper bias shrinks with `n` while staying inside the `n > 4 (lags + 1)` gate (shorter groups return null). Whenever `lags > 0`, `diebold_mariano` and `clark_west` default to Kiefer and Vogelsang's `"fixed-b"` reference law, which accounts for finite-sample HAC variance noise and holds false rejections near 5%. Pass `reference="normal"` for the normal limit instead. `giacomini_white` and the decayed `half_life=` forms still use the asymptotic normal or chi-squared reference and over-reject when `(lags + 1) / n` is large.
6. **Pass `group=`** to compute one test per [group](../GLOSSARY.md#the-model-bank-and-what-it-reads).
7. **Specify `loss=` on `diebold_mariano` for non-quadratic losses:** `loss="absolute"`, `loss="pinball"` with `quantile=`, `loss="linex"` with `linex_a=`, or a custom callable mapping a residual Polars expression to a loss expression.
8. **For Harvey, Leybourne, and Newbold small-sample scaling on `diebold_mariano`, pass `harvey_correction=True` beside `reference="t"` (or `reference="normal"`).** It is refused beside `reference="fixed-b"` (including the default when `lags > 0`) because fixed-b already accounts for Bartlett finite-sample bias. That factor matches their exact test only at `lags=0`, because positive lags here apply Bartlett weights rather than rectangular truncation.

This script compares two nested ridge specs across 200 streams (half with true extra slope `0.05`, half with `0`), showing how often Diebold-Mariano and Clark-West select the larger model:

<details>
<summary>Generate synthetic input data (<code>nested.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 200 streams of 2,000 rows: y = x0 + c*x1 + noise (c = 0.05 on half, 0 on half).
# "big" includes x1 and therefore nests "small" (x0 only).
rng = np.random.default_rng(10)
streams, n = 200, 2_000
c = np.repeat([0.05, 0.0], streams // 2)
x0, x1, e = rng.standard_normal((3, streams, n))
pl.DataFrame(
    {
        "stream": np.repeat(np.arange(streams), n),
        "c": np.repeat(c, n),
        "x0": x0.ravel(),
        "x1": x1.ravel(),
        "y": (x0 + c[:, None] * x1 + e).ravel(),
    }
).write_parquet("nested.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

nested = pl.scan_parquet("nested.parquet")

# 1 and 2. Fit both nested specs together per stream with equal row weights.
common = dict(targets=["y"], half_life=float("inf"), group="stream", min_weight=20.0)
small = rp.spec.ewridge("small", features=["x0"], **common)
big = rp.spec.ewridge("big", features=["x0", "x1"], **common)
out = nested.rheon.fit_predict([small, big]).collect()

# 3 to 6. Run one-sided Diebold-Mariano and Clark-West tests per stream.
dm = rp.eval.diebold_mariano(out, a="big", b="small", group="stream", alternative="greater")
cw = rp.eval.clark_west(out, big="big", small="small", group="stream")
tests = (
    out.group_by("stream").agg(pl.col("c").first())
    .join(dm.select("stream", "dm", dm_p="p_value"), on="stream")
    .join(cw.select("stream", cw_p="p_value"), on="stream")
)
# Summarize 5% rejection rates grouped by the true extra coefficient c.
found = tests.group_by("c").agg(
    diebold_mariano=(pl.col("dm_p") < 0.05).mean(),  # one-sided 5% test
    clark_west=(pl.col("cw_p") < 0.05).mean(),
)
for c_, dm_share, cw_share in found.sort("c", descending=True).iter_rows():
    print(f"extra coefficient {c_:.2f}: big found better on {dm_share:.0%} of streams by "
          f"Diebold-Mariano, {cw_share:.0%} by Clark-West")
```

```text
extra coefficient 0.05: big found better on 1% of streams by Diebold-Mariano, 44% by Clark-West
extra coefficient 0.00: big found better on 0% of streams by Diebold-Mariano, 2% by Clark-West
```

When `c = 0.05`, Diebold-Mariano detects `big` on just `1%` of streams — below its own 5% nominal level — because estimation-noise bias swamps the small real gain. Clark-West detects it on `44%` while holding false rejections under `c = 0` to `2%`. Repeating this experiment with seeds `11` through `15` (200 streams each) gives the same picture. At `c = 0.05`, Diebold-Mariano selects `big` on `0%` to `3%` of streams versus `36%` to `47%` for Clark-West. At `c = 0`, Clark-West rejects on `2%` to `6%`.

## Test whether one model is better at some times

Diebold-Mariano tests unconditional average loss over the full stream. Giacomini-White tests conditional predictive ability — whether information known prior to a row (such as the previous loss differential) predicts which model will win next. It catches regime-dependent advantages even when average losses cancel out ([Comparing two models](../DIAGNOSTICS.md#comparing-two-models)).

1. **Fit both specs in one bank and run the query.**
2. **Call `rp.eval.giacomini_white(out, a=, b=)`.** It regresses the loss differential on a constant and its last `instrument_lags` values (default `1`), returning Wald statistic `gw`, degrees of freedom `df`, and `p_value`. A `p_value` below `0.05` rejects equal conditional accuracy.
3. **Pass `instruments=` for additional columns known at prediction time** (never columns derived from the target).
4. **For targets looking `h` rows ahead, set `horizon=h`** so instruments exclude the `h − 1` unresolved recent differentials. Leaving `lags=None` uses `2 * h` lags (and `0` when `horizon=1`), while passing an explicit `lags` below `h − 1` emits a warning. At positive `lags`, read `p_value` rather than comparing `gw` with a `χ²(q)` table. It allows for the variance estimate's noise on short samples (a scaled `F(q, K)` in place of `χ²(q)`) and for the overlap the lag weights drop, a correction of this library's own that is in no paper. Each added instrument lag makes it more conservative: at 5% a true null was rejected on 2.8% to 3.4% of simulated streams at `instrument_lags=1` and 0.5% to 0.7% at 3, over 250 and 500 rows. Two specs whose loss differential never varies give null. Groups need at least `max(q + 1, 4) * (lags + 1)` rows to report a value.

This script compares an equal-weighted ridge against a drifting-slope Kalman filter on `df` from [Example data](../EXAMPLE-DATA.md), where `ret`'s slope on `signal_a` flips at row 200:

```python
# Compare a static ridge against a drifting Kalman filter across the row-200 slope flip in df.
common = dict(targets=["ret"], features=["signal_a"], clock="t", gap_cap=10.0)
specs = [
    rp.spec.ewridge("ridge", half_life=float("inf"), **common),                # equal weight across all rows
    rp.spec.kalman("kalman", half_life=50.0, coef_half_life=20.0, **common),   # time-varying coefficient
]
pair = df.rheon.fit_predict(specs)

# Test unconditional (Diebold-Mariano) and conditional (Giacomini-White) loss differences.
dm = rp.eval.diebold_mariano(pair, a="kalman", b="ridge").row(0, named=True)
gw = rp.eval.giacomini_white(pair, a="kalman", b="ridge").row(0, named=True)
print(f"Diebold-Mariano: dm {dm['dm']:.2f}, p_value {dm['p_value']:.3f}")
print(f"Giacomini-White: gw {gw['gw']:.1f} on {gw['df']} degrees of freedom, p_value {gw['p_value']:.5f}")
```

```text
Diebold-Mariano: dm 4.23, p_value 0.000
Giacomini-White: gw 18.3 on 2 degrees of freedom, p_value 0.00011
```

Both tests favor `kalman`. The 2 degrees of freedom come from the constant plus the lagged differential: once the slope flips, `kalman`'s advantage on one row strongly predicts its advantage on the next.

## Read the comparison on every row

Fixed-sample p-values — including decaying statistics produced by `half_life=` on `diebold_mariano` or `clark_west` — inflate false positives if you peek continuously and act on the first crossing. Use `seqtest` whenever you want anytime-valid evidence you can inspect on every row.

`seqtest` tests which model lands closer more often by betting on the sign of `|resid_b| − |resid_a|`. Unlike squared-error tests, a model with occasional large outliers can win on hit frequency while losing on MSE — treat the two tests as answering distinct questions.

Its 5% guarantee holds whenever each upcoming sign is conditionally fair under equal accuracy. Serially correlated errors break that assumption: across 5,000-row streams with AR(1) errors at `0.9`, each side crossed `ln 20` on `61%` to `62%` of equal-accuracy streams (versus `3.6%` under independent errors).

1. **Create a `seqtest` spec naming `a` and `b`.** It bets on the sign of `|resid_b| − |resid_a|` (positive favors `a`), skipping any row where either residual is null.
2. **Place both specs and the `seqtest` spec in the same bank.**
3. **For grid specs, select the residual slot with `a_suffix` or `b_suffix`** (such as `"@h500"` or `"__r0.5@h500"`, as shown in [Find an output field by what it holds](find-an-output-field.md)). Omitting the suffix refuses the spec and prints available residual slots.
4. **Match delayed-target settings on `seqtest`:** pass an `embargo` at least as long as either side's (on its clock), or pass the same `label_clock`. Otherwise `seqtest` would evaluate delayed targets prematurely. The bank refuses shorter delays and prints the required `embargo`.
5. **Monitor `log_e_a_<t>` (and `log_e_b_<t>` for `b`) on every row,** rejecting the first time evidence reaches `ln 20` (5% anytime-valid level under the null).

This script compares `kalman` and `ridge` across two stocks (`moves` with a drifting slope, `still` with a constant slope of `1`), illustrating why setting `min_weight` prevents noisy warm-up rows from triggering premature rejections:

<details>
<summary>Generate synthetic input data (<code>drift.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate two stocks (20,000 rows each): drifting slope on "moves", constant slope 1 on "still".
rng = np.random.default_rng(13)
n = 20_000
x0, x1, e = rng.standard_normal((3, 2, n))
b = np.stack([1.0 + np.cumsum(rng.normal(0, 0.01, n)), np.ones(n)])
pl.DataFrame(
    {
        "t": np.tile(np.arange(n, dtype=float), 2),
        "stock": np.repeat(["moves", "still"], n),
        "x0": x0.ravel(),
        "x1": x1.ravel(),
        "y": (b * x0 + 0.5 * x1 + e).ravel(),
    }
).sort("t", "stock").write_parquet("drift.parquet")
```

</details>

```python
import math

import polars as pl

from rheon import polars as rp

drift = pl.scan_parquet("drift.parquet")

# 1 and 2. Run ridge, Kalman, and seqtest together per stock with a shared min_weight gate.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, group="stock", min_weight=50.0)
ridge = rp.spec.ewridge("ridge", half_life=500.0, **common)
kalman = rp.spec.kalman("kalman", half_life=500.0, coef_half_life=100.0, **common)
closer = rp.spec.seqtest("closer", targets=["y"], a="kalman", b="ridge", group="stock")  # tests whether kalman lands closer
out = drift.rheon.fit_predict([ridge, kalman, closer]).collect()

# 5. Print the first row where either side crosses ln(20) (5% anytime-valid level).
evidence = out.select("t", "stock", pl.col("closer").struct.unnest())  # log_e_a_y, log_e_b_y, wins_a_y, wins_b_y
for stock in ("moves", "still"):
    rows = evidence.filter(stock=stock)
    for side, name in (("a", "kalman"), ("b", "ridge")):
        first = rows.filter(pl.col(f"log_e_{side}_y") >= math.log(20))["t"].min()
        print(f"{stock}: {name} closer at the 5% level " + (f"from t = {first:.0f}" if first is not None else "on no row"))

# Compare against default min_weight on "still" to see early warm-up noise move the evidence.
ungated = {k: v for k, v in common.items() if k != "min_weight"}
early = (
    drift.rheon.fit_predict([rp.spec.ewridge("ridge", half_life=500.0, **ungated),
                              rp.spec.kalman("kalman", half_life=500.0, coef_half_life=100.0, **ungated), closer])
    .collect().select("t", "stock", pl.col("closer").struct.unnest()).filter(stock="still")
)
first = early.filter(pl.col("log_e_b_y") >= math.log(20))["t"].min()
later = early.filter(t=100.0)["log_e_b_y"].item()
print(f"still, default min_weight: ridge closer at the 5% level from t = {first:.0f}; its log_e_b_y at t = 100: {later:.2f}")
```

```text
moves: kalman closer at the 5% level from t = 13039
moves: ridge closer at the 5% level on no row
still: kalman closer at the 5% level on no row
still: ridge closer at the 5% level from t = 14221
still, default min_weight: ridge closer at the 5% level from t = 14238; its log_e_b_y at t = 100: -0.72
```

With `min_weight=50.0`, `seqtest` selects `kalman` on `moves` and `ridge` on `still` with zero wrong crossings. Without a shared warm-up gate, the bets start during `kalman`'s early warm-up. There `ridge`'s evidence on `still` climbs to `2.67` at `t = 26`, close to `ln 20 = 3.00`, then drops to `-0.72` by `t = 100`, and it reaches the 5% level only at `t = 14238`.

If both specs' outputs already sit in a frame, `rp.eval.seqtest(out, a=, b=)` computes the exact same betting evidence directly in Polars.

**To get anytime-valid confidence bounds on loss magnitude rather than sign alone, call `rp.eval.mean_seqtest(out, a=, b=, bound=)`.** It tracks the mean loss gain (`b` minus `a`) with 5% confidence sequences (`mean_<t>`, `lower_<t>`, `upper_<t>`, and `reject_<t>`) valid at every row under the same independence condition as `seqtest`. Pass `bound` as an upper limit on any single loss difference. Using `loss="absolute"` lets you bound by maximum error rather than maximum squared error. Running on `pair` from the `df` comparison:

```python
# Compute anytime-valid 5% confidence bounds on mean absolute-error gain of kalman over ridge.
seq = rp.eval.mean_seqtest(pair, a="kalman", b="ridge", loss="absolute", bound=10.0)
last = seq["mean_seqtest"].struct.unnest().row(-1, named=True)
print(f"mean gain {last['mean_ret']:.2f}, between {last['lower_ret']:.2f} and {last['upper_ret']:.2f} at the last row")
```

```text
mean gain 0.16, between -0.13 and 0.44 at the last row
```

Anytime-valid bounds are necessarily wider than single-look tests, and absolute error weights large post-flip errors less heavily than squared error, so 400 rows do not yet exclude `0`. See [`seqtest`](../models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) for why `ln 20` guarantees the 5% anytime-valid level.

## Key parameters

Control loss functions, serial-correlation adjustments, grid selection, and sequential bounds across `rp.eval.*` and `rp.spec.seqtest` with these six parameter groups:

| parameter | default | effect |
|---|---|---|
| `lags` (`diebold_mariano`, `clark_west`, `giacomini_white`) | `0` (`None` on `giacomini_white`) | Newey-West lag truncation for serially correlated loss differentials; use `min(max(2 * h, ceil(1.3 * sqrt(n))), (n - 1) // 4 - 1)` for `h`-step forward targets on DM/CW (`giacomini_white` defaults to `0` at `horizon=1`, `2 * horizon` above). |
| `loss` (`diebold_mariano`, `giacomini_white`, `mean_seqtest`) | `"squared"` | Loss function: `"squared"`, `"absolute"`, `"pinball"` (with `quantile=`), `"linex"` (with `linex_a=`), or a custom Polars callable. |
| `alternative`, `harvey_correction`, `reference` (`diebold_mariano`, `clark_west`) | `"two-sided"`, `False`, `None` | One-sided direction (`"greater"`/`"less"`), reference law (`None` = `"fixed-b"` when `lags > 0`, `"normal"` at `lags = 0`), and HLN scaling beside `"t"` or `"normal"`. |
| `instrument_lags`, `horizon`, `instruments` (`giacomini_white`) | `1`, `1`, `None` | Conditional test instruments (lagged loss differentials plus known pre-row columns), shifting lags past `horizon`. |
| `a_suffix`, `b_suffix` (`seqtest`, `rp.eval.*`) | `None` / `""` | Residual slot selector (such as `"@h500"` or `"__r0.5@h500"`) required whenever either spec defines a grid. |
| `bound`, `alpha` (`mean_seqtest`) | required, `0.05` | Upper limit on single-row loss differences and anytime-valid significance level for confidence sequences. |

## Check that it worked

Verify that test assumptions match the structure of your stream:

| what you see | what it means | what to do |
|---|---|---|
| Diebold-Mariano never favors a larger nested model | estimation-noise bias favors the smaller spec | use `rp.eval.clark_west` for nested models |
| significant `dm` or Clark-West `p_value` disappears at higher `lags` | serial correlation in loss differentials caused `lags=0` to understate variance | set `lags` to `min(max(2 * h, ceil(1.3 * sqrt(n))), (n - 1) // 4 - 1)` for `h`-step forward targets, and positive whenever differentials persist |
| significant result on nearly every stream (or none) | effect size is huge relative to noise, or streams are too short | inspect economic magnitude via `mse` in `rp.eval.compare_specs` |
| `seqtest` crosses `ln 20` early then collapses | warm-up discrepancies between models or correlated error signs | set a common `min_weight` on both specs so `seqtest` evaluates only ready rows |
| both `log_e_a_<t>` and `log_e_b_<t>` cross `ln 20` on the same stream | persistent error runs violate the fair-coin null | thin rows to spacing longer than error memory and run `rp.eval.seqtest` on the thinned output |
| `log_e_a_<t>` stays null or flat | at least one spec outputs null residuals on those rows | confirm both specs clear warm-up and predict on overlapping rows |

To rank many candidate settings at once without pairwise tests, use `rp.eval.grid_search` or online grid selection ([Choose among a grid online](choose-among-a-grid-online.md)). To compute standalone summary metrics on one frame, see [Evaluate an output frame](evaluate-an-output-frame.md).

## Next steps

Extend this workflow with related guides and references:

- [Read a sequential test](read-a-sequential-test.md) — tune `seqtest` betting evidence and interpret `log_e_a_<t>` trajectories.
- [Evaluate an output frame](evaluate-an-output-frame.md) — compute per-spec summary metrics with `rp.eval.metrics` and `rp.eval.compare_specs`.
- [Comparing two models](../DIAGNOSTICS.md#comparing-two-models) — mathematical definitions for Diebold-Mariano, Clark-West, and Giacomini-White.
- [`seqtest` reference](../models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) — betting martingale construction and the `ln 20` guarantee.
