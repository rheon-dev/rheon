<!-- kind: how-to -->
# Decide when a model is ready

Keep a streaming model silent during [warm-up](../GLOSSARY.md#warm-up-and-readiness) until it has learned enough history to serve reliable predictions. Inspect why rows were withheld, configure readiness gates, and resolve readiness warnings.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) that supports readiness gates. `min_weight` applies to every predictive model, `min_settled_frac` applies whenever `half_life` is finite or `lam` is below 1, and `max_error_inflation` applies to `ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, `kalman`, `lasso`, `glm`, and `tobit`. See [Warm-up gates](../MODELS.md#warm-up-gates) in `MODELS.md` for each gate's default and backing field.

## Read why a prediction is withheld

A [gate](../GLOSSARY.md#warm-up-and-readiness) withholds predictions without stopping learning — the model still learns from every row. On any [withheld](../GLOSSARY.md#warm-up-and-readiness) row, predictions are null while readiness fields remain populated. See [Warm-up and readiness](../explanation/warm-up-and-readiness.md) for what each gate measures.

1. **Run the query and inspect `withheld_reason` on each row.** This Polars `Categorical` column names the gate that held the row back, or a fit condition that makes the row unsafe to serve (such as `ill_conditioned`). [Is it ready?](../DIAGNOSTICS.md#is-it-ready) lists every code in precedence order, and the script in [Choose a gate](#choose-a-gate) summarizes `withheld_reason` counts across gates.
2. **Inspect `weight_sum` and `settled_frac` alongside it.** Those two fields are the exact quantities checked by `min_weight` and `min_settled_frac`.
3. **Enable `emit_error_inflation=True` when tuning `max_error_inflation` on `ewridge`, `rls`, `kalman`, `glm`, or `tobit`.** Each row gains `error_inflation_<t>`, measuring how much estimation error inflates prediction error above the noise floor at that row's feature vector.

## Choose a gate

Pick a gate based on whether you prioritize predicting early or keeping early accuracy close to steady-state accuracy. `max_error_inflation` adapts automatically to feature count and collinearity, whereas `min_settled_frac` and `min_weight` wait for fixed amounts of history.

| gate | what it waits for | choose it when |
|---|---|---|
| default `max_error_inflation=sqrt(2)` (on `ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, linear-Gaussian `kalman`, `tobit`) | estimation error to inflate prediction error over the noise floor by at most `sqrt(2)` | getting predictions on nearly every row matters most |
| `max_error_inflation` lowered toward 1 (such as `1.05`) | estimation error to inflate prediction error by at most 5% | early predictions must be nearly as accurate as late ones |
| `min_settled_frac` (such as `0.5`) | that fraction of steady state (`0.5` equals one half-life of the clock) | the half-life spans regimes or seasons that shorter history would misrepresent |
| `min_weight` (such as `100.0`) | at least that much `weight_sum` | every prediction must rest on a fixed minimum weight |

1. **Set the chosen gate on your spec.**
2. **Run the query and compare each gate's first predicted row and early error.**

This script fits ten features under all four gates, then prints when each first predicts, why earlier rows were withheld, and the MSE before row 600:

<details>
<summary>Generate synthetic input data (<code>ready.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 3,000 one-second rows with ten features contributing to y.
rng = np.random.default_rng(14)
n, k = 3_000, 10
x = rng.standard_normal((n, k))
y = x @ np.linspace(1.0, 0.1, k) + rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]
pl.DataFrame({"t": np.arange(n, dtype=float), "y": y} | {f: x[:, j] for j, f in enumerate(features)}).write_parquet("ready.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

ready = pl.scan_parquet("ready.parquet")

# 1. Compare the same ridge spec under four readiness gates.
common = dict(targets=["y"], features=features, clock="t", gap_cap=5.0, half_life=300.0)
specs = [
    rp.spec.ewridge("default", **common),  # default max_error_inflation=sqrt(2)
    rp.spec.ewridge("strict", max_error_inflation=1.05, **common),  # at most 5% above noise floor
    rp.spec.ewridge("settled", min_settled_frac=0.5, **common),  # wait one half-life
    rp.spec.ewridge("weighted", min_weight=100.0, **common),  # wait for weight_sum >= 100
]
out = ready.rheon.fit_predict(specs).collect()

# 2. Report each gate's first prediction, withheld counts, and early MSE before row 600.
for spec in specs:
    rows = out.select("t", pl.col(spec["name"]).struct.unnest())
    first = rows.filter(pl.col("pred_y").is_not_null())["t"].min()
    reasons = rows["withheld_reason"].drop_nulls().value_counts().sort("withheld_reason")
    held = ", ".join(f"{reason} on {count} rows" for reason, count in reasons.iter_rows())
    mse = rows.filter(pl.col("t") < 600).select(pl.col("resid_y").pow(2).mean()).item()
    print(f"{spec['name']:9} predicts from row {first:>3.0f} ({held}); its mse before row 600: {mse:.2f}")
```

```text
default   predicts from row  24 (above_max_error_inflation on 24 rows); its mse before row 600: 1.09
strict    predicts from row 121 (above_max_error_inflation on 121 rows); its mse before row 600: 1.02
settled   predicts from row 301 (below_min_settled_frac on 301 rows); its mse before row 600: 0.99
weighted  predicts from row 114 (below_min_weight on 114 rows); its mse before row 600: 1.02
```

The default gate holds back the first 24 rows. With 11 coefficients, a new row's expected squared error is at most twice the noise once the rows' effective number passes `2 × 11 + 1 = 23`, and the decay puts that one row later. Its early MSE before row 600 is 1.09 against a noise floor of 1 because early predictions still carry estimation noise. Tightening `max_error_inflation` to `1.05` waits until row 121 and cuts early MSE to 1.02, matching the early accuracy of waiting one half-life (`min_settled_frac=0.5`) or 100 units of weight (`min_weight=100.0`).

## Act on a readiness warning

Under exponential decay, `weight_sum` approaches a finite ceiling where each new row only replaces weight lost to decay. If `min_weight` sits above that ceiling, the gate withholds every row forever. Once the bank detects that condition, it emits a [readiness warning](../GLOSSARY.md#warm-up-and-readiness) (`ReadinessWarning`) naming the gate and concrete replacement thresholds.

1. **Read the warning's final sentence.** It states the two exact remedies: lower `min_weight` below the reachable ceiling, or increase `half_life` above the threshold it computes.
2. **Apply one remedy in your spec.** Lowering `min_weight` predicts sooner with less backing weight. Increasing `half_life` keeps the stricter weight threshold by remembering more history.
3. **Re-run the query and verify that the warning disappears and predictions begin.**

See [Is it ready?](../DIAGNOSTICS.md#is-it-ready) for every form of `ReadinessWarning`, including warnings when a target stops arriving. This script triggers a warning on rows spaced 5 clock units apart (`min_weight=30.0`, `half_life=50.0`), then verifies both remedies:

```python
import warnings

# Generate y = 2x + noise with one row every 5 clock units.
rng = np.random.default_rng(2)
t = np.arange(0.0, 1000.0, 5.0)
x = rng.standard_normal(len(t))
pl.DataFrame({"t": t, "x": x, "y": 2 * x + rng.standard_normal(len(t))}).write_parquet("sparse.parquet")
sparse = pl.scan_parquet("sparse.parquet")

# 1. Trigger ReadinessWarning (min_weight=30 exceeds ceiling at half_life=50) and print its remedy.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    sparse.rheon.fit_predict([rp.spec.ewridge("weighted", half_life=50.0, min_weight=30.0, **common)]).collect()
for w in caught:
    if issubclass(w.category, rp.ReadinessWarning):
        print("warning: " + str(w.message).split(". ")[-1])

# 2 and 3. Verify both remedies: lower min_weight or lengthen half_life.
for name, gates in (("lower", dict(half_life=50.0, min_weight=14.0)), ("longer", dict(half_life=110.0, min_weight=30.0))):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = sparse.rheon.fit_predict([rp.spec.ewridge(name, **gates, **common)]).collect()
    first = out.select("t", pl.col(name).struct.unnest()).filter(pl.col("pred_y").is_not_null()).row(0, named=True)
    left = sum(issubclass(w.category, rp.ReadinessWarning) for w in caught)
    print(f"{name}: first predicts at t = {first['t']:g}, weight_sum {first['weight_sum']:.1f}, {left} warnings")
```

```text
warning: Lower min_weight below 14.9, or increase half_life above 103, as https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready explains.
lower: first predicts at t = 205, weight_sum 14.1, 0 warnings
longer: first predicts at t = 425, weight_sum 30.0, 0 warnings
```

At one row every 5 clock units and `half_life=50.0`, `weight_sum` tops out near 14.9, so `min_weight=30.0` blocks every row. Lowering `min_weight` to 14 begins predicting at `t = 205`, whereas lengthening `half_life` to 110 reaches a weight of 30 at `t = 425` — 220 clock units later, backed by twice the weight.

## Key parameters

Configure readiness thresholds and inspect per-row estimation-error inflation with these four parameters:

| parameter | default | effect |
|---|---|---|
| `min_weight` | model default (see [`MODELS.md`](../MODELS.md#warm-up-gates)) | Minimum `weight_sum` required before predictions emit; applies to every predictive model. |
| `min_settled_frac` | `0.0` (off) | Minimum fraction of steady state (`settled_frac`) required before emitting; applies under finite `half_life` or `lam < 1`. |
| `max_error_inflation` | `sqrt(2)` on `ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, linear-Gaussian `kalman`, and `tobit`; off on `lasso` and `glm` | Maximum allowed inflation of a fresh row's error over the noise floor (for the exact per-model formulas, including `error_inflation_form`, `glm`, and `tobit`, see [Warm-up gates](../MODELS.md#warm-up-gates)); on `rls` and `kalman`, read at the rows since the fit started and open for good once met; lower toward `1.0` for stricter warm-up. |
| `emit_error_inflation` | `False` | Add per-row `error_inflation_<t>` on `ewridge`, `rls`, `kalman`, `glm`, and `tobit` to inspect leverage and estimation noise directly. |

## Check that it worked

Inspect `withheld_reason` and the first predicted row after adjusting your gates:

| what you see | what it means | what to do |
|---|---|---|
| no predictions on any row, plus a readiness warning | the gate floor exceeds what the stream can reach | apply the warning's remedy as shown in [Act on a readiness warning](#act-on-a-readiness-warning) |
| no predictions on any row, and no warning yet | the stream is still young: warnings wait until the model reaches 95% of steady state and withholds every row for another full half-life | feed more rows, or compare `weight_sum` and `settled_frac` against the gate |
| `above_max_error_inflation` long after warm-up | on `ewridge`, `lasso`, `glm`, or `tobit`, Kish's effective sample size or Fisher information fell relative to degrees of freedom (such as after a clock gap, uneven weights, or a censored stretch); on `rls` or `kalman`, whose gate stays open once passed, a session or drift reset started the fit again; on `kalman` under `error_inflation_form="per_row"`, the row projects onto a rarely seen feature direction or follows a long gap | inspect `error_inflation` in `bank.summary()`, and enable `emit_error_inflation=True` on `ewridge`, `rls`, `kalman`, `glm`, or `tobit` to read per-row `error_inflation_<t>` |
| early predictions with much higher error than later ones | the gate opens before estimation error has dropped | lower `max_error_inflation`, or increase `min_settled_frac` or `min_weight` |
| `target_not_positive` alongside a prediction | a multiplicative `holt` season encountered a non-positive target (or a step that would drive its level or seasonal factor to 0 or below) and skipped learning that row | switch to `seasonal="add"` for series that can reach 0 or go negative |
| `ill_conditioned`, `not_identified`, `scale_ratio_moved`, `level_beyond_sample`, `feature_negative`, `not_converged`, `above_max_state_bytes`, or legacy `unstable_rate` | the fit itself is unsafe on that row: an `ewridge`, `huber`, `quantile`, or `expectile` system too near singular for the fit its loss defines, or an unfactorizable `gmm` covariance (`ill_conditioned`), an unidentified `garch`/`dcc` start (`not_identified`), a `corrchange` monitor span whose column scale ratio shifted (`scale_ratio_moved`), a `tdigest`/`ddsketch` quantile beyond sample range (`level_beyond_sample`), a negative `garch` input (`feature_negative`), an unconverged or cap-limited `gmm` start (`not_converged`, `above_max_state_bytes`), or `unstable_rate` (legacy states only: since 2.1.0, `sgd` caps each step's rate to prevent overshoot, so `unstable_rate` appears only when continuing a pre-2.1.0 saved state) | check [Is it ready?](../DIAGNOSTICS.md#is-it-ready) for each code's exact trigger and remedy |

To predict selected rows without learning from them instead of withholding predictions during warm-up, assign weight `0` or call `bank.predict` in [Hold a row back](hold-a-row-back.md). To attach per-row uncertainty bands once readiness clears, see [Put an interval on a prediction](put-an-interval-on-a-prediction.md).

## Next steps

Extend this workflow with these related guides and references:

- [Warm-up and readiness](../explanation/warm-up-and-readiness.md) — exact definitions of `weight_sum`, `settled_frac`, and `error_inflation`.
- [Warm-up gates in `MODELS.md`](../MODELS.md#warm-up-gates) — per-model gate defaults and backing fields across every family.
- [Is it ready?](../DIAGNOSTICS.md#is-it-ready) — every `withheld_reason` code in precedence order and all `ReadinessWarning` forms.
- [Hold a row back](hold-a-row-back.md) — withhold learning on corrupted rows while continuing to emit predictions.
