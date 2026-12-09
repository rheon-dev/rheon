<!-- kind: explanation -->
# Why every prediction is out-of-sample

When reading predictions or diagnostics from a model bank, it helps to know exactly which rows informed each number. This guide explains rheon's predict-before-learn loop, what that loop guarantees, where leakage can still creep in outside the bank, and how embargoes protect forward-looking targets.

**Every prediction rheon emits during learning — and every residual-based diagnostic — is strictly out-of-sample.** Each model predicts row `t` using only rows learned before `t`, and learns row `t` only afterward, so a row's target never influences its own prediction. A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) enforces this loop independently for every [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) (`group=`), alongside any [diagnostic](../GLOSSARY.md#fitting-a-model) enabled on that spec (such as calibration slopes or break tests).

## The order at each row

For every row arriving in the stream, the bank executes three steps in strict order:

```text
  row t arrives (features x_t, target y_t)
        │
        ▼
  1. PREDICT  ──►  pred_t from state_{t-1}            (uses x_t and prior rows only)
        │
        ▼
  2. COMPARE  ──►  resid_t = y_t - pred_t             (diagnostics read pred_t / resid_t)
        │
        ▼
  3. LEARN    ──►  state_t = update(state_{t-1}, t)   (or hold in buffer until embargo clears)
```

1. **Predict.** Each model computes `pred_<target>` using only prior state and the row's features — never its target.
2. **Compare.** The bank computes `resid_<target>` (`target` minus `pred_<target>`) and feeds residual diagnostics. Most diagnostics summarize rows learned before `t`. A few — such as studentized residuals scaled by prior spread and the drift test from `emit_drift` — evaluate row `t`'s own residual, which still uses step 1's pre-update prediction.
3. **Learn.** The model folds row `t` into its [state](../GLOSSARY.md#saving-and-serving) so subsequent rows benefit from it. Under an `embargo` (a [clock](../GLOSSARY.md#time) delay) or `label_clock`, learning waits until the target becomes known.

Even when learning occurs before emitting comparison fields or much later after an embargo, comparisons always read step 1's pre-learning prediction, never the post-learning state. Every execution mode preserves this exact order: `ModelBank` methods, lazy Polars queries, and the command line.

A few output fields intentionally describe post-update state rather than predictions: `coef`, `support_coef`, and coefficient standard errors reflect the model *after* learning that row. Feature-only diagnostics (such as `emit_feature_health`) summarize features from rows learned before the current row.

Because of this loop, a one-pass prediction at row 300 matches fitting rows 0 to 299 and predicting row 300 in isolation. The snippet below verifies this on `df` from [Example data](../EXAMPLE-DATA.md):

```python
spec = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=300.0)
one_run = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y")   # predict-then-learn across all rows

first_300 = rp.ModelBank([spec])
first_300.fit_predict(df.head(300))                                           # fit strictly on rows 0..299
alone = first_300.predict(df.slice(300, 1))["m"].struct.field("pred_y")[0]    # predict row 300 without learning
print(f"row 300: {one_run[300]:.6f} in one run, {alone:.6f} from rows 0 to 299 alone")
```

```text
row 300: 2.142699 in one run, 2.142699 from rows 0 to 299 alone
```

## What predicting before learning guarantees

**Every residual measures genuine unseen-row error without a separate holdout split.** In-sample residuals computed after fitting every row systematically understate error because the fit bends toward every observation — increasingly so as parameter count grows. Pre-update residuals avoid that optimism entirely. Averaging squared residuals across the stream estimates live streaming error in one pass without refitting, following Dawid's (1984) prequential principle. Keep in mind that a full-stream average includes early warm-up rows, so it summarizes performance across the run rather than only the final model.

**Residual diagnostics evaluate the exact predictions the model produced in real time.** Calibration slopes, break tests, and error metrics work directly on the stream without holding data back ([Out-of-sample, by construction](../DIAGNOSTICS.md#out-of-sample-by-construction)). Furthermore, `error_inflation` tracks how much estimation uncertainty widens prediction error beyond observation noise. For undecayed, unpenalized least squares, dividing each residual by `error_inflation` recovers the exact recursive residuals of Brown, Durbin, and Evans (1975), making classical structural-break tests valid directly on the streaming output.

## What predicting before learning cannot guarantee

Predict-before-learn governs only how the bank processes rows once they arrive. It cannot detect lookahead already baked into your columns or prevent misuse during frozen serving.

**Features computed from future rows leak directly into predictions.** Passing a column built with a forward-looking [window operator](../GLOSSARY.md#fitting-a-model) (`reverse=True`), or backward-filled from later timestamps, hands the model information unavailable at prediction time. Build every feature strictly from the current row and past rows. When multiple rows share one timestamp, `rp.ops` window operators default to `ties="instant"`, reading all rows at that timestamp together. Set `ties="prefix"` so a backward window sees only rows up to the current row in stream order. Forward-looking targets require an `embargo`, explained next ([A target that looks ahead](#a-target-that-looks-ahead)).

**Calling `predict` on already-learned rows produces in-sample scores.** Serving via `predict` evaluates rows against the bank's current frozen state without learning. Running `bank.predict(df)` right after `bank.fit_predict(df)` lets every prediction see its own target. Serve only unseen rows.

**You must supply rows in clock order.** Models learn rows strictly in arrival order, so unsorted input lets later rows inform earlier predictions. Within each [session](../GLOSSARY.md#time), the bank refuses any [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) where a group's clock [steps back](../GLOSSARY.md#time) — unless `restart_after_step_back` triggers a [reset](../GLOSSARY.md#time) or `on_step_back="skip"` drops the late row. It also warns when a Polars query uses operators that do not guarantee row order ([Put rows in clock order](../how-to/put-rows-in-clock-order.md)).

## A target that looks ahead

Forward-looking targets — such as the mean return over the next ten minutes — depend on rows arriving *after* the current row. Because the target is unknown when row `t` arrives, the bank predicts row `t` immediately and holds it in an embargo buffer until its lookahead window closes:

```text
  clock:    t                  t + window_size (<= t + embargo)
            │                                 │
            ▼                                 ▼
  row t:  PREDICT now                  WINDOW CLOSES ──► compute target & LEARN row t
          (resid_<target> = null)      (buffered in memory while in flight)
```

**Formula targets wait until both their lookahead window and `embargo` clear.** A [formula target](../GLOSSARY.md#fitting-a-model) passes a Polars expression (such as `pl.col("x") + 1`) containing a forward window operator (`reverse=True`) directly in `targets`. The bank holds each row until its lookahead window closes and the spec's `embargo` elapses on the clock, then resolves the target value and learns the row.

**`fit_predict` rejects any `embargo` shorter than the longest forward `window_size` across a spec's formula targets.** Because a row's target is unknown until `window_size` elapses, a shorter `embargo` would violate causality, so rheon refuses it before reading a single row. Fit-only modes that emit no predictions (`ModelBank.fit` and the command line's `--no-output`) accept any `embargo`, still holding each row until both its lookahead window and any `embargo` clear.

**`resid_<target>` stays null on every row for formula targets.** At prediction time the forward target does not yet exist, so no residual can be written on that row. Residual diagnostics instead fold each row once it is learned, pairing the resolved target with the original pre-embargo prediction to stay strictly out-of-sample.

**Precomputed forward target columns require a matching `embargo` set manually.** You can materialize a forward target before the bank using `rp.stream.with_windows` and pass the resulting column name in `targets`. Because the target value is already present on each row, rheon writes `resid_<target>` immediately. Without an `embargo` at least as long as the lookahead window, however, the model learns future outcomes right away and leaks them into predictions inside that window ([Make a target that looks ahead](../how-to/make-a-target-that-looks-ahead.md#check-the-targets-the-model-learned)).
