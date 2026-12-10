<!-- kind: tutorial -->
# Fit, save and serve a model bank

Fit a regression over historical rows, save its learned state to disk, and load that state in a separate Python process to predict new rows whose targets are not yet known.

To run the code, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"` inside a writable directory. Run steps 1 and 2 in your first Python process, then launch a new Python process for steps 3 and 4.

Four concepts underpin this workflow:

- A **[spec](../GLOSSARY.md#the-model-bank-and-what-it-reads)** defines one model: its model family and input columns.
- A **[model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads)** fits one model per spec in a single pass over the stream.
- Its **[state](../GLOSSARY.md#saving-and-serving)** holds everything the bank has learned, which can be saved to disk and reloaded later.
- To **[serve](../GLOSSARY.md#saving-and-serving)** means predicting new rows from a saved state without learning from them.

## 1. Make up past rows and new rows

Generate 10,000 historical rows where the target `y` follows `0.5 + 1.5·x0 − 2·x1` plus Gaussian noise with standard deviation 0.1. Also generate five new feature-only rows (with no target column) to simulate live scoring, and write both datasets to Parquet:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

rng = np.random.default_rng(3)
# Generate 10,000 historical rows with planted coefficients (0.5, 1.5, -2).
x0, x1, noise = rng.standard_normal((3, 10_000))
past = pl.DataFrame({"x0": x0, "x1": x1, "y": 0.5 + 1.5 * x0 - 2.0 * x1 + 0.1 * noise})
past.write_parquet("past.parquet")
# Generate five new feature-only rows without a target column.
x0, x1 = rng.standard_normal((2, 5))
pl.DataFrame({"x0": x0, "x1": x1}).write_parquet("new_rows.parquet")
print(f"{past.height} past rows; new rows' columns: {pl.read_parquet('new_rows.parquet').columns}")
```

```text
10000 past rows; new rows' columns: ['x0', 'x1']
```

## 2. Fit the past rows and save the state

Fit an equally weighted ridge regression (`half_life=float("inf")`) inside a lazy Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) so the saved state summarizes all 10,000 historical rows. Executing the query triggers the state write. Calling `sink_parquet` streams historical predictions to `past_fitted.parquet` without holding them in memory (subsequent steps only need `ridge.state`):

```python
spec = rp.spec.ewridge(
    "ridge",                                     # spec name (becomes the output column name)
    targets=["y"], features=["x0", "x1"],
    half_life=float("inf"),                      # equal weight on every row (no decay)
)
(
    pl.scan_parquet("past.parquet")              # scan historical rows lazily
    .rheon.fit_predict([spec], save_state="ridge.state")   # fit the bank and save state after the final row
    .sink_parquet("past_fitted.parquet")         # execute the query and stream predictions to disk
)
print(f"the state is saved: {rp.ModelBank.load('ridge.state')}")
```

```text
the state is saved: ModelBank(['ridge'], groups=1, rows_fed=10000)
```

Because the spec defines no [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) column (`group=`), the saved bank holds one model fitted on 10,000 rows. The state file stores the spec and the learned summary statistics, with none of the raw input rows.

## 3. Load the state in a new Python process

Exit Python and start a fresh session in the same directory so nothing carries over in memory except the files on disk. Load `ridge.state` and inspect the saved coefficients:

```python
import polars as pl

from rheon import polars as rp

bank = rp.ModelBank.load("ridge.state")         # load the spec and learned parameters from disk
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term:>9} {coef:6.3f}")
```

```text
intercept  0.501
       x0  1.499
       x1 -2.000
```

Recovered directly from the state file, the coefficients match the planted `0.5`, `1.5`, and `−2` to within a thousandth.

## 4. Predict the new rows

Serve the five feature-only rows using `.rheon.predict("ridge.state")`. The bank appends one [output column](../GLOSSARY.md#what-a-bank-writes) named `ridge` containing named [fields](../GLOSSARY.md#what-a-bank-writes) such as `pred_y` (the prediction of `y`) and `weight_sum` (the total weight backing that prediction). Passing `"ridge.state"` to `.rheon.unnest` lets rheon read the spec schema straight from the state file. Compare each prediction against the planted noiseless formula `0.5 + 1.5·x0 − 2·x1`:

```python
served = (
    pl.scan_parquet("new_rows.parquet")          # scan the five feature-only rows
    .rheon.predict("ridge.state")               # serve predictions from the saved state without learning
    .rheon.unnest("ridge.state")                # unpack "ridge" fields using the spec stored in the state file
    .with_columns(planted=0.5 + 1.5 * pl.col("x0") - 2.0 * pl.col("x1"))   # noiseless ground truth
    .collect()
)
for x0, x1, pred, planted, weight in served.select("x0", "x1", "pred_y", "planted", "weight_sum").iter_rows():
    print(f"x0 {x0:5.2f}   x1 {x1:5.2f}   pred_y {pred:6.3f}   planted {planted:6.3f}   weight_sum {weight:.0f}")
```

```text
x0  2.33   x1  1.69   pred_y  0.605   planted  0.606   weight_sum 10000
x0  0.92   x1  1.59   pred_y -1.303   planted -1.303   weight_sum 10000
x0 -0.13   x1  0.05   pred_y  0.204   planted  0.202   weight_sum 10000
x0 -0.91   x1  0.43   pred_y -1.722   planted -1.724   weight_sum 10000
x0  2.84   x1  2.85   pred_y -0.946   planted -0.943   weight_sum 10000
```

Every prediction lands within a few thousandths of the planted value. Because serving never modifies the model, `weight_sum` stays fixed at 10,000 on every row, reflecting the exact state saved after the historical pass.

## Where to go next

Take saved states further in your own pipeline using the guide that matches your goal:

| goal | guide |
|---|---|
| serve from the command line without Python, or serve an in-memory frame | [Serve from a saved state](../how-to/serve-from-a-saved-state.md) |
| continue learning from new rows once their targets arrive | [Resume from a saved state](../how-to/resume-from-a-saved-state.md) |
| save and load state across queries, Python loops, and the command line | [Save a state](../how-to/save-a-state.md) |
| understand what state files contain and why resumed runs match bit for bit | [A bank's state and resuming it](../explanation/state-and-resuming.md) |
| learn why saving the final state of a short-half-life local fit is limited | [Local fits](../explanation/time-and-decay.md#local-fits) |
| stream a fit over Parquet files larger than memory | [Fit a model bank over parquet files in a query](stream-from-parquet.md) |
