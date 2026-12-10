<!-- kind: how-to -->
# Run a bank in Pathway

Embed a rheon [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) inside a [Pathway](https://pathway.com) streaming pipeline by wrapping `ModelBank` in a stateful operator that predicts and learns chunk by chunk.

## Prerequisites

Prepare rheon, the example stream, and — for a live deployment — Pathway itself:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example reads `df`, 400 rows in clock order.
- For a production pipeline, Pathway (installed under its own license) and an input connector. rheon does not depend on Pathway, and the example below runs standalone without it.

## Wrap the bank in an operator

**Wrap a `ModelBank` inside your own stateful operator.** Pathway handles ingestion and upstream windowing; your operator passes each ordered [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) to `bank.fit_predict` and hooks `save_bytes` / `load_bytes` into Pathway's persistence layer. Because rheon does not ship a built-in Pathway adapter, you wire that persistence hook yourself. Once wired, stopping and restoring the pipeline resumes from the saved [state](../GLOSSARY.md#saving-and-serving) and produces bit-for-bit identical predictions.

1. **Store a `ModelBank` instance inside the operator,** constructed from your specs.
2. **Process each ordered chunk with `bank.fit_predict(chunk)`** and return the output frame.
3. **Serialize state with `bank.save_bytes()`** whenever your pipeline's persistence layer requests a save.
4. **Restore state with `rp.ModelBank.load_bytes(blob, specs=specs)`** when bringing the operator back up.

This standalone example runs the operator over two chunks with a save and restore in between, then verifies exact agreement with a single uninterrupted run (using `df` from [Example data](../EXAMPLE-DATA.md)):

```python
# Stateful operator wrapping a ModelBank for chunk-by-chunk execution and byte persistence.
class BankOperator:                                  # holds the live ModelBank state
    def __init__(self, specs):
        self.specs, self.bank = specs, rp.ModelBank(specs)

    def __call__(self, chunk: pl.DataFrame) -> pl.DataFrame:
        return self.bank.fit_predict(chunk)          # chunks must arrive in clock order

    # Persistence hooks for your streaming engine to call.
    def snapshot(self) -> bytes:
        return self.bank.save_bytes()                # serialize full model state to bytes

    def restore(self, blob: bytes) -> None:
        self.bank = rp.ModelBank.load_bytes(blob, specs=self.specs)


# Run two chunks with a save and restore between them.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=300.0,
                       half_life=100.0)
op = BankOperator([spec])
first = op(df.head(200))                             # first chunk stands in for pipeline input
op.restore(op.snapshot())                            # simulate engine persistence save and restore
rest = op(df.tail(200))                              # resume seamlessly on the remaining rows

# Verify bit-for-bit agreement against one uninterrupted pass.
one_run = rp.ModelBank([spec]).fit_predict(df)       # reference single-pass run
print("rows predicted:", first.height + rest.height)
restored = pl.concat([first, rest])
print("the same predictions as one run:",
      restored["ridge"].struct.field("pred_y").equals(one_run["ridge"].struct.field("pred_y")))
```

```text
rows predicted: 400
the same predictions as one run: True
```

## Key parameters

Use these `ModelBank` methods and spec options to wire chunked execution and engine persistence safely:

| option | when to set it | effect |
|---|---|---|
| `bank.fit_predict(chunk)` | on every ordered incoming chunk | Predicts and learns the chunk in place while returning the Polars output frame. |
| `bank.save_bytes()` | when the streaming engine requests a persistence snapshot | Serializes full bank state to an immutable `bytes` buffer with checksum protection. |
| `rp.ModelBank.load_bytes(blob, specs=specs)` | on operator recovery after downtime | Restores exact bank state from bytes and validates specs upfront before feeding new chunks. |
| `max_total_bytes` (on `ModelBank` / `load_bytes`) | when active group keys grow unboundedly | Caps total bank state across all specs and groups in memory. |
| `coef_every` / `max_rows_between_coefs` | when downstream operators read `coef` | Keeps coefficient emission independent of Pathway's chunk boundaries. |

## Check the result

**Compare predictions produced across a save-and-restore boundary against one uninterrupted run over the same rows.** The two outputs match exactly. For a fuller script, see [examples/pathway_integration.py](../../examples/pathway_integration.py), which runs `BankOperator` over 500-row frames without Pathway. It also sketches calling the operator row by row through `pw.udf` over a CSV directory, showing operator placement without wiring persistence.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` reporting a step back on an arriving chunk | an out-of-order chunk or replayed row arrived below the group's last clock | order chunks by clock upstream, or filter replays with `bank.skip_learned` |
| `ValueError` inside `load_bytes` after deployment | saved state specs do not match the operator's new `specs` | version operator state alongside spec changes, or start a new bank |
| `coef` appears on different rows after changing batch sizes | unscheduled `coef` emits on each group's last row per chunk | set `coef_every` or `max_rows_between_coefs` on the spec |
| operator memory grows steadily over long runs | active group keys accumulate without closure or eviction | pass `max_total_bytes` on `ModelBank` and `load_bytes`, or call `bank.drop_groups` |

When your stream lives in Parquet files or Polars lazy queries without an external engine, run directly with [Run a bank in a query](run-a-bank-in-a-query.md); for a custom Python iterator loop, use [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md).

## Next steps

Extend this workflow with related guides and references:

- [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md) — drive `ModelBank` directly across Python batches or live queues.
- [Resume from a saved state](resume-from-a-saved-state.md) — handle overlapping replay inputs with `bank.skip_learned`.
- [Bound a run's memory](bound-memory.md) — cap bank-wide and per-group memory for long-running streaming deployments.
- [Chunk invariance and streaming](../explanation/chunk-invariance-and-streaming.md) — why predictions match identically regardless of how chunks arrive.
