<!-- kind: how-to -->
# Choose a forest's memory cap

Pick `max_state_bytes` and `n_estimators` for `amf_regressor` and `amf_classifier` so a forest keeps deepening for as long as your [stream](../GLOSSARY.md#the-model-bank-and-what-it-reads) runs, and keep a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) of many groups within its memory.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- A stream for `amf_regressor` or `amf_classifier`, and an estimate of its length per group and its number of features.
- Reference documentation for [`rp.spec.amf_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_regressor) and [`rp.spec.amf_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_classifier). [Bound a run's memory](bound-memory.md) explains `max_state_bytes` and `max_total_bytes` for every model.

## Size the cap to the stream

A forest's trees grow with the data: each distinct row that lands outside a leaf's box adds two nodes to a tree. `max_state_bytes` is the most bytes one group's forest may hold, shared equally by its trees, so it sets each tree's node budget. When a tree reaches its budget, it stops cutting and goes on learning in the nodes it has: its predictions stay sound, but stop growing finer. A forest's error on a long stream therefore falls as the cap rises, until the trees stop reaching it.

The default is 64 MiB per group (compared with 256 KiB for other models). You can increase that cap up to the bank's `max_total_bytes`. Memory is allocated only as rows cut new nodes, so short groups hold far less than the cap.

1. **Find each tree's node budget at the cap.** An `amf_regressor` node takes $64 + 16k$ bytes for $k$ features, and an `amf_classifier` node takes $56 + 16k + 8C$ bytes for $C$ classes. Divide the cap by `n_estimators` (and by the number of targets), then divide by the node size. A tree deepens for about half its node budget in rows:

   | forest, 10 trees | node bytes | nodes a tree at 64 MiB | rows of deepening | at 256 KiB |
   |---|---:|---:|---:|---:|
   | `amf_regressor`, 2 features | 96 | 69,904 | about 35,000 | 136 |
   | `amf_regressor`, 10 features | 224 | 29,959 | about 15,000 | 58 |
   | `amf_classifier`, 2 features, 2 classes | 104 | 64,527 | about 32,000 | 125 |
   | `amf_classifier`, 10 features, 2 classes | 232 | 28,926 | about 14,500 | 55 |

2. **Keep the default when a group's stream runs past those rows and memory allows.** Compared with river's unbounded `AMFRegressor` and `AMFClassifier`, a 64 MiB cap matched river's tail error within seed spread across every measured stream up to 200,000 rows of 10 features. On 10 features, the gap widens with stream length once trees hit a smaller cap:

   | 10 features, tail error above river's | 256 KiB | 4 MiB | 16 MiB | 32 MiB | 64 MiB |
   |---|---:|---:|---:|---:|---:|
   | `amf_regressor` (RMSE), 20,000 rows | 60% | 21% | 8% | 2% | −3% |
   | `amf_classifier` (log-loss), 20,000 rows | 18% | 7.2% | 2.0% | 1.2% | 1.3% |
   | `amf_classifier` (log-loss), 200,000 rows | 29% | 13.5% | 7.1% | 4.7% | 2.3% |

   On 2 features, every cap from 4 MiB up stayed within 3.5% of river at 20,000 rows because the trees need fewer nodes. Each benchmark used a smooth target or noisy ball over three seeds, evaluated on its last quarter.

   If a group's stream runs well past the deepening row counts in step 1, pass a larger cap. The bank accepts any cap up to `max_total_bytes` (1 GiB by default). To allow one group more than 1 GiB, increase `max_total_bytes` alongside `max_state_bytes`, or pass `float("inf")` to lift the total limit ([Lift a cap](bound-memory.md#lift-a-cap)). Building a bank with `max_state_bytes` above `max_total_bytes` fails with an error naming both settings.

3. **Lower `n_estimators` alongside `max_state_bytes` when memory is tight.** Fewer trees under a fixed cap each get a larger node budget and grow deeper. At 4 MiB over 20,000 rows of 10 features, 5 trees beat 10 (`amf_regressor` RMSE `0.545` vs. `0.556` and `amf_classifier` log-loss `0.545` vs. `0.553`) while using 55% to 65% as much time per row. When the cap leaves room to grow, 10 trees beat 5 (at 32 MiB, `0.470` vs. `0.492` and `0.521` vs. `0.538`).

This example generates 60,000 rows of a smooth target over five of ten features. It fits the same forest at 256 KiB, at 4 MiB with 10 and 5 trees, and at the default cap:

<details>
<summary>Generate synthetic input data (<code>forest.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 60,000 rows: a smooth target of five of ten uniform features, plus noise.
rng = np.random.default_rng(5)
n = 60_000
x = rng.uniform(0.0, 1.0, (n, 10))
y = np.sin(3 * x[:, 0]) + np.cos(3 * x[:, 1]) + 0.8 * x[:, 2] * x[:, 3] - 0.6 * x[:, 4]
y = (y - y.mean()) / y.std() + 0.1 * rng.standard_normal(n)
pl.DataFrame({f"x{j}": x[:, j] for j in range(10)} | {"y": y}).write_parquet("forest.parquet")
```

</details>

```python
import warnings

import polars as pl
from rheon import polars as rp

features = [f"x{j}" for j in range(10)]

# 1-3. The same forest under three caps, and five trees under the small one.
specs = [
    rp.spec.amf_regressor("cap_256k", targets=["y"], features=features, max_state_bytes=262_144),
    rp.spec.amf_regressor("cap_4m", targets=["y"], features=features, max_state_bytes=4 << 20),
    rp.spec.amf_regressor("trees_5_4m", targets=["y"], features=features, n_estimators=5, max_state_bytes=4 << 20),
    rp.spec.amf_regressor("default", targets=["y"], features=features),
]
bank = rp.ModelBank(specs)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("forest.parquet")))

# Score the last quarter of the rows.
tail = out.tail(15_000)
for s in specs:
    rmse = (tail[s["name"]].struct.field("resid_y") ** 2).mean() ** 0.5
    print(f"{s['name']}: tail RMSE {rmse:.3f}")
```

```text
cap_256k: tail RMSE 0.710
cap_4m: tail RMSE 0.531
trees_5_4m: tail RMSE 0.501
default: tail RMSE 0.435
```

At 256 KiB each tree stopped cutting after about 58 rows, so the forest's error stayed far above the default's. At 4 MiB, 5 trees beat 10.

## See that a forest has reached its cap

A forest that reaches its cap says so once, and the bank's byte count shows whether it is still growing.

1. **Read the one-time warning.** The first time a tree in a group reaches its budget, the bank emits one warning naming the spec, the group (if grouped), the held bytes, and the cap. The warning confirms that the tree stopped cutting new nodes. Continuing the example:

   ```python
   for w in caught:
       print(str(w.message).split(", with")[0])
   print(f"bank holds {bank.total_bytes():,} bytes")
   ```

   ```text
   spec "cap_256k": a tree of the forest reached its node budget
   spec "cap_4m": a tree of the forest reached its node budget
   spec "trees_5_4m": a tree of the forest reached its node budget
   spec "default": a tree of the forest reached its node budget
   bank holds 75,761,476 bytes
   ```

   On 60,000 rows of 10 features even the default's trees reached their budget before the stream ended, yet they had grown deep enough to give the lowest error. A spec whose forest never warns has room left.

2. **Watch `bank.total_bytes()`.** It reports total memory held across all groups right now. A saturated forest stays at a steady byte count, whereas a growing forest climbs after each chunk.

## Bound a bank of many groups

Each group grows its own forest, so a bank of $G$ long-running groups holds up to $G$ times `max_state_bytes`. At the 64 MiB default, 16 full groups fill the bank's default 1 GiB `max_total_bytes`.

1. **Size `max_state_bytes` from your longest group and memory budget.** Short groups hold only the memory their rows cut. Pick the cap where your longest groups stop deepening from the node-budget table in [Size the cap to the stream](#size-the-cap-to-the-stream), or divide your memory budget by the number of long groups.
2. **Set `max_total_bytes` on the bank.** `rp.ModelBank(specs, max_total_bytes=...)` caps total state across all groups and refuses any chunk that would exceed it. When omitted, the bank warns once active groups pass half of 1 GiB. [Bound a run's memory](bound-memory.md) covers bank-wide caps and how to close groups whose streams have ended.

```python
# One forest per symbol: each group holds at most 8 MiB, and all of them at most 2 GiB.
forest = rp.spec.amf_regressor("forest", targets=["y"], features=features, group="symbol", max_state_bytes=8 << 20)
bank = rp.ModelBank([forest], max_total_bytes=2 << 30)

# A few long streams, each forest allowed 2 GiB: past the 1 GiB a bank allows
# where no total is set, so the total is increased with it.
deep = rp.spec.amf_regressor("deep", targets=["y"], features=features, group="symbol", max_state_bytes=2 << 30)
bank = rp.ModelBank([deep], max_total_bytes=8 << 30)
```

## Check the result

Use the warning messages and byte counts to verify that each forest has room to deepen without exceeding the bank's total memory limit:

| what you see | what it means | what to do |
|---|---|---|
| the cap warning early in a long stream | the trees stopped deepening long before the stream ended | start under a larger `max_state_bytes` (and increase `max_total_bytes` past the default total if needed), or lower `n_estimators` under a fixed cap. Increasing `max_state_bytes` on a saturated forest adds splits only in newly reached regions outside already-stretched leaf boxes |
| no cap warning, error still falling | the trees have room and are still deepening | nothing: the forest holds only what it has cut |
| a bank refused at build, naming `max_state_bytes` above `max_total_bytes` | one group's cap is larger than the whole bank's bound | increase `max_total_bytes` to at least the cap, pass `float("inf")`, or lower the cap |
| a loaded forest refused, naming its bytes | a saved forest holds more than the `max_state_bytes` given at the load | pass `max_state_bytes` at least as large as the bytes named, or omit it for the default. If the saved forest stood at its cap for long, rebuild under a larger cap instead of relying on a post-saturation increase to deepen old leaves |
| a warning that the bank's groups passed half of `max_total_bytes` | many groups' forests have grown deep | lower `max_state_bytes`, close groups whose streams have ended, or increase `max_total_bytes` |

## Next steps

Read these next for the general memory mechanism and the forests' full reference:

- [Bound a run's memory](bound-memory.md) — every model's per-group cap, the bank-wide total, and Polars' own read-ahead.
- [Fit one model per group](fit-one-model-per-group.md) — run one forest per group key in one pass.
- [`amf_regressor` reference](../models/forecasting-and-trees.md#amf_regressor--aggregated-mondrian-forest-regression) and [`amf_classifier` reference](../models/clustering.md#amf_classifier--aggregated-mondrian-forest-classification) — the update equations, node bytes, and comparison with river.
