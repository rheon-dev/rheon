<!-- kind: how-to -->
# Choose a forest's memory cap

Pick `max_state_bytes` and `n_estimators` for `amf_regressor` and `amf_classifier` so a forest keeps deepening for as long as your stream runs, and keep a bank of many groups within its memory.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- A stream for `amf_regressor` or `amf_classifier`, and an estimate of its length per group and its number of features.
- Reference documentation for [`rp.spec.amf_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_regressor) and [`rp.spec.amf_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_classifier). [Bound a run's memory](bound-memory.md) explains `max_state_bytes` and `max_total_bytes` for every model.

## Size the cap to the stream

A forest's trees grow with the data: each distinct row that lands outside a leaf's box adds two nodes to a tree. `max_state_bytes` is the most bytes one group's forest may hold, shared equally by its trees, so it sets each tree's node budget. When a tree reaches its budget, it stops cutting and goes on learning in the nodes it has: its predictions stay sound, but stop growing finer. A forest's error on a long stream therefore falls as the cap rises, until the trees stop reaching it.

The default is 64 MiB a group, where every other model's is 256 KiB. It is a default, not a limit: you may write a larger cap, up to the bank's `max_total_bytes`. Nor is it an allocation: a group holds only the nodes its rows have cut.

1. **Find each tree's node budget at the cap.** An `amf_regressor` node takes `64 + 16k` bytes for `k` features, and an `amf_classifier` node `56 + 16k + 8C` for `C` classes. Divide the cap by `n_estimators` (and by the number of targets) and then by the node's bytes. A tree deepens for about half its budget in rows:

   | forest, 10 trees | node bytes | nodes a tree at 64 MiB | rows of deepening | at 256 KiB |
   |---|---:|---:|---:|---:|
   | `amf_regressor`, 2 features | 96 | 69,904 | about 35,000 | 136 |
   | `amf_regressor`, 10 features | 224 | 29,959 | about 15,000 | 58 |
   | `amf_classifier`, 2 features, 2 classes | 104 | 64,527 | about 32,000 | 125 |
   | `amf_classifier`, 10 features, 2 classes | 232 | 28,926 | about 14,500 | 55 |

2. **Keep the default where a group's stream runs past those rows and memory allows.** Measured against river's `AMFRegressor` and `AMFClassifier`, whose trees grow without bound, the forest's tail error came within the seeds' spread of river's at 64 MiB on every stream measured whose trees reached the cap, up to 200,000 rows of 10 features. On 10 features the gap grows with the stream: a short stream hides it, because the trees have not yet grown past the cap.

   | 10 features, tail error above river's | 256 KiB | 4 MiB | 16 MiB | 32 MiB | 64 MiB |
   |---|---:|---:|---:|---:|---:|
   | `amf_regressor` (RMSE), 20,000 rows | 60% | 21% | 8% | 2% | −3% |
   | `amf_classifier` (log-loss), 20,000 rows | 18% | 7.2% | 2.0% | 1.2% | 1.3% |
   | `amf_classifier` (log-loss), 200,000 rows | 29% | 13.5% | 7.1% | 4.7% | 2.3% |

   On 2 features every cap from 4 MiB up came within 3.5% of river at 20,000 rows, because the trees there need fewer nodes. The rows were a smooth target or a ball in a few of the features with noise, scored on their last quarter over three seeds.

   Where a group's stream runs well past the rows of deepening above, write a cap above the default. Any cap up to the bank's `max_total_bytes` is taken: 1 GiB where no total is set. To give one group more than that, increase `max_total_bytes` with it, or pass `float("inf")` to lift the total ([Lift a cap](bound-memory.md#lift-a-cap)). A cap above the total is refused when the bank is built, naming both.

3. **Lower the cap where memory is short, and lower `n_estimators` with it.** Under a tight cap, fewer trees each get a larger budget and grow deeper. At 4 MiB after 20,000 rows of 10 features, 5 trees beat 10 (`amf_regressor` RMSE 0.545 against 0.556, `amf_classifier` log-loss 0.545 against 0.553) and took 55 to 65% of the time a row. Where the trees have room, 10 beat 5 (at 32 MiB, 0.470 against 0.492, and 0.521 against 0.538).

This example generates 60,000 rows of a smooth target of five of ten features, and fits the same forest at 256 KiB, at 4 MiB with 10 and with 5 trees, and at the default:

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

1. **Read the one-time warning.** The first time a tree in a group reaches its budget, the bank warns once, naming the spec, the group in a grouped bank, the bytes held and the cap, and saying the trees stop cutting. Continuing the example:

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

2. **Watch `bank.total_bytes()`.** It counts what every group holds now. A forest that has stopped growing holds a steady number of bytes; one still growing holds more after each chunk.

## Bound a bank of many groups

Each group grows its own forest, so a bank of `G` groups whose streams all run long holds up to `G` times `max_state_bytes`. At the default, 16 such groups fill the 1 GiB a bank allows where no `max_total_bytes` is set.

1. **Set `max_state_bytes` from the longest group's stream and the memory you have.** A group whose stream is short never reaches a large cap, so it costs only what its rows cut. Give the cap at which the longest groups stop deepening, from the table above, or the memory you have divided by the number of long groups.
2. **Set `max_total_bytes` on the bank.** `rp.ModelBank(specs, max_total_bytes=...)` bounds what all groups hold together, and the bank refuses a chunk that would pass it. Where it is not set, the bank warns once its groups pass half of 1 GiB. [Bound a run's memory](bound-memory.md) shows the mechanism and how to drop groups whose stream has ended.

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

| what you see | what it means | what to do |
|---|---|---|
| the cap warning early in a long stream | the trees stopped deepening long before the stream ended | start under a larger `max_state_bytes` (and `max_total_bytes` with it past the total), or lower `n_estimators` under a cap you cannot increase; increasing `max_state_bytes` on a saturated forest allows new splits only in newly reached regions outside already-stretched leaf boxes |
| no cap warning, error still falling | the trees have room and are still deepening | nothing: the forest holds only what it has cut |
| a bank refused at build, naming `max_state_bytes` above `max_total_bytes` | one group's cap is larger than the whole bank's bound | increase `max_total_bytes` to at least the cap, pass `float("inf")`, or lower the cap |
| a loaded forest refused, naming its bytes | a saved forest holds more than the `max_state_bytes` given at the load | pass `max_state_bytes` at least as large as the bytes named, or leave it out for the default; if the saved forest stood at its cap for long, rebuild under a larger cap instead of relying on a post-saturation increase to deepen old leaves |
| a warning that the bank's groups passed half of `max_total_bytes` | many groups' forests have grown deep | lower `max_state_bytes`, close the groups whose stream has ended, or increase `max_total_bytes` |

## Next steps

Read these next for the general memory mechanism and the forests' full reference:

- [Bound a run's memory](bound-memory.md) — every model's per-group cap, the bank-wide total, and Polars' own read-ahead.
- [Fit one model per group](fit-one-model-per-group.md) — run one forest per group key in one pass.
- [`amf_regressor` reference](../models/forecasting-and-trees.md#amf_regressor--aggregated-mondrian-forest-regression) and [`amf_classifier` reference](../models/clustering.md#amf_classifier--aggregated-mondrian-forest-classification) — the update, the node bytes, and the comparison with river.
