<!-- kind: how-to -->
# Bound a run's memory

Keep a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) within a strict RAM budget by limiting Polars read-ahead, capping bank-wide and per-group state bytes, bounding robust-regression refit buffers, and closing growing group keys.

Because a model bank streams one [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) at a time, memory never grows with total rows processed ([Why memory stays bounded](../explanation/chunk-invariance-and-streaming.md#why-memory-stays-bounded); [Peak memory of each way of running a bank](../PERFORMANCE.md#peak-memory-of-each-way-of-running-a-bank)). Total RAM breaks down into four parts: model [state](../GLOSSARY.md#saving-and-serving) across active groups, chunks in flight, rows buffered by delays or windows, and Parquet blocks Polars reads ahead of the bank.

## Prerequisites

Prepare rheon and a lazy Parquet pipeline:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The examples read `ticks.parquet` (400 rows).
- A streaming workflow scanning Parquet with `pl.scan_parquet` — through `.rheon.fit_predict`, `bank.fit_predict_batches`, or a custom chunk loop.

## Put filters and computed columns after the bank

**Place `filter` and `with_columns` steps after `.rheon.fit_predict` rather than between `pl.scan_parquet` and the bank.** Polars passes blocks between operators across all its threads. Placing a multi-threaded step upstream of a slower model bank lets Polars buffer several Parquet blocks per thread. On a 12M-row benchmark measured on 2026-09-02, peak resident memory reached `2.53 GB` with a `filter` before the bank versus `0.78 GB` after it. Similarly, a bank behind `with_columns` peaked at `848 MB` over 4M rows versus `279 MB` when adding the column inside a Python chunk loop ([Why memory stays bounded](../explanation/chunk-invariance-and-streaming.md#why-memory-stays-bounded)).

1. **Move every `filter` after `.rheon.fit_predict(...)`** so it filters only emitted rows. To skip learning on selected rows while still predicting them, pass weight `0` instead ([Hold a row back](hold-a-row-back.md#keep-a-model-from-learning-rows-in-a-query)). Zero-weight rows leave the clock untouched, so the next learned row decays as if they were absent.
2. **Move any `with_columns` unused by the bank to after `.rheon.fit_predict`.**
3. **Compute input features per chunk in a Python loop** when the bank needs a derived column: iterate `pl.scan_parquet(...).collect_batches()`, apply `chunk.with_columns(...)`, and feed each chunk to `bank.fit_predict` ([Run a bank in a Python loop](run-a-bank-in-a-python-loop.md)).

## Cut what Polars reads ahead

Polars decodes Parquet blocks ahead of downstream consumers, scaling buffer count with its thread pool. When the model bank is the bottleneck on local storage, that read-ahead adds RAM without speeding up the run. Set Polars' prefetch environment variable before executing the query:

1. **Set `POLARS_ROW_GROUP_PREFETCH_SIZE` to `1`** in the shell or via `os.environ` in Python. Polars reads it whenever a Parquet scan starts, so setting it anytime before `sink_parquet`, `collect`, or `bank.fit_predict_batches` takes effect.
2. **Run your query unchanged.**

```python
import os

os.environ["POLARS_ROW_GROUP_PREFETCH_SIZE"] = "1"   # decode one Parquet block ahead; read when a scan starts
```

Polars' byte-budget variable (`POLARS_ROW_GROUP_PREFETCH_KBYTES_BUDGET`) rarely binds on memory-mapped local files because it counts *compressed* bytes. For thread-level control, see [Give Polars fewer threads and the bank every core](#give-polars-fewer-threads-and-the-bank-every-core).

Peak resident memory on 8M rows (12 columns across 80 blocks, allocator configured to return freed pages immediately):

| execution mode | default read-ahead | `POLARS_ROW_GROUP_PREFETCH_SIZE=1` |
|---|---:|---:|
| `lf.rheon.fit_predict(...).sink_parquet(...)` | 1.63 GB | 1.12 GB |
| `bank.fit_predict_batches(lf)` | 1.41 GB | 1.07 GB |

**Savings scale with Parquet block size, so benchmark on your own files.** On files with 262,000-row blocks, setting `POLARS_ROW_GROUP_PREFETCH_SIZE=1` cut peak RAM from `1.86 GB` to `0.51 GB` (measured on 2026-09-02).

## Give Polars fewer threads and the bank every core

**Cap `POLARS_MAX_THREADS` to shrink Polars' read-ahead buffers while leaving the model bank on every CPU core.** Polars scales read-ahead with its own thread count, whereas the bank's `threads` affects model throughput only.

1. **Set `POLARS_MAX_THREADS` before importing Polars** — either in the shell (`POLARS_MAX_THREADS=4 python fit.py`) or via `os.environ` at the top of the script.
2. **Leave the bank's `threads=` unset** so the bank still uses one thread per core (unless `RHEON_MAX_THREADS` overrides it; see [Use more cores](use-more-cores.md)).

Run this snippet in a fresh Python process so `POLARS_MAX_THREADS` takes effect at import time (uses `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
import os
os.environ["POLARS_MAX_THREADS"] = "4"           # set before importing Polars to cap read-ahead

import polars as pl
from rheon import polars as rp

# Run the query as usual; leaving threads unset keeps the bank on all cores.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1", "x2"], clock="t",
                       half_life=600.0, gap_cap=300.0, group="stock_id")
(pl.scan_parquet("ticks.parquet")                     # scan input lazily
   .rheon.fit_predict([spec], chunk_size=200_000)   # bank keeps every CPU core
   .sink_parquet("fit.parquet"))
```

Measured on 2026-09-29 with `scripts/parallel_bench.py` (12M rows, 64 groups, one 4-feature / 2-half-life spec, 0.13.0 build, load average 1.9–2.1):

| Polars threads | bank threads | wall time | peak memory |
|---:|---:|---:|---:|
| 14 | 14 | 1.63 s | 0.86 GB |
| 4 | 14 | 1.87 s | 0.58 GB |

Dropping Polars to four threads cut peak RAM by 33% at a 15% wall-time trade-off.

## Bound the rows a refit holds

Robust models (`huber`, `sgd(loss="huber")`, `quantile`, and `marginal`'s Huber bins) buffer each target's initial rows per [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) and run one full refit when that buffer fills. For `huber`, `huber_refit_rows` defaults to `500` rows (`10` per feature past 50 features, off above 100 features). With thousands of short groups active at once, those pending refit buffers can consume gigabytes ([The refit of the first rows](../explanation/robust-scale.md#the-refit-of-the-first-rows)).

1. **Set `refit_budget` (in MiB)** to cap total memory reserved across all active refit buffers in a spec. The default is `320` MiB (`float("inf")` removes the cap).
2. **Disable refits completely when RAM is critical** by setting the refit count to `0`: `huber_refit_rows=0` (`huber` and `sgd(loss="huber")`), `quantile_refit_rows=0` (`quantile`), or `bin_refit_rows=0` (`marginal`). Each group then keeps its one-pass fit.
3. **Check `bank.summary()["refit_given_up"]`** after fitting to count targets that skipped refitting due to the budget.

**Buffer footprint depends on the scale estimator.** Under the default MAD scale, each buffered row takes `(features + 10) · 8` bytes (features, target, weight, two decay factors, and scale data). Under `huber_scale="rms"`, it takes `(features + 4) · 8` bytes — roughly `44 KB` vs. `20 KB` per target for 1 feature over 500 rows. Any group shorter than `huber_refit_rows` never triggers its refit and keeps those buffered rows until the stream ends.

**Each group reserves its worst-case refit footprint on arrival, and new groups past `refit_budget` keep their one-pass fit.** Reservations are `(features + 26) · 8` bytes per target per refit row under MAD and `(features + 20) · 8` under `"rms"` (see [`huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber)). A single [readiness warning](../GLOSSARY.md#warm-up-and-readiness) fires when the budget binds. Once a group completes its refit, it frees its buffer and returns its reservation for newer groups. Under specs that can reset models (`restart_after_step_back`, `session_gap="reset"`, `group_close="session"`, `drift_action="reset"`), reservations stay held for the bank's lifetime. Because reservations are granted strictly in row order, the decision is invariant to chunking, execution order, and save/load boundaries.

Peak resident memory and saved state sizes for `huber` over 150-row groups (2 targets, 20 features, median of three Parquet runs with up to `120 MiB` spread). Because 150 rows is shorter than 500, no group releases its reservation:

| groups | `huber_refit_rows=0`: peak; state | default `320 MiB`: peak; state; targets given up | `refit_budget=inf`: peak; state |
|---|---|---|---|
| 5,000 | 572 MiB; 128 MiB | 691 MiB; 177 MiB; 8,178 of 10,000 | 1,199 MiB; 391 MiB |
| 20,000 | 1,195 MiB; 512 MiB | 1,390 MiB; 563 MiB; 38,178 of 40,000 | 3,915 MiB; 1,565 MiB |

Actual buffers held less than the full 500-row reservation because each group stopped at 150 rows.

This example fits `huber` over 20 groups of 150 rows under a `1 MiB` refit budget (`(1 + 26) · 8` bytes per row across 500 rows, leaving room for 9 groups):

```python
import textwrap
import warnings

import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 20 groups of 150 rows each (y = 2x + noise) and write to Parquet.
rng = np.random.default_rng(4)
x = rng.standard_normal(3_000)
pl.DataFrame({"g": np.tile(np.arange(20), 150), "x": x, "y": 2 * x + rng.standard_normal(3_000)}).write_parquet("many.parquet")

# Cap total refit reservations across all 20 groups at 1 MiB.
robust = rp.spec.huber("robust", targets=["y"], features=["x"], half_life=float("inf"), group="g",
                       refit_budget=1.0)
bank = rp.ModelBank([robust])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bank.fit(pl.scan_parquet("many.parquet"))                      # fit without materializing outputs
print(textwrap.fill(str(caught[0].message).split(". ")[0] + ".", 100))   # first sentence of readiness warning
# Compare groups that refit against the budget's theoretical capacity.
reserved = (1 + 26) * 8 * 500                                      # bytes reserved per group under MAD scale
given_up = bank.summary()["refit_given_up"].sum()
print(f"groups that refit: {20 - given_up} of 20; the bound holds {2**20 // reserved}")
```

```text
spec "robust": at group "9", its groups' refits would hold more than refit_budget = 1 MiB at once,
each group reserving 106 KiB until its refit has run, so that group gives up the refit and keeps the
fit made in one pass, as does each new group that arrives while the reservations fill the budget.
groups that refit: 9 of 20; the bound holds 9
```

## Cap total bank and per-group state

Enforce hard byte limits at two levels: `max_total_bytes` bounds the whole bank across every group, while `max_state_bytes` and `max_held_rows` bound each individual group's state.

1. **Set `max_total_bytes=` on the bank or query call** (`rp.ModelBank(specs, max_total_bytes=...)`, `rp.ModelBank.load(path, max_total_bytes=...)`, or `lf.rheon.fit_predict(specs, max_total_bytes=...)`; in Rust, `bank.set_max_total_bytes(Some(cap))`). Left as `None` (the default), a soft `1 GiB` threshold warns once at `512 MiB` and once at `1 GiB` without refusing; `float("inf")` turns the bound off. When set explicitly, any chunk that would open groups past the cap — or arrive after a chunk that crossed it — is refused whole, leaving the bank unchanged. Because `max_total_bytes` is a run setting not stored in state files, pass it again on `ModelBank.load`.
2. **Monitor live footprint with `bank.total_bytes()`.** It reports the exact byte count enforced by `max_total_bytes`: every group's fixed settings-sized state, unread closed groups, and pending readiness warnings. It also includes row-grown state such as held rows, windows, formula-target windows, tree leaves, forest points, sketch centroids, live runs, and start or refit buffers. It counts the numbers a state holds, not the process's memory. Where state grows with rows the heap is `1.1` to `2.2` times the count. Each group also carries a fixed part of about `6` to `8 KB` that the count leaves out: its own struct and the allocations of its parts, and about `3 KB` more for each further instance of a grid. With many small groups the process holds many times the count: `5.5` times for a grouped `ewridge` on five features and `27` times for a grouped `seqtest`, at 20 rows a group. For many small groups, size `max_total_bytes` from the number of groups times that constant, not from `total_bytes()` alone.
3. **Set `max_state_bytes=` (`256 KiB` default where enforced)** on bounded-state specs, diagnostics (`robust_se_types`, lag/grid diagnostics), and `rp.ops` window operators to cap any single group's state. It has no fixed ceiling: the most it may be is the run's `max_total_bytes`, since one group cannot hold more than every group together. See [Lift a cap](#lift-a-cap).
4. **Set `max_held_rows=` under `embargo` or `label_clock`** to cap delayed rows buffered per group. Alongside `max_state_bytes`, `max_held_rows` carves out its own dedicated slice of `max_state_bytes` (sized by the worst-case byte size per held row) so the model keeps the rest for itself instead of sharing it with the held rows as they come. Under `embargo`, exceeding `max_held_rows` refuses the chunk whole (`held_overflow="drop_oldest"` works only with `label_clock`, not `embargo`). On `ModelBank.load(..., specs=...)`, the bank immediately enforces your `max_held_rows` and `max_state_bytes` against rows already held in the state file.

Match every memory growth source in a streaming pipeline to its exact cap, overflow behavior, and inspection API:

| growth source | what grows it | knob or cap | behavior at cap | how to inspect |
|---|---|---|---|---|
| Polars Parquet read-ahead | Parquet blocks decoded ahead across Polars threads | `POLARS_ROW_GROUP_PREFETCH_SIZE=1`, `POLARS_MAX_THREADS`, `chunk_size` | decodes fewer blocks ahead without changing model outputs | OS peak RSS (`/usr/bin/time -v` or `-l`) |
| Upstream `filter`/`with_columns` | multi-threaded Polars operators queuing blocks before the bank | move `filter`/`with_columns` after `.rheon.fit_predict`, or compute per chunk in `collect_batches()` | eliminates upstream block buildup | OS peak RSS (`/usr/bin/time -v` or `-l`) |
| Unbounded group keys | distinct `group=` values such as dates or order IDs | `group_close` (`"monotone"` or `"session"`), `bank.drop_groups(...)`, `max_total_bytes` | closes or drops completed groups; explicit `max_total_bytes` refuses chunks past the cap | `bank.groups()`, `bank.closed_groups()`, `bank.total_bytes()` |
| Fixed state across many groups | active group count times per-spec fixed arrays (features, lags, grids, states) | `max_total_bytes` (`1 GiB` soft default; explicit cap refuses; `float("inf")` unbounded) | warns at half and `1 GiB` under default; refuses whole chunk when set explicitly | `bank.total_bytes()`, `len(bank.save_bytes())` |
| Held `embargo`/`label_clock` rows | delayed rows buffered per group awaiting target release | `max_held_rows`, `held_overflow` (`"drop_oldest"` on `label_clock` only), `max_state_bytes` | refuses whole chunk (`embargo` or default); drops oldest held rows under `label_clock` + `"drop_oldest"` | `bank.summary()`, `bank.total_bytes()` |
| Hard window, formula-target, sketch, or tree state | snapshots, clock-window rows, tree leaves, forest points, centroids, or buckets | `max_state_bytes` (`256 KiB` default, at most `max_total_bytes`), `window_budget` (`256 MiB`), `max_run` (`bocpd`) | warns once past half; window buffers refuse whole chunk while sketches and trees merge, thin, or stop splitting | `bank.total_bytes()`, `bank.check()` |
| Robust model refit buffers | initial rows buffered per group and target in `huber`, `quantile`, `sgd(loss="huber")`, `glm`, `expectile`, `marginal` | `refit_budget` (`320 MiB` default), or `huber_refit_rows=0` / `quantile_refit_rows=0` / `bin_refit_rows=0` | warns once; newer groups skip refitting and keep their one-pass fit | `bank.summary()["refit_given_up"]` |
| Stream operators: `with_windows`, `bars`, `refresh_time`, `merge` | active group queues, open bars, cross-section stamps, and bounded window rows | `max_total_bytes` (`1 GiB` soft default), `max_state_bytes` (per operator or bar), `group_close="monotone"` (`bars`, `refresh_time`) | warns at half; refuses chunk or offending row when an explicit cap binds | `RheonWarning` logs and OS peak RSS |

This example caps bank-wide memory at `1 MiB`, bounds per-group embargo state to `20` held rows inside `1 MiB`, inspects `bank.total_bytes()`, and applies `max_total_bytes` and `group_close="monotone"` on stream operators (using `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
# Cap per-group embargo state (20 held rows inside 1 MiB) and total bank memory (1 MiB).
capped = rp.spec.ewridge(
    "capped", targets=["y"], features=["x0", "x1"], clock="t",
    half_life=600.0, gap_cap=300.0, group="stock_id",
    embargo=10.0, max_held_rows=20, max_state_bytes=1 << 20,
)
capped_bank = rp.ModelBank([capped], max_total_bytes=1 << 20)
capped_bank.fit(pl.scan_parquet("ticks.parquet"))
print(f"live state within 1 MiB cap: {capped_bank.total_bytes() < (1 << 20)}")

# Apply the same bank-wide cap in a query, and bound stream operators across growing day keys.
fitted_capped = pl.scan_parquet("ticks.parquet").rheon.fit_predict([capped], max_total_bytes=1 << 20).collect()
days = pl.DataFrame({"day": [1, 1, 2, 2], "s": ["a", "b", "a", "b"], "t": [1.0, 2.0, 3.0, 4.0], "v": [1.0, 2.0, 3.0, 4.0]})
aligned = rp.stream.refresh_time(days, series="s", names=["a", "b"], clock="t", value="v",
                                 group="day", group_close="monotone", max_total_bytes=1 << 20)
merged = rp.stream.merge(days.filter(pl.col("s") == "a"), days.filter(pl.col("s") == "b"),
                         clock="t", group="day", max_total_bytes=1 << 20)
```

```text
live state within 1 MiB cap: True
```

## Lift a cap

**Every memory cap is yours to lift; none is a fixed ceiling.** The defaults are sized for the common case, and a stream that needs more says so in its refusal, naming the setting and the value that would take it.

- **`max_total_bytes`**, the whole run's bound, takes any number of bytes, or `float("inf")` for no bound. Left as `None`, it is `1 GiB`, said at half and at the bound but never refused. It is a setting of the run, not of the saved state, so pass it again on each `ModelBank.load`.
- **`max_state_bytes`**, one group's bound, takes any whole number of bytes from `1` up to the run's `max_total_bytes`: `1 GiB` where no total is set, no bound under `float("inf")`. A cap above the total is refused when the bank, query or operator is built, naming both and the two ways out: increase `max_total_bytes` to at least the cap, or lower the cap. So to give one group more than `1 GiB`, set both.
- **A cap a spec gives in its model block, in `drift_options`, or on an `rp.ops` operator** is held to the same total, as is `rp.stream.bars`' `max_state_bytes` to its own `max_total_bytes`.
- **Limits on a count that the bytes bound anyway** follow the byte cap rather than a number of their own:
  - `hmm`'s `n_components` is bounded by the transition matrix's `k²` cells fitting the cap, and only past `2^28`, where `k²` would not fit in 64 bits, by a fixed number. Note that per-row runtime also scales as $O(k^2)$ and output width scales as $k$ columns per row.
  - `audit`'s `distinct_cap`, `corrchange`'s row form, `krls`'s clock window and `random_cut_forest`'s default forest keep their default bound where no `max_state_bytes` is given, and grow with the `max_state_bytes` you write.
  - A count that sets memory aside before the first row works the same way. Without a cap, each keeps its default bound: `2^20` for a lag ring (`lags`, `ljung_box_lags`, `robust_se_lags`, `resid_autocorr_lag`), for a refit's rows (`huber_refit_rows`, `quantile_refit_rows`, `bin_refit_rows`) and for `rcov`'s ring sizes, and `2^19` for `horizon_rows`, whose Newey-West ring is twice it. With a written `max_state_bytes`, each takes as many as the cap holds at its own bytes a row: 8 a lag, for instance.
  - The warm-ups of `bocpd`, `kmeans` and `hmm` and `rcov`'s lagged covariances work the same way. Each allows `256 MiB` before the first row, or the `max_state_bytes` you write where that is more.
  - `half_space_trees`' `height` is bounded by the cap alone, since each level doubles a tree's nodes. Its `58` only keeps the count of bytes in 64 bits. Note that at each `window_rows` swap, `half_space_trees` copies and clears the full node array ($O(2^{\text{height}})$ work every `window_rows` rows), so very tall trees grow sharply in per-row cost as well as memory.
  - `rp.eval.giacomini_white` takes its own `max_state_bytes`: `256 KiB` a group by default, or any number you write. A test over one frame has no run total to bound it.
- **Limits that are not memory** stay as they are: a sketch's precision, a spectrum's frequencies or a mixture's components (one output column each), `ar`'s order (one coefficient and one output field a lag), a forecast horizon, and a search's work.

In the TOML file the command-line runner reads, `max_total_bytes` is a top-level key (`max_total_bytes = "inf"` lifts it) and `max_state_bytes` sits in each `[[specs]]` table, as in Python ([The `rheon` command line](../RUNNER.md)). The runner checks each spec's cap against the total before it reads a row.

This example gives one group `2 GiB` of embargo room, past the `1 GiB` a run allows where no total is set, first refused, then taken under a total that holds it (using `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
import textwrap

import polars as pl
from rheon import polars as rp

# A spec whose one group may hold 2 GiB of embargoed rows.
big = rp.spec.ewridge(
    "big", targets=["y"], features=["x0", "x1"], clock="t",
    half_life=600.0, gap_cap=300.0, group="stock_id",
    embargo=10.0, max_state_bytes=2 << 30,             # 2 GiB for one group
)
# Refused where no total is set, then taken under a total that holds it.
try:
    rp.ModelBank([big])                                # no total set: at most 1 GiB a group
except ValueError as e:
    print(textwrap.fill(str(e).split(": one group")[0], 100))
bank = rp.ModelBank([big], max_total_bytes=4 << 30)    # a total that holds the cap
bank.fit(pl.scan_parquet("ticks.parquet"))
rp.ModelBank([big], max_total_bytes=float("inf"))     # or no bound at all
print(f"fitted under a 4 GiB total: {bank.total_bytes() < (4 << 30)}")
```

```text
bank: spec "big": max_state_bytes is 2147483648 bytes a group, above max_total_bytes of 1073741824
(1 GiB) where none is set
fitted under a 4 GiB total: True
```

## Bound the other parts

**Every remaining memory consumer — active groups, hard-window snapshots, chunks in flight, and stream operators — has its own control:**

| what grows | setting that bounds it | where to read more |
|---|---|---|
| total bank state across all groups | `max_total_bytes` on `ModelBank`, `ModelBank.load`, or `fit_predict` (`1 GiB` soft warning by default; explicit cap refuses; `float("inf")` unbounded) | [Cap total bank and per-group state](#cap-total-bank-and-per-group-state) |
| active groups kept by a bank | `group_close` (`"monotone"` or `"session"`), or `bank.drop_groups(...)` | [Bound the memory of many groups](fit-one-model-per-group.md#bound-the-memory-of-many-groups) |
| hard-window snapshots | `window_budget` | [Cap the snapshots' memory](forget-rows-past-a-window.md#cap-the-snapshots-memory) |
| rows buffered by `embargo` or `label_clock` | `max_held_rows` (carves out its own share of `max_state_bytes` so the model keeps the rest) and `held_overflow` (`"drop_oldest"` on `label_clock` only) | [Learn targets known late](learn-targets-known-late.md) |
| chunks in flight | `chunk_size` | [Set the chunk size](set-the-chunk-size.md) |
| `rp.stream.with_windows` groups and queues | `max_total_bytes` across groups (`1 GiB` soft warning by default; explicit cap refuses) and per-operator `max_state_bytes` (at most `max_total_bytes`) on `rp.ops` expressions | docstring of `rp.stream.with_windows` |
| open bars in `rp.stream.bars` | `max_state_bytes` (`256 KiB` default per open bar), `max_total_bytes` (`1 GiB` default across groups, warns at half), and `group_close="monotone"` for ascending keys like trading days | docstring of `rp.stream.bars` |
| groups in `rp.stream.refresh_time` | `max_total_bytes` (`1 GiB` soft warning by default; explicit cap refuses; `float("inf")` unbounded) and `group_close="monotone"` to drop completed ascending keys (such as trading days) automatically | docstring of `rp.stream.refresh_time` |
| groups in `rp.stream.merge` | `max_total_bytes` (`1 GiB` soft warning by default; explicit cap refuses; `float("inf")` unbounded) | docstring of `rp.stream.merge` |

## Key parameters

Seven runtime and spec settings bound Polars read-ahead, bank state, per-group buffers, and group lifetime:

| parameter | default | effect |
|---|---|---|
| `max_total_bytes` | `None` (`1 GiB` soft warning) | caps total logical state bytes across every spec and group in a bank or stream operator (`float("inf")` turns it off) |
| `max_state_bytes` | `None` (`256 KiB` per bounded part) | caps one group's combined state within a spec, diagnostic, or `rp.ops` window operator; at most `max_total_bytes` |
| `max_held_rows` | `None` | caps rows held per group under `embargo` or `label_clock` and reserves their share of `max_state_bytes` |
| `refit_budget` | `320` MiB (`float("inf")` unbounded) | bounds total memory reserved across initial refit buffers on robust specs |
| `window_budget` | `256` MiB per instance | bounds stored snapshot copies on subtraction-based hard windows (`{"thin": ...}` or `{"refuse": ...}`) |
| `group_close` | `None` | closes completed ascending (`"monotone"`) or session (`"session"`) group keys to bound active groups |
| `POLARS_ROW_GROUP_PREFETCH_SIZE`, `POLARS_MAX_THREADS` | Polars thread-scaled defaults | bounds Parquet blocks decoded ahead of the bank without changing model results |

## Check the result

**Compare peak resident memory at default settings versus your tuned settings, running each in a fresh Python process** so `POLARS_MAX_THREADS` is read cleanly at import time. Measure OS peak RSS with `/usr/bin/time -l python fit.py` on macOS or `/usr/bin/time -v python fit.py` on Linux. Because Polars prefetch settings and bank `threads` never change model outputs, write both runs to Parquet and confirm `pl.read_parquet(a).equals(pl.read_parquet(b))` is `True`. When tuning `refit_budget` or setting `huber_refit_rows=0`, fits change for groups that skip refitting, so inspect `refit_given_up` in `bank.summary()` instead.

**Measure model-state footprint directly with `bank.total_bytes()` and `len(bank.save_bytes())`.** `bank.total_bytes()` reports the live byte count enforced by `max_total_bytes` (excluding OS allocator slack), while `len(bank.save_bytes())` measures the serialized state file. Both grow only with model settings and active groups, never with total rows processed.

Diagnose persistent RAM spikes or cap refusals with these checks:

| what you see | what it means | what to do |
|---|---|---|
| OS peak RSS stays high while `bank.total_bytes()` is tiny | Polars read-ahead or an upstream `filter`/`with_columns` is buffering Parquet blocks | set `POLARS_ROW_GROUP_PREFETCH_SIZE=1`, cap `POLARS_MAX_THREADS`, and move `filter`/`with_columns` after `.rheon.fit_predict` |
| chunk refused with `max_total_bytes` exceeded | active groups (or unread closed groups) crossed the explicit bank-wide cap | enable `group_close="monotone"` / `"session"`, call `bank.drop_groups(...)`, or increase `max_total_bytes` |
| chunk refused with `max_state_bytes` or `max_held_rows` exceeded | a burst of rows inside a clock window or `embargo` filled one group's per-group budget | increase `max_state_bytes` (past `1 GiB`, increase `max_total_bytes` with it), set `max_held_rows`, or use `held_overflow="drop_oldest"` with `label_clock` |
| `refit_given_up` is nonzero in `bank.summary()` | simultaneous short groups exhausted `refit_budget` and kept their one-pass fit | increase `refit_budget`, close completed groups earlier, or set `huber_refit_rows=0` if one-pass fits suffice |
| `ModelBank.load` refuses immediately on a saved state | loaded state exceeds the caller's `max_total_bytes`, `max_state_bytes`, or `max_held_rows` | pass higher caps on `ModelBank.load(...)` matching the saved state's peak footprint |

If memory is already well inside budget and you want faster wall-clock throughput instead, switch to tuning `chunk_size` and worker threads in [Set the chunk size](set-the-chunk-size.md) and [Use more cores](use-more-cores.md).

## Next steps

Extend this memory-tuning workflow with these related guides:

- [Set the chunk size](set-the-chunk-size.md) — balance chunks in flight against streaming throughput.
- [Use more cores](use-more-cores.md) — size `POLARS_MAX_THREADS` and bank `threads` for parallel runs.
- [Close groups and read each one's row](close-groups.md) — close completed group keys automatically with `group_close`.
- [Where the time and memory go](../explanation/where-the-time-and-memory-go.md) — inspect how banks and stream operators allocate RAM and CPU time.
