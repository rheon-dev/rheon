<!-- kind: how-to -->
# Estimate a block's covariance from ticks

Estimate block-level return covariances and correlations (such as daily matrices from intraday ticks) robustly in the presence of microstructure noise and asynchronous trading with `rcov`. Plain realized covariance suffers from noise-inflated variances and stale-price Epps attenuation. `rcov` provides kernel and pre-averaged estimators that recover the true correlation.

## Prerequisites

Prepare the environment and tick stream before estimating block covariances:

- rheon installed with Polars, plus NumPy to generate the example data.
- A clock-ordered stream of price columns plus a block identifier column (such as trading day). That column becomes the spec's [group](../GLOSSARY.md#the-model-bank-and-what-it-reads), and each block's matrix is emitted when the block closes.
- For asynchronous series, either forward-fill prices within each block (as in step 2) or align ticks onto a shared refresh grid prior to fitting ([Align series that tick at their own times](align-series-that-tick-at-their-own-times.md)).

## Estimate each block's covariance

Because closing a block ends its memory, `rcov` uses no decay and refuses `half_life` or `lam` (usable row weights must be `0` or `1`). On each row it writes only `weight_sum`, unless `spot_bandwidth` asks for a covariance at every row ([A covariance at every row](../models/covariance-and-moments.md#a-covariance-at-every-row)). Each completed block's covariance matrix appears as a row in `bank.closed_groups()`.

1. **Choose `kind` to match your return quality.** [Regimes §8](../REGIMES.md#8-rcov-three-estimators-against-each-blocks-truth) benchmarks all three estimators against planted ground truth:

   | `kind` | estimator | best for |
   |---|---|---|
   | `"plain"` | `sum(x x')`, plain realized covariance | clean, synchronous returns with negligible tick noise |
   | `"kernel"` | multivariate realized kernel (Barndorff-Nielsen, Hansen, Lunde & Shephard 2011): `sum_h k(h/(H+1)) Gamma_h` with Parzen weights and jittered endpoints | noisy returns and refresh-time aligned streams (default) |
   | `"preavg"` | modulated realized covariance (Christensen, Kinnebrock & Podolskij 2010): returns pre-averaged over `k_n = ceil(theta * block_rows^0.6)` rows | noisy, sparsely observed or asynchronous series carried forward |

   For refresh-time aligned streams, keep `kind="kernel"` (default). Unless you set `bandwidth=`, `rcov` estimates the lag depth `H` automatically using a two-step Parzen-kernel diagonal IV pilot (pass `iv_floor=1.0` to use raw `iv_sparse` instead). When setting custom subsampling strides, `iv_stride` must exceed `noise_stride`.
2. **Difference prices within each block in the Polars query before the [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads).** Apply `.diff().over("block")` so no return crosses a block boundary. For sparsely observed series, chain `forward_fill().over("block")` before `diff()`. The bank [skips](../GLOSSARY.md#the-model-bank-and-what-it-reads) any row containing a null return — including each block's first row and any leading rows before a series' first tick in the block.
3. **Set `group` to the block column and `group_close="monotone"`.** Each block closes and emits its matrix as soon as the next block's first row arrives.
4. **Provide `block_rows` (expected rows per block).** This sizes the internal ring buffer (counted against `max_state_bytes` and `bank.total_bytes()`) and sets `"preavg"`'s window. Treat it as a sizing hint rather than a hard row cap. Data-driven `"kernel"` requires `block_rows`, and `"preavg"` requires either `block_rows` or `preavg_rows`.
5. **Pass `psd=False` under `"preavg"` when reading correlations directly.** This selects the bias-corrected balanced form with window `k_n = floor(theta * sqrt(block_rows))`, which achieved the lowest error in Regimes §8. Keep the default `psd=True` when subsequent steps require a guaranteed positive semi-definite matrix.
6. **Create the model bank with `rp.ModelBank(specs)`.**
7. **Stream the returns through `bank.fit(returns)`.**
8. **Read finished blocks from `bank.closed_groups(name)`.** `rcov` and `rcorr` store the matrix's upper triangle row by row as a flat list — for two series, `rcorr` is `[1, r, 1]`, so element `1` is `r`. Companion fields include `rcov_n`, `rcov_kind`, `rcov_bandwidth_used`, `rcov_omega2`, `rcov_iv_sparse` (noise variance and sparse integrated variance behind the kernel bandwidth), and `rcov_iq` (a realized-quarticity proxy).

This example simulates 20 blocks of two noisy price series whose latent returns correlate at `0.6`, with `p2` observed on only 30% of rows, comparing all four `rcov` variants in one pass:

<details>
<summary>Generate synthetic input data (<code>blocks.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 20 blocks of two noisy prices (latent correlation 0.6), observing p2 on only 30% of rows.
rng = np.random.default_rng(4)
blocks, rows = 20, 1_000
z = rng.standard_normal((2, blocks * rows))
latent = np.cumsum([z[0], 0.6 * z[0] + 0.8 * z[1]], axis=1)  # latent efficient prices (true corr = 0.6)
observed = latent + rng.normal(0.0, 0.7, latent.shape)        # additive microstructure tick noise
seen = rng.random(blocks * rows) < 0.3
pl.DataFrame({
    "block": np.repeat(np.arange(blocks), rows),              # block ID (e.g., trading day)
    "p1": observed[0], "p2": observed[1], "seen": seen,
}).with_columns(
    p2=pl.when("seen").then("p2"),                            # null where p2 did not trade
).drop("seen").write_parquet("blocks.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 2. Forward-fill sparse ticks and compute within-block price differences.
returns = pl.scan_parquet("blocks.parquet").with_columns(pl.col("p1", "p2").forward_fill().diff().over("block"))
specs = [
    rp.spec.rcov(name, features=["p1", "p2"],
                 group="block", group_close="monotone",       # 3. close each block when the next begins
                 kind=kind,                                   # 1. covariance estimator kind
                 block_rows=rows,                             # 4. expected rows per block
                 psd=psd)                                     # 5. False enables bias-corrected balanced preavg
    for name, kind, psd in [("plain", "plain", True), ("kernel", "kernel", True),
                            ("preavg", "preavg", True), ("balanced", "preavg", False)]
]
bank = rp.ModelBank(specs)                                    # 6. build model bank
bank.fit(returns)                                             # 7. stream all blocks through the bank
# 8. Average estimated correlations across closed blocks for each estimator.
for name in ("plain", "kernel", "preavg", "balanced"):
    closed = bank.closed_groups(name)                          # one row per completed block
    print(f"{name}: mean correlation {closed['rcorr'].list.get(1).mean():.2f} over {closed.height} blocks (truth 0.60)")
```

```text
plain: mean correlation 0.11 over 19 blocks (truth 0.60)
kernel: mean correlation 0.47 over 19 blocks (truth 0.60)
preavg: mean correlation 0.64 over 19 blocks (truth 0.60)
balanced: mean correlation 0.58 over 19 blocks (truth 0.60)
```

Plain realized covariance collapses to `0.11` under tick noise and stale prices. The realized kernel recovers `0.47`, and the two pre-averaged estimators land right around the `0.60` truth (`0.64` and `0.58`).

## Key parameters

Select the block covariance estimator, ring sizing, and positive semi-definite projection with these core `rcov` parameters:

| parameter | default | effect |
|---|---|---|
| `kind` | `"kernel"` | Block estimator: `"plain"`, `"kernel"` (Parzen realized kernel), or `"preavg"` (pre-averaged returns). |
| `group_close` | `None` | Set `"monotone"` with `group` so each finished block emits its covariance row into `bank.closed_groups()`. |
| `block_rows` | `None` | Expected rows per block; sizes the lag ring and is required for data-driven `"kernel"` bandwidth selection. |
| `preavg_rows` | `None` | Fixed pre-averaging window length for `"preavg"` when you prefer an explicit window over `block_rows`. |
| `bandwidth` | `None` | Fixed kernel lag depth `H` for `"kernel"`; leave unset to estimate `H` automatically via a two-step Parzen-kernel IV pilot (`iv_floor=1.0` uses raw `iv_sparse`). |
| `psd` | `True` | Projects negative eigenvalues to zero; set `False` under `"preavg"` for the bias-corrected balanced estimator. |

## Check that it worked

**Simulate noisy tick blocks matching your own sparsity and compare all `kind` options side by side in one bank.** Each variant runs over the same stream with minimal overhead.

| what you see | what it means | what to do |
|---|---|---|
| one fewer block than total blocks in the file | `group_close="monotone"` closes a block only once a subsequent block key arrives | expected; the final block stays open until the next block arrives |
| `rcov` and `rcorr` null for a block | the block had too few usable returns to estimate (for instance shorter than the kernel's `2m` endpoint stretch) | verify the block grouping column and tick density |
| `rcov_psd_repaired` is `True` | negative eigenvalues were clipped under `psd=True` to restore positive semi-definiteness | inspect the repaired matrix; null means repair failed (non-finite entry or failed eigendecomposition) |
| `ValueError` naming `half_life`, `lam`, or `iv_stride` | block closure defines `rcov`'s memory (so decay is refused), and `iv_stride` must exceed `noise_stride` | omit `half_life` and `lam`, and keep `iv_stride > noise_stride` |

For a noise-robust covariance at every row instead of one per block, set `spot_bandwidth` on `rcov`. For exponentially weighted moments of columns that are not returns, use `ew_cov` in [Track the average correlation](track-the-average-correlation.md) or `dcc` in [Forecast the correlation between returns](forecast-the-correlation-between-returns.md). For univariate intraday variance and jump splits, use `realized` in [Measure realized variance and jumps](measure-realized-variance-and-jumps.md).

## Next steps

Extend this workflow with related guides and references:

- [Align series that tick at their own times](align-series-that-tick-at-their-own-times.md) — synchronize asynchronous tick streams with `rp.stream.refresh_time` before estimating covariances.
- [Repair and score a correlation matrix](repair-and-score-a-correlation-matrix.md) — clean, shrink, and score correlation matrices emitted from closed blocks.
- [Measure realized variance and jumps](measure-realized-variance-and-jumps.md) — separate continuous variance from intraday jumps on single return series.
- [`rcov` in MODELS.md](../models/covariance-and-moments.md#rcov--a-blocks-realized-covariance-robust-to-noise) — estimator formulas, closed-block fields, and bandwidth rules.
