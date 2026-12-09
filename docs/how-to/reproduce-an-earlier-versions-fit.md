<!-- kind: how-to -->
# Reproduce an earlier version's fit

Restore an earlier rheon release's behavior when comparing models across an upgrade or auditing historical outputs, using the compatibility settings documented in the [CHANGELOG](../../CHANGELOG.md).

Most numerical fixes between releases have no opt-out setting, while changed defaults and a few semantic changes provide explicit compatibility settings. To continue learning from a fit saved by 1.0.0 or later, load its [state](../GLOSSARY.md#saving-and-serving) directly instead ([Resume from a saved state](resume-from-a-saved-state.md)). States from 0.13.0 or earlier are refused and must be refitted using the settings here.

## Prerequisites

Gather the target release version and the original spec definition:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example reads `ticks.parquet` (400 rows).
- The exact release version you want to match (such as `1.2.0` or `2.0.0`) and the [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) originally run on it.

## Give the setting that undoes a change

Only changes that the CHANGELOG explicitly pairs with a restoration setting can be undone by parameters, so check the CHANGELOG first.

1. **Inspect every CHANGELOG entry for your model between the target release and your current version.** Each numerical entry states the magnitude of its move and names any setting that restores the prior default or meaning.
2. **Apply every applicable compatibility setting to your spec:**

   | target release | model / feature | setting to pass | what it restores |
   |---|---|---|---|
   | 2.0.0 | `bocpd` with numeric `hazard` (or no clock) | `hazard_rows=...` | 2.0.0's row-count reading of `hazard` (in 2.1.0, `hazard` became a clock span) |
   | 2.0.0 | `marginal` with bins | `bin_warm_rows=1000` | 2.0.0's fixed 1,000-row bin warm-up (in 2.1.0, default became `ceil(125 · bins² / 32)`, capped by `bin_budget`) |
   | 1.4.0 | `huber`, `quantile`, and `sgd(loss="huber")` | `refit_budget=256 * (features + 26) / (features + 20)` in MiB (`refit_budget=256` under `huber_scale="rms"`) | 1.4.0's set of groups that refit under its 256 MiB default (see budget note below) |
   | 1.4.0 | `corrchange(kind="window")` | `permute_every_rows=50` | 1.4.0's permutation cadence (every 50 rows instead of every `window_rows`; last bits still shift due to block merging) |
   | 1.3.0 and earlier | `huber` | `huber_refit_rows=0` | pre-refit one-pass fit with fixed-bucket MAD scale ([How a stream keeps a median](../explanation/robust-scale.md#how-a-stream-keeps-a-median)) |
   | 1.3.0 and earlier | `quantile` | `quantile_refit_rows=0` | pre-refit one-pass fit |
   | 1.3.0 and earlier | `marginal(bin_stat="huber")` | `bin_refit_rows=0` | pre-refit Huber bins |
   | 1.3.0 and earlier | `hmm` | `warm_rows=50` | 1.3.0's 50-row warm-up buffer (increased to 1,000 in 1.4.0) |
   | 1.2.0 and earlier | `huber` | `huber_scale="rms"`, `huber_refit_rows=0` | pre-MAD root-mean-square residual scale with no refit |
   | 0.13.0 | `ew_cov` | `bias=True` | uncorrected variances before default Kish `n/(n-1)` correction (`bias=False`) |
   | 0.13.0 | any spec with `window_size` | `closed="both"` | exact old [hard window](../GLOSSARY.md#fitting-a-model) edge keeping rows exactly `window_size` old |
   | 0.13.0 | any clocked spec with `emit_drift` | `drift_threshold=20.0` (numeric clock) or `"20s"` (temporal clock) | 0.13.0's old drift threshold (temporal clocks previously interpreted it in seconds) |

   Other 2.1.0 semantic changes have no compatibility flag — including `deco`'s `rho`, `corrchange`'s `monitor` and `sequential` statistics, zero-weight query rows, `hmm` covariance forgetting, and `withheld_reason` becoming `Categorical`. Pin `rheon>=2.0,<2.1` to keep 2.0.0 outputs ([Meanings changed in 2.1.0](../VERSIONS.md#meanings-changed-in-210)).

3. **Run the spec normally.** No other pipeline code needs to change.

**Each parameter reverts only one release's change, and later fixes can still move outputs.** For instance, under `huber_scale="rms"` with default `min_weight` and unit weights, `huber_refit_rows=0` reproduced 1.3.0 bit for bit on the test stream, whereas custom weights or `min_weight` still differ on early rows. Likewise, `sgd(loss="huber")` cannot reproduce releases before 1.4.0 because `sgd`'s step rule changed independently; `huber_refit_rows=0` yields the current one-pass step rule.

**Matching 1.4.0's `refit_budget` restores which groups refit rather than every intermediate number.** The default `refit_budget` rose from `256` to `320` MiB in 1.5.0 because each buffered MAD row added 48 bytes. At `5` features and `500` rows, `320` MiB refits `2,706` single-target groups compared to `2,684` under 1.4.0's `256` MiB ([Defaults changed in a minor release](../VERSIONS.md#defaults-changed-in-a-minor-release)). For any custom 1.4.0 budget `B`, pass `B · (features + 26) / (features + 20)`; pre-refit rows still use the current scale estimator.

For `marginal`'s Huber bins, whose per-group reservation grew by a different factor, derive the equivalent budget from each release's readiness warning on enough groups to hit the cap:

1. **Run the spec on 1.4.0** and note `"KB a group"` in its readiness warning.
2. **Run the spec on your current release** and note `"each group reserving … KiB"` in its warning.
3. **Set `refit_budget` to `256` times the second number divided by the first** (approximate due to rounding).
4. **Confirm that both runs name the same first group giving up its refit.**

This example runs `huber` with both 1.2.0 compatibility settings on `ticks.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
# Fit huber using 1.2.0's RMS scale and one-pass behavior (no initial refit).
as_in_1_2_0 = rp.spec.huber("robust", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0,
                        huber_scale="rms",          # restore 1.2.0 RMS scale
                        huber_refit_rows=0)         # disable the initial refit added in 1.4.0
pl.scan_parquet("ticks.parquet").rheon.fit_predict([as_in_1_2_0]).sink_parquet("huber-now.parquet")
```

## Check the result

**Diff predictions row by row against the earlier release in an isolated virtual environment.**

1. **Install the earlier release into a separate environment.** Releases before 2.0 were published under the old package name `polars-online`:

   ```sh
   python -m venv old-env
   old-env/bin/python -m pip install "polars-online==1.2.0"
   ```

   On Windows, invoke `old-env\Scripts\python`.
2. **Run the original spec in that environment** (omitting keywords introduced in later releases) and write `huber-1.2.0.parquet`. Save this script as `fit_old.py`; when targeting a pre-2.0 release such as 1.2.0, replace `from rheon import polars as rp` with `import polars_online as rp` and `.rheon` with `.online`:

   ```python
   import polars as pl
   from rheon import polars as rp

   then_spec = rp.spec.huber("robust", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
   pl.scan_parquet("ticks.parquet").rheon.fit_predict([then_spec]).sink_parquet("huber-1.2.0.parquet")
   ```

   Execute `fit_old.py` with the isolated Python interpreter in the directory containing `ticks.parquet`:

   ```sh
   old-env/bin/python fit_old.py
   ```
3. **Measure the maximum absolute difference on each `pred_<target>` field across all rows:**

   ```python
   then = pl.read_parquet("huber-1.2.0.parquet")["robust"].struct.field("pred_y")   # earlier release output
   now = pl.read_parquet("huber-now.parquet")["robust"].struct.field("pred_y")
   print(f"largest difference: {(now - then).abs().max()}")
   ```

A maximum difference of `0` confirms bit-for-bit reproduction. Differences beyond last-bit platform or Polars rounding come from intermediate CHANGELOG fixes identified in step 1 of [Give the setting that undoes a change](#give-the-setting-that-undoes-a-change).

| what you see | what it means | what to do |
|---|---|---|
| `largest difference` near `1e-15` | platform math library or Polars floating-point rounding | expected for floating-point parity across environments |
| material prediction gap despite passing compatibility settings | a 2.1.0 semantic change or numerical bug fix has no opt-out parameter | check [Meanings changed in 2.1.0](../VERSIONS.md#meanings-changed-in-210) and pin `rheon>=2.0,<2.1` |
| error refusing a saved state from 0.13.0 or earlier | pre-1.0 binary state files are not loadable in current releases | refit from raw input rows using the compatibility settings above |
| a different group loses its refit under `refit_budget` | buffered MAD row size grew in 1.5.0 | rescale `refit_budget` using `B · (features + 26) / (features + 20)` or compare readiness warnings |

To continue learning from a state already saved by release 1.0.0 or later without refitting from raw rows, load the saved state directly as in [Resume from a saved state](resume-from-a-saved-state.md).

## Next steps

Extend this workflow with these related guides and references:

- [Version compatibility and release changes](../VERSIONS.md) — complete catalog of changed defaults and semantic changes without opt-out flags.
- [CHANGELOG](../../CHANGELOG.md) — release-by-release record of numerical fixes and restoration settings.
- [Resume from a saved state](resume-from-a-saved-state.md) — continue learning directly from states saved by 1.0.0 or later.
- [How a stream keeps a median](../explanation/robust-scale.md#how-a-stream-keeps-a-median) — background on the MAD scale and refit buffer changes in `huber` and `marginal`.
