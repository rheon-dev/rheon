<!-- kind: how-to -->
# Reproduce an earlier version's fit

Restore an earlier rheon release's behavior when comparing models across an upgrade or auditing historical outputs, using the compatibility settings documented in the [CHANGELOG](../../CHANGELOG.md).

Most numerical fixes between releases have no opt-out setting, while changed defaults and several semantic changes provide explicit compatibility settings. Starting in 2.2.0 (schema 75), every saved bank records its resolved defaults inside the saved [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads). Loading a state saved by 1.0.0 through 2.1.0 automatically pins 2.1.0's defaults so saved banks keep running under their original settings ([Resume from a saved state](resume-from-a-saved-state.md)). States from 0.13.0 or earlier are refused and must be refitted using the compatibility settings in this guide.

## Prerequisites

Gather the target release version and the original spec definition:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example reads `ticks.parquet` (400 rows).
- The exact release version you want to match (such as `1.2.0` or `2.1.0`) and the [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) originally run on it.

## Give the setting that undoes a change

Only changes that the CHANGELOG explicitly pairs with a restoration setting can be undone by parameters, so check the CHANGELOG first.

1. **Inspect every CHANGELOG entry for your model between the target release and your current version.** Each numerical entry states the magnitude of its move and names any setting that restores the prior default or meaning.
2. **Apply every applicable compatibility setting to your spec:**

   | target release | model / feature | setting to pass | what it restores |
   |---|---|---|---|
   | 2.4.0 and earlier | `bocpd` | `max_break_date_error=float("inf")` | pruning by `prune_below` alone, instead of also keeping light runs at most half their age apart |
   | 2.4.0 and earlier | `bocpd` (without `covariance_prior` or `obs_var`) | `warm_outlier_threshold=float("inf")` | a prior from every value of the first rows, instead of without those far from the rest |
   | 2.4.0 and earlier | `bocpd` (`covariance_type="full"`, two or more features, `covariance_prior` given) | `degrees_of_freedom_prior=len(features) + 2` | a prior that counts as one row, instead of `(d + 1)/2` rows. Without a `covariance_prior`, the shrinkage of the first rows' correlations has no opt-out on new specs |
   | 2.4.0 | `pa`, and `sgd` under `loss="epsilon_insensitive"` | `eps_outlier_threshold=float("inf")` | 2.4.0's spread behind `eps`, where a far target counts whole |
   | 2.4.0 | `sgd` under `loss="quantile"` or `loss="epsilon_insensitive"`, with an intercept | `start_outlier_threshold=float("inf")` | 2.4.0's start at the mean of the first rows, which one wild target can move for good |
   | 2.1.0 | `ewridge`, `huber`, `quantile` (`standardize=False`, `ridge_scale="mean"`) | `ridge=1e-6` | 2.1.0's absolute `1e-6` ridge instead of variance-relative `ridge_factor=1e-6` |
   | 2.1.0 | `ftrl` | `standardize=False`, `l2=1.0` | 2.1.0's unstandardized features and `l2=1.0` defaults (2.2.0 defaults to `standardize=True`, `l2=0.0`) |
   | 2.1.0 | `sgd` with finite decay (`half_life` or `lam < 1`) | `schedule="constant"`, `learning_rate=0.01` | 2.1.0's constant step rate instead of decay-matched `inv_scaling` (`learning_rate=1.0`, `power=1.0`) |
   | 2.1.0 | `krls` (non-linear kernels) | `gamma=1 / len(features)` (such as `gamma=1.0` for 1 feature) | 2.1.0's raw-unit `1 / k` kernel scale instead of per-feature standardized coordinates (`scale_precision=0.25`) |
   | 2.1.0 | `gmm` | `reg_covar=1e-6` | 2.1.0's absolute covariance floor instead of variance-relative `reg_covar="scale"` |
   | 2.1.0 | `bandit` (`policy="linucb"`) | `alpha=1.0` | 2.1.0's fixed exploration multiplier instead of `alpha="auto"` (standardized context prior and `sigma_hat`-scaled width have no opt-out on new specs; saved 2.1.0 states pin `"absolute"`) |
   | 2.1.0 | `half_space_trees` | explicit `limits={f: (0.0, 1.0) for f in features}` | 2.1.0's fixed `[0.0, 1.0]` bounds instead of bounds learned from the first tumbling window |
   | 2.1.0 | `bocpd` (with `mean_prior` omitted) | `prior_level="fixed"`, `mean_precision_prior=1.0` | 2.1.0's shared warm-up prior mean instead of birth-level priors (`prior_level="birth"`, `mean_precision_prior=0.01`) |
   | 2.1.0 | `hoeffding_tree_classifier` (`merit_preprune=True`) | `split_test="hoeffding"` | 2.1.0's Hoeffding-only null test instead of `"class_means"` ANOVA (saved pre-schema-74 states pin all four 2.1.0 split rules together) |
   | 2.1.0 | `hoeffding_tree_regressor` | `radius=0.25` | 2.1.0's fixed `0.25` observer bucket width instead of adaptive `(8 / max_slots) * sd_f` (`model_selector_decay` was also renamed `leaf_selector_decay`) |
   | 2.1.0 | `ew_cov`, `ew_class` (with shrinkage) | `shrinkage_target="identity"` | 2.1.0's shrinkage toward $`\mu I`$ instead of variance-preserving `"diagonal"` ($`\mathop{\mathrm{diag}}\nolimits(S)`$) |
   | 2.1.0 | `dependence` | `measures=["mi"]` | 2.1.0's plug-in mutual information instead of Miller-Madow bias-corrected `["mi_mm"]` |
   | 2.1.0 | declared horizon (`horizon_rows`, `horizon_span`, or `embargo`) | `hac_kernel="bartlett"` | 2.1.0's Bartlett window instead of `"truncated"` (floored by Bartlett) |
   | 2.1.0 | `ewridge`, `ar`, `vector_ar`, `hawkes` | `error_inflation_form="in_sample"` | 2.1.0's in-sample leverage noise gate instead of the out-of-sample `"bound"` gate |
   | 2.1.0 | grid selection and averaging (`emit_selected`, `emit_averaged`) | `selection_half_life="own"`, `average_eta=1.0` | 2.1.0's per-slot scoring memory and fixed `average_eta=1.0` instead of geometric-mean memory and `average_eta="auto"` |
   | 2.1.0 | `emit_drift=True` (Page-Hinkley, CUSUM, KSWIN) | Page-Hinkley: `drift_threshold=20.0, drift_options={"cap": float("inf")}`; CUSUM: `drift_threshold=5.0, drift_options={"autocorr_adjust": False}`; KSWIN: `drift_options={"alpha": 0.005, "window_rows": 100, "stat_size": 30}` | 2.1.0's drift thresholds and windows instead of capped Page-Hinkley (`8.0`, `cap=4.0`), AR(1)-adjusted Siegmund CUSUM (`~8.05`), and KSWIN (`alpha=1e-4`, `min_effect_size=0.32` -> `window_rows=291`, `stat_size=97`) |
   | 2.1.0 | `rcov` (automatic-bandwidth `kind="kernel"`) | `iv_floor=1.0` | 2.1.0's raw `iv_sparse` denominator instead of the 2-step Parzen-kernel IV pilot |
   | 2.1.0 | `rp.ops.ewm_quantile` | `center=0.0` | 2.1.0's zero-centered log-bucketing instead of shift-equivariant `center="first"` |
   | 2.1.0 | `rp.eval.diebold_mariano`, `clark_west`, `giacomini_white`, `rheon.corr.nearest` | `reference="normal"` (DM/CW when `lags > 0`); `lags=0` (GW when `horizon > 1`); `max_iter=100` (`nearest` for $k > 25$) | 2.1.0's normal p-value reference, zero GW default lag, and fixed 100-iteration correlation-repair cap |
   | 2.0.0 | `bocpd` with numeric `hazard` (or no clock) | `hazard_rows=...` | 2.0.0's row-count reading of `hazard` (in 2.1.0, `hazard` became a clock span) |
   | 2.0.0 | `marginal` with bins | `bin_warm_rows=1000` | 2.0.0's fixed 1,000-row bin warm-up (in 2.1.0, default became `ceil(125 · bins² / 32)`, capped by `bin_budget`) |
   | 1.4.0 | `huber`, `quantile`, and `sgd(loss="huber")` | `refit_budget=256 * (features + 26) / (features + 20)` in MiB (`refit_budget=256` under `huber_scale="rms"`) | 1.4.0's set of groups that refit under its 256 MiB default (see the refit-budget note after step 3) |
   | 1.4.0 | `corrchange(kind="window")` | `permute_every_rows=50` | 1.4.0's permutation cadence (every 50 rows instead of every `window_rows`; last bits still shift due to block merging) |
   | 1.3.0 and earlier | `huber` | `huber_refit_rows=0` | pre-refit one-pass fit with fixed-bucket MAD scale ([How a stream keeps a median](../explanation/robust-scale.md#how-a-stream-keeps-a-median)) |
   | 1.3.0 and earlier | `quantile` | `quantile_refit_rows=0` | pre-refit one-pass fit |
   | 1.3.0 and earlier | `marginal(bin_stat="huber")` | `bin_refit_rows=0` | pre-refit Huber bins |
   | 1.3.0 and earlier | `hmm` | `warm_rows=50` | 1.3.0's 50-row warm-up buffer (increased to 1,000 in 1.4.0) |
   | 1.2.0 and earlier | `huber` | `huber_scale="rms"`, `huber_refit_rows=0` | pre-MAD root-mean-square residual scale with no refit |
   | 0.13.0 | `ew_cov` | `bias=True` | uncorrected variances before default Kish `n/(n-1)` correction (`bias=False`) |
   | 0.13.0 | any spec with `window_size` | `closed="both"` | exact old [hard window](../GLOSSARY.md#fitting-a-model) edge keeping rows exactly `window_size` old |
   | 0.13.0 | any clocked spec with `emit_drift` | `drift_threshold=20.0` (numeric clock) or `"20s"` (temporal clock) | 0.13.0's old drift threshold (temporal clocks previously interpreted it in seconds) |

   Several 2.2.0 fixes have no opt-out parameter on newly built specs. These include `bandit`'s standardized prior and `sigma_hat`-scaled width, `kalman`'s multiplicative discount `coef_half_life`, `cusum_sq`'s chi-square transform, `realized`'s $NW / PW$ bipower scaling, `corrchange(kind="sequential")`'s pooled variance, and `ftrl`'s aged prior and unpenalized intercept. Pin `rheon>=2.1,<2.2` to reproduce 2.1.0 outputs on new runs for those models. Likewise, several 2.1.0 semantic changes have no compatibility flag — including `deco`'s `rho`, `corrchange`'s `monitor` and `sequential` statistics, zero-weight query rows, `hmm` covariance forgetting, and `withheld_reason` becoming `Categorical`. Pin `rheon>=2.0,<2.1` to keep 2.0.0 outputs ([Meanings changed in 2.1.0](../VERSIONS.md#meanings-changed-in-210)).

3. **Run the spec normally.** No other pipeline code needs to change.

**Saved states automatically pin the defaults they were created under (schema 75).** Starting in 2.2.0, `ModelBank.save` writes every resolved default into the saved spec so future default changes affect only new banks. Loading a state saved by 1.0.0 through 2.1.0 (schemas 61–72) automatically pins 2.1.0's defaults, including settings with no keyword on new specs (`bandit`'s `"absolute"` scale and `hoeffding_tree_classifier`'s 2.1.0 split rules). If your caller spec omits a setting whose current default differs from the file's pinned value, `ModelBank.load` continues with the file's pinned value and notes the difference.

A file saved by 2.4.0 or earlier also keeps its start and its tube. Its `sgd` models under `loss="quantile"` and `loss="epsilon_insensitive"` go on at `start_outlier_threshold=float("inf")`, where a group starts at the mean of its first rows. Its `pa` models, and `sgd` under `loss="epsilon_insensitive"`, go on at `eps_outlier_threshold=float("inf")`, where no far target is held. Groups it first meets after the load do the same. If such an `sgd` has `outlier_threshold` set, it goes on judging features alone. To get the new behavior, fit a new bank.

**Each parameter reverts only one release's change, and subsequent fixes can still move outputs.** For instance, under `huber_scale="rms"` with default `min_weight` and unit weights, `huber_refit_rows=0` reproduced 1.3.0 to the bit on the test stream, whereas custom weights or `min_weight` still differ on early rows. Likewise, `sgd(loss="huber")` cannot reproduce releases before 1.4.0 because `sgd`'s step rule changed independently. Passing `huber_refit_rows=0` yields the current one-pass step rule.

**Matching 1.4.0's `refit_budget` restores which groups refit rather than every intermediate number.** The default `refit_budget` rose from `256` to `320` MiB in 1.5.0 because each buffered MAD row added 48 bytes. At `5` features and `500` rows, `320` MiB refits `2,706` single-target groups compared with `2,684` under 1.4.0's `256` MiB ([Defaults changed in a minor release](../VERSIONS.md#defaults-changed-in-a-minor-release)). For any custom 1.4.0 budget $B$, pass $B \cdot (\text{features} + 26) / (\text{features} + 20)$. Pre-refit rows still use the current scale estimator.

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
2. **Run the original spec in that environment** (omitting keywords introduced in newer releases) and write `huber-1.2.0.parquet`. Save this script as `fit_old.py`. When targeting a pre-2.0 release such as 1.2.0, replace `from rheon import polars as rp` with `import polars_online as rp` and `.rheon` with `.online`:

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
| material prediction gap despite passing compatibility settings | a 2.1.0 or 2.2.0 semantic change or numerical bug fix has no opt-out parameter | check [Meanings changed in 2.1.0](../VERSIONS.md#meanings-changed-in-210) or the [CHANGELOG](../../CHANGELOG.md) and pin the target minor release (`rheon>=2.1,<2.2` or `rheon>=2.0,<2.1`) |
| error refusing a saved state from 0.13.0 or earlier | pre-1.0 binary state files are not loadable in current releases | refit from raw input rows using the compatibility settings in [Give the setting that undoes a change](#give-the-setting-that-undoes-a-change) |
| a different group loses its refit under `refit_budget` | buffered MAD row size grew in 1.5.0 | rescale `refit_budget` using `B · (features + 26) / (features + 20)` or compare readiness warnings |

To continue learning from a state already saved by release 1.0.0 or later without refitting from raw rows, load the saved state directly as in [Resume from a saved state](resume-from-a-saved-state.md).

## Next steps

Extend this workflow with these related guides and references:

- [Version compatibility and release changes](../VERSIONS.md) — complete catalog of changed defaults and semantic changes without opt-out flags.
- [CHANGELOG](../../CHANGELOG.md) — release-by-release record of numerical fixes and restoration settings.
- [Resume from a saved state](resume-from-a-saved-state.md) — continue learning directly from states saved by 1.0.0 or later.
- [How a stream keeps a median](../explanation/robust-scale.md#how-a-stream-keeps-a-median) — background on the MAD scale and refit buffer changes in `huber` and `marginal`.
