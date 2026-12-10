<!-- kind: reference -->
# Versions and the Polars pin

Reference for pinning rheon in project requirements, upgrading across releases, migrating from 1.x `polars-online`, and matching supported Polars, NumPy, and CPU versions.

Two versions govern every install: rheon's own version declares API and numeric stability, while the `polars` extra declares `polars>=1.37.0,<3` — a range tested by this project rather than promised by Polars.

| section | what it covers |
|---|---|
| [The 2.0 rename](#the-20-rename) | migrating from `polars-online` 1.x to `rheon`, removed 1.x aliases, thin forwarder package, states, pickles, and environment variables |
| [This package's own versioning](#this-packages-own-versioning) | pinning rules, API stability surfaces, semantic versioning policy, 2.1.0 semantic changes, minor-release default changes, renamed symbols, and state-file compatibility |
| [The Polars range](#the-polars-range) | pinned Rust `polars`, `pyo3-polars`, and `pyo3` versions, why the floor is `1.37.0`, and tested py-polars versions |
| [NumPy](#numpy) | optional `numpy>=1.26` dependency and release testing legs |
| [What the x86-64 wheels need](#what-the-x86-64-wheels-need) | AVX2/FMA requirements for default wheels, `rheon-compat` for baseline CPUs, and import-time CPU checks |

## The 2.0 rename

**Starting in 2.0.0, the package is named `rheon` and its Polars interface lives in `rheon.polars`.** Every model keeps the exact parameters, defaults, output fields, and state files from 1.6.0, producing bit-for-bit identical numbers under the new names. To migrate a 1.x program to 2.0, update your install requirement, imports, and the symbols in [Names the rename changed](#names-the-rename-changed). Replace any deprecated names that 1.6.0 warned about, because 2.0 refuses them outright.

### Names the rename changed

**Every identifier carrying the old package name now carries `rheon`.** Spec builders, keywords, output fields, TOML keys, and command-line flags all keep their existing names:

| in 1.x | in 2.0 |
|---|---|
| `pip install polars-online` | `pip install "rheon[polars]"` (Polars is now an extra, so bare `pip install rheon` does not install Polars) |
| `pip install polars-online-compat`, the build for every x86-64 CPU | `pip install "rheon-compat[polars]"` ([What the x86-64 wheels need](#what-the-x86-64-wheels-need)) |
| the `numpy` extra, `polars-online[numpy]` | `rheon[numpy]`, as in `pip install "rheon[polars,numpy]"` |
| `import polars_online as po` | `from rheon import polars as rp`, which exposes every public name |
| `po.ModelBank`, `po.fit_predict`, `po.ewm_mean`, `po.stream` and every other name | `rp.ModelBank`, `rp.fit_predict`, `rp.ewm_mean`, `rp.stream` and the rest |
| the frame namespace `.online`, as `lf.online.fit_predict` | `.rheon`, as `lf.rheon.fit_predict` (registered on importing `rheon.polars`) |
| `PolarsOnlineWarning` and `PolarsOnlineDeprecationWarning` | `rheon.RheonWarning` and `rheon.RheonDeprecationWarning` |
| `POLARS_ONLINE_MAX_THREADS`, `POLARS_ONLINE_TIMING`, `POLARS_ONLINE_WARN_UNSTABLE` and `POLARS_ONLINE_SKIP_CPU_CHECK` | `RHEON_MAX_THREADS`, `RHEON_TIMING`, `RHEON_WARN_UNSTABLE` and `RHEON_SKIP_CPU_CHECK` ([Environment variables across the rename](#environment-variables-across-the-rename)) |
| the command `polars-online` | the command `rheon` |
| `po.gbdt`, the unstable training inputs for XGBoost and LightGBM | no public module: it was an internal helper rather than a stable interface, so 2.0 keeps it private where it can evolve without a major release |

The repository lives at [github.com/rheon-dev/rheon](https://github.com/rheon-dev/rheon), and the API reference at [rheon-dev.github.io/rheon](https://rheon-dev.github.io/rheon/).

**Polars-free APIs live in `rheon` itself, so `import rheon` works without Polars installed.** That top-level namespace includes `rheon.spec`, `rheon.target`, error classes, `RheonWarning`, `RheonDeprecationWarning`, `ReadinessWarning`, `UnstableWarning`, `rheon.gram`, `rheon.corr`, `rheon.schema_version()`, `rheon.native_version()`, and `rheon.thread_pool_size()`. `rheon.polars` re-exports every one of them, making `rp.spec` and `rheon.spec` the same module. Without Polars installed, `from rheon import polars` raises an `ImportError` pointing to `rheon[polars]`.

**`rp.ColumnNotFoundError`, `rp.OutputColumnNotFoundError`, and `rp.UnstableWarning` retain Polars base classes as in 1.x.** Each subclasses the Polars-free `rheon` class of the same name, so `except rheon.ColumnNotFoundError` catches both. Once `rheon.polars` is imported, the library raises the `rp.` subclasses, so `except pl.exceptions.ColumnNotFoundError` continues catching what it caught in 1.x.

### What 2.0 removes

**Version 2.0 refuses every deprecated alias that 1.x accepted with a warning.** In 1.x, parameters, keywords, values, functions, and call forms renamed on or after 2026-10-11 still worked while issuing `PolarsOnlineDeprecationWarning`. In 2.0, every old spelling fails with an error naming its current replacement ([How an old name is refused](#how-an-old-name-is-refused)). Code that runs cleanly on 1.6.0 needs no changes here. To find deprecated calls upfront, run your test suite on 1.6.0 with `warnings.simplefilter("error", po.PolarsOnlineDeprecationWarning)`:

| what 1.x still read | what 2.0 takes |
|---|---|
| model keywords and string values renamed on 2026-10-11, such as `kmeans`' `k` and `"kmeanspp"` | the names in [Names that changed](#names-that-changed), such as `n_clusters` and `"k-means++"` |
| `po.rewm_mean`, `po.rewm_sum` and `po.rewm_rate` | `rp.ops.ewm_mean(..., reverse=True)` and the rest |
| `ModelBank.to_json` and `save_json`; `save(path=)` and `load(path=)` | `write_json(file=None)`; `save(file=)` and `load(source=)` |
| calls `bank.rows_fed()` and `bank.output_fields()` | properties `bank.rows_fed` and `bank.output_fields` |
| `closed_groups` and `chunk_size` passed positionally to `fit` and `fit_predict_batches` | the same arguments passed by keyword |
| `po.eval`'s `spec_name` and `spec_names`; `po.corr.matrix` | `spec` and `specs`; `rheon.gram.correlation` |
| `po.gram.subset(cols=)`, `max_steps` in `lars_path` and `lars_paths`, and `cross_centred` in `po.gram.from_row` | `rheon.gram.subset(columns=)`, `max_iter` and `cross_centered` |

**Two ignored 1.x arguments are now refused.** Passing a numeric or duration `session_gap` to `with_windows` fails because windows always end at session boundaries and never span gaps. Passing `theta` alongside `preavg_rows` in `rp.spec.rcov` fails across the builder, spec dicts, and TOML configs. Existing window states saved with a numeric `session_gap` still load when `session_gap` is omitted.

**`rheon.WrongTypeError`, `rheon.RefusedValueError`, and `rheon.OutputColumnNotFoundError` each inherit from one standard base class.** They subclass `TypeError`, `ValueError`, and `ColumnNotFoundError` respectively — dropping their extra `ValueError`, `TypeError`, and `KeyError` bases. Catch the class matching the error.

### Code that still imports polars_online

**`polars-online` 2.0.0 is a thin compatibility shim forwarding imports to `rheon`.** It contains no models of its own and depends on `rheon[polars]>=2.0.0,<3`. Running `import polars_online` returns `rheon.polars` with one `DeprecationWarning` per process, first use of `.online` emits one more, and 1.x pickles load ([States and pickles across the rename](#states-and-pickles-across-the-rename)).

The shim does not run arbitrary 1.x code unchanged. Because warning classes were renamed without old aliases, `po.PolarsOnlineWarning` and `po.PolarsOnlineDeprecationWarning` fail on attribute lookup (run the deprecation filter check under 1.6.0). Every call routes directly to `rheon`, so names removed in 2.0 are refused through the shim. `polars-online-compat` 2.0.0 forwards to `rheon-compat` identically. Use the shim temporarily during migration, then switch to `rheon` and uninstall it. Requirements pinned to `polars-online~=1.0` stay on 1.x and never install the shim.

**Upgrading `rheon` from 1.5.0 to 2.0.0 via `pip install -U rheon` removes the 1.5.0 forwarder behavior.** `rheon` 1.5.0 was an early forwarder pinning `polars-online` 1.5.0 under `import rheon.polars as po`, `.online`, `PolarsOnlineWarning`, and `PolarsOnlineDeprecationWarning`. Starting in 2.0.0, `rheon` ships the models directly. Update imports to `from rheon import polars as rp` (keeping `rheon.polars`) and change `po.` to `rp.`, `.online` to `.rheon` (`lf.rheon.fit_predict`), and the warning classes to `rheon.RheonWarning` and `rheon.RheonDeprecationWarning`. Install `"rheon[polars]"` for the Polars extra, or pin `rheon==1.5.0` to stay on the forwarder.

### States and pickles across the rename

**State files saved by 1.x load in 2.0 and continue identically to 1.6.0.** Because the file format and schema version did not change, `rp.ModelBank.load` reads a 1.6.0 state and resumes it bit for bit. Window states from `with_windows(save_state=...)` load into `lf.rheon.with_windows(load_state=...)` identically. Older 1.x states saved before 1.6.0 that continue within a documented tolerance are listed in [State files across releases](#state-files-across-releases).

**Pickles written by 1.x load in 2.0 only when `polars-online` 2.0.0 is installed.** Pickles record class import paths, and 1.x banks reference `polars_online._bank.ModelBank`. The thin shim maps `polars_online._bank` to `rheon.polars._bank` and `polars_online._polars_online` to `rheon._rheon` so unpickling produces a live `rheon` bank. Without the shim, unpickling raises `ModuleNotFoundError`. To migrate without installing the shim, load each pickle in 1.x, write it via `bank.save(...)`, and load the state file in 2.0 with `rp.ModelBank.load`. Pickles created under 2.0 store identical state under `rheon`'s import path.

### Environment variables across the rename

**Every environment variable checks its `RHEON_` name before falling back to `POLARS_ONLINE_` when the new name is unset.** An empty string counts as set. When both are set, the `RHEON_` variable wins silently. All 2.x releases read the old names, and the next major release removes the fallback.

**In Python, each legacy variable read emits one `rheon.RheonDeprecationWarning` per process during `import rheon`.** For `POLARS_ONLINE_MAX_THREADS`:

```text
rheon: the environment variable POLARS_ONLINE_MAX_THREADS was renamed RHEON_MAX_THREADS. The old name is read for now, and will not be read from the next major release. Set RHEON_MAX_THREADS instead.
```

**The command line writes one warning per legacy variable to standard error at startup.** For `POLARS_ONLINE_TIMING`:

```text
rheon: warning: POLARS_ONLINE_TIMING was renamed RHEON_TIMING, and the old name is read for now. Set RHEON_TIMING instead.
```

## This package's own versioning

**Version 1.0 begins rheon's stable API commitment under semantic versioning.** Minor releases add capabilities and may introduce aliases while keeping old names working. Only major releases remove stable APIs or change defaults and semantics — apart from a few documented minor-release default changes that provide settings to restore prior behavior. See [CHANGELOG.md](../CHANGELOG.md) for every release's detailed notes.

### Pinning the version

**Pin the major version (`rheon~=2.0` or `rheon>=2,<3`) to stay compatible across 2.x releases.** Minor releases add models, parameters, outputs, and functions without breaking stable APIs. Because minor releases can fix incorrect numbers or alter floating-point rounding order (each change declared with its measured magnitude), pin the minor version if exact numeric outputs must stay frozen. Note that 2.1.0 changed the semantics of several 2.0.0 outputs ([Meanings changed in 2.1.0](#meanings-changed-in-210)). Pin the current minor with `rheon~=2.1.0` to take patch fixes while blocking the next minor release. See [Reproduce an earlier version's fit](how-to/reproduce-an-earlier-versions-fit.md) for restoring previous release numbers via parameters.

**Code written for 0.x requires the migrations listed under *Changed (breaking)* in the CHANGELOG before running on 1.0+.** Version 1.0 standardized 0.x names across models. Spec keywords renamed on or before 2026-10-07 fail with an error naming the current parameter ([spec](GLOSSARY.md#the-model-bank-and-what-it-reads)). Names standardized on 2026-10-11 warned through 1.x and fail identically in 2.0 ([Names that changed](#names-that-changed)).

### What is stable

**Stable items belong to rheon's public API and break only in a new major release.** `tests/test_api_surface.py` compares the stable parts with a snapshot (`tests/api_surface.txt`) so any change appears as a diff in review. A dedicated test guards the command line's [exit status](RUNNER.md#exit-status). Unstable interfaces may change in any minor release:

| | what it covers |
|---|---|
| **stable** | everything in `rheon.__all__` and `rheon.polars.__all__`; all `rheon.spec` builders, their keywords, and defaults; helper functions in `rp.eval`, `rheon.gram`, `rp.ops`, and `rp.stream`; the `.rheon` namespace; the [output field names](how-to/find-an-output-field.md); column names and dtypes of frames returned by a bank, `rheon.spec`, and closed-groups tables; accepted string literals for parameters; TOML config keys and the compact list-tree encoding of formula targets; command-line flags, exit status, and written files; environment variables; and public items of the `rheon-bank` Rust crate (consumed via git release tag). Its plain-column API names no Polars or Arrow types, while its `arrow` module re-exports `polars-arrow` types at rheon's exact pinned Rust Polars version and updates whenever that pin moves |
| **unstable** | Arrow export (`fit_predict_arrow`, `predict_arrow`, `ArrowStruct`) plus `rp.sim` and `rheon.corr`. Each declares instability in its docstring and emits `UnstableWarning` when `RHEON_WARN_UNSTABLE=1` is set |
| **not stable** | underscore-prefixed names, apart from `_online_role` and `_online_role_weight` added by `rp.stream.embargo` (which are stable); internal workspace crates (`rheon-core`, `rheon-polars`, `rheon-cli`, `rheon-py`), accessed only via `rheon-bank` or Python; numeric variations within the `1e-12` cross-platform reference tolerance; and human-formatted command-line text (summaries, readiness warnings, errors) or `RHEON_TIMING=1` lines |

**Unstable modules stay unstable while their boundaries are still evolving.** Arrow export accepts Polars inputs only and lacks a matching Arrow import path. `rp.sim` and `rheon.corr` operate independently of bank outputs (unlike `rp.eval` and `rheon.gram`), and `rp.sim` depends on NumPy's `Generator`, which does not promise cross-version bit streams. By contrast, a formula target's compact list tree is rheon's own representation, decoupled from Polars' internal expression serialization. It therefore stays stable across releases in TOML configs, Python spec dicts, and saved states.

### What the API is

**Four API surfaces beyond `rheon.__all__` and `rheon.polars.__all__` can break pipelines even when imports succeed.** All four are stable and guarded by the API snapshot:

| surface | what is API | how a change would break you |
|---|---|---|
| output field names, the largest surface | every field read from a spec's output column (`out["m"].struct.field("pred_y")`), such as `pred_y__r0.000001@h100`, `resid_y__r0.5@h100`, `abs_resid_q0.95_y0`, and `weight_sum@h500` — formed from ridge values, half-life suffixes, feature-set labels, quantile levels, and target names | renaming a suffix or formatting a float differently triggers `StructFieldNotFoundError` at runtime |
| the spec constructors | all forty-seven `rheon.spec` builders, every keyword name, and every default (all parameters are keyword-only, so argument order is not API) | passing a renamed keyword fails with an error naming the current spelling ([How an old name is refused](#how-an-old-name-is-refused)) |
| defaults | every default value, whether assigned in Python builders or resolved in Rust from `None` | silent numeric drift without any error, worse than a loud failure |
| state files and the TOML config | state file layout and schema version, plus every key in run configs, specs, and model sections | previously valid state files or configs are refused |

**Every state file embeds a schema version that governs load compatibility.** `rheon.schema_version()` returns the current bank schema version, which increments on every layout change, and any file older than the supported minimum is refused. Window-run states, `rp.stream.refresh_time` states, and pipeline checkpoints store their own version and kind in the file header and follow the same forward-compatibility rules.

### What each kind of release may change

**Semantic or default changes belong in major releases, whereas fixes to incorrect numbers ship in minor releases.** A number is incorrect when it violates the model's documented update equations:

| a change | the release it needs |
|---|---|
| a fix that moves no number | patch |
| a fix to numbers that were wrong | minor, declared in the CHANGELOG with the difference `scripts/compare_release.py` measures from the last release |
| a change of arithmetic order or kernel that moves last bits within rounding | minor, declared in the CHANGELOG with its measured size |
| a new model, parameter, output or function | minor |
| a stable name renamed | major: the old name is refused, naming the new one ([How an old name is refused](#how-an-old-name-is-refused)) |
| a default or a meaning changed, or a stable name removed | major |
| a change to an unstable part | minor, declared in the CHANGELOG |

### Meanings changed in 2.1.0

**Release 2.1.0 changed the semantics of seven 2.0.0 behaviors — changes that normally require a major release under [What each kind of release may change](#what-each-kind-of-release-may-change).** The maintainer elected to ship them in 2.1.0 and listed each with its numeric impact under *Changed* in the CHANGELOG. Only `bocpd`'s `hazard` has a parameter that restores 2.0.0 behavior. To keep 2.0.0 behavior for the remaining items, pin `rheon>=2.0,<2.1`:

| feature | what changed | to read it as 2.0.0 did |
|---|---|---|
| `deco`'s `rho` | ratio of weighted means of per-row off-diagonal products and mean squares, replacing the weighted mean of per-row ratios | no setting |
| `corrchange`'s `monitor` and `sequential` | replaced statistics with a linear CUSUM against a grid-corrected critical value and a Fisher `z` detector | no setting |
| numeric `hazard` in `bocpd` (unclocked or numeric clock) | interpreted in clock units like every other clock parameter, instead of row counts | pass `hazard_rows` |
| a row of weight 0 | treated uniformly as a query across all models: predicted, never learned, and excluded from every clock | no setting |
| `hmm` under `"full"` and `"diag"` when learning | shrinks each state's covariance toward a prior instead of decaying a fixed ridge with the state's data | no setting |
| `withheld_reason` | typed as `Categorical` with one shared reason list instead of per-spec `Enum` types | no setting; string values are unchanged |
| `emit_specification` or `emit_tails` on `ftrl`, or on `sgd` with `loss="logistic"` or `"poisson"` | refused with an error naming the switch, because mean-dependent residual variance caused rejection on every row | no setting; omit the switch |

**Caps added in 2.1.0 to existing 2.0.0 features warn at their default value and refuse only when configured explicitly.** Existing 2.0.0 calls therefore keep running apart from the refused diagnostic switches above. Caps that refuse at their default wait for the next major release.

### Defaults changed in a minor release

**Eight defaults changed across minor releases by maintainer decision, departing from [What each kind of release may change](#what-each-kind-of-release-may-change).** Each entry appears in the CHANGELOG with its measured numeric impact and provides a parameter to restore prior behavior:

| parameter | release | old default | new default | to set the old default |
|---|---|---|---|---|
| `huber_scale` | 1.3.0 | `"rms"` | `"mad"` | `huber_scale="rms"` |
| `huber_refit_rows` | 1.4.0 | off | 500 | `huber_refit_rows=0` |
| `quantile_refit_rows` | 1.4.0 | off | 500 | `quantile_refit_rows=0` |
| `bin_refit_rows` | 1.4.0 | off | `max(500, 30 · bins)` | `bin_refit_rows=0` |
| `hmm`'s `warm_rows` | 1.4.0 | 50 | 1,000 | `warm_rows=50` |
| `refit_budget` | 1.5.0 | 256 MiB | 320 MiB | `refit_budget=256` |
| `corrchange(kind="window")`'s `permute_every_rows` | 1.5.0 | 50 | `window_rows` | `permute_every_rows=50` |
| `marginal`'s `bin_warm_rows` | 2.1.0 | 1,000 | `ceil(125 · bins² / 32)`, at least `bins`, capped to `bin_budget` capacity (1,000 at 16 bins) | `bin_warm_rows=1000` |

**`huber_scale` moved from `"rms"` to `"mad"` in 1.3.0.** Huber loss caps each row's pull at `huber_delta` times this scale in `huber` and `sgd(loss="huber")`. One extreme outlier inflates `"rms"`, widening the threshold and pulling fits toward ordinary least squares. By contrast, `"mad"` shifts only by the outlier's weight regardless of residual magnitude ([`huber`](models/regression.md#huber--robust-regression) compares measured slopes). Passing `huber_scale="rms"` restores 1.2.0 outputs bit for bit, and states saved under `"rms"` continue under `"rms"`.

**`huber_refit_rows` turned on at 500 in 1.4.0.** Single-pass Huber weights each row from the prior fit, so early outliers can permanently capture fits without decay in `huber` and `sgd(loss="huber")`. The one-time refit solves each target's first 500 learned rows to convergence (`max(500, 10 × features)` up to 100 features, off above 100) and rebuilds the scale from those residuals. With one-sided outliers on an eighth of 20,000 rows, 13 of 40 `huber` streams stayed > 0.05 from statsmodels without refitting, versus 0 with refitting (MODELS.md lists full measurements). Setting `huber_refit_rows=0` disables refitting and uses 1.3.0's fixed MAD sketch buckets. Pre-1.4.0 states load with refitting off and resume bit for bit, while newly appearing groups or drift-reset groups refit under the default.

**`quantile_refit_rows` turned on at 500 in 1.4.0.** Without decay, single-pass `quantile` kept warm-up rows fitted as least squares at full weight. Three extreme early targets left the worst of 50 streams 0.22 away from statsmodels' `QuantReg` after 8,000 rows, versus 0.0053 with refitting. Setting `quantile_refit_rows=0` turns it off, and pre-1.4.0 states load with it off.

**`bin_refit_rows` turned on for `marginal(bin_stat="huber")` in 1.4.0.** Early spikes capture bin locations permanently when decay is off. Testing ran 50 undecayed streams on 16 bins with ~20-scale spikes over 2,000 rows. Against statsmodels' M-location, worst-case error fell from 1.3 (at 12% spikes) and 3.5 target scales (at 20%) to 0.015 and 0.14 with refitting. Passing `bin_refit_rows=0` disables it, and states from 1.0 through 1.3 load with refitting off and continue exactly.

**`hmm`'s `warm_rows` increased from 50 to 1,000 in 1.4.0 (or `n_components` if larger).** Fifty rows typically span only one or two regimes, starving initial state seeding. Across 50 seeds on three ~50-row regimes, worst-case true-state accuracy jumped from 0.46 at 50 rows to 0.95 at 1,000 rows. Passing `warm_rows=50` restores the old count, and already-seeded groups in saved states are unaffected.

**`refit_budget` increased from 256 MiB to 320 MiB in 1.5.0.** This budget caps total memory reserved across all groups' refit buffers. Once full, additional groups fall back to single-pass fitting. Release 1.5.0 added 48 bytes per buffered row (8 bytes for the one-pass residual and 40 bytes for an ordered tree maintaining exact medians during warm-up). At 5 features and 500 rows, per-target reservation grew from 100 KB to 124 KB, dropping 256 MiB capacity from 2,684 targets to 2,164. Increasing the default to 320 MiB accommodates 2,706 targets (at most 64 MiB extra peak memory when bound). Passing `refit_budget=256` restores the old cap. Saved states resume under the new cap: skipped groups stay skipped, buffered groups continue bit for bit, and newly seen groups reserve up to 320 MiB.

**`corrchange(kind="window")`'s `permute_every_rows` changed from 50 to `window_rows` in 1.5.0.** Without a fixed `crit`, each redraw shuffles both windows' pooled rows across `n_perm` draws at work `n_perm · window_rows · k²` for `k` features. Redrawing every 50 rows grew slower with window length, whereas redrawing every `window_rows` rows holds per-row work at `n_perm · k²` regardless of window size and refreshes thresholds once windows become disjoint. Empirical false-positive rates stayed near `alpha` (4.8% to 5.2% at alpha 0.05 and 200 draws across windows of 50 to 400 rows). Passing `permute_every_rows=50` restores the old schedule. Saved states preserve their saved cadence for existing groups while newly seen groups use `window_rows`.

**`marginal`'s `bin_warm_rows` scaled with `bins` in 2.1.0.** Quantile bin edges at probability `q` estimated from `n` rows carry rank error `sqrt(q (1 - q) / n)`, peaking at the median. Holding every edge within a quarter bin requires `ceil(125 · bins² / 32)` rows. That equals 1,000 at the default 16 bins, drops to 63 rows at 4 bins, and rises to 16,000 rows at 64 bins (where 1,000 rows left the median edge half a bin off). If `bin_budget` cannot fit that count, the bank caps it with a warning. Passing `bin_warm_rows=1000` restores the fixed count.

### How an old name is refused

**Version 2.0 refuses all deprecated aliases with errors naming their current spelling.** Every renamed parameter, function, keyword, or call form that emitted `PolarsOnlineDeprecationWarning` in 1.x fails in 2.0. Output fields and frame columns renamed at 1.0.0 were never aliased, and spec parameters renamed through 2026-10-07 were refused already.

Old spec-builder keywords, spec-dict keys, TOML keys, and string parameter values fail consistently. Builders and functions raise `TypeError`, while spec dicts, TOML configs, and string values raise `ValueError`. For example, `kmeans(k=3)` reports `k was renamed n_clusters`, and `init="kmeanspp"` reports `the old name of "k-means++"`. Valid names on other models (such as `ewridge` with a feature named `k`) stay unaffected, and unrecognized names raise standard unknown-name errors.

**Seven root-level window operator exports remain deprecated aliases in `rheon.polars`.** Window operators live under `rheon.polars.ops`. Root aliases `rp.ewm_mean`, `rp.ewm_quantile`, `rp.ewm_rate`, `rp.ewm_std`, `rp.ewm_sum`, `rp.ewm_var`, and `rp.increment` still return identical expressions while emitting `RheonDeprecationWarning` pointing to `rp.ops`. The next major release removes them.

### Names that changed

**Every symbol renamed or removed since 0.x maps to one current spelling or replacement.** Older notes and CHANGELOG sections use the names of their release era, written below with `po.` for 1.x and `rp.` (`rheon.polars`) or `rheon.` for 2.x. Major renames occurred on 2026-10-02 (aligning parameters and outputs with Polars), 2026-10-11 (aligning clustering, mixture, and changepoint parameters with scikit-learn), and 1.0.0 (unifying output-field and column grammar), alongside four API removals. In 2.0, passing any renamed parameter or alias fails with an error naming its current replacement ([How an old name is refused](#how-an-old-name-is-refused)):

| a dated section or record says | the name now | changed in |
|---|---|---|
| `halflife`, alone or inside a name: `long_halflife`, `coef_halflife`, `revert_halflife`, `select_halflife`, `level_halflife`, `trend_halflife` | `half_life`, and so `long_half_life` and the rest | 2026-10-02 |
| `max_dclock` | `gap_cap` | 2026-10-02 |
| `label_delay` | `embargo` | 2026-10-02 |
| a model's `window`, its hard cutoff; `po.eval.rolling_metrics`, its `window` and then its `window_size` | `window_size`; `rp.eval.window_metrics` and `every`: its windows do not overlap, as Polars' `group_by_dynamic(every=)` | 2026-10-02, then 2026-10-07 |
| `min_periods` | `min_weight` | 2026-10-02 |
| `on_clock_reset` and its policies `"error"` and `"reset_state"`; `min_backwards_jump`; and before it `min_session_clock` | `restart_after_step_back`. Unset, every step back is refused, as `"error"` did; set, a step back larger than it resets the model, as `"reset_state"` did, and `0` resets it at every step back | 2026-10-02; `min_session_clock` was removed in 0.9.0, and the policies `"max"` and `"zero"` in 0.12.0 |
| `emit_resid_z`, and its field `resid_z_<t>` | `emit_zscore`, and `zscore_<t>` | 2026-10-02 |
| `sgd`'s `scale_features` | `standardize` | 2026-10-02 |
| `ridge_decay=True`, and its default `False` | `ridge_scale="sum"`, and the default `"mean"` | 2026-10-02 |
| `add_intercept` | `fit_intercept` | 2026-10-02 |
| `lasso`'s `max_cd_iters` and `cd_tol` | `max_iter` and `tol` | 2026-10-02 |
| `corrchange`'s `reset` | `reset_on_flag` | 2026-10-02 |
| `n_eff`, as a field a model writes, or a column or key of `closed_groups()`, `coef()`, `last_row()`, `marginal()` or `gram()` | `weight_sum`, as in `weight_sum@h10` and `pair_weight_sum`. The models' accessor keeps the name `n_eff`, and means the same number | 2026-10-02 |
| `lasso`'s `lam_selected_<t>` | `penalty_selected_<t>` | 2026-10-02 |
| `pcorr_<a>_<b>`, `absresid_q<p>`, and the PCA loadings `pc<j>_<feature>` | `partial_corr_<a>_<b>`, `abs_resid_q<p>`, and `pc<j>_loading_<feature>` | 2026-10-02 |
| `bocpd`'s `logscore`; `hmm`'s `p_<k>` and `p1_<k>` | `loglik`; `filtered_state<j>` and `predicted_state<j>` | 2026-10-02, then 1.0.0 |
| `po.prep`, and `refresh_time`'s `time=` and `by=` | `rp.stream`, and `clock=` and `group=` | 0.12.0 |
| `po.corr.signal_share`'s `n_eff_blocks` | `n_kish_blocks` | 2026-10-02 |
| `po.eval`'s `by` and `min_obs` | `group`, which also takes one key as a bare string, and `min_samples` | 2026-10-07 |
| `po.corr.shift` | `rheon.corr.absorption_shift` | 2026-10-07 |
| `po.gram.lasso_path`'s `lambdas` | `penalties` | 2026-10-07 |
| `corrchange`'s `horizon` and `window`; `rcov`'s `window` | `span_rows`; `preavg_rows` | 0.3.0 |
| `po.run`, the Python runner | removed: the `rheon` command line, or `ModelBank.fit(lf)` | 0.7.0 |
| the expression plugin: `pl.col(...).online.<model>`, `po.online` and `InMemoryExpressionWarning` | removed, because a stateful expression is handed its whole column: `lf.rheon.fit_predict` | 0.7.0 |
| `po.window.ewm` and `po.window.lookahead_rewm`, with `split=` | removed: the window operators, such as `rp.ops.ewm_mean` and `rp.ops.ewm_sum(..., reverse=True)`, run by `with_windows` or as a spec's target | 2026-10-03 |
| a spec's `type = "ew_ridge"` | `type = "ewridge"`, the builder's spelling | 2026-10-07 |
| `chunk_rows`, and the command line's `--chunk-rows` | `chunk_size` and `--chunk-size`, Polars' name | 2026-10-07 |
| the command line's `--resume` | `--load-state`, beside the TOML key `load_state` | 2026-10-07 |
| `kmeans`' field `dist2` | `dist_second` | 2026-10-07 |
| `ew_cov`'s statistic `lagcorr` and its fields `lagcorr_<a>_<b>_l<ℓ>`; `marginal`'s `lagcorr_xx`, `lagcorr_yy`, `lagcorr_xy` and `lagcorr_yx`, and their `pair_` columns | `lag_corr`, `lag_corr_l<ℓ>_<a>_<b>`, `lag_corr_xx` and the rest | 2026-10-07, the field's order 1.0.0 |
| `kmeans`' `update_every` and `split_merge_every`; `corrchange`'s `permute_every` | `update_every_rows`, `split_merge_every_rows`; `permute_every_rows` | 2026-10-07 |
| `kmeans`' `k`, and `seed_rule` with its word `"kmeanspp"`; `hmm`'s `k` and `seed_rule` | `n_clusters`, and `init` with `"k-means++"`; `n_components` and `init` | 2026-10-11 |
| `ew_class`'s and `hmm`'s `covariance`, and its words `"shared"` and `"diagonal"` | `covariance_type`, and `"tied"` and `"diag"` | 2026-10-11 |
| `bocpd`'s `emission`: `"gaussian"`, `"diag"` and `"robust"` | `covariance_type`: `"full"`, `"diag"`, and `"diag"` with `robust_beta` | 2026-10-11 |
| `bocpd`'s `prior_mean`, `prior_kappa`, `prior_nu` and `prior_scale` | `mean_prior`, `mean_precision_prior`, `degrees_of_freedom_prior` and `covariance_prior` | 2026-10-11 |
| `window_every` | `snapshot_every`, beside `max_rows_between_snapshots` | 2026-10-11 |
| `ew_cov`'s `max_rows_between_pca` | `max_rows_between_pcas`, as `max_rows_between_solves` | 2026-10-11 |
| `lasso`'s `lasso_path` | `penalties`, as `rheon.gram.lasso_path` names them | 2026-10-11 |
| `corrchange`'s `span_rows`, and `reset_on_flag` | `window_rows`, and `change_action`, `"flag"` or `"reset"` as `drift_action` | 2026-10-11 |
| `holt`'s `level_half_life` | the spec's `half_life` | 2026-10-07 |
| a model window that keeps a row exactly `window_size` old | `closed="both"`; the default, `closed="right"`, drops it | 2026-10-07 |
| a relative target: `po.target`'s `relative_to=` and `relative=`, and a target table's `relative_to` and `relative` keys | removed: the target made as a column, `with_columns(ret=(pl.col("p") / pl.col("mid")).log())` or a difference, made with Polars' `with_columns` in the query before the bank, or written into the file the command line reads; a window looking ahead less a column of the row stays a formula target | 2026-10-07 |
| a `lasso` grid point `__l<penalty>` | `__p<penalty>`, and a path of one penalty writes none | 1.0.0 |
| the Ramsey test's field `reset_<t>` | `ramsey_reset_<t>` | 1.0.0 |
| `groups()`' `rows_processed` and `last_clock`; `summary()`'s `last_clock` and `min_support_coef` (`_feature`) | `rows_fed` and `clock_last`; `clock_last` and `support_coef_min` (`_feature`) | 1.0.0 |
| `describe()`'s `null_count`, which counted every unusable value | `unusable_count` | 1.0.0 |
| `audit()`'s `rows`, `null`, `nan`, `pos_inf`, `neg_inf`, `beyond_bound` and `distinct`, and its clock table's `max_step` | `rows_fed`, `null_count`, `nan_count`, `pos_inf_count`, `neg_inf_count`, `beyond_bound_count` and `n_unique`, and `step_max` | 1.0.0 |
| `marginal()`'s `t_serial`; `closed_groups()`' `pair_t_serial`; `gram()`'s `cross_centred` | `t_stat_serial`; `pair_t_stat_serial`; `cross_centered` | 1.0.0 |
| the bank's `save(path=)`, `load(path=)`, `to_json` and `save_json`; the methods `rows_fed()` and `output_fields()` | `save(file=)`, `load(source=)` and `write_json(file=None)`; the properties `rows_fed` and `output_fields` | 1.0.0 |
| `po.rewm_mean`, `po.rewm_sum` and `po.rewm_rate` | `rp.ops.ewm_mean(..., reverse=True)` and the rest | 1.0.0 |
| `po.eval`'s `spec_name` and `spec_names` | `spec`, a name or the spec dict, and `specs` | 1.0.0 |
| `po.gram.subset(cols=)`; `lars_path`'s and `lars_paths`' `max_steps`; `po.corr.matrix` | `columns=`; `max_iter`; `rheon.gram.correlation` | 1.0.0 |
| the command `online`, and its variable `ONLINE_TIMING` | `rheon`, and `RHEON_TIMING`, on at `1` only | 1.0.0, then 2.0.0 |
| `rp.ewm_mean`, `rp.ewm_quantile`, `rp.ewm_rate`, `rp.ewm_std`, `rp.ewm_sum`, `rp.ewm_var` and `rp.increment`, at the root of `rheon.polars` | `rp.ops.ewm_mean` and the rest; the root names warn until the next major release | 2026-11-24 |

### State files across releases

**State files saved by 1.0 or newer load in every subsequent 1.x and 2.x release, whereas 0.x state files do not load in 1.0+.** A [state](GLOSSARY.md#saving-and-serving) holds everything a bank has learned. Every schema change ships a migration loader back to 1.0's schema 61. Pre-1.0 releases wrote older schemas: 14 (0.10.0), 17 (0.11.1), 19 (0.12.0), and 20 (0.13.0). Version 1.0+ refuses those files with an error directing you to refit on the input ([A bank's state and resuming it](explanation/state-and-resuming.md)).

**Frozen reference state files in the test suite verify three guarantees for unchanged computations.** Current-layout fixtures load, resume bit for bit, and re-save byte for byte. Previous-layout fixtures migrate through their loaders, resume bit for bit, and re-save as exact current-layout bytes. See [Why a state loads in later versions](explanation/state-and-resuming.md#why-a-state-loads-in-later-versions) for how migration loaders preserve continuity.

**When a release changes how a model computes, most pre-change states keep their original rule and resume bit for bit.** Releases with tolerance or behavior differences note them in the CHANGELOG, and those through 1.5.0 are summarized here:

| a state saved by | holding | how it goes on after the load |
|---|---|---|
| 1.2.0 or earlier | a model under a [hard window](GLOSSARY.md#fitting-a-model) | its first read is the one it saved. Once a snapshot taken after the load is the window's edge, its outputs continue within 1e-12, not to the bit, because such a state never recorded the per-row decay factors |
| 1.3.0 or earlier | `kmeans`, before it seeded | it seeds by the new rule: the same centers and distances to the bit, with the cluster labels possibly renumbered, the same way on every row. It saves back bytes that load back the same, not the current layout's |
| 1.3.0 or earlier | `lasso` | within 1e-9 relative, not to the bit, because its stopping rule became relative to the target's spread. It saves back the same bytes |
| 1.3.0 or earlier | a spec's diagnostics | the `cusum_*` and `cusum_sq_*` fields read over a window take the current values while their sums are young. Every other field continues to the bit |
| 1.3.0 or earlier | `holt` | it loads with no line fit and continues with the gains it was fitted under: its predictions and state within 1e-14, and its diagnostics read over many rows within 1e-12. It saves back bytes that load back the same, not the current layout's |
| 1.3.0 or earlier | `ew_cov`, or a spec's diagnostics | the co-moment matrix is now kept as its lower triangle, so `ew_cov`'s covariances and correlations continue within 1e-15 of `1 + \|x\|`, and the specification, calibration, break and `ic` statistics within 1e-12. Every prediction continues to the bit |
| 1.3.0 or earlier | `ewridge` | every residual, spread, weight and Gram continues to the bit, and every prediction too, except where a target's weight has decayed to exactly 0 below its floor or every attempt to factor a fit fails. There a row may read the last fit solved. Until the next solve, `coef`, `support_coef` and `se_coef` report the file's fit |
| 1.4.0 or earlier | a median-absolute-deviation scale (`huber`, `quantile`, `sgd(loss="huber")`, `marginal`'s Huber bins) | it keeps the rule it was saved under and continues to the bit. It saves back in its own marked form, not the current layout's; a `marginal` state does so only until its bins are fixed |
| 1.4.0 or earlier | `corrchange(kind="window")` | where its windows span four blocks or more, `stat` continues within 1e-14 of `1 + \|stat\|`. Every other output continues to the bit, and a kept `permute_every_rows` stays as saved |
| 1.4.0 or earlier | `ew_class` under a hard window and `covariance_type="diag"` | a state below its `window_budget` continues to the bit. One that had reached it thins or refuses its snapshots later than before, and from that row does not continue to the bit |
| 1.4.0 or earlier | a bank under the default `refit_budget` | the groups it gave up stay given up, every group it holds continues to the bit, and a group it first sees after the load refits until 320 MiB is reserved |
| 1.5.0 or earlier | a window run's state, or a window formula inside a bank's state | it loads and saves back the same bytes, and continues within 1e-12 relative, not to the bit, once a row after the load has a gap of a hundredth of a half-life or more (a row's held mass is taken from the discount's own `exp2` from there up). A gap below that, and `ewm_sum`, `ewm_rate` and `ewm_quantile`, are as before |
| 1.5.0 or earlier | a window run's state, or a window formula inside a bank's state, whose call has an `ewm_sum` with the default `min_samples` | it is refused as another call, since the default of a sum is now 0 and the state's call says 1. An expression that says `min_samples=1` resumes it, with its nulls where a window holds no value |

**Window-run states, `refresh_time` states, pipeline checkpoints, and formula targets inside bank states obey the exact same contract.**

**Pre-release tests verify state files produced by every published PyPI release.** Because releases from 1.0 onward are read from PyPI automatically, every new upload enters coverage immediately. Each release fits a standard workload on the first half of a stream and saves state. The new build must refuse every 0.x file with the message `"fit it on its input"` and load every 1.0+ file, resuming the second half bit for bit against a fresh two-half run. Only models with documented computational changes or declared CHANGELOG numeric shifts differ — for instance, `ewridge` with `gram_block_rows` saved by 1.0.0 or 1.0.1 continues within `5.2e-16` after 1.1.0 reordered target sums. See [The state files of earlier releases](RELEASE-READINESS.md#the-state-files-of-earlier-releases) for test details.

## The Polars range

**Increasing the Polars floor requires a minor release, while dropping a Polars major version requires a major release.** Package resolvers upgrade Polars within the same major version alongside a minor upgrade of rheon, keeping user code intact. Pin an older minor of rheon if your environment requires an older Polars:

| a change to the Polars range | the release it needs |
|---|---|
| widening it to admit a newer Polars | minor |
| moving the floor up | minor |
| capping it below a Polars that broke this library ([Move the Polars range](contributing/move-the-polars-range.md)) | patch |
| dropping a Polars major version | major |

### What is pinned

**Each wheel embeds its own exact Rust `polars` version inside the same process as your installed py-polars.** Data crosses between the two only across the boundaries in [Polars interfaces](explanation/polars-interfaces.md), letting py-polars vary freely within the supported range:

| py-polars | rust polars | pyo3-polars | pyo3 | Python |
|---|---|---|---|---|
| **>= 1.37.0, < 3** (built and tested against 2.0.0) | 0.55.2 | 0.28 | 0.29 | ≥ 3.12 (`abi3-py312`) |

**The minimum py-polars version depends on which interface you call:**

| what you use | the lowest py-polars | why |
|---|---|---|
| `ModelBank` alone | 1.28.1 | first release providing `PySeries._export` |
| streaming query calls (`lf.rheon.fit_predict`, `lf.rheon.predict`, `ModelBank.fit`, `ModelBank.fit_predict_batches`, `with_windows`, `refresh_time`) | 1.37.0 | streams chunks via `LazyFrame.collect_batches`, which read ahead without bound before 1.37.0 ([The floor and the ceiling](#the-floor-and-the-ceiling)) |
| streaming DuckDB, ADBC, or pyarrow into a bank | 1.43.0 | requires `pl.scan_arrow_c_stream` |

### The floor and the ceiling

**The floor is 1.37.0 because older py-polars versions read queries ahead without backpressure.** Below 1.37.0, streaming a 1 GB Parquet file held the entire input in RAM — peaking at 1.6 GB on 1.34.0 and 1.36.1 versus 0.33 GB on 1.37.0.

**The `<3` ceiling admits all 2.x releases based on the pinned 2.0.0 test suite.** Two continuous checks hedge that ceiling: a blocking newest-Polars leg on every release and a weekly canary against newest Polars. See [Why the range is 1.37.0 to 3](explanation/polars-interfaces.md#why-the-range-is-1370-to-3) for the measurements behind both bounds.

### Where the suite has passed

**The full suite runs on pinned 2.0.0 on every commit, and on the floor, 1.37.0, monthly and before every release ([The runs that watch the dependencies](RELEASE-READINESS.md#the-runs-that-watch-the-dependencies)).** On 2026-10-12 against 1.37.0, 6,762 tests passed and 27 skipped (2 Windows-only path tests and 25 tests declaring newer Polars features such as `pl.scan_arrow_c_stream` or changed Polars helpers). The suite passed with identical numbers on 1.38.1, 1.44.1, 1.44.2 (pinned until 2026-10-08), and 2.0.0rc1. `tests/test_scaffold.py` enforces both the pin and the range.

**The wheel bundles Rust `polars` 0.55.2, and the standalone `rheon` command line uses it exclusively.** Because the command line never imports py-polars, the py-polars range does not apply to it.

See [Polars interfaces](explanation/polars-interfaces.md) for why breaking changes on new Polars releases are routine maintenance and which integration paths to inspect first.

## NumPy

**NumPy is optional (`numpy>=1.26`, uncapped) and required only by the `numpy` extra (`rheon[numpy]`).** Only `rp.sim`, `rheon.corr`, `rheon.gram`, and `ModelBank.gram` import NumPy. The 1.26 floor matches Python 3.12's first NumPy wheels (1.26.0), though no test run on 1.26 itself is recorded.

**Every release tests against both the newest stable NumPy (blocking) and NumPy's next prerelease (advisory).** Because all other CI jobs use locked NumPy, these two release legs upgrade NumPy alone:

| leg | resolves to | blocks the publish |
|---|---|---|
| the newest NumPy | newest stable release admitted by `numpy>=1.26` | yes |
| NumPy's next release candidate | active release candidate when present, otherwise newest stable | no |

The weekly dependency canary runs the advisory leg ([The runs that watch the dependencies](RELEASE-READINESS.md#the-runs-that-watch-the-dependencies)). Because only NumPy changes in those legs, any failure isolates NumPy immediately. Leaving the upper bound open mirrors Polars: any breaking NumPy release blocks publishing until fixed or capped.

## What the x86-64 wheels need

**Default x86-64 wheels of `rheon` require AVX2, FMA, and Polars' default CPU flags, while `rheon-compat` targets baseline x86-64.** Install the compatibility package with `pip install "rheon-compat[polars]"`. Both distributions compile from identical source at the same version and import as `rheon`. Default Linux (glibc and musl), Windows, and macOS Intel wheels require the features matching Polars' `polars-runtime-32` (`BUILD_FEATURE_FLAGS`):

| group | features |
|---|---|
| SSE and basics | `sse3`, `ssse3`, `sse4.1`, `sse4.2`, `popcnt`, `cmpxchg16b` |
| AVX | `avx`, `avx2`, `fma` |
| bit manipulation | `bmi1`, `bmi2`, `lzcnt`, `movbe`, `pclmulqdq` |

This set equals x86-64-v3 minus `f16c` and `xsave`, plus `pclmulqdq`. Intel Haswell (2013), AMD Excavator (2015), and AMD Zen CPUs support all of them. Budget Celeron, Pentium, and Atom chips — plus virtual machines masking host instructions — can lack them. ARM wheels (macOS arm64 and Linux aarch64) target baseline ARM with NEON and need no extra flags.

**Using x86-64-v3 speeds up several models with bit-for-bit identical numerical outputs.** Building the same commit on Intel Xeon for baseline x86-64 versus x86-64-v3 produced identical predictions and saved states across every compared model (Rust does not auto-fuse multiply-adds). Executed instructions dropped by a median of 4.3% (ranging from 39% fewer in `rcov` to 2.7% more in one case). Runtime ratios (v3 over baseline) were 0.84 for `ew_class`, 0.87 for 200-feature `ewridge` (0.94 at 20 features), 0.95 for full `ew_cov`, and 0.96 for window sums. `bocpd` and window means ran at 1.01 to 1.02. `hmm` initially ran ~7% slower until hand-written small-matrix factorizations brought it to ~0.93 of baseline. All figures came from Intel hardware, as no AMD host was tested.

**Importing `rheon` on an unsupported x86-64 CPU emits a `RuntimeWarning` before loading native code.** Pure-Python `cpuid` inspection checks host flags against the wheel's requirements. Any missing flag warns and recommends `rheon-compat`, because proceeding triggers an illegal instruction crash on the first model call. The check is skipped on ARM, in `rheon-compat`, in sdist builds (baseline x86-64), and whenever `RHEON_SKIP_CPU_CHECK` is set to any value. If the OS denies executable memory for `cpuid`, the check stays silent and allows the import.

**Uninstall one package before installing the other.** Both packages write to `rheon/`, so pip lets them coexist and overwrite each other's files. Uninstalling either afterward breaks the remaining install. Always run `pip uninstall rheon` before `pip install "rheon-compat[polars]"` (and vice versa). Both packages publish matching wheels for macOS (arm64, x86_64), Windows x64, and Linux (x64 glibc/musl, aarch64 glibc), plus an sdist — and ship identical ARM builds.

**Both packages share exact versions and state formats, so state files transfer freely between them.** Saved states encode no CPU instruction-set metadata.
