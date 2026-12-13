# REVIEW X4 — reader-facing docs and the public API surface, at 3d174eac1

Part: the README, every guide in `docs/README.md`'s Guides table, CONTRIBUTING, `llms.txt`, OUTPUTS, MODELS,
FEATURES, the Sphinx reference, the public docstrings' prose, the messages, `tests/api_surface.txt`, and the
CHANGELOG's `[Unreleased]` section (lines 30-4251, 256 entries) checked claim by claim against the code. Read-only:
nothing built. Evidence and scripts: `.claude/coord/584/X4-evidence/`. The CHANGELOG was read in full by six helpers,
one slice each (tags `CLA` to `CLF` below are theirs); I re-read the code for every item I rank in the top half and
for a sample of the rest, and say where an item is a helper's and not re-derived.

## Verdict

The code's public surface is in better order than the text around it. The names follow one grammar after PLAN 588/589
with few exceptions (X4-10 to X4-12), no reader-facing file or public docstring cites the plan, and the snapshot holds
signatures, defaults and words. The text has not kept up with five weeks of changes: the CHANGELOG's Added section
describes the features as first built, so 17 entries name a parameter, word or field that does not exist and 12 state
a default or rule the code has since replaced; four new surfaces have no Added entry (`sarima` is new here); about
twenty fixes to 2.0.0 features carry no `Moves:` or an incomplete one, and nothing caught it because the union of the
release's clauses now excuses every field of 20 of the 22 released models, so the bit-for-bit comparison with 2.0.0
holds nothing (X4-3). MODELS.md has a merge accident that cuts `dist_fit`'s entry and misfiles six models (X4-1), the
model count is 44, 46 or 47 by page (X4-2), and most surfaces added since 2.0.0 are in no how-to (X4-14). No BUG that
moves an output was found; one dead constant has the wrong value (X4-16).

Counts: BUG 1, PRINCIPLE 4, TEST 3, DOC 10, USER 1.

## Findings

### X4-1 DOC: a stray heading cuts `dist_fit`'s entry in two and files six models under the wrong family
`docs/MODELS.md:4845-4847`. In the middle of `dist_fit`'s entry stand a second `## Clustering and classification`
and the first line of that family's lead, cut off at a comma ("These models put a label on each row: a cluster found
in the features alone,"). The real heading is at `:5612`.

- `dist_fit`'s sections for the GED, Johnson's SU and the NIG (`:4849-4917`) render under "Clustering and
  classification", after a broken sentence. M5-13 reports them as missing from the guide; they are there, severed.
- `dcc`, `realized`, `power_variation`, `tdigest`, `ddsketch` and `dependence` (`:4919-5611`) render under that
  heading, not under "Moments and correlation", where the at-a-glance table (`:29-103`) and the README file them.
- GitHub gives the first heading the anchor `#clustering-and-classification` and the real one `-1`, so
  `README.md:447`, the at-a-glance table and OUTPUTS.md's family links land in the middle of `dist_fit`.

Fix: delete `:4845-4847`. Hold it: a test that every `##` heading of MODELS.md is unique and is one of the five
families the at-a-glance table names, and that each model's `###` entry sits under the family the table gives it.

### X4-2 DOC, TEST: the number of models is 44, 46 or 47 by page, and three models are in no family list a reader starts from
The builders number 47 (`tests/api_surface.txt`, `[spec constructors]`; 22 at 2.0.0 and 25 since).

| place | says |
|---|---|
| `README.md:437` | "forty-six models in five families" |
| `README.md:443-449`, the family table | 44 names: no `sarima`, `dist_fit`, `gmm` |
| `docs/MODELS.md:4` | forty-seven |
| `docs/MODELS.md:31` | forty-six, over a table of 47 rows |
| `docs/how-to/choose-a-model.md:6` | forty-six; the page never names `bandit`, `dist_fit`, `ewm_moments`, `gmm`, `half_space_trees`, `random_cut_forest`, `sarima`, `spectral` |
| `docs/FEATURES.md:17`, `llms.txt:116` | forty-seven, 47 |

A reader choosing a model from the README or from Choose a model cannot find the seasonal ARIMA, the distribution fit
or the mixture. `tests/test_doc_model_lists.py` derives its lists from the builders but reads MODELS, FEATURES,
DIAGNOSTICS and two guides only. Fix: correct the five places, give Choose a model a line for each of the eight, and
extend the test to the README's family table, to every spelled or numeric count of models in the held files, and to
Choose a model naming every builder.

### X4-3 TEST, PRINCIPLE: this release's `Moves:` clauses, taken together, excuse every field of 20 of the 22 released models, so the comparison with 2.0.0 holds nothing
`scripts/compare_release.py:196-213, 283-316`; `CHANGELOG.md:11-28`. A moved field passes if any clause of any
entry above the release matches it (`Declaration.covers`, a union). The 76 clauses `[Unreleased]` parses to hold 201
patterns, among them `*.pred_*`, `*.resid_*`, `*.coef`, `*.weight_sum`, `*.settled_frac`, `*.withheld_reason`,
`*.sigma_*`, `*.zscore_*`, `*.lo_*`, `*.hi_*`, `*.coverage_*`, `*.learned_clock`, and `<model>.*` for `bocpd`,
`corrchange`, `deco`, `ew_class`, `ew_cov`, `ewridge`, `ftrl`, `hmm`, `holt`, `huber`, `kalman`, `kmeans`, `lasso`,
`marginal`, `micro`, `pa`, `quantile`, `rcov`, `rls`, `sgd` (`X4-evidence/moves_union.txt`). Only `audit` and
`seqtest` keep any field held, and not their core ones.

Failure: a change that moves `ewridge.pred_*` on ordinary rows, by accident, passes CI on all three platforms, since
the zero-weight entry (`:425-429`) declared `ewridge.*` for rows of weight 0. The header's promise ("fails on a field
that moved ... that none of them names") is true and empty. It is also why the omissions of X4-6 went unseen: CLC-8,
CLF-2, CLF-4 and CLA-1 each pass only under another entry's wildcard.

First principles: a declaration is evidence only if it is scoped to what its entry moves. Most of this release's
entries move a field under a condition (a row of weight 0, a `label_clock`, a hard window, an extreme input), and
`model.field` cannot say the condition, so one conditional entry blankets the model. Fix, in order of cost: (1) the
script prints, and fails under a floor of, the share of the workload's released fields still held to the bit, so a
vacuous run is visible (it has `MIN_SHARE_COMPARED` for specs; this is the same guard for fields); (2) a clause may
name the probe specs it applies to (`Moves[zero_weight, label_clock]: ...`, the tags being specs of
`scripts/release_probe.py`), and covers a field only in those; (3) at a release, the comparison also reports per
clause how many probe fields it actually excused, so a clause that excuses nothing or everything is read by a person.
For X5 as well.

### X4-4 DOC: four surfaces added since 2.0.0 have no Added entry
`CHANGELOG.md:468-1680`. No entry introduces `rheon.spec.sarima`: the name occurs four times in `[Unreleased]`, in a
`Changed` entry about `emit_breaks` (`:87`, `:93`) and two Performance lines (`:3686`, `:3836`). Its parameters
`seasonal_order`, `enforce_stationarity`, `enforce_invertibility`, `max_se` and `spacing` are named nowhere
(`X4-evidence/changelog_missing_names.txt`). The model has a builder, a MODELS entry (`docs/MODELS.md:3122`), an
OUTPUTS section and fixtures. With M19-16 (`gmm`: its only mentions are a rename note and a fix) and P2-14
(`rp.ops.invert`, `rp.ops.unknown`), that is four. Fix: an Added entry each, in the form the others have (what it
computes, its oracle, its state's size, its schema or windows version).

Also never named in `[Unreleased]`, each a keyword of an entry that exists: `bandit`'s `arms` and `reward`;
`dependence`'s `target_bins` and `bin_rule`; `dist_fit`'s `es_levels` and `floc`; `ewm_moments`' `lag_tolerance`;
`glm`'s and `kalman`'s `var_power` (the entry says `tweedie_power`); the classifier tree's `split_criterion`,
`nb_threshold`, `min_branch_fraction`, `max_share_to_split`; both trees' `max_depth`; `vector_ar`'s `solve_every`
and `max_rows_between_solves`; `spectral`'s `spacing`; `kmeans`' `n_clusters` becoming optional.

### X4-5 DOC: seventeen Added and Fixed entries name a parameter, word or field that does not exist
The Added entries were written when each feature landed, and PLAN 587/588/589 renamed under them. Each line below was
checked against `tests/api_surface.txt` and the builder (helpers' tags in brackets; the first seven re-read by me).

| CHANGELOG | says | the code has |
|---|---|---|
| `:583-584` [CLB-1] | `ew_cov(assume_centered=True)`, `emit_loglik=True` | neither keyword on `ew_cov`; `stats=["raw_cov"]`, `stats=["loglik"]` (`[enum values]` `ew_cov.stats`) |
| `:704` [CLB-2] | `bandit(policy="thompson")` | `"lints"` (`_spec_bandit.py:24`) |
| `:629-632` [CLB-3] | `kalman`'s `tweedie_power`; `alpha`/`beta`/`kappa`; `ukf_noise="exact"` | `var_power`; `ukf_alpha`/`ukf_beta`/`ukf_kappa`; `"expected"` (`_spec_kalman.py:35-42`) |
| `:701` [CLB-7] | trees' `min_samples_split = 5.0` | `min_child_weight` (`_spec_tree.py:287`) |
| `:708` [CLB-8] | field `robust_se_coef`; HC2/HC3 as `1/(1-h)` and `1/(1-h)²` | `se_coef_hc0..hc3`, `se_coef_hac`; the docstring's out-of-sample form in `1 + g` (`spec.py:694-697`). Beside M10-3 |
| `:608`, `:624` [CLB-11] | `hmm`'s `covars_prior`, `covars_weight`; `feature_ks_window`, `feature_ks_recent` | `covariance_prior`, `covariance_weight`; `feature_ks_window_rows`, `feature_ks_recent_rows` |
| `:1011`, `:1014` [CLB-9] | `ewm_profile`'s `offset`, `buckets=` | `origin`, `bins=` (P1b-10 would make it `offset` again: write whichever lands) |
| `:948`, `:954`, `:976` [CLB-10] | `merge`'s `by` | `group` (as P6's `:1148`) |
| `:1241` [CLC-5] | `ewm_moments(se=True)` | `emit_se` |
| `:1264` [CLC-4] | `spectral(scaling="lomb_scargle")` | `method="lomb_scargle"`; `scaling` takes `density`, `spectrum` |
| `:1619-1620`, `:1631` [CLC-3] | `realized`'s `lm_window`, `lm_beta (0.99)` | `lm_window_rows`, `lm_alpha (0.01)` |
| `:1929` [CLD-1] | `glm`'s `step_cap = inf` | `max_step` (the same entry uses it at `:1937`) |
| `:2603` [CLE-2] | `sgd(learning_rate="adagrad")` | `schedule="adagrad"` |
| `:3651` [CLF-6] | `garch`'s `forecast_<t>` | `var_h<h>_<t>`, `var_sum_h<h>_<t>` (`:1522` says so itself) |
| `:178-179` [CLA-8] | `rp.eval`'s `pinball` | no such function; the pinball loss of `metrics` |
| `:3281` [CLF-5] | `Moves: lasso.solve_failures` | not an output field: a `ModelBank.summary()` column, which the comparison never reads |
| `:1692-1699` [CLD-8] | "`Moves:` the callers' outputs: `student_t_sf` ..." | not the grammar, function names, unread by the regex; and its stated ulp bounds (144, 512) match no test (`tests/test_second_opinion_special.py:142-181` bounds 56, 176, 48) |

Fix: one pass over Added and Fixed with the snapshot open; then a test in `tests/test_changelog_shape.py` that every
backticked `name=` or `name(` token in `[Unreleased]` that looks like a keyword of a named builder or helper is a
keyword in the snapshot (the rename entry's own old names excepted by a list).

### X4-6 DOC: fixes and default changes to 2.0.0 features with no `Moves:`, or with one that leaves a moved field out
The header rule (`CHANGELOG.md:11-16`) asks a clause of every entry that moves a released output. The helpers found
these; I re-read the code for CLA-1, CLF-1, CLE-1, CLF-3 and CLD-3.

- `:171-172` [CLA-1], also a default the release does not declare. `marginal`'s `bin_warm_rows` default was a fixed
  1,000 at 2.0.0 (`v2.0.0:crates/rheon-polars/src/stream.rs:598`) and is `ceil(62.5 * bins)`, capped by the memory
  budget (`crates/rheon-core/src/margbins.rs:1807-1830`); the snapshots show it (`model.bins.warm_rows = 1000` then,
  `250` now at `bins=4`). The entry says "bit-identical 1,000 at default `bins = 16`" and stops. At any other `bins`
  the edges, and every column of `ModelBank.marginal()`, move. It needs `Moves: marginal.*` and a row in
  `docs/VERSIONS.md:272-288` with the way back, `bin_warm_rows=1000`. M7-5 questions the new default's bound.
- `:3228-3233` [CLF-1]: clock fields before 1970 now floor (`stream/clock_dtype.rs:186`, `div_euclid`; `n / per` at
  2.0.0). Needs `*.learned_clock`, `*.scored_clock`.
- `:2891-2898` [CLE-1]: a forward window whose far edge is the last row is now whole, so a spec with a look-ahead
  formula target learns rows it did not. The entry says so and declares nothing.
- `:3615-3627` [CLF-3]: `bocpd`'s joint ("0.4 off" in a log below `2⁻¹²⁷`; NaN for good; fabricated breaks). Ends
  "Elsewhere, to the bit". Needs `bocpd.*`.
- `:2173-2178` [CLD-3]: the running product of decays (`window.rs:559-565`), read by every windowed 2.0.0 model.
- `:1819-1834` [CLD-2]: "Stage 1c review residue", a list of ticket ids; DIAG-10 (2) changes the clock step of
  scored rows after a late scored row (`clock.rs:2876-2878`). Say per item that nothing moves, or declare.
- `:2101-2117`, `:1873-1881` [CLD-4]: `ewm_quantile`, `ewm_mean`, `ewm_var`, `ewm_rate` far from their rows.
- `:3449-3456` [CLF-2]: a weight-0 row that opens a fresh session read the closed session's `settled_frac`,
  `sigma` and metrics.
- `:2551-2557`, `:2729-2737`, `:2769-2777`, `:2778-2786`, `:2804-2809`, `:2810-2816`, `:2817-2824`, `:2682-2689`,
  `:2863-2870` [CLE-5]: nine fixes at extreme inputs (a solve, `jarque_bera`/`kurtosis`, the specification tests,
  Page-Hinkley, a conformal band, `r2` and influence, `audit`'s `unit_root_t`, `top_count`, `equal_by_chance`, the
  breaks' studentizing); their siblings of the same kind declare.
- Incomplete: `:3596` and `:2800-2803` [CLF-4, CLE-3] `kalman.pred_*`, `kalman.coef` without `kalman.resid_*`;
  `:2380-2391` [CLE-4] without `*.autocorr_*` (`stats.rs:933`); `:2185-2186` [CLD-9] `corrchange.stat`, `.crit`
  without `.flag`, `.since_*`; `:3609-3614` [CLF-9] names drift, `emit_selected` and `emit_averaged` in its text and
  not in its clause; `:3570-3581` [CLF-10] KAL-5 and KAL-7 touch the 2.0.0 covariance form under "Elsewhere, to the
  bit".
- `:1225-1227`, `:1205-1206` [CLC-8]: `tdigest` and `ddsketch` add `level_beyond_sample` to every spec's `Enum`,
  the dtype move `pca`'s and GARCH-X's entries declare with `*.withheld_reason`; `pca`'s clause sits mid-entry
  (`:1517`), not at the end.
- `:113-116`: `ewm_profile`'s "Moves: an `ewm_profile` variance ..." is prose after the keyword; the regex reads
  nothing. Harmless (new operator), but it is the grammar's word used for something else, as CLD-8.
- Helper functions that were in 2.0.0 and return other numbers have no way to declare [CLE-6]: `gram.coef_stats`
  (`r2`, `sigma2`, the standard errors, at ordinary inputs, `gram.py:3519-3526`), `gram.merge`, `corr.nearest`,
  `corr.absorption`, `corr.spectral`, `rp.eval.window_metrics`' window starts, and P7-10's `rp.eval.sums`. The
  grammar is `model.field` and the probe runs no helper. Either extend both to the stable helpers (`rheon.gram`,
  `rp.eval`) or say in the header that a helper's move is declared in prose under a fixed word, and hold that.

Fix: add the clauses; then X4-3, without which adding them proves nothing.

### X4-7 DOC: twelve entries state a default, a rule or a count the code has since replaced
Each is true of the commit that wrote it and false of the release.

| CHANGELOG | says | now |
|---|---|---|
| `:1483-1486` [CLC-1], `:3057-3058` [CLF-7] | `garch`'s start is `warm_rows` (2,000); a failed start "doubles its rows ... at most twice" | adaptive doubling from `max(64, next_power_of_two(8 n_free))`; "No count of tries ends the wait" (`_spec_garch.py:96-106`, `garch.rs:148-149`). M3-8 has the Rust docs |
| `:886`, `:909-910`, `:898` [CLB-5] | `dcc`'s start of 500 rows; "at most twice, then buffers afresh"; a state size at "the default starts" | as `garch` (`_spec_dcc.py:105-120`, `dcc.rs:82-84`). M4-12 |
| `:1424-1425`, `:1455-1457` [CLC-2] | `expectile` and `glm` refit "each target's first `max(200, 10k)` rows" | adaptive from `max(16, 2k)` (`_spec_glm.py:98-104`, `_spec_expectile.py:71-77`) |
| `:683-684` [CLB-6] | `dependence`'s `bin_warm_rows` default `min(1000, window_rows)` | `max(ceil(62.5 max(Bx, By)), 5 Bx By)` (`_spec_dependence.py:134-137`) |
| `:702` [CLB-7] | trees recheck "every 1,000 learned rows" | `ceil(grace_period) * max(1, active leaves)` (`hoeffding_tree_regressor.rs:357-361`) |
| `:843-844` [CLB-4] | `smooth_lag` refused beside `embargo` or `label_clock` | list-typed fields there (`spec/smooth.rs:54-57`); `:570-576` of the same section says so |
| `:374-376` [CLA-2] | a formula target in TOML "stays unstable", with a notice | stable, no notice (`rheon-cli/tests/run.rs:1153-1157`, `docs/VERSIONS.md:221`, `:567-568`) |
| `:269-271` [CLA-6], `:1514-1515`, `:1568-1569` [CLC-9] | `scale_ratio_moved` "last in precedence"; `not_separated` "after the six before it"; `feature_negative` "after `not_identified`" | eighth, after eight, last of eleven (`tests/api_surface.txt:4200`); all three go if P4a-6 lands |
| `:183-193` [CLA-4] | 15 renames "without touching any stable 2.0.0 parameter", `epps_invert(L -> lags)` among them | `L` shipped in 2.0.0 (`X4-evidence/api_surface_v2.0.0.txt:1321`); `rheon.corr` is unstable, so the rename is allowed, and `L=` now fails with a plain `TypeError` |
| `:1114-1132`, `:1006`, `:1059`, `:969`, `:1328-1329` [CLC-10] | windows state version 13 or 14; refresh's version unmoved; `corrchange` takes "no clock form yet" | 15 (`windows_frame.rs:174`); 3; `:917` adds `window_size` and `monitor_span` |
| `:2059-2061`, `:2071-2072`, `:1854` [CLD-5, 6, 7] | "the twelve models", "all six", "all 16 `HeldCap` models" | fourteen (`spec/kind.rs:178-195`), eight (`windows.rs:389-396`), twenty |
| `:3668` [CLF-8]; `:515-516` [CLB-12]; `:493-495` [CLB-13]; `:723` [CLB-14]; `:2720-2728` [CLE-8]; `:189` [CLA-7]; `:2366-2367` [CLE-7] | "Against 2.0.0 every field is identical"; "seven model kinds"; 41 to 53 percent where the docstring has 21, 42, 46; a refusal's list without `bandit`; without non-Gaussian `kalman`; `lm_beta` where `:122` says `lm_confidence`; "each `w²` was 0" below `1.5e-154` | false at this commit; six kinds (`rheon-bank/tests/parity.rs:11`); `_spec_dist.py:305-307`; `spec/bandit.rs:121-124`; `spec/readiness.rs:241-242`; one old name; subnormal there, 0 below `2e-162` (`sqsum.rs:4-6`) |

Pointers already left: M6-14 (`:4128`), M10-3 (`:708`), P4a (`:290-293`), P4b-21 and P6 (`:541-543`), P5 (the
envelope entry's four kinds of six), P6 (`:217`, `:987-988`, `:1091`), P1b (`:95-116`, `:192`, `:1016-1019`).

First principles: a release's section describes the release. Fix: before the version is set, fold each feature's
later entries into its Added entry (one entry a feature, stating the surface as shipped), keeping the Fixed entries
only for what was in 2.0.0. That also removes most of X4-5.

### X4-8 DOC: guides and landing pages that the release's behaviour has left
- A row of weight 0 "counts in no clock" (`CHANGELOG.md:308`, `:382`; `README.md:317`; `hold-a-row-back.md:39`).
  Two guides still say the opposite [CLA-3, re-read]: `docs/explanation/chunk-invariance-and-streaming.md:122-124`
  and `docs/how-to/bound-memory.md:47-50`, "They are still predicted, and the clock still moves through them."
  `docs/DATA-QUALITY.md:119` and `:477` say of a skipped row "its clock still advances", where the glossary's
  entry (`docs/GLOSSARY.md:88`) says "The model takes no clock step at it".
- `on_step_back="skip"` (a common parameter, and on `with_windows`, `merge`, `refresh_time`, `bars`) is in
  `spec.py:86-98` and `handle-sessions-gaps-and-steps-back.md`, and in none of: `README.md:320` ("a clock policy")
  and `:461-469` ("rheon neither buffers nor reorders rows that arrive late. A row that steps back on the clock is
  refused, unless ..."), `README.md:487` ("watermarks or a late-arrival policy | not provided"), `llms.txt:63-65`,
  `docs/how-to/put-rows-in-clock-order.md` ("Fix a chunk the bank refused", `:143-175`), the glossary,
  `time-and-decay.md`, RUNNER.md. Skipping late rows is a late-arrival policy; say what it is and is not.
- `README.md:471-479`: "Three functions of `rp.stream` prepare a stream" names `refresh_time`, `with_windows`,
  `embargo`; `merge` and `bars` are two more. `with_windows` "computes exponentially weighted means, variances,
  sums, rates and quantiles": also rolling max, min, quantile and rank, cross-group means and ranks, periodic
  profiles, STL, moments, clock health. `:485` sends "a tumbling or sliding aggregation" to Polars, where `bars`
  and the `rolling_*` operators are now the library's.
- `README.md:397`: the four use cases "also use ... trees around an online model". HIGHLIGHTS.md has no tree, no
  `gbdt`, no XGBoost or LightGBM (0 matches); 2.0 kept that helper out.
- `README.md:14` "nearly twenty thousand tests" beside `:321` "2,653 Rust tests and 7,211 Python cases (counted on
  2026-10-24)": 9,864, five weeks and 25 models old. One figure, dated, from one command (WRITING §4).
- `docs/MODELS.md:4564` "after the start of 2,000 rows" and `:5091` "after the start of 500 rows" are the recipes'
  comments for `garch` and `dcc`; the starts are adaptive (`:4300`, `:4932` of the same page).
- `llms.txt`: `:3` describes "regression, clustering and regime models" (volatility, time series, trees, sketches,
  bandits and anomaly detectors are since); `:132-141` lists nine operators of forty as "Window operators", no
  `rolling_*`, `cross_*`, `ewm_profile`, `stl`, `fourier`, splines, `invert`; no word of `rp.stream.merge` or
  `bars`, of `rheon.spec.to_json`, or of the `rheon-bank` crate, which is the fourth way to run a bank
  (`README.md:364-373`) and the one a coding agent writing Rust needs.
- `docs/PERFORMANCE.md:125-127`: "Rows a second for each model ... for every model", measured at the 2.0.0 build;
  none of the 25 models since is in it, and `scripts/benchmark.py` names none of them, so the release's benchmark
  step (`docs/contributing/cut-a-release.md:75-92`) cannot fill the table. Add the cases (X5), or say "the models
  2.0.0 had" until they are.
- `docs/README.md`: `:133` an empty group "How-tos: training trees"; `:255` STATE-CONTINUATION as "the fourteen
  cases" where CLAUDE.md counts thirty-seven; `:229` and `:243` list INVERSION-AND-LOCAL-REGRESSION-DESIGN.md
  twice; P4b-21's BARS-DESIGN line.
- `docs/OUTPUTS.md:108` "`withheld_reason`'s eleven" (P3's pointer): twelve under a multiplicative `holt` season,
  thirteen for `gmm` (`:716`), and `dist_fit` has a second `Enum` of six a target. Settled by P4a-6 if it lands.
- `docs/WINDOWS.md:641` `rp.ewm_profile` (P1a-8, CLA-5).

DOC findings of the parts that are reader-facing and that this list does not repeat, for the fixers' one pass:
M2-10, M2-11, M4-3, M5-13 (with X4-1's correction), M7-12, M8-13, M9-16, M9-17, M11-7, M12-7, M13-17, M14-17,
M15-17, M16-10, M16-14, M17-12, M17-13, M18-4, M18-6, M18-8, M18-15, M19-12, M19-16, M19-17, M20-20, M21-19 (which
CLC-6 found again: `_spec_ddsketch.py:180-182` and `ddsketch.rs:4` say dense), M21-20, M21-21, M21-22, P1a-8 to
P1a-12, P1b-9, P2-13 to P2-15, P3-19, P3-20, P4a-16, P4b-20, P4b-21, P5-7, P5-15, P6-16 to P6-18, P7-9, P7-10,
X2-11.

### X4-9 DOC: VERSIONS.md does not yet describe this release, and omits the supported Rust crate
`docs/VERSIONS.md:272-288`. The table "Defaults changed in a minor release", which the README's promise rests on
(`README.md:322`: "a few defaults that minor releases changed, each listed with the setting that restores it"), has
no row of this release. It needs at least `marginal`'s `bin_warm_rows` (X4-6), and X1-4 lists the changes of meaning
that have no way back (`deco`'s `rho`, `corrchange`'s tests, a row of weight 0, `hmm`'s forgetting): under 2.1.0
each needs its row or the statement that none restores it; under 3.0.0 a migration section. Two rows still say "the
release after 1.4.0" (`:287-288`), which was 1.5.0. `:223` lists the Rust crates that are not stable as
`rheon-core`, `rheon-polars`, `rheon-cli` and `rheon-py`; `rheon-bank`, "a supported Rust interface"
(`CHANGELOG.md:497`), is in neither column (X1-15). `:473-500` words the state promise for "a 1.x build" throughout
and its list of exceptions ends at 1.5.0, while this release adds nineteen (rule 5's 19th to 37th): say that 2.x
keeps 1.0's floor, and that the exceptions since are in the CHANGELOG, or list them.

### X4-10 PRINCIPLE: one distribution has two names, and one quantity has two field names (unreleased; free to settle now)
`tests/api_surface.txt`, `[enum values]` and `[output field grammar]`.

- The Gaussian is `"normal"` in `garch.dist`, `dcc.dist`, `dist_fit.family` and `rp.eval.diebold_mariano(reference=)`,
  and `"gaussian"` in `kalman.family` (`_spec_kalman.py`), all four added since 2.0.0. A user who writes
  `kalman(family="normal")` after `dist_fit(family="normal")` is refused. WRITING P13 and §12: one word. `normal`
  is the distribution's name and the majority; make `kalman`'s word `"normal"` (accepting `"gaussian"` costs a
  second word for good).
- The log of the fitted density at the row's own value is `loglik` in `gmm` ("The row's log-density under the
  mixture", `_spec_cluster.py:469-470`; renamed from `log_density` by PLAN 589 for this reason), `dcc`
  (`_spec_dcc.py:151-153`), `kalman`, `hmm` and `ew_cov`, and `log_score_<t>` in `dist_fit`
  (`_spec_dist.py:129-131`: "the log of its density there"). Same quantity, per target: `loglik_<t>`. Then
  `grid_search(scoring="loglik")` reads one name.
- `tdigest` and `ddsketch` write `q<level>_<t>` and `es<level>_<t>` for each of `quantiles`; `dist_fit` writes the
  first for `quantiles` and the second only for `es_levels`. Either both sketches take `es_levels`, or `dist_fit`
  follows them. Low.
- Pointers taken and agreed: P6-11 (`calendar_fourier`'s `freq` is Polars' `every`; `harmonics` and `order` are one
  count under two names), P1b-10 (`origin` is Polars' `offset`), P7's `ModelBank.vector_ar(se=True)` writing a
  column `stderr` where every other standard error is `se_*`, M17-15 (`closed`, kept).

### X4-11 PRINCIPLE: a cadence given in rows and on the clock combines under two opposite rules, by model
Three shapes name "how often, in rows or on the clock", and the newest pair disagrees with its twins:

| names | both given |
|---|---|
| `solve_every` + `max_rows_between_solves` (and snapshots, PCAs, prunes, coefs) | whichever comes first (`_spec.py:1597-1601`) |
| `update_every` + `update_every_rows`, `split_merge_every` + `_rows` (`kmeans`), `permute_every` + `_rows` (`corrchange`) | whichever comes first (`_spec_cluster.py:136-144`, `_spec_changepoint.py:684-691`) |
| `rank_every` + `rank_every_rows` (`dependence`) | "Mutually exclusive", refused (`_spec_dependence.py:163-169`) |
| `warm_rows`/`warm_span`, `refit_rows`/`refit_span`, `monitor_rows`/`monitor_span` | exclusive, refused |

A user who carries `update_every="5m", update_every_rows=500` from `kmeans` to `dependence`'s `rank_every*` is
refused, with the same two names. The clock forms and `rank_every*` are unreleased. First principles: the name
carries the rule. `<x>_every` + `<x>_every_rows` already means "whichever first" in three models, so `dependence`
takes that rule; a span that replaces a count is `_rows`/`_span`. State the rule once in MODELS.md's "What every
spec takes". P3's pointer (two schemes for a cadence's row count, both in 2.0.0) stands as it is.

### X4-12 PRINCIPLE (low): `ridge` is on two scales and penalizes the intercept in one model, with no word to say which
`ewridge` and `huber` have `ridge_scale` (`"mean"` by default). The models since have none, and `ridge` means: a
ridge on the weighted mean of `z zᵀ`, never on the constant, default 0 (`ar`, `vector_ar`: `_spec_ar.py:70-73`); on
the mean-form Gram, default `1e-6` (`expectile`); a sum-scale penalty that fades as rows accumulate, default 1
(`krls`: `_spec_krls.py:95-97`; `bandit`: `_spec_bandit.py:92-94`); and for `glm` a sum-scale penalty, default 1,
"The intercept is penalized too" (`_spec_glm.py:81-86`). `ridge=1.0` carried from `glm` to `ar` is a different fit
by a factor of the weight. Each docstring says its own; nothing says they differ. Fix: `ridge_scale` on the three
sum-scale models, defaulting to what each does now (so a reader sees the word), or one sentence in each docstring
in the same form ("on the sum scale, as `ewridge(ridge_scale="sum")`"), and the at-a-glance note in MODELS.md.

### X4-13 TEST: the snapshot does not hold `gmm`'s or `dist_fit`'s reason words
`tests/api_surface.txt:4200-4201` lists `withheld_reason` in precedence order for the shared eleven and for a
multiplicative `holt` season. `gmm`'s two more (`crates/rheon-polars/src/stream.rs:895`: `not_converged`,
`above_max_state_bytes`) and `dist_fit`'s six a target (`crates/rheon-core/src/dist_fit.rs:163-168`:
`shape_unidentified`, `infinite`, ...) occur nowhere in the file (0 matches). The section's own rule is "a word
added, renamed or dropped is a diff here"; a user writes `pl.col("withheld_reason_y") == "shape_unidentified"`, and
that word can be renamed with no diff. Fix: a line for each `Enum` a spec can write, read from the bank as the two
are.

### X4-14 DOC, USER: most surfaces added since 2.0.0 are in no how-to
`X4-evidence/doc_coverage.txt`. Every new builder has its MODELS entry, OUTPUTS section, FEATURES row and reference
page. Beyond that:

- New builders named in no how-to, tutorial or explanation: `bandit`, `dist_fit`, `ewm_moments`,
  `half_space_trees`, `random_cut_forest`, `sarima`. Named only in Choose a model: `dcc`, `dependence`,
  `expectile`, `isotonic`, `krls`, `power_variation`, `realized`, both trees.
- New helpers in no how-to or tutorial: `rp.stream.bars` (P4b-20, P6-17), the `cross_*` operators,
  `ewm_profile`, `stl`/`mstl`, `fourier`/`calendar_fourier`, `invert`, `rolling_max`/`min`/`quantile`/`rank`,
  `clock_step`/`clock_lag`/`clock_drift`/`run_length`, `tick_sign`, `ewm_moments`,
  `classification_metrics`/`reliability_bins`, `interval_metrics`, `giacomini_white`/`mean_seqtest`,
  `smoothed_tail` and `smooth_lag`, the forecasts (`forecast_rows`, `forecast_spans`, which FEATURES.md does not
  name either), `rheon.spec.to_json` and the Rust crate.
- So the how-tos that own those tasks describe 2.0.0: `make-window-features.md` has no rolling, cross-group or
  seasonal operator; `compare-two-models.md` has Diebold-Mariano and Clark-West and not Giacomini-White;
  `put-an-interval-on-a-prediction.md` and `evaluate-an-output-frame.md` have no `interval_metrics` or
  classification scores.

The principled part (DOC): WRITING §1, "Depth has an address", and §9: a surface with a reference entry and no task
page is found only by a reader who knows its name. The owning how-to of each task above takes a step for the new
call; that is maintenance of pages that exist.

The USER part: how many new how-tos to write before the release. The user's rule of 2026-11-24 keeps a large doc
pass for discussion, and no principle fixes the number. The candidates, by the questions a reader will bring:
threshold bars (the designs call it a headline surface), a volatility forecast (`garch`, `dcc`, `realized`), a
forecast several steps ahead (`ar`, `sarima`, `holt`, `kalman`), a target's distribution and tail (`dist_fit`,
`tdigest`, `ddsketch`), an anomaly score, a bandit, seasonal features (`fourier`, `ewm_profile`, `stl`), and
running a bank from Rust.

### X4-15 DOC, TEST: the Rust docs a reader is sent to are not held to the no-plan rule (the answer to M16's, M2's and M22's pointer)
The rule's letter (CLAUDE.md, Style) covers "every public docstring", and its reason is the reader who has no copy
of the plan. `rheon-core`, `rheon-polars`, `rheon-py` and `rheon-cli` are `publish = false`, VERSIONS.md calls them
not stable, and no page sends a reader to their rustdoc: their module docs are read beside the plan by whoever
changes the code, so they are source comments under the rule, and `bocpd.rs`, `clock_span.rs`, `philox.rs` and the
rest may keep their citations (2,392 rustdoc lines in `rheon-core` and 1,063 in `rheon-polars` cite one; rewriting
them buys no reader anything).

`rheon-bank` is the exception. `README.md:372-374` sends a reader to `cargo doc -p rheon-bank --open`, and the
CHANGELOG calls it supported. Its own five files cite nothing (0 matches). But `crates/rheon-bank/src/arrow.rs:54`
re-exports `rheon_polars::{ArrowCol, NumArray, POLARS_VERSION}`, and `ArrowCol::I64`'s doc reads "no collision to
document (docs/records/PERFORMANCE-LOG.md P11) -- or an integer clock ... (docs/PLAN.md task 200)"
(`crates/rheon-polars/src/arrow.rs:52-56`), with the module's `//!` citing task 86 and task 355 (`:1-2`, `:19`).
`tests/test_no_plan_references.py` reads the crates' string literals and the CLI's help, never a doc comment. Fix:
state the two reasons in `ArrowCol`'s and `NumArray`'s docs; add to the test every `///` and `//!` line of
`crates/rheon-bank/src` and of each item it re-exports from another crate of the workspace.

### X4-16 BUG (no output moves): a public constant documented as `tanh(1/128)` is not that number [CLC-7, re-read]
`crates/rheon-core/src/ddsketch.rs:52`: `pub const DDSKETCH_RELATIVE_ACCURACY: f64 = 0.007_812_341_060_101_111;`.
`tanh(1/128)` is `0.007812341058161014`, which `stats.rs:28` (`EW_QUANTILE_ALPHA`) and Python's default hold; the
constant is off by 2.5e-10 relative. Nothing reads it: the bank's default is `EW_QUANTILE_ALPHA`
(`stream/model_cfgs.rs:652`). If a later change reads the constant its doc names, `ddsketch`'s bucket edges move
and every released state's keys with them. Delete it. It is the visible case of a wider habit: the builders since
2.0.0 write their defaults in the Python signature (`grace_period=200.0`, `tdigest(compression=100.0)`,
`bandit(ridge=1.0)`, `gmm`'s five) and the bank holds the same number again for a TOML or JSON spec that omits the
key (`spec/tree.rs:133`, `spec/bandit.rs:150-152`, `spec/krls.rs:89`). I found no pair that disagrees, and no test
that would say so: add one that builds each new builder with defaults, drops every optional key from the dict, and
asks `_rheon.resolved_defaults` for the same values.

### X4-17 DOC: one cap is written in two units
`262,144` bytes is "256 KB" 22 times in the guides, 43 in the package and 15 in the crates' messages, and "256 KiB"
5, 4 and 0 times; the ceiling beside it is always "64 MiB" (P7's pointer, counted over the whole surface). The
number is 256 KiB. One page writes both (`python/rheon/spec.py:697`, `:1193`). The glossary has no entry for the
unit. Fix: KiB and MiB everywhere, a glossary line, and the vocabulary check's retired list gains `KB` and `MB`
before a digit-led size.

### X4-18 DOC (low): the message-shape check admitted 63 held findings in files added since 2.0.0, with no accepted reason
`writing_ratchet.toml` against `v2.0.0`'s (`X4-evidence/ratchet_new_files.txt`): the held findings of the message
check rose from 4 to 67, 63 of them in files that are new: `crates/rheon-polars/src/windows/check.rs` 28 (14 with
no place, 14 with no remedy), `bars.rs` 9, `rheon-py/src/class_metrics.rs` 7, `windows/cross.rs` 4,
`windows/profile.rs` 4, `rheon-core/src/root.rs` 3, `stream/build.rs` 3, `exact.rs` 2, `envelope.rs` 2. The
`[[accepted]]` list is the same 86. Most are fragments a caller prefixes, as `spec/names.rs`' accepted ones are
(`windows/check.rs:40`: "its kernels' operators are not its operators"); then they want the same accepted entry with
its reason, or the checker taught the prefixing call, and the rest (the `bars` refusals with no remedy sentence,
WRITING §11) want the sentence. No file added since 2.0.0 is under `[finished]`; a new file should enter there.
P3-19 and P2-13 are the per-message cases.

## Checked and found sound

- No citation of the plan, a task, a review or a record in any file of `tests/test_no_plan_references.py`'s `FILES`,
  nor under forms its patterns miss (`WAVE-n`, "the user, 20..", `CLAUDE.md`, "hard rule", `rule N`, decision
  ids): grep over the README, `llms.txt`, CONTRIBUTING, every guide and the reference's `.rst`, 0 hits.
- `docs/README.md`'s tables against the disk: every guide and record on disk is listed, every listed file exists,
  all 136 guides are in `FILES` by `test_every_guide_is_held`.
- Every builder (47) has a MODELS entry, an OUTPUTS section, a FEATURES row and a place in the reference's families
  (`docs/reference/families.py`); every common parameter is in FEATURES.md.
- RUNNER.md names every run-config key and every CLI flag of the snapshot.
- New names against `[Unreleased]`: every new helper function, `ModelBank` method, CLI flag and common parameter is
  named somewhere in the section (the four of X4-4 only in notes); no env var was added.
- The rename entries (`CHANGELOG.md:118-150`, `:183-200`): every new name is in the snapshot, every old name is gone
  from the package, the guides, the README, `llms.txt` and the examples (helper A's grep, two near-misses read and
  cleared); old state keys load through serde aliases (`garch.rs:333-357`, `glm.rs:376`).
- 228 of the 256 entries of `[Unreleased]` were confirmed against the code on existence, defaults and behaviour by
  the six helpers (their lists name the file and line for each); the Performance section (37 entries) was read for
  names and open notes only: eight entries still say "x86-64 is not timed yet" (`:3739`, `:3753`, `:3765`, `:3779`,
  `:3791`, `:3805`, `:3879`, and P1a's `:3918`), which the both-platforms rule leaves open for X5.
- `llms.txt`'s quoted refusal ("gap_cap is required when clock is given") is the code's (`spec/clock.rs:204`); its
  numpy list matches the package's imports; its "all 47" is right.
- The reference has seven families where MODELS and the README have five (`hmm` under "Covariance and regimes",
  the robust regressions and `dist_fit` apart). I do not raise it: the reference groups by builder page, and each
  model's entry links both. Worth one sentence on `docs/reference/spec.rst` if the pages are touched.
- Four common parameters are never written in `rheon.spec`'s module docstring: `metric_quantiles`,
  `conformal_symmetric`, `emit_conformal_p`, `conformal_p_window_rows` (M18-4 has them with a fifth).
- Signature defaults against the bank's for the pairs I read (`bandit`, `krls`, the trees, `ddsketch`): equal.

## For the coordinator

- The scratch worktree `.claude/coord/584/wt-X4` is still there. A helper ran `uv run` inside it once by mistake,
  which made an empty, ignored `.venv/` (80 KB, `git status` clean); its own attempt to delete it was refused by the
  permission system, so I did not remove the folder or the worktree on its behalf. `git worktree remove --force
  .claude/coord/584/wt-X4` clears both when you choose to.
- For X5: X4-3 (the comparison's power), X4-2's and X4-13's tests, the benchmark cases of X4-8, the eight open x86
  timings.
- For X1: X4-9 rides on X1-4's version decision; X4-6's `marginal` default is one more row for its list.
