# REVIEW P3: rheon-polars' spec layer (spec/, spec.rs, checks.rs) at 3d174eac1

Read in full: `spec.rs` (4,787 lines), `checks.rs` (1,010), and every file under `spec/` but the
`*_tests.rs` bodies, which were read by their test names (18.7k lines in all, 10.4k of them changed since
v2.0.0). Also read, because no part lists it and `checks.rs` wires it: `rheon-core/src/spec_ext.rs`
(ARCH LM, White, Spiegelhalter; 469 lines). Nothing was built or run but two Python simulations against
statsmodels and scipy (`P3-evidence/`).

## Verdict

The layer's shape is sound: one `Refusals` collector, one message shape, every model's own check run at
the call, the clock-field table held to the types by a test, and no plan or record reference in any
refusal. Its weak side is the same in every finding below: **a rule decided once is kept as a
hand-written list of kinds or switches, and the kinds and switches added since 2.0.0 were not carried
into every list.** `embargo` is refused on `ar`, `vector_ar` and `sarima` but `label_clock` and a
formula target, which hold rows the same way, are not. The horizon that task 232 gave the calibration,
Breusch-Pagan, RESET, Ljung-Box and the CUSUMs was not given to ARCH LM, White or Spiegelhalter, which
reject an exact fit of a look-ahead target on 26% to 100% of streams. The "rejects by construction" rule
applied to `glm` was not applied to `ftrl`, `sgd`'s logistic and Poisson losses, or (for White) a
non-Gaussian `kalman`. `max_state_bytes` is one key read by up to six consumers through four different
resolvers, two of which disagree with the model they hand it to. The fix for the class is the test the
layer already has for two of its lists (`kinds_tests`, `clock_fields_are_exactly...`,
`test_each_kind_takes_the_per_model_readings...`): derive every such list from the registry and decide
each new kind and switch in it.

Counts: BUG 8, PRINCIPLE 7, TEST 3, DOC 3, USER 0.

## Findings

### P3-1 BUG: `label_clock` and a formula target are accepted on `ar`, `vector_ar` and `sarima`, where `embargo` is refused for a reason that holds for all three

`crates/rheon-polars/src/spec/models.rs:1360-1367` (`vector_ar`), `:1399-1406` (`sarima`), `:1416-1423`
(`ar`): each refuses `embargo` alone. `spec/label_clock.rs:174-195` (the kinds `label_clock` refuses:
`holt`, `kalman`, `hmm`, `micro`, `hawkes`, `bocpd`, `audit`). `spec.rs:4256-4295` (the kinds a formula
target is refused on). `stream/label_delay.rs:1` ("The rows an `embargo` or a formula target holds");
`spec/smooth.rs:54-57`, which already treats the three as one ("delayed learning (`embargo`,
`label_clock`, or a formula target)"). By reading; not run.

What is wrong. The refusal's own words are "under a delay the rows it predicts would read older lags
than the rows it learns from". `ar` keeps a ring of its last **learned** values
(`rheon-core/src/ar.rs:18-20`) and predicts from that ring. `label_clock` is documented as the general
case of `embargo` (`spec.rs:3018`), and a forward formula target is learned when its window closes, so
both hold rows through the same buffer and leave the ring the same distance behind the row predicted.

Failure. `rp.spec.ar("m", targets=["y"], lags=1, clock="t", gap_cap=..., label_clock="t_label")` with
each label known 10 rows later, on an AR(1) series with `φ = 0.9` and unit variance. The fit learns
`y_s` on `y_{s−1}` (the ring at learning time), so `φ̂ → 0.9`; row `t` is predicted as `0.9 · y_{t−11}`,
the ring's newest value. Its mean squared error is `1 + 0.81 − 2·0.9·0.9^11 = 1.245`, worse than
predicting 0 (1.0) and than the right 11-step predictor `0.9^11 · y_{t−11}` (0.90). The same with
`embargo=10` is refused.

First principles. The reason belongs to the mechanism (rows learned later than they are predicted),
not to the key that asks for it.

Fix. One predicate, `Spec::learns_late()` (`embargo`, `label_clock` or `targets.any_formula()`), read by
these three refusals and by `smoothed_is_list`; the message names whichever the spec set. Tests: each of
the three kinds against each of the three delays.

### P3-2 BUG: ARCH LM, White and Spiegelhalter take no horizon, and reject an exact fit of a look-ahead target

`crates/rheon-polars/src/checks.rs:422-430` (`ArchLm::new(lags)`, `WhiteTest::new(k, full)`,
`Spiegelhalter::new()`: none takes `spec.nw_lags()` or `ljung_box_skip()`, where `Specification`,
`Calibration`, `Coverage` and `Breaks` at `:360-416` do); `spec/diagnostics.rs:306-334`
(`horizon_readers` lists four switches); `spec/diagnostics_ext.rs:158-164` (`horizon_rows` is refused
when only these three are on, so the reader cannot even state the horizon);
`rheon-core/src/spec_ext.rs:139-172`, `:236-315`, `:359-381`.

What is wrong. Task 232 (3) gave every diagnostic of the time a horizon, because "without it a target
that looks ahead flags the test on most rows" (the layer's own notice, `diagnostics.rs:412-416`). The
three added since read residuals that overlap by construction as if they were independent.

Failure, measured (`P3-evidence/horizon_arch_white.py`, statsmodels' `het_arch`, `het_white`, the
run-once forms these are held to; 300 streams of 3,000 rows; the fit is exact, the target the sum of the
next `h` shocks, the feature an AR(1) at 0.95 independent of them). Share of streams rejecting at 5%:

| `h` | `arch_lm` | `white` | Spiegelhalter `|z| > 1.96` |
|---|---|---|---|
| 1 | 5.0% | 4.7% | 4.3% |
| 5 | 100% | 40.3% | 26.3% |
| 10 | 100% | 58.3% | 43.3% |
| 20 | 100% | 75.3% | 46.7% |

So `rp.spec.ewridge(..., embargo=5, emit_specification=True, emit_arch_lm=True, emit_white=True)` reads
`breusch_pagan` at its level (Newey-West, task 232) and `white`, the same regression with more
regressors, at 40%; `arch_lm` flags every stream. No notice says so: `horizon_notices` and
`lag_cap_notices` list neither, and `docs/DIAGNOSTICS.md:784-845`'s table of "every diagnostic that
needs the horizon" has no row for them.

First principles. A statistic's null variance is the long-run variance of its score terms; under a
horizon of `h` rows those terms are correlated to lag `h − 1`.

Fix. ARCH LM regresses `e²_t` on the `L` lags past the horizon, as Ljung and Box skip them; White takes
Newey and West's variance as Breusch and Pagan's does; Spiegelhalter's denominator takes the Bartlett
lag products of `(y − p)(1 − 2p)`, as the calibration's Wald test does. Add the three to
`horizon_readers` (so `horizon_rows` is taken and the clock notice fires). Until then, refuse each
beside a horizon above 1. Tests: the table above as a level test, on both sides of `h = 1`.

### P3-3 BUG: the "rejects on a stream it fits exactly" refusal covers `glm` but not `ftrl`, `sgd`'s logistic and Poisson losses, or (for White) a non-Gaussian `kalman`

`crates/rheon-polars/src/spec/readiness.rs:242-243` (`non_gaussian = Glm || kalman_is_non_gaussian()`,
refusing `emit_specification` and `emit_tails`); `spec/diagnostics_ext.rs:47-56` (`emit_white` refused
for `ModelKind::Glm` alone, and `:121` skips the White byte check for `Glm` alone).

What is wrong. `ftrl` (logistic by default), `sgd(loss="logistic")` and `sgd(loss="poisson")` write the
same residuals `y − μ` as `glm(family="binomial")` and `glm(family="poisson")`: their variance is the
family's and moves with the mean. The spec refuses the tests on `glm` with that reason and takes them
on the others. `emit_white` on `kalman(family="poisson", ...)` is taken where `emit_specification` on
the same spec is refused, though White's null is Breusch and Pagan's.

Failure, measured (`P3-evidence/exact_fit_nongaussian.py`; the residual is `y − μ` at the true mean, 300
streams of 3,000 rows, share rejecting at 5%): logistic, `breusch_pagan` 98.3%, `white` 100%,
`jarque_bera` 100%; Poisson, 100% each. So `rp.spec.ftrl(..., emit_specification=True,
emit_tails=True)` is accepted and flags a perfectly calibrated classifier on every stream.
`emit_arch_lm` has the same cause wherever the mean is persistent (squared residuals inherit the
mean's autocorrelation) and is refused on none of them, `glm` included.

First principles. The rule is about the residual's law, which is the loss's, not the builder's name.

Fix. One predicate for "the residual's variance is a function of the mean" (`glm`, non-Gaussian
`kalman`, `is_logistic()`, `sgd` Poisson), read by all four refusals (`emit_specification`,
`emit_tails`, `emit_white`, `emit_arch_lm`); or, better, score Pearson residuals `(y − μ)/sqrt(V(μ))`
for these kinds, for which the four nulls hold. Test: the registry test of T-1 below.

### P3-4 BUG: on `sgd` without the Huber loss, `max_state_bytes` given for the calibration's clock rings or the feature KS is accepted by the spec and refused by the model

`crates/rheon-polars/src/spec/models.rs:291-298` (the spec's own refusal is skipped when
`has_diagnostic_state_cap()`, `spec/diagnostics.rs:477-482`: conformal p, robust SE, feature KS or the
calibration's clock HAC); `crates/rheon-polars/src/stream/model_cfgs.rs:2071-2075` (the cap is withheld
from the model only under `spec.emit_conformal_p`); `crates/rheon-core/src/sgd.rs:929-950` ("sgd:
max_state_bytes applies only under loss=\"huber\""). By reading.

Failure. `rp.spec.sgd("m", ..., clock="t", gap_cap="1h", embargo="5m", emit_calibration=True)` runs,
and its ring's warning says "Give horizon_rows, shorten embargo, or raise max_state_bytes"
(`stream/state_cap.rs:267-269`). Adding `max_state_bytes=4 << 20` as told: the spec's checks pass, then
`build_models` hands the cap to `SgdCfg` and the spec is refused with "max_state_bytes applies only
under loss=\"huber\", but loss is \"squared\"". One message's remedy is another's refusal. The same
with `feature_ks_window_rows`.

Fix. `model_cfgs.rs:2071` reads `spec.has_diagnostic_state_cap()`, the predicate the spec's check
reads, or better P3-9's single resolver. Test: `sgd` at each non-Huber loss with each of the four
diagnostic caps.

### P3-5 BUG: a `hmm` half-life grid with `smooth_lag` is held to the default cap whatever `max_state_bytes` says

`crates/rheon-polars/src/spec/smooth.rs:144-158`, line 146: `max_state_bytes.unwrap_or(SMOOTH_MAX_STATE_BYTES)`
reads the model block's key alone. The `kalman` branch (`:179`) and `hmm_cfg`
(`stream/model_cfgs.rs:1403`) read `self.model_max_state_bytes(..)`, the model block's or the spec's.
The builders write the key on the spec (`python/rheon/_spec.py:1396-1397`).

Failure. `rp.spec.hmm("m", features=[...], n_components=4, smooth_lag=5000, half_life=[50, 200],
max_state_bytes=1_048_576, ...)`. One instance's smoother holds `8·4·5002 + 16·5000 = 240,064` bytes
(`hmm/smooth.rs:80-86`), two hold 480,128, well inside the 1 MiB given. The single-instance check
passes against 1,048,576; the grid's check refuses "holds 480128 bytes a group, past max_state_bytes
of 262144 ... raise max_state_bytes (at most 64 MiB)". No value of the builder's `max_state_bytes`
changes it.

Fix. `self.model_max_state_bytes(*max_state_bytes)` at `:146`. Test: the grid on both sides of the cap
given.

### P3-6 BUG: Cook's distance and DFBETAS are taken beside `evidence`, where every row is null, and beside `constraints` and `prior_weight`, where they are another fit's (the spec's half of M9-1, M10-1, M10-9)

`crates/rheon-polars/src/spec/diagnostics_ext.rs:18-32` (the three influence switches are held to
`has_row_error_inflation()` alone); `spec/readiness.rs:74-81` (true for every `ewridge` without
bounds); `spec/diagnostics.rs:449-455` (`has_robust_se`, the same); `checks.rs:753-757` (`k_slot`
counts `idx.len() + intercept`, with no constraint rank in `CheckCfg`).

Settled as the earlier reviews asked: no check in the layer reads `constraints`, `prior_weight` or
`evidence` for `emit_influence`, `emit_cooks_distance`, `emit_dfbetas` or `emit_robust_se`. Under
`evidence` the layer breaks its own stated rule (`models.rs:2779-2781`: "a flag that silently emits
nothing looks like a bug in the output, not in the spec").

First principles. Where the reader of the fit is right, no refusal is needed; where it is not built,
the switch is refused by name, with the reason.

Fix. M9-1's and M10-1's fixes make `constraints` and `prior_weight` right and need no refusal;
`CheckCfg` gains the constraints' rank `q` and `k_slot` subtracts it (M10-9). `evidence` beside
`emit_cooks_distance` or `emit_dfbetas` is refused here until the reader takes `Σ`. If the two fixes
are deferred, refuse all four switches beside `constraints` and `prior_weight` too.

### P3-7 BUG (low): the diagnostics' memory ignores `isotonic`'s window, and one refusal says "with no window_size" of a spec that has one

`crates/rheon-polars/src/spec/diagnostics.rs:853-870` (`memory_window` reads `expectile`'s and
`krls`'s `window_size`/`window_rows` and the ring kinds'; `isotonic`'s, `spec.rs:2161-2169`, falls to
`None`); `spec/models.rs:2894-2915` (`rows_on_a_clock` and the reason's words, the same two kinds);
`:2984-2997` (the `break_wald` rule reads `decays_nothing()`, which leaves out the kinds whose absent
`half_life` is `inf`: `spec.rs:3230-3235`).

Failure. `rp.spec.isotonic("m", ..., window_rows=500, emit_calibration=True)`: the fit holds 500 rows
and the calibration's default memory, "four times the fit's own", is the whole stream.
`isotonic(window_size=100, emit_feature_health=True)` is refused with "its memory is the fit's, which
forgets nothing (half_life is inf, with no window_size)". `isotonic(emit_breaks=True)` or
`krls(emit_breaks=True)` with no `half_life`: `break_wald` is null on every row with no refusal, the
case the comment at `:2975-2983` says is refused ("an infinite memory that is only the kind's nature").

Fix. `memory_window` matches on every kind that takes `window_size` or `window_rows` and predicts a
target (add `isotonic`); the `break_wald` rule reads "no decay was written and the fit has no window",
not `decays_nothing()`.

### P3-8 BUG (low): two refusals advise what another refuses

1. `spec.rs:4385-4396`: `min_settled_frac`'s refusal keeps its own copy of the kinds that take no
   decay, without `tdigest`, `hoeffding_tree_classifier` and `hoeffding_tree_regressor`
   (`decays_nothing()`, `:3179-3195`, has them). `rp.spec.tdigest(..., min_settled_frac=0.5)` is told
   "half_life is inf ... Set half_life to a finite value", and `half_life` is refused on `tdigest`.
   Fix: `!self.decays_nothing()`.
2. `spec/limits.rs:39-62`: the refit count's ceiling (`MAX_REFIT_ROWS`, there because "`refit_budget =
   inf` bounds nothing: 2^32 − 1 rows reserved 172 GB ... and aborted the process") names
   `huber_refit_rows` and `quantile_refit_rows`; `marginal`'s `bin_refit_rows` reserves the same way
   (`rheon-core/src/marginal.rs:913` → `margbins.rs:365-371`, `reserve_exact(rows)` three times) and is
   not held. By reading; not run. Fix: add it.

Also dead: `spec.rs:4112-4120` repeats the `dist_fit` arm at `:4103-4111` and cannot be reached.

### P3-9 PRINCIPLE (537): `max_state_bytes` is one key, six consumers, four resolvers, and each consumer may hold the whole of it

`spec.rs:2735-2738` ("Per-group state byte cap"); the consumers and what each reads:

| consumer | cap it reads | where |
|---|---|---|
| the model's own state (33 kinds) | model block, else spec | `diagnostics.rs:487-489` |
| conformal p-value rings | spec, else model block | `conformal.rs:212-221` |
| calibration's clock rings | the same | `diagnostics.rs:371-374` |
| robust SE | spec only, and only if it or `robust_se_types` is written | `diagnostics.rs:574-578`, `:692` |
| feature KS | spec only (and a fixed 256 KiB at load: M18-2) | `models.rs:2957-2959` |
| ADWIN, KSWIN | `drift_options`' own | `drift.rs:503` |
| ARCH LM, White | a fixed 256 KiB no key moves | `diagnostics_ext.rs:107`, `:133` |

What is wrong. (a) Each check compares one consumer's bytes with the whole cap, so a group may hold
several times the number the reader gave as "per group", and nothing sums them. (b) Raising the key for
one consumer moves the others without a word: on `glm` or `expectile` it raises the refit buffer every
group reserves (M8-6), on a Hoeffding tree the size the tree may grow to, which changes predictions.
(c) The resolvers disagree (P3-4, P3-5, M18-2 are three instances). (d) `conformal.rs:182-208`,
`model_has_own_max_state_bytes`, is a third list of the kinds with the key, 22 of the 33, and has no
caller.

Failure. `rp.spec.hoeffding_tree_regressor(..., emit_conformal_p=True, conformal_p_window_rows=20_000,
max_state_bytes=1 << 20)`, raised for the ring (20,000 rows need about 480 KB): the tree's cap rises
from 256 KB to 1 MiB with it, and the group may hold 2 MiB.

First principles. 537's rule is a stated bound a reader can multiply by the group count. A bound is one
number for a group, or one named number a part.

Fix. One function, `Spec::state_caps()`, returns each consumer's cap, and every check, builder and
`has_shape` reads it. Either the key is the group's total (the parts whose size the settings fix are
summed at the call and refused together, naming each; the data-sized parts share the rest), or each
consumer has its own key as the drift detectors do and the shared one goes. The first keeps the API.
ARCH LM and White join it. Delete `model_has_own_max_state_bytes`.

### P3-10 PRINCIPLE: `coef_sum` alone is a linear equality, and the spec treats it as a bounded fit with a reason that is false for it

`crates/rheon-polars/src/spec/readiness.rs:13-36`, `:41-51` (`ewridge_has_bounds` is true for a
sum with no finite bound); the reasons at `:87-90` and `:140-143` ("a bounded or fixed-sum ewridge fit
is not linear in its targets"), `diagnostics.rs:607-610` and `spec.rs:4443-4446` ("...active constraints
change with the data"); `spec.rs:3466`, `:3505` (the defaults); `python/rheon/_spec.py:1701-1711`,
`:1728-1744`.

What is wrong. `coef_sum=s` with no `coef_min`/`coef_max` is `constraints=([[1, …, 1]], [s])`: one
equality, an active set that never changes, a fit `β_c = Pβ_u + c` that is linear in the targets. The
first spelling refuses `emit_se_coef`, `emit_robust_se`, `emit_error_inflation`, `emit_influence` and a
finite `max_error_inflation`, drops `support_coef`, and starts predicting at `min_weight = k + 1`; the
second has all of them ("use the constrained covariance and `edf − q`") and waits on the noise gate at
`sqrt(2)`. M10-6 found the two also part on a constant column.

First principles. One constraint has one meaning, one set of readers and one default on every
spelling.

Fix. Route a sum with no finite bound through `LinearConstraints` (`ConstraintProj`), so `coef_sum`
alone is `constraints` with one row; the refusals' reason then holds for what is left (a bound). Test:
the two spellings give the same `coef`, `se_coef` and first predicted row.

### P3-11 PRINCIPLE: writing out `robust_se_types`' documented default turns the sandwich's byte cap on

`crates/rheon-polars/src/spec/diagnostics.rs:574-578` (`enforces_robust_se_cap`: `robust_se_types` or
`max_state_bytes` is written), `:691-714`; `rheon-core/src/sandwich.rs:394-426`.

Failure. `rp.spec.ewridge(features=96 columns, emit_robust_se=True)` runs. Adding
`robust_se_types=["hc0"]`, the documented default, is refused: `8·(3.5·97² + 0.5·97) = 263,840` bytes a
slot against 262,144. So is adding `max_state_bytes=100_000` to tighten a conformal ring at 79 features
(`2·80²·8 = 102,400`). With neither key the same state is unchecked at any width (M10's X3 pointer: 416
MB a slot at 1,000 features and 50 lags).

First principles. Whether a state is capped cannot depend on whether a key is spelled out; and the
sandwich's size is the shape's, like the Gram's beside it, which no `max_state_bytes` caps.

Fix. One rule under P3-9's resolver: the sandwich counts in the group's total where the reader gave
one, never because `robust_se_types` is present. With no cap given, a notice states its bytes past the
default, as the lag-cap notice does.

### P3-12 PRINCIPLE: `window_size` is read at the row's stamp on nine kinds and one row late on `realized` and `power_variation`

`crates/rheon-polars/src/spec/clock.rs:781-812` (`reads_at_stamp`: `ewm_moments`, `hawkes`,
`expectile`, `isotonic`, `ddsketch`, `corrchange`, `audit`, `krls`, `dependence`);
`rheon-core/src/realized.rs:131-136` ("the rows that have left by its own clock leave after it
reports"); `python/rheon/_spec_realized.py:70-80`, which says both "a row reads the window as it stood
after the row before it" and "the window is `(T − window_size, T]`". By reading; not run.

Failure. `rp.spec.realized(..., clock="t", window_size="5m")`, rows each minute from 09:00 to 09:04,
then one at 12:00. The 12:00 row reports the realized variance of the 09:00 to 09:04 returns, three
hours outside `(T − 5m, T]`; a `ddsketch` or `expectile` with the same `window_size` reads an empty
window there. A zero-weight row, which is scored and never stepped, trims nothing.

First principles. One parameter has one meaning: the window at a row is the rows inside `(T − D, T]`
on the row's own stamp, Polars' `rolling_*_by`, with the row itself left out by hard rule 2. Rule 8's
"before its own decay" is about the weight, and does not license reading rows the window has dropped.

Fix. Give both kinds a `predict_at` that subtracts the rows expired at the stamp (they keep the ring
and compensated sums already) and add them to `reads_at_stamp`; correct the docstring. Outputs on rows
after a gap move, so it is a CHANGELOG *Moves* entry.

### P3-13 PRINCIPLE: predicates defined twice, and lists kept by hand beside the registry

- `spec/metrics.rs:176-183` `is_binary_logistic` and `spec/diagnostics.rs:217-226` `is_logistic` are
  one function. `metrics.rs:187-195` `model_quantile` and `diagnostics.rs:426-434` `quantile_level`
  differ only in `sgd`'s unset level (`0.5` against `None`).
- `diagnostics.rs:21-104` and `:107-144` list the 33 kinds with `max_state_bytes` twice, and
  `conformal.rs:182-208` a third time (22, unused).
- `spec.rs:3179-3195` against `:4385-4396` (P3-8), `diagnostics.rs:853-870` (P3-7),
  `readiness.rs:242-243` (P3-3), `label_clock.rs:174-195` and `models.rs:1360-1423` (P3-1),
  `clock.rs:781-812` (P3-12), `diagnostics.rs:306-334` (P3-2).
- `spec/tree.rs:258-274` rebuilds the configuration `:130-146` builds.

Fix. One definition each; where a list is a property of the variant, derive it (a `match` with no
wildcard arm, so a new variant fails to compile until it is decided), and hold it by T-1.

### P3-14 PRINCIPLE (low): `drift_options` uses three of the spec's own words for other things

`crates/rheon-polars/src/spec/drift.rs:89-146`: `clock` is ADWIN's rows between scans (the spec's
`clock` is the clock column); `window_size` is KSWIN's count of rows (everywhere else a span of the
clock, with `window_rows` the count: `spec.rs:2906-2908` states the rule); `drift_threshold` is DDM's
standard deviations (the spec's `drift_threshold`, refused for DDM, is Page-Hinkley's summed excess).
They are river's names, taken by the build of task 508, not by a decision of the user's.

First principles. Inside one spec a word means one thing; a second library's vocabulary is a mapping
the docs give, not a second meaning.

Fix. `scan_every_rows`, `window_rows`, `n_sigma` (or `drift_sigmas`), each documented with river's
name; refuse the river spelling naming the new one (`RENAMED_WHERE_EXPECTED`'s pattern). Pre-release,
so no alias is owed.

### P3-15 PRINCIPLE (low): `ewm_moments` refuses `window_size` on a spec with no clock, where every other kind reads it as rows

`crates/rheon-polars/src/spec/moments.rs:292-306` against the rule every other `window_size` states
("a number of the clock column's units (rows when the spec has no clock)": `spec.rs:1721-1723`,
`:1768-1770`, `:1910-1912`, `:2028-2030`, `:2165-2167`). The reason, never stated, is that without a
clock this kind's lags and `window_rows` count learned rows and the row clock counts every accepted
row. Fix: take it as the row clock's units like the rest, or say that reason in the refusal.

### P3-16 TEST: the registry test decides five switches for each kind; the switches and settings added since are decided nowhere

`tests/test_model_registry.py:426-452` (`max_error_inflation`, `emit_error_inflation`,
`emit_influence`, `emit_se_coef`, `emit_robust_se`, each against every kind, "not left refused by
default").

Missing, each the hole a finding above came through: `emit_specification`, `emit_tails`,
`emit_white`, `emit_arch_lm`, `emit_spiegelhalter`, `emit_calibration`, `emit_breaks` (P3-3, P3-7);
`emit_cooks_distance`, `emit_dfbetas` beside each of `constraints`, `prior_weight`, `evidence`,
`coef_sum` (P3-6, P3-10); `embargo`, `label_clock` and a formula target (P3-1); `max_state_bytes` on
the spec and in the model block, alone and beside each diagnostic cap, and that a kind takes the key
exactly where `takes_model_max_state_bytes()` says (P3-4, P3-5, P3-9); `min_settled_frac`'s words and
`half_life` refused exactly where `decays_nothing()` says (P3-8); `horizon_rows` beside each
diagnostic (P3-2). A Rust twin for the lists (as `kinds_tests` and
`clock_fields_are_exactly_the_fields_that_take_a_duration` are) so `cargo mutants` sees them.

### P3-17 TEST: no test holds "a null value carries a reason" for every kind (M12-10's pointer, settled)

The layer has no such rule or check: the reasons are one `Enum` in `stream.rs:860-957`, each kind's
waits are mapped in `stream/any_model.rs`, and `tests/test_readiness.py` holds "each null row says
why" for four kinds. Add the contract to the registry: for every kind in `ModelKind::KINDS` that
predicts a target, a short stream through a bank from row 1, asserting on every row that a null
`pred_<t>` (the target and features present) has a non-null `withheld_reason`. `ar` and `sarima` fail
it today (M12-10).

### P3-18 TEST: `spec_ext.rs`'s three accumulators are held in Rust to themselves alone

`crates/rheon-core/src/spec_ext.rs:384-469`: a zero-weight invariance, a subset identity and a direct
formula. No value against an oracle (the statsmodels checks are Python's, which `cargo mutants` does
not see), neither side of `n_kish > L + 1` (`:167`) or `n > q + 1` (`:311`), no decayed case, no
`clear_lags`, no overflow guard (`:144-147`, `:241-247`). Add `crate::oracle` cases (the auxiliary
regression's `R²` by the LU solve) on both sides of each threshold, and the horizon cases of P3-2.

### P3-19 DOC: refusals that give no reason, or one that is not true

- `spec/models.rs:2326-2370`: five of `evidence`'s six refusals say only "cannot be combined with"
  (`constraints`, the bounds, the priors, `ridge_scale="sum"`). State each: for example, the evidence
  fixed point reads the count of well-determined parameters `γ = Σ λᵢ/(λᵢ + α)` from the unconstrained
  Gram's spectrum, which a constraint or a bound changes.
- `spec/models.rs:2636-2642`: "linear equality constraints and slope bounds solve different systems"
  describes the code, not the problem (one QP holds both). Say what is not built.
- `spec/diagnostics.rs:760-764`: "max_state_bytes does not apply to X, whose state has a fixed size for
  its parameters" is false for `kmeans` under `warm_span` (rows held to a fixed 256 MiB no key reaches:
  M19-7.2's pointer, settled: `kmeans` has no `max_state_bytes` field at all, `spec.rs:927-1005`), and
  for `lasso`, `ew_class`, `marginal` and `rcov`, whose rings and holds are sized by `window_budget`,
  `bin_budget`, `refit_budget` or `block_rows`. Name the key that does bound the kind's state. `kmeans`
  takes the key under P3-9's resolver.
- `spec/models.rs:648-705` (`kmeans`' `centers`): "centers has 3 rows, expected n_clusters (4)" and
  four more are not in the layer's shape (what it must be, what it is, the remedy).

### P3-20 DOC: one problem said twice, and two words for one state

`spec/diagnostics.rs:642-653` and `spec/diagnostics_ext.rs:174-182` both refuse `robust_se_lags`
without its switch, in different words ("is false", "is off"), so `render_refusal`'s de-duplication
keeps both and the reader sees "2 problems". `diagnostics.rs:645`, `:660`, `:755` say a switch "is
false" where every other refusal says "is off".

### P3-21 DOC: comments the code has left

`spec.rs:2696-2698` ("There is no log loss here ... which §11a's B4 rule forbids": `log_loss` is a
streaming metric since, `metrics.rs:24`); `:219-224`, `:645-648` (`gram_threads` "absent is one";
`kind.rs:294-316` makes absent `"auto"`); `:516-518` (`refit_budget` "absent is 256";
`REFIT_BUDGET_MIB` is 320); `:2727-2728` (`conformal_p_window_rows` "default 1000";
`conformal.rs:139-156` is `ceil(10·half_life)` on a row clock); `kind.rs:198-203` (`has_coef`'s list is
14 of 22) and `clock.rs:816-822` (`is_unsupervised`'s is 11 of 14); `models.rs:1654-1656` (`deco`'s
comment sits over `bocpd`'s arm).

## Pointers from earlier parts, settled

- **M9-1 / M10-1 / M10-9** (influence and robust SE beside `constraints`, `prior_weight`, `evidence`;
  Cook's `k_slot`): confirmed, P3-6.
- **M12-10** (a spec-level rule that a null value carries a reason): there is none; P3-17.
- **M19-7.2** (`takes_model_max_state_bytes` leaves out `kmeans`): confirmed and wider. `kmeans` has no
  such field, so both the model block's key and the spec's are refused, the second with a false
  reason; P3-19, and P3-9 for the fix.
- **M18-2** (feature KS under a raised cap): confirmed by the same reading; one instance of P3-9 (c).

## Pointers for later parts

- X3, P4a: `max_held_rows` (`spec.rs:3024-3027`) is `None` by default, "holds any number": the rows a
  `label_clock`, an `embargo` on a clock or a formula target holds are the data's to number and have no
  default cap. In 2.0.0 already.
- X2: the row counts that are defaults in this layer, each owned by its model's part: `min_weight` 3
  (`marginal`, `deco`), 1 (`bocpd`), `k + 1` and `k + fit_intercept` (`spec.rs:3384-3480`, M10-7);
  `conformal_p_window_rows` 1,000 (M18-9); `NW_LAG_CAP` 64 (a cost cap with a notice, not a start).
- X4: `docs/OUTPUTS.md:108` says `withheld_reason` has eleven values; the `Enum` has eleven, twelve
  (`holt` with a multiplicative season) or thirteen (`gmm`). `docs/DIAGNOSTICS.md:784-845` needs rows
  for ARCH LM, White and Spiegelhalter (P3-2). Two schemes name a cadence's row count:
  `max_rows_between_<x>s` (solves, snapshots, PCAs, prunes, coefs) and `<x>_every_rows` (`update`,
  `split_merge`, `permute`, `rank`), both in 2.0.0.
- M1 / P4: `CheckCfg::of` (`checks.rs:230-245`) gives a non-Gaussian `kalman` the least-squares
  CUSUM absorber measured on the linear filter.

## Checked and found sound

- `Refusals` and `render_refusal`: every problem at once, a stop where later checks read what an
  earlier one refuses, identical lines said once, the spec's name and the kind's stripped.
- No refusal, notice or warning in the part cites a plan section, task, review or record; two notices
  link `docs/DIAGNOSTICS.md`, a guide.
- `Spec::check` runs `validate` and then builds every instance, so a model's own check that `validate`
  ran under one decay only (`ddsketch`, `isotonic`, `pca`, `gmm`, `spectral`, `ar`, `vector_ar`, `dcc`,
  `dist_fit`) is still met for every instance of a grid.
- `decays()`: `lam` in `(0, 1]`, an empty grid, non-positive and NaN half-lives, two spellings of one
  half-life named by both; the kinds whose absent `half_life` is `inf`; `decays_nothing()` against each
  kind's own refusal of `half_life` (the eleven and `corrchange` without `scalar` agree).
- `num_label` (zero, the scientific range, `-0.0`); `first_duplicate` by value.
- `horizon()`, `nw_lags()`, the lag cap and its notice's figure (`asked·121·8/1e6` at 10 features),
  `2·ceil(embargo)`; `horizon_rows` held to `MAX_LAG / 2`; `ljung_box_lags` against the skipped lags.
- `window_half_life`: the row form `ln 2 / ln((n+1)/(n−1))` at the cut weights' Kish size and the clock
  form `κ / tanh(κW/2)`, re-derived; its test sums the weights one by one.
- `fit_memory`, `level_absorber`, `ready_memory`, `diagnostic_decay` (a `lam`'s fourth root by two
  square roots) for the 2.0.0 kinds and `holt`'s season.
- `hawkes`: the kernels' two forms, duplicate half-lives, the range `4e-309 .. 3e307` (`ln 2 / h`
  normal and finite), the two windows, the byte checks at the call.
- `kalman`'s observation checks: family and link pairs, Tweedie's power, `dispersion` against
  `obs_var`, `q` required off the Gaussian identity case, the Merwe scale `α²(k + κ) > 0`, `share_p`,
  `forecast_spans`, `emit_loglik`/`emit_mahal`, the square-root form.
- `drift_kind` and `drift_options`: a key the kind does not read, each range on both sides
  (`drift_tests`), the byte check at the call, `DriftKind::name` against `NAMES`' order.
- `conformal`: scalar and list forms, sorted and unique levels, the rate, the p-value's two windows,
  the ring count (`m · combos + forecast slots` an instance).
- `emit_metrics`: the list's words, `pinball`'s levels, `log_loss` on binary fits only, the interval
  scores needing `conformal`.
- `label_clock`'s own rules; `check_feature_sets`; `shrinkage_of` (square, symmetric, the packed lower
  triangle) and Ledoit-Wolf under a window; `ew_cov`'s statistics and `pca`; `ew_class`'s priors and
  regularizers; `marginal`'s bins, `window_lags` and its cost sentence (`(base + more)/base`).
- `ewm_moments`' terms: ordered maps kept in the spec's order, a leg read as a feature first so a
  column named with `@` is whole, the lag's value checked by the model.
- `CLOCK_FIELDS` and `clock_spans` cover every span field added (each walked by
  `every_clock_field_is_walked`); `kernel_decays` as a rate refuses a duration with the reason.
- `Checks`: `new`, `fits` and `read` agree on each accumulator's shape and order with `value_names` and
  `value_count`; a zero-weight row only ages (`wd`), a not-ready instance folds the twin fits and the
  feature health alone; `WhiteTest::lm`'s column map for a feature subset (`pair_col`'s offset
  `lo·k − lo(lo−1)/2`).
- `spec_ext.rs`: ARCH LM's ring takes no zero-weight row and clears at a break; Spiegelhalter's
  denominator decays by `λ²`, which keeps `Var(z) = 1`; statsmodels 0.15's `het_white` has
  `interaction_terms`, as the docs claim.
- Lens 552: no fixed row count is introduced by the layer itself beyond the defaults listed for X2.
  Lens 537: the layer's own states (the diagnostics') are each capped or shape-fixed; the gaps are
  P3-9, P3-11 and the held rows pointed to X3.
