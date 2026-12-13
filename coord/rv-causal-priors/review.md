<!-- kind: record -->
# Whole-Project Code, Theory and Performance Review (2026-12-11)

*Scope:* A review of `rheon` on `main` at commit `47f024631e40c12147b62c4dae8dc316fba29e4e` (version 2.1.0): the crates, `python/rheon/` and the guides, read for errors in code, in theory and in performance, and for solutions, boundaries, settings and defaults that an argument from first principles answers better. No code was changed. This record holds the findings. [REVIEW-2026-12-11-RUNS.md](REVIEW-2026-12-11-RUNS.md) holds what was run on a built copy of the library and what each run showed. [REVIEW-2026-12-11-COVERAGE.md](REVIEW-2026-12-11-COVERAGE.md) holds what was read, what was checked and found sound, and the leads that were not followed to an end. The review was updated on 2026-12-12 for the 29 commits `main` gained after that commit: every finding below now has a line that says how it stands at `52bab89`, and [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md) holds 33 new findings in the new code. The 26 commits `main` gained after `52bab89`, to `2e11f39`, were then given the same deep look as one combined change, and [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md) holds it: 42 more findings in the new code, and how each finding below stands at `2e11f39`. Five findings below have a line that says what those commits did to them.

*Status:* As the reviewers wrote it on 2026-12-11, with a line added under each finding on 2026-12-12 ("At `52bab89`"), a column added to the two tables, and the paragraphs and the section that say they were added then. Five findings also have a line "At `2e11f39`", from the extension of the same day. The text of every finding is as first filed. Nothing here has been acted on and no finding has been put to the owner. Where a finding touches a recorded decision, its "On record" line names the record and says what evidence is new.

## How the review was done

1. **First pass, by reading.** Seventeen reviewers each took one area of the code at that commit, with `CLAUDE.md`, the plan, the design records and the earlier reviews at hand, and filed findings in one fixed layout. Fifteen of them finished before a built copy of the library was ready, so their checks are by reading, by derivation, or by re-implementing the cited arithmetic in numpy.
2. **The build.** The library was built from the repository's lock files with the project's own `dev-wheel` profile (the build record is at the top of the runs record).
3. **Runs.** Five verifiers then took 53 of the first pass's findings, among them every one filed High, and ran each through the public Python API, to confirm, correct or refute it. Two more reviewers (areas GAP and GAP2) covered parts the first pass had not reached and ran their checks on the built copy as they went. The lead re-ran three results with scripts of its own: GAP-01, EWR-01 with RUN-01, and EWR-02.
4. **No repeats.** The reviewers had the 2026-12-05 review's table (branch `docs/review-2026-12-05`, not on `main`) and the records on `main`, and were told to leave out what those already hold. A finding that reopens a recorded decision says so and gives the new evidence.

## How to read a finding

Every finding has the same lines: severity and confidence, how it was checked, where the code is, what the code does, the argument from first principles, when it shows up, the better answer, what the change would cost, and what the records already say.

**Checked** uses four words:

| word | what was done |
|---|---|
| read | the code was read, and nothing was computed |
| derived | the result was worked out on paper from the code as read |
| reproduced | the reviewer re-implemented the cited arithmetic (numpy) and ran that; it tests the formula, not the library |
| run | the built library itself was run, through the public Python API |

**Three bold lines** may follow the "Checked" line of a finding. They were added after the runs: *Run on the built library* (what the run showed, with a link to its full record), *Corrected by the run* (what in the finding's text the run showed to be wrong), and *Severity after the run* (where the run moved it). Where they differ from the text beneath them, they are right, and the text beneath stands as first filed. Phrases such as "not run" or "the lab test" in a first-pass finding date from before the build; "the lab" there is the built copy.

**A fourth bold line, *At `52bab89`*,** was added on 2026-12-12, when the review was updated for the 29 commits `main` gained after `47f0246`. It says whether the finding stands at the newer commit, how that was checked, and where the cited code is now. "Identical" in it means that the finding's script, run unchanged, printed the same bytes under the build at `47f0246` and under a build at `52bab89`. A script named there without a folder is the one named in that finding's section of the runs record, and the two builds' outputs are in `scratch/upd-status-a/` and `scratch/upd-status-b/`. "New code" in it says what the finding means for code that did not exist at `47f0246`.

**A fifth bold line, *At `2e11f39`*,** is under five findings only: the ones that the 26 commits `main` gained after `52bab89` fixed in part or widened, or whose cited code they rewrote. It was first written from a reading of those commits and is now from the extension's runs at `2e11f39`, except where it says it is by reading. A finding without that line stands there as at `52bab89`: its script gave the same result under builds of both commits, or its cited code was read at both. The line for every finding is in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md).

**Severity:** Critical is silently wrong results, look-ahead, or a crash, in ordinary use. High is wrong in a plausible configuration, or a default or solution clearly worse than a principled alternative, with a material effect. Medium is real but narrow, or a moderate gain. Low is cosmetic, documentation, or a small gain. The tables give the severity after the runs.

**Paths.** `crates/...`, `python/...` and `docs/...` are paths in the repository at `47f0246`, and so are the line numbers (each finding's "At `52bab89`" line gives the place at the newer commit where the code moved). `scratch/<area>/<name>` and `census/<name>` name the review's working files: the scripts and their saved outputs. They are not in the repository, because hard rule 1 keeps archives and tool output out of it and the gate lints every Python file in it. The lead's three scripts are printed in full in the runs record; the rest were handed to the owner with the review, outside the repository.

**Ids.** This review's ids are the area prefixes in the table below, and RUN-01 to RUN-10 for what the runs turned up on the way. `PERF-01` to `PERF-06` here are not the `PERF-01` to `PERF-14` of the 2026-12-05 review. HSP, BRK, FAC, SSP, MEM and INV are the ids of [the update](REVIEW-2026-12-11-UPDATE.md).

## Summary

99 findings, and 10 further items met during the runs.

**Update of 2026-12-12.** `main` gained 29 commits after the commit reviewed here. All 99 findings and all 10 items stand at `52bab89`: none was fixed, and every finding's script gives the same numbers under builds of both commits. The same look at the new code found 33 new findings, two of them High. While the update was being written `main` gained 26 more commits, to `2e11f39`. Those were then built and run too, as one combined change: none of the findings is fixed, three on the trees are fixed in part ([TREE-06](#tree-06), [TREE-07](#tree-07), [TREE-09](#tree-09)), one is wider ([BANK-04](#bank-04)), and the new code has 42 more findings, 5 of them High, in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md). See [The update of 2026-12-12](#the-update-of-2026-12-12) and [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md).

| Severity after the runs | Findings | Run on the built library | Not run |
|---|---:|---:|---:|
| High | 18 | 18 | 0 |
| Medium | 44 | 30 | 14 |
| Low | 37 | 13 | 24 |
| **Total** | **99** | **61** | **38** |

A finding whose severity depends on the configuration is counted under the first severity its table row names.

- **No finding was refuted by its run.** 35 were corrected in some detail: a number, a claim that nothing warns, a line reference, or the size of the proposed fix. The corrections are in the findings' bold lines.
- **All 22 findings filed High were run, three of them in part.** 18 stay High, some with a stated condition. Four were lowered: LIN-01, STR-02, GLM-02 and VOL-02. One finding was raised, PY-07, from Low to Medium.
- **None is filed Critical.** GAP-01 is look-ahead, which the scale calls Critical in ordinary use. It needs a particular configuration (a column `coef_prior` fed from an upstream fit that is not delayed as the child is, under a per-row `label_clock`), so it was filed High. It is the one finding against a hard rule, and it is listed first below.
- **38 findings were not run on the library.** Their "Checked" line says read, derived or reproduced, and nothing more should be taken from them than that.

| Area | Ids | Findings | Run on the built library |
|---|---|---:|---:|
| [EW-ridge and the linear solver](#area-ewr) | EWR | 5 | 4 |
| [The other linear models: `rls`, `lasso`, bounded fits, robust standard errors](#area-lin) | LIN | 7 | 3 |
| [Priors, clocks and label timing](#area-gap) | GAP | 3 | 3 |
| [The streaming layer: how rows reach a model and how outputs leave it](#area-str) | STR | 5 | 5 |
| [Model bank, spec layer, saved state and threading](#area-bank) | BANK | 5 | 3 |
| [Data layer: saved state, spec validation, merges and bars, the Python boundary](#area-gap2) | GAP2 | 6 | 5 |
| [Time, decay, windows, weights and the model contract](#area-time) | TIME | 4 | 3 |
| [State-space and time-series models](#area-ts) | TS | 5 | 2 |
| [GLMs, robust and quantile regression, gradient learners, calibration and conformal prediction](#area-glm) | GLM | 5 | 3 |
| [Volatility, point processes, distribution fits and special functions](#area-vol) | VOL | 6 | 3 |
| [Covariance, shrinkage, PCA, dependence, correlation-change tests and kernel RLS](#area-cov) | COV | 5 | 3 |
| [Regimes, clustering, change-point and drift detection, sequential tests](#area-reg) | REG | 6 | 5 |
| [Online trees, ensembles, anomaly forests, bandits and sketches](#area-tree) | TREE | 13 | 4 |
| [Window operations, formulas, merges, refresh, bars, runner and CLI](#area-win) | WIN | 3 | 3 |
| [Python statistics and toolkits: forecast evaluation, `gram`, `corr`, `sim`](#area-py) | PY | 10 | 6 |
| [Performance: where per-row time and memory go](#area-perf) | PERF | 6 | 1 |
| [Census of constants, tolerances and defaults](#area-cen) | CEN | 5 | 5 |
| **Total** | | **99** | **61** |

## The findings that matter most

In the order a user would feel them. Every number here is from a run of the built library unless it says otherwise.

1. **Look-ahead through a column prior under `label_clock`** ([GAP-01](#gap-01), High). A child fit under a per-row `label_clock` that takes its `coef_prior` from a column, where the column is the per-row `coef` of an upstream fit that is not delayed in the same way, learns from labels that are not yet known. In the lead's check, adding 1,000 to one label at a time moved 102 of the child's predictions at rows before that label was known, the first of them 40 clock units early. With the upstream under the same `label_clock`, with a constant delay, or with `embargo`, no cell moved. The delay check exists for `prior_from` and holds there; a column prior has no such check.
2. **The first predictions `ewridge` serves are several times noisier than its gate says** ([EWR-01](#ewr-01), [RUN-01](#run-01), [RUN-02](#run-02), [STR-04](#str-04)). The default gate reads the in-sample leverage `edf/n_kish`, where the variance at a row the fit has not seen goes as `edf/(n - edf - 1)`. At the defaults with 10 features the first rows served have root-mean-square error 7.5, 3.4, 1.9 and 1.4 noise standard deviations. Under `half_life=inf` with any ridge above 0 the first served row is an exactly determined fit, at 25 to 123 noise standard deviations. The predictive form of the same statistic serves its first row at 1.40 to 1.43. Raising the gates does not clean `sigma`, which is fed from the model's own floor whatever the gates are set to, so `zscore`, `se_coef` and the drift scale read too wide for hundreds of rows.
3. **The default ridge is an absolute number** ([EWR-02](#ewr-02), [GLM-02](#glm-02), [LIN-02](#lin-02), [RUN-05](#run-05)). `ridge = 1e-6` with `standardize` off keeps 0.99 of the true slope at feature scale 1e-2, 0.90 at 3e-3, 0.50 at 1e-3, 0.08 at 3e-4 and 0.01 at 1e-4 in `ewridge`, and `huber` and `quantile` lose the same share (0.46 and 0.50 at 1e-3). With `standardize=True` or `ridge=0`, predictions agree across every scale from 1e-5 to 1e4 to about 3e-14, so a ridge relative to the features' own scale is the whole fix. A `ReadinessWarning` fires once the data's share falls under one half, but a shrink of 10 to 50% is silent, and the notice can never fire under `half_life=inf`. On such a fit the robust standard errors describe least squares, not the coefficients beside them: 1.3, 2.0 and 5.1 times the true spread at feature standard deviation 2e-3, 1e-3 and 5e-4.
4. **Choosing or averaging over a half-life grid** ([STR-01](#str-01), [STR-02](#str-02), [STR-03](#str-03)). `emit_selected` ranks the slots by errors averaged over each slot's own memory, so the shortest half-life wins by noise: on a stationary stream 41% of rows are served from it, and the excess error is 193.7 against 2.4 when every slot is scored over one common memory. The default average (`average_eta = 1`) is worse than hard selection, 233 against 194. Under `min_weight=100` the selected prediction is null on 2,768 of 4,890 rows while other slots predict.
5. **`kalman` on an irregular clock** ([TS-01](#ts-01), [RUN-10](#run-10)). Drift is charged as `q * D^2` for a gap `D`, which matches a half-life only at regular spacing. At half-life 50 the filter keeps 0.74, 0.10 and 0.03 of its information across gaps of 5, 25 and 50; after a gap of 200 its excess error is 29 times that of `rls`. `gap_cap` bounds the loss, but the caps in the project's own examples are well inside the costly range, and a run of null targets has no cap at all.
6. **The forecast comparison tests reject a true null far too often** ([PY-01](#py-01), [PY-02](#py-02), [LIN-03](#lin-03)). `giacomini_white(horizon=h)` keeps `lags=0`: at 500 rows it rejects a true null on 50.9% of streams at horizon 5 and 85.8% at horizon 20. `lags=2h` brings that to 5.5 to 8.5%. Reading the statistics of `diebold_mariano` against fixed-b critical values holds the level better than the normal reading (5.2 to 8.3% against 7.0 to 15.1%). The same Bartlett weights at `2h` lags under-read a slope's standard error by 9 to 11% on a persistent feature.
7. **`ftrl` under a half-life predicts rare events several times too often** ([GLM-01](#glm-01)). The prior does not age and the evidence does. At half-life 100 a 5% event is predicted at 17.0% and a 1% event at 14.5%. The setting the how-to recommends (`beta=0.1, l2=0`) still reads a 1% event as 3.1%.
8. **Change-point and drift defaults** ([REG-01](#reg-01), [REG-02](#reg-02), [REG-03](#reg-03)). `bocpd` keeps one prior mean for life, so once the level has moved away from the first rows it stops dating changes: on a staircase of equal steps it dates the first four and none of the last four. Page-Hinkley's defaults catch none of 300 tripled-noise changes at half-life 50. The six drift detectors' defaults sit at false-alarm rates from none to one per 463 healthy rows.
9. **Trees and bandits on the data's own scale** ([TREE-01](#tree-01), [CEN-01](#cen-01), [TREE-02](#tree-02), [TREE-03](#tree-03)). Under `merit_preprune` the Hoeffding tree classifier's tie rule splits pure noise on 200 of 200 streams once two features are scored. The bandit's `ridge = 1.0` is in the features' squared units and is never forgotten, so at feature scale 1e-3 it does no better than ignoring the context. Its `alpha = 1.0` is in the reward's unit: no learning at reward scale 0.001, and a lock on the worse arm in 14 and 27% of closed-loop runs at scales 1 and 10 (the lock-in rates are from a numpy copy that matched the library pull for pull). The regression tree's observer radius `0.25` leaves a small-scale feature with a three-leaf tree.
10. **Covariance shrinkage toward `mu * I`** ([COV-01](#cov-01)). One feature in units 100 times larger makes `ew_cov` read a true correlation of 0.9 as 0.11 to 0.14, and the small feature's `std` 6.5 times too large, while the reported `shrinkage` stays near 0.01.
11. **`ewm_quantile` is accurate relative to zero** ([WIN-01](#win-01)). The median of a price near 100 with standard deviation 0.05 reads 99.4975 or 100.4975, ten standard deviations from the truth. Centring first is off by 0.004 standard deviations.
12. **`rcov`'s automatic bandwidth** ([VOL-01](#vol-01)). It is set from a noise-contaminated integrated variance, so at a noise-to-signal ratio of 1e-2 the realized kernel reads 1.29 times the true integrated variance at 4,680 rows and 1.65 times at 23,400, getting worse with more data. At a ratio of 1e-4 the effect is nil.
13. **Performance at the defaults** ([CEN-04](#cen-04), [PERF-01](#perf-01), [BANK-03](#bank-03), [RUN-06](#run-06)). `half_life=inf` solves on every row: `half_life=1e15` gives predictions within 0.09 of the fit's own estimation error and runs 2.4, 4.5 and 8.7 times faster at 5, 20 and 50 features. At half-life 100 the solve is 60 to 77% of a row at 20 to 50 features on the test build. The default chunk of 100,000 rows peaks at 1.4 GiB at 500 columns and 2.9 GiB at 1,000. A `garch(dist="t")` series that never starts costs about twenty times a normal one.

**Added on 2026-12-12.** The code that `main` gained after this review has a list of its own, in [the update](REVIEW-2026-12-11-UPDATE.md#the-new-findings-that-matter-most). Its first item is a hard-rule matter: a state saved before the upgrade by a clocked spec with an `embargo` and the break, specification or robust standard error diagnostics on is refused at the newer commit as damaged.

## Patterns across the findings

Most of the findings are instances of seven patterns. A change made at the pattern's level would answer several at once.

### A. Absolute constants in the data's units

A default that is a plain number works at the scale its author tested and fails quietly at another. `rheon`'s inputs span about ten orders of magnitude between a one-second return and a price level, and `standardize` is off by default. Each of these is fixed by stating the constant relative to a scale the model already tracks.

| Constant or default | Its unit | Finding |
|---|---|---|
| `ridge = 1e-6` (`ewridge`, `huber`, `quantile`) | feature units squared | [EWR-02](#ewr-02), [GLM-02](#glm-02) |
| jitter of `eps * trace/k` on every diagonal entry | the mean diagonal, so the largest feature's units squared | [EWR-03](#ewr-03) |
| readiness floor compared with the raw weight sum; `grace_period` in raw weight | the weights' unit | [EWR-04](#ewr-04), [TREE-07](#tree-07) |
| absolute floor on the bounded solver's tolerance | the target's units | [LIN-01](#lin-01) |
| lasso penalties | the target's units | [LIN-05](#lin-05) |
| bandit `ridge = 1.0` and `alpha = 1.0` | feature units squared; the reward's unit | [CEN-01](#cen-01), [TREE-02](#tree-02) |
| `krls` `gamma = 1/k` | inverse feature units squared | [CEN-02](#cen-02) |
| `gmm` `reg_covar = 1e-6` | feature units squared | [REG-05](#reg-05) |
| regression tree observer `radius = 0.25` | feature units | [TREE-03](#tree-03) |
| half-space trees `limits = (0, 1)` | feature units | [TREE-08](#tree-08), [RUN-09](#run-09) |
| shrinkage target `mu * I` | one variance for every feature | [COV-01](#cov-01) |
| `ewm_quantile` accuracy relative to zero | the level, not the spread | [WIN-01](#win-01) |
| Page-Hinkley `drift_threshold = 20`, `sgd` `learning_rate = 0.01` | fixed, whatever the half-life | [REG-02](#reg-02), [GLM-03](#glm-03) |
| `corr.nearest` `max_iter = 100` | fixed, whatever the size | [CEN-03](#cen-03) |

The census ([CEN](#area-cen)) lists the rest, with the constants that were checked and found to be relative already.

### B. Large-sample statistics read at small samples

A half-life keeps the effective sample small for the life of the stream, so a statistic that is right as the sample grows is read where it is not yet right: the warm-up gate's in-sample leverage ([EWR-01](#ewr-01)), `sigma` folding warm-up errors at face value ([STR-04](#str-04)), AIC for `ar`'s order ([TS-02](#ts-02)), the Hoeffding radius against a null merit of order `1/n` ([TREE-04](#tree-04)), the jump statistic's window bias ([VOL-03](#vol-03)), plug-in mutual information ([COV-02](#cov-02)), and `ssc` as a minimum over bins ([PY-04](#py-04)).

### C. Decay and irregular clocks

Where one part of a model ages on the clock and another does not, an irregular stream separates them: `kalman`'s drift ([TS-01](#ts-01), [RUN-10](#run-10)), `ftrl`'s prior against decayed evidence ([GLM-01](#glm-01)), a prediction under `prior_weight` made at the weight of the last learned row ([GAP-02](#gap-02)), `ewm_mean` on a value that stands until the next row ([WIN-03](#win-03), [RUN-08](#run-08)), discounted LinUCB's width ([TREE-10](#tree-10)), and the solve schedule's jump at `half_life = inf` ([CEN-04](#cen-04)).

### D. Tests whose stated level is not their level

[PY-01](#py-01), [PY-02](#py-02), [LIN-03](#lin-03) (HAC at short bandwidths), [STR-05](#str-05) (`ljung_box` on the raw residual), [TIME-02](#time-02) with [REG-04](#reg-04) and [RUN-04](#run-04) (sequential `corrchange`), [TIME-03](#time-03) (KS under serial dependence), [REG-03](#reg-03) (drift detectors), [VOL-02](#vol-02) (GARCH's start gates under heavy tails), [TREE-01](#tree-01), [TREE-12](#tree-12) and [COV-03](#cov-03).

### E. Selection and averaging over a grid

[STR-01](#str-01), [STR-02](#str-02) and [STR-03](#str-03): slots are compared on scores that do not share a memory, and the average does not use how much evidence the scores hold.

### F. Per-row work that the output does not need

[CEN-04](#cen-04), [PERF-01](#perf-01), [PERF-02](#perf-02), [PERF-03](#perf-03), [BANK-01](#bank-01), [BANK-02](#bank-02), [BANK-03](#bank-03), [TIME-01](#time-01), [TIME-04](#time-04), [TS-03](#ts-03), [GLM-04](#glm-04), [VOL-04](#vol-04), [REG-06](#reg-06), [COV-04](#cov-04), [LIN-06](#lin-06), [LIN-07](#lin-07), [PY-05](#py-05), [PY-09](#py-09) and [RUN-06](#run-06). Of these, only CEN-04, PERF-01, BANK-01, BANK-03 and RUN-06 were timed or measured for memory on the build, and the timings are relative (see [Limits](#limits)).

### G. Text that says something the code does not do

[EWR-05](#ewr-05), [STR-05](#str-05), [TS-05](#ts-05), [GLM-05](#glm-05), [COV-05](#cov-05), [TREE-08](#tree-08), [PY-08](#py-08), [PY-10](#py-10), [WIN-02](#win-02), [GAP2-06](#gap2-06), [RUN-03](#run-03) and [RUN-08](#run-08).

## What held when run

The review ran the library's two central guarantees and its state handling as hard as its time allowed, and found no failure. The detail is in the runs record and in the coverage record's "Checked and found sound" sections.

- **Chunk invariance, bit for bit.** 45 specs at 3,000 rows, six comparisons each (270 comparisons), and every one of the 49 model builders at basic settings: no differing bit.
- **No look-ahead under `embargo`, `label_clock` and `prior_from`.** 34 specs perturbed one label at a time: no output moved before a label's learn row, and four controls built to fail all failed. GAP-01 above is the one exception found, and it is outside those 34.
- **Rows of weight 0 learn nothing and move no clock** (16 cases, bit for bit).
- **Resume is bit for bit** for every model setting tried, about three dozen.
- **A damaged state file is refused cleanly:** all 29,585 truncations and 88,755 single-byte flips of one bank state, and about 114,000 mutations under a re-computed checksum, with no panic and no hang.
- **The earlier review's fixes hold:** THY-01, IMP-01 and IMP-02 of the 2026-12-05 review were tested by perturbation and no cell moved early.
- Also sound when run: the atomic state write, `merge`, the bars, `refresh_time` and `with_windows`, clock origin and unit, the blocked Gram, and the release of the GIL.

## Limits

- **38 of the 99 findings were not run on the library.** They are by reading, derivation or a numpy re-implementation.
- **Timings are relative.** The test build is the `dev-wheel` profile (no LTO, many codegen units, no AVX2 target features) on four shared cores under load. Ratios between two settings on the same machine are meaningful; absolute times and shares are not those of a shipped wheel.
- **Not everything was read.** Each area's "Not reached" list is in the coverage record. The core-only models (HAT, ARF, SGT, AMRules, bagging and boosting) were read in part and could not be run through the Python API.
- **No proposed fix was implemented.** Where a "Better answer" could be emulated from outside (a setting, a pre-scaling, a recipe), the run says so and gives its number. The others are arguments.
- **Severity is the reviewers' and the lead's judgment** on the scale above, not the owner's.
- **The update of 2026-12-12 re-ran scripts and re-read code; it did not re-derive findings.** A finding that the review only read was read again at the newer commit and not run. The update's own limits are in [its record](REVIEW-2026-12-11-UPDATE.md#limits).

## The update of 2026-12-12

On 2026-12-12 the owner asked for this review to be updated from a deep look at the commits made since it was completed. By then `main` had moved from `47f0246`, the commit read and run here, to `52bab89`: 29 commits. [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md) is the record of that work. What it changed in this record:

- **Every finding and every item met during the runs has a line "At `52bab89`".** All 99 findings and all 10 items stand. None was fixed, partly fixed or refuted by the 29 commits. A second build was made at `52bab89`, and each finding's script was run unchanged under both builds: 136 pairs of outputs, with every number a finding rests on the same in both.
- **One finding changed in size,** [CEN-05](#cen-05): the commits added a fourth copy of the constant that is one unit in the last place low.
- **Nine findings and items also bear on code that is new:** [LIN-03](#lin-03), [LIN-02](#lin-02), [TS-03](#ts-03), [TS-01](#ts-01), [RUN-10](#run-10), [GAP2-05](#gap2-05), [STR-05](#str-05), [STR-04](#str-04), [PERF-05](#perf-05). Their lines say how, after the words "New code".
- **The two tables below have a column "At `52bab89`".**
- **The text of each finding is as first filed.** Its line numbers are those of `47f0246`. Where the cited code moved, the new line gives the new place.
- **33 new findings in the new code,** two of them High, are in the update's record. They are not counted in this record's tables.
- **`main` moved again while the update was written,** to `2e11f39`, 26 commits after `52bab89`. Those commits were first read against every finding and then, when the owner asked, built and run as one combined change. No finding is fixed. Three are fixed in part: [TREE-07](#tree-07) by run (the split schedule now counts Kish rows in the trees, though not in `sgt`), [TREE-09](#tree-09) by run (the forests' default cap is now 64 MiB, the mechanism unchanged) and [TREE-06](#tree-06) by reading (one of the three rules, in part). [BANK-04](#bank-04) is wider by two new options. [LIN-03](#lin-03)'s cited clamp was rewritten and the finding holds, by run. Each of the five has a line "At `2e11f39`". Every line "At `52bab89`" and every other table cell speaks for `52bab89` only. The whole of it, with 42 new findings in the new code, is in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md).

The first version of this record had a section here headed "Main moved during the review". It covered, by reading only, the nine commits that arrived while the review ran. Those nine are among the 29, and the lines under the findings replace what it said.

This branch is still cut from `ecf36f0`, the ninth of the 29 commits. `main` was not merged into it, by the repository's rule for branches pushed from outside, so the branch is 20 commits behind `52bab89`, 46 behind `2e11f39`, and the tree these records sit in is older than the code the update describes.


## All findings

Severity is after the runs. A linked "run" opens that finding's section of the runs record. The last column was added by the update of 2026-12-12. It speaks for `52bab89`. Five cells also say what the 26 later commits did, from the extension's runs unless the cell says read.

| ID | Finding | Severity | Checked | At `52bab89` |
|---|---|---|---|---|
| [EWR-01](#ewr-01) | `ewridge`'s default warm-up gate reads in-sample leverage, so the first predictions served carry several times the noise | High | [run](REVIEW-2026-12-11-RUNS.md#run-ewr-01) | stands |
| [EWR-02](#ewr-02) | Default `ridge = 1e-6` is an absolute number while `standardize` is off, so features at the scale of a return lose most of their slope | High | [run](REVIEW-2026-12-11-RUNS.md#run-ewr-02) | stands |
| [EWR-03](#ewr-03) | The jitter ladder adds `eps * trace/k` to every diagonal entry, which erases small-scale coefficients on a mixed-scale collinear design | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-ewr-03) | stands |
| [EWR-04](#ewr-04) | The default readiness floor compares the number of unknowns with the raw weight sum, so readiness depends on the unit of the weights | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-ewr-04) | stands |
| [EWR-05](#ewr-05) | The `evidence` docstring states an absolute stopping rule; the code's rule is relative | Low | read | stands |
| [LIN-01](#lin-01) | The bounded solver's tolerance has an absolute floor in the target's units, so on a very small target it reports convergence with coefficients left on their bounds | Medium to High | [run](REVIEW-2026-12-11-RUNS.md#run-lin-01) | stands |
| [LIN-02](#lin-02) | Robust standard errors use a bread without the ridge, so on a ridge fit they describe least squares and not the coefficients beside them | High | [run](REVIEW-2026-12-11-RUNS.md#run-lin-02) | stands; also bears on new code |
| [LIN-03](#lin-03) | With a known horizon, Bartlett weights at `2h` lags under-read the standard error by about 10% on a persistent feature | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-lin-03) | stands; also bears on new code. At `2e11f39`: cited code rewritten, holds (run) |
| [LIN-04](#lin-04) | The lasso's default `tol = 1e-10` buys accuracy three to six orders below the coefficients' own standard error | Low | derived | stands |
| [LIN-05](#lin-05) | Lasso penalties are absolute numbers in the target's units, so one grid selects a different sparsity as volatility moves | Low | read, derived | stands |
| [LIN-06](#lin-06) | `rls` rebuilds `diag(A^-1)` with `k` forward substitutions per row for DFBETAS, three times the work a triangular inverse needs | Low | read | stands |
| [LIN-07](#lin-07) | The active-set solver refactorises the free block from scratch at every iteration | Low | read | stands |
| [GAP-01](#gap-01) | A column `coef_prior` under `label_clock` hands the fit labels that are not yet known | High | [run](REVIEW-2026-12-11-RUNS.md#lead-gap-01) | stands |
| [GAP-02](#gap-02) | Under `prior_weight` a prediction is made at the weight of the last learned row, not decayed to the row predicted | Medium | run | stands |
| [GAP-03](#gap-03) | The prior's delay check compares the delays but not everything their clocks are counted on | Low | run | stands |
| [STR-01](#str-01) | `emit_selected` ranks a half-life grid by errors averaged over different memories, so the shortest half-life wins by noise | High | [run](REVIEW-2026-12-11-RUNS.md#run-str-01) | stands |
| [STR-02](#str-02) | `average_eta = 1` ignores how much evidence the scores hold; the likelihood gives `eta = W/2` | Medium alone, High with STR-01 | [run](REVIEW-2026-12-11-RUNS.md#run-str-02) | stands |
| [STR-03](#str-03) | `pred_<t>__selected` is null on every row where the slot with the lowest `sigma` is withheld, although other slots predict | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-str-03) | stands |
| [STR-04](#str-04) | Under a long memory `sigma` is the plain mean of squared warm-up errors, so `zscore`, the drift scale and the ranking read too wide for hundreds of rows | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-str-04) | stands; also bears on new code |
| [STR-05](#str-05) | `ljung_box`, `breusch_pagan` and `ramsey_reset` fold the raw residual although the guide says the recursive one, and over-reject under a finite memory | Low | [run](REVIEW-2026-12-11-RUNS.md#run-str-05) | stands; also bears on new code |
| [BANK-01](#bank-01) | `"auto"` Gram threads counts every task as equal, so one narrow spec beside a wide one takes the wide Gram's threads away | Medium | [run in part](REVIEW-2026-12-11-RUNS.md#run-bank-01) | stands |
| [BANK-02](#bank-02) | A ridge grid in `rheon.gram.solve_subsets` pools every subset's Grams again for each ridge value | Medium | read, reproduced | stands |
| [BANK-03](#bank-03) | The default chunk is 100,000 rows at every width, so memory in flight grows with the columns read | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-bank-03) | stands |
| [BANK-04](#bank-04) | A default written out explicitly is refused as a different spec at load, and which defaults a state pins differs by setting | Low | [run in part](REVIEW-2026-12-11-RUNS.md#run-bank-04) | stands. At `2e11f39`: wider, two more options (run) |
| [BANK-05](#bank-05) | Text group keys are hashed a byte at a time on every row | Low | derived | stands |
| [GAP2-01](#gap2-01) | `bank.check()` fails with "a defect in rheon" for any spec with a one-sided coefficient bound or an infinite Huber cut | Medium | run | stands |
| [GAP2-02](#gap2-02) | One `fit_predict(DataFrame)` call cannot be interrupted, and an interrupt during it discards output the bank has already learned | Medium | read, run for timings | stands |
| [GAP2-03](#gap2-03) | Only the pipeline checkpoint syncs its directory, so the CLI's "commit strictly together" order is not safe across a power loss on two filesystems | Low | run (system calls traced), read | stands |
| [GAP2-04](#gap2-04) | Out-of-range and wrong-typed arguments at the Python boundary come back as raw conversion errors, or are quietly accepted | Low | run | stands |
| [GAP2-05](#gap2-05) | Values that cannot mean anything are accepted and yield a stream of nulls with no word; one Kalman case leaves `withheld_reason` null | Low | run | stands; also bears on new code |
| [GAP2-06](#gap2-06) | Whether a merged trade may use a quote stamped at the same instant is set by listing order, and the guide does not say which order is causal | Low | run | stands |
| [TIME-01](#time-01) | Hard windows of the eight snapshot models evict by subtraction, so accuracy falls with stream length and memory is one k-squared snapshot per row | Medium; Low on ordinary data | [run](REVIEW-2026-12-11-RUNS.md#run-time-01) | stands |
| [TIME-02](#time-02) | `sup_inflation` uses a 400-point quadrature that cannot resolve small tails, so Bonferroni-sized sequential levels are under-inflated | Low to Medium | [run in part](REVIEW-2026-12-11-RUNS.md#run-time-02) | stands |
| [TIME-03](#time-03) | The feature KS p-value is exact only for independent rows; on persistent features it rejects most of the time | Low | [run](REVIEW-2026-12-11-RUNS.md#run-time-03) | stands |
| [TIME-04](#time-04) | Each KS read copies and sorts both samples, O(W log W) per feature per row | Low | read | stands |
| [TS-01](#ts-01) | `kalman` charges drift as `q * D^2`, which is a half-life only at regular spacing; one gap in a dense stream discards most of what the filter knows | High, bounded by `gap_cap` | [run](REVIEW-2026-12-11-RUNS.md#run-ts-01) | stands; also bears on new code |
| [TS-02](#ts-02) | `ar` and `vector_ar` choose the order by the large-sample AIC at a sample size that a half-life keeps small | Medium at most | [run for `ar`](REVIEW-2026-12-11-RUNS.md#run-ts-02) | stands |
| [TS-03](#ts-03) | The fixed-lag smoother walks all `L` slots on every observation; composing the slots' maps makes the cost independent of the lag | Medium | derived, reproduced | stands; also bears on new code |
| [TS-04](#ts-04) | `kalman`'s horizon forecasts copy `P` once per horizon and allocate per target per row | Low | read | stands |
| [TS-05](#ts-05) | `holt.rs`'s header gives the damped-trend update the code no longer uses | Low | read | stands |
| [GLM-01](#glm-01) | `ftrl` under a half-life keeps a prior that does not age against evidence that does, so rare events are predicted several times too often | High | [run](REVIEW-2026-12-11-RUNS.md#run-glm-01) | stands |
| [GLM-02](#glm-02) | `huber` and `quantile` default to `standardize=False` with an absolute `ridge=1e-6`, so small-scale features lose their slope | Medium to High | [run](REVIEW-2026-12-11-RUNS.md#run-glm-02) | stands |
| [GLM-03](#glm-03) | `sgd`'s default constant `learning_rate=0.01` is tied to neither the half-life nor the number of features | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-glm-03) | stands |
| [GLM-04](#glm-04) | The conformal p-value scans its whole window with one `exp2` per stored score per row | Medium (performance; opt-in output) | read | stands |
| [GLM-05](#glm-05) | Two records state a formula or a figure the code no longer has | Low | read | stands |
| [VOL-01](#vol-01) | `rcov`'s automatic bandwidth reads a noise-contaminated integrated variance, so the realized kernel's bandwidth is too small | High at noise 1e-3 and above; nil at 1e-4 | [run](REVIEW-2026-12-11-RUNS.md#run-vol-01) | stands |
| [VOL-02](#vol-02) | GARCH's start gates assume a Gaussian fourth moment, so independent heavy-tailed returns pass the "GARCH effect" test more often than its stated level | Medium at defaults; High with an explicit `warm_rows` | [run in part](REVIEW-2026-12-11-RUNS.md#run-vol-02) | stands |
| [VOL-03](#vol-03) | `realized`'s jump statistic is biased upward by about 1.28/sqrt(W) in a window | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-vol-03) | stands |
| [VOL-04](#vol-04) | The GARCH family's per-row step makes about eight heap allocations for a 3 x 3 problem | Medium | read | stands |
| [VOL-05](#vol-05) | The scaled Bessel K's continued fraction takes 90 iterations just above its switch at x = 2 | Low | reproduced, read | stands |
| [VOL-06](#vol-06) | `dcc` targets its long-run matrix at the mean of z z', which is not the model's own long-run Q (Aielli 2013) | Low | reproduced, derived | stands |
| [COV-01](#cov-01) | `ew_cov` and `ew_class` shrinkage pulls toward `mu * I`, so one feature in other units wrecks `std`, `corr`, `partial_corr` and `mahal` | High | [run](REVIEW-2026-12-11-RUNS.md#run-cov-01) | stands |
| [COV-02](#cov-02) | The default `dependence` reading is plug-in mutual information, biased upward by 0.04 to 0.09 nats for independent columns | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-cov-02) | stands |
| [COV-03](#cov-03) | `rheon.corr.mp_edge` is the equal-weight edge; an exponentially weighted matrix read at Kish's `n` has a wider noise band | Low to Medium | [run in part](REVIEW-2026-12-11-RUNS.md#run-cov-03) | stands |
| [COV-04](#cov-04) | `ew_cov` refreshes its principal components on every row by default, an O(k^3) step beside an O(k^2) update | Low | read | stands |
| [COV-05](#cov-05) | The module header and the design record still say Chatterjee's xi breaks ties in `x` by arrival order | Low | read | stands |
| [REG-01](#reg-01) | `bocpd` goes blind once the level has moved away from the first rows: one prior mean, kept for life | High | [run](REVIEW-2026-12-11-RUNS.md#run-reg-01) | stands |
| [REG-02](#reg-02) | Page-Hinkley's default (`drift_delta = 0.5`, `drift_threshold = 20`) buys heavy-tail safety with almost all of its power | High | [run](REVIEW-2026-12-11-RUNS.md#run-reg-02) | stands |
| [REG-03](#reg-03) | The drift detectors' defaults sit at very different false-alarm rates, and two of them restart a healthy model every 500 to 800 rows | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-reg-03) | stands |
| [REG-04](#reg-04) | `sup_inflation`'s 400-point quadrature cannot resolve the tails `corrchange` asks it for | Low to Medium | [run in part](REVIEW-2026-12-11-RUNS.md#run-time-02) | stands |
| [REG-05](#reg-05) | `gmm`'s `reg_covar = 1e-6` is an absolute number in squared feature units and is also the identifiability test, so small-scale features never start | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-reg-05) | stands |
| [REG-06](#reg-06) | `gmm` allocates and refactorises on every row | Medium (performance) | read | stands |
| [TREE-01](#tree-01) | Under `merit_preprune` the Hoeffding tree's tie rule still splits pure noise as soon as two features are scored | High | [run](REVIEW-2026-12-11-RUNS.md#run-tree-01) | stands |
| [TREE-02](#tree-02) | The bandit's exploration constant `alpha = 1.0` is in the reward's unit, with no estimate of the reward's scale | High in a closed loop; Medium on a logged stream | [run in part](REVIEW-2026-12-11-RUNS.md#run-tree-02) | stands |
| [TREE-03](#tree-03) | The regression tree's observer radius `0.25` is an absolute feature unit; small-scale features get a coarse tree | High for small features only | [run in part](REVIEW-2026-12-11-RUNS.md#run-tree-03) | stands |
| [TREE-04](#tree-04) | The split-versus-null test uses the Hoeffding radius `1/sqrt(n)` where the null merit is O(1/n), and Gini's range is taken as 1 | Medium | reproduced | stands |
| [TREE-05](#tree-05) | Candidate thresholds are equally spaced between a feature's observed minimum and maximum | Medium | reproduced | stands |
| [TREE-06](#tree-06) | HAT and ARF classifiers lack three rules an earlier review fixed in the plain classifier (core-only) | Medium | read | stands. At `2e11f39`: fixed in part (read) |
| [TREE-07](#tree-07) | `grace_period` counts raw weight while the bound counts Kish rows | Medium | derived | stands. At `2e11f39`: fixed in part (run) |
| [TREE-08](#tree-08) | Half-space trees: the score's scale is set by `height`, the guide's formula is not the code's, and `limits` default to (0, 1) | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-tree-08) | stands |
| [TREE-09](#tree-09) | Aggregated Mondrian forest: at the default cap the partition is fixed by roughly the first 90 rows | Medium | derived | stands. At `2e11f39`: fixed in part (run) |
| [TREE-10](#tree-10) | Discounted LinUCB's width uses `A^-1` where the cited analysis needs `A^-1 A~ A^-1` | Low to Medium | derived | stands |
| [TREE-11](#tree-11) | Online boosting's vote weight has no finite-sample term and mixes two algorithms' rules (core-only) | Low | derived | stands |
| [TREE-12](#tree-12) | SGT's split test is described as one-sided but runs at a two-sided level, on the weight sum (core-only) | Low | derived | stands |
| [TREE-13](#tree-13) | Per-row heap allocations in HAT and the bagging step (core-only) | Low | read | stands |
| [WIN-01](#win-01) | `ewm_quantile` is accurate relative to zero, so a quantile of a level (a price, a yield) is quantised in steps many times the data's spread | High | [run](REVIEW-2026-12-11-RUNS.md#run-win-01) | stands |
| [WIN-02](#win-02) | The documented z-score recipe includes each row in its own mean and spread, so its size is capped and it collapses after a pause | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-win-02) | stands |
| [WIN-03](#win-03) | Looking back, `ewm_mean` gives a row's value the time before its stamp; for a value that stands until the next row that is not the path's average | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-win-03) | stands |
| [PY-01](#py-01) | `giacomini_white(horizon=h)` keeps `lags=0`, and at that default it rejects a true null on half the streams at `h = 5` and five in six at `h = 20` | High | [run](REVIEW-2026-12-11-RUNS.md#run-py-01) | stands |
| [PY-02](#py-02) | The HAC statistics of `diebold_mariano`, `clark_west` and `giacomini_white` are read against N(0,1) and chi-square; fixed-b critical values hold the level better | High | [run](REVIEW-2026-12-11-RUNS.md#run-py-02) | stands |
| [PY-03](#py-03) | `metrics`, `from_sums` and `compare_specs` report `ic`, `r2` and `hit_rate` with a row count and no standard error | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-py-03) | stands |
| [PY-04](#py-04) | `interval_metrics`' `ssc` is a minimum over bins, so an exactly calibrated 90% interval reads 0.82 at the defaults | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-py-04) | stands |
| [PY-05](#py-05) | `corr.shrink` builds `(T, k, k)` arrays for the Ledoit-Wolf moments; the same numbers come from `k x k` products | Medium | reproduced | stands |
| [PY-06](#py-06) | `corr.nearest` returns the unit-diagonal iterate, which is indefinite by about `tol` | Low to Medium | [run in part](REVIEW-2026-12-11-RUNS.md#run-py-06) | stands |
| [PY-07](#py-07) | `gram.solve(ridge=0)` on an exactly collinear system returns finite coefficients that depend on rounding | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-py-07) | stands |
| [PY-08](#py-08) | The Harvey-Leybourne-Newbold factor under `half_life` uses `W2^2/W4`; its helper documents Kish's `W1^2/W2`, and neither is the factor the decayed variance needs | Low | reproduced | stands |
| [PY-09](#py-09) | `mean_seqtest`'s betting path runs one Python iteration per row | Low | reproduced | stands |
| [PY-10](#py-10) | `sim.regimes`' `truth_blocks["corr"]` is documented two ways; with unequal `phi` the two differ | Low | reproduced | stands |
| [PERF-01](#perf-01) | The default solve cadence fixes staleness and lets the solve's share of a row grow as the half-life shortens | Medium | [run in part](REVIEW-2026-12-11-RUNS.md#run-perf-01) | stands |
| [PERF-02](#perf-02) | Under the default `target_gaps = "own_rows"`, each target recomputes the Gram's deviations and feature mean on every row | Medium | derived | stands |
| [PERF-03](#perf-03) | The stream brings the whole triangle up to date on every row though nothing reads it between solves | Medium | derived | stands |
| [PERF-04](#perf-04) | One `exp2` per row is computed twice for the same step and half-life, and again per half-life | Low | read | stands |
| [PERF-05](#perf-05) | The budgets miss the paths above, and instruction counts cannot see a memory-bound regression in the wide cases | Low | read | stands; also bears on new code |
| [PERF-06](#perf-06) | faer's x86 packing buffer is twice L3 per multiplying thread and never released | Low | read | stands |
| [CEN-01](#cen-01) | The bandit's `ridge = 1.0` is in the features' squared units and is never forgotten, so on return-scale features the context is ignored for the whole stream | High | [run](REVIEW-2026-12-11-RUNS.md#run-cen-01) | stands |
| [CEN-02](#cen-02) | `krls` defaults `gamma = 1/k`, a width in the features' squared units, so the dictionary is one atom at spread 1e-3 and the cap at spread 1 and above | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-cen-02) | stands |
| [CEN-03](#cen-03) | `rheon.corr.nearest` caps a linearly convergent iteration at 100 whatever the size, and returns an unconverged matrix with no flag | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-cen-03) | stands |
| [CEN-04](#cen-04) | The default solve schedule is discontinuous at `half_life = inf` and under `lam`: every row, where the finite rule would give about 72 ln N solves | Medium | [run](REVIEW-2026-12-11-RUNS.md#run-cen-04) | stands |
| [CEN-05](#cen-05) | Thirteen mathematical constants are not the nearest double to the value they name, and two constants are written as two different doubles | Low | [run](REVIEW-2026-12-11-RUNS.md#run-cen-05) | stands, one more copy |

## Found during the runs

These ten items are not in any area's list. The verifiers and the lead met them while running the findings above, and each was seen on the built library. "Found in" links the run that shows it.

| ID | Item | Severity | Found by | At `52bab89` |
|---|---|---|---|---|
| [RUN-01](#run-01) | Under `half_life=inf` or `lam=1` with any ridge above 0, the first prediction `ewridge` serves comes from an exactly determined fit | High | verifier v1; lead's own check | stands |
| [RUN-02](#run-02) | `sigma` is fed from the model's own floor whatever the gates are set to, and `sigma_y` is emitted while `pred_y` is null | Medium | verifier v1 | stands |
| [RUN-03](#run-03) | Two messages name the wrong cause | Low | verifier v1 | stands |
| [RUN-04](#run-04) | Sequential `corrchange` is four to five times too liberal at small pair levels, for a reason other than TIME-02 | Medium | verifier v3 | stands |
| [RUN-05](#run-05) | The ridge-dominance notice can never fire under `half_life=inf` | Low | verifier v4 | stands |
| [RUN-06](#run-06) | A `garch(dist="t")` series that never starts costs about twenty times a normal one | Medium (performance) | verifier v4 | stands |
| [RUN-07](#run-07) | A `6h` bandwidth is withheld whenever the sample is at most `24h + 4` rows | Low | verifier v5 | stands |
| [RUN-08](#run-08) | The forward `ewm_mean` at its default leaves out the row's own standing value | Low | verifier v5 | stands |
| [RUN-09](#run-09) | `half_space_trees` at the default `limits` scores outliers below ordinary rows on z-scored features | Medium | verifier v5 | stands |
| [RUN-10](#run-10) | In `kalman`, a run of null targets has no gap cap at all | Medium | verifier v3 | stands; also bears on new code |

<a id="run-01"></a>
### RUN-01: Under `half_life=inf` or `lam=1` with any ridge above 0, the first prediction `ewridge` serves comes from an exactly determined fit

- Severity: High
- Found by: verifier v1; lead's own check, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-ewr-01).
- What was seen: The first served row has exactly as many rows learned as unknowns, an interpolating fit. Its error is 25 to 123 noise standard deviations root-mean-square (median-based 4.6 to 4.9). The lead's check gave 25.3 at 10 features. The ridge decides it: `ridge=0` withholds that row and `ridge=1e-12` serves it; under any decay the weight is just under the floor and the first served row is one later. Where: `crates/rheon-core/src/ewridge.rs:5177` (`n_eff >= min_weight` with the weight exactly `k_total`) with `:3956`. Belongs with [EWR-01](#ewr-01), and the same repair covers it.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr01_edge.py`, `lead_checks.py`: identical. First served row under `half_life=inf`: error 25.6 times the noise at the default ridge, 123.2 at `ridge=1e-12`; 25.30 in the second script. Cited code there: `ewridge.rs:5193`, `:3972`.

<a id="run-02"></a>
### RUN-02: `sigma` is fed from the model's own floor whatever the gates are set to, and `sigma_y` is emitted while `pred_y` is null

- Severity: Medium
- Found by: verifier v1, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-ewr-01).
- What was seen: `sigma` (and so `se_coef`, `zscore` and the meat of the robust standard errors) is identical to every printed digit under `max_error_inflation = 1.216`, `min_weight = 23` and `min_weight = 44`, and it is emitted from row 12 or 13 while the prediction is still withheld. A user who raises either gate to skip the bad early rows does not clean `sigma`. Where: `crates/rheon-core/src/ewridge.rs:5988-6016` and `:1505-1527`. At `half_life=inf` the first served residual also enters the robust meat: `se_coef_hc0` averages 1.15 to 1.21 of the true spread, and 1.04 to 1.10 with that one residual dropped, where `docs/DIAGNOSTICS.md` claims 0.96 to 1.10 in variance.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr01_sigma2.py`, `lin02_baseline.py`: identical. `sigma²` is the same to every printed digit under three gate settings, and `sigma` starts at row 12 while the prediction starts at 23 or 44. Cited code there: `ewridge.rs:6028-6056`, `:1521-1543`.

<a id="run-03"></a>
### RUN-03: Two messages name the wrong cause

- Severity: Low
- Found by: verifier v1, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-ewr-04).
- What was seen: At small weights `withheld_reason` reads `above_max_error_inflation` on every row though the weight floor is the cause (`crates/rheon-core/src/ewridge.rs:3907-3909` returns before any ratio is computed). And the ridge-share warning tells a user who set no ridge to "lower ridge", and on a jittered `ridge=0` fit reports "1 ridge" (`crates/rheon-polars/src/stream.rs:5555-5562`).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr04_weights.py`, `ewr03_jitter.py`: identical; the same `withheld_reason` and the same warning text. Cited code there: `ewridge.rs:3923-3925`; `stream.rs:5600-5607`.

<a id="run-04"></a>
### RUN-04: Sequential `corrchange` is four to five times too liberal at small pair levels, for a reason other than TIME-02

- Severity: Medium
- Found by: verifier v3, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-time-02).
- What was seen: With no change anywhere, the sequential test rejects at 4.6 times its nominal pair level on t(4) data with a 40-row history and 4.5 times on Gaussian data with a 12-row history. The default 20-feature spec flags 13 to 20% of unchanged t(4) streams against a stated 5%. The exact inflation of [TIME-02](#time-02) does not remove it. The cause was not isolated; the places to look are `scale_dof` at `crates/rheon-core/src/corrchange.rs:2014-2030` and `:2059-2122`.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `time02_pair_mc.py`, three cases: same counts. Flagged 53 of 40,000 (5.04 times nominal) on t(4) with 40 rows of history, 18 of 60,000 (1.14) on Gaussian with 40, 74 of 60,000 (4.69) on Gaussian with 12; with the exact inflation 48, 18, 71. Cited code there: `corrchange.rs` unchanged.

<a id="run-05"></a>
### RUN-05: The ridge-dominance notice can never fire under `half_life=inf`

- Severity: Low
- Found by: verifier v4, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-glm-02).
- What was seen: The notice waits for `settled_frac` to reach 0.95, and `settled_frac` is NaN under `half_life=inf`, so the one warning that tells a user the ridge has taken a feature's slope ([EWR-02](#ewr-02), [GLM-02](#glm-02)) is unreachable for an expanding fit. Where: `crates/rheon-polars/src/stream.rs:5513-5521` with `:829-841`.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `glm02_warn.py inf`: identical, 0 warnings in every row. Cited code there: `stream.rs:5558-5566` with `:830-842`.

<a id="run-06"></a>
### RUN-06: A `garch(dist="t")` series that never starts costs about twenty times a normal one

- Severity: Medium (performance)
- Found by: verifier v4, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-vol-02).
- What was seen: 60 series of 4,100 rows took 19.9 s with `dist="t"` against 0.9 s with the normal distribution, while the start waited and its retries ran. Measured, not located to a line; the places to look are `crates/rheon-core/src/garch/series.rs:350-372` and `garch/fit.rs`.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `vol02_garch_start.py t5 4100 60 31 dist=t` against the same without `dist`: 148.9 s against 5.2 s old; 80.8 s against 4.5 s new, under different load. Back to back at 20 series, twice a build: old 30.9 and 29.4 s against 1.8 and 1.2 s; new 22.6 and 27.7 s against 1.2 and 1.8 s. Cited code there: `garch/series.rs`, `garch/fit.rs` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).

<a id="run-07"></a>
### RUN-07: A `6h` bandwidth is withheld whenever the sample is at most `24h + 4` rows

- Severity: Low
- Found by: verifier v5, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-py-02).
- What was seen: The library's own gate (`n > 4 (lags + 1)` for Diebold-Mariano; effective degrees of freedom for Giacomini-White) returns null for the wider bandwidth that [PY-01](#py-01) and [PY-02](#py-02) recommend at 250 or 500 rows with horizon 20. Any change of advice or default has to carry that limit.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `scratch/upd-status-a/run07_gate.py`: identical. At `lags=120` Diebold-Mariano returns null at 250, 483 and 484 rows and a value at 485 and 500. Cited code there: `python/rheon/polars/eval.py:4354-4357` (unchanged).

<a id="run-08"></a>
### RUN-08: The forward `ewm_mean` at its default leaves out the row's own standing value

- Severity: Low
- Found by: verifier v5, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-win-03).
- What was seen: At `closed="right"` the forward window is `(t, t + w]` and is normalised by the mass it covers, so on sparse ticks it is the average from the next tick on, not from the row. It is documented, so it is a convention and not a bug, but `python/rheon/polars/ops.py:59` and `:622` call the forward operator the mirror of the backward one, and the two read one periodic path 0.95 apart.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `win03_held.py`: identical (18 lines). Cited code there: `python/rheon/polars/ops.py` unchanged.

<a id="run-09"></a>
### RUN-09: `half_space_trees` at the default `limits` scores outliers below ordinary rows on z-scored features

- Severity: Medium
- Found by: verifier v5, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-tree-08).
- What was seen: 0.880 for outliers against 0.951 for ordinary rows, with no warning. `python/rheon/_spec_anomaly.py:78-85` documents only the case where every row scores the same. Belongs with [TREE-08](#tree-08).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `tree08_hst.py`: identical. On z-scored features the median score is 0.9506 for ordinary rows and 0.8802 for outliers. Cited code there: `python/rheon/_spec_anomaly.py` unchanged.

<a id="run-10"></a>
### RUN-10: In `kalman`, a run of null targets has no gap cap at all

- Severity: Medium
- Found by: verifier v3, on the built library. Found in: [runs record](REVIEW-2026-12-11-RUNS.md#run-ts-01).
- What was seen: With no clock and half-life 50, the filter keeps 0.097 of its information across 25 null rows where `rls` keeps 0.697, and 0.027 against 0.493 across 50. `gap_cap` bounds a gap in the clock but not a run of rows without a target. Belongs with [TS-01](#ts-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: part C of `ts01_pred.py`: identical. Across 25 null targets `kalman` keeps 0.0972 where `rls` keeps 0.6974; across 50, 0.0272 against 0.4931. Cited code there: as TS-01. **New code:** under `smooth_span` a run of null targets also cuts the smoother's reach across it; see [SSP-05](REVIEW-2026-12-11-UPDATE.md#ssp-05). Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).

<a id="area-ewr"></a>
## EW-ridge and the linear solver (EWR)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/ewridge/`.*

<a id="ewr-01"></a>
### EWR-01: The default noise gate reads the in-sample leverage `edf/n_kish`; a fresh row's is `edf/(n - edf - 1)` in warm-up, so the gate opens where the error is 3 to 11 times the noise

- Severity: High      Confidence: high
- Checked: reproduced (`scratch/ewridge/gate_warmup.py`, `gate_equiv.py`, `gate_o1.py`, `gate_oos.py`)
- **Run on the built library:** Confirmed, by verifier v1 and by the lead's own check. At the defaults with 10 features the first rows served have root-mean-square error 7.5, 3.4, 1.9 and 1.4 noise standard deviations at 12, 13, 16 and 23 rows learned (v1); the lead's 400 streams at `half_life=500` gave 5.9, 2.9, 1.8 and 1.4 at rows 12, 13, 16 and 22. With 3 features: 3.9, 2.2 and 1.4 at 5, 6 and 9 rows; with 50 features: 11.9, 6.5 and 1.35 at 52, 53 and 103. The library's own per-row `error_inflation_y` reads above the gate's limit of sqrt 2 on 98, 95, 82 and 38% of those served rows. The proposed statistic `sqrt(1 + edf/(n_kish - edf - 1))`, emulated through `max_error_inflation`, serves its first row at 1.43, 1.41 and 1.40 for 3, 10 and 50 features. The gate is close to right in steady state, as the finding says. Full record: [runs record, EWR-01](REVIEW-2026-12-11-RUNS.md#run-ewr-01).
- **Corrected by the run:** Two things the run adds. Under `half_life=inf` the first served row is worse than the finding's table (see [RUN-01](#run-01)). And a better gate alone will not clean `sigma`, `se_coef` or `zscore`, because `sigma` is fed from the model's own floor whatever the gates are set to (see [RUN-02](#run-02)).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr01_gate.py`, `ewr01_edge.py`, `ewr01_sigma.py`, `ewr01_sigma2.py`, `ewr01_steady.py`: identical. At 10 features the first served rows have error 7.49, 3.44, 1.91, 1.42 times the noise at 12, 13, 16, 23 rows learned, on both. Cited code there: `crates/rheon-core/src/ewridge.rs:3909-3972` (the square root at `:3972`), `:6041-6056`; `crates/rheon-polars/src/spec.rs:3698-3714`; `crates/rheon-polars/src/stream/build.rs:393-398`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-core/src/ewridge.rs:3893-3956` (`inflation_with_prior_into`, `out[slot] = (1.0 + edf / n).sqrt()` at 3956); `crates/rheon-polars/src/spec.rs:3679-3695` (`max_error_inflation_or_default`, `sqrt(2)`); `crates/rheon-polars/src/stream/build.rs:378-383` (own floor `k_total`); `crates/rheon-core/src/ewridge.rs:6001-6016` (the residual that feeds `sigma`); `docs/records/WARMUP-AND-CONVERGENCE.md` §2.1, §5.8, §7.4.
- What the code does: A default `ewridge` (no window, no prior) serves a prediction once the weight passes `k_total` and `sqrt(1 + edf/n_kish) <= sqrt(2)`. `edf` is the trace of the hat matrix, so `edf/n_kish` is the mean leverage of the rows already in the fit.
- First principles: The gate's stated purpose is to withhold predictions whose estimation error exceeds the noise. That is the variance at a row the fit has not seen: `V = E_x[x' G^-1 G2 G^-1 x]`. Two effects separate it from the in-sample mean. (1) Leave-one-out: a row's leverage before it is learned is `h/(1 - h)`, not `h`. (2) `E[G^-1]` exceeds `(E G)^-1` (inverse-Wishart): with `n` equal-weight Gaussian rows and `k` unknowns, `V = k/(n - k - 1)` exactly, against the gate's `k/n`. For a general weight profile the deterministic equivalent is: `tau` solves `sum_i w_i tau/(1 + w_i tau) = k`, then `V = tau * sum[w_i^2/(1 + w_i tau)^2] / sum[w_i/(1 + w_i tau)^2]`. It gives `k/(n - k)` at equal weights and `a/(1 - e^-a) - 1` with `a = 2k/n_kish` in steady EW. To second order, `V = r + c r^2` with `r = k/n_kish` and `c = 3 - 2 S3 W / Q^2` (`W = sum w`, `Q = sum w^2`, `S3 = sum w^3`): `c = 1` at equal weights and `1/3` in steady EW. So the gate's `r` is the first-order term only, and the missing term is three times larger in warm-up than in the steady state where the record measured it.
- Shows up when: the half-life is long against `k` (or there is no decay), which is the ordinary configuration. `gate_warmup.py`, ridge 1e-6, 4000 replications, columns: rows learned, gate, `sqrt(1 + edf/(n_kish - edf - 1))`, realised rms next-row error over noise sd.

  | k (edf) | rows | gate | predictive | realised |
  |---|---|---|---|---|
  | 10 (11) | 12 | 1.384 | 120 | 6.98 |
  | 10 | 13 | 1.359 | 3.46 | 3.27 |
  | 10 | 16 | 1.299 | 1.94 | 1.90 |
  | 10 | 23 | 1.216 | 1.414 | 1.41 |
  | 10 | 40 | 1.129 | 1.18 | 1.21 |
  | 3 (4) | 5 | 1.342 | 235 | 3.84 |
  | 3 | 6 | 1.291 | 2.24 | 2.18 |
  | 3 | 9 | 1.202 | 1.414 | 1.41 |
  | 50 (51) | 52 | 1.407 | 78.6 | 11.4 |
  | 50 | 60 | 1.360 | 2.72 | 2.72 |
  | 50 | 103 | 1.223 | 1.414 | 1.41 |

  The gate is open on every row shown. "Estimation error equal to the noise", which the record gives as the meaning of `sqrt(2)`, is reached at `n = 2 edf + 1`, about twice the rows at which the gate opens. In steady-state EW the gate is nearly right (`gate_oos.py`: at `n_kish/k = 2.3` the gate reads 1.198 against 1.225-1.232 true), which is the regime §7.4 measured. A second effect: these first residuals enter `sigma` (`ewridge.rs:6002`), which scales `se_coef` and the z-scores. By the predictive form the first ten served rows at k = 10 add about 80 noise variances to the sum; at row 1000 of a long half-life that is roughly 8% on `sig2` (derived, not simulated).
- Better answer: keep an O(1) gate but make the statistic the out-of-sample one. Three candidates, in order of preference:
  1. One more scalar per decay instance, `S3 = sum w^3` (decay `lam^3`, kept like the Kish sum), and the gate `sqrt(1 + r/(1 - c r - c/n_kish))`, `r = edf/n_kish`, `c = 3 - 2 S3 W/Q^2`, withheld where the denominator is not positive. `gate_o1.py` against Monte Carlo (k = 20): no decay 24 rows 6.667 vs 6.661; 41 rows 1.000 vs 0.993; half-life 30 at 30 rows 2.13 vs 2.25; half-life 30 steady 0.251 vs 0.250; half-life 10 steady 0.916 vs 0.862; today's statistic reads 0.833, 0.488, 0.693, 0.231, 0.693 on the same rows. It is a second-order form: on a lognormal weight profile it read 0.70 against 0.80, and on a two-block profile 1.81 against 1.29.
  2. No new state: `sqrt(1 + edf/(n_kish - edf - 1))`. Exact at equal weights, conservative under decay: it would withhold steady-state fits with `edf/n_kish` between 0.5 and about 0.8 whose true inflation is 1.26 to 1.41 (`gate_equiv.py`, half-life 10: 2.54 against 0.87).
  3. Turn the per-row identification rule (already built, `identify.rs`) on while `edf/n_kish` is above some small share and off after, so the steady state pays nothing. The per-row form `x' A^-1 x / n_kish` still lacks the `1/(1 - h)` factor, so it needs the same correction.
- Cost: candidate 1 is one `f64` per decay instance and a few flops per solve; a saved state gains a field. Candidates 1 and 2 withhold more early rows, so `pred` nulls, `withheld_reason` and `sigma` move during warm-up; nothing moves once `edf/n_kish` is small. The same gate serves `ar` and `vector_ar` (`spec.rs:3683-3690`), which would move with it.
- On record: this reopens a recorded decision. §5.8 states that the exact Gaussian result "diverges at n = k + 1, today's default gate point" and that "only the ridge kept it at 1.8x", then adopts `edf/n_Kish` as "within 2% of the observed error down to n_Kish = 2.3 k_eff" (§7.4). That measurement was taken in steady-state EW, where `c = 1/3`; in warm-up `c = 1` and the gap at the gate point is the table above. PLAN 538 Q6 (2026-12-11) left the per-row rule off by default for its 31-115% row cost and called the choice the user's. The new evidence is the size of the error at the default gate point and an O(1) statistic that removes it. CLAUDE.md's rule asks for "a statistic valid at every sample size"; `edf/n_kish` is valid only where `edf/n_kish` is small.

<a id="ewr-02"></a>
### EWR-02: The default `ridge = 1e-6` is an absolute number in the features' squared units while `standardize` defaults to off, so on returns-scale features the default shrinks the slopes by 50 to 99.99%

- Severity: High      Confidence: high
- Checked: reproduced as arithmetic (`scratch/ewridge/ridge_units.py`); the code path is read
- **Run on the built library:** Confirmed, by verifier v1 and by the lead's own check. Share of the true signal kept at the defaults: 0.99 at feature scale 1e-2, 0.90 at 3e-3, 0.50 at 1e-3, 0.08 at 3e-4, 0.01 at 1e-4 and 0.0002 at 1e-5. With `standardize=True`, or with `ridge=0`, predictions agree across every scale from 1e-5 to 1e4 to about 3e-14, so the relative ridge is the whole fix and nothing else in the default path depends on the features' unit. Full record: [runs record, EWR-02](REVIEW-2026-12-11-RUNS.md#run-ewr-02).
- **Corrected by the run:** The finding says a stream that emits only `pred` gets no signal. That is wrong at default settings: `coef` is written at chunk ends by default, and a `ReadinessWarning` names the feature once the data's share of the penalised system falls under one half. The warning stays silent in three cases: a data share of one half or more (up to about 45% of a slope lost), a stream shorter than about 4.3 half-lives, and any stream under `half_life=inf`. Its advice ("lower ridge") is addressed to a user who set no ridge.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr02_scale.py`, `ewr02_warn.py`, `lead_ridge.py`: identical. Kept share 0.990, 0.498, 0.082, 0.0099, 0.0002 at feature scale 1e-2, 1e-3, 3e-4, 1e-4, 1e-5; `standardize=True` agrees to 3e-14. Cited code there: `stream/build.rs:376`; `stream.rs:154`; `ewridge.rs:3390`; `python/rheon/_spec.py:1562-1567`, `:1612-1620`; `stream.rs:5523-5610`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-polars/src/stream/build.rs:361` and `stream.rs:153` (`vec![1e-6]`); `crates/rheon-core/src/ewridge.rs:3374` (`asub[i2 * kk + i2] += ridge` on the centred Gram in the features' units); `python/rheon/_spec.py:1556-1561` (`ridge=None, standardize=False`) and `:1606-1614`; `crates/rheon-polars/src/stream.rs:5478-5565` (the only warning sits inside `if plan.want_coef`).
- What the code does: with no `ridge` given, `(C + 1e-6 I) beta = c` is solved in the features' own units. The docstring says so: "on features far smaller than 1, such as returns, the default ridge outweighs the data".
- First principles: a default must give the same fit in every unit of the inputs, because the user who sets nothing has chosen no unit. A ridge `rho` shrinks the slope of a feature of variance `s^2` by `s^2/(s^2 + rho)` (uncorrelated case). The intent stated for `1e-6` is "too small to move a fit ... that still keeps its solve determined", a statement relative to the feature's variance. The scale-free form is `rho_i = 1e-6 * c_ii`, which is the correlation-form penalty the `standardize` path already solves.
- Shows up when: features are returns, spreads, rates or any series with sd below about 1e-2. `ridge_units.py`, 20,000 rows, three independent features, true slope `1/sd`:

  | feature sd | true slope | default (raw units) | `1e-6 * var` | kept share |
  |---|---|---|---|---|
  | 1 | 1 | 0.9965 | 0.9965 | 0.997 |
  | 1e-2 | 100 | 99.02 | 99.99 | 0.990 |
  | 1e-3 | 1000 | 507.3 | 1001 | 0.507 |
  | 3e-4 | 3333 | 278.2 | 3333 | 0.083 |
  | 1e-4 | 1e4 | 98.29 | 9983 | 0.0098 |
  | 1e-5 | 1e5 | 10.00 | 99916 | 0.0001 |

  Daily returns have sd near 1e-2 (1% loss of slope), intraday returns 1e-3 to 1e-4 (half to 99% lost). The predictions are finite and plausible, shrunk toward the mean. The one-time "more ridge than data" warning is raised only when the `coef` family is requested (`stream.rs:5478`), so a stream that emits only `pred` gets no signal. On the other side, a feature of sd 1e5 has variance 1e10 and rounding of order 1e-6 on its diagonal, so the default adds nothing to determinacy there. The same unit shows in the identification rule's off-span leverage, `x_perp^2/(ridge * n_kish)` (`_spec.py:2187-2190`).
- Better answer: when `ridge` is `None`, apply it relative to each feature's variance: `rho_i = 1e-6 * c_ii` on the centred diagonal (equivalently, solve the default in correlation form and map back). An explicit `ridge` keeps the user's units. The smaller alternative is `standardize=True` as the default, which `expectile` and `glm` already have (`census/py-defaults.txt`); it also changes what `coef_prior` and the dropped-column rule mean, so the relative default is the narrower change.
- Cost: no state; one multiply per diagonal entry per solve. Default outputs move wherever a feature's variance is not near 1 (by under 1e-6 relative where it is larger, by up to the factors above where it is smaller). A saved state continues with the new rule unless the resolved ridge is stored.
- On record: no decision on `ewridge`'s default found in PLAN, ENHANCEMENTS or the review outcomes. The same defect was fixed twice elsewhere on the same argument: `sgd(loss="huber")`'s refit ridge became `1e-6 * s_i^2` because "a feature whose spread is near 1e-3 had its slope shrunk to about half ... and one near 1e-4 to a hundredth" (CHANGELOG, task 282 H1), and `evidence_prior` went to 0 because sklearn's `1e-6` is "in the target's squared units" and doubled the noise spread on returns (`evidence.rs:59-64`). The docstring documents the hazard rather than removing it.

<a id="ewr-03"></a>
### EWR-03: The jitter ladder adds `eps * trace/k` to every diagonal entry, so on a mixed-scale design the first rung erases the small-scale coefficients while the condition check, done in equilibrated coordinates, passes the result

- Severity: Medium      Confidence: medium
- Checked: reproduced as arithmetic (`scratch/ewridge/ridge_units.py`, second table); whether a given design reaches the first rung in the binary is not run
- **Run on the built library:** Confirmed by verifier v1. On an exact duplicate column beside a small-scale feature, with `ridge=0` and `standardize=False`, about half the solves take the first rung. At scales 1e4 and 1e-4 the small feature's slope reads 1.48 against a true 10,000, and the residual is that of a fit without the feature (1.115 against 0.50). `standardize=True` with `ridge=0`, which is the proposed per-column jitter, serves every row with the right slope. Full record: [runs record, EWR-03](REVIEW-2026-12-11-RUNS.md#run-ewr-03).
- **Corrected by the run:** The finding says `support_coef` is null on a jittered solve and that no warning can name the damaged column. On the built library `support_coef` is written (0.5, 0.5, 0.00015) and a `ReadinessWarning` names the column, so the result is not silent. The finding's two slope figures (1.53 and 0.014) are 1.48 and 0.0148 on the library.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr03_jitter.py`, `ewr03_fix.py`: same numbers (only the order of the withheld-reason counts differs). Slope 1.481 where the truth is 1,000, residual 1.1152, on both. Cited code there: `solve.rs` unchanged; `ewridge.rs:2918-2951`; `_spec.py:2127-2151`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-core/src/solve.rs:31` (`JITTER`), `:290-298` (`jitter_base = trace/k`), `:317-319` (`jitter_of`), `:337-345` (`rungs`); judged at `crates/rheon-core/src/ewridge.rs:2902-2935` (`run_solve`, `carries_no_digit_over`); docstring `python/rheon/_spec.py:2121-2145`.
- What the code does: when Cholesky fails on `A`, it retries on `A + delta I` with `delta = eps * mean(diag A)`, `eps` in `1e-12, 1e-9, 1e-6, 1e-3`. The condition of the jittered system is then judged on `H = E^-1 (A + delta I) E^-1`, which is unit-free.
- First principles: the factorization's accuracy is governed by `H`, as `condition.rs` argues, so the perturbation that restores definiteness with the least distortion is one that is small relative to every column: `delta_i = eps * a_ii`, which is `eps I` on `H`. A uniform `delta` set by the largest column is `eps * mean(a)/a_ii` relative to column `i`: unbounded as the scales spread. The jitter then acts as a ridge that exceeds a small-scale feature's whole variance.
- Shows up when: `standardize=False`, `ridge = 0` or a ridge below the large columns' rounding, one collinear or duplicated pair among large-scale columns, and a small-scale column beside them (price levels with returns, say). `ridge_units.py`, a duplicated column of sd `big`, an independent one of sd `small`, true slope `1/small`:

  | big sd | small sd | first-rung jitter | small column's variance | true | uniform jitter | per-column jitter |
  |---|---|---|---|---|---|---|
  | 1 | 1 | 1.0e-12 | 1 | 1 | 1.00005 | 1.00005 |
  | 1e2 | 1e-2 | 6.6e-9 | 1e-4 | 100 | 99.71 | 99.71 |
  | 1e3 | 1e-3 | 6.7e-7 | 1e-6 | 1000 | 593 | 999.7 |
  | 1e4 | 1e-4 | 6.8e-5 | 1e-8 | 1e4 | 1.53 | 9990 |
  | 1e5 | 1e-4 | 7.0e-3 | 1e-8 | 1e4 | 0.014 | 9989 |

  At three coefficients the first-rung system is far inside the condition limit (the docstring puts the limit near 30 coefficients), so the fit is served. The only trace is `solve_failures`, which counts the rung and which the docstring reads as "constant or collinear features" (true, but the damage is to a different, healthy column). The record says `support_coef` is null on a jittered solve (`WARMUP-AND-CONVERGENCE.md:967-970`), so that warning cannot name it either.
- Better answer: scale each rung per column, `delta_i = eps * a_ii` (floor at `eps * trace/k` only for a column whose diagonal is zero). The condition check already judges `A + delta` as solved; it would then read `diag(delta)`. Under `standardize` the diagonal is 1 and nothing changes.
- Cost: no state; the same flops. Outputs move only on solves that needed a rung on an unstandardized design with unequal column scales. `SpdFactor::jitter()` is read as a scalar by the evidence path (`ewridge.rs:2464-2465`) and by `Readiness` (`:4764`), and `diagonal_jitter` (`solve.rs:306`) shares the ladder with `ew_class`; those callers need the per-column form or the scalar kept for them.
- On record: nothing found on the jitter's unit. PLAN.md:274 fixes "a jittered diagonal (`S + eps I`, eps from the ..." as the original design; review 2026-11-23 SOLVE-1 fixed only the overflow of `trace`; task 282 made the condition check judge `A + delta I`.

<a id="ewr-04"></a>
### EWR-04: The model's own default floor `k_total` is compared with the raw weight sum, so the default readiness depends on the unit of the weights

- Severity: Medium      Confidence: high
- Checked: derived from the code as read (not run)
- **Run on the built library:** Confirmed by verifier v1. With every weight at 1e-3, none of 20,000 rows is served; at 1e-2 the first row is served after 2,073 rows; at weights of 10 or more predictions are served from 2 rows learned on 11 unknowns, with error 2.3 to 5.8 noise standard deviations on rows 2 to 10. Once served, predictions agree with the unit-weight fit to 7e-14, so only readiness depends on the unit. Full record: [runs record, EWR-04](REVIEW-2026-12-11-RUNS.md#run-ewr-04).
- **Corrected by the run:** The small-weight case is not silent: a `ReadinessWarning` says the weight tops out below the floor. Its advice treats that as a row-rate problem, and `withheld_reason` gives `above_max_error_inflation` though the floor is the cause (see [RUN-03](#run-03)).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ewr04_weights.py`, `ewr04_pattern.py`: identical. Weights times 1e-3: never served in 20,000 rows; times 1e-2: first served at row 2,073; times 0.1: row 115; times 1: row 12; times 10 and more: row 2. Cited code there: `stream/build.rs:393-398`; `ewridge.rs:1521-1543`, `:5193`, `:5294`, `:3923`, `:5332`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-polars/src/stream/build.rs:378-383` (`None => (spec.k() + usize::from(spec.fit_intercept)) as f64`); `crates/rheon-core/src/ewridge.rs:1505-1527` (`own_floor`, `capped`), `:5177` and `:5256` (`if n_eff >= min_weight`), `:3907`, `:5294`; `tests/test_weight_scale.py:1-60`.
- What the code does: with `min_weight` unset, no window and no prior, predictions and the first solve wait until the decayed weight sum reaches `k_total`, a count of unknowns compared with a sum of weights.
- First principles: the mean-form fit, `edf`, the Kish size and the gate are all unchanged when every weight is multiplied by a constant; "a row per unknown" is a statement about rows. A threshold of `k_total` in weight units is that statement only when the mean weight is 1.
- Shows up when: weights are not of order 1. Weights of 1e-3 per row (dollar volume in millions, inverse-variance weights on a small-variance target) at a half-life of 1000 rows settle at `W = 1.44`, below `k_total` for any fit with two or more unknowns: nothing is ever served, and the reason is the floor, not noise. Weights of 100 pass the floor of an 11-unknown fit on the first row, so the first solve is one row against 11 unknowns and the only guard left is the gate of EWR-01. While rows are fewer than unknowns the fit interpolates, `edf` is about `n_kish`, and the gate reads about `sqrt(2)`, its own limit: which side it falls on is decided by the ridge's small reduction of `edf` (not run; see Leads). From row 12 on it is open.
- Better answer: compare the floor with a scale-free count: `n_kish >= k_total` (already kept), or rows learned as `quantile` now does. With the EWR-01 statistic the floor becomes redundant (`n_kish > edf + 1` is where its denominator turns positive), which is the "guard by the condition itself" rule.
- Cost: no state. Moves the first served row only where the mean weight is not 1; with unit weights and slow decay `n_kish` and `W` agree to first order. Under fast decay `n_kish` is about `2W`, so the floor is reached earlier than today; the gate, not the floor, then decides.
- On record: partly decided. `WARMUP-AND-CONVERGENCE.md` §2.1 calls `min_weight` "an absolute floor in weight units" and replaced it with the gate for the user-facing default; PLAN 538 Q6 removed the own floor only under `window_size`. The same defect was fixed in `quantile`: "the warm-up gate and the band floor compared the raw decayed weight with a row count, so small weights never left warm-up, and ... rows at weight 100 left it on their first row" (`PLAN-ARCHIVE-2.md:3030-3036`). `tests/test_weight_scale.py` scales weights by 100 only, with `min_weight` scaled by hand, and lists `ridge_diag`'s sigma reading "down to ewridge's own floor of a row per unknown, a weight" as a known exception. So the exception is known; that it also withholds forever at small weights is not recorded.

<a id="ewr-05"></a>
### EWR-05: The `evidence` docstring gives an absolute stopping rule; the code's is relative

- Severity: Low      Confidence: high
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. The docstring still says "until the coefficients move by under 1e-12 or 500 passes"; `ewridge/evidence.rs` is unchanged. Cited code there: `_spec.py:1853-1854`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `python/rheon/_spec.py:1847-1848` ("until the coefficients move by under 1e-12 or 500 passes"); `crates/rheon-core/src/ewridge/evidence.rs:51-56` (L1 move at most `1e-12` of the coefficients' L1 size).
- What the code does: stops on a relative move, by design (the comment explains why the absolute rule was dropped).
- First principles: the docstring should state the rule the code keeps, since the difference is the unit-invariance the code was changed to gain.
- Shows up when: a reader compares against `BayesianRidge(tol=1e-12)` on a target far from unit scale.
- Better answer: "until the coefficients' L1 move is under 1e-12 of their L1 size".
- Cost: docs only.
- On record: the code comment records the decision; the docstring was not updated.

<a id="area-lin"></a>
## The other linear models: `rls`, `lasso`, bounded fits, robust standard errors (LIN)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/linear/`.*

<a id="lin-01"></a>
### LIN-01: The bounded solver's tolerances have an absolute floor in the target's units, so on a small-scale target it reports `Converged` with coefficients left on their bounds

- Severity: High      Confidence: high on the mechanism, medium on how often real targets reach it
- Checked: reproduced (`scratch/linear/qp_scale.py`, a port of `solve_qp`'s bounds-only positive-definite path)
- **Run on the built library:** Confirmed by verifier v1 against `scipy.optimize.lsq_linear`. `ewridge(coef_min=0)` is right down to a target of standard deviation 1e-9, loses one slope at 1e-10, three at 1e-11 and all of them at 1e-12, with no warning and `solve_failures` at 0. With weak signals the failure starts at 1e-9. Unbounded fits are exact at every scale. Full record: [runs record, LIN-01](REVIEW-2026-12-11-RUNS.md#run-lin-01).
- **Severity after the run:** Medium to High (filed High). The result is silent and wrong, but it needs the target's standard deviation times its correlation with the features to be under about 1e-11: squared one-second returns, or weak signals on a target of standard deviation 1e-9. Ordinary fractional returns are far from it.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `lin01_qp.py`, `lin01_warn.py`: identical. Bounded coefficients fail from sd(y) = 1e-10 (high R²) and 1e-9 (weak signals); at 1e-11 the fit is `[0, 0.4012, 0, 0, 0, 0]` with 0 warnings. Cited code there: `qp.rs`, `ewridge/bounded.rs`, `gramfit/qp.rs` unchanged.
- Where: `crates/rheon-core/src/qp.rs:896-906` (`g_scale` starts at `1.0`, `tol_dual = 1e-11 * g_scale`), `:1145-1154` (the same floor in the fast check), `:870` (`tol_b = 1e-12 * (1.0 + |y_i|)`), `:944` and `:1060` (`p_norm <= 1e-12 * (1.0 + y_norm)`), `:1615` (`1e-10 * g_scale`), `:836` (`rhs.abs() > 1e-12`). Callers: `crates/rheon-core/src/ewridge/bounded.rs:65,123`, `crates/rheon-core/src/gramfit/qp.rs:58`.
- What the code does: the solver equilibrates the features (unit diagonal), which makes it free of the features' scales, but the target is never rescaled. After equilibration the linear term is `c_i = cov(x_i, y) / sd(x_i) = corr_i * sd(y)`, and the gradient and the multipliers are in the same units. A bound is released only if its multiplier is below `-tol_dual`, and `tol_dual = 1e-11 * max(1.0, |c|, |g|)`. The `1.0` is an absolute number compared with a quantity in the target's units.
- First principles: the problem `min 1/2 x'Hx - c'x` over a box is homogeneous in the target: `y -> s y` gives `c -> s c`, `x* -> s x*`, multipliers `-> s` times. A correct stopping rule must be homogeneous too. With the floor, every multiplier with `|corr| * sd(y) < 1e-11` reads as zero, so the working set the solve starts from is declared optimal.
- Shows up when: `coef_min=0` (or any box) on a target whose standard deviation is small in its own units. Squared returns or realised variance in fractional units are the plain case (a one-minute squared return is about `1e-8`, a one-second one about `1e-10`). From the script, non-negative least squares, cold start at zero:

```
high R^2 (n=4000, k=6)
sd(y)      status     iters  max rel. error  coefficients stuck at 0 that the exact fit has > 0
1.7e+00    Converged  5      2.2e-16         []
1.7e-08    Converged  5      2.6e-18         []
1.7e-09    Converged  4      4.7e-03         [5]
1.7e-10    Converged  3      1.5e-02         [2, 5]
1.7e-11    Converged  2      4.7e-01         [1, 2, 5]
1.7e-12    Converged  1      1.0e+00         [0, 1, 2, 5]
weak signals (R^2 about 0.3%, n=200000)
1.0e-08    Converged  5      5.3e-17         []
1.0e-09    Converged  3      1.8e-01         [2, 4]
3.0e-10    Converged  2      4.1e-01         [1, 2, 4]
1.0e-10    Converged  1      1.0e+00         [0, 1, 2, 4]
```

  With the floor removed (`g_scale = max(|c|, |g|)`), every row above solves to `1e-16` in 5 iterations. The failure is silent: the status is `Converged`, and under a warm start a coefficient on its bound stays there for good.
- Better answer: `g_scale = max_i(|c_i|, |g_i|)` with no floor (if it is 0 the start is optimal). Replace the `1.0 +` in `tol_b` and the `p_norm` tests by the coefficients' own scale, `max_i |c_i|` (with a unit diagonal, `|c|_inf` bounds each one-dimensional solution), and the `1e-12` at `:836` by `1e-12 * max|rhs|`. Add a test beside `extreme_feature_scales_solve_to_full_precision` that multiplies the target by `1e-12` and `1e12`.
- Cost: no state, no time. Outputs move only where they are wrong today; on targets of ordinary scale the floor is not the binding term (`|c|` exceeds 1 or the multipliers exceed `1e-11` by many orders), so the release decisions are the same. No saved state is affected.
- On record: nothing found for `g_scale`, `tol_dual` or a target-scale test in `PLAN.md` or `CHANGELOG.md`. `qp_tests.rs` tests feature scales `1e-5` and `1e5` only. Not in the 2026-12-05 table.

<a id="lin-02"></a>
### LIN-02: The robust standard errors use a bread without the ridge, so on a ridge fit they describe least squares, not the coefficients beside them

- Severity: High      Confidence: medium (the formula is certain; nothing records whether the unpenalised bread is meant)
- Checked: reproduced (`scratch/linear/sandwich_ridge.py`); the code read at `sandwich.rs`
- **Run on the built library:** Confirmed by verifier v1. `se_coef_hc0` over the true spread of the library's own coefficients reads 1.3, 3.7 and 13 at ridge 0.03, 0.3 and 3; the proposed bread with the ridge in it reads 1.00 to 1.08. The fault is reached at the default ridge through [EWR-02](#ewr-02): 1.3 at feature standard deviation 2e-3, 2.0 at 1e-3 and 5.1 at 5e-4. Full record: [runs record, LIN-02](REVIEW-2026-12-11-RUNS.md#run-lin-02).
- **Corrected by the run:** At ridge 1e-6 on unit-scale features the library reads 1.15 to 1.21, not the finding's 0.98 to 1.04. That excess is not the ridge: it is the first served residual of [EWR-01](#ewr-01) entering the meat.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `lin02_sandwich.py`, `lin02_baseline.py`, `lin02_default.py`: identical. `se_coef_hc0` over the true spread 1.15-1.21, 1.31-1.38, 3.54-3.83, 12.5-13.3 at ridge 1e-6, 3e-2, 3e-1, 3; at the default ridge 1.26-1.28, 2.03-2.05, 5.06-5.25 at feature sd 2e-3, 1e-3, 5e-4. Cited code there: `crates/rheon-core/src/sandwich.rs:1316-1397`, `:1178`; `docs/DIAGNOSTICS.md:422`, `:440`. **New code:** the clock form adds its lag part to the meat only, on the same bread, the Gram without the ridge (read, not run on the clock path). Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp).
- Where: `crates/rheon-core/src/sandwich.rs:1248-1320` (`covariance_with_meat` factorises `self.bread` alone and forms `B^-1 M B^-1`); `:1110` (`fold_bread` takes rows only); `docs/DIAGNOSTICS.md:408,426` ("estimation error equals `B^-1 sum w z e`").
- What the code does: `se_coef_hc0`, `se_coef_hc2`, `se_coef_hac` and `se_coef_cluster` are `sqrt(diag(B^-1 M B^-1))` with `B = sum w z z'`. The penalty of the slot never enters, and every ridge on a grid reads the same bread.
- First principles: the ridge estimate is `b = (B + P)^-1 sum w z y`, so its sampling error is `(B + P)^-1 sum w z e` and its covariance is `(B + P)^-1 M (B + P)^-1`. `B^-1 M B^-1` is the covariance of a different estimator. The overstatement is `(1 + rho/e_j)` per eigen-direction `e_j` of `B`, largest in the weak directions a ridge is there for. Where `B` does not factorise (duplicate columns) the standard errors are withheld although the ridge fit is determined.
- Shows up when: `ewridge(ridge=...)` with a ridge that matters plus `emit_robust_se`. At the default `1e-6` on unit-scale features nothing moves. From the script (4 features, pairwise correlation 0.9, heteroskedastic noise, ridge on the mean scale, 1,500 replications), mean SE over the ridge coefficients' true spread:

```
ridge 1e-06: bread without the ridge 0.98-1.04    bread with it 0.98-1.04
ridge 3e-02: bread without the ridge 1.29-1.33    bread with it 0.99-1.03
ridge 3e-01: bread without the ridge 3.43-3.67    bread with it 0.99-1.00
ridge 3e+00: bread without the ridge 11.8-12.3    bread with it 0.97-0.99
```

  A t-statistic read from these is too small by the same factor. `se_coef` (the classical one) is documented as reading the model's own inverse, so the two fields disagree by the ridge alone, and their ratio stops being a heteroskedasticity check.
- Better answer: at the read, add the slot's penalty in the bread's units to `B` before factorising: `P = ridge * (weight sum)` on the slopes under `ridge_scale="mean"` (times each feature's variance under `standardize`), `ridge` itself under `"sum"`, 0 on the intercept unless the fit penalises it. The meat is unchanged. Where `robust_se_half_life` differs from the fit's, the same `P` scaled to the bread's weight sum is the consistent choice. For `rls` the decayed `delta` is already negligible past warm-up.
- Cost: no state; one `k`-length add per read. Outputs move for every spec with a material ridge. No saved state is affected.
- On record: nothing found in `PLAN.md`, `CHANGELOG.md` or the records for the bread under a ridge. The only trace is a phrase in the `RobustSeType` doc (`sandwich.rs:120`, "the every-row unpenalized fit"). The Gram-side twin, `rheon.gram.coef_stats`, is documented as a choice (`gram.py:3492`, `docs/GRAM.md:171`: "the standard errors are those of least squares"), so I do not report it; the same formula would correct it (`gramfit/ridge.rs:262-288`).

<a id="lin-03"></a>
### LIN-03: With a known horizon, Bartlett weights at `2h` lags under-read the standard error by 8 to 15% on a persistent feature; a flat-top window on the same lags does not

- Severity: Medium      Confidence: medium
- Checked: reproduced (`scratch/linear/hac_kernel.py`) and derived. This reopens the measurement recorded at `rheon-polars/src/spec/diagnostics.rs:675` (task 221 (c): "83-97% at `L = h` and 90-104% at `2h`") with the cause and an alternative.
- **Run on the built library:** Confirmed by verifier v1. Mean standard error over the slope's true spread: 0.89 to 0.91 at the default against 0.96 to 0.98 for a trapezoid window on the same lags (feature autocorrelation 0.98, horizons 10 and 30). Full record: [runs record, LIN-03](REVIEW-2026-12-11-RUNS.md#run-lin-03).
- **Corrected by the run:** The under-read is 9 to 11%, not 8 to 15%. The finding's gain in the standard error's own accuracy holds at 4,000 rows but not at 600, where the trapezoid is worse and only the truncated window improves.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `lin03_hac.py`: identical. `se_coef_hac` over the true spread 0.889, 0.887, 0.908, 1.012 at the default; trapezoid 0.963, 0.957, 0.980, 1.037. Cited code there: `sandwich.rs:1358`; `crates/rheon-polars/src/spec/diagnostics.rs:393-400`, `:644-646`. **New code:** the clock form of `se_coef_hac` ends its Bartlett weights at twice the horizon as the rows form does and under-reads alike, 0.912 of the true spread at `horizon_span=10` against 0.916 at `horizon_rows=10`; see [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04) and [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01). Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [FAC](REVIEW-2026-12-11-UPDATE.md#bears-fac).
- **At `2e11f39` (extension of 2026-12-12, run):** Holds. The cited clamp was rewritten (`crates/rheon-polars/src/spec/diagnostics.rs:393-403`): the lag is still twice the horizon, and its ceiling of 2^20 is now lifted by a written `max_state_bytes`. The finding's script gives the same numbers with no cap written and with a cap of 2^22 written, under builds of both commits; a cap of 2^28, refused at `52bab89`, is accepted with the same numbers again. See [the extension's note on it](REVIEW-2026-12-11-EXTENSION.md#lin-03-and-fac-01-the-lag-clamp-with-and-without-a-written-cap).
- Where: `crates/rheon-core/src/sandwich.rs:1290` (`b = 1 - (l + 1) / (lags + 1)`); the lag rule at `crates/rheon-polars/src/spec/diagnostics.rs:393-400,677`.
- What the code does: Newey-West with Bartlett weights, `L = 2h` when a horizon `h` is known.
- First principles: an `h`-row forward target has an `MA(h-1)` error, so the scores' autocovariances are `g_l = g_0 rho_x(l) (1 - l/h)` for `l < h` and exactly 0 from `h` on. The lag count needed is known: it is `h - 1`. Bartlett weights shrink the lags that are known to be non-zero and spend the rest of the budget on lags known to be zero. For a persistent feature (`rho_x` near 1) the long-run variance is read as `2 * integral_0^1 (1-u)(1 - u h/(L+1)) du` of its value: 2/3 at `L = h` (SE 0.82), 5/6 at `L = 2h` (SE 0.91), 11/12 at `4h` (SE 0.96). The recorded 83-97% and 90-104% are this bias. A window that is 1 on `l <= h - 1` is unbiased: the truncated window at `h - 1` (Hansen and Hodrick 1980), or a trapezoid that is 1 to `h` and falls to 0 at `2h` (Politis and Romano 1995), which uses the lags already kept.
- Shows up when: `emit_robust_se` with a horizon and a slowly moving feature, which is the case the guide motivates. From the script, mean SE over the slope's true spread (400 replications each; "analytic" is the population ratio):

```
n=4000 h=10 phi=0.98   bartlett L=h 0.83   L=2h 0.90 (analytic 0.92)   L=4h 0.93   flat-top to 2h 0.98   truncated h-1 0.98
n=4000 h=30 phi=0.98   bartlett L=h 0.78   L=2h 0.85 (analytic 0.92)   L=4h 0.87   flat-top to 2h 0.91   truncated h-1 0.92
n=600  h=10 phi=0.98   bartlett L=h 0.82   L=2h 0.87                   L=4h 0.86   flat-top to 2h 0.92   truncated h-1 0.95
n=4000 h=10 phi=0.5    bartlett L=h 0.97   L=2h 0.99                   L=4h 1.00   flat-top to 2h 1.02   truncated h-1 1.02
```

  The relative RMSE of the SE also falls in the persistent cases (0.135 to 0.111 and 0.099; 0.194 to 0.170 and 0.151). At `phi = 0.5` Bartlett is already within 1% and has the lower RMSE (0.069 against 0.085), so the gain is confined to persistent features. No replication of 1,600 gave a non-positive variance, but neither alternative is guaranteed positive semi-definite.
- Better answer: when the lags come from a horizon, weight lag `l` by `min(1, 2 (1 - l/(L+1)))` (the trapezoid; one line at `sandwich.rs:1290`), and keep Bartlett where the user sets `robust_se_lags` with no horizon. A non-positive diagonal must read as null and `wald` must refuse an indefinite matrix, since the guarantee is lost. The truncated window at `h - 1` is the cheaper alternative (half the lags, so half the `L k^2` per row and half the state) with the best RMSE in three of four cases.
- Cost: none for the trapezoid (same lags). `se_coef_hac` and the HAC Wald forms in `specification.rs` move by up to about 8%. Saved states keep their lags.
- On record: the measurement is recorded and `2h` was chosen on it; no kernel other than Bartlett is discussed for the sandwich (`CHANGELOG.md` mentions flat-top only for the realised kernel).

<a id="lin-04"></a>
### LIN-04: The lasso's default `tol = 1e-10` buys accuracy three to six orders below the coefficients' own standard error

- Severity: Low      Confidence: medium
- Checked: derived. This reopens a recorded choice (`PLAN.md` task 394/400, "a looser `tol` moves steady-state outputs") in the light of the later yardstick (errors under about `1e-3` of a standard error are cosmetic).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `gramfit/cd.rs` unchanged; the lasso builder's `tol` and `max_iter` are untouched.
- Where: `crates/rheon-core/src/gramfit/cd.rs` (`sweep_tol`, `settled`); `python/rheon/_spec.py` lasso `tol`; default `1e-10`, `max_iter` 100.
- What the code does: stops when `max |db_i| < tol * max(s_y, max |d_i|)`.
- First principles: a standardised coefficient's standard error is about `s_y sqrt((1 - R^2) / n_kish)`, at least `1e-3 s_y` for `n_kish <= 1e6`. Coordinate descent converges linearly at rate `r`, so the error left at the stop is about `tol * s_y / (1 - r)`. For that to be under `1e-3` SE at `r = 0.9` needs `tol <= 1e-7`; `1e-10` is 1,000 times tighter. Sweeps scale with `ln(1/tol)`: from a warm start that is `0.1` SE away (`1e-4 s_y` at `n_kish = 1e6`), reaching `1e-10` takes 6 decades and `1e-7` takes 3.
- Shows up when: every steady-state solve. The record gives 17 to 25 sweeps per solve; `1e-7` should take roughly half to two-thirds of that.
- Better answer: default `tol = 1e-7`, or better a rule tied to the data, `tol_eff = 1e-3 / sqrt(n_kish)` capped at the user's `tol`, which is the yardstick itself.
- Cost: outputs move by under about `1e-3` SE. No state.
- On record: kept at `1e-10` on purpose before the 2026-11-29 yardstick; I found no later re-test against it.

<a id="lin-05"></a>
### LIN-05: Lasso penalties are absolute numbers in the target's units, so the same grid selects a different sparsity as volatility moves

- Severity: Low      Confidence: medium
- Checked: read and derived
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `gramfit/cd.rs` unchanged.
- Where: `crates/rheon-core/src/gramfit/cd.rs` (`l1 = lam * l1_ratio * weights[i]` against the standardised cross-moment); `python/rheon/_spec.py` lasso `penalties` (required, "the L1 part in the target's units").
- What the code does: a feature enters where `|corr_i| * s_y > lam`. `penalties` has no default and no relative form.
- First principles: the entry condition is scale-free only as `|corr_i| > lam / s_y`. With `lam` fixed, a threefold rise in `s_y` (ordinary for a volatility regime) triples the effective threshold's reciprocal: the grid that spanned "empty to full" in a quiet market sits wholly at one end in a loud one, and the out-of-sample selection can only choose among the points it is given. The path's natural scale is `lam_max = max_i |d_i|`, the smallest penalty with an empty model, which the solve already computes for its stopping rule.
- Shows up when: a target whose scale drifts over the stream, or one spec reused across targets of different scales.
- Better answer: an optional relative grid, for example `penalties_relative=True`, read as fractions of the current `s_y` (so `lam / s_y` is a threshold on correlation), or of `lam_max`. Keep absolute as the default for compatibility.
- Cost: none in state (the scale is already there); a new option, existing outputs unchanged.
- On record: nothing found for a relative grid or `lambda_max`.

<a id="lin-06"></a>
### LIN-06: `rls` rebuilds `diag(A^-1)` with `k` full forward substitutions per row for DFBETAS, three times the work a triangular inverse needs

- Severity: Low      Confidence: high
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `rls.rs` unchanged. Cited code there: the call from the stream: `stream.rs:4422-4425`. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp).
- Where: `crates/rheon-core/src/rls.rs:1056-1063` (per row when `emit_dfbetas`, reached from `rheon-polars/src/stream.rs:4394`), `:1087-1094` (`coef_variance`), `:831-852` (`leverage_in`).
- What the code does: for each `i` it solves `R' v = e_i` over all `k` rows and sums `v'v`. `leverage_in` does not skip the `i` leading zeros of `e_i`, so each solve is `k^2/2` and the loop is `k^3/2` multiply-adds, with strided reads down the packed upper factor's columns.
- First principles: `v_j = 0` for `j < i`, so starting each solve at row `i` costs `sum (k-i)^2/2 = k^3/6`. The results are identical to the bit (the skipped terms are exact zeros).
- Shows up when: `emit_dfbetas` on `rls` (every emitted row, since the factor changes every row) and each `se_coef` read: at `k = 50` about 62,000 multiply-adds a row where 21,000 do.
- Better answer: start the substitution at `i` (pass the first non-zero index to `leverage_in`).
- Cost: no output moves; no state.
- On record: `PERF-09` (2026-12-05) covers the allocations in this function, not the operation count.

<a id="lin-07"></a>
### LIN-07: The active-set solver refactorises the free block from scratch at every iteration

- Severity: Low      Confidence: medium
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `qp.rs` unchanged.
- Where: `crates/rheon-core/src/qp.rs:1413-1456` (`solve_subproblem` to `cholesky_strict` at `:1702`), iteration cap `max(10 d, 200)`.
- What the code does: each iteration adds or drops one bound and then factorises `H_FF` again, `nf^3/6`.
- First principles: one index enters or leaves the free set per iteration, so the factor changes by one bordered row (add, `nf^2/2`) or one deleted row and column (Givens downdate, `nf^2`). A solve that moves `t` bounds costs `t nf^3/6` today against `nf^3/6 + t nf^2`.
- Shows up when: wide bounded fits far from the warm start, for example the first solve of `k = 200` non-negative features with half on the bound: about 100 iterations of 100-wide factorisations where one plus 100 updates would do, roughly a 15-fold difference for that solve. Steady state, where the warm start is usually optimal at once, gains nothing.
- Better answer: keep the factor across iterations and border or downdate it; refactorise when a pivot falls under the strict threshold.
- Cost: outputs can move in the last bits (a different elimination order), so it needs the owner's three-step check. No state.
- On record: nothing found.

<a id="area-gap"></a>
## Priors, clocks and label timing (GAP)

*Written with the built copy at hand: every "run" in this section is the library itself, through the public Python API. Working files: `scratch/gap-main/`.*

<a id="gap-01"></a>
### GAP-01: a column `coef_prior` under `label_clock` hands the fit labels that are not yet known

- **Severity**: High. **Confidence**: high on the behaviour, medium on how common the
  configuration is.
- **Checked**: run (`causal_prior3.py`, `causal_prior3b.py`).
- **Run on the built library:** Confirmed twice on the built library: by the reviewer, and again by the lead with a separate script. 600 rows, per-row label delays of 0, 1, 5 or 40, an undelayed upstream `ewridge` whose per-row `coef` feeds `coef_prior` of a child under `label_clock`. Adding 1,000 to one label at a time moved 102 of the child's predictions at rows before that label was known; the first is 40 clock units early. With the upstream under the same `label_clock`: 0 cells. With a constant delay (`label_clock = t + 7`): 0. With `embargo=7`: 0. Full record: [runs record, GAP-01](REVIEW-2026-12-11-RUNS.md#lead-gap-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `gap01_check.py` (102 cells), `causal_prior3.py` and `causal_prior3b.py` (135 and 99 cells, controls 0): identical. Cited code there: `bank/prior.rs`, `stream/held_rows.rs` unchanged; `_spec.py:1680-1696`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where**: `crates/rheon-polars/src/bank/prior.rs:382` (`extract_prior_column`, a row's value
  is its `post`), `crates/rheon-polars/src/stream/held_rows.rs:101-105` (`own_prior`),
  `python/rheon/_spec.py:1674-1690` (the guarantee).
- **What the code does**: under a delay, a held row keeps its own column value and is learned
  with it at its release (PLAN 626). The docstring gives the intended source, "an upstream
  spec's `coef` column", says the value "may already hold the row's target", and concludes "a
  value that holds a row's target reaches no prediction before that target is known". A row's
  upstream `coef` holds the targets of every earlier row as well. Under one shared `embargo`
  those are all known by the row's release. Under `label_clock` with a delay per row they are
  not: a later row with a short delay is released first and brings a value that holds an
  earlier row's label that is still in the future.
- **First principles**: TIME-RULES rule 1: a prediction uses a row's target only once that
  row's known time has passed. A prior is a function of targets, so the rule applies to every
  target the value holds, not only the row's own. The set of labels known at a release time is
  not a prefix of the arrival order once delays differ by row.
- **Shows up when**: `label_clock` with delays that differ by row (labels that close at an
  event, a barrier, a variable horizon), a column `coef_prior` fed from a first-stage bank that
  learns the same target with no delay, as the docstring describes. Measured: n = 600, delays
  drawn from 0, 1, 5, 40 clock units; adding 1000 to one row's `y` at a time (7 rows) moved 135
  prediction cells before the perturbed label's known time (99 with `group` and `weight`). Row
  60 (clock 141, label known at 181): `pred_y` at row 62 (clock 142) 0.0203 -> 2.331, row 63
  0.884 -> 1.559, row 64 0.372 -> 4.491, row 65 1.099 -> 4.135. Controls, same script: upstream
  with the same `label_clock`, 0 cells; `label_clock = clock + 7` for every row, 0 cells;
  `embargo = 7`, 0 cells.
- **Better answer**: the smallest step is the docstring: under `label_clock` the column must
  itself be causal at each row's clock (give the upstream spec the same `label_clock`; the
  control shows that is clean), and the last sentence of the guarantee is limited to a shared
  delay. The full fix is to apply a row's value only once every row that arrived before it is
  known: carry the running maximum of the label time down the arrival order and use, at a
  release, the value of the newest row whose running maximum has passed.
- **Cost**: docstring, none. The full fix is 8 bytes a held row and a second queue of values
  that outlive their rows, a schema change (rule 5).
- **On record**: follows IMP-01 of the 2026-12-05 review and PLAN 625 (1) / 626. 626's oracle
  is "the same stream with no delay and the target shifted", which has one shared delay; the
  per-row case is not in it.

<a id="gap-02"></a>
### GAP-02: under `prior_weight` a prediction is made at the weight of the last learned row, not decayed to the row predicted

- **Severity**: Medium. **Confidence**: high.
- **Checked**: run (`prior_gap.py`, `prior_gap_embargo.py`), with an independent numpy solve
  of the documented system in the same scripts.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `prior_gap.py`, `prior_gap_embargo.py`: identical. Slope +0.9077 at weight 14.93 after a step of 5,002; prediction -0.750931 where the decayed weight gives -0.161170. Cited code there: `ewridge/settle.rs:7-11` (one unrelated line of the file changed); `ewridge/prior.rs`, `docs/records/TIME-RULES.md` unchanged. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where**: `crates/rheon-core/src/ewridge/settle.rs:7-11` ("only under a window, since
  without one a solve after row `r` reads the same sums as one before row `s`"),
  `crates/rheon-core/src/ewridge/prior.rs:219` (`d0 = wj + tau`),
  `docs/records/TIME-RULES.md:38-39` (rule 3).
- **What the code does**: the prior's system is `(W S + ridge + tau D)beta = ...`: the data's
  weight `W` decays, `tau` does not. The coefficients a row is predicted with are those solved
  after the last learned row, at that row's `W`. The decay from there to the predicted row is
  applied to the sums only when the next row is learned.
- **First principles**: rule 3 says a learned row counts `weight * 0.5 ** (age / half_life)` at
  the row predicted, and that the shared part of the age may be left out "because that part
  changes no fit". With a fixed `tau` beside `W` the shared age does change the fit: it sets
  how far the child has gone back to the parent. The library's own answer one row later is the
  decayed one, so the two rows either side of a gap are predicted under different models.
- **Shows up when**: a child with `prior_from` and a gap in its own rows: every session open,
  every halted or thin name in a bank. Measured (`half_life = 20`, `prior_weight = 20`,
  `gap_cap = 200`, solve on every row, child slope near +0.9, parent near +0.11): after a halt
  of 5,000 the first row is predicted with slope +0.908 at `W = 14.93` (library `pred_y`
  -0.750931, equal to the undecayed reference to every printed digit); the documented system
  at the decayed weight `W = 0.0146` gives slope +0.115 and -0.161170. The next row has slope
  +0.150. With `embargo = 10` the stale slope +0.91 and `weight_sum` 14.9 hold for every row
  from 300 to 308 and change only at 310: after each gap the reversion to the parent arrives
  one embargo late. Without a gap the same thing is a steady shift: the data's share against
  `tau` is larger by `2 ** (step / half_life)`, and by `2 ** (embargo / half_life)` under an
  embargo (row 298, step 2: slope +0.824 against +0.794).
- **Better answer**: under a prior, treat the decay to the predicted row as part of the fit:
  when the step since the last solve has moved `W / (W + tau)` by more than the schedule's
  share, mark the fit due and solve at the read with `W` decayed to the row. The machinery
  exists for windows (`FitAge::Due`, `settle_at`, `read_copy_at` for rows of weight 0). The
  same applies to `ridge_scale = "sum"`.
- **Cost**: one extra solve on the first row after a gap; none on a regular stream if the test
  is the schedule's own share. Outputs move on those rows.
- **On record**: rule 3 is a recorded decision, and the stream review lists this as a lead,
  "noted, not measured". This reopens it with the measurement, for the case the rule's stated
  reason does not cover.

<a id="gap-03"></a>
### GAP-03: the prior's delay check compares the delays but not everything their clocks are counted on

- **Severity**: Low. **Confidence**: high on the behaviour; whether it is a leak depends on
  which spec's clock is taken as the truth.
- **Checked**: run (`causal_prior4.py`, `causal_prior2.py`).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `causal_prior4.py`, `causal_prior2.py`: identical. (a) the child's prediction moves 3 units of its clock after the perturbed row under an embargo of 10; (b) 3 leaked cells. Cited code there: `bank/prior.rs` unchanged. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where**: `crates/rheon-polars/src/bank/prior.rs:191-219` (`known_no_earlier`), `:303`
  (`row_embargo_passes_sooner`).
- **What the code does**: a parent is refused when its `embargo` is shorter, its `label_clock`
  or `clock` column differs, or (no clock) its `group` differs. It is not refused when its
  `session_gap` differs on a clock that restarts each session, or when its `weight` column
  differs under a row embargo. Both change how fast the parent's delay clock runs.
- **First principles**: the THY-01 / IMP-02 fix rests on "the parent knows a label no earlier
  than the child does". That needs the two delay clocks to be the same function of the rows,
  which is what PLAN 625 (4) already requires for formula targets.
- **Shows up when**: (a) `session` with a restarting clock, `embargo = 10` on both, parent
  `session_gap = 50`, child `session_gap = 1`: a label from the end of a session moves the
  child's prediction at the next open, 3 units later on the child's elapsed clock (52 on the
  parent's). (b) row embargo 5, parent with no `weight`, child with a weight column holding
  zeros: 3 cells move before the child's own row clock has counted 5, none before 5 rows of
  the stream.
- **Better answer**: extend `known_no_earlier` to refuse a parent whose `session`,
  `session_gap`, and (under a row embargo) `weight` differ from the child's when either has a
  delay, naming the difference, as 625 (4) does.
- **Cost**: a build-time check; no state, no output change for banks that pass.
- **On record**: follows THY-01 and IMP-02 (PLAN 625). 625 (4) requires equal clock policy only
  where a target is a window formula.

<a id="area-str"></a>
## The streaming layer: how rows reach a model and how outputs leave it (STR)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/stream/`.*

<a id="str-01"></a>
### STR-01: `emit_selected` ranks a half-life grid by errors averaged over different memories, so the shortest half-life wins by noise; one common scoring memory removes almost all of the loss

- Severity: High      Confidence: high
- Checked: reproduced (`scratch/stream/grid_select.py` -> `grid_select.out`;
  `scratch/stream/grid_select2.py` -> `grid_select2.out`). The re-implementation matches the
  figures the project's own guide prints for the library (below), which is the cross-check.
- **Run on the built library:** Confirmed by verifier v2. On a stationary stream the selected prediction has mean squared error 1.0434 against 1.0243 for the best fixed slot, and 41% of rows are served from the shortest half-life. Excess error is 193.7 (standard error 3.5) under today's rule against 2.4 (1.3) when every slot is scored over one common memory of 400 rows. Full record: [runs record, STR-01](REVIEW-2026-12-11-RUNS.md#run-str-01).
- **Corrected by the run:** The size of the common memory is a real choice: it trades a stationary stream against a switching one, so the repair needs a stated default and not only the mechanism.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `str01_grid.py`: identical. Selected 1.0434 against the best fixed half-life's 1.0243, 41.0% of rows on `@h25`; excess 190.2 ± 3.3 for the library's selection against 1.0 to 1.9 for selection on a common memory of 400 to 6,400 (4 seeds). Cited code there: `stream.rs:5110-5122`; `bank/assembly.rs` unchanged; `docs/DIAGNOSTICS.md:636-640`.
- Where: `crates/rheon-polars/src/stream.rs:5065-5077` (each instance folds its slots' squared
  residuals at that instance's own `lam`); `crates/rheon-polars/src/bank/assembly.rs:476-500`
  (`emit_selected` takes the least `sigma` across instances); `assembly.rs:407-474`
  (`emit_averaged` reads the same numbers); `docs/DIAGNOSTICS.md:586-590`;
  `docs/how-to/choose-among-a-grid-online.md:89`.
- What the code does: a `half_life` grid is one model instance per half-life. Each instance keeps
  `resid_var`, the exponentially weighted mean of its squared out-of-sample residuals, decayed by
  the factor its own fit decays by. Selection is the argmin of those numbers. So the slot at
  half-life 25 is scored over about 72 effective rows and the slot at 6,400 over about 18,500,
  and the two scores do not cover the same rows.
- First principles: choosing among forecasters is a comparison of mean losses, and the losses of
  two fits of the same target on the same row share the noise `e_t`. Scored over the same rows
  with the same weights, the difference of two slots' scores is
  `mean(2 e_t (a_j - a_i) + a_i^2 - a_j^2)`, with `a` each slot's own fitting error: the common
  `e_t^2` cancels (a paired comparison). Scored over different memories nothing cancels, and the
  score of a slot with Kish size `n_K = (1 + lam)/(1 - lam) = 2.885 h` carries a relative
  standard deviation of `sqrt(2/n_K)` under Gaussian noise: 16.7% at `h = 25`, 8.3% at 100, 4.2%
  at 400. In the guide's example the slots' true errors differ by 1.5 to 2.7%, so the ranking is
  decided by the short slot's noise, six to ten times the signal: it is chosen whenever its
  score happens to read low, about two rows in five. The cure is to score every slot with one
  decay, a memory of the comparison and not of any one fit. The library already does this for
  the lasso path (`select_half_life`, `spec.rs:306-308`).
- Shows up when: any `half_life` grid with `emit_selected`. On the guide's own data (seed 9,
  40,000 rows, half-lives 25 to 6,400) the guide prints, from the library: best fixed slot `@h100`
  1.0249, `pred_y__selected` 1.0439, and `@h25` selected on 41% of rows though its own error is
  1.0523. The re-implementation gives 1.0244, 1.0424 and 41.3% (27.2% `@h100`, 29.6% `@h400`,
  against the guide's 27% and 30%), and 87.5 changes of slot per 1,000 rows. With all five slots
  scored on one memory, same data, same predictions:

  | scoring | selected MSE | share on `@h100` | slot changes per 1,000 rows |
  |---|---|---|---|
  | each slot's own decay (the code) | 1.0424 | 27% | 87.5 |
  | common half-life 100 | 1.0251 | 47% | 28.3 |
  | common half-life 400 | 1.0246 | 76% | 8.9 |
  | common half-life 1,600 | 1.0247 | 97% | 1.7 |

  Over 12 seeds the excess error over the best fixed slot in hindsight is `188 ± 6` (in units of
  1e-4) for the code's rule and `2.6 ± 1.2` at a common half-life of 400, about 70 times less.
  On a stream whose best half-life changes (the slope's step alternating between 0.002 and 0.05
  every 5,000 rows, 8 seeds), the case the guide recommends `emit_selected` for, the code's rule
  is worse than simply fixing the best half-life (`+166 ± 15`), while a common memory of 400
  beats every fixed slot (`-137 ± 3`), and of 25 or 6,400 also beats it (`-123`, `-11`).
- Better answer: keep one more exponentially weighted mean of squared residuals per slot, folded
  with a decay shared by every instance of the spec, and rank on that. Give it a setting on the
  spec as the lasso has (`select_half_life`); a default of the geometric mean of the grid's
  half-lives did well in both experiments (400 here), and the longest half-life is the safe
  choice on a stable stream. `sigma`, `zscore`, drift and the conformal band keep each slot's own
  decay. Grids over `ridge` or `feature_sets` share one instance and one decay already, so
  nothing changes for them.
- Cost: one `f64` per slot and one weight per stream in state (a saved state gains a field); one
  multiply-add per slot per learned row, and one decay factor per row shared by all instances.
  `selected_<t>`, `pred_<t>__selected` and `pred_<t>__averaged` move on half-life grids; nothing
  else does.
- On record: known as a caveat, not decided. `DIAGNOSTICS.md:590` says "each slot's error decays
  at its own half-life, ranking shorter half-lives on fewer, fresher rows", and the how-to says
  "short half-lives average fewer rows and win streaks partly by noise". `ENHANCEMENTS.md` E13
  gives the reason for the design: it "reuses the per-slot residual variance added for E12, so it
  costs nothing extra". Nothing found in `PLAN.md`, `CHANGELOG.md` or the review records that
  weighs a common scoring memory.

<a id="str-02"></a>
### STR-02: `average_eta = 1` ignores how much evidence the scores hold, so the default average is worse than hard selection; the likelihood gives `eta = W/2`, which helps only once the scores share a memory

- **Title as filed:** `average_eta = 1` ignores how much evidence the scores hold, so the default average is close to an equal-weight mean; the likelihood gives `eta = W/2`. The run corrected it; see the bold lines below.
- Severity: High      Confidence: high
- Checked: reproduced (`scratch/stream/grid_select.py` -> `grid_select.out`,
  `grid_select2.py` -> `grid_select2.out`); the default's figure is also the guide's own.
- **Run on the built library:** Confirmed in part by verifier v2. Excess error of the default average is 233 (standard error 35), worse than hard selection at 194; the best fixed `eta`, about 10, gives 106. `eta = W/2` helps only together with [STR-01](#str-01)'s common scoring memory. Full record: [runs record, STR-02](REVIEW-2026-12-11-RUNS.md#run-str-02).
- **Corrected by the run:** The filed title called the default average "close to an equal-weight mean"; that overstates it (a plain mean scores 343). The finding's fallback for use without [STR-01](#str-01), half the smaller of the two slots' score weights, is not better than a fixed `eta` of 10.
- **Severity after the run:** Medium alone, High when paired with [STR-01](#str-01) (filed High).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `str02_eta.py`: identical. `average_eta=1`: 233.1 ± 34.8; `10`: 106.2 ± 1.7; selected 193.7 ± 3.5; equal-weight mean 343.5 ± 74.8. Cited code there: `spec.rs:3756-3758`; `docs/DIAGNOSTICS.md:638`.
- Where: `crates/rheon-polars/src/spec.rs:3737-3739` (default 1);
  `crates/rheon-polars/src/bank/assembly.rs:407-474` (`wgt = exp(-eta * (sigma^2/sigma^2_best - 1))`);
  `docs/DIAGNOSTICS.md:588`.
- What the code does: weighs each slot by `exp(-eta * (mse_i / mse_best - 1))` with `eta = 1`
  whatever the memory. A slot 1% worse than the best weighs 0.990; a slot 67% worse (the guide's
  `@h6400`) still weighs 0.51.
- First principles: for Gaussian errors of variance `sigma^2`, the log-likelihood of slot `i`
  over rows of weight sum `W` is `-(W / (2 sigma^2)) mse_i` plus a constant. Posterior model
  weights (Bayesian model averaging with forgetting, the dynamic model averaging of Raftery,
  Karny and Ettler 2010) are therefore `exp(-(W/2) (mse_i - mse_best) / sigma^2)`, and with
  `sigma^2` read as `mse_best` that is the code's form with `eta = W/2`. Under a scoring half-life `h`,
  `W = 1/(1 - 2^(-1/h)) = h / ln 2`, so `eta = h / (2 ln 2) = 0.72 h`: 72 at a half-life of 100,
  289 at 400. A fixed `eta = 1` is the answer for two rows of evidence. Review 2026-09-12 S23
  said the same in words ("the weights are bounded and do not sharpen as evidence accumulates");
  its fix made `eta` unit-free and left the size.
- Shows up when: every use of `emit_averaged` at the default. The guide's own table: default
  average 1.0570, worse than hard selection (1.0439), than three of the five fixed slots, and
  than `eta = 10` (1.0360). Over 12 seeds, excess error over the best fixed slot (units of 1e-4):

  | scores | `eta` | excess |
  |---|---|---|
  | own decay (the code) | 1 (default) | `224 ± 26` |
  | own decay | 10 | `103 ± 4` |
  | common half-life 400 (STR-01) | 1 | `180 ± 19` |
  | common half-life 400 | 10 | `34 ± 3` |
  | common half-life 400 | `W/2 = 289` | `-3.2 ± 1.1` |
  | common half-life 100 | `W/2 = 72` | `-2.7 ± 2.1` |

  With both changes the average is the only rule that beats the best fixed slot in hindsight on
  the stationary stream, and on the stream whose best half-life changes it leads every rule
  tried (`-175 ± 5` at a common half-life of 25, `-141 ± 4` at 400; the default is `+897 ± 52`).
- Better answer: default `average_eta` to half the weight sum of the scores it reads: with
  STR-01's common memory, `h_score / (2 ln 2)`; without it, half the smaller of the two slots'
  score weights. Keep `average_eta` as an override, documented as "rows of evidence, halved".
- Cost: none in state or time. `pred_<t>__averaged` moves at the default for every grid.
- On record: review 2026-09-12 S23 (the ratio form, fixed) names the missing sharpening and it
  was not taken up; `choose-among-a-grid-online.md:89` says the default "leaves too much weight on
  poor long half-lives". No decision found that keeps `1` on purpose.

<a id="str-03"></a>
### STR-03: `pred_<t>__selected` is null on every row where the slot with the lowest `sigma` is withheld by a gate, although other slots predict and `pred_<t>__averaged` is filled

- Severity: Medium      Confidence: medium (read from the code; not run)
- Checked: read. `scratch/stream/lab_grid.py`, part 3, is the test for the lab.
- **Run on the built library:** Confirmed by verifier v2. Under `min_weight=100`, 2,768 of 4,890 rows have a null selected prediction while other slots predict; at the default gates it is 1 row. Full record: [runs record, STR-03](REVIEW-2026-12-11-RUNS.md#run-str-03).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: third part of `str01_grid.py` and `str02_eta.py`: identical. `pred_y__selected` null on 2,768 of the 4,890 rows where the other slot predicts; `pred_y__averaged` null on 0. Cited code there: `bank/assembly.rs` unchanged; `stream.rs:587-596`.
- Where: `crates/rheon-polars/src/bank/assembly.rs:483-498` against `:429-436`;
  `crates/rheon-polars/src/stream.rs:586-595` (`ungated_spread`).
- What the code does: since task 278 the spread folds each slot's own prediction on rows a
  readiness gate withholds, so a gated slot has a finite `sigma`. `emit_averaged` takes its best
  score over slots with a finite `sigma` and a finite prediction. `emit_selected` takes the
  least `sigma` over slots with a finite `sigma` only, then writes nothing if that slot's
  prediction is not finite. It does not fall back to the best slot that predicts.
- First principles: the selection is a prediction to serve. A gate says a slot's output is not
  fit to serve on this row; the best servable prediction is then the best among the slots that
  are open, which is what the average already uses. The two outputs should read the same set.
- Shows up when: a grid in which one slot is gated for long while leading on `sigma`. With
  `min_weight` set above a short half-life's settled weight sum (`h / ln 2`: 36 at half-life 25)
  that slot never opens, yet by STR-01 it can lead on `sigma` on many rows (41% in the guide's
  example), so `pred__selected` is null on those rows for the whole stream. The default noise
  gate does the same to a short half-life with many features, and `min_settled_frac` to the long
  half-lives early in a stream. `sigma` is written on gated rows (`stream.rs:5098-5109`), so the
  loop sees a finite score there. The how-to says both outputs "are ready to serve immediately
  on every row".
- Better answer: in the `emit_selected` loop require `prd(mi, slot).is_finite()` in the same test
  as `s.is_finite()`, as the averaging loop does. If the name of the leading slot regardless of
  gates is wanted, write `selected_<t>` from the ungated ranking and the prediction from the
  gated one, and say so in OUTPUTS.
- Cost: none. `pred_<t>__selected` and `selected_<t>` gain values on rows that are null today.
- On record: nothing found. `DIAGNOSTICS.md:676` records that selection reads the ungated
  spread; it does not say the selected prediction is withheld with the leader.

<a id="str-04"></a>
### STR-04: Under a long memory `sigma` is the plain mean of squared warm-up errors, which are several times the noise, so `zscore`, the drift scale and the ranking read 6 to 40% too wide for the first thousand rows; the tree already holds the unbiased estimator

- Severity: Medium      Confidence: medium (a model of the stated rule; not run on the library)
- Checked: reproduced (`scratch/stream/sigma_warmup.py` -> `sigma_warmup.out`,
  `sigma_warmup2.py` -> `sigma_warmup2.out`, `sigma_warmup3.py` -> `sigma_warmup3.out`). `scratch/stream/lab_sigma.py` is the lab test.
- **Run on the built library:** Confirmed by verifier v2. `sigma` over the true noise, 10 features: median 1.41 at row 100, 1.16 at row 300, 1.06 at row 1,000; 30 features: 1.43 at row 300. Folding the recursive residual instead gives 1.00. `zscore` has standard deviation 0.71, 0.83 and 0.91 at those rows where 1 is intended. Full record: [runs record, STR-04](REVIEW-2026-12-11-RUNS.md#run-str-04).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `str04_sigma.py inf` and `str04_sigma.py h200`: identical. `sigma` over the true noise, median: 1.15 (3 features, row 100); 1.41, 1.16, 1.06 (10 features, rows 100, 300, 1,000); 1.43, 1.16 (30 features, rows 300, 1,000). `zscore` sd 0.71, 0.83, 0.91. Cited code there: `stream.rs:5085-5122`; `stream/model_cfgs.rs:2178-2189`; `crates/rheon-polars/src/checks.rs:715-751`; `crates/rheon-core/src/breaks.rs:386-397`. **New code:** `Breaks::studentized`, which the finding names as the source for its fix, now returns a normal score and not `v / s`; the spread itself is still kept, and the fold that feeds `sigma` is unchanged. Also looked at beside the new code by the update's reviewers: [BRK](REVIEW-2026-12-11-UPDATE.md#bears-brk).
- Where: `crates/rheon-polars/src/stream.rs:5040-5077` (the fold);
  `crates/rheon-polars/src/stream/model_cfgs.rs:2176-2187` (`read_floor`: one row per unknown for
  `ewridge`, 0 for every other model); `stream/pre_row_sigma.rs`; `checks.rs:664-684` and
  `rheon-core/src/breaks.rs:315-324` (the recursive residual and its spread, under `emit_breaks`).
- What the code does: from the first row a model can be read (`ewridge`: as many rows as
  unknowns), every out-of-sample residual is folded into `resid_var` at face value, including
  the rows the noise gate withholds as too noisy to serve. `sigma = sqrt(resid_var)` then scales
  `zscore`, the drift detectors, the conformal band, and the selection of STR-01.
- First principles: for least squares on `n` rows with `p` unknowns the error on a fresh row has
  variance `sigma^2 (1 + h_t)`, `h_t = x_t' (X'X)^-1 x_t`, with mean `p/(n - p - 1)` for Gaussian
  features: infinite at `n = p + 1`, 1 at `n = 2p + 1`. Summed from `n = p + 2` to `N` the excess
  is about `p ln(N - p)`, so under `half_life = inf` the mean square is about
  `sigma^2 (1 + p ln(N - p) / N)` plus a heavy tail from the first rows, and the excess decays
  only as `ln N / N`. Brown, Durbin and Evans' recursive residual `e_t / sqrt(1 + h_t)` has variance
  `sigma^2` at every row, which `DIAGNOSTICS.md:107-113` states and `Breaks` uses for
  `studentized`. The spread everything else reads does not use it.
- Shows up when: `half_life = inf`, or a half-life long against the rows seen, at each stream's
  start, each group's start, and after each reset. Simulated ratio of `sigma` to the true noise
  scale (2,000 streams, tiny ridge, the fold started at one row per unknown):

  | features | rows | `sigma`/true: median | 90th pct | recursive fold: median | 90th pct |
  |---|---|---|---|---|---|
  | 3 | 100 | 1.15 | 1.75 | 0.998 | 1.089 |
  | 10 | 100 | 1.40 | 2.97 | 0.999 | 1.096 |
  | 10 | 300 | 1.16 | 1.88 | 1.000 | 1.052 |
  | 10 | 1,000 | 1.06 | 1.33 | 1.000 | 1.028 |
  | 30 | 300 | 1.42 | 2.87 | 0.998 | 1.050 |
  | 30 | 1,000 | 1.15 | 1.75 | 1.000 | 1.028 |

  A `zscore` is small by the same factor, and a drift detector scaled by `sigma` is that much
  less sensitive. Under a finite half-life the early rows fade as `2^(-t/h)` and the excess lasts
  two to three half-lives (`sigma_warmup3.py`): with 10 features and a half-life of 200 rows,
  the median `sigma` is 1.33 times that row's own error scale at row 100, 1.14 at row 300 and
  1.00 from row 600; with 30 features and a half-life of 500, 1.77 at row 100, 1.38 at 300, 1.11
  at 600 and 1.07 at 1,000 (the benchmark itself is good to about 3%).
- Better answer: fold `e_t^2 / (1 + h_t)` and report `sigma_t = sqrt(mean * (1 + h_t))`, so
  `sigma` stays the error scale of the row it is shown on. Where the per-row `h_t` is not
  computed, the mean inflation `1 + p/(n - p - 1)`, started at `n = p + 2`, does as well in the
  simulation (median 0.99 to 1.00 at 100 rows and more, 90th percentile 1.03 to 1.11) at no
  per-row solve. This keeps task 278's rule (a gate moves no diagnostic) and is the same
  quantity EWR-01 asks the noise gate to read.
- Cost: no state. Per row one divide per slot, plus the fresh-row leverage where it is not
  already computed (`O(k^2)`; the mean form is `O(1)`). `sigma` and everything scaled by it move
  during warm-up and converge to today's values.
- On record: task 278 batch 17 (`stream.rs:586-595`, `DIAGNOSTICS.md:676`,
  `warm-up-and-readiness.md:20`) decided that the spread folds gate-withheld rows so that a gate
  moves no diagnostic. That decision is kept here. Nothing found on what those rows' errors do to
  a long-memory `sigma`.

<a id="str-05"></a>
### STR-05: `ljung_box`, `breusch_pagan` and `ramsey_reset` fold the raw residual although the guide says they consume the recursive residual; and under a finite memory with persistent features the residuals are autocorrelated by construction, so `ljung_box` rejects a correct model up to 12% of the time at a 5% level

- Severity: Low      Confidence: medium (level: a numpy model of the rule; mismatch: read)
- Checked: reproduced (`scratch/stream/lb_size.py` -> `lb_size.out`) and read.
  `scratch/stream/lab_ljung.py` is the lab test.
- **Run on the built library:** Confirmed by verifier v2: `ljung_box` rejects a true null on 9.3, 11.5 and 8.0% of streams at a nominal 5% with a feature autocorrelation of 0.95. Full record: [runs record, STR-05](REVIEW-2026-12-11-RUNS.md#run-str-05).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `str05_ljung.py`: identical. Rejections at the 5% level 4.7, 9.3, 3.3, 11.5, 8.0%. Cited code there: `checks.rs:1290-1313` against `:1283-1288`; `docs/DIAGNOSTICS.md:113`, `:528-530`. **New code:** under a horizon on the clock `ljung_box` is now null, with a notice, so that part of the finding does not apply there; the residual the other specification tests read is unchanged. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [BRK](REVIEW-2026-12-11-UPDATE.md#bears-brk), [FAC](REVIEW-2026-12-11-UPDATE.md#bears-fac).
- Where: `crates/rheon-polars/src/checks.rs:1160-1183` (`s.update(row.xs, row.preds[slot], e, ..)`
  with `e = row.resid[slot]`, also ARCH-LM and White) against `:1153-1158` (the tails take
  `rec`); `checks.rs:664-684` (`recursive` is filled only under `emit_breaks` or `emit_tails`);
  `docs/DIAGNOSTICS.md:113` ("CUSUM, CUSUM of squares, Ljung-Box, Breusch-Pagan, RESET, and
  Jarque-Bera all consume `v_t`"); `rheon-core/src/specification.rs:19-29` and
  `DIAGNOSTICS.md:478-480` (levels measured "on iid residuals").
- What the code does: the three specification tests read `resid`, not `resid / error_inflation`.
  The module's levels (4.6 to 6.0%) were measured "on iid residuals" and the guide's (2.0 to
  7.0%) on "clean rows"; neither says the features were persistent.
- First principles: the out-of-sample residual is `e_t = eps_t - x_t' d_{t-1}`, `d` the
  coefficient error. With no decay, dividing by `sqrt(1 + h_t)` gives exactly uncorrelated
  values, and the raw residuals are uncorrelated too (only their variances differ). With decay
  that cancellation fails. `d_{t-1}` loads on `eps_{t-l}` with weight `lam^l / W`, which gives
  `Cov(e_t, e_{t-l})` a term `-(lam^l / W) E[x_t' S^-1 x_{t-l}] sigma^2`; the coefficient error's
  own variance gives back about half of it (`1/n_K` against `1/W`, and `n_K = 2W - 1`). The net
  is of order `-lam^l (1 + k phi^l) sigma^2 / n_K` for `k` AR(1) features of coefficient `phi`
  and an intercept: a negative autocorrelation at every lag, larger with more persistent
  features and smaller with a longer memory. That gives the sign and the scaling; the sizes are
  the simulation's (the measured `rho_l` fall off faster in `l` than `phi^l`). For independent
  features only the intercept's `-1/n_K` is left and the level holds.
- Shows up when: a finite half-life with many persistent features, the usual financial design.
  Model exactly right, 10 lags, 24 half-lives, 5% level, Box-Pierce at Kish's `n` as the code
  computes it after 95% settling:

  | half-life | features | `phi` | mean `rho_1` | mean `Q` | rejections |
  |---|---|---|---|---|---|
  | 20 | 10 | 0 | -0.021 | 9.5 | 5.1% |
  | 20 | 10 | 0.95 | -0.114 | 10.8 | 8.6% |
  | 50 | 20 | 0 | -0.010 | 9.8 | 5.0% |
  | 50 | 20 | 0.95 | -0.092 | 12.3 | 11.9% |
  | 200 | 20 | 0.95 | -0.033 | 11.8 | 9.7% |
  | (true noise, no fit) 20 / 50 / 200 | | | | 9.5 / 9.8 / 9.9 | 5.6 / 5.8 / 5.3% |

  The last row reproduces the module's own figures, so the statistic is implemented as
  described; the excess comes from the fit.
- Better answer: (1) make the guide and the code agree: either feed `rec` to the specification
  tests where the model has an inflation, or strike them from the sentence at
  `DIAGNOSTICS.md:113`. Under no decay it changes only the weights; it does not cure (2).
  (2) Say in the reference note that the level is for independent residuals and that a
  short-memory fit on persistent features reads up to 2.4 times the nominal rate with a
  negative `rho_1`; or centre each `rho_l` by the fit's own term, which needs
  `E[x_t' G^-1 x_{t-l}]` per lag and is not cheap.
- Cost: (1) none in state; `ljung_box`, `breusch_pagan`, `ramsey_reset` move slightly in warm-up.
  (2) documentation only, unless the centred form is built.
- On record: task 221 (d) and review round 6 B-3 fixed the small-sample factor and measured the
  level on independent residuals (`specification.rs:19-29`). Nothing found on the level with
  fitted, persistent features, or on which residual the tests read.

<a id="area-bank"></a>
## Model bank, spec layer, saved state and threading (BANK)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/bank/`.*

<a id="bank-01"></a>
### BANK-01: `"auto"` Gram threads counts every task as equal, so one narrow spec beside a wide one takes the wide Gram's threads away

- **Severity / Confidence:** Medium / High that the rule gives 1 thread here; Medium on the size of the loss (the project's own single-spec measurements, not a run of a mixed bank).
- **Checked:** derived, and the rule reproduced: `scratch/bank/gram_share_mixed.py` re-implements `gram_share` and prints the share for mixed banks (a 2,000-feature spec beside 7 narrow tasks on 14 threads: share 1; the narrow tasks are 0.0009% of the work).
- **Run on the built library:** Mechanism confirmed by verifier v2: the mixed bank gets a share of 1 thread, and `gram_threads=4` set by hand is the workaround. The time lost could not be measured, because the test machine was too loaded to show any thread speed-up. Full record: [runs record, BANK-01](REVIEW-2026-12-11-RUNS.md#run-bank-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `bank01_gram.py` (pool of 4, 2,000 features, 256-row blocks, 3 rounds). Share of the call's CPU time on its busiest thread, old / new: wide spec alone 0.35 / 0.38; beside one narrow spec 0.35 / 0.37; beside two narrow specs 0.53 / 0.55, the same profile as `gram_threads=1` (0.53 / 0.58); `gram_threads=4` beside two 0.36 / 0.33. Cited code there: `bank.rs:1064-1079` (the same lines at both commits; the file changed further down), `pool.rs` and `spec/kind.rs` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `crates/rheon-polars/src/bank.rs:1064-1079`; `crates/rheon-polars/src/pool.rs:117-123`; `crates/rheon-polars/src/spec/kind.rs:315-320`.
- **What the code does:** each phase computes one `share = gram_share(work.len(), pool)` where `work` is every (spec x group) task of the phase, whatever its width, and hands that share to every `ewridge`/`ew_cov` model whose `gram_threads` is `"auto"` or not given. `gram_share` is 1 once `2 T > P`.
- **First principles:** the rule answers "how many threads are idle while my task runs". That depends on how long the other tasks hold their threads, which is their work, not their count. Tasks whose work is a millionth of the wide task's free their threads at once; counting them as equals models a pool that is busy when it is idle. The record (PLAN-ARCHIVE-4, task 253; `docs/GRAM.md:247-272`) shows the rule was fitted on banks of equal groups only (1, 4, 7, 14, 28 groups of one width), where count and work agree; `bank/threads_tests.rs` tests the same cases.
- **Shows up when:** a bank holds one wide spec (hundreds to thousands of features, one or a few groups) and anything else with `2 T > P` tasks in total: a baseline `ewm` or `ar` spec per symbol, a diagnostic spec, a grouped narrow ridge. On 14 threads, 7 narrow groups are enough; on 4 threads, 2. The wide Gram then updates on one thread while the rest of the pool sits idle after the first microseconds. The project's own figures for the wide spec alone are 2.9-3.0x at 2,000 features and 3.5x on a 256 block (14 threads against 1), so adding a trivial spec to the bank can cost the wide spec about that factor. Nothing is wrong in the numbers (the tiling is deterministic at every count); it is time only, and it is silent.
- **Better answer:** count tasks by work. With `w_i = rows_i x instances_i x (k_i + 1)^2` (the unit `bank/inline.rs` already computes), use `T_eff = ceil(sum w / max w)` in place of `work.len()`. Equal tasks give `T_eff = T`, so every measured case keeps its share (the script asserts this for pools of 4, 14, 64 and 1-64 tasks); the mixed bank above gives `T_eff = 2` and the full pool. A per-task share (`sum w / w_i`) is finer and also helps a wide spec with one heavy group, but one number a phase is the smaller change. Outputs do not move in any bit.
- **Cost:** a few lines in `process` plus tests for mixed widths; one measurement of a mixed bank to confirm (wide k = 800 and 2,000 beside 20 and 500 narrow groups). No state or API change.
- **On record:** task 253 records the rule and its measurements; no entry considers unequal tasks (grep of `PLAN.md`, `docs/GRAM.md`, `use-more-cores.md` for narrow/mixed/uneven). Review 2026-12-05 `PERF-08` (1) is a different cause (one heavy narrow group that cannot split); the work-weighted count would not fix that one.

<a id="bank-02"></a>
### BANK-02: a ridge grid in `rheon.gram.solve_subsets` pools every subset's Grams again for each ridge value

- **Severity / Confidence:** Medium / High on the structure; Medium on the size (timed on a numpy model, not the library).
- **Checked:** read, and the cost reproduced as a model: `scratch/bank/subsets_ridge_grid.py` (output kept in `subsets_ridge_grid.out`) re-implements the pooling update and one ridge fit in numpy and times them. Per subset, one thread, grid of 20: 250 Grams of 20 columns, pooling 1.4 ms against 0.03 ms a fit, 14x faster pooled once; 2,500 Grams of 100 columns, 19x; 250 of 300, 10x; 60 of 500, 3.8x; 38 of 2,000, 2x. The machine was under load and numpy's pooling is within a small factor of the Rust loop, not equal to it, so read these as the shape, not the digits.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `python/rheon/gram.py`, `rheon-polars/src/gramfit.rs`, `rheon-core/src/gramfit/merge.rs` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `python/rheon/gram.py:3104-3106` and `:3122-3131` (`[fit_jobs(r) for r in ridges]`, `[fit(r) for r in ridges]`); `crates/rheon-polars/src/gramfit.rs:509-512` (the merge in `JobContext::subset`), `:168` and `:263` (`Ridge { ridge: f64, .. }`, one value a call); `crates/rheon-core/src/gramfit/merge.rs:249-268`.
- **What the code does:** the native call takes one ridge. For a grid the Python side calls it once per value, and each call pools every subset from its parts (and re-forms every draw's cross moments) before factorizing.
- **First principles:** the pooled Gram of a subset does not depend on the ridge; only the factorization of `C + r I` does. Pooling a subset of `S` Grams of `k` columns touches `S k^2` cells (each with a blend, a divide and a mean-gap product); a fit is about `k^3` flops of dense, vectorized work. Pooling is the larger part whenever `S` is not small beside `k`, which is the usual case for per-day or per-symbol Grams of tens to a few hundred columns. A grid of `R` values costs `R (M + F)` as written and `M + R F` pooled once, a factor near `R` when `M >> F`.
- **Shows up when:** cross-validating a ridge over a grid on closed-group Grams: leave-one-period-out, bootstrap or stability selection over hundreds of daily Grams, 10-30 ridge values. With few wide Grams (the 38 x 2,000 case task 227 timed) the factorization dominates and little is lost.
- **Better answer:** pass the grid into the native call: `JobFit::Ridge { ridges: Vec<f64>, .. }`, pool once per subset and draw, then run `ridge_fits` per value on the pooled Gram. Each value's arithmetic is unchanged, so every bit is. A further step, which does move last bits and so needs the owner's word: for leave-one-out complements, prefix and suffix pools give all `N` complements in `O(N k^2)` instead of `O(N^2 k^2)`.
- **Cost:** a signature change across `gramfit.rs`, the `rheon-py` binding and `gram.py`; the stacking code in `gram.py` gets shorter. No public API change.
- **On record:** CHANGELOG 11878 ("`solve_subsets` takes a ridge grid") and PLAN-ARCHIVE-3 task 227 (3.0 s against 76 s at 2,000 columns, 38 Grams, 100 subsets, one ridge). `gram.solve` already shares one decomposition across a grid (`gram.py:1882-1937`); nothing records the per-value re-pooling in `solve_subsets` as a choice.

<a id="bank-03"></a>
### BANK-03: the default chunk is 100,000 rows at every width, so memory in flight grows with the columns read while the cost it guards against does not

- **Severity / Confidence:** Medium / Medium (arithmetic from the project's own figures; no memory measured).
- **Checked:** derived; table in `scratch/bank/chunk_rows.py` (output `chunk_rows.out`).
- **Run on the built library:** Confirmed by verifier v2: peak memory is 1,413 MiB at 500 columns and 2,931 MiB at 1,000 columns at the default chunk. Full record: [runs record, BANK-03](REVIEW-2026-12-11-RUNS.md#run-bank-03).
- **Corrected by the run:** The gain from a smaller chunk is smaller than the finding implies: a 10,000-row chunk cuts the peak 2.2 times at 500 columns and 1.9 times at 1,000, not ten times, because Polars' own read-ahead sets a floor.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `bank03_run.py`, 500 columns by 300,000 rows, three runs a build. Peak memory at the default chunk: 1,509, 1,573, 1,689 MiB old; 1,534, 1,573, 1,697 new. At `chunk_size=10000`: 797, 952, 1,019 old; 609, 930, 1,008 new. Cited code there: `runner.rs`, `python/rheon/polars/_bank.py`, the how-to unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `crates/rheon-polars/src/runner.rs:431-433` (`DEFAULT_CHUNK_SIZE = 100_000`, "enough to amortize the per-chunk work, small enough to keep three frames of it in memory"); `python/rheon/polars/_bank.py:1957`; `docs/how-to/set-the-chunk-size.md:76-80`.
- **What the code does:** a query is read in chunks of 100,000 rows unless the caller sets `chunk_size`. The guide gives the hand-off as about 0.8 us per column per chunk and says at least three chunks are in flight.
- **First principles:** the two things the constant trades are both known. The hand-off per cell is `0.8 us / rows`: it does not depend on the width, and at 100,000 rows it is 0.8% of even a bare 1 ns/cell copy. The bytes in flight are `3 x 8 x columns x rows`: 0.2 GiB at 100 columns, 2.2 GiB at 1,000, 22 GiB at 10,000, before the bank's own row-major copy of the features. So the comment's "small enough to keep three frames in memory" holds only for narrow frames, and the guide's own wide-frame example uses 20,000 rows. Elsewhere the bank already budgets by bytes: its internal runs (`stream/chunk_out.rs:645`, 2 MiB) and its output morsels (`_frame.py`, 1 MiB).
- **Shows up when:** a bank reads several hundred columns or more with the default: wide feature frames for `ewridge`, `marginal` screens, `ew_cov`. Peak memory is set by a constant the user did not choose, and `max_total_bytes` does not see it (it counts state, not chunks).
- **Better answer:** derive the default from a byte budget over the columns the specs read: `rows = clamp(B / (8 x columns), 10_000, 100_000)` with `B` about 64 MiB. Narrow frames keep 100,000 (up to about 80 columns); 1,000 columns get 10,000 rows and 0.2 GiB in flight where the hand-off is still under 1% of any real per-row work at that width. A given `chunk_size` wins as now.
- **Cost:** small in code. It is visible, though: without a `coef` cadence, `coef` appears on each chunk's last row, so the rows that carry it would move for wide frames, and the default would depend on the specs. That needs a release note and the owner's decision; predictions and state are chunk-invariant and do not move.
- **On record:** the constant and the guide; no entry weighs a width-aware default (grep of `PLAN.md`, `ENHANCEMENTS`, `PERFORMANCE-LOG.md` for the constant and "default chunk").

<a id="bank-04"></a>
### BANK-04: a default written out is a different spec at load, fixed one field at a time; and a default left out is pinned by the state for some settings and re-read from the code for others

- **Severity / Confidence:** Low / High on the refusal, Medium on the split (read, not run).
- **Checked:** read.
- **Run on the built library:** First half confirmed by verifier v2: a state saved from a spec at its defaults is refused at load when the spec spells out `ridge=1e-6`, `min_settled_frac=0.0`, `drift_delta=0.5`, `resid_autocorr_lag=1` or `average_eta=1.0`; other written-out defaults are accepted. The second half (which defaults a state pins) was not tested. Full record: [runs record, BANK-04](REVIEW-2026-12-11-RUNS.md#run-bank-04).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `bank04_defaults.py`, `bank04b.py`: identical. The load is refused when `ridge=1e-6`, `min_settled_frac=0.0`, `drift_delta=0.5`, `resid_autocorr_lag=1` or `average_eta=1.0` is spelled out. Cited code there: `spec.rs:3214-3241`, `:3674-3749`; `bank.rs:5173-5239`; `stream.rs:154`; `stream/build.rs:376`; `stream/model_cfgs.rs:180`, `:191`. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **At `2e11f39` (extension of 2026-12-12, run):** Stands, wider. Two options that these commits added join the list: with `nb_prior_odds=1.0` or `leaf_conformal_window_rows=1000` written out, the fresh outputs are identical and the load of a saved state is refused.
- **Where:** `crates/rheon-polars/src/spec.rs:3195-3222` (`fill_defaults`: only `drift_action "flag"`, `on_step_back "error"`, `held_overflow "refuse"`); `crates/rheon-polars/src/bank.rs:5169-5235` (comparison after `fill` and `unsharded`, which adds `bocpd`'s default `hazard_rows`); `spec.rs:3655-3730` (`*_or_default`); `stream.rs:153` with `stream/build.rs:361` and `stream/model_cfgs.rs:180,191` (the `ewridge` default ridge `1e-6` written as a literal in each); `crates/rheon-polars/src/defaults.rs` (`resolved_defaults`).
- **What the code does:** at load the caller's specs are compared with the saved ones for equality after four hand-picked defaults are made canonical. Every other default (about fifty: `ridge=1e-6`, `min_weight`, `drift_delta=0.5`, `max_error_inflation`, ...) compares `None` against the written value as different, and the load is refused. Separately, a setting left as `None` is restored from the saved model configuration when it lives in the model (the ridge, the decay) but resolved again from the code at load when it lives in the stream (`min_settled_frac`, `max_error_inflation`, `conformal_rate`, diagnostic lags).
- **First principles:** two specs that resolve to the same configuration are the same fit; equality should be tested on what the spec means, not on how it was spelled. And a state file should pin either all of the configuration that shaped it or none: a file that pins half gives, after a release that changes a default, a bank that continues under a mix of the old and the new with no notice. The careful user's remedy before such an upgrade, writing the old default into the spec, is exactly what the load refuses.
- **Shows up when:** a spec is edited to spell out a default between save and load (documentation, a config linter, pinning before an upgrade); or any default changes in a release, which other findings of this review propose (`EWR-02` the default ridge, `REG-02`/`REG-03` the drift defaults).
- **Better answer:** compare the resolved configuration. `resolved_defaults` already reads every default off a built stream; comparing `spec + resolved defaults` on both sides removes the four special cases and the class. For the split, write the resolved stream-level defaults into the saved spec at save (the file then pins all of it), or name in the load's notices each default that resolved differently from the file's. One shared constant for the `ewridge` default ridge instead of three literals.
- **Cost:** moderate: the comparison is one function, but the saved spec gaining resolved values is a schema change (rule 5) and needs a version step; the notice-only form does not.
- **On record:** review 2026-12-05 `IMP-04` reported `held_overflow="refuse"` and task 654 fixed that field alone, so this is the rest of that class. `STATE-CONTINUATION.md:77-92` (eleventh exception, task 331) shows the owner knows a `None` budget is re-read at load and decided that case on its own merits; this reopens the general rule, not that case.

<a id="bank-05"></a>
### BANK-05: text group keys are hashed a byte at a time on every row

- **Severity / Confidence:** Low / Medium (cycle counts from the dependency chain, not a timing).
- **Checked:** derived.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `bank.rs:236-245`, `:263-268` and `bank/groups.rs` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `crates/rheon-polars/src/bank.rs:236-245` (`fnv1a`), `:263-268` (`session_hash`); `crates/rheon-polars/src/bank/groups.rs:348-357` (the `Str` arm of `group_indices`).
- **What the code does:** each row of a text group column is hashed with FNV-1a over its bytes, then looked up in a map keyed by that hash and confirmed against the string view.
- **First principles:** FNV-1a is a serial chain of one xor and one 64-bit multiply per byte, about 4 cycles a byte: 60-70 cycles for a 16-byte symbol, per row, per distinct group column. A word-at-a-time hash does the same key in 15-20. The partition hash is local to the chunk (the map is rebuilt each call and confirmed by comparison); only the session hash is written to state (`prev_session`), so the group hash can change with no schema step. Strings of 12 bytes or fewer sit wholly inside the 128-bit view the code already reads, so they can be hashed as two words with no pointer chase.
- **Shows up when:** grouped banks keyed by ticker or other text, narrow specs: roughly 10-15 ns a row saved where the fastest grouped bank spends on the order of 100-200 ns a row. Integer keys are unaffected.
- **Better answer:** hash the group key with xxh3-64 (already linked for the checksum) or, for inline views, the two view words through `FixedHasher`'s finalizer; keep FNV-1a for the persisted session hash only. Group order and every output stay the same, since groups are ordered by first appearance and confirmed by key.
- **Cost:** small; one function and the test that pins integer and text keys to the same hash (`integer_group_keys_match_the_string_cast`) must be kept in step, since integer keys are hashed as their text.
- **On record:** PLAN task 431 did this work for the window operators' keys ("hashed per row, +24 ns a grouped row, 15-20 recoverable"); review 2026-09-12 D7 fixed the hash as one shared with the session; nothing records the bank's per-row cost.

<a id="area-gap2"></a>
## Data layer: saved state, spec validation, merges and bars, the Python boundary (GAP2)

*Written with the built copy at hand: every "run" in this section is the library itself, through the public Python API. Working files: `scratch/gap-data/`.*

<a id="gap2-01"></a>
### GAP2-01: `bank.check()` fails with "a defect in rheon" for any spec with a one-sided coefficient bound

- Severity: Medium      Confidence: high
- Checked: run (script) (`check_json.py`, `validate3.py`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `check_json.py`, `validate2.py`: same results. `bank.check()` raises "a setting does not read back from its JSON ... a defect in rheon" for `coef_min=0` alone, `coef_max=1` alone, and `sgd(loss="huber", huber_delta=inf)`. Cited code there: `defaults.rs:36-54`, `:62-70` unchanged (11 lines added below them).
- Where: `crates/rheon-core/src/constraint.rs:39-43` (the fields); `crates/rheon-polars/src/defaults.rs:36-54, 62-70` (the round trip that refuses); `python/rheon/polars/_check.py:1227-1235` (the only caller); `crates/rheon-py/src/lib.rs:1927-1932`.
- What the code does: `Constraint { lo: Vec<f64>, hi: Vec<f64>, .. }` holds `-inf`/`inf` for "no
  bound on this side" and serialises them as plain `f64`. `resolved_defaults` writes the model's
  configuration to JSON and reads it back (`faithful_json`) to prove nothing was lost; `serde_json`
  writes an infinity as `null`, the read back fails, and the function returns
  `spec defaults: a setting does not read back from its JSON (invalid type: null, expected f64), which is a defect in rheon. Open an issue ...`.
  `bank.check()` calls it for every spec, so the whole check raises `ValueError`. Run:

  | spec | `check()` | `fit_predict` | `write_json` | save/load |
  |---|---|---|---|---|
  | `ewridge`, no bounds | ok | ok | ok | ok |
  | `ewridge(coef_min=0.0)` | **raises** | ok | ok | ok |
  | `ewridge(coef_max=1.0)` | **raises** | ok | ok | ok |
  | `ewridge(coef_min=0.0, coef_max=1.0)` | ok | ok | ok | ok |
  | `sgd(coef_min=0.0)` | **raises** | ok | ok | ok |
  | `pa(coef_min=0.0)` | **raises** | ok | ok | ok |
  | `sgd(loss="huber", huber_delta=inf)` | **raises** | ok | ok | ok |

  It raises before and after rows are fed. The fit itself, the state file and the JSON export are
  unaffected.
- First principles: a non-negative fit (`coef_min=0`) is the most common constraint there is
  (long-only weights, non-negative loadings). The diagnostic a user reaches for when a constrained
  fit looks odd is the one call that cannot run on it, and the message tells the user the library is
  broken and to open an issue.
- Shows up when: `bank.check()` on a bank holding any `ewridge`/`sgd`/`pa` spec with only one of
  `coef_min`/`coef_max`, or an `sgd` Huber loss with an infinite cut.
- Better answer: give `Constraint::lo`/`hi` (and `sgd`'s `huber_delta`) the `humanfloat` encoding
  the other configuration fields use, so an infinity is written `"inf"`; that needs the state
  reader to keep accepting the bare-float form already on disk (msgpack carries infinities, so
  only the JSON side changes). Add one test that runs `resolved_defaults` over a spec of every
  model with every optional bound set to each of none / one side / both.
- Cost: small; one serde attribute per field plus the sweep test. No bit of any fit moves.
- On record: the same class was fixed for other fields (`CHANGELOG.md:5608-5610`: `kmeans`'
  `update_every`, `split_merge_every` and `corrchange`'s `permute_every` at `inf` "write `"inf"` in
  JSON, where `null` made `resolved_defaults` and the state's JSON export refuse"). The bounds and
  `huber_delta` were not in that batch. No entry for them in `PLAN.md`.

<a id="gap2-02"></a>
### GAP2-02: One `fit_predict(DataFrame)` call cannot be interrupted, and an interrupt that arrives during it discards output the bank has already learned

- Severity: Medium      Confidence: medium (the absence of signal checks is certain; what the user sees on Ctrl-C is derived, not run)
- Checked: read (grep) for the signal checks; run (script) for the timings (`gil_test.py`, `gil2.py`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `gil_test.py`, `gil2.py`: same behaviour. `check_signals` appears 0 times in the binding crate, which no commit touched. One native call over 1,500,000 rows took 2.83 s old, 2.12 s new (load-dependent).
- Where: `crates/rheon-py/src/` (no `check_signals` in any file: `grep -c` gives 0 for `lib.rs`, `gramfit.rs`, `gbdt.rs`, `class_metrics.rs`, `gw_metrics.rs`); the long calls run under `py.detach` in `lib.rs`.
- What the code does: every long call releases the GIL (measured: a counting thread ran at 76% of
  its solo rate during a 4.74 s `fit_predict` of 1.5M rows x 12 features, `rls`; 58% against a
  pure-Python busy main thread), but nothing between entry and return asks Python whether a signal
  is pending. Python only raises `KeyboardInterrupt` once the native call has returned. So Ctrl-C
  during one eager `fit_predict` waits for the whole frame, the bank learns every row, and then the
  exception replaces the returned frame: the predictions are gone and the bank has moved on.
  Feeding the same frame again is a step back on a clocked spec. Batches from a `LazyFrame` return
  to Python between chunks (every 0.09 s or less in the run, 15 batches), so that path is
  interruptible at chunk grain.
- First principles: an interrupt should stop the work soon and leave the object in a state the
  user can reason about. Here it does neither: it is honoured only after all the work is done, and
  the state has changed while the result is thrown away.
- Shows up when: a large in-memory frame (the call scales with rows; 1.0-4.7 s for 1.5M rows here,
  minutes for a day of ticks with many specs) in a notebook or REPL, where Ctrl-C is the normal way
  to stop.
- Better answer: the bank already feeds a frame in bounded runs of rows. Between runs, re-attach
  and call `py.check_signals()` (a few times a second is enough). On an interrupt, either stop
  before the next run and return the error with the bank marked exactly as it is after a refused
  chunk (so the next call says what happened), or, cheaper, do not check during the call but
  document that `fit_predict` on a `DataFrame` is atomic to Ctrl-C and that the `LazyFrame` path is
  the interruptible one. The first is the better answer.
- Cost: moderate. The check is cheap; the work is deciding and testing the bank's state after a
  stop in mid-frame (rows learned so far have no output). Re-attaching a few times per second costs
  nothing measurable.
- On record: nothing found for `check_signals`, `KeyboardInterrupt` or Ctrl-C in `PLAN.md`,
  `ENHANCEMENTS.md` or `CHANGELOG.md` (grep).

<a id="gap2-03"></a>
### GAP2-03: Only the pipeline checkpoint syncs its directory; `bank.save`, the CLI's output and `--save-state`, and the stream states do not, so the CLI's "commit strictly together" order is not crash-safe

- Severity: Low      Confidence: medium (the system calls are observed; the loss needs a power cut and was not produced)
- Checked: run (script) (`save_steps.py`, `strace` output in `state/strace.txt`) and read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `save_steps.py` under a system-call trace, both builds: `bank.save` syncs the temporary file and renames it, with no sync of the directory; `save_checkpoint` syncs the file, renames it and syncs the directory. Cited code there: `bank.rs:5518-5523`; `runner.rs`, `atomic.rs`, `checkpoint.rs` unchanged.
- Where: `crates/rheon-polars/src/bank.rs:5503-5508` (`save`), `runner.rs:2246-2252` (output file) and `runner.rs:1081-1178` (output, then state), `atomic.rs:24-27` (the limit, stated), `checkpoint.rs:265` (the one `commit_durable` caller); `docs/explanation/state-and-resuming.md:115`.
- What the code does: `bank.save` traced: `openat(.steps.state.tmp<pid>-<token>-0, O_WRONLY|O_CREAT|O_EXCL)`, `write`, `fsync(file)`, `rename`. No `fsync` of the directory.
  `save_checkpoint` opens the directory first and syncs it after the rename. The temp file is in
  the destination's directory, the file is synced before the rename, the destination is never
  removed first: readers see old or new, never part, and a power loss cannot leave an empty or
  half-written state. What is missing is durability of the rename itself.
- First principles: three costs follow, none of them stated where a user would look.
  1. A `save` that has returned can be undone by a power loss (the old state comes back; on a first
     save, no file). A caller that commits an offset or deletes input after `bank.save` returns is
     relying on something only `save_checkpoint` promises (`docs/STATE-WORKFLOW.md`, checkpoint
     table). `ModelBank.save`'s docstring (`python/rheon/polars/_bank.py:4637`) says what cannot
     happen (an empty file) but not this.
  2. The explanation page says "Use the command line whenever state and output must commit strictly
     together" (`state-and-resuming.md:115`). The runner renames the output, then renames the
     state, with neither rename synced. On one journaled filesystem the two renames reach disk in
     order, so the bad pairing cannot occur. With output and state on different filesystems (output
     to a data volume, state beside the job) a power loss can keep the new state and lose the new
     output: the next run resumes past rows whose predictions were never stored. That is the exact
     failure the sentence sends the user to the CLI to avoid.
  3. `clear_stale` (`atomic.rs:104-140`) removes week-old temporaries only when the same
     destination name is saved again. The docs recommend dated state names
     (`ridge-2026-01-02.state`, `state-and-resuming.md:117`); a temp left by a killed save of a
     dated name is never looked at again.
- Shows up when: power loss or kernel crash within seconds of a save; state and output on
  different filesystems; dated state names with killed runs.
- Better answer: in the runner, commit the output with `commit_durable` before starting the state
  save, and the state with `commit_durable` too: two directory syncs per run, which is nothing
  beside a run. For `bank.save`, either do the same (the file header measures a directory sync at
  about the cost of the file sync) or add one sentence to the docstring and to
  `resume-from-a-saved-state.md` saying a save is atomic but durable only once the directory is,
  and that `save_checkpoint` is the call that waits. For stale temps, match any
  `.<anything>.tmp<pid>-<token>-<seq>` in the directory older than the bound, not only this
  destination's.
- Cost: small. One extra `fsync` per save (the header's own figure: 0.13 ms plain `fsync`, about
  4 ms for `F_FULLFSYNC` on macOS, which is not used).
- On record: the limit is stated in the module header (`atomic.rs:24-27`) and the checkpoint's
  promise in `STATE-WORKFLOW.md`. `PLAN.md` 649 made the temp names safe and added stale clearing;
  `PLAN.md:1588` records `F_FULLFSYNC` on save as "not pursued ... a durability guarantee, not a
  defect". Neither covers the runner's output-then-state order across a crash, nor the dated-name
  temps. The bank reviewer marked the atomic write sound by reading; this adds the trace and the
  three costs.

<a id="gap2-04"></a>
### GAP2-04: Out-of-range and wrong-typed arguments at the Python boundary reach the user as raw conversion errors, or are quietly accepted

- Severity: Low      Confidence: high
- Checked: run (script) (`pyargs.py`, `merge_test.py`, `bars_test.py`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `pyargs.py`: identical (85 lines). Cited code there: `crates/rheon-py/src/lib.rs`, `_bank.py`, `stream.py` unchanged.
- Where: `crates/rheon-py/src/lib.rs` (the `chunk_size` and `max_total_bytes: Option<f64>` parameters, `lib.rs:534, 707, 1283`); `python/rheon/polars/_bank.py:624` (`check_lookahead`); `python/rheon/polars/stream.py` (`merge`, `bars`, `refresh_time`, `with_windows`).
- What the code does (the rest of the surface words its refusals well, which is why these stand out):

  | call | what comes back |
  |---|---|
  | `chunk_size=2**64` or more in `fit_predict_batches`, `lf.rheon.fit_predict`, `merge`, `refresh_time`, `bars`, `with_windows` | raw `OverflowError: int too big to convert` (2**63 is accepted) |
  | `bars(max_state_bytes=2**64)` / `max_total_bytes=2**64` | serde text: `invalid bars: max_state_bytes: invalid type: floating point 1.8446744073709552e+19, expected u64` |
  | `max_total_bytes="1e9"` | raw `TypeError: must be real number, not str` |
  | `max_total_bytes=True` | accepted as 1 byte (then refused for size, with a message about 1 byte) |
  | `check_lookahead(n=-1)` | raw Polars `InvalidOperationError: conversion from i32 to u32 failed` |
  | `check_lookahead(n=2.5)`, `n=True` | accepted (2 rows; 1 row) |
  | tiny `bars` threshold, `tdigest(compression=1e300)`, `ddsketch(relative_accuracy=1e-300)`, `tdigest(quantiles=[1e-320])` | refused correctly, but the message prints the number as a 300-digit decimal |

- First principles: the library's rule elsewhere is that a refusal names the parameter, the value
  and what to set. These few skip the Python-side check that every spec field gets.
- Shows up when: a typo'd or computed size or count.
- Better answer: run these arguments through the same int/float checkers the spec builders use
  (bool refused, whole number, range 1 to 2**63-1) before they cross into Rust; print floats in
  messages with the shortest round-trip form.
- Cost: small.
- On record: the same kind was fixed for `seed` (`CHANGELOG.md:9070`: "outside 0 to 2**64-1 raises
  `ValueError` (was `OverflowError`)"). `chunk_size` and the byte limits were not.

<a id="gap2-05"></a>
### GAP2-05: Values that cannot mean anything are accepted and yield a stream of nulls or nonsense with no word

- Severity: Low      Confidence: high
- Checked: run (script) (`validate.py`, `validate2.py`, `validate3.py`, `validate_lists.py`, `durations.py`; outputs in `state/validate_<model>.txt`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `validate.py`, `validate2.py`, `validate3.py`, `validate_lists.py`, `durations.py`: same results (differences: list order, one object address). The Kalman row: all 600 predictions null with `withheld_reason` null on 596. Cited code there: `arrow.rs` unchanged. **New code:** `horizon_span`, `robust_se_span` and `smooth_span` take 1e-300, 1e300 and a span below the clock's resolution without a word; see [HSP-07](REVIEW-2026-12-11-UPDATE.md#hsp-07). Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).
- Where: the builders in `python/rheon/_spec.py`, `python/rheon/_spec_kalman.py` and the checks in `crates/rheon-polars/src/spec/`; the resolution rule that exists for `gap_cap` is at `crates/rheon-polars/src/arrow.rs:1672`.
- What the code does: validation is thorough for kind and sign (NaN, infinities where they have no
  meaning, zeros, negatives, bools, strings, fractions for counts, crossed bounds, infeasible sums
  and repeated grid values are all refused with worded messages, and durations parse strictly).
  What it does not test is magnitude against the clock or against the library's own limits:

  | accepted | result |
  |---|---|
  | `half_life` or `lam` of 1e-300 or 5e-324 | every prediction withheld; `weight_sum` never passes 1 |
  | `half_life="1ns"` on a `Datetime("us")` clock | accepted, every prediction null; `gap_cap="1ns"` on the same clock is refused as below the clock's resolution |
  | `window_size=1e-300` | window holds nothing; every prediction withheld |
  | `embargo=1e300` | no label ever arrives; every prediction null |
  | `coef_min=1e300`, `coef_sum=1e300` | predictions near 5e300 (data and thresholds past 1e100 are refused elsewhere; bounds are not) |
  | `conformal_rate=1e300` | intervals of +-1e299 |
  | `rls(delta=1e300)` | predictions near 1e-297 for the whole stream |
  | `drift_threshold=1e300`, `resid_quantiles=[1e-300]` | accepted; the flag can never fire, the level is below any sample |
  | `kalman(revert_half_life<=1e-3)` (clock steps) | all 600 predictions null and `withheld_reason` null on 596 of them; coefficients `[-0.524, 0, 0]` |
  | `gram_block_rows=0`, `gram_threads=2**31` | accepted (resolved as given) |

  The Kalman row is the one that breaks a stated contract: `withheld_reason` exists to say why a
  prediction is null (`docs/OUTPUTS.md:37`), and here it says nothing.
- First principles: a half-life below the clock's own step, an embargo longer than any stream, or a
  bound past the magnitude the library refuses in data, is a unit mistake (seconds for nanoseconds,
  a raw epoch for a span). Silent nulls for the whole run cost the user an afternoon; a refusal
  costs a line.
- Shows up when: unit mistakes. Rare, and the output (all null) is visible, hence Low.
- Better answer: (a) apply `gap_cap`'s resolution rule to every duration on a temporal clock
  (`half_life`, `window_size`, `embargo`, `revert_half_life`); (b) apply the 1e100 magnitude rule to
  bounds, sums, `delta` and rates; (c) give the Kalman case a `withheld_reason`, or refuse a
  reversion whose per-step factor underflows; (d) warn (not refuse) when a numeric-clock half-life
  is under, say, 1e-6 of `gap_cap`, since a numeric clock has no declared step.
- Cost: small each; (c) needs a look at `crates/rheon-core/src/kalman.rs:2205-2232`, where a
  covariance shrunk to exactly zero is treated as "sized again".
- On record: `kalman`'s large `p0` is documented and warned (`python/rheon/_spec_kalman.py:891-899`)
  and `ew_cov`'s `min_weight` floor of 2 is documented (`python/rheon/_spec.py:3629-3633`); both
  were checked and are not counted here. Nothing found in `PLAN.md` for the rows above.

<a id="gap2-06"></a>
### GAP2-06: Whether a merged trade may use a quote stamped at the same instant is set by listing order, and the guide does not say which order is the causal one

- Severity: Low      Confidence: high
- Checked: run (script) (`merge_test.py`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `merge_test.py`, `bars_test.py`: identical. Cited code there: `stream.py`, the how-to unchanged.
- Where: `python/rheon/polars/stream.py:1952-2218` (`merge` docstring); `docs/how-to/merge-streams-by-the-clock.md:20`.
- What the code does: `rp.stream.merge` is a stable k-way merge: rows with equal clocks come out in
  the order the frames were listed, and `carry` forward-fills over the merged rows. So with quotes
  listed first, a trade at `t` carries the last quote stamped `t` (age 0), which is what Polars'
  `join_asof` does by default; with trades listed first, it carries the last quote strictly before
  `t` (`allow_exact_matches=False`). Both were run and match those two Polars calls exactly. There
  is no `strict` parameter and so no default to judge; the order is documented, its consequence is
  not.
- First principles: whether a quote stamped at the trade's own time was knowable when the trade
  happened depends on the feed (exchange timestamps at coarse resolution tie constantly; a
  same-stamp quote is often the quote *after* the trade). The conservative reading is strict. A
  user who lists `[quotes, trades]`, the natural order, gets the non-strict one without having
  chosen it.
- Shows up when: tick data with coarse or exchange-assigned timestamps; any model whose features
  are carried quotes and whose target is the trade.
- Better answer: one paragraph in the how-to and the docstring: "list the stream being read from
  *after* the stream that reads it to exclude same-stamp rows", with the trade/quote example; or a
  `carry_ties="exclude"|"include"` argument so the choice is named instead of positional. The
  existing `<c>_age` column already lets a user filter `age > 0`, which is worth saying in the same
  place.
- Cost: documentation only for the first; small for the argument.
- On record: `PLAN.md` 676 (`rp.active_time`, "a clock of active time that never ties") shows ties
  were thought about for clocks; nothing found on merge tie causality.

<a id="area-time"></a>
## Time, decay, windows, weights and the model contract (TIME)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/time/`.*

<a id="time-01"></a>
### TIME-01: Hard windows of the eight snapshot models evict by subtraction, so accuracy falls with stream length and memory is one k² snapshot per row; the project's own merge-based windows have neither cost

- **Severity:** Medium (High for `half_life=inf` with a short window on a long stream)
- **Confidence:** High for the numerics and the memory count; medium for how often users reach the bad regime
- **Checked:** reproduced: `scratch/time/window_subtraction.py` (output `window_subtraction.out`; k = 1 re-implementation of `truncated_parts` against the window's rows read directly and against a merge of the window's rows alone). The random-walk scaling below is derived, not run.
- **Run on the built library:** Confirmed by verifier v3 for the numerics and the state size, on `ew_cov`. Relative error grows from 8e-13 at 100,000 rows to 4.9e-12 at a million and 3.1e-11 at four million. A quiet window of standard deviation 1e-4 after a history of standard deviation 1 reads 0.2% off; at 1e-5 the output is 0.0. State is `8(k^2 + k + 3)` bytes a row. The windowed regressions were not run. Full record: [runs record, TIME-01](REVIEW-2026-12-11-RUNS.md#run-time-01).
- **Severity after the run:** Medium, and Low on ordinary data (filed Medium, High in one regime). The bad regime needs a quiet stretch four or more orders smaller than the history before it.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `time01_edge.py`, `time01_window.py` (both sizes), `time01_extra.py`: same numbers (only the seconds differ). At 1,000,000 rows, window 100: relative error 1.87e-07 at window sd 1e-3 and 1.89e-03 at 1e-4. Cited code there: `window.rs`, `window_moments.rs`, `ewm_moments.rs` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `crates/rheon-core/src/window.rs:2028-2125` (`truncated_parts`), `:1674` (`EMPTY_FRACTION = 1e-12`), `:2496-2506` (`rounding_floor`), `:127` (`WindowBudget::DEFAULT = Refuse(256 MiB)`), `:172-184` (`Cadence::of`: no setting means a snapshot on every row), `:403` (`matrix`, the budget's byte count). Contrast `crates/rheon-core/src/window_moments.rs:1-52` and `crates/rheon-core/src/ewm_moments.rs`.
- **What the code does:** `ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal` and `spectral` keep one live accumulator over the whole (decayed) history and a ring of copies of it, by default one copy per row. A window is read as `live - f * copy_at_window_start`, in centred form: `cen = g*C_now - ratio*C_old - ratio*g*d*d` with `g = W_now/W_window`, `ratio = W_old/W_window`. A variance at or below `64*eps*(terms + level)` is read as no spread, and a window whose weight is under `1e-12` of the live weight is read as empty.
- **First principles:** A difference of two sums of size S has absolute error about `eps*S`, whatever the size of the result. Here S is the history's co-moment mass, `g * C_history`, and the result is the window's, so the relative error of a windowed variance is about `eps * g * (C_history / C_window)`. `g` is the live weight over the window's weight: `N / window_rows` under `half_life=inf` (it grows with the stream, with no bound), or about `1 / (1 - 0.5^(window/half_life))` under decay. Merging summaries of disjoint row sets (Chan, Golub and LeVeque 1979; Pébay 2008) only adds non-negative terms, so its relative error stays near `eps * log(rows)` at any stream length. For an integrated (random-walk) column the history's variance itself grows as N, giving a relative error near `eps * (N/W)^2` and a no-spread floor that reaches the window's own variance near `N/W = 6e6` (derived).
- **Shows up when:** The reproduction, unit weights, `half_life=inf`, history standard deviation 1:

  | stream rows | window rows | window sd | g | subtraction rel. error | read as no spread | merge rel. error |
  |---|---|---|---|---|---|---|
  | 1e5 | 100 | 1 | 1e3 | 4.2e-13 | no | 2.2e-16 |
  | 1e6 | 100 | 1 | 1e4 | 4.9e-12 | no | 1.2e-16 |
  | 1e6 | 100 | 1e-3 | 1e4 | 1.6e-8 | no | 1.0e-15 |
  | 1e6 | 100 | 1e-4 | 1e4 | 1.2e-3 | no | 1.1e-13 |
  | 4e6 | 20 | 3e-4 | 2e5 | 3.2e-4 | no | 4.0e-14 |
  | 4e6 | 100 | 1e-5 | 4e4 | 1.0e-1 | **yes** | 9.0e-13 |

  So a column that is quiet inside the window relative to its history (a spread that tightened, a regime dummy, a price after a volatile period) loses digits in proportion to the stream's length, and is then dropped as a constant. `docs/how-to/forget-rows-past-a-window.md:38` recommends `half_life=float("inf")` with `window_size` for equal weights, which is exactly the setting where `g` has no bound. Memory: each snapshot keeps `k(k+1)/2 + k + 3` doubles and the budget counts `k^2 + k + 3`, against `k + 2` for the row itself. At 20 columns and 1,000 rows that is the documented "about 3 MB per group" (line 82 of the how-to); the rows plus block summaries are about 0.33 MB. At 50 columns the default budget refuses at about 13,100 rows per group (20.4 kB counted per snapshot); the row form holds that window in about 11 MB.
- **Better answer:** Never subtract. Keep summaries of disjoint blocks, each referenced to its own end stamp, and merge them: `W = f*W_A + W_B`, `delta = m_B - m_A`, `C = f*W_A*C_A + W_B*C_B + (f*W_A*W_B/W)*delta*delta'` (in the code's mean form, divided by W), `q = f^2*q_A + q_B`, with `f` one `exp2` of the exact stamp difference. Eviction drops whole blocks; the two-stack (or van Herk / Gil-Werman) arrangement gives a constant number of merges per row. Both pieces already exist in this crate: `window_moments.rs` does this for `corrchange(kind="window")` and states the reason ("a row leaving a window is never subtracted, so nothing drifts and nothing needs repair"), and `ewm_moments.rs` holds rows in a ring and reads two stacks of merged summaries. Two operating points, chosen by the existing `snapshot_every`: (a) one block per cadence step, the same memory and the same coarse edge as today, about the same O(k²) per row, no subtraction; (b) rows held in the ring with blocks of about `k/2 + 3` rows (`window_moments::block_rows`), roughly `k/4` times less memory than today, exact edges at any cadence, and a read of O(b·k²), comparable to the O(k³) solve the regression models already do per read. Either removes `EMPTY_FRACTION`, `rounding_floor` and the `unresolved` path, the running `Product` ratio and the held-run workaround, because the conditions they guard cannot arise.
- **Cost:** A large change: the eight models' window state changes shape (schema bump, old states need a rebuild or a refusal), outputs move at rounding level everywhere and visibly where today's result is wrong or read as no spread, and tests pinned to subtraction bits move. Per-row time at point (a) should be level; at point (b) it rises on the read path for wide models (not measured: no build).
- **On record:** This reopens the design of 2026-09-06 (`docs/records/PLAN-ARCHIVE-5.md:906-990`, section 13: "truncation is a subtraction, not a recomputation"). The precision loss is acknowledged for the window-to-half-life ratio (`window.rs:1827-1830`; `docs/MODELS.md:211`: "negligible when `window_size` is at least three half-lives"), and the no-spread floor is review 2026-09-27 G5 / PLAN task 217. Not found on record (grep of `docs/records/PLAN.md`, the archives, `REVIEW-2026-11-23-OUTCOMES.md`, `REVIEW-2026-12-05.md`): the growth with stream length under `half_life=inf`, the memory ratio against a row ring, or any decision to keep subtraction after `window_moments.rs` (2026-11) adopted merging. `window.rs:403` records that the budget counts `k^2` "as it always has" though the triangle is kept; so the default refuses at roughly half the heap it names (noted, not a separate finding, since the project rule is that budgets only tighten).

<a id="time-02"></a>
### TIME-02: `sup_inflation` uses a 400-point quadrature that cannot resolve small tails, so Bonferroni-sized sequential levels are under-inflated; an exact closed form through Student's t exists

- **Severity:** Medium
- **Confidence:** High for the numbers; medium for how often the estimated degrees of freedom are small in use
- **Checked:** reproduced: `scratch/time/sup_inflation.py` (output `sup_inflation.out`) re-implements `mixture_crit` and compares it with a converged quadrature in `ln s²`; `scratch/time/sup_closed_form.py` verifies the closed form to 4e-13 relative.
- **Run on the built library:** Confirmed in part by verifier v3. The under-inflation is real and is reached through `corrchange(kind="sequential")`, whose default Bonferroni split over 20 features asks for a pair level of 2.6e-4. But the degrees of freedom in use are 7 to 18, where the realised level is 1.0 to 1.3 times the nominal. Using the exact inflation removed 0 of 18, 5 of 53 and 3 of 74 false alarms in three runs. Full record: [runs record, TIME-02](REVIEW-2026-12-11-RUNS.md#run-time-02).
- **Corrected by the run:** The finding's table shows realised levels 2 to 76 times the nominal; those belong to degrees of freedom smaller than the library produces in use. The closed form is still the right cheap repair. The verifiers found a larger fault in the same test from another cause (see [RUN-04](#run-04)).
- **Severity after the run:** Low to Medium (filed Medium).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `time02_fwer.py`: same numbers (0.040, 0.041, 0.052, 0.127, 0.202, 0.058). `time02_read_infl.py`: the part that finished is identical (ratios 1.3300 at 1e-3, 1.5013 at 1e-4, realised over nominal 5.11 at 1e-6). Cited code there: `boundary.rs`, `corrchange.rs` unchanged. Also looked at beside the new code by the update's reviewers: [BRK](REVIEW-2026-12-11-UPDATE.md#bears-brk).
- **Where:** `crates/rheon-core/src/boundary.rs:344-371` (`mixture_crit`, `POINTS = 400` at `:345`, bracket cap `hi < 1e3` at `:359`), `:292-340` (`sup_inflation`); consumer `crates/rheon-core/src/corrchange.rs:984-990` (`infl = sup_inflation(nu, cfg.pair_alpha())`).
- **What the code does:** To allow for an estimated long-run variance, it finds `c` with `E_s[P(sup|W| > c*s)] = alpha`, where `s² ~ Gamma(nu/2, 2/nu)`, by averaging the tail over 400 equal-probability midpoints of `s²`, and reports `c / q0`.
- **First principles:** The average is a midpoint rule in probability with step 1/400. When `alpha` is near or below 1/400 the answer is set by the lowest quantiles of `s²` (a small variance estimate makes a large statistic), and the lowest node sits at probability 1/800: everything below it is unseen. The quadrature therefore returns too small a critical value, by an amount that grows as `alpha` falls and as `nu` falls. The integral needs no quadrature: `Z/s` is Student's t with `nu` degrees of freedom, and the reflection series for `sup|W|` gives exactly `E_s[P(sup|W| > c*s)] = 4 * sum_{k>=0} (-1)^k * P(T_nu > (2k+1)*c)`.
- **Shows up when:** The pair level is `alpha / pairs` under Bonferroni or Holm: 45 pairs (10 columns) at 0.05 gives 1.1e-3, 496 pairs gives 1e-4. Realized tail at the code's critical value, as a multiple of the nominal level:

  | nu | alpha = 0.05 | 0.01 | 1.1e-3 | 1e-4 | 1e-6 |
  |---|---|---|---|---|---|
  | 1.5 | 1.00 | 1.01 | 1.20 | 5.2 | 28 (bracket cap binds: 256 returned, 2,375 true) |
  | 3 | 1.00 | 1.01 | 1.20 | 3.0 | 76 |
  | 5 | 1.00 | 1.01 | 1.14 | 2.0 | 23 |
  | 10 | 1.00 | 1.00 | 1.06 | 1.3 | 4.9 |
  | 20 | 1.00 | 1.00 | 1.02 | 1.09 | 1.8 |
  | 50 | 1.00 | 1.00 | 1.00 | 1.02 | 1.12 |

  Inflation examples at `alpha = 1e-4`: nu = 3, code 5.95 against 8.61; nu = 5, 2.76 against 3.18; nu = 10, 1.613 against 1.666. At the single-pair levels 0.05 and 0.01 the code is right to four digits. The monitor's family-wise level is therefore exceeded by up to 2 to 5 times for many pairs with a short or heavy-tailed calibration history, the case the correction exists for.
- **Better answer:** Replace the quadrature by the series above using the existing `crate::special::student_t_sf` (`special.rs:99`): the terms alternate and decay, three or four suffice for `c >= 1`, and it is exact at every tail. It also removes 400 `gamma_p_inv` calls per node of the 25-point table and the silent `hi < 1e3` cap (bracket on the function itself, or refuse).
- **Cost:** Small and local. The inflation is recomputed on load, so no state changes; critical values rise only where they are wrong today (small pair level with small nu), which moves alarm rows there. `student_t_sf` must be accurate in the far tail (1e-7 and below); that was not checked here.
- **On record:** Nothing found (grep for `sup_inflation`, `mixture_crit` in `docs/records/PLAN.md`, the outcomes file and the earlier review). The runtime cliff as gamma approaches 0.5 (review 2026-10-05, CD1) is a different matter and is not reopened. One approximation read but not tested: the inflation is derived from the gamma = 0 law and applied at every gamma.

<a id="time-03"></a>
### TIME-03: The feature KS p-value is exact only for independent rows; on persistent features it rejects most of the time, and the reference note in DIAGNOSTICS does not say so

- **Severity:** Low (the limit is stated in one how-to; the statistic itself is correct)
- **Confidence:** High
- **Checked:** reproduced: `scratch/time/ks_serial.py` and `ks_serial_neff.py` (outputs beside them): 2,000 stationary Gaussian AR(1) streams per cell, no change anywhere.
- **Run on the built library:** Confirmed by verifier v3: with no change anywhere, p < 0.05 on 12, 28, 70 and 95% of streams at autocorrelation 0.3, 0.6, 0.9 and 0.98. The library's p-value equals scipy's to 2e-15, so the statistic itself is right. Full record: [runs record, TIME-03](REVIEW-2026-12-11-RUNS.md#run-time-03).
- **Corrected by the run:** The limit is stated in the builder's docstring as well as in the how-to the finding cites; `docs/DIAGNOSTICS.md` is the one place that omits it.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `time03_ks.py`: identical. Share of p below 0.05 on unchanged streams 0.043, 0.123, 0.276, 0.702, 0.952 at AR(1) 0, 0.3, 0.6, 0.9, 0.98. Cited code there: `health_ks.rs` unchanged; `docs/DIAGNOSTICS.md:603-605`.
- **Where:** `crates/rheon-core/src/health_ks.rs:670-689` (`test`), the p-value routines above it; `docs/DIAGNOSTICS.md:553-555`; `docs/how-to/check-feature-health.md:86`.
- **What the code does:** Emits the exact two-sample KS p-value for the older against the newer part of a ring of consecutive rows of one feature.
- **First principles:** The exact and the asymptotic laws both assume independent draws. An empirical distribution function is a mean of indicators `1{x <= u}`; under serial dependence its variance is the independent one times the indicators' long-run variance ratio, about `(1 + r)/(1 - r)` for lag-one correlation `r` of the indicators. The statistic is then too large for its stated law by the square root of that.
- **Shows up when:** Any persistent feature (levels, spreads, volatilities, positions). Fraction of p-values below the level on unchanged streams, reference 400 rows against recent 100 (1,000 against 250 is the same):

  | AR(1) coefficient | below 0.05 | below 0.001 | below 0.05, effective sizes | below 0.001, effective sizes |
  |---|---|---|---|---|
  | 0 | 0.05 | 0.001 | 0.05 | 0.001 |
  | 0.3 | 0.12 | 0.012 | 0.04 | 0.001 |
  | 0.6 | 0.28 | 0.07 | 0.05 | 0.003 |
  | 0.9 | 0.73 | 0.47 | 0.12 | 0.016 |
  | 0.98 | 0.96 | 0.86 | 0.27 | 0.06 |

- **Better answer:** Emit, beside the exact p, a p at effective sizes `n * (1 - r)/(1 + r)`, with `r` the pooled lag-one autocorrelation of the indicator `1{x <= pooled median}` (the right-hand columns: nominal to a coefficient of 0.6, and 0.73 down to 0.12 at 0.9 with lag one alone; a Bartlett sum over a few lags would close more of the gap). The ring already holds the rows in order, so `r` costs one pass. Using the values' own autocorrelation instead over-corrects (0.02 at a coefficient of 0.3, in the second script's output). At the least, carry the how-to's sentence into `docs/DIAGNOSTICS.md`, which today warns only about repeated looks.
- **Cost:** One new output field or a changed one (output schema), one pass per read; no state change.
- **On record:** `docs/how-to/check-feature-health.md:86` states that KS assumes independent rows and that an AR(1) at 0.9 can cross 0.01 on half its rows; the simulation agrees. No correction is recorded as considered or rejected.

<a id="time-04"></a>
### TIME-04: Each KS read copies and sorts both samples, O(W log W) per feature per row

- **Severity:** Low
- **Confidence:** Medium (cost read from the code, not measured)
- **Checked:** read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `health_ks.rs` unchanged.
- **Where:** `crates/rheon-core/src/health_ks.rs:630-689` (`read_at`, `read`, `test`: `extend` then two `sort_unstable_by`).
- **What the code does:** On every row, for every feature, it copies the ring into scratch, sorts the reference and the recent samples from scratch, then walks them once for the statistic. The p-value is cached on the statistic; the sorts are not.
- **First principles:** Between consecutive rows the two samples change by one value entering, one moving from recent to reference and one leaving. Keeping the two samples as sorted arrays and applying those three changes is O(W) memory moves with no comparisons beyond three binary searches; the walk is O(W) already. A sort of 1,000 doubles is on the order of ten microseconds, against per-row model costs the docs quote in tens to hundreds of nanoseconds.
- **Shows up when:** `feature_ks_window_rows` in the hundreds or more with several features: the health check costs far more than the model it watches.
- **Better answer:** Hold the sorted samples as state-free scratch rebuilt on load (a sort once), updated incrementally per row; fall back to the full sort on the clock form when the bounds move by more than a few rows.
- **Cost:** Scratch only, no state or output change; the statistic and p are bit-identical because they depend only on the sorted order.
- **On record:** Nothing found.

<a id="area-ts"></a>
## State-space and time-series models (TS)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/statespace/`.*

<a id="ts-01"></a>
### TS-01: `kalman`'s drift is charged as `q·D²`, which is a half-life only at regular spacing; one gap in a dense stream discards most of what the filter knows

- Severity: High      Confidence: high (the behaviour); medium (which replacement is best)
- Checked: reproduced (`scratch/statespace/gap_rule.py`)
- **Run on the built library:** Confirmed by verifier v3. At half-life 50 the filter keeps 0.74, 0.10 and 0.03 of its information across gaps of 5, 25 and 50, following `1/(1 + (ln 2/h) D^2)`. After a gap of 200 its excess error is 0.075 against `rls`'s 0.0026 (29 times); after 1,050 it is 0.29 against 0.04. Full record: [runs record, TS-01](REVIEW-2026-12-11-RUNS.md#run-ts-01).
- **Corrected by the run:** The finding says the default is uncapped. That is wrong: with a clock, `gap_cap` is required, so the loss is bounded at `1/(1 + (ln 2/h) gap_cap^2)`. The cap is harmless only below about a third of `sqrt(h/ln 2)`: at half-life 200 a cap of 5 costs nothing, 17 costs 1.2 times, 50 costs 3.7 times and 200 costs 29 times, and the project's own examples pair caps of 0.4 to 3 half-lives. A run of null targets has no cap at all (see [RUN-10](#run-10)).
- **Severity after the run:** High stands, bounded by `gap_cap`.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ts01_gap_info.py`, `ts01_pred.py`: identical. Information kept across one gap at half-life 50: 0.744, 0.104, 0.028 at 5, 25, 50 units; excess error after a gap of 200: 0.0749 against 0.0026 for `rls` (29 times). Cited code there: `kalman.rs:890-898`, `:1720-1735`, `:2347-2394` as before; the charge at `:3831-3886`; `python/rheon/_spec_kalman.py:71-79`, `:684-697`; `kalman/horizons.rs` unchanged. **New code:** the new smoother takes its gains from the filter's own prior and inherits the charge; see [SSP-05](REVIEW-2026-12-11-UPDATE.md#ssp-05). Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).
- Where: `crates/rheon-core/src/kalman.rs:890-898` (`gap_noise`, `d*d`), `:1720-1735` (`q_into`,
  `q_i = (ln2/h_i)²`), `:2347-2394` (`add_process_noise`, `qd = q[i]·gaps[i]`), `:3790-3845` (the
  charge, once per observation, over the whole clock since the covariance's last observation);
  `crates/rheon-core/src/kalman/horizons.rs:192-282` (the forecast variance grows by
  `q·(D+Δ)²`); `python/rheon/_spec_kalman.py:70-78` and `:655-668` (the promise)
- What the code does: an observation `D` clock units after the last adds `(ln2·D/h)²` (in units
  of the noise) to each coefficient's variance. The docstring says "The half-life is the same
  whether rows come every unit or every hundredth, and whether the target is seen on every row or
  one in ten".
- First principles: the rule was fitted to one case. At regular spacing `D` the steady-state gain
  of a filter with per-step noise `c²`, `c = ln2·D/h`, is about `c`, which matches recursive least
  squares' `1 − 2^(−D/h)` to first order; that is task 150's argument and it holds (section 1 of
  the script: `D=4, h=50`: 0.05394 against 0.05394). But the charge is a property of the step,
  not of the stream, and the match needs every step to be the same. In a stream at spacing 1 the
  steady-state variance is `P∞ ≈ ln2/h`; one gap of `D` then gives `P⁻ = P∞ + (ln2/h)²D²`, so the
  information kept is `1/(1 + (ln2/h)·D²)`, where a half-life `h` means `2^(−D/h)`. The filter
  halves its information at `D = sqrt(h/ln2)` clock units, not at `h`: 5.4 units at `h=20`, 8.5 at
  `h=50`, 23.7 at `h=390`. There is also no process behind the rule: no state evolution has
  increments whose variance is `D²` over each inter-observation interval and independent between
  them, which is why the charge is not additive over a split gap and needs the "once per
  observation" bookkeeping (`elapsed`) that task 211 added. A model of the coefficients should not
  depend on when the target happened to be seen.
- Shows up when: any stream that is not evenly spaced: a session boundary, a halt, a missing
  stretch, a target that is usually present and sometimes null for a while. From the script
  (information kept across one gap, dense stream at spacing 1):

  | `h` | gap | half-life means | the code keeps |
  |---|---|---|---|
  | 50 | 5 (0.1 h) | 0.933 | 0.741 |
  | 50 | 25 (0.5 h) | 0.707 | 0.103 |
  | 50 | 50 (1 h) | 0.500 | 0.028 |
  | 390 | 39 (0.1 h) | 0.933 | 0.270 |
  | 390 | 195 (0.5 h) | 0.707 | 0.015 |

  The first row after a one-half-life gap at `h=50` takes a gain of 0.331 where least squares at
  that half-life takes 0.027. In prediction terms (script section 3: sessions of 390 rows at
  spacing 1, a gap `G` between, `h=200`, excess squared error over the 20 rows after each gap,
  noise variance 1): with a constant coefficient, `G=200`: 0.0705 for the code, 0.0026 for the
  discount form, 0.0022 for a random walk; `G=1050` (a night, in minutes): 0.288, 0.035, 0.0036.
  With a coefficient that truly walks at the matched rate: `G=200`: 0.0706, 0.0058, 0.0057;
  `G=1050`: 0.270, 0.039, 0.015. So the code is 12 to 30 times worse after a one-half-life gap
  whichever truth is assumed. The forecast variance at a horizon (`horizons.rs`) and the interval
  on the first rows after a gap widen by the same rule. `gap_cap` and `session_gap` hide it for a
  user who sets them, but the default is uncapped and an
  irregular target (one in ten on average, not exactly) has no cap to set.
- Better answer: age the covariance by a factor instead of an addend: `P⁻ = F P F`,
  `F = diag(2^(D/(2h_i)))` (the discount form of West and Harrison, chapter 6; with one
  half-life, `P⁻ = P·2^(D/h)`). This is recursive least squares at half-life `h` exactly, at every
  spacing (script section 1, column C equals the EW-RLS column to every digit shown, including
  `D=250` where the present rule is 4% off), it is multiplicative over a split gap so the charge
  can be made per row with no `elapsed` state, it needs no weight scale `w̄` for the drift (a
  scaled `P` discounts to a scaled `P`, which removes one of the uses the THY-10 repair had to
  make consistent), it does not depend on the standardization, and it holds the half-life in
  correlated directions, which the docstring presently concedes are "learned more slowly". The
  one thing it does worse is long silence: `P` grows without bound across a very long gap or in a
  direction the features never excite. Cap each slot's aged variance at its prior (the sized
  `p0`), by scaling row and column `i` by `min(1, sqrt(p0_i/P_ii))`, which keeps `P` positive
  definite and makes a filter that has been silent for many half-lives start again from its
  prior, which is what it should do. A user-given `q` is a different thing, a variance per unit
  clock, and should be charged as a random walk, `q·D`, additive over any split; section 3 shows
  the walk is the better of the three when the truth is a walk and is as good as the discount on
  a constant. Reverting slots already have a principled form (`q·(1−φ^(2D))/(1−φ²)` is the exact
  one; the code's `((1−2^(−D/r))/θ)²` is the `D²` rule's bounded cousin and should follow).
- Cost: no state added; `elapsed` and the per-covariance gap bookkeeping can go. Per row the
  scaling is `O(k²)`, as the diagonal add's neighbours already are. Every `kalman` output under
  `coef_half_life` moves except at exactly regular unit spacing in steady state (the steady-state
  gain is the same there; the transient from the prior differs, so the goldens move). A saved
  state loads but means something else afterwards: the stored `P` is the same object, the
  half-life's reading of it changes, so this is a definition change under the state-schema rule,
  not a migration. The three-step yardstick applies; the comparison to run on the built crate is
  the script's section 3 on the project's own gap streams.
- On record: this reopens a recorded decision with new evidence. Task 150
  (`docs/records/PLAN-ARCHIVE-2.md:2967`) chose `P += Q·d²` over "keeping the random walk and
  documenting the `sqrt(d)`", and measured only streams at one regular spacing each (rows 1, 0.25
  and 0.04 apart). Task 211 (`PLAN-ARCHIVE-3.md:1885`) noted that `Q·d²` "is not additive over a
  split gap" and fixed the bookkeeping, not the rule. Neither considers a discount form, nor a
  stream whose spacing varies. Nothing in CHANGELOG, ENHANCEMENTS or WARMUP-AND-CONVERGENCE.

<a id="ts-02"></a>
### TS-02: `ar` and `vector_ar` choose the order by the large-sample AIC at a sample size that a half-life keeps small

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/statespace/aicc.py`)
- **Run on the built library:** Confirmed by verifier v3 for `ar`: excess error under `aic` is 0.176, 0.078 and 0.029 against 0.127, 0.059 and 0.024 for an emulated AICc. `vector_ar` was checked by reading only. Full record: [runs record, TS-02](REVIEW-2026-12-11-RUNS.md#run-ts-02).
- **Corrected by the run:** The existing `bic` option already beats AICc on this truth (0.050 against 0.059 at half-life 20), so the cheapest repair may be a change of default and not a new criterion.
- **Severity after the run:** Medium at most (filed Medium).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: `ts02_aic.py`: identical. Excess error under `aic` 0.176, 0.078, 0.083, 0.029; under `bic` 0.138, 0.050; the AICc penalty 0.127, 0.059, 0.059, 0.024. Cited code there: `ar.rs`, `vector_ar/fit.rs`, the two builders unchanged. Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).
- Where: `crates/rheon-core/src/ar.rs:507-643` (criterion at `:590-603`,
  `kish·ln(rss) + pen·k`), `crates/rheon-core/src/vector_ar/fit.rs:339-392` (`ld + 2f/n`),
  `python/rheon/_spec_ar.py:97-107`, `python/rheon/_spec_vector_ar.py:27,102`
- What the code does: the criterion's `n` is Kish's effective number of rows, which is right, and
  the penalty is the asymptotic one, `2k` (AIC), `k·ln n` (BIC), `2k·ln ln n` (HQIC).
- First principles: AIC's `2k` is the first term of the expected optimism, `2kn/(n−k−1)` for a
  Gaussian regression (Hurvich and Tsai 1989). The two agree when `k/n` is small. Under an
  exponential half-life `h` in rows, Kish's `n` tends to `(1+λ)/(1−λ) ≈ 2.885·h` and never grows,
  so `k/n` is not small for any stream however long: at `h=20`, `n ≈ 58`, and a search to order 10
  or 20 compares candidates where the true penalty is 1.2 to 1.6 times AIC's. AIC then picks too
  high an order for good, where on a growing sample it would stop.
- Shows up when: `select="aic"` with a half-life of a few tens of rows. From the script (AR(1),
  `φ=0.5`, the criterion re-implemented as the code writes it, excess one-step squared error over
  the noise variance):

  | half-life (Kish n) | max order | AIC | AICc | the true order |
  |---|---|---|---|---|
  | 10 (28.9) | 10 | 0.1745 | 0.1338 | 0.0745 |
  | 20 (57.7) | 10 | 0.0753 | 0.0597 | 0.0356 |
  | 20 (57.7) | 20 | 0.0845 | 0.0639 | 0.0371 |
  | 50 (144.2) | 10 | 0.0313 | 0.0270 | 0.0142 |
  | 200 (576.8) | 10 | 0.0081 | 0.0078 | 0.0038 |

  Orders above the truth are chosen 26.3% of the time by AIC and 17.4% by AICc at `h=20`. White
  noise and an AR(2) give the same picture (0.0654 against 0.0450; 0.1116 against 0.0908). The
  gain is 20% to 30% of the excess error at Kish `n` of 30 to 60 and fades above a few hundred.
- Better answer: under `aic`, use `n·ln(rss) + 2Kn/(n−K−1)` with `K = k + 1` and `n` Kish's, a
  candidate with `n − K − 1 ≤ 0` being no candidate (which subsumes the `kish − k < 1` guard at
  `ar.rs:587`). For `vector_ar`, Bedrick and Tsai's multivariate form: with `m` series and `k`
  regressors an equation, `ld + 2d·(km + m(m+1)/2)/n`, `d = n/(n − (k+m+1))`. Either replace AIC
  outright (the correction is AIC in the limit, so nothing is lost on long memories) or add
  `"aicc"` and make it what the docs recommend under a half-life.
- Cost: no state, no per-row time. Outputs move wherever `select="aic"` picks a different order,
  only at small Kish `n`. Saved states unaffected (the order is re-chosen at every solve).
- On record: nothing found (no "AICc" or "Hurvich" in `docs/records`, `docs/models`, CHANGELOG or
  the two builders). THY-17 in the 2026-12-05 review is the degrees-of-freedom guard, which is in
  place; this is the penalty.

<a id="ts-03"></a>
### TS-03: the fixed-lag smoother walks all `L` slots on every observation; composing the slots' maps makes the cost independent of the lag

- Severity: Medium      Confidence: medium (the algebra is checked; the gain on the crate is not measured)
- Checked: derived, and the equivalence reproduced
  (`scratch/statespace/two_stack.py`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. The lag form still walks every slot on each observation that completes a lag. Cited code there: `kalman/smooth.rs:775-834`, `:1020-1038`. **New code:** the span form of the smoother adds a pass of the same kind whose length the data sets, not the user; see [SSP-02](REVIEW-2026-12-11-UPDATE.md#ssp-02). Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).
- Where: `crates/rheon-core/src/kalman/smooth.rs:764-823` (`pass_one`, `pass`), `:999-1012`
  (`smooth_observe_in`, the pass over `slots.iter().rev()` on every observation that completes a
  lag), header `:44-46` (the stated cost)
- What the code does: each slot holds `(c_n, G_n, K_n)` and the pass applies `m ← c_n + G_n m`,
  `V ← K_n + G_n V G_nᵀ` over the `L` slots from the newest, to read one smoothed pair: `O(L k²)`
  a target for the means and `O(L k³)` with the variances, on every observation once the ring is
  full.
- First principles: each slot is an affine map on `(m, V)`, and two compose in closed form:
  `c = c₁ + G₁c₂`, `G = G₁G₂`, `K = K₁ + G₁K₂G₁ᵀ`. Composition is associative, so the product
  over a sliding window is the textbook two-stack queue: keep one running composite of the newer
  slots and, for the older ones, each slot's composite with everything after it in its stack;
  when the older stack empties, rebuild it from the newer one (once every `L` observations). The
  smoothed pair at the lag is then one composite applied to the filter's pair. Amortised that is
  a constant number of `k x k` products a row, whatever `L` is. The state does not grow: the
  older stack holds a composite where it held the slot, and the newer stack one extra composite.
- Shows up when: `smooth_lag` in the tens or hundreds with `emit_smoothed_se`. The script counts
  `k x k` products a row with variances: the pass `2L` (40, 100, 200, 800 at `L` = 20, 50, 100,
  400), the two-stack 14 at every `L`, and the two agree to `1e-15` relative on 3000 rows with
  breaks (`G = 0` slots) mixed in. So about 14 times fewer products at `L=100` and 57 times at
  `L=400`; it is no gain below `L ≈ 7`. For the means alone the pass is `L` matrix-vector
  products a target against about three matrix products, so it pays only where `L` exceeds about
  `3k` over the number of targets sharing the covariance.
- Better answer: the two-stack composition for the variance path at least, switching on the lag
  (keep the plain pass for short lags). The rebuild costs about `4L` products on one row in `L`,
  twice the present every-row cost; it can be spread over rows if the spike matters. In the same
  function the per-observation `b`, `held`, `anchor` and `p.clone()` allocations (`smooth.rs`
  around `:999-1060`) could be lent buffers, as PERF-09's fix did for the filter.
- Cost: state bytes unchanged to within one slot. Outputs move at rounding (a different order of
  the same products), so the three-step yardstick applies, and the slot layout in a saved state
  changes (a migration under rule 5).
- On record: `docs/records/FIXED-LAG-SMOOTHER-DESIGN.md` section 3.2 compares the ring with the
  augmented-state forms and chooses the ring; it does not consider composing the ring's maps. The
  lag has no default by decision ("L is the user's choice"), which stands.

<a id="ts-04"></a>
### TS-04: `kalman`'s horizon forecasts copy `P` once per horizon and allocate per target per row

- Severity: Low      Confidence: high
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `kalman/horizons.rs` unchanged; `kalman.rs:2620` as before. Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).
- Where: `crates/rheon-core/src/kalman/horizons.rs:192-282` (`:212-218` five `vec![..; k]`,
  `:221` `p.to_vec()` inside the horizon loop, `:234`, `:239` two more copies of `b` under
  reversion); compare `crates/rheon-core/src/kalman.rs:2620` (`prior_quad`)
- What the code does: for each horizon it copies the `k x k` covariance, adds the horizon's noise
  to the copy's diagonal and takes the full quadratic form: `O(H k²)` time and `H` heap copies of
  `P` a target a row, plus the five scratch vectors.
- First principles: the aged covariance differs from `P` by a diagonal (and, under reversion, a
  diagonal scaling), so `zᵀ(P + D_h)z = zᵀPz + Σ d_i z_i²`: one `O(k²)` form shared by every
  horizon and `O(k)` a horizon after it. `prior_quad` already reads the one-step variance this
  way, with lent buffers, since PERF-09.
- Shows up when: `horizons=[...]` with several horizons and a wide `k`; `k=30`, `H=16` is 16
  copies of 900 doubles a row a target where none is needed.
- Better answer: compute `zᵀPz` (or `(Φz)ᵀP(Φz)` per distinct `Φ` under reversion) once, add the
  diagonal term per horizon, and take the scratch from `KalBufs`.
- Cost: none in state; outputs move at rounding (the sum's order), so the yardstick applies.
- On record: PERF-09 (2026-12-05) covered `prior_quad`, `row_gram_leverage` and the reverting
  predict; this path was not in it.

<a id="ts-05"></a>
### TS-05: `holt.rs`'s header gives the damped-trend update the code no longer uses

- Severity: Low      Confidence: high
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read. `holt.rs`, `holt/ets.rs` unchanged. Also looked at beside the new code by the update's reviewers: [SSP](REVIEW-2026-12-11-UPDATE.md#bears-ssp).
- Where: `crates/rheon-core/src/holt.rs:109` against `crates/rheon-core/src/holt/ets.rs:806-836`
- What the code does: the header states `b' = h·(l' − l)/s + (1 − h)·φ^s·b`. The code computes
  the slope as `(l' − l)·φ^s/φ_s` under damping (`ri = decay(s, ..) / damped_steps(s)`), and its
  own comment explains why `(l' − l)/s` was wrong (a perfectly forecast row moved the trend at
  any step but 1).
- First principles: the code is right: a row forecast exactly has `l' − l = φ_s·b`, and the trend
  must stay on `φ^s·b`, which only the `φ^s/φ_s` reading gives. The header is the formula the fix
  replaced.
- Shows up when: someone ports or checks the model from the header (the numpy reference, a second
  opinion against statsmodels at a non-unit step).
- Better answer: `b' = h·(l' − l)·φ^s/φ_s + (1 − h)·φ^s·b`, "which is `(l' − l)/s` undamped".
- Cost: documentation only.
- On record: the fix is in the code's comment; nothing found on the header.

<a id="area-glm"></a>
## GLMs, robust and quantile regression, gradient learners, calibration and conformal prediction (GLM)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/glm/`.*

<a id="glm-01"></a>
### GLM-01: `ftrl` under a half-life keeps a prior that does not age against evidence that does; at the defaults a 5% event is predicted at 17-23% and a unit-variance logit slope keeps 54-69% of itself

- Severity: High      Confidence: medium (transcription, not the library; it reproduces the
  repository's own documented number, see below)
- Checked: reproduced (`scratch/glm/ftrl_decay_shrink.py`,
  `scratch/glm/ftrl_base_rate.py`)
- **Run on the built library:** Confirmed by verifier v4. At half-life 100 a 5% event is predicted at 17.0% and a 1% event at 14.5%; at half-life 50, 23.1% and 21.0%. With `half_life=inf` the rates are right. Confidence can be raised to high. Full record: [runs record, GLM-01](REVIEW-2026-12-11-RUNS.md#run-glm-01).
- **Corrected by the run:** The finding's "On record" says nothing was found on the default logistic loss. That is wrong: `docs/how-to/choose-ftrl-penalties.md` documents the bias and recommends `beta=0.1, l2=0`, which still reads a 1% event as 3.1% at half-life 100 and 4.8% at 50. And the finding's full fix overshoots: with `beta=0, l2=0` a 1% event reads 0.48% at half-life 100 and 0.15% at 50.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/glm01_ftrl_rate.py`, `glm01_ftrl_slope.py`, `glm01_light.py`: identical. A 5% event at the defaults is predicted 0.2314 / 0.1700 / 0.0699 at half-life 50 / 100 / 1000 on both; logistic slope kept 0.545 (H 50), 0.696 (H 100) on both. `ftrl.rs` unchanged; builder text now `python/rheon/_spec.py:3265-3275` (was 3259-3269).
- Where: `crates/rheon-core/src/ftrl.rs:38-53` (the objective), `:398-415` (`penalties`: `base =
  beta/alpha` under decay), `:431-447` (`weight_of`: `rate = base + prox + l2`), `:535-551` (the
  sums decay, the penalties do not; every coordinate, the intercept included);
  `python/rheon/_spec.py:3259-3269`; defaults in `tests/api_surface.txt` (`alpha 0.1`, `beta 1.0`,
  `l2 1.0`, `loss "logistic"`, `standardize false`).
- What the code does: under a finite half-life the fit minimises
  `Σ_s lam^age (g_s b + σ_s/2 |b − b_s|²) + l1|b|₁ + (beta/alpha + l2)/2 |b|²`.
  The linearised losses and their proximal terms decay; `beta/alpha + l2` (11 at the defaults) is
  a fixed ridge toward 0 on every coordinate, the intercept too.
- First principles: at the fixed point `b_s ≈ b`, so `Σ lam^age g_s = −(beta/alpha + l2) b`, i.e.
  `E[g] = −(1 − lam)(beta/alpha + l2) b`. Linearising the gradient about the unpenalised optimum
  `b*`, `E[g] ≈ I (b − b*)` with `I` the coordinate's Fisher information per row, gives

  ```text
  b ≈ b* · I / (I + (1 − lam)(beta/alpha + l2))
  ```

  The docs state this for the squared loss on an intercept (`I = 1`: 4.65 of 5 at half-life 100).
  Two things make it far larger where the model is actually used. (a) The default loss is the
  logistic, whose information is `p(1 − p) z²`, at most a quarter of the squared loss's and
  `≈ p` for a rare event. (b) `standardize` is off by default, so `I` carries the feature's raw
  variance: `(1 − lam)·11` is 0.076 at half-life 100 against `I = 0.01` for a feature of sd 0.1.
  And in FTRL-Proximal `beta/alpha` is not a ridge at all: `1/η_t = (beta + sqrt(n_t))/alpha =
  Σ σ_s`, so `beta/alpha` is the round-0 proximal term `σ_0/2 |b − b_0|²` at `b_0 = 0`, there to
  damp the first steps. Every other proximal term ages with its row; this one is held forever.
  `glm` in the same library already takes the other side of this choice ("Under decay `G` decays
  and the ridge does not: each step's penalty is in part one toward 0 that ages as the first row
  does ... the fit tends to the decayed likelihood's maximum, unpenalized",
  `_spec_glm.py:440-447`) and leaves the intercept out of its penalty because "a penalty on it
  pulls the level to `η = 0`, a rate of 1/2 under the logit, and biased a rare-event rate upward
  1.6 times" (`glm.rs:46-49`).
- Shows up when: any `ftrl` with a finite half-life. Transcribed recursion, mean of the last
  30,000 of 60,000 rows, 3 seeds, slope reported per feature sd (truth 1.0):

  ```text
  loss          H    sd |  as coded predicted | base aged predicted
  squared      50   1.0 |     0.858     0.868 |     0.980     0.986
  squared     100   1.0 |     0.922     0.929 |     0.987     0.993
  squared     100   0.1 |     0.115     0.116 |     0.581     0.591
  logistic     50   1.0 |     0.538     0.487 |     0.961     0.913
  logistic     50   0.3 |     0.106     0.079 |     0.540     0.484
  logistic    100   1.0 |     0.687     0.654 |     0.979     0.954
  logistic    100   0.1 |     0.026     0.019 |     0.219     0.172
  logistic   1000   1.0 |     0.946     0.950 |     0.991     0.995
  logistic   1000   0.1 |     0.203     0.159 |     0.697     0.675
  ```

  (`squared, H=100, sd=1` is 0.929·5 = 4.65, the figure in the docs, so the transcription is the
  documented model.) Intercept only, no signal, default settings, predicted rate at the mean
  fitted intercept:

  ```text
  true rate     H |  as coded | base aged
      0.050    50 |    0.2304 |    0.0754
      0.050   100 |    0.1689 |    0.0629
      0.050  1000 |    0.0685 |    0.0505
      0.010    50 |    0.2099 |    0.0473
      0.010   100 |    0.1444 |    0.0307
      0.010  1000 |    0.0350 |    0.0125
  ```

  A click-rate model at its defaults with a half-life of 100 rows reports a 1% event at 14%.
- Better answer: (1) age `beta/alpha` as the proximal term it is: start `prox` at `beta/alpha`
  and drop `base` from the decayed `rate` ("base aged" above). It is continuous in the half-life
  (at `inf` nothing ages and the fit is river's to the bit, the property the 2026-09-29 decision
  asked of any change), needs no second clock (the objection that removed task 115 (d)'s `W/W*`),
  and a row of weight 0 still moves nothing. (2) The remaining `l2` still acts on the intercept as
  `(1 − lam)·l2` (the 7.5% for 5% above): leave the intercept out of `l1`/`l2`, as `glm`,
  `expectile` and `ewridge` do, or default `l2` to 0. Trade to state: after a gap long enough to
  empty the sums, (1) also empties the damping, so the first step back is `alpha` per coordinate
  as with `beta = 0`; a floor on `prox` at the first step would keep it if that matters.
- Cost: no state added by (1); per-row time unchanged; every decayed `ftrl` output moves; saved
  states keep loading if `prox` is offset by `beta/alpha·lam^age` at load, or need a schema note.
  Nothing moves at `half_life = inf`.
- On record: this reopens a recorded decision with new evidence. `ftrl.rs:30-53`, PLAN task 215
  and the decision of 2026-09-29 (`PLAN-ARCHIVE-2.md:1021-1030`) keep "the prior against the
  window (4.65 at `halflife = 100`)" on purpose; `standardize` off is task 569 ("Verified:
  intended"). Both were weighed on a squared-loss intercept of unit information. Nothing found on
  the default logistic loss, on a rare event's rate, or on features of spread below 1, where the
  same formula gives the sizes above.

<a id="glm-02"></a>
### GLM-02: `huber` and `quantile` default to `standardize=False` with `ridge=1e-6` in the features' squared units, so a feature of sd 1e-3 keeps half its slope and one of sd 1e-4 keeps 1%

- Severity: High      Confidence: high
- Checked: derived (arithmetic checked in `scratch/glm/raw_ridge_shrink.py`)
- **Run on the built library:** Confirmed in part by verifier v4. Slope kept at feature standard deviation 1e-3: 0.46 (`huber`), 0.50 (`quantile`), 0.50 (`ewridge`); at 1e-4: 0.009, 0.010, 0.010. R-squared falls from 0.96 to 0.68. `standardize=True` or `ridge=0` restores the fit. Full record: [runs record, GLM-02](REVIEW-2026-12-11-RUNS.md#run-glm-02).
- **Corrected by the run:** The finding says nothing warns. That is wrong: `support_coef` is written by default and a `ReadinessWarning` fires when it falls under 0.5. The fit is silent for a shrink of 10 to 50%, and the notice can never fire under `half_life=inf` (see [RUN-05](#run-05)).
- **Severity after the run:** Medium to High (filed High), because a warning and an output field exist.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/glm02_ridge_scale.py` (`inf`, `1000`), `glm02_warn.py` (`1000`, `inf`): identical. `huber` keeps 0.4617 of the slope at sd 1e-3 and 0.0085 at 1e-4 on both; 0 warnings at `half_life=inf` at every scale on both. `robust.rs` unchanged.
- Where: `crates/rheon-core/src/robust.rs:2714-2716` and `:2721-2722` (scales of 1 when not
  standardized), `:2655` (`a[i2*kk+i2] += self.cfg.ridge` on the mean-form covariance), `:2514`;
  `python/rheon/_spec_robust.py` (`standardize: bool = False`; "`ridge` is on the mean-form Gram,
  in the features' squared units"); resolved defaults `huber`/`quantile`: `ridge = 1e-06`,
  `standardize = false`.
- What the code does: the plain solve is `(C + ridge·I) b = c` with `C` the (Huber-weighted)
  covariance of the features as they stand.
- First principles: for one feature of variance `v` the slope is `b* · v/(v + ridge)`; with
  several, each eigen-direction of `C` is shrunk by `λ_i/(λ_i + ridge)`. A dimensionless tuning
  constant compared with a quantity in `x²` units is a setting whose meaning changes with the
  unit of measurement: the fit of `x` and of `1000·x` differ.

  ```text
  feature sd   kept share of the slope  (= v/(v + 1e-6), checked on 200,000 Gaussian rows)
     1e-01       0.9999
     1e-02       0.9901
     3e-03       0.9000
     1e-03       0.5000
     5e-04       0.2000
     1e-04       0.0099
  ```

- Shows up when: features in the units of returns, yield changes in decimals, spreads, rates or
  probabilities near a boundary; nothing warns, the coefficient is simply small. Huber weights
  below 1 and the quantile band's sub-sample make `C` smaller still, so the real shrink is a
  little worse than the table.
- Better answer: default `standardize=True` for `huber` and `quantile`, the ridge then one
  pseudo-observation's share in every feature's own spread. The library has already decided this
  argument elsewhere: `glm.rs:43-46` ("a ridge in the features' raw units all but ignored a
  feature of spread 0.001 for hundreds of thousands of rows"), `expectile.rs:48-51`, and task 607
  (2026-12-09) which made `standardize=True` the default of `glm` and `expectile`; `sgd` and `pa`
  default to it too. If the default must stay for bit-compatibility, scale the default ridge by
  the feature's own variance (`ridge·diag(C)`), which is the same fit and needs no moments beyond
  the ones `C` holds.
- Cost: no extra state for the `diag(C)` form (the standardized path's spread moments otherwise);
  per-row time unchanged; default `huber`/`quantile` outputs move for features whose variance is
  within a few orders of 1e-6 and by `O(1e-6/v)` otherwise; saved states carry their own cfg and
  are not affected.
- On record: the unit convention is documented (`_spec_robust.py`); no decision was found that
  keeps `huber`/`quantile` on the raw-unit default after task 607 moved `glm` and `expectile`
  (PLAN 569 lists the kinds without `standardize`, not these). `ewridge` has the same default
  (`ridge 1e-6`, `standardize false`) and is another reviewer's area; the argument is the same.

<a id="glm-03"></a>
### GLM-03: `sgd`'s default `learning_rate=0.01`, constant, is tied to neither the spec's half-life nor the number of features: memory is about 100 rows whatever `half_life` says, and the excess error is `0.01(k+1)/(2 − 0.01(k+1))` of the noise

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/glm/sgd_rate.py`)
- **Run on the built library:** Confirmed by verifier v4: excess error is 0.03, 0.12, 0.34 and 0.91 of the noise at 5, 20, 50 and 100 features, whatever `half_life` says. `inv_scaling` with `power=1, learning_rate=1` tracks `ewridge`. Full record: [runs record, GLM-03](REVIEW-2026-12-11-RUNS.md#run-glm-03).
- **Corrected by the run:** One caveat for the proposed rate: on features correlated at 0.9 with half-life 1,000 it is slower than today's default over rows 2,000 to 10,000 (0.267 against 0.138).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/glm03_sgd_rate.py` (`5 20 50`; `100`), `glm03_sgd_corr.py`: identical. Excess error 0.0297 / 0.1183 / 0.3418 at k = 5 / 20 / 50 with H = 100 and 0.0299 / 0.1194 / 0.3456 with H = 1000 on both. `sgd.rs`, `_spec_gradient.py` unchanged.
- Where: `python/rheon/_spec_gradient.py:161-207, 681-694` (the default and its account);
  `crates/rheon-core/src/sgd.rs:3749-3753` (`lr_shared`), `:2327-2333` (`step_cap`);
  resolved defaults `learning_rate = 0.01`, `schedule = "constant"`, `standardize = true`,
  `target_spread = true`.
- What the code does: on standardized features and a target in its own spread, every coefficient
  takes `b += 0.01·(y − p)·z`, the row's gain capped at 1 (normalized LMS on a wide row). The
  half-life moves the scaler, the level and `n_eff`, not the coefficients' memory.
- First principles: LMS with step `μ` on features of unit variance has time constant `1/μ` rows
  (half-life `ln 2/μ` ≈ 69 rows at 0.01) and steady-state excess mean-square error
  `M = μ·tr(R)/(2 − μ·tr(R))`, `tr(R) = k + 1`. The decayed least-squares fit the rest of the
  library computes has memory `1/(1 − lam)` rows and `M ≈ (1 − lam)(k+1)/2`. So the default is
  the same estimator as a half-life of 69 rows, noisier by the ratio `0.01/(1 − lam)`, whatever
  half-life the spec gives; and at `k + 1 ≥ 100` the cap makes it normalized LMS at step 1, whose
  excess error equals the noise.

  ```text
  stationary truth, noise var 1, 60k rows, last 30k scored, mean of 3 seeds
  k=   5  lr=0.01: excess/noise= 0.031 (theory 0.031)   lr=max(1-lam,1/t), H=1000: 0.0021 (EW-OLS theory 0.0021)
  k=  20  lr=0.01: excess/noise= 0.119 (theory 0.117)   lr=max(1-lam,1/t), H=1000: 0.0073 (EW-OLS theory 0.0073)
  k=  50  lr=0.01: excess/noise= 0.349 (theory 0.342)   lr=max(1-lam,1/t), H=1000: 0.0181 (EW-OLS theory 0.0177)
  k= 100  lr=0.01: excess/noise= 0.914 (theory   nan)   lr=max(1-lam,1/t), H=1000: 0.0371 (EW-OLS theory 0.0350)
  k= 200  lr=0.01: excess/noise= 1.010 (theory   nan)   lr=max(1-lam,1/t), H=1000: 0.0744 (EW-OLS theory 0.0696)
  ```

- Shows up when: `half_life` above about 70 rows (the model forgets faster and is noisier than
  asked: at `half_life=1000`, `k=20`, 12% excess error against 0.7%); `half_life` below about 70
  (the level and the scaler follow a break in a few rows while the slopes take 100); `k` of 50 or
  more at any half-life.
- Better answer: under a finite half-life default the rate to the decay's own gain,
  `lr_t = 1/(1 + lam·n_eff)`, which is `1/t` over the first rows and `1 − lam` after. The code
  already has it: it is `schedule="inv_scaling", power=1, learning_rate=1`
  (`sgd.rs:3751-3752`), and it is the gain the model already gives its own level. The step cap
  keeps the first rows safe. With no half-life keep a constant (or `inv_scaling` at `power=0.5`
  with `average`), since `1/t` is too slow along weak directions of correlated features; that
  caveat holds under decay too (memory along an eigen-direction `λ_i < 1` is `1/((1−lam)λ_i)`
  rows, longer than asked, never shorter).
- Cost: none in state or time; default `sgd` outputs under a half-life move; a saved state
  carries its cfg and is unaffected.
- On record: documented as a convention ("the default is 0.01, the same starting rate as
  scikit-learn's `SGDRegressor`"; "the coefficients themselves do not decay ... memory is in rows,
  about `1/(lr * E[z**2])`"). No decision found in PLAN, ENHANCEMENTS or WARMUP-AND-CONVERGENCE
  that weighed a rate derived from the half-life (grep `misadjust`, `eta0`, "learning rate ...
  half-life": nothing).

<a id="glm-04"></a>
### GLM-04: the conformal p-value scans its whole window with one `exp2` per stored score per row

- Severity: Medium (performance; opt-in output)      Confidence: medium (cost estimated, not timed)
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `conformal_variants.rs:718-765` and `clock.rs:70-92` unchanged.
- Where: `crates/rheon-core/src/conformal_variants.rs:718-765` (`p_value_at`),
  `crates/rheon-core/src/clock.rs:70-92` (`Decay::factor` is `exp2`); window default
  `ceil(10·half_life)` rows, 1,000 with no half-life, up to about 10,900 entries under the 256 KB
  ring cap (`CONFORMAL_P_ENTRY_BYTES = 24`).
- What the code does: for every scored row and every slot it walks all entries, tests each for
  expiry (`cmp_span_ns`), computes `age = now − stamp` and `e.weight * decay.factor(age)`, and
  sums those at or above the row's score.
- First principles: the weights share one factor. `w_i·2^(−(now − t_i)/H) = [w_i·2^((t_i − T0)/H)]
  · 2^(−(now − T0)/H)`, and the p-value `(ge + own)/(total + own)` is a ratio, so storing the
  bracket once at push leaves one `exp2` a row (to scale the row's own weight) and a
  compare-and-add over the entries, with `T0` moved when the factor passes `2^128`; this is the
  idiom `isotonic.rs:47-52` (`REBASE_AT`) already uses. Expired entries are a prefix of the ring
  (stamps are pushed in order), so the per-entry expiry test can be one boundary.
- Shows up when: `emit_conformal_p` is on. At an assumed 5-20 ns an `exp2`, about 2.5-10 us a row
  a slot at the 500-entry default for `half_life = 50`, and 55-220 us at the cap (a half-life of
  about 1,100 rows or more) against a few hundred ns for the model's own row.
- Better answer: as above (an order of magnitude with the scan kept); an order-statistic
  structure over the scores would make it `O(log n)` but is a larger change.
- Cost: state unchanged (the scaled weight replaces the weight; one origin per ring); p-values
  move in their last bits; a saved ring needs its weights rescaled at load.
- On record: nothing found on this scan's cost (grep `conformal_p` with cost words in PLAN and
  CHANGELOG).

<a id="glm-05"></a>
### GLM-05: two records state a formula or a figure the code no longer has

- Severity: Low      Confidence: high
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `conformal_variants.rs:30-36`, `docs/records/ISOTONIC-DESIGN.md:154`, `isotonic.rs:99` unchanged.
- Where: (a) `crates/rheon-core/src/conformal_variants.rs:30-36` gives the p-value as
  `(Σ ω 1{a_i ≥ a_t} + 1)/(Σ ω + 1)`; the code and the item's own doc use the test row's weight
  `w_t` in place of 1 (`:751-760`), which is what makes it invariant to the weights' scale.
  (b) `docs/records/ISOTONIC-DESIGN.md:154` says the cap holds "about 8,000 distinct scores at
  256 KB"; at `ISOTONIC_POINT_BYTES = 40` (`isotonic.rs:99`) it is 6,553, and line 175 of the
  same record says 6,000.
- What the code does / First principles: as stated; the code is right in both.
- Shows up when: a reader sizes a stream or checks the p-value by hand from the header.
- Better answer: correct the two lines.
- Cost: none.
- On record: follows no earlier finding; THY-19 and THY-30 are doc findings on other lines.

<a id="area-vol"></a>
## Volatility, point processes, distribution fits and special functions (VOL)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/volatility/`.*

<a id="vol-01"></a>
### VOL-01: `rcov`'s automatic bandwidth reads a noise-contaminated integrated variance, so the realized kernel's bandwidth is too small and its rate falls from n^(3/5) to n^(1/5)

- Severity: High      Confidence: high
- Checked: reproduced (`rcov_bandwidth.py`, `rcov_kernel_bias.py`)
- **Run on the built library:** Confirmed by verifier v4. With a noise-to-signal ratio of 1e-2 the automatic bandwidth reads 1.29 times the true integrated variance at 4,680 rows and 1.65 times at 23,400, getting worse with more data; `iv_stride = n/20` reads 1.12 and 1.09. At a ratio of 1e-4 the effect is nil. Full record: [runs record, VOL-01](REVIEW-2026-12-11-RUNS.md#run-vol-01).
- **Severity after the run:** High at a noise ratio of 1e-3 and above, nil at 1e-4 (filed High).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/vol01_rcov.py`: identical. Automatic bandwidth at noise 1e-2: estimate 1.286 with H 45.1 where the rule at the true noise gives 89 (n = 4680), 1.649 with H 65.4 against 233 (n = 23400), on both. `rcov.rs` unchanged; builder text now `python/rheon/_spec_regimes.py:608` and `:690-697` (was 589, 671-678).
- Where: `crates/rheon-core/src/rcov.rs:1210-1233` (`bandwidth`), `:281-301` (`StridedRv::noise`
  and `mean_rv`), `:379-382` (`iv_stride` default 20), `python/rheon/_spec_regimes.py:589,671-678`
- What the code does: `H = c* ξ^(4/5) n^(3/5)` with `c* = 3.5134`, `ξ² = ω̂²/IV̂`, `ω̂²` the dense
  realized variance over `2n`, and `IV̂` the mean realized variance of the block on every
  `iv_stride`-th row, default 20 rows, with no correction for noise.
- First principles: with iid noise of variance `ω²`, a realized variance on `m` returns has
  expectation `IV + 2 m ω²`. The sparse grid holds `m = n/20` returns, so
  `E[IV̂] = IV + (n/10) ω²`. Barndorff-Nielsen, Hansen, Lunde and Shephard's sparse grid is
  20-minute returns, about 20 a day, where `2 m ω²` is negligible; a 20-row stride of a block of
  thousands of rows is not that grid. As `n` grows with the stride fixed,
  `ξ̂² → ω²/(n ω²/10) = 10/n`, so `H → c* 10^(2/5) n^(1/5)` whatever the noise is. The Parzen
  kernel's noise bias is `|k''(0)| ω² n / H² = 12 ξ² n / H²` relative to IV, which at `H ∝ n^(1/5)`
  grows like `n^(3/5)`: the estimate is not consistent as the block grows. The error is in the
  unsafe direction (too little smoothing of the noise).
- Shows up when: any block where `n ω²/10` is not small against IV. Measured, IV = 1 (columns:
  rule's H at the true ξ, H as coded, sparse IV over true IV):
  - n = 4,680, ξ² = 1e-3: 35.3, 31.6, 1.47; ξ² = 1e-2: 88.7, 44.6, 5.63
  - n = 23,400, ξ² = 1e-3: 92.7, 57.8, 3.32; ξ² = 1e-2: 232.9, 65.0, 24.4
  Parzen realized kernel at those bandwidths (60 paths): n = 23,400, ξ² = 1e-3: mean 1.077, RMSE
  0.097 as coded against mean 1.030, RMSE 0.084 corrected; ξ² = 1e-2: mean 1.660, RMSE 0.666 as
  coded against mean 1.093, RMSE 0.147; n = 4,680, ξ² = 1e-2: mean 1.300 against 1.119. For scale,
  ξ² near 1e-3 is a spread of about 10 basis points against 0.4% daily volatility. At ξ² = 1e-4
  the coded H is at or above the rule's (the accepted upward bias of `ω̂²`), so liquid series at
  small n are unaffected.
- Better answer: de-bias the sparse variance with the noise estimate the model already has
  (the two-scale correction): `IV̂ = max(RV_sparse − 2 n̄_sparse ω̂², c · RV_sparse)` with a small
  floor `c` (0.05 was used in the check), `n̄_sparse` the mean count of sparse returns per offset.
  This gave H within 8% of the rule's at every cell above except the two smallest-noise cells
  where `ω̂²`'s own bias dominates. Alternatively, or as well, derive the stride from the block
  (`iv_stride ≈ block_rows/20`) so the sparse grid means what the paper's does.
- Cost: no state; a few flops per read; `rcov_bandwidth_used` and every automatically-banded
  kernel estimate move; saved states unaffected.
- On record: `docs/records/ENHANCEMENTS.md:460` (E57) names the two grids "as BNHLS use them";
  the docstring records the accepted upward bias of `ω̂²`. Nothing found on the sparse grid's unit
  or its noise bias.

<a id="vol-02"></a>
### VOL-02: GARCH's start gates assume a Gaussian fourth moment under quasi-likelihood, so iid heavy-tailed returns pass the "GARCH effect" test five to nine times more often than its stated level at the defaults

- **Title as filed:** GARCH's start gates assume a Gaussian fourth moment under quasi-likelihood, so iid heavy-tailed returns pass the "GARCH effect" test 30 to 60 times more often than its stated level. The run corrected it; see the bold lines below.
- Severity: High      Confidence: medium
- Checked: reproduced (`garch_lr_heavy.py`, `garch_lr_heavy_fix.py`) for the LR gate; derived for
  the standard-error gates
- **Run on the built library:** Confirmed in part by verifier v4. Independent t(5) returns at the defaults: 17 of 2,000 series had started by 16,400 rows, 0.85% against a stated 0.1% and still rising; t(3): 5.6% by 4,096 rows; t(8) and normal: none. With `warm_rows=512` or `1024`, t(5) starts on 3.9% and 4.6% of series. Full record: [runs record, VOL-02](REVIEW-2026-12-11-RUNS.md#run-vol-02).
- **Corrected by the run:** The filed title said 30 to 60 times the stated level. That is the likelihood-ratio gate taken alone; the gates together at the defaults give five to nine times.
- **Severity after the run:** Medium at the defaults, High with an explicit `warm_rows` (filed High).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/vol02_garch_start.py`, seven argument sets: identical. Streams given a variance: iid t5 4/1000, iid t3 56/1000, iid normal 0/500, true GARCH 264/300 (n = 4096); t5 with `warm_rows=512` 39/1000, `warm_rows=1024` 46/1000; t5 at n = 16400 5/500; all on both. `garch/*` unchanged.
- Where: `crates/rheon-core/src/garch/fit.rs:443` (`START_LEVEL`), `:467-469` (`lr_cut`),
  `:864-865` (`identified`), `:539-563` (`fisher_lin_se`, `fisher_se`), `:650-860`
  (`params_se_identified`); `crates/rheon-core/src/garch/series.rs:362`; the same cut is reused
  by `crates/rheon-core/src/dcc/fit.rs` (header, "the cut is the one the GARCH margins' start
  uses")
- What the code does: with `dist = "normal"` (the default) the start waits until
  `2 (f(θ̂) − f(constant variance))` reaches the χ² cut at `0.001/(j(j+1))` (15.2 at the first
  try for GARCH(1,1)), then until standard errors read from the Gaussian expected information
  `½ Σ w ∂ln h ∂ln hᵀ` are inside fixed bounds.
- First principles: for Gaussian QML the score's variance is `(κ_z − 1)/4 · E[∂ln h ∂ln hᵀ]`
  and the information is `½ E[∂ln h ∂ln hᵀ]`, so the sandwich is `(κ_z − 1)/2` times the inverse
  information, a scalar (Bollerslev and Wooldridge 1992). The LR statistic's null law is therefore
  `(κ_z − 1)/2` times the Gaussian one, and every standard error is `√((κ_z − 1)/2)` times the
  one the gates read. At κ_z = 3 the factor is 1; at a t(5)'s 9 it is 4 for the LR and 2 for the
  standard errors. With a Gaussian null I checked separately (Rice's formula for the unidentified
  β) that χ²₂ is close and slightly conservative, so the Gaussian case is sound; the heavy-tailed
  case is not. The targeted branch already allows for this in one term (`fit.rs:742`,
  `rel_u2.max(2.0)`), and `dcc`'s default start reads the Bollerslev-Wooldridge sandwich; the free
  GARCH forms and the LR do not.
- Shows up when: returns with no GARCH effect and non-Gaussian tails. Lower bounds on
  `P(LR ≥ 15.2)` (the statistic maximised over a coarse grid only, so the true rate is higher),
  nominal 0.0005: iid t(8): 0.003 at 256 rows, 0.007 at 1,024; iid t(5): 0.015 and 0.031; iid
  t(3): 0.064 and 0.126; iid normal: 0 in 4,000. The rate rises with the rows, so the doubling
  retries do not cure it. I did not measure how many of these also pass the standard-error gates;
  those are understated by the same root cause.
- Better answer: divide the LR by `ĉ = max(1, (κ̂_z − 1)/2)` and multiply the gate's standard
  errors by `√ĉ`, with `κ̂_z = Σ w ẑ⁴ / Σ w` (over `(Σ w ẑ²/Σ w)²`) of the residuals standardized
  at the fitted point, which the replay pass already forms. Checked: the scaled gate's rate on
  iid t(8) and t(5) at 1,024 rows is 0.0000 and 0.0007 (from 0.003 and 0.023); power on a real
  GARCH(0.08, 0.90) is unchanged with normal innovations (0.995 at 1,024 rows, 0.40 against 0.41
  at 256) and drops from 0.999 to 0.956 at 1,024 rows with t(5) innovations (0.52 to 0.27 at 256
  rows: such a series waits one doubling longer). Not needed for `dist = "t"` or `"skewt"`, whose
  likelihood carries the tail.
- Cost: one running sum in the start's replay; no per-row cost after the start; no state; starts
  on heavy-tailed data hand off later, so early outputs move there.
- On record: PLAN 548 records the decision to wait on the LR test ("in the study it withheld
  every no-GARCH start"); PLAN 587 and `CHANGELOG.md:3555-3566` describe "Fisher/Bollerslev-
  Wooldridge sandwich SEs" for `garch` and `dcc` together, but only `dcc` has the sandwich. This
  does not reopen the decision to wait; it shows the level is not the stated one off the Gaussian
  case. Nothing found on heavy tails in the LR gate.

<a id="vol-03"></a>
### VOL-03: `realized`'s jump statistic is biased upward by about 1.28/√W in a window, because bipower variation has W − 1 products against W returns; the weight form of n/(n − 1) is already in state

- Severity: Medium      Confidence: high
- Checked: reproduced (`bns_size.py`)
- **Run on the built library:** Confirmed by verifier v4: with no jumps the mean statistic is +0.28, +0.15 and +0.07 at windows of 20, 78 and 390, and scaling bipower variation by `W/(W-1)` removes it. Full record: [runs record, VOL-03](REVIEW-2026-12-11-RUNS.md#run-vol-03).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/vol03_bns.py`: identical. Mean of the jump statistic +0.2815 / +0.1460 / +0.0736 at W = 20 / 78 / 390 and P(> z.99) 0.0214 / 0.0163 / 0.0130 on both. `realized/*` unchanged.
- Where: `crates/rheon-core/src/realized/series.rs:468-513` (`read`: `bv = BV_SCALE * s_bv`, the
  ratio `1 − bv/rv`), `crates/rheon-core/src/realized.rs:22-24` (docs),
  `crates/rheon-core/src/power_variation.rs:45`
- What the code does: `Z = √n (1 − BV/RV) / √(ϑ max(1, TQ/BV²))` with `BV = (π/2) Σ w |r_t||r_{t−1}|`
  summed over the products held, and RV over the returns held.
- First principles: in a window of W returns there are W − 1 products, so with no jumps
  `E[BV] = (W − 1)/W · IV` and `E[1 − BV/RV] ≈ 1/W`. Then `E[Z] ≈ √W · (1/W)/√ϑ = 1/√(ϑW)`,
  `ϑ = π²/4 + π − 5 = 0.609`, that is `1.28/√W`: a shift in a statistic compared one-sided with a
  normal quantile. In weights the factor is `NW/PW` (the returns' weight over the products'
  weight), both of which `realized/series.rs` already sums; it is `W/(W − 1)` in a window and 1
  at a decay's steady state, where the two sums agree.
- Shows up when: `window_rows` or a short `window_size`, and the early rows of any stream.
  Measured under iid normal returns (400,000 windows), as coded against with BV scaled by
  W/(W − 1): W = 20: mean Z +0.284, P(Z > z₀.₉₉) = 0.0220 against +0.002, 0.0157; W = 78: +0.147,
  0.0169 against +0.004, 0.0132; W = 390: +0.066, 0.0131 against +0.002, 0.0114. The remaining
  excess over 0.01 is the statistic's skewness, which the factor does not address. Scaling TQ by
  W/(W − 2) as well changes nothing visible (`TQ/BV²` moves by `1/(W − 1)²`).
- Better answer: in the ratio (and, if the owner agrees, in the reported `bv`) use
  `BV · NW/PW`. For the tri-power terms the matching factor is the returns' weight over the
  triples' weight, optional.
- Cost: no state; one division per read; `bns` moves by about 1.28/√W in windows, not at all in
  a settled decay.
- On record: this reopens a recorded decision. `docs/records/REALIZED.md:18-25`: "The papers'
  estimators, no small-sample factor ... a factor of `n` has no meaning on a decayed window of
  weights". New evidence: the factor has a weight form that is exactly 1 where the record's
  objection applies; the measured size above; and Huang and Tauchen (2005), the usual source of
  the adjusted ratio statistic, define BV with `M/(M − 1)` and tri-power quarticity with
  `M/(M − 2)`, so "the papers have none" holds for the papers the record names (Barndorff-Nielsen and
  Shephard's limit theory) but not for the finite-sample statistic as Huang and Tauchen state
  it. The record also notes that `realized-library` and `hf.econometrics` carry the factor.

<a id="vol-04"></a>
### VOL-04: The GARCH family's per-row step makes about eight heap allocations for a 3 × 3 problem

- Severity: Medium      Confidence: medium
- Checked: read (not timed: no build)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `garch/series.rs:578-628`, `garch/linalg.rs`, `garch/fit.rs` unchanged.
- Where: `crates/rheon-core/src/garch/series.rs:578-628` (`step`: `unpack` :580, `chol_solve`
  :584, `mv` :587, `prop`, `set_of(...)` :597, `project` :637-642),
  `crates/rheon-core/src/garch/linalg.rs:22-30` (`unpack`), `:99-103` (`chol_solve`: `b.to_vec()`
  and a fresh factor), `crates/rheon-core/src/garch/fit.rs:61,173` (the set's two vectors built
  per call)
- What the code does: every learned row, per series: unpacks `H` into a new vector, solves with
  a new right-hand side and a new Cholesky factor, collects the move, the proposal, builds the
  admissible set's `a` and `b` vectors afresh, and returns the projection in a new vector; the
  old `theta` is freed. `learn` itself (`series.rs:493-496`) uses stack arrays sized by `MAX_K`.
- First principles: the filter, score and information update for GARCH(1,1) are tens of
  floating-point operations; eight allocate/free pairs cost several times that, and they
  serialize grouped runs on the allocator. The sizes are bounded by `MAX_K + 2`, so every buffer
  fits on the stack, and the set depends only on `(vol, q, floor)`, of which only `floor` moves.
- Shows up when: every row of `garch`, `gjr`, `egarch`, `figarch` and `dcc`'s margins after the
  start; proportionally worst in grouped runs with many short series.
- Better answer: stack arrays in `step` as in `learn` (or a thread-local scratch as
  `dcc/rows.rs:21-43` keeps "so a row allocates nothing"), `chol_solve_in` with reused buffers,
  and the half-spaces kept on the series with only the floor's entry rewritten. Bit-identical.
- Cost: no state bytes if on the stack; outputs do not move.
- On record: PLAN 415 kept solve scratch warm in `ewridge`, `huber`, `quantile`, `kalman`,
  `ew_class`, `hmm`; nothing found for `garch`. Not in the 2026-12-05 review's PERF items.

<a id="vol-05"></a>
### VOL-05: The scaled Bessel K's continued fraction takes 90 iterations just above its switch at x = 2, where `nig` evaluates it per row

- Severity: Low      Confidence: medium
- Checked: reproduced for the iteration counts and accuracy (`bessel_check.py`, a port); the
  per-row cost is read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `special/bessel.rs:66`, `:90-118` and `dist_fit/nig.rs:110-121` unchanged. The first review's `scratch/volatility/bessel_check.py` is plain Python that copies the routine and calls neither build. Also looked at beside the new code by the update's reviewers: [BRK](REVIEW-2026-12-11-UPDATE.md#bears-brk).
- Where: `crates/rheon-core/src/special/bessel.rs:66` (series below 2), `:90-118` (Steed's CF2),
  `crates/rheon-core/src/dist_fit/nig.rs:110-121` (`standard`: one call per row for density and
  scores), `:210,220,286,302` (per quadrature node in the cdf and quantile)
- What the code does: Temme's series for `x < 2` (13 terms at 1.99), Steed's CF2 for
  `2 ≤ x < 1e8`, each iteration with a division. Accuracy is sound: at most 6 ulp against
  quadrature from 1e-6 to 1e9, on both sides of both switches.
- First principles: CF2's convergence slows as x falls: 90 iterations at 2.0, 74 at 2.5, 64 at
  3, 42 at 5, 26 at 10, 14 at 30. The argument in `nig` is `a √(1 + x²)` with `a = hypot(ζ, b)`,
  which for the shapes financial returns give (ζ from about 0.5 to 5) sits mostly in 2 to 10.
- Shows up when: `dist_fit(family="nig")` on every row, and many times per quantile or ES read.
- Better answer: a Chebyshev expansion in `2/x`-type variables for `x ≥ 2` (Cephes' `k0e`/`k1e`
  use 25 terms each with no division), or raise the series/CF switch to where their costs cross
  if the series keeps its accuracy there (needs a run to confirm).
- Cost: no state; outputs move in the last bits, which matters for the bit-reproducibility
  fixtures; hence Low.
- On record: nothing found.

<a id="vol-06"></a>
### VOL-06: `dcc` targets Q̄ at the mean of z zᵀ, which is not the model's own long-run Q (Aielli 2013); the effect on one-step correlations is small

- Severity: Low      Confidence: medium
- Checked: reproduced for the moment gap (`dcc_target_bias.py`); the effect on outputs derived
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `dcc.rs:38-40`, `dcc/rows.rs:154-188` unchanged.
- Where: `crates/rheon-core/src/dcc.rs:38-40` (targets), `crates/rheon-core/src/dcc/rows.rs:154-188`
  (`advance`)
- What the code does: `Q̄ ← Q̄ + (w/W)(z zᵀ − Q̄)`, Engle's (2002) targeting.
- First principles: under the DCC recursion `E[z zᵀ] = E[R_t]`, and `R_t` is `Q_t` normalised,
  so `E[R_t] ≠ E[Q_t]` and the sample moment is not consistent for Q̄. Aielli's cDCC replaces
  `z zᵀ` in the recursion by `diag(Q)^(1/2) z zᵀ diag(Q)^(1/2)`, whose mean is the intercept's
  target by construction.
- Shows up when: large `a` and high persistence. Simulated bivariate DCC, Q̄₁₂ = 0.7: `E[z₁z₂]` is
  0.693 at (a, b) = (0.02, 0.97), 0.658 at (0.05, 0.94), 0.585 at (0.10, 0.89). At given (a, b)
  the reported one-step correlation moves only by `(1 − a − b)/(1 − b)` of that gap (0.007 and
  0.010 in the last two cases), since the data term dominates the recursion; the larger effect is
  on the fitted (a, b) and on any long-run level read from Q̄, neither measured here.
- Better answer: offer cDCC as the recursion (the target becomes the running mean of the
  rescaled products at the parameters of their time, which an online estimator carries
  naturally), or record the choice of Engle's form and its known inconsistency.
- Cost: a model change: outputs and saved states move; sensitivities gain a term through
  `diag(Q)`.
- On record: nothing found (no mention of Aielli or cDCC in the records or the module).

<a id="area-cov"></a>
## Covariance, shrinkage, PCA, dependence, correlation-change tests and kernel RLS (COV)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/covariance/`.*

<a id="cov-01"></a>
### COV-01: `ew_cov` and `ew_class` shrinkage pulls toward `mu * I`, so one feature in other units wrecks `std`, `corr`, `partial_corr`, `mahal` and the components

- **Severity**: High
- **Confidence**: high
- **Checked**: reproduced — `scratch/covariance/shrink_units.py`
- **Run on the built library:** Confirmed by verifier v4 on `ew_cov`. Two features with true correlation 0.9, one in units 100 times larger: OAS reads the correlation as 0.14, Ledoit-Wolf as 0.11, and the small feature's `std` 6.5 times too large; at 1,000 times the correlation reads 0.014. The reported `shrinkage` stays at 0.007 to 0.014, so nothing flags it. `ew_class` was not run, and the diagonal-target fix could not be emulated from outside. Full record: [runs record, COV-01](REVIEW-2026-12-11-RUNS.md#run-cov-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/cov01_shrink_units.py`, `cov01_probe.py`: identical. OAS correlation 0.9162 / 0.7738 / 0.1414 / 0.0143 with one column in units of 1 / 10 / 100 / 1000 (true 0.9, n = 250) on both. `shrink.rs`, `ewcov.rs`, `ewclass.rs` unchanged; builder text now `python/rheon/_spec.py:3585-3597` and `:3799-3836` (was 3579-3591, 3793-3830).
- **Where**: `crates/rheon-core/src/shrink.rs:211-233` (target `mu * I`, `mu = tr(C)/k`),
  `shrink.rs:165-207` (both intensities measured against that target), called from
  `ewcov.rs:1899`, `ewcov.rs:3277-3309` and `ewclass.rs:1114-1121, 1183-1189`;
  documented at `python/rheon/_spec.py:3579-3591, 3793-3830` and recommended at
  `docs/how-to/choose-a-covariance-type.md:76-80`.
- **What the code does**: `shrinkage="oas"`, `"ledoit_wolf"` or a float without `shrinkage_target`
  returns `(1 - s) S + s * mu * I`, `mu` the mean variance of the features, and `var`, `std`, `cov`,
  `corr`, `partial_corr`, `mahal` and the principal components are all read from that matrix.
- **First principles**: `mu * I` is the right target only when the features share a unit, because
  the estimator is equivariant to rotations and a common scale but not to a per-feature scale.
  Correlation, partial correlation and the Mahalanobis distance are per-feature scale invariant
  quantities, so an estimator of them should be too. With two features and `var(x2) >> var(x1)`,
  OAS at `p = 2` gives `s ~ 2/n` (the `1 - 2/p` term is 0 and `||S||_F^2 ~ tr^2`), and the shrunk
  `var(x1) = (1-s) var(x1) + s * var(x2)/2`, a multiple `1 + (var(x2)/var(x1))/n` of the truth. At
  `n = 250` and a unit ratio of 100 that is 41, so `std` is 6.4 times too large and the correlation
  falls by the same factor. Script output (true correlation 0.9; the same data with feature 2
  multiplied by `unit`):

  ```text
     n    unit   OAS s  corr(shrunk)  std1(shrunk)/std1 | LW s  corr(shrunk) | OAS on R, diag target: s  corr
   250       1  0.0096    0.9044           1.00    | 0.0171   0.8975  | 0.0096  0.9044
   250      10  0.0081    0.7661           1.18    | 0.0159   0.6735  | 0.0096  0.9044
   250     100  0.0080    0.1409           6.44    | 0.0158   0.1003  | 0.0096  0.9044
  2000     100  0.0010    0.3656           2.46    | 0.0019   0.2773  | 0.0012  0.9001
  2000    1000  0.0010    0.0400          22.53    | 0.0019   0.0291  | 0.0012  0.9001
  ```

  Twenty one-factor series (true pairwise correlation 0.5), 250 rows, half quoted in percent and
  half in basis points: Frobenius error of the reported correlation matrix is 0.909 unshrunk, 0.911
  with OAS in one unit, and 7.91 with OAS in mixed units; the mean correlation inside the small-unit
  block reads 0.004 where the sample reads 0.46, and that block's `std` is 10.3 times the sample's.
  The intensity itself stays near 0.01-0.02, so the `shrinkage` output gives no sign of trouble.
- **Shows up when**: features are not in one unit or one scale: a price beside a volume, a return
  beside a spread in basis points, a level beside a ratio. It is the ordinary case for `ew_class`,
  whose how-to tells the user to set `shrinkage="oas"` when a class has few rows; scikit-learn's
  `LinearDiscriminantAnalysis(shrinkage="auto")` standardises the features before Ledoit-Wolf and
  scales back for exactly this reason, where its bare `LedoitWolf`, which `ew_cov` is at parity
  with, does not.
- **Better answer**: offer a per-feature scale-equivariant target and make it the one the docs
  steer to. The cheapest is the diagonal target `T = diag(S)`: `(1 - s) S + s diag(S)` leaves every
  variance alone and shrinks the correlation matrix toward `I`, which is what `corr`,
  `partial_corr` and a correlation PCA want. For OAS the intensity is the same Eq. 23 evaluated on
  `R = D^-1/2 S D^-1/2`: `tr(R) = p` and `tr(R^2) = sum_ij S_ij^2 / (S_ii S_jj)`, both `O(k^2)`
  from the packed moments already held, no new state (last columns of the table above: the answer
  no longer depends on the unit). For Ledoit-Wolf the fourth moment `E|z|^4` has to be taken of
  the standardised deviations, so `Fourth` would be fed `d_i / sqrt(v_i)` at the pre-row variances.
  Keep `mu * I` as the scikit-learn parity option (`shrinkage_target` could take the strings
  `"identity"` and `"diag"`), default `ew_class` to the diagonal target, and until then say in the
  `ew_cov` Notes and the how-to that `mu * I` presumes features of one unit. The offline
  `rheon.corr.shrink` already defaults to a scale-free target (constant correlation); the online
  estimator has none.
- **Cost**: medium (new option and outputs through the spec; a state field for the standardised
  fourth moment under Ledoit-Wolf, so a schema step; parity tests stay on the old target).
- **On record**: nothing found. The docstring states the target and the Kish `n`, and says the
  intensity "is the same at every scale of the deviations", which is true of a common scale only.
  `CHANGELOG.md:3283` records the opposite repair in `hmm` (a diagonal target shrinking
  correlations); THY-14 of the 2026-12-05 review is about overflow in `Fourth`, not the target.

<a id="cov-02"></a>
### COV-02: the default `dependence` reading is plug-in MI, whose upward bias the default bin rule pins at 0.04 to 0.09 nats for independent columns

- **Severity**: Medium
- **Confidence**: high
- **Checked**: reproduced — `scratch/covariance/mi_bias.py`
- **Run on the built library:** Confirmed by verifier v4: `mi` reads 0.039 to 0.089 nats for independent columns where the bias-corrected `mi_mm` reads 0.000 to 0.005. Full record: [runs record, COV-02](REVIEW-2026-12-11-RUNS.md#run-cov-02).
- **Corrected by the run:** The owner already knows of the bias: `dependence.rs` and the `bins` docstring state it. What the finding adds is that the default measure is the biased one.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/cov02_mi_bias.py`, `cov02_probe.py`: identical. Default `mi` for independent columns 0.0481 / 0.0605 / 0.0887 at window 100 / 300 / 1000 and 0.0577 / 0.0721 / 0.0390 at half-life 50 / 200 / 1000 on both. `dependence.rs`, `dependence/mi.rs` unchanged.
- **Where**: `crates/rheon-core/src/dependence.rs:209` and
  `crates/rheon-polars/src/spec/dependence.rs:112` (default `measures = ["mi"]`),
  `dependence.rs:105-113` (`default_bins`: the largest `B <= 16` with `5 B^2 <= n_e`),
  `dependence/mi.rs:174-186` (the correction that `"mi_mm"` applies and `"mi"` does not);
  `python/rheon/_spec_dependence.py:124-131`.
- **What the code does**: with `measures` unset the model reports the plug-in estimate
  `sum p_ab ln(p_ab / (p_a p_b))` on a `B x B` table, `B` chosen so that each cell expects five
  effective rows.
- **First principles**: the plug-in's first-order bias under independence is
  `(B_x - 1)(B_y - 1) / (2 n_e)`, and `2 n_e MI` is chi-squared on `(B_x - 1)(B_y - 1)` degrees of
  freedom. With `B^2 = n_e / 5` the bias is `(B - 1)^2 / (2 n_e) -> 1/10` nat: the rule that sizes
  the bins holds the bias constant as the sample grows, until `B` reaches its cap of 16 at
  `n_e = 1280`. A reading of 0.07 nats is the MI of a Gaussian pair with `|rho| = 0.36`, so two
  independent columns read as moderately dependent under every default. Simulated, true MI 0:

  ```text
  setting                 n_e   B   (B-1)^2/(2 n_e)   plug-in mean (sd)   = Gaussian |rho|   Miller-Madow mean (sd)
  window_rows=100         100   4       0.0450       0.0478 (0.0236)      0.302         0.0030 (0.0239)
  window_rows=300         300   7       0.0600       0.0645 (0.0145)      0.348         0.0047 (0.0147)
  window_rows=1000       1000  14       0.0845       0.0883 (0.0095)      0.402         0.0044 (0.0097)
  half_life=50 rows       144   5       0.0555       0.0552 (0.0187)      0.323        -0.0002 (0.0187)
  half_life=200 rows      577  10       0.0702       0.0707 (0.0106)      0.363         0.0005 (0.0106)
  half_life=1000 rows    2885  16       0.0390       0.0381 (0.0035)      0.271        -0.0009 (0.0035)
  all history, N=1280    1280  16       0.0879       0.0931 (0.0093)      0.412         0.0059 (0.0095)
  ```

  The correction costs nothing in variance (the two standard deviations agree to the third digit)
  and nothing in state. At a real `rho = 0.2` (binned MI about 0.02) and a 200-row half-life the
  plug-in reads 0.089 against 0.070 for independence; Miller-Madow reads 0.019 against 0.000.
- **Shows up when**: a user reads the default output as "is there dependence", thresholds it, or
  compares pairs whose tables differ in occupied cells, bin counts or effective size (a feature
  with a heavy tie, a spec with another window). Rankings of features that share bins and `n_e`
  are unaffected, which bounds the severity.
- **Better answer**: make `"mi_mm"` the default measure (keep `"mi"` for parity with a plug-in
  reference). Since `2 n_e MI ~ chi2((B_x-1)(B_y-1))` under independence, the same two numbers
  give a p-value, or at least the null mean and standard deviation
  `sqrt(2 (B_x-1)(B_y-1)) / (2 n_e)`, as an output for free; the simulated standard deviations
  above match that formula (0.0110 at `n_e = 577`, `B = 10`). If the plug-in stays the default,
  the bin rule should let the bias fall with the sample: `B ~ n_e^(1/3)` gives a bias of order
  `n_e^(-1/3)` instead of a constant.
- **Cost**: small (a default and its docs; an output field for the null reference is a little more).
- **On record**: the bin rule is the owner's (PLAN 584 M14-7, `CHANGELOG.md:7357`), chosen to cut
  the 16-bin bias; the Kish size in the correction is M14-8; `DEPENDENCE-DESIGN.md:14` states the
  default measure without a reason. No record found of choosing the plug-in over the corrected
  estimate as the default, so this is not reopening a decision, but it does touch M14-7's rule.

<a id="cov-03"></a>
### COV-03: `rheon.corr.mp_edge` is the equal-weight edge; an exponentially weighted matrix read at Kish's `n` has a wider noise band

- **Severity**: Medium
- **Confidence**: high
- **Checked**: reproduced and derived — `scratch/covariance/mp_ew.py`,
  `scratch/covariance/mp_ew_count.py`
- **Run on the built library:** Confirmed in part by verifier v4. Pure-noise eigenvalues above the edge: 0.55 a matrix at 100 features, 2.38 at 400 features with Kish 1,600, 3.12 at 400 features with Kish 800. The exact exponentially weighted edge is 2.358 against 2.250. Full record: [runs record, COV-03](REVIEW-2026-12-11-RUNS.md#run-cov-03).
- **Corrected by the run:** The counts are about half those filed (1.12, 2.88, 3.75). And the docs never tell a user to call `mp_edge(n=n_kish)`, so this is a missing mode and a gap in the docstring, not a wrong instruction.
- **Severity after the run:** Low to Medium (filed Medium).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v4-glm-cov-vol/cov03_mp_ew.py`: identical. m = 400, Kish n = 1600: 2.38 noise eigenvalues above `mp_edge` on average, some in every draw, exact weighted edge 2.358 against 2.250, on both. `python/rheon/corr.py` unchanged.
- **Where**: `python/rheon/corr.py:1324-1397` (`mp_edge`), and `mp_density` after it; `n` is
  documented only as "the number of observations".
- **What the code does**: returns `sigma2 * (1 +- sqrt(m/n))^2`. The matrices this library
  produces are decayed, and the rest of `corr.py` tells the user that the sample size of a decayed
  estimate is Kish's `n_kish` (`corr.py:1470-1475`), so `mp_edge(n=n_kish, m=k)` is the natural call.
- **First principles**: Marchenko-Pastur is the limit for equal weights. For
  `S = sum_t w_t x_t x_t'` with `w_t` proportional to `lam^k`, `N = 1/(1 - lam)` and `c = m/N`, the
  Stieltjes transform `s(z)` solves `1/s = -z + ln(1 + c s)/(c s)` (the generalised
  Marchenko-Pastur equation with the weight profile `e^-tau` integrated; unit weights give back
  `1/s = -z + 1/(1 + c s)`). With `g = c s`, `z(g) = (ln(1+g) - c)/g`, and the edges are the roots
  of `ln(1+g) - g/(1+g) = c`, one in `(-1, 0)` (upper) and one in `(0, inf)` (lower). Since
  `n_kish -> 2N`, `c = 2 m/n_kish`; to first order the edges are `1 +- 2 sqrt(m/n_kish)`, the same
  as Marchenko-Pastur at Kish's `n`, and they part at the next order (this is the spectrum of
  Pafka, Potters and Kondor, 2004):

  ```text
  m/n_kish= 0.05  MP [0.603, 1.497]   EW exact [0.617, 1.516]   upper edge ratio 1.013
  m/n_kish= 0.10  MP [0.468, 1.732]   EW exact [0.493, 1.772]   upper edge ratio 1.023
  m/n_kish= 0.25  MP [0.250, 2.250]   EW exact [0.302, 2.358]   upper edge ratio 1.048
  m/n_kish= 0.50  MP [0.086, 2.914]   EW exact [0.159, 3.146]   upper edge ratio 1.080
  m/n_kish= 1.00  MP [0.000, 4.000]   EW exact [0.052, 4.505]   upper edge ratio 1.126
  ```

  Simulated white noise, counting eigenvalues above `mp_edge(n_kish, m)`:

  ```text
     m  n_kish  MP edge   EW count (largest)   equal-weight window of n_kish rows
   100    400    2.250    1.12 (2.294)          0.25
   400   1600    2.250    2.88 (2.343)          0.12
   400    800    2.914    3.75 (3.102)          0.00
  ```
- **Shows up when**: the edge is used to count factors or clip a decayed correlation matrix
  (`ew_cov` comoments, a bank's `gram`): one to four pure-noise eigenvalues pass as signal at
  100 to 400 series, more as `m/n_kish` grows. The lower edge moves more (0.302 against 0.250 at
  `m/n_kish = 0.25`), which matters to anything that clips the bottom of the spectrum.
- **Better answer**: give `mp_edge` and `mp_density` a `weights="exponential"` (or `decay=`) mode
  that solves the two-root equation above by bisection (about ten lines, numpy only), and say in
  the docstring what `n` to pass for a decayed matrix and that the equal-weight edge at Kish's `n`
  is the first-order answer only.
- **Cost**: small.
- **On record**: nothing found (E62 in `ENHANCEMENTS.md:465` lists the twenty functions; no
  mention of weighted spectra).

<a id="cov-04"></a>
### COV-04: `ew_cov` refreshes its principal components on every row by default, an `O(k^3)` step beside an `O(k^2)` update

- **Severity**: Low
- **Confidence**: medium
- **Checked**: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `ewcov.rs:4259-4285`, `:3514-3539`, `:2809-2863` unchanged; the `pca_every` text in `python/rheon/_spec.py` moved down 6 lines and reads the same.
- **Where**: `crates/rheon-core/src/ewcov.rs:4259-4285` (`by_clock = pca_every <= 0.0 || ...`),
  `ewcov.rs:3514-3539` (`refresh_components`), `ewcov.rs:2809-2863` (`Pca::of`);
  `python/rheon/_spec.py` `pca_every` ("With neither given, every row").
- **What the code does**: with `pca=r` and no cadence, each learned row copies the packed moments
  to a full matrix, shrinks if asked, and runs a self-adjoint eigendecomposition.
- **First principles**: one row moves the moments by a share `b = w/W'` of themselves, about
  `1/(1.44 * half_life)` in steady state, and the components move by `O(b)` over the eigenvalue
  gap. A refresh is worth its `O(k^3)` only once the accumulated movement is comparable to the
  components' own sampling error, of order `1/sqrt(n_kish)`. Refreshing when the sum of `b` since
  the last refresh passes a small fixed share (say 1%) holds the staleness to that share and cuts
  the work by `0.01/b`: 3 times at a 200-row half-life, 14 times at 1,000, and it needs no row
  count, so it respects the rule against row counts as tuning. Scores stay per-row either way.
- **Shows up when**: `pca` is set on `ew_cov` with tens of features and a long half-life; the
  guide's own table (`docs/models/covariance-and-moments.md:28`) lists the `O(k^3)`.
- **Better answer**: keep "every row" available, and make the default a movement budget on the
  accumulated `b` (an all-history model then refreshes ever more rarely, as its components settle).
- **Cost**: small to medium (a default that changes outputs between refreshes; chunk invariance is
  kept because the budget is a function of the weights alone).
- **On record**: E38 (`ENHANCEMENTS.md:313`) introduced the checkpoint schedule and PLAN task 180
  fixed its clock; the every-row default mirrors `solve_every` across the library, so this reopens
  a house convention rather than a slip. Offered as a default with a better first-principles answer.

<a id="cov-05"></a>
### COV-05: the module header and the design record still say Chatterjee's xi breaks ties in `x` by arrival order

- **Severity**: Low
- **Confidence**: high
- **Checked**: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `dependence.rs:52-56`, `docs/records/DEPENDENCE-DESIGN.md:56`, `dependence/ranks.rs` unchanged.
- **Where**: `crates/rheon-core/src/dependence.rs:52-56`, `docs/records/DEPENDENCE-DESIGN.md:56`;
  the code is `crates/rheon-core/src/dependence/ranks.rs:408-421, 532-583`.
- **What the code does**: the estimator takes the exact expectation over random tie breaks (a tie
  group of `m` rows contributes `(2/m) * ...` of its pairwise sum), and the builder docstring
  (`python/rheon/_spec_dependence.py:268-273`) and the test at `dependence/tests.rs:1092` say why:
  arrival order read 0.77 for an independent `x` beside a serially dependent target.
- **First principles**: none in dispute; the two comments describe the estimator that was replaced.
- **Shows up when**: someone reads the header or the record to learn what xi does with ties.
- **Better answer**: rewrite both passages to match `ranks.rs`.
- **Cost**: small.
- **On record**: the fix itself is on record; the stale text is not.

<a id="area-reg"></a>
## Regimes, clustering, change-point and drift detection, sequential tests (REG)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/regimes/`.*

<a id="reg-01"></a>
### REG-01: `bocpd` goes blind once the level has moved away from the first rows (one prior mean, kept for life, at `mean_precision_prior = 1`)

- Severity: High      Confidence: high (mechanism derived and reproduced in a re-implementation; not run through the library)
- Checked: reproduced (`scratch/regimes/bocpd_stairs.py` -> `bocpd_stairs.out`; `bocpd_far_prior2.py` -> `bocpd_far_prior2.out`)
- **Run on the built library:** Confirmed by verifier v3, digit for digit. On a staircase of equal steps the share of steps dated is 1.00 for the first four, then 0.95, 0.47, 0.05, 0.15 and 0 for the last four. `mean_precision_prior=0.01` dates every step. `p_change` exceeds 0.5 on only 38% of first steps, 17% of second steps and never after. Full record: [runs record, REG-01](REVIEW-2026-12-11-RUNS.md#run-reg-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v3-statespace-regimes-time/reg01_stairs.py`: identical. At the defaults the share of steps dated within 50 rows is 0.95 at step 5, 0.47 at step 6, 0.00 from step 9, on both. `bocpd.rs` unchanged.
- Where: `crates/rheon-core/src/bocpd.rs:1527` (the prior is set once), `:1027-1030` (`psin = base + k0*n/kn*dm*dm`),
  `python/rheon/_spec_changepoint.py:514-522` (the docstring: "set once from the held rows and kept for the stream's life")
- What the code does: with `mean_prior` left out (the default), the prior mean `μ₀` is the weighted mean of the
  first warm rows (about 9 at the default) and every run born for the rest of the stream uses that `μ₀` with
  `κ₀ = mean_precision_prior = 1`. A run of `n` rows whose mean sits `L` within-regime standard deviations from
  `μ₀` carries `κ₀ n/(κ₀+n) (x̄−μ₀)² ≈ κ₀ L² σ²` in its scale, so its predictive variance is about
  `σ² (1 + κ₀ L²/n)`.
- First principles: `κ₀ = 1` with a fixed `μ₀` is the statement "every segment's mean lies within about one
  within-segment standard deviation of the first rows' mean". A stream with detectable mean breaks contradicts
  that by construction, and each break in the same direction makes it worse. The inflation `1 + κ₀L²/n` applies to
  the old run and to every newborn run alike (a newborn run needs `n ≫ κ₀L²` rows before its own variance is
  near `σ²`), so a shift of `Δ` is visible only while `Δ² ≫ κ₀L²/n`. The docstring discusses the prior's scale
  deciding "what counts as a break" but not this mean term. The claim that the data prior makes the model free
  of the data's units holds for an affine change of units, not for a level that moves over time; the test
  `the_prior_from_the_first_rows_finds_the_breaks_at_any_level_and_scale` steps ±4 sd around one fixed level.
- Shows up when: any series whose level travels: repeated breaks one way, a price or balance or sensor level,
  a spread that reprices. Reproduced: `+5σ` steps every 200 rows (40 streams), share of streams where
  `run_mode` dates the step within 50 rows, by step number 1..12:
  default `1.00 1.00 1.00 1.00 0.95 0.47 0.05 0.15 0.00 0.00 0.00 0.00`. A single `4σ` shift after 300 rows at
  level `L`: found within 100 rows in 100% of streams at `L = 0, 10`, 82% at `L = 20`, 0% at `L = 30, 50, 100, 1000`.
  No error or reason is reported: `p_change` simply stays low.
- Better answer: two candidates, both output-moving.
  (b) A small default `κ₀` (0.01): the staircase is dated at every step (`1.00` twelve times), quiet-row
  spurious restarts 0.06 per 1,000 against 0.04 at the default; the Occam cost of a newborn run is about
  `½ ln(1/κ₀)` = 2.3 nats, under one row of a 4σ shift. It still fails at `L = 1000` (0%; `κ₀ = 1e-4` gives 95%),
  so it moves the wall rather than removing it.
  (c) A per-run prior mean captured at birth from the mixture's out-of-sample predictive mean (the model
  "a break is a jump from the current level"): level-free, staircase `1.00` twelve times, but in this sketch
  spurious restarts rise to 4.0 per 1,000 quiet rows, so it would need `κ₀` re-tuned with it. I would take (b)
  first and document the remaining wall (`L² κ₀ / n` against the shift squared), with a worked note that a
  level series should be differenced or given `mean_precision_prior` near 0.
- Cost: (b) none in state or time; outputs move for every stream that uses the default; saved states keep
  their own `κ₀`. (c) 8·d bytes a run and O(d) a row a run; outputs move; a state format change.
- On record: nothing found (searched `PLAN.md`, `CHANGELOG.md`, the docstring, `docs/REGIMES.md`). Task 587
  reviewed the warm-up row count and the scale's relative standard error, not the mean term.

<a id="reg-02"></a>
### REG-02: Page-Hinkley's default (`drift_delta = 0.5`, `drift_threshold = 20`) buys heavy-tail safety with almost all of its power; a capped score does both

- Severity: High      Confidence: medium-high (simulation of a re-implementation; consistent with the docs' own 1.5% figure)
- Checked: reproduced (`scratch/regimes/ph_power.py`, `ph_alt.py`; outputs quoted below)
- **Run on the built library:** Confirmed by verifier v3: the default catches none of 300 tripled-noise changes at half-life 50 and 34% at half-life 100. A capped score at cap 4 and threshold 8 catches a doubled noise on 6, 31 and 75% of streams at half-lives 50, 100 and 200, with no false flag on Gaussian data and 3.8 per 100,000 rows on t(3). Full record: [runs record, REG-02](REVIEW-2026-12-11-RUNS.md#run-reg-02).
- **Corrected by the run:** The finding's threshold from Siegmund's approximation (3.6 to 4 for one false alarm in 100,000 rows) is too low on the library: threshold 4 gives 7.6 flags per 100,000 rows, 5 gives 1.2 and 8 gives none at half-life 200, while at half-life 50 threshold 8 still flagged 3 of 300 healthy stretches. Lowering the threshold alone is not an option on heavy tails (76.6 flags per 100,000 rows on t(3)). The repair needs a threshold that depends on the half-life.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v3-statespace-regimes-time/reg02_ph.py`, `reg02_cap.py`: identical. Default catches 0.000 (h 50, sd x3), 0.295 (h 100, sd x3), 0.010 (h 200, sd x2); capped score at threshold 8: 0.00 Gaussian and 3.80 Student-t 3 false flags per 100,000 rows; on both. `drift.rs` unchanged. Cited text moved, same words: `docs/DIAGNOSTICS.md:390-398` (was 376-384), the sentence with `1.5%` at `:392`; table at `:545-556` (was 495-506); defaults at `crates/rheon-polars/src/spec.rs:3718-3732` (was 3699-3713). See the note below the table.
- Where: `crates/rheon-polars/src/spec.rs:3699-3713`, `crates/rheon-core/src/drift.rs:51-150`,
  `crates/rheon-core/src/drift/detector.rs` (the score is `|r|/σ`, `σ` the slot's EW residual std before the row)
- What the code does: accumulates `|r|/σ − mean − 0.5` and flags when the sum exceeds its running minimum by 20.
  Both `σ` and the mean adapt at the model's half-life.
- First principles: under Gaussian residuals the increments have mean −0.5 and sd 0.603. Siegmund's
  approximation puts the threshold for one false alarm per 100,000 rows near 3.6 to 4; a threshold of 20 is an
  average run of about `e^57` rows. The 20 is there because one heavy-tailed row can add 5 to 10 on its own
  (the docs' kurtosis table). But the statistic a real break can reach is bounded by the memory of `σ` and the
  mean, which both absorb the break: at half-life 200 a doubling of the residual sd reaches a median maximum of
  10.7. So the default sits above what most breaks can ever reach. The principled way to be safe against single
  rows is to bound a row's contribution, not to raise the bar for all evidence.
- Shows up when: the default detector, any model with a half-life under about 500 rows. 400 runs a cell, share
  of breaks caught (false alarms before the break were 0 in every cell):
  half-life 50: sd×3 0.00, sd×5 0.375, mean +4σ 0.517; half-life 100: sd×2 0.00, sd×3 0.34, mean +2σ 0.018;
  half-life 200: sd×2 0.022, sd×3 0.978, mean +1σ 0.00, mean +2σ 0.775; half-life 500: sd×2 0.537, mean +1σ 0.00.
- Better answer: cap each row's score before accumulating (`e = min(|r|/σ, c)`) and set the threshold from the
  false-alarm rate. Measured (false alarms per 100k rows, Gaussian / Student-t 3 at half-life 200; then share
  caught sd×2, sd×3 at half-lives 50, 100, 200):
  current (no cap, 20): 0.00 / 6.48 | 0.00 0.00 | 0.00 0.33 | 0.04 0.95;
  cap 4, threshold 8: 0.00 / 1.06 | 0.07 0.61 | 0.30 0.97 | 0.74 1.00;
  cap 3, threshold 8: 0.02 / 0.00 | 0.01 0.31 | 0.16 0.79 | 0.47 0.99.
  Cap 4 with threshold 8 has a sixth of the heavy-tail false alarms and catches a doubled sd at half-life 200
  in 74% of runs against 4%. No row count is introduced; the cap is in units of `σ`.
- Cost: no state, one `min` a row. Flags move for every user of the default detector. A saved state loads
  unchanged (the cap is config).
- On record: partly. `docs/DIAGNOSTICS.md:376-384, 495-508` states that Page-Hinkley "caught only 1.5% of
  variance breaks" at half-life 200 and tabulates the threshold against kurtosis; ENHANCEMENTS E20 records the
  scaled score. The limitation is documented; the default was kept. This reopens it with a specific
  alternative that dominates on both axes in the cells measured.

<a id="reg-03"></a>
### REG-03: the drift detectors' defaults sit at false-alarm rates seven or more orders of magnitude apart, and two of them restart a healthy model every 500 to 700 rows

- Severity: Medium      Confidence: high for the rates; the remedy is a judgment
- Checked: reproduced for KSWIN (`scratch/regimes/kswin_arl.py`); derived for CUSUM and Page-Hinkley (Siegmund)
- **Run on the built library:** Confirmed by verifier v3. False flags per 100,000 healthy rows at the defaults: `page_hinkley` 0, `cusum` 215.8 (one per 463 rows), `kswin` 124.9 (one per 801), `adwin` 0, `ddm` 2.9 to 6.2, `eddm` 22.6 to 27.0. Only flags were counted; `drift_action="reset"` was not run. Full record: [runs record, REG-03](REVIEW-2026-12-11-RUNS.md#run-reg-03).
- **Corrected by the run:** The finding's CUSUM threshold of 10.3 for one flag in 100,000 rows gives one in 50,000 on the library.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v3-statespace-regimes-time/reg03_far.py`: identical. False flags per 100,000 quiet rows on both: `page_hinkley` 0.00, `cusum` 215.80 (one per 463 rows), `kswin` 124.90 (one per 801), `adwin` 0.00, `ddm` 2.90 / 6.20, `eddm` 27.00 / 22.60. `docs/how-to/detect-a-break.md:150-163` unchanged; defaults at `spec.rs:3718-3732`.
- Where: `crates/rheon-polars/src/spec.rs:3699-3713` (CUSUM threshold 5, Page-Hinkley 20),
  `crates/rheon-core/src/drift/kswin.rs` (`alpha` 0.005, window 100, stat 30), `drift/cusum.rs` (doc: ARL 465 at h = 5)
- What the code does: each `drift_kind` has the default of the paper or of `river` it was ported from.
- First principles: `drift_kind` is one switch, so a user comparing kinds at defaults is comparing operating
  points, not detectors. Average rows to a false flag on i.i.d. Gaussian residuals: Page-Hinkley about `e^57`
  (REG-02); two-sided CUSUM at `k = 0.5, h = 5`: 469 (Siegmund, matching the module's 465); KSWIN at the
  default: mean 733, median 608 over 300 runs (the per-test size is 0.0025 by the exact Gnedenko-Korolyuk tail,
  but consecutive windows overlap, and a test runs every row). With `drift_action="reset"` the CUSUM and KSWIN
  defaults discard a correct model's state every few hundred rows.
- Shows up when: `drift_kind="cusum"` or `"kswin"` at defaults on any stream longer than a few hundred rows.
- Better answer: state one target for all kinds (say one false flag per 10,000 rows on Gaussian residuals) and
  derive each default from it: CUSUM `h ≈ 8.05` (10.3 for 100,000); KSWIN `alpha = 1e-4` gave mean 13,732 rows;
  Page-Hinkley per REG-02. Or keep the ported defaults and print the implied rate in each kind's docstring.
- Cost: no state or time. Flags move for the two kinds' defaults.
- On record: partly. `docs/how-to/detect-a-break.md:150-163` says the CUSUM default fires as often before as
  after a break and counts 9 KSWIN false alarms in 6,000 rows; task 508 recorded taking `river`'s names and
  defaults as the oracle. Reopened with the numbers side by side and the thresholds that equalise them.

<a id="reg-04"></a>
### REG-04: `sup_inflation`'s 400-point quadrature cannot resolve the tails `corrchange` asks it for; at the degrees of freedom the library uses, the realised level is 1.0 to 1.3 times the nominal

- **Title as filed:** `sup_inflation`'s 400-point quadrature cannot resolve the tails `corrchange` asks it for; the realised level is 1.3 to 40 times the nominal at small pair levels. The run corrected it; see the bold lines below.
- Severity: Medium      Confidence: high (numerics), medium (how often `ν` is small enough in use)
- Checked: reproduced (`scratch/regimes/sup_inflation.py`: the code's rule re-implemented against a fine quadrature)
- **Run on the built library:** Same defect as [TIME-02](#time-02), run once by verifier v3 for both: real and reachable at the default Bonferroni split, but 1.0 to 1.3 times the nominal level at the degrees of freedom in use (7 to 18). Full record: [runs record, REG-04](REVIEW-2026-12-11-RUNS.md#run-time-02).
- **Corrected by the run:** The filed title said 1.3 to 40 times the nominal at small pair levels; that range belongs to degrees of freedom smaller than the library produces. A larger fault in the same test, from another cause, is [RUN-04](#run-04).
- **Severity after the run:** Low to Medium (filed Medium).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `reg04_ratios.py` (new here; imports `scratch/verify-v3-statespace-regimes-time/time02_read_infl.py` unchanged and prints the library's ratios only): all 36 ratios equal to 12 digits, for example m = 40 Gaussian 1.330025293422 at 1e-3, 1.501336690808 at 1e-4, 1.772121980787 at 1e-6. `time02_fwer.py`: identical, share of null streams flagged 0.0398 / 0.0413 / 0.0523 / 0.1267 / 0.2020 / 0.0580. `time02_pair_mc.py 12 20000 gauss 40`: identical, 9 of 20,000 flagged, 1.71 times nominal (s.e. 0.57). `time02_read_infl.py` itself: first 30 lines identical, then stopped at nine minutes on both. `boundary.rs:292-372`, `corrchange.rs` unchanged. Also looked at beside the new code by the update's reviewers: [BRK](REVIEW-2026-12-11-UPDATE.md#bears-brk).
- Where: `crates/rheon-core/src/boundary.rs:292-372` (`const POINTS: usize = 400` at `:345`; `while tail(hi) > alpha && hi < 1e3` at `:359`),
  called from `crates/rheon-core/src/corrchange.rs:983-990` with `cfg.pair_alpha()` (`:815-821`, `alpha / pairs`), `ν` from `scale_dof` (`:2014-2030`)
- What the code does: finds the critical value `c*` with `E_s[tail(c·s)] = alpha`, `s² ~ Γ(ν/2, 2/ν)`, by averaging
  over 400 equal-probability midpoints of `s²`.
- First principles: an equal-probability rule gives every node mass 1/400, so the smallest `s²` it sees is the
  1/800 quantile. At `alpha` near or below 1/400 the mixture tail is dominated by the low-`s` region beyond
  that node (a small scale estimate is exactly what makes a large studentised sup), so the rule under-states
  `c*`. `corrchange` accepts pair levels down to `MIN_SEQUENTIAL_TAIL = 5e-11` (`boundary.rs:129`).
- Shows up when: Bonferroni or Holm across pairs. With 20 features (190 pairs) the pair level is 2.6e-4; with
  100 features 1e-5. `ν = 2T/((κ−1) + 4Σ(1−l/γ)²)` is 10 to 30 for a 100 to 250 row history. Code inflation
  against the fine one, and the real level of the code's value:
  alpha 1e-3: ν 4: 2.822 vs 2.952 (1.19e-3); ν 10: 1.4388 vs 1.4505 (1.06e-3).
  alpha 1e-4: ν 4: 3.664 vs 4.554 (2.36e-4); ν 10: 1.6134 vs 1.6660 (1.31e-4); ν 30: 1.1625 vs 1.1661 (1.04e-4).
  alpha 1e-6: ν 4: 4.64 vs 11.67 (3.96e-5); ν 10: 1.896 vs 2.254 (4.9e-6); ν 30: 1.2462 vs 1.2671 (1.34e-6).
  At alpha 0.05 and 0.01 the two agree within about 1%. At ν 1.5, alpha 1e-6 the search stops at the `hi < 1e3`
  cap and returns 256 where the answer is about 2,374, with no signal.
- Better answer: integrate over `u = ln s²` with the gamma density on a fixed grid (trapezoid in `u` converges
  geometrically for this integrand), or keep the 400 midpoints and add the analytic lower tail
  `∫_0^{s_min} tail(c s) dF(s)`. Replace the silent cap with a refusal or NaN.
- Cost: computed once per (ν grid, alpha) and cached, so no per-row cost. Critical values rise where
  `alpha / pairs` is below about 1e-3 and ν is under about 30: outputs move (fewer flags). Not state.
- On record: nothing found.

<a id="reg-05"></a>
### REG-05: `gmm`'s `reg_covar = 1e-6` is an absolute number in squared feature units, and it is also the identifiability test, so small-scale features never start

- Severity: Medium      Confidence: high (read; the docstring states the consequence)
- Checked: read
- **Run on the built library:** Confirmed by verifier v3: `covariance_type="full"` never starts at feature standard deviation 1e-3, and no type starts at 1e-4; `reg_covar=1e-14` restores the fit. Full record: [runs record, REG-05](REVIEW-2026-12-11-RUNS.md#run-reg-05).
- **Corrected by the run:** The edge is not sharp between 1e-3 and 5e-4: whether a model starts there depends on the type and the sample.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v3-statespace-regimes-time/reg05_gmm.py`: same on both once each printed dictionary is sorted (it prints in hash order). Full covariance with `reg_covar=1e-6` scores 0 of 6,000 rows at feature sd 1e-3, 5e-4 and 1e-4, and 5,936 at sd 2e-3. `cluster/gmm.rs` unchanged.
- Where: `crates/rheon-core/src/cluster/gmm.rs:176` (default), `:1365-1397` (`identified`: the covariance less
  `reg_covar · I` must stay positive definite; diag and spherical need `v > reg`),
  `python/rheon/_spec_cluster.py` (the gmm docstring: a feature whose variance is below it "can never pass
  condition 1 of the start, and the run reads `not_identified` throughout")
- What the code does: takes scikit-learn's name and number, then also uses it as the floor a component's own
  variance must clear before online EM may start.
- First principles: every other gate of the start is unit-free (Kish counts, BIC, a held-out Bayes factor), and
  the project's rule is that a default must not depend on the data's units. A returns feature with a daily sd
  of 1e-3 has variance 1e-6; intraday returns, yields in decimals and probabilities are below it. The default
  then gives a permanent null with a reason that points at the data rather than the setting. In scikit-learn
  the same number only regularises; here it decides whether the model ever runs.
- Shows up when: clustering unscaled returns or any feature with sd under 1e-3 at the default.
- Better answer: make the floor relative to the start buffer's own scale, which the model already holds:
  `reg = reg_covar × (buffer's per-feature variance)` for diag, the mean of the diagonal for spherical, tied and
  full, fixed at the start and stored. `reg_covar` keeps its name and becomes a ratio.
- Cost: `k` doubles of state at most. Outputs move for every fit (the ridge changes), most where features are
  far from unit scale. A saved state needs the stored floor.
- On record: the behaviour is documented in the docstring; `docs/records/GMM-DESIGN.md` adopts the
  scikit-learn name and default without a units discussion. This reopens a documented choice.

<a id="reg-06"></a>
### REG-06: `gmm` allocates and refactorises on every row

- Severity: Medium (performance)      Confidence: high that the work is done, medium on the size of the gain (not timed)
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `cluster/gmm.rs:681-829` unchanged.
- Where: `crates/rheon-core/src/cluster/gmm.rs:753-829` (`read_checked`: four `vec!` at `:764-767`,
  `SpdFactor::of(&m, k)` per component per row at `:800`), `:681-740` (`moments()` rebuilt each row for tied and
  spherical), `:500-517` (`Scorer::all` clones the one shared factor per component)
- What the code does: each row allocates the log-density, quadratic-form, delta and matrix buffers, and under
  `full` builds and Cholesky-factors every component's covariance from the stored moments (O(K k³) a row).
  Under `tied` it rebuilds the pooled moments and clones the shared k×k factor K−1 times.
- First principles: the module doc gives the reason, "the factors are derived state: a state loaded mid-stream
  refactorizes to the same bits". That fixes what must be stored, not when it must be computed: scratch held
  on the model and marked `serde(skip)` gives the same bits. `hmm` does the same arithmetic with held scratch
  and an O(d²) factor update at d ≥ 13.
- Shows up when: every row; worst at `full` with K·k³ large (K = 8, k = 20 is 64,000 multiply-adds a row in
  factorisation alone, plus 6 + 2K allocations).
- Better answer: hold the scratch and the tied scorer once (bit-identical, no output moves). A rank-one
  factor update for `full` is a second step and does move outputs in the last bits, so it needs the yardstick.
- Cost: O(K k²) bytes of unsaved scratch. First step moves nothing and touches no saved state.
- On record: no performance budget for `gmm` found in `PLAN.md` or `GMM-DESIGN.md`.

<a id="area-tree"></a>
## Online trees, ensembles, anomaly forests, bandits and sketches (TREE)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/trees/`.*

<a id="tree-01"></a>
### TREE-01: Under `merit_preprune` the tie rule still splits pure noise as soon as two features are scored

- **Severity / Confidence:** High / high
- **Checked:** reproduced (`scratch/trees/ht_noise_tie.py`)
- **Run on the built library:** Confirmed by verifier v5: 200 of 200 pure-noise streams split at row 3,400 with two or more features, and none of 200 with one feature or with `tau=0`. `merit_preprune=False` splits all 200 as well. With three classes the split comes at row 8,200. HAT and ARF, which the finding says carry the same rule, were not run. Full record: [runs record, TREE-01](REVIEW-2026-12-11-RUNS.md#run-tree-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/tree01_noise.py 40`, `tree01_probe.py`: the first identical; the second differs only in the saved state's version, 73 against 74. Defaults, two noise features: 40 of 40 streams split, first at row 3400; with `tau=0`: 0 of 40; on both. `hoeffding_tree_classifier.rs` unchanged.
- **Where:** `hoeffding_tree_classifier.rs:1735-1746`; the same rule at `hat/classifier.rs:1257-1264` and `arf/classifier.rs:858-862`.
- **What the code does:** The split fires when `should` is true:
  ```rust
  let should = match second {
      Some(s) if !self.cfg.merit_preprune || s > 0.0 => {
          (best_m - s) > eps || eps < self.cfg.tau
      }
      _ if self.cfg.merit_preprune => best_m > eps,
      _ => true,
  };
  ```
  The comparison with the null split (`best_m > eps`) is made only when there is no runner-up or the runner-up's merit is not positive. With two or more scored features the runner-up's merit is positive on almost every sample (an empirical information gain is positive unless the class shares are exactly equal on both sides), so the first arm applies and `eps < tau` alone fires the split.
- **First principles:** The comment directly above (lines 1735-1739) states the rule the code should follow: "a tie between the best feature and not splitting is no evidence for the split, which cannot be undone, so against the null the split needs `best − 0 > eps`". The null split is a competitor of merit 0 in every attempt, whatever the other features score. `eps < tau` says two candidates are too close to rank; it carries no information on whether either beats zero. On noise, both merits are O(1/n) (TREE-04), so the two are always "tied" and the tie rule always wins once `eps < tau`.
- **Shows up when:** Defaults (`delta = 1e-7`, `tau = 0.05`, `merit_preprune = True`), two or more features, no signal in a leaf. `eps < tau` at Kish n above `R² ln(1/δ) / (2 τ²)` = 3,224 rows for two classes (info gain or Gini). Script output, 200 seeded pure-noise binary streams, 10 equal-width cuts, the code's `should` rule:

  | features | n = 3200 (eps 0.0502) | n = 3400 (eps 0.0487) |
  |---|---|---|
  | 1 | 0 / 200 split | 0 / 200 split |
  | 2 | 0 / 200 | 200 / 200 |
  | 5 | 0 / 200 | 200 / 200 |

  (median winning merit at the forced splits: 2e-4 to 5e-4 bits). Each child then does the same after its own 3,224 rows, so a tree on a stream with no signal, or any exhausted leaf of a tree with signal, grows without evidence until the node cap. Splits are irrevocable; every noise split halves the data behind each leaf's class estimate and its Naive Bayes observers.
- **Better answer:** Make the null test a separate condition, as the regressor already does (`chosen && differs`, `hoeffding_tree_regressor.rs:761-777`): `should = beats_null && (best_m - s > eps || eps < tau)`, with `beats_null = best_m > eps` (or the sharper test of TREE-04). `tau` then only chooses between features, which is the only question it answers.
- **Cost:** Output-moving for every stream past about 3,200 rows a leaf with two or more features; state fixtures and river-parity goldens under `merit_preprune = True` move (the `merit_preprune = False` river mode is unchanged). The three-step yardstick is not needed: the change is three lines and decision-only.
- **On record:** The code comment cites review 584 M20-6 as the fix, and `docs/records/HOEFFDING-TREES-DESIGN.md:16` records the intent as "A single pure-noise feature no longer forces splits". That is exactly what is true: one feature. The recorded noise study (`docs/records/TREES-AND-ENSEMBLES-DESIGN.md:133`, "0/20 pure-noise false splits", `n = 1500, k = 4, delta = 1e-4`) stopped where `eps` was 0.055, 342 rows short of the 1,842 at which `eps < tau` for that `delta`. The tests (`hoeffding_tree_classifier/tests.rs` 202, 573, 1019-1062; `tests/test_hoeffding_tree_classifier.py:357`) use one noise feature or the same short stream. No recorded decision keeps this behaviour; it is an incomplete fix of M20-6.

<a id="tree-02"></a>
### TREE-02: The bandit's exploration constant `alpha = 1.0` is in the reward's unit, with no estimate of the reward's scale

- **Severity / Confidence:** High / high on the mechanism, medium on the size on real data
- **Checked:** reproduced (`scratch/trees/bandit_alpha_scale.py`), and derived
- **Run on the built library:** Confirmed in part by verifier v5. In a closed loop the share of pulls on the worse arm is 0.49 at reward scale 0.001 (no learning), and the bandit locks on the worse arm in 14% of runs at scale 1 and 27% at scale 10; putting `alpha` in reward units fixes both. The lock-in rates come from a numpy copy that matched the library pull for pull over 200 runs. Full record: [runs record, TREE-02](REVIEW-2026-12-11-RUNS.md#run-tree-02).
- **Corrected by the run:** On a logged stream only the smallest scale degrades (0.894 against 0.998). The finding's lock-in figures (17.5% and 32.5%) are 14% and 27% on the larger run.
- **Severity after the run:** High in a closed loop, Medium on a logged stream (filed High).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/tree02_bandit_alpha.py` (four argument sets, 6 runs of 3,000 rounds), `tree02_logged.py`, `tree02_probe.py`: identical but for one seconds-per-round line. Share of pulls on the worse arm 0.168 (reward unit 1), 0.496 (unit 0.001), 0.453 (unit 1000), 0.029 (unit 1000 with `alpha=2000`), on both. `bandit.rs` unchanged.
- **Where:** `bandit.rs:502-538` (`mean + self.cfg.alpha * width`, `mean + self.cfg.alpha * dot`); default at `crates/rheon-polars/src/spec/bandit.rs:150` (`alpha: b.alpha.unwrap_or(1.0)`), `ridge` default 1.0.
- **What the code does:** LinUCB scores `z'beta + alpha * sqrt(z' A^-1 z)` and Thompson sampling draws `z'beta + alpha * t'eps`, where `A = ridge I + sum w z z'` holds no information on the reward's size. `alpha` is therefore a number of reward units; nothing in the state estimates the noise scale.
- **First principles:** The posterior standard deviation of `z'beta` is `sigma * sqrt(z' A^-1 z)`, `sigma` the reward noise sd (and `ridge` is `sigma² / prior variance`). A confidence width must scale with `sigma`; Li et al.'s `alpha = 1 + sqrt(ln(2/δ)/2)` is derived for rewards in [0, 1]. Multiply every reward by `c` and the right action sequence is unchanged, but the code's changes: the library holds every other model to scale equivariance of this kind, and AMF's `step_scale = "residual"` was added for the same reason.
- **Shows up when:** Rewards that are not O(1): returns in decimals (1e-4 to 1e-2), revenue in currency. Script, two arms, intercept context, rewards `s * (mu_a + N(0,1))`, `mu = (0, 0.2)`, 20,000 rounds, 200 runs, `alpha = 1`, `ridge = 1`:

  | reward scale s | mean share of pulls on the worse arm | runs with over 40% on the worse arm |
  |---|---|---|
  | 0.001 | 0.490 | 100% |
  | 0.1 | 0.068 | 0% |
  | 1 | 0.176 | 17.5% |
  | 10 | 0.325 | 32.5% |
  | 1000 | 0.338 | 34% |

  At small scale the width dwarfs every mean and the policy is round-robin for the whole stream; at large scale it is greedy from the first rows and locks on the wrong arm in a third of runs. Even at unit noise, `alpha = 1` is one standard error, which already locks wrong in 17.5% of runs here.
- **Better answer:** Score `mean + alpha * sigma_hat * width`, with `sigma_hat` the running root mean square of the policy's own out-of-sample reward residuals (one or two numbers per arm or pooled, already the pattern of AMF's residual scale). `alpha` becomes a number of standard errors, equivariant to the reward's unit; default then has a defensible meaning (about 2 for a fixed-level bound, or `sqrt(2 ln t)` for the UCB1 schedule). Until `sigma_hat` is identified, pull round-robin (the current behaviour at tiny scale). `ridge` has the same unit problem (`sigma²/tau²`) but only through the prior mean's shrinkage, a second-order effect.
- **Cost:** Output-moving for every bandit spec at defaults; one state field per group; schema bump. An `alpha_scale = "residual" | "absolute"` switch keeps the old numbers reachable.
- **On record:** PLAN 589 renamed `l2` to `ridge` and `eps_greedy` to `epsilon_greedy`; nothing found in PLAN.md, CHANGELOG.md or the records on the unit of `alpha`. Not a reopened decision.

<a id="tree-03"></a>
### TREE-03: The regression tree's observer radius `0.25` is an absolute feature unit; the builder's own text reports a sixfold error from it

- **Severity / Confidence:** High / high
- **Checked:** read (and the project's own measurement, quoted below)
- **Run on the built library:** Confirmed in part by verifier v5. On small-scale features the tree has 3 leaves and error 0.643 against 0.125 on the same data at unit scale. Full record: [runs record, TREE-03](REVIEW-2026-12-11-RUNS.md#run-tree-03).
- **Corrected by the run:** The finding's other half does not hold: it says a large feature spread overflows the observer's slots and hurts, but large features were slightly better on the library (0.116 to 0.120).
- **Severity after the run:** High for small features; the large-scale half is withdrawn.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/tree03_radius.py`: identical. Tail RMSE at the default radius 0.643 (3 leaves) with features in units of 1e-4 and 1e-2, 0.498 at 1e-1, 0.125 at 1, with 0 warnings; 0.125 at every unit when the radius is scaled; on both. `hoeffding_tree_regressor.rs` changed at `:1059-1085` only (how a prediction is read); `:146` (`radius: 0.25`) and `qo.rs:241-243` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `hoeffding_tree_regressor.rs:146` (`radius: 0.25`), `hoeffding_tree_regressor/qo.rs:242-243` (`(x / radius).floor()`), `amrules.rs:170`, SGT's root observers (`sgt.rs`, children adapt at `:385-390`, `:550`, `:754`); `python/rheon/_spec_tree.py:354, 408-416`.
- **What the code does:** Every candidate threshold of the FIMT-DD regressor is a boundary between buckets `floor(x / 0.25)`, at most `max_slots = 32` of them. A feature whose spread is far below 0.25 falls in one or two buckets and can never be split (or only at 0); one whose spread is far above 8 (32 x 0.25) overflows the slots, which fold into neighbours.
- **First principles:** A split threshold's useful resolution is a fraction of the feature's spread in that leaf. A constant in feature units cannot be right for both a return (1e-3) and a price (1e4), and the library's other models are equivariant to feature scale or say why not. The builder's docstring already states the cost: "suited to features of about unit spread ... on features uniform on ±0.02 the default ended at a tail error six times the noise's ... Set it to about a tenth of the features' spread, or scale the features." A documented default that silently returns a stump on unscaled data is the kind of setting the owner's request names.
- **Shows up when:** Any feature not of roughly unit spread, at defaults. No warning, no health field: the tree simply never splits on that feature.
- **Better answer:** Derive the radius from the data the leaf has already seen, per feature: `radius_f = c * sd_f` with `sd_f` the leaf's own running feature sd (a per-feature weighted mean and second moment at the leaf is 3 numbers), frozen at the leaf's first split attempt, with `c` from the slot budget (span of about ±4 sd over `max_slots` gives `c = 8 / max_slots = 0.25` at 32 slots, so unit-spread features keep today's value). SGT's `child_radius(std_prop)` is this rule already applied below the root; apply it at the root too, and let `radius=` stay as an absolute override. Until the first attempt, rows are buffered in a provisional fine grid or simply bucketed at the provisional radius and re-bucketed once (the buckets hold sums, so merging to a coarser radius is exact).
- **Cost:** Output-moving at defaults on any non-unit-spread feature (that is the point); unit-spread features move only slightly. State layout change (per-feature radius). Needs the three-step yardstick only for the re-bucketing cost, which is once per leaf.
- **On record:** The docstring documents the caveat; no PLAN/CHANGELOG decision found that weighs a data-driven radius and keeps the constant. `TREES-AND-ENSEMBLES-DESIGN.md` built SGT's adaptive child radius, which shows the owner accepts the mechanism.

<a id="tree-04"></a>
### TREE-04: The split-versus-null test uses the Hoeffding radius `1/sqrt(n)` where the null merit is `O(1/n)`; and Gini's range is taken as 1

- **Severity / Confidence:** Medium / high on the statistics, medium on the gain in accuracy
- **Checked:** reproduced (`scratch/trees/ht_null_gain.py`)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `hoeffding_tree_classifier.rs:1724-1732`, `:1744` unchanged; `hoeffding_tree_regressor.rs:357-425`, `:768` unchanged and unmoved.
- **Where:** `hoeffding_tree_classifier.rs:1724-1732` (range and `eps`), `:1744` (`best_m > eps`).
- **What the code does:** Against the null split the best merit must exceed `eps = R sqrt(ln(1/δ) / (2 n))`, with `R = log2(C)` for information gain, `R = 1` for Gini, `sqrt 2` for Hellinger.
- **First principles:** Two separate points.
  1. Against the null the question is "is this gain different from zero", a goodness-of-fit question. Under no association, `2 n ln2 * IG` is asymptotically chi-square with `C - 1` degrees of freedom per cut (the G-test), so the null gain is `O(1/n)`, not `O(1/sqrt n)`. The Hoeffding bound is also not valid for a merit as a statistic (information gain is not a mean of bounded per-row terms; this is Rutkowski et al.'s 2013 objection), so the code pays a `sqrt(n)` factor for a guarantee it does not have. The regressor already tests its null this way (two-sample t at `delta` over the cuts tried, `hoeffding_tree_regressor.rs:357-425, 768`). Script: the statistic `2 n ln2 * best merit` over 10 cuts on one noise feature has 99.9% quantile 9.2, 8.2, 8.7 at n = 400, 1,600, 6,400 (stable in n, under the Bonferroni chi-square bound 15.1), while `eps` as the same statistic is 79, 157, 315. Rows to accept a true gain at `delta = 1e-7` over 10 cuts:

     | true gain (bits) | G-test, 23.7 / n | Hoeffding, 2.84 / sqrt(n) |
     |---|---|---|
     | 0.05 | 474 | 3,224 |
     | 0.02 | 1,184 | 20,148 |
     | 0.01 | 2,369 | 80,590 |
     | 0.005 | 4,738 | 322,362 |

  2. The Gini merit is an impurity reduction, bounded by `1 - 1/C` (0.5 for two classes), so `R = 1` makes `eps` twice too large and the rows needed four times too many for binary Gini. `tau` is in merit units while `eps` scales with `R`, so the same `tau` means a different row count per criterion and class count.
- **Shows up when:** Weak-signal data (the financial case the library targets): a leaf holding a real 0.01-bit split waits 80,000 Kish rows instead of about 2,400. Today the wait is cut short at 3,224 rows by TREE-01's tie rule; fixing TREE-01 alone makes the tree far more conservative than the theory requires, so the two should be decided together.
- **Better answer:** `beats_null`: `2 n_kish ln2 * IG > chi2_{C-1}` quantile at `delta / (cuts scored)` (for Gini, the Pearson form `n * reduction / (impurity scale)` or simply the same G statistic computed from the same counts). Keep the Hoeffding difference test for ranking two features if river parity matters, with `R = 1 - 1/C` for Gini. The chi-square quantile is one call at attempt time (`special` already has `f_sf`).
- **Cost:** Output-moving; new goldens. No state change. The asymptotic chi-square needs a minimum expected count per branch; `min_branch_fraction` and `grace_period` already provide one.
- **On record:** No mention of McDiarmid, Rutkowski or a G-test in PLAN.md, CHANGELOG.md or the two design records (grep). PLAN 606 settled what `n` is under weights (Kish), not the form of the bound. Not a reopened decision.

<a id="tree-05"></a>
### TREE-05: Candidate thresholds are equally spaced between a feature's observed minimum and maximum

- **Severity / Confidence:** Medium / medium-high
- **Checked:** reproduced (`scratch/trees/ht_threshold_grid.py`), with one stated approximation
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `hoeffding_tree_classifier.rs:1524-1538` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **Where:** `hoeffding_tree_classifier.rs:1524-1538` (`lo + (hi - lo) / (n_splits + 1) * i`).
- **What the code does:** The 10 candidate cuts of a numeric feature sit at equal steps between the smallest and largest value any class's Gaussian observer has seen; a cut whose smaller branch holds under `min_branch_fraction = 0.01` of the weight is dropped.
- **First principles:** The cuts should sit where the data is. Min and max are the two least stable statistics of a sample and grow without bound with n for any unbounded law, so the grid drifts outward and its interior resolution falls as the leaf learns more. One outlier decides the grid for the leaf's whole life (leaves have no decay). The observers already hold a per-class mean, variance and weight: the cuts at the `i / (n_splits + 1)` quantiles of that Gaussian mixture cost no new state. `margbins` already defaults to quantile edges for the same reason.
- **Shows up when:** Heavy-tailed or outlier-bearing features. Script (n = 3,400, 300 runs; branch shares from the empirical distribution, where the code uses the observers' Gaussian CDF, so counts for the code can differ by a cut or so):

  | feature law | cuts passing `min_branch_fraction` (median of 10) | cuts between the 10% and 90% quantiles | runs with no usable cut |
  |---|---|---|---|
  | normal | 7 | 4 | 0% |
  | Student t(3) | 3 | 1 | 0% |
  | Student t(2) | 1 | 0 | 9% |
  | lognormal | 3 | 1 | 0% |
  | normal + one 50-sd outlier | 1 | 0 | - |
  | normal + one 1000-sd outlier | 0 | 0 | 100% |

  With one bad tick in a leaf the feature is unusable there for good, silently.
- **Better answer:** Cuts at the mixture quantiles of the class observers (bisection on the mixture CDF, 10 cuts x a few iterations at attempt time only), or as a cheaper step, equal spacing over `[mean - 3 sd, mean + 3 sd]` of the pooled observer clipped to the observed range.
- **Cost:** Output-moving under `merit_preprune = True`; river parity mode keeps the min/max grid. No state change.
- **On record:** `n_splits = 10` and the grid are river's `GaussianSplitter`; nothing found recording a decision to keep the min/max grid in the non-river mode.

<a id="tree-06"></a>
### TREE-06: HAT and ARF classifiers carry three rules that review 584 fixed in the plain classifier (core-only)

- **Severity / Confidence:** Medium / high
- **Checked:** read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read (core-only): `hat/classifier.rs:1216-1255`, `arf/classifier.rs:816-856` unchanged.
- **At `2e11f39` (extension of 2026-12-12, read):** Fixed in part. The bound's row count is now a Kish count under `merit_preprune` (`hat/classifier.rs:1326-1330`, `arf/classifier.rs:912-916`), though a bootstrap draw is still carried as a frequency (`hoeffding_tree_classifier.rs:692`). The other two rules are unchanged (`hat/classifier.rs:1301-1307`, `:1344-1349`; `arf/classifier.rs:887-894`, `:930-935`). Not run: no Python builder reaches this code. See [KISH-05](REVIEW-2026-12-11-EXTENSION.md#kish-05).
- **Where:** `hat/classifier.rs:1216` and `arf/classifier.rs:816-818` (`max_c / tot > max_share_to_split` sets `active = false` for good); `hat/classifier.rs:1249-1253` and `arf/classifier.rs:850-854` (Hellinger range `log2(classes)`, 1 for two classes); `hat/classifier.rs:1255` and `arf/classifier.rs:856` (`eps` from `tot`, the weight sum).
- **What the code does:** The two newer classifiers were written from the plain classifier's earlier form: a leaf whose majority share passes 0.99 once is deactivated permanently (the plain one now only skips the attempt: M20-3); the Hellinger range is `log2(C)` where the plain one uses `sqrt 2` (M20-11), so the bound is `sqrt 2` too tight for two classes; and the bound's `n` is the weight sum, not Kish's `W²/W2` (M20-7, PLAN 606), so weights of 100 count as 100 rows each (the design record's own "20/20 false splits under `w = 100`" case). No `w2` or Kish term exists anywhere in `hat/`, `arf/`, `sgt.rs` or `amrules.rs` (grep).
- **First principles:** Each of the three was already argued and accepted for the plain tree; the arguments do not depend on the wrapper. Under HAT's Poisson(1) and ARF's Poisson(6) resampling the weights are integer multiplicities of one row, which is exactly the case where the weight sum overstates the evidence (a row drawn 6 times is one observation: Kish n is the right count, and ARF's bound otherwise reads six times the rows it has).
- **Shows up when:** Any use of the core HAT/ARF classifiers; ARF at `lambda = 6` on every row.
- **Better answer:** Share one split-decision function between the three classifiers (the plain one's, after TREE-01), fed each leaf's `W` and `W2`.
- **Cost:** Core-only, so no released output moves; fixtures of the two kinds move.
- **On record:** M20-3, M20-7, M20-11 are recorded as fixed for `hoeffding_tree_classifier`; `TREES-AND-ENSEMBLES-DESIGN.md` §3 states the Kish design. Incomplete propagation, not a reopened decision.

<a id="tree-07"></a>
### TREE-07: `grace_period` counts raw weight while the bound counts Kish rows

- **Severity / Confidence:** Medium / high
- **Checked:** derived
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `hoeffding_tree_regressor.rs:58` and `:697` unchanged and unmoved; `hoeffding_tree_classifier.rs:2070-2072`, `sgt.rs:671`, `python/rheon/_spec_tree.py:101` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- **At `2e11f39` (extension of 2026-12-12, run):** Fixed in part. Under `merit_preprune=True`, the default, the first split of the classifier and of the regressor comes at row 200 with every weight 1, 0.001 or 1,000, where it came at row 200, never in 20,000 rows, and row 50. Under `merit_preprune=False` the schedule follows the weights' scale as before, and `sgt.rs:671` still holds `grace_period` against the raw `n` (by reading). The new schedule has findings of its own: [KISH-01](REVIEW-2026-12-11-EXTENSION.md#kish-01) and [KISH-03](REVIEW-2026-12-11-EXTENSION.md#kish-03).
- **Where:** `hoeffding_tree_classifier.rs:2070-2072` (`total() - last_split_attempt >= grace_period`); `hoeffding_tree_regressor.rs:697`; `sgt.rs:671`; documented at `hoeffding_tree_regressor.rs:58` ("`grace_period` reads weights as weight") and `_spec_tree.py:101`.
- **What the code does:** A leaf attempts a split each time its weight sum grows by `grace_period` (200). The bound inside the attempt uses Kish n, which is invariant to the weights' scale.
- **First principles:** PLAN 606's own conclusion is that "the scale of the weights is no evidence". The attempt schedule is part of when a split can happen, so it should be invariant too. With weights of mean 1e-3 (inverse-variance weights of a return series, or probabilities) a leaf needs 200,000 rows before its first attempt, although its Kish n passes the bound's requirement 60 times over; with weights of mean 1e3 an attempt runs on every row, which is O(features x cuts x classes) per row instead of once per 200. CLAUDE.md rule 8 asks one meaning of sample size across the library.
- **Shows up when:** Any weight column not of mean about 1.
- **Better answer:** Trigger on the growth of the leaf's Kish n since the last attempt (the leaf holds `W` and `W2`), which equals today's rule to the bit at unit weights.
- **Cost:** Output-moving only under non-unit weights. No state change in the classifier and regressor (both hold `w2`); SGT needs the `W2` sum.
- **On record:** Documented as a property, in the regressor header and the builder; PLAN 606 does not discuss the schedule. This reopens a documented behaviour, not a recorded decision with a reason.

<a id="tree-08"></a>
### TREE-08: Half-space trees: the score's scale is set by `height`, the guide's formula is not the code's, and `limits` default to (0, 1) although a learning window is already withheld

- **Severity / Confidence:** Medium / high (scale and doc), medium (better answer)
- **Checked:** reproduced (`scratch/trees/hst_scale.py`); doc mismatch read
- **Run on the built library:** Confirmed by verifier v5, all three parts. The score's range moves with `height`; the documented terminal-only formula is not the path-sum the code computes; and at the default `limits=(0, 1)` features multiplied by 100 give one distinct score for every row. Full record: [runs record, TREE-08](REVIEW-2026-12-11-RUNS.md#run-tree-08).
- **Corrected by the run:** One part is worse than filed: on z-scored features at the default `limits` the model scores outliers below ordinary rows (0.880 against 0.951), with no warning (see [RUN-09](#run-09)).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/tree08_hst.py`: identical. Median score of ordinary rows 0.1845 / 0.5456 / 0.7932 at height 4 / 8 / 12; features multiplied by 100 under the default limits: every score 0.0000, one distinct value, 0 warnings; on both. `hst.rs` unchanged.
- **Where:** `hst.rs:467-504`; `docs/models/bandits-anomalies.md:85-88`; `python/rheon/_spec_anomaly.py:142-147, 78-85`.
- **What the code does:** Per tree it sums `r_node * 2^depth` over every node on the path until a node holds under 10% of the reference mass, and divides by `n_trees * r_root * (2^(height+1) - 1)`, the value reached only if the whole reference window sat in the row's cell at every depth. `score = 1 - that`.
- **First principles:**
  1. `r_node * 2^depth / r_root` is a density ratio against uniform on the box, so the natural score is a function of that ratio alone. Dividing by `2^(height+1) - 1` instead makes the score of the same row on the same data depend on `height`. Script (10 trees, window 250, two features):

     | height | uniform data, ordinary row | clustered data (sd 0.03), ordinary row | outlier | gap |
     |---|---|---|---|---|
     | 4 | 0.770 | 0.198 | 0.941 | 0.743 |
     | 8 (default) | 0.979 | 0.392 | 0.992 | 0.600 |
     | 12 | 0.999 | 0.811 | 0.9996 | 0.189 |

     On uniform data an ordinary row scores 0.98 at the default and an empty-region row 0.99: any fixed threshold (0.5, 0.9) is meaningless, and a threshold tuned at one height is wrong at another. The same script shows the terminal density ratio separating cleanly at every height (about 2 for uniform rows, 128 to 600 for cluster rows, 0 for the outlier).
  2. The guide and the builder's docstring both give the terminal-node formula (`sum_t r[t, stop_node] * 2^depth(stop_node)`); the code adds every node on the path (river's form). A reader computing the documented formula gets a different number. The earlier review's THY-30 touched the HST cap wording, not this formula.
  3. `limits` default to `(0, 1)` per feature; the docstring says a feature outside its limits "falls on one side of every split" (all rows score alike). The first `window_rows` rows already emit no score, so the per-feature range is observable at no extra delay before any tree is needed.
- **Shows up when:** Defaults on any feature not already scaled to [0, 1] (silent constant score); any use of a fixed threshold; any comparison across `height`.
- **Better answer:** (a) Fix the two documents to the path-sum the code computes, or the code to the documented terminal form. (b) Emit a height-free score beside the river one: the mean over trees of `log2(r_stop * 2^depth / r_root)` (a log density ratio, 0 for uniform, negative for sparse cells) or its rank against the reference window's own scores (a p-value, which is what a threshold needs). (c) When `limits` is omitted, take each feature's range from the first window, drawing the trees at the first tumble; it costs 2k numbers and nothing in latency.
- **Cost:** (a) doc only. (b) one new output field, no state. (c) output-moving at defaults for features outside [0, 1] (today a constant), state layout change; trees drawn at the first tumble instead of at construction.
- **On record:** River bit-parity of the score is a stated property (`bandits-anomalies.md:99`); the `(0, 1)` default is documented. No decision found on learned limits. (b) and (c) keep parity reachable.

<a id="tree-09"></a>
### TREE-09: Aggregated Mondrian forest: at the default cap the partition is fixed by roughly the first 90 rows

- **Severity / Confidence:** Medium / medium (mechanism high, size of the loss not measured)
- **Checked:** derived (arithmetic from the cited constants; not simulated)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `amf.rs:59-67`, `amf/regressor.rs:185-197`, `:333` unchanged.
- **At `2e11f39` (extension of 2026-12-12, run):** Fixed in part. The forests' default cap is now 64 MiB (`amf.rs:80`). On this finding's stream, 5 features and 10 trees, a tree stops cutting at 23,302 leaves between rows 20,000 and 25,000, where it stopped at 91 leaves by row 100, and the tail RMSE goes from 0.8678 to 0.2923. With `max_state_bytes=262144` written it stops at 91 leaves on both builds, so the first-come rule itself is unchanged (`amf/regressor.rs:337`). For what a raise of the cap does to a forest that stood at it, see [AMF-01](REVIEW-2026-12-11-EXTENSION.md#amf-01).
- **Where:** `amf/regressor.rs:185-197` (`effective_max_nodes`), `:333` (`can_grow = nodes.len() + 2 <= max_nodes`), `amf.rs:59-67`, `clock_span.rs:46` (`DEFAULT_STATE_BYTES` = 262,144).
- **What the code does:** A node costs `64 + 16k` bytes. At the default cap with 10 trees and `k = 5` each tree may hold `(262144 - 272) / 10 / 144 = 181` nodes, about 91 leaves. A leaf has infinite lifetime, so every new distinct row that reaches a leaf splits it; the budget is spent after about 90 rows (fewer for larger `k`: 60 leaves at `k = 10`). From then on no tree cuts again; leaves keep learning their means and boxes extend.
- **First principles:** A Mondrian tree truncated at lifetime `lambda` is the tree with every split of time above `lambda` removed, and the minimax analysis of AMF (Mourtada, Gaiffas, Scornet) is for that object with `lambda` growing with n. A node budget is a lifetime budget: the principled truncation keeps the splits of *smallest time* (the coarsest structure over all data seen), not the splits that happened to arrive first. First-come truncation makes the partition a function of the stream's first 90 rows: a later regime in a different part of feature space lands in a handful of edge cells for the rest of the stream, and no later row can refine anything. The docstring states the behaviour ("a tree at its budget stops cutting and goes on learning in the nodes it has") but not that the budget is reached within the first hundred rows at defaults.
- **Shows up when:** Every default AMF run past about 100 rows; worst when the feature distribution moves after the start.
- **Better answer:** Keep the budget as a lifetime: when a new split's time is below the tree's largest split time, admit it and remove the largest-time split (its two leaves fold into the parent, which already holds their aggregated statistics and CTW weight, so nothing is lost but resolution). `prune_to` already implements folding for the load path. This also makes the result nearly independent of row order at fixed budget. Separately, state the row count at which the default budget fills in the builder text, and consider a per-node `[f32; k]` or shared-arena box (each node today holds two heap `Vec<f64>`, cloned on a split) to double the leaves per byte.
- **Cost:** Output-moving at defaults; per-row cost adds a max-heap of split times (O(log N) on a split). State layout unchanged if the heap is rebuilt on load.
- **On record:** The docstring's sentence above; the owner studied `step` units (the `step_scale` grid) but nothing found on which splits a budget keeps. Not a reopened decision.

<a id="tree-10"></a>
### TREE-10: Discounted LinUCB's width uses `A^-1` where the cited analysis needs `A^-1 Ã A^-1`

- **Severity / Confidence:** Low-Medium / medium
- **Checked:** derived
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `bandit.rs:8-28`, `:509-524` unchanged (the only changed file of that name is a saved-state fixture for tests).
- **Where:** `bandit.rs:8-28` (header: `A_a = ridge I + g_a D_a`), `:509-524`.
- **What the code does:** Under decay the width is `sqrt(z' A^-1 z)` with `A` the decayed Gram.
- **First principles:** With weights `w_i = gamma^(t-i)` the weighted least squares estimate has covariance `sigma² A^-1 Ã A^-1`, `Ã = sum w_i² z z'` (Russac, Vernade, Cappe 2019, which the header cites). In steady state `Ã ≈ A / 2` in the data part, so the code's width is about `sqrt 2` too wide: consistent over-exploration under every decayed bandit, on top of TREE-02. The rest of the library already separates `sum w` from `sum w²` (Kish).
- **Shows up when:** Any `half_life` on a bandit.
- **Better answer:** Carry the `w²` Gram (same shape as `D`) and form the sandwich, or scale the width by `sqrt(W2 / W)` of the arm as a one-number approximation that is exact for stationary contexts.
- **Cost:** Output-moving under decay; `k(k+1)/2` more numbers per arm for the exact form, 1 for the approximation.
- **On record:** None found.

<a id="tree-11"></a>
### TREE-11: Online boosting's vote weight has no finite-sample term, and mixes SAMME's vote with M1's bound and reweighting (core-only)

- **Severity / Confidence:** Low / medium
- **Checked:** derived
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read (core-only): `ensemble/boosting.rs` unchanged.
- **Where:** `ensemble/boosting.rs:26` (`MIN_VOTE_EPS = 1e-12`), `:327-348` (`ln((1 - eps)/eps) + ln(C - 1)`), `:69` (`error_bound: 0.5`), lambda update near `:704-769`.
- **What the code does:** A member's vote is the log odds of its running weighted error, floored at 1e-12, so a member that has seen one row and got it right votes with 27.6 nats, more than any number of seasoned members at 10% error (2.2 nats each). The vote adds SAMME's `ln(C - 1)`, but `error_bound` defaults to AdaBoost.M1's 0.5 (SAMME admits up to `1 - 1/C`) and the Poisson rate update is M1's `tot / (2 correct)`.
- **First principles:** The log odds of an estimated error should be shrunk by its sample size: `(wrong + 1/2) / (total + 1)` (Jeffreys, the prior the AMF classifier already uses) gives a one-row member 1.1 nats. And the three pieces should come from one algorithm: with SAMME's vote, a member is useful up to error `1 - 1/C`, and the factor 2 in the reweighting is the two-class value.
- **Shows up when:** The first rows of every boosted classifier, and after any member is reset; multiclass problems, where members between 0.5 and `1 - 1/C` error are discarded.
- **Better answer:** Jeffreys-smoothed error in the vote; `error_bound` default `1 - 1/C`; or drop the `ln(C - 1)` term and name the method M1.
- **Cost:** Core-only; fixtures move.
- **On record:** None found beyond `TREES-AND-ENSEMBLES-DESIGN.md`'s build note.

<a id="tree-12"></a>
### TREE-12: SGT's split test is described as one-sided but runs at a two-sided level, on the weight sum (core-only)

- **Severity / Confidence:** Low / high
- **Checked:** derived
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read (core-only): `sgt.rs:30`, `:693`, `:725` unchanged.
- **Where:** `sgt.rs:30` (header: "exact one-sided `F_{1, W - 1}` survival probability"), `:693`, `:725` (`f_sf(f_stat, 1.0, total_w - 1.0)`).
- **What the code does:** Tests the mean loss reduction against zero with `F = W mean² / var` on `(1, W - 1)` degrees of freedom and compares its survival probability with `delta`.
- **First principles:** `F(1, nu)` is the square of a t statistic, so its survival probability is the two-sided t p-value; with the sign check on the mean, the realised one-sided level is `delta / 2`. Harmless in direction (conservative by a factor of 2) but the header states the wrong level. `W` is the raw weight sum, so the degrees of freedom and the statistic are not weight-scale invariant (the plain trees' Kish argument applies; see TREE-06, TREE-07).
- **Shows up when:** Non-unit weights (material); the level (cosmetic).
- **Better answer:** Kish n in place of `W`; say "two-sided p, one-sided level `delta/2`" or compare with `2 delta`.
- **Cost:** Core-only.
- **On record:** None found.

<a id="tree-13"></a>
### TREE-13: Per-row heap allocations in HAT and the bagging step (core-only)

- **Severity / Confidence:** Low / high
- **Checked:** read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read (core-only): `hat/classifier.rs`, `ensemble/bagging.rs` unchanged.
- **Where:** `hat/classifier.rs:1306` (`let mut probs = vec![0.0; nc];` on every leaf visit of every learned row, again at `:948-949`); `ensemble/bagging.rs:1184` (`oos_preds = Vec::new()`), `:1208` (`y_clean = Vec::with_capacity(nt)`), `:1231` (`scratch = Step::default()`), the same pattern at `:561`, `:594`.
- **What the code does:** Allocates and frees small vectors on every row in the two hot paths.
- **First principles:** The project's performance rule is one pass with bounded state and no per-row allocation where a scratch buffer on the model serves.
- **Shows up when:** Every row of these kinds; most visible at few features, where the allocation is a large share of the row.
- **Better answer:** Scratch buffers on the model (not serialized), as elsewhere.
- **Cost:** Bit-identical; no output moves.
- **On record:** None.

<a id="area-win"></a>
## Window operations, formulas, merges, refresh, bars, runner and CLI (WIN)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/windows/`.*

<a id="win-01"></a>
### WIN-01: `ewm_quantile` is accurate relative to zero, so a quantile of a level (a price, a yield, an index) is quantised in steps many times the data's spread

- Severity: High      Confidence: high
- Checked: reproduced (`scratch/windows/q_location.py`)
- **Run on the built library:** Confirmed by verifier v5: the median of a price near 100 with standard deviation 0.05 reads 99.4975 or 100.4975, ten standard deviations from the truth. Centring first, `c + ewm_quantile(x - c)`, is off by 0.004 standard deviations. Full record: [runs record, WIN-01](REVIEW-2026-12-11-RUNS.md#run-win-01).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/win01_quantile.py`, `win_lab_confirm_asleft.py`: identical. Price 100 with sd 0.05: largest error 8.522 / 10.050 / 8.425 sd at q = 0.05 / 0.50 / 0.95; index 10,000 with sd 5: 11.270 sd; on both. `window_quantile.rs`, `ops.py` unchanged.
- Where: `crates/rheon-polars/src/window_quantile.rs:4-12, 56-86` (values keyed by the bucket of `|x|`, sign kept);
  `crates/rheon-core/src/stats.rs:26-28, 394-456` (64 buckets per octave of `|x|`, no offset);
  `python/rheon/polars/ops.py:990` ("Use it for a level that one wild row does not move, such as a median"), `:1125-1128`
  ("within tanh(1/128), 0.78%, of the exact quantile, relatively, at any scale and either sign"); `docs/WINDOWS.md:229-235`.
  The same sketch (`QSide`) serves `ewm_profile(stat="quantile")` (`windows/profile.rs:500-514`).
- What the code does: every value is replaced by the representative of its logarithmic bucket, 64 buckets per power of two of
  `|x|`. The bucket width at a value `x` is therefore about `|x|/64` to `|x|/128` (1.1% to 0.78% of `|x|`), whatever the
  spread of the data. The stated bound (0.78% of the exact quantile) is true.
- First principles: a quantile is translation-equivariant: `Q_p(x + c) = Q_p(x) + c`. The useful accuracy of a quantile
  estimate is measured against the spread of the distribution (its error in units of the data's standard deviation or
  interquartile range), because that decides whether two quantiles, or a quantile and a value, can be told apart. A
  log-bucket sketch is scale-equivariant but not translation-equivariant: it resolves a distribution only when the
  distribution's spread is large against 0.78% of its distance from zero. That holds for returns, residuals and `|r|` (the
  docstring's MAD recipe at `ops.py:1130-1137`, and `huber`'s scale), where the values straddle or approach zero. It fails
  for any level whose coefficient of variation is below about 1%, which is the usual case for a price over minutes or
  hours.
- Shows up when: reproduced with the same bucket index and representative as the library and numpy's `inverted_cdf` read
  (the re-implementation matches the exact quantiles to 0.008 sd on mean-0 data, which is the stated bound):

  | series (5,000 values) | bucket width at the level | exact q05 / q50 / q95 | sketch q05 / q50 / q95 | error | distinct buckets used |
  |---|---|---|---|---|---|
  | mean 0, sd 1 | 0.016 sd | -1.641 / -0.030 / 1.633 | -1.648 / -0.030 / 1.633 | <= 0.008 sd | 879 |
  | price 100, sd 0.05 | 1.0 = 20 sd | 99.917 / 100.001 / 100.081 | 99.497 / 100.498 / 100.498 | 8 to 10 sd | 2 |
  | price 100, sd 1 | 1.0 = 1 sd | 98.338 / 100.002 / 101.697 | 98.497 / 100.498 / 101.498 | 0.16 to 0.5 sd | 8 |
  | index 10,000, sd 5 | 128 = 25.6 sd | 9991.98 / 9999.90 / 10008.00 | 10047.59 / 10047.59 / 10047.59 | 8 to 11 sd | 2 |
  | yield 4.25, sd 0.02 | 0.0625 = 3.1 sd | 4.2165 / 4.2498 / 4.2826 | 4.2185 / 4.2185 / 4.2810 | up to 1.6 sd | 4 |

  So `ewm_quantile("mid", quantile=0.5, half_life="30m")` on a mid near 100 returns 99.497 or 100.498 and nothing between; an
  interquartile range, a band `q95 - q05`, or `mid - median(mid)` is a step function of the level. The docstring recommends
  the operator for exactly this ("a level that one wild row does not move, such as a median"), and nothing warns that the
  0.78% is of the value's distance from zero.
- Better answer: bucket `x - c` and add `c` back on the read, with `c` a per-group, per-stretch anchor that never changes while
  the sketch lives (for example the stretch's first value; cleared with the sketch on a reset, session change or restart).
  The quantile is then within 0.78% of its distance from `c`, which for a level is a small multiple of the spread. The same
  script with `c` the stream's first value brings the price-100, sd-0.05 case from 8-10 sd to at most 0.008 sd. A fixed
  anchor keeps everything the present design depends on: buckets still merge, eviction still needs no subtraction, the
  state grows by one double, and chunk invariance holds because the anchor is state, not a function of the chunk. Since it
  moves output it would be an option (`center=` taking a number, or `"first"`), or a new default under the project's
  three-step yardstick. At the least, the docstrings and `docs/WINDOWS.md:229` should say that the 0.78% is of the value's
  magnitude, that a level far from zero is quantised in steps of about 1% of the level, and give the recipe
  `c + rp.ops.ewm_quantile(pl.col("x") - c, ...)` for a known `c`, or point to the exact `rolling_quantile` where a
  bounded window will do.
- Cost: one double of state per sketch and one subtraction and one addition per row; a saved-state field (schema bump); the
  window digest and fixtures for quantile cases if the default changes. A drifting level far from its anchor degrades
  smoothly back toward today's accuracy (never below it while `|x - c| <= |x|`).
- On record: not found. `docs/records/DDSKETCH-DESIGN.md:20` records the mapping as the `ddsketch` package's "(no offset)",
  which is about matching that package bit for bit, not about location. `stats.rs:128-181` has a multiplicative (scale)
  anchor only. No entry in `PLAN.md`, `ENHANCEMENTS.md` or the 2026-11-23 outcomes discusses location or shift
  invariance of the quantile operators. Not one of the 77 findings of 2026-12-05.

<a id="win-02"></a>
### WIN-02: the documented z-score recipe includes each row in its own mean and spread, so its size is capped and it collapses for a row that arrives after a pause

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/windows/zscore_self.py`) and derived; the `closed="left"` semantics read from
  `crates/rheon-polars/src/windows.rs:99-151` and `windows/read.rs:71-171` (under `"left"` the read is made before the row
  joins, as task 429's record in `docs/records/PLAN.md:1695` also states); not run
- **Run on the built library:** Confirmed by verifier v5 at the guide's own settings (`half_life="30m"`, `gap_cap="5m"`): a row ten standard deviations out that arrives after a 299-second pause reads 2.72, under a cap of 2.86. `closed="left"` gives the exact value. Full record: [runs record, WIN-02](REVIEW-2026-12-11-RUNS.md#run-win-02).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/win02_zscore.py` (and the WIN-02 block of `win_lab_confirm_asleft.py`): identical. A 10-sigma row reads 5.45 after a 60 s pause and 2.72 after 299 s under the documented recipe, 10.00 with `closed='left'`; on both. `ops.py`, `windows.rs` unchanged.
- Where: `python/rheon/polars/ops.py:266-283` (module guide: "`(x - ewm_mean(x)) / ewm_std(x)` is the feature's z-score",
  with the code `z_mid = (pl.col("mid") - rp.ops.ewm_mean("mid", **spread)) / rp.ops.ewm_std("mid", **spread)` at the default
  `closed="right"`); `ops.py:2064-2066` and the example at `:2160-2175`; `docs/how-to/scale-a-feature-by-its-spread.md:17, 28`;
  `docs/VALIDATION.md:38, 123` (section 6 is run with this form).
- What the code does: at the default `closed="right"` the row's value is in the mean and in the variance it is compared
  with. Under the held-interval weights the row's share of the window's mass is `a = 1 - 2^(-dt/half_life)`, `dt` the gap
  since the previous stamp.
- First principles: write `d = x - m` for the row's deviation from the mean of the rows before it, and `s²` for their
  variance. Then `x - mean_in = (1 - a) d` and the (biased) variance with the row in is `(1 - a) s² + a (1 - a) d²`, so

  `z_in = sqrt(1 - a) z_out / sqrt(1 + a z_out²)`, which is at most `sqrt((1 - a)/a)` however large `z_out` is.

  (The unbiased form multiplies by a further factor below 1.) A standardised feature is meant to say how unusual the row is
  against what was known before it; the self-inclusive form is a monotone but saturating transform of that, and the
  saturation depends on the gap before the row, which is not a property of the value. The owner's own rule 2 (a row's
  prediction never reads the row) is the same principle applied to models, and the profile guide already applies it to a
  deviation (`docs/WINDOWS.md:344-362` uses `closed="left"` for `x - profile`; `ops.py:1140-1142` says so for a scale used as
  a weight).
- Shows up when: reproduced on N(0,1) data with one row placed `z_true` prior sigmas out (unbiased `ewm_std`, as the default):

  | half-life (rows, unit steps) | cap | z_true = 3 | 5 | 10 | 30 |
  |---|---|---|---|---|---|
  | 10 | 3.73 | 2.27 | 2.92 | 3.43 | 3.64 |
  | 30 | 6.54 | 2.70 | 3.93 | 5.43 | 6.35 |
  | 100 | 11.99 | 2.90 | 4.60 | 7.66 | 11.11 |
  | 500 | 26.85 | 2.98 | 4.91 | 9.36 | 19.97 |

  On an irregular clock (half-life 100), a 10-sigma row arriving after a pause of `g` half-lives reads: `g = 0.1`: 3.47;
  `g = 0.5`: 1.46; `g = 1`: 0.86; `g = 2`: 0.38; `g = 5`: 0.04. The `closed="left"` form reads 10.00 in every case. So on
  tick data the recipe says least exactly where a move follows a quiet spell (the open after a gap inside `gap_cap`, a
  thinly traded name), and with two rows it is `±(1 - a) sqrt(2)` whatever the data (the docstring's own example prints
  0.7071 for its second row). At the half-life of 500 rows that `docs/VALIDATION.md` section 6 uses, the effect is small
  (2% at 5 sigma, 6% at 10), so that section's conclusion is not in doubt.
- Better answer: write the recipe with `closed="left"` on both operators in the four places above, with one sentence on
  why (the row is compared with the rows before it, as a model's prediction is), and keep the present form as the
  alternative for a user who wants the bounded transform. No code changes; the operators already do it. If the owner
  prefers one call, a `zscore`-style operator that reads the mean and spread before the row joins would share the pass.
- Cost: documentation and the recipe's test; `docs/VALIDATION.md` section 6 regenerated if its recipe is changed (the
  numbers will move slightly).
- On record: not found. Task 212 (`docs/records/PLAN-ARCHIVE-3.md:1942-1962`) introduced the recipe and `ewm_std` and does
  not discuss whether the row belongs in its own scale. Not one of the 77 findings of 2026-12-05.

<a id="win-03"></a>
### WIN-03: looking back, `ewm_mean` gives a row's value the time before its stamp; for a value that stands until the next row (a quote, a position, a state) that is not the path's time average, and it disagrees with the library's own forward operator

- Severity: Medium      Confidence: medium (the convention is a recorded decision; what is new is the measured size and the
  mismatch with the forward operator and with the guide's wording)
- Checked: reproduced (`scratch/windows/held_convention.py`)
- **Run on the built library:** Confirmed by verifier v5: on a held value the backward default reads 100.977 where the path's time average is 100.017. The recipe `ewm_mean(x - increment(x))` runs and equals the path average to 3e-10, which closes the lead the reviewer left open. Full record: [runs record, WIN-03](REVIEW-2026-12-11-RUNS.md#run-win-03).
- **Corrected by the run:** One number: the forward operator at its defaults reads 100.023, not 100.012 (100.012 is `closed="left"`). The forward default leaves out the row's own standing value (see [RUN-08](#run-08)).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/win03_held.py`: identical. Flickering quote: `ewm_mean` 100.977 where the path's decayed average is 100.023; silent 55 s then a tick: 100.4703 against 100.0000; on both.
- Where: `crates/rheon-polars/src/windows.rs:14-22` (backward: value `i` held over `(t_{i-1}, t_i]`; forward: value `j` held
  over `[t_j, t_{j+1})`); `python/rheon/polars/ops.py:51, 59, 614-624`; `docs/WINDOWS.md:6` ("the past minute's time-weighted
  mid-price"), `:18`, `:46` ("weights each value by the time it held").
- What the code does: the backward mean is Polars' `ewm_mean_by` recursion `y_i = y_{i-1} + a_i (x_i - y_{i-1})`,
  `a_i = 1 - 2^(-(t_i - t_{i-1})/h)`: the new value is weighed by the gap that ended when it arrived. The forward mean
  (`reverse=True`) weighs each value by the gap that follows it.
- First principles: there are two different quantities. (1) For a column that is a sample of a moving level, the recursion
  is a filter whose gain grows with the gap, which is reasonable. (2) For a column that is a state holding its value until
  the next row, the time average of the path over the past is `T_i = T_{i-1} + a_i (x_{i-1} - T_{i-1})`: over
  `(t_{i-1}, t_i]` the value that stood was `x_{i-1}`, and `x_i` has stood for no time yet. The guide describes the backward
  operator in the words of (2) ("time-weighted mid-price", "the time it held"), the forward operator computes (2) exactly,
  and the backward operator computes (1). The two are mirror images in the algebra but not the same path in real time, so
  a pair such as "the next minute's mean less the past minute's mean" compares two different step functions built from
  one column.
- Shows up when: reproduced.
  - A quote at 100 for 59 s of every minute and at 101 for the last second (two ticks a minute), half-life 60 s, read at the
    tick back to 100: the path's time average is 100.017; the backward `ewm_mean` as built reads 100.977 (and 100.988 with
    `closed="left"`); the decayed time average of the path looking back is 100.023; the forward operator reads 100.012. The
    past and the future of this path are identical, and forward less backward reads -0.97.
  - A mid at 100, silent for 55 s, then one tick to 101 (half-life 60 s): the backward mean reads 100.470 at that tick; the
    path's time average is 100.000.
  - A Brownian mid ticking at Poisson times, `x - ewm_mean(x)` against `x - T`:

    | ticks per half-life | rms(y - T) / rms(x - T) | regression slope of (x - y) on (x - T) |
    |---|---|---|
    | 100 | 0.017 | 0.987 |
    | 20 | 0.078 | 0.935 |
    | 5 | 0.264 | 0.772 |
    | 1 | 0.693 | 0.347 |
    | 0.3 | 0.922 | 0.091 |

    With many ticks per half-life the two agree; with few, the deviation of a tick from "its" mean is mostly removed by the
    tick's own weight (this is WIN-02's mechanism seen from the path's side).
- Better answer: keep the default (it is Polars' and held to that oracle) and add the other quantity under a name: a
  `hold="previous"` option on the backward `ewm_mean`, `ewm_var` and `ewm_std` (value `i-1` weighed over `(t_{i-1}, t_i]`),
  whose oracle is the definition integrated, as `ewm_rate`'s is, and which equals the forward operator under time reversal
  of the path. Until then, state in `docs/WINDOWS.md` and the `ewm_mean` Notes which of the two the backward operator is,
  drop "time-weighted mid-price" as its description for tick data, and give the recipe for the path average. A candidate
  recipe is `rp.ops.ewm_mean(pl.col("x") - rp.ops.increment("x"), ...)` (the previous row's value, weighed by the gap ending at
  this row; `increment` is allowed inside an operator's input, `ops.py:479`); it has not been run against the built library
  (see Leads).
- Cost: an option and one more held value per operator where it is used; documentation; no change to any existing output.
- On record: the convention is a recorded decision: `docs/records/PLAN-ARCHIVE-2.md:2365` defines `ewm_mean` as Polars'
  `ewm_mean_by` and holds it to that oracle. This finding reopens it only to the extent of asking for the second form and
  for the documentation to say which is which; the evidence that is new is the forward/backward disagreement on a periodic
  path (-0.97 on a 1-point flicker) and the slope table. No discussion of previous-tick weighting or TWAP was found in
  `PLAN.md`, `ENHANCEMENTS.md` or the windows guide.

<a id="area-py"></a>
## Python statistics and toolkits: forecast evaluation, `gram`, `corr`, `sim` (PY)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/python/`.*

<a id="py-01"></a>
### PY-01: `giacomini_white(horizon=h)` keeps `lags=0`, and at that default it rejects a true null on about half the streams at `h = 5` and five in six at `h = 20`

- Severity: High      Confidence: high
- Checked: reproduced (`scratch/python/gw_size.py`)
- **Run on the built library:** Confirmed by verifier v5: at 500 rows the default rejects a true null on 50.9% of streams at horizon 5 and 85.8% at horizon 20. `lags=2h` brings that to 5.5 to 8.5%. Full record: [runs record, PY-01](REVIEW-2026-12-11-RUNS.md#run-py-01).
- **Corrected by the run:** Two points. The finding's table shows "0.0" for `lags=6h` at 500 rows and horizon 20; the library withholds the statistic there (null), it does not return 0. And the proposed default of `2*horizon` brings the rate to about 8%, not 5%. A `6h` bandwidth is withheld whenever the sample is at most `24h + 4` rows (see [RUN-07](#run-07)).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/py01_gw.py`: identical. Rejections of a true null at the default `lags=0`: 50.9% (n = 500, h = 5), 85.8% (n = 500, h = 20), 49.1% and 84.8% at n = 2000; on both. `eval.py`, `_eval_compare.py` unchanged. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [FAC](REVIEW-2026-12-11-UPDATE.md#bears-fac).
- Where: `python/rheon/polars/_eval_compare.py:561-563` (defaults `lags=0`, `instrument_lags=1`,
  `horizon=1`), `:594-609` (the two keywords' text), `:819` (`chi2_sf(stat, q)`);
  `crates/rheon-core/src/gw_metrics.rs:297-347`; `docs/how-to/compare-two-models.md:236`.
- What the code does: `horizon` moves the instruments back to `d_{t-h}` so that they are known
  when the row is forecast. The variance `Ω` of `Z_t = h_t d_t` is a Bartlett sum over `lags`
  autocovariances, and `lags` stays at 0 whatever `horizon` is. The `lags` text says only "It
  widens the variance and does nothing for the instruments' mean."
- First principles: under the null of an `h`-step comparison `Z_t` is a martingale difference
  only at lags of `h` or more; its first `h - 1` autocovariances are not zero (rows fewer than
  `h` apart share shocks). With `lags=0` the statistic divides by the lag-0 variance alone, which
  is too small by about the factor `1 + 2 Σ ρ_l`. So a call that states `horizon=5` and leaves
  the rest alone is a test of the wrong size by construction. The function is given the one
  number it needs to avoid this and does not use it.
- Shows up when: any `horizon > 1` call without `lags`. Rejection at a nominal 5% of an exact
  null (`d` an MA(`h-1`), instruments `(1, d_{t-h})`, unweighted; 4,000 streams at `n = 500`,
  2,000 at `n = 2000`):

  | n | h | `lags=0` (default) | `h-1` | `2h` | `6h` |
  |---|---|---|---|---|---|
  | 500 | 1 | 5.0 | 5.2 | 4.6 | 4.5 |
  | 500 | 5 | **49.8** | 12.2 | 7.8 | 4.9 |
  | 500 | 20 | **85.5** | 12.7 | 6.5 | 0.0 |
  | 2000 | 5 | **48.4** | 13.0 | 8.0 | 6.1 |
  | 2000 | 20 | **83.3** | 12.0 | 8.0 | 6.5 |

  More rows do not help: the error is a bias, not noise.
- Better answer: make `lags` default to `None` and resolve it from `horizon`: 0 at `horizon=1`
  (today's behaviour) and `2 * horizon` above it, which is the guide's own advice. Refuse, or at
  least warn on, an explicit `lags < horizon - 1`, where the variance provably leaves out
  autocovariances that are not zero under the null. Do not go far above `2h` here: `Ω` is
  uncentred, so at large `lags` the statistic is bounded near `n / (lags + 1)` and the test
  stops rejecting anything (the 0.0 at `n = 500, lags = 120`; the cause is my reading, the 0.0 is
  measured). Giacomini and White's own estimator is the truncated kernel at `h - 1` lags, exact
  under this null; I did not test it (it can fail to be positive definite).
- Cost: one resolved default and one message; the ring is already sized from `lags` and
  `horizon`. Results change for callers who pass `horizon > 1` and no `lags`, which is the point.
- On record: `PLAN.md` task 642 fixed the weights' decay and the gates in this function
  (THY-24, IMP-16 of 2026-12-05); nothing there or in `CHANGELOG.md` ties `lags` to `horizon`.
  The `horizon` text records the same failure for the instruments ("rejected an exact null on
  every stream of 500 rows at h = 5") and fixes that half only. The how-to table says "use
  roughly 2 h", as advice.

<a id="py-02"></a>
### PY-02: the HAC statistics of `diebold_mariano`, `clark_west` and `giacomini_white` are read against `N(0,1)` / `χ²(q)`; fixed-b critical values and a wider bandwidth hold the level the docstring says cannot be held

- Severity: High      Confidence: high (the measurements); medium (the exact p-value recipe)
- Checked: reproduced (`scratch/python/dm_size.py`, `dm_size2.py`); the
  truncation bias is derived
- **Run on the built library:** Confirmed by verifier v5 for Diebold-Mariano. The Kiefer-Vogelsang polynomial the finding quotes is right for bandwidth ratios 0.02 to 1. At `lags=2h` the normal reading rejects a true null on 7.0 to 15.1% of streams, the fixed-b reading on 5.2 to 8.3%. Clark-West and Giacomini-White under fixed-b, and the decayed statistics, were not simulated. Full record: [runs record, PY-02](REVIEW-2026-12-11-RUNS.md#run-py-02).
- **Corrected by the run:** The `6h` cells at 250 rows and horizon 20 cannot be had: the library's gate needs more than `24h + 4` rows, so the advice has to read `min(6h, n/4 - 1)`. And fixed-b does not reach 5% everywhere.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/py02_dm.py` (`250`, `500`, `2000`): identical. Library at bandwidth 2h read against the normal: 9.5 / 15.1 / 12.7% (n = 250), 11.0% (n = 500, h = 20), 7.0 / 8.5% (n = 2000); the fixed-b columns 5.9 to 8.3%; on both. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [FAC](REVIEW-2026-12-11-UPDATE.md#bears-fac).
- Where: `python/rheon/polars/eval.py:4360-4404` (`_hac_test`), `:5098-5100` (defaults),
  `:5146-5170` (the `lags` advice), `:5181-5196`, `:5644-5646` (Clark-West's normal p-value);
  `_eval_compare.py:256-319` (`apply_hln_and_pvalue`, `df_t = n - 1` at `:300`), `:819`.
- What the code does: `dm = mean * n / sqrt(S)` with Bartlett weights `1 - l/(L+1)`, read against
  the normal law by default, or against `t(n - 1)` under `reference="t"`. The advice for an
  `h`-row target is `lags = 2h`. The docstring measures the result and concludes: "On short keys
  no number of lags holds 5%."
- First principles: two separate errors remain at `lags = 2h`.
  1. *Reference law.* A Bartlett variance over `L` lags is itself random with about
     `1.5 n / (L + 1)` degrees of freedom and is biased down by the demeaning. The normal law
     ignores both; `t(n - 1)` ignores both too, since `n - 1` is the degrees of freedom of a
     variance with no lags. Kiefer and Vogelsang's fixed-b limit keeps `b = (L + 1)/n` fixed and
     gives the law of this exact statistic; its two-sided 5% point for Bartlett is about
     `1.96 + 2.9694 b + 0.4160 b² - 0.5324 b³` (their Table 1, quoted from memory; the
     simulations below agree with it where the second error is absent).
  2. *Truncation bias.* For a differential with the overlap's triangular autocorrelation,
     `E[S] / truth = 1 - (h² - 1) / (3h (2h + 1))` at `L = 2h`, which tends to `5/6`. The level is
     then `2 Φ(-1.96 sqrt(5/6)) = 7.4%` at every `n` (7.0% at `h = 5`). Only a bandwidth that
     grows relative to `h` removes it, and only fixed-b makes a large bandwidth safe to read.
- Shows up when: every `lags > 0` call. Rejection at a nominal 5%, two-sided, 20,000 streams a
  cell (Monte-Carlo error 0.15 points); `ma` is an MA(`h-1`) differential, `sq` a squared-error
  differential of two `h`-step forecasts:

  | n | case | coded, `2h`, normal | `2h`, fixed-b | `max(2h, ⌈1.3√n⌉)`, fixed-b | `6h`, fixed-b |
  |---|---|---|---|---|---|
  | 250 | ma h=5 | 8.8 | 7.1 | 5.8 | 5.6 |
  | 250 | ma h=20 | 15.1 | 8.0 | 8.0 | 7.2 |
  | 250 | sq h=20 | 12.8 | 5.7 | 5.7 | 5.7 |
  | 500 | ma h=20 | 10.4 | 7.2 | 7.2 | 5.8 |
  | 2000 | ma h=5 | 7.3 | 7.0 | 5.3 | 5.7 |
  | 2000 | ma h=20 | 8.2 | 7.3 | 6.4 | 5.6 |

  `reference="t"` is indistinguishable from the normal at any `lags > 0` (`dm_size.py`: 15.3 and
  15.1 at `n = 250, h = 20, L = 40`; 8.8 and 8.7 at `h = 5`). `harvey_correction` with `t(n-1)`
  sits between (9.5 and 7.4 in those two cells). A `t` law at `1.5 n/(L+1)` degrees of freedom
  is better than both and worse than fixed-b (10.7 and 7.7).
- Better answer: (a) add `reference="fixed-b"` and make it the default whenever `lags > 0`: the
  statistic is unchanged, only the critical value and p-value move, from a small table in
  `b` (Kiefer-Vogelsang give the 90, 95, 97.5 and 99% polynomials; p-values by interpolation, or
  tabulate the limit law once). (b) Change the advice from `2h` to about `6h`, or to Lazarus,
  Lewis, Stock and Watson's `1.3 sqrt(n)` where it is larger. (c) For `clark_west` the same
  one-sided reading; for `giacomini_white` the `F`-type fixed-b reading. (d) With (a) in place a
  default of `lags=None` meaning `⌈1.3 sqrt(n)⌉` becomes defensible, which would also remove the
  documented 28% to 32% false rejections at `lags=0` for callers who never read the option.
- Cost: (a) and (b) are a table, a branch in `apply_hln_and_pvalue` and documentation; no extra
  state or pass. (d) is larger: the lazy and chunked paths size their ring from `lags` before
  the rows are counted, so a per-key bandwidth needs the count first or a bound. The per-row
  decayed statistics (`half_life`) need `b` from the Kish count; I did not simulate those.
- On record: the over-rejection is measured and documented at `eval.py:5158-5170` and
  `:5181-5196`; `PLAN.md` task 521 is the forecast-comparison work. Nothing in `PLAN.md`,
  `CHANGELOG.md` or the guides mentions fixed-b, Kiefer-Vogelsang or a bandwidth rule in `n`.
  This is new evidence against the recorded conclusion that no setting holds 5%: 5.6% to 7.2%
  against 7.3% to 15.1% in the table above.

<a id="py-03"></a>
### PY-03: `metrics`, `from_sums` and `compare_specs` report `ic`, `r2` and `hit_rate` with a row count and no standard error; with a forward target and a persistent prediction the count overstates the evidence by 1.5 to 3.8 times

- Severity: Medium      Confidence: medium (it is a missing output, not a wrong one)
- Checked: reproduced (`scratch/python/ic_se.py`) for the size of the effect
- **Run on the built library:** Confirmed by verifier v5: with a forward target and a persistent prediction, the standard deviation of `ic` times root n is 1.46 to 3.76 where independence gives 1, and no output column says so. Full record: [runs record, PY-03](REVIEW-2026-12-11-RUNS.md#run-py-03).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/py03_ic.py`: identical. sd(ic) x sqrt(n) = 0.98 / 1.46 / 2.10 / 1.66 / 3.76 over the five cases; no standard-error column in `metrics`; on both.
- Where: `python/rheon/polars/eval.py:4240-4275` (`_scores`), `:844-1062`, `:2016-2140`.
- What the code does: one pooled Pearson `ic`, `r2 = 1 - sse / m2_y`, `hit_rate`, and `n`. The
  only uncertainty a reader can form from the output is `1/sqrt(n)`.
- First principles: under no relation, `n var(ic) = Σ_l ρ_pred(l) ρ_y(l)` (Bartlett's formula).
  It equals 1 only when one of the two series is white. A target summed over the next `h` rows
  has `ρ_y(l) = 1 - |l|/h`, and predictions from slow features are persistent, so the sum is
  well above 1 in exactly the use the library is built for.
- Shows up when: forward targets with any persistent prediction. Spread of `ic` under no
  relation against `1/sqrt(n)`, and the share of streams with `|ic| > 1.96/sqrt(n)` (4,000
  streams, `n = 2000`; `n = 10000` gives the same ratios):

  | h | AR(1) of prediction | sd(ic) · sqrt(n) | share beyond 1.96/sqrt(n) |
  |---|---|---|---|
  | 1 | any | 1.0 | 5% |
  | 5 | 0.5 | 1.48 | 17.5% |
  | 5 | 0.95 | 2.15 | 36.8% |
  | 20 | 0.5 | 1.67 | 24.8% |
  | 20 | 0.95 | 3.76 | 60.4% |

  The formula's values match the simulated ones to two digits (`ic_se.py`, last column).
- Better answer: emit `ic_se` (and a `t`) from a HAC variance of the product
  `(pred - mean)(y - mean)`, with a `lags=` keyword read as in PY-02. It is the same machinery
  `_hac_query` already runs for a loss differential, applied to one more series. At the least,
  say in `metrics` and `compare_specs` that `n` is not the effective count for a forward target
  and point to `diebold_mariano` against a zero forecast.
- Cost: `ic_se` needs the lagged products, so it is a second pass like `_hac_query`, not a field
  of the ten-number `sums`; behind a keyword it costs nothing when unused.
- On record: nothing found on standard errors for `ic` or `r2`. `compare_specs` points the
  reader to the tests for a pair of specs (`eval.py:2105-2120`); nothing does so for one spec
  against no skill. `grid_search` documents the winner's optimism and scores an honest "choice"
  row, which I found sound.

<a id="py-04"></a>
### PY-04: `interval_metrics`' `ssc` is a minimum over bins, so an exactly calibrated 90% interval reads 0.82 at the defaults, with nothing to compare it with

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/python/misc_checks.py`, section c; exact
  binomial, no simulation)
- **Run on the built library:** Confirmed by verifier v5: `ssc` reads 0.8203 at 30 rows a bin for an exact 90% interval, and the proposed `ssc_expected` matches it. Full record: [runs record, PY-04](REVIEW-2026-12-11-RUNS.md#run-py-04).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/py04_ssc.py`: identical. Exactly calibrated 90% interval, 3 bins, n = 30: mean `ssc` 0.8203; 10 bins: 0.5984; on both.
- Where: `python/rheon/polars/_eval_intervals.py:820-882`; `python/rheon/polars/eval.py:1508-1509`
  (`ssc_bins=3`, `min_samples=30`), `:1569-1572`.
- What the code does: sorts rows by interval width into `ssc_bins` equal-count bins and reports
  the smallest bin coverage. `coverage` and `ssc` come with no interval, test or reference.
- First principles: the minimum of `B` binomial proportions is biased below their common mean by
  about `E[max of B normals] · sqrt(p(1-p)/(n/B))`. A reader compares `ssc` with the nominal
  level, so a correct interval looks conditionally miscalibrated.
- Shows up when: any small or moderate `n`. Expected `ssc` of an exactly calibrated interval:

  | nominal | bins | n=30 | n=100 | n=300 | n=1000 | n=10000 |
  |---|---|---|---|---|---|---|
  | 0.90 | 3 | 0.820 | 0.855 | 0.874 | 0.886 | 0.896 |
  | 0.90 | 10 | 0.595 | 0.739 | 0.810 | 0.852 | 0.885 |
  | 0.80 | 3 | 0.693 | 0.741 | 0.766 | 0.781 | 0.794 |

  At `n = 30`, bins of 3, nominal 0.9, one draw in twenty reads 0.70 or less.
- Better answer: emit beside `ssc` its expected value under exact calibration (`ssc_expected`,
  the closed form the script computes from the bin counts and the nominal level), or the exact
  p-value of the observed minimum, `1 - Π_b (1 - F_b(ssc))` with `F_b` bin `b`'s binomial law. Add a standard error or a
  Clopper-Pearson interval to `coverage`. For serially dependent misses (a conformal interval
  under a forward target) say that both are optimistic.
- Cost: a few lines per key after the existing aggregation; one or two new columns.
- On record: review 584 (P7-11) fixed the tie handling of the strata. Nothing found on the
  minimum's bias or on a reference for `coverage`.

<a id="py-05"></a>
### PY-05: `corr.shrink` builds `(T, k, k)` arrays for the Ledoit-Wolf moments; the same numbers come from `k × k` matrix products

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/python/misc_checks.py`, section b)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `python/rheon/corr.py:655-671` unchanged.
- Where: `python/rheon/corr.py:655-671`.
- What the code does: `prod = d[:, :, None] * d[:, None, :]`, then `(prod - sam)**2` and, for the
  constant-correlation target, a second product with the variances' deviations: three to four
  `T × k × k` float arrays alive at once.
- First principles: `π_ij = mean_t (d_i d_j)² - s_ij²` is `(d²)ᵀ(d²)/T - S∘S`, and
  `θ_ii,ij = mean_t d_i³ d_j - s_ii s_ij` is `(d³)ᵀ d / T - diag(S) S`. Both are two BLAS
  products of `T × k` matrices: `O(T k²)` time as now, `O(k²)` extra memory instead of
  `O(T k²)`.
- Shows up when: `T × k²` is large. One temporary is 153 MiB at `T = 2000, k = 100`, 687 MiB at
  `T = 4000, k = 150`, 6.7 GiB at `T = 10000, k = 300` and 9.3 GiB at `T = 5000, k = 500`, and
  the code holds several. Measured, same `alpha` to 12 digits: 1.18 s against 0.43 s
  (`T = 2000, k = 100`) and 2.87 s against 0.78 s (`T = 4000, k = 150`).
- Better answer: the moment form above.
- Cost: about ten lines; results agree to rounding.
- On record: IMP-16 (2026-12-05) covered `shrink`'s NaN handling. Nothing found on its memory.

<a id="py-06"></a>
### PY-06: `corr.nearest` returns the unit-diagonal iterate, which is indefinite by about `tol`; the other iterate, rescaled, is positive semidefinite and has a unit diagonal at the same distance

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/python/misc_checks.py`, section a)
- **Run on the built library:** Confirmed in part by verifier v5: the returned matrix has a smallest eigenvalue of -4e-9 to -4.4e-4 and its Cholesky fails on 50 of 50 inputs. Full record: [runs record, PY-06](REVIEW-2026-12-11-RUNS.md#run-py-06).
- **Corrected by the run:** The finding says the other iterate, rescaled, can be Cholesky-factored. It cannot: it is singular by construction and fails on all 50 as well. A jitter of 1e-12 is enough, and users who take eigenvalues get a valid matrix. The docstring should say the result is singular by construction.
- **Severity after the run:** Low to Medium (filed Medium).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/py06_cen03_nearest.py`, `py06_cholZ.py`: identical in every column but seconds. Cholesky of the returned matrix succeeds on 0 of 50 inputs (k = 20), whose smallest eigenvalues run from -2.08e-08 to -4.03e-09; the rescaled other iterate passes on 50 of 50 with a 1e-12 jitter; on both.
- Where: `python/rheon/corr.py:366-370` (docstring), `:468-476` (the comment and `out = y`).
- What the code does: Higham's alternating projections with Dykstra's correction; returns `Y`,
  the projection onto the unit-diagonal set. Docstring and comment both say a strictly
  semidefinite result cannot be had: "clipping it here would break the unit diagonal again".
- First principles: the last projection onto the cone, `X_k`, is semidefinite exactly and its
  diagonal is within `tol` of 1. `Z = D^{-1/2} X_k D^{-1/2}` with `D = diag(X_k)` is a congruence,
  so it stays semidefinite, and its diagonal is exactly 1. It moves `X_k` by `O(tol)`, the same
  order as the stopping error already accepted.
- Shows up when: the caller factorizes the result, which is the usual reason to call this.
  Measured smallest eigenvalue of the returned `Y`: `-4.3e-9` (k=3), `-6.2e-9` (k=20),
  `-1.1e-8` (k=100) at `tol=1e-8`; `-4.6e-5` to `-1.3e-4` at `tol=1e-4`. A Cholesky of any of
  these fails. For `Z`: smallest eigenvalue `>= -1.5e-15`, diagonal 1 to `2.2e-16`,
  `||Y - Z||_F` between `6.5e-9` and `7e-4`, and the distance to the input unchanged to the
  digits printed.
- Better answer: return `Z`. Correct the docstring and the comment.
- Cost: three lines. The returned matrix moves by `O(tol)`.
- On record: the docstring records the limit as inherent. Nothing in `PLAN.md` weighs the
  rescaling.

<a id="py-07"></a>
### PY-07: `gram.solve(ridge=0)` on an exactly collinear system returns finite coefficients that depend on rounding, where its comment promises NaN

- Severity: Low      Confidence: high
- Checked: reproduced (`scratch/python/ridge_singular.py`)
- **Run on the built library:** Confirmed by verifier v5, and larger than filed: with a third column equal to the sum of the first two the library returns 15.89, 15.40 and -14.90, and -1.51, -2.00 and 2.51 for the same rows shuffled, with no warning. Full record: [runs record, PY-07](REVIEW-2026-12-11-RUNS.md#run-py-07).
- **Corrected by the run:** The finding's coefficients (0.658, 0.162, 0.340) came from a re-implementation that did not centre the data; the library's are far larger. The code comment the finding relies on cites a promise of NaN that the docstring does not make for an unconstrained system.
- **Severity after the run:** Medium (filed Low).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/py07_solve.py`: identical. `ridge=0` on an exactly collinear system returns 15.89 / 15.40 / -14.90, and -1.51 / -2.00 / 2.51 with the rows shuffled, 0 warnings; on both. `python/rheon/gram.py` unchanged.
- Where: `python/rheon/gram.py:1919-1923` and `:1930-1934` (the divisions),
  `:1920-1921` (the comment), `:2874-2876` (`solve_subsets`' note).
- What the code does: divides by the eigenvalues of the equilibrated system with no rank
  tolerance. A null eigenvalue is `1e-16`, not 0, in floating point (measured `1.1e-16`,
  `-5.6e-17`, `-3.3e-16`), so the quotient is finite and arbitrary.
- First principles: the limit of the ridge solution as the ridge goes to 0 is the
  minimum-norm least-squares solution. A solver should return that or an unmistakable NaN.
- Shows up when: a duplicated or exactly dependent column at `ridge=0`. `x2 = x0 + x1` gives
  `[0.658, 0.162, 0.340]` against `[0.498, 0.002, 0.500]` at `ridge=1e-12`; `x2 = 100 x0 + 3`
  gives `[-2.90, 0.503, 0.039]` against `[1e-4, 0.503, 0.00999]`. The fit's error is the same;
  the coefficients are not usable and jump at `ridge = 0`.
- Better answer: drop eigenvalues below `d_max · k · eps` (the tolerance `vif` already applies),
  which gives the minimum-norm answer and makes `ridge=0` continuous with small ridges; or set
  those rows to NaN as the comment says.
- Cost: two lines in each branch.
- On record: IMP-28 (2026-12-05) concerned the divide warning at these lines, not the values.
  `gram.py:2874-2876` admits "an eigenvalue of 0 or of rounding size"; the comment at `:1920`
  says the opposite.

<a id="py-08"></a>
### PY-08: the Harvey-Leybourne-Newbold factor under `half_life` is taken at `W2²/W4`, its helper documents Kish's `W1²/W2`, and neither is the factor the decayed variance needs

- Severity: Low      Confidence: medium
- Checked: reproduced (`scratch/python/misc_checks.py`, section f)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `python/rheon/polars/eval.py:4941-4944`, `_eval_compare.py:322-329` unchanged.
- Where: `python/rheon/polars/eval.py:4941-4944`; `python/rheon/polars/_eval_compare.py:322-329`.
- What the code does: `raw_stat * hln_ew_factor_expr(w2, w4, lags)`; the helper's docstring says
  its first two arguments give "Kish effective sample size n = w1²/w2".
- First principles: at `lags = 0` the exact factor for weights `w` is
  `E[S] / (σ² W2) = 1 - 2 W3/(W1 W2) + W2/W1²`.
- Shows up when: `harvey_correction=True` with `half_life`. At a half-life of 20: simulated
  0.9737, exact formula 0.9711, the code's 0.9654, the documented reading 0.9827. The gap is
  under 1% of the variance and shrinks with the half-life (0.9970 / 0.9971 / 0.9965 / 0.9983 at
  200).
- Better answer: use the exact factor (it needs `W3`, one more decayed sum), or make the
  docstring say what the call passes.
- Cost: one accumulator, or one sentence.
- On record: follows THY-24 (2026-12-05), which named this ("`hln` uses w2²/w4"); `PLAN.md` task
  642 fixed the rest of THY-24 and left it.

<a id="py-09"></a>
### PY-09: `mean_seqtest`'s betting path runs one Python iteration per row

- Severity: Low      Confidence: medium (timed on a re-implementation of the loop)
- Checked: reproduced (`scratch/python/misc_checks.py`, section h)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `python/rheon/polars/_eval_compare.py:939-957`, `:1011-1048` unchanged.
- Where: `python/rheon/polars/_eval_compare.py:1011-1048`; the `cm_eb` path builds per-row
  Python lists at `:939-957`.
- What the code does: a `for i in range(n_rows)` loop updating the bet, the running mean and
  variance and the log-wealth.
- First principles: every quantity is a cumulative sum of the rows before it, so the recursion is
  a cumulative expression, as `seqtest` already writes its own.
- Shows up when: long frames. The bare loop runs about 1.0 million rows a second; the cumulative
  form 12.6 million, with log-wealth equal to `4e-16`.
- Better answer: cumulative Polars expressions over the key, or the native chunk the `cm_eb`
  path already calls.
- Cost: a rewrite of about forty lines with the existing tests as the check.
- On record: PERF-06 (2026-12-05) named the `to_list` loops in `giacomini_white`; this loop is
  not in it.

<a id="py-10"></a>
### PY-10: `sim.regimes`' `truth_blocks["corr"]` is documented in one place as "the block's true correlation matrix" and in another as the innovations'; with unequal `phi` the two differ by up to 43%, and the first rows are not stationary

- Severity: Low      Confidence: high
- Checked: reproduced (`scratch/python/misc_checks.py`, section g)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `python/rheon/polars/sim.py:299-304`, `:359-364`, `:526-529`, `:600` unchanged.
- Where: `python/rheon/polars/sim.py:299-304` (the output's text), `:359-364` (the note),
  `:526-529` (the recursion from `prev_row = zeros`), `:600`.
- What the code does: reports the mean of the states' innovation matrices. The returns are
  AR(1)-filtered, one `phi` per series allowed, starting from 0.
- First principles: the returns' correlation is the innovations' times
  `sqrt((1 - φ_i²)(1 - φ_j²)) / (1 - φ_i φ_j)`, exact and free to compute.
- Shows up when: a user scores an estimator of the returns' correlation against `truth_blocks`
  with unequal `phi`. Innovation 0.6: returns 0.520 at `φ = (0, 0.5)`, 0.360 at `(0.5, -0.5)`,
  0.342 at `(0.3, 0.9)`; the formula matches to three digits. Separately, the first
  `1/(1 - φ)` rows have less variance than the rest.
- Better answer: keep `corr` as it is (the record chose it), add `corr_returns` from the closed
  form, make the output's text say "innovation", and draw the first row from the stationary law.
- Cost: a few lines; the stationary start changes the seeded output.
- On record: decided. `PLAN-ARCHIVE-4.md:3306` and `:3346` and the note at `sim.py:361-364` say
  the truth is the innovation correlation. The new points are only that the output's own text
  contradicts the note and that the returns' truth has a closed form.

<a id="area-perf"></a>
## Performance: where per-row time and memory go (PERF)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/perf/`.*

<a id="perf-01"></a>
### PERF-01: The default solve cadence fixes staleness and lets the solve's share of a row grow without bound; at half-life 100 the solve is 60 to 77% of the row on the test build

- **Title as filed:** The default solve cadence fixes staleness and lets the solve's share of a row grow without bound; at half-life 100 the solve is 80 to 90% of the row. The run corrected it; see the bold lines below.
- Severity: Medium      Confidence: medium
- Checked: derived from `docs/records/PERFORMANCE-LOG.md` section 30; staleness reproduced (`scratch/perf/cadence_sim.py`, `cadence_refine_sim.py`)
- **Run on the built library:** Confirmed in part by verifier v1. Solve share of a row at the default cadence: 60% at half-life 100 with 20 features and 77% with 50; at half-life 1,000 it is 1%, 19% and 27% at 5, 20 and 50 features. A sparse schedule is 2.5 and 4.3 times faster at half-life 100. One solve costs 0.63, 2.25 and 8.51 microseconds, within 25% of the finding. Full record: [runs record, PERF-01](REVIEW-2026-12-11-RUNS.md#run-perf-01).
- **Corrected by the run:** The filed title said 80 to 90% at half-life 100. The rest of a row costs two to three times more on the test build than the finding derived from the project's own log, so the shares are lower; treat them as machine-dependent.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v1-ewridge-linear/perf01_cpu.py 3`, twice on each build; timing, so not digit for digit. Second pass (load 2 to 3), solve share of a default row at half-life 100, k = 5 / 20 / 50: old 0.46 / 0.57 / 0.75, new 0.30 / 0.59 / 0.77; CPU ns per default row: old 1126 / 2009 / 5810, new 1227 / 1976 / 6321. Cadence code moved only: `crates/rheon-core/src/lib.rs:1353` (was 1332), `ewridge.rs:6123` (was 6083). Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-core/src/lib.rs:1332` (`DEFAULT_SOLVE_SHARE = ln 2 / 50`); used at `ewridge.rs:6083`, `robust.rs:3319`, `lasso.rs:2085`, `expectile.rs:2344`, `glm/cadence.rs:405`
- What the code does: a solve falls due once the weight learned since the last reaches `ln 2 / 50` of the weight held: every `half_life / 50` rows in steady state, whatever `k`. Each due solve copies the triangle and factorises from scratch (`k^3/3`), once per Gram and ridge value.
- First principles: per-row cost is `u(k) + S(k) * 50 / H`, with `u` the update (about `1.5 k^2` flops) and `S` the solve (`k^3/3` plus a fixed overhead). The share rule holds the *accuracy* side constant: the coefficients held between solves sit `sqrt(share) = 0.118` standard errors (rms) from the every-row fit, at any `k` and `H` (simulated: 0.116, 0.112, 0.117 SE at k/H = 20/1000, 20/100, 50/1000; extra one-step squared error 7e-5 to 1.1e-4 of the fresh fit's). It leaves the *cost* side free. The log's section 30 table gives both ends on one build: every-row against default cadence, 1,434k against 5.99M rows a second at k=5, 482k against 3.06M at k=20, 96.9k against 945k at k=50 (half-life 1000, about 20 rows a solve). Solving the two equations: `S` = 0.56, 1.84, 9.75 us and `u` = 139, 235, 571 ns, so the solve is 17%, 28% and 46% of a default-cadence row at k = 5, 20, 50. The same constants at half-life 100 (a solve every 2 rows): 1,155 ns a row at k=20, of which 80% is the solve; 5.4 us at k=50, 90%. At half-life 50 or shorter every row solves. `budgets.toml`'s `ewridge_k200` says the same of width: 262,000 instructions a row at the default schedule, where the triangle is about 20,100 entries.
- Shows up when: `H / k` is small: short half-lives (intraday, half-life in tens to hundreds of rows) at any width, and wide fits at any half-life. A half-life grid multiplies it, since each short entry solves at its own rate.
- Better answer: two options, both of which move outputs (not bits), so both go through the yardstick's second step. (a) *Factor less often, refresh as often.* Keep the refresh on the share, but factorise only every 8th refresh; between, take one step of iterative refinement from the coefficients held, with the last factor as preconditioner: `beta += L^-T L^-1 (b - A beta)` on the fresh Gram, about `3 k^2` flops in place of `k^3/3`. Simulated gap to the every-row fit, today against this: 0.1161 against 0.1162 SE (k=20, H=1000), 0.1166 against 0.1170 (k=50, H=1000), 0.1119 against 0.1186 (k=20, H=100); the gap is the staleness the default already accepts, and refinement adds under 0.01 SE to it. It needs a guard (refactorise when the residual does not fall; a 32-refresh tier diverged in warm-up in the simulation) and the paths that read the factor itself (`se_coef`, leverage, readiness) keep the factor's cadence. (b) *Bound the solve by the update*: `share = max(ln 2/50, c * S(k)/u(k) / W)`, for example rows between solves at least `S/u` (8 rows at k=20, 17 at k=50). At k=20, H=100 that is 465 against 1,155 ns a row; the price is staleness 0.24 SE instead of 0.12 (simulated 0.35 SE and 1.5e-3 extra squared error at 9 times the share), which is past the owner's 0.1 SE line, so (b) is a setting to document rather than a default to take. Short of either: say in the `half_life` and `solve_every` docs that the default costs `50 S / H` a row, with the table above.
- Cost: no state bytes for (b); (a) keeps one flag and a counter per fit (schema). Outputs move within the staleness the default has; a saved state continues but not bit-for-bit (tier c).
- On record: the cadence is PLAN task 115 (b); `docs/VALIDATION.md` section 1 validated the divisor on one data set at one width and one half-life (divisors 1 to 50 within 0.6% of each other, not monotone, so noise). No record of the cost side by `k` or `H`, of a width-aware share, or of refinement between factorisations. This reopens a recorded default on the cost axis the record did not measure.

<a id="perf-02"></a>
### PERF-02: Under the default `target_gaps = "own_rows"`, each target recomputes the Gram's deviations and re-accumulates the Gram's feature mean on every row

- Severity: Medium      Confidence: medium (the identity: high; the size of the gain: medium)
- Checked: derived (flop count and the published targets figures); the bit-equality is the code's own statement and test
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `gaps.rs` (`:197-233`, `:247-275`, `:1036-1081`) and `ewcov.rs:1646-1668` unchanged. The changes to `ewridge.rs` are structural (a boxed window state, a shared configuration, one prediction path moved out of line) and do not touch how a target's rows are folded. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-core/src/gaps.rs:197-233` (`Cross::learn`), `:1036-1081` (`Acc::learn_per_row`), `:247-275` (`Cross::advance`); `crates/rheon-core/src/ewcov.rs:1646-1668` (`update_by`)
- What the code does: per row, `EwCov::update_by` forms `d_i = dev(x_i, m_i, lo_i)` once, steps the triangle, then steps each mean with a compensated add. Then for every present target `Cross::learn` forms the same deviations again from its own copy of the mean (`mj[j]`, `mj_lo[j]`), steps `c_j` with them, and steps its copy of the mean with the same compensated add; then `Cross::advance` does it a third time for the all-row mean. Per target and feature that is 2 flops of deviation, 3 of co-moment and about 6 of TwoSum, where the co-moment alone needs 3.
- First principles: the struct's own doc says it (`gaps.rs:119-122`): each own mean is "updated from the target's own rows by the steps a Gram over those rows takes, so under `own_rows` it is the Gram's mean to the bit". `a_j, b_j` are the Gram's `step_factors` expression on a weight the code keeps equal to the Gram's to the bit (`gaps.rs:538`, task 217), and `ewridge/tests.rs:2372-2374` asserts `cross.mj[0] == gram mean`. So the deviations `u` are the Gram's `d` already sitting in its scratch, and the new mean is the Gram's new mean. Targets are extra columns of one rank-one step: `c_j = a c_j + (a b dy_j) d`, a `k x m` update of 3 vectorisable flops an entry, then a copy of the Gram's mean pair into `mj[j]` (or no copy, if readers take the Gram's). With one target that was never absent, the all-row mean is the same pair as well.
- Shows up when: several targets: `docs/PERFORMANCE.md` has k=20 at 288.6 ns a row with one target and 613.7 ns with ten, 36 ns per extra target, or 1.8 ns per target and feature against 0.13 to 0.25 ns per entry of the Gram's own loop. `Cross::learn` is about 11 of the flops behind that figure per feature and 8 of them are redundant. Estimated 10 to 13 ns saved per target at k=20, so 15 to 20% of the ten-target row; a few percent with one target (two redundant mean passes, about 14k flops beside a 1.5 k^2 triangle: a quarter of the accumulate arithmetic at k=20, less of the row).
- Better answer: in `learn_per_row`, for each Gram hand its deviations to the targets it holds and step their `c_j` from them; set `mj[j]` from the Gram's mean pair. Same expressions on the same bits in the same order, so bit-identical; the `FORGOTTEN` and zero-weight branches are shared with the Gram's by construction. The blocked path already folds targets into the merge (task 257).
- Cost: no state change if `mj`/`mj_lo` are still written (by copy); `2 m k` doubles of state could go under `own_rows` in a later schema. Per-row time down by the estimate above; outputs and saved states identical.
- On record: PERFORMANCE-LOG section 26 records the own means' cost (a 10-target `ewridge` lost 23%, part recovered by checking lengths once); nothing records reusing the Gram's deviations or mean. `budgets.toml` has no per-row multi-target case (PERF-05), so the path is unbudgeted.

<a id="perf-03"></a>
### PERF-03: The stream brings the whole triangle up to date on every row though nothing reads it between solves; the bit-identical held steps already in the tree are used only by the robust refit

- Severity: Medium      Confidence: medium
- Checked: derived from the tree's own measurements (`ewcov/held.rs` header; PERFORMANCE-LOG sections 14 and 18)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `ewridge.rs:6079` (was 6039) still folds the whole triangle on every row; `ewcov.rs:149`, `:1654` and `ewcov/held.rs` unchanged, and `robust.rs`, the one user of the held steps, unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-core/src/ewcov.rs:149` (`rank_one_lower_rows`), `:1654` (`step.rank_one` with `EachRow` on the stream path); `crates/rheon-core/src/ewcov/held.rs` (`HeldSteps`, `HELD_ROWS = 64`); `crates/rheon-core/src/ewridge.rs:6039` (`self.acc.learn`), `:358` and `:167-193` (`gram_block_rows`, default 0)
- What the code does: each row loads and stores every entry of the packed triangle (`c = a c + (a b d_i) d_j`). Between solves `ewridge` predicts from `beta`; the triangle is read at the next solve, a window snapshot, a `gram()` or leverage read, a split of Grams, or a save.
- First principles: section 14's own conclusion is that the loop "is bound by how it touches memory, not by how many multiplies it does". A row loads and stores every entry: a triangle of 1.7 KiB at k=20, 161 KiB at k=200 (past a 32 to 48 KiB L1 from k of about 90 to 110), 4 MiB at k=1,000. Holding rows and applying them a tile at a time touches each entry once per hold. `HeldSteps` does exactly that with every entry's expression unchanged and in row order, so to the bit: its header measures 129 us row by row against 81 us for 2,500 rows at 21 coefficients (52 to 32 ns a row), "50% less at 16 and 20, 28% at 5". PLAN task 452 confirms only `robust.rs`'s refit replay takes it.
- Shows up when: every `ewridge`, `lasso`, `huber`, `quantile` and `ew_cov`-based stream without a per-row Gram reader. The hold is at most the rows to the next solve (about `half_life/50`), so the full gain needs half-lives of a few thousand rows; at 20 rows a hold the copy in and out of the hold's buffer takes part of it back.
- Better answer: on the stream path, take `HeldSteps` as the `CoStep` when the spec has no per-row Gram reader (no `window`, no leverage or `gram` output), and settle before a solve, snapshot, split, save and at the end of a run (the rare resolved-deviation row already settles). No bits move, so the reason `gram_block_rows` stays off does not apply. Past k of about 64 the larger lever is the blocked merge (1.6x at k=16, 4.0x at k=128, 6.6x at k=1,000 of a whole step, section 18), which is rounding-equal and machine-dependent in the last bits and off by default by decision.
- Cost: scratch `k^2 + 64 (1 + 2k)` doubles per instance while a hold is open (not state). Outputs and saved states identical if every save settles first.
- On record: `gram_block_rows` off by default is a recorded decision (task 71, E51; not reopened here). Task 452 measured variants of the held kernel on the huber refit, "Nothing is landed; for the user's decision". No record of taking the bit-identical held steps on the ordinary stream path.

<a id="perf-04"></a>
### PERF-04: One `exp2` per row is computed twice for the same step and half-life, and again per half-life, with no memo on the model path

- Severity: Low      Confidence: medium
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `crates/rheon-polars/src/checks.rs:1161-1244` (was 1052-1114) still takes `cfg.calibration.factor(d_clock)` three times (`:1161`, `:1174`, `:1187`), then `cfg.breaks.factor` (`:1208`) and `cfg.health.factor` (`:1244`); `stream.rs:5050` (was 5005) and `ewridge.rs:5956` (was 5916) each take the fit's own; `clock.rs:70-98` unchanged; the memo type is still used by the window operators alone. The new lines in the cited block hand the row's step to an optional clock kernel and change how the break statistic is fed; neither removes nor adds a factor. Also looked at beside the new code by the update's reviewers: [HSP](REVIEW-2026-12-11-UPDATE.md#bears-hsp), [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-core/src/clock.rs:70-98` (`Decay::factor`: `(-(d_clock / h)).exp2()`); `crates/rheon-polars/src/stream.rs:5005` (the stream's `lam` for the row) and `crates/rheon-core/src/ewridge.rs:5916` (the model's own `lam` for the same row and half-life); further calls with the same `d_clock` in `rheon-polars/src/checks.rs:1052-1114`
- What the code does: under a half-life each call is a division and a libm `exp2`. A learned `ewridge` row makes at least two calls with identical arguments (stream and model), more with the residual checks on, and a half-life grid repeats all of it per entry. Only the window queues memoise (`DecayMemo`, task 412).
- First principles: on a row clock or any regular clock `d_clock` repeats on every row, and the factor is a pure function of `(d_clock, h)`. A one-slot memo keyed on `d_clock`'s bits returns the same double libm would, so it is bit-identical and not state; the stream can also pass its `lam` down instead of the model recomputing it, which helps irregular clocks too.
- Shows up when: narrow, cheap models and grids: two calls are roughly 10 to 20 ns against a 107 ns `ewridge` k=5 step and an 82 ns `holt` row. Invisible at k of 50 and up.
- Better answer: a one-slot memo in `Decay` or beside the instance (as `windows` has), and one factor per (row, half-life) shared by the stream, the model and the checks.
- Cost: 16 bytes of scratch per decay; no output moves; no state.
- On record: PLAN 1445 rejected "one exp2 for equal half-lives" for `holt`'s two smoothers only (their defaults differ); task 412's memo is for windows, where it measured 14% on a fixed-step clock. No `exp2` entry in PERFORMANCE-LOG for the model path.

<a id="perf-05"></a>
### PERF-05: The budgets miss the paths above, and instruction counts alone cannot see a memory-bound regression in the wide cases

- Severity: Low      Confidence: high
- Checked: read
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: `budgets.toml` gained ten `[[raised]]` records and one memory case (`[memory.sarima]`); the instruction cases are the same 88 on both, so none was added for the paths PERF-01 to PERF-04 name, and no cache-miss measure was added. `docs/PERFORMANCE.md` unchanged. **New code:** a new example of a budget that tracks the count and not the cost; see [MEM-02](REVIEW-2026-12-11-UPDATE.md#mem-02). Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `budgets.toml` (`[instructions.*]`, `[scaling.cells.*]`, tolerance 2%; no cache counters); `crates/rheon-bench/src/lib.rs:586-623`; `docs/PERFORMANCE.md:286-292`
- What the code does: Callgrind instruction counts for about 90 cases, timed scaling cells with a 2.8x margin, heap and RSS budgets.
- First principles: an instruction count is blind to cache misses and to vector width. The wide kernels are memory-bound by the project's own account (section 14), so splitting one pass over a 161 KiB triangle into two, or losing a tile's blocking, costs tens of percent of time for about no instructions, and the timed check's 2.8x margin does not catch it. Callgrind's cache simulation in the same deterministic run gives first- and last-level miss counts; budgeting misses (or its estimated cycles) for `ewridge_k200`, `ewridge_gram_t10`, `bank_ew_cov_wide_t1` and the `ewridge.k` scaling cell is the cheap second measure.
- Shows up when: a change to a wide kernel. Unbudgeted today: any per-row (unblocked) multi-target `ewridge` (the one ten-target case is blocked and `pairwise`, so PERF-02's loop is never counted); any half-life or ridge grid (several instances a stream); a short half-life, where the solve dominates (PERF-01); the exact `rolling_quantile` and `rolling_rank`; and `gmm`, `bandit`, `half_space_trees`, `random_cut_forest`, `dist_fit`, `amf_*`, which have memory budgets and no instruction budget.
- Better answer: add cases `ewridge_k20_t10` (default gaps), `ewridge_k20_hl5`, `ewridge_k20_h100`, `window_rolling_quantile_w10k`; turn on cache simulation for the wide cases and budget last-level and L1 misses with the same sign-off rule.
- Cost: CI time for a handful of 1,000-row blocks; nothing in the library.
- On record: `docs/PERFORMANCE.md:292` states the division of labour (counts for growth, timing for cache effects) and the 2.8x margin; no record of cache simulation being tried.

<a id="perf-06"></a>
### PERF-06: faer's x86 packing buffer is twice L3 per multiplying thread and never released; on a 64- or 128-core Windows server the default pool can commit tens of GiB

- Severity: Low      Confidence: medium
- Checked: read (`private-gemm-x86-0.1.22/src/lib.rs:1286-1310`: a thread-local `Vec::with_capacity(lhs_size + rhs_size)` pages with both sizes L3)
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: read: the manifests changed only to add a test-support crate; the linear-algebra crate and its x86 kernel crate are at the same versions; `crates/rheon-polars/src/pool.rs` unchanged. Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `Cargo.toml` (workspace note on faer and `std`), `crates/rheon-core/Cargo.toml` (x86-64 turns faer `std` on); `crates/rheon-polars/src/pool.rs:410-412` (default one thread per logical core), `:274` (a second pool per `threads` count)
- What the code does: every pool thread that has run a product past 16 x 16 x 16 keeps a buffer of `2 x L3` for its life. Threads come from the process default (one per logical core), from each live `threads = n` pool, and from the caller's own pool.
- First principles: the cost is `threads x 2 x L3`, with L3 as cpuid gives it. On the review machine (L3 260 MiB) that is 520 MiB a thread: 33 GiB at 64 threads, 67 GiB at 128. On an EPYC (32 MiB per L3 instance, assuming cpuid reports the instance) 4 GiB at 64 and 8 GiB at 128. Linux and macOS reserve address space and back only the pages a product touches, so resident memory is unaffected unless strict overcommit (`vm.overcommit_memory = 2`) or an address-space limit is set; Windows commits it whole. The library never needs it: `pieces.rs` cuts every product to leaves of 256 and tiles of 128, and `ewcov/par.rs` bounds its own tile buffer at 512 KiB.
- Shows up when: wide fits (k past the unblocked Cholesky, roughly 64 and up) on many-core Windows hosts, or Linux under strict overcommit; worse with several `threads =` sizes alive at once.
- Better answer: the choice is right on Linux and macOS at any core count. On Windows (and under strict overcommit) make the default pool's size respect it: cap threads so that `threads x 2 x L3` stays under a fraction of the commit limit, or say so in the error when a thread fails to allocate. A bounded packing buffer upstream would remove the question, since no product here exceeds a tile.
- Cost: none in state or output; possibly fewer default threads on Windows.
- On record: the workspace manifest documents the buffer (960 MiB a thread on a GitHub Windows runner), task 362 fixed the test pools, and PLAN task 263 "holds the measured alternatives, none chosen". This adds the 64/128-core arithmetic and the source line, not a new measurement.

<a id="area-cen"></a>
## Census of constants, tolerances and defaults (CEN)

*First pass, filed before the built copy was ready. "Reproduced" means the reviewer's own numpy re-implementation, not a run of the library; the bold lines under a finding record what a later run showed. Working files: `scratch/census/`.*

<a id="cen-01"></a>
### CEN-01: The bandit's `ridge = 1.0` is in the features' squared units and is never forgotten; on features at the scale of a return the context is ignored for the whole stream

- Severity: High      Confidence: high
- Checked: reproduced (`scratch/census/bandit_scale.py`, a numpy
  re-implementation of the LinUCB score; not run on the built library) and derived
- **Run on the built library:** Confirmed by verifier v5: regret per row is 0.231 at feature scale 0.01 and 0.981 at 1e-3 and below, where ignoring the context altogether costs 0.98. `ridge = s^2` restores the fit. Full record: [runs record, CEN-01](REVIEW-2026-12-11-RUNS.md#run-cen-01).
- **Corrected by the run:** A line reference: the default is at `_spec_bandit.py:27`, not `:17`.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/cen01_bandit_ridge.py`: identical. Share of the true slope kept at the defaults 1.0032 / 0.9368 / 0.1230 / 0.0014 with features in units of 1 / 1e-1 / 1e-2 / 1e-3; regret per row 0.9808 at 1e-3; on both.
- Where: `crates/rheon-core/src/bandit.rs:104-105` ("Prior strength `A_0 = ridge * I` (`> 0`),
  never decayed"), `:340-342` (the ridge is added when the factor is read); default at
  `python/rheon/_spec_bandit.py:17` (`ridge=1.0`); the builder has no `standardize`.
- What the code does: per arm, `A_a = ridge * I + G_a` with `G_a` the decayed sum of `w z z'`,
  `z = [1, x]`. The data term decays with the half-life; the ridge does not. With per-arm decayed
  weight `g` and a feature of spread `s`, the slope is shrunk by `g s² / (ridge + g s²)`.
- First principles: `ridge` is a prior precision on a coefficient, so it carries the unit
  `1 / (coefficient unit)² = feature² / reward²`. A bare 1.0 means "the slope per feature unit is
  about N(0, 1)". Express the same feature in units 100 times larger (a return as a decimal rather
  than a percent) and the true slope is 100 prior standard deviations from zero. Because the ridge
  is not decayed while the data is, more rows do not fix it under a half-life: `g` stops at
  `H / ln 2` shared across arms. `rls` has the same unit in `delta`, but there the prior is
  forgotten with everything else; here it is permanent. TREE-02 called the ridge's unit "a
  second-order effect"; on the feature axis it is first order, as the numbers below show.
- Shows up when: features not of unit spread, at defaults. Script: 2 arms, 3 features, arm logged
  uniformly, half-life 2,000 rows, 20,000 rows, `ridge = 1`, `alpha = 1`, the same rewards in every
  run; only the features' unit `s` changes (`x = s * x_unit`, true slope `beta / s`).

  | feature unit s | regret per row | fitted slope / true slope | predicted `g s²/(1 + g s²)`, g = 1,443 |
  |---|---|---|---|
  | 1 | 0.0001 | 0.999 | 0.999 |
  | 1e-1 | 0.0002 | 0.935 | 0.935 |
  | 1e-2 | 0.294 | 0.127 | 0.126 |
  | 1e-3 | 0.993 | 0.0015 | 0.0014 |
  | 1e-4 | 0.993 | 0.0000 | 0.00001 |

  Always playing one arm (context ignored) has regret 0.98 on this stream, so from `s = 1e-3` down
  the default is a context-free bandit, with no field that says so. With no decay it recovers only
  after about `ridge / s²` rows per arm (10,000 at `s = 1e-2`, a million at `1e-3`).
- Better answer: make the prior scale-free the way the library's other builders do
  (`sgd`, `pa`, `glm`, `expectile`, `kalman`, `kmeans` all default `standardize=True`; task 607
  moved `glm` and `expectile` to it on 2026-12-09). Since the ridge is added when the factor is
  read, the cheapest exact form is `A_0 = ridge * diag(1, s_1², ..., s_k²)` with `s_j` the running
  spread of feature `j` pooled over arms (the context's distribution does not depend on the arm
  logged): no Gram is rewritten, and `ridge` becomes "rows of prior information", the meaning the
  docstring's "prior precision" already suggests. In the script, standardizing by the running sd
  gives regret 0.0001 and slope ratio 0.994 at `s` = 1, 1e-2 and 1e-4 alike. The alternative that
  keeps today's numbers is to require `ridge` with no default, as `hmm` does for `precision_prior`.
- Cost: `2k` doubles per group (pooled mean and second moment); a few flops per row; outputs move
  for every bandit spec whose features are not of unit spread (unit-spread features move only by
  the sd estimate's noise); schema bump; an old state keeps its absolute ridge.
- On record: nothing found on the unit of the bandit's ridge or on a `standardize` for it (PLAN
  589 renamed `l2` to `ridge`). The builder's docstring, unlike the tree's, HST's and KRLS's, does
  not warn about units.

<a id="cen-02"></a>
### CEN-02: `krls` defaults `gamma = 1 / k`, which is a width in the features' squared units; the dictionary is 1 atom at spread 1e-3 and the cap at spread 1 and above, and the scale-free width costs one variance

- Severity: Medium      Confidence: high
- Checked: reproduced (`scratch/census/krls_scale.py`, a numpy
  re-implementation of ALD admission at the defaults); the docstring's own measurement agrees
- **Run on the built library:** Confirmed by verifier v5: atoms admitted are 1, 3, 15, 100, 100 and 100 across the six scales, and the error at both ends is 1.30 against 0.541. `gamma = 1/(k var)` fixes it. Full record: [runs record, CEN-02](REVIEW-2026-12-11-RUNS.md#run-cen-02).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/cen02_krls.py`: identical. Dictionary of 1 / 3 / 15 / 100 atoms at feature spread 1e-3 / 1e-2 / 1e-1 / 1; tail RMSE 1.304 at 1e-3 against 0.541 with the scale-free width; on both.
- Where: `python/rheon/_spec_krls.py:16` (`gamma=None`), its docstring ("defaults to
  `1 / len(features)`, scikit-learn's, which presumes features of unit spread ... Either fits the
  mean with no reason given"); `crates/rheon-core/src/krls/kernel.rs`.
- What the code does: RBF `exp(-gamma |x - y|²)` with `gamma = 1/k`; a row becomes an atom when
  its ALD residual exceeds `1e-3 * k(x, x)`.
- First principles: `gamma` multiplies a squared distance, so it carries `1 / feature²`. The kernel
  is informative only when `gamma * E|x - y|²` is of order 1, that is `gamma` about
  `1 / (k * var)`. That is scikit-learn's `gamma="scale"` (the SVM default since 0.22); `1/k` is
  its `"auto"`, right only after standardizing. Every other relative setting of this model
  (`ald_threshold` relative to `k(x, x)`) is already scale-free; `gamma` alone is not.
- Shows up when: features not of unit spread. Script, `k = 4`, 3,000 Gaussian rows, defaults:

  | feature spread | atoms at `gamma = 1/k` | atoms at `gamma = 1/(k var)`, var from the first 200 rows |
  |---|---|---|
  | 1e-3 | 1 | 100 |
  | 1e-2 | 3 | 100 |
  | 1e-1 | 15 | 100 |
  | 1 | 100 | 100 |
  | 10, 1e3 | 100 (every kernel value about 0) | 100 |

  At both ends the model predicts the mean, and no health field distinguishes "one atom because the
  function is flat" from "one atom because the width is 1,000 spreads wide".
- Better answer: default `gamma = 1 / (k * v)`, `v` the mean feature variance over the rows seen
  before the first atom beyond the first is admitted (or over a warm-up the model already has),
  frozen from then on so the dictionary's Gram stays consistent; `gamma=` given stays absolute. A
  health field for "every admission test failed" or "cap reached in the first `max_atoms` rows"
  would name the two silent ends either way.
- Cost: `k + 1` doubles; the first rows are held or re-evaluated once when `gamma` freezes; outputs
  move at defaults for non-unit features (today: the mean); unit-spread features move by the
  variance estimate's error; schema bump.
- On record: `STUDY-505-502-PCA-KRLS.md:278-279` took `gamma = 1/k` as scikit-learn's kernel
  default and studied the cap rule; no record weighs a data-scaled width. The covariance review
  listed the defaults as a lead "on record, not reopened" for the cap rule; this finding is about
  the width's unit only, which that record does not decide.

<a id="cen-03"></a>
### CEN-03: `rheon.corr.nearest` caps a linearly convergent iteration at 100 whatever the size; past roughly 60 to 100 columns the defaults return an unconverged matrix with nothing to tell it from a converged one

- Severity: Medium      Confidence: high (iteration counts), medium (better answer)
- Checked: reproduced (`scratch/census/nearest_core.py`, the loop of
  `corr.py:459-476` copied into numpy; `nearest_iters.py`, `nearest_iters2.py`)
- **Run on the built library:** Confirmed by verifier v5: at 100 columns the default stops at the cap with a smallest eigenvalue of -3.7e-6 to -1.1e-4; a harder input gives -1.3e-4, -2.5e-3 and -2.4e-2 at 60, 100 and 200 columns. The weighted path was not run. Full record: [runs record, CEN-03](REVIEW-2026-12-11-RUNS.md#run-cen-03).
- **Corrected by the run:** A line reference: the defaults are at `corr.py:272`, not `:271`.
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v5-python-windows-trees/cen03_nearest.py`: identical. At 100 columns the default stops at 100 iterations where 128 to 179 are needed, smallest eigenvalue -3.74e-06 to -1.10e-04 at return against about -2e-07 converged, 0 warnings; on both.
- Where: `python/rheon/corr.py:271` (`tol=1e-8, max_iter=100`), `:301-305` (docstring), `:459-476`.
- What the code does: Higham's alternating projections with Dykstra's correction, stopped on the
  relative change (his 4.1) or at `max_iter`, returning `(X, dist, iters)`. The docstring says the
  last iterate comes back "with no warning" and that `iters == max_iter` means it "may have
  stopped at the limit"; it quotes the rate from a 3 x 3 and a 4 x 4 example (2.4 to 2.7 a step).
- First principles: for a linearly convergent method the cap must come from the rate and `tol`
  (`iterations = ln(1/tol) / ln(1/rate)`), and the rate of alternating projections worsens with
  the number of negative directions, which grows with the size. A cap that is a bare count is
  consistent with `tol = 1e-8` only up to some size. And a result that cannot say whether it
  converged forces every caller to infer it from `iters == max_iter`, which is also what a run
  that met `tol` on its last step returns.
- Shows up when: the matrices this function exists for, at ordinary widths. Iterations to
  `tol = 1e-8`:

  | input | k = 10 | k = 30 | k = 60 | k = 100 |
  |---|---|---|---|---|
  | pairwise-complete correlations, 60 rows, half missing | 18 | 53 | 82 | 130 to 153 (cap hit) |
  | same, 120 rows | 13 | 35 | 73 | not run |
  | a valid matrix with one block stressed to 0.9 | 17 | 42 | 98 | 151 (cap hit) |

  The count grows about 1.3 to 1.5 per column. At `k = 100` the default returns after 100 steps
  with smallest eigenvalue -5e-6 to -2.8e-5, against about -1e-7 to -1e-9 for the runs that met
  `tol`: two to four digits short of what `tol` promises, silently. (`k = 200` did not finish in
  the time I allowed and is not claimed.)
- Better answer: in order of cost. (1) Return or expose a `converged` flag and warn when the cap
  stops the run; a silent last iterate is the one behaviour the library avoids elsewhere (a Lloyd
  run that hits its cap is counted, a withheld GLM prediction carries a reason). (2) Tie the cap
  to the problem: a default of `None` resolving to something like `max(100, 4 k)` keeps today's
  results wherever today's default converges. (3) Remove the need: Anderson acceleration of the
  same iteration (Higham and Strabic 2016) or the Newton method on the dual (Qi and Sun 2006),
  which is quadratically convergent in a handful of eigendecompositions. I did not implement (3);
  the claim rests on those papers.
- Cost: (1) none to results; a return-shape change if the flag is a fourth element, none if it
  is a warning. (2) moves only the results that today stop at the cap. No state. Each iteration is
  one `k x k` eigendecomposition, so (2) at `k = 100` is about 50 more of them.
- On record: the docstring documents the silent return; nothing found in PLAN, CHANGELOG or the
  records on the cap's size, a convergence flag or acceleration.

<a id="cen-04"></a>
### CEN-04: The default solve schedule is discontinuous at `half_life = inf` (and under `lam`): every row, where the weight-share rule the finite case uses would give about 72 ln N solves at the same staleness

- Severity: Medium      Confidence: high (the rule and the counts), medium (the speed, taken from the project's log)
- Checked: read, and reproduced for counts and staleness
  (`scratch/census/solve_inf.py`)
- **Run on the built library:** Confirmed by verifier v1: `half_life=1e15` is 2.4, 4.5 and 8.7 times faster than `half_life=inf` at 5, 20 and 50 features, and its predictions differ by 0.09 of the fit's own estimation error. `half_life=1e15` with `max_rows_between_solves=1` reproduces the `inf` predictions to 2e-12 at the `inf` cost, so the schedule is the whole difference. Full record: [runs record, CEN-04](REVIEW-2026-12-11-RUNS.md#run-cen-04).
- **At `52bab89` (update of 2026-12-12):** Stands. Checked: run `scratch/verify-v1-ewridge-linear/cen04_inf.py`, twice on each build: every column that is not a time is identical (largest prediction difference 2.21e-01 / 2.30e-01 / 3.11e-01, rms 0.089 / 0.088 / 0.086 of the estimation error, first served row one later). Second pass, ns per row at `half_life=inf` against `half_life=1e15`, k = 5 / 20 / 50: old 1980 / 520, 3884 / 738, 15663 / 1392; new 1946 / 633, 3637 / 674, 15146 / 1338. Code moved only: `spec.rs:3777-3794` (was 3758-3775), `ewridge.rs:6117` (was 6077), `stream/build.rs:404` and `:495` (was 389, 480), `stream/model_cfgs.rs:1858` and `:1966` (was 1856, 1964), `python/rheon/_spec.py:1720-1724` and `:1739-1741` (was 1714-1718, 1733-1735). Also looked at beside the new code by the update's reviewers: [MEM](REVIEW-2026-12-11-UPDATE.md#bears-mem).
- Where: `crates/rheon-polars/src/spec.rs:3758-3775` (`solve_share_default`: `Some(share)` only for
  `Decay::Halflife(h) if h.is_finite()`; `solve_every_default`: `0.0` "lam decay / infinite
  half_life: solve every row"); the test itself at `crates/rheon-core/src/ewridge.rs:6077`
  (`self.weight_since_solve >= share * self.n_eff()`); used by `ewridge`, `lasso`, `huber`,
  `quantile`, `vector_ar` (`stream/build.rs:389, 480`, `stream/model_cfgs.rs:1856, 1964`,
  `spec/vector_ar.rs:165`); docstring `python/rheon/_spec.py:1714-1718`.
- What the code does: with `solve_every` left out, a finite half-life solves once the weight
  learned since the last solve reaches `ln 2 / 50` of the weight held. An infinite half-life, and
  any `lam`, solve on every row.
- First principles: the share test compares two weights and never reads the half-life. With no
  forgetting the weight held is `N`, so it would fire when the rows since the last solve reach
  1.39% of `N`: solves spaced geometrically, about `72 ln N` in all, with the same bound on what a
  prediction has not seen that the finite case accepts. The docstring already relies on this ("a
  half-life far longer than the stream still solves, at rows further apart as the weight grows").
  So `half_life = 1e15` and `half_life = inf` are the same fit to the last bit of the Gram and get
  opposite schedules. `lam < 1` is a finite half-life written another way (`h = -1 / log2(lam)`
  rows) and also falls on the every-row side.
- Shows up when: an expanding fit (`half_life = inf`, the plain recursive least squares case) or a
  `lam` fit, at defaults. Script, unit weights: share rule 555 solves in 100,000 rows and 720 in a
  million (against 100,000 and 1,000,000), coefficients held between solves 0.08 standard errors
  rms from the every-row fit (largest sampled 0.23). The price of every-row solving is in the
  project's own log as quoted by PERF-01: 482k against 3.06M rows a second at 20 features, 96.9k
  against 945k at 50 (measured at half-life 1,000; under no decay the share schedule is sparser
  still). A side effect: `gram_block_rows` is refused at the default under `half_life = inf` and
  `lam` because "no schedule spaces the solves" (`_spec.py:1733-1735`).
- Better answer: apply the share rule under every decay when `solve_every` is left out;
  `solve_every = 0` or `max_rows_between_solves = 1` remain the way to ask for every row. If
  exact per-row coefficients under `half_life = inf` are wanted as the default for parity with a
  recursive least squares oracle, say so in the record and the docstring, since it is then a
  choice and not a consequence, and it does not explain `lam`.
- Cost: no state bytes. Outputs move for `half_life = inf` and `lam` specs at the default schedule
  (coefficients become those of the last solve, within the 1.4% weight bound); a saved state
  carries its own schedule. Six to ten times fewer nanoseconds a row at 20 to 50 features by the
  log's figures.
- On record: `docs/records/PLAN.md:154-159` states the rule ("every row under `lam` or an infinite
  halflife") with task 115 (b), whose stated reason concerns the old clock cadence never coming due
  under a long half-life; no reason is recorded for leaving the infinite and `lam` cases on every
  row, and CHANGELOG.md:9383-9386 documents it without one. This reopens a recorded default with
  an argument the record does not address.

<a id="cen-05"></a>
### CEN-05: Thirteen mathematical constants are not the nearest double to the value they name (one by 24 ulp), and two constants are written as two different doubles in different files

- Severity: Low      Confidence: high
- Checked: reproduced (`scratch/census/consts_check.py`, 70-digit `decimal`;
  `zeta_check.py`)
- **Run on the built library:** Confirmed by verifier v5; no visible result moves. Full record: [runs record, CEN-05](REVIEW-2026-12-11-RUNS.md#run-cen-05).
- **Corrected by the run:** Four of the literals are scipy's outputs bit for bit, and the comments beside them cite scipy. Correcting them would break equality with scipy, which the owner may prefer to keep. The point about one constant spelled two ways stands.
- **At `52bab89` (update of 2026-12-12):** Stands, changed in size (one more copy). Checked: read: the thirteen cited constants are spelled as before; one new copy of the low spelling of half the log of two pi was added at `crates/rheon-core/src/special/normal.rs:163`. Low copies outside tests: 3 old, 4 new. Detail: [runs record](REVIEW-2026-12-11-RUNS.md#upd-cen-05). Also looked at beside the new code by the update's reviewers: [BRK](REVIEW-2026-12-11-UPDATE.md#bears-brk).
- Where and what: against the correctly rounded value,
  `dist_fit/t_fit.rs:92` `WALD_95 = 2.705_543_454_095_404` is 24 ulp low (exact
  2.7055434540954146); `ged/fit.rs:84` and `trusted.rs:91` `3.841458820694124` 4 ulp low;
  `trusted.rs:92` `5.991464547107979` 3 ulp low; `dcc/fit.rs:218` `1.6448536269514722`,
  `garch/fit.rs:497` `0.7803041460723789`, `hmm/stabilized.rs:181` `KAPPA` 2 ulp low;
  `audit.rs:175` and `dist_fit/start.rs:143` `1.482602218505602` 1 ulp high (and 1 ulp from what
  `robust.rs` gets by dividing by `NORMAL_Q3`); `dist_fit/start.rs:147`, the mixture's
  `5.1383807853214485`, `garch/fit.rs:509` and `:531`, `nig.rs:716` (ln 0.01), `hmm` `CAP` 1 ulp
  off. The same constant as two doubles: `0.5 ln 2 pi` is `0.918_938_533_204_672_7` in
  `special.rs:36`, `hoeffding_tree_classifier/observer.rs:13`, `dist_fit/johnson_su.rs:50` (1 ulp
  low) and `..._672_8` in `dist_fit.rs:616`, `student_t.rs:74`, `lattice.rs:35` (correct);
  `ln 2 pi` is `1.837_877_066_409_345_3` in `kalman/innovation.rs:14`, `cluster/gmm.rs:605` (1 ulp
  low) and `..._345_5` in `garch/fit.rs:27` (correct).
- First principles: a constant that names an exact quantity should be its nearest double, and one
  quantity should have one spelling, so two models' log likelihoods of the same data agree to the
  bit. Most of the low digits look like the output of a library quantile function pasted in.
- Shows up when: never in a result a user would notice (the largest is 4e-15 relative on a test
  threshold). It matters only to a bit-for-bit comparison between two modules' likelihoods, and to
  a reader checking digits.
- Better answer: one `const` per quantity in `special.rs`, each the correctly rounded value (the
  script prints them), with the existing digit test extended to cover them.
- Cost: likelihoods in the modules on the low spelling move by 1 ulp; a pinned-output test may
  need its expectation refreshed. No state.
- On record: nothing found.

Everything else in class (a) is exact: `tanh(1/128)`, the TV, TQ and BNS scales, the median of
chi-square 1, `-zeta(1/2)/sqrt(2 pi)`, the normal quartile, `E|Z|`, `2^(-1/100)`, the chi-square
0.99 and 0.999 points, the powers of two, the Gauss-Legendre 8 nodes and weights (two entries 1
ulp), all 55 entries of `ZETA_M1`, the Acklam and Lanczos coefficients (read against the published
tables from memory), and the winsorizing point `2.376131682770361` (efficiency 0.9500000000000004).

### Table 1: Sibling defaults

`None` in a signature is shown by what it resolves to. `fit_intercept` is `True` for every builder
that goes through `_common` (`python/rheon/_spec.py:1290`). `min_weight` left out resolves in
`crates/rheon-polars/src/spec.rs:3542-3652`; "k + icpt" is a row per unknown, and "0 (gate)" means
the output is gated by something other than a weight floor. "share" is the weight-share schedule
of CEN-04 (every row under `half_life = inf` or `lam`). A dash is "the builder has no such
setting". Entries marked (nc) were not checked in the code.

| builder | `standardize` | `ridge` (or its sibling) | `min_weight` | `solve_every` | `tol` | `max_iter` | note |
|---|---|---|---|---|---|---|---|
| `ewridge` | False | 1e-6, raw feature² units, `ridge_scale="mean"` | 0 (gate: error inflation sqrt 2) | share | - | - | EWR-02 |
| `huber` | False | 1e-6, raw units | k + icpt | share | - | - | GLM-02 |
| `quantile` | False | 1e-6, raw units; band `quantile_eps` 0.2 in residual scales | k + icpt | share | - | - | GLM-02 |
| `expectile` | True | 1e-6 on the standardized scale | k + icpt | every row (one pass, `expectile.rs:144-145`); share only in a given cadence's first period | `REFIT_TOL` 1e-12 in residual scales | refit budget | sound |
| `glm` | True | 1.0 (unit nc) | k + icpt | every row; share only in a given cadence's first period (`glm/cadence.rs:405`) | - | - | |
| `lasso` | none exposed (correlation form inside) | `l1`, absolute | k + icpt (selection from the floor) | share | 1e-10 | 100 | LIN-04, LIN-05 |
| `rls` | - | `delta` 1.0, feature² units, forgotten with the data | k + icpt | every row (recursive) | - | - | documented |
| `sgd` | True | `l2` 0, `l1` 0; `learning_rate` 0.01; `clip_gradient` 1e3 target scales | k + icpt | - | - | - | GLM-03 |
| `pa` | True | `c` 1.0 in target units; `eps` 0.01 target sd | k + icpt | - | - | - | `c`: recorded, task 213 |
| `ftrl` | False | `l1`, `l2`, `alpha` (nc) | k + icpt | - | - | - | GLM-01 |
| `kalman` | True | `p0` 1.0 in units of the noise | k + icpt | - | - | - | sound |
| `ar` | - | 0.0 | 0 (gate: sqrt 2) | (nc) | - | - | |
| `vector_ar` | - | 0.0 | 0 (gate: sqrt 2) | share | - | - | |
| `krls` | - | 1.0 (kernel units; `k(x,x) = 1` for RBF); `gamma` 1/k | 0 | - | `ald_threshold` 1e-3 relative | `max_atoms` 100 | CEN-02 |
| `bandit` | - | 1.0, raw feature² units, never decayed; `alpha` 1.0 reward units | 0 | - | - | - | CEN-01, TREE-02 |
| `hoeffding_tree_regressor` | `leaf_standardize` True | `leaf_ridge` 1.0; `radius` 0.25 feature units | 0 (`grace_period` 200) | - | `delta` 1e-7, `tau` 0.05 | - | TREE-03 |
| `half_space_trees` | - (`limits` (0, 1)) | - | 0 (first window) | - | - | - | TREE-08 |
| `kmeans` | True (`scale_floor` 0.1) | - | k + 1 (0 with given centers) | - | - | Lloyd cap, counted | sound |
| `micro` | True | - | k + 1 | - | - | - | |
| `gmm` | - | `reg_covar` 1e-6, raw units | 0 | - | 1e-3 | 100 | REG-05 |
| `ew_cov` | - | `precision_prior` none | k + 1 | - | - | - | |
| `hmm` | - | `precision_prior` required | 0 (`warm_rows`) | - | - | - | required, not defaulted |
| `rheon.gram.solve`, `solve_subsets` | False | 0.0 | - | - | - | - | |
| `rheon.gram.lasso_path` | - | - | - | - | 1e-10 | 1000 | LIN-04 |
| `rheon.corr.nearest` | - | - | - | - | 1e-8 relative | 100 | CEN-03 |

What the table shows. (1) `standardize`: after task 607 the builders with an iterative or
penalized fit default to `True` except `ewridge`, `huber`, `quantile` and `ftrl` (found by the
EWR and GLM reviewers), and the three builders that have a unit-carrying prior or width and no
`standardize` at all: `bandit`, `krls`, and the tree's `radius` (CEN-01, CEN-02, TREE-03). (2)
`ridge` has four different meanings across siblings: 1e-6 in raw feature² units, 1e-6 on a
standardized scale, 1.0 as rows of prior on a standardized or kernel scale, 1.0 in raw units. The
standardized "about one row of prior" is the only one whose default has the same meaning on every
data set. (3) Lasso solves to 1e-10 in 100 sweeps and `lasso_path` to the same in 1,000; `gmm`
uses 1e-3 in 100; `nearest` 1e-8 in 100: three caps of 100 with three different rates behind them
and one (`nearest`) with no flag. (4) `solve_every` left out means the weight share for
`ewridge`, `lasso`, `huber`, `quantile` and `vector_ar` under a finite half-life, every row for the
same five under `half_life = inf` or `lam` (CEN-04), and every row at any half-life for `expectile`
and `glm`, whose per-row update is their one-pass fit.

### Table 2: Absolute constants compared with data-scaled quantities

| constant | where | compared with | verdict |
|---|---|---|---|
| bandit `ridge` 1.0 | `bandit.rs:104`, `_spec_bandit.py:17` | decayed `sum w z z'` (feature² x weight) | **CEN-01** |
| bandit `alpha` 1.0 | `spec/bandit.rs:150` | reward | TREE-02 |
| krls `gamma` 1/k | `_spec_krls.py:16` | squared feature distance | **CEN-02** |
| krls `ald_threshold` 1e-3 | `krls/ald.rs:408-413` | `k(x, x)` | sound: relative |
| tree `radius` 0.25 | `hoeffding_tree_regressor.rs:146`, `amrules.rs:170`, `arf/regressor.rs:126` | feature value | TREE-03; SGT's `std_prop * sd` (`sgt.rs:382-396`) is the relative form |
| HST `limits` (0, 1) | `hst.rs:88, 180-191` | feature value | TREE-08; `PADDING = 0.15` is a share of the range, sound |
| `ewridge` `ridge` 1e-6 | `stream/build.rs:361` | mean-form Gram, feature² | EWR-02 |
| `huber`, `quantile` `ridge` 1e-6 | `stream/model_cfgs.rs:1849, 1957` | mean-form Gram, feature² | GLM-02 |
| `expectile` `ridge` 1e-6 | `stream/model_cfgs.rs:179-191` | standardized Gram | sound: `standardize` defaults True |
| `sgd` `REFIT_RIDGE` 1e-6 | `sgd.rs:817` | column variance (multiplied by it) | sound: relative; the comment records why absolute failed |
| `sgd` `clip_gradient` 1e3 | `_spec_gradient.py` | gradient / target scale | sound: in target scales |
| `sgd`/`huber` delta 1.345, `quantile_eps` 0.2 | `stream/model_cfgs.rs` | residual / running scale `s` | sound: in residual scales |
| `pa` `eps` 0.01 | `stream/build.rs:696`, `pa.rs:228-262` | residual / target sd | sound: in target sds |
| `pa` `c` 1.0 | `pa.rs` | step size in target units | recorded: task 213, CHANGELOG.md:13917, stays in the target's units |
| `rls` `delta` 1.0 | `_spec.py:2515` | `P^-1`, feature² x weight | documented with measured sizes; forgotten at the half-life, so not permanent (contrast CEN-01) |
| `kalman` `p0` 1.0 | `_spec_kalman.py` | state variance / noise variance | sound: in noise units on standardized features |
| `kmeans` `scale_floor` 0.1 | `_spec_cluster.py` | a feature's spread | sound: a fraction |
| `gmm` `reg_covar` 1e-6 | `stream/model_cfgs.rs` | covariance diagonal, feature² | REG-05 |
| lasso `tol` 1e-10 | `stream/build.rs:485` | coefficient change | LIN-04 |
| `ETA_CLIP` 30 | `family.rs:61`, `glm.rs:1427-1445` | linear predictor | recorded (review 584, M10-15): beyond it the prediction is withheld with reason `outside_link_range`; the link makes the unit dimensionless |
| `ybar.max(1e-12)`, `clamp(1e-12, 1 - 1e-12)` | `family.rs:529-530` | target mean (start value of the link) | sound for probabilities; for a positive target it is a start value only, and a mean under 1e-12 is outside any unit I could name |
| `DEFINITE` 1e-10 | `ar.rs:424`, `vector_ar/fit.rs:31` | pivot / regressor spread | sound: a share |
| `PIVOT_FLOOR` 1e-10, `RATE_MARGIN` 1e-3 | `hawkes.rs:201` | pivot of a unit-diagonal system; rate ratio | sound: relative |
| `PIVOT_FLOOR` 1e-12, `REFIT_TOL` 1e-12 | `expectile.rs:267-270` | pivot / largest diagonal; step in residual scales | sound: relative |
| pivot floor | `lincon.rs:618` | pivot of a unit-diagonal correlation | sound |
| `v < 1e-8` | `breaks.rs:659` | a variance ratio | sound: unit-free |
| `CHOL_JITTER` | `leaf_linear.rs:101` | multiples of trace / k | sound: relative |
| `RAW_GRAD_CLIP` 1e12 | `leaf_linear.rs:80` | raw gradient | inert at any plausible unit (river's value) |
| `SPREAD` 1e-10 | `spectral.rs:702` | spread relative to level | sound: relative |
| `EMPTY_FRACTION` 1e-12 | `window.rs:1674` | weight left / weight | sound: relative |
| EGARCH bounds, margins 1e6 | `garch/filter.rs:239, 306` | variance / a running EWMA variance | sound: a ratio |
| `SIGMA_FLOOR` 0.25 | `hmm/factor.rs:60` | a scaling factor | sound: device, not a data floor |
| `(cvd0 + g).max(1e-5)` | `hmm/conjugate.rs:112, 127, 165, 212` | decayed state weight (row-weight units) | lead: see below |
| `(mean / a0).max(1e-12)` | `dist_fit/gamma.rs:490` | a scale in data units (start value) | lead: see below |
| `MIN_ADAPTED_RADIUS` 1e-12 | `sgt.rs` | `std_prop * sd` in feature units | sound in practice: binds only under sd 4e-12; core-only |
| `invert` `abs_tol` 2e-12 | `root.rs:17, 134-137`, `polars/ops.py:3738` | the unknown | documented as in the unknown's units (scipy's value); lead below |
| `nearest` `tol` 1e-8 | `corr.py:271` | relative change of a correlation matrix | sound as a tolerance; the cap is **CEN-03** |
| `DEFAULT_SOLVE_SHARE` ln 2 / 50 | `lib.rs:1332` | weight since solve / weight held | sound as a ratio (EWR review); where it applies is **CEN-04**; its cost is PERF-01 |
| `bocpd` `prune_below` 1e-6 | `stream/model_cfgs.rs` | a run-length probability | sound: dimensionless |
| `drift_delta` 0.5, `drift_threshold` 20 | `spec.rs` | standardized residuals | REG-02, REG-03 |
| ddsketch zero bucket | `ddsketch.rs` | `f64::MIN_POSITIVE * gamma` | sound; relative accuracy against zero is WIN-01 |
