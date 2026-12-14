<!-- kind: record -->
# Second Update of the 2026-12-11 Review (2026-12-13)

*Scope:* The 159 commits `main` gained after the commit that the review's extension ran, from `2e11f39` to `2e0494b` (2026-12-13), taken as one combined change. Most of them answer the review: the changelog's unreleased section gained 57 entries, which between them name 82 of the 188 entries on file. Two questions were put to the change. What did it do to each of the 188, which are the review's 99 findings and 10 run items in [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md), the 36 filed by its update in [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md) and the 43 filed by its extension in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md)? And do the fixes hold up as new code when read and run? This record holds the summary of both answers, the 68 new findings and the lead's scripts. [REVIEW-2026-12-11-UPDATE-2-STATUS.md](REVIEW-2026-12-11-UPDATE-2-STATUS.md) holds the entry for each of the 188 at `2e0494b`, and what each area read, ran and found sound. No code was changed.

*Status:* As the reviewers wrote it on 2026-12-13. The findings new in this record have not been put to the owner, and nothing in it has been acted on.

## What was asked and what was done

The extension of 2026-12-12 ran everything at `2e11f39`. On 2026-12-13 the owner asked for the review to be updated from what had been pushed since. By then `main` stood at `2e0494b`, 159 commits on. As with the extension they were taken as one combined change and not commit by commit: 788 files, 107,583 lines added and 33,575 removed. Among them are 216 Rust source files outside the tests (32,102 lines added, 4,787 removed), 274 Rust test files (49,393 added, 24,484 removed), 38 files of the Python package (3,316 added, 1,637 removed) and 84 Markdown documents. The lock files did not change.

**What the combined change is.** It is the owner's answer to the review. The changelog's unreleased section went from 173 entries to 230, and the 57 new entries name 82 of the 188 ids on file. `main` does not hold the review's records, so the ids are cited from this branch. Every build named here carries version 2.1.0. The review's build, at `47f0246`, writes state schema 73; the three since write schema 74.

**How it was reviewed.**

1. **A fourth build.** `main` at `2e0494b` was built beside the three builds already there, with the same `dev-wheel` profile. Its lock files are those of `2e11f39`, so the build ran offline and no package was fetched. "Both builds" below means `2e11f39` (before) and `2e0494b` (after). "Four builds" adds `47f0246` (the review's) and `52bab89` (the update's).
2. **Eighteen areas, each read and run.** Fifteen took the change by theme. Each first ran the scripts of the earlier findings in its theme again, unchanged, under both builds, to see what the fix did. It then read and ran the fix as new code, with the review's own questions: is this the answer first principles give, where are its boundaries, and what does its default do. Three more areas took 86 of the findings that no changelog entry names (26, 39 and 21 of them) and ran or read each again.
3. **The lead's own checks.** Before anything went in the records, the lead ran the results that matter most with ten scripts of its own, written without the reviewers' scripts: the seven findings counted High, three more of the new findings, and seven of the fixes. Two findings were lowered and one was narrowed by it. See [The lead's checks](#the-leads-checks).

## How to read this record

- **Two records.** This one holds the summary, the new findings and the lead's scripts. [REVIEW-2026-12-11-UPDATE-2-STATUS.md](REVIEW-2026-12-11-UPDATE-2-STATUS.md) holds, area by area, the entry for each earlier finding at `2e0494b`, what the area read and ran, the change's own claims put to the test, what was checked and found sound, and the leads not confirmed. The split is for size only.
- **A finding** has the same lines as in the review, and the same words for how it was checked (read, derived, reproduced, run) and for severity. "New or older" says whether the defect arrived with these commits. Where it says "from the fix of", the defect is in the code that answers that earlier finding.
- **Ids.** The new ids are RDG, GRD, LRV, KAL, SEQ, DRF, GLF, SPL, ENS, BKR, SHR, RVL, TKT, CLK, PIN and STC. GATE, AMF, KISH, LEAF, CAP, LIM and HARD are the extension's, HSP, BRK, FAC, SSP, MEM and INV the update's, and EWR to CEN and RUN the review's. Each links to its record. BKR, for the bandit and `krls`, is not the update's BRK.
- **Builds.** "b3", "before" and "the older build" are the build at `2e11f39`. "b4", "after" and "the newer build" are the build at `2e0494b`. In a file's name, "b1" and "b2" are the builds at `47f0246` and at `52bab89`. "The last pass" is the extension of 2026-12-12.
- **Paths and line numbers** are those of the repository at `2e0494b`.
- **Working files.** `scratch/u5-<area>/<name>` and bare script names such as `collinear.py` are this update's working files, which like the review's are not in the repository. An output named `<script>.b3.out` or `<script>.b4.out` is that script's output under the one build or the other. The ten scripts the lead wrote are printed in full at the end, each with what it printed.
- **"I"** in an area's section is that area's reviewer. A line that starts "The lead's note" is the lead's.
- **The older records** each gained a line under every finding, "At `2e0494b`", and a column in their tables. Their texts are otherwise as they were.

## Summary

**The earlier findings.** Of the 188 entries on file, 62 are fixed at `2e0494b`, 41 are fixed in part and 85 stand. None is worse in kind.

| Status at `2e0494b` | Entries | Checked by run | By reading |
|---|---|---|---|
| Fixed | 62 | 53 | 9 |
| Fixed in part | 38 | 35 | 3 |
| Fixed in part as at `2e11f39`, no change since | 3 | 2 | 1 |
| Stands, changed in size | 3 | 3 | 0 |
| Stands, cited code moved and nothing else | 1 | 0 | 1 |
| Stands | 81 | 44 | 37 |
| All | 188 | 137 | 51 |

- **By record.** The change answers the review and its first update far more than the extension, whose findings on the trees' weights, the leaf intervals, the forests' cap and the memory caps nearly all stand.

| Record | Fixed | Fixed in part | Stand | All |
|---|---|---|---|---|
| The review: 99 findings and 10 run items | 45 | 27 | 37 | 109 |
| Its update of 2026-12-12 | 14 | 11 | 11 | 36 |
| Its extension of 2026-12-12 | 3 | 3 | 37 | 43 |
| All | 62 | 41 | 85 | 188 |

- **Against the changelog.** Of the 82 that a changelog entry names, 52 are fixed, 27 are fixed in part and 3 stand. Of the 106 that none names, 10 are fixed, 14 are fixed in part and 82 stand.
- **137 of the 188 were checked by run** under both builds, and 51 by reading the cited code at both commits.
- **"Fixed" is against the finding as filed.** Where a fix settles the finding and has a defect of its own, the finding is counted fixed and the defect is a new finding. Ten of those counted "fixed in part" are fixed for one case the finding named and stand for another, and the entry's heading says which.
- **Three are fixed in part as they were at `2e11f39`** ([TREE-06](REVIEW-2026-12-11.md#tree-06), [TREE-07](REVIEW-2026-12-11.md#tree-07), [TREE-09](REVIEW-2026-12-11.md#tree-09)): this change did nothing more to them.
- **Where each entry is.** [The earlier findings at `2e0494b`](#the-earlier-findings-at-2e0494b) below has the count by area, with a link to each area's entries.

**Fixes with a defect of their own.** The fixes of 22 earlier findings bring, or uncover, 20 of the new findings. Each fix is still the better state: in every case that was run, the build at `2e0494b` does better on the earlier finding's own input than the build at `2e11f39` did.

| The fix of | brings or uncovers | which is |
|---|---|---|
| [GLM-02](REVIEW-2026-12-11.md#glm-02) | [RDG-01](#rdg-01) | Default `quantile` gives a column that rarely moves a slope in the millions |
| [RUN-02](REVIEW-2026-12-11.md#run-02) | [RDG-02](#rdg-02) | The `sigma` deflator counts coefficients and reads Kish's size, so `sigma` reads low under a material ridge and under unequal weights |
| [LIN-02](REVIEW-2026-12-11.md#lin-02) | [LRV-01](#lrv-01) | Beside a `quantile` fit the bread's penalty is read 1.4 to 7 times too large, so `se_coef_*` on a ridge that matters is 2.5 to 4 times too narrow |
| [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04), [LIN-03](REVIEW-2026-12-11.md#lin-03) | [LRV-03](#lrv-03) | A Wald form inverts a window's meat that is definite only by estimation noise (`breusch_pagan`'s far tail 5 to 10 times Bartlett's at 11 to 15 horizon-lengths of memory) |
| [TS-01](REVIEW-2026-12-11.md#ts-01) | [KAL-01](#kal-01) | The cap at `p0` acts slot by slot, so with strongly correlated features the directions the data does observe stop forgetting |
| [RUN-04](REVIEW-2026-12-11.md#run-04) | [SEQ-02](#seq-02) | On a nearly collinear pair every monitored row re-reads all monitored rows, so a cycle costs quadratic time |
| [REG-03](REVIEW-2026-12-11.md#reg-03) | [DRF-06](#drf-06) | KSWIN's level moved fifty-fold but its window and statistic size did not, so a doubled sd is now caught in about a third of runs |
| [GLM-01](REVIEW-2026-12-11.md#glm-01) | [GLF-01](#glf-01) | Default `ftrl` under a half-life reads a rare event low, by a factor of 2 to 3 at 0.7 events a window |
| [TREE-03](REVIEW-2026-12-11.md#tree-03) | [SPL-02](#spl-02) | The regressor's adaptive radius takes its scale from a non-robust sd over the first grace period; one bad value there can leave a stump for the whole stream |
| [TREE-05](REVIEW-2026-12-11.md#tree-05), [TREE-04](REVIEW-2026-12-11.md#tree-04) | [SPL-01](#spl-01) | The classifier's second way to beat the null passes on noise whenever a feature has heavy tails or one bad value |
| [TREE-08](REVIEW-2026-12-11.md#tree-08), [RUN-09](REVIEW-2026-12-11.md#run-09) | [ENS-01](#ens-01), [ENS-02](#ens-02) | [ENS-01](#ens-01): `half_space_trees`' learned limits are the first window's minimum and maximum: one gross value there blinds the detector on that feature for the rest of the stream; [ENS-02](#ens-02): The limits are learned once and nothing reports that the data has left them |
| [CEN-02](REVIEW-2026-12-11.md#cen-02) | [BKR-01](#bkr-01), [BKR-03](#bkr-03) | [BKR-01](#bkr-01): The `krls` scale freeze trusts an independent-rows standard error; on persistent features it freezes a wrong scale for good and the default fits the mean again; [BKR-03](#bkr-03): One early outlier, one rare-event feature or one constant feature holds the whole `krls` model silent |
| [TREE-02](REVIEW-2026-12-11.md#tree-02) | [BKR-02](#bkr-02) | The bandit's `sigma_hat` counts the prior's misfit as noise, so exploration widens with the size of an effect common to all arms |
| [COV-01](REVIEW-2026-12-11.md#cov-01) | [SHR-01](#shr-01) | The diagonal-target Ledoit-Wolf intensity counts the sampling variance of the diagonal, which that target never shrinks, so it over-shrinks |
| [VOL-01](REVIEW-2026-12-11.md#vol-01) | [RVL-01](#rvl-01) | `iv_floor` is a fraction of the noisy variance, so on a heavily noisy block `rcov`'s bandwidth is again a function of `n` alone |
| [VOL-02](REVIEW-2026-12-11.md#vol-02) | [RVL-04](#rvl-04) | The kurtosis factor is a raw fourth moment with no bound above, so one extreme return holds a real GARCH's Gaussian start back for tens of thousands of rows |
| [PY-07](REVIEW-2026-12-11.md#py-07) | [TKT-01](#tkt-01) | `gram.solve`'s singular test allows `k` units of rounding where a Gram over `n` rows carries about `0.3 sqrt(n)`, so an exactly collinear system is recognised only about half the time |
| [HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05), [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06) | [CLK-02](#clk-02) | The clock-stamp pre-filter is not sound where a span equals `gap_cap`: the chunk is refused part-way with the bank broken |

**The new code.** 68 new findings.

| Severity | New findings | Arrived with these commits | In older code |
|---|---|---|---|
| High | 7 | 6 | 1 |
| Medium | 33 | 25 | 8 |
| Low | 28 | 16 | 12 |
| All | 68 | 47 | 21 |

71 were filed. Two defects were filed more than once by reviewers working apart and are counted once each: the refusal of a state saved under a horizon ([LRV-02](#lrv-02), also filed as [CLK-01](#clk-01), and as [PIN-02](#pin-02) with the count over the whole catalogue), and the `kalman` state saved inside a run of null targets ([KAL-02](#kal-02), also filed as [PIN-03](#pin-03)). 65 of the 68 were run on the built library. The other three are in the ensemble wrappers, which no Python builder reaches, and rest on a replica of their two formulas. 47 of the 68 arrived with these commits. The other 21 are in older code: met here for the first time, or changed in size or reach by these commits, or contradicted by a commit's own text.

| Area | Ids | Findings | High | Medium | Low |
|---|---|---|---|---|---|
| [Ridge and noise gate](#area-rdg) | RDG | 6 | 1 | 2 | 3 |
| [Grid selection, priors and the bounded fit](#area-grd) | GRD | 4 | 0 | 1 | 3 |
| [Long-run variances under a horizon, and the robust sandwich's bread](#area-lrv) | LRV | 4 | 1 | 2 | 1 |
| [Kalman filter and smoothers](#area-kal) | KAL | 3 | 1 | 1 | 1 |
| [Breaks and correlation change](#area-seq) | SEQ | 3 | 0 | 2 | 1 |
| [Drift detectors, `bocpd` and `gmm`](#area-drf) | DRF | 6 | 0 | 3 | 3 |
| [`glm`, `ftrl` and `sgd`](#area-glf) | GLF | 6 | 1 | 4 | 1 |
| [Trees: split rules and observers](#area-spl) | SPL | 5 | 1 | 3 | 1 |
| [Tree ensembles and half-space trees](#area-ens) | ENS | 9 | 1 | 3 | 5 |
| [Bandit and KRLS](#area-bkr) | BKR | 5 | 1 | 3 | 1 |
| [Covariance, shrinkage and dependence](#area-shr) | SHR | 2 | 0 | 1 | 1 |
| [Volatility: `rcov`, `realized`, `garch`, `dcc`](#area-rvl) | RVL | 5 | 0 | 3 | 2 |
| [Python toolkit: forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`, `aicc`](#area-tkt) | TKT | 3 | 0 | 2 | 1 |
| [Clock rings, state caps, bank checks and the command line's commit order](#area-clk) | CLK | 4 | 0 | 1 | 3 |
| [Pinned defaults, older saved states and the hard rules](#area-pin) | PIN | 2 | 0 | 1 | 1 |
| [The extension's tree and forest findings](#area-stc) | STC | 1 | 0 | 1 | 0 |
| All |  | 68 | 7 | 33 | 28 |

The two other areas, which took 65 of the findings that no changelog entry names, filed no finding of their own.

**What the commits got right** is under [The fixes, checked](#the-fixes-checked) and [What held when run](#what-held-when-run): the hard rules hold on every new default and option, and the fixes the lead ran itself do what their changelog entries say.

## The new findings that matter most

In the order a user would feel them. Every number in items 1 to 8 is from the lead's own scripts, run on the built library under both builds.

1. **A default `quantile` fit gives a column that rarely moves a slope in the millions** ([RDG-01](#rdg-01), High; new as a default, from the fix of [GLM-02](REVIEW-2026-12-11.md#glm-02)). The fix makes the default ridge relative to each column's scale. As the area's reviewer reads the code, the scale is taken over every row, while the system being solved holds only the rows inside the smoothing band. When no row that carries the column is in the band, the column's diagonal is the ridge factor alone, 1e-6, and the solve returns a slope of order a million and serves the prediction. The lead's run: a dummy that is 1 in about one row of 150 with a true effect of 2, 60 streams of 1,500 rows. At `2e0494b` a default `quantile(0.5)` holds a dummy slope above 100 at some row in 50 of the 60 streams, the largest 3.6 million, and 112 of 89,760 served rows miss by more than 10, the worst by 3.1 million. With `ridge=1e-6` written the largest slope is 31.5 and no row misses by more than 10, which is what `2e11f39` gave at its defaults. A default `huber` is not affected.
2. **With strongly correlated features `kalman` stops forgetting in the directions the data observes** ([KAL-01](#kal-01), High; from the fix of [TS-01](REVIEW-2026-12-11.md#ts-01)). The fix ages the filter on every row and caps each coefficient's variance at the prior's, `p0`. The cap acts coefficient by coefficient, and a coefficient at the cap is not aged at all. With two features correlated at 0.995 both sit at the cap, so their well-observed sum is not aged either. The lead's run: two such features and a third that is independent, every coefficient steps, half-life 20 rows. At `2e0494b` a default `kalman` has recovered 0.20 of the step in the sum after 20 rows and 0.42 after 60, where `rls` with the same half-life has 0.55 and 0.86, and `kalman` at `2e11f39` had 0.69 and 0.95. On the independent feature the two agree (0.52 and 0.89 against 0.52 and 0.90). At a correlation of 0.5, or at a half-life of 200, `kalman` and `rls` agree to three decimals.
3. **Default `ftrl` under a half-life reads a rare event low** ([GLF-01](#glf-01), High; the mechanism is older, the default's behaviour is new). The fix of [GLM-01](REVIEW-2026-12-11.md#glm-01) lets the prior age with the evidence, and that removes the large over-prediction the review measured. What it uncovers is that each step is divided by a running sum of squared gradients that holds the row's own, so a rare event's step is cut short while the rows between events take their full size. The lead's run: an event rate of about 1.5% with a real feature effect, 40,000 rows, 5 streams. The mean served probability over the realised rate is 0.38 at a half-life of 60 rows (0.7 events a window), 0.81 at 200 (2.2 events) and 0.995 at 2,000, where `glm` with a binomial family reads 1.52, 1.10 and 1.00 on the same streams. At `2e11f39` the three `ftrl` ratios were 13.4, 6.8 and 1.95, so the fix removed a much larger error on the other side.
4. **Robust standard errors beside a `quantile` fit with a ridge that matters are now too narrow** ([LRV-01](#lrv-01), High; from the fix of [LIN-02](REVIEW-2026-12-11.md#lin-02)). The fix puts the ridge into the sandwich's bread, and the area's runs bear it out for `ewridge`, `rls` and `huber`. For `quantile` the penalty is also divided by the band's width and by the residual density, which the fit itself does not do. The lead's run: `quantile(0.25)`, three features, t(5) noise, 400 streams of 800 rows, the mean `se_coef_hc0` of a slope over the spread of that slope across streams, where 1 is right. At a ridge of 1e-6 both builds read 1.06 to 1.15. At ridges of 0.05, 0.2 and 0.5 the build at `2e11f39` read 1.13 to 1.25, 1.27 to 1.59 and 1.57 to 2.17, too wide, and the build at `2e0494b` reads 0.76 to 0.85, 0.49 to 0.55 and 0.34 to 0.38: about two to three times too narrow at the two larger ridges.
5. **One bad value in a regression tree's first rows can leave a stump for the whole stream** ([SPL-02](#spl-02), High; from the fix of [TREE-03](REVIEW-2026-12-11.md#tree-03)). The observer's radius is set once, at a leaf's first split attempt, to a quarter of the standard deviation of what the leaf has seen, and one gross value inflates that. The lead's run: one feature at level 5 with unit spread, target `sin(2 u) + 0.1 e`, 20,000 rows, a value of 1,000 at row 50. The default tree at `2e0494b` never splits (1 leaf, tail RMSE 0.67 to 0.69 on three seeds), where `radius=0.25` written gives 25 to 28 leaves and 0.13 to 0.14, as `2e11f39` gave by default. A second feature that is noise changes nothing. The lead narrowed the scope: a value of 100 does no damage, and a second feature that the target also uses lets the tree grow through it (0.20 to 0.22 against 0.19 to 0.21). So the stump needs the damaged feature to be the one the tree depends on.
6. **One gross value in the first window blinds `half_space_trees` on that feature** ([ENS-01](#ens-01), High; from the fix of [TREE-08](REVIEW-2026-12-11.md#tree-08) and [RUN-09](REVIEW-2026-12-11.md#run-09)). The fix learns each feature's limits from the first window: its minimum and maximum, widened by half their span and kept for the life of the stream. The lead's run: three features at level 100 with spread 1, then 1% of rows 6 sd out in one feature, rank AUC of the score, mean of 5 streams. Clean, the default scores 0.93, where it scored 0.52 at `2e11f39`: that is [RUN-09](REVIEW-2026-12-11.md#run-09) fixed. With one early value of 0 in that feature, as a missing value stored as zero would be, it scores 0.58. With one early value at 95 or at 80 it scores 0.87 and 0.82.
7. **`krls` freezes its feature scales at about row 32, on a standard error that assumes independent rows** ([BKR-01](#bkr-01), High; from the fix of [CEN-02](REVIEW-2026-12-11.md#cen-02)). On persistent features the frozen scale is wrong for good. The lead's run: two AR(1) features, 10,000 rows, tail RMSE on four streams, the default against `gamma=0.5` written. With independent rows the two agree (0.11 to 0.12). At an AR coefficient of 0.95 the default reads 0.15 to 0.20 against 0.11 to 0.14, and at 0.995 it reads 0.36 to 0.69 against 0.11 to 0.12. At `2e11f39` the default was `gamma=0.5` at two features and read the same as it in every row.
8. **A state saved by either build between the review's and this one is given today's defaults silently, or refused** ([PIN-01](#pin-01) and [LRV-02](#lrv-02), both Medium). The change pins a loaded state to the defaults it was built under: a state of schema 73 or older is given 2.1.0's values. But `52bab89` and `2e11f39` already wrote schema 74, with no pins, and `2e0494b` writes 74 too. The lead's run, on states of all three earlier builds: a default `ewridge` or `huber` state of `47f0246` loads with a notice, and a group first met after the load continues as its writer would have. The same state of `52bab89` or of `2e11f39` loads with no notice, and a group first met after the load runs under today's defaults: it differs from the writer's own continuation by up to 3.62 (`ewridge`, with 3 rows served by one and withheld by the other) and 3.46 (`huber`). A state of either build with `horizon_rows=3` and robust errors, or with an embargo on the clock and `emit_breaks`, is refused as "damaged". The lead counts both Medium because only a build of `main` between the two commits wrote such files. They are High if any such state is kept, which is the owner's to say.
9. **Other Medium findings worth an early look.** The sequential correlation-change test costs quadratic time on a nearly collinear pair ([SEQ-02](#seq-02)). Under `window_size` with learned limits every zero-weight row rebuilds the half-space forest ([ENS-03](#ens-03)). The clock-stamp pre-filter can refuse a chunk part-way and leave the bank broken where a span equals `gap_cap` ([CLK-02](#clk-02)). KSWIN's level moved fifty-fold but its window did not, so it now misses a doubled spread in about two runs of three ([DRF-06](#drf-06)). One extreme return holds a GARCH's start back for tens of thousands of rows ([RVL-04](#rvl-04)). `gram.solve` recognises an exactly collinear system only about half the time ([TKT-01](#tkt-01)).

## The fixes, checked

The lead ran three of the fixes with designs of its own (`lead_fixes.py`) and met four more inside the checks above.

- **[EWR-01](REVIEW-2026-12-11.md#ewr-01), the noise gate.** Default `ewridge`, 12 features, half-life 40, 300 streams. At `2e11f39` the first served row was row 15 at the median, and the first five served rows of a stream were off by 2.37 noise sds in root mean square, the worst by 18.5. At `2e0494b` the first served row is row 28, and those five rows are off by 0.88, the worst by 3.5. Rows 300 to 399 read 0.347 on both.
- **[EWR-02](REVIEW-2026-12-11.md#ewr-02), the default ridge's unit.** One feature of scale `s` with a true slope of `1/s`: the share of the true slope kept at scales 1, 0.01, 0.001, 0.0001 and 1e-6 was 1.018, 1.008, 0.497, 0.010 and 0.000 at `2e11f39`, and is 1.018 at every scale at `2e0494b`.
- **[TS-01](REVIEW-2026-12-11.md#ts-01), `kalman` across a gap.** After a gap of three half-lives in a dense stream, `kalman` at `2e11f39` read 1.04 and 0.98 of a new step 10 and 30 rows on, which is a filter that had let go of what it knew, against 0.40 and 0.65 for `rls`. At `2e0494b` it reads 0.40 and 0.65, the same as `rls`.
- **[GLM-01](REVIEW-2026-12-11.md#glm-01).** The over-prediction of a rare event under a half-life is gone (13.4, 6.8 and 1.95 times the realised rate before; item 3 above for what is left).
- **[TREE-01](REVIEW-2026-12-11.md#tree-01).** A default classifier on labels drawn independently of three normal features split in 30 of 30 streams at `2e11f39` and in none of 30 at `2e0494b`. [SPL-01](#spl-01) is what is left: with one value of 200 in a feature it still splits in 30 of 30, and on t(2) features in 19 of 30.
- **[RUN-09](REVIEW-2026-12-11.md#run-09) and [TREE-08](REVIEW-2026-12-11.md#tree-08).** Default `half_space_trees` on features with a level scored 0.52 at `2e11f39` and scores 0.93 at `2e0494b`.
- **[INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01), [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01) and [FAC-03](REVIEW-2026-12-11-UPDATE.md#fac-03).** A state of `47f0246` with an embargo on the clock and `emit_breaks`, which `52bab89` and `2e11f39` refused as damaged, loads at `2e0494b` with three notices and continues as its writer would have.

For every other fix the evidence is its area's, in the status record: each entry there names the earlier finding's own script and gives its numbers under both builds.

## The earlier findings at `2e0494b`

Each of the 188 has an entry in [REVIEW-2026-12-11-UPDATE-2-STATUS.md](REVIEW-2026-12-11-UPDATE-2-STATUS.md), under the area that ran it, and a line "At `2e0494b`" under the finding in its own record. An area's link below opens its entries.

| Area | Entries | Fixed | Fixed in part | Stand |
|---|---|---|---|---|
| [Ridge and noise gate](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-rdg) | 10 | 7 | 2 | 1 |
| [Grid selection, priors and the bounded fit](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-grd) | 8 | 7 | 1 | 0 |
| [Long-run variances under a horizon, and the robust sandwich's bread](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-lrv) | 7 | 5 | 2 | 0 |
| [Kalman filter and smoothers](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-kal) | 8 | 5 | 3 | 0 |
| [Breaks and correlation change](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-seq) | 10 | 3 | 3 | 4 |
| [Drift detectors, `bocpd` and `gmm`](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-drf) | 4 | 3 | 1 | 0 |
| [`glm`, `ftrl` and `sgd`](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-glf) | 9 | 5 | 3 | 1 |
| [Trees: split rules and observers](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-spl) | 4 | 2 | 2 | 0 |
| [Tree ensembles and half-space trees](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-ens) | 5 | 1 | 4 | 0 |
| [Bandit and KRLS](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-bkr) | 4 | 2 | 1 | 1 |
| [Covariance, shrinkage and dependence](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-shr) | 5 | 3 | 0 | 2 |
| [Volatility: `rcov`, `realized`, `garch`, `dcc`](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-rvl) | 6 | 2 | 1 | 3 |
| [Python toolkit: forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`, `aicc`](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-tkt) | 10 | 4 | 5 | 1 |
| [Clock rings, state caps, bank checks and the command line's commit order](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-clk) | 7 | 4 | 3 | 0 |
| [Pinned defaults, older saved states and the hard rules](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-pin) | 5 | 1 | 2 | 2 |
| [The extension's tree and forest findings](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-stc) | 21 | 0 | 0 | 21 |
| [The findings the changelog does not name, first part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-rest-1) | 26 | 4 | 4 | 18 |
| [The findings the changelog does not name, second part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-rest-2) | 39 | 4 | 4 | 31 |
| All | 188 | 62 | 41 | 85 |

## What held when run

- **The hard rules, at `2e0494b`.** A row of weight 0 learns nothing: 27 of 27 specs on the new and moved defaults and options, and the extension's 336 specs over 672,552 rows with the same summary as at `2e11f39`. No prediction reads its own row or a later one: 27 of 27, and 127 cases of the extension's set, whose controls fail as they must. Chunk invariance holds: chunks of 7, 97 and 1 against one frame on the 27, and the whole catalogue as one frame against chunks of 257, which is 1,447 cases, 3,370,800 rows and 17,699 fields with every end state the same bytes.
- **States of the released layout.** A state of schema 73 loads with 2.1.0's defaults pinned, for the 25 kinds tried. The kinds whose defaults did not move (`rls`, `lasso`, `pa`, `holt`, `kmeans`, `tdigest`, `expectile`, `ew_class`) continue from every earlier build's state to the bit. A state that `2e0494b` wrote loads under `2e0494b` and continues to the bit. What does not hold is [PIN-01](#pin-01) and [LRV-02](#lrv-02), for the two builds in between.
- **The catalogue.** Of 1,597 cases, `2e0494b` refuses 148 at build and 2 at run, the same sets as `2e11f39`.
- **Each change's own claims** were put to the test area by area. They are in the status record, in the sections headed "the change's own claims, tested", next to what each area checked and found sound.

## The lead's checks

Ten scripts of the lead's own, printed in full under [The lead's scripts](#the-leads-scripts) with what each printed under both builds.

| Finding | What the lead ran | What it showed |
|---|---|---|
| [RDG-01](#rdg-01) | `lead_rdg01.py`, both builds | item 1 above: 50 of 60 streams with a dummy slope above 100 at `2e0494b`, none at `2e11f39`, none with `ridge=1e-6` written |
| [KAL-01](#kal-01) | `lead_kal01.py`, both builds | item 2 above: 0.20 and 0.42 of a step recovered where `rls` has 0.55 and 0.86 |
| [GLF-01](#glf-01) | `lead_glf01.py`, both builds | item 3 above: 0.38 of the realised rate at 0.7 events a window |
| [LRV-01](#lrv-01) | `lead_lrv01.py`, both builds | item 4 above: 0.34 to 0.55 of the right width at ridges of 0.2 and 0.5 |
| [SPL-02](#spl-02) | `lead_trees6.py`, both builds, after two designs that did not show it (`lead_trees.py`, `lead_trees2.py`) | item 5 above: a stump when the damaged feature is the one the tree depends on, and no damage otherwise |
| [SPL-01](#spl-01) | `lead_trees.py` and `lead_trees2.py clf`, both builds | noise streams that split: none of 30 on normal features, 30 of 30 with one value of 200, 19 of 30 on t(2) features, none of 30 on ratio features. Lowered to Medium |
| [ENS-01](#ens-01) | `lead_ens_bkr.py`, both builds | item 6 above: AUC 0.93 clean, 0.58 with one early zero |
| [BKR-01](#bkr-01) | `lead_ens_bkr.py`, both builds | item 7 above: 0.36 to 0.69 against 0.11 to 0.12 at an AR coefficient of 0.995 |
| [PIN-01](#pin-01) | `lead_states.py`, states of three builds loaded at `2e0494b` | item 8 above: no notice, and a new group differs from the writer by up to 3.62 |
| [LRV-02](#lrv-02) | the same | item 8 above: two of two specs under a horizon refused, for states of `52bab89` and of `2e11f39`. Lowered to Medium |
| [EWR-01](REVIEW-2026-12-11.md#ewr-01), [EWR-02](REVIEW-2026-12-11.md#ewr-02), [TS-01](REVIEW-2026-12-11.md#ts-01) | `lead_fixes.py`, both builds | fixed, with the numbers under [The fixes, checked](#the-fixes-checked) |

Not checked by the lead: the other 58 new findings, the three ensemble findings that rest on a replica, every timing, and the status of the earlier findings beyond the seven above. Each rests on its area's runs.

## Limits

- **One pass, one day.** Each area was read and run by one reviewer. The lead's checks cover 10 of the 68 new findings and seven of the fixes.
- **Status is a judgment against the finding as filed.** A finding is "fixed" when its own script no longer shows it, or when its cited text was put right. That does not say the fix is the best answer, and where it is not, a new finding says so.
- **Severity is a judgment,** the reviewers' except where a lead's note under a finding says otherwise. [LRV-02](#lrv-02) and [SPL-01](#spl-01) were filed High and are counted Medium. [KAL-02](#kal-02) was filed Low and is counted Medium with the width [PIN-03](#pin-03) found. Three filed with a range are counted Medium ([STC-01](#stc-01), [SEQ-01](#seq-01)) or Low ([DRF-03](#drf-03)).
- **Timings are relative.** They were taken on a machine that other work shared, so each is good for a comparison between runs taken together and not as a figure of its own.
- **Not run:** the Rust tests, and the code no Python builder reaches (HAT, ARF, AMRules, SGT and the ensemble wrappers), where what is said is by reading or by a replica outside the library. No state written by the released 2.1.0 was at hand: "the released layout" is that of `47f0246`.
- **Nothing was fixed.** Every "Better answer" is a proposal. None was implemented or tested as a change to the library.
- **The branch.** This branch is still cut from `ecf36f0`, 205 commits behind `2e0494b`, and `main` was not merged into it. Paths here are those of `2e0494b`, not of this branch's own tree. `main` was still at `2e0494b` when this was pushed.

## All new findings

Severity is as counted here: the reviewer's, except where a lead's note under the finding says otherwise. The three entries counted under another (CLK-01, PIN-02, PIN-03) are not in this table; each is under its area, with a note.

| ID | Finding | Severity | Checked | New or older |
|---|---|---|---|---|
| [RDG-01](#rdg-01) | Default `quantile` gives a column that rarely moves a slope in the millions | High | run, both builds; the lead's own run | new as a default; from the fix of [GLM-02](REVIEW-2026-12-11.md#glm-02) |
| [RDG-02](#rdg-02) | The `sigma` deflator counts coefficients and reads Kish's size, so `sigma` reads low under a material ridge and under unequal weights | Medium | run, both builds; derived | new; from the fix of [RUN-02](REVIEW-2026-12-11.md#run-02) |
| [RDG-03](#rdg-03) | `se_coef` reads the predictive scale, so it runs up to 36% high through warm-up | Low | run, both builds; read | new |
| [RDG-04](#rdg-04) | The gate's bound is the equal-weight worst case; under decay or unequal weights it withholds fits whose error is 1.25 to 1.40 noise sds | Medium | run, both builds | new |
| [RDG-05](#rdg-05) | The support notice cannot fire on a duplicated pair | Low | run, both builds; derived | older threshold; new reach |
| [RDG-06](#rdg-06) | `huber` and `quantile` still withhold every row when the weights are in small units | Low | run, both builds | older |
| [GRD-01](#grd-01) | Under an infinite model memory the grid's score never forgets, so a grid keeps serving the slot that was best early | Medium | run | probably older; new as a stated default |
| [GRD-02](#grd-02) | A half-life grid with an infinite member scores it on the finite members' memory | Low | run | new |
| [GRD-03](#grd-03) | A label that never arrives still reaches the reader through `coef_prior` | Low | run, both builds | older |
| [GRD-04](#grd-04) | The delay-clock refusal compares for equality, so it also refuses pairs in which the parent can only learn later | Low | run | new |
| [LRV-01](#lrv-01) | Beside a `quantile` fit the bread's penalty is read 1.4 to 7 times too large, so `se_coef_*` on a ridge that matters is 2.5 to 4 times too narrow | High | run, both builds; the lead's own run | new; from the fix of [LIN-02](REVIEW-2026-12-11.md#lin-02) |
| [LRV-02](#lrv-02) | A state saved by `52bab89` or `2e11f39` with any reader under a horizon is refused as "damaged" | Medium | run, states of three builds; the lead's own run | new |
| [LRV-03](#lrv-03) | A Wald form inverts a window's meat that is definite only by estimation noise (`breusch_pagan`'s far tail 5 to 10 times Bartlett's at 11 to 15 horizon-lengths of memory) | Medium | run; reproduced | new; from the fix of [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04) and [LIN-03](REVIEW-2026-12-11.md#lin-03) |
| [LRV-04](#lrv-04) | `hac_kernel` is accepted and reads nothing where `robust_se_lags` or `robust_se_span` is the only reader | Low | run | new |
| [KAL-01](#kal-01) | The cap at `p0` acts slot by slot, so with strongly correlated features the directions the data does observe stop forgetting | High | run, both builds; reproduced; derived; the lead's own run | new; from the fix of [TS-01](REVIEW-2026-12-11.md#ts-01) |
| [KAL-02](#kal-02) | A `kalman` state saved by an older build during a run of null targets loses the ageing that run was owed | Medium | run, states of four builds | new |
| [KAL-03](#kal-03) | Under `q` with a reversion far below the clock step the stream is null to its end; two kinds of null prediction still carry no reason | Low | run, both builds | older; in part what is left of [GAP2-05](REVIEW-2026-12-11.md#gap2-05) |
| [SEQ-01](#seq-01) | A stable pair with a correlation near 1 is flagged in most unchanged cycles, because only the monitored side's correlation is capped | Medium | run, both builds; derived | older |
| [SEQ-02](#seq-02) | On a nearly collinear pair every monitored row re-reads all monitored rows, so a cycle costs quadratic time | Medium | run, both builds | new; from the fix of [RUN-04](REVIEW-2026-12-11.md#run-04) |
| [SEQ-03](#seq-03) | `cusum_sq`'s 0.135% a tail holds for Gaussian rows at equal weights only; the reference page states it without the condition | Low | run, both builds | older; the page's sentence is new |
| [DRF-01](#drf-01) | Page-Hinkley's default threshold is the constant 8.0 whatever `drift_delta` and the cap are | Medium | run, both builds; derived | older; new in size |
| [DRF-02](#drf-02) | The shared `false_alarm_rate` holds for white Gaussian residuals only (about 17 times its target at lag-1 autocorrelation 0.3 for the new CUSUM default) | Medium | run, both builds; reproduced | older sensitivity; new as a stated rate |
| [DRF-03](#drf-03) | At `drift_delta = 0.5` Page-Hinkley cannot accumulate on a mean shift under 1.18 sd, at any threshold | Low | derived; run, both builds | older |
| [DRF-04](#drf-04) | The Page-Hinkley `false_alarm_rate` formula is exact only for a mean that never decays, and the constant's doc line states it upside down | Low | run; reproduced | new |
| [DRF-05](#drf-05) | Under `reg_covar="scale"` two clean clusters more than about 2,000 within-cluster sd apart never start | Low | run, both builds | new |
| [DRF-06](#drf-06) | KSWIN's level moved fifty-fold but its window and statistic size did not, so a doubled sd is now caught in about a third of runs | Medium | run, both builds | new; a cost of the fix of [REG-03](REVIEW-2026-12-11.md#reg-03) |
| [GLF-01](#glf-01) | Default `ftrl` under a half-life reads a rare event low, by a factor of 2 to 3 at 0.7 events a window | High | run; derived; the lead's own run | older mechanism; new as the default's behaviour |
| [GLF-02](#glf-02) | With `l2=0.0` by default and a prior that ages away, nothing bounds `ftrl`'s slopes on rows separable within the window | Medium | run, both builds; derived | new |
| [GLF-03](#glf-03) | Where zeros dominate, the Tweedie's dispersion estimate reads a fraction of the true one, and the gate serves rows whose error is 2 to 15 times what it reads | Medium | run; read | new |
| [GLF-04](#glf-04) | On sparse counts the level is called identified at the first event, and the gate then reads its error low where the estimate is high | Medium | run, both builds; read | new |
| [GLF-05](#glf-05) | `ftrl`'s `alpha` under the squared loss is a pace in the target's own units, which `standardize=True` does not remove | Medium | run, both builds | older; changed in size |
| [GLF-06](#glf-06) | `sgd` clips the gradient after multiplying by the row's weight, so at weights of 1e3 and above the default no longer follows the half-life | Low | run, both builds; read | older |
| [SPL-01](#spl-01) | The classifier's second way to beat the null passes on noise whenever a feature has heavy tails or one bad value | Medium | run, both builds; the lead's own run | older mechanism; worse with this change |
| [SPL-02](#spl-02) | The regressor's adaptive radius takes its scale from a non-robust sd over the first grace period; one bad value there can leave a stump for the whole stream | High | run, both builds; reproduced; the lead's own run | new; from the fix of [TREE-03](REVIEW-2026-12-11.md#tree-03) |
| [SPL-03](#spl-03) | The class-means test shortens the wait only at a leaf with one scored feature | Medium | run, both builds | new |
| [SPL-04](#spl-04) | The ANOVA's reference law does not hold at `delta = 1e-7` when a class is rare and the feature is skewed or sparse: 1% to 2.5% of noise leaves split | Medium | run, both builds; reproduced | new |
| [SPL-05](#spl-05) | A feature with few distinct values is re-bucketed at `0.25 sd` at the freeze although its values fit the slots exactly | Low | run, both builds; derived | new |
| [ENS-01](#ens-01) | `half_space_trees`' learned limits are the first window's minimum and maximum: one gross value there blinds the detector on that feature for the rest of the stream | High | run, both builds; reproduced; the lead's own run | new; from the fix of [TREE-08](REVIEW-2026-12-11.md#tree-08) and [RUN-09](REVIEW-2026-12-11.md#run-09) |
| [ENS-02](#ens-02) | The limits are learned once and nothing reports that the data has left them | Medium | run; reproduced | new |
| [ENS-03](#ens-03) | Under `window_size` with learned limits, every zero-weight row after the first period rebuilds the forest: 337 microseconds a row against 2 to 5 | Medium | run, both builds | new |
| [ENS-04](#ens-04) | The score is not free of the weights' scale at a tie of the stop rule | Low | run, both builds | older |
| [ENS-08](#ens-08) | A forest close to its byte cap builds the second window's reference from two rows scaled up to the window's weight | Low | run; read | new |
| [ENS-09](#ens-09) | The notice on explicit limits fires on a single value and advises the step that breaks the detector | Low | run | new |
| [ENS-05](#ens-05) | The pool's lean is an all-history least squares with no forgetting, beside a calibration that was given one | Medium | reproduced (not run on the library); read | new |
| [ENS-06](#ens-06) | The pool calibration's map has no class term | Low | reproduced (not run on the library) | new |
| [ENS-07](#ens-07) | The pool calibration's grid has no ceiling between 0 and 1/64, and its prior is not centred on the identity | Low | reproduced (not run on the library); derived | new |
| [BKR-01](#bkr-01) | The `krls` scale freeze trusts an independent-rows standard error; on persistent features it freezes a wrong scale for good and the default fits the mean again | High | run; the lead's own run | new; from the fix of [CEN-02](REVIEW-2026-12-11.md#cen-02) |
| [BKR-02](#bkr-02) | The bandit's `sigma_hat` counts the prior's misfit as noise, so exploration widens with the size of an effect common to all arms | Medium | run; derived | new; from the fix of [TREE-02](REVIEW-2026-12-11.md#tree-02) |
| [BKR-03](#bkr-03) | One early outlier, one rare-event feature or one constant feature holds the whole `krls` model silent | Medium | run; derived | new; from the fix of [CEN-02](REVIEW-2026-12-11.md#cen-02) |
| [BKR-04](#bkr-04) | `alpha="auto"` is the UCB1 schedule, not the width a LinUCB bound asks for; 1.4 to 2.1 times the regret of `alpha` 1 to 2 on a simulated problem | Medium | run, both builds; derived | new |
| [BKR-05](#bkr-05) | `kernel="poly"` with `gamma` unset is scaled but not centred, so a feature's level still breaks it | Low | run, both builds | older |
| [SHR-01](#shr-01) | The diagonal-target Ledoit-Wolf intensity counts the sampling variance of the diagonal, which that target never shrinks, so it over-shrinks | Medium | run; reproduced | new; from the fix of [COV-01](REVIEW-2026-12-11.md#cov-01) |
| [SHR-02](#shr-02) | With a `weight` column the default bins are sized from the unweighted size, so `mi_mm` over-corrects a little | Low | run | older; matters more now that `mi_mm` is the default |
| [RVL-01](#rvl-01) | `iv_floor` is a fraction of the noisy variance, so on a heavily noisy block `rcov`'s bandwidth is again a function of `n` alone | Medium | run; reproduced | new; from the fix of [VOL-01](REVIEW-2026-12-11.md#vol-01) |
| [RVL-02](#rvl-02) | The de-biased variance omits the two-scale estimator's small-sample factor, and is zero or negative by construction when `iv_stride <= noise_stride` | Low | run; derived | new |
| [RVL-03](#rvl-03) | The weight-ratio factor stops at `bv`: `tv` is still low by two parts in W, and `power_variation`'s bipower term now differs from `realized.bv` | Low | run, both builds | new |
| [RVL-04](#rvl-04) | The kurtosis factor is a raw fourth moment with no bound above, so one extreme return holds a real GARCH's Gaussian start back for tens of thousands of rows | Medium | run, both builds | new; the cost of the fix of [VOL-02](REVIEW-2026-12-11.md#vol-02) |
| [RVL-05](#rvl-05) | The jump test's remaining bias is not a count: stale prices given as zeros make `bns` reject almost surely | Medium | run, both builds; derived | older |
| [TKT-01](#tkt-01) | `gram.solve`'s singular test allows `k` units of rounding where a Gram over `n` rows carries about `0.3 sqrt(n)`, so an exactly collinear system is recognised only about half the time | Medium | run, both builds | new; from the fix of [PY-07](REVIEW-2026-12-11.md#py-07) |
| [TKT-02](#tkt-02) | The documented bandwidth rule's cap, `n / 4 - 1`, is one too high whenever `n` is a multiple of 4 | Low | run | new |
| [TKT-03](#tkt-03) | `center="first"` was never worse than `center=0.0` by more than 0.015 spreads and better by 8 to 12 on levels; the default keeps the side that fails silently | Medium | run | older default; the option is new |
| [CLK-02](#clk-02) | The clock-stamp pre-filter is not sound where a span equals `gap_cap`: the chunk is refused part-way with the bank broken | Medium | run, both builds; derived | new; from the fix of [HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05) and [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06) |
| [CLK-03](#clk-03) | The pre-filter gives up wherever a ring that keeps its rows across a capped gap has a span above `gap_cap` | Low | run, both builds | older cost; new limit |
| [CLK-04](#clk-04) | The widened sweep removes any file of the temporary's shape not modified for a week, including one a live writer still holds | Low | run, both builds | new |
| [CLK-05](#clk-05) | A refusal at the counter names "the calibration's clock rings" for a spec that has no calibration | Low | run, both builds | older |
| [PIN-01](#pin-01) | A state written by `52bab89` or `2e11f39` carries schema number 74 and no pins, so the load gives it today's defaults, silently | Medium | run, states of three builds; the lead's own run | new |
| [PIN-04](#pin-04) | A pinned default the builders will not take cannot be chosen at a load, though the load's notice says to give it | Low | run | new |
| [STC-01](#stc-01) | An older classifier-tree state is pinned to the "hoeffding" split test but not to the other three rule changes, so it continues as neither its own build nor the new one | Medium | run | new |

<a id="area-rdg"></a>
## Ridge and noise gate (RDG)

*6 findings. The area covers the noise gate's out-of-sample form, the relative ridge and `standardize`, in `ewridge`, `ar`, `huber` and `quantile`. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-rdg).*

<a id="rdg-01"></a>
### RDG-01: Default `quantile` gives a column that rarely moves a slope in the millions

- Severity: High      Confidence: high (the effect); medium (the mechanism)
- Checked: run (`rdg_sparse_flag.py` under both builds; `rdg_sparse_trace.py` at `2e0494b`)
- Where: `crates/rheon-core/src/robust.rs:3009-3060` (a column is kept when its scale over all
  rows is positive), `:2886-2945` (the system is the band's Gram in those scales, with the
  ridge alone added to the diagonal)
- What the code does: under the relative default (and under `standardize=True` on both
  builds) the scale of a column comes from every row the target learned on, while the Gram it
  divides is the band's. A flag that has fired once has a positive all-row scale, so the column
  is kept; if no row carrying it is in the band, its row of the scaled Gram is zero and its
  diagonal is the ridge factor alone, 1e-6. The solve returns a coefficient of order 1e6 with
  `support_coef` 0 for it, and the prediction is emitted.
- First principles: a column with no support in the system being solved is not identified by
  it; the library's own rule for that case is the dropped-column rule (coefficient 0). Dividing
  a right-hand side of ordinary size by a diagonal of 1e-6 instead scales any residue by 1e6.
  I did not trace the algebra of the non-zero right-hand side.
- Shows up when: `quantile(0.5)`, two Gaussian features and a Bernoulli(0.01) flag with true
  slope 1, noise sd 1, `half_life=100`, 200 streams of 800 rows. `2e0494b` default: largest
  flag slope 4.005e6; 153 of 200 streams hold a slope above 100 at some row; 575 of 159,000
  served rows are off by more than 10, the worst by 3.703e6. `2e11f39` default: largest slope
  35.61, 0 streams, 2 rows. `2e11f39` with `standardize=True`: 4.005e6, 153, 575, the same
  numbers. `2e0494b` with `ridge=1e-6`: 35.61 and 2 rows. Flag rate 0.05: 94 of 200 streams,
  2,220 rows. `half_life=inf`: 159 of 200, worst slope 4.286e6. One stream traced: the flag
  fires at row 25; from row 26 its slope reads 2.2783e6; at row 268, the next firing, the
  prediction is 3.70276e6 against a target of 1.707; the slope reads 1.30 from row 523. A
  notice fired in 14 of 300 streams (`rdg_notice_sparse.py`). `huber` (largest slope 40.86) and
  `ewridge` (5.3) are not affected.
- Better answer: in the scaled band system, keep a column only if the band's own Gram gives it
  a usable diagonal (`variance_is_usable` on the band's entry, the test the fallback branch at
  `:3051-3052` already applies); otherwise it takes the dropped-column rule. Until then, leave
  `quantile`'s default ridge absolute.
- Cost: one read and compare a column a solve; outputs move only on rows where the column has
  no band support. No state change.
- On record: the first entry claims the relative default for `quantile`; no entry mentions the
  band's support. Not a recorded decision.
- New or older: the defect is in the scaled path at `2e11f39` (`standardize=True`); this change
  made that path the default. A defect of the fix for [GLM-02](REVIEW-2026-12-11.md#glm-02).
- **The lead's note:** Run again with a script of the lead's own (`lead_rdg01.py`, under [The lead's scripts](#the-leads-scripts)), on a dummy that is 1 in about one row of 150 with a true effect of 2, 60 streams of 1,500 rows. At `2e0494b` a default `quantile(0.5)` holds a dummy slope above 100 at some row in 50 of the 60 streams, the largest 3.594e6, and 112 of 89,760 served rows miss by more than 10, the worst by 3.141e6; `quantile(0.9)` reads 46 of 60 and 6.854e6. With `ridge=1e-6` written the largest slope is 31.54 and no row misses by more than 10, and a default `huber` reads 38.17 and no row. At `2e11f39` all four read 31.54 and no row.

<a id="rdg-02"></a>
### RDG-02: The `sigma` deflator counts coefficients and reads Kish's size, so `sigma` reads low under a material ridge and under unequal weights

- Severity: Medium      Confidence: high
- Checked: run (`rdg_sigma.py` cases e, f, g under both builds); derived; `rdg_fold_sim.py`
- Where: `crates/rheon-core/src/ewridge/warmup.rs:187-262` (`eps^2 = 1 + p/(n_kish - p - 1)`,
  `p` the count of coefficients), `ewridge.rs:6050-6110` (the fold)
- What the code does: each squared residual is divided by `eps^2` before it is folded, with `p`
  the coefficient count whatever the ridge, and `n_kish` whatever the weights.
- First principles: for recursive least squares the error of row t before it is learned has
  variance `sigma^2 (1 + h_t)`, `h_t = x_t'(X'WX + P)^-1 x_t` up to the ridge's bias term. The
  count form is its mean only at equal weights, Gaussian features and no penalty. With a
  penalty the mean of `h_t` follows the effective degrees of freedom, well under `p`; with
  unequal weights it is below the equal-weight value at the same Kish size
  (`rdg_worstcase.py`: 0.31 to 0.81 of it on six profiles). Dividing by more than the truth
  makes `sigma` read low.
- Shows up when (ten features, noise sd 1, no decay, 2,000 streams, `2e0494b` against
  `2e11f39`): `ridge=10`: `sigma` median 2.387 against a realised error of 3.113 at row 23
  (rms `zscore` 1.380), 2.748 against 3.072 at row 80 (1.130), 2.941 against 3.108 at row 400
  (1.060); `2e11f39` read 3.115, with rms `zscore` 1.046, 1.001, 1.017. `ridge=1`: 1.740
  against 2.159 at row 23 (`zscore` 1.349); before 2.325 (0.995). Lognormal(1.5) weights at the
  default ridge: 0.926 against 1.190 at row 80 (`zscore` 1.318), 0.941 against 1.140 at row 160
  (1.231), 0.963 against 1.084 at row 400 (1.140). So z-scores run 5% to 38% large for hundreds
  of rows on these inputs. At equal weights and the default ridge the fold is right (row 80:
  1.071 against 1.069).
- Better answer: deflate each row by its own `1 + h_t`, which the solve's factor gives for one
  triangular solve on rows where a factor is current, and by the gate's own statistic (with
  `edf`, not the count) on the others. In simulation the per-row form reads 0.984 to 0.996 of
  the truth with t(3) features where the count form reads 1.023 to 1.031 (`rdg_fold_sim.py`).
- Cost: one triangular solve of size p on rows that already predict; `sigma`, `zscore`,
  `se_coef` and what reads them move during warm-up.
- On record: the second entry states the count form and claims "`sigma` and `zscore` on scale
  from the first fit"; that holds at equal weights with the default ridge only. This reopens the
  choice of `p` over `edf` in the fold, not the fold itself.
- New or older: arrived with this change; a defect of the fix for [RUN-02](REVIEW-2026-12-11.md#run-02).

<a id="rdg-03"></a>
### RDG-03: `se_coef` reads the predictive scale, so it runs up to 36% high through warm-up

- Severity: Low      Confidence: medium
- Checked: run (`rdg_sigma.py` case a under both builds); read
- Where: `ewridge.rs:6050-6110` (the reported `sigma` is `eps * sqrt(S)`), the readers of
  `sigma` for `se_coef`
- What the code does: the fold keeps the deflated scale `S`; the reported `sigma` multiplies
  the next row's `eps` back in, and `se_coef` reads the reported value.
- First principles: `eps * sqrt(S)` is the sd of the next row's error, which is what `zscore`
  needs. The sd of a coefficient is `sqrt(S)` times the root of the bread's diagonal; it has no
  factor for the next row's leverage.
- Shows up when (ten features, equal weights, Gaussian, 2,000 streams): `se_coef` over the sd
  of the coefficient across streams is 1.361, 1.217, 1.137, 1.087, 1.046 at rows 23, 30, 45,
  80, 160, beside `eps` of 1.414, 1.269, 1.155, 1.078, 1.037. At `2e11f39` the same ratio was
  4.08, 3.32, 2.68, 2.12, 1.68, so this is far better than before, and errs on the wide side.
- Better answer: `se_coef` and the Wald columns read `sqrt(S)`; `sigma` and `zscore` keep
  `eps * sqrt(S)`.
- Cost: none in time or state; `se_coef` falls by the factor `eps` during warm-up.
- On record: the second entry says `zscore`, `se_coef`, the drift scale and the conformal
  columns read the reported `sigma`. This reopens that for `se_coef` only.
- New or older: arrived with this change.

<a id="rdg-04"></a>
### RDG-04: The bound is the equal-weight worst case, and under decay or unequal weights it withholds fits whose error is 1.25 to 1.40 noise sds

- Severity: Medium      Confidence: high (the numbers); the remedy is derived, not built
- Checked: run (`rdg_gate_decay.py`, `rdg_weights.py` under both builds); `rdg_worstcase.py`
- Where: `crates/rheon-core/src/inflation.rs:68-80`, `ewridge.rs:3903-3975`,
  `crates/rheon-polars/src/stream/unmet.rs` (the warning's figures)
- What the code does: the gate reads `sqrt(1 + edf/(n_kish - edf - 1))` for every weight
  profile and compares it with `sqrt(2)`.
- First principles: at a given Kish size equal weights give the largest fresh-row variance (the
  entry says so, and it held on all eleven profiles of `rdg_worstcase.py`). For settled
  exponential weights the deterministic equivalent is `V = a/(1 - e^-a) - 1`, `a = 2p/n_kish`,
  and to second order `V = r + c r^2` with `r = p/n_kish`, `c = 3 - 2 S3 W / Q^2` (1 at equal
  weights, 1/3 under settled decay; `S3`, `Q`, `W` the sums of cubed, squared and plain
  weights). The bound reads 0.991 where the truth is 0.564 at a half-life of 8 rows and eleven
  coefficients.
- Shows up when (settled decay, rows 400-700, 300 streams, gate switched off to measure):
  ten features: half-life 5, 6, 7 rows are never served; realised rms error 1.404, 1.334, 1.284
  (theory 1.395, 1.329, 1.281); the gate's figure is 2.343, 1.750, 1.529. Three features:
  half-lives 2.5 and 3.0 were served on every row at `2e11f39` with realised 1.299 and 1.247
  and are never served at `2e0494b`. Thirty features: half-lives 16 and 20 never served,
  realised 1.342 and 1.271. Half-life 12 at thirty features is rightly shut (1.461). The
  warning at ten features and half-life 6 says "Its error_inflation is still 1.85 … or set
  max_error_inflation to 1.85 or more to accept this much estimation noise" where the noise
  measured is 1.334. Lognormal(1.5) weights without decay: the first served row comes after a
  median of 101 rows (58 to 213, 5% to 95%) with realised 1.187; 6% of streams are not served
  in 260 rows.
- Better answer: carry the sum of cubed weights (one more scalar beside the two the Kish size
  needs) and read `V = r + c r^2/(1 - r)`, capped by the present bound. At equal weights
  (`c = 1`) this is `r/(1 - r)`, the bound's own leading form. Under settled decay
  (`c = 1/3`), computed by hand at ten features: 0.76 at half-life 7 (measured 0.649, so
  served), 1.01 at half-life 6 (measured 0.78, still shut), 0.62 at half-life 8 (simulated
  0.564). It stayed above the truth at these three points; I have not proved it a bound, and
  the closed form above is the exact alternative when the weights are a settled decay.
- Cost: 8 bytes a Gram and one multiply-add a row; fits in that band start being served; saved
  states need the new sum (rebuildable only by replay).
- On record: the second entry records the bound as the chosen statistic and names equal
  weights as the worst case. This reopens that decision on the ground of what it withholds;
  `error_inflation_form="in_sample"` and a raised `max_error_inflation` are the recorded ways
  out, and the warning's own figure overstates what the second one accepts.
- New or older: arrived with this change (the three-feature rows were served before).

<a id="rdg-05"></a>
### RDG-05: The support notice cannot fire on a duplicated pair

- Severity: Low      Confidence: medium
- Checked: run (`rdg_notice.py` under both builds); derived
- Where: `crates/rheon-polars/src/stream/support_notice.rs:143` (`share >= 0.5` returns no
  notice)
- What the code does: it tests each coefficient's own share against 0.5.
- First principles: for two columns with correlation `1 - d` the penalised direction has share
  `d/(d + f)` and the other about 1; each coefficient's share is their mean, which tends to 0.5
  from above as `d` goes to 0. The threshold is the limit, so a pair never crosses it; three
  mutual duplicates tend to 1/3 and do.
- Shows up when: an exact duplicate under `half_life=inf` reads support exactly (0.5, 0.5) and
  no notice in `ewridge`, `huber` and `quantile`; a near duplicate (`1 - R^2` about 1e-8) reads
  0.5025 and no notice with or without decay; the exact duplicate at half-life 300 fires only
  because rounding left 0.499.
- Better answer: test the weakest direction, not the coefficient: fire when the smallest pivot
  of the factor of the scaled system is below twice the penalty on it (direction share under
  0.5). Not built or run.
- Cost: one compare a column at the rows where the notice is evaluated.
- On record: the first entry describes the 0.5 threshold; the notice text names a duplicated
  column as a cause.
- New or older: the threshold is older; the notice's reach without decay is new.

<a id="rdg-06"></a>
### RDG-06: `huber` and `quantile` still withhold every row when the weights are in small units

- Severity: Low      Confidence: high
- Checked: run (`rdg_scale.py` under both builds)
- Where: `crates/rheon-core/src/robust.rs:338` (`min_weight`) and the default it is given
- What the code does: the fit is the same at any weight unit (coefficients agree to 5e-15), but
  the output floor compares a sum of weights with a count.
- Shows up when: the same stream with weights times 1e-3: served share 0.999 at weight 1 and
  0.000 at 1e-3, in `huber` and `quantile`, on both builds, with one warning. `ewridge` serves
  0.997 at both at `2e0494b`.
- Better answer: the default floor of the robust family reads Kish's size, as `ewridge`'s first
  solve now does.
- Cost: none in state; fits with small-unit weights start being served.
- On record: the second entry's headline covers `ewridge`, `ar`, `vector_ar` and `hawkes`; the
  first entry claims default fits "equivariant across arbitrary feature scales …, target
  scales, and weight scales" for all three specs, which holds for the coefficients and not for
  what is served.
- New or older: older ([EWR-04](REVIEW-2026-12-11.md#ewr-04)'s shape, in the family that fix did not reach).

<a id="area-grd"></a>
## Grid selection, priors and the bounded fit (GRD)

*4 findings. The area covers grid selection's scoring memory, priors and their label timing, the bounded fit. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-grd).*

<a id="grd-01"></a>
### GRD-01: Under an infinite model memory the grid's score never forgets, so a ridge or feature-set grid keeps serving the slot that was best early for several times longer than its error says

- **Severity:** Medium. A default; the selection is right in the end, the cost is the stretch
  in between, which is where a grid under an expanding window is used.
- **Confidence:** High for the measurement (24 seeds, library equal to a numpy rebuild to the
  bit); medium for the size on other streams.
- **Checked:** ran `grid_fair.py` (part B) and `grid_catchup.py` under the after build:
  `half_life = inf`, 20 features that all matter, noise variance 1, 4,000 rows, 24 seeds; a
  feature-set grid (5 of the 20 against all 20) and a ridge grid (`1e-6` against `3`);
  rebuilt the score in numpy and tried other scoring rules on the same predictions.
- **Where:** `crates/rheon-polars/src/spec/warmup_rules.rs:226-246` (the default is infinite
  where no half-life is finite); the fold at `stream/selection.rs:41`.
- **What the code does:** with no finite half-life to read, each slot's score is the plain
  mean of all its squared out-of-sample errors since its first prediction.
- **First principles:** a slot with more freedom (more features, less ridge) starts worse and
  ends better. Its error at row n exceeds the noise by about `sigma² p / n`; the mean of its
  errors up to n exceeds it by about `sigma² p ln(n) / n`. A ranking on the mean therefore
  changes hands when the *sum* of the richer slot's early losses has been paid back, not when
  its current error is lower: the catch-up effect known from prequential model selection.
  The infinite memory is right for one slot's noise level; it is the wrong window for
  comparing two learning curves that cross.
- **Shows up when** (excess MSE over the noise, x1e-4, mean ± standard error over 24 seeds):

  | feature-set grid | rows 100-300 | rows 300-1000 | rows 1000-4000 | last row not on the big slot, median (quartiles) |
  |---|---|---|---|---|
  | fixed: 5 features | 1736 | 1872 | 1805 | |
  | fixed: 20 features | 1307 ± 182 | 283 ± 109 | 112 ± 47 | |
  | library, default (selected) | 1736 ± 204 | 1661 ± 124 | 555 ± 132 | 1,426 (910 to 2,201) |
  | library, default (averaged) | 1736 | 1640 | 551 | |
  | library, `selection_half_life = 100` | 1714 | 544 | 113 | 575 (482 to 704) |
  | rebuild, gain `min(1, 2/n)` | 1649 ± 174 | 333 ± 111 | 112 ± 47 | 320 (230 to 369) |
  | rebuild, gain `min(1, 3/n)` | 1492 ± 173 | 309 ± 111 | 112 ± 47 | 256 (196 to 358) |

  | ridge grid | rows 40-100 | rows 100-300 | rows 300-1000 | rows 1000-4000 | last row off the best slot |
  |---|---|---|---|---|---|
  | fixed: ridge `1e-6` | 5211 ± 610 | 1307 ± 182 | 283 ± 109 | 112 ± 47 | |
  | library, default (selected) | 8693 ± 630 | 5922 ± 480 | 1951 ± 644 | 394 ± 232 | 274 (179 to 419) |
  | rebuild, gain `min(1, 2/n)` | 6911 ± 628 | 1425 ± 178 | 283 ± 109 | 112 ± 47 | 80 (64 to 96) |
  | rebuild, gain `min(1, 3/n)` | 5977 ± 623 | 1347 ± 182 | 283 ± 109 | 112 ± 47 | 70 (54 to 88) |

  The big slot is the better one from about row 100; the default serves the small one until
  a median of row 1,426, and on at least one seed for the whole 4,000 rows. Over rows 300 to
  1,000 the selection's error is 17% above the noise where the better slot's is 3%. The
  average does no better than the selection (1640 against 1661): its weights use the same
  score.
- **Better answer:** where the scoring memory would be infinite, fold with a gain of
  `min(1, a/n)` on the slot's n-th scored row (weighted: `a w / W`, capped at 1), `a` of 2 or
  3, in place of `1/n`. Row i then has weight in proportion to `i^(a-1)`: the score's excess
  is `a/(a-1)` times the current excess whatever n is (2 or 1.5, against `ln n`), and the
  evidence still grows with n (Kish size `n (2a-1)/a²`: 0.75 n and 0.56 n), so the choice
  settles as it does now and `eta` can stay half that size. Nothing new is kept: the row
  count is already in the score. A finite default (say a fixed multiple of the first
  predicting row) would also cut the delay but stops the evidence growing.
- **Cost:** one branch in the fold; the meaning of the score under `half_life = inf` changes
  (bank format note), and a stream whose slots do not learn at different speeds gains
  nothing and loses a quarter to under a half of its evidence.
- **On record:** the grid entry states "infinite where every one is" as the chosen default.
  This reopens it with a measurement the entry does not have: its tests are all half-life
  grids under finite memories.
- **New or older:** the stated default is new with this change. Before it the ranking read
  each slot's `sigma²` at the model's own memory, also an infinite mean here, so the
  behaviour is probably older; the case was not run under the before build.

<a id="grd-02"></a>
### GRD-02: A half-life grid with an infinite member takes its scoring memory from the finite members only, so the infinite slot is judged on a window too short to see why it is better

- **Severity:** Low. The loss is 0.3 to 0.6% of the noise variance, a sixth to a third of what
  [STR-01](REVIEW-2026-12-11.md#str-01) cost; it is a default and an explicit `selection_half_life` removes it.
- **Confidence:** High for the selection (12 seeds, paired differences 5 to 24 standard
  errors from zero); for the average the drifting `[50, inf]` case shows no difference.
- **Checked:** ran `grid_inf_member.py` under the after build: grids `[50, inf]` and
  `[25, 100, 400, inf]`, constant coefficients and a slowly drifting slope, 12 seeds of 20,000
  rows; confirmed that the default names the same slot on every row as an explicit
  `selection_half_life` at the geometric mean of the finite members.
- **Where:** `crates/rheon-polars/src/spec/warmup_rules.rs:236` (`.filter(|h| h.is_finite())`).
- **What the code does:** the default memory is the geometric mean of the finite half-lives;
  an infinite member is left out of the mean. `[50, inf]` is scored at 50,
  `[25, 100, 400, inf]` at 100.
- **First principles:** the comment above the rule (`:247-251`) gives its reason: the centre
  of the grid is the memory whose worst mismatch to any member is least. Leaving the longest
  member out moves the centre to the short end, so the mismatch to the member the user added
  last is unbounded. On a memory of h_sel the gain of a long slot over one of half-life h in
  p coefficients stands out of the noise by about `sqrt(p h_sel / h) / 2` standard errors, so
  telling the infinite slot from the longest finite one needs a memory several times that
  half-life. The rule is also discontinuous: a member of 100,000 would give a memory of 562
  in the second grid, an infinite one gives 100.
- **Shows up when** (excess over the best fixed slot, x1e-4, mean ± standard error):

  | grid, stream | selected, default | selected, 8 x the longest finite | paired difference | averaged, default | averaged, 8 x | paired |
  |---|---|---|---|---|---|---|
  | `[50, inf]`, constant | 61.9 ± 2.3 | 2.0 ± 0.4 | 59.9 ± 2.5 | 43.2 ± 1.1 | 1.7 ± 0.2 | 41.5 ± 1.2 |
  | `[50, inf]`, drift 0.003 a row | 15.7 ± 9.2 | -18.9 ± 10.6 | 34.6 ± 6.2 | -33.3 ± 9.4 | -37.0 ± 9.3 | 3.7 ± 3.7 |
  | `[25, 100, 400, inf]`, constant | 34.5 ± 1.5 | 3.0 ± 0.5 | 31.5 ± 1.3 | 27.2 ± 0.7 | 2.3 ± 0.3 | 24.9 ± 0.6 |
  | `[25, 100, 400, inf]`, drift 0.003 | 34.0 ± 1.7 | 2.5 ± 0.3 | 31.6 ± 1.9 | 20.7 ± 1.6 | 0.7 ± 0.2 | 20.0 ± 1.5 |

  On `[50, inf]` with constant coefficients the default serves 12.5% of rows from the
  50 slot (0.4% at the longer memory). The longer memory is no worse on the drifting streams.
- **Better answer:** where the grid has an infinite member beside finite ones, default to a
  fixed multiple of the longest finite half-life (8 in the table) in place of the mean of the
  finite ones. More generally the same table says the centre of the grid is short whenever
  the longest member is the best one (`grid_long_best.py`, the entry's own grid 25 to 6,400,
  constant coefficients: 8.5 ± 0.3 at the default against 0.4 at a long memory), which argues
  for a default nearer the long end; that cost is small and the entry's choice is recorded.
- **Cost:** one line in the default; changes which slot a bank with such a grid serves.
- **On record:** the grid entry states "the geometric mean of the grid's finite half-lives".
  The entry gives no measurement of a grid with an infinite member.
- **New or older:** new with this change.

<a id="grd-03"></a>
### GRD-03: A label that never arrives still reaches the reader through a column `coef_prior`

- **Severity:** Low. Needs rows whose label time is null while the target is present, and a
  prior column fed from a fit that learns at once.
- **Confidence:** High that the cells move; medium that the rows are common in practice.
- **Checked:** `prior_causal.py`, pattern D1, under both builds: delays of 0/1/5/40 rows and
  four rows whose label time is null; the four targets perturbed.
- **Where:** `crates/rheon-polars/src/bank/prior.rs:617-620` (a row with no label time is
  skipped and does not move the newest label time).
- **What the code does:** the entry says a row whose label never arrives "is never learned
  and changes nothing", and the reader indeed never learns it. But the upstream fit that
  writes the column has learned it, and the next row whose label time is the newest seen has
  its value applied with that target inside.
- **First principles:** the rule that makes the column safe is "apply a value only when no
  label inside it is unknown". A label with no time is unknown at every time.
- **Shows up when:** before 1,564 cells of the reader moved with the four targets, after
  1,515 (first: the label of row 80, a cell of row 86).
- **Better answer:** one of two. State in the docstring that the column must not carry a
  target whose label time is null (the upstream can be given the same label clock). Or treat
  the column as unusable from such a row on, which costs the prior for the rest of the group
  and is probably too much; the documented limit is the proportionate answer.
- **Cost:** a sentence.
- **On record:** the entry's sentence quoted above; no test of a null label time beside a
  present target was found in the entry's list.
- **New or older:** older; survives this change's fix.

<a id="grd-04"></a>
### GRD-04: The delay-clock refusal compares for equality, so it also refuses the pairs in which the parent can only learn later, and settings that cannot act on the data

- **Severity:** Low. A refusal with a clear message; nothing wrong is computed.
- **Confidence:** High for what is refused; medium that the one-sided test is safe for every
  key (shown for `session_gap` and `weight` only).
- **Checked:** `causal_prior4.py`, `causal_prior2.py`, `delay_clock_pairs.py` and
  `weight_dir.py` (the parent-weighted direction of the earlier script alone) under both
  builds.
- **Where:** `crates/rheon-polars/src/bank/prior.rs:236-262` (`.filter(|(_, l, e)| l != e)`).
- **What the code does:** any difference in `session`, `session_gap`,
  `restart_after_step_back`, `on_step_back`, or `weight` where there is no clock, between two
  specs that both have an embargo, is refused.
- **First principles:** the defect was one-sided: the reader is early only where the parent's
  delay clock runs faster than the reader's. A parent whose clock can only run slower learns
  every label no earlier than the reader does.
- **Shows up when:** parent `session_gap` 1 with child 50 was accepted before with 0 early
  cells and is refused after; parent weighted with an unweighted child on a row embargo of 5: 0
  early cells before (the label first moves the child 5 rows on), refused after ("weight is
  "w" on "p" and none on "c""). Four pairs whose differing setting cannot act (a clock
  that never steps back, one session) were accepted before, moved the child exactly at the
  embargo, and are refused after.
- **Better answer:** keep the refusal for the keys where the direction is not obvious
  (`session`, `on_step_back`); for `session_gap` refuse only a parent's larger than the
  reader's, and for `weight` only an unweighted parent of a weighted reader. Or leave it and
  say in the message that equal settings are asked for, not proven needed.
- **Cost:** two comparisons and their tests.
- **On record:** the entry describes the refusal as written and that old state files still
  load; it does not claim the refusal is tight.
- **New or older:** new with this change.

<a id="area-lrv"></a>
## Long-run variances under a horizon, and the robust sandwich's bread (LRV)

*4 findings. The area covers long-run variances under a declared horizon, the window, and the sandwich's bread under a ridge. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-lrv).*

<a id="lrv-01"></a>
### LRV-01: Beside a `quantile` fit the bread's penalty is read 1.4 to 7 times too large, so `se_coef_*` on a ridge that matters went from 3 to 4 times too wide to 2.5 to 4 times too narrow

- Severity: High      Confidence: high on the size (run, both builds); medium on the cause (from
  the measurement and the module's own account; the fit's solve was not read)
- Checked: run (`quantile_pen.py`, `bread_models.py`; builds at `2e11f39` and `2e0494b`)
- Where: `crates/rheon-core/src/robust/bread_penalty.rs:11-19` (the reasoning), `:61` (the
  band `2h`), `:80` (`ridge * w * d2 / band`); `crates/rheon-core/src/sandwich.rs:1532`
  (the penalty divided by the density `f`).
- What the code does: for a quantile fit the bread is `B + λ W D / (2h f)`: the penalty over the
  band's width and then over the residual density. `2h f` is the share of rows inside the
  smoothing band, well below 1, so the penalty beside `B` is `λ W D` times the reciprocal of
  that share.
- First principles: the bread has to stand to the Gram as the fit's own penalty stands to the
  matrix the fit inverts. That ratio can be read off the fit: on uncorrelated unit-variance
  features a fit with penalty `P` shrinks each slope by `1 / (1 + P / e)`, `e` the Gram's
  eigenvalue. The library's quantile slopes shrink by 0.968, 0.905, 0.763 and 0.496 at ridge
  0.03, 0.1, 0.3 and 1, that is `1 / (1 + λ)` within 1% (0.971, 0.909, 0.769, 0.500), and the same at a noise
  scale of 1 or 5 and at `quantile_eps` 0.5 or 1.0. So the fit applies `P / e = λ`: its ridge
  sits on the means of the rows as the fit weighs them, whose Hessian is `f (B + λ W D)`, and
  the bread is `B + λ W D` with no band and no density in it. That form is also free of the
  target's scale, since the covariance still carries `1 / f²`. The module's account says the
  Gram's units were tried and "did not scale with the target"; what broke the scale there was
  the division by `f`, not the missing band.
- Shows up when: `quantile(ridge=...)` with `emit_robust_se` and a ridge that shrinks. 600
  streams of 600 rows, 4 uncorrelated unit features, the median, `half_life=inf`. Slopes'
  `se_coef_hc0` over the spread of the library's own slopes (the unpenalized reading is 1.16
  here on both builds, so 1.16 is "right" for this table):

  | ridge | `2e11f39` | `2e0494b` | bread's divisor read (before / after) | divisor the fit applies |
  |---|---:|---:|---:|---:|
  | 1e-6 | 1.164 | 1.164 | 1.00 | 1.00 |
  | 0.03 | 1.197 | 0.986 | 1.21 | 1.03 |
  | 0.1 | 1.277 | 0.747 | 1.71 | 1.11 |
  | 0.3 | 1.446 | 0.466 | 3.10 | 1.31 |
  | 1 | 2.021 | 0.255 | 7.93 | 2.02 |

  The divisor read is `1 + 7.0 λ` at every ridge (7.1, 7.1, 7.0, 6.9), the same at a noise
  scale of 5; `1 + 2.8 λ` at `quantile_eps=0.5` and `1 + 1.4 λ` at `quantile_eps=1.0`: the
  reciprocal of the band's share, as derived. On the first review's correlated design
  (`bread_models.py`, ridge 0.3, half-life 200) the slopes read 3.17-4.20 before and 0.25-0.33
  after, the same at the target times 100. A `t` read from these is 3 to 4 times too large.
- Better answer: add `ridge * w * d2` to the Gram as it is: no `/ band` in
  `robust/bread_penalty.rs:80` and no `1 / f` in `sandwich.rs:1532` for the penalty.
  Check it the way the table does: the bread's divisor must equal the reciprocal of the fit's
  own shrinkage.
- Cost: none in state or time. `quantile.se_coef_*` move wherever the ridge matters; at the
  default ridge nothing moves. No saved state is affected beyond what the sixty-sixth
  exception already moves.
- On record: the entry says "`quantile` it over its band's width `2h`, the units of its check
  loss, so its errors scale with the target", and the sixty-sixth exception names the form.
  This reopens that choice on the measurement above; the entry's own check ("held against
  statsmodels' sandwich at scikit-learn's `Ridge`") is of least squares, not of the quantile
  form.
- New or older: new with this change; a defect of the fix that answers [LIN-02](REVIEW-2026-12-11.md#lin-02).
- **The lead's note:** Run again with `lead_lrv01.py`: `quantile(q=0.25, emit_robust_se=True)`, three features of which two are correlated at 0.6, t(5) noise, 400 streams of 800 rows, no forgetting. The measure is the mean `se_coef_hc0` of a slope over the spread of that slope across streams, so 1 is right. At a ridge of 1e-6 both builds read 1.138, 1.152 and 1.061 on the three slopes. At ridges of 0.05, 0.2 and 0.5 the build at `2e11f39` reads 1.13 to 1.25, 1.27 to 1.59 and 1.57 to 2.17, and the build at `2e0494b` reads 0.76 to 0.85, 0.49 to 0.55 and 0.34 to 0.38. The title's "2.5 to 4 times too narrow" is the reviewer's design at ridges of 0.3 to 1; on this design it is 1.8 to 3 times at ridges of 0.2 to 0.5.

<a id="lrv-02"></a>
### LRV-02: A state saved by the builds at `52bab89` or `2e11f39` with any reader under a horizon is refused as "damaged" by `2e0494b`: the layout and the defaults moved under an unchanged schema number

- Severity: High by the repository's rule that a saved state always loads (the two saving
  commits were on `main` and never released; the released layout loads)      Confidence: high
- Checked: run (`lrv_state2.py`: states saved by the builds at `47f0246`, `52bab89` and
  `2e11f39`, loaded by `2e0494b`; `lrv_state.py`)
- Where: `crates/rheon-core/src/lib.rs:1371` (`SCHEMA_VERSION = 74`, the number `52bab89` and
  `2e11f39` already wrote); `crates/rheon-polars/src/spec/hac_kernel.rs:33-40` and `:78`
  (the default resolves to `"truncated"` for a spec with no pin);
  `crates/rheon-core/src/sandwich.rs:726` (a sandwich without the window's sums is not the
  shape of one with them); `crates/rheon-polars/src/stream.rs:1858` (the refusal's words).
- What the code does: a file of schema 73 or older is given the pin `hac_kernel="bartlett"` at
  the load. A file of schema 74 is taken as written under today's defaults. `52bab89` and
  `2e11f39` wrote schema 74 with Bartlett's sums only, so under a horizon the spec now asks for
  the window's sums, the state has none, and the load stops with "it is damaged, since its
  residual diagnostics ... are shaped for other features, lags or levels".
- First principles: a schema number identifies a layout and the defaults it was written
  under. This change moved both (the sandwich's `kernel` and window sums, the calibration's `lagged_w`,
  `rls`'s `faded`, the breaks' `w_ref`, and the default window) and kept the number, so the loader
  cannot tell an older file of the same number from a current one. The pin for schema 73 is
  decided by number; `bank/old_horizon.rs` already shows the other way, deciding by what the
  state holds.
- Shows up when: one diagnostic at a time (`emit_robust_se`, `emit_calibration`,
  `emit_specification`, `emit_breaks`), four ways to declare a horizon (`horizon_rows=5` with
  and without a clock, `embargo=5` in rows, `embargo=5.0` on a clock), 400 rows fitted, saved,
  200 more continued:

  | saved by | under a horizon (16 states) | no horizon (4 states) |
  |---|---|---|
  | `47f0246` (schema 73) | all load, with the notice that `hac_kernel` goes on at `"bartlett"` | all load, with notices for the other moved defaults |
  | `52bab89` (schema 74) | all 16 refused as damaged | all load, with no notice |
  | `2e11f39` (schema 74) | all 16 refused as damaged | all load, with no notice |

  The file is not damaged and nothing the user can write in a spec makes it load. The
  no-horizon column also shows that a schema-74 file from before this change gets no pin for
  any default this change moved (the `47f0246` files are told `ridge` and
  `error_inflation_form` go on at their saved values; the newer files are told nothing).
- Better answer: give this change its own schema number, so that a file at 74 takes the pins a
  file at 73 takes; or decide the `hac_kernel` pin by shape (a sandwich, calibration or breaks
  state under a horizon that holds no window sums was written under Bartlett's). At the least
  the refusal should say the file was written by an earlier build of the same schema, not that
  it is damaged.
- Cost: one schema bump and regenerated current fixtures; no output moves.
- On record: the sixty-eighth exception says "a file saved without it, a released one (72) or a
  kept one (73), loads pinned to `"bartlett"`" and does not mention files of schema 74 written
  before the change. The saved-state reviewer's area carries the general case; it is filed here
  because every horizon reader of this area is what trips it.
- New or older: new with this change.
- **The lead's note:** Counted Medium in this record's tables, not High: the two builds that wrote such states were on `main` and never released, and a state of the released layout loads. Where a state of either build is kept, it is High. Run again with `lead_states.py`: `rls` with `horizon_rows=3` and `emit_robust_se`, and `ewridge` with an embargo of 3.0 on the clock and `emit_breaks`. States of `47f0246` load with 1 and 3 notices and continue as the writer's. States of `52bab89` and of `2e11f39` are refused, both specs, with the message this entry quotes. `rls` with `emit_robust_se` and no horizon loads from all three builds with no notice. The same defect was also filed as [CLK-01](#clk-01) and as [PIN-02](#pin-02), which has the count over the whole catalogue.

<a id="lrv-03"></a>
### LRV-03: A Wald form takes the window's meat whenever it is positive definite beyond rounding, so a meat that is definite only by estimation noise is inverted: at 11 to 15 horizon-lengths of memory `breusch_pagan`'s far tail is 5 to 10 times Bartlett's

- Severity: Medium (narrow: a memory of few horizon-lengths, and the tail more than the 5%
  level)      Confidence: medium-high (run on the library; the remedy tried on a replica and by
  combining two library runs, not built)
- Checked: run (`lrv_level.py`, build at `2e0494b`, the three windows on the same streams);
  reproduced (`wald_rule.py`, numpy)
- Where: `crates/rheon-core/src/hac_kernel.rs:148` (`positive_definite`, a pivot above `√ε`
  of its diagonal entry); `crates/rheon-core/src/sandwich.rs:1584` (the switch);
  `sandwich.rs:1987` (`wald`); the callers `specification.rs:614` and `:634`, and the calibration.
- What the code does: a coefficient's variance is the larger of the window's and Bartlett's.
  A Wald form has no such floor: it reads the window's meat if its Cholesky pivots pass `√ε`,
  else Bartlett's. The test guards rounding only.
- First principles: the truncated window's meat is a difference of noisy positive terms. With
  a memory of `m` horizon-lengths its smallest eigenvalue relative to Bartlett's has a spread
  of order `1/√m` around 1, so at `m` near 10 it is often positive and small (below 0.2 of
  Bartlett's on 7 to 11% of streams in the replica, negative on 13 to 51%). A quadratic form
  through the inverse of such a matrix is unbounded, and the switch to Bartlett's happens only
  after the eigenvalue has crossed 0, so the statistic has a pole just before the switch. The
  scalar rule already in the code, the larger variance, is the smaller statistic; its matrix
  form is the window's meat floored by Bartlett's in the matrix order (the eigenvalues of
  `M_B^-1/2 M_W M_B^-1/2` below 1 raised to 1), which is continuous and needs no threshold.
- Shows up when: the memory holds about 10 to 15 horizon-lengths (800 quiet streams a cell,
  3 features, every null true; `lrv_level_kernels.b4.out`):

  | cell (h, half-life, feature AR) | field | Bartlett: past 5%, past 1%, q99, max | truncated (default): past 5%, past 1%, q99, max |
  |---|---|---|---|
  | 40, 150, 0.98 | `breusch_pagan` | 0.9%, 0.2%, 7.7, 17 | 4.1%, 2.1%, 15.7, 346 |
  | 40, 150, 0.5 | `breusch_pagan` | 0.0%, 0.0%, 5.4, 6.4 | 1.8%, 1.0%, 10.0, 27 |
  | 20, 100, 0.9 | `breusch_pagan` | 0.6%, 0.0%, 7.3, 9.6 | 2.2%, 1.0%, 11.1, 30 |
  | 20, 100, 0.9 | `ramsey_reset` | 1.4%, 0.4%, 6.5, 17 | 2.5%, 1.4%, 10.0, 29 |
  | 40, 150, 0.5 | `calibration_wald` | 0.0%, 0.0%, 4.0, 4.8 | 0.1%, 0.1%, 3.8, 19 |

  The 5% level stays at or under nominal because these tests are conservative to begin with;
  the 1% level reaches 1.0 to 2.1%, and the 99th percentile sits near `chi2(3)`'s 0.1% value
  (16.3), which matters to anyone who alarms on a strict threshold. At 144 horizon-lengths
  (h 10, half-life 500) the window is simply better (3.8% against 6.0%, q99 5.1 against 5.8)
  and nothing of this shows. The replica (`wald_rule.py`, a Wald of 3 slopes, 11
  horizon-lengths, feature AR 0.5): past `chi2`'s 1% value 15.8% Bartlett, 21.2% the code's
  rule, 14.0% the smaller of the two statistics, 10.2% the matrix floor; q99 24, 74, 23, 22.
- Better answer: read the Wald form through the meat floored by Bartlett's in the matrix
  order; or, at one more solve, take the smaller of the window's and Bartlett's statistics
  (Bartlett's alone where the window's meat does not factor). On the library's own streams the
  smaller of the two gives back Bartlett's tail in the short-memory cells (q99 5.4, 7.7, 7.0)
  and the window's level in the long-memory cell (3.8%, q99 5.1), with no threshold.
- Cost: one more `q × q` solve a read, or one symmetric eigen-decomposition of the meat; no
  state. `calibration_wald`, `breusch_pagan`, `ramsey_reset` move on rows where the two
  statistics cross.
- On record: the entry and the module say a Wald form reads Bartlett's "where the window's is
  not positive definite beyond its rounding", and give the `√ε` threshold a reason (a
  statistic that moved from 2.3 to 2,138 with the weights' scale). The statistical side of the
  same pole is not discussed. Not a recorded rejection.
- New or older: new with this change; a defect of the fix that answers [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04) and [LIN-03](REVIEW-2026-12-11.md#lin-03).

<a id="lrv-04"></a>
### LRV-04: `hac_kernel` is accepted and reads nothing where `robust_se_lags` or `robust_se_span` is the only reader

- Severity: Low      Confidence: high
- Checked: run (`kernel_api.py`, part (a), build at `2e0494b`)
- Where: `crates/rheon-polars/src/spec/hac_kernel.rs:24-31` (`hac_kernel_applies`), `:62-67`
  (`robust_se_window` is `None` under written lags), `:89` (the refusals).
- What the code does: the keyword is refused where no horizon is read. With `horizon_rows=5`,
  `emit_robust_se` alone and `robust_se_lags=10`, a horizon is read in the refusal's sense, the
  keyword is accepted, and `"truncated"` and `"bartlett"` give `se_coef_hac` equal to the bit.
- First principles: the project refuses a setting that cannot act; here the one reader that
  is on does not take it.
- Better answer: refuse `hac_kernel` when every reader that is on has its lags or span
  written; or say in the refusal's place that written lags stay Bartlett's.
- Cost: none.
- On record: the entry says written lags "stay Bartlett's"; the acceptance is not discussed.
- New or older: new with this change.

<a id="area-kal"></a>
## Kalman filter and smoothers (KAL)

*3 findings. The area covers the filter's ageing on every row and its cap at `p0`, the smoothers. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-kal).*

<a id="kal-01"></a>
### KAL-01: The cap at `p0` acts on each slot's diagonal entry, and a slot at the cap is not discounted at all, so with strongly correlated features the combinations the data does observe stop forgetting; and a long silence returns the prior's variances but keeps the last fit's correlations

- Severity: High      Confidence: high
- Checked: run (`collinear.py`, both builds; `ref_discount.py`), reproduced
  (`collinear_np.py`, `collinear_eig.py`), derived
- Where: `crates/rheon-core/src/kalman.rs:2640-2684` (`s_i = 1` where `P_ii >= cap`, else
  `min(f, sqrt(cap / P_ii))`), `:2470-2483` (`prior_cap`), `:2535-2631` (the fast path, the
  same rule); `python/rheon/_spec_kalman.py:71-83` and the entry's "so `P` stops at `p0` after
  long silences and matches exponentially weighted least squares".
- What the code does: over a clock step `d` each sized slot's row and column are scaled by
  `f = 2^(d / (2h))`, but never past the point where that slot's own variance reaches
  `p0` (in units of the noise), and a slot already there is not scaled at all.
- First principles: the half-life is a statement about information, direction by direction:
  every combination of coefficients should lose `2^(-d/h)` of what is known of it, and none
  should become less certain than the prior. A slot's diagonal entry is the sum of the
  variances of all the directions that load on it. With two features of correlation `rho` the
  difference `c1 - c2` is poorly observed and the sum `c1 + c2` well observed; the diagonal
  `P_11` is dominated by the difference. Under pure discounting the steady state is
  `P_ii = (2^(d/h) - 1) * VIF_i` (noise units, standardized features, `VIF_i = [G^-1]_ii =
  1 / (1 - R_i^2)`), so the cap binds whenever

      VIF_i > p0 / (2^(d/h) - 1)   (about 1.44 p0 h / d)

  that is at the default `p0 = 1` a variance-inflation factor above 14 at `h = 10` rows, 72
  at `h = 50`, 288 at `h = 200`. Once it binds, `s_1` and `s_2` are both about 1, and the
  scaling of rows and columns 1 and 2 applies to the sum direction as well: its variance
  `v_s` then grows a step only by the factor `cap / (cap - delta)` with `delta` about
  `v_s^2 z_s^2 / 2`, against a fall of `v_s^2 z_s^2` from the row itself, so `v_s` decays
  like `1/n`: the well-observed direction has no half-life left. The same mechanism, read at
  a gap: `S P S` with every slot at the cap leaves `P = p0 * C`, `C` the correlation matrix of
  the last posterior, not `p0 * I`. Where the coefficients' posterior correlation is `-rho`,
  the sum direction comes back from any silence with variance `(1 - rho) p0`.
- Shows up when: `collinear.py`, `y = b (x1 + x2) + e`, `b` steps from 1 to 2 after `T0` rows;
  fraction of the step recovered by `(c1 + c2) / 2`, mean of 8 streams. `kalman` at its
  defaults (standardize, intercept, `p0 = 1`) under `2e11f39` / under `2e0494b` /
  `rls(half_life=h)` under `2e0494b`:

  | `rho` (VIF) | `h` | `T0` | after `h` rows | after `3h` rows |
  |---|---|---|---|---|
  | 0.9 (5.3) | 10 | 3,000 | 0.522 / 0.417 / 0.395 | 0.948 / 0.875 / 0.866 |
  | 0.99 (50) | 10 | 500 | 0.496 / 0.137 / 0.396 | 0.862 / 0.373 / 0.816 |
  | 0.99 (50) | 10 | 3,000 | 0.521 / 0.134 / 0.382 | 0.957 / 0.407 / 0.867 |
  | 0.99 (50) | 50 | 3,000 | 0.608 / 0.489 / 0.493 | 0.924 / 0.852 / 0.855 |
  | 0.999 (500) | 10 | 3,000 | 0.519 / 0.014 / 0.378 | 0.959 / 0.055 / 0.868 |
  | 0.999 (500) | 50 | 500 | 0.561 / 0.104 / 0.449 | 0.914 / 0.304 / 0.847 |
  | 0.999 (500) | 50 | 3,000 | 0.606 / 0.094 / 0.490 | 0.923 / 0.257 / 0.855 |

  Below the threshold the new filter equals `rls` to three digits; above it, it has recovered
  a third to a thirtieth of what the half-life promises, less the longer the stream has run,
  and the build before the change did not have the defect. Without standardization or
  intercept the library equals the numpy re-implementation of the rule to 3e-12 over every
  run (`collinear.b4.out`, last column), so this is the rule, not an accident of the code.
  `p0 = 100` (run without standardization or intercept) removes it in every cell (equal to
  `rls` to three digits). After a silence
  (`collinear_eig.py`, a gap of 100 half-lives after 1,500 rows): variance of the sum
  direction over `p0`: `rho = 0.9`: 0.10 to 0.13; 0.99: 0.010; 0.999: 0.0011; and
  `ref_discount.py` part E: two independent features, any gap from 1e4 to 1e8 at `h = 8`:
  first gain 0.4109 where the prior alone gives 0.5026.
- Better answer: bound directions, not slots. For one half-life: `P- = Q min(L f^2, p0) Q'`
  with `P = Q L Q'` (each eigen-direction discounted, none past `p0`; an eigenvalue already at
  or above `p0` left alone). `collinear_eig.py`: the step recovered after `h` rows is 0.48 to
  0.51 in all eight cells, where the diagonal cap gives 0.024 to 0.19 in the binding ones, and
  the sum direction returns to `p0` after the silence. It is exact over a split gap for the
  same reason the present rule is (the eigenvectors do not move under it). Equivalent in
  effect, and exactly `ewridge`'s model: forgetting toward the prior in the information form,
  `(P-)^-1 = 2^(-d/h) P^-1 + (1 - 2^(-d/h)) I / p0` (`collinear_np.py`, column "stab": within
  0.03 of the uncapped fit in every cell). Keep the present O(k) fast path (no diagonal would
  pass the cap: scale by `f`), and take the eigen step only on the rows that now take the
  per-slot branch. Until then: say in the builder's text that `p0` must exceed
  `VIF * (2^(d/h) - 1)` for the half-life to hold, and raise a notice when the per-slot branch
  binds on observed rows for longer than a half-life.
- Cost: no state. The eigen step is O(k^3) on the rows where a diagonal would pass the cap; in
  the binding steady state that is every row (for `k = 20` several microseconds against the
  entry's 0.69). Outputs move only where the cap binds. No schema change.
- On record: the cap, in this per-slot form, is what [TS-01](REVIEW-2026-12-11.md#ts-01)'s own "Better answer" proposed
  ("Cap each slot's aged variance at its prior ... by scaling row and column `i`"), and the
  runs record noted that the cap was not tested. The owner implemented it as proposed. This
  finding corrects that proposal: the first review bounded the unobserved direction and did
  not ask what the bound does to an observed direction that shares a slot with it.
- New or older: arrived with this change (a defect of the fix of [TS-01](REVIEW-2026-12-11.md#ts-01)).
- **The lead's note:** Run again with `lead_kal01.py`: two features correlated at `rho` and a third independent, `y = b (x1 + x2) + g x3 + e`, with `b` and `g` stepping from 1 to 2 at row `T0`. The measure is the share of each step recovered `h` and `3h` rows later by `kalman(coef_half_life=h)` at its defaults and by `rls(half_life=h)`, mean of 6 streams. At `rho` 0.995, `h` 20 and `T0` 2,000, `kalman` at `2e0494b` has recovered 0.196 and 0.423 of the step in the direction the two features share, where `rls` has 0.553 and 0.861 and `kalman` at `2e11f39` had 0.691 and 0.946. On `x3` it reads 0.517 and 0.890 against `rls`'s 0.519 and 0.899. With `T0` at 400 it reads 0.129 and 0.410 against `rls`'s 0.399 and 0.877. At `rho` 0.5, and at a half-life of 200, `kalman` and `rls` agree to three decimals.

<a id="kal-02"></a>
### KAL-02: A state saved by an older build during a run of null targets loses the ageing that run was owed

- Severity: Low      Confidence: high
- Checked: run (`xload.py save` under `2e11f39`, `xload.py cont` under `2e0494b`), read
- Where: `crates/rheon-core/src/kalman.rs:1210-1235` (`elapsed` kept only as a loaded field),
  `:1370-1376` and `:1415-1429` (it seeds `moments_gap` and `observed_at_instant`, nothing
  else); `docs/records/STATE-CONTINUATION.md`, the seventy-third exception.
- What the code does: the older build deferred the charge for rows without a target in
  `elapsed` and applied it at the next observation. The new build ages `P` on every row and,
  on loading an older state, reads `elapsed` for two flags and drops it. The clock that had
  run since the last observation is never charged.
- First principles: the new law is multiplicative over any split of the clock, so the owed
  ageing is one call: discount `P` by `elapsed[pi]` at the load. Dropping it treats the null
  run as if it had taken no time, which is the one thing the new law says it must not.
- Shows up when: 400 dense rows, 50 rows with a null target, save under `2e11f39`, continue
  under `2e0494b` (`h = 50`, no clock). Information kept across the null run, read from the
  first gain: the new build over the whole stream 0.4931 (`2^(-51/50)`); the older state
  continued by the new build 0.9828; first gain 0.00142 against 0.00282. The loss scales with
  the run (derived, not run: after 500 null rows the state keeps all of what should be
  `2^(-10)`, about 0.001, of it). It happens once, at the first load of each such state.
- Better answer: in the loader, where `elapsed[pi] > 0`, apply `apply_discount_in` (or `q * d`
  with the Ornstein-Uhlenbeck factor under explicit `q`) over `elapsed[pi]` before dropping
  the field; add the case to the kept-fixture test.
- Cost: a few lines on a cold path; the continuation of such states moves (toward the new
  build's own whole-stream numbers).
- On record: the exception says older states "continue under the new transition law" and
  that `elapsed` is dropped; it does not say the pending clock is forgiven.
- New or older: arrived with this change.
- **The lead's note:** Counted Medium in this record's tables, not Low, on the width that [PIN-03](#pin-03) found with a design of its own: a state of any of the three earlier builds, any form of `kalman`, and a save that falls after one or more rows with a null target, with the covariance at 0.25 of what it should be after 40 such rows at a half-life of 20. Not run by the lead.

<a id="kal-03"></a>
### KAL-03: Under `q` with a reversion far below the clock step the stream is null to its end under `below_warm_rows`; and two kinds of null prediction still carry no reason

- Severity: Low      Confidence: high
- Checked: run (`gap205.py`, `reason.py`, `qd.py`, both builds)
- Where: `crates/rheon-core/src/kalman.rs:4003-4009` (`own_reason`), the refusals in
  `python/rheon/_spec_kalman.py`.
- What the code does: (1) `q` with `revert_half_life <= 1e-3` on unit steps: 600 of 600
  predictions null; the reasons are `below_min_weight` and then `below_warm_rows` to the last
  row, where under `coef_half_life` the same reversion now predicts after 4 rows. (2) With
  `min_weight = 0` the first row's prediction is null with a null `withheld_reason`, in
  every form tried (standardized or not, `q` or `coef_half_life`, `obs_var`, square root);
  `rls` does the same. (3) A row with a null feature has a null prediction and a null reason
  (27 of 31 null predictions in `reason.py`).
- First principles: a reason that names a warm-up should be one that can end; a reversion
  whose per-step factor underflows forgets everything each step, so either it predicts its
  target (as the `coef_half_life` form now does) or the spec is refused. And the entry's
  sentence is a contract the output can be tested against: "every null prediction emitted by
  `kalman` ... carries a non-null `withheld_reason`".
- Shows up when: unit mistakes in `revert_half_life` (seconds for nanoseconds); `min_weight =
  0`; null features.
- Better answer: refuse, or warn at the call, a `revert_half_life` whose `2^(-d/r)` underflows
  at the clock's step ([GAP2-05](REVIEW-2026-12-11.md#gap2-05) (d)); give the row before any learned row and the null-feature
  row a reason (`below_warm_rows` and a reason for an unscorable row), or narrow the sentence.
- Cost: text and one or two reasons; no state.
- On record: the entry, as quoted. (2) and (3) are older and shared with other models.
- New or older: (1) is what is left of [GAP2-05](REVIEW-2026-12-11.md#gap2-05) (c) after its fix; (2) and (3) older.

<a id="area-seq"></a>
## Breaks and correlation change (SEQ)

*3 findings. The area covers the sequential correlation-change test, the breaks' statistics. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-seq).*

<a id="seq-01"></a>
### SEQ-01: A stable pair with |ρ| near 1 is flagged in most unchanged cycles, because only the monitored side's correlation is capped

**Severity:** Medium (High for a user who monitors near-duplicate columns, such as two quotes of one instrument).

**Confidence:** High.

**Checked:** run, both builds (`seq_highcorr.py`); mechanism derived by hand from the code and matched to the run.

**Where:** `crates/rheon-core/src/corrchange.rs:2534` (`let cap = 1.0 - 0.5 / kf`) and `:2563-2564` (`let rho = r_raw.clamp(-cap, cap); let z = libm::atanh(rho) - mon.z_level[idx];`).

**What the code does.** On monitored row k the monitored correlation is clamped to ±(1 − 1/(2k)) before Fisher's transform, so its z is at most ½ ln(4k − 1). The history's level is not clamped. Where the pair's true |ρ| is above the cap, a stable pair shows a difference that is the cap's own. At ρ = 0.999, m = 250, k = 20: the history's z is 3.80, the monitored z is capped at 2.185, and the statistic is (17/√247)(3.80 − 2.185)/1.069 = 1.63 against a critical value of 1.585.

**First principles.** The cap exists so that a perfectly collinear monitored block has a finite z. A bound applied to one side of a difference is a bias in the difference. Under no change both sides estimate the same ρ, so whatever limit of resolution row k imposes should be imposed on both.

**Shows up when.** Share of unchanged cycles flagged, one pair, level 0.05, Gaussian rows, 500 streams (100 at m = 1,000), after build; the before build gives the same within sampling error:

| true ρ | m = 40 | m = 100 | m = 250 | m = 1,000 |
|---|---|---|---|---|
| 0 to 0.99 | 0.026 to 0.070 | 0.026 to 0.070 | 0.026 to 0.070 | 0.026 to 0.070 |
| 0.995 | 0.400 | 0.148 | 0.038 | 0.070 |
| 0.999 | 0.944 | 0.944 | 0.936 | 0.940 |
| 0.9999 | 0.944 | 0.936 | 0.936 | 0.960 |

At 0.999 the median flag lands on monitored row 10, 13, 20 and 48. A pair at ρ = 0.99995 flags even at level 1e-9 (largest statistic 4.43). The threshold is where 1/(2k) at the first few monitored rows exceeds 1 − |ρ|: roughly |ρ| above 0.99 at short histories, 0.995 and up at long ones.

**Better answer.** Clamp the history's level to the same row cap inside the difference: `z = atanh(clamp(r_k, ±cap_k)) − atanh(clamp(ρ_h, ±cap_k))`. Then a stable high correlation reads 0 until row k can resolve it, a fall from 0.999 to 0.9 still reads its full size, and nothing moves where |ρ_h| is under the cap (every cell at ρ ≤ 0.99 above). The alternative, a wider cap, only moves the threshold.

**Cost.** One `tanh` or a stored ρ_h per pair, one clamp and one `atanh` a row for pairs above the cap only. Numbers move only for pairs with |ρ_h| > 1 − 1/(2k).

**On record.** Not found. The reference page's words on collinear monitored rows (`python/rheon/_spec_changepoint.py:1214`) cover the exactly collinear branch, not this one.

**New or older.** Older; the rewrite of the statistic in this change kept the line.

**The lead's note:** Counted Medium, the lower of the reviewer's two.

<a id="seq-02"></a>
### SEQ-02: On a nearly collinear pair every monitored row re-reads all monitored rows, so a cycle costs quadratic time

**Severity:** Medium (performance; a defect of the [RUN-04](REVIEW-2026-12-11.md#run-04) fix).

**Confidence:** High.

**Checked:** run, both builds (`seq_cost2.py`); `fast_xi2_accuracy.py` without the library.

**Where:** `crates/rheon-core/src/corrchange.rs:2583` (`if omr2_k > 1e-3 { ... } else { mon_xi2_scaled(...) }`) and `:2370`.

**What the code does.** The monitored side's variance comes from online co-moments in constant time while 1 − r² > 1e-3. At or under 1e-3 (|ρ| ≥ 0.9995) it calls a two-pass routine over every monitored row of the cycle, on every row. The routine's own comment says it is invoked "only when" the fast form overflows or nears collinearity, and the entry describes the monitored moments as tracked "in O(1) per row".

**First principles.** The fast form is a difference of fourth moments that cancels as r → 1, so a guard is right. Its place should be where rounding reaches the estimate's own sampling error, and what lies beyond it should not cost more than the history-scale form the exactly collinear branch already uses.

**Shows up when.** One cycle after a 1,000-row history, flags suppressed, nanoseconds per monitored row:

| monitored rows | before, ρ = 0.9997 | after, ρ = 0.5 | after, ρ = 0.9997 | after, whole run |
|---|---|---|---|---|
| 5,000 | 841 | 964 | 44,845 | 0.22 s |
| 10,000 | 644 | 691 | 89,826 | 0.90 s |
| 20,000 | 577 | 733 | 175,591 | 3.5 s |
| 40,000 | 587 | 1,001 | 352,765 | 14.1 s |

The before build takes 0.023 s for the last row of the table. A cycle of this length needs a pair that does not flag; with [SEQ-01](#seq-01) unfixed most such pairs flag within 50 rows and restart, which hides this cost. Fixing [SEQ-01](#seq-01) exposes it.

The threshold is about 100 times more cautious than rounding needs. Relative error of the fast form against a 50-digit two-pass value at 5,000 / 20,000 rows: 1 − r² = 1e-3: 1e-8 / 4e-9; 1e-4: 2e-7 / 3e-6; 1e-5: 3e-5 / 8e-5; 1e-6: 7e-4 / 1e-3; 1e-7: 0.37 / 0.45.

**Better answer.** Move the switch to 1e-5 (rounding at most 1e-4, far under the variance estimate's sampling error), and under it use the history's scale as the 64ε branch does, or recompute the two-pass value only when the row count has doubled since the last recompute, which makes the total linear.

**Cost.** A constant and a few lines; statistics move only for pairs with 1 − r² between 1e-5 and 1e-3, by the fast form's rounding.

**On record.** Not found; the entry and the code comment say the opposite.

**New or older.** New in this change.

<a id="seq-03"></a>
### SEQ-03: `cusum_sq`'s 0.135% a tail holds for Gaussian rows at equal weights only; the reference page states it without the condition

**Severity:** Low.

**Confidence:** High for the rates; medium for the remedy.

**Checked:** run, both builds (`cusq_null.py`, `lib_null_rates.py t5`); `hbe_replica.py` without the library.

**Where:** `crates/rheon-core/src/breaks.rs:727-772`; `docs/DIAGNOSTICS.md:295` ("both `> +3` and `< −3` hold near the normal's `0.135%` per tail from the first row").

**What the code does.** It matches two moments of the weighted mean square to a chi-square. Where the weights on the squares are uneven (row weights, or the exponential memory itself) or the rows are heavy-tailed, the true law has a longer upper tail and a shorter lower tail than the matched chi-square.

**First principles.** Two moments fix a chi-square; a weighted sum of chi-squares has a third cumulant of its own. A score that claims a tail probability of 1 in 740 depends on that third cumulant.

**Shows up when.** Share of clean rows past +3 / under −3 on rows 300 on, per cent, nominal 0.135 each, before → after (2,000 streams):

| rows | half-life 2 | half-life 5 | half-life 20 | default |
|---|---|---|---|---|
| lognormal row weights | 1.407 / 0.000 → 0.326 / 0.017 | 1.268 / 0 → 0.431 / 0.018 | 1.126 / 0 → 0.543 / 0.020 | 0.891 / 0 → 0.533 / 0.037 |
| two-point row weights | 1.559 / 0.013 → 0.333 / 0.227 | 1.120 → 0.202 / 0.099 | 0.946 → 0.240 / 0.006 | 0.786 → 0.258 / 0.006 |
| t(5) | 2.758 / 0 → 0.885 / 0.015 | 2.368 / 0 → 0.827 / 0.022 | 1.368 → 0.584 / 0.038 | 0.989 → 0.493 / 0.046 |
| t(3), upper | 4.073 → 1.601 | 3.682 → 1.469 | 2.738 → 1.223 | 2.473 → 1.166 |
| Laplace, upper | 3.529 → 1.086 | 2.555 → 0.808 | 1.126 → 0.419 | 0.725 → 0.348 |
| `horizon_rows=5`, upper | 0.477 → 0.073 | 0.640 → 0.132 | 0.662 → 0.183 | 0.559 → 0.176 |

Every cell is better than before. Under row weights the upper tail is still 2 to 4 times nominal and the lower a tenth to a seventh; on heavy-tailed rows 3 to 12 times.

**Better answer.** State the condition on the page: the two tails are nominal for Gaussian rows with equal row weights, and the upper tail runs over under uneven weights or heavy tails, with these rates. A three-cumulant match was tried as a replica and is not a clean remedy: it brings the upper tail to 0.14% to 0.18% but breaks the lower (0.4% to 7.7% under −3 at half-life 5, against 0.001% to 0.02% for the present form).

**Cost.** Two sentences on the page.

**On record.** In part: the page says "slightly conservative under `breaks_half_life <= 5`", which is the lower side at equal weights. The upper side under row weights and heavy tails is not stated.

**New or older.** Older in substance (the linear form was worse everywhere); the page's unconditional sentence is new.

<a id="area-drf"></a>
## Drift detectors, `bocpd` and `gmm` (DRF)

*6 findings. The area covers the drift detectors' default thresholds, `bocpd`, `gmm`. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-drf).*

<a id="drf-01"></a>
### DRF-01: Page-Hinkley's default threshold is the constant 8.0 whatever `drift_delta` and `cap` are, while the CUSUM default beside it is re-derived from `drift_delta`; at `drift_delta=0.1` the library flags a healthy Gaussian stream once per 1,916 rows (the no-decay formula: once per 300)

- Severity: Medium      Confidence: high
- Checked: run (`ph_delta_lib.py`, both builds) and derived (`ph_delta_theory.py` -> `ph_delta_theory.out`, the code's own closed form re-evaluated by quadrature; `ph_theory.py` section 2 confirms the formula by simulation to 1 to 3% at thresholds 3 to 6.3)
- Where: `crates/rheon-polars/src/spec/pinned.rs:1787-1819` (`drift_threshold_or_default`: the CUSUM branch calls `cusum_threshold(1e-4, delta)`, the Page-Hinkley branch returns `DEFAULT_PAGE_HINKLEY_THRESHOLD` unless `false_alarm_rate` is given), `crates/rheon-core/src/drift/calibrate.rs:33-38` (the pair `cap = 4.0`, `threshold = 8.0`, "paired with ... `delta = 0.5`")
- What the code does: with `drift_kind="cusum"` and no threshold, `h` is solved from Siegmund's formula at the spec's own `drift_delta`, so the default holds `1e-4` at any `drift_delta`. With `drift_kind="page_hinkley"` (the default kind) and no threshold, the threshold is 8.0 at any `drift_delta` and any `cap`.
- First principles: the false-alarm rate of a one-sided sum with negative drift is `exp(-theta* thr) / C0`, `theta*` the positive root of `E exp(theta (min(|Z|, cap) - E min(|Z|, cap) - delta)) = 1` (the code's own `page_hinkley_wald_exponent`, `C0 = 5.56`). `theta*` is close to linear in `delta` near 0: 0.498 at 0.1, 1.103 at 0.25, 1.907 at 0.5, 3.283 at 1.0 (cap 4). A threshold that is right at one `delta` is therefore wrong by an exponential factor at another. The 8.0 was chosen, and measured, at 0.5 only.
- Shows up when: a user lowers `drift_delta` and leaves the threshold alone. That is the natural move, because at 0.5 Page-Hinkley cannot see a mean shift under 1.18 sd or an sd factor under 1.63 at any threshold ([DRF-03](#drf-03)). Implied Gaussian rate at threshold 8, cap 4 (rows per false flag in brackets), beside the CUSUM threshold the code derives at the same `delta`:

  | `drift_delta` | `theta*` | Page-Hinkley rate at 8.0 | threshold that keeps the default's own 4.25e-8 | CUSUM `h` derived for 1e-4 |
  |---|---|---|---|---|
  | 0.1 | 0.498 | 3.3e-3 (299) | 30.6 | 28.9 |
  | 0.2 | 0.916 | 1.2e-4 (8,430) | 16.7 | 17.3 |
  | 0.25 | 1.103 | 2.7e-5 (37,700) | 13.8 | 14.5 |
  | 0.5 | 1.907 | 4.25e-8 (23.5 million) | 8.0 | 8.05 |
  | 1.0 | 3.283 | 7.1e-13 | 4.65 | 4.13 |

  The same holds for `cap`: `drift_options={"cap": float("inf")}` alone keeps threshold 8, which is the uncapped setting the review's run measured at 76.6 false flags per 100,000 rows on Student-t(3) residuals (`reg03_far.py`, "page_hinkley threshold 8, Student-t 3").
- Run on the build at `2e0494b` (`ph_delta_lib.py` -> `ph_delta_lib.b4.out`; half-life 200, 500,000 healthy Gaussian rows a cell, only `drift_delta` set). False flags per 100,000 rows, Page-Hinkley / CUSUM: `drift_delta` 0.1: 52.2 (one per 1,916 rows) / 10.0; 0.2: 3.4 / 7.4; 0.25: 1.0 / 7.6; 0.5: 0 / 9.4; 1.0: 0 / 9.8. CUSUM holds its 10 per 100,000 at every `drift_delta`; Page-Hinkley moves from none in 500,000 rows to one per 1,916. The library's rate at 0.1 is about a sixth of the no-decay formula's 335 (the decaying mean damps long excursions, [DRF-04](#drf-04)), so the table above is an upper bound at this half-life and closer at longer ones. At `2e11f39` (`ph_delta_lib.b3.out`, threshold 20, uncapped) the same cells gave 0.4, 0, 0, 0, 0.
- Better answer: resolve the Page-Hinkley default as the CUSUM default is resolved, from a rate: `thr(delta, cap) = (ln(1/r0) - ln C0) / theta*(cap, delta)` with `r0` the rate the default was chosen at (`exp(-8 theta*(4, 0.5))/5.56 = 4.25e-8`). It returns 8.0 exactly at the defaults, so no default output moves, and it is one call of a function the module already has. For `cap = inf` without a threshold, either refuse (the heavy-tail safety the pair was chosen for is gone) or say so in the option's text.
- Cost: no state, nothing per row (a setup-time root find that already exists). Outputs move only for specs that set `drift_delta` or `cap` and no threshold. A saved state keeps its stored threshold.
- On record: the changelog entry "Page-Hinkley caps its increment score ..." gives the pair as the default "with `drift_delta=0.5`" and derives CUSUM's from `drift_delta`; the asymmetry is not discussed. Not a reopened decision.
- New or older: at `2e11f39` the Page-Hinkley default was also a constant (20), so the dependence on `drift_delta` is older; what is new is that the constant is now low enough for it to bite (at 20, `drift_delta = 0.1` gave 0.4 flags per 100,000 rows in `ph_delta_lib.b3.out`; at 8 it gives 52.2, and the formula 335), and that the CUSUM branch beside it now does the derivation.

<a id="drf-02"></a>
### DRF-02: The shared `false_alarm_rate` is a rate for white Gaussian residuals only; at a lag-1 autocorrelation of 0.3 the new CUSUM default realizes about 17 times its target (one false flag per 550 to 600 rows), and the detectors' defaults now differ most in how they take serial correlation

- Severity: Medium      Confidence: high
- Checked: run (`far_lib.py`, both builds) and reproduced (`ph_theory.py` sections 4 and 5 -> `ph_theory.out`: numpy re-implementation of both recursions, the scale an EW root mean square at the model's half-life, about 1e8 rows a cell)
- Where: `crates/rheon-core/src/drift/calibrate.rs:179-239` (`cusum_threshold`, Siegmund for independent `N(0,1)` increments), `:163-177` (`page_hinkley_threshold`), `crates/rheon-core/src/drift/detector.rs:84-104` (CUSUM is fed the signed `r / scale`, Page-Hinkley `|r| / scale`), `docs/DIAGNOSTICS.md:398-408` (the table of realized rates: Gaussian and Student-t(3) only)
- What the code does: turns a per-row rate into a threshold under the assumption that the standardized residuals are independent standard normals. The residual's serial correlation does not enter.
- First principles: for a sum of increments with drift `-k` the false-alarm rate goes as `exp(-theta h)` with `theta = 2k / v`, `v` the increments' long-run variance. Residuals with lag-1 autocorrelation `rho` and unit marginal variance have `v = (1 + rho)/(1 - rho)`: 1.86 at 0.3, 4 at 0.6. The exponent, not the prefactor, is divided by `v`, so the realized rate is the target raised to a power near `1/v`, and the ratio to the target grows as the target falls. The signed CUSUM takes the whole of `v`; Page-Hinkley sums `|z|`, whose serial correlation is about `rho^2`-sized, so it is hit much less. A streaming model's residuals are serially correlated whenever the model is misspecified in a stable way (the library has `emit_autocorr` because of it); that is not a break.
- Shows up when: `drift_kind="cusum"` at its default on any residual series with positive autocorrelation. Re-implementation, realized rate over the 1e-4 target (two-sided CUSUM, `k = 0.5`, `h = 8.0454`; half-life 50 / 200):

  | residuals | CUSUM default | Page-Hinkley at the `1e-4` calibration (3.93) | Page-Hinkley default (8.0), rate per row |
  |---|---|---|---|
  | Gaussian, white | 0.88 / 0.98 | 0.61 / 0.89 | 5e-9 / 1e-8 |
  | Student-t(5) | 4.1 / 4.2 | 6.6 / 8.2 | 5.5e-7 / 2.5e-6 |
  | Student-t(3) | 14.0 / 12.4 | 12.6 / 13.6 | 3.3e-6 / 9.8e-6 |
  | AR(1), 0.3 | 17.0 / 18.1 | 2.9 / 4.0 | 2.2e-7 / 1.1e-6 |
  | AR(1), 0.6 | 94 / 96 | 20 / 24 | 4.2e-5 / 1.3e-4 |

  So at the defaults, on residuals with autocorrelation 0.3, CUSUM flags once per 550 to 590 rows and Page-Hinkley once per 0.9 to 4.6 million: the gap [REG-03](REVIEW-2026-12-11.md#reg-03) measured on white noise (CUSUM one flag per 463 rows against none) is back for this input. With `drift_action="reset"` that is a healthy model's state discarded every few hundred rows.
- Run on the build at `2e0494b` (`far_lib.py` -> `far_lib.b4.out`; 1,000,000 rows a cell; half-life 50 / 200). CUSUM at its default, realized over the 1e-4 target: Gaussian 1.11 / 1.12; Student-t(3) 13.9 / 12.7; AR(1) 0.3: 16.8 / 18.5, that is one false flag per 596 / 542 rows. Page-Hinkley at its default on the same AR(1) rows: 0 / 2 flags in 1,000,000 (3 at half-life 100); on Student-t(3) 0.5 / 1.1 per 100,000. KSWIN at its default: 0.70 Gaussian, 0.65 Student-t(3), 1.18 AR(1) 0.3. The library agrees with the re-implementation in every cell that both have.
- Better answer: put the CUSUM's `k` and `h` in units of the residual's long-run standard deviation, `sqrt((1 + rho)/(1 - rho))` with `rho` the slot's own EW lag-1 autocorrelation (one more EW cross-moment beside the scale the detector already reads; state stays O(1)), clipped at 0 from below so a negative `rho` does not loosen the test. Failing that, state in the option's text and in the table of `docs/DIAGNOSTICS.md` that the rate is for white residuals and give the AR(1) row beside the Student-t(3) one.
- Cost: two doubles a slot and a multiply-add a row for the correction; flags move for CUSUM on serially correlated residuals. None for the documentation.
- On record: the table in `docs/DIAGNOSTICS.md` records the heavy-tail column ("~100" flags per 100,000 for CUSUM on Student-t(3), which the re-implementation's 124 to 140 agrees with) and step 3 of `docs/how-to/detect-a-break.md` tells the user to measure the rate on a stable stretch. Serial correlation is not mentioned. Not a reopened decision.
- New or older: the sensitivity is older (at `2e11f39`, CUSUM at `h = 5` flagged 1,033 times per 100,000 rows on AR(1) 0.3 against 216 on white noise, `far_lib.b3.out`: 4.8 times). New with this change: the stated target, and a larger ratio (the higher threshold raises the exponent's share).

<a id="drf-03"></a>
### DRF-03: At `drift_delta = 0.5` Page-Hinkley cannot accumulate on a mean shift under 1.18 sd or an sd factor under 1.63, at any threshold, because the tolerance is taken off `|z|`, not off `z`

- Severity: Low to Medium (a default's meaning; the cap and the threshold of this change do not touch it)      Confidence: high
- Checked: derived (`ph_delta_theory.py`, second table) and run (`delay_lib.py` under both builds -> `delay_lib.b3.out`, `delay_lib.b4.out`)
- Where: `crates/rheon-core/src/drift.rs:136-140` (`cum += d (e - mean - delta)` with `e = min(|r|/sigma, cap)`), `crates/rheon-core/src/drift/detector.rs:91-99`, `docs/DIAGNOSTICS.md:396` ("catches sustained variance and level breaks far more reliably")
- What the code does: the sum drifts upward only while `E|z|` exceeds its own running mean by more than `delta`.
- First principles: `E|N(b, 1)| = b (1 - 2 Phi(-b)) + 2 phi(b)`, 0.798 at `b = 0`. A mean shift of `b` sd raises it by 0.098 at `b = 0.5`, 0.369 at 1, 0.763 at 1.5, 1.219 at 2; an sd factor `c` raises it by `0.798 (c - 1)`. Against `delta = 0.5` the drift per row is -0.40, -0.13, +0.26, +0.72 for shifts of 0.5, 1, 1.5, 2 sd, where the CUSUM on the signed `z` at the same `k = 0.5` has 0, +0.5, +1.0, +1.5. So the same number 0.5 means "find a 1 sd mean shift" for CUSUM and "find a 1.8 sd mean shift or a 2.25-fold sd" for Page-Hinkley (twice the tolerance, by the usual reading of a reference value), and anything under 1.18 sd or 1.63-fold is below the tolerance for good. After the break the scale and the mean also absorb it within about a half-life, which shortens the window further.
- Shows up when: the default detector, a mean shift of 1 sd or a 1.5-fold sd: never flagged, before or after this change.
- Run (`delay_lib.py`, 60 runs a cell, a flag within 8 half-lives of the step; half-life 50 / 200; share caught, `2e11f39` -> `2e0494b`). Page-Hinkley at its default: mean +0.5 sd: 0.00 / 0.00 -> 0.00 / 0.00; +1 sd: 0.00 / 0.00 -> 0.00 / 0.03; +2 sd: 0.00 / 0.73 -> 0.48 / 1.00 (median 11 rows). CUSUM at its new default on the same streams: +0.5 sd: 0.98 / 1.00 (median 85 / 84 rows); +1 sd: 1.00 / 1.00 (14 / 13 rows); +2 sd: 1.00 (6 / 5 rows), with a false flag somewhere in the 2,000 to 2,400 rows before the step in 0.22 to 0.40 of runs, as a rate of 1e-4 implies.
- Better answer: keep the detector, change what the tolerance is documented as, and give the equivalent sizes beside the default (0.1: 0.51 sd or 1.13-fold; 0.25: 0.81 sd or 1.31-fold; 0.5: 1.18 sd or 1.63-fold). With [DRF-01](#drf-01)'s derived threshold a user can then lower `drift_delta` safely. A two-sided signed sum beside the absolute one would find level shifts at half the size, which is what `drift_kind="cusum"` already offers; the how-to's table could say that the default kind is the scale detector of the pair.
- Cost: documentation only.
- On record: `docs/how-to/detect-a-break.md:117-121` lists what each kind reads (`|resid|/sigma` against `resid/sigma`); the size a `drift_delta` corresponds to is not given. The how-to's own table shows no kind flagging its mean break.
- New or older: older; the changelog's sentence that the new default improves power "across doubled spread, tripled spread, and `+2 sigma` mean shifts" is consistent with it (all three are above the limits).
- **The lead's note:** Counted Low, the lower of the reviewer's two.

<a id="drf-04"></a>
### DRF-04: The Page-Hinkley `false_alarm_rate` formula is exact for a mean that never decays; with the model's half-life the realized Gaussian rate is 0.3 (half-life 20) to 0.9 (half-life 200) of the target, and the constant's own doc line states the formula upside down

- Severity: Low      Confidence: high
- Checked: run (`far_lib.py`) and reproduced (`ph_theory.py` sections 2 and 3; `ph_decay_fix.py` -> `ph_decay_fix.out`)
- Where: `crates/rheon-core/src/drift/calibrate.rs:40-42` (the doc line "`P(flag per row) ≈ C_0 * exp(-θ* * threshold)`"), `:163-177` (the function: `threshold = (ln(1/r) - ln C_0)/θ*`, that is `r = exp(-θ* threshold) / C_0`), `crates/rheon-core/src/drift.rs:136-140`
- What the code does: `C_0 = 5.56` and `θ*(4, 0.5) = 1.9072` reproduce in an independent simulation with no decay and a known scale: realized over target 1.00, 0.99, 1.02, 1.03 at thresholds 3, 3.93, 5.14, 6.34 (1e8 to 2e8 rows each). The function is right and the doc line is not: it multiplies by `C_0` where the function divides.
- First principles: the recursion adds `e - mean_t - delta` with `mean_t` already holding the row, which is `(1 - 1/W)(e - mean_{t-1}) - delta`, `W = 1/(1 - lambda)` the mean's steady weight (1.44 half-lives). Divided through, that is the plain test with tolerance `delta / (1 - 1/W)` and threshold `thr / (1 - 1/W)`: both larger. The mean also follows the last few rows, which damps an excursion further.
- Shows up when: `drift_options={"false_alarm_rate": r}` at a short half-life. Re-implementation, realized over target at `r = 1e-4` / `1e-5`: half-life 20: 0.30 / 0.08; 50: 0.63 / 0.40; 100: 0.77 / 0.62; 200: 0.89 / 0.82; 500: 0.97 / 0.89. The error is on the safe side (fewer flags, later detection).
- Run on the build at `2e0494b` (`far_lib.b4.out`, 1,000,000 Gaussian rows a cell), realized over target for `false_alarm_rate` 1e-3 / 1e-4 / 1e-5: half-life 50: 0.87 / 0.56 / 0.40; half-life 200: 0.96 / 0.86 / 0.90 (871, 56, 4 and 965, 86, 9 flags). The library and the re-implementation agree within the counts' noise.
- Better answer: fix the doc line. If the target is meant to hold at short half-lives, calibrate with `delta_eff = delta / (1 - 1/W)` and `thr = (1 - 1/W) thr0(delta_eff)`: measured, it brings the ratio to 0.62 / 0.35 at half-life 20, 0.80 / 0.66 at 50 and 0.98 / 0.94 at 200, about half of the gap; the rest needs the simulation the constant came from repeated with decay.
- Cost: none in state or per row; thresholds from an explicit `false_alarm_rate` would move a few percent downward.
- On record: the module doc says "no-decay boundary constant ... measured at unit step size", so the limitation is stated; its size is not.
- New or older: arrived with this change.

<a id="drf-05"></a>
### DRF-05: Under `reg_covar="scale"` the floor is a millionth of the buffer's total variance, and the same number is the identifiability test, so two clean clusters more than about 2,000 within-cluster sd apart never start

- Severity: Low      Confidence: high
- Checked: run (`gmm_scale.py` -> `gmm_scale.b4.out`, the build at `2e0494b`; `gmm_scale.b3.out` is the same script at `2e11f39`, where the default is the absolute 1e-6)
- Where: `crates/rheon-core/src/cluster/gmm.rs:1201-1267` (`buffer_floor_and_sd`: `1e-6 * var_f`, `var_f` the start buffer's variance of feature `f` about the buffer's mean, all components together), `:1573-1600` (`identified`: each component's covariance less `diag(floor)` must stay positive definite; `diag`: `v > floor`), `:142-156` (`SCALE_FACTOR = 1e-6`)
- What the code does: the fix for [REG-05](REVIEW-2026-12-11.md#reg-05) makes the floor relative, which removes the dependence on units (equivariance holds, see [REG-05](REVIEW-2026-12-11.md#reg-05) above). The reference it is relative to is the spread of the whole buffer, which for separated clusters is the separation, not a component's width. The floor then serves two purposes with one number: a numerical ridge, and the lower limit a component's own variance must clear to count as identified.
- First principles: the two purposes want different scales. A ridge needs to exceed rounding in the covariance, about `eps` times the variance being factorised times its condition number: many orders under 1e-6. An identifiability test should ask whether a component's variance is distinguishable from zero given its rows, which depends on the component's own spread and row count, not on how far away the other component is. With two components `D` apart and within sd `s`, the buffer variance is about `D^2/4`, so the test `s^2 > 1e-6 D^2/4` refuses every component with `s < D/2000`, however many rows it has.
- Shows up when: tight, well separated clusters: a level that switches between two values with small noise, a near-discrete feature. Centres (0,0) and (1,1), within sd `s`, 6,000 rows, default settings (first scored row; -1 = never):

  | `s` (separation in sd) | `full` | `diag` | `tied` | `spherical` |
  |---|---|---|---|---|
  | 7e-4 (1,429) | 64 | 32 | 16 | 16 |
  | 5e-4 (2,000) | never | never | never | 16 |
  | 3e-4 (3,333), 1e-4, 1e-6 | never | never | never | never |
  | the same three with `reg_covar = 1e-6 s^2` | 64 | 32 | 16 | 16 |

  The reason read is `not_identified` on 5,999 rows (`tied`: 4,911 at 5e-4). One tight feature is enough: centres (0,0) and (1,4), sd (3e-4, 1): never, in `full`, `diag` and `tied`. At `2e11f39` the same data failed from `s = 1e-3` (absolute floor 1e-6), so the new default is better here too, by a factor of two; the edge has moved from a unit to a ratio.
- Better answer: fix the floor from the accepted start fit's own within-component variances (`1e-6` times the pooled within variance of feature `f`, which the M-step already holds), using the total-variance floor only for the EM passes before a fit exists; or keep one number for the ridge and make the identifiability test a statement about the component (its Kish count against `k`, its variance against the rounding of its own mean). The last row of the table shows that a within-relative floor starts at every tightness tried, at the unit-scale run's first scored row.
- Cost: none in state (the floor vector is already stored); one more pass at the start, not per row. Outputs move only where the within and total variances differ by orders of magnitude.
- On record: the builder's docstring states the consequence ("condition 1 asks that each component's standard deviation stay above a thousandth of its feature's"), so the edge is documented and this is a reopened boundary, with the measurement above as the new evidence. The changelog entry does not discuss which variance the floor should be relative to; the review's [REG-05](REVIEW-2026-12-11.md#reg-05) proposed "the buffer's per-feature variance", which is what was built.
- New or older: arrived with this change (a defect of the fix for [REG-05](REVIEW-2026-12-11.md#reg-05) only in the sense that the fix inherits the finding's own proposal).

<a id="drf-06"></a>
### DRF-06: KSWIN's level moved fifty-fold but its window (100) and statistic size (30) stayed river's, so the smallest distribution change it can flag rose from a KS distance of 0.45 to 0.57; a doubled sd (distance 0.32) is now caught in about a third of runs, and a window of 300 with 100 restores it at the same false-alarm rate

- Severity: Medium      Confidence: high for the numbers; the remedy is a judgment between state and power
- Checked: run (`kswin_size.py` -> `kswin_size.b4.out`; `delay_lib.py` under both builds)
- Where: `crates/rheon-core/src/drift/kswin.rs:63-73` (`alpha: DEFAULT_DRIFT_FALSE_ALARM_RATE`, `window_size: 100`, `stat_size: 30`), `crates/rheon-polars/src/spec/drift.rs:288-291` (`alpha` from `false_alarm_rate`)
- What the code does: compares the last 30 values of `|resid|` with 30 drawn from the 70 before them by a two-sample Kolmogorov-Smirnov test at level `alpha`, every row. This change lowers the default `alpha` from 0.005 to 1e-4 and leaves the two sizes alone.
- First principles: the two-sample test of `r` against `r` rows rejects when the distance exceeds about `sqrt(-ln(alpha/2) / r)`: 0.447 at `alpha = 0.005`, 0.575 at 1e-4 for `r = 30`. A change is found reliably only if the population distance between the two laws of `|resid|` is above that. Those distances are 0.32 for a doubled sd, 0.48 for a tripled one, 0.21 for a mean shift of 1 sd and 0.57 for 2 sd (computed in the script). So at the new level the default can no longer resolve a doubled sd except by sampling luck, and to keep the old resolution at the new level the statistic needs `30 ln(2/1e-4)/ln(2/0.005) = 50` rows; to resolve a doubled sd it needs about 100. A level and a sample size are one design choice, not two.
- Shows up when: `drift_kind="kswin"` at its default. 60 runs a cell, a step after 2,400 healthy rows, share caught within 1,600 rows (median rows to the flag); false flags per 100,000 on 300,000 healthy rows:

  | `alpha`, `window_rows`, `stat_size` | false flags per 100,000 | sd x2 | sd x3 | mean +1 sd | mean +2 sd |
  |---|---|---|---|---|---|
  | 0.005, 100, 30 (the default before) | 130.3 | 1.00 (30) | 1.00 (22) | 0.97 (122) | 0.98 (18) |
  | 1e-4, 100, 30 (the default now) | 6.3 | 0.37 (50) | 0.88 (28) | 0.08 (281) | 0.98 (22) |
  | 1e-4, 100, 50 | 2.3 | 0.50 (46) | 0.98 (38) | 0.10 (44) | 0.98 (31) |
  | 1e-4, 200, 60 | 4.7 | 0.85 (56) | 1.00 (42) | 0.23 (54) | 1.00 (35) |
  | 1e-4, 300, 100 | 4.0 | 1.00 (74) | 1.00 (52) | 0.73 (96) | 1.00 (44) |

  (The first row's power is partly its false alarms: one flag per 770 rows.) `delay_lib.b4.out` agrees: sd x2 caught in 0.47 / 0.30 of runs at half-life 50 / 200, mean +1 sd in 0.18.
- Better answer: move the sizes with the level: `window_rows = 300`, `stat_size = 100` as the default pair for `alpha = 1e-4` holds the false-alarm rate (4.0 per 100,000) and catches a doubled sd in every run at a median 74 rows. When `false_alarm_rate` is given, derive `stat_size` from it by `r = ln(2/alpha) / D^2` for a stated resolvable distance `D` (0.32 for a doubled sd) instead of mapping it to `alpha` alone.
- Cost: the ring grows from 100 to 300 doubles a slot and the per-row test from 30 to 100 values; detection of a large step is later by the longer statistic (mean +2 sd: 22 -> 44 rows). Flags move for KSWIN users.
- On record: the changelog entry records the fall in false alarms from the new `alpha`; the power side is not measured there. `docs/how-to/detect-a-break.md` shows KSWIN at its default missing the doubled-noise break ("0 | 0") without comment on why. Not a reopened decision.
- New or older: arrived with this change (a cost of the fix for [REG-03](REVIEW-2026-12-11.md#reg-03)).

<a id="area-glf"></a>
## `glm`, `ftrl` and `sgd` (GLF)

*6 findings. The area covers `glm`'s gate and level rule, `ftrl`'s and `sgd`'s new defaults. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-glf).*

<a id="glf-01"></a>
### GLF-01: Default `ftrl` under a half-life reads a rare event low, by a factor of 2 to 3 at 0.7 events a window and 7 to 16 at 0.4, because each step is normalised by a sum that holds the row's own label

- Severity: High. Confidence: high.
- Checked: run (`glm01_ftrl_rate.py`, `n8_ftrl_rare.py`: the library, and a numpy emulation of
  the step that matches the library to three decimals); derived.
- Where: `crates/rheon-core/src/ftrl.rs:660-695` (`n_new = n_old + g²`, the proximal increment
  `(√n_new − √n_old)/alpha`), `:446-480` (`weight_of`); the entry's claim "eliminates rare-event
  logistic intercept shrinkage".
- What the code does: with `l1 = l2 = 0` the update of a coordinate is `b ← b − alpha·g/√(n_new)`
  once the aged prior is small, where `n_new = λ²n + g²` holds the gradient of the row being
  learned. For the intercept under the logistic loss `g = p − y`: a non-event gives `g = p`, an
  event gives `g = p − 1`.
- First principles: a stochastic-gradient step is unbiased when its step size does not depend on
  the row's own outcome. Here it does. At a rate `r` with a memory of `1/(1−λ²)` rows, `n` just
  before an event is about `p²/(1−λ²)`, far below the event's own `g² ≈ 1`, so the event's step is
  `alpha·1/√(n + 1) ≈ alpha`: saturated, the same whether the fit is at 1% or at 0.01%. The
  non-events between events are normalised by an `n` that still holds the last event and take
  their full relative size. The balance point is where the saturated up-steps equal the
  unsaturated down-steps, which is below the true rate, and further below the fewer events a
  window holds. With no decay `n` grows without bound, one row's `g²` stops mattering, and the
  bias vanishes (measured: 0.0502 at 5% in both builds).
- Shows up when: default `ftrl`, `loss="logistic"`, a finite half-life, an event rate times
  `1/(1−λ²)` of a few or less. Measured mean prediction over the stream's realised rate, against
  events a window (`r/(1−λ²)`), on the two scripts' two streams: 0.4 events, 0.06 and 0.14 (16
  and 7 times low); 0.7, 0.37 and 0.46; 1.8, 0.78 and 0.79; 3.6, 0.90 and 0.91; 7.2, 0.94 and
  0.97; 36, 0.99 and 1.00. At a 1% rate on the earlier script's stream: 0.0014 at half-life 50,
  0.0046 at 100, 0.0097 at 1000. `beta=0`,
  `l2=0` and `standardize=True` given explicitly read the same as the default. A user moving from
  the earlier defaults goes from a 1% event read at 14% to one read at 0.46%.
- Better answer: normalise by a quantity that is predictable from the past. For the logistic loss
  the expected squared gradient given the features is `p(1−p)z²` (the Fisher information of the
  row), so `n ← λ²n + p(1−p)z²` keeps the per-coordinate scaling, the `|Δb| ≤ alpha`-like bound in
  expectation and the same memory, and removes the dependence on the label. Emulated
  (`n8_ftrl_rare.py`, same streams): mean predictions 0.0521, 0.0519, 0.0528 at 5% and 0.0097,
  0.0098, 0.0093 at 1% for half-lives 50, 100, 1000, against exponentially weighted means of the
  label of 0.0512, 0.0513, 0.0526 and 0.0093, 0.0095, 0.0093. For the squared loss the same idea
  is the decayed mean of past `g²` (not including the row's own). A cheaper partial answer: set
  the intercept from the decayed mean of the target (its logit), which `standardize=True` already
  tracks for the features.
- Cost: no state (the same `n`), one multiply a coordinate. Outputs move for every decayed
  logistic `ftrl`; the river and Vowpal Wabbit oracles hold only without decay, where the two
  normalisers could be kept identical by applying the change under decay only, at the price of a
  seam at `half_life=inf`. The hard per-row bound `|Δb| ≤ alpha` becomes a bound of
  `alpha·|g|/√(p(1−p)z²)` on an event's row, which is large at small `p`: it would need its own
  cap (the saturation that causes the bias is also what bounds the step, so the two have to be
  traded openly).
- On record: the entry states the opposite ("eliminates rare-event logistic intercept
  shrinkage"); it is true of the shrinkage toward 0.5. The first review's correction note under
  [GLM-01](REVIEW-2026-12-11.md#glm-01) had measured this low reading for `beta=0, l2=0`. No record found that accepts it.
- New or older: the mechanism is older (it was masked by the un-aged prior, which pulled the
  other way); as the default's behaviour it is new in this change.
- **The lead's note:** Run again with `lead_glf01.py`: `logit P = a + 0.8 x` with an event rate of about 1.5%, 40,000 rows, 5 streams. The measure is the mean served probability over the last half against the realised rate there, so 1 is right. At `2e0494b`, at half-lives of 60, 200 and 2,000 (0.7, 2.2 and 21.6 events a window), `ftrl` reads 0.384 (0.335 to 0.452 over the streams), 0.809 and 0.995, where `glm` with the binomial family reads 1.519, 1.098 and 0.998. With no half-life `ftrl` reads 1.092. Its slope on `x` at the end, 0.8 in truth, is 0.475, 0.609 and 0.740. At `2e11f39` `ftrl` read 13.443, 6.822 and 1.948, with slopes of 0.034, 0.096 and 0.335, so the change is the better state and the defect is what it leaves.

<a id="glf-02"></a>
### GLF-02: With `l2=0.0` by default and a prior that ages away, nothing bounds `ftrl`'s slopes on rows that are separable within the window; predictions reach exactly 0 and 1 and a reversal then takes thousands of rows

- Severity: Medium. Confidence: high.
- Checked: run (`n3_ftrl.py` part a, `n8_ftrl_rare.py`, both builds); derived.
- Where: `crates/rheon-core/src/ftrl.rs:446-480` (`weight_of`: the only shrinkage left at
  `l2 = 0` is `beta/alpha` times the aged weight `p_t`, which decays to 0), the defaults in the
  same file; no clip on the linear predictor before the sigmoid.
- What the code does: on rows a hyperplane separates, every gradient has the same sign along the
  separating direction. The step is `alpha·g/√n`, and `n` decays with the gradients, so the ratio
  does not shrink as the margin grows: the margin grows at up to `alpha·√(1−λ²)` a row at first
  and then at about `ln 2 / H` a row for ever (each halving of `g` over a half-life is matched by
  a halving of `√n`). Only floating point stops it.
- First principles: under separation the likelihood has no maximum; something must supply one. A
  decayed likelihood does not (it is separable whenever its window is). The earlier default
  `l2=1.0` did; the aged prior does not, by construction.
- Shows up when: a feature that predicts the label perfectly over the last few half-lives (a
  leaked label, an indicator of a rare category, a regime). Slope on the separating feature at
  rows 1,000, 5,000, 20,000, 50,000: half-life 100, 7.16, 23.17, 38.49, 50.05; half-life 1000,
  3.03, 8.83, 28.96, 53.5; with `l2=1.0`, 4.24, 4.29, 4.25, 4.32; `2e11f39` default, 1.66, 1.64,
  1.64, 1.63. In `n3_ftrl.py`: 8,183 of 50,000 served predictions are exactly 0 or 1 at half-life
  100 (6,175 at 1000; none under `2e11f39`). After the rule flips at row 50,000, rows until 45 of
  the last 50 predictions are right: 5,264 at half-life 100 (`2e11f39`: 163) and not within the
  10,000 rows run at half-life 1000 (`2e11f39`: 878). Log loss summed over the first 2,000 rows
  after the flip, probabilities clipped at 1e-300: 276,972 (`2e11f39`: 764).
- Better answer: keep `l2 = 0` as the *bias-free* default for the intercept and give the
  standardized slopes a small fixed penalty that stands for a weakly informative prior, for
  example a normal prior of sd 2.5 on a standardized logit slope, `l2 = 1/2.5² = 0.16`. Because
  `l2` enters `weight_of` un-aged, its steady-state shrink of an identified slope is
  `I/(I + (1−λ)·l2)` with `I` the row's information: 0.4% at half-life 100 and `I = 0.25`, against
  the 1.5% to 10% over-reading of slopes measured above. Or bound the linear predictor (for
  example at ±30, where the sigmoid is still representable and its gradient is not zero), which
  leaves every identified fit untouched and caps the recovery time at about `30·H/ln 2` rows.
- Cost: the first moves every default logistic output slightly; the second moves none that is not
  already saturated. Neither needs state.
- On record: the default `l2=0.0` is a decision of the owner of 2026-12-12, recorded in the
  entry. It is reopened here on evidence the entry does not hold: the entry's oracle rows measure
  identified fits, where `l2 = 0` does win (on a strong signal that does not separate, logit
  `6·x`, half-life 100: mean log loss 0.2115 at the default against 0.2314 with `l2=1.0` and
  0.3513 under `2e11f39`; the truth's is 0.2057). The decision is right for those; the finding is
  that the default has no answer for the other case and the earlier one did.
- New or older: new in this change.

<a id="glf-03"></a>
### GLF-03: Where zeros dominate, the Tweedie's dispersion estimate (the mean unit deviance) reads a fraction of the true dispersion, and the gate serves rows whose error is 2 to 15 times what it reads

- Severity: Medium. Confidence: high for the measurement, medium for the remedy (derived, not
  simulated).
- Checked: run (`n1_gate_cov.py`, `n6_theory.py`); read (`glm.rs:1654-1668` `dispersion_at`,
  `:2604-2640`).
- Where: `crates/rheon-core/src/glm.rs:1654` (the Tweedie's family estimate is the mean deviance
  itself), `:2624` (`dispersion_read`: the larger of the bounded deviance estimate and the
  Pearson floor); the entry's claim for a sparse Tweedie that every bin past a count of 2
  realises at most 0.77 of the read error.
- What the code does: `φ_U` is the weighted mean of out-of-sample unit deviances. For a
  compound-Poisson target the deviance's mean equals `φ` only in the saddlepoint limit (many
  claims a row). At the true mean, mean unit deviance over `φ` (`n6_theory.py`): `p = 1.5`,
  `φ = 1`: 0.498 at a mean of 0.01, 0.989 at 0.1, 1.246 at 1; `p = 1.1`, `φ = 4`: 0.037 at 0.01,
  0.203 at 0.1, 0.775 at 1. The Pearson floor has the right mean (1.00 throughout) but is carried
  by the few positive rows: the median of a 50-row Pearson estimate is 0.00 in the sparsest case
  and 0.78 to 0.79 in the next two, so it does not rescue the read on most streams.
- First principles: on a row of zero the unit deviance is `2μ^{2−p}/(2−p)`, which holds nothing
  about `φ`; all the information about `φ` in a sparse stream is in how many rows are positive
  and how large they are. An estimator that averages the zeros' deviances as if each were a
  chi-square draw is consistent for something else.
- Shows up when: a Tweedie target that is zero on most rows (insurance claims, sparse demand),
  which is the family's main use. `p = 1.1`, `φ = 4`, mean 0.1 (97% zeros): dispersion read over
  truth, median 0.42 to 0.47 (half-life 30: 0.35 to 0.37), 5th percentile 0.12 to 0.20, under the
  truth on 95% to 100% of rows where the setting promises 5%; realised squared error over read
  `se²` by bin of read `se²` ((0, 0.05], (0.05, 0.25], (0.25, 0.5], (0.5, 1]): 15.2 (43 rows),
  3.60, 2.28, 1.62; 24% to 29% of served rows off by more than 1 in log units. `p = 1.5`,
  `φ = 1`, mean 0.01 (82% zeros): read over truth 0.73 and 0.69 at rows 100 and 149, under the
  truth on 88% to 97% of rows; ratios 1.27, 1.32, 1.26, 1.05. (For scale: the same streams under
  `2e11f39`, 27% and 50% of served rows off by more than 1; `2e0494b` serves a third as many rows
  in the first case and is at 24%, and is at 10.7% in the second. The change helps; the bound is
  not the 95% bound it is named.)
- Better answer: use what the zeros do identify. For `1 < p < 2` the number of claims on a row is
  Poisson with mean `w μ^{2−p}/(φ(2−p))`, so the count of positive rows gives
  `φ̂ = Σ w μ̂^{2−p} / ((2−p)·Σ 1{y>0})` in the sparse limit (exactly: solve
  `Σ (1 − exp(−w μ̂^{2−p}/(φ(2−p)))) = Σ 1{y>0}`), with a relative standard error of about one
  over the root of the positive count, so the existing bound's degrees of freedom would be the
  positive count rather than the row count. Take the larger of this and the deviance estimate:
  the first is right where zeros dominate, the second where they do not. Equivalently as a rule
  on the level: the variance of the log mean is at least `1/((2−p)·claims)` whatever `φ` is.
- Cost: one more decayed sum a target (8 bytes) or none if the count of positive rows is kept
  beside the existing sums; served rows fall further in sparse streams.
- On record: plan entry 693's coverage claim, which the measurement at this mean does not
  support. No recorded decision accepting an under-read found.
- New or older: new (the estimator is new in this change; the under-coverage it leaves is smaller
  than the one it replaces).

<a id="glf-04"></a>
### GLF-04: On sparse counts the level is called identified at the first event, and the gate then reads its error low exactly where the estimate is high

- Severity: Medium. Confidence: medium (the measurement is firm; the attribution between the two
  causes below is by reading and derivation).
- Checked: run (`n1_gate_cov.py`, both builds; `n6_theory.py`); read (`glm/level.rs:12-23`,
  `:106-141`, `glm.rs:1632`).
- Where: `crates/rheon-core/src/glm/level.rs:106-141` (`identified`: for the Poisson,
  `SE(log ȳ) ≤ se_cut` is `Σy ≥ 1/se_cut²`), with `se_cut = max_se = 1` while a refit is pending
  (`glm.rs:1632`) and 0.25 otherwise.
- What the code does: with `max_se = 1` the Poisson's level is identified on the row of the first
  event. The rule is evaluated on every row, so the stream stops waiting at a time chosen by the
  data.
- First principles: stopped at the first event after N rows, the level estimate is `log(1/N)`.
  That is not a draw with standard error 1 about the log mean: in the small-mean limit N is
  exponential, the estimate's bias is Euler's constant (+0.577) and its standard deviation is
  `π/√6 = 1.28`. Measured on finite streams (`n6_theory.py`): bias −0.003, +0.394, +0.525 and
  root mean square 0.666, 1.080, 1.288 at means 0.5, 0.1, 0.02. Then the gate's own `s²` uses
  Fisher weights at the fitted mean, which is too high after an early event, so the information
  is over-counted in the same streams where the estimate is too high.
- Shows up when: Poisson or binomial targets with well under one event a row at the start.
  Realised squared error over read `se²`, bins as in [GLF-03](#glf-03), `2e0494b`: Poisson mean 0.02: no
  rows, 11.60 (589 rows), 2.59, 0.92 (half-life 30: 15.43, 3.56, 0.92); mean squared z by row
  bin 12.2, 7.6, 5.1, 3.15, 1.38; 25% of served rows off by more than 1 (`2e11f39`: 46% of twice
  as many rows). Poisson mean 0.2: 2.45, 1.16, 1.01, 0.95. Binomial rate 0.05: 1.73 (half-life
  30: 2.00), 0.95, 0.78; 14.3% of served rows off by more than 1 (`2e11f39`: 11.9%, of a fifth
  more rows). Poisson mean 5 and binomial rate 0.5 are sound (0.75 to 1.19 and 0.86 to 0.94).
- Better answer: (1) cut on the count, not on a plug-in standard error: after the m-th event the
  stopped estimate's variance is the trigamma function at m, about `1/(m − 1/2)`, so a cut of 1
  needs the second event and the no-refit cut of 0.25 needs the seventeenth; this is one
  comparison on a sum the level already keeps. (2) In `s²`, until the count is large, bound the
  information by the observed count (the weighted events for the Poisson; the smaller of events
  and non-events for the binomial) instead of the plug-in `Σ w μ̂`. Neither was simulated.
- Cost: no state; a few more rows withheld at the start of sparse streams.
- On record: `max_se = 1` while a refit is pending is the entry's stated rule, and the entry
  **`glm`'s gate takes three settings** makes it the default. Neither states what it is at the
  first event. Reopened on the numbers above.
- New or older: new (the level rule is new in this change; before it these rows were served
  with no rule at all, and were worse).

<a id="glf-05"></a>
### GLF-05: `ftrl`'s `alpha` under the squared loss is a pace in the target's own units, which `standardize=True` does not remove: the same stream costs 0.08, 3.9 or 15 noise variances as the target is rescaled

- Severity: Medium. Confidence: high.
- Checked: run (`n3_ftrl.py` parts b and c, both builds; `n6_theory.py` for the pace).
- Where: `crates/rheon-core/src/ftrl.rs:446-480`, `:660-695`; defaults `alpha = 0.1`,
  `beta = 1.0`.
- What the code does: with the normaliser decaying with the gradients, a coordinate moves by
  about `alpha·√(1−λ²)` a row whatever the size of the error (0.036, 0.0117, 0.0037 a row at
  half-lives 10, 100, 1000). `standardize=True` puts the features on unit scale; the coefficient
  is then in units of the target, and so is `alpha`.
- First principles: a rate that is a length in the target's units cannot be right for more than
  one unit. Too small and the fit cannot follow the half-life it was given (28, 85, 269 rows to
  move a standardized slope by 1 at half-lives 10, 100, 1000, against 15, 145, 1443 rows of
  memory); too large and the fit wanders by `alpha` a row about a target whose noise is far
  smaller.
- Shows up when (excess squared error over the noise, 5 features, random-walk truth, half-life
  100): target as generated, 0.1119 to 0.0777 (`ewridge` 0.0584, `sgd` 0.0577; `ftrl` with
  `standardize=False, l2=1`: 0.0575); target times 100: 2.78 to 3.86; target times 0.01: 0.42 to
  15.1; noise sd 0.05: 27.3 to 4.34. The feature side is fixed by the change: a feature with a
  level of 0, 100, 1e4 costs 0.00701 at every level at the default (`2e11f39`: 0.075, 7.23,
  13,675).
- Better answer: learn in units of the target's spread, as `sgd` does with its exponentially
  weighted `s_y` (`sgd.rs:186-196`): divide the residual by `s_y` as the row arrives and map the
  coefficients back, so `alpha` is a pace in standard deviations of the target. For the logistic
  loss nothing changes (the linear predictor has natural units).
- Cost: two doubles a target for the decayed mean square, which the scaler's code already has a
  pattern for; every squared-loss `ftrl` output moves.
- On record: the earlier defaults had the same property (the first row of each pair above); no
  record found.
- New or older: older, changed in size by this change (better at the generated scale, worse at a
  small target).

<a id="glf-06"></a>
### GLF-06: `sgd` clips the gradient after multiplying by the row's weight, so at weights of 1e3 and above the default no longer follows the half-life

- Severity: Low. Confidence: high.
- Checked: run (`n7_misc.py` and `n9_sgd_clip.py`, after build; `n4_sgd.py` both builds); read
  (`sgd.rs:2004`, `:2018`, `:2033`, `:186-196`).
- Where: `crates/rheon-core/src/sgd.rs:2004-2033`: `g = (d·z·weight + l2·…).clamp(−clip, clip)`
  with `clip = clip_gradient · s_y` (default 1e3 target spreads).
- What the code does: the clip is in units of the target's spread, which is right for a residual;
  it is applied to residual times weight. At weight `w` a residual above `1e3/w` spreads is
  clipped. The new default's gain `1/(1+λW)` scales as `1/w`, so the product is weight-free until
  the clip bites.
- Shows up when (10 features, half-life 200, `2e0494b`): weights 0.05 to 100: excess 0.0186 to
  0.0199 and 242 to 251 rows to recover from a break, as `ewridge` (0.0197, 241). Weight 1e3:
  excess 0.0166, recovery 625 rows. Weight 1e4: 0.0036 to 0.0043, recovery 4,944 rows. Weight
  1e6: excess 1.2568 and no recovery within the run. `ewridge`: 0.0203 and 241 at every weight.
  With `clip_gradient=inf` on the same streams: excess 0.0206 and recovery in 241 rows at weights
  1e3, 1e4 and 1e6, which isolates the clip as the cause.
- Better answer: clip the unweighted gradient `d·z` and multiply by the weight after, so a weight
  remains what rule 9 makes it elsewhere, a count of identical rows.
- Cost: none in state or time; outputs move only where the clip now bites.
- On record: the module doc gives the clip's units as the target's spread and says nothing of
  weights. Not a regression of this change: under `2e11f39` weight 100 already gave 1.1906 for a
  different reason (the constant rate).
- New or older: older; made visible by the new default.

<a id="area-spl"></a>
## Trees: split rules and observers (SPL)

*5 findings. The area covers the classifier's split tests, the regressor's observer grid and radius. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-spl).*

<a id="spl-01"></a>
### SPL-01: The classifier's second way to beat the null, `best > eps`, passes on noise whenever a feature has heavy tails or one bad value; the 3 sd grid and the smaller Gini range make this reachable

- Severity: High      Confidence: high
- Checked: run (`clf_outlier_noise.py`, `clf_t3.py`, `clf_null.py`; both builds)
- Where: `hoeffding_tree_classifier/split.rs:276` (`best_m > eps || (best_m > 0.0 && anova_ok)`),
  `:84-120` (`cut_bounds`), `:245` (Gini range); `hoeffding_tree_classifier.rs:1772-1800` (branch
  shares from each class's Gaussian CDF), `:1976` (`eps`);
  `hoeffding_tree_classifier/observer.rs:267-300` (`split_merit`).
- What the code does: a cut's left and right class weights are not counted; they are
  `W_c · Φ((t − mean_c) / sd_c)` from each class's running mean and variance. The merit is the
  information gain (or Gini reduction) of that fitted two-Gaussian model. The null is beaten
  when the ANOVA rejects or when that merit exceeds Hoeffding's `eps = R sqrt(ln(1/δ) / (2n))`.
- First principles: Hoeffding's inequality bounds the sampling error of a mean of bounded
  per-row terms. The merit here is a function of sample means and sample variances of an
  unbounded feature. Its error has two parts: sampling error of counts (which the bound could
  cover if counts were used) and the error of the Gaussian model, which no row count shrinks
  when the feature is not Gaussian. If one class's sample variance is inflated (by one value of
  size `M`: `sd_c² ≈ 1 + M² / n_c`), the model says the classes differ in spread, and the
  implied gain of a cut in the bulk is of order 0.1 bit while `eps` is 0.05 at 3,400 rows. For a
  law with an infinite fourth moment (t(3), t(2), most ratio and volume features) the two
  classes' sample variances never agree to the needed accuracy, so the event recurs at every
  attempt. Before this change the same error existed but was mostly out of reach: the min/max
  grid put every cut beyond the bulk once a large value arrived ([TREE-05](REVIEW-2026-12-11.md#tree-05)), and Gini's `eps` was
  twice as large. The clip to `mean ± 3 sd` now places ten cuts exactly where the inflated
  variance produces the phantom gain.
- Shows up when: defaults, label drawn independently of every feature.
  - One bad value (`clf_outlier_noise.py`: N(0,1) noise, one value `M` in feature 0 at row
    100, 6,000 rows, 40 streams; streams that split, all of them on feature 0):

    | features, criterion | M | `2e11f39` | `2e0494b` |
    |---|---|---|---|
    | 1, info gain | 50 | 11 | 15 |
    | 1, info gain | 300 | 0 | 40 |
    | 1, info gain | 1000 | 0 | 40 |
    | 1, Gini | 50 | 0 | 36 |
    | 1, Gini | 300 or 1000 | 0 | 40 |
    | 3, info gain | 50 | (all 40 split by the old tie rule) | 14 |
    | 3, info gain | 300 or 1000 | (the same) | 40 |
    | 3, Gini | 50 | (the same) | 28 |

  - Heavy tails (`clf_t3.py`: 60 streams of 20,000 rows, 50/50 label; share that split):

    | feature law, features | `2e11f39` | `2e0494b` | `2e0494b`, `split_test="hoeffding"` |
    |---|---|---|---|
    | t(3), 1 | 0.017 | 0.050 | 0.050 |
    | t(3), 5 | 1.0 (tie rule) | 0.133 | 0.133 |
    | t(2), 1 | 0.200 | 0.400 | not run |
    | t(2), 5 | 1.0 (tie rule) | 0.817 | 0.817 |
    | t(2), 1, Gini | 0.033 | 0.450 | not run |
    | t(5), 5 | 1.0 (tie rule) | 0.000 | not run |
    | normal, 5 | 1.0 (tie rule) | 0.000 | not run |

    The shares are the same under `split_test="hoeffding"`, so the ANOVA is not the cause: the
    fallback is. `clf_null.py` saw 2 of 20 t(3) streams with 5 features split.
- Better answer: do not let a plug-in merit pass a bound for bounded means. In order of cost:
  (1) Under `split_test="class_means"`, let the fallback pass only on a test of equal spreads
  that is valid for the data held, as the ANOVA is for means, and not on `best > eps`; a
  variance-ratio F-test has the same fault under heavy tails, so the observers should feed it
  with clipped values: (2) update each class observer with the value clipped to the pooled
  `mean ± CUT_SPAN_SD · sd` as it stood before the row (causal, O(1), no new state). No cut is
  ever placed outside that span, so nothing a cut can use is lost, the class variances become
  means of bounded terms, and one value can move a class variance by at most `9 sd² / n_c`.
  (3) The first-principles form: hold class counts on the frozen cut grid (11 numbers a class
  and feature in place of the Gaussian's 5), so that the merit is a function of counts; then
  the G-test of [TREE-04](REVIEW-2026-12-11.md#tree-04) or Hoeffding on counts applies as stated.
- Cost: (2) moves outputs only on leaves that saw a value beyond 3 pooled sd (0.27% of normal
  rows, so numbers move slightly everywhere under `merit_preprune`); no state change. (3) about
  doubles the observers' bytes and changes the state.
- On record: the entry states "0/5 splits by 20,000 rows on 1-, 2-, and 5-feature normal and
  `t(3)` noise streams" and the builder says the default finds weak splits "while holding the
  false-split level on heavy-tailed noise"; the entry also reports as a gain that "an outlier at
  `x = 50` splits on 5/5 seeds by 400 rows (vs 1/5 before)". With 60 seeds the t(3) share is
  0.05 to 0.13, and the outlier result is this defect seen from the other side: the same split
  fires when the label carries no signal. This reopens neither decision; it adds the measurement
  on noise.
- New or older: the mechanism is older (one feature at `2e11f39`: t(2) 0.20, t(3) 0.017, one
  value of 50: 11 of 40). It is worse with this change at every setting compared like for like,
  and it is a defect of the fixes for [TREE-05](REVIEW-2026-12-11.md#tree-05) (the grid) and [TREE-04](REVIEW-2026-12-11.md#tree-04) (Gini's range), which are
  each right alone.
- **The lead's note:** Counted Medium in this record's tables, not High. Run again with `lead_trees.py` and `lead_trees2.py`: a default `hoeffding_tree_classifier` on labels drawn independently of three features, 30 streams a case. At `2e0494b` none of 30 streams splits on normal features over 8,000 rows and none of 30 on features that are ratios of two normals. One value of 200 at row 300 makes 30 of 30 split (at most 2 leaves), and t(2) features over 20,000 rows make 19 of 30 split. At `2e11f39` 30 of 30 split in every case. So the change removes the false splits on ordinary features, and what is left needs a gross value or tails as heavy as t(2).

<a id="spl-02"></a>
### SPL-02: The regressor's adaptive radius takes its scale from a non-robust standard deviation over the stream's first grace period; one bad value there gives a stump for the whole stream

- Severity: High      Confidence: high
- Checked: run (`reg_start.py`, `reg_robust.py`; both builds); reproduced (`reg_radius_sim.py`)
- Where: `hoeffding_tree_regressor/qo.rs:30` (`DEFAULT_RADIUS_SPAN_SD`), `:362-411`
  (`slots_x_sd`), `:872-944` (`freeze_if_provisional`, the halving guard at `:895-901` and
  `:924-929`), `:949-972` (`child_radius_from_slice`);
  `hoeffding_tree_regressor.rs:1085-1095`, `:1186-1200`. The same functions serve `amrules.rs:635`,
  `hat/regressor.rs:787`, `arf/regressor.rs:693` and SGT's copy (`sgt.rs:606-690`), not run.
- What the code does: at a leaf's first split attempt (after `grace_period` = 200 effective
  rows) each feature's radius is set to the power of two nearest `0.25 · sd` of the bucket
  means seen so far, and never changes in that leaf. A child takes `0.25 · sd` of the parent's
  buckets on its side. The only guard is that the first and last bucket differ.
- First principles: the bucket width must be a fraction of the spread of the bulk, because
  cuts are useful where the rows are. A sample standard deviation has breakdown point 0: one
  value of size `M` in `n` rows gives `sd ≈ M / sqrt(n)`, so the radius is `0.25 M / sqrt(200)
  = 0.018 M` bulk sd. At `M = 300` that is 5 sd (snapped to 4 or 8): the bulk falls in one
  bucket, or in two if it straddles 0. The guard is satisfied by the bad value's own bucket.
  The children inherit a radius from the same few buckets, so the tree does not recover; the
  leaf has no decay. `reg_radius_sim.py` (the rule re-implemented, 2,000 samples of 200 rows)
  gives the buckets that cover a feature's central 80%: 10.3 for a normal feature, 5.1 with one
  value of 30, 1.3 with one of 100, 0.2 with one of 1,000; and for heavy tails a median of 4.5
  (5% quantile 1.1) for t(1.5) and 3.3 (1.7) for lognormal(0,1.5). The same rule on the
  16% to 84% quantile half-range gives 9 to 15 buckets in every one of these cases.
- Shows up when: defaults; one row among the first 200 holds a bad value (a sentinel, a
  mis-scaled tick, an initial value). `reg_start.py`, 30,000 rows, target
  `|u0| + 1{u1 > 0.5} + 0.1 noise`, tail RMSE / leaves, seeds 5, 6, 7:

  | case | `2e0494b` default | `2e11f39` default (= `radius=0.25` on either) |
  |---|---|---|
  | clean | 0.117/74, 0.121/71, 0.113/80 | 0.125/41, 0.125/43, 0.119/41 |
  | both features 30 at row 50 | 0.120/71, 0.133/79, 0.127/75 | 0.130/41, 0.129/43, 0.124/41 |
  | both features 100 at row 50 | 0.144/88, 0.141/83, 0.151/85 | 0.143/41, 0.139/43, 0.136/41 |
  | both features 300 at row 50 | 0.441/52, 0.447/50, 0.669/2 | 0.147/41, 0.144/43, 0.140/41 |
  | both features 1000 at row 50 | 0.442/52, 0.448/50, 0.676/2 | 0.147/41, 0.144/43, 0.140/41 |
  | features 5 + u, both 1000 at row 50 | 0.681/1, 0.684/1, 0.701/1 | 0.147/41, 0.144/43, 0.140/41 |
  | 1000 in one feature only, at row 50 | 0.614/2, 0.615/2, 0.625/2 | 0.147/41, 0.144/43, 0.140/41 |
  | both features 1000 at row 250 (after the freeze) | 0.124/73, 0.141/69, 0.154/74 | 0.134/41, 0.134/42, 0.131/40 |

  The sd of the target is 0.77, so 0.68 with one leaf is the stump [TREE-03](REVIEW-2026-12-11.md#tree-03) reported, now
  reached from a unit-scale feature that the old default handled. No warning or health field
  says so. A start that is merely unrepresentative heals through the children: first 300 rows
  at one hundredth of the later spread 0.127 to 0.138, at twenty times 0.133 to 0.150, first
  150 rows constant 0.123 to 0.141 (old default 0.120 to 0.152 on the same three). Heavy tails
  without a bad value were not worse than the old default on the library (`reg_robust.py`:
  t(2), t(1.5), lognormal features, 0.116 to 0.170 against 0.127 to 0.182), because children
  refine; the simulated loss of buckets shows only at the root.
- Better answer: take the scale from quantiles of the provisional grid, which the observer
  already holds as up to `max_slots` weighted buckets at the freeze: radius = power of two
  nearest `(8 / max_slots) · (q84 − q16) / 2` (equal to `sd` for a normal feature, so unit
  normal features keep 0.25), by one pass over at most 32 buckets at the freeze and at a split
  for the children. Breakdown point 16% in place of 0. A value beyond the 32 buckets then folds
  into the end bucket, as any value beyond ±4 sd does today. Equivariance to powers of two is
  kept (quantiles of bucket means scale exactly).
- Cost: no state, no per-row work; outputs move at defaults wherever a feature is not normal
  (the quantile scale and the sd differ); the fixtures of this change's own default would be
  regenerated.
- On record: the entry and the builder describe `(8 / max_slots) * sd`; the classifier entry of
  the same change records, for its cut grid, that a single outlier should not set the grid. No
  record weighs a robust scale for the radius. Not a reopened decision.
- New or older: arrived with this change; a defect of the fix for [TREE-03](REVIEW-2026-12-11.md#tree-03).
- **The lead's note:** Run again with `lead_trees6.py`, after two designs that did not show it (`lead_trees.py`, `lead_trees2.py`). A default `hoeffding_tree_regressor` on `y = sin(2 u0) + 0.1 e`, 20,000 rows, with `x0 = 5 + u0` and one value of 1,000 at row 50: the build at `2e0494b` ends with 1 leaf and a tail RMSE of 0.686, 0.666 and 0.687 on three seeds, where `radius=0.25` written (the default at `2e11f39`) gives 28, 25 and 28 leaves and 0.131, 0.139 and 0.131. With a second feature that is noise it is the same: 0.692, 0.668 and 0.689 with 1 leaf. With a second feature that the target also uses the damage is small: 0.204, 0.219 and 0.210 against 0.190, 0.205 and 0.204. A value of 100 does no damage (0.122, 0.119, 0.117). With `x0` centred at 0 and a value of 1,000 the three seeds read 0.113 with 47 leaves, 0.337 with 26 and 0.332 with 28, where the same streams without the bad value read 0.114, 0.109 and 0.112 with 49, 46 and 49 leaves. The scope is narrower than the title: the stump needs the damaged feature to be the only one the target depends on, or the other features to offer no split.

<a id="spl-03"></a>
### SPL-03: The class-means test shortens the wait only at a leaf with one scored feature; with two or more the split still waits for `eps < tau`

- Severity: Medium      Confidence: high
- Checked: run (`clf_power.py`, both builds)
- Where: `hoeffding_tree_classifier/split.rs:272` (`ranks_above`), `:276-277`;
  `hoeffding_tree_classifier.rs:1979` (`second`), `:1985-2000` (the ANOVA is asked of the best
  feature only).
- What the code does: `should = beats_null && (second is none || best − second > eps ||
  eps < tau)`. The ANOVA enters `beats_null` only. The comparison with the runner-up keeps
  Hoeffding's `eps` on the difference of two merits.
- First principles: on a leaf with a weak real feature (gain `g`) and any other feature (true
  gain 0, sample gain `O(1/n)`), `best − second > eps` needs `g > eps`, the very condition the
  ANOVA was added to avoid. So the split waits until `eps < tau`, at `R² ln(1/δ) / (2 τ²)` rows,
  whatever the ANOVA says. A runner-up is a competitor only if it would itself be accepted
  against the null; when its own test does not reject, "which of the two" is not a question
  and the wait buys nothing.
- Shows up when: any leaf with two or more features that vary (every real use). Rows to the
  first split, `N(0,1)` against `N(d,1)`, `grace_period=100`, min / median / max:

  | case | `2e11f39` (5 seeds) | `2e0494b` (9 seeds) |
  |---|---|---|
  | d = 0.53, 1 feature | 8,000 / 8,500 / 10,200 | 200 / 500 / 600 |
  | d = 0.53, 2 features | 3,300 / 3,300 / 3,300 | 3,300 / 3,300 / 3,300 |
  | d = 0.53, 5 features | 3,300 / 3,300 / 3,300 | 3,300 / 3,300 / 3,300 |
  | d = 0.53, 2 features, `tau=0` | 8,000 / 8,500 / 10,200 | 7,200 / 8,200 / 10,200 |
  | d = 0.3, 1 feature | none by 12,000 | 1,200 / 1,400 / 1,900 |
  | d = 0.3, 2 features | 3,300 | 3,300 |

  With more than one feature the default tree splits at the same row as before the change,
  6.6 times later than the one-feature case the entry measured, and with three classes the
  horizon is 8,098 rows. (Accuracy on these streams is carried by the naive Bayes leaves and
  does not show the delay: `clf_acc.py`, 0.600 against 0.601.)
- Better answer: rank only against runners-up that themselves beat the null:
  `ranks_above = second is none || best − second > eps || eps < tau || !second_beats_null`,
  with `second_beats_null` the same test (ANOVA at `delta / n_features`, or `second > eps`)
  applied to the second feature. Two real features that cannot be told apart still wait for
  `tau`, which is what `tau` is for.
- Cost: one more F tail probability at an attempt; outputs move under the default
  `split_test`; no state change.
- On record: the entry's "splits in a median of 500 rows (`grace_period=100`, vs 8,600 before)"
  is a one-feature measurement; the builder's "Finds weak location splits an order of magnitude
  sooner than Hoeffding alone" does not say so. Not a reopened decision.
- New or older: arrived with this change (the rule it leaves in place is older).

<a id="spl-04"></a>
### SPL-04: The ANOVA's reference law does not hold at `delta = 1e-7` when a class is rare and the feature is skewed or sparse: 1% to 2.5% of noise leaves split

- Severity: Medium      Confidence: high on the level, medium on how often it matters
- Checked: run (`clf_null.py`, both builds); reproduced (`anova_level.py`)
- Where: `hoeffding_tree_classifier/split.rs:138-230`; `hoeffding_tree_classifier.rs:1985-2000`.
- What the code does: rejects equal class means when `f_sf(F, m − 1, d2) · n_features < delta`,
  at every attempt from the first (200 rows), whenever the majority share is at most
  `max_share_to_split` = 0.99.
- First principles: the F law needs each class mean to be normal out to the quantile used. At
  `delta = 1e-7` that is 5.3 standard errors. For a class of `n_c` rows and a feature of
  skewness `γ`, the relative error of the normal tail at `z` is about `exp(γ z³ / (6 sqrt(n_c)))`;
  with `n_c` = 4 (a 2% class at the first attempt) it is unbounded for any skewed law. For a
  0/1 feature with rate 0.01, two ones among 8 rows of the rare class already give `t > 5.3`,
  an event of probability about 2.8e-3 a look. A level of 1e-7 cannot be reached by a moment
  test on a handful of rows; class imbalance is the usual state of a leaf below the root.
- Shows up when: a rare class and a skewed, sparse or count feature, both independent.
  Re-implementation (`anova_level.out`, 20,000 streams, 20 looks to 4,000 rows; share with any
  rejection at nominal 1e-7 a look): normal 0, t(3) with a 2% class 0.0027, exponential 0.0005,
  lognormal(0,1) 0.0052, lognormal(0,1.5) 0.0141, Bernoulli(0.01) 0.0133; all 0 at 50/50.
  Library (`clf_null.b4.out`, streams that split; all 0 under `2e11f39` with one feature, and 0
  of 400 under `2e0494b` with `split_test="hoeffding"` in the Bernoulli case):

  | case | `2e0494b` |
  |---|---|
  | Bernoulli(0.01), 1 feature, class b 2%, 4,000 rows | 10 of 400 |
  | lognormal(0,1.5), 1 feature, class b 2%, 4,000 rows | 4 of 400 |
  | Bernoulli(0.01), 5 features, class b 2%, Gini, 6,000 rows | 4 of 200 |
  | lognormal(0,1.5), 5 features, class b 2%, Gini, 6,000 rows | 4 of 200 |
  | Bernoulli(0.01), 5 features, class b 2%, info gain, 12,000 rows | 0 of 150 |
  | normal, 1 feature, class b 2%, 4,000 rows | 0 of 300 |

  (The lognormal rows may include splits by [SPL-01](#spl-01)'s route; the Bernoulli rows cannot, and the
  `hoeffding` control is 0.)
- Better answer: a bound that is valid for the rows held, from numbers the observers already
  keep (per class: mean, variance, Kish `n_c`, min, max). The empirical Bernstein bound gives,
  for each class, `|mean_c − μ_c| ≤ sqrt(2 V_c L / n_c) + 7 R L / (3 (n_c − 1))` with
  `L = ln(2 m n_features / δ)` and `R` the feature's observed range in the leaf; reject when two
  classes' intervals are disjoint. Its second term keeps a class of a few rows from deciding
  (at `n_c = 8`, `R = 1`, two classes, one feature: 5.8, so no rejection is possible on a 0/1 feature), and for large `n_c` it needs
  `sqrt(2 L)` = 5.9 standard errors where the F-test needs 5.3, about 25% more rows than the
  entry measured. (With [SPL-01](#spl-01)'s clipping, `R` is at most 6 pooled sd.)
- Cost: outputs move under the default `split_test`; no state change; the same work at an
  attempt.
- On record: the entry and the builder state the level as `delta / n_features`; the entry's
  noise runs are 50/50 normal and t(3) streams. Not a reopened decision.
- New or older: arrived with this change.

<a id="spl-05"></a>
### SPL-05: A feature with few distinct values is re-bucketed at `0.25 sd` at the freeze although its values fit the slots exactly

- Severity: Low      Confidence: high
- Checked: run (`reg_scale.py`, both builds); derived
- Where: `hoeffding_tree_regressor/qo.rs:881-908` (the branch `a.radius == 0.0`).
- What the code does: while a leaf has seen at most `max_slots` distinct values it keeps them
  exactly. At the first attempt it buckets them at `c · sd` all the same (here not snapped to a
  power of two, unlike the other branch at `:919`). For integers `0..K−1`, `sd = 0.289 K`, so
  the radius exceeds 1 once `K ≥ 14` and neighbours share a bucket (at `K = 20`, radius 1.44:
  the cuts between 0|1, 3|4, 6|7, 9|10, 13|14 and 16|17 are gone at the root).
- First principles: an exact set of at most `max_slots` points is the best observer the budget
  allows; quantising it loses cuts and saves nothing.
- Shows up when: ordinal features of 14 to 32 levels. `y = 1{x0 > 3.5} + ...`, `x0` uniform on
  0..19: RMSE over rows 200 to 2,000 is 0.171 against 0.118 under the old default (0.165
  against 0.135 with the step at 9.5), and the tree ends with 6 leaves in place of 4; the tail
  RMSE is the same (0.100), because a child re-buckets on another alignment. With 12 or 30
  levels the two builds agree.
- Better answer: in the exact-points branch, freeze at `min(c · sd, largest power of two not
  above the smallest gap)`, so that distinct values stay distinct while they fit.
- Cost: none in state; outputs move for such features only.
- On record: nothing found.
- New or older: arrived with this change.

<a id="area-ens"></a>
## Tree ensembles and half-space trees (ENS)

*9 findings. The area covers `half_space_trees`' learned limits, the pools' calibration. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-ens).*

*[ENS-01](#ens-01) to [ENS-04](#ens-04), [ENS-08](#ens-08) and [ENS-09](#ens-09) concern `half_space_trees` and were run on the built library;
[ENS-05](#ens-05) to [ENS-07](#ens-07) concern the ensemble wrappers, which no Python builder reaches, so they rest on the reviewer's
own numpy implementation of the two formulas (`pool_cal.py`), labelled "reproduced".*

<a id="ens-01"></a>
### ENS-01: The learned limits are the first window's minimum and maximum: one gross value there blinds the detector on that feature for the rest of the stream

- Severity: High      Confidence: high
- Checked: run (`hst_learned.py` part B, builds `2e11f39` and `2e0494b`; `hst_qbox.py`, build `2e0494b`); the better rule also reproduced (`hst_rules.py`, the reviewer's own half-space trees)
- Where: `crates/rheon-core/src/hst.rs:750-768` (`record_warm_row`: running `min`, `max`), `:339-351` (`nondegenerate_bounds`: `[min - 0.5 span, max + 0.5 span]`), `:794-817` (`close_first_window_learned`: the bounds are fixed here and never change), `:431-447` (the cuts mapped onto the bounds).
- What the code does: each omitted feature's workspace is built from the smallest and the largest value its first window held, widened by half their span on each side. The trees' cuts are then spread over that box, and the box is kept for the life of the stream.
- First principles: A sample range has a breakdown point of `1 / n`: one value moves it as far as it likes. This is a model whose input is, by its purpose, a stream with gross values in it, and at 1% contamination a window of 250 rows holds at least one with probability 0.92. When one value `G` sits far from the bulk, the box is about `2 G` wide and the bulk of width `s` fills a share `s / (2 G)` of it. A cut on that feature falls uniformly in the middle 70% of its node's side, so the chance that it separates anything inside the bulk, or the bulk from a 6 sd outlier, falls in proportion: the feature stops carrying information, and it still takes its share of the cuts. Nothing later can repair it, because the limits are learned once. The whole first window is in the buffer when the limits are fixed, so its order statistics cost nothing more to read than its extremes.
- Shows up when: one row of the first window holds a sentinel (-999, 1e6), a unit slip (a factor of 100 or 1,000), a missing value stored as 0 in a feature whose level is far from 0 (a price of 100 with a spread of 1 puts 0 at -100 sd), or simply a large anomaly. Two standard-normal features, the value `G` on feature 0 at row 100, then 1% of rows at -6 sd on feature 0; rank AUC of the score over rows 250 to 3,999, mean of 5 streams, default settings:

  | `G` (sd) | `limits=None` at `2e0494b` | explicit `limits=(-8, 8)` | median score, ordinary / outlier (`limits=None`, first stream) |
  |---|---|---|---|
  | none | 0.994 | 1.000 | 0.847 / 0.981 |
  | 10 | 0.990 | 1.000 | 0.606 / 0.958 |
  | 30 | 0.947 | 1.000 | 0.594 / 0.822 |
  | 100 | 0.829 | 1.000 | 0.511 / 0.705 |
  | 1,000 | 0.546 | 1.000 | 0.512 / 0.508 |
  | 1e6 | 0.502 | 1.000 | 0.511 / 0.508 |

  No warning in any row. (Under `2e11f39` the default scored 0.308 on all six, the inversion of [RUN-09](REVIEW-2026-12-11.md#run-09), so the default is better than it was at every `G`; the point is what the fix leaves.) The built library itself, handed the first window's quantile box as explicit limits (`hst_qbox.py`, build `2e0494b`), scores 0.995 at every `G`, with a box on feature 0 of about (-5.2, 5.6) throughout. The reviewer's own implementation shows the same fall for the range rule at any margin (0.94, 0.54, 0.54 at `G` = 30, 1,000, 1e6 for the library's margin) and none for a quantile rule (0.998 at all three).
- Better answer: take the box from the buffered first window's quantiles, not its extremes: centre `(q05 + q95) / 2`, half-width `1.7 (q95 - q05)` (weighted quantiles under row weights). On 250 Gaussian rows this is the box the present rule gives (`min`, `max` near -2.8 and +2.8 sd, so a box of about -5.6 to +5.6 sd), it is shift and scale equivariant in the same way, and it does not move until more than 5% of the window is contaminated. In `hst_rules.py` it matches the present rule on clean Gaussian rows (0.998 against 0.998), on uniform rows with outliers just outside the support (0.988 against 0.991) and on heavy-tailed rows (0.984 against 0.994), and holds 0.998 where the present rule falls to 0.54.
- Cost: one sort of the buffer a feature when the first window closes; no state; the default's scores move slightly on every stream (a different box) and a schema-74 state saved inside its first window would close on the new rule. Where the buffer is a sample ([ENS-08](#ens-08)) the quantiles are the sample's.
- On record: "`half_space_trees` learns omitted feature `limits` from the first window by default ..." states the `(min, max)` rule and the margin and tests it with 1% of rows at -6 sd, which widens the box by a factor of about 1.6 and does no harm (confirmed: AUC 1.000 with three such rows in the first window). Nothing found on a gross value. Not a reopened decision.
- New or older: arrived with this change; a defect of the fix for [TREE-08](REVIEW-2026-12-11.md#tree-08) and [RUN-09](REVIEW-2026-12-11.md#run-09).
- **The lead's note:** Run again with `lead_ens_bkr.py`: `half_space_trees` at its defaults on three features at a level of 100 with unit spread, where later 1% of rows sit 6 sd above the level in one feature. The measure is the rank AUC of the score after the first 500 rows, mean of 5 streams, with the lowest stream in brackets. At `2e0494b`: 0.931 (0.836) on the clean stream, 0.582 (0.492) with one value of 0.0 among the first 250 rows, 0.867 (0.775) with one value of 95 and 0.817 (0.756) with one of 80. At `2e11f39` all four read 0.518 (0.489), which is [RUN-09](REVIEW-2026-12-11.md#run-09), so the change is the better state and one early bad value takes most of it back.

<a id="ens-02"></a>
### ENS-02: The limits are learned once and nothing reports that the data has left them; a feature that is constant through the first window gets a box guessed from its level

- Severity: Medium      Confidence: high
- Checked: run (`hst_learned.py` parts C and D, `hst_extra.py` part 1, build `2e0494b`); the better rule reproduced (`hst_rules.py`)
- Where: `crates/rheon-core/src/hst.rs:794-817` (bounds fixed at the first close), `:352-364` (the constant-feature box: `[c - |c| / 2, c + |c| / 2]`, or `[-0.5, 0.5]` at `c = 0`), `:704-748` and `crates/rheon-polars/src/stream/hst_limits.rs` (the only notice: explicit limits, first window only).
- What the code does: after the first window the workspace never changes. Rows outside it fall into the outermost cell on that feature; once a whole reference window sits there, every row reads the same dense cell. A feature with `min == max` in the first window has no span to widen, so the code centres a box on its value with half-width `|c| / 2`.
- First principles: (a) The mass profile already tumbles every window because the stream is expected to move; the box it is measured in is the one part that cannot follow. A detector that emits one constant has failed silently, and the model holds what it needs to say so: the share of a window's weight that fell outside the box, to be compared with the model's own 10% mass limit. (b) A constant window carries no information about a feature's scale. A box of half-width `|c| / 2` reads the scale from the level, which is not shift equivariant (the entry claims shift equivariance per feature; it holds only where the first window has a span): the result depends on how far from 0 the constant happens to sit.
- Shows up when:
  - a level shift after the first window (both features move by `S` sd at row 2,000, outliers 6 sd below the new level, AUC over rows 2,250 on, 5 streams): `S` = 3: 1.000; 6: 1.000; 12: 0.500; 30: 0.500, and at 12 and 30 every scored row has the same score. Explicit limits that cover both regimes: 1.000. Warnings: 0, with learned limits and with explicit ones (`hst_extra.py`: a move of +20 leaves one distinct score over 1,500 rows and no notice in either mode).
  - a feature constant through the first window, `N(c, 1)` afterwards, outliers at `c - 6`: AUC 0.357 at `c = 0` (below one half: the inversion of [RUN-09](REVIEW-2026-12-11.md#run-09) again, at the defaults), 0.920 at `c = 5`, 0.508 at `c = 1000`; explicit limits 1.000 in all three.
- Better answer: learn the box again at each swap from the window that becomes the reference (with [ENS-01](#ens-01)'s quantile rule), rebuilding the reference profile from that window's buffered rows; the first window already does exactly this. In `hst_rules.py` that rule scores 0.998 after a 12 sd shift (0.56 fixed) and 0.88 under a trend of 2 sd a window (0.54 fixed), and loses nothing on stationary streams (0.998, 0.998, 0.989, 0.987 on the four stationary cases against 0.998, 0.997, 0.991, 0.994). If the buffer is unwanted, the smaller steps are: (1) raise the existing one-time notice in both modes when a closing window has more than the model's own 10% of its weight outside the box on any feature; (2) give a feature with no span in the first window no cuts (a side of 0 in the unit cube, so the draw never picks it) instead of a guessed box.
- Cost: the full rule holds each window's rows, `8 (k + 1)` bytes a row within `max_state_bytes` as the first window's buffer already is (6 KB at 250 rows of two features, beside 82 KB of masses), and one forest build a swap; scores move after every swap. The notice costs one number a feature. Explicit limits are untouched, so river parity stays.
- On record: the builder's text says to use `random_cut_forest` "when feature ranges drift continuously after the first window", so the drift case is a stated limit and this reopens it only as far as the silence goes and the cost of following it, which the first window shows to be small. The constant-feature box is described as "scale-equivariant"; its dependence on the level is not discussed.
- New or older: arrived with this change (a fixed `(0, 1)` box could not follow either); a limit of the fix for [TREE-08](REVIEW-2026-12-11.md#tree-08).

<a id="ens-03"></a>
### ENS-03: Under `window_size` with learned limits, every zero-weight row read after the first period has closed rebuilds the forest and replays the buffer: 337 microseconds a row against 2 to 5

- Severity: Medium      Confidence: high
- Checked: run (`hst_extra.py` part 3, build `2e0494b`; the same script under `2e11f39` for the earlier cost)
- Where: `crates/rheon-core/src/hst.rs:826-848` (`score_pending_learned`: `finalize_bounds`, `build_trees_normalized`, a fresh `r`, `replay_warm_buf`, on every call), reached from `score_of` at `:879-889` and from `predict` and `predict_at` through `read_at`.
- What the code does: on the clock, the first period is closed by the next row of positive weight. A row of weight 0 (or a `predict`) whose stamp is past the period's end is, rightly, read against the profile the close will produce, and the code produces it from scratch for that one read and discards it.
- First principles: the forest and the reference profile at that point are a pure function of state that does not change between such rows, so the work is `O(n_trees 2^height + rows_buffered n_trees height)` a row for a result that could be formed once. Reading rows at weight 0 after a fitting period is the library's own way to score without learning, so a run of them is an ordinary input.
- Shows up when: `window_size=250` on a clock of one unit a row, `limits=None`, 250 learned rows, then 20,000 rows of weight 0, then 1,000 learned rows (dev-wheel build, shared cores): 7.17 s, 337 us a row. The same rows all at weight 1: 0.11 s, 5.0 us a row. The zero-weight stream with explicit limits: 0.04 s, 2.1 us a row. Under `2e11f39` (fixed limits): 0.02 s. The cost grows with `n_trees`, `2^height` and the buffered rows.
- Better answer: keep the pending forest and profile in a field that is not part of the saved state (derived, rebuilt on demand, dropped when the first window closes), filled on the first such read. Nothing is learned and no clock moves, so the zero-weight rule holds.
- Cost: transient memory equal to one profile and the cuts (the size the state reaches anyway at the close); no output moves.
- On record: nothing found. The function is marked cold.
- New or older: arrived with this change.

<a id="ens-04"></a>
### ENS-04: The score is not free of the weights' scale: the stop rule's tie at exactly 10% of the reference mass falls one way at unit weights and the other at weights of 0.1

- Severity: Low      Confidence: high
- Checked: run (`hst_wscale.py`, builds `2e11f39` and `2e0494b`: the same numbers under explicit limits)
- Where: `crates/rheon-core/src/hst.rs:907` (`size_limit = 0.1 * ref_mass`), `:922` (`if rm < size_limit`); the claim at `:61-63` of the module text and in the guide ("uniform weight scaling leaves `score` invariant").
- What the code does: a tree's walk stops at the first node whose reference mass is below `0.1 *` the root's. At unit weights both are whole numbers, and a node holding exactly 25 of 250 rows is not below (`0.1 * 250` rounds to 25). With every weight 0.1 the two masses are rounded sums: 25 additions of 0.1 give 2.500000000000001 and `0.1 *` (250 additions of 0.1, which give 25.000000000000085) is 2.500000000000009, so the same node is below and the walk stops a level early (computed in Python's floats).
- First principles: scaling every weight by a constant changes no evidence, and the documents say the score is unchanged. A comparison at a tie that whole-number counts produce often (any node with exactly a tenth of the window) is decided by rounding, so the result depends on whether the weight is a power of two.
- Shows up when: every weight is the same constant `c`, 3,000 rows, two features, explicit limits (-8, 8): `c` = 0.5, 3, 1024: 0 of 2,750 scored rows differ from unit weights; `c` = 0.1, 0.001, 1000.1: 515 rows differ, by up to 0.0119. With learned limits at `2e0494b`: 905 rows, up to 0.0116.
- Better answer: compare with a relative tolerance far above the summation error and far below one row's share: `rm < size_limit - 1e-9 * ref_mass`. At unit weights with any window under 1e8 rows this is river's rule to the bit (the difference `0.1 W - rm` is a multiple of 0.1 or 0), and under any uniform scale a tie stays "not below".
- Cost: none; scores move only under weights that are not whole numbers or powers of two.
- On record: the module text and the guide state the invariance. Nothing found on the tie.
- New or older: older (the same numbers at `2e11f39`); the change's entry repeats the claim.

<a id="ens-08"></a>
### ENS-08: The first-window buffer is only required to hold one row: a forest close to its byte cap builds the second window's reference from two rows scaled up to the window's weight

- Severity: Low      Confidence: high (mechanism), medium (weight in practice)
- Checked: run (`hst_learned.py` part G, `hst_extra.py` part 4, build `2e0494b`); arithmetic read from `hst.rs`
- Where: `crates/rheon-core/src/hst.rs:168-179` (`warm_row_cap = (cap - state_bytes) / (8 (k + 1))`), `:260-277` (validation: the state plus one buffered row must fit), `:769-788` (past the cap a reservoir keeps a uniform sample), `:483-510` (`replay_warm_buf` scales the sample to the window's weight).
- What the code does: the buffer takes whatever the cap leaves after the forest's own bytes. With 8 trees of height 10 and two features the state is 262,073 bytes of the default 262,144, so 71 bytes are left: two rows. The 250 rows of the first window are then represented in the second window's reference profile by two of them at weight 125 each. No notice is raised.
- First principles: the stop rule compares a node's mass with 10% of the root's, so the reference must resolve a 10% share; from a sample of `m` rows that share has a relative standard error of `3 / sqrt(m)`. Two rows resolve nothing. A guard should ask for what the method needs (the condition), and "one row fits" is necessary and not sufficient.
- Shows up when: the forest's state is within a few hundred bytes of the cap. On the stream of part G the second window's ordinary rows have a median score of 0.983 over 89 distinct values at the default cap and 0.918 over 195 with `max_state_bytes=4e6`, with identical scores from the third window on; on another stream (`hst_extra.py`) 0.903 against 0.923. At the default forest the buffer holds 7,513 rows of two features and 221 of a hundred, which is harmless (a sample of 221 of 250).
- Better answer: refuse at validation, in the model's usual words, unless the buffer can hold `min(window_rows, 256)` rows (a 10% share to about 19%), naming the cap that would do; or hold the buffer outside the cap's accounting, since it is freed at the first swap.
- Cost: a refusal where today the second window's scores are unreliable; no state, no output moves otherwise.
- On record: the entry says the buffer is "strictly bounded within `max_state_bytes`"; nothing on how small it may be.
- New or older: arrived with this change.

<a id="ens-09"></a>
### ENS-09: The notice on explicit limits fires on a single value and advises the step that breaks the detector

- Severity: Low      Confidence: high
- Checked: run (`hst_qbox.py`, build `2e0494b`)
- Where: `crates/rheon-core/src/hst.rs:704-748` (`record_explicit_oob`: any `v < lo || v > hi`; `flush_explicit_oob`), `crates/rheon-polars/src/stream/hst_limits.rs` (the words: "out-of-range rows collapse onto boundary leaves and anomaly scores can invert. Omit limits to learn bounds from the first window, or widen limits ...").
- What the code does: the notice is raised when any one positive-weight value of the first window lies outside a feature's explicit limits, whatever share of the window that is, and tells the user to omit the limits or widen them.
- First principles: the harm the notice describes (rows collapsing onto boundary leaves, scores inverting) needs a material share of the reference mass outside the box; the model's own measure of "material" is its 10% mass limit. One value outside well-chosen limits is an anomaly, which is what the limits are there to expose, and it harms nothing. The condition should be the thing itself: the share of the window's weight outside the box.
- Shows up when: limits that fit the bulk and a first window with one gross value. On the streams of [ENS-01](#ens-01) with limits of about (-5.2, 5.6) the detector works (AUC 0.995 at every `G`), the notice is raised on all 5 streams at every `G` from 10 up, and following its first suggestion (`limits=None`) takes the AUC to 0.990, 0.947, 0.829, 0.546 and 0.502.
- Better answer: raise the notice when the weight outside a feature's limits in the first window passes a share (the 10% the stop rule already uses, or a smaller stated one), report that share in the words, and keep counting in later windows ([ENS-02](#ens-02)). Until [ENS-01](#ens-01) is fixed, do not advise omitting limits on the evidence of one value.
- Cost: one weight sum a feature in place of two extremes; the notice appears less often.
- On record: the entry describes the notice as raised "if any explicit feature's first-window values fall outside its configured bounds", so the condition is as designed; the reasoning for "any" over a share is not given. This reopens it on the evidence above.
- New or older: arrived with this change.

<a id="ens-05"></a>
### ENS-05: The pool's lean is an all-history least squares with no forgetting, beside a calibration that was given one: after a change it lags by about 1.5 times the stream's age

- Severity: Medium (core-only)      Confidence: medium (mechanism high; the size on the library's own streams was not measured)
- Checked: reproduced (`pool_cal.py` part 7, `pool_lean_alt.py`; outputs `pool_cal.out`, `pool_lean_alt.out`); wiring read
- Where: `crates/rheon-core/src/ensemble.rs:705-756` (`PoolLean`: `cov`, `var`, `lean`, `learn`); used at `ensemble/bagging.rs:608` and `:729`, `ensemble/boosting.rs` likewise; never reset (`bagging.rs:242`, `boosting.rs:285` are the only assignments).
- What the code does: `a = clamp(A / B, 0, 1)` with `A = sum w <b_bar - s_bar, e_y - s_bar>` and `B = sum w |b_bar - s_bar|^2` summed from the stream's first labelled row. The sums are never discounted and never returned toward a prior; `A` is kept unclamped, so it can run far below 0 while the read shows 0.
- First principles: This is follow-the-leader on a quadratic loss. Its regret bound (the one the code states) is against the best *fixed* lean over the whole stream. The wrappers exist for streams that change: the members are adaptive trees, some of the bagging and boosting rules carry a drift detector, and a detector's reset replaces a member, after which its naive Bayes and its shares are different forecasts. The right lean is then a moving quantity (naive Bayes is poor in fresh leaves and good in mature ones), and a mean over all history follows a move at rate `1 / t`: after `T1` rows at one lean, `t` more rows move the estimate by about `t / (T1 + t)`. The same change gave the calibration a device for exactly this (a share `1 / (t + 1)` returned to the prior, which bounds the cost of a change by `ln(105 t)` whatever `t`); the lean, fitted in the same place on the same rows, has none.
- Shows up when: the better of the two pooled forecasts changes late in a stream. Two classes, shares shrunk toward 1/2, naive Bayes uninformative for `T1` rows and equal to the true posterior afterwards (an extreme case, chosen to show the rate):

  | `T1` | rows after `T1` until `a` passes 0.5 | Brier over the next 2,000 rows, leaned pool | with `a = 1` |
  |---|---|---|---|
  | 500 | 845 | 0.3438 | 0.3123 |
  | 5,000 | 7,742 | 0.4106 | 0.2942 |
  | 50,000 | 78,314 | 0.4178 | 0.3163 |

  For comparison (part 5 of the same script) the calibration follows a fourfold change of the right temperature in 31, 54 and 54 rows at `T0` = 2,000, 20,000 and 100,000.

  A milder change and two alternatives (`pool_lean_alt.py`, 4 streams a row; "sharp": naive Bayes over-confident by a factor of 3 on the logit for `T1` rows, then the true posterior; Brier over the 2,000 rows after `T1`; "mixture" is a Bayes mixture over nine leans with the calibration's own share):

  | case | `T1` | the code's leader | `A` clamped into `[0, B]` | mixture | naive Bayes alone (the right lean after `T1`) | lean 2,000 rows on: leader / mixture |
  |---|---|---|---|---|---|---|
  | noise | 5,000 | 0.4125 | 0.3782 | 0.3029 | 0.3004 | 0.050 / 0.998 |
  | noise | 50,000 | 0.4125 | 0.4076 | 0.3016 | 0.2980 | 0.000 / 1.000 |
  | sharp | 5,000 | 0.3150 | 0.3150 | 0.3019 | 0.3004 | 0.677 / 0.998 |
  | sharp | 50,000 | 0.3144 | 0.3144 | 0.3001 | 0.2980 | 0.634 / 1.000 |
  | no change | | 0.3000 | 0.3000 | 0.3001 | 0.2999 | 0.987 / 0.988 |

  So the size runs from 5% of the Brier score in the mild case to a third in the extreme one, the mixture removes it in both, and it costs nothing where nothing changes.
- Better answer: fit the lean by the device the calibration already uses. Either (a) a Bayes mixture over a small grid of leans (`a` in `{0, 1/8, ..., 1}`, nine weights) under the Brier or the log loss, with the same `eta` and the same share `eta / (1 + N)`: its cost against a lean that changes `m` times is `O(m ln T)` and it has no time scale; or (b) fold the lean into the calibration's grid as a third axis read from the two pools. Short of that, clamp `A` into `[0, B]` after each row, which costs nothing and removes the debt a long poor spell builds up below 0; the table shows it helps only in that case and only a little.
- Cost: (a) 9 `f64` in place of 2 a wrapper and nine weighted reads a row; the emitted probabilities move; a state saved with the two sums loads at the uniform prior.
- On record: "A tree ensemble leans between its members' pooled shares and pooled naive Bayes" states the leader form and its bound and does not discuss change. Not a reopened decision: the bound is right, and it is a bound against a fixed lean.
- New or older: arrived with this change.

<a id="ens-06"></a>
### ENS-06: The calibration's map has no class term: a pool with a class bias keeps most of it

- Severity: Low (core-only)      Confidence: medium
- Checked: reproduced (`pool_cal.py` parts 2 and 3)
- Where: `crates/rheon-core/src/ensemble/pool_calibrator.rs:8-21` (the grid), `:54-76` (the map `q_k = (1 - g) p_k^b / sum_c p_c^b + g / K`), `:260-278`.
- What the code does: every map of the grid treats the classes alike (in two classes `logit q = b logit p`, a slope through the origin, then a pull toward `1 / K`). No map moves probability from one class to another at a given pool.
- First principles: A calibration map for a forecast has, at the least, a slope and a location (in two classes Platt's `logit q = a + b logit p`; in `K` classes temperature plus one offset a class). The slope alone is the right family for the defect the entry describes (a vote share is pulled toward uniform, symmetrically), and part 2 confirms it: on a vote-share pool `p = p*/2 + 1/4` the calibrated log loss is within 0.007 to 0.011 of the exact inverse at base rates 0.50, 0.71 and 0.87, and the class's mean forecast is within 0.005 of its frequency. But a location error is the ordinary error of members that lag a change of the class mix (a leaf's shares are a mean over its history) or of naive Bayes on dependent features under imbalance, and the grid cannot express it.
- Shows up when: the pool is `logit p = logit p* - c` (balanced truth, 4,000 rows, scored from row 500, 10 streams):

  | `c` | raw | calibrated | best map of the grid in hindsight | slope and intercept in hindsight | class 1: mean forecast minus frequency, raw / calibrated |
  |---|---|---|---|---|---|
  | 0 | 0.4606 | 0.4615 | 0.4606 | 0.4604 | -0.001 / -0.001 |
  | 0.5 | 0.4785 | 0.4787 | 0.4777 | 0.4604 | -0.073 / -0.070 |
  | 1 | 0.5336 | 0.5184 | 0.5175 | 0.4610 | -0.146 / -0.125 |
  | 2 | 0.7485 | 0.5937 | 0.5928 | 0.4632 | -0.274 / -0.158 |

  The calibration does all its grid allows (within 0.001 of the best map) and leaves 0.02, 0.06 and 0.13 nats a row at `c` = 0.5, 1 and 2 that a location term removes.
- Better answer: a prior-shift correction beside the grid, at `K` numbers of state: carry, with the calibration's own `eta` and share, each class's summed label weight and summed forecast, and multiply the tempered pool by their ratio before normalising (`q_k` proportional to `s_k * n_k / f_k`, the one-step form of the EM prior correction). It is the identity when the pool's class means match the labels', keeps `sum_k q_k = 1`, and needs no step size.
- Cost: `2 K` `f64` a wrapper, `O(K)` a row; outputs move only where the pool's class means are off; the emitted class would have to stay decided on the pool before the map, as now.
- On record: the calibrator's own text says the map "treats the classes alike" and gives that as a property. Nothing found on a location term.
- New or older: arrived with this change.

<a id="ens-07"></a>
### ENS-07: The calibration's grid has no ceiling between 0 and 1/64, and its prior is not centred on the identity

- Severity: Low (core-only)      Confidence: high (arithmetic), medium (weight in practice)
- Checked: reproduced (`pool_cal.py` parts 1 and 6); derived
- Where: `crates/rheon-core/src/ensemble/pool_calibrator.rs:8-21`, `:173-183` (the uniform prior).
- What the code does: ceilings `{0, 1/64, 1/32, ..., 1/2}`; temperatures 1/4 to 32 (four below 1, ten above); a uniform prior over the 105 maps.
- First principles: (a) A pool that puts an exact 0 on the class that occurs gives every `g = 0` map a likelihood of 0, so after one such row the posterior lives on `g >= 1/64` until the share brings `g = 0` back, and with `g >= 1/64` a two-class forecast cannot pass `1 - 1/128 = 0.992` (`1 - (K - 1) / (64 K)` in general). A lapse rate `e` is best served by `g = 2 e`; the grid's first step serves `e = 1/128` and nothing smaller. (b) The uniform prior's mean map is not the identity: its mean ceiling is 0.14 and two thirds of its temperatures sharpen, so the first row reads a pool of 0.60 as 0.735, 0.90 as 0.859 and 0.99 as 0.900.
- Shows up when: (a) members that emit exact shares (majority leaves) and an accurate ensemble. Exact pool, right with probability `1 - e`, 20,000 rows, scored from row 500:

  | `e` | calibrated log loss | entropy of `e` (the best any constant confidence can do) |
  |---|---|---|
  | 0.05 | 0.2033 | 0.1985 |
  | 0.01 | 0.0574 | 0.0560 |
  | 0.002 | 0.0177 | 0.0144 |
  | 0.0005 | 0.0087 | 0.0043 |

  (b) short streams: on a pool that is already calibrated the calibration costs 0.031 nats a row over the first 50 rows, 0.019 over 200, 0.0034 over 2,000 and 0.0005 over 20,000 (1.5, 3.7, 6.8 and 11.1 nats in all; the stated bound is 8.6 to 14.6).
- Better answer: (a) continue the ceilings geometrically to 1/1024 (four more columns, 165 maps, `ln 165 - ln 105 = 0.45` nats on the bound, once). (b) Put a fixed fraction of the prior, say one half, on the identity map: the cost to a pool that needed nothing falls from `ln 105 + ln T` to `ln 2 + ln T`, and every other map's bound rises by `ln 2`.
- Cost: (a) 60 more `f64` a wrapper and four more ceiling terms a row; (b) none. Both move the emitted probabilities by small amounts; saved calibrations load as they are (the grid's shape is fixed in the state, so (a) needs a loader for the 105-map form).
- On record: the entry gives the grid and the bound; the choice of ceilings and of a uniform prior is stated, not derived. The absolute sizes here are small, which is why this is Low.
- New or older: arrived with this change.

<a id="area-bkr"></a>
## Bandit and KRLS (BKR)

*5 findings. The area covers the bandit's `sigma_hat` and `alpha`, `krls`'s scale freeze. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-bkr).*

<a id="bkr-01"></a>
### BKR-01: The `krls` scale freeze trusts an independent-rows standard error; on persistent features, or after unrepresentative first rows, it freezes a wrong scale for good and the default fits the mean again

- Severity: High      Confidence: high
- Checked: run (`krls_serial.py`, `krls_freeze.py` part (b); b4)
- Where: `crates/rheon-core/src/krls/scale.rs:192-226` (`try_freeze`: `(excess / n_kish).sqrt() <= precision`),
  `:259-270` (frozen "for the life of the model"), `krls.rs:966-970`.
- What the code does: the scales freeze at the first row where every feature's
  `sqrt((beta* - 1)/n_kish)` is at most 0.25, `n_kish` the Kish count of rows. For features that
  look Gaussian in their first rows that is row 32, whatever else is true of the stream. From then
  on `1/sd_j` never moves.
- First principles: `Var(ln v) = (beta - 1)/n` is the variance of a sample variance over `n`
  independent draws. For a serially correlated feature the squares `(x - m)^2` are correlated
  too, and the variance of their mean is `(beta - 1)/n` times the long-run factor
  `1 + 2 sum rho_k((x-m)^2)`; for a Gaussian AR(1) with coefficient `phi` that factor is
  `(1 + phi^2)/(1 - phi^2)`, 50 at `phi = 0.99`, and the sample variance over a window much
  shorter than the feature's memory is also biased low (a path of 32 steps covers a small part of
  the stationary range). The test passes at row 32 with a true standard error many times 0.25.
  This is a library for time series: a level, a spread, a slow moving average, a volatility
  estimate are all persistent. The same holds without serial correlation whenever the first few
  dozen rows are not drawn from the stream's law (a quiet opening, an upstream feature still
  warming up). Because the frozen scale is permanent, the error is too.
- Shows up when (b4, 3 features, target `sin(2 x0) + x1 x2 + 0.1 noise`, 12,000 rows, tail = last
  3,000, 4 seeds, every feature of stationary sd 1):

  | AR(1) coefficient | `gamma` unset: tail RMSE by seed | explicit `gamma = 1/3`: tail RMSE | sd of x0's first 32 rows |
  |---|---|---|---|
  | 0 | 0.284, 0.316, 0.284, 0.193 | 0.240, 0.256, 0.243, 0.205 | 1.12, 0.91, 0.87, 1.27 |
  | 0.9 | 0.674, 0.359, 0.547, 0.344 | 0.345, 0.199, 0.223, 0.255 | 0.58, 0.56, 0.43, 1.37 |
  | 0.99 | 1.276, 1.161, 0.924, 0.831 | 0.405, 0.156, 0.222, 0.219 | 0.20, 0.17, 0.38, 0.61 |
  | 0.999 | 0.816, 1.341, 0.997, 0.800 | 0.233, 0.183, 0.160, 0.123 | 0.06, 0.05, 0.14, 0.17 |

  The first prediction appears at row 25 to 44 in every cell. At `phi = 0.99` the default's error
  is 3 to 7 times the explicit width's. Second input (`krls_freeze.py` (b)): independent features
  whose spread is 0.1 for the first 50 rows and 1 afterwards: frozen at row 32, tail RMSE 1.149
  against 0.274 with no quiet opening (target sd 1.199: the model predicts the mean), and the same
  at 200 and 1,000 quiet rows. The model reaches its 100 atoms in every case and nothing in the
  output separates these runs from a healthy one.
- Better answer: make the test's sample size the effective one. The cheapest form that keeps one
  pass and bounded state is batch means on `(x - m)^2`: keep the variance in dyadic blocks (a few
  numbers per feature per level, `O(k log n)` in all), estimate `Var(ln v)` from the spread of the
  block variances at the coarsest level with enough blocks, and freeze when that is at most
  `scale_precision`. For independent rows it gives the present row counts; for `phi = 0.99` it
  waits some thousands of rows. Then add a check that a frozen scale is still right: keep a
  slow running variance per feature after the freeze (2 numbers a feature) and report through a
  health field, or `withheld_reason`, when `ln(v_now / v_frozen)` leaves a band such as
  `ln 4`. The freeze itself has to stay permanent (the dictionary's Gram matrix needs one
  kernel), which is the reason the test before it has to be sound.
- Cost: `O(k log n)` doubles while warming, 2k after; the freeze row moves for dependent features
  only if the block estimate agrees with the present one on independent ones (worth checking on
  the fixtures); outputs move for `gamma` unset; schema addition.
- On record: the entry derives "Gaussian features freeze around `n_kish ~ 32` (`~128` at kurtosis
  9)" and tests independent features at four scales. Nothing in the entry or in `scale.rs`
  mentions serial dependence or a scale that drifts after the freeze. Not a reopened decision:
  the freeze by a precision test is kept, its sample size is what is wrong.
- New or older: arrived with this change (it is a defect of the fix for [CEN-02](REVIEW-2026-12-11.md#cen-02)). Before, the same
  streams failed or not by their unit alone.
- **The lead's note:** Run again with `lead_ens_bkr.py`: `krls` on two AR(1) features with coefficient `phi`, target `tanh(2 x0) x1 + 0.1 e`, 10,000 rows, tail RMSE of the last 2,500 over four streams, the default against `gamma=0.5` written. At `2e0494b`, `phi` 0: 0.113 to 0.119 against 0.113 to 0.122. `phi` 0.95: 0.148 to 0.199 against 0.107 to 0.136. `phi` 0.995: 0.363 to 0.692 against 0.108 to 0.124. At `2e11f39` the default equals `gamma=0.5` in every row.

<a id="bkr-02"></a>
### BKR-02: `sigma_hat` counts the prior's misfit as noise: a strong signal inflates it by `ridge |theta|^2 / t`, and exploration widens with the size of an effect that is common to all arms

- Severity: Medium      Confidence: high
- Checked: run (`bandit_sigma.py`, `bandit_snr.py`; b4) and derived
- Where: `crates/rheon-core/src/bandit.rs:1393-1414` (the running mean of `e^2/(1 + h)`),
  `:1302-1322` (the residual against the prior-shrunk fit), `:680-690` (`sigma_hat_at`).
- What the code does: `sigma_hat^2` is the decayed mean, pooled over arms, of the logged arm's
  recursive residuals `e^2/(1 + h)`, `e` taken against a fit shrunk to the prior (slopes to 0 in
  standardized coordinates, the intercept to the pooled mean reward), from the second learned row on.
- First principles: for ridge least squares with a fixed prior the recursive residuals sum to the
  penalised criterion at the final fit, not to the residual sum of squares:
  `sum e_t^2/(1 + h_t) = |y - Z theta_hat|^2 + ridge |theta_hat|^2`. Dividing by `t` gives
  `sigma^2 + ridge sum_a |theta_a|^2 / t`: an unbiased noise estimate only when the coefficients
  are of the size the prior states, that is about one noise sd per standardized feature. A
  coefficient of `S` noise sds adds `S^2` per arm per feature, and with no decay the excess fades
  only as `1/t`. The prior misfit is not noise, and the confidence width should not scale with it.
- Shows up when: the explained part of the reward is large next to its noise. Logged stream, two
  arms, two features, reward `= arm intercept + S (x0 - x1) + N(0, 1)` (`bandit_sigma.py`; the
  ratio `sigma_hat(S)/sigma_hat(0)` is read exactly from scores, since the width does not depend
  on rewards):

  | rows | S = 1 | S = 10 | S = 100 | static-prior prediction `sqrt(1 + 4 S^2/t)` at S = 100 |
  |---|---|---|---|---|
  | 300 | 1.019 | 2.149 | 19.003 | 11.590 |
  | 1,000 | 1.006 | 1.453 | 10.576 | 6.403 |
  | 10,000 | 1.001 | 1.056 | 3.530 | 2.236 |
  | 100,000 | 1.000 | 1.006 | 1.467 | 1.183 |

  The measured excess is 2.7 to 2.9 times the static formula's (the standardization and the reward
  centre are still moving while the first residuals are taken), with the same `1/t` shape. In an
  intercept-only stream with arm means 0 and 100 noise sds, `sigma_hat` is 8.85, 2.96 and 1.34 at
  100, 1,000 and 10,000 rows. Closed loop (`bandit_snr.py`, the same gap of 0.5 between the arms
  on every round, 3,000 rounds, 5 seeds): share of pulls on the worse arm at `S` = 0, 10, 100 is
  0.048, 0.045, 0.137 at the default and 0.030, 0.028, 0.065 at `alpha=2`: regret 2.2 to 2.8 times
  higher at `S = 100` for a problem that is no harder. The arm sequence is exactly equivariant to
  the reward's unit ([TREE-02](REVIEW-2026-12-11.md#tree-02)) but not to how much of the reward the context explains.
- Better answer: estimate the noise from the fit's own residual sum of squares. Keep one more
  number per arm, the decayed centred `sum w (y - mu_y)^2`; then per arm
  `RSS_a = S_yy,a - b_a' A_a^-1 b_a - ridge |theta_a|^2` (all available when the factor is read),
  and `sigma_hat^2 = sum_a RSS_a / (W - sum_a df_a)`, `df_a = tr(A_a^-1 (A_a - ridge I))`, held
  unidentified until `W - sum df` is positive. Equivalently subtract `ridge sum_a |theta_a|^2`
  from the present recursive sum. It stays one pass and `O(arms)` extra state, it is out of sample
  at the row scored (the row's own reward is not in it), and it is the estimator the cited LinUCB
  analyses assume.
- Cost: one double per arm; a trace per factor read (`O(k^2)`, the factor is already there);
  outputs move for every scale-free bandit; schema addition.
- On record: the entry states the estimator ("pooled recursive-residual noise variance
  `sigma_hat^2` from `e^2 / (1 + u' A^-1 u)`") and tests reward scale and shift; nothing on the
  signal's size. Not a reopened decision.
- New or older: arrived with this change (a defect of the fix for [TREE-02](REVIEW-2026-12-11.md#tree-02)).

<a id="bkr-03"></a>
### BKR-03: One early outlier, one rare-event feature or one constant feature holds the whole `krls` model silent, for about `3 M^2` rows after a value `M` sds out and about `16/p` rows for an event of probability `p`

- Severity: Medium      Confidence: high
- Checked: run (`krls_freeze.py` part (a); b4) and derived
- Where: `crates/rheon-core/src/krls/scale.rs:192-226` (every feature must pass; a zero variance
  returns `None`), `krls.rs:966-980` (no atom is admitted and no prediction is given until then).
- What the code does: the freeze waits until every feature has `n_kish >= 16 (beta* - 1)`, with
  `beta*` the sample kurtosis. Until then every prediction is withheld as `not_identified` and
  the rows teach nothing.
- First principles: the sample kurtosis is driven by the largest value seen. One value `M` sds
  out among `n` rows gives `b2` about `M^4 n / (n + M^2)^2`, so the test needs `n` of order
  `M^2` times a constant; an indicator of probability `p` has kurtosis about `1/p`, so it needs
  about `16/p` rows. Neither says the scale is badly known for the purpose it serves: a kernel
  width needs the spread of the bulk, to a few tens of percent. And the wait is arbitrary in the
  outlier's timing: the same value one row after the freeze costs nothing.
- Shows up when (b4, one feature of the named law beside two Gaussian ones, first row with a
  prediction, 5 seeds):

  | third feature | first prediction at row |
  |---|---|
  | Gaussian | 32, 52, 32, 40, 32 |
  | indicator, p = 0.05 | 262 to 300 |
  | indicator, p = 0.01 | 1,260 to 1,472 |
  | indicator, p = 0.001 | 9,371 to 22,251 |
  | lognormal(0, 1) | 32 to 810 |
  | Gaussian with one value of 30 sd at row 10 | 2,685 to 2,824 |
  | Gaussian with one value of 100 sd at row 10 | 29,613 to 30,234 |
  | Gaussian with one value of 100 sd at row 1,000 | 32, 52, 32, 40, 32 |
  | constant | never (60,000 rows) |
  | constant for 5,000 rows, then Gaussian | 5,039 to 5,042 |

  At `2e11f39` a constant or indicator column was harmless (it adds nothing, or little, to a
  distance). A bank with groups in which one feature does not vary now gives no `krls` output
  for those groups.
- Better answer: read the spread from a statistic whose own standard error does not depend on
  the fourth moment: the interquartile range or the median absolute deviation from a streaming
  quantile sketch (the library has them), whose log standard error is about `1.2/sqrt(n)` to
  `1.6/sqrt(n)` for any continuous law, so the freeze comes at a known row count. That is also
  the scale the median heuristic for kernel widths uses. Short of that: winsorise the fourth
  moment at a fixed multiple of the running sd before the test; and let a feature with no spread
  at the freeze take scale 0 (it then adds nothing to a distance, as before) instead of holding
  the other features back.
- Cost: a sketch per feature while warming (bounded); outputs move for `gamma` unset.
- On record: the entry gives "`~128` at kurtosis 9" and no input with an outlier, an indicator
  or a constant column. The docstring should at least say that `not_identified` can last.
- New or older: arrived with this change (a defect of the fix for [CEN-02](REVIEW-2026-12-11.md#cen-02)).

<a id="bkr-04"></a>
### BKR-04: `alpha="auto"` is the UCB1 schedule `sqrt(2 ln(1 + W))`; it is not the width a LinUCB bound asks for, it behaves like a fixed `alpha` of about 4, and on a simulated problem it has 1.4 to 2.1 times the regret of `alpha` 1 to 2, with and without decay

- Severity: Medium      Confidence: medium (5 seeds, one problem)
- Checked: run (`bandit_regret.py`, b3 and b4) and derived
- Where: `crates/rheon-core/src/bandit.rs:1057-1062` (`(2.0 * libm::log1p(w_tot)).sqrt()`),
  `crates/rheon-polars/src/spec/bandit.rs:219-222` (the default when `alpha` is unset);
  `python/rheon/_spec_bandit.py` (the `alpha` paragraph).
- What the code does: with `alpha` unset, `linucb` uses `alpha = sqrt(2 ln(1 + W))`, `W` the total
  decayed learned weight over all arms: 3.0 at 100 rows, 3.7 at 1,000, 4.3 at 10,000. Under a
  finite half-life `W` settles near `half_life / ln 2` rows and `alpha` is a constant (3.6 at a
  half-life of 500 rows, 4.0 at 2,000). The docstring says that under a finite half-life "a fixed
  `alpha=2.0` is a reasonable setting", but the default there is still `"auto"`.
- First principles: three different widths go by this name.
  (1) UCB1 for arms without context: `sqrt(2 ln t / n_a)` in noise sds, which is what the code
  computes; its constant is known to be conservative in finite runs.
  (2) The radius a LinUCB regret bound uses (the self-normalised bound):
  `sqrt(2 ln(1/delta) + d ln(1 + t/(d ridge))) + sqrt(ridge) |theta|`, which grows with the
  dimension `d`; with `delta = 1/t` it is about `sqrt((2 + d) ln t)`. `"auto"` has no `d` and no
  prior-norm term, so it is not that width either: at `d = 4` it is 0.58 of it.
  (3) A pointwise interval at a fixed level, `alpha = z` (1.64 to 2.6), which is what a fixed
  `alpha` gives. So `"auto"` is neither the bound's width nor a level; it is a schedule borrowed
  from the context-free case, and under decay it is not a schedule at all but a constant near 4,
  on a width that is already `sqrt 2` wide there ([TREE-10](REVIEW-2026-12-11.md#tree-10)). `W` is also a weight sum, so the
  default moves if every row weight is multiplied by a constant (a Kish count would not).
- Shows up when (closed loop, 5 arms, 3 features, noise sd 1, coefficients `N(0, 0.3^2)`, 3,000
  rounds, cumulative regret, mean of 5 seeds and each seed):

  | build, setting | mean | by seed |
  |---|---|---|
  | b3 default (`alpha = 1`, absolute, right at this unit only) | 88.8 | 102 135 82 67 59 |
  | b4 default (`"auto"`) | 189.7 | 155 219 219 155 201 |
  | b4 `alpha=0.5` | 174.5 | 399 116 185 61 113 |
  | b4 `alpha=1` | 119.1 | 128 98 152 79 139 |
  | b4 `alpha=2` | 132.0 | 119 206 130 69 136 |
  | b4 `alpha=4` | 169.8 | 151 163 210 127 197 |

  `"auto"` is worse than `alpha=1` on 5 seeds of 5 and than the old default on 5 of 5, and sits
  with `alpha=4`, as the formula says it should. At the old default's own unit the new default
  doubles the regret; the gain of the change is that the new numbers hold at every unit, where
  the old ones collapsed ([TREE-02](REVIEW-2026-12-11.md#tree-02)). `lints` at its default had 175.6 on b3; its b4 run was not finished.

  The same problem at `half_life=500` rows (b4, where `"auto"` is a constant near 3.6):

  | setting | mean | by seed |
  |---|---|---|
  | default (`"auto"`) | 439.5 | 376 517 462 450 393 |
  | `alpha=0.5` | 196.7 | 220 192 235 152 184 |
  | `alpha=1` | 208.8 | 166 224 242 191 221 |
  | `alpha=2` | 310.0 | 299 320 336 285 310 |
  | `alpha=4` | 478.7 | 385 511 492 548 458 |

  Under decay the default has 2.1 times the regret of `alpha=1` (5 seeds of 5) and 1.4 times
  that of the docstring's own suggestion, `alpha=2`; and `alpha=2` is itself 1.5 times `alpha=1`,
  as a width `sqrt 2` too wide ([TREE-10](REVIEW-2026-12-11.md#tree-10)) would suggest: `alpha=1` on the code's width is about
  1.4 sampling standard errors. The truth here is stationary, so this measures the price of the
  width and not the benefit of forgetting.
- Better answer: default `linucb` to a fixed level (`alpha` between 1 and 2 was best in both
  tables; 2 is the value the docstring already recommends under decay), and keep `"auto"` as an
  option whose docstring says it is UCB1's schedule. If a schedule is wanted as the default, give
  it the slower-growing form the Gaussian lower bound supports and count rows by Kish:
  `sqrt(2 ln(1 + n) / c)` with a measured `c`, or cap it at the fixed level under a finite
  half-life, where the horizon that matters is the memory and not the stream.
- Cost: outputs move for every `linucb` spec with `alpha` unset; no state change.
- On record: the entry states the formula and "with fixed `alpha=2.0` noted for finite
  `half_life`". [TREE-02](REVIEW-2026-12-11.md#tree-02)'s own better answer offered both ("about 2 for a fixed-level bound, or
  `sqrt(2 ln t)` for the UCB1 schedule"); the owner chose the second. This reopens that choice on
  the regret numbers above, which the entry does not give (its test reports the worse-arm share
  after the change, not against a fixed `alpha`).
- New or older: arrived with this change.

<a id="bkr-05"></a>
### BKR-05: `kernel="poly"` with `gamma` unset is scaled but not centred, so a feature's level still breaks it; the mean is already in the warm-up state

- Severity: Low      Confidence: high
- Checked: run (`krls_poly_shift.py`, b3 and b4)
- Where: `crates/rheon-core/src/krls/kernel.rs:117-123` (`dot += (xi * si) * (yi * si)`),
  `krls/scale.rs:57-59` (`mean`, `mean_lo` are tracked while warming and dropped at the freeze).
- What the code does: the standardized coordinate is `x_j / sd_j`. For `rbf` and `laplacian`
  only differences enter, so the level is irrelevant. For `poly` the inner product of uncentred
  coordinates enters, so a feature at level 1,000 sds has kernel values near `(1e6 gamma)^degree`
  for every pair.
- First principles: the entry's aim is a default that does not depend on the features' unit; a
  unit change is affine for many features (a temperature, a price level, a timestamp). The
  polynomial kernel on `(x - m)/sd` is invariant to both; the mean is already estimated to the
  same precision as the scale and costs `k` more frozen numbers.
- Shows up when (3 Gaussian features plus a constant `c`, target unchanged, tail RMSE over the
  last 1,000 of 3,000 rows, `kernel="poly"`, `gamma` unset): `c = 0`: 0.4806 (20 atoms);
  `c = 10`: 0.9339 (7 atoms) on b4, 0.9103 on b3; `c = 1000`: 1.2109 (1 atom) on b4, 1.2060 on b3.
  `rbf` under the same shift: 0.3366 at `c = 0` and at `c = 1000`.
- Better answer: freeze `(m_j, 1/sd_j)` together and evaluate `poly` on `(x_j - m_j)/sd_j`.
- Cost: `k` doubles in the frozen state; `poly` outputs with `gamma` unset move; `rbf` and
  `laplacian` do not.
- On record: the entry lists `"poly"` among the kernels that gain "per-feature standardized
  coordinates" and tests scales only.
- New or older: the sensitivity is older (the same numbers at `2e11f39`); the change had the
  means to remove it and did not.

<a id="area-shr"></a>
## Covariance, shrinkage and dependence (SHR)

*2 findings. The area covers shrinkage targets and intensity, `mi_mm`. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-shr).*

<a id="shr-01"></a>
### SHR-01: The diagonal-target Ledoit-Wolf intensity counts the sampling variance of the diagonal, which that target never shrinks, so it over-shrinks by `sum_i (kurt_i - 1) / (n * sum_{i!=j} r_ij^2)`

- Severity: Medium      Confidence: medium (derivation high; which loss the user cares about decides the size of the gain)
- Checked: run (`shr_ref.py`: the library equals the formula below to 1e-15) and reproduced
  (`shr_risk.py`, `shr_better.py`, numpy)
- Where: `crates/rheon-core/src/shrink.rs:1750-1762` and `:1783-1795` (`ledoit_wolf(q, q, frob2, fourth_z, n)`),
  `:240-257` (`ledoit_wolf`), `:681-686` and `:837-884` (`F_Z` summed over all `i, j`, the diagonal
  `M_ii / C_ii^2` included), header `:10-21` and `:36-42`; `OasDiag` at `:1741-1749` shares the
  form in a milder way.
- What the code does: `s = min(beta, delta) / delta` with `beta = (F_Z - ||R||_F^2) / (q n)`,
  `delta = (||R||_F^2 - q) / q`, `F_Z = E_w ||D^-1 (x - m)||^4 = sum_{i,j} E_w[z_i^2 z_j^2]`, `n`
  Kish's size. That is Ledoit and Wolf's formula for the target `mu * I`, applied to `R`. Then it
  returns `(1 - s) S + s diag(S)`.
- First principles: for `Sigma*(s) = (1 - s) S + s diag(S)` the diagonal is `S_ii` for every `s`,
  so the diagonal entries drop out of any quadratic loss in `s`, and the minimiser is
  `s* = sum_{i!=j} Var(s_ij) / sum_{i!=j} E[s_ij^2]` (Schaefer and Strimmer 2005, target D, which
  the header cites). On the correlation scale the denominator of the code agrees with this:
  `||R||_F^2 - q = sum_{i!=j} r_ij^2`. The numerator does not: `F_Z - ||R||_F^2` is
  `sum_{i!=j} (E_w[z_i^2 z_j^2] - r_ij^2) + sum_i (E_w[z_i^4] - 1)`, and the second sum is the
  variance of the diagonal of a standardized covariance, a quantity the estimator never uses (the
  sample correlation's diagonal is exactly 1). The excess is `sum_i (kurt_i - 1) / (n sum_{i!=j} r_ij^2)`:
  for Gaussian features `2 q` against an off-diagonal numerator near `q (q - 1)(1 + rho^2)`, so the
  intensity is `1 + 2 / ((q - 1)(1 + rho^2))` times the target-D value: 2.1 times at two features
  and rho 0.9, 1.4 at five features and rho 0.5, 1.08 at twenty. Heavy tails raise it
  (`kurt - 1` is 8 for a t5 margin).
- Shows up when: few features, or heavy tails. Intensities from one library run (`shr_ref.py`,
  the library's value and the same sums without the diagonal terms): 0.0167 against 0.0080
  (2 features), 0.0320 against 0.0223 (5 features, half-life 100), 0.0511 against 0.0351 (5
  features, random weights), 0.2452 against 0.2242 (20 features, half-life 30). Risk over 400
  draws (`shr_risk.py`; off-diagonal squared error of the correlation matrix, then median Stein
  loss of the covariance):

  ```text
  case                                  unshrunk        LW on R (code)   off-diagonal only   mean s: code / off-diag
  2 features, rho 0.9, n = 30         0.0027  0.089     0.0409  0.287     0.0117  0.132       0.142 / 0.068
  2 features, rho 0.3, n = 60         0.0279  0.040     0.0787  0.067     0.0432  0.044       0.603 / 0.304
  5 features, rho 0.5, n = 60         0.196   0.277     0.249   0.210     0.220   0.225       0.115 / 0.082
  5 features, rho 0.5, t5, n = 60     0.373   0.599     0.516   0.372     0.403   0.404       0.217 / 0.152
  5 features, rho 0.5, t3, n = 250    0.357   0.475     0.463   0.327     0.352   0.347       0.190 / 0.131
  20 features, rho 0.5, n = 30        7.66    41.9      8.94    5.60      8.64    6.12        0.169 / 0.156
  20 independent features, n = 60     6.39    6.97      0.0072  0.362     0.0422  0.377       0.988 / 0.951
  ```

  Dropping the diagonal terms lowers the correlation error in 11 of the 12 cases run (all but
  independent features, where more shrinkage is exactly right), by 3.5 times at two features and
  30 rows. On Stein loss, which rewards any extra regularisation, it is better at two features
  (0.132 against 0.287) and worse by 2 to 12% in the nine cases of five features or more. So this is not a free
  gain on every loss; it is the intensity the stated target defines. At two features both forms
  leave the shrunk correlation worse than the unshrunk one (0.0409 and 0.0117 against 0.0027),
  as the old target also did in one unit (0.0411), because the standardized-product variance
  `(1 + rho^2)/n` they use overstates the variance of a sample correlation, `(1 - rho^2)^2 / n`,
  50 times at rho 0.9. `shr_better.py` tries the intensity built from that variance,
  `sum_{i!=j} (1 - r_ij^2)^2 / (n sum_{i!=j} r_ij^2)`: at two features and rho 0.9 it reads 0.002
  and matches the unshrunk error (0.0035 against 0.0033), at five and twenty features it has the
  lowest correlation error of the shrunk forms (0.205, 8.00) and the highest Stein loss (0.263,
  12.1). I do not propose it as the default; it shows where the remaining gap comes from.
- Better answer: under `LedoitWolfDiag` take `beta = (F_Z - sum_i M_ii / C_ii^2 - (||R||_F^2 - q)) / (q n)`,
  that is, leave `diag_f` out of the fourth moment and `q` out of `frob2`
  (`corr_frob2_and_fourth_in` already returns `diag_f` and `off_f` separately, so this is one
  subtraction). Under `OasDiag` the matching Gaussian form has numerator
  `q (q - 1) + sum_{i!=j} r_ij^2` in place of `(1 - 2/q) tr(R^2) + q^2`; the two differ by
  `2 q - 2 - (2/q) sum_{i!=j} r_ij^2`, which is why OAS-on-R is closer (0.105 against 0.082 at
  five features). Say in the builder text that at two or three strongly correlated features any
  of these intensities can leave `corr` further from the truth than no shrinkage.
- Cost: none in state or time (fewer terms). Outputs of `ew_cov` and `ew_class` under
  `shrinkage="ledoit_wolf"` with the diagonal target move, so by the repository's rule it needs a
  pinned default or a schema step for states saved at schema 74.
- On record: the changelog entry describes exactly what the code does ("calling OAS directly on
  `R` and tracking exact per-feature standardized fourth moments `DiagFourth` for Ledoit-Wolf").
  This form is the one the first review's [COV-01](REVIEW-2026-12-11.md#cov-01) proposed as its "better answer", so the owner
  implemented the review's suggestion faithfully; the diagonal term is a flaw in that suggestion,
  found now. I reopen it on the derivation and the table above.
- New or older: arrived with this change (the diagonal target did not exist at `2e11f39`); a
  defect of the fix for [COV-01](REVIEW-2026-12-11.md#cov-01).

<a id="shr-02"></a>
### SHR-02: With a `weight` column the default bins are sized from the unweighted size, so `mi_mm` over-corrects a little (-0.0075 nats on independent columns at half-life 200)

- Severity: Low      Confidence: medium
- Checked: run (`mi_mm.py`, part C)
- Where: `crates/rheon-core/src/dependence.rs:101-117` (`default_bins`: `5 B^2 <= n_e`, `n_e` the
  window's row count or `(1 + lambda)/(1 - lambda)`), `crates/rheon-polars/src/spec/dependence.rs:251-263`
  (sized when the spec is built), `crates/rheon-core/src/dependence/mi.rs:174-186` (the correction
  reads Kish's size of the weights actually seen).
- What the code does: the bin count is fixed at build time from the size the sample would have
  at unit weights; the Miller-Madow term divides by the Kish size at read time. With independent
  exponential(1) weights the Kish size is about half the unit-weight size, so each joint cell
  expects about 2.9 effective rows where the rule intends 5.
- First principles: Miller-Madow is the first-order term of the bias; its error grows as the
  expected effective count per cell falls below a handful, which is the reason for Cochran's five
  in the first place. The five should be counted in the same effective rows the correction uses.
- Shows up when: independent columns, `weight` exponential(1): half-life 200: `mi` 0.1317,
  `mi_mm` -0.0075 (standard error 0.0011, standard deviation 0.0192); window of 300 rows: `mi`
  0.1181, `mi_mm` -0.0007 (0.0015). At unit weights the same settings read +0.0019 and +0.0009.
- Better answer: document that `bins` should be set from the expected Kish size when rows carry
  unequal weights (the builder cannot know them), or warn once when the observed Kish size is
  below `5 B_x B_y`. No change of formula.
- Cost: a docstring line, or one notice.
- On record: the Kish size in the correction and the bin rule are recorded decisions (plan entry
  584, items M14-7 and M14-8); nothing found on unequal weights. Not a reopening.
- New or older: the code was there at `2e11f39`; it matters more now that `mi_mm` is the default.

<a id="area-rvl"></a>
## Volatility: `rcov`, `realized`, `garch`, `dcc` (RVL)

*5 findings. The area covers `rcov`'s bandwidth, `realized`'s factors, `garch`'s start, the jump test. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-rvl).*

<a id="rvl-01"></a>
### RVL-01: `iv_floor` is a fraction of the noisy variance, so on a heavily noisy block the bandwidth is again a function of `n` alone (H proportional to n^(1/5)); the lagged products already in state give a better integrated variance

- Severity: Medium      Confidence: high
- Checked: run (`rvl_rcov_floor.py noise`, build `2e0494b`: `rvl_rcov_floor.noise.b4.out`) and
  reproduced for the better answer (`rvl_rcov_pilot.py`, numpy: `rvl_rcov_pilot.out`)
- Where: `crates/rheon-core/src/rcov.rs:1314-1345` (`bandwidth`), `:360-364`
  (`DEFAULT_IV_FLOOR`), `:555-579` (the ring's depth, sized for `xi = 1`);
  `python/rheon/_spec_regimes.py` (the `iv_floor` paragraph of `rcov`)
- What the code does: `IV_eff = max(RV_s - 2 n_s w2, 0.05 RV_s)`, `xi2 = w2 / IV_eff`,
  `H = ceil(c* xi2^(2/5) n^(3/5))`, with `RV_s` the sparse realized variance, `n_s` its mean
  count of steps and `w2` the dense noise estimate.
- First principles: `E[RV_s] = IV + 2 n_s omega^2`. The floor binds when the de-biased value is
  under 5% of `RV_s`, that is when `2 n_s omega^2 > 19 IV`, or `n xi^2 > 9.5 * iv_stride` (190
  at the default stride of 20). There `IV_eff = 0.05 RV_s ~ 0.1 n_s omega^2`, so
  `xi2_hat ~ 10 * iv_stride / n` whatever the noise is, and
  `H -> c* (10 * iv_stride)^(2/5) n^(1/5)`: the same law the finding reported for the raw
  variance (`c* 10^(2/5) n^(1/5)`), moved up by `20^(2/5) = 3.3`. The largest noise ratio the
  floor lets the rule see is `xi2 = 10 * iv_stride / n` (0.0085 at n = 23,400), which shrinks as
  the block grows, while the ring beside it is sized for `xi = 1` ("a noise variance equal to the
  block's integrated variance, beyond which the estimator is not worth having"). The two bounds
  on the same quantity disagree by a factor of `n / (10 * iv_stride)`. The cost is one-sided: a
  bandwidth too small leaves a noise bias of order `12 xi^2 n / H^2` relative to IV, growing
  fast as H falls, while one too large only adds variance slowly.
- Shows up when: `n xi^2` is above about 190. In row terms it is a block whose per-row noise
  variance `2 omega^2` is more than 380 times the per-row signal variance `IV / n` (a first
  autocorrelation of row returns below about -0.4987): very fine sampling of a coarse-tick
  price, or a long block. One-second rows at the finding's noise ratios are at the edge
  (xi2 = 1e-2) or well inside it (1e-3 and below). Library, `2e0494b`, IV = 1, 24 paths a cell (mean estimate, RMSE, mean H and its range):

  | n | xi2 | rule's H | default `iv_floor` | `iv_floor=0.005` | fixed H at the true noise |
  |---|---|---|---|---|---|
  | 23,400 | 1e-2 (the finding's cell) | 233 | 1.092 (0.142), 214 | not run | 1.082 (0.139) |
  | 23,400 | 3e-2 | 362 | 1.188 (0.225), 218 (217..220) | 1.063 (0.141), 394 (271..552) | 1.072 (0.155) |
  | 23,400 | 1e-1 | 586 | 1.651 (0.671), 219 (218..221) | 1.170 (0.233), 495 (318..554) | 1.129 (0.211) |
  | 100,000 | 1e-3 | 222 | 1.003 (0.049), 230 | 1.003 (0.049), 230 | 1.004 (0.049) |

  The floor bound on every path of the second and third rows (and the bandwidth there moves by
  three lags from path to path: it no longer reads the data), and the third row's estimate is
  as far off as the one [VOL-01](REVIEW-2026-12-11.md#vol-01) was filed on. In numpy at n = 100,000, xi2 = 1e-2 (8 paths, no
  jitter) the coded rule gives H = 292 on every path against the rule's 557 and reads 1.126
  (RMSE 0.132) against 1.010 (0.047). (The two library cells at n = 100,000 with xi2 of 1e-2 and
  3e-2 took too long on the shared machine and were stopped.)
- Better answer: read IV for the bandwidth from the kernel itself. The lagged products for
  every lag up to the ring are in state, and the Parzen kernel at any pilot bandwidth is a
  consistent, non-negative estimate of IV, far tighter than a two-scale value at a stride of
  20. At the close: take H0 from the present rule, `IV_1 = K(H0)`, `H1` from `w2 / IV_1`, once
  more, and use the last H (each pass is `O(H k^2)` on numbers already held; no new state, one
  pass over the data kept). With a floor in the noise's own unit, `IV >= w2` (the ring's own
  bound `xi <= 1`), in place of a fraction of `RV_s`. Measured in numpy (mean estimate, RMSE,
  mean H with its sd over paths):

  | n | xi2 | coded | kernel's own IV, two passes | H at the true noise |
  |---|---|---|---|---|
  | 23,400 | 1e-3 | 1.005 (0.063), 97 (2) | 1.006 (0.064), 94 (3) | 1.008 (0.061), 93 |
  | 23,400 | 1e-2 | 1.034 (0.111), 215 (4) | 1.023 (0.120), 232 (12) | 1.025 (0.113), 233 |
  | 23,400 | 3e-2 | 1.184 (0.227), 218 (1) | 1.077 (0.172), 353 (23) | 1.074 (0.164), 362 |
  | 23,400 | 1e-1 | 1.720 (0.765), 219 (1) | 1.229 (0.336), 540 (45) | 1.210 (0.308), 586 |
  | 100,000 | 1e-2 | 1.126 (0.132), 292 (0) | 1.010 (0.049), 555 (11) | 1.010 (0.047), 557 |

  The smaller step is the floor alone: `max(RV_s - 2 n_s w2, w2)`. It removes the bias (1.062,
  1.220 and 1.000 in the last three rows) but the bandwidth then swings widely (sd 382, 542 and
  85 lags), because a two-scale value at a stride of 20 is mostly noise there (its sd over
  paths was 0.56 and 1.83 against an IV of 1 at xi2 = 3e-2 and 1e-1).
- Cost: no state; a few `O(H k^2)` reads at a close; `rcov`, `rcorr` and
  `rcov_bandwidth_used` move on blocks where the floor binds or the two-scale value is noisy;
  a saved state keeps its pinned `iv_floor`.
- On record: the entry states the floor's purpose ("trades bandwidth stability ... against
  residual noise bias") and the builder says a smaller floor "allows stronger noise
  subtraction on long, noisy blocks". Neither says that the default floor makes the bandwidth
  data-free past `n xi^2 ~ 190`, nor that the finding's own last cell is already on it. This
  does not reopen the choice of two-scale de-biasing; it gives the boundary of the default
  floor and an estimate that needs no floor.
- New or older: arrived with this change (a defect of the fix that answers [VOL-01](REVIEW-2026-12-11.md#vol-01); before the
  fix the same cells were worse).

<a id="rvl-02"></a>
### RVL-02: The de-biased variance omits the two-scale estimator's small-sample factor `1 / (1 - noise_stride / iv_stride)`, and is zero or negative by construction when `iv_stride <= noise_stride`, where the floor then sets a bandwidth that reads no data

- Severity: Low      Confidence: high
- Checked: run (`rvl_rcov_floor.py stride`, build `2e0494b`: `rvl_rcov_floor.stride.b4.out`);
  derived for the factor
- Where: `crates/rheon-core/src/rcov.rs:1326-1334`, `:296-312` (`noise`), `:617-622` and
  `:726-727` (the strides' checks: each at least 1, no relation between them)
- What the code does: `RV_s - 2 n_s w2` with `w2 = RV_d / (2 n_d)`, that is
  `RV_s - (n_s / n_d) RV_d`.
- First principles: `E[RV_d] = IV + 2 n_d omega^2` (the "deliberately biased upward" noise
  estimate), so `E[RV_s - (n_s / n_d) RV_d] = IV (1 - n_s / n_d)`. Zhang, Mykland and
  Aït-Sahalia's estimator divides by `1 - n_s / n_d` for this reason (the repository's own
  `docs/records/POWER-VARIATION.md` cites that factor). At the defaults (strides 1 and 20) the
  value is 0.95 IV and the bandwidth 2% high: harmless. At `iv_stride = 2` it is half of IV; at
  `iv_stride = noise_stride` it is identically 0, and below it negative, so the floor always
  binds and `H = ceil(c* (10 * iv_stride / n)^(2/5) n^(3/5))` whatever the data.
- Shows up when: a small `iv_stride`. Measured, n = 4,680, no noise (the rule's H is 1), 40
  paths: de-biased mean 0.933 at stride 20 (0.982 after the factor), 0.791 at 5 (0.989), 0.499
  at 2 (0.998), exactly 0 at 1. Bandwidth used at `iv_stride = 1`: 48 on every path, with or
  without noise, where `iv_floor=1.0` (the earlier behaviour) gave 15; at xi2 = 1e-3 and
  `iv_stride = 2` the bandwidth is 50 (range 42 to 63) against the rule's 36.
- Better answer: divide by `1 - n_s / n_d` (both counts are in state), and refuse an automatic
  bandwidth with `iv_stride <= noise_stride` with a message naming the two, since the two
  grids then carry no separate information. [RVL-01](#rvl-01)'s answer makes both moot for the bandwidth.
- Cost: none in state or time; `rcov_bandwidth_used` moves by about 2% at the defaults (often
  not at all after the ceiling); a configuration with `iv_stride <= noise_stride` under an
  automatic bandwidth would be refused where it now runs.
- On record: the entry and the builder give the formula without the factor; nothing found on
  the strides' relation.
- New or older: arrived with this change.

<a id="rvl-03"></a>
### RVL-03: The weight-ratio factor stops at `bv`: `tv` is still low by two parts in W, and `power_variation`'s bipower term, documented as the one `realized` reads, now differs from `realized.bv` by `W / (W - 1)`

- Severity: Low      Confidence: high
- Checked: run (`rvl_tv_level.py` and `rvl_pv_vs_realized.py`, builds `2e11f39` and `2e0494b`:
  `*.b3.out`, `*.b4.out`)
- Where: `crates/rheon-core/src/realized/series.rs:484-497` (`bv` scaled, `tv` not);
  `crates/rheon-core/src/realized.rs:22-27`; `crates/rheon-core/src/power_variation.rs:30-47`
  (the `normalize` paragraph: "`realized` reads the same ... Neither carries a small-sample
  factor ...: a factor of `n` has no meaning on decayed weights");
  `docs/records/REALIZED.md` (the paragraph "Bipower variation carries the weight-ratio factor
  `NW / PW`; tripower terms carry none")
- What the code does: `bv = (pi/2) (NW / PW) s_bv`; `tv = mu^-3 s_tv` over the `W - 2` triples
  held; `power_variation` with `powers=[1, 1], normalize=True` multiplies by the returns'
  weight only.
- First principles: the argument the owner accepted for `bv` is the same for any multipower
  sum of m adjacent returns: the sum holds the weight of its own terms `W_m`, the target is the
  period of the returns' weight `W`, so the unbiased level is the sum times `W / W_m`, a factor
  that is 1 at a settled decay. For `tv` the shortfall is two terms, twice `bv`'s. The record's
  reason for leaving the tripower terms ("`TQ / BV^2` moves by `1 / (W - 1)^2`") is about the
  test's denominator, and is right there; it does not bear on the level of `tv`, which is
  emitted beside `rv` and `bv` as an estimate of the same integrated variance.
- Shows up when: a window or early rows. Mean level over the window, iid N(0, 1) returns
  (`rv`, `bv`, `tv` each over W): W = 20: 0.999, 0.950, 0.900 at `2e11f39` and 0.999, 1.000,
  0.900 at `2e0494b`; W = 78: 1.002, 0.989, 0.976 and 1.002, 1.002, 0.976. So `rv - tv` now
  reads a "jump" share of 10% at W = 20 with no jumps, where `rv - bv` reads none.
  `realized.bv_y / power_variation` bipower: exactly 1 on every row at `2e11f39`, exactly
  20/19 at `2e0494b` (W = 20).
- Better answer: scale `tv` by the returns' weight over the triples' weight (the triples'
  weight would be one more running sum a series), and either give `power_variation`'s normalized multipower terms the same
  `W / W_m` or change its paragraph to say that `realized.bv` now differs and why. The
  test's `TQ` can stay as it is.
- Cost: one running sum a series for `tv` (8 bytes, with a state pin like `unscaled_bv`);
  `tv_*` moves by `2 / W` in windows and not at a settled decay.
- On record: this reopens, for `tv` alone, the part of the new record that leaves the
  tripower terms without a factor; the new evidence is the level above. The stale sentence in
  `power_variation.rs` is not in the entry "Documents corrected after the review of
  2026-12-11".
- New or older: arrived with this change (before it, all three were consistently unscaled and
  the two models agreed).

<a id="rvl-04"></a>
### RVL-04: The kurtosis factor is a raw fourth moment with no bound above, so one extreme return holds a real GARCH's Gaussian start back for tens of thousands of rows; the level it buys is real, and `dist="t"` gets both

- Severity: Medium      Confidence: high for the measurements, medium for the remedy
- Checked: run (`rvl_garch_power.py`, builds `2e11f39` and `2e0494b`:
  `rvl_garch_power.b3.out`, `rvl_garch_power.b4.out`, `rvl_garch_power2.b3.out`,
  `rvl_garch_power2.b4.out`); derived for the size of the factor
- Where: `crates/rheon-core/src/garch/fit.rs:223-238` (`qml_kurtosis_scale`: floor 1, no
  ceiling, plain weighted fourth moment), `:256-362` (`kent_satterthwaite_scale`, the same
  fourth powers through the scores), `:1442`, `:1498`, `:1543`, `:1632` (the statistic
  divided); `python/rheon/_spec_garch.py:362-375`
- What the code does: `kappa_z = mean(z^4) / mean(z^2)^2` over every row the start holds, and
  the statistic is divided by `max(1, (kappa_z - 1) / 2)` or the larger matrix factor.
- First principles: a sample fourth moment has no resistance to a single row. One
  standardized return of size `z` among `n` rows adds about `z^4 / n` to `kappa_z`, so the
  divisor is about `1 + z^4 / (2 n)`: for `z = 25` it is about 25 at 8,192 rows and 7 at
  32,768. The statistic of a real process grows about linearly in `n`, so the start must
  wait until `LR(n) / (1 + z^4 / (2 n))` passes a cut that itself rises with each try: the
  wait is set by the one row, not by the process. The correction is not wrong as inference: a row like that does carry that much of
  the Gaussian score's variance, and without the factor the same row opens false starts (see
  the numbers). The point is that the default likelihood is the one that cannot tell the two
  cases apart, while the t likelihood can.
- Shows up when (series given a variance by the row shown, defaults, `dist="normal"` unless
  said; GARCH(1,1) with alpha 0.08, beta 0.90):

  | returns | rows | `2e11f39` | `2e0494b` |
  |---|---|---|---|
  | GARCH, normal innovations | 8,192 | 120 of 120 (3 / 101 / 16 at rows 1,024 / 2,048 / 4,096) | the same, row for row |
  | GARCH, t(8) innovations | 8,192 | 120 of 120 (median row 2,048) | 118 of 120 (53 at 2,048, 65 at 4,096) |
  | GARCH, t(5) innovations | 8,192 | 118 of 120 (median row 2,048) | 87 of 120 (15 at 2,048, 72 at 4,096) |
  | GARCH, t(5) innovations | 16,384 | 60 of 60 | 57 of 60 (7 / 37 / 13 at 2,048 / 4,096 / 8,192) |
  | GARCH, normal, one return of 25 sd at row 700 | 8,192 | 104 of 120 | 0 of 120 |
  | the same | 32,768 | 40 of 40 | 5 of 40 |
  | the same, `dist="t"` | 8,192 | not run | 24 of 24 (23 at row 2,048) |
  | no GARCH: independent normal, the same one return | 8,192 | 46 of 200 (false starts) | 0 of 200 |
  | the same, `dist="t"` | 8,192 | not run | 0 of 40 |

  So the fix removes a false-start rate of 23% that one bad tick caused under the old gate
  (a case the finding did not have), and costs a real process with one such tick its variance
  for more than 32,768 rows in 35 series of 40. With t(5) innovations a real process starts
  one doubling later (the finding predicted this), and a quarter of the series are still
  waiting at 8,192 rows.
- Better answer: (1) Say it where the user looks: the builder's paragraph promises the level
  but not the wait; it should say that under `dist="normal"` a series with heavy tails or a
  single extreme return waits in proportion to its fourth moment, and that `dist="t"` is the
  setting for such data (above: full power and no false start on the same series). The
  withheld reason stays `not_identified` throughout; a one-time notice when the divisor is
  large (the code has `lr_scale` in hand) would tell the user why and what to set. (2) If the
  Gaussian start should itself resist one row: form `kappa_z` and the score outer product
  with each row's `z^2` held to a bounded-influence cap, and report the statistic at the same
  cap, so that the row neither opens the gate nor closes it. That is a change of estimator to
  be measured before it is taken; it is not derived here.
- Cost: (1) text and a notice, no output moves. (2) starts on such series move earlier.
- On record: the entry gives false-start rates before and after and power on a
  normal-innovation process only ("power stays 100.0% (150/150, mean start row unchanged ...)"),
  which reproduces (first row above). Nothing found on the wait with heavy-tailed innovations
  or after an outlier. This does not reopen the scaling; it adds the measurements the entry
  lacks and the boundary of the default.
- New or older: arrived with this change (the cost side of the fix that answers [VOL-02](REVIEW-2026-12-11.md#vol-02)).

<a id="rvl-05"></a>
### RVL-05: The jump test's remaining bias is not a count: a zero return removes two products and a return after a gap spans more time, and neither is corrected; stale prices given as zeros make `bns` reject almost surely

- Severity: Medium      Confidence: high
- Checked: run (`rvl_bns_stale.py` under `2e0494b`: `rvl_bns_stale.b4.out`; `rvl_bns_gaps.py`
  under both builds: `rvl_bns_gaps.b3.out`, `rvl_bns_gaps.b4.out`); derived
- Where: `crates/rheon-core/src/realized/series.rs:484-500` (`read`), the products' update
  in the same file; `python/rheon/_spec_realized.py` (the formulas and the paragraph on the
  weight ratio)
- What the code does: every non-null return enters `RV` and the products with the return
  before it; a null row has no return, and the next return's product reaches across it; the
  new factor `NW / PW` rescales by the weights of the terms held.
- First principles: for adjacent returns that span `a` and `b` clock steps at a constant
  volatility, `(pi / 2) E|r_1||r_2| = sqrt(a b) sigma^2`, against the pair's share
  `(a + b) / 2 * sigma^2` of the variance: the product is low by the ratio of the geometric to
  the arithmetic mean. With a share `p` of rows carrying no price change:
  - given as nulls, both returns of a product have geometric spans, and
    `BV / RV -> (E sqrt(a))^2 / E a` (0.9645 at p = 0.2);
  - given as zeros, a product is non-zero only when both rows moved (and then the later one
    spans one step), so `BV / RV -> (1 - p) E sqrt(a)` (0.703 at p = 0.2).
  The statistic's mean is `sqrt(n / theta) (1 - BV / RV)`, so either shortfall grows with the
  square root of the window. A count factor cannot repair this: the terms are all present, they
  are each too small.
- Shows up when (iid normal efficient returns, no jumps, 20% of rows without a price change;
  mean `bns`, P(`bns` > z.99), mean `bv` over mean `rv`; build `2e0494b`):

  | W | rows as zeros | rows as nulls |
  |---|---|---|
  | 20 | +1.51, 0.273, 0.709 | +0.12, 0.026, 0.968 |
  | 78 | +3.10, 0.709, 0.703 | +0.32, 0.040, 0.965 |
  | 390 | +6.96, 1.000, 0.703 | +0.77, 0.081, 0.965 |

  At `2e11f39` the zero case read +1.69, 0.305 at W = 20 and +3.17, 0.727 at W = 78: the new
  factor moved it by the missing product and no more. A window with every row present and no
  zeros is exact (the [VOL-03](REVIEW-2026-12-11.md#vol-03) entry above).
- Better answer: (1) weight each product by `(a + b) / (2 sqrt(a b))`, `a` and `b` the clock
  steps the two returns span (rows skipped on a row clock, the clock's own step otherwise):
  its expectation is then the pair's share at a constant volatility, and the weight is
  exactly 1 on an even grid, so no output moves there. One number a series (the last return's
  span). (2) Say in the guide that a zero is read as a return, that a row with no price change
  should be given as a null, and what that does (the table above: a false-jump rate of 27% to
  100% against 2.6% to 8%).
- Cost: (1) 8 bytes a series; `bv` and `bns` move on uneven grids only (and `lm`, if its local
  variance is given the same weight). (2) none.
- On record: nothing found on zero returns, stale prices or uneven spans in
  `docs/records/REALIZED.md` or the builder.
- New or older: older (at `2e11f39` and before); raised here because the change's entry and
  the new record present the test as unbiased "in windows and early rows", which holds only on
  an even grid of non-zero returns.

<a id="area-tkt"></a>
## Python toolkit: forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`, `aicc` (TKT)

*3 findings. The area covers forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-tkt).*

<a id="tkt-01"></a>
### TKT-01: `gram.solve`'s singular test uses a rounding allowance of `k` units; a Gram accumulated over `n` rows carries about `0.3 sqrt(n)`, so an exactly collinear system is recognised only about half the time once `n` passes a few thousand

- Severity: Medium      Confidence: high (the rates), medium (the constant of the better tolerance)
- Checked: run (`gram_detect.py`, both builds; `gram_eig.py`, after build)
- Where: `python/rheon/gram.py:1919-1926` (`tol = d_max * k * eps`, `null = d <= tol`),
  `:1997-2000` (the pre-check on the shortcut path, `2 * _SHORTCUT_SPREAD * d_max * k * eps`),
  `:1509-1514` (the docstring's promise).
- What the code does: at `ridge=0` it takes the eigenvalues of the equilibrated Gram and calls
  the system singular when the smallest is at or below `d_max * k * eps`, `k` the number of
  slopes. Then it returns `nan` for the unidentified coefficients. Otherwise it divides by the
  eigenvalues as before.
- First principles: the eigenvalue that should be 0 is not computed from an exact matrix. Each
  entry of the Gram is a sum over `n` rows, and the centring subtracts products of means, so
  each entry carries a relative rounding error that grows like a random walk in the rows,
  about `c sqrt(n) eps` (worst case `n eps`). The computed null eigenvalue is that error: a
  number of either sign and of size `c sqrt(n) eps d_max`. A test against `k eps d_max`
  therefore catches every negative draw and, of the positive draws, only those below `k`
  units: about one half in all once `sqrt(n)` is large against `k`. A threshold for "this
  eigenvalue is indistinguishable from 0" has to be the size of the error the matrix carries,
  which depends on how the matrix was built, not only on its width. (`k eps` is the right
  allowance for the eigensolver alone, which is why a bit-exact duplicate column, whose Gram
  rows are identical, is always caught.)
- Shows up when: a column is a linear combination of others, computed in floating point, in a
  Gram of ordinary length. `gram_eig.py` records `r = d_min / (d_max eps)` for `x2 = 100 x0 +
  3` over 40 seeds (the fix calls the system singular iff `r <= 3`):

  | rows | share recognised | 5% and 95% points of `r` | largest `abs(r)` | over `sqrt(n)` |
  |---|---|---|---|---|
  | 100 | 0.97 | -2.0, 2.1 | 3.9 | 0.39 |
  | 1,000 | 0.88 | -6.3, 5.4 | 8.6 | 0.27 |
  | 10,000 | 0.50 | -7.9, 21.4 | 25.9 | 0.26 |
  | 100,000 | 0.60 | -68.3, 50.8 | 93.6 | 0.30 |

  `gram_detect.py`, 60 seeds a cell, how many Grams return a `nan` at `ridge=0` (before /
  after), and for the ones the after build does not recognise, the largest distance of a
  returned coefficient from numpy's minimum-norm least squares:

  | case | 300 rows | 3,000 rows | 30,000 rows | worst unrecognised answer, after |
  |---|---|---|---|---|
  | `x2 = x0 + x1` | 0 / 59 | 0 / 50 | 0 / 37 | off by 1.13 |
  | `x2 = 100 x0 + 3` | 1 / 57 | 0 / 32 | 0 / 30 | off by 1.96 |
  | `x1 = x0` (bit-exact copy) | 2 / 60 | 2 / 60 | 6 / 60 | none |
  | `x1 = x0`, both with mean 50 | 2 / 60 | 3 / 60 | 3 / 60 | none |
  | `x2 = 2 x0` | 3 / 60 | 6 / 60 | 3 / 60 | none |
  | `x2 = x0 + x1 + 1e-6` noise (not singular) | 0 / 0 | 0 / 0 | 0 / 0 | same numbers on both builds |

  So the fix is complete for copies and power-of-two multiples and a coin toss for a sum, a
  spread, a rescaled or shifted column (the usual ways a dependent column arises) at the row
  counts the library is used at. The finding's own second case shows it in one line: after
  the change `x2 = 100 x0 + 3` still returns 0.568 and 0.00935 for the two tied coefficients
  where its shuffled twin returns `nan`.
- Better answer: make the allowance the larger of the solver's and the matrix's:
  `tol = d_max * eps * max(k, c * sqrt(n))` with `n` the Gram's row count (its Kish size under
  decay, which is the length over which rounding survives) and `c` about 1; the largest
  `abs(r) / sqrt(n)` measured is 0.39, so `c = 1` leaves a margin of 2.5. Use the same number
  in the pre-check at `:1997-2000`. A system this rule newly calls singular has an eigenvalue
  whose sign is not determined by the data (`abs(d_min) <= sqrt(n) eps d_max`), so its
  quotient is noise in any case. The trade is visible in the nearly collinear control above:
  its smallest equilibrated eigenvalue is `1.3e-13` of the largest (computed in numpy), which
  is 37 and 3.3 times `sqrt(n) eps` at 300 and 30,000 rows, so `c = 1` leaves it alone at
  these lengths and would call it singular near 300,000 rows; by 30,000 rows its returned
  coefficients (of size 370 to 1,600) already differ from numpy's least squares by up to 63,
  on both builds, so the digits being given up are few. A `c` of 0.5 would still have caught
  every draw measured here. I did not test the constant under exponential weights or on a
  merged Gram.
- Cost: one multiplication. Outputs move only for systems whose smallest equilibrated
  eigenvalue is between `k eps` and `sqrt(n) eps` times the largest: from finite, arbitrary
  numbers to `nan` beside the identified values. No state.
- On record: the entry states the tolerance as `vif`'s, "`d_max * k * eps`", and that
  "non-singular systems just above tolerance stay bit-identical". The choice of `vif`'s
  tolerance was the finding's own suggestion; the first review did not measure it against row
  count. This is new evidence on the constant, not a reopening of the remedy.
- New or older: a defect of the fix for [PY-07](REVIEW-2026-12-11.md#py-07) (the unrecognised cases behave as at `2e11f39`).

<a id="tkt-02"></a>
### TKT-02: The documented bandwidth rule's cap, `n / 4 - 1`, is one too high whenever `n` is a multiple of 4: a caller who follows it gets a null statistic

- Severity: Low      Confidence: high
- Checked: run (`edges.py`, after build; `dm_cw_size.py`, both builds)
- Where: `python/rheon/polars/eval.py:5169-5171` and `:5625-5626` (the rule, "staying inside
  the `n > 4 (lags + 1)` gate"); `docs/how-to/compare-two-models.md:22`, `:236`, `:250`
  (written `n // 4 - 1`); the gate at `eval.py:4347-4355`, `:4395`.
- What the code does: a key reads a null statistic unless `n > 4 (lags + 1)`, strictly. The
  rule added by this change caps the recommended bandwidth at `n // 4 - 1`.
- First principles: `n > 4 (L + 1)` is `L < n / 4 - 1`, so the largest whole `L` is
  `ceil(n / 4) - 2 = (n - 1) // 4 - 1`. `n // 4 - 1` equals that except when 4 divides `n`,
  where it is one more and `4 (L + 1) = n` fails the strict test.
- Shows up when: the cap binds (a short key, or a long horizon against the sample) and `n` is
  a multiple of 4. `edges.py`: `n = 160, h = 20` gives `L = 39`, `4 (L + 1) = 160`, `dm` null
  and `p_value` null; `n = 161` gives a value; the same at `(n, h)` = (240, 30), (60, 8),
  (100, 13), (1000, 130). With `(n - 1) // 4 - 1` every one of these returns a statistic.
  `dm_cw_size.py` meets it at 60 and 120 rows on both builds (0 of 2,000 streams with a value
  at `lags = n // 4 - 1`).
- Better answer: write the cap as `(n - 1) // 4 - 1` in the five places.
- Cost: documentation only.
- On record: the entry gives the rule as "respecting the `n > 4 (lags + 1)` gate"; [RUN-07](REVIEW-2026-12-11.md#run-07) asked
  that the advice carry the gate.
- New or older: arrived with this change (the rule is new).

<a id="tkt-03"></a>
### TKT-03: `center="first"` was never worse than `center=0.0` by more than 0.015 spreads on seven kinds of series and better by 8 to 12 spreads on levels; the default keeps the side that fails silently

- Severity: Medium      Confidence: medium
- Checked: run (`win_center.py`, after build)
- Where: `python/rheon/polars/ops.py` (`ewm_quantile`, `center: float | Literal["first"] =
  0.0`, and its `center` text); `crates/rheon-polars/src/window_quantile.rs` (not read).
- What the code does: buckets `x - c` logarithmically and adds `c` back; `c = 0.0` unless the
  caller asks.
- First principles: a quantile is translation-equivariant, and what a user reads from it is a
  position inside the distribution, so its error is to be judged against the distribution's
  spread. The sketch's error is 0.78% of `abs(x - c)`. With `c` inside the data's range that is
  at most 0.78% of a few spreads for any location; with `c = 0` it is 0.78% of the level,
  which is unbounded in spreads. `c = 0` is the better anchor only for a quantile that lies
  much nearer 0 than the anchor does and is read relatively (the low quantiles of a positive
  variable spanning decades). So the two defaults fail differently: `"first"` can cost a
  factor of a few in relative error on such tails; `0.0` returns a two-valued step function
  for any level with a coefficient of variation under about 1%, with nothing raised.
- Shows up when (largest error against the exact exponentially weighted quantile, half-life
  500 rows, 20,000 rows, in units of the local spread; `0.0` then `"first"`):
  price 100 with sd 0.05: 10.4 against 0.010 at the median; index 10,000 with sd 5: 10.1
  against 0.012; a price walk from 100 (the anchor left behind): 0.97 against 0.11; a price
  series whose first row is a 3% outlier (60 spreads from the rest): 10.4 against 0.32;
  `N(0,1)`: 0.008 against 0.016 at q = 0.05 and 0.0005 against 0.015 at the median (the
  largest margins by which `"first"` is behind anywhere in the run); lognormal with sigma 1:
  0.008 against 0.004 at the median;
  lognormal with sigma 3: 0.177 against 0.174 at q = 0.95, and at q = 0.05 a relative error
  of 0.7% against 2.0% (in spreads both 0.000). I did not find the case the docstring warns of
  where `"first"` loses badly at q = 0.05; it needs a quantile further into a heavier lower
  tail than these.
- Better answer: make `"first"` the default (under the project's three-step yardstick for a
  change that moves outputs), keeping `center=0.0` as the documented choice for relative
  accuracy on the low quantiles of ratio-scale data. If the default stays, a one-time notice
  when a sketch that has seen many rows holds only one or two occupied buckets on each side of
  its read would turn the silent failure into a visible one at no cost on the hot path.
- Cost: outputs move for every `ewm_quantile` call that does not pass `center`; one double of
  state per sketch (already there under the option); saved states written at the default would
  have to keep `0.0`.
- On record: this reopens a recorded decision. The entry says the default stays `0.0`, citing
  the user on 2026-12-12 and that outputs, cost and state bytes are then unchanged to the bit.
  The new evidence is the table above: over these series the anchored sketch gives up at most
  0.015 spreads and the unanchored one up to 12.
- New or older: the option arrived with this change (it answers [WIN-01](REVIEW-2026-12-11.md#win-01)); the default's
  behaviour is as at `2e11f39`.

<a id="area-clk"></a>
## Clock rings, state caps, bank checks and the command line's commit order (CLK)

*5 findings filed, 4 counted. The area covers clock rings and the pre-filter, state caps, the temporary-file sweep. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-clk).*

<a id="clk-01"></a>
### CLK-01: A state saved by a build between `52bab89` and `2e11f39` from a clocked spec with an `embargo` and a reader of the horizon is refused as "damaged" under `2e0494b`, where `2e11f39` loaded it

- Severity: Medium (the states are of unreleased builds; for a user who follows `main` it is
  the same loss [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01) described). Confidence: high on the refusal (run); high on the cause
  (read, and the pattern of which cases load).
- Checked: run (`hsp01.py save b2` under `52bab89`, `hsp01.py save b3` under `2e11f39`,
  `hsp01.py load` under `2e11f39` and `2e0494b`; `hsp01_load_b2.b3.out`,
  `hsp01_load_b2.b4.out`, `hsp01_load_b3.b4.out`; `pinprobe.py`, `pinprobe.b4.out`).
- Where: `crates/rheon-polars/src/spec/pinned.rs:772-775` and `:801` (`pin_released` returns
  at once for a file of schema 74, `PINNED_FROM_SCHEMA`); `crates/rheon-core/src/lib.rs:1371`
  (`SCHEMA_VERSION` is 74 at `52bab89`, at `2e11f39` and at `2e0494b` alike);
  `crates/rheon-polars/src/checks.rs:582-656` (`Checks::fits`) and `:661-674` (`windows_fit`:
  a saved diagnostic whose lag window is not the fresh one's is "of another meaning").
- What the code does: the pins that keep an older state on the defaults it was built under
  are given at the load to a file "saved before schema 74", told by the schema number. Builds
  from `52bab89` on already wrote schema 74, without pins (`pinprobe.py`: no state file of the
  three older builds holds the word `pinned`). Such a file is read as one that carries its
  pins, has none, and so takes every default from today's code. One of today's defaults is the
  lag window under a declared horizon, which moved from Bartlett's to the truncated one in
  this change. The fresh diagnostics are then built for the truncated window, the saved ones
  hold Bartlett's sums, `windows_fit` is false, and the load ends with the message [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01)
  quoted: "it is damaged, since its residual diagnostics ... are shaped for other features,
  lags or levels. Load an undamaged copy of the state file, or rebuild it from its input."
- First principles: the file is not damaged, and the loader holds everything needed to read
  it: a schema-74 spec with no pin block was by construction written before pins existed, and
  none of the 24 moved defaults had moved yet at any commit that could have written it, so
  the released values are exactly the ones it was built under. The schema number is the wrong
  test for "does this file carry pins"; the presence of the pins is the right one. The entry
  for [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01) itself tells an unreleased build apart by what its accumulators hold, so the
  project does mean to carry `main`'s own states forward.
- Shows up when: 22 states written at each of `52bab89` and `2e11f39` (the cases of
  `hsp01.py` that those builds accept):

  | loaded under | refused as damaged | load, same to the bit as the writer's own continuation | load, one field differs |
  |---|---|---|---|
  | `2e11f39` (states of `52bab89`) | 0 | 22 | 0 |
  | `2e0494b` (states of `52bab89`) | 16 | 4 | 2 |
  | `2e0494b` (states of `2e11f39`) | 16 | 4 | 2 |

  The 16 are every case with a declared horizon and a reader of it: a clocked `embargo` with
  `emit_breaks`, `emit_specification`, `emit_robust_se` or `emit_calibration` (alone or
  together, grouped, on a temporal clock, `ewridge` and `quantile`), and `emit_breaks` under
  `horizon_rows=5`. The cases without a horizon load (`robust_se_lags` given, no diagnostics,
  no `embargo`). The two that load with one field moved are `emit_breaks` with no `embargo`:
  `cusum_sq_*` differs from the writer's continuation by up to a factor of 10 on single rows
  and by 0.4% on the last row (-0.912895 against -0.908939), with no notice; that is some
  other default or formula of this change reaching an unpinned schema-74 state, outside this
  area, and is passed to the reviewer of pinned states.
- Better answer: pin by what the file holds. In `pin_released`, give the released defaults to
  every spec that carries no pin block, whatever the schema number (or raise the schema to 75
  with the pins and treat 74 as before them). Then the 16 load with a notice ("hac_kernel
  goes on at "bartlett" ..."), as the `47f0246` states already do. Add one kept fixture
  written at `2e11f39` with a clocked `embargo` and `emit_breaks`.
- Cost: a condition in the loader and a fixture. No output of a new bank moves.
- On record: the pin module's header says pins are read "from schema 74"; the records treat
  an unreleased schema as free to change without a bump and regenerate its fixtures. So the
  breakage of schema-74 files of `main` may be within what the owner accepts; it is filed
  because the entry under review says of exactly these files that "a file whose accumulators
  hold the clock forms ... loads as before", and that sentence does not hold, and because the
  message still tells the user the file is damaged.
- New or older: new with this change (a regression against `2e11f39` for these states). It is
  the pin mechanism's boundary meeting the default that [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04)'s fix moved.
- **The lead's note:** Counted under [LRV-02](#lrv-02), which has the cause and the lead's run. This entry is kept for its own evidence and is not in this record's tables.

<a id="clk-02"></a>
### CLK-02: The clock-stamp pre-filter is not sound where a span equals `gap_cap`: across a capped step the stream's own clock can read a separation one rounding below the span, the state then holds twice what the filter counted, and the chunk is refused part-way with the bank broken

- Severity: Medium (narrow input, but the outcome is the one the pre-pass exists to prevent,
  and `2e11f39` refused the same chunks whole). Confidence: high.
- Checked: run (`edge_shadow.py` case C under both builds: `edge_shadow.b3.out`,
  `edge_shadow.b4.out`); the mechanism derived from the code.
- Where: `crates/rheon-polars/src/stream/clock_shadow.rs:254-272` (`span_within_gap_cap`: a
  ring that does not empty at a capped gap is bounded on the raw clock when `span <= gap_cap`,
  strictly below only when the old edge is closed) and `:299-316` (the scan subtracts raw
  values); `crates/rheon-core/src/clock.rs:796-799` (a capped step adds `total - gap_cap` to
  the removed time, rounded) and `:397` (a separation is `(a - b) - (removed_a - removed_b)`).
- What the code does: for a ring that keeps its rows across a capped gap (`kalman`'s
  `smooth_span`, the clocked feature KS rings, the clocked conformal ring, the sliding clock
  windows) the filter argues that a raw separation of at least the span implies a capped
  separation of at least the span whenever `span <= gap_cap`, and counts rows on the raw
  clock. In exact arithmetic that holds. The stream does not compute `min(step, gap_cap)`; it
  computes `step - (step - gap_cap)` with the inner difference rounded and summed over the
  stream. With `gap_cap = 0.1` and a step of 1.0, `1.0 - (1.0 - 0.1)` is
  0.09999999999999998, below a span of 0.1, so the rows before the capped step are still
  inside the span of the rows just after it. The filter says they left.
- First principles: a pre-filter that skips a safety pass must bound the quantity the run
  will compute, in the run's arithmetic, not the quantity an exact derivation gives. The two
  differ exactly at equality, which is why the module already asks for strict inequality when
  the old edge is closed; the open edge needs it too, because the rounding can fall on either
  side.
- Shows up when: `kalman`, one feature, `smooth_span` equal to `gap_cap`,
  `max_state_bytes=40000`, a chunk of six groups of M rows sharing one stamp, the groups one
  capped step apart, after a 5-row call:

  | span = `gap_cap`, step | M | `2e11f39` | `2e0494b` |
  |---|---|---|---|
  | 0.1, 1.0 | 100 | refused whole, state unchanged | "stopped after learning part of the chunk"; `bank.is_broken` |
  | 0.1, 0.3 | 100 | refused whole | broken |
  | 0.7, 2.1 | 100 | refused whole | broken |
  | 0.3, 0.9 | 100 | refused whole | broken |
  | 1.0, 3.0 (all exact in binary) | 100, 150 | runs | runs |
  | any of the first four | 60 | runs | runs (the state ends at 26,321 bytes where one group open would be 14,861: two groups are open) |
  | any of the first four | 150 | refused whole | refused whole (one group alone passes the cap) |

  Four chunks that the build before refused whole now break the bank. The input needs three
  things at once: a span set equal to `gap_cap` at a value that is not an exact binary fraction (0.1, 0.3
  and 0.7 here; 1.0 with steps of 3.0 is exact and safe), many rows on one stamp on both
  sides of a capped step, and a cap between one and two groups' bytes. The general fuzz
  (`fuzz_shadow.py`, 428 chunks with `smooth_span = gap_cap`, 1,715 in all) did not meet it.
- Better answer: bound on the raw clock only where `span < gap_cap` by a margin the rounding
  cannot reach, and fall back to the full row count at and near equality (one comparison;
  the pre-pass then runs as it did at `2e11f39` for these specs). The fully sound form is to
  scan the stamps the stream will hand, built with the stream's own recurrence, as
  `from_learn_stamps` already does for the counter's follow-up, instead of raw values.
  Separately, the capped clock could keep a capped step exactly `gap_cap` long (add
  `gap_cap` to the place rather than subtract a rounded removed time), which would also make
  a window that equals `gap_cap` behave the same on every stream; that changes stamps and is
  a larger decision.
- Cost: none a row. At `span == gap_cap` the copy pass returns for chunks past the O(1)
  bound. No output or saved state moves.
- On record: the module header states the inequality and the strict case for a closed edge;
  the changelog entry calls the filter sound. Not a recorded decision.
- New or older: new with this change (a defect of the fix of [HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05) and [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06)). The rounding
  of a capped step is older.

<a id="clk-03"></a>
### CLK-03: The pre-filter gives up wherever a ring that keeps its rows across a capped gap has a span above `gap_cap`, so those specs still run a large chunk twice

- Severity: Low (cost only; results are right). Confidence: high for the measurement, medium
  for how common the setting is.
- Checked: run (`fallback.py` under both builds).
- Where: `crates/rheon-polars/src/stream/clock_shadow.rs:254-272`.
- What the code does: for `kalman`'s `smooth_span`, the feature KS rings, the conformal ring
  and the sliding clock windows of `realized`, `hawkes`, `isotonic`, `krls`, `expectile`,
  `audit` and `power_variation`, a raw separation says nothing about a capped one once the
  span is above `gap_cap`, so the filter returns the chunk's whole row count and the copy pass
  runs as before.
- First principles: the quantity wanted is the most rows whose stamps on the stream's own
  clock fall in one span. The raw clock is a stand-in that is only valid under a condition.
  The stream's clock is a running sum over the chunk's rows, one addition a row, and the
  counter's follow-up already builds it (`from_learn_stamps`, `clock_shadow.rs:558`).
- Shows up when: `kalman`, `smooth_span=10`, unit clock, 40,000 rows, default cap:

  | `gap_cap` | `2e11f39` one call / calls of 700 | `2e0494b` one call / calls of 700 |
  |---|---|---|
  | 1e9 | 0.179 / 0.104 (1.72) | 0.078 / 0.083 (0.93) |
  | 10 | 0.181 / 0.104 (1.75) | 0.075 / 0.085 (0.88) |
  | 5 | 0.175 / 0.104 (1.68) | 0.149 / 0.081 (1.83) |

  A weekday clock with weekends capped at a day and a smoother or window of a week is the
  ordinary case of a span above `gap_cap`. A session change in the chunk takes the same
  fallback; that case was not measured (the spec written for it was refused for an unrelated
  missing setting).
- Better answer: scan the capped stamps, computed by the stream's recurrence from the chunk's
  raw stamps and the saved clock, in place of raw values. One pass, the same two pointers,
  no condition on `gap_cap`, and it removes [CLK-02](#clk-02) with it, since the bound is then taken in
  the arithmetic the run uses.
- Cost: one more addition a row in a pass that runs only when the O(1) bound trips. No output
  or saved state moves.
- On record: the changelog entry names the fallback. The limit is a recorded one; this entry
  measures what it costs and gives the form that lifts it.
- New or older: the cost is older ([SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06)); the limit is this change's.
- **The lead's note:** Overlaps what is left of [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06): the cost is older, and the limit is this change's. Counted on its own.

<a id="clk-04"></a>
### CLK-04: The widened sweep removes any file of the temporary's shape that has not been modified for a week, including one a live writer still holds and one another tool made

- Severity: Low. Confidence: high for what is removed, medium for how often a writer is idle
  for a week.
- Checked: run (`sweep.py` under both builds).
- Where: `crates/rheon-polars/src/atomic.rs:137-177` (`clear_stale`), `:106` (the name test),
  `:336-343` (what the writer then sees).
- What the code does: the first save to a destination in a folder removes each entry named
  `.<any>.tmp<pid>-<16 hex>-<seq>` whose modified time is over seven days old. Age of the last
  write is the only test of "dead".
- First principles: a sweep should remove what no process will finish. A modified time says
  when bytes last arrived, not whether the writer lives. The module header says "no process
  removes or reuses a name another may be writing"; with the sweep across names that holds
  only for a writer that wrote in the last week.
- Shows up when (`sweep.py`, files aged with `os.utime`, the first two held open by a live
  process while another process saves `bank.state` in the folder):

  | entry | `2e11f39` | `2e0494b` |
  |---|---|---|
  | another run's temporary, 8 days unmodified, held open | kept | removed |
  | another run's temporary, 6 days, held open | kept | kept |
  | this destination's old-style temporary, 8 days | removed | removed |
  | 15 hex digits where 16 are asked, 8 days | kept | kept |
  | `.report.docx.tmp31337-deadbeefdeadbeef-12` of another tool, 8 days | kept | removed |
  | an ordinary file, 8 days | kept | kept |

  A writer whose temporary was removed gets an error at commit ("the temporary file was
  replaced while it was written"), so the loss is loud, and the destination is untouched. The
  case needs a writer that buffers for more than a week between flushes (a long-lived stream
  on a slow feed writing a large row group) and a second process saving in the same folder.
- Better answer: let the writer hold an advisory lock on its temporary (a file lock on the open
  handle) and let the sweeper
  remove an old temporary only if it can take that lock without waiting. A dead writer holds
  none; a live one always does. Failing that, test the name's pid for a live process when the
  token's namespace is this one, and say in the header that an idle week is read as death.
- Cost: one lock call a temporary; nothing a row.
- On record: the week and the cross-name sweep are in the module header and the changelog
  (the fix of [GAP2-03](REVIEW-2026-12-11.md#gap2-03)). The removal of a live writer's file is not.
- New or older: new with this change.

<a id="clk-05"></a>
### CLK-05: A refusal at the counter names "the calibration's clock rings" for a spec that has no calibration

- Severity: Low (wording). Confidence: high.
- Checked: run (`cap_atomic2.py two`, both builds: `cap_atomic2_two.b3.out`,
  `cap_atomic2_two.b4.out`).
- Where: `crates/rheon-polars/src/stream/counter.rs:471`; the right words exist at
  `crates/rheon-polars/src/checks.rs:1259-1266` (`clock_rings_words`).
- What the code does: a spec with `emit_breaks` and `emit_specification` and no
  `emit_calibration` is refused with "its parts that refuse at the cap would hold 58864 bytes
  together (the calibration's clock rings 58864)". The rings are the breaks' and the
  specification's.
- First principles: a refusal should name the setting the user can change. This one points
  at a diagnostic the spec does not declare.
- Better answer: use `clock_rings_words` here, as the ring's own refusal does.
- Cost: none.
- On record: no.
- New or older: older; the same text at `2e11f39`. The entry on true-cap reporting corrected
  the figures of this message and left its name.

<a id="area-pin"></a>
## Pinned defaults, older saved states and the hard rules (PIN)

*4 findings filed, 2 counted. The area covers pinned defaults at a load, older states, the hard rules on the whole catalogue. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-pin).*

<a id="pin-01"></a>
### PIN-01: A state written by `52bab89` or `2e11f39` carries schema number 74 and no pins, so the load gives it today's defaults, silently: every group first met after the load, and the spec's gates, run under the new defaults with no notice

- Severity: Medium (High if a state written from `main` between the two releases is owed what
  a released state is owed; that is the owner's call, see "On record"). Confidence: high.
- Checked: run (`era.py`, `newgroup.py`, `respec.py`, `crossload4.py`), states of three builds
  loaded under `2e0494b`; and read.
- Where: `crates/rheon-polars/src/spec/pinned.rs:772-775` (`pin_released` returns at once when
  `schema >= PINNED_FROM_SCHEMA`), `:801` (`PINNED_FROM_SCHEMA = 74`), `:813-830` (`pin` under
  `Era::Current` then fills every key the file left out from the code);
  `crates/rheon-polars/src/bank.rs:5218` (the one call);
  `crates/rheon-core/src/lib.rs:1371` (`SCHEMA_VERSION = 74`, the number `52bab89` and
  `2e11f39` already wrote).
- What the code does: the era of a saved spec is decided by the file's schema number alone.
  Below 74 the spec is given the defaults of 2.1.0. At 74 it is taken to hold its own pins, and
  any key it does not hold is pinned from the code as it stands. A file written by `52bab89` or
  `2e11f39` says 74 and holds no `pinned` map at all (run: `era.py` reads the raw file), so every
  one of its defaults is resolved from today's code, which is the behaviour the entry was
  written to end. No notice is given, because the notice compares the file's pin with the
  code's and here the pin was just taken from the code.
- First principles: a pin records what the writer resolved. Whether a file holds pins is a
  fact about its bytes (the `pinned` key is there or not), not about its schema number, and the
  number 74 was in use before pins existed. A spec saved by `2e0494b` always holds at least the
  two gate pins (`min_settled_frac`, `max_error_inflation`: every kind in `era.b4.out`), so "no
  `pinned` map" identifies an older writer with no ambiguity for any spec that leaves a gate at
  its default.
- Shows up when (run, `era.b4.out`: the pins `2e0494b` saves after loading each build's
  default-settings state):

  | kind | state of `47f0246` (schema 73) | state of `52bab89` or `2e11f39` (schema 74, no pins) |
  |---|---|---|
  | `ewridge` | `ridge` 1e-6, `error_inflation_form` "in_sample" | `ridge` relative 1e-6, "bound" |
  | `huber`, `quantile` | `ridge` 1e-6 | `ridge` relative 1e-6 |
  | `ftrl` | `l2` 1.0, `standardize` false | `l2` 0.0 |
  | `krls` | `gamma` 1/3 | `gamma` scale precision 0.25 |
  | `gmm` | `reg_covar` 1e-6 | `reg_covar` "scale" |
  | `bandit` | `alpha` 1.0, absolute scale | `alpha` "auto", standardized |
  | `half_space_trees` | `limits` [0, 1] | `limits` "learned" |
  | `bocpd` | `mean_precision_prior` 1.0, level "fixed" | 0.01, "birth" |
  | `hoeffding_tree_classifier` | `split_test` "hoeffding" | "class_means" |
  | `hoeffding_tree_regressor` | `radius` 0.25 | "auto" (`2e11f39`; `52bab89`'s is refused) |

  What that does to the numbers (`newgroup.py`, `ng_table.b4.out`; second half of a 1,200-row
  frame, a group "a" met before the save and a group "b" first met after the load; "=" is
  every field the same bits):

  | kind | writer | group met before the save | group first met after the load | notices |
  |---|---|---|---|---:|
  | `ewridge` | `47f0246` | = the writer | = the writer | 2 |
  | `ewridge` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b` from scratch**; the writer's own differs (largest relative 2.87, 10 cells null on one side) | 0 |
  | `huber` | `47f0246` | = the writer | = the writer | 1 |
  | `huber` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (3.11) | 0 |
  | `quantile` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (0.58) | 0 |
  | `krls` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (1.3e3) | 0 |
  | `gmm` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs | 0 |
  | `bandit` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (4.9e3) | 0 |
  | `half_space_trees` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (0.18) | 0 |
  | `bocpd` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (101) | 0 |
  | `ew_cov`, `shrinkage="ledoit_wolf"` | `52bab89`, `2e11f39` | = the writer | **= `2e0494b`**; writer differs (1.6e3) | 0 |
  | `hoeffding_tree_regressor` | `2e11f39` | = the writer | **= `2e0494b`**; writer differs (8.4) | 0 |

  In each of these the state `47f0246` wrote keeps the writer's numbers to the bit in both
  groups and says so in one or two notices. Controls whose default did not move (`rls`,
  `lasso`, `pa`, `holt`, `kmeans`, `tdigest`, `expectile`, `ew_class`): the same bits as both,
  every writer, both groups.

  A second effect of the same cause (`newgroup.py`, `respec.py`): the default-settings `sgd`
  state of `52bab89` or `2e11f39`, loaded with the spec built again in code at its defaults, is
  refused: "differs at model.learning_rate: 0.01 in the file, 1.0 in the bank". Those builds
  wrote `schedule="constant"` into the spec as if given; `pin_released` undoes that only below
  74 (`pinned.rs:780-782`). With no spec the same state loads; the state of `47f0246` loads
  either way.

  A third: a group the bank has met is hit as well, wherever its model is built again after
  the load. Catalogue cases (`crossload4.py`; a state of `47f0246` for each continues as the
  writer to the bit, with two or three notices; a state of `52bab89` or `2e11f39` differs from
  the writer and from `2e0494b`, with none):

  | case | rows of `pred_y` that differ after the load | largest relative difference |
  |---|---:|---:|
  | `ewridge`, `group_close="session"` | 922 (126 more null on the resumed side only) | 1.7e-4 |
  | `ewridge`, restart 50 rows after a step back | 975 | 0.0091 |
  | `ewridge`, reset at each session | 923 | 0.0142 |
  | `ewridge`, drift by `kswin` with a reset | 648 | 9.1e-5 |
  | `ewridge`, `group_close` (rows) | 816 (32 null) | 5.0e-5 |
  | `ewridge`, session reset (second catalogue) | 840 | 6.4e-5 |

  Over the whole catalogue (`x4_report_b3.b4.out`, `x4_report_b2.b4.out`): of 1,447 states of
  `2e11f39`, 487 are refused ([PIN-02](#pin-02)), 379 are the same bits as both, 286 keep the writer's
  numbers, 231 differ from both and 64 take `2e0494b`'s numbers; of 1,406 states of `52bab89`,
  508 refused, 356 the same, 252 keep the writer's, 243 differ from both, 47 take `2e0494b`'s.
  No notice is given on any of them, against 477 states with a `ridge` notice among
  `47f0246`'s. (The 231 and 243 include the movements on record for diagnostics, `ftrl` and
  `kalman`; they were not split further.)
- Better answer: decide the era by what the file holds. In `pin_released`, treat a spec as
  "saved before pins" when `schema < 74` **or** the spec has no `pinned` map, and give it the
  released defaults (and the `ftrl`/`sgd` un-writing). Better still, give the first layout with
  pins its own number, 75: rule 5 says to "bump `SCHEMA_VERSION` on any layout change", the
  spec's layout changed, and a number is the only thing a loader can trust without parsing.
- Cost: one condition (or one constant and a set of fixtures). No output of a bank built under
  `2e0494b` moves. States of `52bab89` and `2e11f39` go on as `47f0246`'s do.
- On record: the entry says "A state of schema 73 or earlier loads with 2.1.0's values pinned";
  `pinned.rs:76-78` says the released era is "2.1.0, schema 72; 73 was never released and
  resolved the same". Nothing says that 74 was written without pins by two commits of `main`.
  If the owner's position is that only a release's state is owed continuity, this finding is
  about development states alone and is Low; the review's earlier passes ([KISH-02](REVIEW-2026-12-11-EXTENSION.md#kish-02), [HARD-02](REVIEW-2026-12-11-EXTENSION.md#hard-02))
  treated states of `main` as owed a load, and the load here is silent rather than refused,
  which is the worse of the two failures.
- New or older: arrived with this change (the pins are new); the cause it shares with [HARD-02](REVIEW-2026-12-11-EXTENSION.md#hard-02)
  (a number reused across layouts) is older.
- **The lead's note:** Counted Medium, as filed: the states in question were written by builds that were on `main` and never released. Run again with `lead_states.py`: a default `ewridge` and a default `huber` with a group column and one feature of scale 1e-3, 500 rows of one group, a save, then 300 more rows of that group and 300 of a new one. A state written at `47f0246` loads at `2e0494b` with 2 notices (`ewridge`) or 1 (`huber`), and both groups continue as the writer's own run does (largest difference 0). A state written at `52bab89` or at `2e11f39` loads with no notice. The group met before the save continues as the writer's. The new group differs from the writer's own continuation by up to 3.62 (`ewridge`, with 3 rows served by one and withheld by the other) and 3.46 (`huber`), and equals what `2e0494b` gives from scratch.

<a id="pin-02"></a>
### PIN-02: Every state of `52bab89` or `2e11f39` with a declared horizon and a reader of it is refused as "damaged": 485 of 1,406 and 486 of 1,447 catalogue states; the same bytes labelled 73 load

- Severity: Medium (High on the same condition as [PIN-01](#pin-01)). Confidence: high.
- Checked: run (`crossload4.py` over the catalogue, `refused_keys.py`, `horizon_refused.py`).
  Two other areas of this update report the refusal from narrower tests; these are this area's own runs and its count.
- Where: `crates/rheon-polars/src/bank.rs:5213-5216` (`old_horizon::pin` and
  `old_horizon::restarted` take the file's schema number `found`);
  `crates/rheon-polars/src/bank/old_horizon.rs:39-44` (`BEFORE_CLOCK_HORIZON = 72`,
  `MIXED = 73`, "decided by shape") and `:204-215` (`saved_without` answers no for any schema
  above 73 without looking); `crates/rheon-core/src/lib.rs:1371`. The check that words the
  refusal was not traced.
- What the code does: this change moved the saved shape of the readers of the target's horizon
  (the calibration's, the breaks', the specification tests' and the sandwich's memories) and
  loads the older shape for a file below 74. A file of `52bab89` or `2e11f39` holds the older
  shape under the number 74, so it is checked against the new shape and told: "it is damaged,
  since its residual diagnostics (...) are shaped for other features, lags or levels. Load an
  undamaged copy of the state file, or rebuild it from its input."
- First principles: the file is whole; its checksum passes. For six of the one-spec cases
  (`embargo=3` with `emit_calibration`, with `emit_specification`, with `emit_robust_se`;
  `horizon_rows=3` with `emit_calibration`, with `emit_robust_se`; a clocked `embargo=2.5` with
  `emit_calibration`) the state `47f0246` wrote and the state `2e11f39` wrote from the same spec
  and rows differ in exactly ten bytes: the two schema numbers (the file's and the model's, 73
  against 74) and the eight bytes of the checksum. `52bab89`'s file is the same bytes as
  `2e11f39`'s. The one that says 73 loads, and for the calibration and specification cases
  continues as its writer to the bit; the one that says 74 is refused as damaged. The loader
  for that layout exists and works, and is kept from it by the number. (For `emit_breaks` and
  a clocked `emit_robust_se` the two builds' layouts do differ: 5,703 against 5,855 bytes,
  4,707 against 4,930.) `old_horizon.rs:15` and `:41` already hold the owner's own precedent:
  at 73, where two layouts shared a number, "the pin is decided by what the state holds, not
  its number". "Damaged" sends the user to look for corruption that is not there, as [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01)
  said of the same message.
- Shows up when (run, `refused_keys_b3.b4.out`, `refused_keys_b2.b4.out`; states of `2e11f39`,
  the count for `52bab89` in brackets):

  | horizon settings of the spec | refused / states |
  |---|---:|
  | `embargo` | 309 / 370 (308 / 362) |
  | `horizon_rows` and `embargo` | 88 / 88 (88 / 88) |
  | `horizon_rows` | 73 / 73 (73 / 73) |
  | `horizon_span` (alone, with `embargo`, with `label_clock`) | 15 / 15 (15 / 15) |
  | `horizon_rows` and `label_clock` | 1 / 1 (1 / 1) |
  | `label_clock` alone | 0 / 49 (0 / 45) |
  | none | 0 / 818 (0 / 789) |
  | any of the above with `robust_se_lags` given | 0 / 33 |

  Among the states with `embargo`, `horizon_rows` or `horizon_span`: every one with
  `emit_calibration`, `emit_breaks` or `emit_specification` is refused (all 164 with
  `emit_breaks` alone, 110 with `emit_calibration` alone, 76 with `emit_specification` alone,
  and every mix but one case with `emit_specification` and `emit_robust_se` whose step-back
  policy is `skip`), 37 of 59 with `emit_robust_se` alone (of the 22 that load, 21
  give `robust_se_lags` and 1 `robust_se_span`), and 1 of 60 with none of the four on the spec
  in question (a two-spec bank whose other spec has one). By kind: `ewridge` 147, `quantile` 60, `rls`
  59, `kalman` 52, `sgd` 33, `ftrl` 29, `huber` 20, `krls` 17, `lasso` 17, `holt` 16, `pa` 16,
  `glm` 12, `expectile` 8; 357 ungrouped and 129 naming a group. It is on the row clock as much
  as on a clock (`horizon_refused.py`: `embargo=3` rows with any one of the four readers,
  `horizon_rows=3`, a clocked `embargo=2.5`, `horizon_span=2.5`: all refused from both builds,
  with no spec and with the same spec given; the controls with no reader, with `emit_sigma`,
  with no horizon, or with `robust_se_lags`, load). So it is wider than "a clocked reader": a
  row `embargo` or `horizon_rows` with `emit_calibration` is enough.

  One more refusal of another kind: `kalman` with `smooth_span=40` and two targets, state of
  `2e11f39`: "it is damaged, since the last row it saved does not match spec" (1 state).
- Better answer: as [PIN-01](#pin-01): give this change's layout the number 75 and read 74 through the
  older loader (the diagnostics of a 74 file are the 73 shape; the trees of a `52bab89` file
  are the 73 shape, of a `2e11f39` file the new one, which is [HARD-02](REVIEW-2026-12-11-EXTENSION.md#hard-02)'s remaining ambiguity and
  can be told by the leaf's field count). And word a refusal by what was found: "written by
  an unreleased build between schema 73 and 75" is not "damaged".
- Cost: a constant, the fixtures of one more schema, no output of a current bank.
- On record: `lib.rs:1361` lists the `kalman` change as "Also at 74"; the entries of this
  change that move a layout say a state "of schema 73 or earlier" loads. Rule 5: "bump
  `SCHEMA_VERSION` on any layout change". The owner's records call 73 "never released"; none
  says what a 74 written before this change is owed.
- New or older: arrived with this change for the diagnostics (at `2e11f39` the states of
  `52bab89` with these specs loaded: the last pass's cross-load refused only the 22 tree
  states). The pattern is [HARD-02](REVIEW-2026-12-11-EXTENSION.md#hard-02)'s.
- **The lead's note:** Counted under [LRV-02](#lrv-02). This entry is kept for its count over the whole catalogue, 485 of 1,406 and 486 of 1,447 states, and is not in this record's tables.

<a id="pin-03"></a>
### PIN-03: `kalman`: a state saved inside a run of null targets by any earlier build loses the ageing of the rows before the save (this area's confirmation and width of the kalman area's report)

- Severity: Medium. Confidence: high. Count it once, under the kalman area's finding; this
  entry is the confirmation by an independent design and the width.
- Checked: run (`kal_null.py`, states of `47f0246`, `52bab89`, `2e11f39` and `2e0494b` loaded
  under `2e0494b`).
- Where: `crates/rheon-core/src/lib.rs:1361-1370` (the account: `elapsed` is retired, an older
  state "derives `observed_at_instant` and any omitted `moments_gap` from it, and drops
  `elapsed` on save"); the loader in `crates/rheon-core/src/kalman.rs` (not read here).
- What the code does: before this change a row with a null target added its step to
  `elapsed` and the covariance was aged by the whole of it at the next observed row. Now every
  row ages the covariance by its own step. An older state saved after k null rows holds
  `elapsed = k` (run: `elapsed[0]` is 40.0 in the states saved 40 rows into the run by all three
  earlier builds, `kal_null.write.out`) and a covariance not yet aged for them; the load reads
  `elapsed` only to set a flag and drops it.
- First principles: the pending ageing is state. Under the old rule the covariance at the next
  observation is `age(P, elapsed + later steps)`; under the new rule a loaded state must start
  from `age(P, elapsed)` for the two to describe the same filter. Dropping `elapsed` makes the
  filter more certain than either rule says it is.
- Shows up when (run): 1,000 rows, targets null on rows 560 to 639. A: the earlier build's
  state saved after row 599 is loaded and fed rows 600 to 639. B: the same build's state saved
  after row 559 is loaded and fed rows 560 to 639 (so `2e0494b` ages all eighty rows itself).
  The two saved states at row 640, covariance of A over covariance of B:

  | spec | ratio A / B (every entry) | largest difference in `pred_y` after the run (sd of the column) |
  |---|---|---|
  | `coef_half_life=20`, row clock | 0.25 = 2^(-40/20), exactly the forty rows | 0.246 (1.18) |
  | `coef_half_life=20`, `clock` | 0.25 | 0.246 (1.18) |
  | `q=[0.01, 0.01, 0.01]`, `clock` or rows | 0.47 to 0.61 | 0.124 (1.18) |
  | `coef_half_life=20`, `revert_half_life=30`, `clock` | 0.039 | 1.15 (0.71) |
  | control: the same with `2e0494b`'s own two states | no difference; outputs the same bits | 0 |
  | control: `ewridge` on the clock, all four builds | outputs the same bits | 0 |

  The same numbers from `47f0246`, `52bab89` and `2e11f39`. 359 of the 360 later rows differ.
  Width: any `kalman` form (discount, explicit `q`, mean reversion), row clock or clock, any
  earlier build; needs only that the save falls after one or more null-target rows, which is
  the ordinary state of a stream whose labels arrive late or sparsely. Not tested: two targets
  with nulls at different rows (`elapsed` is one value per target, so a save would then nearly
  always hold a pending step).
- Better answer: at the load of a state that holds `elapsed > 0`, age the covariance (and the
  mean under `revert_half_life`) by `elapsed` with the current rule before the first row, then
  drop the field.
- Cost: a few lines in the loader; states saved outside a null run are untouched.
- On record: the changelog and `lib.rs:1361-1370` describe the retirement and say an older
  state loads; the exception for this change gives measured movements of the kept fixtures and
  does not name the pending step. The words "exception NN" stand in the doc comment at
  `lib.rs:1361-1362` where a number was meant.
- New or older: arrived with this change.
- **The lead's note:** Counted under [KAL-02](#kal-02), which is counted Medium on this entry's width. Not in this record's tables.

<a id="pin-04"></a>
### PIN-04: A pinned default the builders will not take cannot be chosen at a load, though the load's notice says to give it

- Severity: Low. Confidence: high.
- Checked: run (`bank04c.py`, `respec.py`, `sigs.py`).
- Where: `crates/rheon-polars/src/spec/pinned.rs:448-490` (the keys); the Python builders
  `half_space_trees` and `hoeffding_tree_regressor`.
- What the code does: a load that inherits a value the code no longer defaults to says "... goes
  on at X, the value its state was saved with; a new bank of this spec takes Y. Give ... in the
  spec to choose." For two of the moved defaults the new value Y has no spelling the builder
  accepts: `half_space_trees(limits="learned")` and `limits={"x0": "learned"}` are refused ("must
  be a mapping from strs to lists of numbers"), and `hoeffding_tree_regressor(radius="auto")`
  is refused ("must be a number"). (Whether `error_inflation_form` can be written was not
  tried.)
- First principles: a default that is pinned is a value the state file can hold; a value the
  file can hold and the user cannot write is one the user cannot ask for by name, so the only
  way to it is to leave the key out, which after a load means "the file's".
- Shows up when: a `half_space_trees` or `hoeffding_tree_regressor` state of 2.1.0 is loaded
  and the user wants the new default for groups not yet met; they must rebuild the bank.
- Better answer: accept the default's own spelling in the builder (`limits="learned"`,
  `radius="auto"`), as `gmm(reg_covar="scale")` and `bandit(alpha="auto")` already do (both
  accepted, `bank04c.b4.out`); or leave the last sentence out of the notice for these keys.
- Cost: two builder checks.
- On record: the notice says "Give ... in the spec to choose" in general terms. The entry
  lists "three choices with no keyword yet" (the shrinkage target of `ew_cov` and `ew_class`,
  the classifier tree's split test, `bocpd`'s prior level); at `2e0494b` the builders take
  `shrinkage_target`, `split_test` and `prior_level` (`sigs.b4.json`), so that sentence is out
  of date and the two values above are the ones truly without a spelling.
- New or older: arrived with this change.

<a id="area-stc"></a>
## The extension's tree and forest findings (STC)

*1 finding. The area covers the extension's 21 findings on the trees' weights, the leaf intervals and the forests' cap, run again. What it read and ran, and its entries for the earlier findings, are in [the status record](REVIEW-2026-12-11-UPDATE-2-STATUS.md#area-stc).*

<a id="stc-01"></a>
### STC-01: An older classifier-tree state is pinned to the "hoeffding" split test, but the other three rule changes are not pinned, so it continues as neither its own build nor the new one; a state of `2e11f39` is given the new test outright

- Severity: Low to Medium      Confidence: high on the numbers; medium on whether the owner intends old states to keep their rule (this is the saved-state area's ground: filed here because the [KISH-02](REVIEW-2026-12-11-EXTENSION.md#kish-02) rerun shows it; if that area files the same, theirs is the fuller entry)
- Checked: run (`kish/xload5.py` under b4 on the 26 states each of `47f0246` and `2e11f39` saved at the extension; `kish/stc_split_pin.py` under b4)
- Where: `crates/rheon-core/src/hoeffding_tree_classifier.rs:2448-2453` (the restore pins `split_test` to `Hoeffding` below schema 74); `crates/rheon-polars/src/spec/pinned.rs:418`, `:1215-1224`; `crates/rheon-core/src/hoeffding_tree_classifier/split.rs:79-91` (cuts clipped to pooled mean ± 3 sd under `merit_preprune`), `:234-239` (Gini's range `1 - 1/C`), `:256-260` (`beats_null` required on every attempt), none of them behind `split_test`.
- What the code does: a classifier state below schema 74 is loaded with `split_test = "hoeffding"`, described in the code as "2.1.0's `Hoeffding` null test". The three other changes of the same entry (the null split enforced in the tie arm, Gini's smaller range, the clipped cut grid) apply to every `merit_preprune` tree, loaded or new. A state that says 74 gets `"class_means"`; the build at `2e11f39` wrote 74 and had no such test.
- First principles: a pin exists so that a saved model goes on as the model it was. Pinning one of four rule changes gives a third model: not the writer's (three rules differ) and not the new default's (the test differs). Either the fixes are meant for old states too, and then the pin buys nothing but a split from the documented default; or old states are meant to continue as they were, and then the pin is incomplete. For the regressor the same entry family does the second, and it works (below).
- Shows up when: 6,000-row streams, state saved after row 2,000, continued for 4,000 rows under b4 (the cases under `merit_preprune`; river mode continues bit for bit in every pairing):

  | states written by | regressor: continue bit for bit as b3's own run | classifier, `merit_preprune`: the same | classifier: rows differing from the writer's own run |
  |---|---|---|---|
  | `2e11f39` (schema 74) | 12 of 12 | 0 of 12 | 1,725 to 3,350 of 4,000, largest difference in a probability 0.52 to 0.99 |
  | `47f0246` (schema 73) | 6 of 12 (as under b3) | 0 of 12 (under b3: 4 of 12, the unit-weight cases) | 1,723 to 3,394 of 4,000, up to 0.99 |

  At unit weights the default classifier's state of `47f0246` continued under b3 exactly as b3's own run; under b4 3,000 of the 4,000 later rows differ from b3's run (largest 0.607), 3,000 from `47f0246`'s own (0.874) and all 4,000 from b4's own (0.894). A fresh b4 run with `split_test="hoeffding"` written (`stc_split_pin.py`) differs from b3's default run in 4,600 of 6,000 rows on the same stream (largest 0.68, first at row 1,400), so the option does not name the older classifier. By contrast `radius=0.25` does name the older regressor: every regressor state of `2e11f39` continues bit for bit.
- Better answer: decide which of the two is meant and make the code say it. If old states keep their rule: one pinned setting that carries all four (for example a `split_rule` of `"2.1.0"` that restores the tie arm's bypass, range 1 and the unclipped grid), applied to every state written before this change, which needs the schema number raised with the change so that a `2e11f39` state can be told from a new one ([KISH-02](REVIEW-2026-12-11-EXTENSION.md#kish-02)'s remedy). If the fixes are meant for old states: drop the pin, load them onto `"class_means"`, and say in the entry that a loaded classifier's later splits move.
- Cost: a version number and one more pinned value, or one line removed; no new state.
- On record: the entry "`hoeffding_tree_classifier` enforces the null split on every attempt ..." says the pin exists, lists the classifier's outputs as moved, and reports "0 new Rule 5 exceptions" over the kept fixtures; it does not say that a loaded older state continues differently from its writer, nor what a schema-74 state of the build before gets. Development states only for the `2e11f39` row; the `47f0246` row is the released layout (schema 73).
- New or older: arrived with this change.
- **The lead's note:** Counted Medium, the higher of the reviewer's two, because the row for `47f0246` is the released layout. Its cause overlaps [PIN-01](#pin-01)'s for the states of `52bab89` and `2e11f39`.

## The lead's scripts

The ten scripts behind [The lead's checks](#the-leads-checks), as they were run, each with what it printed. They were written without the reviewers' scripts. `rp` is the built library and `pl` is Polars. Each was run under the build at `2e11f39` and the build at `2e0494b`, except `lead_states.py`, which saves states under the three earlier builds and loads them under the newest.

### `lead_rdg01.py`

For [RDG-01](#rdg-01).

```python
"""Lead check of RDG-01, own design: one feature and a column that is zero on all but about 1 row
in 150 (a rare event dummy, true effect 2). 60 separate streams of 1,500 rows each, run one bank a
stream (no group). Default quantile at q = 0.5 and q = 0.9, against huber and against quantile with
an absolute ridge. Largest |slope of the dummy| on any row, and rows whose prediction misses the true
conditional location by more than 10."""
import inspect, warnings, numpy as np, polars as pl
from rheon import polars as rp
def run(builder, tag, S=60, n=1500, **kw):
    big = 0; rows = 0; worst = 0.0; worst_err = 0.0; served = 0
    for s in range(S):
        rng = np.random.default_rng(7000 + s)
        x = rng.standard_normal(n); d = (rng.random(n) < 1 / 150).astype(float)
        truth = 0.7 * x + 2.0 * d
        y = truth + rng.standard_normal(n)
        df = pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "d": d, "y": y})
        sig = inspect.signature(builder).parameters
        base = dict(features=["x", "d"], clock="t", half_life=150.0, gap_cap=10.0, coef_every=0.0)
        base["targets" if "targets" in sig else "target"] = ["y"] if "targets" in sig else "y"
        base.update(kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = rp.ModelBank([builder("m", **base)], threads=1).fit_predict(df).unnest("m")
        pc = [c for c in u.columns if c.startswith("pred")][0]
        pred = u[pc].to_numpy().astype(float)
        cf = np.array([c[-1] if c is not None else np.nan for c in u["coef"].to_list()], float)
        shift = 0.0
        if "quantile" in kw and kw["quantile"] == 0.9: shift = 1.2816
        err = np.abs(pred - truth - shift)
        m = np.nanmax(np.abs(cf)); worst = max(worst, m); big += m > 100
        rows += int(np.nansum(err > 10)); served += int(np.isfinite(err).sum()); worst_err = max(worst_err, np.nanmax(err))
    print(f"{tag:34s}: largest |dummy slope| {worst:.4g}; streams with a slope above 100 at some row {big}/{S}; rows off by more than 10: {rows} of {served}; worst miss {worst_err:.4g}")
run(rp.spec.quantile, "quantile 0.5, defaults", quantile=0.5)
run(rp.spec.quantile, "quantile 0.9, defaults", quantile=0.9)
run(rp.spec.quantile, "quantile 0.5, ridge=1e-6", quantile=0.5, ridge=1e-6)
run(rp.spec.huber, "huber, defaults")
```

Under the build at `2e0494b`:

```text
quantile 0.5, defaults            : largest |dummy slope| 3.594e+06; streams with a slope above 100 at some row 50/60; rows off by more than 10: 112 of 89760; worst miss 3.141e+06
quantile 0.9, defaults            : largest |dummy slope| 6.854e+06; streams with a slope above 100 at some row 46/60; rows off by more than 10: 112 of 89760; worst miss 6.854e+06
quantile 0.5, ridge=1e-6          : largest |dummy slope| 31.54; streams with a slope above 100 at some row 0/60; rows off by more than 10: 0 of 89760; worst miss 5.577
huber, defaults                   : largest |dummy slope| 38.17; streams with a slope above 100 at some row 0/60; rows off by more than 10: 0 of 89760; worst miss 5.577
```

Under the build at `2e11f39`:

```text
quantile 0.5, defaults            : largest |dummy slope| 31.54; streams with a slope above 100 at some row 0/60; rows off by more than 10: 0 of 89760; worst miss 5.577
quantile 0.9, defaults            : largest |dummy slope| 31.54; streams with a slope above 100 at some row 0/60; rows off by more than 10: 0 of 89760; worst miss 6.858
quantile 0.5, ridge=1e-6          : largest |dummy slope| 31.54; streams with a slope above 100 at some row 0/60; rows off by more than 10: 0 of 89760; worst miss 5.577
huber, defaults                   : largest |dummy slope| 31.54; streams with a slope above 100 at some row 0/60; rows off by more than 10: 0 of 89760; worst miss 5.577
```

### `lead_kal01.py`

For [KAL-01](#kal-01).

```python
"""Lead check of KAL-01, own design: three features, x1 and x2 correlated 0.995 (VIF about 100),
x3 independent. y = b (x1 + x2) + g x3 + e; b steps 1 -> 2 and g steps 1 -> 2 at row T0.
Share of each step recovered h and 3h rows later, kalman(coef_half_life=h) at its defaults
against rls(half_life=h); mean of 6 streams."""
import numpy as np, polars as pl
from rheon import polars as rp
INF = float("inf")
def coefs(u, k=3):
    return np.array([c[-k:] if c is not None else [np.nan] * k for c in u["coef"].to_list()], float)
def one(rho, h, T0, seed):
    rng = np.random.default_rng(1000 + seed)
    n = T0 + 4 * int(h) + 1
    x1 = rng.standard_normal(n); x2 = rho * x1 + np.sqrt(1 - rho * rho) * rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    b = np.where(np.arange(n) < T0, 1.0, 2.0)
    y = b * (x1 + x2) + b * x3 + rng.standard_normal(n)
    df = pl.DataFrame({"t": np.arange(n, dtype=float), "x1": x1, "x2": x2, "x3": x3, "y": y})
    base = dict(targets=["y"], features=["x1", "x2", "x3"], clock="t", gap_cap=10.0, coef_every=0.0)
    specs = [rp.spec.kalman("k", coef_half_life=h, half_life=INF, **base),
             rp.spec.rls("r", half_life=h, **base)]
    out = rp.ModelBank(specs, threads=1).fit_predict(df)
    res = {}
    for nm in ("k", "r"):
        c = coefs(out.unnest(nm))
        s = (c[:, 0] + c[:, 1]) / 2; g = c[:, 2]
        i0, i1, i3 = T0 - 1, T0 + int(h) - 1, T0 + 3 * int(h) - 1
        res[nm] = (s[i1] - s[i0], s[i3] - s[i0], g[i1] - g[i0], g[i3] - g[i0])
    return res
print("rho h T0 | kalman: sum dir after h, 3h; x3 after h, 3h | rls: the same four")
for rho, h, T0 in ((0.995, 20.0, 2000), (0.995, 20.0, 400), (0.5, 20.0, 2000), (0.995, 200.0, 2000)):
    acc = {"k": [], "r": []}
    for seed in range(6):
        r = one(rho, h, T0, seed)
        for nm in acc: acc[nm].append(r[nm])
    mk = np.mean(acc["k"], 0); mr = np.mean(acc["r"], 0)
    print(f"{rho} {h:.0f} {T0} | " + " ".join(f"{v:.3f}" for v in mk) + " | " + " ".join(f"{v:.3f}" for v in mr))
```

Under the build at `2e0494b`:

```text
rho h T0 | kalman: sum dir after h, 3h; x3 after h, 3h | rls: the same four
0.995 20 2000 | 0.196 0.423 0.517 0.890 | 0.553 0.861 0.519 0.899
0.995 20 400 | 0.129 0.410 0.478 0.829 | 0.399 0.877 0.488 0.902
0.5 20 2000 | 0.559 0.833 0.525 0.901 | 0.559 0.833 0.525 0.901
0.995 200 2000 | 0.495 0.876 0.523 0.869 | 0.495 0.876 0.523 0.869
```

Under the build at `2e11f39`:

```text
rho h T0 | kalman: sum dir after h, 3h; x3 after h, 3h | rls: the same four
0.995 20 2000 | 0.691 0.946 0.528 0.910 | 0.553 0.861 0.519 0.899
0.995 20 400 | 0.508 0.957 0.465 0.892 | 0.399 0.877 0.488 0.902
0.5 20 2000 | 0.627 0.879 0.530 0.904 | 0.559 0.833 0.525 0.901
0.995 200 2000 | 0.622 0.947 0.522 0.868 | 0.495 0.876 0.523 0.869
```

### `lead_glf01.py`

For [GLF-01](#glf-01).

```python
"""Lead check of GLF-01, own design: a rare event with a real feature effect,
logit P(y=1) = a + 0.8 x, a chosen so the event rate is about 1.5%. 40,000 rows, 5 streams.
Default ftrl (logistic) under half-lives 60, 200, 2000 and none; mean served probability over
the last half against the realised rate there, and the same for glm(family='binomial')."""
import warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
INF = float("inf")
n = 40000
print("half-life | events a window | ftrl: mean prediction / realised rate | glm binomial: the same | ftrl slope on x at the end (truth 0.8)")
for H in (60.0, 200.0, 2000.0, INF):
    rf = []; rg = []; sl = []
    for s in range(5):
        rng = np.random.default_rng(300 + s)
        x = rng.standard_normal(n); p = 1 / (1 + np.exp(-(-4.55 + 0.8 * x)))
        y = (rng.random(n) < p).astype(float)
        df = pl.DataFrame({"x": x, "y": y})
        specs = [rp.spec.ftrl("f", targets=["y"], features=["x"], half_life=H),
                 rp.spec.glm("g", targets=["y"], features=["x"], family="binomial", half_life=H)]
        out = rp.ModelBank(specs, threads=2).fit_predict(df)
        rate = y[n // 2:].mean()
        pf = out.unnest("f")["pred_y"].to_numpy().astype(float)[n // 2:]
        pg = out.unnest("g")["pred_y"].to_numpy().astype(float)[n // 2:]
        rf.append(np.nanmean(pf) / rate); rg.append(np.nanmean(pg) / rate)
        cf = out.unnest("f")["coef"].to_list()[-1]
        sl.append(cf[-1] if cf is not None else np.nan)
    lam = 2.0 ** (-1.0 / H) if np.isfinite(H) else 1.0
    win = 0.015 / (1 - lam * lam) if lam < 1 else float("inf")
    print(f"{H:8.0f} | {win:8.1f} | {np.mean(rf):.3f} (range {min(rf):.3f} to {max(rf):.3f}) | {np.nanmean(rg):.3f} | {np.nanmean(sl):.3f}")
```

Under the build at `2e0494b`:

```text
half-life | events a window | ftrl: mean prediction / realised rate | glm binomial: the same | ftrl slope on x at the end (truth 0.8)
      60 |      0.7 | 0.384 (range 0.335 to 0.452) | 1.519 | 0.475
     200 |      2.2 | 0.809 (range 0.786 to 0.829) | 1.098 | 0.609
    2000 |     21.6 | 0.995 (range 0.969 to 1.037) | 0.998 | 0.740
     inf |      inf | 1.092 (range 1.040 to 1.163) | 0.969 | 0.645
```

Under the build at `2e11f39`:

```text
half-life | events a window | ftrl: mean prediction / realised rate | glm binomial: the same | ftrl slope on x at the end (truth 0.8)
      60 |      0.7 | 13.443 (range 12.258 to 14.657) | 1.464 | 0.034
     200 |      2.2 | 6.822 (range 6.257 to 7.398) | 1.087 | 0.096
    2000 |     21.6 | 1.948 (range 1.831 to 2.064) | 0.998 | 0.335
     inf |      inf | 1.094 (range 1.043 to 1.163) | 0.969 | 0.644
```

### `lead_lrv01.py`

For [LRV-01](#lrv-01).

```python
"""Lead check of LRV-01, own design: quantile(q=0.25, ridge=r, emit_robust_se=True), three
features (two correlated 0.6), Student-t(5) noise, 400 streams of 800 rows, no forgetting.
The mean se_coef_hc0 of a slope over the spread of that slope across streams: 1 is right."""
import warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
k, n, S = 3, 800, 400
rng = np.random.default_rng(99); N = n * S
z = rng.standard_normal((N, k)); X = z.copy(); X[:, 1] = 0.6 * z[:, 0] + 0.8 * z[:, 1]
y = 1.0 + X @ np.array([0.8, -0.4, 0.5]) + rng.standard_t(5, N)
cols = {"g": np.repeat(np.arange(S), n), "y": y}
for j in range(k): cols[f"x{j}"] = X[:, j]
df = pl.DataFrame(cols)
for ridge in (1e-6, 0.05, 0.2, 0.5):
    kw = dict(targets=["y"], features=[f"x{j}" for j in range(k)], group="g", half_life=float("inf"), quantile=0.25, ridge=ridge, emit_robust_se=True)
    u = rp.ModelBank([rp.spec.quantile("m", **kw)], threads=2).fit_predict(df).unnest("m")
    last = u.filter(pl.col("coef").is_not_null()).group_by("g", maintain_order=True).last() if "g" in u.columns else u.filter(pl.col("coef").is_not_null())
    coef = np.array(last["coef"].to_list(), float); se = np.array(last["se_coef_hc0"].to_list(), float)
    if coef.shape[0] != S:
        idx = np.arange(n - 1, N, n); full = u["coef"].to_list(); fse = u["se_coef_hc0"].to_list()
        coef = np.array([full[i] for i in idx], float); se = np.array([fse[i] for i in idx], float)
    r = np.nanmean(se[:, -k:], 0) / coef[:, -k:].std(axis=0, ddof=1)
    print(f"ridge {ridge:g}: streams {coef.shape[0]}; se_coef_hc0 over the spread, by slope: " + " ".join(f"{v:.3f}" for v in r) + f"; mean slopes " + " ".join(f"{v:.3f}" for v in coef[:, -k:].mean(0)))
```

Under the build at `2e0494b`:

```text
ridge 1e-06: streams 400; se_coef_hc0 over the spread, by slope: 1.138 1.152 1.061; mean slopes 0.800 -0.396 0.504
ridge 0.05: streams 400; se_coef_hc0 over the spread, by slope: 0.757 0.773 0.848; mean slopes 0.726 -0.335 0.479
ridge 0.2: streams 400; se_coef_hc0 over the spread, by slope: 0.485 0.516 0.553; mean slopes 0.575 -0.217 0.416
ridge 0.5: streams 400; se_coef_hc0 over the spread, by slope: 0.337 0.384 0.373; mean slopes 0.417 -0.111 0.331
```

Under the build at `2e11f39`:

```text
ridge 1e-06: streams 400; se_coef_hc0 over the spread, by slope: 1.138 1.152 1.061; mean slopes 0.800 -0.396 0.504
ridge 0.05: streams 400; se_coef_hc0 over the spread, by slope: 1.224 1.252 1.125; mean slopes 0.726 -0.335 0.479
ridge 0.2: streams 400; se_coef_hc0 over the spread, by slope: 1.488 1.591 1.269; mean slopes 0.575 -0.217 0.416
ridge 0.5: streams 400; se_coef_hc0 over the spread, by slope: 1.890 2.168 1.568; mean slopes 0.417 -0.111 0.331
```

### `lead_trees.py`

For [SPL-01](#spl-01), [SPL-02](#spl-02).

```python
"""Lead checks of SPL-01 and SPL-02, own designs.
SPL-01: a default hoeffding_tree_classifier on labels drawn independently of the features (so every
        split is a false one). 3 features, 8,000 rows, 30 streams a case: normal features; normal
        features with one value of 200 in one feature at row 300; features that are ratios of two
        normals with a small floor on the divisor (heavy tails, as a return over a small price).
SPL-02: a default hoeffding_tree_regressor on y = sin(2 x0) + 0.5 x1 + 0.1 noise, 20,000 rows, where
        one row among the first 200 holds 500 in x0; tail error and leaves, against radius=0.25."""
import io, json, sys, warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
def leaves(bank):
    buf = io.StringIO(); bank.write_json(buf)
    m = json.loads(buf.getvalue())["states"][0][0][1]["models"][0]["model"]; m = m[next(iter(m))]
    return len(m["leaves"]) if "leaves" in m else sum(len(t["leaves"]) for t in m["trees"])
which = sys.argv[1] if len(sys.argv) > 1 else "both"
if which in ("both", "clf"):
    n, S = 8000, 30
    def clf_case(kind, s):
        rng = np.random.default_rng(5100 + s)
        X = rng.standard_normal((n, 3))
        if kind == "one value of 200": X[300, 1] = 200.0
        if kind == "ratio features": X = X / np.maximum(np.abs(rng.standard_normal((n, 3))), 0.05)
        y = np.where(rng.random(n) < 0.4, "u", "d")
        df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "y": y})
        bank = rp.ModelBank([rp.spec.hoeffding_tree_classifier("m", features=["x0", "x1", "x2"], label="y", classes=["u", "d"])])
        bank.fit_predict(df); return leaves(bank)
    for kind in ("normal", "one value of 200", "ratio features"):
        ls = [clf_case(kind, s) for s in range(S)]
        print(f"classifier, label independent of the features, {kind}: streams that split {sum(l > 1 for l in ls)} of {S}; most leaves {max(ls)}", flush=True)
if which in ("both", "reg"):
    n = 20000
    for seed in (1, 2, 3):
        rng = np.random.default_rng(900 + seed)
        x0 = rng.standard_normal(n); x1 = rng.standard_normal(n)
        y = np.sin(2 * x0) + 0.5 * x1 + 0.1 * rng.standard_normal(n)
        line = []
        for tag, row in (("clean", None), ("500 in x0 at row 120", 120), ("500 in x0 at row 400", 400)):
            a0 = x0.copy()
            if row is not None: a0[row] = 500.0
            df = pl.DataFrame({"x0": a0, "x1": x1, "y": y})
            for kw in ({}, {"radius": 0.25}):
                bank = rp.ModelBank([rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=["x0", "x1"], **kw)])
                r = bank.fit_predict(df).unnest("m")["resid_y"].to_numpy()[-4000:]
                line.append(f"{tag}, {'radius=0.25' if kw else 'default'}: {np.sqrt(np.nanmean(r ** 2)):.3f}/{leaves(bank)}")
        print(f"regressor seed {seed} (tail RMSE/leaves; sd of y about {np.std(y):.2f}): " + "; ".join(line), flush=True)
```

Under the build at `2e0494b`:

```text
classifier, label independent of the features, normal: streams that split 0 of 30; most leaves 1
classifier, label independent of the features, one value of 200: streams that split 30 of 30; most leaves 2
classifier, label independent of the features, ratio features: streams that split 0 of 30; most leaves 1
regressor seed 1 (tail RMSE/leaves; sd of y about 0.87): clean, default: 0.199/49; clean, radius=0.25: 0.187/59; 500 in x0 at row 120, default: 0.205/51; 500 in x0 at row 120, radius=0.25: 0.197/60; 500 in x0 at row 400, default: 0.218/48; 500 in x0 at row 400, radius=0.25: 0.193/59
regressor seed 2 (tail RMSE/leaves; sd of y about 0.87): clean, default: 0.189/58; clean, radius=0.25: 0.200/58; 500 in x0 at row 120, default: 0.195/55; 500 in x0 at row 120, radius=0.25: 0.209/58; 500 in x0 at row 400, default: 0.199/58; 500 in x0 at row 400, radius=0.25: 0.208/58
regressor seed 3 (tail RMSE/leaves; sd of y about 0.87): clean, default: 0.203/59; clean, radius=0.25: 0.200/63; 500 in x0 at row 120, default: 0.200/57; 500 in x0 at row 120, radius=0.25: 0.195/63; 500 in x0 at row 400, default: 0.200/60; 500 in x0 at row 400, radius=0.25: 0.193/63
```

Under the build at `2e11f39`:

```text
classifier, label independent of the features, normal: streams that split 30 of 30; most leaves 3
classifier, label independent of the features, one value of 200: streams that split 30 of 30; most leaves 3
classifier, label independent of the features, ratio features: streams that split 30 of 30; most leaves 3
regressor seed 1 (tail RMSE/leaves; sd of y about 0.87): clean, default: 0.187/59; clean, radius=0.25: 0.187/59; 500 in x0 at row 120, default: 0.197/60; 500 in x0 at row 120, radius=0.25: 0.197/60; 500 in x0 at row 400, default: 0.193/59; 500 in x0 at row 400, radius=0.25: 0.193/59
regressor seed 2 (tail RMSE/leaves; sd of y about 0.87): clean, default: 0.200/58; clean, radius=0.25: 0.200/58; 500 in x0 at row 120, default: 0.209/58; 500 in x0 at row 120, radius=0.25: 0.209/58; 500 in x0 at row 400, default: 0.208/58; 500 in x0 at row 400, radius=0.25: 0.208/58
regressor seed 3 (tail RMSE/leaves; sd of y about 0.87): clean, default: 0.200/63; clean, radius=0.25: 0.200/63; 500 in x0 at row 120, default: 0.195/63; 500 in x0 at row 120, radius=0.25: 0.195/63; 500 in x0 at row 400, default: 0.193/63; 500 in x0 at row 400, radius=0.25: 0.193/63
```

### `lead_trees2.py`

For [SPL-02](#spl-02), [SPL-01](#spl-01).

```python
"""Lead check of SPL-02, second design: the same target as lead_trees.py, y = sin(2 u0) + 0.5 u1 + 0.1 noise,
with the features served as x = c + u. One row among the first 200 holds a bad value M in x0 (or in both).
Tail RMSE over the last 4,000 of 20,000 rows / leaves; default radius against radius=0.25; seeds 1 to 3.
Also SPL-01 on t(2) features: 3 features, label independent, 20,000 rows, 30 streams."""
import io, json, sys, warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
def leaves(bank):
    buf = io.StringIO(); bank.write_json(buf)
    m = json.loads(buf.getvalue())["states"][0][0][1]["models"][0]["model"]; m = m[next(iter(m))]
    return len(m["leaves"]) if "leaves" in m else sum(len(t["leaves"]) for t in m["trees"])
n = 20000
cases = [("c=0, clean", 0.0, None, False), ("c=0, 500 in x0 at row 120", 0.0, 500.0, False), ("c=3, clean", 3.0, None, False),
         ("c=3, 500 in x0 at row 120", 3.0, 500.0, False), ("c=3, 500 in both at row 120", 3.0, 500.0, True),
         ("c=3, 60 in x0 at row 120", 3.0, 60.0, False), ("c=100, 9999 in x0 at row 120", 100.0, 9999.0, False),
         ("c=3, -999 in x0 at row 120", 3.0, -999.0, False)]
print("case | default radius, seeds 1 2 3 | radius=0.25, seeds 1 2 3")
for tag, c, M, both in cases:
    out = {0: [], 1: []}
    for seed in (1, 2, 3):
        rng = np.random.default_rng(900 + seed)
        u0 = rng.standard_normal(n); u1 = rng.standard_normal(n)
        y = np.sin(2 * u0) + 0.5 * u1 + 0.1 * rng.standard_normal(n)
        a0 = c + u0; a1 = c + u1
        if M is not None:
            a0[120] = M
            if both: a1[120] = M
        df = pl.DataFrame({"x0": a0, "x1": a1, "y": y})
        for i, kw in enumerate(({}, {"radius": 0.25})):
            bank = rp.ModelBank([rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=["x0", "x1"], **kw)])
            r = bank.fit_predict(df).unnest("m")["resid_y"].to_numpy()[-4000:]
            out[i].append(f"{np.sqrt(np.nanmean(r ** 2)):.3f}/{leaves(bank)}")
    print(f"{tag:32s} | {'  '.join(out[0])} | {'  '.join(out[1])}", flush=True)
if len(sys.argv) > 1:
    S = 30; hit = 0
    for s in range(S):
        rng = np.random.default_rng(8800 + s)
        df = pl.DataFrame({f"x{j}": rng.standard_t(2, n) for j in range(3)} | {"y": np.where(rng.random(n) < 0.4, "u", "d")})
        bank = rp.ModelBank([rp.spec.hoeffding_tree_classifier("m", features=["x0", "x1", "x2"], label="y", classes=["u", "d"])])
        bank.fit_predict(df); hit += leaves(bank) > 1
    print(f"classifier, label independent of three t(2) features, 20,000 rows: streams that split {hit} of {S}")
```

Run as `lead_trees2.py clf`. Under the build at `2e0494b`:

```text
case | default radius, seeds 1 2 3 | radius=0.25, seeds 1 2 3
c=0, clean                       | 0.199/49  0.189/58  0.203/59 | 0.187/59  0.200/58  0.200/63
c=0, 500 in x0 at row 120        | 0.205/51  0.195/55  0.200/57 | 0.197/60  0.209/58  0.195/63
c=3, clean                       | 0.183/63  0.180/67  0.197/66 | 0.187/59  0.200/58  0.200/63
c=3, 500 in x0 at row 120        | 0.206/59  0.207/62  0.202/63 | 0.197/60  0.209/58  0.195/63
c=3, 500 in both at row 120      | 0.236/44  0.264/45  0.267/36 | 0.247/60  0.262/58  0.243/63
c=3, 60 in x0 at row 120         | 0.195/53  0.183/60  0.201/63 | 0.193/60  0.201/58  0.197/63
c=100, 9999 in x0 at row 120     | 0.201/65  0.196/58  0.209/66 | 0.197/60  0.210/58  0.195/63
c=3, -999 in x0 at row 120       | 0.206/59  0.207/62  0.202/63 | 0.197/60  0.210/58  0.195/63
classifier, label independent of three t(2) features, 20,000 rows: streams that split 19 of 30
```

Under the build at `2e11f39`:

```text
case | default radius, seeds 1 2 3 | radius=0.25, seeds 1 2 3
c=0, clean                       | 0.187/59  0.200/58  0.200/63 | 0.187/59  0.200/58  0.200/63
c=0, 500 in x0 at row 120        | 0.197/60  0.209/58  0.195/63 | 0.197/60  0.209/58  0.195/63
c=3, clean                       | 0.187/59  0.200/58  0.200/63 | 0.187/59  0.200/58  0.200/63
c=3, 500 in x0 at row 120        | 0.197/60  0.209/58  0.195/63 | 0.197/60  0.209/58  0.195/63
c=3, 500 in both at row 120      | 0.247/60  0.262/58  0.243/63 | 0.247/60  0.262/58  0.243/63
c=3, 60 in x0 at row 120         | 0.193/60  0.201/58  0.197/63 | 0.193/60  0.201/58  0.197/63
c=100, 9999 in x0 at row 120     | 0.197/60  0.210/58  0.195/63 | 0.197/60  0.210/58  0.195/63
c=3, -999 in x0 at row 120       | 0.197/60  0.210/58  0.195/63 | 0.197/60  0.210/58  0.195/63
classifier, label independent of three t(2) features, 20,000 rows: streams that split 30 of 30
```

### `lead_trees6.py`

For [SPL-02](#spl-02).

```python
"""Lead check of SPL-02, the scope: default hoeffding_tree_regressor, y = sin(2 u0) + 0.1 e, 20,000 rows,
x0 = c + u0 with one value M at row 50. (a) x0 the only feature; (b) with a second feature that is noise;
(c) with a second feature that the target also depends on (+ 0.5 u1). Tail RMSE / leaves, seeds 1 2 3,
default radius | radius=0.25."""
import io, json, warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
def leaves(bank):
    buf = io.StringIO(); bank.write_json(buf)
    m = json.loads(buf.getvalue())["states"][0][0][1]["models"][0]["model"]; m = m[next(iter(m))]
    return sum(len(t["leaves"]) for t in m["trees"]) if "trees" in m else len(m["leaves"])
n = 20000
for c, M in ((0.0, None), (0.0, 1000.0), (5.0, 1000.0), (5.0, 100.0), (5.0, 9999.0)):
    for kind in ("one feature", "plus a noise feature", "plus a feature the target uses"):
        out = {0: [], 1: []}
        for seed in (1, 2, 3):
            rng = np.random.default_rng(700 + seed)
            u0 = rng.standard_normal(n); u1 = rng.standard_normal(n); e = rng.standard_normal(n)
            y = np.sin(2 * u0) + 0.1 * e + (0.5 * u1 if kind == "plus a feature the target uses" else 0.0)
            a0 = c + u0
            if M is not None: a0[50] = M
            cols = {"x0": a0, "y": y}; feats = ["x0"]
            if kind != "one feature": cols["x1"] = c + u1; feats.append("x1")
            for i, kw in enumerate(({}, {"radius": 0.25})):
                bank = rp.ModelBank([rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=feats, **kw)])
                r = bank.fit_predict(pl.DataFrame(cols)).unnest("m")["resid_y"].to_numpy()[-4000:]
                out[i].append(f"{np.sqrt(np.nanmean(r ** 2)):.3f}/{leaves(bank)}")
        print(f"x0 = {c:g} + u0, bad value {M}; {kind:30s}: {'  '.join(out[0])} | {'  '.join(out[1])}", flush=True)
```

Under the build at `2e0494b`:

```text
x0 = 0 + u0, bad value None; one feature                   : 0.114/49  0.109/46  0.112/49 | 0.120/28  0.121/25  0.119/28
x0 = 0 + u0, bad value None; plus a noise feature          : 0.114/48  0.109/45  0.112/48 | 0.121/28  0.123/25  0.120/27
x0 = 0 + u0, bad value None; plus a feature the target uses: 0.197/62  0.213/46  0.186/53 | 0.188/61  0.197/51  0.191/57
x0 = 0 + u0, bad value 1000.0; one feature                   : 0.113/47  0.337/26  0.332/28 | 0.131/28  0.139/25  0.131/28
x0 = 0 + u0, bad value 1000.0; plus a noise feature          : 0.114/47  0.339/26  0.335/28 | 0.132/28  0.140/25  0.132/27
x0 = 0 + u0, bad value 1000.0; plus a feature the target uses: 0.211/49  0.211/49  0.192/60 | 0.190/60  0.205/51  0.204/57
x0 = 5 + u0, bad value 1000.0; one feature                   : 0.686/1  0.666/1  0.687/1 | 0.131/28  0.139/25  0.131/28
x0 = 5 + u0, bad value 1000.0; plus a noise feature          : 0.692/1  0.668/1  0.689/1 | 0.132/28  0.140/25  0.132/27
x0 = 5 + u0, bad value 1000.0; plus a feature the target uses: 0.204/59  0.219/57  0.210/65 | 0.190/60  0.205/51  0.204/57
x0 = 5 + u0, bad value 100.0; one feature                   : 0.122/48  0.119/47  0.117/48 | 0.131/28  0.137/25  0.130/28
x0 = 5 + u0, bad value 100.0; plus a noise feature          : 0.123/43  0.120/47  0.117/46 | 0.131/28  0.139/25  0.132/27
x0 = 5 + u0, bad value 100.0; plus a feature the target uses: 0.191/63  0.201/61  0.197/55 | 0.187/60  0.201/51  0.199/57
x0 = 5 + u0, bad value 9999.0; one feature                   : 0.719/1  0.710/1  0.721/1 | 0.131/28  0.139/25  0.131/28
x0 = 5 + u0, bad value 9999.0; plus a noise feature          : 0.721/1  0.711/1  0.723/1 | 0.132/28  0.140/25  0.132/27
x0 = 5 + u0, bad value 9999.0; plus a feature the target uses: 0.203/59  0.219/57  0.210/65 | 0.190/60  0.205/51  0.204/57
```

Under the build at `2e11f39`:

```text
x0 = 0 + u0, bad value None; one feature                   : 0.120/28  0.121/25  0.119/28 | 0.120/28  0.121/25  0.119/28
x0 = 0 + u0, bad value None; plus a noise feature          : 0.121/28  0.123/25  0.120/27 | 0.121/28  0.123/25  0.120/27
x0 = 0 + u0, bad value None; plus a feature the target uses: 0.188/61  0.197/51  0.191/57 | 0.188/61  0.197/51  0.191/57
x0 = 0 + u0, bad value 1000.0; one feature                   : 0.131/28  0.139/25  0.131/28 | 0.131/28  0.139/25  0.131/28
x0 = 0 + u0, bad value 1000.0; plus a noise feature          : 0.132/28  0.140/25  0.132/27 | 0.132/28  0.140/25  0.132/27
x0 = 0 + u0, bad value 1000.0; plus a feature the target uses: 0.190/60  0.205/51  0.204/57 | 0.190/60  0.205/51  0.204/57
x0 = 5 + u0, bad value 1000.0; one feature                   : 0.131/28  0.139/25  0.131/28 | 0.131/28  0.139/25  0.131/28
x0 = 5 + u0, bad value 1000.0; plus a noise feature          : 0.132/28  0.140/25  0.132/27 | 0.132/28  0.140/25  0.132/27
x0 = 5 + u0, bad value 1000.0; plus a feature the target uses: 0.190/60  0.205/51  0.204/57 | 0.190/60  0.205/51  0.204/57
x0 = 5 + u0, bad value 100.0; one feature                   : 0.131/28  0.137/25  0.130/28 | 0.131/28  0.137/25  0.130/28
x0 = 5 + u0, bad value 100.0; plus a noise feature          : 0.131/28  0.139/25  0.132/27 | 0.131/28  0.139/25  0.132/27
x0 = 5 + u0, bad value 100.0; plus a feature the target uses: 0.187/60  0.201/51  0.199/57 | 0.187/60  0.201/51  0.199/57
x0 = 5 + u0, bad value 9999.0; one feature                   : 0.131/28  0.139/25  0.131/28 | 0.131/28  0.139/25  0.131/28
x0 = 5 + u0, bad value 9999.0; plus a noise feature          : 0.132/28  0.140/25  0.132/27 | 0.132/28  0.140/25  0.132/27
x0 = 5 + u0, bad value 9999.0; plus a feature the target uses: 0.190/60  0.205/51  0.204/57 | 0.190/60  0.205/51  0.204/57
```

### `lead_ens_bkr.py`

For [ENS-01](#ens-01), [BKR-01](#bkr-01).

```python
"""Lead checks of ENS-01 and BKR-01, own designs.
ENS-01: half_space_trees at its defaults on three features with a level, x_j = 100 + u_j (a price-like
        level, spread 1). One row among the first 250 holds 0 in one feature (a missing value stored as 0);
        later 1% of rows sit 6 sd above the level in that feature. Rank AUC of the score over the rows after
        the first 500, mean of 5 streams; against the same stream without the 0.
BKR-01: krls at its defaults on two persistent features (AR(1), coefficient phi, stationary sd 1),
        target tanh(2 x0) * x1 + 0.1 noise, 10,000 rows; tail RMSE of the last 2,500, default against an
        explicit gamma = 1/2, 4 streams."""
import sys, warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
def auc(s, pos):
    ok = np.isfinite(s); s = s[ok]; pos = pos[ok]
    r = s.argsort().argsort() + 1.0; n1 = pos.sum(); n0 = len(s) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
which = sys.argv[1] if len(sys.argv) > 1 else "both"
if which in ("both", "hst"):
    n = 6000
    for bad in (None, 0.0, 95.0, 80.0):
        a = []
        for s in range(5):
            rng = np.random.default_rng(40 + s)
            X = 100.0 + rng.standard_normal((n, 3))
            pos = np.zeros(n, bool); pos[500:] = rng.random(n - 500) < 0.01
            X[pos, 0] += 6.0
            if bad is not None: X[60, 0] = bad
            df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2]})
            sc = rp.ModelBank([rp.spec.half_space_trees("m", features=["x0", "x1", "x2"])]).fit_predict(df).unnest("m")["score"].to_numpy().astype(float)
            a.append(auc(sc[500:], pos[500:]))
        print(f"half_space_trees, defaults, one early value of {bad} in x0 (level 100, spread 1): AUC of the score, mean of 5 streams {np.mean(a):.3f} (lowest {min(a):.3f})", flush=True)
if which in ("both", "krls"):
    n = 10000
    for phi in (0.0, 0.95, 0.995):
        d = []; g = []
        for s in range(4):
            rng = np.random.default_rng(60 + s)
            e = rng.standard_normal((n, 2)) * np.sqrt(1 - phi * phi); X = np.empty((n, 2)); X[0] = rng.standard_normal(2)
            for i in range(1, n): X[i] = phi * X[i - 1] + e[i]
            y = np.tanh(2 * X[:, 0]) * X[:, 1] + 0.1 * rng.standard_normal(n)
            df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "y": y})
            for kw, acc in (({}, d), ({"gamma": 0.5}, g)):
                o = rp.ModelBank([rp.spec.krls("m", targets=["y"], features=["x0", "x1"], half_life=float("inf"), **kw)]).fit_predict(df).unnest("m")
                r = o["resid_y"].to_numpy().astype(float)[-2500:]; acc.append(np.sqrt(np.nanmean(r ** 2)))
        print(f"krls, AR(1) features phi={phi}: tail RMSE, defaults " + " ".join(f"{v:.3f}" for v in d) + " | gamma=0.5 " + " ".join(f"{v:.3f}" for v in g), flush=True)
```

Under the build at `2e0494b`:

```text
half_space_trees, defaults, one early value of None in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.931 (lowest 0.836)
half_space_trees, defaults, one early value of 0.0 in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.582 (lowest 0.492)
half_space_trees, defaults, one early value of 95.0 in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.867 (lowest 0.775)
half_space_trees, defaults, one early value of 80.0 in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.817 (lowest 0.756)
krls, AR(1) features phi=0.0: tail RMSE, defaults 0.113 0.119 0.116 0.115 | gamma=0.5 0.115 0.122 0.113 0.117
krls, AR(1) features phi=0.95: tail RMSE, defaults 0.184 0.176 0.199 0.148 | gamma=0.5 0.136 0.116 0.113 0.107
krls, AR(1) features phi=0.995: tail RMSE, defaults 0.624 0.651 0.692 0.363 | gamma=0.5 0.118 0.124 0.109 0.108
```

Under the build at `2e11f39`:

```text
half_space_trees, defaults, one early value of None in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.518 (lowest 0.489)
half_space_trees, defaults, one early value of 0.0 in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.518 (lowest 0.489)
half_space_trees, defaults, one early value of 95.0 in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.518 (lowest 0.489)
half_space_trees, defaults, one early value of 80.0 in x0 (level 100, spread 1): AUC of the score, mean of 5 streams 0.518 (lowest 0.489)
krls, AR(1) features phi=0.0: tail RMSE, defaults 0.115 0.122 0.113 0.117 | gamma=0.5 0.115 0.122 0.113 0.117
krls, AR(1) features phi=0.95: tail RMSE, defaults 0.136 0.116 0.113 0.107 | gamma=0.5 0.136 0.116 0.113 0.107
krls, AR(1) features phi=0.995: tail RMSE, defaults 0.118 0.124 0.109 0.108 | gamma=0.5 0.118 0.124 0.109 0.108
```

### `lead_states.py`

For [PIN-01](#pin-01), [LRV-02](#lrv-02).

```python
"""Lead check of PIN-01 and of LRV-02 (= CLK-01 = PIN-02), own design.
  each earlier build:  python lead_states.py save <tag>      newest build:  python lead_states.py load <tag>...
A: default ewridge and default huber with a group column, one feature of scale 1e-3 (where an absolute
   ridge of 1e-6 shrinks and a relative one does not). 500 rows of group "a" are fitted and the bank
   saved; the continuation holds 300 more rows of "a" and 300 rows of a new group "b".
B: rls and ewridge under a horizon (horizon_rows=3 or embargo on the clock) with one diagnostic on."""
import sys, pickle, warnings, numpy as np, polars as pl
from rheon import polars as rp
rng = np.random.default_rng(424242)
def frame(g, n, t0):
    x = 1e-3 * rng.standard_normal(n)
    return pl.DataFrame({"g": [g] * n, "t": np.arange(t0, t0 + n, dtype=float), "x": x, "y": 2000.0 * x + rng.standard_normal(n)})
first = frame("a", 500, 0)
cont = pl.concat([frame("a", 300, 500), frame("b", 300, 0)])
A = {"ewridge, defaults": lambda: rp.spec.ewridge("m", targets=["y"], features=["x"], group="g", clock="t", half_life=200.0, gap_cap=10.0),
     "huber, defaults": lambda: rp.spec.huber("m", targets=["y"], features=["x"], group="g", clock="t", half_life=200.0, gap_cap=10.0)}
B = {"rls, horizon_rows=3, emit_robust_se": lambda: rp.spec.rls("m", targets=["y"], features=["x"], group="g", clock="t", half_life=200.0, gap_cap=10.0, horizon_rows=3, emit_robust_se=True),
     "ewridge, embargo=3.0 on the clock, emit_breaks": lambda: rp.spec.ewridge("m", targets=["y"], features=["x"], group="g", clock="t", half_life=200.0, gap_cap=10.0, embargo=3.0, emit_breaks=True),
     "rls, emit_robust_se, no horizon": lambda: rp.spec.rls("m", targets=["y"], features=["x"], group="g", clock="t", half_life=200.0, gap_cap=10.0, emit_robust_se=True)}
def tail(out, g):
    u = out.unnest("m").filter(pl.col("g") == g) if "g" in out.columns else out.unnest("m")
    return np.array(u["pred_y"].to_list(), float)
def run_cont(bank):
    out = bank.fit_predict(cont)
    if "g" not in out.columns: out = out.with_columns(cont["g"])
    return tail(out, "a"), tail(out, "b")
mode = sys.argv[1]
if mode == "save":
    store = {}
    for nm, mk in {**A, **B}.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bank = rp.ModelBank([mk()]); bank.fit_predict(first); blob = bank.save_bytes()
                store[nm] = (blob, run_cont(bank))
        except Exception as ex:
            print(nm, "not built:", str(ex)[:160])
    pickle.dump(store, open(f"lead_states_{sys.argv[2]}.pkl", "wb")); print("saved", len(store))
else:
    scratch = {}
    for nm, mk in {**A, **B}.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bank = rp.ModelBank([mk()]); bank.fit_predict(first); scratch[nm] = run_cont(bank)
    def d(p, q):
        both = np.isfinite(p) & np.isfinite(q)
        nul = int((np.isfinite(p) != np.isfinite(q)).sum())
        m = float(np.max(np.abs(p[both] - q[both]))) if both.any() else float("nan")
        return f"largest difference {m:.3g}" + (f", {nul} rows served by one and withheld by the other" if nul else "")
    for tag in sys.argv[2:]:
        store = pickle.load(open(f"lead_states_{tag}.pkl", "rb")); print(f"== states written by the build at {tag}")
        for nm, (blob, (wa, wb)) in store.items():
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    la, lb = run_cont(rp.ModelBank.load_bytes(blob))
                sa, sb = scratch[nm]
                print(f"  {nm}: loads, {len(w)} notices. Group met before the save, against the writer's own continuation: {d(la, wa)}. New group, against the writer: {d(lb, wb)}; against the newest build from scratch: {d(lb, sb)}")
            except Exception as ex:
                print(f"  {nm}: REFUSED: {str(ex)[:260]}")
```

Run as `lead_states.py save <commit>` under the builds at `47f0246`, `52bab89` and `2e11f39`, then as `lead_states.py load 47f0246 52bab89 2e11f39` under the build at `2e0494b`, which printed:

```text
== states written by the build at 47f0246
  ewridge, defaults: loads, 2 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 3.62, 3 rows served by one and withheld by the other
  huber, defaults: loads, 1 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 3.46
  rls, horizon_rows=3, emit_robust_se: loads, 1 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 0
  ewridge, embargo=3.0 on the clock, emit_breaks: loads, 3 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 2.53, 3 rows served by one and withheld by the other
  rls, emit_robust_se, no horizon: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 0
== states written by the build at 52bab89
  ewridge, defaults: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 3.62, 3 rows served by one and withheld by the other; against the newest build from scratch: largest difference 0
  huber, defaults: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 3.46; against the newest build from scratch: largest difference 0
  rls, horizon_rows=3, emit_robust_se: REFUSED: state file: spec "m" group "a": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load 
  ewridge, embargo=3.0 on the clock, emit_breaks: REFUSED: state file: spec "m" group "a": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load 
  rls, emit_robust_se, no horizon: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 0
== states written by the build at 2e11f39
  ewridge, defaults: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 3.62, 3 rows served by one and withheld by the other; against the newest build from scratch: largest difference 0
  huber, defaults: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 3.46; against the newest build from scratch: largest difference 0
  rls, horizon_rows=3, emit_robust_se: REFUSED: state file: spec "m" group "a": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load 
  ewridge, embargo=3.0 on the clock, emit_breaks: REFUSED: state file: spec "m" group "a": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load 
  rls, emit_robust_se, no horizon: loads, 0 notices. Group met before the save, against the writer's own continuation: largest difference 0. New group, against the writer: largest difference 0; against the newest build from scratch: largest difference 0
```

### `lead_fixes.py`

For [EWR-01](REVIEW-2026-12-11.md#ewr-01), [EWR-02](REVIEW-2026-12-11.md#ewr-02), [TS-01](REVIEW-2026-12-11.md#ts-01).

```python
"""Lead checks of three fixes, own designs.
EWR-01: default ewridge, 12 features, half_life=40 on a unit clock, noise sd 1, 300 streams of 400 rows.
        Root mean square of (pred - truth) on the first 5 rows each stream serves, and on rows 300 to 399.
EWR-02: default ewridge, one feature of scale s, true slope 1/s (so the signal has sd 1): share of the true
        slope in the fitted one on the last row of 3,000.
TS-01:  kalman(coef_half_life=100) against rls(half_life=100) on the same clock: 1,500 dense rows, one gap of
        300 (three half-lives; gap_cap 1e9), then 300 rows on which the slope is 2 where it was 1.
        Share of the step the slope has recovered 10 and 30 rows after the gap; mean of 20 streams."""
import warnings, numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
INF = float("inf")
# EWR-01
k, n, S = 12, 400, 300
rng = np.random.default_rng(11); N = n * S
X = rng.standard_normal((N, k)); b = rng.standard_normal(k) * 0.3
truth = X @ b; y = truth + rng.standard_normal(N)
cols = {"g": np.repeat(np.arange(S), n), "t": np.tile(np.arange(n, dtype=float), S), "y": y}
for j in range(k): cols[f"x{j}"] = X[:, j]
u = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=[f"x{j}" for j in range(k)], group="g", clock="t", half_life=40.0, gap_cap=10.0)], threads=2).fit_predict(pl.DataFrame(cols)).unnest("m")
pred = u["pred_y"].to_numpy().astype(float).reshape(S, n); tr = truth.reshape(S, n)
first = []; rows = []
for s in range(S):
    idx = np.where(np.isfinite(pred[s]))[0][:5]; rows.append(idx[0] if len(idx) else -1)
    first.extend((pred[s, idx] - tr[s, idx]).tolist())
late = pred[:, 300:] - tr[:, 300:]
print(f"EWR-01: first served row, median {int(np.median(rows))}; error of the first 5 served rows a stream, in noise sds: rms {np.sqrt(np.mean(np.square(first))):.3f}, largest {np.max(np.abs(first)):.2f}; rows 300 to 399: rms {np.sqrt(np.nanmean(late ** 2)):.3f}")
# EWR-02
line = []
for s in (1.0, 1e-2, 1e-3, 1e-4, 1e-6):
    rng = np.random.default_rng(12); m = 3000
    x = s * rng.standard_normal(m); yy = x / s + rng.standard_normal(m)
    o = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=500.0)]).fit_predict(pl.DataFrame({"x": x, "y": yy})).unnest("m")
    c = o["coef"].to_list()[-1]
    line.append(f"scale {s:g}: {c[-1] * s:.4f}")
print("EWR-02: share of the true slope kept, " + "; ".join(line))
# TS-01
h = 100.0; acc = {"k": [], "r": []}
for s in range(20):
    rng = np.random.default_rng(500 + s)
    n1, n2 = 1500, 300
    t = np.concatenate([np.arange(n1, dtype=float), n1 - 1 + 300.0 + np.arange(1, n2 + 1, dtype=float)])
    x = rng.standard_normal(n1 + n2); beta = np.where(np.arange(n1 + n2) < n1, 1.0, 2.0)
    yy = beta * x + rng.standard_normal(n1 + n2)
    df = pl.DataFrame({"t": t, "x": x, "y": yy})
    base = dict(targets=["y"], features=["x"], clock="t", gap_cap=1e9, coef_every=0.0)
    out = rp.ModelBank([rp.spec.kalman("k", coef_half_life=h, half_life=INF, **base), rp.spec.rls("r", half_life=h, **base)], threads=1).fit_predict(df)
    for nm in acc:
        c = np.array([v[-1] if v is not None else np.nan for v in out.unnest(nm)["coef"].to_list()], float)
        acc[nm].append((c[n1 + 9] - c[n1 - 1], c[n1 + 29] - c[n1 - 1]))
mk = np.mean(acc["k"], 0); mr = np.mean(acc["r"], 0)
print(f"TS-01: share of the step recovered 10 and 30 rows after a gap of three half-lives: kalman {mk[0]:.3f}, {mk[1]:.3f}; rls {mr[0]:.3f}, {mr[1]:.3f}")
```

Under the build at `2e0494b`:

```text
EWR-01: first served row, median 28; error of the first 5 served rows a stream, in noise sds: rms 0.876, largest 3.46; rows 300 to 399: rms 0.347
EWR-02: share of the true slope kept, scale 1: 1.0184; scale 0.01: 1.0184; scale 0.001: 1.0184; scale 0.0001: 1.0184; scale 1e-06: 1.0184
TS-01: share of the step recovered 10 and 30 rows after a gap of three half-lives: kalman 0.401, 0.654; rls 0.401, 0.654
```

Under the build at `2e11f39`:

```text
EWR-01: first served row, median 15; error of the first 5 served rows a stream, in noise sds: rms 2.371, largest 18.52; rows 300 to 399: rms 0.347
EWR-02: share of the true slope kept, scale 1: 1.0184; scale 0.01: 1.0079; scale 0.001: 0.4967; scale 0.0001: 0.0096; scale 1e-06: 0.0000
TS-01: share of the step recovered 10 and 30 rows after a gap of three half-lives: kalman 1.036, 0.984; rls 0.401, 0.654
```
