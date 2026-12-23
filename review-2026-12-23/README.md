<!-- kind: record -->
# Review of 2026-12-23: the latest state

*Scope:* `main` at `bf97942` (2026-12-23), reviewed whole and not as a change. Three questions were put to every part of it: is it right in theory and as implemented, is it fast and bounded, and have the decisions, defaults and designs made along the way built up into outputs that are wrong, withheld or misleading. The released 2.2.0 (tag `v2.2.0`, 2026-12-17) was built beside it, so that each leading finding says whether it is in a release.

*Status:* As the reviewers wrote it on 2026-12-23. The findings have not been put to the owner, and nothing in it has been acted on. No code is changed on this branch.

*Where this sits:* Since 2026-12-22 the repository keeps reviews out of `docs/records`, and a test refuses a `REVIEW-*` file there. This review is therefore a folder of its own at the top of its branch, `review-2026-12-23/`, cut from `bf97942` and not meant for merging. The earlier review and its four updates are on the branch `docs/review-2026-12-11`, under `docs/records/`.

## What was asked and what was done

On 2026-12-23 the owner asked for a deep review of the latest state of the project, focused on the correctness of theory and implementation, on performance, and on whether architecture or user decisions have built up over time to produce adverse results or inaccurate outputs, with the results posted to a branch.

**What the latest state is.** `main` stood at `bf97942`, 636 commits after the commit the last update of the earlier review ran (`2e0494b`, 2026-12-13): 2,950 files changed, 316,400 lines added and 274,208 removed, 58,890 of the added lines in the core's source. Version 2.2.0 was released on the way (2026-12-17) and `main` still carries that version number, with state schema 76 where the release writes 75. There are 66 model kinds, against 22 at 2.0.0 (2026-11-20), 47 at 2.1.0 and 49 at 2.2.0: seventeen kinds arrived in the six days after the release. The whole history is 5,867 commits from 2026-08-30.

**How it was reviewed.**

1. **Two builds, offline.** `main` at `bf97942` and the tag `v2.2.0` were built with the `dev-wheel` profile beside the four builds of the earlier rounds (2026-12-11, two of 2026-12-12 and 2026-12-13). Their lock files differ from the earlier builds' only in the workspace's own crates, so both builds ran offline and no package was fetched. Releases before 2.2.0 were not built, because their lock files name packages that are not on the build machine.
2. **Twenty-four areas, each read and run.** Ten cut across the models (the standing decisions, the defaults and their history, the same streams through every build, the tests, the architecture, the rules of the contract on every kind, saved states, the Python layer, speed across builds, and the path a row takes). Fourteen took the models by family. Each area answered the three questions for its ground: it read the code and its history (the log, the changelog, the plan, the design records), ran the built library at its defaults on realistic streams and then at the boundaries, compared against an independent reference wherever one exists (a closed form, an exact refit in numpy, statsmodels, scikit-learn, arch, hmmlearn and others already on the machine), and sized each error against the statistic's own standard error, which is the yardstick the repository's rules file sets for output-moving changes: under about 1e-3 of a standard error is cosmetic, more than about 0.1, or a categorical failure, is a correctness matter. Each area also ran again the earlier findings in its ground.
3. **A second, independent run of the fifty leading findings.** Four further reviewers, who had not written any of them, each took a dozen of the findings that matter most and tested the claim with scripts of their own, on their own streams and seeds, under the newest build and the 2.2.0 build. All fifty reproduced. Four came out smaller than filed and one larger, and several sizes, thresholds and "since" lines were corrected. See [VERIFICATION.md](VERIFICATION.md).
4. **The lead's own checks.** Before anything went in this record the lead ran thirteen of the findings counted High with three scripts of its own, written without the reviewers' scripts, under the newest build and the 2.2.0 build. All thirteen hold. The scripts and what they printed are in [VERIFICATION.md](VERIFICATION.md#the-leads-checks).

## How to read this record

- **Four files.** This one holds the summary and the tables. [CROSS-CUTTING.md](CROSS-CUTTING.md) holds the ten areas that cut across the models, and [MODELS.md](MODELS.md) the fourteen model families: for each area what it read and ran, how the area got to where it is, its findings, the earlier findings it ran again, what it checked and found sound, and the leads it could not confirm. [VERIFICATION.md](VERIFICATION.md) holds the second run and the lead's checks. The split is for size only.
- **A finding** states its kind (theory, implementation, performance, or a decision that built up), its severity, where it is in the code, what happens, the evidence, how it got here, since when, a better answer, and how it was checked. **High** is a default or an ordinary configuration that silently gives a materially wrong or misleading output on realistic data, or breaks one of the repository's hard rules. **Medium** is wrong under a plausible setting or a realistic edge, a diagnostic that misstates its own uncertainty, or a cost several times what the method needs. **Low** is small, rare or a mismatch in the documentation.
- **"The lead's note"** under a finding is the lead's: whether the same defect was filed by another area, what the second run and the lead's own run found, and any change to the severity or the sizes as filed. Where the note and the entry differ, the note is the later word. The severity in the tables of this file is the one counted after those notes.
- **Ids.** DEC, DFL, OUT, TST, ARC, RUL, STA, API, SPD and HOT are the cross-cutting areas; SLV, ROB, FLT, GLX, CLS, GRA, FRS, GAR, HFQ, MOM, ARM, CHG, INF and SKT the model families. Ids of other shapes (EWR-01, KISH-03, GATE-01 and so on) are findings of the earlier review and its updates, on the branch `docs/review-2026-12-11`.
- **Builds.** "The newest build" is `bf97942`. "The 2.2.0 build" is the tag `v2.2.0`. "The build of 2026-12-13" is `2e0494b`, "the build of 2026-12-11" is `47f0246`, and the two of 2026-12-12 are `52bab89` and `2e11f39`. In a file name, `b1` to `b6` are those builds in the order 2026-12-11, the two of 2026-12-12, 2026-12-13, the newest and 2.2.0. The 2.2.0 build was finished partway through the review, so several of the areas written first say it "was not available"; the second run and the lead's checks ran the leading findings under it, and the lead's notes carry what they found.
- **Paths and line numbers** are those of the repository at `bf97942`. "Plan entry 753" is entry 753 of the repository's plan.
- **Working files.** Script and output names such as `s13_rls_level.py` or `units_rls.b4.out` are the review's working files, which are not in the repository. Each entry states the stream, the settings and the reference it used, so that the run can be repeated without them. The lead's three scripts are printed in full.
- **"I"** in an area's section is that area's reviewer.

## Summary

123 findings: 29 High, 63 Medium and 31 Low. The areas filed 162 between them; 39 are the same defect met from another side by a second or third area working apart, and are counted once ([Filed more than once](#filed-more-than-once)).

| Severity | Findings | In 2.2.0 | After 2.2.0 | Not dated |
|---|---|---|---|---|
| High | 29 | 21 | 8 | 0 |
| Medium | 63 | 45 | 2 | 16 |
| Low | 31 | 4 | 5 | 22 |
| All | 123 | 70 | 15 | 38 |

"In 2.2.0" means the same output was produced by the 2.2.0 build, or by a build older than it. "After 2.2.0" means the defect is on `main` and in no release: either a model added since the release or a change to an older one.

**The contract holds.** Under the newest build all 66 kinds pass, to the bit, chunk invariance, no look-ahead, weight 0, the `weight_sum` recursion, group independence, capped gaps, sessions, `embargo` and `label_clock`, and stamps that step back or tie. A bank saved and loaded by the same build continues exactly in 539 of 542 cases. `ewridge` at its defaults equals the closed form to 4e-11 of a standard error, 600 docstring defaults match their signatures, and the steady cost of a row is level across the six builds. Most of the earlier review's High findings are fixed ([The earlier findings at `bf97942`](#the-earlier-findings-at-bf97942)). The findings below are almost all in what sits on top of that contract: defaults, starts and gates.

### What most affects whether the outputs are right

Each line gives the finding, how far it was checked (every one by its area and by the second run; "lead" where the lead's own script ran it too), and the size. The entries have the streams and the references.

**Wrong numbers served with no sign, in the released 2.2.0.**

- **`rls` at its default prior fits nothing on features in small units** ([SLV-01](MODELS.md#slv-01); lead). The default `delta = 1` is in the features' raw squared units. With features at a unit of 0.001 the fit's error is 1.87 times the best achievable, which is the error of no fit at all, on every row and without decay for the whole stream; `ewridge` on the same rows is at 1.000. Identical in the newest build, 2.2.0 and the build of 2026-12-13, and by the docstring in every release since 1.0.0.
- **`holt` with its default trend runs away on a clock with uneven steps** ([FLT-01](MODELS.md#flt-01); lead). On Poisson arrival times a constant level plus noise is predicted with a root mean square error of 3.1 to 10.2 against 1.005 without the trend; with the same stamps rounded to 0.01 it is 1.03 to 1.05. The slope weighs each `change in level / step` at the row's weight whatever the step. Every build; by the history since 2026-09-15.
- **`sgd(loss="logistic")` on rare events predicts three times the true rate** ([GRA-01](MODELS.md#gra-01); lead). On 1% events under a half-life of 500 it predicts a mean rate of 3.3%, every row served, where `glm` on the same rows predicts 1.0% to 1.2%. The default step is matched to the half-life under the squared loss only. Under the sign-valued losses (`quantile`, `epsilon_insensitive`) the step is an absolute amount of the target, so the fit is 18 to 260 noise standard deviations off on a target in units of 1e-4 and learns nothing on one in units of 100 ([GRA-02](MODELS.md#gra-02)). The equivariance tests scale the step with the target, so they cannot see it ([TST-01](CROSS-CUTTING.md#tst-01)).
- **`lasso` serves coefficients that are not the lasso solution on correlated features with slopes of opposite sign** ([SLV-02](MODELS.md#slv-02)). Every path point but the first restarts from its neighbour at each solve and the default 100 sweeps do not reach the solution: 0.2 to 0.9 of a standard error on an ordinary dense design, several on a spread-type signal. With slopes of one sign, or few of them nonzero, the fit agrees with the reference to 0.1 of a standard error.
- **A default `quantile` serves the conditional mean on a group's first rows** ([ROB-02](MODELS.md#rob-02); lead). Its first fit is a least-squares fit, and the one refit that repairs it runs at row 500. Over rows 80 to 399 a 0.99 line is breached on 2.4% to 6.6% of rows at half-lives of 50 to 500, against 1.0% asked, in every build run. Without decay the area measured 9.0% over rows 80 to 159, where the exact quantile fit of the same rows is breached on 3.7%.
- **`giacomini_white(horizon=h)` cannot reject on a short sample** ([INF-01](MODELS.md#inf-01)). Its long-run variance is taken about zero and the default is `lags = 2h`, so the statistic is bounded near `n / (lags + 1)`: at 250 rows and a horizon of 20 it rejected in 0 of 500 runs, at a loss gap that `diebold_mariano` on the same streams detects in 98% of them. This is the repair of an earlier finding of this review (PY-01).
- **`hmm` regimes at chance** ([CHG-01](MODELS.md#chg-01), [CHG-02](MODELS.md#chg-02)). Regimes that differ in spread and not in mean are labelled at 0.52 to 0.54 accuracy where an independent fit of the same rows reaches 0.97; a feature that carries no regime and has three times the spread of the one that does has the same effect. The seeding is a k-means partition in raw units.
- **`ewm_profile(stat="quantile")` of a level far from zero collapses to two values** ([SKT-02](MODELS.md#skt-02)), because its buckets are anchored at zero. **`pca` writes a second component that does not exist** on 8% to 32% of rows of a panel with t(4) or t(5) tails under a decay, against a stated 1% ([MOM-01](MODELS.md#mom-01)). **`ew_class` gives a declared class a probability of exactly 0** until its first row, and is confident to tens of nats in a group's first 50 to 200 rows ([CLS-02](MODELS.md#cls-02)).

**Whole streams withheld, in the released 2.2.0.** In each case the library could have served a good forecast on the rows it withholds, and the reason it reports is `not_identified` or `not_converged`.

- **`garch` never serves a series with no ARCH effect, and serves a true GARCH(1,1) from row 2,048 or 4,096** ([GAR-02](MODELS.md#gar-02), [GAR-01](MODELS.md#gar-01); lead). On i.i.d. returns every row of 16,384 is withheld in three seeds of three; on a GARCH(1,1) the first 12% to 42% of the stream is withheld and the variance is then within 0.0002 to 0.0008 QLIKE of the truth. The start tests whether omega, alpha and the persistence are each identified, not whether the variance forecast is. A try is made only when the rows seen have doubled, so an effect that begins at row 20,000 is first served at row 32,768 ([GAR-03](MODELS.md#gar-03)). With sixteen targets in one spec, fifteen never start, because their start buffers share one state cap ([GAR-05](MODELS.md#gar-05)).
- **`dcc` never reports a correlation on a panel whose correlation is constant** ([GAR-04](MODELS.md#gar-04); lead): 16,256 of 16,384 rows `not_identified`, while the running sample correlation of the same rows is 0.47 to 0.48 against a truth of 0.5.
- **`sarima` withholds every row when the order is one too many** ([ARM-02](MODELS.md#arm-02); lead): white noise fitted as (1,0,1) and an AR(1) fitted as (2,0,1) are 100% withheld in three seeds of three; fitted as (1,0,0) the AR(1) is served from row 62 to 93. The documented way to give it a mean (a column of ones) never starts from an autoregressive coefficient of about 0.92 ([ARM-03](MODELS.md#arm-03)).
- **`gmm` never starts on regimes that persist** ([SKT-01](MODELS.md#skt-01); lead): with three well-separated clusters and a mean dwell of 50 or 400 rows, all 30,000 rows are null (`not_converged`), where `kmeans` on the same rows withholds its first 500.
- **Default `krls` withholds most of a stream of persistent features** ([GRA-04](MODELS.md#gra-04)): 41% to 96% at an autocorrelation of 0.999, and learns nothing meanwhile.

**Regressions on `main` since 2.2.0, in no release yet.**

- **A tail `quantile` under a half-life is breached two to four times as often as asked** ([ROB-01](MODELS.md#rob-01); lead). At the 0.99 level, over rows 5,000 on, the newest build is breached on 1.31%, 2.45% and 3.84% of rows at half-lives of 500, 100 and 50; 2.2.0 and the build of 2026-12-13 read 0.67%, 0.79% and 0.84%. It arrived with the rewrite of 2026-12-22 (plan entry 821).
- **`kalman`'s new default noise gate withholds every row of a fast filter** ([FLT-02](MODELS.md#flt-02); lead). With ten features and `coef_half_life=5` the newest build serves 0 of 8,000 rows (`above_max_error_inflation`); 2.2.0 serves 99.9% of them.
- **A Poisson `glm` with no refit serves nothing once counts are large**, which at the defaults is every group past the 1,280th of a panel ([GLX-01](MODELS.md#glx-01); lead). With a mean count of about 55 and a half-life of 200, groups 1,300 to 1,399 of a 1,400-group panel are served on 0% of rows in the newest build and 97.3% in 2.2.0.

**New models on `main`, in no release yet.**

- **`fm` runs away outside unit scale** ([GRA-05](MODELS.md#gra-05); lead): with features at a unit of 10 its error is 2.6e5 noise standard deviations, every row served; at a unit of 0.01 it learns nothing.
- **`multinomial` and `ordinal` withhold a whole row whenever the rarest class is not placed** ([CLS-01](MODELS.md#cls-01)), so a rare class under a half-life nulls most of a stream, and a class that stops arriving nulls it for good.
- **`sgt_regressor` and `sgt_classifier` read the weight sum as a row count, and the regressor's default `gamma = 1` is in the target's squared unit** ([FRS-01](MODELS.md#frs-01), [FRS-02](MODELS.md#frs-02)): a constant weight of 0.01 freezes the prediction at its start, and a target in small units never splits.
- **`dynamic_factor` loses a strong persistent factor** ([ARM-01](MODELS.md#arm-01)): loadings collapse and the one-step error is 1.1 to 4.2 times the reachable one.

### What built up

The third question was whether decisions made one at a time have summed to something none of them intended. Three patterns account for most of the findings above.

**1. Starts and gates that test the parameters, not the output.** The rule of 2026-11-22, "no row counts as solutions to early-data problems", replaced fixed counts by tests, and names `garch`'s start as the pattern. The tests that replaced the counts ask whether the parameters are identified (a likelihood ratio against the null model, standard errors inside a share of the domain). That is a different question from whether the forecast is good, and where the null model is true or nearly true the answer is never. `garch`, `dcc`, `sarima`, `gmm`, `pca`, `krls`, `multinomial`, `ordinal` and `kalman`'s new gate all withhold streams whose forecasts would be good ([DEC-01](CROSS-CUTTING.md#dec-01), [GAR-01](MODELS.md#gar-01) to [GAR-05](MODELS.md#gar-05), [ARM-02](MODELS.md#arm-02), [ARM-03](MODELS.md#arm-03), [SKT-01](MODELS.md#skt-01), [GRA-04](MODELS.md#gra-04), [CLS-01](MODELS.md#cls-01), [FLT-02](MODELS.md#flt-02), [MOM-04](MODELS.md#mom-04)). The stricter cuts of `garch`'s start were themselves a repair for the recursion recovering slowly from a short start, so a weakness after the start was paid for with a longer wait before it. Meanwhile the one gate that asks the right question, the expected error of the prediction itself (`max_error_inflation`), was built for `ewridge` and `ar` and reached `rls` and `kalman` only in the newest build; `huber`, `quantile`, `expectile`, `lasso` and `sgd` still open at one row per unknown and serve first rows 1.4 to 3.8 noise standard deviations off ([DEC-02](CROSS-CUTTING.md#dec-02)). One family withholds forecasts that are good while another serves fits that are not, in the same bank.

**2. Repairs made model by model, so the siblings were missed.** The rule that a default holds no constant in the data's units reached `ewridge`, `huber` and `quantile`. It did not reach `rls` ([SLV-01](MODELS.md#slv-01)), `krls`, `ew_class`'s `precision_prior` ([CLS-03](MODELS.md#cls-03)), `lasso`'s penalties ([SLV-03](MODELS.md#slv-03)), `pa`'s `c` ([GRA-06](MODELS.md#gra-06)), `sgd`'s sign losses and AdaGrad ([GRA-02](MODELS.md#gra-02), [GRA-03](MODELS.md#gra-03)), the seeding of `hmm` ([CHG-02](MODELS.md#chg-02)), `ewm_profile` and `ddsketch` ([SKT-02](MODELS.md#skt-02), [SKT-04](MODELS.md#skt-04)), or the cuts of the Mondrian forests ([FRS-08](MODELS.md#frs-08)); `ridge` itself is measured in three different units across the builders that take it ([API-02](CROSS-CUTTING.md#api-02)). The rule that a weight is relative reached the linear and gradient models; inside the tree and rule leaf models, the gradient trees, the Mondrian forests, `hmm` and the seasonal `holt` a constant factor on every weight still changes the fit, by a factor of two to five in the error ([FRS-01](MODELS.md#frs-01), [FRS-05](MODELS.md#frs-05), [FRS-06](MODELS.md#frs-06), [CHG-04](MODELS.md#chg-04), [FLT-04](MODELS.md#flt-04)). The models added since late November were built to match a reference package row for row, and took that package's constants with the algorithm (`fm`, `sgt_regressor`, `tobit`'s limit of 0). Both rules are held by tables of names kept by hand, which stopped following the registry: the equivariance tables still list the ten kinds of October and the weight-scale test keeps a ledger of twelve kinds that are allowed to move, and every unit failure the architecture area found is in a kind outside the first table or inside the second ([ARC-05](CROSS-CUTTING.md#arc-05), [TST-01](CROSS-CUTTING.md#tst-01)).

**3. Fix over fix.** Several of the defects above are in the code that answered an earlier finding, six of them findings of this review: the `quantile` rewrite brought [ROB-01](MODELS.md#rob-01); the repair of the comparison tests' lags (PY-01) brought [INF-01](MODELS.md#inf-01); the half-life-matched step of `sgd` (GLM-03) brought [GRA-01](MODELS.md#gra-01); the scale freeze of `krls` (BKR-01) brought [GRA-04](MODELS.md#gra-04) and [GRA-07](MODELS.md#gra-07); the repair of the Gaussian start under heavy tails (VOL-02) doubled `garch`'s wait on Student t shocks ([GAR-06](MODELS.md#gar-06)); the repair of `kalman`'s forgetting of correlated features (KAL-01) costs a full eigendecomposition on every row while a direction sits at the prior ([FLT-03](MODELS.md#flt-03)); the deflated `se_coef` (RDG-03) now under-reads under unequal weights where it over-read before ([SLV-08](MODELS.md#slv-08)); and `glm`'s restart rule (plan entry 870) brought [GLX-01](MODELS.md#glx-01). The earlier findings themselves are fixed or fixed in part, so each fix did what it was written to do. What was missing each time is a run of the fix beside the neighbouring inputs.

**What lets these through.** Four standing arrangements, none wrong in itself:

- **The oracle ledger holds each number to what the code last produced.** It records 551 raises, 256 of them in December, with a median raise of 17% and 74 of more than double; it has no bound in the statistic's own units. Goldens were re-pinned in 64 December commits. When an independent oracle disagreed with `quantile` by 6 standard errors, the test's oracle was changed to a copy of the code's own estimator ([TST-02](CROSS-CUTTING.md#tst-02), [TST-03](CROSS-CUTTING.md#tst-03)).
- **A new kind is admitted when it agrees with its reference implementation on that implementation's kind of data.** Nothing then asks it the questions the older kinds were made to answer (units, weights, short groups). `fm` is exempt from the convergence registry on the ground that it matches its reference row for row ([GRA-05](MODELS.md#gra-05)).
- **The pace.** 1,518 commits from 1.0.0 to 2.0.0, 1,749 in the two weeks to 2.1.0, 961 to 2.2.0 and 441 in the six days since; 40 of the 126 changelog entries since 2026-12-13 declare moved default outputs. The rule that a released state always loads has 97 recorded exceptions, 17 of them from the five days after 2.2.0, and a 2.2.0 state loaded by the newest build continues away from 2.2.0's own run by more than the continuation record's bounds for `pa`, `krls` and `quantile` ([STA-06](CROSS-CUTTING.md#sta-06)). A bank under `label_clock` and a clock window writes states the same build refuses to load, 141 of 300 saves on an ordinary stream, in 2.2.0 too ([STA-02](CROSS-CUTTING.md#sta-02)).
- **Budgets that only tighten, in aggregate.** The instruction budgets were raised 241 times, 179 of them in December, each with a reason. Over the 48 budgets of 2.0.0 the sum is level (1.6% up), but the cheapest per-row paths are budgeted 19% to 34% above their 2.0.0 values (`bank_ewridge_k5` 19%, `ewridge_k5` 24%, `holt` 34%), through raises that each read as a few percent ([HOT-01](CROSS-CUTTING.md#hot-01), [DEC-09](CROSS-CUTTING.md#dec-09)).

### Performance

Steady per-row cost is level across the six builds for the main models, and `ewridge`, `rls` and `kalman` allocate nothing per row once settled. The costs found are in defaults and in first rows.

- **Defaults that factorize on every row.** `glm` costs 43 to 60 times `ewridge` at 100 features and `expectile` 21 times ([SPD-01](CROSS-CUTTING.md#spd-01)); `ew_cov(pca=...)` re-decomposes on every row, 1.4 ms at 100 columns against 30 microseconds when refreshed every 50 rows ([MOM-05](MODELS.md#mom-05)); `emit_breaks` costs about `k^2.4` a row, 1.2 ms at 100 features, where the documentation says `k^2` ([SPD-03](CROSS-CUTTING.md#spd-03)); under `half_life=inf` `ewridge` and `lasso` solve on every row, three to nine times the cost of the schedule every finite half-life gets ([SLV-06](MODELS.md#slv-06)).
- **A plain hard window on `ewridge`** solves on every row and keeps a full copy of the sums for each row: 231 microseconds a row and 170 MB for one group at 100 features ([SPD-02](CROSS-CUTTING.md#spd-02)).
- **First rows.** A group's first 200 rows cost two to three times a settled row ([HOT-02](CROSS-CUTTING.md#hot-02)), one row a group a call costs 2.3 to 4.7 times the same rows in one call ([HOT-03](CROSS-CUTTING.md#hot-03)), and in the newest build `kalman`'s first rows at 100 features cost 30 to 50 times what they did ten days earlier ([FLT-03](MODELS.md#flt-03)). A panel of many short groups therefore runs at about a quarter of the single-stream speed.
- **The bank's own work around a row** is three to five times the step of a cheap model, and by its budgets has grown by a fifth since 2.0.0 ([HOT-01](CROSS-CUTTING.md#hot-01)).
- **A `garch` series that never starts** costs 13 times a started one per row, and 200 to 400 times with `dist="t"` or `"skewt"` ([GAR-07](MODELS.md#gar-07)).
- **The 320 MiB refit budget** reserves 256 KiB for each group whatever its refit can use, so the groups of a panel past the 1,280th are served later, and which groups those are depends on their order of first appearance ([SPD-07](CROSS-CUTTING.md#spd-07)).

## All findings

Severity is as counted, after the lead's notes. "2.2.0" says whether the released build shows it: "yes", "no" (on `main` only), or "-" where the area did not date it. "Second run" is the independent run's verdict, and "lead" marks the thirteen the lead ran itself. The wording of each finding is its area's own title; where the second run corrected a size or a threshold, the lead's note under the entry has the correction.

**The models** ([MODELS.md](MODELS.md))

| Id | Severity | 2.2.0 | Finding | Second run |
|---|---|---|---|---|
| [SLV-01](MODELS.md#slv-01) | High | yes | `rls`'s default prior `delta = 1` is absolute in the raw units of the features and the target, so features in small units lose their slopes and a target or feature with a level is predicted many noise sds off, served and unwarned | confirmed; lead |
| [SLV-02](MODELS.md#slv-02) | High | yes | `lasso`'s descent restarts every path point but the first from its neighbour at each solve, so on correlated features the default 100 sweeps never reach the lasso solution and the served coefficients and predictions are several ... | confirmed, smaller |
| [SLV-03](MODELS.md#slv-03) | Medium | yes | `lasso` penalties are absolute in the target's unit, so the documentation's grid on a target in return units zeroes every slope at every penalty, selects the first penalty and reports nothing |  |
| [SLV-04](MODELS.md#slv-04) | Medium | yes | `rls` did not get the deflated `sigma` that `ewridge` got, so its `sigma`, `zscore` and `se_coef` run wide for the first few half-lives |  |
| [SLV-06](MODELS.md#slv-06) | Medium | yes | Under `half_life = inf` `ewridge` and `lasso` solve on every row by default, three to nine times the cost of the weight schedule that every finite half-life gets, for the same out-of-sample error; and the finite schedule itself ... |  |
| [SLV-08](MODELS.md#slv-08) | Medium | yes | Since `se_coef` moved to the deflated scale it under-reads under unequal weights through warm-up, to 0.4 to 0.8 of the coefficient's true spread, where it over-read before | confirmed |
| [SLV-07](MODELS.md#slv-07) | Low | yes | The default gate's promise of `sqrt(2)` is missed by 15% to 25% on persistent or skewed features |  |
| [ROB-01](MODELS.md#rob-01) | High | no | Under a half-life, a tail `quantile` is pulled toward the mean by its least-squares fallback rows: the 0.99 level is breached 2 to 4 times as often as asked, and about twice as often as the exact decayed fit | confirmed; lead |
| [ROB-02](MODELS.md#rob-02) | High | yes | A default `quantile` serves the conditional mean on its first rows and reaches its level only at the 500-row refit: in a group's first 500 rows the 0.99 line is breached 5% to 14% of the time | confirmed; lead |
| [ROB-03](MODELS.md#rob-03) | Low | - | One-pass `expectile` at a tail level under a short half-life sits toward the centre of the exact decayed fit: 0.3 of a standard error on average at 0.99 and a half-life of 100, worst row 2.4 |  |
| [ROB-04](MODELS.md#rob-04) | Low | no | A default `expectile` at 20 features warns on an ordinary stream that its refit "filled the room" although its predictions are as close to the exact fit as with sixteen times the room |  |
| [ROB-05](MODELS.md#rob-05) | Low | - | The documentation and the modules' own accounts describe the defaults of two rewrites ago |  |
| [FLT-01](MODELS.md#flt-01) | High | yes | `holt` with a trend runs away on a clock with uneven steps: the slope weighs `Δlevel/step` at the row's weight whatever the step | confirmed; lead |
| [FLT-02](MODELS.md#flt-02) | High | no | The default noise gate added to `kalman` after 2.2.0 withholds every row of a fast filter, and on drifting coefficients it withholds the accurate fit and serves the inaccurate one | confirmed; lead |
| [FLT-03](MODELS.md#flt-03) | Medium | yes | The eigen-direction cap that repaired the forgetting of correlated features runs a full eigendecomposition on every row while any direction sits at the prior, which for a collinear pair is for ever |  |
| [FLT-04](MODELS.md#flt-04) | Medium | yes | Under `start="known"` or `"heuristic"` (so under every seasonal or damped fit) `holt`'s predictions depend on the unit of the weights |  |
| [FLT-05](MODELS.md#flt-05) | Medium | - | `kalman`'s `se_coef` under `coef_half_life` is the error of a truth that drifts at exactly the chosen speed; when the half-life is too long it understates the coefficient error several-fold while every innovation diagnostic reads ... |  |
| [GLX-01](MODELS.md#glx-01) | High | no | A Poisson `glm` with no refit (`refit_rows=0`, or any group past `refit_budget`) under any finite half-life starts again on every row and serves nothing once counts are 17 or more | confirmed; lead |
| [GLX-02](MODELS.md#glx-02) | Medium | yes | After one extreme count a default Poisson `glm` overshoots the decayed maximum-likelihood fit it follows, serves a third of the next thousand rows off by more than a factor e, and reads their error at a few hundredths | confirmed |
| [GLX-03](MODELS.md#glx-03) | Medium | - | After one extreme target a default Gamma `glm` withholds a sound fit for up to ten half-lives: the gate's dispersion takes the squared outlier, the fit takes its logarithm |  |
| [GLX-05](MODELS.md#glx-05) | Low | no | `tobit` with no limit given censors at 0 without a word: on a signed target `pred` is the mean of `max(y, 0)` and `resid` is taken against the raw target |  |
| [GLX-06](MODELS.md#glx-06) | Low | - | A feature whose level is 100,000 or more times its spread moves the default fit by 0.1 to 0.4 of its standard error; shifts up to 10,000 spreads are exact to 1e-6 |  |
| [GLX-07](MODELS.md#glx-07) | Low | no | `tobit` withholds its first rows as `below_warm_rows` where its documentation says no count of rows gates it |  |
| [CLS-01](MODELS.md#cls-01) | High | no | `multinomial` and `ordinal` withhold every probability of a row whenever the rarest class is not placed, so a rare class under a half-life nulls most of a stream and a class that leaves a decaying stream nulls it for good | confirmed |
| [CLS-02](MODELS.md#cls-02) | High | yes | `ew_class` serves from row `k + 1` of the whole stream, before any class has a usable covariance, and gives a declared class probability exactly 0 until its first row | confirmed, smaller |
| [CLS-03](MODELS.md#cls-03) | Medium | yes | `ew_class`'s required ridge `precision_prior` is one number in raw squared feature units, so features in mixed units are misfit for thousands of rows and no value suits them all | confirmed |
| [CLS-04](MODELS.md#cls-04) | Low | no | The docstrings of `multinomial` and `ordinal` state that under a half-life the fit "is the decayed likelihood's own maximum"; it is a one-step approximation whose gap grows as the half-life shortens |  |
| [GRA-01](MODELS.md#gra-01) | High | yes | `sgd`'s decay-matched default step is the half-life only under the squared loss; under the logistic, Poisson and quantile losses the fit's memory is the half-life divided by the loss's curvature, from 90 half-lives (rare events ... | confirmed; lead |
| [GRA-02](MODELS.md#gra-02) | High | yes | Under the sign-valued losses (`quantile`, `epsilon_insensitive`) `sgd`'s step is an absolute amount of the target, with no scale in it: 18 to 260 noise standard deviations of error on a target in units of 1e-4, nothing learned in ... | confirmed |
| [GRA-04](MODELS.md#gra-04) | High | yes | Default `krls` withholds every prediction, and learns nothing, until its automatic scale is known to its precision bound; on persistent features that is 8% of a 40,000-row stream at an autocorrelation of 0.99 and 61 to 72% at ... | confirmed |
| [GRA-05](MODELS.md#gra-05) | High | no | `fm` has none of the unit repairs its siblings received: the pair terms' gradient is multiplicative in the latents and grows with the fourth power of the features' scale, the target's unit sets the rate, and `half_life` changes ... | confirmed; lead |
| [GRA-03](MODELS.md#gra-03) | Medium | - | AdaGrad's `learning_rate` in `sgd` is a distance in the target's unit under every identity-link loss, the squared loss included: the default 0.01 learns nothing on a target in units of 100 and errs by 0.8 to 8 noise standard ... |  |
| [GRA-06](MODELS.md#gra-06) | Medium | yes | `pa` at its defaults follows the noise: its predictions are 1.07 noise standard deviations from the true mean on a linear stream (the unconditional mean scores 1.50, the exact fit 0.057), the same at every half-life, and the cap ... |  |
| [GRA-07](MODELS.md#gra-07) | Medium | yes | After `krls` freezes its automatic scale, a change in a feature's spread leaves the kernel on the old scale for good: one warning, every row served, and an error equal to the target's own spread |  |
| [GRA-08](MODELS.md#gra-08) | Medium | yes | The bandit's confidence width covers the noise but not the prior's pull on the coefficients; when context explains much more of the reward than the noise does, both default policies keep choosing the worse arm on a third or more ... |  |
| [FRS-01](MODELS.md#frs-01) | High | no | `sgt_regressor` and `sgt_classifier` read the weight sum as a row count in the schedule, the test and the penalty: a constant weight of 0.01 freezes the prediction at its start and a weight of 100 splits pure noise on every ... | confirmed |
| [FRS-02](MODELS.md#frs-02) | High | no | `sgt_regressor`'s default `gamma = 1` is in the target's squared unit: a target in small units never splits | confirmed |
| [FRS-03](MODELS.md#frs-03) | Medium | no | The gradient tree tests "split against doing nothing", not "split against the leaf's own update": a stream with nothing to find is split in every run |  |
| [FRS-04](MODELS.md#frs-04) | Medium | yes | `leaf_model="ridge"` serves isolated predictions 9 to 87 noise sds from the truth just after a split, at unit weights, in every run |  |
| [FRS-05](MODELS.md#frs-05) | Medium | yes | Inside the leaf models a weight is a step size and a count: every tree regressor, forest and rule set at its defaults changes its predictions when the weights are multiplied by a constant | confirmed |
| [FRS-06](MODELS.md#frs-06) | Medium | yes | The Mondrian forests' aggregation step and prior are in the weights' unit: a constant weight of 0.01 nearly doubles the regressor's error |  |
| [FRS-08](MODELS.md#frs-08) | Medium | yes | The Mondrian forests draw their cuts in raw feature units: with features in mixed units the default `amf_regressor` is worse than a constant and `amf_classifier` learns nothing | confirmed, smaller |
| [FRS-07](MODELS.md#frs-07) | Low | - | Under a constant weight that is not a power of two, the adaptive trees, the forests, the rules and the wrappers still take a different path through rounding |  |
| [GAR-01](MODELS.md#gar-01) | High | yes | The default start withholds the variance until omega, alpha and 1 − P are each known to a relative standard error of 0.39, 0.21 and 0.51; that takes 2,048 to 8,192 rows of a textbook GARCH(1,1) and past 16,384 at persistence ... | confirmed; lead |
| [GAR-02](MODELS.md#gar-02) | High | yes | A series with no ARCH effect is never given a variance: every row of i.i.d. returns reads `not_identified`, at the defaults and with an explicit `warm_rows`, though the model the test accepts has a forecast | confirmed; lead |
| [GAR-03](MODELS.md#gar-03) | High | yes | A start is tried only when the rows seen have doubled, so the wait grows with the age of the stream: a GARCH effect that begins at row 20,000 is first served at row 32,768, one that begins at row 40,000 at row 65,536 | confirmed |
| [GAR-04](MODELS.md#gar-04) | High | yes | `dcc` withholds every correlation of a panel whose correlations are constant, and 14% to 27% of a true DCC stream, under the same test of parameters | confirmed; lead |
| [GAR-05](MODELS.md#gar-05) | High | yes | The start buffers of a spec's targets share one state cap, so of sixteen true GARCH(1,1) targets in one spec fifteen never start, reported as `not_identified` | confirmed |
| [GAR-06](MODELS.md#gar-06) | Medium | yes | The repair of the Gaussian start under heavy tails doubled the wait on real GARCH with Student t(5) shocks, and one extreme return in a Gaussian GARCH still moves the first served row from 2,048 to between 4,096 and 16,384 |  |
| [GAR-07](MODELS.md#gar-07) | Low | yes | A series that never starts costs 13 times a started one per row, and 200 to 400 times with `dist="t"` or `"skewt"` |  |
| [GAR-08](MODELS.md#gar-08) | Low | no | Under a decay the running identification test withholds the variance on a test of the parameters, so the column flips between served and withheld hundreds of times at a half-life of 250; after the first served row 0.7% to 0.9% of ... |  |
| [HFQ-01](MODELS.md#hfq-01) | Medium | yes | A day's `bns` is biased upward by 0.15 to 0.32 of its standard deviation at 39 and 78 returns a day (0.06 to 0.13 at 390) on a session with U-shaped volatility, because the `W / PW` factor assumes the two edge returns carry ... | confirmed |
| [HFQ-02](MODELS.md#hfq-02) | Medium | yes | `rcov(kind="preavg")` at its default `theta = 1` has 1.7 to 3.2 times the standard deviation the same estimator gives with a shorter window (4.4 times the plain sum's on clean 390-return blocks), and does not respond to the noise ... |  |
| [HFQ-03](MODELS.md#hfq-03) | Medium | yes | The kernel's noise variance is `RV / (2n)`, which reads `IV / (2n)` when there is no noise, so the default `rcov` runs at least `2.66 * n^0.2` lags and has 2 to 3 times the plain sum's standard deviation on clean returns |  |
| [HFQ-04](MODELS.md#hfq-04) | Medium | - | The realized kernel's variances are biased upward by `12 * n * omega^2 / (H + 1)^2` on every block (3% to 10% at the automatic bandwidth, 0.3 to 0.6 of a block's standard deviation, once the noise variance is 5 or more times the ... |  |
| [HFQ-05](MODELS.md#hfq-05) | Medium | - | The kernel's lag ring is sized for a noise variance equal to the block's integrated variance, so each row pays for 6 to 47 times the lags its block uses (36 microseconds a row at 10 features and 23,400 rows) |  |
| [HFQ-06](MODELS.md#hfq-06) | Low | - | A `gap_cap` that binds on a few percent of a Hawkes stream's steps moves the base rate by several standard errors, with no warning |  |
| [MOM-01](MODELS.md#mom-01) | High | yes | `pca`'s separation gate writes unidentified components on heavy-tailed panels: with one real factor and tied noise, the default second component is written on 7% to 90% of rows, against a stated 1% | confirmed |
| [MOM-02](MODELS.md#mom-02) | Medium | yes | `dependence` under a half-life keeps the bin edges of its first 1,280 rows for ever, so mutual information decays toward 0 as a margin drifts while the dependence is unchanged |  |
| [MOM-03](MODELS.md#mom-03) | Medium | yes | `ew_cov`'s default `min_weight = len(features) + 1` withholds every statistic, means and variances included, whenever the half-life is under about a third of the column count | confirmed |
| [MOM-04](MODELS.md#mom-04) | Medium | - | `pca` withholds a close but real pair of components that are more accurate than the component it serves beside them, and withholds their variances with them |  |
| [MOM-05](MODELS.md#mom-05) | Medium | - | `ew_cov(pca=...)` re-decomposes the matrix on every row by default: 1.4 ms a row at 100 columns against 30 microseconds when refreshed every 50 rows |  |
| [MOM-06](MODELS.md#mom-06) | Low | - | Lagged correlations carry the classical `O(1/n)` bias uncorrected, differ between `ew_cov` and `ewm_moments`, and `se_` of a lagged term is the independent-rows form |  |
| [MOM-07](MODELS.md#mom-07) | Low | - | Standardized skewness and kurtosis read low by 0.2 to 0.9 sampling sds at short memories on skewed data, and their `se_` reads 67% to 78% of the sampling sd on a lognormal column |  |
| [MOM-08](MODELS.md#mom-08) | Low | - | Binned mutual information reads 5% to 7% under the continuous value at strong dependence, which is 3 to 8 sampling sds on long streams |  |
| [ARM-01](MODELS.md#arm-01) | High | no | `dynamic_factor` at its defaults loses a persistent factor: loadings collapse, variances inflate, one-step error up to 4.7 times the reachable one | confirmed |
| [ARM-02](MODELS.md#arm-02) | High | yes | `sarima`'s start gate tests the parameters, not the forecast, and withholds every row of ordinary streams whose forecast is well determined | confirmed; lead |
| [ARM-03](MODELS.md#arm-03) | High | yes | The documented way to give `sarima` a mean never starts for a persistent series, and without it the forecast is 2 to 37% worse than `ar`'s | confirmed, smaller |
| [ARM-04](MODELS.md#arm-04) | Medium | - | Null targets bias `sarima`'s moving-average coefficient toward zero and inflate `sigma2` |  |
| [ARM-05](MODELS.md#arm-05) | Medium | yes | On a numeric clock `sarima`'s default `spacing` of 1.0 silently serves nothing, and names the wrong reason |  |
| [ARM-06](MODELS.md#arm-06) | Medium | no | Under a decay `sarima`'s absolute `max_se` cannot be met at short half-lives, so a decayed fit of a weak model is withheld for ever |  |
| [ARM-07](MODELS.md#arm-07) | Low | - | On a session clock `ar` can never serve a lag as long as a session, and withholds `max(lags)` rows of every session |  |
| [CHG-01](MODELS.md#chg-01) | High | yes | `hmm` seeds its states by hard nearest-centre assignment and its transitions not at all, so regimes that differ in spread stay at chance for 100,000 rows, and at `half_life=inf` an ordinary start never recovers | confirmed |
| [CHG-02](MODELS.md#chg-02) | High | yes | `hmm`'s seeding measures distance in raw feature units, so one uninformative feature in a large unit puts the states at chance | confirmed, larger |
| [CHG-03](MODELS.md#chg-03) | Medium | - | `state` and `predicted_state<j>` do not read the row's own features, and `filtered_state<j>` is the previous row's, so the regime reported on a row is a forecast, at chance where regimes are short |  |
| [CHG-04](MODELS.md#chg-04) | Medium | - | `hmm`'s fit changes when every weight is multiplied by a constant |  |
| [CHG-05](MODELS.md#chg-05) | Medium | - | `bocpd`'s `run_mode` re-dates the regime every 20 to 120 rows on streams with serial correlation, volatility clustering or heavy tails, and `robust_beta` does not help it |  |
| [CHG-06](MODELS.md#chg-06) | Medium | yes | The default drift detector sits three to four orders of magnitude below the false-alarm rate the other detectors share, and misses a doubled residual spread at a short half-life |  |
| [CHG-07](MODELS.md#chg-07) | Low | - | At a constant weight of 0.1 `bocpd` serves its first row one row late |  |
| [INF-01](MODELS.md#inf-01) | High | yes | `giacomini_white` at a declared horizon cannot reject on short samples: its statistic is bounded near `n / (lags + 1)` because the long-run variance is taken about zero, and the default is `lags = 2 * horizon` | confirmed |
| [INF-02](MODELS.md#inf-02) | Medium | yes | Robust standard errors and the specification statistics are withheld for the first 4.3 half-lives of every group, and never served to a group shorter than that; without decay they start at once | confirmed |
| [INF-03](MODELS.md#inf-03) | Medium | - | The conformal band at a tail level reaches its level only after thousands of rows on heavy-tailed residuals, and under-covers on the first 100 rows on Gaussian ones | confirmed |
| [INF-04](MODELS.md#inf-04) | Medium | - | `diebold_mariano` and `clark_west` default to `lags=0` and have no horizon keyword, so on an overlapping multi-step target the default rejects a true null on 25% to 60% of streams with no warning | confirmed |
| [INF-05](MODELS.md#inf-05) | Low | - | Without decay, `ramsey_reset` and `calibration_wald` reject a correct model about twice as often as their stated references; under decay `calibration_wald` never rejects |  |
| [SKT-01](MODELS.md#skt-01) | High | yes | `gmm` at the defaults never starts on regimes that persist, and withholds the whole stream as `not_converged` | confirmed; lead |
| [SKT-02](MODELS.md#skt-02) | High | yes | `ewm_profile(stat="quantile")` buckets relative to zero, so the seasonal pattern of a level collapses to two values | confirmed |
| [SKT-03](MODELS.md#skt-03) | Medium | yes | The default anchor of `ewm_quantile` is the stretch's first value, so the error grows with the distance travelled since |  |
| [SKT-04](MODELS.md#skt-04) | Medium | yes | The `ddsketch` model has no anchor, is the only hard-window quantile model, and its docstring recommends it for prices | confirmed |
| [SKT-05](MODELS.md#skt-05) | Medium | yes | `ewm_quantile` without a `center` key means `"first"` from the Python builder and `0.0` everywhere else |  |
| [SKT-07](MODELS.md#skt-07) | Medium | - | `kmeans` withholds its first 500 rows whatever the problem, so a group of 500 rows or fewer never gets a label |  |
| [SKT-06](MODELS.md#skt-06) | Low | - | `tdigest`'s documented rank error holds on smooth data only; on gapped data it is seven times larger and the read is a value that never occurred | confirmed |
| [SKT-08](MODELS.md#skt-08) | Low | - | Weights below about 1e-154 or above 1e154 leave `tdigest` and `ddsketch` null on every row with no reason |  |

**Across the models** ([CROSS-CUTTING.md](CROSS-CUTTING.md))

| Id | Severity | 2.2.0 | Finding | Second run |
|---|---|---|---|---|
| [DEC-02](CROSS-CUTTING.md#dec-02) | Medium | yes | The noise gate that answered the first-rows defect in `ewridge` was not inherited; `huber`, `quantile`, `expectile`, `lasso` and `sgd` still open at one row per unknown and their first served predictions carry 1.4 to 3.8 noise ... | confirmed |
| [DEC-03](CROSS-CUTTING.md#dec-03) | Medium | yes | The noise gate's bound uses Kish's size as if every unknown lost information alike; under heavy-tailed weights it reports an inflation of 1.6 to 4.6 where the measured one is 1.14 to 1.17, and `ewridge` and now `rls` withhold 12% ... |  |
| [DEC-07](CROSS-CUTTING.md#dec-07) | Low | - | One keyword, two yardsticks: the default `min_weight` is read on Kish's size and a `min_weight` the user writes is read on the weight sum, so writing the documented default out changes which rows are served |  |
| [DEC-09](CROSS-CUTTING.md#dec-09) | Low | - | "Budgets only tighten" holds in aggregate, but the flagship case has slipped through five reasoned raises: `ewridge` at five features is budgeted 24% above 2.0 |  |
| [DFL-08](CROSS-CUTTING.md#dfl-08) | Low | yes | `huber` at its defaults forgets about 20% more slowly than the `half_life` it is given |  |
| [OUT-12](CROSS-CUTTING.md#out-12) | Low | yes | The 64 MiB default cap of the Mondrian forests, set for both on 2026-12-12, improved `amf_regressor` by a third and made `amf_classifier`'s log loss 8% worse in every seed |  |
| [TST-01](CROSS-CUTTING.md#tst-01) | Medium | yes | Gradient builders whose default step is in the target's units pass the equivariance tests, which scale the step with the target; at the defaults `sgd(loss="quantile")` on a returns-sized target is 125 times worse than the true ... | confirmed |
| [TST-02](CROSS-CUTTING.md#tst-02) | Medium | yes | When QuantReg disagreed with `quantile` by 6 standard errors, the test's oracle was changed to a copy of the code's own smoothed estimator, and the ledger then held the disagreement through three releases |  |
| [TST-03](CROSS-CUTTING.md#tst-03) | Medium | - | The oracle ledger holds each number to what the code last produced and has no bound in the statistic's own units, and some hard assertions beside it are ratios that a worse result passes more easily |  |
| [ARC-05](CROSS-CUTTING.md#arc-05) | Medium | - | The rules "no constant in the data's units" and "a weight is relative" are held by tables of names that stopped following the registry |  |
| [ARC-07](CROSS-CUTTING.md#arc-07) | Medium | yes | In `rls` and `krls` one target's nulls starve or withhold every other target, and `weight_sum` reports rows the fit never read | confirmed |
| [RUL-02](CROSS-CUTTING.md#rul-02) | Low | - | `gap_cap` both bounds decay and restarts lags, so a cap chosen for decay withholds two rows of `ar` at every step past it, under the reason `below_warm_rows` |  |
| [RUL-03](CROSS-CUTTING.md#rul-03) | Low | - | The every-kind sweep that holds "a saved bank resumes to the bit" runs five kinds on a frame where they emit nothing |  |
| [STA-02](CROSS-CUTTING.md#sta-02) | Medium | yes | An `ewm_moments` bank under `label_clock` and a clock window writes states that the same build refuses to load as "damaged": 115 of 240 saves on an ordinary stream | confirmed |
| [STA-03](CROSS-CUTTING.md#sta-03) | Medium | yes | `save` writes whatever the bank holds and `load` refuses what it would not write: a `holt` bank whose metrics overflowed saves without a word and is refused as "damaged" at the next load |  |
| [STA-06](CROSS-CUTTING.md#sta-06) | Medium | yes | A 2.2.0 state loaded by the newest build always loads, but for nine of 49 kinds it continues away from 2.2.0's own run: for `sgd`, `pa`, `krls` and `quantile` by 13 to 42 times the continuation record's own bound, for `rls` by ... | confirmed |
| [STA-05](CROSS-CUTTING.md#sta-05) | Low | - | A formula target's window state records the first stamp after a load, so a resumed bank never re-saves the unbroken bank's bytes |  |
| [STA-07](CROSS-CUTTING.md#sta-07) | Low | - | The user-facing account of how old states continue lists 19 cases through 2.2.0 where the record holds 80, and the continuation record itself is 3,284 lines that no user page indexes |  |
| [API-01](CROSS-CUTTING.md#api-01) | Medium | yes | `classification_metrics` reads `pr_auc` high by 0.003 to 0.005 at the default `compression`, whatever the row count, so past about 50,000 rows the error is larger than the statistic's own standard error |  |
| [API-02](CROSS-CUTTING.md#api-02) | Medium | yes | `ridge` is measured in three different units across the builders that take it, so one value keeps half of a slope in one model, a third in another and all of it in a third; `standardize` beside it defaults to `False` in three and ... |  |
| [SPD-01](CROSS-CUTTING.md#spd-01) | Medium | yes | `glm` and `expectile` factorize on every row by default, so a row costs about k^2.5: 0.2 to 0.5 ms at 100 features, 26 to 64 times `ewridge` | confirmed |
| [SPD-02](CROSS-CUTTING.md#spd-02) | Medium | yes | A plain hard window on `ewridge` solves on every row and keeps a full copy of the sums for each row: 231 µs a row and 168 MB for one group at 100 features | confirmed |
| [SPD-03](CROSS-CUTTING.md#spd-03) | Medium | yes | `emit_breaks` costs about k^2.4 on every row, 24 µs at 20 features and 1.2 ms at 100, where the documentation says k² and 4.6 µs |  |
| [SPD-04](CROSS-CUTTING.md#spd-04) | Medium | yes | `emit_white` with cross terms costs 0.36 to 0.44 ms a row at 20 features once it starts serving, and holds 707 KB a group under a 256 KiB cap that is checked against a smaller number |  |
| [SPD-07](CROSS-CUTTING.md#spd-07) | Medium | yes | The 320 MiB refit budget reserves 256 KiB for each group whatever its refit can use, so in a panel of more than 1,280 groups the later groups are served later |  |
| [SPD-08](CROSS-CUTTING.md#spd-08) | Low | - | Across the five builds the steady rows of the main models are level; two starts are slower (SPD-05), and `glm` and `quantile` are probably 15 to 25% dearer; the noise of one five-round comparison is about 25% |  |
| [SPD-10](CROSS-CUTTING.md#spd-10) | Low | - | The documents quote costs that the code no longer has, and the budgets do not look where the costs above are |  |
| [HOT-01](CROSS-CUTTING.md#hot-01) | Medium | yes | The bank's bookkeeping is three to five times the step of a cheap model, and the Gram update is 9% of an `ewridge` row at five features; the cheapest model runs at about a twenty-fourth of Polars' own exponentially weighted mean |  |
| [HOT-02](CROSS-CUTTING.md#hot-02) | Medium | yes | A group's first two hundred rows cost two to three times a settled group's rows, because the default schedule solves on most of them and one solve of a 6 by 6 system takes 7,700 instructions |  |
| [HOT-03](CROSS-CUTTING.md#hot-03) | Medium | yes | One row a group a call costs 2.3 to 4.7 times the same rows in one call: about 30,000 instructions and nine allocations a (group, call) before the model's arithmetic |  |
| [HOT-05](CROSS-CUTTING.md#hot-05) | Low | - | The data summary is always on, costs 8% to 9% of a row, and cannot be switched off |  |

### Filed more than once

| Filed as | Counted under | Filed by the area on |
|---|---|---|
| [OUT-10](CROSS-CUTTING.md#out-10) | [CHG-03](MODELS.md#chg-03) | Outputs over time |
| [DEC-08](CROSS-CUTTING.md#dec-08) | [CHG-07](MODELS.md#chg-07) | The standing decisions and what their sum does |
| [SLV-05](MODELS.md#slv-05) | [DEC-02](CROSS-CUTTING.md#dec-02) | Solve family |
| [STA-01](CROSS-CUTTING.md#sta-01) | [FLT-01](MODELS.md#flt-01) | State |
| [SPD-05](CROSS-CUTTING.md#spd-05) | [FLT-03](MODELS.md#flt-03) | Speed |
| [RUL-01](CROSS-CUTTING.md#rul-01) | [FRS-01](MODELS.md#frs-01), [FRS-05](MODELS.md#frs-05), [FRS-06](MODELS.md#frs-06), [CHG-04](MODELS.md#chg-04) | Rules |
| [DFL-04](CROSS-CUTTING.md#dfl-04) | [FRS-02](MODELS.md#frs-02) | Defaults |
| [ARC-04](CROSS-CUTTING.md#arc-04) | [FRS-02](MODELS.md#frs-02) | Architecture |
| [ARC-03](CROSS-CUTTING.md#arc-03) | [FRS-05](MODELS.md#frs-05) | Architecture |
| [DFL-05](CROSS-CUTTING.md#dfl-05) | [FRS-05](MODELS.md#frs-05) | Defaults |
| [DEC-05](CROSS-CUTTING.md#dec-05) | [FRS-05](MODELS.md#frs-05) | The standing decisions and what their sum does |
| [OUT-11](CROSS-CUTTING.md#out-11) | [FRS-05](MODELS.md#frs-05), [FLT-04](MODELS.md#flt-04), [CHG-04](MODELS.md#chg-04) | Outputs over time |
| [OUT-09](CROSS-CUTTING.md#out-09) | [FRS-08](MODELS.md#frs-08) | Outputs over time |
| [ARC-06](CROSS-CUTTING.md#arc-06) | [FRS-08](MODELS.md#frs-08) | Architecture |
| [OUT-03](CROSS-CUTTING.md#out-03) | [GAR-01](MODELS.md#gar-01) | Outputs over time |
| [DEC-01](CROSS-CUTTING.md#dec-01) | [GAR-01](MODELS.md#gar-01), [GAR-02](MODELS.md#gar-02), [GAR-04](MODELS.md#gar-04), [ARM-02](MODELS.md#arm-02), [SKT-01](MODELS.md#skt-01) | The standing decisions and what their sum does |
| [OUT-04](CROSS-CUTTING.md#out-04) | [GAR-04](MODELS.md#gar-04) | Outputs over time |
| [DEC-04](CROSS-CUTTING.md#dec-04) | [GAR-05](MODELS.md#gar-05) | The standing decisions and what their sum does |
| [DFL-07](CROSS-CUTTING.md#dfl-07) | [GLX-05](MODELS.md#glx-05) | Defaults |
| [DFL-03](CROSS-CUTTING.md#dfl-03) | [GRA-01](MODELS.md#gra-01) | Defaults |
| [OUT-07](CROSS-CUTTING.md#out-07) | [GRA-04](MODELS.md#gra-04) | Outputs over time |
| [DFL-02](CROSS-CUTTING.md#dfl-02) | [GRA-05](MODELS.md#gra-05) | Defaults |
| [ARC-02](CROSS-CUTTING.md#arc-02) | [GRA-05](MODELS.md#gra-05) | Architecture |
| [OUT-02](CROSS-CUTTING.md#out-02) | [GRA-05](MODELS.md#gra-05) | Outputs over time |
| [DFL-06](CROSS-CUTTING.md#dfl-06) | [GRA-06](MODELS.md#gra-06) | Defaults |
| [SPD-09](CROSS-CUTTING.md#spd-09) | [HOT-01](CROSS-CUTTING.md#hot-01) | Speed |
| [SPD-06](CROSS-CUTTING.md#spd-06) | [HOT-02](CROSS-CUTTING.md#hot-02) | Speed |
| [TST-04](CROSS-CUTTING.md#tst-04) | [INF-03](MODELS.md#inf-03) | Tests |
| [OUT-06](CROSS-CUTTING.md#out-06) | [ROB-01](MODELS.md#rob-01) | Outputs over time |
| [OUT-05](CROSS-CUTTING.md#out-05) | [SKT-01](MODELS.md#skt-01) | Outputs over time |
| [API-03](CROSS-CUTTING.md#api-03) | [SKT-02](MODELS.md#skt-02) | Python layer, toolkits and documentation |
| [DEC-06](CROSS-CUTTING.md#dec-06) | [SKT-07](MODELS.md#skt-07) | The standing decisions and what their sum does |
| [DFL-01](CROSS-CUTTING.md#dfl-01) | [SLV-01](MODELS.md#slv-01) | Defaults |
| [ARC-01](CROSS-CUTTING.md#arc-01) | [SLV-01](MODELS.md#slv-01) | Architecture |
| [OUT-01](CROSS-CUTTING.md#out-01) | [SLV-01](MODELS.md#slv-01) | Outputs over time |
| [OUT-08](CROSS-CUTTING.md#out-08) | [SLV-08](MODELS.md#slv-08) | Outputs over time |
| [GLX-04](MODELS.md#glx-04) | [SPD-01](CROSS-CUTTING.md#spd-01) | Generalized linear models and Tobit |
| [HOT-04](CROSS-CUTTING.md#hot-04) | [SPD-02](CROSS-CUTTING.md#spd-02) | Hot paths |
| [STA-04](CROSS-CUTTING.md#sta-04) | [SPD-07](CROSS-CUTTING.md#spd-07) | State |

## The earlier findings at `bf97942`

The earlier review and its updates filed 256 entries. This round did not judge each of them again; each area ran again, or read again, the earlier findings in its ground. That covers 113 of the 256: 61 fixed, 14 fixed in part, 29 standing, 4 worse and 5 that no longer apply (they concern states written by development builds, which are now refused by their schema number). Where two areas judged one finding differently the less favourable verdict is counted here, and each area's table has its own.

| At `bf97942` | Entries | Ids |
|---|---|---|
| worse | 4 | BKR-02, ENS-08, GATE-01, RDG-04 |
| stands | 29 | BANK-01, BANK-03, BANK-05, CEN-04, COV-04, DRF-03, ENS-02, EWR-03, GLF-02, GRD-01, KISH-03, KISH-06, LIM-03, LIN-05, PERF-01, PERF-02, PERF-03, PERF-05, PY-03, PY-04, PY-05, PY-09, RDG-02, RUN-06, RVL-03, RVL-04, RVL-05, VOL-04, VOL-06 |
| fixed in part | 14 | BKR-01, EWR-04, GATE-07, GLF-04, GLM-01, GLM-03, PERF-04, PY-01, PY-02, REG-03, TREE-07, TS-02, WIN-01, WIN-03 |
| fixed | 61 | BKR-03, BKR-04, BKR-05, CAP-04, CAP-07, CEN-01, CEN-02, CLK-02, COV-01, COV-02, DRF-01, DRF-02, DRF-06, ENS-01, ENS-03, EWR-01, EWR-02, GAP-01, GLF-01, GLF-03, GLF-05, GLM-02, HSP-03, KAL-01, KISH-01, LEAF-01, LIM-02, LIN-02, LRV-01, LRV-04, PIN-04, PY-06, PY-07, PY-08, PY-10, RDG-01, RDG-03, RDG-06, REG-01, REG-02, RUN-01, RVL-01, RVL-02, SHR-01, SPL-01, SPL-02, SPL-03, SPL-05, STR-01, STR-02, TKT-01, TKT-02, TKT-03, TREE-01, TREE-02, TREE-03, TS-01, VOL-01, VOL-02, VOL-03, WIN-02 |
| no longer applies | 5 | HSP-01, KISH-02, LRV-02, PIN-01, STC-01 |

- **The 28 entries filed High without qualification.** Twenty are fixed: CEN-01, COV-01, ENS-01, EWR-01, EWR-02, GAP-01, GLF-01, KAL-01, KISH-01, LEAF-01, LIM-02, LIN-02, LRV-01, RDG-01, REG-01, REG-02, RUN-01, SPL-02, STR-01 and TREE-01. Five are fixed in part: BKR-01, GLM-01, PY-01 (its repair brought [INF-01](MODELS.md#inf-01)), PY-02 and WIN-01. GATE-01 is fixed at the defaults and worse where no refit runs, and is counted worse in the table. HSP-01 no longer applies to states of development builds, and its half on states saved by 2.1.0 was not checked. AMF-01 was not judged this round.
- **Not judged this round:** the other 143.
- Each area's table is under "Earlier findings rechecked" in [CROSS-CUTTING.md](CROSS-CUTTING.md) and [MODELS.md](MODELS.md).

## What was not checked

- **Releases before 2.2.0 were not built**, so no state saved by 2.1.0 or earlier was loaded, and "since" before 2026-12-11 is by reading the history, not by run.
- **The Rust tests were not run.** Nothing was compiled beyond the two wheel builds; the findings about the tests are from reading them and from the built library's behaviour.
- **The command line, the Rust bank crate, the lazy-query surface and scaling over threads** were not tested.
- **Much of the Rust was tested from outside and not read line by line.** Each area's "Coverage" says what it read, what it ran and what it left; among the parts left are the extended and unscented filters and the smoothers, `stl`, `deco`, `dist_fit`, `calibration.rs`, the cross-sectional window operators and `breaks.rs`.
- **Timings** are from a development-profile build on a shared four-core machine. Ratios between cases in one run are sound; absolute microseconds are indicative.
- **`main` moved while the review ran.** It gained nine commits, to `5bfcaf4`: one change, which lets a bounded `ewridge` fit under `prior_from` read the noise gate and adds a ninety-eighth state-continuation exception, and a fix to a ledger test on Windows. They were read and not run; by that reading they change none of the findings.
