<!-- kind: record -->
# Review of 2026-12-23: across the models

The ten areas that cut across the models, as their reviewers wrote them, with the lead's note under each finding. The summary, the tables and how to read these records are in [README.md](README.md); the model families are in [MODELS.md](MODELS.md); the second run and the lead's checks are in [VERIFICATION.md](VERIFICATION.md).

| Area | Findings filed | Counted here |
|---|---|---|
| [The standing decisions and what their sum does](#area-dec) | 9 | 4 |
| [Defaults: every default, how it moved, and what the stack does now](#area-dfl) | 8 | 1 |
| [Outputs over time: the same streams through every build](#area-out) | 12 | 1 |
| [Tests: are they holding the code to the truth or to itself](#area-tst) | 4 | 3 |
| [Architecture: structure, growth and process](#area-arc) | 7 | 2 |
| [Rules: the contract, tested on every model](#area-rul) | 3 | 2 |
| [State: the bank, saved states and continuation](#area-sta) | 7 | 5 |
| [Python layer, toolkits and documentation](#area-api) | 3 | 2 |
| [Speed: timing across the builds](#area-spd) | 10 | 7 |
| [Hot paths: the path a row takes, read for waste](#area-hot) | 5 | 4 |

<a id="area-dec"></a>
## The standing decisions and what their sum does (DEC)

### Coverage (DEC)

Read in full: the repository's rules file (hard rules 1 to 13 and every dated rule after them),
the plan's "Decisions in force" and "Measured and left out" (§11a, §11b), the audit of fixed row
counts (`docs/records/AUDIT-FIXED-ROWS.md`). Read in part: the head of
`docs/records/STATE-CONTINUATION.md`, the outline of `docs/records/WARMUP-AND-CONVERGENCE.md`,
the changelog entries for plan entries 753 and 768, `crates/rheon-core/src/garch.rs` (the start
gates' module documentation), `python/rheon/_spec_garch.py`, `budgets.toml` at four release tags
and at `bf97942`. `docs/records/TIME-RULES.md` was not read beyond its summary in the rules file.

Ran (scripts in this area's scratch folder): `gates.py`, `firstrows.py`, `nullwait.py`,
`nullwait2.py`, `garchwait.py`, `garchwait2.py`, `garchmulti.py`, `garchmulti2.py`,
`garchmulti3.py`, `wgaps.py`, `gapserve.py`, `wheavy.py`, `wheavy2.py`, `invar.py`, `treew.py`,
`bocpd_w.py`, `bocpd_w2.py`, `kmeans_groups.py` (models run through the Python `ModelBank` at
the defaults on the canonical streams), and `budgets_hist.py` (reads `budgets.toml` from
history).
Every result quoted was run under the newest build (`bf97942`); `firstrows.py`, `nullwait.py`,
`garchwait.py`, `garchwait2.py`, `wgaps.py`, `gapserve.py`, `invar.py` and `treew.py` also under
the build of 2026-12-13, and `gates.py` and `nullwait.py` under the build of 2026-12-11. The 2.2.0 build was
not run. An earlier script (`kish/decay.py`) was rerun under the builds of 2026-12-13 and the
newest.

Not covered: the saved-state exceptions one by one (97 of them), the rule on the platform's math
library (it needs a second platform), the byte caps (`window_budget`, `refit_budget`,
`max_state_bytes`) at the point where they bind, the time rules under `label_clock` and
`embargo`, and every model outside the twenty-five kinds named in the tables below.

### How this area got here (DEC)

The rules that shape outputs were set one at a time, each after a concrete failure. In order:
the meaning of `n_eff` and of `min_weight` (the review of 2026-09-12, after two models were
found to decay before reading it); weight 0 "on every model" (2026-11-21); bounded state and one pass
(2026-11-20); new options default to off "so no existing output moves" (2026-11-20); the
three-step test for speed changes that move outputs (2026-11-20, yardstick 2026-11-29); "no row
counts as solutions to early-data problems" (2026-11-22), which names `garch`'s start as the
pattern; the platform's math library (2026-11-29); budgets that only tighten (2026-10-11);
"what is left out for its cost becomes a task" (2026-12-13); the default `min_weight` read
against Kish's size (2026-12-15, plan entry 753); and "what follows from first principles is
implemented without asking" (2026-12-16). The audit of 2026-12-15 ranked eleven remaining
fixed counts and opened plan entries 751 to 757 to replace them; 751, 753 and 756 are done.

The ledger of the standing decisions that shape outputs or cost, with what was tested here:

| decision | date | how it could hurt | tested here | result |
|---|---|---|---|---|
| predictions out of sample; chunk invariance (rules 2, 3) | first design | none found | 22 kinds, chunks of 97 rows against one | holds to the bit |
| `n_eff` means the same in every model, decays even where coefficients do not (rule 8) | 2026-09-12 | a fit as good as before a gap is withheld | session clock, `sgd`, `pa`, `ewridge`, `rls` | the withheld fits are worse than the served ones; sound |
| weight 0 on every model (rule 9) | 2026-11-21 | a model bends its clock or lags | 22 kinds, 600 zero-weight rows inserted | holds to the bit |
| budgets only tighten | 2026-10-11 | reasoned raises add up | the file's history | sound in aggregate; [DEC-09](#dec-09) |
| bounded state, caps the caller can raise | 2026-11-20, 2026-12-12 | a shared cap starves a start | `garch` with 1 to 16 targets | [DEC-04](#dec-04) |
| a new option defaults to off, so no output moves | 2026-11-20 | a correction stays opt-in | not followed through | 40 of the 126 changelog entries since 2026-12-13 declare moved default outputs (`glm` in ten of them, `rls` in seven), so in practice corrections do land in the defaults |
| speed changes: 5 ulps, exact error, the yardstick | 2026-11-20, 2026-11-29 | small accepted moves add up | not tested here | no finding |
| no row counts for early-data problems; `garch`'s start is the pattern | 2026-11-22 | tests of parameters withhold identified outputs; remaining counts | five condition starts on null and near-null streams; `kmeans` groups | [DEC-01](#dec-01), [DEC-06](#dec-06) |
| the platform's math library | 2026-11-29 | a last bit decides a discrete outcome | one case met by accident | [DEC-08](#dec-08) (a rounding in a size, not a library call) |
| what is left out for its cost becomes a task | 2026-12-13 | none to outputs | read | plan entries 751 to 757 exist; four are open |
| the default `min_weight` on Kish's size; a given one on the weight | 2026-12-15 | opens at one row per unknown; two units for one keyword; a bound built on Kish's size | first rows of ten regressions; constant and heavy-tailed weights | [DEC-02](#dec-02), [DEC-03](#dec-03), [DEC-07](#dec-07); the unit of the weights no longer moves a default gate |
| first principles are implemented without asking | 2026-12-16 | output-moving changes land faster than they are checked | counted only | see the row on options |
| a released state always loads; continuation exceptions are the owner's | 2026-10-06 on | a state continues under a mix of definitions | counted only | 97 exceptions, 53 of them since 2.1.0 |

Where two decisions could not both hold, this is which gave way. Bounded state against a start
that waits on a condition: the start (it never comes, [DEC-04](#dec-04)). Rule 8's one meaning of the
weight against a floor free of the weight's unit: rule 8 for the default, the unit-free floor
for a given `min_weight` ([DEC-07](#dec-07)). No row counts against defaults kept equal to a reference
library's (`grace_period`, a drift detector's warm start) or not yet replaced (`kmeans`,
`hmm`): the counts stay ([DEC-06](#dec-06)). "No existing output moves" against corrections from first
principles: the corrections.

Four things follow from the sum, each measured below. First, the row-count rule replaced
counts by *tests of the parameters* (a likelihood-ratio test against the null model, standard
errors inside a share of the domain), and a test of the parameters is not a test of the
forecast: where the null model is true or nearly true the model the rule holds up as the
pattern serves nothing at all, and on a textbook process it serves nothing for the first two to
four thousand rows, although a plain batch fit of the first 500 rows already forecasts an order
of magnitude better than the null ([DEC-01](#dec-01)). The start's stricter default cuts were themselves a
repair for the online recursion recovering slowly from a short start, so one model's weakness
after the start was paid for with a longer wait before it. Second, the gate that asks the
right question, the expected error of the prediction itself (`max_error_inflation`), was built
for `ewridge` and `ar` and reached `rls` only in the newest build: five other regressions still
open on the identifiability floor of one row per unknown, now read on Kish's size, and their
first served rows carry 1.4 to 3.8 noise standard deviations of error ([DEC-02](#dec-02)). The two failure
modes sit side by side in one bank: one family withholds forecasts that are good, another
serves fits that are not. And where the gate was inherited, its bound was inherited with it,
although it was already known to overstate under unequal weights ([DEC-03](#dec-03)). Third, limits meet:
the byte cap of the bounded-state rule, shared by the targets of a spec, falls below the rows
the stricter start needs once a `garch` spec has sixteen targets, and nothing is served
([DEC-04](#dec-04)); and the counts the audit has not yet reached still decide for `kmeans` and `hmm`
([DEC-06](#dec-06)). Fourth, the reading of a weight. The newest build has made the default gates and
every regression run here free of the weight's unit, a real gain over the build of 2026-12-13;
the trees still read a weight as a count ([DEC-05](#dec-05)) and a `min_weight` that is given still reads
the weight's unit ([DEC-07](#dec-07)), so rule 8's "the same thing in every model" now holds for the
emitted `weight_sum` and for nothing else that reads it.

The uniform rules that were tested directly held on every kind run: chunk invariance and weight
0 (twenty-two kinds, to the bit), and the withholding rule 8 prescribes after a gap is earned
by the fits it withholds. The budget rule holds in aggregate: the fourteen instruction budgets
of 1.0 are 23% lower today, though the file has gained 241 raises, 179 of them in December
([DEC-09](#dec-09)). The saved-state rule has 97 recorded exceptions (44 at 2.1.0, 80 at 2.2.0); they were
counted here, not run.

### Findings (DEC)

<a id="dec-01"></a>
#### DEC-01: The start the row-count rule holds up as its pattern tests whether the parameters are identified, not whether the output is; `garch`, `dcc`, `sarima` and `gmm` serve nothing on streams their null model describes, and a default `garch` serves nothing for the first 2,048 to 4,096 rows of a textbook GARCH(1,1)

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults an output is withheld for a whole stream, or for its first two to four thousand rows, although a correct value for it exists and is far better than nothing.
- **Where:** the rule "no row counts as solutions to early-data problems" (rules file, lines 294-305, which names `garch`'s start as the pattern); `crates/rheon-core/src/garch.rs:112-168` (the start's two gates and the halved default cuts) and `:1108`, `:1220`, `:1238` (the withholding); `python/rheon/_spec_garch.py:235-258`; `crates/rheon-core/src/sarima/est.rs:1281`, `:1311`. The gates of `dcc`, `gmm` and `pca` were run, not traced line by line. Defaults throughout: no keyword but the targets or features (and `order`, `n_components`).
- **What happens:** Each of these models withholds every output until a test says its parameters are told apart from a simpler model's (a likelihood-ratio test against constant variance at a level of 0.001 spent over the tries, standard errors inside a share of each parameter's domain, a separation test between components). Under the simpler model the test never passes, by design, so the row is withheld for good with `not_identified` or `not_separated`. But the quantities withheld are identified under the null: the variance forecast of a GARCH with `alpha = 0` is the constant variance whatever `beta` is, the forecast of an ARMA(1,1) whose factors cancel is the mean, a two-component mixture of one Gaussian has a well-defined density. The parameter is not identified; the output is, and the output is what the user asked for. On a process that is not null the same gates make the wait long: the default start holds each dynamics parameter to half the stated width and tries only when the buffer doubles, so the first variance arrives at a power of two.
- **Evidence:** `nullwait.py` (20,000 rows each, defaults; the newest build and the build of 2026-12-13 agree on every line):

  | stream | model | rows withheld | reason on the withheld rows |
  |---|---|---|---|
  | i.i.d. normal returns | `garch` | 100% | `not_identified` |
  | i.i.d. Student t(4) returns | `garch`, and `garch(dist="t")` | 100% | `not_identified` |
  | three i.i.d. normal series | `dcc` (a variance counted) | 100% | `not_identified` |
  | three series with a fixed covariance and real correlations | `dcc` (a correlation counted) | 100% | `not_identified` |
  | white noise | `sarima(order=(1,0,1))` | 100% | `not_identified` 16,517 rows, `on_bound` 3,479 |
  | one Gaussian cloud | `gmm(n_components=2)` (`loglik` counted; the row's other fields are null with it) | 100% | `not_separated` |
  | two uncorrelated unit-variance features | `pca` (variances and shares as well as loadings) | 99.95% | `not_separated` |
  | GARCH(1,1), omega .05, alpha .08, beta .90 | `garch` | the first 2,048 rows | `not_identified` |
  | GARCH(1,1), omega .02, alpha .03, beta .95 | `garch` | the first 4,096 rows | `not_identified` |

  Near the null rather than on it (`nullwait2.py`, 20,000 rows, defaults, the newest build): `garch` on a GARCH(1,1) with alpha .03, beta .50 never starts; with alpha .05, beta .70 (the true variance moves by 11% of its mean) it first serves at row 16,384; with alpha .02, beta .97 (21%) at row 8,192; with alpha .15, beta .80 (79%) at row 2,048. `sarima(order=(1,0,1))` on an AR(1) with coefficient 0.05 never starts, with 0.1 first serves at row 9,368 and with 0.3 at row 1,233, while `sarima(order=(1,0,0))` serves all three from row 140: one unneeded moving-average term, whose coefficient cannot be told from 0, withholds a forecast that does not depend on it.

  `garchwait.py` and `garchwait2.py` (ten seeds of 8,192 rows per process; QLIKE against the true variance, `mean(s_hat/s - ln(s_hat/s) - 1)`, 0 is perfect; the batch fits are the `arch` package's, zero mean, fitted once on the first rows and filtered forward; both builds give the same numbers):

  | process | first served row, default (10 seeds) | batch fit of the first 500 rows, next 500 rows | constant variance on the same rows | the library's own first 500 served rows |
  |---|---|---|---|---|
  | alpha .08, beta .90 | 2,048 on nine, 4,096 on one | 0.0146 | 0.165 | 0.0011 |
  | alpha .05, beta .93 | 2,048 on two, 4,096 on eight | 0.0092 | 0.068 | 0.0007 |
  | alpha .10, beta .85, t(5) innovations | 4,096 on eight, never (in 8,192 rows) on two | 0.0234 | 0.184 | 0.0019 |

  With an explicit `warm_rows=500` the same code starts at row 500 (four seeds) or 1,000 (six) on the first process, and the rows it serves before row 2,048 (1,248 a seed on average) score 0.0026, against 0.145 for the running mean square of the rows before over rows 250 to 2,047. So the default withholds, for one to one and a half thousand rows a stream, forecasts the library can itself produce at a QLIKE fifty times better than the null forecast. On the i.i.d. stream no `warm_rows` starts it, and the null forecast it declines to give scores 0.0010. At one row a trading day, 2,048 rows are eight years.
- **How it got here:** `garch` came on 2026-11-21 with a batch start; the fixed row floors were removed on 2026-11-27 and the start made a pair of tests (commit `21f1089ec`); the rule of 2026-11-22 was written with this start as its model; on 2026-12-01 one level, 0.001, was set for every start gate (commit `ea6d26572`) and, the same day, the default start kept cuts at half that width (commit `5e95e035d`) because "from a short start the online steps did not recover what the batch fit would have found" (`garch.rs:155-160`): the online recursion's slow recovery was answered by a longer wait rather than in the recursion. The audit of 2026-12-15 lists these starts under "already condition-based" and so did not look at what they withhold. Plan entry 752 would give `kmeans` and `hmm` the same start.
- **Since:** the build of 2026-12-11 gives the same line for every row of the first table (`nullwait.py`), but for `gmm` on two separated clusters, which it served from row 32 and the newest build serves from row 128. `garchwait.py` and `garchwait2.py` were run under the build of 2026-12-13 and the newest only.
- **A better answer:** Gate each output on that output's own uncertainty. For a variance forecast that is the delta-method standard error of the forecast (the gradient of the forecast in the parameters against the inverse information), which is small along the ridge where `beta` is unidentified because the forecast does not move there; a rule such as "serve when the forecast's relative standard error is under a stated share" opens early on a real GARCH and at once under the null, where it returns the constant variance. Where a model keeps no such error, serve the nested model that is identified (the constant or decayed variance, the mean, the one-component density) and say so in a field, instead of a null. The tests stay as they are for what they do decide: whether `coef` is reported. Separately, try the start on a geometric grid finer than doubling (the tests already spend their level over the tries), so the wait is not rounded up to a power of two.
- **Checked:** run (the newest build and the build of 2026-12-13), read (`garch.rs`)
- **The lead's note:** Counted under [GAR-01](MODELS.md#gar-01), [GAR-02](MODELS.md#gar-02), [GAR-04](MODELS.md#gar-04), [ARM-02](MODELS.md#arm-02) and [SKT-01](MODELS.md#skt-01): the same defects, met here from another side. This entry states the pattern across the five models and is the place to read it whole.

<a id="dec-02"></a>
#### DEC-02: The noise gate that answered the first-rows defect in `ewridge` was not inherited; `huber`, `quantile`, `expectile`, `lasso` and `sgd` still open at one row per unknown and their first served predictions carry 1.4 to 3.8 noise standard deviations of error

- **Kind:** accumulated decision, implementation
- **Severity:** High. At the defaults the first rows served by five regressions are worse than the target's running mean; the reach is the first `k + 2` to about `2k + 2` rows of every group.
- **Where:** `crates/rheon-polars/src/spec/decay_defaults.rs:179` (`default_min_periods`: one row per unknown, read on Kish's size since plan entry 753); `docs/explanation/warm-up-and-readiness.md:44` (which models have the noise gate). Defaults: `min_weight` unset; the only keyword set is `half_life=200`.
- **What happens:** A fit with `p` unknowns on `n` rows has prediction error variance about `p/(n - p - 1)` noise variances, unbounded at `n = p + 1`. The floor of one row per unknown is the point where the fit first exists, not where it is usable. `ewridge` and `ar` gate on the expected error (`max_error_inflation`, default 1.41), in a form corrected after the earlier finding EWR-01; `rls` has the gate in the newest build, and so does a linear-Gaussian `kalman`; the rest serve from the floor.
- **Evidence:** `firstrows.py`: 300 groups of 80 rows of `streams.linear` (5 features, unit noise, `beta = linspace(1, -1, 5)`, intercept 0.3), one bank with `group=`, error of `pred_y` against the true mean in noise standard deviations, rows counted from 0. The newest build:

  | model | first served row | error at the first served row (rmse; 95th percentile) | rows 7-9 | rows 10-14 | rows 15-29 | all served rows |
  |---|---|---|---|---|---|---|
  | `ewridge` | 14 | 0.94; 1.89 | withheld | 0.94 (20% served) | 0.65 | 0.461 |
  | `rls` | 12-13 | 0.88; 1.78 | withheld | 0.85 (45% served) | 0.60 | 0.449 |
  | `kalman(coef_half_life=200)` | 14 | 0.87; 1.70 | withheld | 0.87 (20% served) | 0.65 | 0.461 |
  | `huber` | 7 | 3.77; 8.54 | 2.89 | 1.15 | 0.69 | 0.795 |
  | `quantile(0.5)` | 7 | 3.77; 8.54 | 2.87 | 1.11 | 0.70 | 0.801 |
  | `expectile(0.5)` | 7 | 3.77; 8.54 | 2.87 | 1.11 | 0.65 | 0.777 |
  | `lasso(penalties=[0.01])` | 7 | 2.65; 6.19 | 2.08 | 1.08 | 0.64 | 0.658 |
  | `sgd` | 7 | 1.38; 2.92 | 1.25 | 1.03 | 0.80 | 0.650 |

  References on the same rows: the running mean of the target, with no features, errs by 1.69 on rows 7-9; least squares gives `sqrt(6/(n - 7))` = 2.45 at 8 rows, 1.41 at 10, 0.68 at 20. So `huber`, `quantile`, `expectile` and `lasso` serve, on rows 7 to 9, predictions worse than no model, and over the whole bank their served error is 1.4 to 1.7 times `ewridge`'s for 8.7 points more rows served. On the yardstick the first-row error is 3.8 noise standard deviations where the gated models serve 0.9.
- **How it got here:** the floor `k + fit_intercept` dates from the first design. EWR-01 (2026-12-11) showed `ewridge` served its first rows at several times the noise because its gate read in-sample leverage, and the repair was made in `ewridge`'s gate. Plan entry 753 (2026-12-15) proposed "the default floor on Kish's size, plus the noise gate where a per-row estimation variance exists (`rls`, `kalman`)"; the Kish half landed for fifteen models, the gate reached `rls`. `huber`, `quantile` and `expectile` begin as a one-pass least-squares fit before their refit (plan entry 751 moved the refit to a condition, not the first served row), so the same per-row variance exists for them in their first rows. Under decay the change of 2026-12-15 opens the floor on the same row or earlier than before, since Kish's size is at least the weight sum at unit weights.
- **Since:** the build of 2026-12-13 gives the same numbers for the five models (and `rls` then served from row 7 at 1.14).
- **A better answer:** one gate for every regression that starts from a least-squares or weighted fit: withhold while the expected error inflation `sqrt(1 + p/(n_kish - p - 1))` (or the exact leverage form of [DEC-03](#dec-03)) is above the same `max_error_inflation` the user already has. For `sgd`, `pa` and `ftrl`, which keep no Gram, the same bound on Kish's size and the unknowns is available at no state cost.
- **Checked:** run (the newest build and the build of 2026-12-13)
- **The lead's note:** Also filed as [SLV-05](MODELS.md#slv-05); counted once, here. The second run: [confirmed](VERIFICATION.md#v-dec-02). The root mean square at the first served row is not a stable number: with one more row than unknowns the least-squares prediction error has no finite variance, so the figure moves with the seeds (3.77 in the entry, 5.9 and 6.9 in the second run). Counted Medium (filed High): the second run found the reach to be the first 3 to 8 rows of a group at five features, and by row 15 all the models agree.

<a id="dec-03"></a>
#### DEC-03: The noise gate's bound uses Kish's size as if every unknown lost information alike; under heavy-tailed weights it reports an inflation of 1.6 to 4.6 where the measured one is 1.14 to 1.17, and `ewridge` and now `rls` withhold 12% to 30% of steady-state rows

- **Kind:** theory, accumulated decision
- **Severity:** Medium. A plausible non-default setting (a weight column with a heavy tail, a half-life of 100 rows); a diagnostic that overstates its own quantity by a factor of 1.4 to 4 and a gate that acts on it.
- **Where:** `python/rheon/_spec.py:2144-2147` (`error_inflation = sqrt(1 + edf / (n_kish - edf - 1))` under the default `error_inflation_form = "bound"`); defaults `max_error_inflation = 1.41`; set here: `weight=`, `half_life=100`.
- **What happens:** After one row far heavier than the rest, Kish's size of the decayed rows falls to a handful, and the bound reads as if the whole fit rested on that handful. It does not: a dominant row pins one direction of the coefficient vector (to that row's noise) and leaves the other `p - 1` directions resting on all the other rows. For a fresh row the squared error is about `1/(x1'x1)` from the pinned direction plus `(p - 1)/n_rest` from the others, `n_rest` being Kish's size of the other rows: with 6 unknowns and a few tens of other rows, about `1/6 + 5/30 = 0.33`, an inflation of 1.15, whatever the heavy row's weight.
- **Evidence:** `wheavy2.py`: eight streams of 20,000 rows (`streams.linear`, 5 features, unit noise), weights lognormal with sigma 2 (median 1), `half_life=100`, `min_weight=0`, `max_error_inflation=inf`, `emit_error_inflation=True`; rows after 1,000, pooled (151,992 rows); measured inflation is the out-of-sample `rms(y - pred)` over the band, noise sd 1. The newest build, `ewridge` (`rls` agrees within 0.01 in every band):

  | reported `error_inflation_y` | share of rows | median reported | measured (± its standard error) |
  |---|---|---|---|
  | 1.00 to 1.10 | 37.8% | 1.06 | 1.048 ± 0.003 |
  | 1.10 to 1.20 | 30.5% | 1.14 | 1.084 ± 0.004 |
  | 1.20 to 1.41 | 19.7% | 1.27 | 1.119 ± 0.005 |
  | 1.41 to 2.00 | 9.4% | 1.56 | 1.144 ± 0.007 |
  | 2.00 to 4.00 | 2.5% | 2.37 | 1.175 ± 0.014 |
  | above 4 | 0.2% | 4.64 | 1.174 ± 0.047 |

  The 12.1% of rows at or above the default limit have a measured inflation of 1.14 to 1.18, below the limit of 1.41, and close to the 1.15 the derivation gives. `wheavy.py` (one stream, defaults): `ewridge` and `rls` withhold 30.5% of the rows after row 1,000 at sigma 2 and 2.6% at sigma 1.5; the withheld rows' fits err by 0.57 noise sds against 0.44 for the served rows (total predictive error 1.15 against 1.09). `wgaps.py` (another stream of 7,800 rows): 14.3%.
- **How it got here:** the bound was chosen for `ewridge` as a worst case over equal weights; the earlier finding RDG-04 (2026-12-13) reported it conservative under decay and unequal weights and it was left; between 2026-12-13 and the newest build `rls` took the same gate (on that date `rls` withheld 0.03% of this stream, now 14.3%), and plan entry 886 (open) weighs it for bounded `prior_from` fits. Each inheritance carries the overstatement to another model.
- **Since:** `ewridge`: the build of 2026-12-13 (14.3% on the `wgaps.py` stream in both builds). `rls`: the newest build only.
- **A better answer:** the exact expected inflation of a weighted fit under equal noise is `1 + x'A⁻¹BA⁻¹x` with `A = Σw xx' + ridge` and `B = Σw² xx'`, both decayed; its average over fresh rows is about `1 + tr(A⁻¹B)/Σw`, which is `1 + p/n` at equal weights and stays near `1 + 1/p + (p-1)/n_rest` after one dominant row. It needs one more decayed Gram (`B`, `k(k+1)/2` numbers a target, bounded by the model's shape), so its size and per-row cost would have to be stated and budgeted as the bounded-state rule asks.
- **Checked:** run (the newest build; the build of 2026-12-13 for the shares), derived (the one-dominant-row limit)

<a id="dec-04"></a>
#### DEC-04: A `garch` spec with many targets shares one state cap among their start buffers, so with sixteen targets fifteen true GARCH(1,1) series never start; the reason reported is `not_identified`, not the cap

- **Kind:** accumulated decision, implementation
- **Severity:** High. An ordinary configuration (one spec for a basket of series) returns no variance for the whole stream at the defaults and names the wrong cause.
- **Where:** `crates/rheon-core/src/garch.rs:167` and `:188` (the default cap holds 16,372 rows for one target); `python/rheon/_spec_garch.py:255-258` ("failed tries double the buffer up to each target's share of `max_state_bytes`, then slide indefinitely"). Defaults: `max_state_bytes` unset.
- **What happens:** Two decisions meet. The start needs about 2,048 rows on a textbook process because of the halved default cuts ([DEC-01](#dec-01)). The bounded-state rule gives all targets of a spec one byte cap, so each target's buffer holds `16,372 / T` rows: 1,023 at sixteen targets. The buffer then slides at 1,023 rows for ever, a size at which the default cuts do not pass, and every row reads `not_identified`. `above_max_state_bytes`, the reason `gmm` and `sarima` give for a buffer at its cap, is not among `garch`'s reasons.
- **Evidence:** `garchmulti.py`, `garchmulti2.py` and `garchmulti3.py`: `T` independent GARCH(1,1) series (omega .05, alpha .08, beta .90; seeds 300 to 315), 12,000 rows, one spec with `T` targets, the newest build:

  | targets in the spec | first served row per target | never started |
  |---|---|---|
  | 1 | 2,048 | 0 of 1 |
  | 4 | 2,048, 2,048, 4,096, 4,096 | 0 of 4 |
  | 8 | 2,048 on seven, 4,096 on one | 0 of 8 |
  | 9 | 2,048 on six, 4,096 on one, 8,192 on one | 1 of 9 |
  | 10 | 2,048 on three, 4,096 on two, 8,192 on three | 2 of 10 |
  | 12 | 2,048 on three, 4,096 on one, 8,192 on two | 6 of 12 |
  | 14 | 2,048 on one, 4,096 on one | 12 of 14 |
  | 15 | 1,024 on one | 14 of 15 |
  | 16 | 1,024 on one | 15 of 16 |
  | 16, `max_state_bytes=2**20` | 1,024 on one, 2,048 on thirteen, 4,096 on two | 0 of 16 |

  The reasons column of the sixteen-target run holds `below_warm_rows` (64 rows) and `not_identified` (11,936) only. The first series starts at row 2,048 in a spec of its own and never as one of nine. From nine targets on, the series that do start wait up to four times as long (8,192) as alone. A side observation from the same table: the fourth series starts at row 4,096 alone or among four, and at row 2,048 among eight, where the cap (2,046 rows a target) stops the doubling; the likely cause is that a sliding buffer is tried more often than a doubling one, which was not traced. If so, the doubling schedule alone costs that series 2,048 rows.
- **How it got here:** the bounded-state rule (2026-11-20) and "every cap on memory is one the caller can raise" (2026-12-12) set the cap per spec; the row-count rule (2026-11-22) made the start a doubling buffer; the halved default cuts (2026-12-01) put the rows a start needs past what a sixteenth of the cap holds. No single step is wrong; together they return nothing.
- **Since:** not run on older builds.
- **A better answer:** size the default cap per target, not per spec (the state after the start is a few hundred bytes a target, so the buffer is the only large term and it is transient); report `above_max_state_bytes` on rows where the buffer is at its cap and the start has failed at that size; and under [DEC-01](#dec-01)'s rule the need for 2,048 rows goes away for the forecast itself.
- **Checked:** run (the newest build), read
- **The lead's note:** Counted under [GAR-05](MODELS.md#gar-05): the same defect, met here from another side. The second run found the damage partial at ten to twelve targets, where it looks like slow starts (8,192 where the series alone gives 2,048). The second run: [confirmed](VERIFICATION.md#v-dec-04).

<a id="dec-05"></a>
#### DEC-05: Inside the tree models a weight is still a count, so one constant weight on every row changes the fit's error by a factor of two to five

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. A weight column in natural units (shares, dollars, a probability) is a plausible setting; the defaults then grow a different and markedly worse or better tree from the same data.
- **Where:** `hoeffding_tree_regressor` and `amf_regressor` at the defaults with `weight=` (the leaf statistics, the grace period and AMF's aggregation; not traced line by line at this commit; the earlier findings KISH-03 and KISH-06 give the lines at `2e0494b`).
- **What happens:** The decision of 2026-12-15 made the default gates scale-free ("multiplying every weight by a constant moves no `min_weight` gate"), and the newest build extends that to the fits: every regression run here gives the same outputs to rounding at weights 0.5, 0.1 and 0.001 as at weight 1 (see "Checked and found sound"). The trees were left on the older reading, where a weight of `c` is `c` rows of evidence in the split schedule, the leaf models and the aggregation.
- **Evidence:** `treew.py`: `streams.linear(n=10000, k=3)`, defaults, a constant weight `c` on every row, error of `pred_y` against the true mean over rows 5,000 on, in noise sds; the newest build (the build of 2026-12-13 is within 0.02 on every cell):

  | model, seed | no weight | c = 0.5 | c = 0.1 | c = 0.001 | c = 10 | c = 1000 |
  |---|---|---|---|---|---|---|
  | `hoeffding_tree_regressor`, 9 | 0.210 | 0.178 | 0.157 | 0.514 | 0.485 | 0.520 |
  | `hoeffding_tree_regressor`, 10 | 0.219 | 0.184 | 0.179 | 0.516 | 0.477 | 0.538 |
  | `amf_regressor`, 9 | 0.400 | 0.253 | 0.250 | 1.197 | 0.508 | 0.510 |
  | `amf_regressor`, 10 | 0.409 | 0.267 | 0.296 | 1.204 | 0.519 | 0.521 |

  `invar.py` gives the largest single-row differences: 1.4 to 4.1 standard deviations of the residual. Two things follow besides the dependence on units: the unit-weight default is not the best point on its own curve (`amf_regressor` errs by 0.40 at weight 1 and 0.25 at weight 0.5), so the weight is acting as a tuning constant; and a factor of 1,000 either way costs a factor of 2.5 to 3.
- **How it got here:** rule 8 (2026-09-12) made `n_eff` a sum of weights in every model, a count at unit weights; the trees' bounds were written on it; the decision of 2026-12-15 moved the default gates to Kish's size and the changelog of the week after cites KISH-01 and KISH-03 as answered by "incremental Kish split scheduling". The growing-weight case of KISH-01 is fixed (see the table below), the constant-weight case is not.
- **Since:** the build of 2026-12-13 at least (earlier builds: see KISH-03).
- **A better answer:** read every count inside the trees (the grace period, the Hoeffding bound's `n`, the leaf models' steps, AMF's learning rate times loss) on Kish's size or on weights normalised by their running mean, so that a constant factor cancels, as the regressions now do.
- **Checked:** run (the newest build and the build of 2026-12-13)
- **The lead's note:** Counted under [FRS-05](MODELS.md#frs-05): the same defect, met here from another side.

<a id="dec-06"></a>
#### DEC-06: The two fixed seeding counts the audit ranked second are still the defaults: a `kmeans` group shorter than 500 rows gets no label at all, where `gmm`'s condition start labels from row 128

- **Kind:** accumulated decision
- **Severity:** Medium. Realistic edge (groups of one session's length); the output is withheld for the whole group.
- **Where:** `kmeans` default `warm_rows = max(k, 500)` and `hmm` `max(k, 1000)` (`docs/records/AUDIT-FIXED-ROWS.md`, rank 2; plan entry 752, open). Only `kmeans` was run.
- **What happens:** every row is withheld with `below_warm_rows` until the buffer holds 500 rows of the group; the count does not depend on how separated the clusters are.
- **Evidence:** `kmeans_groups.py`: 40 groups, three clusters 4 sd apart on one of two features, `n_clusters=3`, `half_life=inf`, the newest build: groups of 80 rows, 100% of rows without a label; groups of 390 rows, 100%; groups of 600 rows, 83.3%. `nullwait.py`: `gmm(n_components=2)` on two clusters 6 sd apart serves from row 128.
- **How it got here:** the row-count rule of 2026-11-22 covered new guards; the counts already in place were listed by the audit of 2026-12-15 and filed as plan entries 751 to 757, of which 751, 753 and 756 are done and 752, 754, 755 and 757 are open.
- **Since:** not run on older builds.
- **A better answer:** plan entry 752's own (seed at each doubling when each cluster's Kish count exceeds its parameters and the seeding has stopped moving), with [DEC-01](#dec-01)'s caution: serve the label of the best current seeding with its uncertainty rather than wait on a test of the cluster count.
- **Checked:** run (the newest build), read
- **The lead's note:** Counted under [SKT-07](MODELS.md#skt-07): the same defect, met here from another side.

<a id="dec-07"></a>
#### DEC-07: One keyword, two yardsticks: the default `min_weight` is read on Kish's size and a `min_weight` the user writes is read on the weight sum, so writing the documented default out changes which rows are served

- **Kind:** accumulated decision
- **Severity:** Low. Recorded and documented in the readiness guide; it misleads only a user who writes the default explicitly or reads the summary file.
- **Where:** rule 8 of the rules file, lines 233-235; `docs/explanation/warm-up-and-readiness.md:28` and `:46` state it; `llms.txt:64` says only that "`min_weight` uses those same units" as `weight_sum`.
- **What happens:** with every row at weight 0.1 the default floor of 6 is met by six rows, and `min_weight=6` by a weight sum of 6: sixty rows without decay, 78 at a half-life of 100.
- **Evidence:** `wgaps.py`, the newest build, 7,800 rows, `half_life=100`, weight 0.1 on every row: `ewridge` withholds 14 rows by default and 78 with `min_weight=6`; `rls` 13 and 78.
- **How it got here:** plan entry 753 kept "a `min_weight` that is given" on rule 8's meaning so that no explicit setting moved.
- **Since:** the change of 2026-12-15.
- **A better answer:** a second keyword for the count (for example a floor on Kish's size by name), so that each keyword has one unit, and one sentence in the summary file.
- **Checked:** run (the newest build), read

<a id="dec-08"></a>
#### DEC-08: `bocpd`'s warm-up compares a computed size with its floor exactly, so a constant weight of 0.1 starts it one row later than weights of 1, 0.3, 0.7 or 0.001 and every later output differs

- **Kind:** implementation
- **Severity:** Low. The differences are small (`p_change` by up to 0.017, `pred_y` by up to 0.17 in the target's units on three streams), but they never wash out, and the case is one the change of 2026-12-15 says it handles.
- **Where:** `bocpd`'s start at the defaults with `weight=`; the tolerance described in the changelog entry for plan entry 753 ("meet a floor within the rounding a computed size carries").
- **What happens:** nine rows of weight 0.1 sum to `0.8999999999999999`, and Kish's size computed from the plain sums is `8.999999999999996` in double precision, a rounding below 9; at 0.3, 0.7 and 0.001 the same arithmetic gives 9 or just above. The start's own comparison was not traced; the run shows the row that opens at weight 1 staying closed at 0.1.
- **Evidence:** `bocpd_w2.py`, the newest build: first served row 9 at weights 1, 0.3 and 0.7, row 10 at weight 0.1 (its `weight_sum` there is `0.9999999999999999`); the prediction at row 40 is `0.19000329078444` in the first three and `0.19046931890406366` at 0.1. `bocpd_w.py`: on three streams of 3,000 rows only `c = 0.1` of eight constants differs, on 2,990 rows.
- **How it got here:** the rules file names "a comparison at the rounding decides a discrete outcome" as a case that matters; the Kish change applied a tolerance in the `min_weight` gate but this start reads its own size.
- **Since:** not established: the build of 2026-12-13 also differs at 0.1, but its floors then read the weight sum, a different mechanism.
- **A better answer:** the same rounding allowance as the `min_weight` gate, in one shared helper used by every comparison of a computed size with a count.
- **Checked:** run (the newest build)
- **The lead's note:** Counted under [CHG-07](MODELS.md#chg-07): the same defect, met here from another side.

<a id="dec-09"></a>
#### DEC-09: "Budgets only tighten" holds in aggregate, but the flagship case has slipped through five reasoned raises: `ewridge` at five features is budgeted 24% above 2.0

- **Kind:** performance, accumulated decision
- **Severity:** Low. Budgets were read, not timed here; the aggregate is sound.
- **Where:** `budgets.toml` (`[[raised]]` entries; `instructions.ewridge_k5`).
- **What happens:** each raise carries a reason and a changelog entry, as the rule asks; the rule's stated aim ("avoid slipping by 5% repeatedly") is met only if the reasons do not themselves repeat.
- **Evidence:** `budgets_hist.py` (reads the file at each release tag): raises recorded 0 at 1.0, 22 at 2.0, 159 at 2.1, 222 at 2.2, 241 now, 179 of them dated December; 26 of 76 instruction budgets were raised three times or more. The fourteen instruction budgets of 1.0 have a geometric mean of 0.77 of their 1.0 values today (`kalman` 0.52, `ew_cov` 0.58). The 48 of 2.0: 1.016, with `ewridge_k5` at 1.24, `bank_ewridge_k5` 1.19, `holt` 1.34, `hmm` 1.36, `ftrl` 0.66. From 2.2 to now: 1.003 over 90 cases, `quantile_refit` 1.15.
- **How it got here:** five raises on `ewridge_k5` (the condition estimate of 2026-10-26, 4.3%, is the first), each for a guard or diagnostic added to the default path.
- **Since:** 2.0.
- **A better answer:** a per-release statement of the cumulative budget of the few headline cases against a fixed reference release, so that reasoned raises are also summed.
- **Checked:** read (the file's history)

### Earlier findings rechecked (DEC)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| KISH-01 (High) | fixed | run, `kish/decay.py`, the build of 2026-12-13 and the newest | under weights growing as `exp(t/300)` and `exp(t/1000)` the regressor and the classifier never split on 2026-12-13 and first split at row 6,250 in the newest build (unit weights: 6,400 and 6,600) |
| KISH-03 (Medium) | stands | run, `treew.py`, `invar.py`, both builds | a constant weight still grows a different tree; here it is sized as accuracy ([DEC-05](#dec-05)), and powers of two do not hold for the regressors either (0.5 moves the error from 0.21 to 0.18) |
| KISH-06 (Medium) | stands | run, the same scripts | the leaf models and `amf_regressor`'s aggregation read the weight as a count or a rate ([DEC-05](#dec-05)) |
| EWR-01 (High) | fixed | run, `firstrows.py`, both builds | `ewridge` first serves at row 14 with an error of 0.94 noise sds; the same defect remains in five other regressions ([DEC-02](#dec-02)) |
| EWR-04 (Medium) | fixed in part | run, `wgaps.py`, `invar.py` | a constant weight of 0.1 or 0.001 moves no default gate of `ewridge`, `rls`, `sgd`, `pa`, `huber`; a `min_weight` that is given still reads the weight's unit ([DEC-07](#dec-07)) |
| RDG-04 (Medium) | worse | run, `wheavy.py`, `wheavy2.py`, `wgaps.py` | the bound is unchanged and `rls` now gates on it too ([DEC-03](#dec-03)) |
| RDG-06 (Low) | fixed | run, `wgaps.py`, `invar.py` | `huber` and `quantile` at weights of 0.001 serve the same rows as at weight 1 |
| GATE-01 (High) | not rechecked | not run | its script needs the `glm` harness of the earlier round; the changelog cites it as answered |
| VOL-02 (Medium to High) | not rechecked | read | read only: its repair (the kurtosis factor in the start's test) is part of the long waits of [DEC-01](#dec-01) under `dist="normal"` with heavy tails (two of ten t(5) streams never start in 8,192 rows) |

### Checked and found sound (DEC)

- Chunk invariance (rule 3): one chunk against chunks of 97 rows, every float field and the null pattern identical to the bit, on 22 kinds at the defaults (`ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `expectile`, `sgd`, `pa`, `ftrl`, `krls`, `glm`, `ar`, `holt`, `garch`, `ew_cov`, `pca`, `bocpd`, `hoeffding_tree_regressor`, `amf_regressor`, `isotonic`, `half_space_trees`); `invar.py`, the newest build.
- Weight 0 (rule 9): 600 rows of weight 0 with wild values inserted at random places in 3,000 rows, on a row clock, leave every output of the other rows identical to the bit on the same 22 kinds; `invar.py`.
- A constant weight on every row (0.5, 0.1, 0.001) leaves the outputs of every regression, `glm`, `ar`, `holt`, `garch`, `ew_cov`, `pca`, `isotonic` and `half_space_trees` unchanged to rounding (at most 4e-12 of the output's spread) in the newest build. On 2026-12-13 `rls`, `sgd`, `pa`, `ftrl`, `krls` and `glm` moved by 0.2 to 3 standard deviations and the default gates of eleven kinds moved; `invar.py`, both builds. The trees and `bocpd` are the exceptions ([DEC-05](#dec-05), [DEC-08](#dec-08)).
- Rule 8's convention after a gap (the weight decays although `sgd`'s and `pa`'s coefficients do not): the rows the default floor withholds after an overnight gap are not as good as the served ones. For `sgd` their fit errs by 0.62 to 1.16 noise sds against 0.34 to 0.53 for served rows (two streams, three settings), which is consistent with its step growing again after the gap; for `ewridge` 1.07 to 6.17 against 0.31 to 0.49; for `pa`, the weakest case, 1.18 to 1.48 against 1.12 to 1.14. The withholding (up to 3.3% of rows on a session clock, none after a gap when `gap_cap` is two half-lives) is earned; `gapserve.py`, `wgaps.py`, the newest build.
- The budget rule in aggregate: the instruction budgets of 1.0 are 23% lower today and the 90 of 2.2 are unchanged in geometric mean (1.003); `budgets_hist.py` (read, not timed).
- The default floor after 2026-12-15 on unit weights under decay: the first served row of `sgd`, `pa`, `ftrl`, `huber`, `quantile` is row 7 in both builds on the canonical stream (6 unknowns), as the changelog says; `gates.py`.

### Leads not confirmed (DEC)

- `pa` and `ftrl` at the defaults err, late in the canonical linear stream, by 1.12 and 1.25 noise standard deviations against the true mean, where `ewridge`, `rls` and `sgd` err by 0.085 (`gates.py`, three builds, rows after 3,000 of 6,000; unit noise, signal sd 1.58). On the 80-row groups of `firstrows.py`, `ftrl` errs by 1.48 on rows 40 to 79, where the featureless running mean errs by 1.64 and `ewridge` by 0.35: it has hardly learned. A default step or aggressiveness that does not suit a noisy regression would explain both; the gradient models' own defaults would settle it. Not pursued here.
- `garch`: one series starts at row 4,096 in a spec of its own and at row 2,048 as one of eight targets (`garchmulti.py`). If the cause is that a buffer at its cap is tried at every row, the doubling schedule is a row count in disguise; the start's try schedule in `crates/rheon-core/src/garch/series.rs` would settle it.
- `hmm`'s default seeding buffer of `max(k, 1000)` rows was read, not run; a group shorter than 1,000 rows should get nothing, as `kmeans` does under 500.
- The decision that a new option defaults to off "so no existing output moves" (2026-11-20) was not followed through: which corrective options are off by default, and what the defaults give without them, was not listed.
- The 97 recorded cases where a saved state continues differently (44 at 2.1.0, 80 at 2.2.0, 97 now; schema 67 at 2.0.0, 76 now) were counted, not run.
- "Call the platform's math library" needs a second platform to test and was not.

<a id="area-dfl"></a>
## Defaults: every default, how it moved, and what the stack does now (DFL)

### Coverage (DFL)

Read: the keyword defaults of every builder from 0.5.0 to `bf97942` (the Python signatures, 932 keywords over 66 model builders at `bf97942`); the repository's own snapshot of resolved defaults (`tests/api_surface.txt`, section "resolved defaults") at 1.0.0, 1.3.0, 1.6.0, 2.0.0, 2.1.0, the commits of 2026-12-11 and 2026-12-13, 2.2.0 and `bf97942` (`surface_history.py`); `crates/rheon-polars/src/defaults.rs` (the head), `spec/pinned.rs:1780-1850`, `stream/build.rs:685-705`, the head of `crates/rheon-core/src/rls.rs`, parts of `sgt.rs`, `fm.rs`, `leaf_linear.rs`, and the builder docstrings of `rls`, `sgd`, `pa`, `fm`, `sgt_regressor`, `tobit`, `amf_regressor`.

Ran, under the newest build and the build of 2026-12-13 (and the three older builds where named): `resolved.py` (every kind built from the registry's minimal arguments, its state exported as JSON, the pinned defaults and every configuration field read back; five builds); `units.py` (19 regression models with only `targets`, `features`, `clock`, `half_life`, `gap_cap`, on one linear stream in eight unit systems, against an exact exponentially weighted least squares in numpy); `units2.py` (14 count, binary and class models, four feature-unit systems); `sess.py` (regular clock, session clock with overnight and weekend gaps, and the session clock in milliseconds); `wunits.py` (the weight column in three units); `scale_sweep.py` (all 66 kinds at the registry's minimal arguments, with every data column multiplied by 1e-4 and 1e4, each float output tested for being a clean power of the factor; newest build); `docdefaults.py` (519 docstring statements "default X" against the resolved value, 351 comparable); `check_notice.py`; and one script for each finding. The earlier findings' own scripts were rerun from `old/`.

Not covered: the 2.2.0 build was not available, so "since" is stated from the builds of 2026-12-11 to 2026-12-13 and the newest only. The covariance, volatility, sketch, clustering, regime and change-point families were covered by `resolved.py` (what their defaults resolve to and how that moved) and by the one common-scale sweep, not by an accuracy run against a reference. Classifier trees were not run with a weight column. Group, `embargo`, `label_clock` and window keywords were not combined with the unit runs. One seed per unit run (the differences reported are orders of magnitude, or exact).

### How this area got here (DFL)

Growth. The builders had 214 keywords over 21 models at 0.5.0, 250 over 22 at 1.0.0 (2026-10-13), 267 at 2.0.0 (2026-11-20), 597 over 47 at 2.1.0 (2026-12-05), 657 over 49 at 2.2.0 (2026-12-17) and 932 over 66 at `bf97942` (helper functions and the generic wrappers left out). 429 of the 932 are `None` in the signature and resolved on the Rust side or from the data. The project knows this: since the review of 2026-10-06 (`crates/rheon-polars/src/defaults.rs`, head) a function reads the resolved defaults off the bank's own build of a spec, and `tests/api_surface.txt` renders what every kind resolves to, so "a default that moves is a diff there". That snapshot grew from 484 keys at 1.0.0 to 1,739 at `bf97942`. Schema 74 (first seen in the build of 2026-12-13) additionally pins the resolved defaults into each saved state.

How the values moved. Within one key the snapshot shows few moves: between 1.0.0 and 2.1.0 five (`corrchange`'s permutation cadence 50 to 20 rows, `hmm`'s warm rows 50 to 1,000, `quantile`'s scale from rms to MAD, `bocpd`'s and `marginal`'s warm-up from a row count to a condition). Nearly all the movement is after 2.1.0 and follows the review of 2026-12-11: between the builds of 2026-12-11 and 2026-12-13, `resolved.py` shows the absolute constants that review reported being replaced by data-relative rules (`ewridge`, `huber`, `quantile` ridge "relative 1e-06"; `bandit` `alpha` 1.0 to "auto" with standardised features; `ftrl` `l2` 1.0 to 0 and `standardize` on; `gmm` `reg_covar` 1e-6 to "scale"; `half_space_trees` limits (0, 1) to learned; the regression tree's `radius` 0.25 to "auto"; `krls` `gamma = 1/k` to learned scales; `bocpd`'s mean prior 1.0 to 0.01; `ewridge`'s default `min_weight` floor, the number of unknowns, to 0 behind a noise gate at `sqrt(2)`). Between 2026-12-13 and the newest build: `rls` and `kalman` took the same noise gate in place of that floor; `quantile_eps` went 0.2 to 1e-6; `huber`'s refit became adaptive; `rcov`'s `iv_floor` 0.05 became a pilot estimate; and plan entries 753 and 788 (2026-12-15 to 2026-12-19) restated every weight-denominated default of the linear and gradient models in "rows of the stream's own mean weight". The builds of 2026-12-11 and the two of 2026-12-12 resolve identically.

What the sum does now. For the models that review touched, the defaults are now right in the sense that matters here: `ewridge`, `huber`, `quantile`, `expectile`, `kalman` and `sgd` (squared loss) give the same predictions, to 1e-11 of a noise standard deviation, when the features are multiplied by 1e-6 to 1e3 or shifted by 1,000, when the target is multiplied by 1e-8 to 1e8, when the weight column is multiplied by 1e-6 or 1e6 and when the clock is restated in milliseconds; `glm`, `ftrl`, `multinomial` and `ordinal` give the same probabilities in every feature unit tried; `ewridge`, `expectile`, `kalman` and `sgd` match the exact weighted least squares (ratio 1.00); and nothing is withheld past the first 0.4% of a 12,000-row stream. That is a real change from the build of 2026-12-13, where seven of these models withheld every row when the weights were in small units.

The repairs were made model by model, on the models a finding named, and each repair fixed the unit the finding was about. What is left is the complement, and the newest models reopen the class. (1) `rls` kept its absolute prior when `ewridge` lost its own, and then had the *weights'* unit of that prior fixed with new machinery while the *features'* unit stayed ([DFL-01](#dfl-01)). (2) The step that `sgd` was given for a half-life under squared loss is applied to every loss ([DFL-03](#dfl-03), and the same shape in `huber`, [DFL-08](#dfl-08)). (3) The models added between 2026-12-19 and 2026-12-22 came in with constants copied from a reference package: `fm` with a constant step of 0.01 on raw features, which is the default `sgd` had lost six days before ([DFL-02](#dfl-02)); `sgt_regressor` with a split penalty in the target's squared unit ([DFL-04](#dfl-04)); `tobit` with a limit of 0 nobody asked for ([DFL-07](#dfl-07)). (4) The rule that a weight's unit carries no information was applied to the linear and gradient family and not to the six tree and rule regressors ([DFL-05](#dfl-05)). (5) `pa`'s cap was documented as being in the target's unit rather than changed ([DFL-06](#dfl-06)). The snapshot of resolved defaults cannot see any of this: it records that `delta` is 1.0 and `gamma` is 1.0, and both have been stable since they were written. A constant that never moves is exactly what a diff-based guard passes. There is no test that runs every kind on the same data in two units; `units.py` here is 118 lines and finds five of the eight findings below.

### Findings (DFL)

<a id="dfl-01"></a>
#### DFL-01: `rls`'s default prior `delta = 1.0` is in the features' squared units, so features in small units or far from zero get a fraction of their slope, for the whole stream when nothing decays

- **Kind:** accumulated decision, theory
- **Severity:** High. At the defaults, on features at the scale of a return (1e-3) and `half_life = inf`, the fitted slope is 1.9% of the true one after 20,000 rows and the prediction error is 2,400 times the exact fit's; nothing is withheld and nothing warns.
- **Where:** `crates/rheon-polars/src/stream/build.rs:698` (`delta: delta.unwrap_or(1.0)`); `crates/rheon-core/src/rls.rs:41-47` ("Its unit is the features' squared, summed"); `python/rheon/_spec.py:2351-2357` (the `delta` keyword, "default `1.0`").
- **What happens:** `rls` starts from `A_0 = delta * I` and fits `beta = A^-1 b` with `A <- lam A + w z z'`. The prior is a ridge on every coefficient, the intercept included, in the raw coordinates of `z`. A feature of spread `s` adds `s^2` a row to its diagonal entry, so the prior is outweighed only when `n_eff * s^2 >> delta`: after about 1 row at `s = 1`, 1e6 rows at `s = 1e-3`, 1e8 rows at `s = 1e-4`. Under a half-life `h` the prior fades as `2^(-t/h)` and the slope is free after about `log2(delta / (1.44 h s^2))` half-lives plus a few (17 half-lives at `h = 500`, `s = 1e-3`); with `half_life = inf` it never fades. The same happens to features far from zero: for features with a common level `L` the raw direction `(1, -1/(kL), ...)` carries only `n s^2 / (k L^2)` of information, so the prior holds the combination "intercept minus slopes times level" for `k L^2 / s^2` rows, and the slopes absorb the error.
- **Evidence:** `rls_units.py` (newest build and the build of 2026-12-13, identical numbers). `y = 0.3 + z @ [1, 0.5, -1] + 2 e`, 20,000 rows, `z` standard normal; the features fed are `z * s` or `z + L`. Only `targets`, `features`, `clock`, `half_life`, `gap_cap` are given. Reference: an exact exponentially weighted least squares in numpy; `ewridge` at its defaults and `rls` with `delta = 1e-9` both reproduce it (ratio 1.00 in every row of the table).

  | features fed | half_life | slope on x1 / truth at rows 500, 2,000, 5,000, 10,000, 19,999 | MSE of pred against the true mean, rows 2,000 on, over the exact fit's |
  |---|---|---|---|
  | `z` | 500 | 1.07, 1.04, 1.06, 0.99, 1.03 | 1.00 |
  | `z * 1e-2` | 500 | 0.07, 0.53, 1.04, 0.99, 1.03 | 1.97 |
  | `z * 1e-3` | 500 | 0.001, 0.011, 0.43, 0.99, 1.03 | 24.2 |
  | `z * 1e-4` | 500 | 0.000, 0.000, 0.007, 0.87, 1.03 | 54.7 |
  | `z * 1e-2` | inf | 0.05, 0.17, 0.34, 0.49, 0.66 | 692 |
  | `z * 1e-3` | inf | 0.001, 0.002, 0.005, 0.010, 0.019 | 2,432 |
  | `z * 1e-4` | inf | 0.000, 0.000, 0.000, 0.000, 0.000 | 2,485 |
  | `z + 100` | inf | 0.88, 0.88, 0.88, 0.87, 0.89 | 51 |
  | `z + 1000` | inf | 0.88, 0.87, 0.85, 0.83, 0.82 | 92 |
  | `z + 1000` | 500 | 0.88, 0.91, 0.91, 0.99, 1.03 | 2.14 |

  The exact fit's excess error is the estimator's own sampling variance, so the last column is the error in units of the squared standard error of the prediction: every row above 1.1 is past the 0.1 standard-error line, most by orders of magnitude. No row is withheld (0.0% null in every case): the noise gate serves the fit. `check_notice.py`: on the `z * 1e-3`, `half_life = inf` case no Python warning is raised and `bank.check()` returns an empty table.
- **How it got here:** (1) The keyword was `ridge` until plan entry 195 renamed it `delta` on 2026-10-07 (commit `ca134788b`) to stop it being read as `ewridge`'s ridge; the value 1.0, the textbook start `P_0 = I`, stayed. (2) The review of 2026-12-11 found the same defect in `ewridge` (its absolute `ridge = 1e-6`, finding EWR-02) and the commit of 2026-12-13 (`e14020806`) made the default ridge of `ewridge`, `huber` and `quantile` relative to each feature's own spread. `rls` was not in that change. (3) Plan entry 788 (commit `e65ae754f`, 2026-12-19) then made `delta` free of the unit of the *weights* ("a count of rows of the stream's own size"), with a lazily re-sized prior held in the factor by hyperbolic rotations; `rls.rs:49-75` records the measurement. The unit of the *features*, which is the one that differs between users' data, was left absolute. The module now carries the machinery of a scale-free prior and still gives a different model for the same data in other units. The builder's own example sets `delta = 1e-3` "weak prior outweighed by rows" on unit-scale features, which is the workaround written into the documentation.
- **Since:** every build checked (the build of 2026-12-11 has the same default; run under the build of 2026-12-13 and the newest).
- **A better answer:** state the prior in rows of each coordinate's own scale, as `ewridge`'s `ridge_scale = "sum"` with a relative ridge would: `A_0 = delta * m * diag(1, s_1^2, ..., s_k^2)` with `s_j^2` the feature's running variance about its mean, and no penalty on the intercept (or a penalty in centred coordinates), so that `delta` is "this many rows' worth of doubt about a standardised slope". The re-sizing machinery of plan entry 788 already rotates a changed diagonal in and out. Short of that, a default of `delta` many orders smaller (the Givens form does not need the prior for stability once `k_total` rows are in) and a notice when a feature's `n_eff * s^2` is below `delta`.
- **Checked:** run (newest build, build of 2026-12-13); read (`rls.rs`, `build.rs`, the builder).
- **The lead's note:** Counted under [SLV-01](MODELS.md#slv-01): the same defect, met here from another side.

<a id="dfl-02"></a>
#### DFL-02: `fm` at its defaults takes a constant step of 0.01 on raw features and a raw target, so outside unit scale it serves predictions that are thousands to millions of noise standard deviations off, or learns nothing

- **Kind:** accumulated decision, implementation
- **Severity:** High. A user who writes only `targets`, `features`, `clock`, `half_life`, `gap_cap` and features with a spread of 3 gets predictions 1,790 noise standard deviations from the truth on average, served on every row, with no reason code.
- **Where:** `python/rheon/_spec_fm.py:81` (`learning_rate`, "Default `0.01`"), `crates/rheon-core/src/fm.rs:141` (`learning_rate: 0.01`), `fm.rs:559-608` (the gradient is the residual times the raw feature, clipped at `clip_gradient = 1e3` a coordinate); no `standardize` keyword exists.
- **What happens:** One plain gradient step a row with a constant rate. The linear part is stable only while `learning_rate * sum(x_j^2)` is below 2 and the pair terms tighten that to a fourth power of the features' scale; the residual enters in the target's unit, so the same rate is a different rate in other units of `y`. Above the stability edge the coordinates run to what the clip allows; below a scale of about 0.1 the step is too small to move in any stream length a half-life allows. Neither features nor target are standardised, although `sgd` in the same file standardises by default.
- **Evidence:** `fm_units.py`, newest build. `y = 0.3 + z @ [1, 0.5, -1] + 2 e`, 20,000 rows, features fed as `z * s`, target as `y * c`; `n_factors = 2`, `half_life = 500`. RMSE of `pred` (put back in base units) against the true mean over rows 4,000 on, in noise standard deviations; the exact fit and `sgd` at its defaults score 0.057 in every row.

  | features `s` | target `c` | `fm` RMSE / noise sd | largest abs(pred) / noise sd | null % |
  |---|---|---|---|---|
  | 1 | 1 | 0.149 | 3.3 | 0.0 |
  | 0.1 | 1 | 0.289 | 2.6 | 0.0 |
  | 0.01 | 1 | 0.750 (the signal's own sd: nothing learned) | 0.45 | 0.0 |
  | 3 | 1 | 1,790 | 24,900 | 0.0 |
  | 10 | 1 | 22,100 | 300,000 | 0.0 |
  | 100 | 1 | 2,140,000 | 35,900,000 | 0.0 |
  | 1 | 1e-4 | 18.2 | 276 | 0.0 |
  | 1 | 100 | 2.0 | 53.5 | 0.0 |

  Even at unit scale the mean squared error is 6.9 times the exact fit's (0.149 against 0.057 in RMSE) on a stream with no interactions. In `units.py` the mixed-unit case (features times 1, 1e-3, 1e3) scores 1.1e13 times the exact fit's squared error. The only `withheld_reason` ever written is `below_min_weight` on the first rows; with features times 10, no warning is raised and `bank.check()` returns an empty table (`check_notice.py`).
- **How it got here:** `sgd`'s default step was a constant 0.01 until the review of 2026-12-11 reported that it was "tied to neither the half-life nor the number of features"; commit `7de810e7d` (2026-12-13) gave `sgd` a decay-matched step under a half-life, and `sgd`'s `standardize` has been `True` by default since 1.0.0. `fm` was added six days later (plan entry 813, commit `d69d0843d`, 2026-12-19) "fitted by one gradient step a row as `sgd` is", with `learning_rate = 0.01`, `schedule = "constant"`, `n_factors = 10` and `init_std = 0.1`: the defaults of the reference package's factorization machine (its signature in the test environment reads `n_factors=10`, `intercept_lr=0.01`), not `sgd`'s. The weight's unit *was* handled (`fm.rs:764`, the own-size rule of plan entry 788); the data's was not.
- **Since:** new in the newest build (the model did not exist on 2026-12-13).
- **A better answer:** reuse `sgd`'s scaler (features and target over their running spreads, coefficients reported in raw units) and `sgd`'s default step rule; a factorization machine is the model for which standardisation matters most, because the pair terms square every unit. Until then, refuse or warn when a feature's running second moment times `learning_rate` passes the stability edge.
- **Checked:** run (newest build); read (`fm.rs`, the builder).
- **The lead's note:** Counted under [GRA-05](MODELS.md#gra-05): the same defect, met here from another side.

<a id="dfl-03"></a>
#### DFL-03: `sgd`'s default step under a half-life is matched to squared loss; under `loss="logistic"` on rare events the fit stays at a fifth of its slopes and predicts 4.7 times too many events after 20 half-lives

- **Kind:** accumulated decision, theory
- **Severity:** High. `sgd(loss="logistic", half_life=...)` is an ordinary configuration; on a 1.6%-event stream its mean prediction is 4.74 times the true mean probability and its squared error 114 times `glm`'s, with no row withheld. The build of 2026-12-11 was 40 times better on the same stream.
- **Where:** `crates/rheon-polars/src/spec/pinned.rs:1790-1845` (`sgd_decay_default`: `inv_scaling`, `learning_rate = 1`, `power = 1` whenever neither is given and the decay is finite, whatever the `loss`); `python/rheon/_spec_gradient.py:135-150` ("so steady-state gain matches `1 - lam`").
- **What happens:** In standardised coordinates the step is `g_t = 1 / (1 + lam * W_t)`, which tends to `1 - lam`. For squared loss the curvature of the loss is 1, so this is the exact recursive least squares gain and the fit has the memory the half-life states (ratio 1.00 against the exact fit in `units.py`). For another loss the recursion contracts by `1 - g_t * c` a row, where `c` is the loss's curvature: `p (1 - p)` for the logistic loss (at most 1/4, about 0.016 at 1.6% events), the mean for the Poisson loss, the share of rows inside the cut for Huber's. So the memory is `half_life / c`: four half-lives at best for a logistic fit, 62 at 1.6% events. Worse, in the early phase `g_t ~ 1/t` the error shrinks only like `t^(-c)`, which for `c = 0.016` is a factor 0.84 over 40,000 rows, so the fit never gets from its start at `p = 0.5` to the base rate.
- **Evidence:** `sgd_logistic.py`, 40,000 rows, `half_life = 2000`, four standard normal features, truth from the canonical logistic and Poisson streams. `glm` is the library's own likelihood fit.

  | stream | model | slope on x1 / truth at rows 1,000, 4,000, 10,000, 20,000, 39,999 | mean pred / mean true | MSE of p x 1e4 |
  |---|---|---|---|---|
  | logistic, 31% events | `glm` | 1.21, 1.02, 1.00, 0.96, 0.97 | 1.002 | 1.36 |
  | | `sgd` default step | 0.85, 0.85, 0.86, 0.88, 0.93 | 1.052 | 8.89 |
  | | `sgd`, `inv_scaling`, `learning_rate=4` | 1.24, 1.08, 1.03, 0.98, 0.98 | 0.999 | 1.08 |
  | logistic, 1.6% events | `glm` | 0.92, 1.11, 0.86, 0.87, 1.06 | 1.062 | 0.36 |
  | | `sgd` default step | 0.21, 0.19, 0.18, 0.19, 0.21 | 4.742 | 41.2 |
  | | `sgd`, `schedule="adagrad"` | 0.19, 0.41, 0.60, 0.76, 0.96 | 1.151 | 0.62 |
  | Poisson, mean 0.05 | `glm` | 0.70, 1.16, 0.80, 1.25, 1.32 | 0.973 | 0.61 |
  | | `sgd` default step | 0.11, 0.19, 0.23, 0.38, 0.50 | 1.559 | 14.3 |
  | Poisson, mean 1.9 | `glm` / `sgd` default | (both near 1) | 1.001 / 1.001 | 18.9 / 41.4 |

  The same script under the build of 2026-12-11 (constant 0.01 for every loss): 1.6% events, slope 0.93 of the truth at the last row, mean prediction 1.28 times, MSE 1.03; 31% events, MSE 7.2; Poisson mean 1.9, MSE 1,641. So the change of 2026-12-13 repaired the Poisson stream whose mean is near 1 and made the rare-event streams 40 times worse. Over five seeds of the rare-event stream (`sgd_logistic_seeds.py`, newest build) the default step's mean prediction is 4.57 to 4.87 times the true mean and its MSE x 1e4 39.1 to 42.6, against `glm`'s 0.92 to 1.10 and 0.35 to 0.78.
- **How it got here:** (1) a constant 0.01 for every loss, up to the build of 2026-12-11; (2) the review of 2026-12-11 reported it (GLM-03) on squared loss; (3) commit `7de810e7d` (2026-12-13) replaced it under a finite half-life by the gain that is exact for squared loss, keyed on `schedule` and `learning_rate` being absent and not on `loss`; the pinned-default record (`pinned.rs:1791`) cites that finding as the reason. The rule was right for the case it was written for and was inherited by the five other losses.
- **Since:** the build of 2026-12-13 (the build of 2026-12-11 has the constant step).
- **A better answer:** divide the gain by a running estimate of the loss's curvature in the standardised coordinates (the decayed mean of `p (1 - p)`, of the fitted mean, of the indicator "inside the cut"): one scalar a target, which makes the half-life mean the same thing for every loss and is the diagonal Gauss-Newton step. `learning_rate = 4` (one over the largest logistic curvature) already beats `glm` on the balanced stream above. Until then the default for non-squared losses should be `adagrad` (0.62 against 41.2 on rare events) and the docstring should say the decay-matched step holds for `loss="squared"` only.
- **Checked:** run (newest build, builds of 2026-12-13 and 2026-12-11); derived (the contraction rate); read (`pinned.rs`).
- **The lead's note:** Counted under [GRA-01](MODELS.md#gra-01): the same defect, met here from another side.

<a id="dfl-04"></a>
#### DFL-04: `sgt_regressor`'s default `gamma = 1.0` is a penalty in the target's squared unit, so on a target in small units the tree never splits and predicts a constant for the whole stream

- **Kind:** accumulated decision, implementation
- **Severity:** High for targets in small units (a return in decimals), none for large ones. At a target scale of 0.01 and below the prediction takes one distinct value over the last 10,000 rows and misses the whole signal; nothing is withheld.
- **Where:** `python/rheon/_spec_sgt.py:116-118` and `:301-303` (`lambda_value` default 0.1, `gamma` default 1.0), `crates/rheon-core/src/sgt.rs:705` (`penalty = 2.0 * gamma / total_w`, added to the expected change of the loss).
- **What happens:** A split or a step is taken when the expected change of the squared error plus `2 gamma / W` is significantly below 0. The loss is in the target's squared unit and `gamma` is a pure number, so a split must gain more than `2 / W` in those units: with a target of spread `c` the gain is at most of order `c^2` a row, and no leaf of fewer than about `2 / c^2` rows can split (20,000 rows at `c = 0.01`, 2e8 at `c = 1e-4`). `init_pred = 0.0` is likewise a level in the target's unit; `lambda_value` is added to the mean second derivative, which is a constant for squared loss, and has no unit. For the classifier the loss is a log-likelihood and the penalty has no unit.
- **Evidence:** `sgt_units.py`, newest build. `y = 2 * 1{x1 > 0} + |x2| + 0.5 e` (signal sd 1.17), 30,000 rows, target fed as `y * c`, only `targets`, `features`, `clock`, `gap_cap` given. Over the last 10,000 rows, in base units:

  | target unit `c` | default: RMSE against the true mean | sd of pred | distinct values of pred | with `gamma = c^2`: RMSE | `hoeffding_tree_regressor`: RMSE |
  |---|---|---|---|---|---|
  | 1 | 0.164 | 1.153 | 27 | 0.164 | 0.115 |
  | 0.1 | 0.354 | 1.098 | 6 | 0.164 | 0.115 |
  | 0.01 | 1.163 | 0.000 | 1 | 0.164 | 0.115 |
  | 1e-4 | 1.163 | 0.000 | 1 | 0.164 | 0.115 |
  | 10 | 0.146 | 1.157 | 28 | 0.164 | 0.115 |
  | 1,000 | 0.145 | 1.157 | 27 | 0.164 | 0.115 |

  Scaling `gamma` by hand reproduces the unit-scale output exactly in every unit, which identifies the constant. No warning is raised and `bank.check()` returns an empty table on the target times 1e-4 (`check_notice.py`). In `units.py` the same model on the linear stream scores 60 times the exact fit's error at unit scale and 177 times (the signal's whole variance) with the target times 1e-4.
- **How it got here:** the model was added on 2026-12-19 (plan entry 619, commit `335c9d800`) with the reference package's constants: its `SGTRegressor` signature in the test environment reads `delta=1e-07, grace_period=200, init_pred=0.0, lambda_value=0.1, gamma=1.0`, and the builder's defaults are the same five numbers. Six days earlier the regression tree next to it had its absolute `radius = 0.25` replaced by a learned one for the same reason (earlier finding TREE-03), and `sgt`'s own `radius` was made "auto"; the loss-side constants were not looked at.
- **Since:** new in the newest build.
- **A better answer:** state `gamma` in units of the target's running variance (the loss change is compared with `2 gamma s_y^2 / W`), and start `init_pred` at the running mean. `hoeffding_tree_regressor`, whose split test is a ratio of variances, is unit-free in the same run and more accurate at every scale.
- **Checked:** run (newest build); read (`sgt.rs:690-730`).
- **The lead's note:** Counted under [FRS-02](MODELS.md#frs-02): the same defect, met here from another side.

<a id="dfl-05"></a>
#### DFL-05: the six tree and rule regressors still change with the unit of the weight column, after the linear and gradient models were made free of it

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. A weight column in other units (shares, notional, a count) is a plausible setting; the squared error moves by a factor of 1.2 to 10 and the predictions by 1 to 5 noise standard deviations.
- **Where:** `crates/rheon-core/src/leaf_linear.rs:445` (`raw_g = 2.0 * (y_hat - y) * w`) and `:512` (`ew = eta * w`): the leaf perceptron's step is multiplied by the raw weight; `sgt.rs:701-705` (a split needs a raw weight sum above 1.0, and `gamma` is divided by the raw weight sum); defaults `leaf_learning_rate = 0.01`, `pred_learning_rate = 0.01`, `gamma = 1.0`. `amf_regressor`'s dependence was measured, not read.
- **What happens:** Plan entries 753 and 788 (2026-12-15 to 2026-12-19) made the weight-denominated defaults of the linear and gradient models (`rls`'s prior, `krls`'s ridge, the steps of `pa`, `ftrl` and `sgd`, the default `min_weight` floor) read a row's weight "over the rows' decayed mean weight"; the run below shows which models are now free of the weight's unit. The tree and rule models were not included: a leaf's linear model takes a gradient step of `learning_rate * w`, so weights of 1e-6 freeze it and weights of 1e6 drive it into its guards; `sgt`'s split test compares a raw weight sum with constants.
- **Evidence:** `wunits.py`. The linear stream of [DFL-02](#dfl-02), 12,000 rows, weights lognormal(0, 1) given as `w`, `w * 1e-6`, `w * 1e6`; everything else at the defaults. MSE of pred against the true mean (rows 4,000 on) over the exact weighted fit's:

  | model | `w` | `w * 1e-6` | `w * 1e6` | largest pred difference from the `w` run, noise sds |
  |---|---|---|---|---|
  | `hoeffding_tree_regressor` | 15.9 | 29.0 | 31.7 | 2.5, 3.7 |
  | `hat_regressor` | 18.8 | 27.4 | 32.4 | 2.7, 5.2 |
  | `amrules` | 17.7 | 59.4 | 71.1 | 3.4, 4.8 |
  | `sgt_regressor` | 21.6 | 69.1 | 219.2 | 1.7, 4.5 |
  | `amf_regressor` | 20.7 | 55.9 | 29.7 | 3.3, 1.1 |
  | `arf_regressor` | 7.8 | 9.5 | 7.0 | 2.4, 1.9 |
  | `ewridge`, `rls`, `huber`, `quantile`, `expectile`, `kalman`, `sgd`, `pa`, `tobit`, `fm`, `knn_regressor` | same | same | same | below 3e-14 |
  | `krls` | 7.40 | 7.39 | 7.39 | 0.0025 |

  Under the build of 2026-12-13 the same run withheld every row (`below_min_weight`) for `rls`, `huber`, `quantile`, `expectile`, `kalman`, `sgd` and `pa` at `w * 1e-6`; that is repaired. For the two trees that build has, the three numbers are the same to 1% (`hoeffding_tree_regressor`) or exactly (`amf_regressor`).
- **How it got here:** an earlier finding (TREE-07, 2026-12-11) reported that `grace_period` counted raw weight; the trees' split bound was moved to Kish's size. The weight-unit rule of plan entry 788 was then written for the models whose defaults had been reported (`rls`'s prior, `krls`'s ridge, `pa`, `ftrl`, `sgd`), and the four tree and rule models added on 2026-12-19 to 2026-12-22 reuse the older leaf code.
- **Since:** the build of 2026-12-13 at least, for `hoeffding_tree_regressor` and `amf_regressor`.
- **A better answer:** apply the own-size rule in `leaf_linear.rs` (step `learning_rate * w / u`, `u` the leaf's or the tree's decayed mean weight) and in `sgt`'s sums, and add the three-unit weight run to the sweeps that every kind passes.
- **Checked:** run (newest build, build of 2026-12-13); read (`leaf_linear.rs:429-540`).
- **The lead's note:** Counted under [FRS-05](MODELS.md#frs-05): the same defect, met here from another side.

<a id="dfl-06"></a>
#### DFL-06: `pa`'s default cap `c = 1.0` is in the target's unit, so the default mode is three different algorithms depending on how the target is scaled, and none of them is close to the fit

- **Kind:** accumulated decision
- **Severity:** Medium. The squared error of the default against the exact fit's runs from 4.3 to 412 times with the target's unit alone; on a target in small units `"pa1"` is silently the uncapped `"pa"`.
- **Where:** `python/rheon/_spec_gradient.py:857-862` ("Default `1.0` ... target units alone under `standardize = True`"); resolved `c = 1.0`, `eps = 0.01`, `mode = "pa1"` in every build.
- **What happens:** `"pa1"` caps the step `tau` at `c`. The docstring states the unit; the default does not follow it. With a target spread far below 1 the cap never binds and every row is fitted exactly (the algorithm follows the noise); far above 1 it always binds and the fit crawls.
- **Evidence:** `pa_units.py`, newest build, the linear stream of [DFL-02](#dfl-02) with the target times a unit, `half_life = 500`. MSE of pred against the true mean over the exact fit's (the noise variance is 310 on this scale):

  | target unit | default | `c = 1.0 * unit` | `c = 0.01 * unit` | `mode = "pa"` |
  |---|---|---|---|---|
  | 1e-4 | 411.6 | 249.1 | 4.3 | 411.6 |
  | 1e-2 | 411.6 | 249.1 | 4.3 | 411.6 |
  | 1 | 249.1 | 249.1 | 4.3 | 411.6 |
  | 100 | 4.3 | 249.1 | 4.3 | 411.6 |
  | 1e4 | 86.8 | 249.1 | 4.3 | 411.6 |

  At unit scale the default adds 0.8 of the noise variance to every prediction; the same model with the cap at 0.01 of the target's unit adds 0.014. `eps`, by contrast, is stated in the target's own spread and is unit-free (plan entry 202).
- **How it got here:** `c = 1.0`, `mode = "pa1"` are the reference packages' defaults for a passive-aggressive regressor. Plan entries 202 and 207 restated `eps` in units of the target's spread after a measured failure; plan entry 788 restated the row weight in the step; `c` kept its absolute unit and the docstring was written to say so.
- **Since:** every build checked.
- **A better answer:** read `c` in units of the target's running spread, as `eps` is, with a default near 0.01 to 0.05 (to be measured on more than this one stream); or make `average = True` the default, which on this stream brings the default to 1.4 to 2.0 times the exact fit's error for units up to 100.
- **Checked:** run (newest build; `units.py` under the build of 2026-12-13 gives the same three numbers).
- **The lead's note:** Counted under [GRA-06](MODELS.md#gra-06): the same defect, met here from another side.

<a id="dfl-07"></a>
#### DFL-07: `tobit` with no limit given censors at 0, so a target that goes below zero is fitted as if every negative value were a censored one, without a notice

- **Kind:** accumulated decision
- **Severity:** Low. The default is documented and is the reference package's; the effect is large only when the model is used on a target that is not censored at 0.
- **Where:** `python/rheon/_spec_tobit.py:65-69` ("With no limit of either kind given and every target a plain column, `0`").
- **What happens:** A user who writes only `targets` and `features` gets `left = 0`. Rows whose target is strictly below 0, which the model says cannot occur, are then treated as censored at the limit (inferred from the output; that code path was not read), and `pred` is the mean of the target clamped at 0.
- **Evidence:** `units.py`, newest build: on the linear stream (45% of targets below 0) `tobit` scores 96.9 times the exact fit's squared error in every unit of the features and target, and 1.00 when the target is shifted by +1,000 so that the limit never binds; `sess.py` 25.7 against 1.00. No row carries a reason beyond the start's.
- **How it got here:** added on 2026-12-20 (plan entry 812) with the default of the R function the docstring names. A limit of 0 is the one default in the library that is a level in the target's own unit and origin.
- **Since:** new in the newest build.
- **A better answer:** count the rows strictly beyond a limit (they are impossible under the model) and report the count in the summary or as a notice; or require one of the four limit keywords.
- **Checked:** run (newest build); read (the builder).
- **The lead's note:** Counted under [GLX-05](MODELS.md#glx-05): the same defect, met here from another side.

<a id="dfl-08"></a>
#### DFL-08: `huber` at its defaults forgets about 20% more slowly than the `half_life` it is given

- **Kind:** theory, implementation
- **Severity:** Low. On a stationary stream it shows as an error 8% to 10% below the exact fit's, which reads as a gain; after a change the slope has moved 0.435 of the way at one half-life where an exponentially weighted fit moves 0.500.
- **Where:** `huber` (and `sgd` with `loss="huber"`); the recursion was not read, so the mechanism below is inferred from the measurement.
- **What happens:** An exponentially weighted M-estimate responds to a small change in a slope exactly as weighted least squares does, `1 - 2^(-d/h)` after `d` rows, because the curvature of the loss cancels between the two sides of its estimating equation. The library's `huber` responds as if the half-life were about 1.22 times longer, which is one over the share of rows inside the cut (0.82 at the default `huber_delta = 1.345` under Gaussian noise): the same missing curvature as [DFL-03](#dfl-03). With `huber_delta = 1e6` (no row cut) the response is `ewridge`'s to three digits.
- **Evidence:** `huber_memory2.py`, newest build: `y = b x + 0.3 e`, `b` from 1 to 1.2 at row 3,000 (too small a step to be cut), `half_life = 200`, 100 seeds. Mean share of the step taken after 25, 50, 100, 200, 400, 800 rows:

  | model | 25 | 50 | 100 | 200 | 400 | 800 | sd of slope before the step |
  |---|---|---|---|---|---|---|---|
  | exact weighted fit, expected | 0.083 | 0.159 | 0.293 | 0.500 | 0.750 | 0.938 | 0.0125 |
  | `ewridge` | 0.071 | 0.139 | 0.281 | 0.498 | 0.749 | 0.930 | 0.0131 |
  | `huber` | 0.054 | 0.111 | 0.233 | 0.435 | 0.691 | 0.901 | 0.0123 |
  | `huber`, `huber_delta = 1e6` | 0.071 | 0.139 | 0.281 | 0.498 | 0.749 | 0.930 | 0.0131 |
  | `sgd`, `loss = "huber"` | 0.057 | 0.113 | 0.229 | 0.422 | 0.672 | 0.889 | 0.0121 |
  | `quantile`, 0.5 | 0.069 | 0.139 | 0.287 | 0.522 | 0.779 | 0.942 | 0.0151 |

  A response of 0.435 at 200 rows is a half-life of 243. In `units.py` and `sess.py` `huber` scores 0.90 to 0.92 of the exact fit's squared error on a stationary Gaussian stream, which a 95%-efficient estimator with the stated memory cannot do (it would score about 1.05).
- **Since:** the build of 2026-12-13 shows the same 0.90 to 0.91; older builds not run.
- **A better answer:** divide the gain by the decayed share of rows inside the cut, as in [DFL-03](#dfl-03), so that `half_life` is the memory for every loss; with heavy tails the share is lower and the lag larger (not measured).
- **Checked:** run (newest build); derived (the M-estimate's response).

### Earlier findings rechecked (DFL)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| EWR-01 | fixed | run (`old/ewr01_gate.py`, newest build) | With 11 unknowns the first row is served after 23 learned rows; its realised error is 1.417 noise sds against the gate's 1.414. |
| EWR-02 | fixed | run (`units.py`, `rls_units.py`, newest and 2026-12-13) | `ewridge` predictions agree to 1e-13 noise sds with features times 1e-6 to 1e3 and shifted by 1,000; ratio 1.00 to the exact fit. The same defect stands in `rls` ([DFL-01](#dfl-01)). |
| EWR-04 | fixed | run (`wunits.py`) | `ewridge` identical across weight units; the first 0.4% of rows withheld in each. |
| GLM-01 | fixed in part | run (`ftrl_rate.py` under 2026-12-13 and newest; `units2.py`) | On the finding's stream (one noise feature) mean prediction over realised rate is 1.00 to 1.04 at every half-life in the newest build; the build of 2026-12-13 gave 0.14 at a rate of 1% and a half-life of 50. On the canonical rare-event stream with real slopes (1.6% events, half-life 2,000) `ftrl` predicts 1.29 times the realised rate in the newest build, 1.16 times in the build of 2026-12-13; `glm` 1.02 times. |
| GLM-02 | fixed | run (`units.py`) | `huber` and `quantile` agree to 1e-13 across feature and target units. |
| GLM-03 | fixed in part | run (`units.py`, `sgd_logistic.py`, three builds) | Fixed for squared loss (ratio 1.00 to the exact fit); worse than before for the logistic loss on rare events and the Poisson loss on low counts: [DFL-03](#dfl-03). |
| TREE-01 | fixed | run (`old/tree01_noise.py`, newest) | Pure-noise labels, 20,000 rows, 10 seeds: one leaf in every run. |
| TREE-02 | fixed | run (`old/cen01_bandit_ridge.py`; `resolved.py`) | `alpha` resolves to "auto" on standardised features; recommendations identical at feature units 1 to 1e-4. |
| TREE-03 | fixed | run (`old/tree03_radius.py`, `units.py`) | Default radius: tail RMSE 0.118 to 0.131 at feature units 1e-4 to 1e4 (the hand-scaled 0.25 gives 0.125). |
| TREE-07 | fixed in part | run (`wunits.py`) | The split bound reads Kish's size, but the leaf models' steps read the raw weight: [DFL-05](#dfl-05). |
| CEN-01 | fixed | run (`old/cen01_bandit_ridge.py`, newest) | Slope over truth 1.003 and zero regret at every feature unit. |
| GATE-01 | fixed in part | run (`old/g10_coldstart.py`, newest) | At the defaults the median stream serves 0 rows a factor e off (1 at a Poisson mean of 1) and none a factor e^3 off. With `refit_rows = 0` a Poisson mean of 1e6 still serves up to 98 of 200 rows more than a factor e off, the worst by e^32. |
| RDG-01 | fixed | run (`old/lead_rdg01.py`, 2026-12-13 and newest) | 2026-12-13: largest slope on the rare dummy 3.6e6, 50 of 60 streams above 100. Newest: 38.2, 0 of 60, no row off by more than 10. |
| RDG-06 | fixed | run (`wunits.py`, 2026-12-13 and newest) | 2026-12-13: `huber`, `quantile` (and five more) withhold 100% of rows at weights times 1e-6. Newest: 0.2% to 0.4% in every unit, predictions equal to 1e-14. |
| SPL-02 | fixed | run (`old/reg_robust.py`, newest) | Default radius with one row of 1,000 at row 50: tail RMSE 0.124 to 0.133 with 70 to 80 leaves; never a stump; at least as good as `radius = 0.25` in all 30 cases. |
| SPL-01 | fixed | run (`old/clf_outlier_noise.py`, newest) | Pure-noise labels with one value of 20 to 1,000 written into a feature: 0 of 40 streams split, with 1 or 3 features, under either criterion. |
| SPL-03 | fixed | run (`old/clf_power.py`, 5 seeds, newest) | A class shift of 0.53 sd: first split at a median of 500 rows with 0, 1 or 4 noise features beside the real one; of 0.3 sd: 1,500, 1,600, 1,600. Under `split_test="hoeffding"`: 8,200 rows, and no split in 12,000. |
| SPL-05 | fixed | run (`old/reg_scale.py`, newest) | Integers 0..19 with the step at 3.5: RMSE over the first 2,000 rows 0.118 and 4 leaves, the same as `radius = 0.25` (0.171 and 6 leaves when filed). |
| RDG-03 | fixed | run (`old_rdg/rdg_sigma.py`, newest) | `se_coef` over the sampling sd of the coefficient at 23, 30, 45, 80, 160 learned rows: 0.94, 0.95, 0.98, 1.01, 1.01 (1.36, 1.22, 1.14, 1.09, 1.05 when filed). |
| GATE-07 | fixed in part | read and derived (`glm.rs:503-504`, `:1724-1725`) | The documentation's two numbers follow from its formulas at a variance of 1 on the link scale: `exp(1/2) = 1.6487` and `sqrt(e^2 - 2 e^(1/2) + 1) = 2.2565`. Whether the emitted inflation column is still a first-order reading was not checked. |

### Checked and found sound (DFL)

- Feature and target units: `ewridge`, `huber`, `quantile`, `expectile`, `kalman` (with `coef_half_life`), `sgd` (squared loss), `krls`, `knn_regressor` give the same predictions to 1e-12 noise sds with features times (1, 1e-3, 1e3), features times 1e-6, a feature and the target shifted by 1,000, and the target times 1e-8, 1e-4, 1e4, 1e8 (`units.py`, newest build). `ewridge`, `expectile`, `kalman`, `sgd` score 1.00 against the exact weighted least squares, `quantile` 1.64 (the median's pi/2).
- Count and class models: `glm` (Poisson and binomial), `ftrl`, `sgd` (logistic), `multinomial`, `ordinal`, `hoeffding_tree_classifier`, `hat_classifier`, `knn_classifier` give the same probabilities (to 3e-6 or better) with features times (1, 1e-3, 1e3, 1), shifted by 1,000, or all times 1e-3 (`units2.py`). `glm`, `multinomial` and `ordinal` score the same 2.0e-4 squared error on the balanced stream.
- The clock's unit: the 18 regression models read (`lasso`'s output fields are named by penalty and were not read in this run) give the same predictions, and null the same rows, on a session clock in seconds and the same clock in milliseconds with `half_life` and `gap_cap` restated (`sess.py`); every model scores the same against the exact fit on the session clock (overnight and weekend gaps capped) as on a regular clock, and the least-squares models score 1.00 to 1.04 on the first 20 rows of each session (`quantile` 1.92 there against 1.68 overall).
- Rows withheld at the defaults: 0.0% to 0.4% of a 12,000 to 20,000-row stream for every model in `units.py`, `sess.py` and `wunits.py`; `krls` 2.4% (`not_identified`), `glm` on 1.6% events 1.8%.
- Tree regressors and feature units: `hoeffding_tree_regressor`, `hat_regressor`, `amrules`, `arf_regressor` build a different tree when a feature is shifted by 1,000 or scaled by 1e-6 (predictions differ by 0.8 to 2.4 noise sds) but score the same to 4% (`units.py`).
- A common scale on every kind: with all features and targets multiplied by 1e-4 and by 1e4, every float output of 48 of the 66 kinds at the registry's minimal arguments is a clean power of the factor on at least 95% of late rows with the same null pattern (`scale_sweep.py`, newest build): among them `ew_cov`, `garch`, `holt`, `ar`, `sarima`, `vector_ar`, `kalman`, `kmeans`, `gmm`, `pca`, `half_space_trees`, `random_cut_forest`, `tdigest`, `ddsketch`, `rcov`, `realized`, `power_variation`, `marginal`, `dependence`, `tobit`, the classifiers and every linear model but `rls`. The 18 that fail are the four of [DFL-01](#dfl-01), 02, 04 and 06; log-likelihood fields, which shift by a constant as they should (`bocpd`, `hmm`, `dist_fit`, `dcc`); models given a required argument in the data's unit (`lasso`'s `penalties`, `ew_class`'s `precision_prior`, `micro`'s `eps`); the tree and rule regressors, whose bucket width snaps to a power of two so that another unit gives another tree of the same accuracy; and `dynamic_factor` (see the leads).
- The guides track the moved defaults: `docs/VERSIONS.md` has a row for each default that changed in 2.2.0 and since (`gmm`'s `reg_covar`, the tree's `radius`, `emit_drift`'s threshold, `quantile_eps`), and the model pages state the new ones; no stale value was found for the eight looked up.
- Docstrings against resolved defaults: of 351 docstring statements "default X" that can be compared with what the bank resolves (`docdefaults.py`, newest build), none disagrees in substance; the printed differences are conditional defaults and values the resolver shows in another form.
- Resolved defaults are identical across the build of 2026-12-11 and the two of 2026-12-12 (`resolved.py`, `diffres.py`: 0 changes over 49 kinds).

### Leads not confirmed (DFL)

- `amf_regressor` and `amf_classifier` change with feature units (116 against 45 times the exact fit's error with features times (1, 1e-3, 1e3); `units.py`, `units2.py`). The docstring says to put features on comparable scales. Whether a standardised default would cost anything was not measured.
- `ftrl` on rare events with real slopes moved from 1.16 to 1.29 times the realised rate between the build of 2026-12-13 and the newest (see GLM-01 above). The changes to `ftrl.rs` in between are plan entries 753, 788 and 880; which one moved it was not found. One seed.
- `sgd` with `half_life = inf` and nothing else keeps the constant step 0.01 (the decay-matched rule needs a finite decay): on an undecayed stream it never converges past a memory of about 100 rows. Not run.
- `max_state_bytes` is stated as 262,144 in most builders' docstrings, and the resolved-defaults export shows `null` for it, so the snapshot that guards moved defaults cannot see this one. Whether other defaults are invisible to it in the same way was not enumerated.
- `knn_regressor`'s `n_neighbors = 5` gives 93 times the exact fit's error on the noisy linear stream (five neighbours average a fifth of the noise); a default tied to the window's size would do better, not measured.
- `lasso`'s `penalties` are in the target's unit (the same list scores 1.0, 3.9 and 176 times the exact fit at three target units); they are required, so there is no default to fault, but the docstring's examples were not checked for the unit.
- `hoeffding_tree_regressor`'s default radius snaps to a power of two, so the tree depends on the features' unit through its mantissa: in `old/reg_scale.py` (noise sd 0.1, one seed) the tail RMSE is 0.118 at units 1, 1024 and 2^-14, 0.161 at 0.7 and 1.4, 0.145 at 7, and 0.117 to 0.130 over origins from 0.1 to 1e9. Whether 0.161 is the snap or one unlucky tree needs more seeds.
- `dynamic_factor`: with every column times 1e-4 or 1e4, 5% to 6% of late predictions differ from the rescaled base prediction by more than 17% (`scale_sweep.py`); an absolute tolerance or prior somewhere in its fit is the likely cause. Not followed up.
- [DFL-08](#dfl-08) under heavy-tailed noise, and `expectile`/`quantile` at levels away from 0.5, were not measured.

<a id="area-out"></a>
## Outputs over time: the same streams through every build (OUT)

### Coverage (OUT)

One harness (`harness.py`) runs 121 cases at the defaults, with one or two common non-default
settings for the main families, over 25 seeded streams of 5,000 to 20,000 rows (linear with and
without mixed units, correlation, heavy tails and outliers; drifting coefficients; a session clock
with jittered steps, lognormal weights, zero weights and sessions; three groups of unequal length;
GARCH(1,1) with normal and t(5) shocks and in return units; AR(1); logistic, rare logistic, Poisson,
censored, ordinal; a fixed covariance with and without units and tails; three-class blobs; a step
and sine target; a seasonal level; a two-regime Gaussian stream and its independent-rows twin; a
constant-correlation GARCH panel and a true DCC panel; a logged bandit). Every numeric output
column of every case is saved per build (`out_<build>.npz`, with `meta_<build>.json` for nulls,
withheld reasons, errors and CPU time). `compare.py` scores each case against the truth the stream
was drawn from and measures the movement between consecutive builds, column by column;
`summ.py` condenses it (`compare.out`, `summ.out`, `compare_summary.json`).

Builds run: the builds of 2026-12-11, 2026-12-12 (two), 2026-12-13 and the newest (`bf97942`):
107 cases under the four older builds (14 builders are absent there), 121 under the newest, no
case refused or failed. **The 2.2.0 build could not be run, so "since 2.2.0" is not measured
here** (no build of it was available); `run_b6.sh` adds it in one command (the
harness, the paired seeds, the two unit scripts, the `garch` gate, then the comparison).

Follow-up scripts, each run under the builds named in its finding: `units.py`, `units2.py`,
`units3.py` (a change of units and nothing else, 25 regression models), `seeds.py` (paired over
eight seeds, the cases whose newest output differs from an older build's), `garch_gate.py`,
`garch_withheld.py`, `dcc_ccc.py`, `gmm_probe.py`, `gmm_probe2.py`, `quantile_band.py`,
`se_calib.py`, `units_cls.py`, `hmm_probe.py`, `hmm_probe2.py`, `tobit_probe.py`,
`bandit_units.py`, `amfc_seeds.py`, `amfc_ref.py`, `amfc_cap.py`, `wunits.py`,
`wunits2.py`, `wunits3.py`, `wunits4.py`, `wunits5.py` (a change of the weights' unit and nothing
else: 19 regression models, then every other harness case), `yunits.py` (a change of the
target's unit).

Read: the builders' docstrings for the models named in the findings, the changelog entries since
2026-12-13 that name them, the earlier rounds' entries on the `garch` start gate, the commit
list between the builds. Not read: the Rust of any model beyond the lines cited. Not covered:
timing (CPU seconds are recorded per case in the meta files and are not reported), saved states,
chunking, the window operators and toolkits, the ensemble wrappers (`online_bagging*`,
`online_boosting*`), and any model setting beyond those listed in `harness.py`. One seed per case in the harness; every claim of
"better" or "worse" below rests on the paired multi-seed scripts, not on the harness alone.

### How this area got here (OUT)

Measured directly, the outputs moved in three steps. Between the build of 2026-12-11 and the first
of 2026-12-12 nothing moved: all 107 cases are identical to the bit in every column. The second
build of 2026-12-12 moved 8 cases (the `glm` family's first rows, which gained a `not_identified`
gate; the two Mondrian forests, whose default cap became 64 MiB under plan entry 694; and the
Hoeffding classifier). The build of 2026-12-13 moved 49
of 107 cases, 29 of them by more than a tenth of the statistic's own error, and changed the null
pattern of 30: this is the wave of repairs that answered the review of 2026-12-11 (commit
`e14020806`, "scale-free default ridge for ewridge, huber, quantile"; the `krls` scale freeze; the
bandit's scale; the `ew_cov` shrinkage target; the `garch` kurtosis scaling of the start gate;
`ewridge`'s `above_max_error_inflation` gate, which now withholds 14 first rows at five features
where it withheld 7).
From 2026-12-13 to the newest build 30 of 107 cases moved, 16 by more than a tenth of their own
error, 13 with a changed null pattern: `rls` and `kalman` (a new default noise gate, 6 to 12
withheld rows), `huber`, `quantile`, `glm`, `sarima` (adaptive first refits, plan entries 744 and
751), `krls` (a second scale-freeze rule), `ew_cov` shrinkage, the trees, `half_space_trees`
(`weight_sum` now stops at the window's 250 rows where it grew to the row count), the bandit.

Against the truth, the sum is favourable for the families the earlier reviews pressed on. On the
mixed-units stream `ewridge`'s error against the true mean fell from 0.50 to 0.15 (the level
`standardize=True` always gave), `huber`'s from 0.51 to 0.05, `quantile`'s from 0.48 to 0.06,
`ew_cov` with Ledoit-Wolf shrinkage went from standard deviations far wrong to
right on average (mean log ratio 4.4, then -0.04), and `se_coef` in the first rows went from up
to 1.8 times too wide to within 5% from row 20
(`se_calib.py`). On unit-scale streams `ewridge`, `ew_cov`, `ar`, `lasso`, `sgd`, `pa`,
`expectile`, the sketches, `pca`, `deco`, `hmm`, `kmeans` and `garch` on normal shocks serve
values that are identical, or within 1e-4 of their own error, from the first build to the newest.

What the history left behind is the pattern in the findings below. The unit-dependent defaults
were repaired model by model as each was reported, not as a class, so the siblings nobody reported
(`rls`, `krls` with a linear kernel) still carry a prior stated in raw feature units, and a model
added afterwards (`fm`, 2026-12-19) arrived without the standardisation its nearest relative
(`sgd`) has by default. The same happened with the unit of the weights: the repair of plan entry
788 names seven models, all now exact (on 2026-12-13 `rls`, `kalman` and `sgd` served no row at
weights of 1e-6), and the trees' leaf models, which are the same recursions in small, were not on
the list and neither were the four tree builders added since.

The start gates of the likelihood models (`garch`, `dcc`, `gmm`) withhold a great deal and the one
that moved has tightened: on heavy-tailed GARCH data the share of rows withheld at the defaults
went from 10% to 41% on 2026-12-13 and has stayed there, and the rows now withheld carried
forecasts whose loss was a thirtieth to a sixtieth of the constant variance a user is left with.
Three default fits are measurably less accurate than they were: `quantile` under a half-life and
`krls` against 2026-12-13 (by 8% and 6% of their error), and `amf_classifier` since the forests'
cap was raised for the regressor's sake (8% in log loss). No case in the harness wrote a NaN or
an infinity in a scalar output column, or was refused, in any build.

### Findings (OUT)

<a id="out-01"></a>
#### OUT-01: `rls` (and `krls` with a linear kernel) keep a default prior in raw feature units, so on small-unit features the fit predicts nothing for the whole stream, silently, while the same defect was repaired in `ewridge`, `huber` and `quantile` on 2026-12-13

- **Kind:** implementation, accumulated decision
- **Severity:** High. At the defaults, on features in ordinary small units (returns in decimals),
  every row is served and the prediction carries 1.4% of the signal after 10,000 rows; no warning,
  no `withheld_reason`, nothing from `bank.check()`.
- **Where:** `python/rheon/_spec.py:2351-2356` (`delta`, "in summed squared feature units ...
  default `1.0`"); `crates/rheon-core/src/rls.rs:8` and `:208` (`A_0 = delta m I`: scaled by the
  rows' mean weight `m`, not by the features); `python/rheon/_spec_krls.py:93-95` (`ridge`,
  default `1.0`).
- **What happens:** `rls` starts from the prior precision `delta * I` with `delta = 1`. A feature
  of standard deviation `s` adds about `s^2` a row to its diagonal, so the data outweigh the prior
  only after `1/s^2` rows: 10^8 rows at `s = 1e-4`. Under `half_life = inf` the prior never fades;
  under a half-life `H` it fades, but the decayed sum settles near `1.44 H s^2`, which the faded
  prior falls below only after `H log2(1 / (1.44 H s^2))` rows (about 5,200 rows at `H = 500`,
  `s = 1e-3`). Until then the coefficient is shrunk to zero. Least squares is unchanged by a
  change of units, so this is the default's doing alone. `krls` with `kernel="linear"` has the
  same `ridge = 1.0` against a Gram in raw units.
- **Evidence:** `units.py` (newest build: `units.b5.out`; builds of 2026-12-11 and 2026-12-13:
  `units.b1.out`, `units.b4.out`). One stream, y = 0.3 + z·beta + N(0,1), five independent unit
  features, 10,000 rows, fed as drawn, with x1 times 1e-3 and x3 times 1e3, and with every feature
  times 1e-4. Root mean square error of `pred` against the true mean over rows 1,000 on, defaults:

  | model | as drawn | x1·1e-3, x3·1e3 | all·1e-4 | worst / as drawn |
  |---|---|---|---|---|
  | `ewridge`, `half_life=inf` (newest) | 0.0453 | 0.0453 | 0.0453 | 1.00 |
  | `ewridge`, `half_life=inf` (build of 2026-12-11) | 0.0453 | 0.5111 | 1.5503 | 34 |
  | `rls`, `half_life=inf` (every build) | 0.0453 | 0.9978 | 1.5654 | 35 |
  | `rls`, `half_life=500` (every build) | 0.0673 | 0.6306 | 1.3625 | 20 |
  | `krls`, `kernel="linear"` (every build) | 0.0453 | 1.0030 | 1.5654 | 35 |
  | `kalman`, `huber`, `quantile`, `expectile`, `lasso`, `sgd`, `ar` (newest) | — | — | — | 1.00 each |

  The true mean's standard deviation is 1.568, so 1.565 is a fit that explains nothing: the
  predictions' standard deviation is 0.022 (`units2.b5.out`), with 9,992 of 10,000 rows served.
  Setting `delta = 1e-8` gives 0.0453 and the true coefficients, which confirms the mechanism;
  `delta = 1e-4` still gives 1.06. On the yardstick: the error is 35 times the estimator's own
  standard error. On the mixed-units stream of the harness (correlated features, t(4) noise, 1%
  outliers), eight seeds (`seeds.py`): `rls` 0.541 against `ewridge` 0.154 at `half_life=500`,
  and 0.830 against 0.088 at `half_life=inf`. `units3.py`: no warning is raised and
  `bank.check()` returns no row for either model; `rls` has no `support_coef` column, the
  diagnostic by which `ewridge` reports a coefficient its ridge dominates.
- **How it got here:** the review of 2026-12-11 reported unit-dependent defaults one model at a
  time (the bandit's ridge, `krls`'s `gamma`, the tree's radius, `gmm`'s `reg_covar`, the
  `ew_cov` shrinkage target), and the repairs of 2026-12-13 followed that list: commit
  `e14020806` made the default ridge of `ewridge`, `huber` and `quantile` scale-free, and
  `units.py` shows those three going from 0.51-1.55 to 0.045-0.076 between the two builds. `rls`
  and the linear `krls` were on no list and kept `1.0`. Since then plan entry 802 made `rls`'s
  prior invariant to the unit of the **weights** (`delta m I`), which the docstring now states,
  leaving the unit of the **features** as the one thing the default depends on. The docstring
  says `delta` "matches `ewridge` with `ridge_scale = "sum"`", which was the old default's
  behaviour and is no longer what `ewridge` does unasked.
- **Since:** the build of 2026-12-11 (the oldest run); `rls` outputs are identical in the bias
  through every build.
- **A better answer:** state the default prior in the features' own units, as the sibling
  models now do: `A_0 = delta * diag(s_j^2)` with `s_j^2` the running mean square of feature `j`
  (the intercept's at the weights' mean), frozen at the first served row or tracked as
  `ewridge`'s mean-scale ridge is; or square-root-update on standardised columns and
  back-transform. For `krls` with a linear or polynomial kernel, apply the frozen per-feature
  scale the RBF kernel already uses. Until then, raise a readiness warning when the prior
  outweighs a feature's summed square after the gate opens.
- **Checked:** run (builds of 2026-12-11, 2026-12-13 and the newest), derived (the row counts
  above)
- **The lead's note:** Counted under [SLV-01](MODELS.md#slv-01): the same defect, met here from another side.

<a id="out-02"></a>
#### OUT-02: `fm`, added on 2026-12-19, standardises neither features nor target: with one feature in large units its predictions run away to 4 million times the noise, with small-unit features it learns nothing, and with a return-sized target its error is 60 times the noise

- **Kind:** implementation, accumulated decision
- **Severity:** High. A categorical failure (a runaway that is served as `pred`) at the defaults
  on features in mixed units; the model is in `main` only, not yet in a release.
- **Where:** `python/rheon/_spec_fm.py:32-48` (no `standardize`; `learning_rate = 0.01`,
  `clip_gradient = 1e3`), against `sgd`'s `standardize=True`.
- **What happens:** the machine takes one gradient step a row on raw features. A feature of scale
  1e3 multiplies the step by 1e6 and the constant-rate recursion is unstable; the gradient clip
  (1e3 a coordinate) bounds each step but not the oscillation. A feature of scale 1e-4 makes the
  step 1e-8 of what it should be.
- **Evidence:** `units.py`, `units2.py` (newest build, `units2.b5.out`), the stream of [OUT-01](#out-01):

  | features | rmse rows 100-1,000 | rows 1,000-5,000 | rows 5,000-10,000 | largest abs `pred` |
  |---|---|---|---|---|
  | as drawn | 0.227 | 0.182 | 0.179 | 5.5 |
  | x1·1e-3, x3·1e3 | 3.8e6 | 4.2e6 | 4.1e6 | 4.1e7 |
  | all·1e-4 | 1.593 | 1.560 | 1.580 | 0.65 |

  The target's standard deviation is 1.86 and the noise 1. All 9,994 rows past the first six are
  served in each run; no warning (`units3.py`). `sgd` on the same mixed-units frame: 0.1765, the
  same as on unit features. With `loss="logistic"` (`units_cls.py`, a logistic stream of four
  features, the truth's log loss 0.5232): 0.5259 as drawn, 13.69 with the first feature times
  1e-3 and the second times 1e3, 0.6269 with all times 1e-4, where `glm`, `sgd`, `ftrl` and
  `multinomial` give the same loss to four digits on all three frames. The target's unit
  matters as much (`yunits.py`, `yunits.b5.out`: the same stream with y times 1e-4 or 1e4,
  `pred` divided by the factor before scoring): `fm` 0.1802 as drawn, 60.5 at y·1e-4 (an error
  60 times the rescaled target's noise: the initial latents' pair terms are of order 0.01
  whatever the target's size), 2.60 at y·1e4. Of the 23 other regression models that script
  runs, 20 are exact to four digits; `sgt_regressor` goes from 1.035 to 1.576 (no fit) at
  y·1e-4, its `gamma` and `lambda_value` being in the target's squared unit; `pa` moves by
  13%; and `lasso` with an explicit penalty of 1e-3 loses the fit at y·1e-4 (1.566), its
  penalties being absolute in the target's unit, which an earlier Low finding recorded.
- **How it got here:** `sgd`, `pa`, `ftrl`, `glm`, `kalman` and `expectile` standardise by
  default, the outcome of the earlier unit findings; `fm` (plan entry 813) was written after
  them as "one gradient step a row as `sgd` is" without that default, and its tests' streams are
  unit-scale. The harness's 14 other builders added since 2026-12-13 pass the same test
  (`knn`, `tobit`, `amrules`, the adaptive trees and forests, `sgt`: ratio 1.00 to 1.02).
- **Since:** the newest build (the builder is absent before).
- **A better answer:** `standardize=True` by default with the running scales `sgd` uses (the
  pair term then scales as the product of two standardised features), the target centred and
  scaled by its running spread inside the step, and the coefficients reported on the fed scale.
  The three scripts here (features, weights, target: each a change of unit and nothing else)
  are cheap enough to run over every builder as a release test.
- **Checked:** run (newest)
- **The lead's note:** Counted under [GRA-05](MODELS.md#gra-05): the same defect, met here from another side.

<a id="out-03"></a>
#### OUT-03: `garch` at the defaults withholds 13% to 41% of a 16,000 to 20,000-row GARCH(1,1) stream, four times more on heavy tails since 2026-12-13, and the forecasts it withholds have a fifteenth to a fortieth of a running variance's loss

- **Kind:** theory, accumulated decision
- **Severity:** Medium. Nothing wrong is served and the reason is reported, but a textbook
  GARCH(1,1) series gets no variance for its first 2,048 to 8,192 rows, and one t(5) series in
  twelve gets none in 16,384 rows.
- **Where:** `crates/rheon-core/src/garch/fit.rs` (the start's likelihood-ratio and
  localisation gates and their kurtosis factor, as the entry of 2026-12-13 describes them; the
  doubling retry); builder defaults `warm_rows=None`, `dist="normal"`.
- **What happens:** the start is tried at 64 rows and at each doubling, and is accepted only
  when a likelihood-ratio test against constant variance and a localisation test on the
  parameters both pass. Since 2026-12-13 the statistic is divided, and the standard errors
  multiplied, by a factor from the standardised residuals' fourth moment, so under heavy tails
  the same series needs about four times the rows. Between tries nothing is served, and a
  failed try waits for the next doubling, so the wait is quantised: 2,048, 4,096, 8,192.
- **Evidence:** harness, GARCH(0.05, 0.08, 0.90), 20,000 rows (`summ.out`): share of rows
  withheld, by build:

  | case | 12-11 | 12-12 | 12-13 | newest |
  |---|---|---|---|---|
  | normal shocks, defaults | 20.5% | 20.5% | 20.5% | 20.5% |
  | t(5) shocks, `dist="t"` | 10.2% | 10.2% | 10.2% | 10.2% |
  | t(5) shocks, defaults (`dist="normal"`) | 10.2% | 10.2% | 41.0% | 41.0% |
  | normal shocks, `vol="egarch"` | 5.1% | 5.1% | 10.2% | 10.2% |
  | normal shocks, `variance_targeting=True` | 10.2% | 10.2% | 10.2% | 10.2% |

  `garch_withheld.py`: on the t(5) series the build of 2026-12-12 served rows 2,048 to 8,192,
  which the two later builds withhold. Those forecasts' QLIKE excess over the true conditional
  variance was 0.0071 (rows 2,048-4,096) and 0.0027 (4,096-8,192), against 0.228 and 0.176 for
  the true unconditional variance held constant: the withheld forecasts had removed 97% to 98%
  of the avoidable loss. `garch_gate.py`, twelve seeds of 16,384 rows, newest build
  (`garch_gate.b5.out`, identical to the build of 2026-12-13): normal shocks, first row served
  2,048 in eleven seeds and 4,096 in one (13.5% withheld); t(5) shocks, median 4,096, 8,192 in
  two, never in one (34.4% withheld). Reference (the `arch` package, zero mean, Gaussian
  quasi-likelihood fitted once on rows 0-999, parameters then fixed): over the rows the library
  withholds after row 1,000, QLIKE excess 0.0039 (normal) and 0.0153 (t(5)), against 0.154 and
  0.236 for the running sample variance. Once served, the library's own forecasts are excellent
  (root mean square log ratio to the true variance 0.014 normal, 0.037 t(5)).
- **How it got here:** the review of 2026-12-11 showed that independent heavy-tailed returns
  passed the start's test for a GARCH effect five to nine times too often; the repair of
  2026-12-13 scaled both gates by the residuals' kurtosis; the second update of the same day
  recorded that the factor is an unbounded raw fourth moment that can hold a real GARCH back.
  The harness shows the net effect on an ordinary heavy-tailed GARCH: the false-start rate was
  bought with a fourfold wait, and nothing since has moved it (outputs identical between the
  build of 2026-12-13 and the newest). The gate answers "is there a GARCH effect at the 0.001
  level", while the user's question is "what is the next variance"; a fit that fails the first
  can still answer the second far better than no answer.
- **Since:** 20% withheld on normal shocks in every build; 41% on heavy tails since the build
  of 2026-12-13.
- **A better answer:** serve from `warm_rows` on, always: when the start's test fails, report
  the model the test could not reject (the constant or exponentially weighted variance, which
  is the IGARCH the documentation already points to), marked by a status field instead of a
  null, and switch to the fitted recursion when the test passes. Retry on a finer schedule than
  doubling (each 25% of the buffer costs little at these sizes). For the kurtosis factor use a
  bounded, robust estimate.
- **Checked:** run (all five builds for the harness; the builds of 2026-12-13 and the newest
  for `garch_gate.py`)
- **The lead's note:** Counted under [GAR-01](MODELS.md#gar-01): the same defect, met here from another side. This entry has the share withheld under each of the six builds.

<a id="out-04"></a>
#### OUT-04: `dcc` never reports a correlation on a panel whose correlation is constant: 16,256 of 16,384 rows are `not_identified` in every seed, in the oldest build and the newest

- **Kind:** theory, accumulated decision
- **Severity:** Medium. An output withheld for the whole stream on a plausible panel; the
  reason is reported.
- **Where:** `python/rheon/_spec_dcc.py` (defaults; the documentation's "Failed starts retain
  their buffer and retry once the buffer doubles"), the start gate of the correlation dynamics.
- **What happens:** the correlation start is accepted only when the dynamic parameters are
  separated from zero. Under constant correlation they are zero, the test (rightly) never
  passes, and no `corr_*` is ever written, although the model the test fails to reject, constant
  conditional correlation, is a complete forecast: the margins' variances and the mean of the
  standardised products.
- **Evidence:** `dcc_ccc.py`, newest build (`dcc_ccc.b5.out`): three GARCH(0.05, 0.08, 0.90)
  series, 16,384 rows, four seeds each.

  | panel | `corr_*` served | `var_*` served | first row served | rms error of `corr_v1_v2` where served |
  |---|---|---|---|---|
  | constant correlation (0.6, 0.3, 0.5) | 0% in 4 of 4 | 75% to 87.5% | never | — |
  | true DCC, a=0.05, b=0.93 | 73% to 86% | 75% to 87.5% | 2,304 to 4,352 | 0.010 to 0.016 (true correlation's sd 0.15 to 0.17) |
  | true DCC, a=0.02, b=0.97 | 72% to 84% | 75% to 87.5% | 2,560 to 4,608 | 0.011 to 0.013 (sd 0.08 to 0.10) |

  So where the dynamics exist the model is accurate once it starts, and where they do not it
  says nothing: the sample correlation of 16,000 standardised rows has a standard error of
  about 0.005. Harness cases `dcc.ccc` and `dcc.def` (independent rows): 100% withheld,
  identical in all five builds.
- **How it got here:** the start gates of `garch` and `dcc` were built to refuse a spurious
  dynamic fit (the same history as [OUT-03](#out-03)); withholding everything until the dynamic model is
  identified treats "no dynamics" as "no answer".
- **Since:** the build of 2026-12-11.
- **A better answer:** when the margins have started and the correlation test fails, report
  the constant-correlation estimate (the mean of the standardised residuals' products, which
  correlation targeting already computes) with a status that says the dynamics are not
  identified.
- **Checked:** run (the build of 2026-12-11 and the newest for `dcc_ccc.py`, same counts; all
  five builds for the harness cases)
- **The lead's note:** Counted under [GAR-04](MODELS.md#gar-04): the same defect, met here from another side.

<a id="out-05"></a>
#### OUT-05: `gmm` on time-ordered regimes withholds `not_converged` for 256 to 1,792 rows after both components have been seen, and for a whole 8,000-row stream in one seed of six; the same rows shuffled start within 128 to 256 rows

- **Kind:** implementation
- **Severity:** Medium. A realistic row order (persistent regimes) turns a 2% warm-up into 6%
  to 100% of the stream withheld; raising `max_iter` or `tol` changes nothing, so the reported
  reason does not point at a remedy.
- **Where:** `python/rheon/_spec_cluster.py` (`gmm`: `n_init=1`, `max_iter=100`, `tol=0.001`,
  `delta_bic=10.0`), the startup fit and its doubling buffer.
- **What happens:** the start buffers rows and tries a batch fit at each doubling. On rows in
  regime order, tries that the same rows shuffled pass at 128 or 256 rows fail as
  `not_converged` for one to several further doublings; in one seed every try through 8,000
  rows fails. `max_iter=1000` gives the same counts to the row, so the label does not describe
  an iteration budget running out. Why an ordered buffer defeats the start (the first try's
  result carried into the next, or the initial centres drawn from the buffer's first rows) was
  not established from the code.
- **Evidence:** `gmm_probe2.py` (newest build and the build of 2026-12-13, identical): two
  Gaussian components in two features, means (0,0) and (3,-2), second component's x2 spread 2,
  switching with probability 0.01 a row, 8,000 rows, `n_components=2`, `seed=0`.

  | stream seed | first switch at row | rows served, as ordered | rows served, same rows shuffled |
  |---|---|---|---|
  | 13 (the harness's `gmm.2`) | 8 | 0 (`not_converged` 7,872) | 7,744 |
  | 1 | 62 | 5,952 (`not_converged` 1,792) | 7,872 |
  | 2 | 87 | 6,976 (`not_converged` 768) | 7,872 |
  | 3 | 21 | 7,744 | 7,872 |
  | 4 | 117 | 7,488 (`not_converged` 256) | 7,744 |
  | 5 | 32 | 7,744 | 7,872 |

  With `n_init=5` seed 13 serves 7,936 rows; seeds 1 and 4 are unchanged. On the same stream
  `kmeans` and `hmm` serve after their warm rows and label 92.5% and 96.8% of rows correctly.
  The harness's `gmm.2` case is 100% withheld in all five builds.
- **Since:** the build of 2026-12-11.
- **A better answer:** make each try independent of the rows' order (initial centres by
  k-means++ over the whole buffer, a few restarts by default), and report the reason that binds.
- **Checked:** run (builds of 2026-12-13 and the newest; harness in all five)
- **The lead's note:** Counted under [SKT-01](MODELS.md#skt-01): the same defect, met here from another side.

<a id="out-06"></a>
#### OUT-06: `quantile` under a half-life is 8% less accurate in the newest build than on 2026-12-13, in every seed, and its steady-state predictions moved by a quarter of their own error

- **Kind:** implementation, accumulated decision
- **Severity:** Low. The newest error equals what unsmoothed quantile regression gives in
  theory; the earlier builds were better than that and the advantage was lost without a record
  that an output moved.
- **Where:** `python/rheon/_spec_robust.py:456-476` and `:520-535` (the smoothing band
  `w_h = ((k + ln n) / n)^0.4` with `n` "the target's true decayed Kish effective sample size");
  the adaptive first refit of plan entry 751.
- **What happens:** between the two builds the smoothed check-loss fit changed in more than its
  first rows. The newest docstring gives the band's `n` as Kish's size (1,443 at a half-life of
  500); on 2026-12-13 an explicit band of 0.198, the rule's width at the weight sum 721,
  reproduces the default to the fourth digit, so the band then was about 1.3 times wider. The
  fit's response to an explicit band also changed (below), so the mechanism is not the band
  width alone. Not established further.
- **Evidence:** `seeds.py`, eight seeds, y = 0.3 + z·beta + N(0,1), five features,
  `quantile=0.9`, `half_life=500`: error against the true 0.9 quantile over rows 1,000 on,
  0.1047 on 2026-12-13 and 0.1135 in the newest (ratio 1.085, worse in 8 of 8, paired t 5.7).
  `quantile=0.5` on the mixed-units stream: 0.0609 to 0.0625 (8 of 8, t 5.3). Under
  `half_life=inf` no difference (0.0633, 0.0615, t -0.7), nor in the first 1,000 rows. Harness
  case `quantile.9`: median absolute move of `pred` over rows 1,000 on, 0.029 = 0.26 of the
  fit's own error; mean error -0.019 where it was +0.006. `quantile_band.py`: with
  `quantile_eps=0.198` (the old band's width) the newest build gives 0.1111 and the build of
  2026-12-13 0.1046; with `quantile_eps=0.3` the newest gives 0.1065 and the older 0.1180: the
  two builds respond to the band in opposite directions. Reference, derived: exact quantile
  regression's error is `sqrt(tau (1 - tau)) / phi(z_tau)` = 1.71 times least squares', and
  `ewridge` on the same stream and decay has 0.0674, so 0.115; the newest build sits at it, the
  older builds 9% below it (smoothing uses rows near the quantile as least-squares rows).
- **How it got here:** the entries since 2026-12-13 that touch `quantile` describe the first
  refit and its cost in instructions; none says a served steady-state prediction moves. The
  repository's rule for output-moving changes sizes a move against the statistic's standard
  error; this one is 0.26 of it.
- **Since:** the newest build (not present on 2026-12-13; the 2.2.0 build not run).
- **A better answer:** find which change moved the steady state (bisect on `quantile_band.py`),
  and choose the band constant by the measured error at the decayed sizes the default produces,
  not by carrying the rule over to a different `n`.
- **Checked:** run (builds of 2026-12-12, 2026-12-13 and the newest), derived (the reference)
- **The lead's note:** Counted under [ROB-01](MODELS.md#rob-01): the same defect, met here from another side.

<a id="out-07"></a>
#### OUT-07: `krls` at the defaults has lost 10% in accuracy over the two rounds of scale-freeze repairs, and its withheld first rows went from 1 to 31 to 48

- **Kind:** accumulated decision
- **Severity:** Low. A default bandwidth is a choice, and on mixed units the same repairs took
  the fit from useless to working; on unit-scale features each round made it worse.
- **Where:** `python/rheon/_spec_krls.py` (default `gamma`, `scale_precision`, the freeze of the
  per-feature scale).
- **What happens:** the default kernel width went from `1/k` in raw units (2026-12-11) to `1/k`
  on features standardised by a scale frozen from fourth moments (2026-12-13) to a scale frozen
  from block quantiles (newest). While the scale is not frozen nothing is served
  (`not_identified`).
- **Evidence:** `seeds.py`, eight seeds, y = step(x1) + sin(2 x2) + 0.3 x3 + N(0, 0.25),
  features uniform on (-2, 2), 6,000 rows: error against the true mean over rows 1,000 on,
  0.494 (2026-12-12), 0.516 (2026-12-13), 0.546 (newest); newest against 2026-12-13 worse in 8
  of 8 seeds, paired t 4.0; rows withheld 0.02%, 0.5%, 1.0%. Harness case by block of rows
  (one seed): rows 4,000-6,000, 0.463, 0.502, 0.554. On the linear unit stream (`units.py`,
  builds of 2026-12-11, 2026-12-13 and the newest): 0.317, 0.380, 0.347. On mixed units: 1.563
  (no fit), 0.380, 0.347.
- **How it got here:** the first repair answered the finding that `gamma = 1/k` is in squared
  feature units; the second answered the findings that the first froze a wrong scale on
  persistent features and that one outlier or constant feature held the model silent. Each was
  judged on the stream of its finding; none on what the default costs where the features were
  already unit-scale.
- **Since:** the build of 2026-12-13, further in the newest.
- **A better answer:** hold the default to a fixed set of reference streams (unit-scale smooth,
  step, mixed units, persistent) with the error against the truth recorded per release, so a
  repair for one shape shows its price on the others before it lands.
- **Checked:** run (builds of 2026-12-12, 2026-12-13 and the newest)
- **The lead's note:** Counted under [GRA-04](MODELS.md#gra-04): the same defect, met here from another side.

<a id="out-08"></a>
#### OUT-08: `se_coef` is now right from about 20 learned rows, after being up to 1.8 times too wide; in the first served rows it is 22% too narrow

- **Kind:** implementation
- **Severity:** Low. The first handful of served rows only; everywhere else the newest build is
  the most accurate of the five.
- **Where:** `emit_se_coef` on `ewridge` (the default `error_inflation_form="bound"` scale).
- **What happens:** the early standard error shrank twice (row 12: 0.215, 0.188, 0.127 across
  the builds of 2026-12-12, 2026-12-13 and the newest, same data; the newest equals the previous
  times `sqrt(1 - k/(n-1))`), converging on the right value from above and passing it at the
  smallest sizes.
- **Evidence:** `se_calib.py`, 400 seeds, five features, `half_life=500`, `coef_every=0`: root
  mean square of `(coef - truth) / se_coef` over the six coefficients, divided by the value a
  Student-t on `n - 6` degrees of freedom has; and the share beyond the t 97.5% point (5% if
  right).

  | row | 2026-12-12 | 2026-12-13 | newest | newest, share beyond |
  |---|---|---|---|---|
  | 12 | 0.56 | 0.87 | 1.29 | 10.4% |
  | 16 | 0.59 | 0.84 | 1.09 | 6.6% |
  | 20 | 0.63 | 0.87 | 1.05 | 6.1% |
  | 50 | 0.75 | 0.92 | 0.98 | 4.8% |
  | 200 | 0.89 | 0.95 | 0.97 | 4.3% |
  | 299 | 0.93 | 0.98 | 0.99 | 4.9% |

- **Since:** the understatement at rows 12 to 16 is new in the newest build.
- **A better answer:** keep the newest form; at fewer than about two rows per coefficient
  beyond `k`, either withhold `se_coef` or carry the small-sample factor the row-12 ratio
  implies.
- **Checked:** run (three builds)
- **The lead's note:** Counted under [SLV-08](MODELS.md#slv-08): the same defect, met here from another side. This entry dates the change across the builds.

<a id="out-09"></a>
#### OUT-09: `amf_regressor`'s error triples under a change of units, because a Mondrian forest splits in proportion to each feature's range

- **Kind:** theory
- **Severity:** Low. Inherent to the method as published; the builder does not say so and has
  no standardisation.
- **Where:** `python/rheon/_spec_amf.py` (`amf_regressor`, `amf_classifier`).
- **What happens:** a Mondrian split picks a feature with probability proportional to its
  range, so a feature in large units takes nearly every split whether or not it matters.
- **Evidence:** `units.py`, newest build: 0.493 as drawn and with every feature times 1e-4
  (a common factor cancels), 1.498 with x1 times 1e-3 and x3 times 1e3 (x3's true coefficient is
  0; the true mean's standard deviation is 1.568). Build of 2026-12-11: 0.727 and 1.559. The
  Hoeffding, adaptive and gradient trees, `amrules` and the forest of adaptive trees are within
  2% across the three frames.
- **Since:** the build of 2026-12-11.
- **A better answer:** scale each feature by a running range or spread before the Mondrian
  draw (a `standardize` default as elsewhere), or say in the docstring that the features' units
  set the splits.
- **Checked:** run (builds of 2026-12-11, 2026-12-13 and the newest)
- **The lead's note:** Counted under [FRS-08](MODELS.md#frs-08): the same defect, met here from another side.

<a id="out-10"></a>
#### OUT-10: `hmm`'s `state` is the state predicted before the row, so it labels a row at chance on weakly persistent regimes where `gmm` and `kmeans`, which label a row from its own features, are right 92% to 95% of the time

- **Kind:** accumulated decision
- **Severity:** Low. Documented (`docs/OUTPUTS.md:1203-1207`), and right as a forecast; the
  cost is that the three latent-class models answer different questions under one column
  convention, and `hmm` has no output for "which regime is this row in".
- **Where:** `hmm` outputs `state`, `filtered_state<j>`, `predicted_state<j>`; the
  out-of-sample rule applied to a model whose "target" is its own features.
- **What happens:** for `kmeans` and `gmm` the row's own features assign it (with the
  parameters as they stood before the row). For `hmm` the features are the thing predicted, so
  `state` is the argmax of the one-step-ahead probabilities and `filtered_state` is the
  posterior through the previous row. The posterior that includes the row's own emission is
  never written; it can be had only as the next row's `filtered_state`, which does not exist
  for a stream's or a chunk's last row.
- **Evidence:** `hmm_probe.py`, `hmm_probe2.py` (newest build, and the build of 2026-12-11 with
  the same numbers): two Gaussian components, means (0,0) and (3,-2), 8,000 rows, four seeds;
  share of served rows whose label is the true component:

  | probability of a switch per row | `hmm` `state` | `gmm` `cluster` |
  |---|---|---|
  | 0.01 | 0.976 to 0.986 | 0.941 to 0.960 |
  | 0.05 | 0.928 to 0.937 | 0.952 to 0.957 |
  | 0.2 | 0.754 to 0.782 | 0.927 to 0.952 |
  | 0.5 (independent rows) | 0.502 to 0.514 | 0.949 to 0.953 |

  `state` equals the argmax of `predicted_state` on every row; the mean of the larger
  `filtered_state` is 0.95, so the filter itself is sound.
- **How it got here:** the hard rule that a row's outputs are made before the row is learned,
  applied uniformly; for the clusterers "learned" was read as "the parameters updated", for
  `hmm` as "the row observed".
- **Since:** the build of 2026-12-11.
- **A better answer:** add the row's own posterior under the pre-row parameters (the analogue
  of `gmm`'s `p_<j>`), named so that it cannot be mistaken for a forecast, and keep `state` as
  it is or rename it `predicted_state`.
- **Checked:** run (builds of 2026-12-11 and the newest), read (`docs/OUTPUTS.md`)
- **The lead's note:** Counted under [CHG-03](MODELS.md#chg-03): the same defect, met here from another side.

<a id="out-11"></a>
#### OUT-11: the trees' leaf models, the seasonal `holt` and `hmm`'s transitions still read a weight in its own unit: a constant weight of 1e-6 or 1e6 on every row takes six tree models' error from 0.23-0.49 to 0.5-2.3 and `holt`'s from 0.16 to 1.64, after the same defect was repaired in the linear, gradient and kernel models

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A weight column in any unit but "about 1" (a volume, a probability, a
  duration) is a plausible setting; every row is served and the fit is near the no-model level.
- **Where:** `crates/rheon-core/src/leaf_linear.rs:445` (the perceptron's gradient
  `2 (y_hat - y) w`), `:511-515` (`ew = 2 learning_rate * w`), `:750`
  (`pen = ridge / w_sum`); builder settings `leaf_learning_rate`, `leaf_ridge` of
  `hoeffding_tree_regressor` and `hat_regressor`, the trees inside `arf_regressor`,
  `pred_learning_rate`, `pred_ridge` of `amrules`; by measurement also `sgt_regressor` and
  `amf_regressor`, whose code was not read.
- **What happens:** the trees' structure is unit-free (the grace period, the child floor and
  the split test use Kish's size), but a leaf's perceptron steps by `learning_rate * w` and a
  leaf's ridge is `ridge` pseudo-rows of weight 1 against the raw weight sum, so a factor on
  every weight is a factor on the step and on the prior.
- **Evidence:** `wunits.py` (newest build, `wunits.b5.out`; build of 2026-12-13,
  `wunits.b4.out`): the linear stream of [OUT-01](#out-01) with a weight column equal to 1, 1e-6 or 1e6 on
  every row; error against the true mean over rows 1,000 on, newest build:

  | model | w = 1 | w = 1e-6 | w = 1e6 |
  |---|---|---|---|
  | `ewridge`, `rls`, `kalman`, `huber`, `quantile`, `expectile`, `lasso`, `sgd`, `pa`, `fm`, `ar`, `krls`, `knn_regressor` | — | same to four digits | same to four digits |
  | `hoeffding_tree_regressor` | 0.2267 | 0.9960 | 1.0064 |
  | `hat_regressor` | 0.2877 | 0.9559 | 0.9949 |
  | `arf_regressor` | 0.2600 | 0.7045 | 0.5631 |
  | `amrules` | 0.2731 | 1.3580 | 1.1632 |
  | `sgt_regressor` | 1.0353 | 1.5912 | 2.3047 |
  | `amf_regressor` | 0.4926 | 1.4810 | 0.5315 |

  (The true mean's standard deviation is 1.568.) `wunits2.py` locates it for the Hoeffding
  tree: with `leaf_prediction="mean"` the error is 0.9823 at every weight (the structure does
  not move); with the default leaf it is 0.164 at w = 0.5, 0.227 at 1, 0.311 at 2, 0.617 at 10;
  with `leaf_model="ridge"` 0.462 at 1 and 0.595 at 1e6. On the build of 2026-12-13 the same
  script shows the defect where it has since been repaired: `rls`, `kalman` and `sgd` served
  no row at all at w = 1e-6, `sgd` gave 0.451 at 1e6, `krls` 1.565 at 1e-6.
  The other harness cases under the same three weights (`wunits3.py`, `wunits4.py`,
  `wunits5.py`, newest build; 73 cases, outputs compared column by column with the w = 1 run):
  4 refuse a weight with a reason, 52 are unchanged to 1e-6 of a column's spread, 17 move, of
  which these by more than a tenth of a spread on more than a few rows. `holt` with
  a season: error against the true mean 0.1555 at w = 1, 1.6396 at 1e-6, 0.1593 at 1e6 (on
  2026-12-13 every row was withheld at 1e-6). `hmm`: at w = 1e-6 every `predicted_state` is
  0.500 and `state` is right on 84.8% of rows where it is 96.8% at w = 1 (consistent with
  transition counts in the weights' unit never outweighing the Dirichlet pseudo-count of 1 a
  cell; not read in the code). `sgt_classifier`: accuracy
  0.681, 0.510, 0.386; `amf_classifier` 0.740, 0.510, 0.730. `dependence`'s mutual information
  moves by a median 0.13 to 0.41 of its spread at 1e-6, `dynamic_factor`'s predictions by up to
  0.29, `ddsketch`'s quantiles on a few rows. `realized` and `power_variation` scale with the
  weight, which a weighted sum should. Small: `sarima` (1,0,1) changes 22 rows' null pattern at
  1e-6, and single rows move in `vector_ar`, `pca`, `tdigest`, `hat_classifier` and
  `arf_classifier`. The Hoeffding classifier, `ew_class`, `multinomial`, `ordinal`, `tobit`,
  `knn_classifier`, `glm`, `ftrl`, `garch`, `ew_cov`, `kmeans`, `bocpd`, `deco`, `hawkes`, the
  bandit and the rest are exact.
- **How it got here:** plan entry 788 ("every prior, ridge and step stated in rows reads a row
  at the stream's own weight, so a factor on every weight moves no fit") lists seven models and
  repairs each; plan entry 802 added `ewridge`'s prior and the bandit. A tree's leaf perceptron
  is `sgd` and its leaf ridge is `rls` in small, and the four builders added since (the
  adaptive tree, the adaptive forest, the rules, the gradient tree) were built on the same
  leaves, so the list's omission was copied four times.
- **Since:** the build of 2026-12-13 for `hoeffding_tree_regressor` and `amf_regressor`
  (0.993 and 1.481 at w = 1e-6; older builds not run with this script); the newest for the four
  newer builders.
- **A better answer:** read `w / m` in every leaf's step and prior, in `holt`'s seasonal
  update and in `hmm`'s transition counts, with `m` the stream's decayed mean weight as the
  repaired models keep it; one helper shared by the leaf models and the stand-alone `sgd` and
  `rls` would have made the repair reach both. And hold the property with one test over every
  builder (this script's shape: three constant weights, outputs equal), so that a new model
  cannot arrive without it.
- **Checked:** run (builds of 2026-12-13 and the newest)
- **The lead's note:** Counted under [FRS-05](MODELS.md#frs-05), [FLT-04](MODELS.md#flt-04) and [CHG-04](MODELS.md#chg-04): the same defects, met here from another side. This entry runs the six tree kinds, the seasonal `holt` and `hmm` side by side at weights of 1e-6 and 1e6.

<a id="out-12"></a>
#### OUT-12: the 64 MiB default cap of the Mondrian forests, set for both on 2026-12-12, improved `amf_regressor` by a third and made `amf_classifier`'s log loss 8% worse in every seed

- **Kind:** accumulated decision
- **Severity:** Low. The classifier's newest output equals a third-party implementation's; the
  older, smaller forest was better on this stream, so one default serves the two models
  unequally.
- **Where:** `python/rheon/_spec_amf.py` (`max_state_bytes` default of `amf_regressor` and
  `amf_classifier`; plan entry 694).
- **What happens:** before the change a forest stopped growing at 256 KB; after it the forests
  grow through any stream of this size. Deeper trees helped the regression (finer cells on a
  step-and-sine target) and hurt the classifier's probabilities (a likely reason, not tested:
  cells with few rows give over-confident class shares that the aggregation does not fully
  temper).
- **Evidence:** `amfc_seeds.py`, three Gaussian blobs, 6,000 rows, eight seeds, defaults; log
  loss and accuracy over rows 1,000 on: first build of 2026-12-12, 0.6004 and 0.7456; second
  build of 2026-12-12 and the newest (identical), 0.6475 and 0.7351; worse in 8 of 8 seeds.
  `amfc_ref.py`: the Bayes log loss of the stream is 0.553, and river's `AMFClassifier`
  (10 trees, its defaults, progressive validation) gives 0.6488 and 0.7356 on the first seed,
  where the newest build gives 0.6493: the excess over Bayes went from 0.047 to 0.094.
  `amfc_cap.py` confirms the cap is the cause: the newest build with
  `max_state_bytes=262144` gives the older build's log loss to four digits on each seed
  (0.6076, 0.5944, 0.6089, 0.5974), 1 MiB gives 0.614 to 0.603, 4 MiB already 0.649 to 0.639.
  `amf_regressor` on the step-and-sine stream (harness, one seed): error against the true mean
  0.569 before, 0.380 after.
- **How it got here:** a rule the owner set on 2026-12-12 gave both forests one default cap
  (commit `b27fd1e5a`), judged on the regressor's error-against-cap curve; the classifier
  inherited it.
- **Since:** the second build of 2026-12-12.
- **A better answer:** measure the classifier's log loss against the cap on labelled streams
  as was done for the regressor, and either give the classifier its own default or temper the
  leaves' class shares (a larger `dirichlet`, or aggregation weights on log loss at depth) so
  that growth does not cost calibration.
- **Checked:** run (both builds of 2026-12-12 and the newest; river for the reference)

### Earlier findings rechecked (OUT)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| (none) | — | — | The harness nevertheless re-measures several earlier repairs; see [OUT-03](#out-03) (the `garch` start gate under heavy tails and its cost), [OUT-07](#out-07) (`krls` scale) and the list below (`ew_cov` shrinkage, the scale-free ridge). |

### Checked and found sound (OUT)

- Builds of 2026-12-11 and the first of 2026-12-12: all 107 cases identical in every column
  (`compare.out`).
- `ewridge` (twelve configurations: no decay, half-life, window, weights, zero weights,
  sessions, groups, embargo, `min_weight`, conformal, metrics): predictions within 5e-6 across
  all five builds on unit-scale streams (1e-4 of the fit's own error), error against the true
  mean unchanged to five digits; identical between 2026-12-13 and the newest. Withheld first
  rows 7 then 14 (of 10,000) from 2026-12-13.
- The scale-free default ridge: `ewridge`, `huber`, `quantile` unchanged by a change of units
  to four digits in the newest build (`units.py`), and `ewridge` at the defaults now equals
  `standardize=True` on the mixed-units stream (0.1481 both).
- `ew_cov` (no decay, half-life, window, mixed units with t(4) tails, `pca=2`, `partial_corr`
  and `mahal`): identical in all five builds; correlations' root mean square z against the
  truth 1.08 to 1.32 on Gaussian rows; standard deviations within 0.2% (4% low on average
  under t(4) tails with a half-life of 500; how much of that is the decayed estimator's own
  skew on heavy tails was not separated).
- `ew_cov` with `shrinkage="ledoit_wolf"` on mixed units: standard deviations wrong by a factor
  e^4.4 through 2026-12-12, right from 2026-12-13 (mean log ratio -0.04), z 4.2 then 1.7 then
  1.6.
- `garch` once started: root mean square log ratio of `var` to the true conditional variance
  0.0135 (normal), 0.035 (`dist="t"` on t(5)), identical across builds; the series times 1e-4
  gives the same output scaled (unit-free).
- `glm` (Poisson, binomial, rare binomial, with and without a half-life): steady-state error
  unchanged across builds; the `not_identified` gate added on 2026-12-12 withholds 0.4% to
  2.5% of rows and lowered the first 1,000 rows' error (rare binomial 0.0203 to 0.0147, largest
  early error 6.96 to 2.35 on Poisson). Eight seeds, newest against 2026-12-13: no systematic
  change (`seeds.py`, t -0.05).
- `rls`, `kalman`: the newest default noise gate withholds 12 rows where 6 were; `kalman`'s
  first 1,000 rows improved in 8 of 8 seeds (0.180 to 0.161), steady state unchanged.
- `sarima`, `hoeffding_tree_regressor`: predictions moved between 2026-12-13 and the newest by
  2 to 11 times the fit's own error on single rows, but over eight seeds neither is
  systematically better or worse (t 0.3, -0.5, 0.6).
- `huber`: moved in rows 16 to 505 (the adaptive first refit), by 1e-4 after; error unchanged
  (0.0504 against 0.0505, eight seeds).
- `ar`, `lasso`, `sgd`, `pa`, `ftrl`, `expectile`, `holt`, `vector_ar`, `spectral`, `marginal`,
  `realized`, `power_variation`, `dist_fit`, `ewm_moments`, `pca`, `deco`, `corrchange`,
  `dependence`, `tdigest`, `ddsketch`, `audit`, `kmeans`, `micro`, `hmm`, `bocpd`, `seqtest`,
  `ew_class`, `amf_*`, `random_cut_forest`, `hawkes`: identical between 2026-12-13 and the
  newest (`expectile` to 4e-15); where they moved earlier the error against the truth did not
  rise by more than 1%, except `amf_classifier` ([OUT-12](#out-12)).
- `ewridge` with `conformal=0.9` (harness case `ewridge.conformal`, all five builds): the
  interval covers the target on 0.892 to 0.896 of the first 200 rows, 0.899 to 0.900 of rows
  200 to 1,000 and 0.8999 of rows 1,000 on; mean width 3.30 against 3.297 for a Gaussian of
  the stream's own noise. `emit_metrics`: the last `r2` is 0.704 (0.714 in the population).
- The bandit (`bandit_units.py`): on the build of 2026-12-11 the recommended arm was the truly
  best one on 98.6% of rows as drawn, 40.5% with the features times 1e-4 and 24.7% with the
  reward times 1e-4; in the newest build the recommended arm is identical on every row under
  all three changes of unit.
- The 14 builders new since 2026-12-13 all run at the defaults without refusal and, `fm`
  apart, are unit-free on the linear stream.
- The newer builders against the truth at the defaults (harness, newest build, one seed):
  step-and-sine target with noise 0.5, error against the true mean: `arf_regressor` 0.280,
  `hoeffding_tree_regressor` 0.362, `hat_regressor` 0.382, `amf_regressor` 0.380,
  `knn_regressor` 0.495, `sgt_regressor` 0.499, `krls` 0.568, `amrules` 0.608. Three blobs
  (Bayes log loss about 0.553): `multinomial` 0.551, `ew_class` 0.551, `hoeffding_tree_classifier`
  0.585, `arf_classifier` 0.586, `hat_classifier` 0.607, `amf_classifier` 0.644,
  `sgt_classifier` 0.683. `tobit` with `left=0`: 0.023 from the censored mean, 0.2% of rows
  withheld. `multinomial` withholds its first 159 rows of 6,000 (`not_identified`), `ordinal`
  26 of 8,000.
- Classifiers and clusterers under a change of units (`units_cls.py`, newest build): `glm`
  binomial, `sgd` logistic, `ftrl`, `multinomial`, the Hoeffding, adaptive and gradient tree
  classifiers, the adaptive forest, `knn_classifier`, `kmeans`, `gmm` and `hmm` give the same
  loss or accuracy on all three frames; `amf_classifier` moves as [OUT-09](#out-09) describes (0.552 to
  0.619).

### Leads not confirmed (OUT)

- The 2.2.0 build was not available: whether [OUT-06](#out-06), [OUT-07](#out-07)'s second step and the repairs of the
  weights' unit are in the release or only in `main` is not known. `run_b6.sh` settles it.
- `tobit` with neither `left` nor `right` behaves exactly as `left=0.0` (`tobit_probe.py`), so
  on an uncensored target that goes below 0 its `pred` is the censored mean, 0.99 from the true
  mean on the linear stream. The docstring states the default (`_spec_tobit.py:65-69`); a
  target with no value at the limit could be told so, and is not.
- `ew_class` with `precision_prior=1.0` (a required setting, in raw squared feature units) goes
  from a log loss of 0.525 to 0.590 with two features rescaled and 0.829 with all features
  times 1e-4 (`units_cls.py`); the alternatives `reg_param` and `var_smoothing` were not run.
- The bandit's first scores grew across builds on the same rows (row 2: 2.3, 9.2, 82.0; by row
  50 within 5%): a Student-t bound on one or two degrees of freedom would do this, and in a
  logged stream it changes no learning; its effect on a closed loop's first pulls was not run.
- `sgt_regressor` (1.04) and `pa` (1.10) at the defaults leave the error on the linear stream at
  the noise level or above after 10,000 rows, against 0.045 for least squares; whether that is
  the methods' published behaviour at these defaults was not compared with a third-party
  implementation.
- `ewridge` withholds 50 first rows of 12,000 on the weighted session stream where it withheld
  26 before 2026-12-13; the rows' error was not compared with the served ones'.

<a id="area-tst"></a>
## Tests: are they holding the code to the truth or to itself (TST)

### Coverage (TST)

Read: `docs/TESTING.md` (the sections on what the suite proves, the reference table, "An oracle,
not a golden number", mutation runs, the oracle ledger, "Where it is thin"); `oracles.toml`
(parsed whole: 140 groups, 1,329 cases, 551 `[[raised]]`, 67 `[[retired]]`, 76 `[[signoff]]`,
1 `[[rebased]]`); `budgets.toml` (parsed whole: 241 `[[raised]]`); `tests/ledger.py` (header);
`tests/test_golden_pipeline.py` (header, the re-pin narrative, its history);
`docs/records/ORACLE-COVERAGE.md` (the eight passes and the PARTIAL rows);
`docs/records/TEST-REALISM.md` (sections 1 to 3.1); `tests/convergence.py` and
`tests/test_convergence.py` (the registry, the streams, the bounds table);
`tests/test_learning_rate.py`; `tests/test_convergence_equivariance.py` (the header and the
table of builders); `tests/test_oracles.py` and `tests/test_second_opinion.py` (the quantile
classes); `tests/test_second_opinion_garch.py` and `tests/test_conformal.py` (assertions and
streams only); `crates/rheon-core/tests/golden_structured.rs` (the skewed-noise cases).
`oracle_hashes.toml` and the other `test_second_opinion*.py` files were not read.

Ran, under the newest build and the build of 2026-12-13: `five_a.py`, `five_b.py`,
`huber500.py`, `quantreg_se.py`, `sgd_units.py` (also the build of 2026-12-11) and
`ftrl_sched.py` (also the builds of 2026-12-11 and 2026-12-12); `lasso_units.py` under the
newest only. The counts from the ledgers and from history are by `ledger_stats.py` to
`ledger_stats4.py`, `ledger_q.py`, `budgets_stats.py`, `budgets_stats2.py` and read-only git.
The 2.2.0 build was not available when this was written, so statements about release 2.2.0
are read from the ledger at its tag, not run. None of the repository's own test files was
run. The Rust tests were read, not run. The mutation runs' results could not be examined (they live in CI).

### How this area got here (TST)

The suite grew in four layers, each a response to a failure of the one before. First came
fixed numbers: the Rust core's `golden.rs` and, from 2026-08-30, the Python
`test_golden_pipeline.py`, which says of itself that its constants "come from the current
implementation" and are held to an oracle elsewhere. Second, from September, the longhand
references (`tests/reference.py`, `reference_paths.py`) and the third-party second opinions
(`test_second_opinion*.py`, river, statsmodels, scikit-learn, arch and others), with the rule
that an oracle is written from the paper and never from the code. Third, on 2026-10-25 and
2026-10-26 (plan entries 278 and 280), the convergence registry (50 or more seeds, the worst
seed, a third-party batch fit on the same weighted rows) and the oracle ledger, which records
each grid's worst and 95th-percentile gap from its oracle and lets it move only down, or up
with a dated `[[raised]]` entry. Fourth, in November, two written audits by the owner's
request: which options no oracle holds (`ORACLE-COVERAGE.md`, eight passes from 2026-11-01 to
2026-11-28, ending at 253 covered rows, 16 partial, none uncovered) and which tests run on a
degenerate problem (`TEST-REALISM.md`, 2026-11-22, plan entry 550). Mutation testing of the
Rust core has gated changed lines since 2026-09-24.

That is a strong design, and most of what was tested here against an independent reference
held (see "Checked and found sound"). What the history shows, counted from the files:

- **The ledger is a ratchet on the code's own distance, and the distance has been raised
  often.** Of 551 raises, 200 are round-off floors and 4 tolerances (platform and round-off
  noise, by their stated reasons), and 347 move a measured statistical number up. 35 of those are from
  October, 59 from November and 253 from December; 125 cite a finding of an outside review
  (eleven distinct ids), most of the rest a plan entry (entries 587, 821, 751, 278 and 596
  account for 178). The median raise is 7%; 28 are more than twofold and 13 more than fivefold. Of
  the 305 keys ever raised and still in the ledger, 23 now stand at more than twice the value
  they had before their first raise, and 62 stand below it. Each raise carries a reason; no
  raise is sized against the statistic's own standard error by any rule ([TST-03](#tst-03)).
- **The fixed numbers move with the code.** `test_golden_pipeline.py` holds 1,834 pinned
  values. Its history shows pinned lines replaced in 10 commits in September, 28 in October,
  20 in November and 64 in December (1,420 pinned lines removed and 1,798 added in December
  alone, against the file's 1,834). Each re-pin is narrated in the file, usually with a
  replica "written from the docstrings" that reproduces the new numbers. So a golden says *that* an output moved and
  leaves *whether it should have* to that narrative. This is what the file says it is for;
  it means that in a month where as many pinned lines were replaced as three quarters of
  the file, the goldens were not what stood between a wrong change and a release.
- **Budgets.** 187 instruction-count raises, 179 of all 241 raises in December; 13 of the 76
  instruction and scaling keys ever raised now stand more than 1.2 times their first value
  (the largest `bocpd` 2.2 times, `glm_k20` 1.9 times). Counted only; the speed areas size them.
- **Where the oracles are independent and where they share the code's convention.** The
  repository is candid about most of it: `kmeans` and `micro` are held bit for bit by a
  transcription of the Rust; `conformal`, `seqtest`, `corrchange`, `rcov`, `deco`'s row
  estimate, and the robust and gradient models under a half-life are "definition only".
  Three further places share a convention without saying so, and each one has let a wrong or
  unit-bound output through: the quantile's "batch-smoothed" reference, which copies the
  code's bandwidth rule ([TST-02](#tst-02)); the equivariance class, which scales a parameter with the
  target and so never runs a default that is in the target's units ([TST-01](#tst-01)); and the
  schedule grid, whose hard assertion is a ratio that a worse start satisfies more easily
  ([TST-03](#tst-03)).
- **Mutation testing sees change, not error.** `cargo mutants` runs the Rust tests only (the
  guide says so, and that a cluster of survivors "almost always means its only oracle lives
  in the Python suite"). A mutant killed by a golden counts as caught; 499 mutants are
  listed as equivalent and 115 as tolerated; the selection a mutant runs excludes the 20
  statistical tests and 45 grids. So "no unlisted survivor since 2026-09-24" means every
  changed Rust line is pinned by some Rust test, which is a statement about regressions. It
  says nothing about whether the pinned behaviour is the right one: a default in the wrong
  unit or a biased estimator held by a golden is not something a mutant models.

The sum: the suite is very good at holding arithmetic to a written recursion and at noticing
movement, and weaker at the two things the request asks about. It does not, as a rule, size an
accepted movement against a standard error, and the streams read here sit at one target scale
(noise of 0.1 to 1, targets of order 1 to 10), so anything in the target's units that is right
at that scale passes everywhere it is tested.

### Findings (TST)

<a id="tst-01"></a>
#### TST-01: Gradient builders whose default step is in the target's units pass the equivariance tests, which scale the step with the target; at the defaults `sgd(loss="quantile")` on a returns-sized target is 125 times worse than the true median model

- **Kind:** accumulated decision, implementation
- **Severity:** High. A default gives predictions far worse than no model on a target in
  decimal returns, and learns nothing in 20,000 rows on a target in price units; no test
  can see it.
- **Where:** `tests/test_convergence_equivariance.py:145` (the table `Y_SCALE`), lines 175,
  180, 183 and 187 (`learning_rate=0.1 * c`, `0.01 * c`, `0.01 * c`, `c=1.0 * c`), and the
  header's "A parameter in the target's units is scaled with it" (from line 28);
  `python/rheon/_spec_gradient.py:129` (`learning_rate`: "target over squared feature units
  for quantile and epsilon-insensitive losses, and coefficient units under `"adagrad"`";
  default 0.01 without decay, 1.0 with `inv_scaling` under a half-life) and
  `python/rheon/_spec_gradient.py:856` (`pa`'s `c`, default 1.0, "in target units").
- **What happens:** Under a sign-valued loss a step moves a coefficient by `lr` times a
  feature whatever the target's size, under AdaGrad by about `lr / sqrt(t)`, and under
  `pa1` by at most `c`. So the default step is right only for a target whose spread is of
  the order of 1. The equivariance class was written to find "a constant in the target's
  units that should have been relative", and it did find and fix the clip and AdaGrad's
  epsilon (plan entry 278, D1 and D2). For the step itself it took the other road: the
  builder documents the unit and the test multiplies the parameter by the target's scale,
  "so the test checks the map as well as the arithmetic". A test built that way holds bit
  for bit at every scale and never runs the default at any scale but 1. The convergence and
  schedule streams read here for these losses have targets of order 1 to 10.
- **Evidence:** `sgd_units.py`. The canonical linear stream (20,000 rows, three unit
  features, Gaussian noise of 1), the target multiplied by 1e-4, 1 and 100, every keyword at
  its default except those named. Out-of-sample mean absolute error of `pred` over rows 2,000
  on, divided by that of the true conditional median; predicting the unconditional median
  alone scores 1.73. Identical on the newest build and the build of 2026-12-13.

  | spec | y × 1e-4 | y × 1 | y × 100 |
  |---|---|---|---|
  | `sgd(loss="quantile", quantile=0.5)`, no decay | 124.6 | 1.006 | 1.50 |
  | the same, `half_life=2000` | 5.01 | 1.001 | 1.735 |
  | `sgd(loss="epsilon_insensitive")`, no decay | 249.3 | 1.011 | 1.32 |
  | `sgd(schedule="adagrad")`, no decay | 1.41 | 1.12 | 1.755 |
  | `pa(mode="pa1")`, `half_life=2000` | 1.49 | 1.44 | 1.01 |
  | `sgd()` squared, default schedule (control) | 1.009 | 1.009 | 1.009 |
  | `quantile(quantile=0.5)`, the solve-based model (control) | 1.000 | 1.000 | 1.000 |

  At 1e-4 the quantile-loss fit's error is 72 times that of using no features at all; at 100
  the half-life fit equals using none (1.735 against 1.73). `ftrl_sched.py` shows the same for
  the schedule grid's own stream and setting: `sgd(schedule="adagrad", learning_rate=0.5)`
  has a worst excess squared loss over least squares of 0.0063 noise variances at 100,000
  rows, the number the ledger holds, and 10.3 noise variances with the target multiplied by
  100 (both builds).
- **How it got here:** 2026-10-07 (plan entries 202 and 203): `pa`'s tube was moved into
  units of the target's own EW spread; its `c` was not. 2026-10-26 (plan entry 278, commit
  `a360fe952`): the equivariance class made `sgd`'s clip and AdaGrad's epsilon relative and
  recorded the step as a documented unit, mapped in the test. Between 2026-12-11 and
  2026-12-14 (outside review, the earlier findings GLM-03 on `sgd`'s constant rate and GLF-05
  on `ftrl`'s `alpha`): the rate under a half-life became `inv_scaling` at 1.0, and `ftrl`'s
  squared-loss `alpha` was put in units of the target's spread `s_y`, on the stated ground that a pace in the target's own
  units is a defect. The same reasoning was not carried to the sign-valued losses, AdaGrad
  or `pa1`, and the test table still maps them. That change moved the half-life
  case from 124.7 to 5.0 at 1e-4 (the build of 2026-12-11 against those of 2026-12-13 and
  after) and left it in the target's units.
- **Since:** the build of 2026-12-11, the oldest tried. The test's mapping dates from
  2026-10-26; the rate's unit is older than that.
- **A better answer:** put these steps in units of the target's running spread, as `ftrl`'s
  `alpha` and `pa`'s tube now are (`lr * s_y` for the sign-valued losses and AdaGrad, `c *
  s_y` for `pa1`); the spread is already kept for the squared and Huber losses and for
  `pa`'s tube. Then delete the `* c` from the four rows of
  `Y_SCALE`, so the class runs the default at every scale. As a rule for the class: a
  parameter may be mapped in the test only when it has no default.
- **Checked:** run (newest build, builds of 2026-12-13 and 2026-12-11)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-tst-01). The entry's "125 times" is 157 on the second run's stream. "Learns nothing in 20,000 rows on a target in price units" is exact only under a half-life; without decay the fit has moved part of the way. Counted Medium (filed High): the wrong output is [GRA-02](MODELS.md#gra-02)'s and is counted High there; this entry is the test that cannot see it.

<a id="tst-02"></a>
#### TST-02: When QuantReg disagreed with `quantile` by 6 standard errors, the test's oracle was changed to a copy of the code's own smoothed estimator, and the ledger then held the disagreement through three releases

- **Kind:** accumulated decision
- **Severity:** Medium. The bias it let through is repaired on the newest build; release
  2.2.0 has it; and the tests as they stand would let a bias of 3 to 7 standard errors back
  in.
- **Where:** `tests/test_oracles.py:905` (the reference's bandwidth, the code's own rule
  `((3 + ln n) / n) ** 0.4` copied), `:945` to `:951` and `:980` (`assert in_se <= 3.0`;
  `assert (in_se <= bias_se + 0.3)`); `tests/test_second_opinion.py:2749` (tolerances 0.05
  and 0.08); `tests/convergence.py:573` (the 50-seed grid's registration: `quantile=0.5` on
  Laplace noise); `oracles.toml`, the cases `oracles.quantile_huge_ridge.tau_0_9_n_*_quantreg_se`.
- **What happens:** `quantile` minimises a kernel-smoothed check loss. Until 2026-12-22 its
  band was a fixed share of the residual scale, so the intercept carried a bias that did not
  shrink with `n` while the standard error did. Three tests stood in the way and none could
  stop it. (a) The convergence grid (26 cases, 50 seeds) runs the median on symmetric
  noise, where a symmetric kernel's bias is zero by symmetry. (b) `test_the_fit_is_quantregs`
  runs one seed at 20,000 rows with tolerances that are 7.1 (median) and 3.8 (0.9 quantile)
  of QuantReg's own standard errors, which the test's docstring gives as 0.007 and 0.021.
  (c) The grid against a constant measured the gap from QuantReg in standard errors, and on
  2026-10-26 the comment beside it records 2.01, 3.94 and 6.26 at 5,000, 20,000 and 80,000
  rows, "the band's bias ... is what grows in standard errors". The response was to hold the
  stream within 0.3 standard errors of a numpy "batch-smoothed fit" at the code's own
  bandwidth, and to QuantReg only as far as that copy is from QuantReg (`in_se <= bias_se +
  0.3`). That reference agrees with the code about the one thing in question. The ledger then
  recorded 3.93 and 6.26 as the numbers to hold.
- **Evidence:** read: `oracles.toml` at the tag `v2.2.0` holds
  `tau_0_9_n_20000_quantreg_se` worst 3.93 and `tau_0_9_n_80000_quantreg_se` worst 6.26; at
  `bf97942`, after plan entry 821, 0.48 and 0.42. Run, `quantreg_se.py`: the stream of
  `test_the_fit_is_quantregs` (two features, `Exp(1)` noise), `quantile` at its defaults, no
  decay, six seeds, against statsmodels' `QuantReg` in its own standard errors:

  | build | tau | rows | max abs gap, seed 3 (the test's bound) | intercept, mean gap in s.e. (range) |
  |---|---|---|---|---|
  | 2026-12-13 | 0.5 | 20,000 | 0.0020 (0.05) | +0.37 (+0.10 to +0.58) |
  | 2026-12-13 | 0.5 | 80,000 | 0.0031 | +0.91 (+0.70 to +1.04) |
  | 2026-12-13 | 0.9 | 20,000 | 0.0411 (0.08) | +1.94 (+1.28 to +2.61) |
  | 2026-12-13 | 0.9 | 80,000 | 0.0421 | +4.10 (+3.57 to +4.35) |
  | newest | 0.5 | 20,000 | 0.0031 (0.05) | +0.00 (-0.13 to +0.19) |
  | newest | 0.5 | 80,000 | 0.0002 | +0.06 (-0.06 to +0.19) |
  | newest | 0.9 | 20,000 | 0.0039 (0.08) | -0.15 (-0.51 to +0.05) |
  | newest | 0.9 | 80,000 | 0.0017 | +0.02 (-0.11 to +0.22) |

  The test's docstring says the fit "is 0.005 and 0.006 off"; on the build of 2026-12-13 it
  was 0.041 off at the 0.9 quantile, seven times that and half the tolerance, with every
  seed's intercept above QuantReg's. Under a half-life (`five_b.py C`: `Exp(1) - 1` noise,
  three features in units of 1, 100 and 0.01, `half_life=2000`, 12 seeds, against the batch
  weighted pinball minimum by scipy's `linprog`, in the batch fit's own standard error over
  seeds):

  | build | tau | intercept: mean gap (rms, max) | slopes: rms gap |
  |---|---|---|---|
  | 2026-12-13 | 0.9 | +1.44 (1.52, 2.45) | 0.29 to 0.36 |
  | 2026-12-13 | 0.5 | +0.23 (0.41, 0.70) | 0.21 to 0.23 |
  | newest | 0.9 | -0.08 (0.24, 0.61) | 0.21 to 0.37 |
  | newest | 0.5 | -0.02 (0.23, 0.55) | 0.12 to 0.17 |

  So the defect is repaired on the newest build in both settings, and the present finding is
  the test structure: at `bf97942` the hard assertions still allow 3 standard errors from
  QuantReg at 20,000 rows on a constant, 3.8 to 7.1 on the regression stream, and any
  distance at all that the copied reference shares.
- **How it got here:** 2026-09-15 (commit `eb26cfcbb`): the smoothed Newton fit and
  `test_the_fit_is_quantregs` with tolerances about ten times the measured gap. 2026-10-25:
  the grid on a constant holds 3 standard errors at 20,000 rows. 2026-10-26: the band is
  redrawn, the gap is measured growing to 6.26 standard errors, and the oracle becomes the
  batch-smoothed copy (plan entry 278; in the tree from release 1.4.0). 2026-10-26 to
  2026-12-04: 19 raises of that group's numbers. Releases 2.0.0, 2.1.0 and 2.2.0 ship it.
  2026-12-22 (plan entry 821): the band is made to shrink with `n`; 41 raises cite it, 27 in
  this group (the stream is now up to 5 times further from the copied reference, and closer
  to QuantReg).
- **Since:** 2026-10-26 for the test structure; the bias itself is in every build before the
  newest.
- **A better answer:** hold QuantReg (or the weighted linear program under a half-life)
  directly, in its own standard errors, at each length: worst seed under about 1, mean over
  seeds within three standard errors of the mean of zero, so a bias that grows with `n` fails
  at the longest length. Add a skewed-noise, off-median case (0.9 on `Exp(1)`) to the
  50-seed convergence grid. Keep the batch-smoothed copy only as a statement about the
  one-pass error, never as the bound on the distance from the truth. State the tolerance of
  `test_the_fit_is_quantregs` in standard errors and correct its docstring.
- **Checked:** run (newest build and build of 2026-12-13); the release's numbers read

<a id="tst-03"></a>
#### TST-03: The oracle ledger holds each number to what the code last produced and has no bound in the statistic's own units, and some hard assertions beside it are ratios that a worse result passes more easily

- **Kind:** accumulated decision
- **Severity:** Medium. It is the mechanism by which [TST-02](#tst-02) stood for two months, and it has
  just passed a fivefold loss at a default without sizing it.
- **Where:** `oracles.toml` (header lines 13 to 20: a raise needs the key, the two values,
  a date, a reason and a changelog text); `tests/test_learning_rate.py:157` to `:175` and
  `:260` to `:261` (the schedule grid: `assert worst[1] * f1 <= worst[0]`,
  `assert worst[2] * f2 <= worst[1]`, with `f1`, `f2` "set at about half of what 50 seeds
  measured"); `tests/test_convergence.py:285` to `:340` (bounds "Measured ...", in
  coefficient units).
- **What happens:** A ledger case fails when its gap grows by more than 2%, and passes again
  once a `[[raised]]` entry gives a reason. The check on a raise is that the entry exists and
  the changelog has its text. Nothing asks how large the new gap is against the estimator's
  standard error or against what the method can reach, so the ledger cannot tell a price
  worth paying from a regression with a good story, and it holds a wrong number as firmly as
  a right one (the 6.26 standard errors of [TST-02](#tst-02) were a ledger value). Where the test's own
  assertion is absolute and derived, that does not matter. Where it is a rate or a ratio, it
  does: the schedule grid asserts only that the worst seed's excess loss falls by a factor
  per decade of rows, which a larger excess at 1,000 rows makes easier.
- **Evidence:** read, the ledger for `learning_rate.schedules.ftrl_squared_*`: at 1,000
  rows 0.54 raised to 4.34 on 2026-12-13 (eightfold; later tightened to 0.075); at 10,000
  rows 0.0052 raised to 0.032 and at 100,000 rows 0.0023 raised to 0.0116 on 2026-12-14
  (six- and fivefold), where they stand. The grid's assertions passed throughout. Run,
  `ftrl_sched.py`: the grid's stream and setting rewritten (five features of unequal scale,
  noise 1, `ftrl(loss="squared", l1=0, l2=0)`, which is also what the builder's defaults
  give), 10 seeds, worst excess mean squared loss over least squares, in noise variances and
  in units of `k sigma^2 / n`, least squares' own expected sampling excess:

  | build | 1,000 rows | 10,000 rows | 100,000 rows | the same, target × 100, 100,000 rows |
  |---|---|---|---|---|
  | 2026-12-12 | 0.346 (58) | 0.0143 (24) | 0.0014 (23) | 19.7 (329,000) |
  | 2026-12-13 | 3.97 (662) | 0.0038 (6) | 0.0014 (23) | 27.0 (450,000) |
  | newest | 0.054 (9) | 0.0145 (24) | 0.0068 (113) | 0.0068 (113) |

  The change bought what it was made for (the last column: the old default was useless on a
  target in other units, which no grid ran, as in [TST-01](#tst-01)) and cost a factor of five at
  100,000 rows on a target of order 1. Both facts are in the raise's reason. What is missing
  is any statement of whether 113 times least squares' sampling excess, growing with `n`
  (9, 24, 113), is acceptable for the default: over the last decade the
  excess falls 2.1 times on these 10 seeds (2.8 times on the ledger's 50), where the bound
  asks for 1.5 times and the comment beside it claims `n^-0.5`, which is 3.2 times. The
  same file's `sgd adagrad` case reads 105 at 100,000 rows and has never been raised or
  questioned, since it was measured that way first.
- **How it got here:** plan entry 280 (2026-10-26) built the ledger so that a gain is kept
  and a loss is explained; the owner's standing yardstick for a moved output (the statistic's
  standard error on a realistic stream) is a rule the owner set on 2026-11-20 for speed
  changes that move an output; it was never attached to the ledger. In December, 253 measured numbers
  were raised; 125 of the 347 raises on record accept the side effects of fixes to defects
  that an outside review found and the grids had not.
- **Since:** 2026-10-26.
- **A better answer:** give each statistical case a second, fixed number beside the ratchet:
  an acceptance bound in the statistic's standard error (or, for a first-order method, in
  multiples of the batch optimum's sampling excess), derived and written once, that a raise
  may not cross without the owner's decision. Record on each raise the new gap in those
  units. Replace ratio-only assertions by a ratio and a level.
- **Checked:** run (newest build, builds of 2026-12-13 and 2026-12-12); the ledger read

<a id="tst-04"></a>
#### TST-04: `conformal` is held by a replay of its own recursion and by long-run coverage; on heavy-tailed noise at a 0.99 level the first 500 rows cover 97.8%

- **Kind:** theory, accumulated decision
- **Severity:** Low. The long-run coverage that the documentation promises holds to the
  fourth digit; the early shortfall is twice the nominal miss rate, at a level where misses
  are what the user is counting.
- **Where:** `tests/test_conformal.py:334` (the replay over the bank's own `pred`, `resid`
  and `sigma`), `:469`, `:490`, `:568` (the telescoped bound and long-run coverage);
  `docs/DIAGNOSTICS.md:769` to `:771` (the multiplier starts at the Gaussian quantile).
- **What happens:** The band is `pred ± m · sigma`, with `m` started at the Gaussian
  quantile of the level and moved by a small step a row. On noise with heavier tails than a
  Gaussian the starting `m` is too small at a high level, and the band under-covers until
  `m` has climbed. The replay cannot see this (it reproduces the recursion), and the coverage
  tests read the long run.
- **Evidence:** `five_a.py B`: `ewridge` with two features, `half_life=2000`, the noise a
  GARCH(1,1) with Student-t innovations of 5 degrees of freedom (the canonical generator),
  40 seeds of 20,000 rows, `conformal` at 0.9 and 0.99, other keywords default. Identical on
  the newest build and the build of 2026-12-13.

  | level | all rows | rows before 500 | rows 500 to 2,000 | top decile of true variance | bottom decile |
  |---|---|---|---|---|---|
  | 0.90 | 0.9002 | 0.9026 | 0.9009 | 0.790 | 0.943 |
  | 0.99 | 0.9890 | 0.9776 | 0.9853 | 0.946 | 0.999 |

  At 0.99 the first 500 rows miss 2.24% against 1% (about 17 binomial standard errors over
  19,680 rows). The last two columns are the known limit of a marginal guarantee with a slow
  scale, not a defect: the band follows `sigma` at the fit's half-life, so in the most
  volatile tenth of rows a 90% band covers 79%. The documentation states the long-run
  guarantee and does not state this.
- **A better answer:** start `m` from the running quantile of `|resid| / sigma` once a few
  dozen residuals exist, or state the warm-up in the documentation; add a coverage check over
  the first rows at a high level on heavy-tailed noise; say in the guide that coverage is
  marginal and that `sigma`'s memory sets how far conditional coverage can sag in a
  volatility cluster.
- **Checked:** run (newest build and build of 2026-12-13)
- **The lead's note:** Counted under [INF-03](MODELS.md#inf-03): the same defect, met here from another side.

### Earlier findings rechecked (TST)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| (none) | | | The quantile bias and `ftrl`'s target units, found in earlier rounds under other ids, were re-run here as part of [TST-02](#tst-02) and [TST-03](#tst-03): both repaired on the newest build. |

### Checked and found sound (TST)

- `ewridge`'s `se_coef` under a half-life, which only the longhand reference holds: over 300
  seeds (features in units of 1, 100 and 0.01, correlated at 0.5, Student-t noise of 4
  degrees of freedom) the standardised error `(coef - truth) / se_coef` has standard deviation
  1.00, 0.99, 1.03, 1.03 at `half_life=500` and 0.96, 1.01, 0.99, 1.00 without decay; tail
  shares 0.027 to 0.08 against 0.05 (`five_a.py A`, newest build and 2026-12-13).
- `huber` under a half-life ("definition only" in the guide): 12 seeds, 5% outliers of 20
  standard deviations, `half_life=2000`; the fit is 0.16 to 0.24 (rms) of the batch weighted
  Huber fit's standard error from that fit, and its error against the truth is the batch
  fit's own (`five_b.py D`, both builds).
- `glm` with `family="binomial"` under a half-life (the coverage record: "binomial ... not at
  all"): within 0.013 to 0.022 (rms; 0.056 at most) of a standard error of statsmodels' `GLM`
  at the decayed weights, 12 seeds (`five_b.py E`, both builds).
- `seqtest` under the null ("definition only"): of 2,000 streams of 5,000 rows, 3.6% and
  3.3% ever cross `log 20` on either side for fair signs, 2.4% and 3.4% for symmetric
  Student-t values, 3.4% and 2.3% with 60% exact zeros; the bound is 5% a side (`five_a.py
  F`, both builds).
- `conformal`'s long-run coverage on GARCH noise with heavy tails: 0.9002 at 0.90 and 0.9890
  at 0.99, each seed within 0.0007 of the level at 0.90 (`five_a.py B`).
- The largest raise in the ledger, `convergence.sgd_huber.consistency_at_500` (138 times,
  2026-12-16, plan entry 751), is what its reason says. The old number was the refit landing
  exactly on the row the grid read (0.007 of a standard error at row 500, against 0.5 at row
  400 and 0.35 at row 1,000 on the build of 2026-12-13); the new default is closer to the
  batch fit before row 500 (median 0.12 to 0.16 against 0.22 to 0.24; `sgd` 0.46 to 0.47
  against 0.9 to 1.3) and the same after it (`huber500.py`, both builds). The old cell was a measurement
  at a lucky row; the raise corrected the test's reading, not the model.
- The skewed-noise golden for `quantile` in the Rust core, which the realism record of
  2026-11-22 describes as 0.16 expected, 0.23 measured, tolerance 0.15: at `bf97942` it is
  held to the noise's own quantile within 0.05 over ten seeds (read).
- The other parameters the equivariance class scales with the target have no default, so
  no default is hidden by the scaling: `lasso`'s `penalties` is a required keyword
  (`lasso_units.py`), and `kalman`'s `obs_var` is estimated unless given (read).
- The repository's own description of its oracles is accurate where sampled: the registry's
  oracles are third-party batch fits on the same weighted rows; the transcriptions and
  "definition only" rows are labelled as such.

### Leads not confirmed (TST)

- `sgd(loss="huber")` at the registry's setting sits at a median 0.5 of a
  least-squares standard error (worst seed 1.1 to 1.4) from the batch Huber fit at every
  length from 500 to 8,000 rows, and 15% further from the truth than the batch fit at 8,000 (`huber500.py`). The
  bound beside it is a rate of -0.35, which a constant distance in standard errors meets.
  Whether that distance is the method's or a mis-sized rate was not settled.
- `pa(mode="pa1")` at its defaults scores 1.44 times the true model's error on the unit
  target of [TST-01](#tst-01), worse than at 100 times the scale (1.01). The registry holds `pa` only to
  "wanders in a neighbourhood set by C"; whether the default `c` is right at any scale was
  not examined.
- Mutation testing: how many of the core's caught mutants are caught only by a golden or a
  frozen-state test is the number that would say how much of the mutation score is
  regression-pinning. It needs the CI runs' per-mutant logs, which were not available.
- The 16 PARTIAL rows of the coverage record and the models added after its last pass
  (2026-11-28) were not re-inventoried; the record's counts are a month old.
- `oracle_hashes.toml` (230 commits) lets the gate skip a grid whose hashed outputs are
  unchanged; whether a hash can stay fixed while an oracle library's answer moves was not
  examined beyond the ledger's rule that a moved library version fails.
- Release 2.2.0 was not run; the quantile numbers given for it are the ledger's at its tag.

<a id="area-arc"></a>
## Architecture: structure, growth and process (ARC)

### Coverage (ARC)

Read: the workspace and crate manifests; `crates/rheon-core/src/model.rs` (the `OnlineModel`
trait and its defaulted methods, lines 1176 to 2040); the plumbing's `min_weight` gate and its
reason codes (`crates/rheon-polars/src/stream.rs` around line 4425, `stream/reasons.rs`) and
the per-kind default floor (`spec/decay_defaults.rs:179`); `docs/EXTENDING.md` (the rule table
of step 1, step 12, the lists kept by hand); the rule file at the repository root and
`docs/records/AGENT-WORKFLOW.md` in full; `tests/test_weight_scale.py`,
`tests/test_convergence_equivariance.py` (head and tables), `tests/convergence.py` (the
registry's exemption table), `tests/test_model_registry.py` (the minimal spec of each kind),
`crates/rheon-core/tests/model_contract.rs` and its `weight_scale.rs` section;
`crates/rheon-core/src/leaf_linear.rs` (head); `scripts/gate.sh` (what each tier runs);
`oracles.toml` (its raises, by script). Measured from history with read-only git: size by
release, churn by file, schema versions, saved-state exceptions, trait methods and model kinds
by release (`growth.sh`, `history.sh`).

Run, on the newest build unless a build is named: one sweep of four unit changes (weights,
clock, target, features) over all 66 kinds at the registry's minimal specs (`sweep.py`, also
on the build of 2026-12-13); the plumbing's shared diagnostics for every kind that predicts a
number (`diag.py`, both builds); a table of every feature-driven regressor at its defaults on
the canonical linear stream in five unit systems (`units.py`; `rls` and `pa` also on the four
older builds); and the follow-ups each finding names (`rls_units.py`, `rls_delta.py`,
`levels.py`, `fm_units.py`, `tree_weights.py`, `class_units.py`, `sparse_target.py`,
`late_target.py`, `shared_factor.py`, `ledger.py`).

Not covered: the Rust tests (they cannot be run here), the command line and the Rust bank
crate, the instruction and memory budgets, the classifiers under a change of the target's coding, and the 2.2.0
release build, which was not available while this was written. The mathematics of each model
belongs to the family areas; this file reads the models only for what the structure does to
them.

### How this area got here (ARC)

**Shape.** Nine crates: `rheon-core` (the models, no Polars; 612 source files, 546,000 lines),
`rheon-polars` (the bank and the streams; 255 files, 160,000 lines), and thin crates for the
codec, the loader, the command line, the Python extension, the Rust bank, the benchmark cases
and a test kit. The dependency direction is clean: the core depends on no plumbing, and the
Python layer (80 files, 62,000 lines) builds specs and reads structs. A model is one
`ModelState` variant behind the `OnlineModel` trait, and `docs/EXTENDING.md` lists seventeen
steps a new kind touches, most with a test that fails on omission.

**Growth** (`growth.out`, `history.out`). Rust source was 10.1 MB at 2.0.0 (2026-11-20),
19.6 MB at 2.1.0 (12-04), 25.7 MB at 2.2.0 (12-17) and 28.5 MB at this commit, six days later;
commits ran at 480 to 780 a week from mid-November. There were 22 model kinds (builders and
`ModelState` variants) at 2.0.0, 47 at 2.1.0, 49 at 2.2.0 and 66 now: seventeen kinds (the adaptive, gradient and random-forest
trees, the rule learner, the three online wrappers, both nearest-neighbour kinds, `fm`,
`tobit`, `multinomial`, `ordinal`, `dynamic_factor`) arrived in the six days after the last
release. The trait grew from 31 methods at 2.0.0 to 80, of which six are required and 74 carry
a default ("no such gate", "no weight per target", "no reason of its own"); the state schema
went 67, 72, 75, 76; the saved-state exceptions the rule file counts went from 44 (12-04) to
80 (12-17) to 97. Since 2.0.0 the plumbing's `stream.rs` was changed by 210 commits, `spec.rs`
by 191, the core's `lib.rs` by 191; 613 of the 3,151 commit subjects since 2.0.0 name a fix,
a review or a repair. A source file may not pass 260,000 bytes (200,000 when the test was
written on 2026-08-30): `lasso.rs` is 238 bytes under it, `stream.rs`, `bocpd.rs` and
`spec.rs` within 7 kB, 138 source files carry a comment saying a block was moved out for the
cap, and 41 commits cite it. The cap's cost is navigation (one model's logic spread over many
files); this review found no output that it moved.

**What is implemented once, and what is copied.** The contract's oldest rules are held in one
place and tested over every kind: weight 0 (the stream scores the row and hands it to
no model), the meaning of `weight_sum`, the reason a null carries, chunking, the saved state.
The sweep of this review found those parts uniform: a change of the clock's unit moves no
output in any kind that reads a clock, a constant on the weights moves the served rows of no
kind with a default floor, and the plumbing's `zscore` and conformal intervals read every
regressor alike (below, "Checked and found sound"). The rules that came later were applied
model by model, and held by tables of names kept by hand: that a model's defaults contain no
constant in the target's or a feature's units (the equivariance class of plan entry 278,
2026-10-25), and that a factor on every weight moves no fit (plan entries 753, 782, 788 and
802, 2026-12-15 to 12-22). The equivariance tables still list the ten kinds of October; the
weight-scale test keeps a ledger of twelve kinds that are allowed to move. Every one of the
unit failures in the findings below is in a kind outside the first table or inside the second.

**Where the copied defaults came from.** The trees and `fm`, added since late November, were
built to match a third-party streaming library row for row, which is the repository's oracle
rule doing its job, but the defaults came with the algorithm: a fixed learning rate on raw inputs
(`fm`), absolute split and step penalties (`sgt_regressor`), a leaf step that multiplies by
the row's weight (the tree regressors), cut rates in raw feature ranges (`amf_regressor`).
The older native models beside them had each been made free of units, one review at a time.
`rls` is the one old model that still carries such a default: its prior is classic RLS's
`P₀ = I/δ` with `δ = 1` in raw squared feature units, kept when plan entry 788 re-stated the
same `δ` in rows of the mean weight.

**Process.** The workflow's rules that bear on outputs: every push to `main` is preceded by
the full test tier on the exact commit, but that tier leaves out the grids against
third-party oracles, which run in CI after the push; a branch is finished on the tests mapped to
what it changed; mutation testing runs on changed lines only; a change that moves
outputs past 5 ulps is to be settled by an oracle first; and since 2026-12-16 whatever
follows from first principles is implemented without asking. The oracle ledger "only
tightens", and records 551 raises (256 of them in December; median raise 17%, 14% of them
more than double, `ledger.out`), each with a reason. None of this is wrong in itself. Its sum
is that a new kind is admitted when it agrees with its reference implementation on that
implementation's own kind of data, and nothing asks it the questions the older kinds were
made to answer. [ARC-02](#arc-02) is the clearest case: `fm`, first committed on 2026-12-19, is exempt from
the convergence registry on the ground that it matches its reference row for row, and
runs away when the features have a standard deviation of 3.

### Findings (ARC)

<a id="arc-01"></a>
#### ARC-01: `rls` at its defaults fits nothing when the features are in small units, serves every row, and its own gate reports the estimation error as 1% of the noise

- **Kind:** accumulated decision, theory
- **Severity:** High. A default on realistic data (a feature in decimal returns or yield
  changes, about 1e-4 to 1e-2) gives predictions with 30 to 75 times the estimation error of
  the same fit in unit-scale features, for ever without decay, with no null and no reason.
- **Where:** `python/rheon/_spec.py:2322` (`rls`, `delta`, default `1.0`, "in summed squared
  feature units"); `crates/rheon-core/src/rls.rs` (the prior `A₀ = δ·I`); the gate that replaces the
  floor, `crates/rheon-polars/src/spec/decay_defaults.rs:315`.
- **What happens:** `rls` has no `standardize`; its prior precision is `δ` on each raw
  coefficient. A feature in units of `s` needs a coefficient of order `1/s`, and the data's
  information on it is `Σx² ≈ n s²`, so the prior outweighs the rows until `n s² » δ`: at
  `s = 1e-4`, a hundred million rows. Without decay the prior never fades; under a half-life
  it fades only after about `log2(δ / (1.44 H s²))` half-lives (the prior's weight `δ·2^(−n/H)`
  against the rows' steady information `1.44 H s²`: 20 half-lives at `H = 50`, `s = 1e-4`). The readiness gate
  (`max_error_inflation`, which for `rls` replaces the `min_weight` floor) reads
  `sqrt(1 + k/(n_kish − k − 1))`, the variance of an unpenalized fit, and knows nothing of
  the prior's bias, so it opens on row 5 and reports an estimation error that is not there.
- **Evidence:** `rls_units.py` (canonical linear stream, 5 features, coefficients 1 to −1 on
  the unit-scale features, noise sd 1, 20,000 rows; every feature times `s`; `rls` and
  `ewridge` at their defaults). Estimation error `rms(pred − E[y|x])` in noise sds; 1.58 is
  the error of predicting the mean.

  | half_life | s | `rls`, rows 200 to 2,000 | `rls`, rows 10,000 on | what the gate claims | `ewridge`, rows 10,000 on |
  |---|---|---|---|---|---|
  | inf | 1 | 0.110 | 0.0208 | 0.0205 | 0.0208 |
  | inf | 0.01 | 1.43 | 0.654 | 0.0165 | 0.0208 |
  | inf | 0.001 | 1.58 | 1.57 | 0.0086 | 0.0208 |
  | inf | 0.0001 | 1.58 | 1.60 | 0.0083 | 0.0208 |
  | 500 | 0.01 | 1.23 | 0.068 | 0.065 | 0.068 |
  | 500 | 0.0001 | 1.58 | 0.080 | 0.064 | 0.068 |
  | 50 | 0.01 | 0.42 | 0.213 | 0.209 | 0.213 |
  | 50 | 0.0001 | 1.04 | 0.213 | 0.209 | 0.213 |

  Every row is served in every cell. With features in mixed units
  (`[1e-4, 1e-2, 1, 1e2, 1e4]`, `units.py`) the error is 1.04 against 0.027. `rls_delta.py`
  confirms the mechanism: at `s = 1e-4` the last row's slopes are `2.0, 1.0, −0.0, −1.0, −2.0`
  against true slopes of `10000, 5000, 0, −5000, −10000`, and `delta=1e-8` (δ times `s²`)
  gives 0.0208. On the yardstick the error is not a fraction of a standard error but the
  whole signal.

  The same prior sits on the intercept, so a level in the target is shrunk too
  (`levels.py`, same stream at unit scale, 8,000 rows, no decay, rows 2,000 on): with 1000
  added to the target the error is 0.243 noise sds against 0.0268, and with 1000 added to
  the target and to every feature 0.443; `ewridge`, `kalman`, `lasso`, `huber`, `quantile`,
  `expectile` and `sgd` read the same digits in all four columns. The bias is
  `level · δ / (n + δ)`: 0.125 noise sds at row 8,000 against a standard error of about
  0.027, and it falls as `1/n` where the standard error falls as `1/√n`, so it stays above a
  tenth of a standard error (`408/√n` of one) until about seventeen million rows.
- **How it got here:** the default `δ = 1` is classic RLS's and dates from the model's first
  form. `ewridge`, `kalman`, `lasso`, `huber`, `sgd` and `pa` each gained a `standardize`
  default or a ridge on the standardized scale; `rls` did not. The equivariance class (plan
  entry 278, 2026-10-25) put `rls` in its target-scale table and left it out of its
  feature-scale table, recording "an unstandardized ridge is in the features' squared units"
  as design. The noise gate then replaced `rls`'s `min_weight` floor, and plan entry 788
  (2026-12-18) re-stated `δ` as "rows of the mean weight", making it free of the weights'
  unit and leaving the features' unit in. Each step was reasoned; none asked what a default
  `rls` does to a feature that is not of order 1.
- **Since:** the oldest build available (2026-12-11) gives the same numbers for the units
  (`units_rls.b1.out` to `.b4.out`) and for the level (`levels_rls.b1.out`).
- **A better answer:** state the prior in the features' own scale, as every sibling does:
  `A₀ = δ · diag(m_j)` with `m_j` the running weighted mean square of feature `j` (the
  re-sizing of a prior held in the factor, which plan entry 788 built for the weights' unit,
  is the mechanism), so `δ` is `δ` pseudo-rows whatever the units. And let the gate count
  the prior's share as `kalman`'s gate does, or refuse to call a coefficient determined
  while `δ·m_j` exceeds the rows' information on it.
- **Checked:** run (newest build; the default-spec table also on the builds of 2026-12-11 to
  12-13); mechanism derived.
- **The lead's note:** Counted under [SLV-01](MODELS.md#slv-01): the same defect, met here from another side.

<a id="arc-02"></a>
#### ARC-02: `fm` at its defaults runs away when the features or the target are not of unit scale, and serves every row

- **Kind:** accumulated decision, implementation
- **Severity:** High. A categorical failure at the defaults: features with a standard
  deviation of 3 give predictions a hundred thousand noise sds off, served from row 3 with
  no reason. In the newest build only; `fm` is in no release yet.
- **Where:** `python/rheon/_spec_fm.py` (`learning_rate=0.01`, `init_std=0.1`,
  `clip_gradient=1e3`, no `standardize`); `crates/rheon-core/src/fm.rs`.
- **What happens:** the model takes one gradient step a row at a fixed rate on raw features
  and a raw target. The step on a linear weight is `lr · d · x`, a gain of `lr · ‖x‖²`, and the
  step on a latent carries the product of two features and another latent, so its gain grows
  with the fourth power of the features' scale; past a scale the recursion is unstable (the
  exact threshold was not derived), and the gradient clip bounds a step, not the state. In the other direction a small feature or a large
  target leaves the fixed rate too small to learn, and a small target leaves the random
  initial latents (sd 0.1) larger than the signal. `sgd`, which the docstring names as its
  sibling, standardizes features and reads its clip in the target's own spread.
- **Evidence:** `fm_units.py` (canonical linear stream, 5 features, noise sd 1, 8,000 rows,
  no decay). Estimation error in noise sds over rows 2,000 on (largest `|pred|` in target
  sds); every row served in every cell.

  | change | `fm` | `sgd` |
  |---|---|---|
  | unit | 0.183 (3.5) | 0.181 (3.5) |
  | features times 0.1 | 0.986 (1.6) | 0.181 |
  | features times 0.01 | 1.56 (0.43) | 0.181 |
  | features times 3 | 137,000 (750,000) | 0.181 |
  | features times 10 | 1,500,000 (9,300,000) | 0.181 |
  | target times 0.01 | 0.357 (16) | 0.181 |
  | target times 10 | 1,400 (7,100) | 0.181 |
  | target times 100 | 155 (1,800) | 0.181 |

  With the five features in mixed units (`units.py`) the error is 1.5e9. A level does the
  same (`levels.py`): 1000 added to the target gives 13,500, and 1000 added to every feature
  9.2e9, where `sgd` reads 0.181 in every column.
- **How it got here:** plan entry 813 (first commit 2026-12-19) built `fm` to match a
  third-party streaming library's factorization machine row for row, with that library's
  defaults. `tests/convergence.py` lists it under the models with no convergence
  registration, for the reason that it is held row for row to that implementation: an oracle
  that shares the algorithm shares its instability, and the test stream is of unit scale.
  The equivariance tables (plan entry 278) were not extended to it, and the rule "no row
  counts as solutions to early-data problems: guard by the condition" found nothing to
  guard, because `fm`'s only gate is the `min_weight` floor of three rows.
- **Since:** the newest build only (the kind did not exist on 2026-12-13).
- **A better answer:** what `sgd` already does: standardize each feature by its running
  moments (default on), read the residual in units of the target's running spread, and
  withhold with `not_converged` while the recursion's own loss grows. A model that can
  diverge needs a divergence guard before it is served by default.
- **Checked:** run (newest build).
- **The lead's note:** Counted under [GRA-05](MODELS.md#gra-05): the same defect, met here from another side.

<a id="arc-03"></a>
#### ARC-03: the regression trees, rules and ensembles at their defaults depend on the unit of the row weights: a constant weight of 0.01 or 100 costs four times the estimation error

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. Needs a `weight` column whose values are not near 1 (trade size,
  inverse variance, a sampling probability), which is ordinary; the output is then about as
  good as a tree with mean leaves, with no notice.
- **Where:** `crates/rheon-core/src/leaf_linear.rs:21` (the perceptron leaf's step
  `alpha = 2·lr·w / (1 + 2·lr·w·(1 + ‖z‖²))`, `w` the row's raw weight); the default
  `leaf_prediction="adaptive"`, `leaf_learning_rate=0.01` in `python/rheon/_spec_tree.py:450`;
  the ledger of allowed movers, `tests/test_weight_scale.py:38`.
- **What happens:** the leaf's proximal step is a function of `lr · w`. At large weights it
  tends to `1/(1 + ‖z‖²)`, a normalized step of 1 that chases each row's noise; at small
  weights it is `2·lr·w`, a hundred times slower at `w = 0.01`. Either way the adaptive
  selector then prefers the leaf mean, and the tree falls back to a piecewise-constant fit.
  `sgt_regressor` and `amf_regressor` move for their own reasons (a fixed `lambda_value`
  against a weighted Hessian; a fixed step on weighted losses).
- **Evidence:** `tree_weights.py` (canonical linear stream, 5 features, noise sd 1, 8,000
  rows; every weight equal to `c`). Estimation error in noise sds over rows 2,000 on.

  | kind | c = 1e-4 | 0.01 | 1 | 100 | 1e4 |
  |---|---|---|---|---|---|
  | `hoeffding_tree_regressor` | 0.989 | 0.920 | 0.232 | 0.962 | 1.00 |
  | `hat_regressor` | 0.933 | 0.872 | 0.272 | 0.948 | 0.969 |
  | `amrules` | 1.35 | 1.08 | 0.303 | 1.05 | 1.16 |
  | `arf_regressor` | 0.698 | 0.663 | 0.253 | 0.525 | 0.540 |
  | `online_bagging_regressor` (tree base) | 0.840 | 0.795 | 0.177 | 0.541 | 0.595 |
  | `sgt_regressor` | 1.60 | 1.60 | 1.03 | 1.46 | 2.32 |
  | `amf_regressor` | 1.51 | 1.18 | 0.474 | 0.521 | 0.521 |
  | `hoeffding_tree_regressor`, mean leaves | 0.974 | 0.974 | 0.974 | 0.974 | 0.974 |
  | `sgd` | 0.181 | 0.181 | 0.181 | 0.181 | 0.181 |

  Two classifiers on the same ledger move as well (`class_units.py`: two classes with a
  logistic truth, 4,000 rows, mean log loss of the realized class over rows 1,000 on; the
  truth's is 0.440 and a coin's 0.693): `sgt_classifier` reads 0.531 at unit weights, 0.693
  at weights of 0.01 (it never leaves the coin) and 0.978 at weights of 100 (worse than the
  coin); `amf_classifier` 0.473, 0.599 and 0.501. The other nine classifiers read the same
  log loss within 0.001 at both weights.

- **How it got here:** the leaf was added on 2026-12-08 (plan entry 621) to match a
  third-party library's leaf, whose step multiplies by the weight. Plan entry 788
  (2026-12-18) then made `sgd`, `ftrl` and `pa` read a row's weight over the stream's decayed
  mean weight, so that a constant cancels (on the build of 2026-12-13 `sgd` reads
  `nan, 0.974, 0.181, 1.13, 0.449` in this table; now 0.181 throughout). The same step
  inside a leaf was left as it was, and each tree kind was entered in the weight-scale test's
  ledger of exceptions with the sentence "the perceptron leaf whose proximal step scales
  with weight". The ledger makes the test pass; the builder's docstring does not tell the
  user, and the test runs one scale (times 100) with an explicit `min_weight`.
- **Since:** `hoeffding_tree_regressor` on the build of 2026-12-11 (0.703 at 0.01, 0.929 at
  100, 0.230 at 1); the other kinds from their first build.
- **A better answer:** plan entry 788's own: read the row's weight over the leaf's (or the
  tree's) running mean weight, `w/u`, in the perceptron step, in the selector's faded errors
  and in `sgt`'s Hessian term. A weight is then relative in every model that takes one, and
  the ledger of exceptions shrinks to the kinds whose weights are counts by definition
  (`realized`, `power_variation`).
- **Checked:** run (newest build; `hoeffding_tree_regressor`, `amf_regressor` and `sgd` also
  on the builds of 2026-12-11 and 12-13).
- **The lead's note:** Counted under [FRS-05](MODELS.md#frs-05): the same defect, met here from another side.

<a id="arc-04"></a>
#### ARC-04: `sgt_regressor` predicts a constant when the target is in small units

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. A target with a standard deviation of 0.01 or less (a return in
  decimals) gets `init_pred = 0` on every row, served, with no reason; at 0.1 the fit is
  partly lost.
- **Where:** `python/rheon/_spec_sgt.py` (`gamma=1.0`, "the penalty a split pays";
  `lambda_value=0.1`; `init_pred=0.0`): both penalties are in the units of the squared
  target.
- **What happens:** a split or a leaf step is taken when it lowers the loss by more than a
  fixed penalty. With the loss in squared target units, a target times `c` scales every gain
  by `c²` against a fixed `gamma`, so a small target never earns a step.
- **Evidence:** `fm_units.py`, same stream. Estimation error in noise sds, largest `|pred|`
  in target sds: unit 1.03 (1.3); target times 0.1: 1.19 (0.84); target times 0.01: 1.57
  (0.16); target times 1e-4 (`units.py`): 1.572, and `detail.py sgt_regressor Y 1e-4` shows
  `max|pred| = 0` over 600 rows. 1.58 is the error of predicting the mean.
- **How it got here:** plan entry 619 (2026-12-09) ported the algorithm with its reference
  defaults; the kind is exempt from the convergence registry and absent from the
  equivariance tables.
- **Since:** not checked before the newest build (the builder is absent from the build of
  2026-12-13).
- **A better answer:** state `gamma` and `lambda_value` relative to the target's running
  variance (the loss of the root before any split), as `amf_regressor`'s
  `step_scale="residual"` already does for its step.
- **Checked:** run (newest build).
- **The lead's note:** Counted under [FRS-02](MODELS.md#frs-02): the same defect, met here from another side.

<a id="arc-05"></a>
#### ARC-05: the rules "no constant in the data's units" and "a weight is relative" are held by tables of names that stopped following the registry

- **Kind:** accumulated decision
- **Severity:** Medium. No output is wrong because of this finding alone; it is how [ARC-01](#arc-01)
  to [ARC-04](#arc-04) passed every gate, and why the next kind added by pattern will too.
- **Where:** `tests/test_convergence_equivariance.py` (`Y_SCALE`, `X_SCALE`);
  `tests/test_weight_scale.py:38` (`EXCEPTIONS`) and `:108` (the explicit `min_weight`);
  `tests/convergence.py` (`NOT_REGISTERED`); `docs/EXTENDING.md`, step 12.
- **What happens:** three facts, each read from the files.
  (1) The equivariance class looks for "a constant in the target's or a feature's units
  that should have been relative". Its target-scale table has 22 entries over ten kinds
  (`ewridge`, `rls`, `lasso`, `kalman`, `quantile`, `sgd`, `pa`, `ftrl`, `holt`, `huber`)
  and its feature-scale table 14 entries over seven. The registry has 66 kinds, about
  thirty of which predict a number from features. No test holds either table to the
  registry, and `docs/EXTENDING.md` does not name them among the lists a new kind joins.
  (2) The weight-scale test multiplies the weights by 100 only, and gives every spec an
  explicit `min_weight` scaled with them, so the default floor (Kish's size, plan entry 753)
  is never under test there, and a kind that moves only at small weights passes. Twelve
  kinds are excused by name.
  (3) A kind that predicts a target may stay out of the convergence registry with a reason;
  for `fm` and the trees the reason is agreement with a third-party implementation of the
  same algorithm, which cannot see a defect the two share.
- **Evidence:** `sweep.py` (600 rows, the minimal spec of each of the 66 kinds, four unit
  changes). Kinds whose predictions or served rows moved, after setting aside the three
  whose "predictions" are of the scaled columns themselves (`bocpd`, `dynamic_factor`,
  `pca`):

  | change | kinds that move | in a hand-kept table? |
  |---|---|---|
  | weights times 100 or 0.01 | the seven tree, rule and ensemble regressors; `bocpd` (first served row 9 to 10) and `sarima` (first served row 108 to 120) at 0.01 only | seven on the exceptions ledger; `bocpd` and `sarima` on no list |
  | target times 1e4 or 1e-4 | `fm`, `sgt_regressor`, `pa` (its `c`), `lasso` (its penalties) | `pa` and `lasso` in the table with the parameter mapped; `fm` and `sgt_regressor` in none |
  | features times 1e4 or 1e-4 | `rls`, `fm`, `sgt_regressor`, `micro` (its `eps`); the perceptron-leaf trees by a different path of equal accuracy | `rls` excluded from the feature table by a sentence; the rest in none |
  | clock and every time setting times 1000 or 0.001 | none (`sarima` needs its `spacing` scaled too, as documented) | |

  Every kind in this table except `rls`, `pa`, `lasso`, `micro` and `bocpd` was added after
  2.0.0, that is after the tables were written.
- **How it got here:** plan entry 278 wrote the equivariance class on 2026-10-25, when the
  registry had about twenty kinds, as "plain dictionaries of builders". Forty-four kinds
  were added between 2.0.0 and this commit under a guide whose every other list is either
  generated from the registry or checked against it. The weight-scale ledger grew the other
  way: each new mover was added to it.
- **A better answer:** generate the three sweeps from the registry, as
  `tests/test_every_kind.py` does: every kind that takes a weight, at its default floor, at
  weights times `2^±10`; every kind that predicts a number, at target and feature times
  `2^±10`, with a per-kind map for parameters documented as being in those units; a kind
  that cannot pass carries a reason that the builder's docstring also states, and a test
  holds the two together.
- **Checked:** read (the tables), run (the sweep, newest build and the build of 2026-12-13).

<a id="arc-06"></a>
#### ARC-06: `amf_regressor` loses most of its fit when features are in mixed units

- **Kind:** accumulated decision
- **Severity:** Low. The builder says to put features on comparable scales; the cost when
  one does not is large and silent.
- **Where:** `python/rheon/_spec_amf.py` ("cut rates depend on raw feature range
  extensions").
- **What happens:** a Mondrian tree cuts a dimension with probability proportional to its
  range, so a feature in large units takes nearly every cut.
- **Evidence:** `units.py`: estimation error 0.474 noise sds in unit features, 1.317 with
  the five features times `[1e-4, 1e-2, 1, 1e2, 1e4]` (1.58 is predicting the mean), every
  row served. The other trees are unmoved (0.232 against 0.234 for
  `hoeffding_tree_regressor`).
- **How it got here:** the kind was ported between 2.1.0 and 2.2.0 with its reference
  algorithm's raw-range cuts, and the limit was written into the docstring rather than
  removed; its `step_scale` was made free of the target's unit in the same work, so the
  target side is sound.
- **Since:** the build of 2026-12-11 (0.674 in unit features, 1.185 in mixed units,
  `units_amf.b1.out`).
- **A better answer:** cut on features standardized by their running range or spread, on by
  default, as the leaf models of the other trees standardize theirs.
- **Checked:** run (newest build).
- **The lead's note:** Counted under [FRS-08](MODELS.md#frs-08): the same defect, met here from another side.

<a id="arc-07"></a>
#### ARC-07: in `rls` and `krls` one target's nulls starve or withhold every other target, and `weight_sum` reports rows the fit never read

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. Needs a spec with two targets whose labels are not present on the
  same rows (two horizons, a label that starts late), which is ordinary; the dense target's
  error is then several times what its own rows support, with no notice, and the default
  `weight_sum` says otherwise.
- **Where:** `python/rheon/_spec.py` (`rls`: "rows with any null target are predicted for all
  targets and learned for none because the factor `R` is shared"); `python/rheon/_spec_krls.py:52`
  ("any null target skips learning on all targets because they share one kernel factor");
  the shared weight emitted as `weight_sum` (hard rule 8, last sentences).
- **What happens:** both models keep one factor of the features for all targets, so a row is
  learned for every target or for none. A target that is present on every row then learns
  only on the rows where its sibling is present too. The other feature-driven regressors
  are unaffected in the same runs. The emitted `weight_sum` is the
  shared, feature-side weight of all rows; only the opt-in `weight_sum_<target>` shows the
  rows the fit rests on.
- **Evidence:** `shared_factor.py` (canonical linear stream, 5 features, noise sd 1, 12,000
  rows, no decay; `y` on every row, `y2` on every 25th). Estimation error of `pred_y` in
  noise sds over rows 2,000 on:

  | kind | `y` alone | `y` beside `y2` | `weight_sum` on the last row |
  |---|---|---|---|
  | `rls` | 0.0331 | 0.177 | 11,999 (`weight_sum_y`: 479) |
  | `krls` | 0.369 | 0.686 | 11,999 |
  | `ewridge` | 0.0332 | 0.0332 | 11,999 |

  The factor of 5.4 for `rls` is `√25`, the square root of the share of rows thrown away.
  `late_target.py` (same stream, `y2` null for the first 6,000 rows): `pred_y` is served on
  none of rows 500 to 5,999 by `rls` (`above_max_error_inflation`) and by `krls`
  (`not_identified`), and on all of them when `y` is fitted alone; the other kinds serve
  every row with the same error in both runs (`vector_ar` withholds too, as a model whose
  regressors are the other series' lags must). In the sparse run no warning is raised and
  `summary()` counts 12,000 rows processed.
- **How it got here:** the shared factor is the saving that makes `rls` cheap with many
  targets, and hard rule 8 was written around it ("each target's `min_weight` is checked
  against that target's own weight where the model keeps one; the emitted `weight_sum` is
  the shared weight either way"). `krls` (added for 2.1.0) took the same layout and the same
  sentence. The same rule also says that the weight a row reports is the weight of the rows
  its fit is read from; for these two models the default field does not meet that, and the
  docstrings record the exception.
- **Since:** the oldest build available, 2026-12-11 (`shared_factor.b1.out`: 0.177 and
  0.619).
- **A better answer:** group the targets by null pattern and keep one factor a group (the
  common case of one pattern costs nothing; two horizons cost two factors), or refuse or
  warn at the first row whose targets differ in presence, naming one spec a target as the
  remedy; and let `weight_sum` report the weight of the learned rows wherever a model learns
  a row for all targets or none.
- **Checked:** run (newest build and the build of 2026-12-11).
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-arc-07). The behaviour is documented in the builder's docstring and in the guide, so this is a documented limit with a misleading default diagnostic and no notice at run time. The entry's 5.4 for `rls` is 4.0 on the second run's streams.

### Earlier findings rechecked (ARC)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| none | not applicable | read | The earlier rounds filed no finding under this area. Two earlier fixes were seen to hold in passing: the default `min_weight` floor no longer moves with the weights' unit in any kind (`sweep.py`: 593 to 599 of 600 rows of `pa`, `sgd`, `ftrl`, `kalman`, `rls`, `lasso`, `ew_cov`, `ew_class`, `glm`, `expectile`, `huber`, `quantile`, `holt`, `deco` and `micro` were withheld at weights of 0.01 on the build of 2026-12-13, none now), and `sgd`'s fit no longer moves with it ([ARC-03](#arc-03)'s table). |

### Checked and found sound (ARC)

- The default floor is free of the weights' unit in every kind that has one: at weights of
  100 and of 0.01 no row's null pattern moves in 60 of the 62 kinds that take such a weight
  (`audit` and `seqtest` take none, `rcov` and `random_cut_forest` only 0 or 1), and in the
  other two by 1 row (`bocpd`) and 12 rows (`sarima`) (`sweep.py`, `sweep.b5.out`).
- One notion of time: with the clock, `half_life`, `gap_cap` and every time-valued setting
  times 1000 or 0.001, no output of any of the 66 kinds moves beyond rounding, `sarima`
  excepted for its documented `spacing` (`sweep.py`).
- Target-unit equivariance at the defaults holds for `ewridge`, `rls`, `kalman`, `huber`,
  `quantile`, `expectile`, `sgd`, `krls`, `tobit`, `holt`, `ar`, `vector_ar`, `sarima`,
  `isotonic`, `knn_regressor` and the Hoeffding, adaptive, Mondrian and random-forest trees,
  `amrules` and the bagging wrapper: identical estimation error at target times 1e-4 and 1e4
  (`units.py`, `sweep.py`).
- A level is absorbed: with 1000 added to the target, to every feature, or to both, the
  estimation error of every regressor but `rls` and `fm` is the same to the digits printed
  (target) or within 3% (features, the trees) (`levels.py`, `levels.b5.out`).
- A target's readiness reads its own rows in every other kind: with a second target present
  on every 25th row, each of eighteen regressors first serves it after the same number of
  its own rows as when it is fitted alone (`kalman` 13 against 14), and a second target with
  no labels yet withholds no row of the first (`sparse_target.py`, `late_target.py`).
- The classifiers are free of the features' unit and level: `multinomial`, `ordinal`,
  `ew_class`, the Hoeffding, adaptive, Mondrian and random-forest classifiers, both wrappers
  and `knn_classifier` read the same log loss at features times 1e-4, times 1e4 and plus
  1000 (`ew_class` 0.461 against 0.456 at times 1e-4; `sgt_classifier` within 0.008)
  (`class_units.py`, `class_units.b5.out`).
- Feature-unit invariance at the defaults holds for `ewridge`, `kalman`, `lasso`, `huber`,
  `quantile`, `expectile`, `sgd`, `pa`, `krls`, `tobit` and `knn_regressor` to the digits
  printed (`units.py`).
- The plumbing's shared diagnostics read every regressor alike: on a stationary Gaussian
  stream the standard deviation of `zscore` is 0.98 to 1.005 and the 0.90 conformal interval
  covers 0.899 to 0.900 for 19 kinds (`diag.py`, `diag.b5.out`); the lower readings are
  explained by the model, not the plumbing (`expectile` 0.88: its residual has a mean by
  design; `sgt_regressor` 0.85 and `amrules` 0.94: their `sigma` reads 18% and 7% above the realized
  residual spread of the same rows, not traced; `tobit` on a stream that is not censored at its
  default limit of 0).
- The dependency direction of the crates is as the rule file states: `rheon-core` names no
  Polars crate, and the Python extension is the only crate that links the interpreter
  (manifests, read).
- The lists a new kind must join that are checked against the registry are complete at this
  commit: the zero-weight sweep and the release probe's workload each name all 66 kinds
  (read, by script).

### Leads not confirmed (ARC)

- `sarima` on a numeric clock takes `spacing = 1.0` by default, so a clock in other units
  (seconds for daily rows) reads every step as thousands of unobserved slots and withholds
  every row as `not_converged` (seen at clock times 1000: 0 of 600 rows served). A temporal
  clock requires `spacing`; a numeric one could infer it from the median step or require it
  too. Not sized.
- `bocpd` and `sarima` move their first served row with the weights' unit at 0.01 (1 and 12
  rows) and are on no exceptions list; the weight-scale test runs only times 100. Which
  constant each reads was not traced.
- `pa` at its defaults has an estimation error of 1.09 noise sds on the canonical stream
  with no decay (`sgd` 0.18, `ewridge` 0.027), 1.28 at target times 1e4, since its `c` is in
  target units. Whether a default `pa` is meant for noisy regression at all is the gradient
  area's question.
- `knn_classifier` at the registry's minimal spec has a mean log loss of 23.7 on the stream
  of `class_units.py` where the other classifiers read 0.45 to 0.53: its probabilities are
  raw vote shares, exactly 0 for the realized class on about 3% of rows, so any log-loss
  metric over them is unbounded. Whether the plumbing's `log_loss` metric guards this was
  not checked.
- `sgt_regressor` at unit scale reaches only 1.03 noise sds after 8,000 rows where the other
  trees reach 0.18 to 0.30; whether that is the algorithm or the port was not examined.
- The oracle ledger records 551 raises of bounds that "only tighten", 72 keys raised more
  than once, the largest single raise 138 times (`convergence.sgd_huber.consistency_at_500`);
  whether any raise hides a loss of accuracy that a user would see was not examined
  (`ledger.py`).
- The trait's 74 defaulted methods make an omission silent by construction (a new kind that
  should keep a weight per target, name a reason or report its Kish size inherits "none").
  The sweep found no kind whose served rows betray such an omission; the diagnostics that
  read those methods (`emit_target_weight`, the readiness notices) were not swept.
- The 2.2.0 release build was not available: "since" for [ARC-03](#arc-03) and [ARC-04](#arc-04) is given against
  the builds of 2026-12-11 to 12-13 and the newest only.

<a id="area-rul"></a>
## Rules: the contract, tested on every model (RUL)

### Coverage (RUL)

Read: `docs/records/TIME-RULES.md` whole; hard rules 8 and 9 of the repository's rules file; the head of
`crates/rheon-core/src/clock.rs` and its step functions (about 400 of 5,427 lines);
`leaf_linear.rs:429-545`, `sgt.rs:990-1084` and `sgd.rs:155-175` for [RUL-01](#rul-01); the repository's
own sweeps `tests/test_every_kind.py`, `tests/test_model_registry.py` (the registry of minimal
arguments), and the heads of `tests/test_semantics_all_models.py` and
`tests/test_clock_events_every_kind.py`. Of `gaps.rs`, `since.rs`, `clock_kernel.rs`,
`clock_span.rs`, `clock_steps.rs`, `stream/label_delay.rs`, `stream/clock_shadow.rs` and
`spec/clock.rs` only the outline and history were read: this area was worked as a black box.

Ran: a harness (`h.py`, with `models.py`) that builds each of the 66 kinds from the registry's
minimal arguments and checks 29 relations between two runs of the library, bit for bit, on a
stream of 1,000 rows (noise as large as the signal, Student-t errors, weights of 0.5, 1 and 2, three
interleaved groups, a float clock on a quarter grid with 20% ties, uneven steps and 3% of steps
at 1, 1.5 and 5 times `gap_cap`). Under the newest build all 66 kinds; under the build of
2026-12-13 the 49 kinds its Python surface had (720 rows). Targeted probes `p2.py` to `p14.py`
under the newest build, some also under the build of 2026-12-13. Outputs are `*.b5.out` (newest)
and `*.b4.out`.

Not covered: the 2.2.0 build (not available while this was done); the lazy query, the command
line and the Rust bank (only `ModelBank.fit_predict` over chunks); saved states; multi-target
specs, grids and the `emit_*` diagnostics; `session_gap="reset"` and `group_close`; window
operators and `rp.stream`; a temporal clock beyond one equivalence run; clocks whose values are
not exact in binary.

### How this area got here (RUL)

The clock is as old as the repository (`clock.rs` from the first commit of 2026-08-30, 69
commits; `session_gap` from the same day). The rest was laid on in steps: `embargo` first
appears on 2026-09-05; `gap_cap` became required with a clock, and `restart_after_step_back`
arrived, on 2026-10-02; delayed labels on 2026-10-23 (`label_delay.rs`) and `label_clock` by
name on 2026-11-05; `on_step_back="skip"` on 2026-11-27. On 2026-11-21 the owner set the rule
that a zero-weight row learns nothing and leaves every clock where it was "on every model", and
on 2026-12-06 its cut was fixed at exactly 0. On 2026-12-09 the owner adopted eight rules for
time (plan entries 667 to 672): a row's age is counted to the row predicted, a delay decides
only when a row is learned, a window is cut at the row predicted, and a break keeps the fit
but starts lags over. The long-run variance on the clock (`clock_kernel.rs`, 2026-12-11 to 13) and the
clock-stamp pre-filter (`clock_shadow.rs`, 2026-12-13) came last. Two later decisions concern
what a weight's size means: the default `min_weight` is compared with Kish's size (the owner,
2026-12-15, plan entry 753), and `pa`, `ftrl` and `sgd` read a row's weight over the rows' mean
weight (2026-12-19, plan entry 788).

The sum of this history is, on the evidence here, in good order. Under the newest build every
one of the 66 kinds satisfies every relation it can be put to, to the bit: chunking, look-ahead,
weight 0, the weight recursion, groups, capped gaps, sessions, delays, step-backs and ties. The
uniform rules were kept by refusing, not by bending: six lag-reading kinds refuse `embargo`
(`ar`, `vector_ar`, `sarima`, `garch`, `dcc`, `dynamic_factor`), seventeen refuse `label_clock`,
two refuse a weight column, two take weights of 0 or 1 only, and each refusal says why. No kind
was found that accepts an option and then ignores the rule.

The history shows in three places. The meaning of a weight's size was settled model by model,
in two passes four days apart, and the tree regressors, the gradient trees, the rule learner,
the Mondrian forests and `hmm` were in neither, so their fit still depends on the unit of the
weight column ([RUL-01](#rul-01)). `gap_cap`, introduced to bound decay over a quiet stretch, also became
the mark at which lags start over, so one number now sets two things that a user may want apart
([RUL-02](#rul-02)). And the repository's own every-kind sweep runs five kinds on a frame where they emit
nothing ([RUL-03](#rul-03)).

### Findings (RUL)

<a id="rul-01"></a>
#### RUL-01: Multiplying every weight by a constant changes the fit of the tree regressors, the gradient trees, the rule learner, the Mondrian forests and `hmm`: the error moves two to four times with the weight's unit

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. Needs a weight column whose unit is not about 1 (a volume, a notional,
  an inverse variance, weights normalised to sum to 1); then the error is several times larger
  with nothing reported, and `sgt_regressor` at weights of 1,000 is worse than predicting the mean.
- **Where:** `crates/rheon-core/src/leaf_linear.rs:511-518` (the leaf learner of
  `hoeffding_tree_regressor`, `hat_regressor`, `arf_regressor`, `amrules` and of
  `online_bagging_regressor` over a tree base: `ew = eta * w`, `alpha = ew / (1 + ew * norm2)`);
  `crates/rheon-core/src/sgt.rs:1014` and `:1078-1081` (`sgt_*`: the wait between attempts is
  `grace_period` of raw weight, and the test is `F(1, W - 1)` at `W * mean² / var` with `W` the
  raw weight); `amf_*` and `hmm` not traced to a line. Builder keyword: `weight`.
- **What happens:** with every row at the same weight `c`, Kish's size is the row count
  whatever `c` is, so a fit that reads a weight as an importance gives the same output for
  every `c`. Forty-nine kinds do, to the bit (their `weight_sum` scales and nothing else
  moves). In these the raw weight is a step size or a sample size. The leaf perceptron takes a
  step of `2·eta·w`: at a large weight it becomes a normalised step of 1 with no averaging, at
  a small weight it barely moves. The gradient tree counts `W` as its number of observations:
  at weights of 1,000 every candidate is significant, at 0.001 none ever is and the tree never
  leaves its start. The same trees' split rule is unit-free (the guide says "multiplying every
  weight by a constant moves no split", and the classifiers are exactly invariant), so the
  regressors are half converted. The guide does print the leaf step with `w` in it, and says
  that rescaling a feature or a target leaves predictions unchanged; it does not say what
  rescaling the weights does.
- **Evidence:** `p9.py` under the newest build. Stream: `y = x0 - 0.5 x1 + N(0, 1)`, 4,000
  rows, both features, defaults otherwise, the weight column constant. RMSE of `pred` against
  the true mean (its standard deviation is 1.118) over rows 2,000 on, mean of three seeds:

  | weight `c` | 1/1024 | 0.01 | 0.1 | 1 | 10 | 100 | 1024 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `hoeffding_tree_regressor` | 0.555 | 0.527 | 0.190 | 0.207 | 0.482 | 0.593 | 0.562 |
  | `hat_regressor` | 0.480 | 0.465 | 0.180 | 0.229 | 0.479 | 0.503 | 0.486 |
  | `arf_regressor` | 0.240 | 0.236 | 0.131 | 0.212 | 0.245 | 0.232 | 0.231 |
  | `online_bagging_regressor` | 0.428 | 0.423 | 0.168 | 0.183 | 0.364 | 0.411 | 0.409 |
  | `amf_regressor` | 0.960 | 0.522 | 0.195 | 0.454 | 0.617 | 0.620 | 0.620 |
  | `amrules` | 0.684 | 0.648 | 0.263 | 0.250 | 0.554 | 0.720 | 0.694 |
  | `sgt_regressor` | 1.131 | 1.131 | 1.131 | 0.621 | 0.400 | 0.817 | 1.790 |
  | `ewridge`, `sgd`, `knn_regressor` (controls) | 0.145, 0.122, 0.589 | same | same | same | same | same | same |

  On the yardstick: going from `c = 1` to `c = 10` adds 0.44 of error in quadrature to the
  plain tree, twice its whole error at unit weights; a categorical failure for
  `sgt_regressor`, which at `c` of 0.1 and below serves a prediction no better than 0 (1.131
  against a truth of spread 1.118) and at 1,024 one worse than that. Unit weights are not the
  best column either (0.1 beats 1 for five of the seven), so the default step is itself tied to
  the unit. `p5.py` (2,000 rows, one feature, `c` of 2^-10, 1, 2^10, powers of two so the
  arithmetic of an invariant fit is exact): 49 kinds invariant; `sgt_classifier` changes its
  class on 662 and 993 of 2,000 rows, `amf_classifier` on 433 and 46, `hmm`'s filtered
  probabilities move by up to 0.51 and 0.98. `power_variation` and `realized` scale their sums
  with `c`, which is their definition. `p4.py` shows the same on unequal weights times 1,024.
- **How it got here:** the Hoeffding trees came on 2026-11-27 (plan entry 503), the shared
  leaf learner on 2026-12-08 (plan entry 621), the Mondrian forests, gradient trees and rule
  learner on 2026-12-09 (plan entries 617, 619, 620), all with steps and counts in raw weight.
  The split rule reads Kish's size. On 2026-12-15 the owner decided that the
  default `min_weight` is compared with Kish's size (plan entry 753), which ended the silence
  of sixteen kinds under small weights (see "Checked and found sound"). On 2026-12-19
  `pa`, `ftrl` and `sgd` were changed to read a weight over the rows' mean weight (plan entry
  788), for exactly this reason. The leaf learner, which is the same kind of step, the
  gradient trees' test and the forests' aggregation were not part of either change.
- **Since:** the build of 2026-12-13 for `hoeffding_tree_regressor` and `amf_regressor`
  (`p9.b4.out`: 0.576, 0.557, 0.183, 0.198, 0.482, 0.611, 0.583 and the same `amf` row as
  above); the others were not on that build's Python surface.
- **A better answer:** what `sgd` now does. In the leaf step read `w / u`, `u` the leaf's
  decayed mean weight of the rows learned; in the gradient tree count Kish's size
  `W² / Σw²` where a number of observations is meant (the wait between attempts, the `F`
  statistic and its degrees of freedom); the same for the forests' aggregation and whatever
  `hmm` reads. Then hold all kinds to one test: a constant weight of 2^-10 and 2^10 against 1,
  equal to the bit apart from `weight_sum`, as `p5.py` does.
- **Checked:** run (newest build; build of 2026-12-13 for two kinds); the leaf step and the
  gradient tree's test read.
- **The lead's note:** Counted under [FRS-01](MODELS.md#frs-01), [FRS-05](MODELS.md#frs-05), [FRS-06](MODELS.md#frs-06) and [CHG-04](MODELS.md#chg-04): the same defects, met here from another side. This entry is the sweep that met it on every kind at once.

<a id="rul-02"></a>
#### RUL-02: `gap_cap` both bounds decay and restarts lags, so a cap chosen for decay withholds two rows of `ar` at every step past it, under the reason `below_warm_rows`

- **Kind:** accumulated decision
- **Severity:** Low. A recorded rule working as written, and a wider cap avoids it; but the
  share withheld can be most of a stream, the rows withheld would have been as good as the rows
  served, and the reason code names warm-up, not the cap.
- **Where:** rule 7 of `docs/records/TIME-RULES.md`; `crates/rheon-core/src/clock.rs:1577`
  (`capped = raw > cfg.gap_cap`) and `:1615` (the `capped` flag the advance hands on); keywords
  `gap_cap`, `lags`.
- **What happens:** a clock needs a `gap_cap`, which the guide explains as the bound on a
  single step's decay over a quiet stretch. By the rules of 2026-12-09 the same step is a
  break, at which the fit is kept and lags and window operators start over. In the harness eight kinds give a
  different output at a step of exactly the cap and at a step of three caps: `ar`,
  `vector_ar`, `sarima`, `dynamic_factor`, `spectral`, `corrchange`, `power_variation`,
  `realized`. For `ar` each such step withholds `lags` rows.
- **Evidence:** `p14.py`, newest build: the canonical AR(1) stream (`phi` 0.9, 20,000 rows) on
  the canonical bursty clock (gamma steps, shape 0.3, mean 1); `ar(lags=2)`, `half_life=500`,
  beside `ewridge` on a hand-made column of the lagged target, which no break touches.

  | `gap_cap` at this quantile of the step | steps past it | `ar` rows withheld | of which `below_warm_rows` | RMSE of `ar`'s served rows | `ewridge` on the lag: withheld, RMSE |
  |---|---:|---:|---:|---:|---|
  | 50% (0.24) | 50% | 75.1% | 14,990 | 0.999 | 0.0%, 0.993 |
  | 90% (3.03) | 10% | 19.0% | 3,793 | 0.990 | 0.0%, 0.993 |
  | 99% (8.61) | 1% | 2.0% | 399 | 0.993 | 0.0%, 0.993 |
  | 99.9% (15.4) | 0.1% | 0.3% | 42 | 0.994 | 0.0%, 0.993 |

  The share withheld is `lags` times the share of steps past the cap. In the harness, with
  three interleaved groups on one clock (so each group's steps are three times longer), `ar`
  serves 53% of rows and `vector_ar` 73%, against 95% and 97% with one group.
- **How it got here:** `gap_cap` was made required with a clock on 2026-10-02, as a bound on
  decay. The rules of 2026-12-09 kept the one name for both meanings on purpose, on
  the reasoning that a fit outlasts a halt and the last few rows do not. That holds where the cap marks a halt (a night, a weekend). It does not where a
  user sets the cap near the usual step to keep decay even on a bursty clock.
- **A better answer:** keep rule 7, and let the break have its own number where it is wanted:
  a `break_gap` (default `gap_cap`) read by the lag rings and the eight kinds above. At the
  least give the withheld rows their own reason (`after_break`), so that `summary()` shows the
  cap as the cause.
- **Checked:** run (newest build).

<a id="rul-03"></a>
#### RUL-03: The every-kind sweep that holds "a saved bank resumes to the bit" runs five kinds on a frame where they emit nothing

- **Kind:** accumulated decision
- **Severity:** Low. No output is wrong; a relation the contract rests on is held, for these
  kinds, by comparing nulls and `weight_sum`.
- **Where:** `tests/test_every_kind.py:23-58` (`frame_for`: 240 rows, a target that is the
  features' line plus noise of 0.1; the resume test compares rows 120 to 239);
  `tests/test_model_registry.py:43` (`MINIMAL`).
- **What happens:** the registry's minimal arguments were written to make each kind build, and
  the frame for the regressions. On it `gmm` (`not_separated`), `kmeans` and
  `half_space_trees` (`below_warm_rows`) are null on all 240 rows, and `hmm`
  (`below_warm_rows`) and `garch` (`not_identified`) on all but one or two. The registry notes
  the like for `garch` and `dcc` and works round it, which shows the pattern was seen and not
  closed.
- **Evidence:** `p3.py`, part 2, newest build: the test's own frame and builder call, share of
  rows with any output field non-null: `gmm` 0.00, `kmeans` 0.00, `half_space_trees` 0.00,
  `hmm` 0.00 (0.01 after row 120), `garch` 0.00 (0.01 after row 120), `corrchange` 0.05,
  `sarima` 0.55; every other kind 0.79 or more. The same under the build of 2026-12-13. (The
  clock-events sweep, `tests/test_clock_events_every_kind.py`, does assert that each event
  took effect; this is about the resume and struct sweep only.)
- **A better answer:** assert in the sweep that each kind's rows after the save hold output
  (a floor on the non-null share, with the kinds that write only `weight_sum` named), and give
  the five kinds a frame or arguments they can fit: two separated clusters, a GARCH series, a
  warm-up under 100 rows.
- **Checked:** run (newest build and build of 2026-12-13).

### Earlier findings rechecked (RUL)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| GAP-01 | fixed | run: `gap01_check.py` and `prior_causal.py` of the earlier rounds, newest build (`gap01_check.b5.out`, `prior_causal.b5.out`) | Case A: 0 cells move before the label's time (102 when filed). Case D1 of `prior_causal.py` (labels whose time is null, an undelayed upstream fit as prior) moves 1,515 cells, as it did on 2026-12-13; with no prior a null label time is never used (`p13.py`, 40 kinds) |
| HSP-03 | fixed | run: `gap_clear.py weekday 150 21`, newest build (`gap_clear.b5.out`) | `cusum` 3.3% and 2.7%, `cusum_sq` 3.3% and 4.0% at `gap_cap` 50 and 1.5: the numbers of 2026-12-13 |
| CLK-02 | fixed | run: `edge_shadow.py`, newest build (`edge_shadow.b5.out`) | Case C: every chunk that broke the bank part-way on 2026-12-13 is now refused whole; none broken |
| HSP-01 | not rechecked | | Needs states written by older builds; left to the state area |
| CLK-03, CLK-04, CLK-05 | not rechecked | | The changelog cites them as answered; Low, and outside what the harness reaches |
| GAP-02, GAP-03, HSP-02, HSP-04 to HSP-09, TIME-01 to TIME-04, INV-02, HARD-01 | not rechecked | | Medium or Low and not cited since |

### Checked and found sound (RUL)

All under the newest build, 66 kinds, 1,000 rows, bit for bit unless said (`h.py`,
`h.b5.out`; `tally.py` counts it):

- Chunk invariance: 1 chunk, 7 uneven chunks and 1,000 one-row chunks agree for all 66 kinds
  on a row clock, on the clock with weights, and with three interleaved groups; with
  `window_size` for the 11 kinds that take it; with `embargo` for the 58 that take it; with
  `coef_every=0` (every field, `coef` included) for the 30 that report coefficients.
- No look-ahead: changing every target from row 500 on (every input, for a kind with no
  target) moves nothing before row 500 in any kind, and at row 500 only fields that are a function of
  the row's own value against the fit made before it (`resid_*`, `pit_*`, `log_score_*`,
  `loglik`, `zscore_*`, `lm_*`, and `dynamic_factor`'s `factor0`); no `pred_*` moves. `audit`, `marginal` and `rcov` write only `weight_sum`, so
  the check says nothing for them.
- Weight 0: inserting 20% zero-weight rows with wild values, some before the first row, some
  inside gaps past the cap, some with a stamp behind the row before, leaves every other row's
  output unchanged in all 64 kinds that take a weight; also under `embargo` (57 kinds),
  `label_clock` (48), `window_size` (11) and `window_rows` (6). A zero-weight row's own
  prediction equals the one a row of weight 1 gets in its place (`p4.py`; only `coef`, which
  is written on the last learned row, differs).
- `weight_sum`: the weight before the row, decayed as of the newest learned row, to rounding
  for every kind with a decay, on rows and on the capped clock; a plain running sum for the
  kinds without decay; under `window_size`, the rows aged under the window on the capped
  clock (10 kinds, 2e-15); under `embargo`, the learned rows only (55 kinds, `p2.py`); for the
  nearest-neighbour kinds the last `window_rows` learned rows, decayed (`p10.py`, `p12.py`);
  per group for `rcov`. `half_space_trees` reports the mass of its last completed window
  (checked on rows, `p10.py`).
- Groups: each group's rows equal a bank fed that group alone (66 kinds); moving one group's
  clock back by 1,024 moves nothing (65; `rcov` not put to it).
- A gap past `gap_cap`: a step of 3 caps and a step of 10 caps give the same output in all 66
  kinds; a session change with `session_gap` equal to the cap equals a step of 3 caps in all 66.
- Delays: a label is not used before `embargo` has passed and is used at the first row at
  exactly the delay (37 kinds show that row; `arf_regressor`, `ddsketch`, `tdigest`, `pa` and
  the nearest-neighbour kinds first move later, their weight sums confirming the learned set);
  the delay is counted on the elapsed clock, not the capped one (`embargo` 6 over a cap of 4:
  55 kinds by `p3.py` part 1, the nearest-neighbour kinds by `p12.py`); `embargo = d` equals `label_clock = clock + d`
  to the bit (49 kinds); a `label_clock` before the row's clock is refused; a null, NaN or
  out-of-range label time is never used (`p13.py`, 40 kinds).
- Step back: refused by default, naming the row (66); with `on_step_back="skip"` the rows are
  null and the rest equals the stream without them (66); a restart equals a fresh bank on the
  rows from there (65; `audit` keeps its counts, a documented exception).
- Ties: the clock has 20% zero steps throughout, so every relation above was run across ties,
  including one-row chunks that split them.
- A temporal clock (microseconds, durations for `half_life` and `gap_cap`) equals the float
  clock in seconds to the bit (63 kinds; three need other parameters as durations).
- Rows with a null feature (52 kinds that read features) or a null weight (63 kinds) leave the
  other rows exactly as the stream without them (`p6.py`); a NaN or infinite weight makes a
  skipped row, null and not learned (`p2.py`, 54 kinds; the probe says nothing for the 12
  whose first field is a class, a fault of the probe); a negative weight is refused by all 64
  kinds that take one, and a null, NaN or infinite clock value by all 66.
- The Kish floor decided on 2026-12-15 holds: with every weight at 2^-10 the build of
  2026-12-13 withheld every row of sixteen kinds (`below_min_weight`, 2,000 of 2,000: `huber`,
  `lasso`, `quantile`, `expectile`, `rls`, `kalman`, `holt`, `glm`, `ftrl`, `pa`, `sgd`,
  `ew_cov`, `ew_class`, `deco`, `kmeans`, `micro`) and half of `bocpd`; the newest build serves them exactly as at unit weights (`p5.b4.out`,
  `p5.b5.out`). `sgd` moved from 0.089 to 1.195 with the unit
  on 2026-12-13 and is flat at 0.122 now.
- The newest kinds, said explicitly: `tobit`, `ordinal`, `multinomial`, `fm`,
  `online_bagging_classifier`, `online_bagging_regressor` and `online_boosting_classifier`
  held every relation above that applies (none takes a window). `knn_regressor` and
  `knn_classifier` held them all, with the weight sum of a row window. `dynamic_factor` held
  chunking, look-ahead, weight 0, groups, gaps, sessions and step-backs, restarts its filter
  at a break, and refuses `embargo` and `label_clock`. Of these only
  `online_bagging_regressor` over a tree base is touched by [RUL-01](#rul-01).

### Leads not confirmed (RUL)

- `hmm` and `amf_*` depend on the weights' unit ([RUL-01](#rul-01)) but the line that reads the raw weight
  was not found; reading `hmm.rs` and `amf.rs` for where `w` is not divided would settle it.
- A row with a null target and valid features is not the same as an absent row: it counts in
  `weight_sum` (documented: `weight_sum` is the shared weight; 863 against 719 learned for a
  tree, and 3.0 on the first row any target is learned, `p7.py`), and, being an accepted row,
  it splits a long gap into two capped steps, so a heartbeat row inside a quiet stretch changes
  the decay. Consistent with the rules as written; whether that is wanted for a single-target
  spec was not pursued.
- "A step of 3 caps equals a step of 10 caps" was shown only on clock values exact in binary.
  The capped clock is the raw value less an accumulated removed time (`clock.rs:1588-1594`), so
  on arbitrary floats the two can differ by rounding, which matters only at an exact window or
  delay edge (the earlier CLK-02 was of that kind). Not run.
- The gradient trees' predictions took three distinct values in 1,000 rows (`p11.py`), and one
  changed label never moved a later row, so the delay relations say nothing for `sgt_*`; the
  same for `marginal`. A longer stream or a shorter `grace_period` would settle it.
- `half_space_trees`' `weight_sum` under `window_size` on a clock matched none of the closed
  forms tried; on rows it is the last completed window's mass.
- Under three interleaved groups of about 330 rows `garch` and `sarima` served nothing
  (`not_identified`) and `gmm` two thirds; left to those families.

<a id="area-sta"></a>
## State: the bank, saved states and continuation (STA)

### Coverage (STA)

Read: `crates/rheon-core/src/lib.rs` (the schema history's last 150 lines, `SCHEMA_VERSION`,
`RELEASED_SCHEMA_VERSIONS`, `loads_schema`), `crates/rheon-polars/src/bank.rs` (the header and
schema checks of the load, lines 3690-3790), `stream.rs` (the load's per-slot diagnostics
checks, 1405-1540), `bank/file_encoding.rs` (first 120 lines), `bank/refit_release.rs` (module
text), `crates/rheon-core/src/ewm_moments.rs` (the ring, its insert and its load check),
`crates/rheon-core/src/holt.rs` (the row step, 742-880), `docs/records/STATE-CONTINUATION.md`
(the opening statement of each of its 97 exceptions, a dozen in full), `docs/STATE-WORKFLOW.md`,
`docs/VERSIONS.md` ("State files across releases"), the head and the exception tables of
`tests/test_released_state.py`, `tests/test_every_kind.py`, `tests/test_state_json_every_kind.py`.
Not read: `bank/fields.rs`, `bank/assembly.rs`, `stream/state_cap.rs` beyond what the earlier
findings cite, `rheon-codec`, `rheon-load`.

Run, under the newest build unless said: every one of the 66 kinds saved at four points of a
2,400-row stream and continued, in three configurations (`cont.py`, 198 cases); the same under
nine sets of stream options and a three-spec bank (`cont2.py`, 344 cases: hard windows, label
clocks, both together, sessions, session resets and closes, drift resets, horizons with the
long-run diagnostics, step-back restarts; a formula target beside two other specs on two
threads); a sweep for states a bank writes and
then refuses (`selfrefuse.py`); states of the four older development builds offered to the
newest (`old_schema.py`); the 2.2.0 build's states of all 49 kinds it has, loaded by the newest
build (`xver_save.py`, `xver_load.py`, `xver_units.py`, `xver_table.py`; 196 states); the
default `refit_budget` on a panel of 2,000 groups (`refit_budget.py`); rechecks of LIM-02,
LIM-03, PIN-04, PIN-01 and CAP-07 (`recheck.py`, `old_schema.py`, `kmeans_warm.py`). Builds:
the newest, the 2.2.0 build, and the builds of 2026-12-11 to 2026-12-13 for "since when".

Not covered: states of releases before 2.2.0 (no build of them exists here, and the project's
own test of them, `tests/test_released_state.py`, installs each release from the package
index); the command line's and the Rust bank crate's save and load; `with_windows` and
`refresh_time` states on their own; pickles; the JSON export beyond one use as a diagnostic.

### How this area got here (STA)

The contract is hard rule 5: a released state always loads, and continues to the bit unless
the owner grants a numbered exception. The record of those exceptions
(`docs/records/STATE-CONTINUATION.md`) holds 97, granted between 2026-10-24 and 2026-12-22.
By the dates in the entries (`exceptions.py`): 14 to 2026-11-15 (the 1.x releases), 22 in
the week of 2.0.0 (2026-11-17 to 11-24), 21 between 2026-11-29 and 12-09 (2.1.0), 23 between
2026-12-10 and 12-17 (2.2.0; eleven of them, the sixty-fifth to the seventy-fifth, under one
grant of 2026-12-12 "for every fix adopting the review of 2026-12-11"), and 17 in the five days
after 2.2.0 (2026-12-18 to 12-22). Counted by their own words: 37 entries call themselves a
change of definition, tier (c) or a switch; 17 state a numeric bound of the form "within
1e-N"; 6 say that no frozen fixture reaches the change; 3 keep the old form for old states in
so many words and one deletes kept fixtures. By my reading of each entry's opening statement
(an estimate, not a count) a further twenty or so change a rule without using the word
"definition" (the twenty-first to the twenty-fifth on weight 0 and label clocks, the
twenty-ninth to the thirty-fifth, the fifty-sixth to the sixty-fourth), so more than half of
the 97 are cases where an old state "continues under the new definition from what it holds".
The fifty-seventh says in its own words what that means: the continuation is "neither the
frozen one ... nor the current fixture's". So the rule written as "continues to the bit" has, two months on,
taken an exception every seven hours over the five days after 2.2.0 (17 in 2026-12-18 to
12-22), and the user-facing summary (`docs/VERSIONS.md`, "State files across releases") lists 19 rows where the
record has 97 entries. What an upgrade mid-stream does to a 2.2.0 state is measured below
([STA-06](#sta-06)): all 196 states tried load, 171 continue to the bit, and nine kinds move. The surface
grew as fast as the record: 2.2.0's registry has 49 kinds and the newest build's has 66, six
days later.

Three later decisions shape the present behaviour. (1) From 2.2.0 a bank pins its resolved
defaults in the file (schema 75; 37 of them), so a moved default does not move a loaded bank;
one default, the reading of the `min_weight` floor, was left unpinned by decision. (2) On
2026-12-18 (plan entry 791) a state at a schema no release carried is refused by its number.
That closes the earlier PIN-01, KISH-02, STC-01 and LRV-02 by refusal: the states of the
builds of 2026-12-11 to 12-13 (schemas 73 and 74) are refused by the newest build with a clear
sentence (`old_schema.b5.out`). The same rule does not reach the schema under development:
`SCHEMA_VERSION` has been 76 since 2026-12-18, at least four layout additions have been made
"within 76" with no bump (`rheon-core/src/lib.rs:1485-1512`), seventeen exceptions (the
eighty-first to the ninety-seventh) have changed definitions under it, and 237 commits have
touched the two source crates since 2.2.0. (3) Load-time checks have grown one review at a
time: 75 source lines in the two crates carry a "damaged" refusal, and the two read here were
each added after a review found a file that crashed or misread a load (their comments say so). Two of those checks now refuse states that the bank itself
writes on ordinary rows ([STA-02](#sta-02), [STA-03](#sta-03)): the check was written for a corrupt file, and a later
change gave the live model a state the check does not allow.

The save-and-continue contract itself holds very well on one build. Of 542 cases run here
(every kind, 13 configurations, up to five cuts each, outputs compared to the bit and the
final state compared byte for byte), 539 continue exactly; the three that do not are [STA-02](#sta-02),
[STA-03](#sta-03) and [STA-05](#sta-05). The project's own sweeps (`tests/test_every_kind.py`: 240 rows, one cut;
`tests/test_state_json_every_kind.py`: 300 rows on unit steps) are too short and too regular
to reach any of the three: none has `label_clock` beside a window, a clock with bursts, or a
formula target.

### Findings (STA)

<a id="sta-01"></a>
#### STA-01: `holt` on a clock with uneven steps weighs each slope at the row's weight whatever the step, so its predictions leave the data: RMSE 182 against 2.2 on Poisson arrivals, 1e307 on a bursty clock, at the defaults

- **Kind:** theory, implementation (the model is the time-series family's; found here because
  its runaway is what makes [STA-03](#sta-03)'s state)
- **Severity:** High. A default configuration on an ordinary irregular clock gives predictions
  tens to hundreds of standard deviations from the series, and on a bursty clock a runaway to
  the largest double; no warning, no withheld row.
- **Where:** `crates/rheon-core/src/holt.rs:803-871` at `bf97942` (the textbook trend:
  `slope = (level - prev_level) * ri` with `ri = 1/s`, line 820, folded at
  `(held_b * trend + weight * slope) * rb`, line 821); `rp.spec.holt(clock=, gap_cap=,
  half_life=)`, trend on by default.
- **What happens:** After the warm-up the trend is a weighted mean of the slopes the level
  moved at, each slope `Δlevel / s` entering at the row's weight `w`. A level move of noise
  size over a step `s` much shorter than usual is a slope of size `noise / s`, and it enters
  at full weight, so the trend's gain on a row's error is `g·w / ((held + w)·s)`: unbounded
  as `s → 0`. The next row, a step `s'` later, is forecast `trend · s'` away, and its error
  feeds back through the same gains. Holt's recursion in this error-correction form
  (`l' = pred + g·e`, `b' = b + h·e`) is stable while `h·s' < 4 − 2g`; here
  `h·s' = γ·g·s'/s` with `γ = w/(held + w)`, so with both gains near 1/72 (a half-life of 50
  steps) it is unstable whenever a step is about 20,000 times the one before it
  (`s'/s > 4·72² ≈ 2.1e4`), and badly damped well below that. The builder's docstring states
  the same update (`python/rheon/_spec_trend.py:183-184`, `h_t = w / (lam_b * V + w) * g / s`),
  so the code does what it documents; the documented estimator is the fault. The variance of a slope read over a step `s` is proportional to `1/s²`,
  so its weight in a mean of slopes should fall as `s²`; the code's own warm-up (the weighted
  line fit, whose gains come from least squares) has that property, and the textbook arm that
  takes over "after a few half-lives" does not. Existing guards answer the symptom at the
  edge of the floating-point range only: a step below `2⁻¹⁰²⁴` is read as no clock (lines 808-813),
  and a trend past the largest double is replaced (lines 840-869, added after "an infinite
  trend made the level NaN on the next row, for good").
- **Evidence:** `holt_clocks.py`: one target (a level of 1, a shift of 2 half way, `t(4)`
  noise of scale 1.5; sd 2.41; the running mean's out-of-sample RMSE is 2.41), 5,000 rows,
  `rp.spec.holt("m", targets=["y"], clock="t", gap_cap=..., half_life=...)` with the half-life
  set to about 50 ordinary steps and everything else at its default. Only the clock differs.
  The reference is a discounted least-squares line through `(t, y)` at the same half-life
  (`holt_ref.py`, plain numpy), the estimator Holt's method approximates on a regular clock.

  | clock | shortest step | library RMSE | library max abs(pred) | rows with abs(pred) > 100 | least-squares line RMSE |
  |---|---|---|---|---|---|
  | no clock column | 1 | 2.22 | 4.68 | 0 | 2.22 |
  | whole steps 1 to 5 | 1 | 2.22 | 4.91 | 0 | n/a |
  | 60 s bars with overnight and weekend gaps (the canonical session clock) | 60 | 2.63 | 10.2 | 0 | 2.27 |
  | trades: lognormal(0, 1.5) seconds, to the millisecond | 0.003 | 2.92 | 28.1 | 0 | 2.23 |
  | Poisson arrivals: exponential steps, mean 1 | 7e-6 | 182 | 1,500 | 460 of 5,000 | 2.22 |
  | the canonical bursty clock: gamma(0.3) steps, mean 1 | 2e-12 | inf | 4.4e307 | 4,991 of 5,000 | 669 (see below) |

  On Poisson arrivals the error is 82 times the reference's; on the trade clock and the
  session clock the model is 21% and 9% worse than predicting the running mean, where the
  reference is 7% and 6% better. `trend=False` on the bursty clock gives RMSE 2.21 and
  max abs(pred) 3.64, so the level is sound and the trend is the cause. The numpy replica of
  the recursion in `holt_ref.py` (slopes at the row's weight) reproduces the runaway (RMSE
  1.7e3 on Poisson arrivals, inf on the bursty clock); the same recursion with each slope
  weighed by `s²` gives 2.47 on Poisson arrivals and 2.28 on the session clock. On the bursty
  clock the unguarded least-squares line also extrapolates wildly from its first rows (three
  rows within 1e-6 of clock identify no slope), which is the same number the library gives
  under `trend_half_life=inf` (RMSE 669, max 4.7e4): there a floor on the stamps' spread is
  needed as well.
- **How it got here:** the line fit was added on 2026-10-26 (plan entry 278) to cure a slow
  start; "a row takes the larger gain" then hands the trend back to the textbook form once
  the line fit's gains fall below it. The guards at lines 808 and 840-869 came from two later
  reviews (a step too small to be a double; an infinite trend), each closing the overflow it
  was shown and leaving the gain that produces it. The Rust test of a clock whose gaps vary
  (`holt.rs:1245-1320`) runs twelve rows with steps between 0.25 and 13 and holds them to a
  replica of the same recursion, so it shares the convention it checks and is too short and
  too even to show the fault.
- **Since:** the build of 2026-12-11 (the oldest built) and the 2.2.0 release give the same
  table to the digit (`holt_clocks.b6.out`).
- **A better answer:** on a clock, form the trend from the discounted least-squares line the
  model already keeps for its warm-up (its gains are bounded on any clock), or weigh each
  slope by `w·s²` in the textbook mean; and serve no trend until the decayed spread of the
  stamps, `Σλᵃw(t − t̄)²/Σλᵃw`, is a stated multiple of the squared step being forecast,
  the identification test the line needs (withhold as `not_identified` or forecast the level
  alone until then).
- **Checked:** run (newest build and the build of 2026-12-11), derived (the gain)
- **The lead's note:** Counted under [FLT-01](MODELS.md#flt-01): the same defect, met here from another side. This entry shows the same runaway after a save and a load.

<a id="sta-02"></a>
#### STA-02: an `ewm_moments` bank under `label_clock` and a clock window writes states that the same build refuses to load as "damaged": 115 of 240 saves on an ordinary stream

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A saved state that cannot be loaded at all breaks the first tier of
  hard rule 5 ("it loads ... a state that fails this is a bug") and loses the run's
  continuation; it needs two non-default settings on one model, and it fails loudly.
- **Where:** `crates/rheon-core/src/ewm_moments.rs:1537-1557` (a late label's row is inserted
  in stamp order and `r.flip = r.first`, line 1554) against `:1291-1306` (the load's check,
  `r.flip % self.cfg.block_rows() == 0`, line 1298) and `:2112-2121` (`checked`, which refuses
  with "its running sums have the wrong shape"); `rp.spec.ewm_moments(label_clock=,
  window_size=)` on a clock.
- **What happens:** Under a window the model reads through two stacks rebuilt at a row number
  `flip`, which the load checks to be a multiple of the block length. A row whose label
  arrives after younger rows is inserted among them and the stacks are begun again "from the
  window's first row": `flip` is set to `first`, whatever number that is. The live model is
  correct in that state; the check written earlier calls it damage. Any save taken while
  `flip` is off a block boundary is unloadable.
- **Evidence:** `ewm_label_window.py`: the registry's minimal `ewm_moments`
  (`terms={"var": {"x0": 2}}`) with `clock="t", gap_cap=60, label_clock="tl",
  window_size=150` on 2,400 rows (bursty clock with overnight gaps, labels delayed by an
  exponential time of mean 3), saved after every 10 rows and each save offered to
  `ModelBank.load` of the same build.

  | settings | saves refused at load, of 240 |
  |---|---|
  | `label_clock` and a clock window | 115 (the first after row 170) |
  | the same with `gap_cap=1e9` | 102 |
  | a clock window, no `label_clock` | 0 |
  | `label_clock`, no window | 0 |
  | `embargo=3` and a clock window | 0 |

  The first refused state holds `first = 26, flip = 26`, 133 rows in the ring and 133 stamps
  (read from the bank's JSON export): every other condition of the check holds. The refusal
  reads `state file: spec "m": ewm_moments: it is damaged, since its running sums have the
  wrong shape. Load an undamaged copy of the state file, or rebuild it from its input.`
- **How it got here:** the two-stack read and its load check came on 2026-11-23 (plan entry
  554, commit `a133d10ab`); the late label's insert came on 2026-12-10 (plan entry 670, commit
  `19eaf3406`, with the fifty-eighth exception) and set `flip` to a value the check of
  2026-11-23 forbids. The every-kind resume tests run no `label_clock` beside a window
  (whether the kind's own tests save a state after a late label was not checked).
- **Since:** the build of 2026-12-11; the same counts on the builds of 2026-12-12 and
  2026-12-13, the 2.2.0 release and the newest (`ewm_label_window.b6.out`): the defect is in a release.
- **A better answer:** the check should state the invariant the code keeps, `first <= flip <=
  first + rows` with `flip` a block boundary or equal to `first`; or the insert should round
  `flip` down to a block boundary at or before `first` if the stacks allow it. And a test that
  loads what `save` writes after every chunk of a long irregular stream, for every option set,
  would have found it (the 542-case harness here takes four minutes of CPU).
- **Checked:** run (six builds), read
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-sta-02). Identical counts under the newest build, the 2.2.0 build and the build of 2026-12-13 (141 of 300 saves refused).

<a id="sta-03"></a>
#### STA-03: `save` writes whatever the bank holds and `load` refuses what it would not write: a `holt` bank whose metrics overflowed saves without a word and is refused as "damaged" at the next load

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. The run's state is lost at the moment it is needed (the next day's
  load), with a message that blames the file; reached here through [STA-01](#sta-01) only.
- **Where:** `crates/rheon-polars/src/stream.rs:1417-1438` (`take_diag`: a diagnostic slot of
  this spec's count that fails its shape test is "damaged") and `:1520-1522` (the metrics
  slot's test); `crates/rheon-core/src/stats.rs:1051-1056` (`has_shape`: `mse`, `hits` and
  `hit_w` finite). The save path runs none of these.
- **What happens:** The load-time checks require every running sum to be finite, which a
  corrupt file may not be. A live bank can reach a non-finite sum from finite inputs (here a
  squared error past the largest double after `holt`'s predictions reach 1e159). The row that makes it raises nothing, `save`
  writes the state, and the next `load` refuses it.
- **Evidence:** `holt_self.py`, newest build: `holt` with a clock, weights, groups,
  `min_weight=10` and `emit_metrics` on the 2,400-row stream of `cont.py`. Saved after rows 1,
  37 and 1,000: loads. Saved after row 2,203 or 2,400: `state file: spec "m" group "A": it is
  damaged, since its metrics do not match this spec. Load an undamaged copy of the state
  file, or rebuild it from its input.` Without `emit_metrics`, without the group or without
  the weights the state loads. `selfrefuse.py` looked for other routes: all 66 kinds in the
  hard configuration on a stream with a 30-row burst of values near 1e155 (finite, squares
  overflow), and five gradient cases with step sizes too large for their units. 65 kinds
  save a state that loads; only `holt` does not, and it fails with or without the burst.
- **How it got here:** each `has_shape` answers a review finding about a crafted or cut file
  that crashed a load (the comments at `stream.rs:1410-1416` and `stats.rs:1046-1050` name
  them). None was paired with the question "can the live bank hold this?", and nothing runs
  the checks at save.
- **Since:** the build of 2026-12-13 at least (`cont.b4.out`); the 2.2.0 release refuses the same two
  saves (`holt_self.b6.out`).
- **A better answer:** run the load's own checks on the state at `save` (the cost is one pass
  over state already being encoded) and fail there, naming the spec, group and field, while
  the input is still at hand; and where a sum can overflow from finite rows, saturate or
  restart that one diagnostic with a notice instead of carrying a non-finite value.
- **Checked:** run (newest build and the build of 2026-12-13), read

<a id="sta-04"></a>
#### STA-04: under the default `refit_budget`, which groups of a panel get the refit is decided by their order of first appearance: on 2,000 groups fed identical rows, 720 groups differ from the other 1,280

- **Kind:** accumulated decision
- **Severity:** Low. A warning names the first group given up, and the outputs converge
  (under 0.02 of the error's sd by row 400); early rows differ by up to 0.28 sd.
- **Where:** `crates/rheon-polars/src/bank/refit_release.rs` (module text: "under `glm`'s
  defaults about 1,280 groups"); `refit_budget` (default 320 MiB) on `glm`, `huber`,
  `quantile`, `expectile`, `sgd(loss="huber")`, `marginal`.
- **What happens:** each new group reserves 256 KiB against the spec's budget until its refit
  has run. A panel whose groups all start together reserves them all at once, so the 1,281st
  group by first row, and every later one, keeps the one-pass fit for good.
- **Evidence:** `refit_budget.py`, newest build: 2,000 groups by 400 rows in time order, the
  same rows in every group, `glm` (Poisson) and `huber` at their defaults, so every group
  should give the same output.

  | model | groups equal to group 0 to the bit | largest prediction difference, group 1,999 against group 0 | at the last row | RMSE, group 0 / group 1,999 |
  |---|---|---|---|---|
  | `glm` | 1,280 of 2,000 | 0.38 (0.28 of the error's sd) | 0.0012 (0.0009 sd) | 1.3804 / 1.3847 |
  | `huber` | 1,280 of 2,000 | 0.13 (0.08 sd) | 0.020 (0.013 sd) | 1.5154 / 1.5160 |

  `glm`'s later groups also withhold 14 rows where the first withhold 6. One warning is
  raised: `spec "m": at group "1280", its groups' refits would hold more than refit_budget =
  320 MiB at once ...`.
- **How it got here:** the budget was 256 MiB, raised to 320 on 2026-11-05 (the eleventh
  exception); reservations were made returnable on 2026-11-29 (the thirty-seventh), which
  helps groups that arrive later, not a panel that starts together. The reservation is the
  most a buffer can hold, not what a 400-row group uses.
- **A better answer:** reserve what the refit's own schedule can use by the rows a group has
  shown (the adaptive refit is tried at `max(2k, 16)` rows and each doubling), so a panel of
  short buffers fits; or say in the warning how many groups were given up and what share of
  the panel that is.
- **Checked:** run (newest build; `glm` also on the build of 2026-12-13, same count)
- **The lead's note:** Counted under [SPD-07](#spd-07): the same defect, met here from another side.

<a id="sta-05"></a>
#### STA-05: a formula target's window state records the first stamp after a load, so a resumed bank never re-saves the unbroken bank's bytes

- **Kind:** implementation
- **Severity:** Low. No output differed over 5,200 continued rows; only the bytes differ.
- **Where:** the window run's state inside a bank file (`resolvers`), field `resume_first`
  (with `resume_skip`), and its checksum; a spec whose target is an `rp.ops` formula.
- **What happens:** every other configuration tested ends, after a save, a load and the rest
  of the stream, in exactly the bytes of the bank that was never saved. A spec with a formula
  target does not: its window state holds `resume_first = 0.0` in the unbroken bank and the
  clock of the first row after the load in the resumed one, so two runs over the same rows
  cannot be compared by their state files.
- **Evidence:** `final_bytes.py`, newest build: `ewridge` on `ewm_mean("y", half_life=10,
  window_size=20, reverse=True)` with `embargo=20`. Cut at row 1,000 and continued to rows
  1,001, 1,100 and 2,400: outputs equal to the bit each time, final bytes unequal each time;
  16 bytes differ, 8 of them the float after the key `resume_first` (0.0 against
  3080.468319407769, the stamp of row 1,000) and 8 the checksum. A further 3,800 rows give
  equal outputs, and the resumed bank's bytes load back the same.
- **A better answer:** keep the overlap check's stamp out of the saved state once the first
  resumed chunk has passed it (it is needed for one call), or record it in the unbroken bank
  too.
- **Checked:** run (newest build and the build of 2026-12-13)

<a id="sta-06"></a>
#### STA-06: a 2.2.0 state loaded by the newest build always loads, but for nine of 49 kinds it continues away from 2.2.0's own run: for `sgd`, `pa`, `krls` and `quantile` by 13 to 42 times the continuation record's own bound, for `rls` by 0.34 where the record says to the bit, and for eight kinds it matches neither build for hundreds to thousands of rows

- **Kind:** accumulated decision
- **Severity:** Medium. Every move traces to a granted exception, and out-of-sample error
  stays within 1% of either build's; but row by row the predictions differ by up to 2.3
  standard deviations of the error (median 0.01 to 0.09), the record's stated sizes come from
  fixtures too mild to show it, and the run a user gets after upgrading mid-stream is one
  that neither version produces from scratch.
- **Where:** `docs/records/STATE-CONTINUATION.md`, the eighty-first to the ninety-seventh
  entries (2026-12-18 to 12-22), chiefly the eighty-seventh (every prior, ridge and step
  stated in rows reads a row at the stream's mean weight: `pa`, `ftrl`, `sgd`, `rls`, `krls`,
  sum-scale `ewridge`, `huber`, `quantile`), the ninety-third (`quantile`'s scale and
  smoothing), the eighty-first, eighty-ninth, ninety-first and ninety-second (`glm`), the
  ninety-fifth (`sarima`) and the ninety-seventh (`bandit`); the loaders behind them, each a
  `serde(default)` field read as 1 or empty where a 2.2.0 state has none.
- **What happens:** "switch" was the answer to most of these seventeen choices: the old state
  keeps what it holds and goes on under the new rule, its new quantities started at a neutral
  value at the load (a mean weight of 1, a band seeded from the old sums). Where the old
  state's history was not at that neutral value (weights that are not 0 or 1, a fit past its
  warm-up) the continuation is a third run. `kalman` and `rls` instead keep their 2.2.0 gate by a pinned default (the
  eighty-second; a notice at the load says so), so a `kalman` state continues as 2.2.0 to the
  bit, and one bank holding several specs continues some as 2.2.0 and some as neither.
- **Evidence:** `xver_save.py` under the 2.2.0 build, `xver_load.py`, `xver_units.py` and
  `xver_table.py` under the newest: all 49 kinds 2.2.0 has, two configurations (the registry's
  minimal spec; and a hard one with a bursty clock with overnight gaps, `gap_cap=60`,
  lognormal(0, 1) weights with zeros, `embargo=2.5`, three interleaved groups, `min_weight=10`
  and every output switch the kind takes), saved after 37 and after 1,000 of 2,400 rows: 196
  states. All 196 load. 171 continue as 2.2.0 did, to the bit in every field. Of the other
  25, two are `expectile` at rounding (2.5e-14, inside the ninety-sixth's bound). The rest,
  `pred` against (a) 2.2.0's own continuation, in the standard deviation of 2.2.0's own
  errors and in the record's unit `|d| / (1 + |frozen|)`, and against (b) the newest build's
  own run of the same builder call:

  | kind, configuration, cut | (a) max, in sd | (a) median, in sd | (a) max, record's unit | the record's bound or largest measure | (b) max, in sd | (b) last row past 1e-3 sd, of rows continued |
  |---|---|---|---|---|---|---|
  | `sgd` hard, 37 | 2.3 | 0.079 | 0.87 | 3.2e-2 (kept states), 3e-3 (banks) | 0.33 | 2,145 of 2,363 |
  | `sgd` hard, 1,000 | 0.64 | 0.090 | 0.76 | the same | 0.17 | 1,399 of 1,400 |
  | `pa` hard, 37 | 1.03 | 0.083 | 1.34 | 0.1 | 0.58 | 1,345 of 2,363 |
  | `pa` hard, 1,000 | 0.91 | 0.083 | 1.28 | 0.1 | 0.46 | 859 of 1,400 |
  | `krls` hard, 37 | 0.59 | 0.044 | 0.90 | 3e-2 (5e-2 on a bank) | 0 | - |
  | `krls` hard, 1,000 | 0.42 | 0.042 | 0.49 | the same | 0.13 | 360 of 1,400 |
  | `quantile` minimal (defaults, unit weights), 37 | 0.16 | 0.009 | 0.11 | 3.2e-2 (largest of 17 fixtures) | 0.038 | 468 of 2,363 |
  | `quantile` minimal, 1,000 | 0.29 | 0.011 | 0.41 | the same | 0.31 | 1,391 of 1,400 |
  | `quantile` hard, 37 | 0.65 | 0.031 | 0.86 | the same | 0.48 | 1,998 of 2,363 |
  | `quantile` hard, 1,000 | 1.06 | 0.040 | 1.36 | the same | 0.60 | 1,398 of 1,400 |
  | `rls` hard, 37 | 0.31 | 6e-7 | 0.34 | "to the bit" | 0.19 | 521 of 2,363 |
  | `glm` hard, 37 | 0.46 | 0.010 | 0.097 | 0.099 | 0.023 | 156 of 2,363 |
  | `glm` hard, 1,000 | 0.44 | 0.010 | 0.096 | 0.099 | 0.069 | 303 of 1,400 |
  | `glm` minimal, 37 and 1,000 | 0.062, 0.060 | 0.002, 0.003 | 0.021, 0.013 | 0.04 (0.056 on one bank) | 6e-5, 0.010 | none, 241 |
  | `ftrl` hard, 37 and 1,000 | 0.11, 0.11 | 0.009 | 0.035, 0.027 | 0.15 | 0.048, 0.12 | 2,245, 1,399 |
  | `sarima` minimal (`order=[1,0,0]`), 37 and 1,000 | 0.12, 0.12 | 0.001, 0.013 | 0.18, 0.18 | kept fixtures "to the bit"; 6.3e-2 over a full stream | 0, 0.004 | -, 1,396 |
  | `sarima` hard, both cuts | 0.023 | 0.0005 | 0.046 | the same | 0 | - |

  `glm` hard also changes which rows are served: 10 and 2 predictions are null in one run and
  a number in the other, and 255 and 207 values of its other fields. `bandit` hard chooses a
  different `arm` on 141 and 68 continued rows. Column (b) at 0 means the loaded state
  continues exactly as the newest build's own run (the state is simply read under the new
  rule); everywhere else the loaded run is a mixture. Out-of-sample RMSE over the continued
  rows, 2.2.0's own / the loaded state / the newest's own: `sgd` hard 37: 2.182 / 2.161 /
  2.168; `pa` hard 37: 2.526 / 2.470 / 2.470; `krls` hard 37: 2.363 / 2.383 / 2.383 (the new
  rule is 0.9% worse on this stream); `rls` hard 37: 2.210 / 2.218 / 2.202 and `quantile`
  hard 1,000: 2.288 / 2.293 / 2.281 (the mixture is worse than both builds).
- **How it got here:** each exception was measured on the frozen fixtures, whose rows weigh
  0.5, 1, 2.5 and 0, and on the released-state probe, whose second half "brings no re-size
  due" for `rls` and whose `sarima` states are saved before the estimate starts (the
  eighty-seventh and ninety-fifth entries say so). The bounds written into the record and
  into the tests are those measurements. A stream with lognormal weights, a state saved 37
  rows in, or a `sarima` saved after its start is outside what they reach, and the moves are
  an order of magnitude larger there. The entries also use the unit `|d| / (1 + |frozen|)`,
  which shrinks with the level of the target and is not the yardstick the rules file sets for
  output-moving changes (the statistic's own standard error).
- **Since:** between the 2.2.0 build and the newest; the builds of 2026-12-11 to 12-13 write
  schemas the newest refuses, so they cannot be compared.
- **A better answer:** for each "switch", seed the new quantity from what the state holds
  instead of a neutral 1 where that is possible (a 2.2.0 `sgd`, `pa` or `ftrl` state
  holds its weight sum `W` and Kish's sum `Q`, and `Q/W` is the stream's weight per row to
  within the factor `1 + cv²`, a far better start for the mean weight than 1; or take the
  mean from the first chunk after the load before stepping), so that the loaded run is close
  to the newest build's own from the first row, as it already is, exactly, for `krls` saved
  early and for `sarima`. Measure every exception on a stream with unequal weights, an early cut and a
  settled cut, in standard deviations of the error, and write those numbers in the entry.
  And say in the release notes which kinds a mid-stream upgrade moves and for how long
  (here the loaded run stays apart from the newest build's own for 156 to 2,245 rows).
- **Checked:** run (2.2.0 build and newest build)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-sta-06). `sgd` at its default schedule stays inside the record's bound; the entry's 13 to 42 times needs `schedule="constant"` or a set `learning_rate`. `rls` moves by 0.024 in the record's unit at an early cut, not 0.34, and is to the bit at a late one. `pa`, `krls` and `quantile` exceed the record's bounds by 9 to 28 times. The size scales with the weights' mean, so weights in natural units make the loaded run worse than a fresh one for thousands of rows.

<a id="sta-07"></a>
#### STA-07: the user-facing account of how old states continue lists 19 cases through 2.2.0 where the record holds 80, and the continuation record itself is 3,284 lines that no user page indexes

- **Kind:** accumulated decision (documentation)
- **Severity:** Low. No number is wrong; a user upgrading with a saved state cannot learn from
  the reference page which of their outputs will move.
- **Where:** `docs/VERSIONS.md:322-343` ("Releases with tolerance or behavior differences note
  them in the CHANGELOG, and those through 2.2.0 are summarized here": 19 rows) against
  `docs/records/STATE-CONTINUATION.md` (97 entries, the first 80 dated on or before
  2026-12-17).
- **What happens:** the table was complete when the record held a dozen entries. It has had
  five rows added for the 2.1.0-to-2.2.0 step while the record took 36 (the forty-fifth to the
  eightieth). A search of the table's section (`VERSIONS.md:314-347`) for the subjects of
  entries that change what a 2.1.0 state serves finds none of: `inherited_label_window` (the
  fifty-eighth: a windowed `label_clock` state serves nulls until its window has passed),
  `not_identified` under `window_size` (the sixty-first), the Hoeffding trees' reading of
  weights (the fifty-sixth, fifty-ninth, sixty-fourth), `emit_selected` (the sixty-ninth),
  `prior_weight` (the seventy-fourth), `seqtest`'s boundary (the seventy-fifth),
  `half_space_trees`' `weight_sum` (the eightieth), `expectile`'s ridge (the fiftieth),
  `coef_prior` on held rows (the forty-fifth), the windows cut at the row read on eight models
  (the fifty-seventh), `isotonic`, `dist_fit`, `hawkes`. Each is in the 1.5 MB changelog.
- **Evidence:** counts by `grep -c` on the section, zero for each of the sixteen subjects
  tried; the record's dates by `exceptions.py`.
- **How it got here:** the record moved out of the rules file on 2026-11-14 to shorten the
  pages read most; from then on each exception was written in the record and the changelog,
  and the user table gained a row for some of them only.
- **A better answer:** generate the user table from the record (one row per entry: saved by
  which release, holding what, which fields move, by how much, for how long), or state at the
  top of the table that it is a selection and link the record.
- **Checked:** read

### Earlier findings rechecked (STA)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| LIM-02 (High) | fixed | run, the builds of 2026-12-13 and newest (`recheck.py`) | The row-counted conformal p ring is now in the bank's total: 5 groups by 12,000 rows count 124,385 bytes where the build of 2026-12-13 counted 4,065; fed 1,000 rows at a time under `max_total_bytes=20000` the bank now refuses the second chunk where it ran to the end. |
| LIM-03 | stands | run (`recheck.py`, `load_total.py`) | The fix of LIM-02 makes it visible at an ordinary setting: the same 60,000 rows under `max_total_bytes=20000` are all learned as one chunk (124,385 bytes counted, 6.2 times the total) and stop after 1,000 rows in chunks of 1,000. A state counting 124,385 bytes still loads under `max_total_bytes=20000` and refuses its first chunk, where `docs/how-to/bound-memory.md:278` says the load refuses. |
| PIN-01 | not applicable any more | run (`old_schema.py`) | States of the builds of 2026-12-11 to 12-13 (schemas 73 and 74) are refused by number: "it was written at schema 74 by a development build of rheon: no release carried that schema, and this version does not read it. Build the bank again from its specs and fit it on its input." The same pattern remains inside schema 76 (see the leads). |
| KISH-02, STC-01, LRV-02 | not applicable any more | run for the refusal (`old_schema.py`); the entries read | Each concerned a state written by a development build at schema 73 or 74; all such states are now refused by their number before any loader runs. |
| HSP-01 (High) | not applicable any more for development-build states; released 2.1.0 states not checked | read | Its remaining part concerned states of schema 73 (now refused by number). The 2.1.0 half (the sixty-fifth exception: the old horizon pinned, the moved readers restarted with a notice) could not be run: no 2.1.0 build exists here. |
| PIN-04 | fixed | run (`recheck.py`) | `half_space_trees(limits="learned")` and `hoeffding_tree_regressor(radius="auto")` are accepted by the newest build's builders and refused by the build of 2026-12-13. |
| CAP-07 | fixed (the time half) | run (`kmeans_warm.py`) | A `kmeans` warm-up that never ends costs 0.6 to 0.7 microseconds a row at 14,000, 29,000 and 59,000 rows on the newest build; 2.3, 3.7 and 7.3 on the build of 2026-12-13 (CPU, one thread, best of two). The cap half was not rerun. |
| CAP-01, CAP-02, CAP-04, CAP-05, LIM-06 | not rechecked by a run | read (the changelog entry that cites them) | The entry claims host-memory-guarded allocations, a checked `vector_ar` size and corrected refusal arithmetic. Their scripts need helper modules of the earlier round and minutes of memory pressure each; not rerun. |
| STR-01, HSP-03 (High, fixed at `2e0494b`) | not rechecked | - | They concern the grid selection and the long-run diagnostics, not the bank or its states. |
| KAL-02 | not rechecked | - | Needs a `kalman` state of 2.1.0 or earlier; none can be made here. |
| BANK-01 to BANK-05, MEM-01 to MEM-03, CAP-03, CAP-06, LIM-01, LIM-04, LIM-05, HSP-06 to HSP-09 | not rechecked | - | Medium or Low, not cited by the changelog since. |

### Checked and found sound (STA)

- Save, load and continue on one build: 197 of 198 cases of `cont.py` (66 kinds; the registry's minimal spec, its fullest spec, and a hard configuration with an irregular clock with overnight gaps, `gap_cap`, unequal weights with zeros, an embargo, interleaved groups of unequal length, `min_weight` and every output switch the kind takes; cuts after rows 1, 37, 1,000 and 2,203) re-save the loaded bytes, continue to the bit in every field, and end in the unbroken bank's bytes (`cont.b5.out`, `cont.b5b.out`). The one failure is [STA-03](#sta-03).
- The same under stream options: 342 of 344 cases of `cont2.py` (hard clock windows, `label_clock`, both together, sessions with a gap, with a reset and with a group close, `drift_action="reset"`, a horizon with the robust errors, calibration, breaks, specification tests and conformal p-values, step-back restarts; five cuts, one just after an overnight gap), on every kind that takes the option set (`cont2.b5.out`, `cont2s.b5.out`, `cont2s.b5b.out`). The two failures are [STA-02](#sta-02) and [STA-05](#sta-05).
- 2.2.0 states under the newest build: all 196 load (49 kinds, two configurations, two cuts); 171 continue as 2.2.0's own run to the bit in every field (39 kinds in all four of their cases); `expectile` moves at rounding only (2.5e-14 of the error's sd), inside the ninety-sixth entry's bound (`xver_load.b5.out`, `xver_table.out`).
- Pinned defaults: a 2.2.0 `kalman` state (four cases) and three of four `rls` states continue as 2.2.0 to the bit although a new bank of the same call gates differently (93 predictions and 1,478 other values are null in one and not the other in the hard configuration cut at 37), and the load raises a notice that names the default kept and how to choose the other (`error_inflation_form goes on at "in_sample", the value its state was saved with; a new bank of this spec takes "bound"`).
- Serving against resuming: for all 66 kinds, minimal and fullest, the first row after a load reads the same in every field under `predict` and under `fit_predict`, and `predict` over 200 rows leaves the state's bytes unchanged (`serve.py`, 132 cases).
- A save that falls between two rows of one stamp (whole-second stamps, 1,908 of 3,000 rows tied with the row before): `ewridge` plain, grouped, with an embargo and with a clock window continues to the bit and ends in the unbroken bytes (`ties.py`).
- States of unreleased schemas: the four development builds' states (73, 74, 74, 74) are refused by the newest build with a sentence that names the schema, the reason and the remedy; a state of the newest build is refused by the build of 2026-12-13 with "written by a newer version ... Upgrade rheon to load it" (`old_schema.b5.out`, `old_schema.b4.out`).
- Values whose squares overflow: a 30-row burst near 1e155 in the target and features leaves 65 of 66 kinds with a state that loads again (`selfrefuse.py`); five gradient cases with step sizes far too large for their units (`sgd` twice, `pa`, `fm`, `ftrl`) also save loadable states.
- Damaged files: 1,800 states (six kinds at their fullest; a bit flipped at a random place, or the file cut at a random length) are each refused in words by the checksum, none loads and none ends the process (`corrupt.py`). A crafted file with a valid checksum (the earlier CAP-01) was not tried.
- An embargo holding up to 20,000 rows of 5 features runs at the default caps, in chunks of 10,000 or 1,000 (`cap_binds.py`): the default per-group cap does not bind on held rows.

### Leads not confirmed (STA)

- The schema under development is its own unreleased schema. `SCHEMA_VERSION` has been 76 since 2026-12-18; the schema history (`rheon-core/src/lib.rs:1485-1512`) records layout additions made "within 76" with no bump, read by defaults where absent ("a state without it (75 or earlier, or a development build's 76) loads with ..."), and seventeen exceptions have changed definitions since. Between the 2.2.0 tag and the newest commit the two source crates gained 78,621 lines and 383 lines carrying `serde(default` (49 removed). A state a development build wrote on 2026-12-19 therefore loads in the newest build as the current schema, with no notice, through paths no frozen fixture holds: the case plan entry 791 closed for 73 and 74 by refusing them. If the next release ships at 76, such states become "released" by number. Read only: no build between 2.2.0 and the newest exists here. A bump at each layout or definition change after a release, or a build stamp in the file that the load compares for the current schema, would settle it.
- `holt` under `trend_half_life=inf` on the bursty clock gives the same error as an unguarded discounted least-squares line (RMSE 669, max abs(pred) 4.7e4, `holt_clocks.py` and `holt_ref.py`), which suggests the line fit's first rows are served before the stamps identify a slope. Not traced in the code.
- The process running `refit_budget.py` peaked at 973 MiB (`glm`) and 1,415 MiB (`huber`) for 2,000 groups by 400 rows under a 320 MiB refit budget. The script also holds the frames and a wide pivot, so this is not a clean measure of the bank; the earlier MEM-01 and CAP-03 (counted bytes below held bytes) were not rerun.
- A rerun of rows already learned is refused on a clock column (a step back) and cannot be seen on the row clock, where the rows are learned twice (`ties.py`, second part; the script's own print failed on a renamed property, the load and the fit did not). The guide states the requirement; whether a bank on the row clock could keep a cheap fingerprint of its last rows was not pursued.
- `docs/STATE-WORKFLOW.md` says pinned defaults are carried from "schema 74+" ("thirty-six before schema 75"); `docs/VERSIONS.md` says from 2.2.0 (schema 75), and a state of schema 74 is now refused. A documentation mismatch only.

<a id="area-api"></a>
## Python layer, toolkits and documentation (API)

### Coverage (API)

Read at `bf97942`: `python/rheon/_renamed.py` and `_kwargs.py` in full; the rename tables and the builders' `ridge` / `standardize` entries in `_spec.py`, `_spec_robust.py`, `_spec_expectile.py`, `_spec_glm.py`, `_spec_ar.py`, `_spec_multinomial.py`, `_spec_ordinal.py`; in `polars/_eval_compare.py` the fixed-b table and p-value code, the Diebold-Mariano and Clark-West p-value paths and the Giacomini-White defaults; in `polars/eval.py` the score formulae (`_scores`) and the classification and interval docstrings; the module guide and the `ewm_quantile` / `ewm_profile` entries of `polars/ops.py`; `crates/rheon-core/src/class_metrics.rs` (the two areas); the quantile anchor in `crates/rheon-polars/src/windows.rs`, `windows/profile.rs` and `formula.rs`. Of the guides: `docs/how-to/compare-two-models.md` in full, fourteen more by running them.

Run under the newest build and the build of 2026-12-13 (same output unless a finding says otherwise): the comparison tests against hand formulae, statsmodels and the published fixed-b critical values (`cmp_ref.py`); the window operators against Polars (`ops_vs_polars.py`); the scores against scikit-learn and scipy (`metrics_ref.py`, `auc_err.py`); the Gram and correlation toolkits against statsmodels, numpy and scikit-learn (`gram_corr_ref.py`); the sequential tests by simulation (`seq_mc.py`, older build only; `seq_vopt.py`, both); every builder's signature tabulated (`kw_table.py`, 73 builders) and 600 stated defaults compared with signatures (`doc_defaults.py`, newest build); the printed outputs of fifteen guides, 47 blocks (`run_guides.py`), and three prose claims (`claims_cmp.py`); thirteen scripts of the earlier rounds (`earlier/`).

Not covered: `_bank.py`, `_frame.py`, `_formula.py`, `stream.py` and `sim.py` beyond their signatures; `grid_search`, `window_metrics`, `reliability_bins`, `compare_specs` and the decayed (`half_life=`) forms of the comparison tests; `gram`'s lasso and LARS paths; the cross-group, seasonal (`stl`, `mstl`), basis and calendar operators; the forward (`reverse=True`) window forms; the tutorial. The 2.2.0 release build was not available, so nothing here is dated against it.

### How this area got here (API)

The evaluation helpers began before 1.0 (Diebold-Mariano and Clark-West on 2026-10-09) and took most of their present surface in one week after 2.0: interval and loss scores, the exact rolling operators and the further forecast-comparison tests on 2026-11-27, the classification scores the same day, the seasonal profile on 2026-11-23. Each arrived with its reference named in its docstring, and where that reference is an exact computation the code matches it to rounding: every score, test statistic, Gram solve and shrinkage intensity checked here agrees with scikit-learn, scipy, statsmodels or a hand formula to the precision printed (6 to 10 decimals) or better, and the rolling operators agree with Polars to the bit on a bursty clock with repeated stamps and nulls.

The earlier rounds of review (2026-12-11 to 2026-12-13) then changed defaults and reference laws in this layer: a fixed-b reference for Diebold-Mariano and Clark-West at positive lags, `2 * horizon` lags for Giacomini-White, an anchor for `ewm_quantile` (default the stretch's first value), a semidefinite return from `corr.nearest`, a singularity test in `gram.solve` that scales with the row count. Those repairs hold on the newest build (table below). Their pattern, though, is one repair per reported function: the anchor reached `ewm_quantile` and not the seasonal profile built on the same sketch ([API-03](#api-03)), and the Rust default of the new field was kept at the old value for saved states, so the absence of the key means one thing from Python and another from a written configuration.

Two older decisions shape what a user meets across builders. The rename policy (a renamed keyword is refused by name, never aliased; a moved function forwards with a warning until the next major release) is applied uniformly and works: every old spelling tried is refused with the new name, in the builder and in a spec dictionary, and an unknown key is refused in both. But the policy governs spellings, not meanings: `ridge` was kept as one name while the models that take it adopted three units ([API-02](#api-02)), and the same is true in a milder way of `delta`, `alpha`, `gamma` and `lambda_value`, which follow each method's literature. And the bounded-state rule, written for models on a stream, was carried to a post-run scoring helper, where it replaced an exact rank statistic with a sketch whose error was sized for quantiles, not for areas ([API-01](#api-01)).

Since 2026-12-13 the files of this area lost about 12,000 lines and gained 8,000, most of it a rewrite of the public docstrings on 2026-12-14. The stated defaults survived it: of 600 parameter entries that state a default, none disagrees with its signature, and the fifteen guides run reproduce their printed outputs within the repository's own tolerance of two units in the last digit.

### Findings (API)

<a id="api-01"></a>
#### API-01: `classification_metrics` reads `pr_auc` high by 0.003 to 0.005 at the default `compression`, whatever the row count, so past about 50,000 rows the error is larger than the statistic's own standard error

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A default output carries a one-signed error of 1 to 7 standard errors on long streams; `roc_auc` is unbiased but its sketch error reaches 0.3 to 0.9 of a standard error on the same streams. The docstring calls the default "tight".
- **Where:** `crates/rheon-core/src/class_metrics.rs:526-575` (`pr_auc`), `:493-519` (`roc_auc`); `python/rheon/polars/eval.py:1497` (`compression: float = 200.0`), `:1585-1591` (the accuracy note); `python/rheon/polars/_eval_classification.py:86` ("Pass 200 for tight ROC-AUC and PR-AUC accuracy").
- **What happens:** each class's scores are folded into a merging quantile sketch, and both areas are then computed as if every centroid were a point mass at its mean. For the ROC area that is a symmetric error (half of a centroid's mass really lies above its mean and half below), so it averages out and leaves noise of up to 9e-4. Average precision is not linear in the ranks: a positive centroid of mass `m` is credited at the precision reached after all `m` of its rows are counted as true positives, while the negatives that are really interleaved with the lower half of those rows are counted only once the walk passes the next negative centroid. The step rule therefore ranks lumps of positives ahead of negatives they are tied with at the sketch's resolution, and the result is biased upward by an amount set by the centroid size, that is by `compression`, and not by the number of rows. While a key's rows still fit unmerged in the sketch the result is exact (2,000 rows in the run below; 6,000 rows at `compression=500`), which is what a small test sees.
- **Evidence:** `auc_err.py`: logistic scores with noise, the library's value at every default against scikit-learn's `roc_auc_score` and `average_precision_score` on the same rows; "se" is the seed-to-seed standard deviation of the exact value (6 to 20 seeds).

  | rows | positive share | exact ROC area | se | largest ROC error | ratio | exact AP | se | mean AP error | largest | ratio |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 2,000 | 0.50 | 0.727 | 0.0110 | 1e-16 | 0 | 0.719 | 0.0115 | 0 | 1e-15 | 0 |
  | 6,000 | 0.50 | 0.728 | 0.0083 | 7.4e-4 | 0.09 | 0.720 | 0.0118 | +3.1e-3 | 3.8e-3 | 0.32 |
  | 50,000 | 0.50 | 0.728 | 0.0027 | 9.1e-4 | 0.34 | 0.719 | 0.0037 | +3.3e-3 | 4.2e-3 | 1.1 |
  | 50,000 | 0.05 | 0.742 | 0.0042 | 6.4e-4 | 0.15 | 0.205 | 0.0050 | +4.8e-3 | 5.9e-3 | 1.2 |
  | 50,000 | 0.01 (sharper score) | 0.921 | 0.0022 | 2.9e-4 | 0.13 | 0.551 | 0.0079 | +4.3e-3 | 5.3e-3 | 0.67 |
  | 500,000 | 0.05 | 0.743 | 0.0018 | 5.5e-4 | 0.31 | 0.207 | 0.0016 | +4.8e-3 | 5.3e-3 | 3.3 |
  | 500,000 | 0.50 (weak score) | 0.532 | 0.0008 | 7.8e-4 | 0.93 | 0.526 | 0.0009 | +5.3e-3 | 6.2e-3 | 7.1 |

  In every row past 2,000 rows the mean AP error is 77 to 89 percent of the largest absolute error, so the error is a bias and not noise. (A cell not in the table, 6,000 rows with 5 percent positives, where the 300 positives are mostly unmerged, has a mean error of +4e-4.) `metrics_ref.py` shows the dependence on `compression` on one 6,000-row frame (exact AP 0.70455): 0.71743 at 50, 0.71365 at 100, 0.70753 at 200 (the default), 0.70455 at 500 (exact, nothing merged). `ap_mechanism.py` reproduces the sign, and the fall of the error as the buckets get finer, without the library, from equal-mass buckets and the documented step rule. A 2.4 percent relative lift of a 0.205 average precision (0.0048) is of the size of the difference between two candidate models, and the last row shows a ROC error of 7.8e-4 beside an edge over chance of 0.032.
- **How it got here:** the helper arrived on 2026-11-27 with the sketch as its only store, so that its memory per key is bounded (the repository's bounded-state rule, applied here to a post-run evaluation helper that reads the frame in chunks). The default `compression` of 200 was justified by the sketch's rank error ("maximum rank error halves from 2.0e-3 to 9.3e-4"), a figure for a quantile read; the two areas were never sized against it, and the Rust comment on `pr_auc` says "matching `sklearn.metrics.average_precision_score`", which holds only while nothing has merged. The memory cap of 262,144 bytes per key (plan entry 700 made it the caller's to raise) then refuses `compression=2000`, so the option that would shrink the error is refused at the default cap.
- **Since:** the build of 2026-12-13 and the newest build give the same table to the digit (`auc_err.b4.out`, `auc_err.b5.out`); the code path dates from 2026-11-27.
- **A better answer:** (1) say in the docstring what the areas are good to: ROC area within about 1e-3, average precision high by 0.003 to 0.006 at the default of 200, more below it. (2) Compute both areas from the two sketches' interpolated distribution functions on a common grid of thresholds rather than from point masses; in `ap_mechanism.py` counting a positive centroid's own mass by half and interpolating the negatives at its mean removes 50 to 60 percent of the bias at balanced classes and 15 to 27 percent at 5 percent positives, on buckets of equal mass; where the remainder comes from was not traced, so this is a direction and not a measured repair. (3) Keep a key exact for as long as its rows fit under the cap (the cap admits about 16,000 rows of two 8-byte numbers) and only then merge. (4) Report a standard error for `roc_auc` (the Hanley-McNeil or DeLong form needs only the two sketches) so that a reader can see when the sketch error matters.
- **Checked:** run (newest build and the build of 2026-12-13); read at `bf97942`.

<a id="api-02"></a>
#### API-02: `ridge` is measured in three different units across the builders that take it, so one value keeps half of a slope in one model, a third in another and all of it in a third; `standardize` beside it defaults to `False` in three and `True` in the rest

- **Kind:** accumulated decision
- **Severity:** Medium. No single builder is wrong against its own docstring, but a penalty carried from one model to another (the ordinary step when a user tries `huber`, `expectile` or `glm` after `ewridge`) silently changes strength by a factor of 2 or of the row count, and the result is a fit that is either unregularised or shrunk to a fraction, with at most a readiness warning (one was raised in the run below, naming a coefficient that is 0.34 data and 0.66 ridge).
- **Where:** `python/rheon/_spec.py:1757-1761` (`ewridge`: `ridge`, `standardize=False`, `ridge_scale="mean"`); `python/rheon/_spec_robust.py:25-31`, `:335-336` (`huber`, `quantile`: as `ewridge`); `python/rheon/_spec_expectile.py:23`, `:32` (`ridge`, `standardize=True`); `python/rheon/_spec_glm.py:30`, `:35` (`ridge`, unset meaning 1, `standardize=True`); `python/rheon/_spec_ar.py:62-66`, `_spec_vector_ar.py` (mean scale, default 0); `_spec_krls.py:27`, `_spec_bandit.py:28`, `_spec_multinomial.py:53`, `_spec_ordinal.py:63` (pseudo-rows, default 1).
- **What happens:** the keyword means "a multiple of the mean Gram" in `ewridge`, `huber`, `quantile`, `ar` and `vector_ar` (so `ridge=1` weighs as much as all the data, whatever its length); "a share of the weight against a halved loss" in `expectile` (its docstring says its fit at `ridge=r` is `ewridge`'s at `2 r`); and "pseudo-rows" in `glm`, `krls`, `bandit`, `multinomial`, `ordinal` and `ewridge(ridge_scale="sum")` (so `ridge=1` is one row beside all the data). The default differs with the unit: unset means a relative `1e-6` of each feature's variance in `ewridge`, `huber` and `quantile`, `1e-6` in `expectile`, 0 in `ar`, and 1 pseudo-row in the others. `standardize`, which decides whether the penalty is in the features' units, defaults to `False` in `ewridge`, `huber` and `quantile` and to `True` in `expectile`, `glm`, `kalman`, `sgd`, `pa` and `micro`.
- **Evidence:** `ridge_units.py`: one unit-variance feature, true slope 1, 2,000 rows, equal weights, `ridge=1` in each builder; the slope of the model's out-of-sample prediction on the feature over the last 500 rows, as a share of the least-squares slope.

  | call | share of the least-squares slope kept |
  |---|---|
  | `ewridge(ridge=1)` | 0.49 |
  | `ewridge(ridge=1, standardize=True)` | 0.50 |
  | `huber(ridge=1)` | 0.46 |
  | `quantile(quantile=0.5, ridge=1)` | 0.50 |
  | `ar(lags=1, features=..., ridge=1)` | 0.49 |
  | `expectile(expectile=0.5, ridge=1)` | 0.33 |
  | `ewridge(ridge=1, ridge_scale="sum")` | 1.00 |
  | `krls(kernel="linear", ridge=1)` | 1.00 |
  | `glm(family="poisson", ridge=1)` on a Poisson count with log-slope 0.3 | 1.03 (0.308) |
  | `glm(family="poisson", ridge=2000)`, the row count | 0.49 (0.147) |

  So a value tuned on `ewridge` (say 0.01, a 1 percent pull) is one hundredth of a pseudo-row in `glm`, which is no penalty at all on 2,000 rows, and a value tuned on `glm` (say 5 pseudo-rows) removes five sixths of the slope on a unit-variance feature in `ewridge`.
- **How it got here:** `ewridge`'s penalty is on the mean scale, with the sum scale offered beside it as `ridge_scale="sum"` (an option older than 1.0: its earlier name `ridge_decay` is in the rename table); `rls`'s own `ridge` was renamed `delta` for 1.0 to avoid one clash (the rename table in `_spec.py:770`). The other models (`glm`, `krls`, `bandit`, `multinomial`, `ordinal`) took the pseudo-row unit of their literature and reused the name. `expectile` on 2026-12-09 (plan entry 607) chose `standardize=True` and a weight-share unit of its own; the scale-free default for `ewridge`, `huber` and `quantile` of 2026-12-13 changed what "unset" means there but left `standardize=False`. Each step is recorded and reasoned; no step compared the builders with one another, and the only cross-reference is a sentence in `expectile`'s docstring.
- **Since:** the build of 2026-12-13 and the newest build agree to the second decimal (`ridge_units.b4.out`, `ridge_units.b5.out`).
- **A better answer:** one unit under one name. Either (a) keep `ridge` for the mean-scale share everywhere it is a share and give the pseudo-row form its own keyword (`prior_rows`, say) in `glm`, `krls`, `bandit`, `multinomial`, `ordinal`, with `expectile` brought to `ewridge`'s convention (its factor of 2 absorbed); or (b) at the least a table in the model index and in each of these docstrings: "`ridge=r` here equals `ewridge(ridge=...)`", and one default for `standardize` across `ewridge`, `huber`, `quantile` and `expectile`, which are documented as substitutes for one another.
- **Checked:** run (newest build and the build of 2026-12-13); read at `bf97942`.

<a id="api-03"></a>
#### API-03: `ewm_profile(stat="quantile")` still buckets relative to zero, so a seasonal quantile of a level is off by about ten spreads and the seasonal shape is erased; the repair of 2026-12-13 reached `ewm_quantile` only

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A categorical failure (one or two distinct values returned for a whole day's profile) at the operator's defaults, on any series whose level is large beside its spread; exact on ratio-scale inputs, which are the documented use.
- **Where:** `crates/rheon-polars/src/windows/profile.rs:546`, `:574`, `:589`, `:616`, `:818`, `:1182`, `:1190` (every push to, pop from and read of the bins' sketch passes `QuantileCenter::default()`), `crates/rheon-polars/src/windows.rs:943-947` (the default is `Fixed(0.0)`); `python/rheon/polars/ops.py:2391-2408` (`ewm_profile` has no `center`), `:2439-2442` ("uses `ewm_quantile`'s log-ratio sketch within 0.78%"); against `python/rheon/polars/ops.py:683` (`ewm_quantile(center="first")`).
- **What happens:** the profile's bucket quantile is read from the same log-ratio sketch as `ewm_quantile`: buckets a ratio `e^(1/64)` apart, so a returned value is within 0.78 percent of its distance from the anchor. `ewm_quantile` gained an anchor (`center`, default the stretch's first value) after the earlier finding WIN-01; `ewm_profile` was left on the anchor 0. On a price near 100 a bucket is 0.78 wide, on an index near 10,000 it is 78 wide, on a yield near 4.25 it is 0.033 wide, so every phase bin of the profile lands in the same one or two buckets and `x - profile` is the series minus a constant.
- **Evidence:** `profile_quantile.py`, newest build (the build of 2026-12-13 gives the same numbers): 400 days of hourly rows, a sinusoidal time-of-day pattern plus Gaussian noise, `ewm_profile(x, period=24, half_life=1440, bins=24, stat="quantile", quantile=q)`, every other argument at its default; reference an exact weighted quantile of the same phase's rows at the same decay; errors over the last 240 rows in units of the noise's standard deviation.

  | series | q | largest error / sd | median error / sd | distinct values in 240 rows |
  |---|---|---|---|---|
  | yield 4.25, sd 0.02, daily swing 0.01 | 0.5 | 1.57 | 1.18 | 2 |
  | yield 4.25, sd 0.02, daily swing 0.01 | 0.9 | 0.82 | 0.30 | 1 |
  | price 100, sd 0.05, daily swing 0.03 | 0.5 | 10.0 | 9.6 | 2 |
  | price 100, sd 0.05, daily swing 0.03 | 0.9 | 9.6 | 8.7 | 1 |
  | index 10,000, sd 5, daily swing 3 | 0.5 | 10.4 | 9.5 | 1 |
  | index 10,000, sd 5, daily swing 3 | 0.9 | 9.1 | 8.2 | 1 |
  | latency, lognormal (ratio scale) | 0.5 | 0.012 | 0.004 | 46 |
  | latency, lognormal (ratio scale) | 0.9 | 0.022 | 0.007 | 47 |

  The last two rows are the documented use and are sound. The price and index rows are 9 to 10 standard deviations out and the yield rows 0.3 to 1.6, against a yardstick of 0.1.
- **How it got here:** the profile's quantile was built on `ewm_quantile`'s sketch on 2026-11-23 (plan entry 560, part 2). The earlier review's WIN-01 (2026-12-11) showed the zero anchor on `ewm_quantile`; the repair of 2026-12-13 added `center` there, and a follow-up (the earlier TKT-03) made `"first"` its default. The Rust default of the new field stayed `Fixed(0.0)` so that saved window states and written configurations continue unchanged, and the profile's sketch calls pass that Rust default. The same split shows in a second place: a window operator written without `center` outside Python (a JSON or TOML operator table read by `formula.rs:1449-1462`) is anchored at 0, while the Python builder writes `"first"`; the two routes give different quantiles for the same written operator.
- **Since:** the build of 2026-12-13 and the newest build give identical output; the path dates from 2026-11-23.
- **A better answer:** give `ewm_profile` the same `center` keyword with the same default (each bin anchored at its first value, or at a value the caller gives), and say in its docstring what the 0.78 percent is relative to. Decide the Rust default once: either the serialised form always carries the anchor (so the absence of the key cannot mean two things), or the non-Python routes document that their default differs.
- **Checked:** run (newest build and the build of 2026-12-13); read at `bf97942` (the Rust default and the non-Python parse were read, not run).
- **The lead's note:** Counted under [SKT-02](MODELS.md#skt-02): the same defect, met here from another side.

### Earlier findings rechecked (API)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| WIN-01 | fixed | run (`earlier/win01_quantile.py`, newest build) | At the default (`center="first"`) the largest error is 0.03 spreads on a price, a yield and an index; it was up to 11 on the build of 2026-12-13. The same defect remains in `ewm_profile(stat="quantile")`: [API-03](#api-03). |
| WIN-02 | fixed | run (`earlier/win02_zscore.py`, both builds identical) and read | The guide's recipe uses `closed="left"`; with it a row k spreads out reads k. |
| WIN-03 | fixed in part | run (`earlier/win03_held.py`, both builds identical) | Unchanged since 2026-12-13: the backward `ewm_mean` still weights a held value by the interval before its stamp; the previous-hold recipe matches the path average to 4e-10. |
| PY-01 | fixed in part | run (`earlier/py01_gw.py`, both builds identical) | At the default lags (`2 * horizon`) a true null is rejected on 7 to 10 percent of streams at `h = 5` and `h = 20` (nominal 5); `6 * horizon` lags give 4.6 to 5.9 where the group is long enough for a statistic. |
| PY-02 | fixed in part | run (`earlier/dm_cw_size.py`, newest build; `cmp_ref.py`) | Fixed-b at the documented bandwidth holds 5.3 to 7.4 percent. The default `lags=0` still rejects a true null on 19 to 41 percent when the differentials are serially correlated; the guide says so. Giacomini-White and the decayed forms keep the asymptotic law. |
| PY-03 | stands | run (`earlier/py03_ic.py`, newest build) | `metrics` returns `n, r2, ic, hit_rate, mse, rmse` and no standard error. |
| PY-04 | stands | run (`earlier/py04_ssc.py`, both builds identical; `metrics_ref.py`) | `ssc` is the minimum over bins: 0.82 for an exactly calibrated 90 percent interval at 30 rows a group, 0.87 on 6,000 rows in `metrics_ref.py`. |
| PY-05 | stands | read (`python/rheon/corr.py:610-622`) | The `(T, k, k)` arrays are still built. |
| PY-06 | fixed | run (`earlier/py06_cen03_nearest.py`, newest build; `gram_corr_ref.py`) | Smallest eigenvalue of the result -1e-15 to -3e-16 with a unit diagonal; a Cholesky factorisation of it still fails (0 of 50), as it must on the boundary of the cone unless the caller shrinks it. |
| PY-07 | fixed | run (`earlier/py07_solve.py`, `earlier/gram_detect.py`, newest build) | `ridge=0` on an exactly collinear system now returns NaN for the tied coefficients on 60 of 60 seeds at 300, 3,000 and 30,000 rows, five kinds of tie; a nearly collinear system stays finite. On the build of 2026-12-13 one of the cases still returned finite values. |
| PY-08 | fixed | not rechecked (earlier status carried) | A documentation remedy; not verified here. |
| PY-09 | stands | read (`python/rheon/polars/_eval_compare.py:1643`, `:1715`) and timed (`seq_mc.py`, build of 2026-12-13) | One Python iteration per row: about 20 microseconds a row for `cm_eb`, 2 for `betting`. |
| PY-10 | fixed | not rechecked (earlier status carried) | As PY-08. |
| TKT-01 | fixed | run (`earlier/gram_detect.py`, newest build) and read (`python/rheon/gram.py:1812-1830`) | The tolerance is `d_max * max(k, sqrt(n)) * eps`; see PY-07. |
| TKT-02 | fixed | run (`claims_cmp.py`, `earlier/edges.py`) | The documented rule is `(n - 1) // 4 - 1`; it stays inside the gate for every `n` from 9 to 400 at `h = 1`, and at the five lengths where the earlier rule returned null. |
| TKT-03 | fixed | run (`earlier/win01_quantile.py`) and read (`python/rheon/polars/ops.py:683`) | `center="first"` is the default. |

### Checked and found sound (API)

- `diebold_mariano` equals a hand Newey-West (Bartlett) statistic to 6 decimals at `lags` 0, 5, 40, 72 and statsmodels' HAC t-statistic at positive lags; `clark_west` equals the hand statistic at `lags` 0 and 10; `giacomini_white` equals the hand Wald statistic with the uncentred outer-product variance (12.516235 both) (`cmp_ref.py`).
- The fixed-b p-value, evaluated at Kiefer and Vogelsang's published critical values for `b` from 0.001 to 1, returns the nominal two-sided level within 0.0015 at `b <= 0.01` and within the accuracy of the published cubic above it (`cmp_ref.py`).
- `metrics`, `sums` and `from_sums` (with and without `weight=`) equal scikit-learn's `r2_score`, scipy's `pearsonr`, a weighted correlation by hand, the sign-agreement share and the mean squared and absolute errors to 10 decimals; `interval_metrics`' `coverage`, `mean_width` and `winkler` equal the hand formulae to 10 decimals; `classification_metrics`' `brier` equals scikit-learn's, weighted and unweighted (`metrics_ref.py`).
- `rolling_max`, `rolling_min`, `rolling_quantile` (four `closed` values, with and without nulls) and `rolling_rank` equal Polars' `rolling_*_by` exactly on 20,000 rows of a bursty clock with 10 percent repeated stamps; `ewm_mean` equals `ewm_mean_by` to 4e-13; `ewm_var`, `ewm_std` and `ewm_mean(adjust=True)` equal Polars' on a unit clock to 3e-14. At a null input the library returns the carried mean where Polars returns null, as its module guide says (`ops_vs_polars.py`).
- `gram.solve` equals statsmodels OLS to 5e-14 and `coef_stats` its standard errors and t statistics to 5e-14; `ridge` there is on the mean scale, raw and standardized, to 3e-15; `corr.shrink(target="identity")` equals scikit-learn's `LedoitWolf` exactly, and the constant-correlation intensity equals the paper's formula written out; `corr.fisher_se` matches the simulated standard deviation of `r` within 2 percent (`gram_corr_ref.py`).
- `mean_seqtest`: over 200 streams of 3,000 rows the true mean left the `cm_eb` sequence on 0 to 0.5 percent of streams and the `betting` form rejected a true null on 0 to 1.5 percent (nominal 5), on symmetric, skewed and small-scale inputs, and both rejected a mean of 0.15 on every stream; (`seq_mc.py`, build of 2026-12-13). A value past `bound` is refused unless `clip=True` (read).
- Renamed and unknown keywords: six old spellings and one unknown key, each through the builder and through a spec dictionary, are all refused, the builder naming the new spelling (`ridge_units.py`).
- Stated defaults: 600 parameter entries across `rp.eval`, `rp.ops`, `rp.stream`, `rheon.gram`, `rheon.corr` and the 73 builders state a default; none disagrees with the signature (the 7 the script flags are wordings such as "`1 << 30`") (`doc_defaults.py`).
- Guides: 47 printed blocks of fifteen how-to pages run on the newest build; 38 are identical and 9 differ by one or two units in the last printed digit, inside the repository's own tolerance for a recipe (`run_guides.py`). Three prose claims of the comparison guide hold: the evidence that "climbs to 2.67 at t = 26" and reads -0.72 at t = 100; the rejection shares for seeds 11 and 12 (3 and 1 percent, 37 and 42 percent, 2 and 2 percent, inside the stated ranges); the bandwidth rule inside its gate (`claims_cmp.py`).
- `seed=None` and `seed=0` across the nineteen builders that take a seed are documented as the same value in every docstring that has an entry for it (`kw_docs.py`; read, not run).

### Leads not confirmed (API)

- Nine guide blocks differ from the page by one or two units in the last digit on the build of the same commit (for example `ece 0.007` printed, 0.009 run; `dm 4.23` printed, 4.24 run). Whether that is another machine's arithmetic or a page not regenerated after a later change was not established; rerunning the pages' own test on the machine that wrote them would settle it.
- `mean_seqtest`'s `cm_eb` sequence is 2.2 times the width of a fixed-sample interval at 20,000 rows when `bound` is 4 standard deviations and 2.9 times when it is 40; `v_opt=100` gives 1.7 at the tight bound (`seq_vopt.py`). The default `v_opt=1` is tightest in the first tens of rows. Not a defect; whether another default would serve the documented use better needs a decision about the horizon of interest.
- A window operator written without `center` in a JSON or TOML operator table is anchored at 0 while the Python builder writes `"first"` (read in `formula.rs`, not run: no non-Python route was exercised).
- `lambda_value` is an L2 penalty in the gradient-tree builders and the mean of a Poisson draw in the bagging and forest builders; `delta` is a prior scale in `rls` and a confidence in the tree builders. Each follows its literature and is documented; no run showed a wrong output from the clash.
- `classification_metrics` refuses `compression=2000` at the default memory cap; whether the cap's accounting (576,640 bytes for two sketches) is right was not checked.
- `giacomini_white` and the decayed (`half_life=`) forms of the comparison tests keep the asymptotic reference law; their size at wide bandwidth was not re-measured beyond the earlier script.

<a id="area-spd"></a>
## Speed: timing across the builds (SPD)

### Coverage (SPD)

Read: `budgets.toml` (all of it, by script: the 102 instruction cases, the scaling cells, the 241
`[[raised]]` entries, and its text at `v1.0.0`, `v2.0.0`, `v2.1.0`, `v2.2.0` and the builds'
commits); `docs/PERFORMANCE.md` (the method, the per-model table, the growth table);
`docs/DIAGNOSTICS.md` (the cost table); `scripts/benchmark.py`; the solve-schedule defaults in
`crates/rheon-polars/src/spec.rs`; the heads of `crates/rheon-core/src/glm.rs` and `breaks.rs`;
the builders' docstrings for `ewridge`, `glm`, `expectile`, `garch`. Not read: `crates/rheon-bench`
beyond its file list, the Rust per-row code line by line (the ground of the area on hot paths).

Ran, timings as process CPU time with `ModelBank(threads=1)` and one Polars thread: `bench.py`
with `drive.sh` (one fresh process a build a round, the builds alternated, minimum over the
rounds) and the re-tests `ab.sh` and `ab2.sh` under the builds of 2026-12-11, the two of
2026-12-12, 2026-12-13 and the newest; `diag.py`, `early.py`, `kalman_cause.py` under two or three
of them; `scale.py`, `scale2.py`, `group.py`, `white.py`, `winrefuse.py`, `garch_mem.py`,
`glm_cadence.py`, `glm_groups2.py`, `yardstick.py` under the newest; `mem.py` under the build of
2026-12-13; `glm_groups.py` under three builds; `budget_ledger.py` on the repository's history.
`report.py` and `make_table.py` reduce the timing files to the tables.

**How to read every timing here.** The builds are development wheels (release numerics, no LTO),
slower than a shipped wheel, and the machine was busy: four cores at a load average of 20 to 27
for the first passes and about 7 for the re-tests. CPU time removes the waiting but not the cache
and frequency contention: the same case in the same build differed by up to about 40% between
rounds, so a minimum of five is still a noisy number. Ratios between builds below 1.25 are inside that noise unless a second, longer run
confirmed them; ratios between models and between settings of 2 and more are far outside it.
Absolute rows a second are a floor for this machine, not what a release wheel on a quiet machine
gives (`docs/PERFORMANCE.md` reports 3.3 million rows a second for `ewridge` at 20 features on its
reference machine; the newest build here gives about 1.2 million).

Not covered: wall-clock scaling over threads, the lazy query and the command line, peak resident
memory of a whole run (one figure only), the window operators, the 2.2.0 release build (it was not
available when the runs were made; see "Leads not confirmed").

### How this area got here (SPD)

Speed is governed by three things the owner set, and they pull in different directions.

The first is the budget file. `budgets.toml` arrived on 2026-10-12 (plan entry 251) with the rule
that budgets "only tighten": each case has a fixed instruction count or byte count, a run over it
fails, a run well under it must lower it, and a raise needs a dated `[[raised]]` entry with a
changelog line. The file has been edited in 283 commits. It now holds 102 instruction cases
(14 at 1.0.0, 48 at 2.0.0, 88 at 2.1.0, 90 at 2.2.0) and 241 raise entries, 187 of them on
instruction budgets: 14 dated October, 48 November, 179 December. So in practice the budgets move
both ways, each move argued on its own. Their sum (`budget_ledger.py`): from 1.0.0 to now, 11 of the
14 shared cases are lower (geometric mean 0.77; `kalman` 0.52, `ew_cov` 0.58, `ewridge` at 20
features 0.72); from 2.0.0 to now, 28 of 48 shared cases are higher by more than 2% and 14 lower
(geometric mean 1.016), with `hmm` +36%, `holt` +34%, `ewridge` at 5 features +24%, the bank's
grouped `ewridge` +22%, `sgd` +12%; from 2.2.0 to now 13 up, 5 down. The raises' reasons are
almost all correctness work (a gate, a warm-up, a prior, Kish's size read each row). The chain of
small accepted moves has therefore added a quarter to a third to the cheapest per-row paths since
2.0.0, while the big matrix paths got cheaper. That is a fair price for what the raises bought, and
it is visible in the file; it is not a hidden drift.

The second is what the budgets measure. Every instruction case is 1,000 rows of one group after
2,000 rows of warm-up, at 5 or 20 features (two cases are wider: `ewridge` at 200 features and at
50 features with ten targets). The scaling cells go from 4 to 32 features. Nothing counts a
model's first rows, a hard window on `ewridge`, `ewridge` under `half_life = inf`, `glm` or
`expectile` past 20 features, or a diagnostic past 5 features. The costs found below all sit in
those gaps: they were never over a budget because no budget looks there.

The third is the rule of 2026-11-20 and 2026-11-29 on speed changes that move outputs (a change
past 5 ulps needs an exact comparison or the standard-error yardstick, and between 1e-3 and 0.1
of a standard error the choice is the owner's), with the rule of 2026-12-13 that what is left out
for its cost becomes a plan entry. Together they make a solve schedule a correctness question:
a default that solves on every row cannot be spaced without moving outputs, so it stays. Plan
entry 723 (the every-row default under `half_life = inf`, measured 2.4 to 8.7 times slower) is
open for exactly that reason, and `glm` and `expectile` (2026-11-21, plan entries 500 and 501)
got an opt-in `solve_every` (plan entry 607) while their default stayed at a solve a row.

What the sum does now: the default `ewridge` with a finite half-life is in good shape. Its steady
row is close to the rank-one update's O(k²), and it is 2.4 to 6.2 times faster than a numpy loop
of the same recursion ("Checked and found sound"). Around it, four defaults pay a factorization a
row ([SPD-01](#spd-01), [SPD-02](#spd-02), [SPD-03](#spd-03), [SPD-04](#spd-04)); a size limit taken for memory changes which groups of a
large panel are served early ([SPD-07](#spd-07)); every group's first rows cost several times a steady row
([SPD-06](#spd-06)), and in the newest build `kalman`'s and `huber`'s first rows have become much dearer
without any budget noticing ([SPD-05](#spd-05)); and the documents quote costs measured in October for code
that has since changed ([SPD-03](#spd-03), [SPD-10](#spd-10)). On the steady rows of the main models no clear slowdown
was found between the builds of 2026-12-11 and 2026-12-23 ([SPD-08](#spd-08)).

### Findings (SPD)

<a id="spd-01"></a>
#### SPD-01: `glm` and `expectile` factorize on every row by default, so a row costs about k^2.5: 0.2 to 0.5 ms at 100 features, 26 to 64 times `ewridge`

- **Kind:** performance, accumulated decision
- **Severity:** Medium. The default costs several times what the method needs from 20 features up, and the spaced schedule the library already has predicts as well against the truth.
- **Where:** `python/rheon/_spec_glm.py:168-174` and `python/rheon/_spec_expectile.py:102-106` (`solve_every`, "Defaults to every row"); the recursion in `crates/rheon-core/src/glm.rs:13-16` (`β_t = β_{t−1} + (G_t + P_t)⁻¹ …` on each row, and a second solve before the row under the log and logit links, `glm.rs:57-66`).
- **What happens:** `ewridge` under a finite half-life solves when the weight learned since the last solve reaches `ln 2 / 50` of the weight held (`crates/rheon-polars/src/spec.rs:3586-3597`), so its steady row is the rank-one update. `glm` and `expectile` take a Fisher step from a fresh factorization of the k×k penalized Gram on every learned row (two under log and logit links). The cost in features is then between k² and k³ from the first row to the last.
- **Evidence:** `scale.py` (newest build; a fresh bank learns 4,000 to 6,000 rows untimed, then 2,000 to 20,000 rows are timed; CPU time, one thread, minimum of 5; half-life 1,000, irregular clock with gaps). CPU nanoseconds a row:

  | model, defaults unless stated | k=5 | k=20 | k=50 | k=100 | exponent 20→100 |
  |---|---:|---:|---:|---:|---:|
  | `ewridge` | 613 | 841 | 2,338 | 8,091 | 1.41 |
  | `rls` | 721 | 1,386 | 4,077 | 11,166 | 1.30 |
  | `kalman` | 738 | 1,169 | 3,153 | 9,166 | 1.28 |
  | `huber` | 648 | 913 | 3,233 | 5,573 | 1.12 |
  | `quantile` (median) | 949 | 1,759 | 8,974 | 13,317 | 1.26 |
  | `lasso` (3 penalties) | 752 | 1,354 | 6,169 | 9,978 | 1.24 |
  | `sgd` | 834 | 968 | 1,672 | 3,067 | 0.72 |
  | `ftrl` | 811 | 1,012 | 1,797 | 2,772 | 0.63 |
  | `expectile` 0.9 | 737 | 2,997 | 33,974 | 212,794 | 2.65 |
  | `expectile` 0.9, `solve_every=25` | 846 | 1,251 | 22,399 | 56,555 | 2.37 |
  | `glm` binomial | 1,007 | 5,788 | 52,320 | 324,126 | 2.50 |
  | `glm` binomial, `solve_every=25` | 789 | 2,073 | 8,924 | 36,256 | 1.78 |
  | `glm` Poisson | 1,855 | 7,727 | 51,095 | 517,985 | 2.61 |

  At 100 features the default `glm` learns about 2,000 to 3,000 rows a second on this machine, `ewridge` about 120,000. The repository's own budgets say the same at 20 features: `glm_k20` is 74,505 instructions a row, `expectile_k20` 40,491, `ewridge_k20` 5,874 (`budgets.toml`), 12.7 and 6.9 times. What the per-row solve buys (`glm_cadence.py`, canonical logistic stream with the true probability known, 30,000 rows, half-life 1,000): against the default, `solve_every=20` (the half-life over 50, `ewridge`'s rule) moves the predicted probability by 0.097 (4 features) and 0.114 (20 features) of the fit's own rms error against the true probability, and its own error against the truth is unchanged to the digits printed (0.0201 against 0.0202; 0.0366 against 0.0366), with the out-of-sample log loss within 0.00001. So the spaced schedule is a different fit of the same accuracy, about a tenth of a standard error away row by row: on the owner's yardstick that is the band where the choice is the owner's, not a cosmetic move and not a loss.
- **How it got here:** `glm` and `expectile` arrived on 2026-11-21 (plan entries 500 and 501) as one-step-a-row recursions. On 2026-12-03 a fix for slopes fitted on a feature's small first values added a second factorization on every row under the log and logit links, and the `glm_k20` budget was raised from 38,942,226 to 72,847,844 instructions (+87%) to pay for it: a per-row solve repaired by another per-row solve. The solve schedule came later (plan entry 607) as an option, and its changelog entry records 3,674 against 832 ns a row at 20 features and agreement with the batch fit within 0.02 standard errors of the per-row path's own gap. Under the rule that a speed change moving outputs past 5 ulps needs a decision, the default stayed where it was. `ewridge` had made the opposite choice long before (plan entry 115), so two rules for the same question now sit side by side, and the scaling cells (4 to 32 features) and the single 20-feature instruction case do not show what the difference becomes at 50 or 100 features.
- **Since:** the oldest build (2026-12-11) shows the same cost (`bench.py`, cases `glm.logit.k100` and `expectile.k100`; table under [SPD-08](#spd-08)).
- **A better answer:** give `glm` and `expectile` the weight-share default that `ewridge` has (a solve when the learned weight reaches `ln 2 / 50` of the held weight, with the existing early solve at a sixteenth of the fit's information), and keep `solve_every=0` as the documented way back. If the default must stay, say in both docstrings that the cost grows as k³ and print the two figures at 100 features, and add an instruction case at 100 features.
- **Checked:** run (newest build; the two k=100 cases under all five builds)
- **The lead's note:** Also filed as [GLX-04](MODELS.md#glx-04); counted once, here. The second run: [confirmed](VERIFICATION.md#v-spd-01). `glm` costs 43 to 60 times `ewridge` at 100 features, and `expectile` 21 times.

<a id="spd-02"></a>
#### SPD-02: a plain hard window on `ewridge` solves on every row and keeps a full copy of the sums for each row: 231 µs a row and 168 MB for one group at 100 features

- **Kind:** performance, accumulated decision
- **Severity:** Medium. A rolling-window regression, an ordinary request, costs 7 to 29 times the decayed fit per row and about 100 times the memory its rows would take.
- **Where:** `crates/rheon-polars/src/spec.rs:3599-3609` (`solve_every_default`: 0, every row, under `lam` or an infinite half-life); `python/rheon/_spec.py:1866-1873` and `1903-1918` (`solve_every`, `snapshot_every`, `window_budget`); the refusal that makes `half_life = inf` the spelling of a plain window ("a hard window (window_size) needs half_life").
- **What happens:** two defaults meet. (a) A hard window must be given a half-life, and the natural one for a rectangular window is `inf`; under `inf` the default schedule is a solve on every row (the earlier finding CEN-04, still open as plan entry 723). (b) The window is kept as a ring of snapshots of the running sums, one a row by default, so memory is rows-in-window × k² numbers, where the rows themselves are rows × k.
- **Evidence:** `scale.py`, newest build, steady state, CPU ns a row:

  | `ewridge` | k=5 | k=20 | k=50 | k=100 |
  |---|---:|---:|---:|---:|
  | half-life 1,000 (default schedule) | 613 | 841 | 2,338 | 8,091 |
  | half-life `inf`, no window | 1,294 | 3,476 | 17,900 | 68,884 |
  | window 2,000 clock units, half-life `inf` | 4,021 | 9,904 | 43,171 | 230,875 |
  | window 2,000, half-life 1,000 | 2,176 | 4,291 | 12,464 | 41,162 |

  State of one group (`bench.py`, cases `ewridge.k*.win`, `total_bytes()` after the run; the window of 2,000 clock units holds about 2,000 rows): 1.2 MB at 5 features, 7.8 MB at 20, 167.9 MB at 100, against 1.3 KB, 6.5 KB and 102.5 KB without the window. At 100 features a snapshot is 85 KB (`winrefuse.py`: 42.5 MB more for each 500 rows); the row it stands for is 0.8 KB. The default `window_budget` refuses at 256 MiB: the same script, with a window of 5,000 clock units, is refused at its row 3,158 ("would hold 257 MiB … so the bank refused the chunk and learned none of it"), so about 3,100 rows is the longest window a 100-feature `ewridge` accepts without the user thinning snapshots.
- **How it got here:** the snapshot ring made a row's window work O(1) in the window's length and bit-reproducible (the scaling cell `ewridge.window` holds exactly that, at 8 features). The every-row schedule under `inf` was kept for parity with `rls` and because changing it moves outputs (plan entry 723, "2.4-8.7x faster at 5-50 features, predictions within 0.09 rms; held out for moving outputs"). Each choice was measured at small k and one group; their product at 50 to 100 features was not.
- **Since:** the oldest build (2026-12-11); the same within noise in every build ([SPD-08](#spd-08)).
- **A better answer:** under a window, schedule solves by the share of the window's weight replaced since the last solve (the same `ln 2 / 50` rule read on the window), and store the window as its rows (k + targets numbers each), subtracting a leaving row's outer product, with a periodic exact rebuild from the held rows to stop rounding from accumulating; or keep snapshots but default `snapshot_every` so that a ring holds a fixed number of them. Either removes both the k³ row and the k² × rows memory.
- **Checked:** run (all five builds for the three `win` cases; newest for the table)
- **The lead's note:** Also filed as [HOT-04](#hot-04); counted once, here. The second run: [confirmed](VERIFICATION.md#v-spd-02). 170 MB for one group at 100 features.

<a id="spd-03"></a>
#### SPD-03: `emit_breaks` costs about k^2.4 on every row, 24 µs at 20 features and 1.2 ms at 100, where the documentation says k² and 4.6 µs

- **Kind:** performance, implementation (documentation against behaviour)
- **Severity:** Medium. Switching on the documented break tests divides throughput by 6 at 5 features, 22 at 20 and 177 at 100; the cost table a user reads is five to eight times too low.
- **Where:** `crates/rheon-core/src/breaks.rs:1689-1776` (`wald` and `wald_in`: on each row the fast and the slow fit's slopes are solved, both Grams are inverted against the identity, and the variance is solved again); `docs/DIAGNOSTICS.md:218-234` (the table: `emit_breaks` 903 ns at 5 features, 4,567 ns at 20, "`k²` (twin fits + Wald distance)", measured 2026-10-09).
- **What happens:** the Wald distance between the fast and the slow fit is formed from scratch on every row: two solves, two full inverses and one more solve of order k, each O(k³). Nothing is carried from row to row, and the statistic is computed whether or not the row's value is read.
- **Evidence:** `scale2.py` part 1 (newest build, steady state after 4,000 rows, 1,500 rows timed, minimum of 5), CPU ns a row:

  | `ewridge` with | k=5 | k=20 | k=50 | k=100 | exponent 20→100 |
  |---|---:|---:|---:|---:|---:|
  | nothing | 1,067 | 1,111 | 3,459 | 7,000 | 1.14 |
  | `emit_breaks` | 5,989 | 24,465 | 168,292 | 1,240,719 | 2.44 |
  | `emit_specification` | 1,575 | 2,901 | 12,505 | 65,947 | 1.94 |
  | `emit_robust_se` | 1,011 | 1,469 | 4,781 | 18,646 | 1.58 |
  | `emit_error_inflation` | 1,069 | 1,610 | 4,329 | 14,608 | 1.37 |
  | `coef_every=0` | 1,111 | 1,570 | 4,708 | 16,992 | 1.48 |

  A second run on a longer block (`diag.py`, 6,000 rows timed, builds alternated, minimum of 5) gives 29,477 ns a row for `emit_breaks` at 20 features in the newest build and the same within noise in the builds of 2026-12-11 and 2026-12-13, so this is not new. The only budget that includes the switch is a bank case at 5 features (`bank_clock_embargo_breaks_spec_40k`, 106,066 instructions a row, 17 times the plain bank row at 5 features).
- **How it got here:** the table in `docs/DIAGNOSTICS.md` was measured on 2026-10-09 and partly re-measured on 2026-10-24. Since then the break statistics were rebuilt several times for calibration (exact variance of the two fits' difference, long-run factors, the windowed nulls), each a correctness fix, and no instruction case was added for the switch past 5 features, so the cost table and the code drifted apart unobserved.
- **Since:** the oldest build (2026-12-11).
- **A better answer:** compute `break_wald` on the rows that emit `coef` (the default is one row a chunk) or on a schedule of its own, as `emit_se_coef` does; or carry the two factors by rank-one updates so a row is O(k²). Re-measure the table and state the k³ term.
- **Checked:** run (newest; 20 and 5 features under three builds), read (`breaks.rs`)

<a id="spd-04"></a>
#### SPD-04: `emit_white` with cross terms costs 0.36 to 0.44 ms a row at 20 features once it starts serving, and holds 707 KB a group under a 256 KiB cap that is checked against a smaller number

- **Kind:** performance, implementation
- **Severity:** Medium. The switch is accepted at the defaults up to 21 features and then makes a row about 300 times dearer; the per-group state cap is exceeded 2.7 times without a refusal.
- **Where:** `crates/rheon-polars/src/spec/diagnostics_ext.rs:137-160` (the cap check reads `WhiteTest::state_bytes(k, full)` against `max_state_bytes`; the refusal names 21 features as the most that fits); `emit_white`, `white_interaction_terms` (default: cross terms on).
- **What happens:** White's auxiliary regression with squares and cross terms has k(k+3)/2 regressors (230 at 20 features). Once the test has the weight to be served it is solved on every row, an order-p³ factorization with p = 230. The cap check counts fewer bytes than `total_bytes()` then reports for the same state.
- **Evidence:** `white.py` (newest build, one fresh bank, blocks fed in order, CPU time):

  | features (regressors) | rows 0 to 3,000 | after the test starts serving | `total_bytes()` |
  |---|---:|---:|---:|
  | 5 (20) | 1,734 to 3,463 ns a row | 4,252 | 7,782 |
  | 10 (65) | 1,538 to 2,658 | 30,035 | 61,302 |
  | 20 (230) | 1,677 to 2,706 | 360,002 to 439,486 | 707,234 |
  | 30, 50 | refused: "would hold 990032 bytes in each group, past max_state_bytes of 262144 … reduce features to 21 or fewer" | | |

  At 20 features the accepted spec reports 707,234 bytes for one group, 2.7 times the 262,144-byte cap that refuses 30 features; a thousand groups would hold 707 MB where the cap promises at most 262 MB. The cost starts only after about 3,000 to 4,000 rows, so a short benchmark (and the steady-state row of `diag.py`, which times rows 2,000 to 3,000) sees 1.5 to 2 µs and misses it.
- **How it got here:** `emit_white` is not in the cost table of `docs/DIAGNOSTICS.md` and has no instruction case. Its admission test is a byte cap, a memory rule standing in for a cost rule, so the largest accepted size is also the dearest.
- **Since:** not checked on the older builds for the late-starting cost; the state size is the same under the build of 2026-12-13 (`bench.py`, case `ewridge.k20.d_white`).
- **A better answer:** serve the test on a schedule (each emitted `coef` row, or every so many learned rows) from sums that are updated on every row; make `WhiteTest::state_bytes` count what `total_bytes()` counts; add the switch to the cost table.
- **Checked:** run (newest build), read (the cap check)

<a id="spd-05"></a>
#### SPD-05: in the newest build `kalman`'s first rows cost 30 to 50 times what they did ten days ago at 100 features and `huber`'s 2 to 3 times, so a panel of short groups runs 4 to 6 times slower on either

- **Kind:** performance, implementation
- **Severity:** Medium. A regression on `main` since the build of 2026-12-13, confined to the first few hundred rows of each group, so invisible to every budget (all of which warm up 2,000 rows) and large for panels.
- **Where:** `crates/rheon-core/src/kalman.rs` and `kalman/gate.rs`, the commits to them between 2026-12-14 and 2026-12-18 (plan entries 753, 763, 792, 795); `crates/rheon-core/src/robust.rs` and `huber_refit.rs`, the commits of 2026-12-16 to 2026-12-22 (plan entries 762, 788, 815, 821, 880). The cause was not isolated to one commit in either model.
- **What happens:** something in `kalman`'s row during a group's start now does work of about order k³. It is not the new readiness gate alone: with `max_error_inflation = inf`, with `min_weight = 0` and with `standardize = False` the first 200 rows stay 45 to 60 times dearer than in the build of 2026-12-13 (`kalman_cause.py`: 0.8 to 1.6 ms a row against 14 to 27 µs). With the defaults, rows 200 to 1,600 are also about 5 times dearer; with `standardize = False` they are not, so the later part goes with the standardized coordinates.
- **Evidence:** `early.py` (one fresh bank, blocks fed in order; five processes a build, alternated; minimum; CPU µs a row):

  | `kalman`, `coef_half_life=2000` | rows 0-100 | 100-200 | 200-400 | 400-800 | 800-1,600 | 3,200-6,400 |
  |---|---:|---:|---:|---:|---:|---:|
  | 100 features, build of 2026-12-11 | 26.9 | 22.9 | 17.3 | 14.9 | 13.1 | 11.1 |
  | 100 features, build of 2026-12-13 | 46.5 | 24.5 | 17.2 | 15.7 | 14.1 | 8.7 |
  | 100 features, newest | 1,390 | 428 | 48.8 | 47.1 | 36.3 | 6.5 |
  | 20 features, build of 2026-12-13 | 7.8 | 4.6 | 2.8 | 2.2 | 1.5 | 1.3 |
  | 20 features, newest | 28.7 | 5.3 | 3.4 | 2.7 | 2.1 | 1.8 |

  The same script shows no such change for `rls` or `ewridge` at 100 features. For `huber` at 20 features (five processes a build, all five builds, minimum; CPU µs a row):

  | `huber`, 20 features | rows 0-100 | 100-200 | 200-400 | 400-800 | 800-1,600 | 3,200-6,400 |
  |---|---:|---:|---:|---:|---:|---:|
  | the four older builds (range of their minima) | 7.0 to 7.5 | 5.1 to 6.8 | 2.9 to 3.3 | 4.6 to 5.2 | 1.2 to 1.4 | 0.80 to 0.89 |
  | newest | 18.6 | 12.1 | 8.6 | 10.2 | 1.1 | 0.75 |

  In the panel cases of `bench.py` (200,000 rows dealt to 1,000 groups, about 200 rows each, 20 features) the newest build costs 8,818 ns a row for `kalman` against 1,660 to 1,800 in the four older builds (4.9 to 5.3 times), and 17,788 for `huber` against 2,730 to 3,170 (5.6 to 6.5 times); `ewridge`, `rls`, `sgd` and `ftrl` in the same case are level. At 100 features a `kalman` group's first 200 rows now take about 0.18 s of CPU, so a thousand groups spend three CPU-minutes starting.
- **How it got here:** between the two builds `kalman` gained the default noise gate on `ewridge`'s bound (plan entry 763), the credit for its prior in that gate (792), a re-opened slot after a re-map (795) and Kish's size in the `min_weight` floor (753). Each was a correctness change with its own tests and oracles. The instruction cases for `kalman` count rows 2,000 to 3,000 of one group, so none of them could see a cost that ends by row 1,600; the `kalman` budget in fact fell 17% over the same days. `huber` in the same days got the adaptive refit's bookkeeping, the ridge rows at each target's mean weight and the late-row weight rule; its steady row is level or better (0.75 against 0.80 to 0.89 µs) and its budget case `huber_k20_refit` counts one refit of 2,500 rows, not the tries a young group now makes.
- **Since:** the newest build only. Whether the 2.2.0 release has it could not be measured; the candidate commits are dated after the release tag (2026-12-17), which suggests it does not.
- **A better answer:** profile `kalman`'s row over a fresh group's first 400 rows at 100 features and restore the O(k²) row; add an instruction case that counts a model's first rows (for `kalman`, `ewridge`, `glm`), since [SPD-06](#spd-06) shows that is where grouped streams spend their time.
- **Checked:** run (three builds for the profile, five for the panel case)
- **The lead's note:** Counted under [FLT-03](MODELS.md#flt-03): the same defect, met here from another side. The part of this entry on `huber`'s first rows (2 to 3 times dearer than ten days earlier) is not in the other entry.

<a id="spd-06"></a>
#### SPD-06: every group's first rows cost several times a steady row, so a panel of many short groups runs at a quarter of the single-stream speed; group switching itself costs 1.4 to 2.2 times

- **Kind:** performance
- **Severity:** Low. Inherent in part (a young fit must be solved often); stated here because the published figures and the budgets are all for one long group.
- **Where:** the default weight-share schedule (`DEFAULT_SOLVE_SHARE`, `crates/rheon-core/src/lib.rs:1519`): a solve when the new weight reaches 1.4% of the held weight, which is every row until about 72 rows are held and every other row until about 144.
- **What happens:** in a group's first rows nearly every row is a solve, and the robust and GLM families also hold and refit their first rows. Dealing the same rows to 1,000 groups therefore multiplies the per-row cost, and most of that is the start, not the grouping.
- **Evidence:** `scale2.py` part 2 (newest build, 20 features, CPU ns a row by block of one fresh stream): `ewridge` 6,875 in rows 100-200, 4,333 in 200-400, 2,975 in 400-800, 1,544 past 3,200; `glm` binomial 18,758, 18,897, 16,261, then 5,615 to 7,421; `huber` 23,032, 16,503, 14,275, then 1,204 to 1,425; `expectile` 12,603, 10,912, 10,789, then 4,282. `bench.py`: `ewridge` at 20 features over 1,000 groups of about 200 rows costs 3.1 µs a row with the groups interleaved and 2.7 to 3.2 fed one after another, against 0.83 for one long group. In steady state (`group.py`: 600,000 rows, the last 200,000 timed, minimum of 5) 1,000 interleaved groups against one: `ewridge` 994 against 638 ns at 5 features (1.56) and 1,464 against 783 at 20 (1.87), `rls` 1,341 against 894 (1.50), `sgd` 791 against 555 (1.42), `holt` 579 against 261 (2.22).
- **Since:** all builds.
- **A better answer:** none needed for the steady-state ratio. For the start, a young group could solve on a schedule of rows (for example at each power of √2) instead of on every row while its predictions are withheld anyway: of a 200-row group at the defaults, the rows before the gate opens are solved and not served. The performance document should carry one grouped, short-stream line beside its single-stream table.
- **Checked:** run (newest; the panel cases under five builds)
- **The lead's note:** Counted under [HOT-02](#hot-02): the same defect, met here from another side.

<a id="spd-07"></a>
#### SPD-07: the 320 MiB refit budget reserves 256 KiB for each group whatever its refit can use, so in a panel of more than 1,280 groups the later groups are served later

- **Kind:** accumulated decision, performance (memory per group)
- **Severity:** Medium. A size limit decides, by order of arrival, which groups of an ordinary large panel get their first predictions at row 20 and which at row 68; the buffers reserved are about a hundred times what such a group's refit holds. A warning is raised.
- **Where:** `crates/rheon-polars/src/spec.rs:176` (`REFIT_BUDGET_MIB = 320`); `crates/rheon-core/src/glm.rs:2212-2226` (`refit_reservation`: under the adaptive default, the whole of `max_state_bytes`); `refit_budget` on `glm` (`python/rheon/_spec_glm.py:147-158`); by the 2.2.0 changelog the same reservation now applies to `huber` and `sgd(loss="huber")` (not run here for those).
- **What happens:** the default refit is adaptive (it grows by doubling until it converges), so its largest possible buffer is the group's whole state cap, and that is what each group reserves from the budget when the bank first sees it. 320 MiB / 256 KiB = 1,280 groups. In a panel every group arrives in the first rows, so groups 1,281 onward are refused a refit for good ("keeps the fit made in one pass"), take the capped one-pass start, and pass the identification gate later.
- **Evidence:** `glm_groups.py` and `glm_groups2.py`: binomial `glm`, 5 features, 3,000 groups × 200 rows interleaved, defaults, against the same run with `refit_budget = inf`. Newest build: predictions differ in exactly 1,720 of 3,000 groups. Of the first 1,280 groups, 20.7% of rows are withheld and the median group is first served at its row 20; of the later 1,720, 34.5% are withheld and the median first served row is 68 (rows 25 to 50 of a group: 100% withheld against 49%; rows 50 to 100: 38% against 11%). `total_bytes()` is 338 MB at the default and 789 MB unlimited, for a frame of 37 MB; a 200-row group at 5 features can put at most 200 × 56 bytes = 11 KiB in a refit buffer. Peak resident memory of the default run rose by about 700 MiB over the 137 MiB before it. On the rows both runs serve, the groups refused the refit have the lower log loss (rows 100 to 200: 0.5444 against 0.5477, paired difference −0.0018 ± 0.0002; the truth's is 0.5247), so on this stream the refit is not what makes a group's fit good; that comparison belongs to the GLM area and is listed under leads.
- **How it got here:** the budget of 320 MiB was sized when a default refit was a fixed count of rows (for `huber`, 500 rows: 108 KB at one feature, about 3,100 groups). `glm`'s adaptive refit reserved the whole cap from its start, and the 2.2.0 changelog records `huber` joining it: "256 KiB a group by default, where 500 rows at one feature reserved 108 KB. The default 320 MiB therefore holds about 1,280 such groups' refits pending at once, where it held about 3,100." The budget's number was kept while the unit it is counted in more than doubled. The identification gate that turns the missing refit into later service came after the build of 2026-12-11: under that build the same 1,720 groups differ from the unlimited run, but both classes are served alike (28% withheld in rows 0 to 25, none after).
- **Since:** the budget binds at 1,280 groups in every build; the difference in service appears from the build of 2026-12-13.
- **A better answer:** charge the budget with what a buffer holds as it grows (the clock-span refit already checks memory live), or reserve the adaptive rule's first size and re-reserve at each doubling; a 5-feature group whose refit committed at 64 rows would then cost 4 KiB of budget, and the default would admit tens of thousands of such groups.
- **Checked:** run (builds of 2026-12-11, 2026-12-13 and newest)
- **The lead's note:** Also filed as [STA-04](#sta-04); counted once, here.

<a id="spd-08"></a>
#### SPD-08: across the five builds the steady rows of the main models are level; two starts are slower (SPD-05), and `glm` and `quantile` are probably 15 to 25% dearer; the noise of one five-round comparison is about 25%

- **Kind:** performance
- **Severity:** Low. A result more than a defect: stated as a finding because the comparison was asked for and its resolution is limited.
- **Where:** `bench.py`, `drive.sh`, `report.py`; tables below.
- **What happens:** the steady rows of the main models are level across the five builds. Two starts are not ([SPD-05](#spd-05)), and `glm` binomial and `quantile` at 5 features are probably 15 to 25% dearer.
- **Evidence:** rows a second, newest build (`bench.py` through `drive.sh` and the re-test scripts `ab.sh`, `ab2.sh`: one fresh process a build a round, the builds alternated, process CPU time of one `fit_predict` on one thread, the minimum over 10 to 20 rounds for the regression cases and 5 for the rest; 50,000 rows a case at 5 and 20 features, 5,000 at 100, counted from a fresh bank so the start is inside; half-life 1,000, gap cap 100, a clock of exponential steps with a gap of 500 about every 2,000 rows; every other setting the builder's default except `kalman` `coef_half_life=2000`, `lasso` three penalties, `quantile` 0.5, `expectile` 0.9):

  | model | k=5 | k=20 | k=100 | k=20, 10 targets | k=20, 1,000 groups of about 200 rows |
  |---|---:|---:|---:|---:|---:|
  | `ewridge` | 1,930,502 | 1,199,530 | 126,781 | 603,064 | 320,458 |
  | `rls` | 2,057,698 | 1,045,938 | 144,013 | 419,526 | 747,828 |
  | `kalman` | 1,573,762 | 875,365 | 20,748 | 153,079 | 113,408 |
  | `lasso` | 1,334,650 | 729,214 | 26,374 | — | — |
  | `huber` | 1,402,131 | 1,138,952 | 67,293 | 174,763 | 56,216 |
  | `quantile` | 1,102,998 | 656,202 | 60,250 | — | — |
  | `expectile` | 1,515,795 | 335,195 | 5,518 | — | — |
  | `sgd` | 2,132,196 | 1,842,028 | 584,454 | 535,143 | 945,135 |
  | `pa` | 2,265,519 | 1,833,786 | 625,234 | — | — |
  | `ftrl` | 1,933,488 | 1,726,519 | 614,402 | 379,858 | 824,304 |
  | `glm` binomial | 629,969 | 155,738 | 2,692 | — | — |
  | `ew_cov` (mean, std, corr) | 1,992,111 | 574,818 | 13,245 | — | 200,943 |

  | `ewridge` shape | k=5 | k=20 | k=100 |
  |---|---:|---:|---:|
  | half-life 1,000, clock with gaps | 1,930,502 | 1,199,530 | 126,781 |
  | the same clock without gaps | 1,769,598 | 1,250,938 | 123,821 |
  | half-life 100 | 1,293,594 | 633,000 | 39,270 |
  | 10 targets | 718,442 | 603,064 | 93,902 |
  | window 2,000, half-life inf | 309,613 | 115,031 | 5,526 |

  Other models at one shape each (newest build; 2,000 to 50,000 rows from a fresh bank, so slow starts weigh on the short cases):

  | case | rows a second | CPU ns a row |
  |---|---:|---:|
  | `holt` | 3,494,060 | 286 |
  | `holt.G1000` | 2,551,639 | 392 |
  | `ar.p5` | 683,499 | 1,463 |
  | `sarima.101` (on a white-noise target) | 29,101 | 34,363 |
  | `garch` (on a series with no ARCH effect) | 110,960 | 9,012 |
  | `seqtest` | 4,106,439 | 244 |
  | `dist_fit` | 2,352,056 | 425 |
  | `ddsketch` | 257,378 | 3,885 |
  | `tdigest` | 257,170 | 3,888 |
  | `marginal.k20` | 3,104,433 | 322 |
  | `deco.k20` | 1,610,202 | 621 |
  | `kmeans.k20` | 760,306 | 1,315 |
  | `pca.k5` | 884,971 | 1,130 |
  | `pca.k20` | 495,530 | 2,018 |
  | `pca.k100` | 117,661 | 8,499 |
  | `ew_cov.k20.mahal` | 427,179 | 2,341 |
  | `gmm.k5` | 98,888 | 10,112 |
  | `hmm.k5` | 453,968 | 2,203 |
  | `vector_ar.m5` | 793,777 | 1,260 |
  | `bocpd.k5` | 691,563 | 1,446 |
  | `htr.k20` | 673,129 | 1,486 |
  | `hst.k20` | 976,753 | 1,024 |
  | `amfr.k20` | 20,207 | 49,489 |
  | `rcf.k5` | 13,900 | 71,940 |
  | `krls.k5` | 8,085 | 123,679 |
  | `krls.k20` | 6,846 | 146,068 |
  | `glm.poisson.k20` | 163,422 | 6,119 |

  The comparison. In the first pass (five rounds, five builds, load average above 20) the newest build's minimum was more than 10% above all four older builds' in about twenty cheap cases (ratios 1.1 to 1.9) and below them in others; the same case repeated inside one build moved by as much. The flagged cases were then run again: ten alternations of the newest build against the builds of 2026-12-11 and 2026-12-13 (`ab.sh`, `ab2.sh`), and five more rounds of every case under all five builds on a quieter machine (load average 2 to 4). Pooled over all runs (10 to 20 rounds a build), what stays more than 10% above every one of the four older builds:

  | case | newest, ns a row | ratio to the four older builds | reading |
  |---|---:|---:|---|
  | `kalman.k100` (5,000 rows from a fresh bank) | 48,197 | 4.4 to 5.4 | real: the start, [SPD-05](#spd-05) |
  | `kalman.k20.G1000` | 8,818 | 4.9 to 5.3 | real: the start, [SPD-05](#spd-05) |
  | `huber.k20.G1000` | 17,788 | 5.6 to 6.5 | real: the start, [SPD-05](#spd-05) |
  | `huber.k5`, `huber.k20` with ten targets | 713, 5,722 | 1.15 to 1.36 | probably the same start cost inside a 50,000-row case; `huber.k20` steady is level |
  | `glm.logit.k5`, `glm.logit.k100` | 1,587, 371,515 | 1.13 to 1.30 | likely real (15 to 20 rounds); `glm.logit.k20` shows nothing (0.88 to 1.15) |
  | `quantile.k5` | 907 | 1.13 to 1.38 | likely real; the `quantile` instruction budget rose 8.4% and its refit's 15% since 2.2.0 |
  | `sgd.k20` with ten targets | 1,869 | 1.16 to 1.37 | unexplained; `sgd.k20` with one target is level (0.97 to 1.06) |

  Against the build of 2026-12-13 alone (the secondary cases were run under two builds only): `emit_breaks` at 20 features 1.17 and `ddsketch` 1.17 over 15 rounds, while the ten-round re-test of the same two gave 0.91 and 0.96: not confirmed. Level in every run (ratios of the newest build to the four older, quiet rounds): `ewridge` 20 features 0.84 to 0.91, `rls` 0.82 to 1.02 at 5, 20 and 100 features, `kalman` 20 features steady 0.73 to 1.06, `sgd` 20 features 0.98 to 1.06, `holt` 0.86 to 0.99, `ew_cov` 20 features 0.86 to 1.00, `lasso` 20 features 0.83 to 0.91, `pca` 0.90 to 0.98. Lower in the newest build in every run: `ftrl` at 100 features (0.67 to 0.79; its budget fell 38%), `ewridge` at half-life 100 and 20 features (0.75 to 0.90).
- **How it got here:** the instruction budgets move the same way: from the build of 2026-12-13 to the newest, 20 of 88 shared cases rose by more than 2% and 28 fell (`budget_ledger.py`; `kalman` −17%, `ewridge` at 200 features −17%, `ftrl` −38%, `bocpd` −61%; `ew_cov` with shrinkage +16%, `quantile`'s refit +14%, the poll loop +9%). The budgets agree with the two likely slowdowns in kind if not in size: `quantile` rose 8.4% and its refit 15% on 2026-12-22 (plan entry 821, the centred scale, which took the 0.9 quantile from 2.5 to 3.0 standard errors off the reference fit to 0.05 to 0.22: a cost that bought accuracy), and `glm_k20` (a Poisson case, steady rows) rose 2.3% on 2026-12-21 (plan entry 871). The `glm` adaptive refit also began to replay the one-pass fit at each try on 2026-12-19 (plan entry 815), a cost in the start that the steady case cannot show and the likely source of the rest.
- **Since:** see the table.
- **A better answer:** none for the steady rows. For timing work on this project in general: a comparison of builds needs ten or more alternations on a quiet machine before a ratio under 1.25 means anything, and a count of instructions for the start of a stream ([SPD-10](#spd-10)).
- **Checked:** run (five builds)

<a id="spd-09"></a>
#### SPD-09: the bank's fixed work around a row is larger than a cheap model's own row, and it has grown by a fifth since 2.0.0

- **Kind:** performance, accumulated decision
- **Severity:** Low. It bounds `sgd`, `pa`, `ftrl`, `holt` and the sketches at a few hundred nanoseconds a row whatever the model does.
- **Where:** `budgets.toml`: `bank_seqtest` 2,217 instructions a row against `seqtest` 408; `bank_ewridge_k5` 6,215 against `ewridge_k5` 2,619.
- **What happens:** reading the row from its columns, the clock and its gates, the readiness fields and the output struct cost about 1,800 to 3,600 instructions a row before the model runs: 1.4 times `ewridge`'s own row at 5 features and 4.4 times `seqtest`'s.
- **Evidence:** `yardstick.py` (newest build, CPU time, minimum of 5): the cheapest spec measured, `seqtest` on one column, costs 244 to 378 ns a row across the runs; `sgd` at 20 features costs 558 ns with `standardize=False` and 729 at the defaults, where scikit-learn's `SGDRegressor.partial_fit` over the same frame (learning only, no per-row output) costs 96 ns; at 100 features 1,222 and 1,479 against 288. From `budget_ledger.py`: `bank_ewridge_k5` rose from 5,201,744 at 2.0.0 to 6,214,994 (+19.5%), `bank_seqtest_groups` from 9,608,553 to 12,323,620 (+28%), through seven to nine argued raises each.
- **How it got here:** each raise bought a rule (the gate that withholds output without holding learning back, Kish's size for the default `min_weight`, the clock's shadow under an embargo). The sum is the "few hundred nanoseconds" floor under every model.
- **A better answer:** nothing urgent. A release note could state the floor, and the budget file could carry one line that sums a case's raises since the last major release beside its budget, so the sum is read with each new raise.
- **Checked:** run (newest), read (`budgets.toml` at five revisions)
- **The lead's note:** Counted under [HOT-01](#hot-01): the same defect, met here from another side.

<a id="spd-10"></a>
#### SPD-10: the documents quote costs that the code no longer has, and the budgets do not look where the costs above are

- **Kind:** accumulated decision
- **Severity:** Low. Misleads planning, not results.
- **Where:** `docs/DIAGNOSTICS.md:218-234` (measured 2026-10-09 and 2026-10-24); `docs/PERFORMANCE.md` ("Rows a second for each model": 22 of the 66 models, one long group, `min_weight` set to the feature count, a clock without gaps; the growth table's cells measured on a debug build, most on 2026-11-05); `budgets.toml` (cases at 5 and 20 features after 2,000 warm rows).
- **What happens:** the diagnostics table gives `emit_breaks` 4,567 ns at 20 features (measured here: 23,000 to 28,000 added to the plain row), `emit_specification` 1,898 (measured: 1,800 to 2,300 added), `emit_error_inflation` 334 (measured: 500 to 1,000 added), and omits `emit_white`, `emit_arch_lm` and `evidence`. The growth table declares `ewridge.window` O(1) in the window, which holds, and is silent on its k³ row and k² × rows memory ([SPD-02](#spd-02)). No budget or scaling cell covers: a model's first 2,000 rows ([SPD-05](#spd-05), [SPD-06](#spd-06)), `ewridge` under a window or `half_life = inf`, `glm` or `expectile` past 20 features, a diagnostic past 5 features, a panel of short groups. The earlier finding PERF-05 said this of four paths; it now holds of these as well.
- **A better answer:** five new instruction cases would have caught every cost in this file: `kalman`, `ewridge` and `glm` over rows 0 to 400 of a fresh group at 20 features; `ewridge` with a 1,000-row window at 50 features; `glm` at 100 features; `emit_breaks` at 20 features; `emit_white` at 20 features past its start.
- **Checked:** read, and run for the three diagnostics named

### Earlier findings rechecked (SPD)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| PERF-01 | stands | read, run | `DEFAULT_SOLVE_SHARE` is still `ln 2 / 50` (`crates/rheon-core/src/lib.rs:1519`). At half-life 100 a default row costs 1.5 times the row at half-life 1,000 at 5 features (773 against 518 ns), 1.9 times at 20 (1,580 against 834) and 3.2 times at 100 (25,465 against 7,888), newest build (`bench.py`, cases `ewridge.k*.hl100`). At half-life 1,000 the solve's share is small: 841 against 811 ns at 20 features and 8,091 against 7,176 at 100 with `solve_every=1e9` (`scale.py`). |
| PERF-02 | not settled | read (commit list), run | The commits to `gaps.rs` since the last review are about Kish's size and the windowed count (plan entries 753, 778, 802); the per-target path was not re-read line by line. Ten targets cost 2.7 times one target at 5 features, 2.0 at 20 and 1.4 at 100, newest build (`bench.py`, cases `ewridge.k*.m10`), level with the older builds within the noise. |
| PERF-03 | stands | read | `self.acc.learn(z, y, lam, weight, gaps)` is still called on every row (`crates/rheon-core/src/ewridge.rs:5614`); the held steps are still named only in `ewcov.rs`, `ewcov/held.rs` and `robust.rs`. |
| PERF-04 | fixed in part, as before | read | `ewridge.rs:5152` and `:5462` and `stream.rs:4814` still call `decay.factor(d_clock)` directly; the four-slot cache is in the same modules as at the last review. A clock with gaps against one without: 518 against 565 ns at 5 features, 834 against 799 at 20, 7,888 against 8,076 at 100: no difference outside the noise, as at the last review. |
| PERF-05 | stands, wider | read | See [SPD-10](#spd-10). Twelve instruction cases were added since 2.2.0; none is one of the paths named. |
| PERF-06 | not rechecked | — | Needs a many-core Windows host; `pool.rs` has no change since the last review. |
| CEN-04 | stands | read, run | `solve_every_default` returns 0 under an infinite half-life (`crates/rheon-polars/src/spec.rs:3604-3609`); plan entry 723 is open. Measured cost under [SPD-02](#spd-02). |

### Checked and found sound (SPD)

- `ewridge`, `rls`, `kalman`, `huber`, `quantile` and `lasso` in steady state grow as k^1.1 to k^1.4 between 20 and 100 features, at or under the rank-one update's k² (`scale.py`); none of them pays a solve a row at a finite half-life.
- `sgd` and `ftrl` grow as k^0.6 to k^0.7 (`scale.py`): linear in k over a fixed floor.
- Against a plain numpy loop of the same recursion (decayed Gram by BLAS `dsyr`, a Cholesky solve every 50 rows; `yardstick.py`, newest build, minimum of 5): `ewridge` is 6.2 times faster at 5 features, 5.7 at 20 and 2.4 at 100; `rls` against a Sherman-Morrison loop 12.5, 7.7 and 3.8.
- Ten targets on shared features cost 2.0 times one target at 20 features (1,658 against 834 ns a row), in line with the performance document's 2.05, and 1.4 times at 100 (`bench.py`, newest build).
- State per group at 20 features is 2.5 to 3.8 times the floats the recursion needs for `ewridge` (6.5 KB), `rls` (5.4 KB), `kalman` (6.5 KB), `lasso`, `sgd`; 5 to 7 times for `ew_cov`, `ftrl`, `huber` and `quantile` after their refit; `glm` and `expectile` fall to 3.9 KB (1.8 times) once the refit has run; `holt` 312 bytes, `seqtest` 249 (`mem.py`, build of 2026-12-13). `ewridge`'s state at 100 features is 102.5 KB, 2.4 times the Gram's triangle and the vectors (42.8 KB).
- `garch` on the canonical GARCH(1,1) stream settles at 555 bytes and 715 ns a row, and `sarima(1,0,1)` on the AR(1) stream at 927 bytes and 730 to 840 ns a row (`garch_mem.py`, newest build).
- Feeding 1,000 groups one after another or interleaved costs the same within noise (`bench.py`, `ewridge.k20.G1000` against `G1000sorted`): no per-row work grows with the groups behind a row.
- The cheap diagnostics are cheap: `emit_sigma`, `emit_zscore`, `emit_metrics`, `conformal`, `emit_calibration`, `emit_drift`, `emit_autocorr`, `resid_quantiles` and `emit_se_coef` each stay within the run-to-run spread (about 0.4 µs) at 5 and 20 features, and all of the first six together add about 0.2 µs (`diag.py`, three builds).
- `ew_cov` emitting every covariance at 100 features costs 85 µs a row, 16 ns for each of the 5,150 numbers written; with means only it is 4.7 µs (`scale.py`): the output, not the recursion.

### Leads not confirmed (SPD)

- The 2.2.0 release build was not available while these runs were made, so nothing here is timed on the release itself; the five other builds bracket it (2026-12-13 before, 2026-12-23 after).
- In the `glm` panel run the groups refused a refit predict slightly better than those granted one (paired log-loss difference −0.0018 ± 0.0002 over rows 100 to 200, newest build; −0.0005 ± 0.0001 under the build of 2026-12-11). One stream, one seed; several seeds and a Poisson target would settle whether the default refit helps at 5 features.
- `garch` on a series with no ARCH effect (independent normal draws) serves nothing in 50,000 rows, holds the full 262 KB cap from about row 8,000 and costs 3 to 31 µs a row while it retries (`garch_mem.py`, newest build); on the GARCH(1,1) stream it serves from about row 4,000. A panel will contain such series. Whether withholding for ever is the intended answer belongs to the volatility area.
- Peak resident memory of the 3,000-group `glm` run grew by about 700 MiB where `total_bytes()` reports 323 to 338 MiB. One run, with the output frame and the allocator's arenas inside the figure; a heap profile would say whether `total_bytes()` under-counts reserved buffers.
- `huber` at 100 features holds and refits its first rows in one block that costs 39 to 75 ms of CPU (`early.py`); the row on which it falls moved between the builds. Not followed.
- Which commit made `kalman`'s start slow ([SPD-05](#spd-05)) was not isolated: no build between 2026-12-13 and 2026-12-23 was at hand.

<a id="area-hot"></a>
## Hot paths: the path a row takes, read for waste (HOT)

### Coverage (HOT)

Read at `bf97942`: `crates/rheon-polars/src/stream.rs` (`process_chunk_with_prior`, `check_steps`,
`check_clock`, `schedule`, and about half of `run_instance`'s row loop, lines 3522 to 4830),
`bank/fit.rs` (`fit_predict_on_pool`, lines 287 to 1160), `bank.rs` (`process`, lines 965 to
1294), `stream/run_parts.rs` (the plan buffer), `stream/chunk_out.rs` (`run_rows`), `rows.rs`
(`FeatureRows`), `summary.rs` (`feed_rows_over`), `pool.rs` (`gram_share`), and in the core
`ewridge.rs` (`step_row_into`, `settle_readiness`), `ewridge/unread.rs`, `ewridge/inflation.rs`,
`gaps.rs` (`Cross::learn`, `Acc::learn_per_row`, `Grams::update_with`), `clock.rs`
(`Decay::factor`), `budgets.toml` and its `[[raised]]` records at every release tag. Not read
line by line: `stream/any_model.rs`, `stream/drain.rs`, `arrow.rs`, `rls.rs`, `kalman.rs`,
`solve.rs`, `ewcov.rs`, `window.rs`; for those the evidence is the instruction profile, not a
reading.

Run: instruction counts under Valgrind's Callgrind of the built Python extension (one thread,
a 2,000-row warm call, then a counted block of 20,000 rows, the group cases from a fresh bank;
the counts are deterministic and do not depend on the machine's load), under the newest build and, case for case, the build of
2026-12-13; and process CPU time on one thread (minimum of three to five repeats) under the
same two builds. The timings were taken under other load, so they are given as ratios within
one process or one alternated pair, and the instruction counts carry the argument. Scripts: `cg_multi.py` with `cgm.sh` (one process, one Callgrind dump a case), `cg_case.py`,
`cgsum.py`, `cgtree.py`, `cgcalls.py`, `cgm_index.py`, `t_yard.py`, `t_young.py`,
`t_young_out.py`, `t_chunk.py`, `hb.py`. The builds are the `dev-wheel` profile
(release numerics, no link-time optimisation), so absolute counts sit a few percent above what
a released wheel would give; the repository's own budgets, counted on its release benchmark
harness, are quoted beside them.

Not covered: the 2.2.0 build and the three oldest builds (no run); the Rust benchmarks and the
crate's own Callgrind harness (not run); cache-miss behaviour of the wide
kernels (the cache simulation was not run); the parallel paths (every run here is one thread);
the query (`LazyFrame`) and command-line surfaces.

### How this area got here (HOT)

The per-row path is one function, `run_instance` (`crates/rheon-polars/src/stream.rs:3522`,
about 2,000 lines), that every one of the 66 models' rows passes through, around a model step
that for `ewridge` is itself about 280 lines of guards before and after one call to the
accumulator (`crates/rheon-core/src/ewridge.rs:5427`). Both grew by accretion. Each item added
to them is recorded, and most were added to make an output right: a guard against a state the
data can reach (a weight that underflows, a mean taken from a row the decay has all but
forgotten, a step that is not a number), a readiness gate and the notice that explains it, the
residual spread that reads a prediction a gate withholds, a condition estimate at every solve,
the reason a row was withheld. The repository records what each cost. `budgets.toml` holds an
instruction budget for about a hundred cases and, under a rule the owner set on 2026-10-11
("budgets only tighten", stated as a guard against slipping by 5% repeatedly), a `[[raised]]`
record for every increase, with its reason. Read from the file at each release tag, in
instructions a row:

| case | 1.0.0 (10-12) | 1.6.0 (11-18) | 2.0.0 (11-20) | 2.1.0 (12-04) | 2.2.0 (12-17) | `bf97942` |
|---|---|---|---|---|---|---|
| `ewridge_k5` (the model's step alone) | 2,963 | 2,119 | 2,119 | 2,388 | 2,619 | 2,619 |
| `bank_ewridge_k5` (a row through the bank) | 5,754 | 5,202 | 5,202 | 5,515 | 6,215 | 6,215 |
| `holt` (the step alone) | (577 at 1.3.0) | 535 | 535 | 670 | 716 | 716 |
| `bank_seqtest` (the bank around the cheapest model) | 2,020 | 2,032 | 2,032 | 2,253 | 2,262 | 2,217 |
| `[[raised]]` records in the file | 2 | 25 | 25 | 163 | 230 | 249 |

So the rule did what it was written for (no increase is silent, and between 1.0.0 and 1.6.0
tightenings took `ewridge`'s step down by 28%), and it did not stop the sum: since 2.0.0, five
weeks, the step of `ewridge` at five features has gained 24%, a row through the bank 19%, and
`holt`'s step 34%, in recorded steps of under 1% to 18% that each carry a reason. 192 of the 249 records are
raises of instruction budgets, on 76 cases. The reasons, read for the three cases above, are
almost all corrections that followed a review (a test a row for a weight whose square
underflows; a branch in each mean's step for a history the decay forgot; the step reading its
own withheld reason; `holt`'s forecasts at horizons "even with none asked for"), and several end
with the words that a recovery "is left for the profiling pass".

Beside the additions sit the recoveries, and they have a cost of their own in complexity: a
64-byte aligned dummy on the stack so that the frames below `run_instance` keep their place in a
cache line on one architecture (`stream/stack_line.rs`), thread-local pools for the row plans,
the feature rows and the solve scratch, a stack copy of `[1, x]` up to a fixed width, kernels
monomorphised by size, a proof of some eighty lines that a warm-up solve nobody reads may be
skipped (`ewridge/unread.rs`), a read of the noise gate skipped where nothing can see it. Each
recovers between half a percent and a few percent of a row and is justified by a count.

What the sum does now is the subject of the findings below. In short: no single line is hot.
The arithmetic of the method is a small part of a row at ordinary widths (the Gram update is 9%
of an `ewridge` row at five features and 21% at twenty), the rest is a broad plateau of
per-row bookkeeping that every model pays, and three ordinary shapes multiply the cost again:
groups that are young, calls that carry one row a group, and a hard window. None of this moves
an output. The per-row path itself is allocation-free in steady state for `ewridge`, `rls`,
`kalman` and `holt` (counted), the plan and feature buffers are bounded to the cache by the run
size, and the noise gate is constant time a row; those earlier worries are retired below.

### Findings (HOT)

<a id="hot-01"></a>
#### HOT-01: The bank's bookkeeping is three to five times the step of a cheap model, and the Gram update is 9% of an `ewridge` row at five features; the cheapest model runs at about a twenty-fourth of Polars' own exponentially weighted mean

- **Kind:** performance; accumulated decision
- **Severity:** Medium. A cost several times what the method needs, on every row of every
  model, at the defaults; no output is affected.
- **Where:** `crates/rheon-polars/src/stream.rs:3522` (`run_instance`, the row loop from
  `:3744`), `:1888` (`schedule`), `:2394` (the data summary's feed), `:4023` and `:4814` (two
  of the row's `exp2` calls); `crates/rheon-polars/src/summary.rs:575`;
  `crates/rheon-core/src/ewridge.rs:5427` (`step_row_into`); every spec at its defaults.
- **What happens:** before and after the model's step, each row is scheduled into a 128-byte
  plan (also when the clock is the row count and there is no weight, session or embargo to
  decide anything), fed to an always-on per-group data summary (Welford's mean and variance,
  minimum and maximum of every feature, target and weight, with one division a row; there is
  no switch), walked through several dozen flags in `run_instance` that are tested whether or not
  the spec uses the feature behind them, read twice for the noise gate and its deflator, and
  copied twice on the way out (the run's buffer, then the chunk's arrays). Three to four `exp2`
  calls a row form the same decay factor and the settled fraction. The model's step then spends
  most of its own instructions the same way: for `ewridge` at five features 559 instructions of
  `step_row_into`'s own code and 671 in the rest of `Acc::learn` (the cross-moments, the means
  and their guards) around a Gram update of 513.
- **Evidence:** `cg_multi.py` under Callgrind (newest build; one thread; a 20,000-row block
  after 2,000 warm rows; one group; half-life 1000; defaults), read with `cgsum.py`.
  Instructions a row inside `Bank::fit_predict_on_pool`:

  | part | `seqtest` | `holt` | `ewridge` k=2 | `ewridge` k=5 | `ewridge` k=20 |
  |---|---|---|---|---|---|
  | whole row | 1,945 | 2,847 | 4,843 | 5,489 | 8,970 |
  | `schedule` (the row plan) | 493 | 493 | 518 | 533 | 569 |
  | data summary | 176 | 176 | 278 | 423 | 854 |
  | `run_instance`'s own code | 572 | 940 | 847 | 847 | 847 |
  | noise gate and spread deflator reads | 0 | 0 | 455 | 455 | 455 |
  | the model's step, all of it | 299 | 694 | 2,123 | 2,576 | 5,496 |
  | of which the Gram's rank-one update | | | 356 | 513 | 1,892 |
  | of which solves (one in 20 rows) | | | 227 | 383 | 1,487 |
  | rest (output copies, feature rows, call overhead) | 405 | 544 | 622 | 655 | 749 |

  The Gram update, the one part whose work the method fixes, is 7%, 9% and 21% of the row at
  2, 5 and 20 features. For `holt` the bank is 76% of the row and the step 24%; for `seqtest`
  85% and 15%. The repository's own budgets say the same on its release harness: 6,215
  instructions for a bank row of `ewridge` at five features, 2,217 around `seqtest`.
  In time (`t_yard.py`, newest build, CPU on one thread, minimum of five, all in one process under
  other load, so read the ratios): Polars' `ewm_mean` over 400,000 rows 11.8 ns a row;
  `seqtest` 281 (24 times); `holt`, a level and a trend, 399 (34 times); `ewridge` with one
  feature 707 (60 times); with 2, 5, 20 and 50 features 766, 747, 1,229 and 2,797. The first
  five features are free and the first twenty cost 60% more, which is the plateau seen from
  outside. `exp2` is called 3 times a row for `ewridge` and 4 for `holt` (126 and 168
  instructions), for a factor that is constant on a row clock.
- **How it got here:** see the table of budgets by release above: the step of `ewridge` at five
  features is 24% heavier than at 2.0.0 and a bank row 19%, through recorded raises that each
  bought a correction. The plan grew from 56 to 128 bytes when the exact stamps joined it (plan
  entry 250's note in `stream/chunk_out.rs:871`); the data summary is plan entry 35; the ungated
  spread's second read is plan entry 278; the spread deflator's read came with the bound noise
  gate (the changelog's own entry puts the pair at 14 to 18 ns a row). Each
  was measured alone against a row that already carried the others, so each read as a few
  percent.
- **Since:** the build of 2026-12-13 shows the same split, case for case: 5,744 instructions a
  row for `ewridge` at five features (newest 5,489), 9,202 at twenty (8,970), 2,911 for `holt`
  (2,847); 4 `exp2` calls a row for `ewridge` where the newest build makes 3.
- **A better answer:** the gain is not in another round of single-percent recoveries but in not
  running the general loop for the common spec. A spec with no embargo, label clock, prior,
  session, weight column or diagnostics, on a row clock or a plain clock column, needs none of
  the plan's fields but the step and the stamp, none of `run_instance`'s branches but the gates,
  and can be served by a second, short loop chosen once a run (the long one stays as the
  reference, and a test holds the two to the same bits). On the counts above that removes most
  of `schedule` (about 450 of its 500), and a large part of `run_instance`'s 850 to 940. Three
  smaller, bit-identical steps: accumulate the data summary a column at a time over the run's
  rows (each column's sums are still taken in row order, so no bit moves) or let a spec switch
  it off; form the decay factor once a row and hand it to the model, the spread and the checks,
  with a one-slot memo for a repeated step; write a run's outputs straight into the chunk's
  arrays when the group is the only one. Read off the table (an estimate, not a measurement of a changed build), these are a quarter
  of an `ewridge` row at five features and two fifths of a `holt` row.
- **Checked:** run (newest build and the build of 2026-12-13); the budgets read at each tag.
- **The lead's note:** Also filed as [SPD-09](#spd-09); counted once, here.

<a id="hot-02"></a>
#### HOT-02: A group's first two hundred rows cost two to three times a settled group's rows, because the default schedule solves on most of them and one solve of a 6 by 6 system takes 7,700 instructions

- **Kind:** performance; accumulated decision
- **Severity:** Medium. Several times the cost the method needs on a realistic shape (a panel
  of many short groups: sessions, days, trips), at the defaults; outputs are not affected.
- **Where:** `crates/rheon-core/src/ewridge.rs:5657` (the weight-share test) with
  `crates/rheon-core/src/lib.rs:1519` (`DEFAULT_SOLVE_SHARE = ln 2 / 50`);
  `ewridge.rs:2057` (`solve_in`), `:2956` (`solve_standard_combo`), `:3092` (`run_solve`);
  `crates/rheon-core/src/solve.rs:73` (`factorize_into`), `:1290` (`solve_in_place`), `:2338`
  (`inverse_is_finite_in`); `ewridge/inflation.rs:43` (the gate's read of a solve's shares).
- **What happens:** a solve is due when the weight learned since the last reaches 1.39% of the
  weight held. A young group holds little, so every row is due until it holds 72 rows' worth,
  every second row until 144, and so on: 107 solves in a group's first 200 rows at twenty
  features (counted), against 10 in 200 rows of a settled group at half-life 1000. That part is
  the schedule doing what it was designed to do (a constant staleness of the fit). The cost
  comes from what one solve is. At five features it is a 6 by 6 system, about a hundred
  multiply-adds, and it takes 7,743 instructions: 1,006 in the general factorisation, 1,676 in
  the general triangular solves, 277 in the condition test, 740 to test that the inverse is
  finite, and about 2,390 of bookkeeping in `solve_in` and `solve_standard_combo` themselves.
  At twenty features one solve is 30,100 instructions. On top, while the noise gate cannot be
  settled by its bound, its read takes a solve's shares, a second O(k^3) pass: 24,700
  instructions on 11% of a young group's rows at twenty features.
- **Evidence:** `cg_multi.py` under Callgrind, newest build, 100 groups of 200 rows of default
  `ewridge` with twenty features in one call: 27,074 instructions a row against 8,970 for one
  long group (3.0 times); solves 16,014 of them (0.535 solves a row at 29,900 each: a solve on
  every due row from the 21st on, so the rows below the first floor are skipped as plan entry
  311 intends), the gate's share read 2,716. The build of 2026-12-13 counts 27,354 on the same
  shape. One solve in steady state, from
  the 988 solves of the long runs: 7,743 instructions at five features, 30,100 at twenty.
  `t_young.py` (CPU ns a row, minimum of five, under other load; the same 200,000 rows cut into
  contiguous groups, one call):

  | rows a group | k=5, newest | k=5, 2026-12-13 | k=20, newest | k=20, 2026-12-13 |
  |---|---|---|---|---|
  | 50 | 2,226 | 2,262 | 4,755 | 5,110 |
  | 200 | 1,589 | 1,711 | 3,268 | 3,686 |
  | 1,000 | 1,024 | 1,056 | 2,059 | 1,864 |
  | 5,000 | 929 | 760 | 1,208 | 1,156 |
  | 200,000 (one group) | 825 | 709 | 1,132 | 904 |

  At twenty features a row in a group of 200 costs 2.9 times a settled row and in a group of 50,
  4.2 times (1.9 and 2.7 times at five features); and of the 50-row groups' rows only 12% get a prediction at all (`t_young_out.py`:
  the first served row is the 45th at twenty features and the 15th at five; the rest are
  withheld as `above_max_error_inflation`), so most of that cost produces nulls.
- **How it got here:** the weight-share cadence is plan entry 115 (b), validated for accuracy at
  one width and one half-life; its cost by width and by age was not part of that record (the
  earlier PERF-01 raised it for short half-lives). The solves a warm-up cannot read were
  removed by plan entry 311 (approved by the owner on 2026-11-02), but only below the lowest
  floor any read uses, and plan entry 278 had by then made the residual spread read the fit on
  rows a gate withholds, so between the first solve and the gate's opening every solve counts
  as read. The condition estimate at every solve (plan entry 278, recorded as +2% to +4% of a
  step), the finite-inverse test and the readiness shares were each added to a solve that was
  assumed to be rare.
- **Since:** the build of 2026-12-13 at least (the table).
- **A better answer:** two independent steps. (1) Make a small solve cheap: for a system up to
  about 16 unknowns, factor and solve in place with fixed-size loops in the same operation order
  as the general path (so the same bits), fold the condition test and the finite test into
  that pass, and keep the per-solve bookkeeping out of line; the arithmetic is a few percent of a solve
  at five features today, so most of 7,700 instructions is recoverable, and with it most of a
  young narrow group's excess. (2) Where a solve is due on every row or every other row, the
  fit is being tracked, not refreshed: update the factor by the row (a rank-one update after
  scaling by the decay, O(k^2)) and refactorise at the settled cadence. That moves bits, so it
  goes through the owner's three-step rule for output-moving speed changes; the earlier
  PERF-01 simulated a neighbouring scheme (refinement between factorisations) at under 0.01 of
  a standard error.
- **Checked:** run (newest build and the build of 2026-12-13).
- **The lead's note:** Also filed as [SPD-06](#spd-06); counted once, here.

<a id="hot-03"></a>
#### HOT-03: One row a group a call costs 2.3 to 4.7 times the same rows in one call: about 30,000 instructions and nine allocations a (group, call) before the model's arithmetic

- **Kind:** performance; accumulated decision
- **Severity:** Medium. The outputs are identical (checked), the cost is several times higher
  on the shape a live feed has: every call carries one new row for each of many groups.
- **Where:** `crates/rheon-polars/src/bank.rs:965` (`process`: `:1062` the feature rows,
  `:1119` `run_buffers`, `:1163` `remember_last`, `:1265` `settle_readiness`);
  `crates/rheon-polars/src/bank/fit.rs:287` (`fit_predict_on_pool`, its assembly phase);
  `crates/rheon-polars/src/stream.rs:2316` (`process_chunk_with_prior`: instances built, a
  scratch lease taken and given back, each run); `crates/rheon-core/src/ewridge.rs:5410`
  (`support_coef_into`) and `:3977` (`settle_readiness`).
- **What happens:** a (spec, group) pair is a task, and a task has a fixed cost whatever its
  rows: its output buffers renewed, its instances rebuilt, its last row remembered, its rows
  transposed through the path built for long runs, its notices and totals read, its struct
  assembled. Two parts grow with the width. Without a `coef` cadence the group's last row of
  every call reports `coef` and `support_coef`, and `support_coef` forces the readiness shares
  of the last solve, an O(k^3) pass that a long call makes once a call and a row-a-call feed
  makes after every solve. And `settle_readiness` settles what is pending at each call's end.
- **Evidence:** `t_chunk.py`, newest build: 200 groups of 200 rows of default `ewridge` fed as
  one call and as 200 calls of one row a group; CPU ns a row, minimum of three, under other load;
  `pred` compared between the two feeds:

  | features | one call | one row a group a call | ratio | `pred` identical |
  |---|---|---|---|---|
  | 5 | 1,897 | 8,882 | 4.7 | yes |
  | 20 | 4,143 | 17,436 | 4.2 | yes |
  | 50 | 13,348 | 31,210 | 2.3 | yes |

  The excess is 7.0, 13.3 and 17.9 microseconds a (group, call). Counted (`cg_multi.py`, 1,000
  groups, 20 calls of one row a group from a fresh bank, five features): 30,411 instructions a
  (group, call) inside `fit_predict_on_pool`, against 5,489 for a row of a long run. Of them:
  the model's step 8,170 (5,717 of it solves, 0.70 a row at this age), `support_coef_into`
  3,169, the bank's assembly phase 2,489, `run_instance`'s own code 1,516 (847 in a long run),
  `remember_last` 1,402, `run_buffers` 1,396, the feature-row copy 885 (for five values),
  `process_chunk_with_prior`'s own code 874, `schedule` 786, the data summary 553,
  `settle_readiness` 513, building the instances 500, and 8.8 heap allocations. The
  repository's own budget for this shape is 17,866 instructions a (group, call) at a solve
  every 4 rows, and 12,324 around `seqtest`: three rows' worth for `ewridge` and five to six
  for `seqtest`, for a task of one row.
- **How it got here:** the task was designed for chunks of a hundred thousand rows, where its
  fixed cost vanishes; the budget case for 1,000 one-row groups was added at 1.3.0 (27,197,600
  instructions for 1,000 tasks) and brought to 14,662,027 by 1.6.0, then rose again to
  17,865,602 through six recorded raises. `support_coef` became a default field of every
  reported `coef` row, and the readiness shares were made lazy (plan entry 140) on the
  assumption that few rows read them; a feed of one row a call reads them every call.
- **Since:** the build of 2026-12-13 counts 30,139 instructions a (group, call) on the same
  shape, so at least since then.
- **A better answer:** a task of a few rows should not pay for the machinery of a long run.
  Concretely: write a short run's fields straight into the chunk's arrays (no run buffer, no
  absorb); keep the instances and the scratch between calls for a group that was in the last
  call; copy a run of under a tile's rows with a plain loop; and decouple `support_coef` from
  the row that reports `coef` when no cadence was asked for (emit it at the solve's own
  cadence, or only under `coef_every`), so that a feed's calls do not each force an O(k^3)
  read. For users today the documentation should say that a bank fed one row a group a call
  costs several times a batched feed, and that `coef_every` moves the cost.
- **Checked:** run (newest build; the count also under the build of 2026-12-13).

<a id="hot-04"></a>
#### HOT-04: A hard window triples the cost of an `ewridge` row: the window is settled three times a row for the same stamp, a snapshot is written every row, and three vectors are allocated

- **Kind:** performance; accumulated decision
- **Severity:** Medium for the cost (2.9 times a decayed row at five features for
  `window_size = 500`); the allocations alone are Low.
- **Where:** `crates/rheon-polars/src/stream/cuts.rs:31` (`begin_row`) through
  `AnyModel::stamp_next_on_rows`, and `stream.rs:4244`; `crates/rheon-core/src/ewridge/settle.rs:657`
  (`settle_for_step`) and `settle_at`; `crates/rheon-core/src/ewridge.rs:1991`
  (`window_weights`, called at `:4662`, `:4814`, `ewridge/inflation.rs:53` and
  `ewridge/settle.rs:222`) with `crates/rheon-core/src/gaps.rs:1351` (`let mut wj =
  Vec::new()`); `window_size=` on `ewridge`.
- **What happens:** with a window, the model is brought to each row's stamp three times: when
  the stream brings it to the row's read (`cuts::begin_row`), again when the stream hands the
  same stamp to the model before the step (`stream.rs:4244`, `stamp_next_on_rows`), and again
  in the step's own `settle_for_step`. `settle_at` (`ewridge/settle.rs:304`) runs three times a
  row, each pass testing the ring's front and refreshing the fit's view. Every row also
  offers a snapshot that is written (the default snapshot cadence). The window's weights are returned as a fresh vector by
  `window_weights`, called by the prediction, the gate and the settle, although an
  allocation-free form (`window_weights_onto`, `gaps.rs:1373`) sits beside it.
- **Evidence:** `cg_multi.py` under Callgrind, newest build, `ewridge` with five features,
  half-life 1000, `window_size = 500`, one group: 16,070 instructions a row against 5,489
  without the window. Of them `settle_at` 3,820 (3.00 calls a row: two from
  `stamp_next_on_rows`, one from `settle_for_step`), the stream's `cuts::begin_row` 3,606
  (it holds one of those calls), the gate's read 2,581 (305 without a window), the snapshot ring's
  `learn_decayed` 2,001 (one snapshot written a row, 1,028), the prediction 1,794 (200
  without), solves 2,224 (383 without). Allocator calls: 3.06 a row (2.00 from
  `Acc::window_weights`, 1.00 from the gate's read), against 0.04 a row without a window.
- **How it got here:** the cut at each read is plan entry 688, a correction (a read must not
  see rows that have left the window by its stamp); it was laid over a step that already
  settled itself (`settle_for_step`), and the gate's read was given its own. The per-row
  snapshot is the earlier TIME-01 (hard windows evict by subtraction).
- **Since:** the build of 2026-12-13 counts 16,006 instructions a row, 3.00 `settle_at` calls
  and 3.06 allocations a row on the same case, so at least since then.
- **A better answer:** settle once a row: the first settle at the row's stamp leaves a mark
  (the stamp it settled at), and the gate's and the step's see the mark and return. Use
  `window_weights_onto` with a kept buffer at the three call sites. Both are bit-identical. The
  snapshot a row is TIME-01's subject and is not reopened here.
- **Checked:** run (newest build and the build of 2026-12-13).
- **The lead's note:** Counted under [SPD-02](#spd-02): the same defect, met here from another side. This entry has the instruction counts at five features; the other has the cost and the memory at 100.

<a id="hot-05"></a>
#### HOT-05: The data summary is always on, costs 8% to 9% of a row, and cannot be switched off

- **Kind:** performance
- **Severity:** Low. A fixed tax for a report (`bank.summary()`, `bank.check()`) that many runs
  never read.
- **Where:** `crates/rheon-polars/src/stream.rs:1164` (`summary: Some(DataSummary::new(spec))`,
  unconditional), `:2394`; `crates/rheon-polars/src/summary.rs:575` (`feed_rows_over`),
  `:684` (`ACROSS_COLUMNS_FROM = 8`).
- **What happens:** every stream (every group of every spec) keeps count, nulls, mean, sum of
  squared deviations, minimum and maximum for every feature, target and weight column, updated
  row by row with one division a row. Under eight features the slow path runs.
- **Evidence:** `cg_multi.py` counts, newest build, instructions a row: 176 of 1,945 for
  `seqtest` (9%), 423 of 5,489 for `ewridge` at five features (7.7%), 854 of 8,970 at twenty
  (9.5%), 1,408 of 20,650 with ten targets; about 70 instructions a value at five features and
  40 at twenty. In state it is 48 bytes a column a group.
- **A better answer:** a spec keyword to switch it off, and accumulation a column at a time
  over each run (the same order within a column, so the same bits), at a handful of
  instructions a value.
- **Checked:** run (newest build); the unconditional construction read.

### Earlier findings rechecked (HOT)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| PERF-01 | stands | run (`cg_multi.py`, `cg_case.py`) | Newest build, twenty features: 17,489 instructions a row at half-life 100 against 8,970 at half-life 1000; solves are 9,991 of them (57%), one solve every 3 rows at 29,970 each. The build of 2026-12-13: 17,724 and 9,992. CPU time, alternated builds, minimum of three: 2,275 ns a row at half-life 100 against 1,184 at 1000 (newest), 2,483 against 1,300 (2026-12-13). [HOT-02](#hot-02) is the same mechanism on the age axis. |
| PERF-02 | stands | run (`cg_multi.py`) and read (`gaps.rs:198-233`, `:1061`) | Counted for the first time: at twenty features, ten targets cost 20,650 instructions a row against 8,970 for one, 1,298 an extra target (21,645 under the build of 2026-12-13). `Acc::learn`'s own code goes from 630 to 5,553: the ten targets' 210 cross-moments cost about 25 instructions an entry where the Gram's 231 entries cost 8 (1,892). The prediction (+147 a target), the gate (+137) and `run_instance` (+168) also grow by target. |
| PERF-03 | stands | read (`ewridge.rs:5614` still folds the whole triangle each row; the held steps are named only in `robust.rs`, `ewcov.rs`, `ewcov/held.rs`) | Not timed. |
| PERF-04 | fixed in part | run (call counts under Callgrind) | `ewridge` now makes 3 `exp2` calls a row (126 instructions) where the build of 2026-12-13 made 4; `holt` 4 where it made 5. The stream's two (`stream.rs:4023`, `:4814`) and the model's own (`ewridge.rs:5462`) remain; the memo is still not used on this path. |
| PERF-05 | stands | read (`budgets.toml`) | Twelve instruction cases were added since 2026-12-13 (102 against 90), none for a short half-life, per-row multi-target `ewridge`, young groups, a row-a-call feed or a windowed fit: the shapes of PERF-01, PERF-02 and [HOT-02](#hot-02) to [HOT-04](#hot-04) are unbudgeted. |
| PERF-06 | not rechecked | | |
| BANK-01 | stands | read (`pool.rs:117`, `bank.rs:995`: the share is still `work.len()` tasks counted alike) | Not run: every run here is one thread. |
| BANK-02 | not rechecked | | |
| BANK-03 | stands | read (`runner.rs:433`, `DEFAULT_CHUNK_SIZE = 100_000`) | |
| BANK-04 | not rechecked | | |
| BANK-05 | stands | read (`bank.rs:243`, the byte-at-a-time hash is unchanged) | Not timed. |

### Checked and found sound (HOT)

- No allocation on the per-row path in steady state: allocator calls a row, newest build, are
  0.04 for `ewridge` at five features, 0.03 for `rls` and for `kalman` at five features, 0.09
  for `ewridge` with ten targets (they belong to the solves) (`cg_multi.py`, allocator entry
  counted in the Callgrind dumps).
- The noise gate's read is constant time a row in steady state: 305 instructions at 2, 5 and
  20 features (it reads statistics the last solve left; no O(k^2) form a row).
- The row plans and the feature rows do not spill the cache on long runs: the run size counts
  the 128-byte plan and the features against a 2 MB budget (`stream/chunk_out.rs:867-890`), and
  the buffers are kept by thread up to a bound (`stream/run_parts.rs:341`, `rows.rs:547`).
- A clock column adds little: 5,676 instructions a row with an irregular float clock against
  5,489 on the row clock at five features (the clock check 120; the schedule is cheaper with a
  clock, 397 against 533).
- Chunk invariance of the output on the shape of [HOT-03](#hot-03): `pred` is identical between one call
  and 200 calls of one row a group at 5, 20 and 50 features (`t_chunk.py`).
- The transposition of feature columns to rows is cheap on long runs: 47 instructions a row at
  five features and 152 at twenty (about 8 a value).
- The skip of solves nothing reads (`ewridge/unread.rs`) works on young groups: at twenty
  features a group's first 200 rows make 107 solves, which is one on every due row from the
  21st on and none before (`cg_multi.py`, the count of `solve_fit_at` calls).

### Leads not confirmed (HOT)

- `run_instance`'s own 850 to 940 instructions a row could not be attributed further: the
  build has no line tables, so the count stops at the function. A build with debug information
  under Callgrind would say which of the flags and gates carry it.
- Whether the three `settle_at` passes of [HOT-04](#hot-04) are each needed was read from the call counts
  and the call sites, not from a trace of the stamps; on a row clock with no embargo the three
  are handed the same stamp.
- The cost of `support_coef`'s forced read at 20 and 50 features ([HOT-03](#hot-03)) was not counted
  alone; it is inside the measured excess a (group, call).
- Scaling over threads (the earlier BANK-01, the pool's use for many small tasks) was not run:
  every measurement here is one thread, taken under other load.
- Wide fits (200 features and more), where the Gram update is memory-bound and the blocked
  merge matters (the earlier PERF-03), were not profiled; the cache simulation was not run.
- `rls` at five features costs 4,422 instructions a row and `kalman` 7,046, of which the same
  2,400 or so are the bank's; their steps (1,901 and about 4,570) were not broken down.
- The 2.2.0 build and the builds of 2026-12-11 and 2026-12-12 were not run, so "since" is
  bounded at 2026-12-13.
