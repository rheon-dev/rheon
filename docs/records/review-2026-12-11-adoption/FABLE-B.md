<!-- kind: record -->
# FABLE-B (Fable, 2026-12-12): principle answers for triage B of the review of 2026-12-11

For the coordinator. Questions F1 to F12 and F14 of `TRIAGE-B.md`, and its "later" items VOL-06,
TREE-09 and TREE-11. Read: the review (`rheon/docs/review-2026-12-11`, each cited finding and
EWR-01, RUN-01, RUN-02, RUN-10, CEN-01), `TRIAGE-B.md`, the code at `rheon/main` (2e11f3983) where
a claim below says *read*, and `DESIGN-BOOST-CALIBRATION.md` for TREE-11. No repo or slot source
was edited and nothing in the repo was built.

`FABLE-A.md` and `FABLE-C.md` were written at the same time and overlap this file on `sigma`
(F2), `kalman` (F3) and the bandit (F11). I read both after drafting; F2, F3 and F11 below are
written to agree with them, and "Overlap with FABLE-A and FABLE-C" near the end lists what was
taken from each and the points that stay open (TS-01's old states, and what the grid's ranking
folds).

Each claim is marked:

- *read*: from the code or the record;
- *derived*: by argument, written out;
- *sim*: from a standalone numpy/scipy model in `fable-b-checks/` beside this file (scripts and
  their outputs). They import nothing from the repo: `rheon` does not import in the repo's `.venv`
  (it holds `polars_online` 1.6.0), so they check the arithmetic and the statistics, not the code;
- *verify*: needs a run on the built library before it is relied on.

The machine's 1-minute load was 16 when the checks ran; none of them is a timing.

## Summary

| Q | Finding | Answer | The review's fix | Release | Outputs moved | Rule 5 | Oracle for the test |
|---|---|---|---|---|---|---|---|
| F1 | STR-01, STR-02 | Rank on one scoring memory for the spec, default the geometric mean of the grid's half-lives; fold raw squared errors; `average_eta` defaults to half the score's weight in rows. `sigma` stays on each slot's own decay | Right. `W/2` confirmed as the flat optimum (W/4 to W), geometric mean confirmed against the longest | Before | `selected`, `pred__selected`, `pred__averaged` | Pin: v73 loader writes `select_half_life="own"`, `average_eta=1.0` | numpy, by hand (no library has it) |
| F2 | STR-04, RUN-02 (with EWR-01) | One out-of-sample statistic for the gate, the fold and the emitted `sigma`: fold `(resid / error_inflation)^2`, emit its root times the row's `error_inflation`. This is FABLE-A's "one sigma rule"; take the statistic it chooses for the gate. `se_coef` keeps the row scale under that statistic. The ranking of F1 folds raw errors | Right in substance. Use the O(1) form on every row, never the per-row leverage, so no switch moves `sigma` | Before, in the same change as EWR-01 | `sigma`, `zscore`, `se_coef`, drift scale, conformal bounds, in warm-up | Pin: a flag, false in files of schema 73 (the `ungated_spread` precedent); no exception | statsmodels `recursive_olsresiduals` |
| F3 | TS-01, RUN-10 | The discount form is what `coef_half_life` means; cap at the prior; a user `q` is `q D`; reverting slots take the exact OU step; ageing is a function of the clock only | Right | Before | every `kalman` under `coef_half_life`; smoother, horizons | A config pin needs nobody's word (FABLE-C's choice); I would ask the user for an exception, since the pin keeps the defect and its bookkeeping alive | numpy EW least squares, `padasip` RLS; `filterpy` for `q D` |
| F4 | TS-02 | Add `"aicc"` (Hurvich-Tsai at Kish's n; Bedrick-Tsai for VAR). `"aic"` keeps meaning AIC. Recommend `aicc` under a half-life; `bic` only for a believed low order | Right as an added value. "Recommend `bic`" is not right in general: it loses 13 to 58% on AR(5) and MA(1) | Either; it moves nothing | none (a new value) | none | statsmodels `eval_measures.aicc` |
| F5 | VOL-02 | Scale the LR by `c = max(1, (kurt - 1)/2)` and the gate's standard errors by `sqrt(c)`. Accept the power loss | Right. It holds the level down to t(3) in my ARCH(1) check | Before | later starts on heavy tails | Pin (a stored flag, one branch) if a v73 unstarted case moves | `arch` (robust against non-robust covariance); statsmodels `het_arch` |
| F6 | VOL-03 | `BV * NW/PW`, in the statistic and in the emitted `bv`. The record's objection does not apply to a weight ratio | Right | Before | `bns`, `bv` in windows and first rows | Pin (stored flag) | Huang-Tauchen by hand; `hfvol` |
| F7 | REG-01 | The prior mean of a run is the level at its birth, and `mean_precision_prior` defaults to 0.01. (b) alone moves the wall, as the review says | (c) is the answer, with a small kappa; its "4.0 restarts per 1,000" is not reproduced | Before: (c) if a worker has it in schema 74, else (b) | every default `bocpd` | Pin: v73 keeps its stored kappa and a fixed mean | `bayesian-changepoint-detection` for a fixed prior; by hand for the level form |
| F8 | REG-02 | Cap the score (it is Huber's censored increment). Threshold from the Wald exponent of the capped half-normal, 1.907 at cap 4 and delta 0.5: `threshold = (ln ARL - 1.9)/1.907`. Default cap 4, threshold 8. No half-life term | Cap right. "Needs a half-life-dependent threshold" not reproduced: the Siegmund figure was wrong because the increment is not Gaussian | Before, after BANK-04's pin | every default Page-Hinkley flag | Pin through BANK-04 | `river.drift.PageHinkley` (uncapped parity); Monte Carlo |
| F9 | REG-05 | The floor is relative to each feature's own variance in the start buffer. Spell the default `reg_covar="scale"`; a number keeps scikit-learn's absolute meaning | Right, with two changes: per-feature for tied and full too, and do not give the number a new meaning | Before | every default `gmm` | Pin: v73 loader stores the absolute 1e-6 | scikit-learn `GaussianMixture` |
| F10 | TREE-01, 04, 05 | TREE-01 as proposed. TREE-04's G-test is **not** safe here: the merit comes from Gaussian observers, not counts, and on t(3) noise it passes 7 to 12% of attempts at a 1e-4 level. Test the null on the class means instead (ANOVA from the same observers) with Hoeffding as the fallback. Gini range `1 - 1/C`. Cuts at pooled mean +- 3 sd | TREE-01 right; TREE-04's test wrong for this classifier; TREE-05 fine but not what holds the level | Before: TREE-01 with the class-means test | classifier under `merit_preprune` | none if no v73 case reaches `eps < tau`; else the user's | scipy `f_oneway`; river for river mode |
| F11 | TREE-02, TREE-10 (with CEN-01) | `alpha` in units of `sigma_hat` (pooled recursive residuals). Prior in rows of information (FABLE-A's F11), centred on the pooled mean reward. Default `alpha`: `sqrt(2 ln W)` for `linucb`, 1 for `lints`. **Keep `A^-1` as the width under decay** | TREE-02 right. TREE-10 wrong: the sandwich never widens for an arm that is not pulled, and loses to chance on a switching stream. New: the ridge on the intercept makes the policy depend on the reward's level | Before | every default bandit | Pin: v73 `alpha_scale="absolute"`, absolute ridge, zero centre | `mabwiser` LinUCB; numpy by hand |
| F12 | TREE-03 | Radius `c * sd_f`, `c = 8/max_slots`, set when the buckets are first read; children inherit as SGT's do; `radius=` stays an absolute override | Right | Before | regressor on features not of unit spread | Pin: v73 loader stores the absolute radius | river `HoeffdingTreeRegressor` with `QOSplitter(radius=...)` |
| F14 | WIN-01 | An option `center=` (a number or `"first"`), default 0. The 0.78% is a guarantee for ratio-scale data; a level needs an anchor; the operator cannot tell which it has | Mechanism right. As a default `"first"` is the user's call: it breaks the relative guarantee on skewed positive data | Doc before; option before if a worker has it | none at the default | Pin: anchor 0 | numpy `quantile(..., weights=)`; `ddsketch` at `center=0` |
| later | VOL-06 | Record Engle's targeting now; offer cDCC after | Right | After (one doc line before) | none | none | by hand (Aielli 2013); R `rmgarch` through `rpy2` if it has it |
| later | TREE-09 | Keep the splits of smallest time: the budget is a lifetime | Right | After | `amf` at its cap | fold with a later schema | river `AMFRegressor` below the cap |
| later | TREE-11 | Jeffreys' error in the vote, counted in Kish rows; one algorithm (SAMME's bound and reweighting, river's M1 in river mode). Land it before the calibrator's figures are frozen | Right | After the release, with or just after 6f4b9bb49 | core-only | none | river `AdaBoostClassifier` (M1) |

Five things the checks turned up beside the questions, each in its section:

1. **Bandit, new, High in a closed loop** (F11): `A_0 = ridge I` penalises the intercept toward a
   reward of 0. With rewards at a level of 100 noise sd, today's policy stays on the first arm it
   pulls in 400 of 400 runs (*sim*; *verify*).
2. **TREE-04's G-test fails on heavy-tailed features** (F10), and so, more slowly, does today's
   Hoeffding test: the observers are Gaussian.
3. **TREE-10's sandwich is the wrong width for a bandit** (F11): worse-arm share 0.43 against
   0.22 on a stream whose best arm swaps every 1,000 rows.
4. **REG-02's Siegmund threshold was off because the score is half-normal, not because of the
   half-life** (F8): the exponent is 1.90, not 2.75.
5. **Four of the triage's test bounds cannot hold as written**: WIN-01's "0.01 sd with the
   anchor" (0.01 to 0.02 at the median and up to 0.36 on a wandering price); VOL-03's "settled
   decay unchanged to the bit"; TREE-03's equality across units (to the bit only at powers of
   two); TREE-04's "noise false-split rate <= delta" under any heavy-tailed feature.

On rule 5 throughout: where the old behaviour is one branch, I name a pin (a value the v73 loader
writes into the schema-74 state, so the v73 fixture continues to the bit and re-saves as the v74
fixture of the same case). Only TS-01 is a case where I recommend asking the user for an
exception instead.

---

## F1. STR-01, STR-02: the grid's selection and average

**Answer.**

1. *One scoring memory.* Each slot keeps a second exponentially weighted mean, of its **raw**
   squared out-of-sample residuals, decayed at one half-life for the whole spec,
   `select_half_life` (the name the lasso path already has). Selection is the argmin of that mean
   among the slots that predict on the row (STR-03). Keep a weight beside each slot's score, as
   `resid_var` has, not one weight for the stream: a slot that becomes readable later then cannot
   stall the others.
2. *Its default: the geometric mean of the grid's finite half-lives* (all infinite: infinite).
   The grid is the user's statement of where the stream's time scale may lie. The scoring memory
   is a time scale too, so its default must scale with the clock's unit (any mean of the grid
   does) and should sit where the worst mismatch, in ratio, to any member is smallest: the centre
   on the log scale.
3. *`average_eta` defaults to half the score's weight in rows*, `eta_t = W_t / 2`, read at the
   row (so it starts small and reaches `h_s / (2 ln 2)`), with `W_t` counted in rows of the mean
   weight so a constant multiple of every weight changes nothing. A number stays an override.
4. *`sigma` stays on each slot's own decay.* It is the error scale of that slot's fit over the
   memory that fit claims; the score is a comparison between slots. Different questions,
   different memories. The score folds raw errors and `sigma` folds deflated ones (F2): a slot
   must pay for its own estimation error when it is ranked.

**Why** (*derived*). Two slots' losses on a row share the noise. Averaged over the same rows with
the same weights the noise cancels in the difference; over different memories it does not, and
the short slot's score has a relative sd of `sqrt(2/n_kish)`, several times the differences being
ranked. For the average: with forgetting, the log-likelihood of slot `i` is
`-(W / 2 sigma^2) mse_i`, so the posterior weight is `exp(-(W/2)(mse_i - mse_best)/sigma^2)`,
which is the code's form at `eta = W/2`.

**Checked** (*sim*, `grid.py`, 10 seeds of 40,000 rows, half-lives 25 to 6,400; excess squared
error over the best fixed slot in hindsight, units of 1e-4):

| rule | steady drift | best half-life alternates every 5,000 rows |
|---|---|---|
| select, each slot's own decay (today) | 153 ± 4 | +259 ± 26 |
| average, own decay, `eta = 1` (today) | 125 ± 20 | +1,394 ± 20 |
| select, common 25 (the shortest) | 122 ± 4 | -89 ± 3 |
| select, common 100 | 24 ± 2 | -135 ± 2 |
| **select, common 400 (the geometric mean)** | **2.8 ± 1.6** | **-93 ± 1** |
| select, common 6,400 (the longest) | 2.9 ± 0.6 | +8.7 ± 0.5 |
| average, common 400, `eta` = W/8, W/4, **W/2**, W, 2W | -6.7, -9.6, **-7.9**, -4.2, -1.1 | -95, -97, **-97**, -96, -95 |

The longest memory gives up the whole gain on the switching stream; the shortest pays 122 on the
steady one. `W/2` sits in a flat optimum from `W/4` to `W`, so the likelihood's value is the right
one and not merely better than 10.

**What would change it.** A stream whose best slot changes faster than the grid's centre (in the
table, common 100 beats 400 on the switching stream by 40). No default can know that; the setting
is there. A mixture over scoring memories would remove the choice and is a later project.

**Release.** Before. Today's selection is worse than fixing the best slot on the stream the
how-to recommends it for.

**Moves.** `selected_<t>`, `pred_<t>__selected` on half-life grids; `pred_<t>__averaged` on every
grid (a ridge or feature-set grid shares one decay, and the geometric mean of one half-life is
that half-life, so only `eta` changes there). State: two `f64` a slot (schema 74).

**Rule 5.** Pin. The v73 loader writes `select_half_life = "own"` (today's score) and, through
BANK-04's pin-all, `average_eta = 1.0`. `"own"` stays a supported value: it is today's code.

**Test.** Oracle by hand in numpy (an EW mean of the emitted per-slot predictions' squared errors,
its argmin, the weights above). Hold: a steady stream's selected error within its standard error
of the best fixed slot; the switching stream beats the best fixed slot; a grid of one half-life
is unchanged; `select_half_life="own"` and `average_eta=1` reproduce 2.1.0 to the bit; every
weight times 4 changes nothing; chunk invariance.

## F2. STR-04, RUN-02, with EWR-01: what `sigma` folds

**Answer.** There is one quantity, the variance of a not-yet-learned row's error over the noise,
`1 + V_t`, and three readers of it. They must read the same number:

- the noise gate serves a row when `sqrt(1 + V_t) <= sqrt 2` (EWR-01);
- the spread folds `resid^2 / (1 + V_t)`, an estimate of the noise variance from every row;
- the emitted `sigma_t = sqrt(fold) * sqrt(1 + V_t)`: the error scale of the row it is shown on.

`sqrt(1 + V_t)` is the emitted `error_inflation`, so the identity the guide already states,
`resid / error_inflation = v_t`, becomes the definition of the fold, and
`sigma / error_inflation` is the noise scale. `zscore` and the drift score are `resid / sigma_t`
as now. `se_coef = sigma * sqrt(diag M)` wants the noise scale in principle (the row scale counts
the estimation error twice), but only an unbiased deflator makes the noise scale safe to read; see
the next paragraph. Task 278's rule is kept: the fold is still ungated,
and a gate still moves no diagnostic. RUN-02 stops being a defect: `sigma` on a withheld row is
large because `V_t` is, which is the gate's own reason.

**Which `V_t`: the O(1) form, on every row.** The per-row leverage is exact in the features and
costs a triangular solve a row (31 to 115% of a row, PLAN 538 Q6). If the fold used it only when
some other switch had computed it, `sigma` would move with that switch, which is task 278's rule
broken by another door. So the fold and the gate read the O(1) statistic always, and the per-row
leverage stays its own diagnostic.

Which O(1) statistic is the gate's question, and FABLE-A answers it (its F1): candidate 2,
`1 + p/(n_kish - p - 1)` on the count of unknowns, now; the `S3` form as a later refinement,
because candidate 1 opens the gate early under heavy-tailed weights. The fold must read what the
gate reads, so I take that. Two consequences, both in the table below:

- The emitted `sigma` does not care: in a steady state the deflation and the re-inflation cancel
  whatever `V` is.
- The noise scale does. Under candidate 2 it reads 2.4% low at `(k+1)/n_kish = 0.19` (0.976
  below; FABLE-A has 31% at a half-life of 5 with 10 features), and low is the unsafe side for a
  standard error. **So under candidate 2 `se_coef` keeps reading the row scale `sigma_t`**, which
  is today's number in a settled stream. It moves to the noise scale if and when the `S3` form
  (0.991 in the same cell) or the per-row form becomes the gate's statistic.

The fold starts where the statistic is finite (its denominator positive), which is a condition
and not a row count.

**Checked** (*sim*, `sigma.py`, 300 streams; median of estimate over truth, 90th percentile in
brackets):

| case | row | raw fold (today) | per-row sandwich | `k/(n-k-1)` | `S3` form |
|---|---|---|---|---|---|
| 10 features, no decay | 100 | 1.354 (2.70) | 0.994 (1.10) | 0.987 (1.09) | 0.981 (1.09) |
| | 1,000 | 1.057 (1.26) | 0.999 (1.03) | 1.000 (1.03) | 0.999 (1.03) |
| 30 features, no decay | 100 | 2.123 (4.87) | 1.000 (1.12) | 0.994 (1.14) | 0.994 (1.14) |
| 10 features, t(3) features | 100 | 1.472 (3.17) | 1.001 (1.09) | 1.033 (1.15) | 1.027 (1.14) |
| | 300 | 1.199 (1.97) | 1.006 (1.06) | 1.017 (1.08) | 1.016 (1.08) |
| 10 features, half-life 20, settled | 1,000 | 1.087 (1.23) | 0.995 (1.12) | 0.976 (1.10) | 0.991 (1.12) |

The raw figures are close to the review's run on the library (1.41, 1.16, 1.06 at rows 100, 300,
1,000; mine 1.35, 1.15, 1.06, with the fold started one row later). The mean forms are exact for
Gaussian
features and leave 3% at row 100 on t(3) features, against 47% today. The last row is the noise
scale; the emitted `sigma` there is 1.087 under every form, which is the true error scale of a fit
with a fifth of its Kish rows spent on coefficients.

**What would change it.** A weight profile on which the `S3` form is far off (EWR-01 found 1.81
against 1.29 on a two-block profile). Then the gate needs the per-row rule there, and the fold
follows the gate.

**Release.** Before, in the same change as EWR-01: they are one statistic and one fold. If EWR-01
slips, this slips with it.

**Moves.** `sigma`, `zscore`, `se_coef`, the drift detectors' scale, conformal bounds and
`conformal_p`, during warm-up; in a settled stream `sigma` and `se_coef` are unchanged except for
rounding. Models that track no leverage keep `error_inflation = 1` and do
not move.

**Rule 5.** The stored `resid_var` changes meaning (mean of `v^2`, not of `e^2`), so a v73 state
cannot continue to the bit under the new fold. Pin, by FABLE-C's mechanism: a flag set by a
stream a spec builds and false in a file of schema 73 or before, which goes on with the raw fold
to the bit, as `ungated_spread` was added. The legacy path is one skipped division, and no
exception is needed.

**Test.** FABLE-A's sigma test is the one to write (its "When, what moves, tests"); what this
file adds is the heavy-tailed row. Oracle: statsmodels `recursive_olsresiduals` for `v_t` at no
decay and no ridge. Hold: median `sigma / error_inflation` over the true noise scale in
[0.97, 1.03] from row 100 at 3, 10, 30 features with no decay and at half-life 200, and within
[0.95, 1.08] with t(3) features; `zscore` sd in [0.95, 1.05] at rows 100, 300, 1,000; `sigma`
identical under
three gate settings (task 278); a settled stream's `sigma` unchanged to 1e-12 relative.

## F3. TS-01, RUN-10: what a coefficient half-life means

**Answer.** The review is right on all four parts.

1. `coef_half_life = h` means: the information held about a coefficient is multiplied by
   `2^(-D/h)` over `D` clock units, whatever happened in them. In covariance form,
   `P- = F P F`, `F = diag(2^(D / 2 h_i))`. That is the only rule that is multiplicative over a
   split gap, independent of when the target was seen, free of any weight scale or
   standardization, and equal to `rls` and `ewridge` at the same half-life.
2. Cap it at the prior: scale row and column `i` by `min(1, sqrt(p0_i / P_ii))`. A congruence
   keeps `P` positive definite. The exact statement is "the prior's information does not decay,
   the data's does", `P-^-1 = Lambda_0 + 2^(-D/h)(P^-1 - Lambda_0)`, which is what `bandit.rs`
   keeps; it costs a factorisation a row, and the diagonal cap is its O(k^2) stand-in. Both end at
   `p0` after a long silence, and neither touches a direction the rows excite.
3. A user's `q` is a variance per unit clock: `q D`, additive over any split.
4. Reverting slots take the exact discretisation: `phi^D` and `q (1 - phi^(2D)) / (1 - phi^2)`.

Ageing is then a function of the clock alone. A row with a null target ages `P` by its own step
like any other row, so RUN-10 needs no cap of its own, and `elapsed` and the per-covariance gap
bookkeeping can go.

**Checked** (*sim*, `kal.py`). On an irregular clock (steps of 0.2, 1, 3 and 25) the discount
filter and EW least squares agree to 4e-11 in every coefficient. Information kept across one gap
in a dense stream at half-life 50: 0.933, 0.707, 0.500 at gaps of 5, 25, 50 for the discount form
(the half-life's own figures), 0.741, 0.103, 0.028 for `q D^2`, which are the review's figures
from the library.

**What would change it.** Nothing I can think of for the half-life's meaning. For the cap: a
stream where the exact information form and the diagonal cap differ enough to matter after a long
gap in correlated features; measure it once, on the first rows after a gap of five half-lives.

**Release.** Before. A session boundary or a patchy target is ordinary use, and the docstring
promises what the code does not do. If the code slips, correct the docstring in this release.

**Moves.** Every `kalman` output under `coef_half_life` (in a settled, evenly spaced stream only
the transient from the prior), the smoother and the horizon variances (`P 2^(Delta/h)`, capped, in
place of `q (D + Delta)^2`).

**Rule 5.** Two ways, and FABLE-C's answer 8 and I differ on which.

- *A config pin* (FABLE-C): a drift-form field with a serde default that reads a file of schema 73
  or before as the old charge. It needs nobody's word and continues to the bit.
- *The user's exception* (my preference): the pin keeps the defect running in every continued
  state, and it keeps `elapsed`, the old charge and its smoother and horizon paths in the code
  for good. Every other item in this file pins one branch or one value; here the old behaviour
  is a mechanism.

Build the pin unless the user grants the exception; the new rule is the same either way.

**Test.** Oracles: numpy weighted least squares and `padasip`'s RLS with a forgetting factor (both
share no arithmetic with the filter); `filterpy` or statsmodels' `KalmanFilter` with a
time-varying state covariance for `q D`. Hold: equal to EW least squares to 1e-9 at every
spacing under a wide prior; information kept across one gap is `2^(-D/h)` for `D` from `0.1 h` to
`5 h`, on both sides of where the cap binds; one gap equals the same gap split by a zero-weight
row; a run of null targets equals the clock gap of the same length; after a silence of 50
half-lives `P` is `p0` and not past it. Add the pattern test the triage names: information kept
across a gap, held for every coefficient model against `rls`.

## F4. TS-02: the order criterion under a half-life

**Answer.** Add `"aicc"`; do not change what `"aic"` means; recommend `aicc` in the docs wherever
a half-life is set.

- *Why a new value and not a new meaning.* AIC and AICc are two named things in every library an
  oracle can come from (statsmodels has both). Redefining `"aic"` would break parity with
  `ar_select_order(ic="aic")` for no gain, and it would move outputs. A new value moves nothing.
- *The form.* Hurvich and Tsai: `n ln(rss) + 2 K n / (n - K - 1)`, `K` the regressors plus one,
  `n` Kish's, a candidate with `n - K - 1 <= 0` being no candidate. Bedrick and Tsai for
  `vector_ar`.
- *`bic`.* Under a half-life `n` is fixed, so all three are fixed penalties a parameter: 2,
  about 2.1 to 3, and `ln n`. BIC is the right one only if the truth is a low order.

**Checked** (*sim*, `aicc.py`, 4 seeds of 6,000 rows, order searched to 10; excess one-step
squared error over the noise variance):

| truth | half-life | aic | aicc | bic |
|---|---|---|---|---|
| AR(1) | 10 | 0.175 | 0.125 | 0.131 |
| AR(1) | 20 | 0.071 | 0.055 | 0.042 |
| AR(5), slowly decaying | 50 | 0.0489 | 0.0465 | 0.0604 |
| AR(5) | 200 | 0.0100 | 0.0097 | 0.0140 |
| MA(1), an AR of infinite order | 20 | 0.187 | 0.184 | 0.209 |
| MA(1) | 200 | 0.0215 | 0.0217 | 0.0340 |

The AR(1) rows are close to the review's run (0.176, 0.078 and 0.127, 0.059 there). AICc is never
more than 2% worse than AIC and up to 29% better on these truths (43% on white noise); BIC wins on
AR(1) and loses 13 to 58% where the order is not low. I also tried an FPE
built on EWR-01's out-of-sample statistic, which is the unbiased optimism under decay: it was
worse than AICc at small `n` (0.160 against 0.125), because eleven candidates compete and a
selection wants more than an unbiased penalty. So Hurvich-Tsai at Kish's `n` is the form to ship.

**Release.** Either. It is small and moves nothing, so it need not wait, and nothing is wrong at
a default (`select` has none).

**Moves / rule 5.** None.

**Test.** `statsmodels.tools.eval_measures.aicc` at unit weights for the value; Bedrick-Tsai by
hand from the paper. Hold: excess error at half-lives 10 and 20 below AIC's; at half-life 200
within its standard error of AIC's.

## F5. VOL-02: the GARCH start under heavy tails

**Answer.** Yes. Under Gaussian quasi-likelihood the score's variance is `(kappa - 1)/2` times
the information, so the LR's null law and every squared standard error carry that factor.
Dividing the LR by `c = max(1, (kappa_hat - 1)/2)` is the studentization that makes Engle's
`T R^2` robust to kurtosis; the scaled LR is that test in likelihood form. Accept the power loss
on t(5) GARCH (a start one doubling later): the unscaled test's power there was partly its false
positives. Not for `dist = "t"` or `"skewt"`.

**Checked** (*sim*, `archlr.py`, ARCH(1) against a constant variance on iid data, 4,000 series a
cell; nominal 0.001):

| innovations | rows | raw | scaled |
|---|---|---|---|
| normal | 1,024 | 0.0003 | 0.0003 |
| t(8) | 1,024 | 0.0088 | 0.0010 |
| t(5) | 1,024 | 0.0318 | 0.0010 |
| t(5) | 4,096 | 0.0330 | 0.0025 |
| t(4) | 4,096 | 0.0587 | 0.0025 |
| t(3) | 4,096 | 0.1082 | 0.0022 |

The raw rates are of the size of the review's "30 to 60 times". The scaled test holds to within
two to three times the level even where the fourth moment does not exist, because `kappa_hat` and
the LR are driven by
the same extreme rows. So the triage's test can include t(3), with a bound of three times the
stated level, not the level itself.

**What would change it.** GARCH(1,1) differs from my ARCH(1) in having an unidentified parameter
under the null; the review checked that the Gaussian case stays conservative. *Verify* the scaled
rate on the library's own start for t(3) and t(5) at 1,024 and 4,096 rows.

**Release.** Before: a stated level missed by a factor of 5 to 9 at the defaults and 40 with
`warm_rows`. The CHANGELOG line that claims the sandwich for `garch` is corrected either way.

**Moves.** Later starts on heavy-tailed series; `dcc` through the shared cut.

**Rule 5.** Only an unstarted v73 case that would start at a different row moves. If one does: a
stored flag (the scale is one division), or the user's exception.

**Test.** Start rate on iid t(3), t(5), t(8) at most three times the stated level, at the default
and at `warm_rows` 512 and 1,024; Gaussian GARCH power unchanged. Oracle: `arch`'s robust against
non-robust covariance for the factor; statsmodels `het_arch` as the robust test the scaled LR
should agree with on rejections.

## F6. VOL-03: the small-sample factor in bipower variation

**Answer.** Yes: `BV * NW / PW`, in the jump statistic and in the emitted `bv`. The record's
objection ("a factor of `n` has no meaning on a decayed window of weights") is right about `n`
and does not touch a ratio of weights: bipower variation sums one product fewer than there are
returns, so it is unbiased for the integrated variance only when it is normalised by the
products' weight. The module already does exactly that for the Lee-Mykland local variance
(`s_bv / sum(PW)`, *read*, `realized/series.rs:497`), so today the two statistics disagree about
the same sum. Emit the corrected `bv` too: a user's own `rv - bv` should be the statistic's.
Leave tri-power alone unless the triples' weight is already held (it moves `TQ/BV^2` by
`1/(W-1)^2`).

**Release.** Before: `P(Z > z_0.99)` is 0.022 at a window of 20.

**Moves.** `bns` and `bv` in windows and in the first rows of a decayed stream.

**Rule 5.** Pin by a stored flag (one multiplication), or the user's exception.

**Test.** Huang and Tauchen's statistic by hand; `hfvol` if it computes BV with the factor. Hold:
mean `Z` within ±0.02 under iid normal returns at windows 20, 78, 390. For a settled decay ask
for 1e-12 relative after 60 half-lives, not "to the bit": `NW/PW` reaches 1 only as the first
return's weight leaves the sum.

## F7. REG-01: the prior mean of a new run

**Answer.** A run's prior mean is the level at its birth, and the mean's prior weight is small.

- *The model.* Adams and MacKay's fixed prior says every segment's mean is drawn around one
  point. Set from the first rows with weight 1, that is "every level this stream will ever have
  is within a standard deviation of its first nine rows". A default that is to be free of the
  data's units has to be free of where the level has travelled as well: the prior of a new run is
  `N(level now, sigma^2 / kappa_0)`, "a break is a jump from here". It contains the fixed-centre
  model at the cost of a slightly wider prior, and the reverse is false.
- *The weight.* `kappa_0` is then the jump's prior scale in within-segment sd: 0.01 is "jumps of
  the order of ten sd". A newborn run pays about `ln(1/kappa_0)/2` nats for it, 2.3 at 0.01,
  against 8 nats a row from a 4 sd shift.
- *(b) alone*, `kappa_0 = 0.01` with the fixed centre, moves the wall to about 100 sd, as the
  review says.

**Checked** (*sim*, `bocpd.py`, 20 streams a cell, hazard 250, prior from 9 rows; a "restart" is
the most probable run length falling by more than 10 rows on a stream with no break):

| | staircase of 12 steps of 5 sd, share dated | 4 sd shift at a level 10, 30, 100, 1,000 sd from the first rows | quiet restarts per 1,000 rows | 1 sd shift found |
|---|---|---|---|---|
| fixed mean, kappa 1 (today) | 1, 1, 1, 1, 1, 0.65, 0.05, 0.20, 0.05, 0, 0, 0 | 1.00, 0.10, 0, 0 | 1.02 | 0.65 |
| fixed mean, kappa 0.01 (b) | all 1.00 | 1.00, 1.00, 1.00, 0 | 0.71 | 0.65 |
| fixed mean, kappa 1e-4 | all 1.00 | 1.00, 1.00, 1.00, 0.95 | 0.14 | 0.65 |
| mean at birth, kappa 1 | all 1.00 | 1.00 at every level | 1.05 | 0.65 |
| mean at birth, kappa 0.01 (c) | all 1.00 | 1.00 at every level | 0.68 | 0.65 |

The first row is close to the review's staircase from the library (1, 1, 1, 1, 0.95, 0.47, 0.05,
0.15, 0, ...). Two things differ from the review. A smaller
`kappa_0` gives *fewer* restarts on a quiet stream, not more, and costs no power on a 1 sd shift
within 100 rows. And the mean at birth has the same restart rate as the fixed mean at the same
`kappa_0`: I do not reproduce the review's 4.0 per 1,000 for (c). My count of a restart is not
the review's (its default reads 0.04 where mine reads 1.02), so *verify* on the library with its
own `run_mode` rule before the default is set.

**Release.** Before. If a worker can build (c) into schema 74, do that and move the default once.
It needs no stored prior mean a run if a run's statistics are kept in posterior form; as the code
stands (*read*: sums plus one global prior) it is `d` doubles a run, or one rewrite of the run's
update. If not, ship (b) now and (c) later behind a setting. A number given for `mean_prior`
keeps the published model.

**Moves.** Every `bocpd` at the default prior.

**Rule 5.** Pin: a v73 state keeps its stored `kappa_0` and a fixed mean.

**Test.** `bayesian-changepoint-detection` for the fixed-prior recursion (already the project's
oracle); the level form by hand in numpy. Hold: the staircase dated at every step; a 4 sd shift
found at levels 0 to 1,000 sd; quiet restarts not above today's; the whole stream plus a constant
gives the same `p_change` to 1e-9.

## F8. REG-02: Page-Hinkley's default

**Answer.**

1. *Cap the score*, `min(|r|/sigma, c)`. A bounded increment is the censored likelihood ratio of
   Huber's robust sequential test: the right guard against a single row is to bound what a row
   can add, not to raise the bar for all evidence.
2. *The threshold comes from the capped score's own law.* For a half-normal score capped at 4
   with `delta = 0.5`, the Wald exponent (the root of `E exp(theta X) = 1`) is 1.907 (*derived*,
   `ph.py`). A Gaussian increment of the same mean and variance gives 2.75, which is why
   Siegmund's figure of 3.6 to 4 was too low. Measured, the false-alarm rate fits
   `ARL = 6.6 exp(1.907 threshold)` at half-life 200, so `threshold = (ln ARL - 1.9) / 1.907`:
   3.8, 5.0 and 6.3 for one alarm in 1e4, 1e5 and 1e6 Gaussian rows. The constant 6.6 is from
   the run at half-life 200 and still falls slowly as the half-life grows; take it from a run
   with no decay before it is written into a docstring.
3. *No half-life term.* At a fixed threshold the rate falls at shorter half-lives (0.18, 0.55,
   0.79, 1.09 per 100,000 rows at half-lives 20, 50, 100, 200, threshold 5): the mean adapts
   faster and absorbs excursions. A fixed threshold is conservative there.
4. *Default: cap 4, `delta` 0.5, threshold 8.* The level is named against two laws, because the
   tails still matter through `sigma`.

**Checked** (*sim*, `ph_run.py`, `ph_power.py`; 1e7 rows a cell; false flags per 100,000 rows at
half-lives 20, 50, 100, 200):

| | Gaussian | t(5) | t(3) |
|---|---|---|---|
| no cap, 20 (today) | 0, 0, 0, 0 | 0.10, 0.09, 0.11, 0.11 | 6.4, 5.7, 5.3, 5.2 |
| cap 4, 5 | 0.18, 0.55, 0.79, 1.09 | 6.1, 13, 17, 19 | 19, 34, 40, 43 |
| cap 4, 6 | 0.01, 0.03, 0.11, 0.14 | 0.6, 2.4, 3.7, 4.7 | 2.8, 7.3, 9.9, 11 |
| **cap 4, 8** | **0, 0, 0, 0** | **0.02, 0.05, 0.15, 0.30** | **0.08, 0.47, 0.92, 1.23** |

Share of breaks caught (doubled sd, tripled sd, mean +2 sd) at half-lives 50, 100, 200: today
0/0/0, 0/0.32/0.01, 0.04/0.98/0.80; cap 4 and 8: 0.08/0.63/0.40, 0.32/0.96/0.95, 0.72/1.00/1.00.
These match the review's cells. So cap 4 with 8 has fewer false alarms than today on t(3) and
several times the power.

*Not reproduced:* the review's "threshold 8 still flagged 3 of 300 healthy stretches at half-life
50". I get none in 1e7 clean rows, none in 3e6 rows of residuals from an EW fit of 10 features
(`ph_model.py`), and none in 3,000 stream starts whether the fold begins at the interpolating row
or later (`ph_start.py`). *Verify* which rows flagged in `reg02_cap.py` before any half-life term
is designed. If it is real, the cause is in what the detector is fed, and F2 is the first place
to look.

**What is the user's.** The level. A target set on Gaussian rows alone is misleading: at one
alarm in 10,000 Gaussian rows (threshold 3.8), t(3) data alarms far more often: already 43 times
in 100,000 rows at threshold 5. At 8 the detector is silent on Gaussian data and alarms about once
in 100,000 rows on t(3). This is
REG-03's question (U3), and my answer to it is that one common target has to name its law.

**Release.** Before, after BANK-04's pin. Today's default is a detector that is off.

**Moves.** Every default Page-Hinkley flag, and what `drift_action` does with it.

**Rule 5.** Pin through BANK-04 (threshold 20, no cap).

**Test.** `river.drift.PageHinkley` parity for the uncapped form at explicit settings. Monte
Carlo of the definition: false flags per 100,000 rows at most 0.05 Gaussian and 2 on t(3), at
half-lives 50, 100, 200; power on the three breaks above today's in every cell.

## F9. REG-05: `gmm`'s `reg_covar`

**Answer.** The floor must be relative; the number must not quietly change its meaning.

- *The floor*: `1e-6` times each feature's own variance in the start buffer, per feature, for
  `diag`, `tied` and `full` alike (a diagonal matrix added to the covariance), and times the mean
  variance for `spherical`, whose model has one variance by definition. The review's mean of the
  diagonal for `tied` and `full` is COV-01's fault again: one feature in other units takes the
  floor away from the rest. Fixed at the start and stored.
- *The name*: keep `reg_covar`, and spell the new default `reg_covar="scale"`. A number keeps
  scikit-learn's meaning, an absolute variance. This is scikit-learn's own resolution of the same
  problem: `SVC(gamma="scale")` replaced an absolute default, and a number still means a number.
- The identifiability test keeps reading the floor; with a relative floor it says "a component's
  sd is above a thousandth of its feature's", which is free of units.

**Release.** Before: the default never starts on returns.

**Moves.** Every `gmm` at the default (the ridge changes), most on features far from unit scale.

**Rule 5.** Pin: the v73 loader stores the absolute `1e-6` as the floor vector.

**Test.** scikit-learn `GaussianMixture` on the features divided by the buffer's sd, with
`reg_covar=1e-6`, mapped back. Hold: the same assignments when each feature is multiplied by its
own power of two from 2^-14 to 2^14 (per feature, not one factor for all, which the mean-diagonal
form would also pass); a start at sd 1e-3 and 1e-4; `reg_covar=1e-6` given as a number reproduces
2.1.0.

## F10. TREE-01, TREE-04, TREE-05: the classifier's split

**Answer.**

1. **TREE-01: as proposed.** The null split competes in every attempt:
   `should = beats_null && (best - second > eps || eps < tau)`.
2. **TREE-04's G-test is not valid for this classifier, and should not ship as proposed.** The
   classifier has no count observers (*read*: no nominal path; every merit is computed from
   per-class Gaussian observers' CDFs). `2 n ln 2 * IG` is chi-square only for counts. From
   Gaussian observers its null law depends on how well the per-class sd is estimated, which
   depends on the feature's kurtosis.
3. **What to test instead: the class means.** From the same observers (weight, mean, variance a
   class), the one-way ANOVA statistic of the feature across classes,
   `sum_c n_c (mean_c - mean)^2 / s_pooled^2`, against chi-square with `C - 1` degrees of freedom
   at `delta / features` (the cuts of one feature share the statistic, so no factor for cuts),
   scaled by `n_kish / W` under weights. It is self-normalised, so it holds its level for any
   feature with a variance, and it is the classifier's mirror of what the regressor already does.
   `beats_null = ANOVA passes || best > eps`: the Hoeffding test stays as the fallback for a
   split whose signal is in the classes' spreads and not their means.
4. **Gini's range is `1 - 1/C`** under `merit_preprune`; river mode keeps 1.
5. **TREE-05**: equal steps over the pooled mean ± 3 sd, clipped to the observed range, under
   `merit_preprune`; river mode keeps min-max. It gives the feature usable cuts after an outlier.
   It does not rescue the G-test.
6. **River parity**: `merit_preprune=False` is untouched in all of the above. The Hoeffding
   difference between the best two features stays as the ranking rule in both modes.

**Checked** (*sim*, `gtest.py`, `anova.py`; one noise feature, two classes).

`G = 2 n ln 2 * (best gain)` from Gaussian observers, chance of passing a chi-square cut at
`alpha/10`:

| feature | rows | 99.9% quantile of G | pass at alpha = 1e-3 | at 1e-4 |
|---|---|---|---|---|
| normal | 400 / 3,200 | 8.2 / 8.2 | 0 / 2.5e-5 | 0 / 2.5e-5 |
| t(5) | 400 / 3,200 | 18.5 / 20.5 | 1.9e-3 / 2.4e-3 | 8e-4 / 1.1e-3 |
| t(3), min-max cuts | 400 / 3,200 | 65 / 259 | 0.045 / 0.095 | 0.027 / 0.066 |
| t(3), quantile cuts | 400 / 3,200 | 82 / 457 | 0.058 / 0.16 | 0.037 / 0.12 |

The normal row is the review's (8.2 to 9.2, under the bound 15.1): for Gaussian features the test
is conservative. On t(3) the statistic grows with the rows and passes a 1e-4 test in 7 to 12% of
attempts at 3,200 rows. Quantile cuts make it worse. Today's Hoeffding bound read as the same
statistic is 223 at 3,200 rows, below the t(3) 99.9% quantile, so on such a feature the present
test also fails, more slowly.

The class-means test on the same data, chance of passing at `alpha` = 1e-2, 1e-3, 1e-4, 1e-5:
normal 1.0e-2, 1.0e-3, 1.4e-4, 1.7e-5; t(5) 9.9e-3, 1.0e-3, 8.7e-5, 0; t(3) 9.8e-3, 9.0e-4,
7.0e-5, 5e-6; t(2.5) 8.9e-3, 8.0e-4, 7.5e-5, 7.5e-6; lognormal 9.5e-3, 8.0e-4, 6.8e-5, 5e-6; t(3)
with one row at 1,000 sd: 0. Use the F quantile, not the chi-square, at small `n` (the normal
row's 1.7e-5).

Rows to accept a real split that separates the classes' means, at `delta = 1e-7`: true gain
0.0066 bits: 2,300 by the class-means test, 3,600 by a G-test on true counts, 185,000 by
Hoeffding; 0.032 bits: 470, 750, 8,000.

**What would change it.** If splits that separate spreads and not means matter in practice, they
wait at Hoeffding's rate, as they would after TREE-01 alone. The distribution-free repair is a
test on counts: either count observers, or a confirmation step that counts the nominated cut's
branches on fresh rows and runs an exact G-test with no factor for the search. Both are designs
for after the release.

**Release.** Before: TREE-01 with the class-means test and the Gini range. TREE-01 alone is safe
and makes a 0.01-bit split wait 80,000 rows; with the class-means test it waits about 1,500. If
only one can be built, ship TREE-01 alone and not the G-test.

**Moves.** Classifier outputs under `merit_preprune` (trees stop splitting noise; real splits in
location come earlier).

**Rule 5.** No state. Check whether a v73 classifier case reaches `eps < tau` or passes the new
null test at a different row; if one does, the exception is the user's.

**Test.** scipy `f_oneway` for the statistic. Hold: no split by 20,000 rows on noise with 1, 2
and 5 features, with normal and with t(3) features; a 0.03-bit location split found by 1,000
rows; a spread-only split still found, at Hoeffding's count; both sides of `tau`; river mode to
the bit against river.

## F11. TREE-02, TREE-10, with CEN-01: the bandit's width

**Answer.** Make the policy equivariant to everything the user does not mean: the reward's unit,
the reward's level, each feature's unit. Then say what `alpha` counts.

1. *`alpha` is a number of posterior standard deviations*: score
   `mean + alpha * sigma_hat * sqrt(z' A^-1 z)`. `sigma_hat^2` is the pooled, decayed mean of the
   pulled arm's recursive residuals `e^2 / (1 + z' A^-1 z)`; the leverage is already computed for
   the width. An arm, or a `sigma_hat`, with nothing behind it is not identified and is pulled
   first: a condition, not a count.
2. *The prior in rows of information.* For the features this is FABLE-A's F11:
   `A_0 = ridge * [[1, m'], [m, m m' + diag(v)]]`, `m` and `v` the pooled running mean and
   variance of the context, which is `ridge * I` on the standardized context and so free of each
   feature's unit and level; `ridge = 1` is one row's worth. What this file adds is the reward's
   side: the prior mean of the intercept is the **pooled mean reward**, not 0. Exact and cheap:
solve against
   `d_a - m D_a e_1` and add `m` back; `D_a e_1` is in the state. The module's invariant (`A` at
   least the prior, an unlogged arm returns to the prior and not past it) is kept; the prior it
   returns to is "an average arm".
3. *Defaults.* `lints`: `alpha = 1`, which is posterior sampling. `linucb`:
   `alpha = sqrt(2 ln(1 + W))`, `W` the decayed weight over all arms: UCB1's index without decay
   and D-UCB's with it, the rate at which the Gaussian lower bound is met. A number stays a fixed
   count of standard deviations.
4. **TREE-10: keep `A^-1`.** Under decay `sigma^2 A^-1` is the posterior covariance of the
   discount model (the same model as F3), and it grows while an arm is not pulled; that growth is
   what sends the policy back to an abandoned arm. The sandwich is the sampling variance if
   nothing drifts. For an arm that is not pulled, `sqrt(W2)/W` does not change at all as its data
   age. Russac, Vernade and Cappé's radius has the sandwich *plus* drift terms; the sandwich
   alone drops the part that makes forgetting useful. Correct the header's reading of that paper
   instead.

**Checked** (*sim*, `bandit.py`, `bandit2.py`; two arms, intercept context, means 0 and 0.2 noise
sd, 20,000 rounds, 400 runs; share of pulls on the worse arm, share of runs locked on it).

| policy | reward unit 1 | unit 0.001 | unit 1,000 | level +100 sd |
|---|---|---|---|---|
| today (`alpha = 1` absolute, ridge on the intercept) | 0.164, 16% | 0.490, 100% | 0.378, 38% | **1.000, 100%** |
| `alpha = 2` in `sigma_hat`, prior centred on the pooled mean | 0.039, 3.5% | same | same | 0.010, 0% |
| `alpha = 3`, same | 0.012, 0.3% | same | same | 0.015, 0% |
| `alpha = sqrt(2 ln W)`, same | 0.018, 0% | same | same | 0.023, 0% |

The first row's first three cells are close to the review's run (0.168, 0.496, 0.453 there). The
other rows are the same at every unit, as they must be. The last cell is new: at a reward level
of 100 sd today's policy never leaves the first arm it pulls (the pulled arm's shrunk mean climbs
toward 100, the other stays at 0 with a width of at most `1/sqrt(ridge)`). On a logged stream the
same term is a bias of `level / g_a` between arms logged at different rates. *Verify* on the
library.

Under a half-life of 500 rows, worse-arm share with `A^-1` against the sandwich, at
`alpha = sqrt(2 ln W)` and at 2 (`sigma_hat` units, no penalty on the intercept):

| stream | `A^-1`, log | `A^-1`, 2 | sandwich, log | sandwich, 2 |
|---|---|---|---|---|
| means fixed | 0.154 | 0.075 | 0.027 | 0.047 |
| best arm swaps every 5,000 | 0.169 | 0.106 | 0.073 | 0.192 |
| best arm swaps every 1,000 | 0.219 | 0.201 | **0.431** | **0.492** |

The sandwich is better when nothing moves, which is when no half-life was needed, and at chance
when the arms swap faster than a few half-lives.

**What is the user's.** The size of the default `alpha` for `linucb`. The log rule has a
derivation and no lock-in (0 of 400 against 3.5% at a fixed 2, without decay). Under decay a
fixed 2 cannot lock in for good and explores less (0.075 against 0.154 above). I would ship the
log rule, one rule on both sides, and say in the docstring that under a half-life a fixed 2 is a
reasonable setting.

**Release.** Before, with CEN-01: the default is not equivariant to the reward's unit, the
reward's level or the features' units.

**Moves.** Every bandit at defaults. State: pooled `sigma_hat` sums, the pooled reward mean and
FABLE-A's `2k + 1` doubles for the context, a group (schema 74).

**Rule 5.** Pin: the v73 loader writes `alpha_scale = "absolute"`, an absolute ridge and a zero
centre.

**Test.** `mabwiser`'s LinUCB on rewards and features standardized by hand, for the mean and the
width; a numpy copy of Li et al. for the rest. Hold: the same action sequence when rewards are
multiplied by a power of two from 2^-10 to 2^10, when a constant is added to every reward, and
when each feature is multiplied by its own power of two; worse-arm share and lock-in under a
bound at every scale; under a half-life, an arm not pulled has a width that grows, and the policy
returns to the better arm within three half-lives of a swap.

## F12. TREE-03: the regressor's observer radius

**Answer.** The review is right: `radius_f = c * sd_f`, `c = 8 / max_slots` (0.25 at 32 slots,
today's value at unit spread), per feature. Three details.

- *When it is set.* When the buckets are first read, the leaf's first split attempt: nothing
  needs a radius before that, and the tree's own schedule decides it, not a new row count. The
  root holds its first rows raw until then (bounded by the schedule) or buckets them on a
  provisional grid that nests in the final one; merging into a coarser nested grid is exact.
- *Below the root* a child inherits `c` times the spread of its share of the parent's buckets,
  which is SGT's `child_radius` already. No buffer below the root.
- *A feature that has not varied* in the leaf has no radius and is not scored until it does;
  never a division by 0.

River has the same idea for SGT (`DynamicQuantizer`, radius a share of the running sd), so it is
not a departure. `radius=` as a number stays an absolute override and is what river parity uses.

**What would change it.** An outlier among the root's first rows inflates `sd_f` and coarsens the
root's grid; children re-derive theirs. If that shows on real data, read the spread from the
quartiles of the held rows instead of the sd.

**Release.** Before: a stump on unscaled features at the defaults, silently.

**Moves.** Regressor outputs on features not of unit spread; `amrules`, `arf` regressor and SGT's
root with it. State: a radius a feature a leaf (schema 74).

**Rule 5.** Pin: the v73 loader stores the absolute 0.25 as each radius.

**Test.** river `HoeffdingTreeRegressor` with `QOSplitter(radius=...)` set to the scaled value.
Hold: the same tree and the same tail error when a feature is multiplied by a power of two from
2^-14 to 2^14 (to the bit; at other factors, to a tolerance); `radius=0.25` reproduces 2.1.0.

## F14. WIN-01: the quantile sketch and location

**Answer.** Build the anchor as an option, `center=` (a number, or `"first"` for the stretch's
first value), with the default at 0; correct the docs now.

The sketch's guarantee, within 0.78% of the quantile's size, is the right guarantee for a
ratio-scale quantity (a volume, a duration, an absolute return): there zero means something and
relative error is what matters. For an interval-scale quantity (a price, a yield, an index) zero
is arbitrary and the guarantee says nothing; the useful error is in units of the spread, and
that needs an anchor inside the data. The operator cannot know which kind it was given. So
neither anchor is right as a silent default for both, and the choice belongs in the call.

**Checked** (*sim*, `qanchor.py`; error of q05, q50, q95 over a trailing 2,000 rows, median and
largest):

| series | anchor 0 | anchor `"first"` |
|---|---|---|
| price 100, sd 0.05 | 6.3 and 8.2 sd | 0.004 and 0.020 sd |
| price, random walk, step 0.01 | 2.0 and 7.9 sd | 0.010 and 0.12 sd |
| price, random walk, step 0.05 | 0.35 and 1.7 sd | 0.019 and 0.36 sd |
| returns, sd 1e-3 | 0.002 and 0.009 sd | 0.003 and 0.012 sd |
| returns, first row a 50 sd tick | 0.002 and 0.009 sd | 0.062 and 0.20 sd |
| volume, lognormal | 0.27% and 0.54% relative | 0.26% and 3.0% |
| volume, first row 50 times the median | 0.27% and 0.54% | 18% and 280% |

`"first"` repairs a level by a factor of hundreds. Its error is 0.78% of the distance from the
anchor, so it grows as a level wanders (0.36 sd above) and it is hostage to the first row. On
skewed positive data it loses the relative guarantee at the low quantiles: a value far below the
anchor is resolved to 0.78% of the anchor.

**What is the user's.** Making `"first"` the default. For: a level is the operator's documented
use and fails silently today by 2 to 8 sd. Against: the relative guarantee, the `ddsketch`
parity, every `ewm_quantile` output moving within its bound, and the last row of the table. I
would keep 0 and make the docstring say which data needs which.

**After the release**, worth a design: a notice when the sketch cannot resolve the data (the
bucket holding the answer carries most of the window's weight while its neighbours are empty),
and an anchor that follows the window.

**Release.** The doc correction before. The option before if a worker has it; it moves nothing
at its default.

**Rule 5.** One double a sketch (schema 74); the v73 loader writes anchor 0.

**Test.** numpy `quantile(..., method="inverted_cdf", weights=...)`; `ddsketch` at `center=0`.
Hold: with `center="first"`, error at most `0.0078 * |x - c|` on every read (the bound itself);
median error under 0.02 sd on a price of sd 0.05 and on a random walk; shifting every value by a
constant shifts every quantile by that constant to 1e-12 relative; `center=0` to the bit against
2.1.0; chunk invariance. Not "0.01 sd on price, index and yield series": the wandering cases
cannot hold it.

## The later items

**VOL-06, cDCC.** Aielli is right that the mean of `z z'` is not the model's long-run `Q`, and
the review is right that one-step correlations move by under 0.01. Record the choice of Engle's
targeting in the module and the model page now (one paragraph, before the release). Offer cDCC as
a setting afterwards; an online estimator carries its target naturally. Oracle by hand from the
paper, and R's `rmgarch` through `rpy2` if it offers the form.

**TREE-09, the Mondrian budget.** Right. A Mondrian tree cut at lifetime `lambda` is the tree
with every split of time above `lambda` removed, so a node budget is a lifetime, and the splits to
keep are the earliest in time, not the first to arrive. The split of largest time always has two
leaves below it, and the parent already holds their aggregated statistics, so the fold loses only
resolution. After the release: the 64 MiB cap moved the wall past 20,000 rows. Test: at a fixed
budget the partition is the same for two orders of the same rows, to a tolerance; river's
`AMFRegressor` below the cap.

**TREE-11, the boosting vote, in the light of the pool lean and the calibrator.**

- *Jeffreys' error in the vote: yes*, and it matters more with the calibrator than without. The
  calibrator fits one map from the pool to the label and lets it drift at a share `1/(t+1)`; it
  assumes the pool's character is stable. A member with one row behind it votes 27.6 nats and
  *is* the pool until it errs; under ADWIN boosting that happens at every member reset. The
  smoothed error makes the pool's input continuous through a reset. Count the half and the one in
  Kish rows of the member's own weights, `(eps_hat * n_kish + 1/2) / (n_kish + 1)`, so the vote
  does not depend on the unit of the weights.
- *One algorithm.* For two classes SAMME and M1 are the same and nothing moves. For more, take
  SAMME whole in the library's mode: the bound `1 - 1/C` and the reweighting that leaves the
  missed rows `(C-1)/C` of the weight (`lambda * tot * (C-1) / (C * wrong)` and
  `lambda * tot / (C * correct)`). Keep M1 whole (no `ln(C-1)`, bound 0.5, factor 2) as river
  parity. The calibrator cannot repair the mix: it refits the pool's scale, not the members'
  relative weights.
- *Order of work.* After the release (core-only), on top of 6f4b9bb49. Then re-run the
  calibration design's E1 table and its warm-up rows (rows 0 to 9, where the pool as built loses
  4 to 10 nats a row) before any of its figures is frozen in a fixture or a record: rows 500 to
  2,000 should not move, the first rows and the rows after a reset should improve. If the
  ensembles get a bank surface in this release, the vote lands first.

---

## What is the user's, with the figures

1. **TS-01**: a rule-5 exception for `kalman` (F3), against the config pin that keeps `q D^2`
   and its bookkeeping for continued states. The pin is what gets built if nothing is said.
2. **F2**: nothing. (The `S3` statistic, one `f64` a decay instance, is FABLE-A's later
   refinement; when it lands, `se_coef` can move to the noise scale.)
3. **F7**: the level form of the prior in this release (a medium change inside schema 74, the
   default moves once) against `kappa_0 = 0.01` now and the level form later (it moves twice).
4. **F8 and REG-03**: the Page-Hinkley level. Threshold 8: silent on Gaussian rows, about one
   alarm in 100,000 on t(3). Threshold 3.8: one in 10,000 Gaussian rows, and on t(3) more than the
   43 in 100,000 measured at threshold 5.
5. **F10**: the class-means null test in this release (0.007-bit split found in 2,300 rows)
   against TREE-01 alone (185,000 rows). Not the G-test.
6. **F11**: the default `alpha` for `linucb`: `sqrt(2 ln W)` (no lock-in in 400 runs; worse-arm
   share 0.154 under a half-life of 500) against a fixed 2 (3.5% lock-in without decay; 0.075
   under it).
7. **F14**: whether `center="first"` becomes the default of `ewm_quantile` (the table in F14).
8. **F9**: the spelling `reg_covar="scale"`.

## Overlap with FABLE-A and FABLE-C

- **`sigma` (FABLE-A F1, FABLE-C 6, F2 here).** One rule in all three: fold the deflated square,
  report it at the row's own inflation, start where the inflation is finite, no gate and no emit
  switch in it, a flag for old files. FABLE-A's text is the one to build from. My draft had
  `se_coef` on the noise scale and preferred the `S3` statistic; `sigma.out` supports FABLE-A's
  point (0.976 under candidate 2), so F2 above now gives `se_coef` the row scale under candidate
  2.
- **The grid's ranking (F1 here), one point to settle.** FABLE-A names the ranking among the
  readers of `sigma_t` and lists "selection" among what its fold moves. Under F1 here the ranking
  is a separate accumulator: raw squared errors on the spec's common memory. Raw and not
  deflated, because a slot is ranked on the loss it realised, estimation error included;
  `sigma_t^2` equals that only in a steady state and on the slot's own memory, which is STR-01's
  fault. So the one sigma rule moves the selection only under `select_half_life="own"`.
- **`kalman` (FABLE-C 8, F3 here).** The same rule: the discount for a half-life, `q D` for a
  given `q`, the exact OU step for a reverting slot, no separate cap on runs of null targets, a
  cap at the prior. One difference, on old states (pin against exception), stated in F3.
- **The bandit (FABLE-A F11, F11 here).** FABLE-A fixes the features' side of the prior and
  leaves `alpha` and the width under decay to this file. Its prior is better than the
  `diag(1, s_j^2)` form I had from the review (it is free of a feature's level too) and is taken
  above. Its test should gain the case this file found: a constant added to every reward must
  not change the pulls. With FABLE-A's prior and a zero prior mean, that test fails.
- **Page-Hinkley (F8 here) and F2.** The detector's scale is `sigma_t`. After the one sigma rule
  the score in warm-up is no longer shrunk by an inflated `sigma`, so false-alarm figures for
  the first rows of a stream should be measured after that change, not before.

## How the checks were made

`fable-b-checks/`, each a single-process numpy/scipy script with its output beside it:
`grid.py` (F1), `sigma.py` (F2), `kal.py` (F3), `aicc.py` (F4), `archlr.py` (F5), `bocpd.py`
(F7), `ph.py`, `ph_run.py`, `ph_power.py`, `ph_early.py`, `ph_model.py`, `ph_start.py` (F8),
`gtest.py`, `anova.py` (F10), `bandit.py`, `bandit2.py` (F11), `qanchor.py` (F14). Nothing was
run for F6, F9, F12, VOL-06, TREE-09 or TREE-11: those answers are *read* and *derived*.

Where a check reproduces a figure the review got from the built library (the staircase, the
kalman gap figures, the AR(1) cells, the Page-Hinkley power cells, the raw `sigma` ratios, the
bandit's three scales), the model is close enough to the code to trust its other cells in the
same table. Where it has no such anchor (the bandit's level, the class-means test, the level
form of `bocpd`, the capped score's rates by half-life), the claim is marked *verify* above.
