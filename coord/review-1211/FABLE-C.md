# FABLE-C: first-principles answers to TRIAGE-C's eleven questions

Fable, 2026-12-12, for the coordinator. Code read at `rheon/main` 2e11f3983; the review read from
`rheon/docs/review-2026-12-11` (the record, its update, runs and extension). No repo or slot
source was edited. Marks: *read* (code), *derived*, *run* (my own scratch run), *review* (the
review's figure, not repeated).

**FABLE-A.md and FABLE-B.md did not exist when this was written** (checked at the start, before the
summary and at 15:10; only FABLE-A's scratch folder `fable-a-checks/` was there). So nothing below is reconciled with them yet. The three places where they
overlap this file, and what would have to agree, are listed in "Overlap with FABLE-A and FABLE-B"
at the end.

Scratch scripts and their outputs are kept in `.claude/coord/review-1211/fable-c/` (git-ignored):
`kernel_sim.py` / `.out` (numpy, the three kernels under a declared horizon), `kernel_sim2.py` /
`.out` (the same with several features and three fallback rules), `hsp03_rows.py` /
`.out` (the built library in slot 4 at 6f4b9bb49 and in slot 1, a build of 2026-12-04 three
commits past the v2.1.0 tag's commit), `py07_coords.py`.

## Summary

| # | finding | answer | release | outputs that move | old states (rule 5) | oracle for the test | the user's |
|---|---|---|---|---|---|---|---|
| 1 | HSP-03 | The review is right, and it reaches further than it says. Weigh pairs by the **elapsed** clock, and **never empty a long-run-variance reader** at a capped gap or a session change: only a reset empties. No refusal or notice at `gap_cap < 2H`. The same clearing is in **released** code for the rows form and for `emit_calibration`'s clock kernel (*run*: 19 to 28% against 11 to 13%). | BEFORE | every HAC reader on streams with a capped gap or session change: `se_coef_hac`, `breusch_pagan`, `ramsey_reset`, `cusum*`, `break_wald`, `calibration_wald`, coverage's | clock rings of breaks, specification, sandwich: unreleased, regenerate. Released rows form and calibration ring: **rule-5 exception** (recommended) or a pin flag | numpy double sum over elapsed stamps; statsmodels `cov_hac` on the gap-free row sequence for the rows form | the exception |
| 2 | HSP-04 / FAC-01 / LIN-03 / HSP-08 | The review's cause is right. Under a declared horizon the kernel weighs every pair inside it at 1. **Sandwich: truncated at the horizon** (Hansen and Hodrick), not the trapezoid, with Bartlett's value as the floor (a coefficient's variance is the larger of the two; a Wald form reads Bartlett's meat where the truncated one is not positive definite). **Breaks factor: keep Bartlett's ratio and invert its closed form** (`f*`), which keeps the factor positive. Written `robust_se_lags` / `robust_se_span` stay Bartlett. HSP-08 becomes moot. | BEFORE for the decision and the clock forms; the released rows form with it | every field under a horizon; `se_coef_hac` up to +10% on a persistent feature | clock forms unreleased (one more lag sum, regenerate 74). Released rows form: read-time weights, state bytes unchanged: **rule-5 exception** (recommended) or a kernel pin on files of 73 and before | statsmodels `S_hac_simple(weights_func=weights_uniform)`; numpy dense quadratic forms for `f*` | **reverses the shape decided in Q11**; truncated against trapezoid; the exception |
| 3 | FAC-02 | Per-coefficient factor (`D^½ V D^½`, one channel a tested feature). Not the full sandwich middle, not one scalar. | BEFORE if its per-row cost is measured and accepted; the doc sentence BEFORE regardless | `break_wald` under a horizon | none new: the factor already restarts on load (62nd / 63rd exceptions); layout inside unreleased 74 | statsmodels OLS `cov_type="HAC"` Wald on the twin windows | bytes and per-row cost (to be measured) |
| 4 | PY-02 | Yes: fixed-b is the law of the statistic the code computes; the normal is its `b → 0` limit. Default at `lags > 0` for `diebold_mariano` and `clark_west`; `giacomini_white` and the decayed forms later. Advice `min(max(2h, ⌈1.3√n⌉), n/4 − 1)`. `harvey_correction` is refused beside it. | BEFORE (DM, CW, the docstring); GW and `half_life` AFTER | p-values at `lags > 0`; statistic unchanged; `lags = 0` to the bit | none (no state) | statsmodels `S_hac_simple` for `S`; Kiefer and Vogelsang's printed points and an in-test simulation of the limit law for the table | none |
| 5 | PY-07 | Neither as posed. **NaN for the coefficients the data do not identify, values for the ones they do.** The review's two-line fix is not the ridge path's limit and is not numpy's `lstsq` (*run*: 0.49975 against 0.0001). | BEFORE | singular systems only | none | numpy / scipy `lstsq` on the identified coefficients; row-order invariance | none (a later `min_norm` option is taste) |
| 6 | RUN-02 / STR-04 | Fold the squared **recursive** residual `e² / (1 + h)`; report the row's own scale. Not "start at the gate": task 278's rule stays. **Corrected below: `se_coef`, the drift scale and the ranking read the row scale too** (Reconciliation with FABLE-A). | BEFORE if EWR-01's quantity lands; HC0 figure in the guide BEFORE regardless | `sigma`, `zscore`, `se_coef*`, drift scale, selection, in warm-up | **a state flag, as `ungated_spread` was** (false in old files: old fold to the bit). No exception | statsmodels `RecursiveLS` (`resid_recursive`), OLS `get_prediction` | per-row leverage against the mean form, after a measured cost |
| 7 | RUN-05 | "Settled" has no meaning without decay. The notice should judge when **its own judgement is settled**: the data share's upper confidence bound below the threshold. | AFTER (with EWR-02) | warnings only | none | scipy `chi2.ppf` | none |
| 8 | RUN-10 / TS-01 | Neither `q·D` nor `q·D²` for a half-life. `coef_half_life` is a **discount**, `P⁻ = F P F`, `F = diag(2^(D/2h))`: `rls` exactly, at every spacing. An explicit `q` is a random walk, `q·D`. `gap_cap` does **not** bound a run of null targets, as it does not in `rls`. | FABLE-B's call on TS-01; the docstring promise BEFORE | every `kalman` output; slightly even at regular spacing | **pin by a config field** (`serde(default)` reads old files as the old charge, to the bit) | exponentially weighted WLS (statsmodels `WLS`) at irregular stamps; `rls` to rounding | whether `q` keeps its name with a new unit |
| 9 | BRK-02 | No floor: `sqrt(2/ν) ≤ c` is a row count at equal weights and is not a cure. PLAN 596's removal stands. A candidate that waits for nothing: feed the spread before the score starts. | AFTER; the "exactly N(0,1)" text BEFORE (BRK-04) | first scored rows, if the candidate is built | none | scipy `t`, `norm`; a size simulation on a gridded target | none |
| 10 | SSP-03 | A reset is not meant to discard: close and write on the resetting row, every kind of reset. | BEFORE (close and write); `hmm` tail AFTER | values added on reset rows; none moves | none (unreleased) | statsmodels `KalmanSmoother`, hmmlearn `predict_proba` on the prefix | none |
| 11 | PY-08 | Doc now. The exact factor later, and only at `lags = 0`. | doc BEFORE; factor AFTER | under 0.3% of the statistic | none | the definition (simulation) | none |

Five things in this file are not in the review or the triage:

1. HSP-03's defect is in released code for the rows form (*run* on two builds).
2. A flat-top or truncated window on the **clock** forms needs a second lag sum for its fallback; the review's "no state changes" holds for the rows form only (*read*).
3. Truncation at the horizon was at least as good as the trapezoid in every cell I ran: better or within Monte-Carlo error on level, less noisy in the standard error in all eight, and never more often indefinite (*run*).
4. The review's fix for PY-07 does not give the minimum-norm solution it names (*run*).
5. The proposed floor for BRK-02 is a function of the weights alone, so it is a row count.

---

## 1. HSP-03: which clock the overlap lives on, and whether a capped gap cuts it

**Answer.** The review's fix is right. Two rules, one for each clock:

- **Overlap is measured on the elapsed clock.** A target that looks ahead `H` of the clock makes two residuals share shocks when their rows are under `H` apart in the time that passed. `gap_cap` is a statement about the model's memory ("do not forget across a weekend"), and says nothing about labels. The embargo is already counted on the elapsed clock, and `horizon_span` defaults to the embargo, so the kernel and the embargo must read the same clock.
- **Memory stays on the capped clock.** The lag sums' decay (`ClockKernel::age`) keeps the step's `λ`.
- **Nothing that estimates a long-run variance is emptied at a capped gap or a session change.** Only a reset empties it.

No refusal and no notice at `gap_cap < 2H`: after the fix the two settings are unrelated, and a daily clock with `gap_cap` near a day and a horizon of weeks is an ordinary spec.

**First principles.**
- A long-run variance is the sum of the covariances of all pairs. A kernel may weigh a pair low because it believes the pair uncorrelated. Dropping a pair that does overlap reads the variance short, always in the same direction. Keeping a pair that does not overlap adds a product of mean 0: noise, no bias. So emptying is the unsafe side for every form.
- The rule being applied, "the rows behind are no longer adjacent, drop what is indexed by rows back" (task 47), is right for a lag *feature* and for an autocorrelation *at lag `l`*, where pairing misaligned rows estimates a different quantity. It was carried to Newey and West's lags (task 221 (c)) and from there to the kernel in time, and it is wrong for both.
- For the clock form the kernel reaches 0 across a gap by itself, at `g ≥ B`.
- For the rows form under `horizon_rows = h`, the target sums the next `h` *rows*, so two residuals `l` rows apart share `h − l` shocks whatever the clock did between them. A weekend changes nothing.

**New: the released rows form has the defect** (*run*, `fable-c/hsp03_rows.py`). Weekday clock stamped in days, target the sum of the next `h` rows' shocks, AR(0.9) feature, `ewridge`, `half_life=150`, `horizon_rows=h`, `emit_robust_se`, 600 streams of 2,000 rows; the slope's `se_coef_hac` over its true spread, and `|t| > 1.96`:

| `h` | `gap_cap` | se / sd | rejects at 5% |
|---|---:|---:|---:|
| 10 | 50 (no weekend capped) | 0.834 | 10.7% |
| 10 | 1.5 (every weekend capped) | 0.666 | 19.2% |
| 21 | 50 | 0.772 | 13.0% |
| 21 | 1.5 | 0.546 | 28.0% |

The build of 2026-12-04 in slot 1 gives the same numbers to the third digit, so this is in v2.1.0's code path (`Checks::clear_lags` is the same function at the tag, *read*). The script sets no `embargo`, so the absolute level is not the library's best; the comparison between the two caps is the point. By reading, `emit_calibration`'s clock kernel (released in 2.1.0) is emptied by the same call. I did not run that one.

My own Q11 answer of 2026-12-11 listed "a capped gap clearing the ring" among the tests. That line was wrong, for the reason above.

**What would change it.** A target whose look-ahead is counted on the model's own clock (trading time that skips the night). Then the declared horizon is on the capped clock. No such declaration exists today, and a clocked `embargo` cannot mean it, because the embargo releases a label after elapsed time.

**Release.** BEFORE. The clock form is the unreleased default for a clocked `embargo` and reads 17 to 37% (*review*). The released rows form reads 19 to 28% on a daily clock with capped weekends, which is ordinary use. The change is small: `Checks::clear_lags` stops clearing the sandwich's lags, the specification's HAC forms, the calibration and coverage rings and the breaks' ring; the clock forms are handed `ClockAdvance::elapsed_stamp`. The autocorrelation tests' own lags (`ljung_box`, `arch_lm`, `resid_autocorr`) and the models' lags keep the clearing: their null is whiteness in scored order, so clearing costs them power and no level.

**Outputs and states.**
- Moves `se_coef_hac`, `breusch_pagan`, `ramsey_reset`, `cusum`, `cusum_sq`, `break_wald`, `calibration_wald` and coverage's HAC, on streams with a capped gap or a session change and nowhere else.
- Breaks, specification and sandwich clock rings are unreleased: their stored stamps become elapsed stamps inside schema 74, fixtures regenerated. The triage says both that the v73 kept sets hold no clock ring and that `v73/bank_horizon_span` holds clock forms; one of the two is wrong and the worker should decode the file.
- The released rows form and the released calibration ring keep their bytes. A loaded state continues to the bit until its next capped gap or session change and differs after it. That is a **rule-5 exception**, which I recommend over a pin: a pin keeps every loaded bank on a statistic known to lose its level, and a loaded bank has no setting to change. An old calibration ring converts exactly, because the old code emptied it at every capped gap, so every entry it holds is after the last one and shares one offset between the two clocks.

**Test.** Weekday clock, `H = 21`, `gap_cap` 1.5 against 50: the rejection rates of each reader within Monte-Carlo error of each other, both forms. Both sides of a gap of exactly `B`. Oracle: for the clock form, the definition's double sum over elapsed stamps in numpy (no library computes a kernel in time on raw stamps); for the rows form, statsmodels `cov_hac` on the same rows with the clock column removed, since the fixed rows form must not see the gaps at all.

**For the user.** The exception. Nothing else here is taste.

## 2. HSP-04 / FAC-01 / LIN-03 / HSP-08: the kernel under a declared horizon (reopens Q11)

**Answer.** The review's diagnosis is right and its remedy is half right.

- **The principle.** A declared horizon is knowledge: the scores' autocovariance is positive inside it and zero from it on. An estimator that is told this should be unbiased under it. Any kernel that is positive semi-definite by construction is below 1 away from 0, so on a positive overlap it reads short by a fixed fraction that no amount of data removes. Bartlett at `2H` reads 5/6 of the lag part: the standard error at 0.913 and a 5% test at 7.4% in the limit. That is a bias the library knows in closed form, and it should not ship a statistic with a known bias and no correction.
- **The sandwich** (`se_coef_hac`, `breusch_pagan`, `ramsey_reset`, `calibration_wald`): weigh every pair inside the horizon at 1 and every pair from it on at 0. That is Hansen and Hodrick's truncated window at `h − 1` lags, or `dt < H` on the clock. Bartlett's value is kept as the floor, by what each reader needs: a coefficient's variance in `se_coef_hac` is the larger of the truncated and the Bartlett one, and a Wald form reads Bartlett's meat on a row where the truncated one is not positive definite.
- **The breaks' factor** (`cusum`, `cusum_sq`, `break_wald`): keep Bartlett's ratio, which cannot cross 0, and invert its closed form as FAC-01 proposes. The factor was rebuilt as a ratio precisely because a form that can reach 0 gave `break_wald` a pole; a flat or truncated window there gives the pole back (the review measured the flat-top at or below 0 on 0.03% of reads, against a nominal 0.27% tail).
- **A bandwidth the user writes** (`robust_se_lags`, `robust_se_span`, no horizon) stays Bartlett: there nothing is declared about where the autocovariance ends, and statsmodels' Newey-West stays its oracle.
- **HSP-08 is moot**: on a unit clock both forms weigh lags 1 to `H − 1` at 1.

The two remedies are one principle. `f*` is the method of moments for the overlap's width: it finds the width `q` at which Bartlett's expected ratio equals the one observed, and reports `q`. It is exact for an equal-weight overlap of any width up to about `1.5 M`, so it also serves a horizon declared too wide.

**Why truncation and not the review's trapezoid** (*run*, `fable-c/kernel_sim.py`; equal weights, `n` rows, a target summing the next `h` shocks, AR(`phi`) feature, OLS, 1,000 to 4,000 replications). Slope's se over its true spread; share of `|t| > 1.96` for the intercept and the slope; share of replications not positive definite; the coefficient of variation of the slope's se:

| `n`, `h`, `phi` | kernel | se / sd | level, intercept / slope | not PD | cv of se |
|---|---|---:|---:|---:|---:|
| 150, 5, 0.9 | Bartlett `2h` | 0.799 | 12.0 / 14.2 | 0 | 0.285 |
| | trapezoid to `2h` | 0.819 | 11.8 / 14.2 | 0.30% | 0.331 |
| | truncated `h − 1` | 0.877 | 8.1 / 10.8 | 0 | 0.269 |
| 300, 20, 0.9 | Bartlett | 0.765 | 14.7 / 16.2 | 0 | 0.316 |
| | trapezoid | 0.766 | 14.8 / 17.8 | 2.50% | 0.378 |
| | truncated | 0.810 | 11.3 / 14.3 | 0.07% | 0.333 |
| 600, 5, 0.9 | Bartlett | 0.898 | 7.5 / 8.7 | 0 | 0.154 |
| | trapezoid | 0.953 | 6.0 / 7.1 | 0 | 0.175 |
| | truncated | 0.970 | 5.4 / 6.3 | 0 | 0.143 |
| 4000, 10, 0.98 | Bartlett | 0.914 | 7.3 / 8.0 | 0 | 0.103 |
| | trapezoid | 0.989 | 5.6 / 5.5 | 0 | 0.113 |
| | truncated | 0.994 | 5.6 / 4.9 | 0 | 0.099 |
| 4000, 30, 0.98 | Bartlett | 0.911 | 6.8 / 7.6 | 0 | 0.140 |
| | trapezoid | 0.978 | 5.5 / 5.6 | 0 | 0.158 |
| | truncated | 0.988 | 5.4 / 5.0 | 0 | 0.136 |

Three more cells are in the output file (150, 5, 0; 600, 20, 0.98; 4000, 10, 0.5). Over all eight:
- Against the trapezoid, the truncated window's level is better or within Monte-Carlo error in every cell, its standard error is less noisy in every cell, and it is never the more often indefinite.
- Against Bartlett, its level is better in every cell but one. The exception is the slope on a feature with no memory at 30 horizon-lengths, where there is no bias to remove: Bartlett 7.6%, truncated 8.4%, trapezoid 10.1%. Its standard error is about as noisy as Bartlett's: the intercept's is less noisy in all eight cells, the slope's in five of eight (between 8% less and 12% more).
- The trapezoid is the noisiest of the three in every cell and the one that most often fails to be positive definite.
- At 15 to 30 horizon-lengths of memory the trapezoid's level is no better than Bartlett's.

The reason is one line. Under the declaration the lags from `h` to `2h` carry no covariance, so any weight on them is noise. The trapezoid spends half its reach there. This agrees with LIN-03's own run, where the truncated window had the best RMSE in three cases of four and the trapezoid was worse than Bartlett at 600 rows.

What the trapezoid buys is cover for a horizon declared too *short*. At a true overlap 1.5 times the declared one, the lag part is read at 0.75 by Bartlett, 0.89 by truncation and 0.98 by the trapezoid (*derived*). The default (`embargo`) errs wide, where both alternatives are unbiased, so I do not weigh that case heavily. It is the one real argument for the review's form, and it is the user's to weigh.

**The floor, and why it is by reader** (*run*, `fable-c/kernel_sim2.py`, one to three features). Slope's se over its true spread and its level, by rule:

| `n`, `h`, `phi`, features | truncated meat not PD | Bartlett | trapezoid, Bartlett where not PD | truncated, Bartlett where not PD | truncated, larger of the two variances |
|---|---:|---:|---:|---:|---:|
| 150, 5, 0.9, 1 | 0.0% | 0.797, 14.8% | 0.817, 14.8% | 0.874, 11.4% | 0.875, 11.4% |
| 150, 5, 0, 1 | 0.1% | 0.905, 9.2% | 0.872, 10.8% | 0.905, 9.7% | 0.938, 8.0% |
| 300, 10, 0.98, 3 | 0.0% | 0.760, 15.2% | 0.777, 15.4% | 0.839, 11.5% | 0.840, 11.5% |
| 600, 5, 0.9, 3 | 0.0% | 0.877, 9.2% | 0.928, 7.8% | 0.949, 6.7% | 0.949, 6.7% |
| 600, 10, 0.5, 3 | 0.0% | 0.918, 7.8% | 0.927, 8.1% | 0.941, 7.5% | 0.950, 7.0% |
| 4000, 10, 0.98, 3 | 0.0% | 0.918, 8.5% | 0.990, 5.8% | 1.001, 4.7% | 1.001, 4.7% |
| 4000, 10, 0, 3 | 0.0% | 0.985, 5.3% | 0.983, 5.3% | 0.983, 5.3% | 0.993, 5.2% |
| 300, 30, 0.98, 3 | 24.6% | 0.587, 28.3% | 0.585, 28.8% | 0.615, 26.5% | 0.630, 25.6% |
| 150, 30, 0.98, 3 | 88.4% | 0.420, 44.2% | 0.420, 44.2% | 0.425, 43.8% | 0.451, 41.6% |

- "The larger of the two variances" is the best or equal in every row, and it removes the one cell where truncation lost to Bartlett (the feature with no memory). The reason: under a non-negative overlap Bartlett reads short in expectation, so a truncated variance below Bartlett's is noise. It is continuous, where a switch on positive definiteness jumps. On a feature whose autocorrelation is negative it errs wide by the taper on a negative lag part, about 3% of the variance at an autocorrelation of −0.5 (*derived*).
- A coefficient's own variance is positive far more often than the whole meat is definite (1.0% against 24.6% at 300, 30, 3), so the floor must be by reader, not one switch for the row.
- The last two rows are 5 and 10 horizon-lengths of memory with three persistent features. No kernel helps there: the se reads 0.42 to 0.63 of the truth and a 5% test rejects 26 to 44%. That is the next paragraph's problem, not the kernel's.

**What neither kernel fixes.** At 15 to 30 horizon-lengths of memory no kernel reads 5% against the normal law: the best of the three reads 7 to 14%. That part is the estimate's few degrees of freedom. The breaks already read through their own `ν`; `se_coef_hac` and the Wald forms do not. The guide's "few effective blocks" sentence is right about that part and must add the kernel's part. A degrees-of-freedom field beside `se_coef_hac`, or the Wald forms read through `F` at the kernel's Kish size, is a later change and a new output.

**Corrections to the review's cost line.**
- "No state changes" holds for the rows form only, where a matrix is kept per lag and the weights are applied at the read. The clock forms fold one running lag sum at Bartlett's weights (`ClockKernel::fold`, `L ← λ² L + u v' + v u'`, *read*), so a second kernel needs a second sum, and the fallback needs both: `8 d²` more bytes for a full kernel, `8 d` for a diagonal one, and the same again for the bucket form's meat. Small, and inside unreleased schema 74.
- `f*` needs a clamp where its discriminant is negative, above `f̂ = (9M² + 4) / 12M`: read `3M / 2` there.
- On the clock, `M` is not the ring's count at the row. It must come from the factor's own decayed sums (twice the kernel's mean mass a row), and the discrete form `(q² − 1) / 3M` and the Poisson form `(q − 1)² / 3M` differ by `2(q − 1) / 3M`, a third of the correction at `q = 5`, `M = 10`. The worker should hold both an evenly spaced and a Poisson stream.

**What would change it.**
- If the user wants a matrix that is positive semi-definite on every row with no fallback, Bartlett stays and the guide states the 7.4% floor.
- If the cost of an under-declared horizon is weighed above noise, the trapezoid.
- If only the truncated window is kept, with Bartlett on its own `h` lags as the fallback, the ring and the rows form's per-lag matrices halve (HSP-06, HSP-09). That is a later performance change; it moves outputs only on fallback rows.

**Release.** BEFORE for the decision. The clock form is unreleased and is the default for a clocked `embargo`; changing its shape after release moves released numbers and needs a loader. The released rows form should change with it, so that one release carries one Moves entry. The guide's sentence is BEFORE whatever is decided.

**Outputs and states.**
- Every field under a horizon moves. `se_coef_hac` rises by up to 10% on a persistent feature and by under 1% on one with no memory. The CUSUMs fall by `sqrt(f* / f̂)`, about 8% at the declared overlap.
- Clock forms: unreleased, regenerate.
- Rows form, released (`horizon_rows`, schema 72 files): state bytes are unchanged and a re-save is byte-identical, but the values read after a load are not the old build's. That is a **rule-5 exception** (recommended: diagnostics only, no prediction moves) or a pin: the loader stamps `bartlett` on the spec of a file of schema 73 or before, beside HSP-01's pin, and such a bank continues to the bit until rebuilt. The pin costs a spec field and both paths kept. This choice is the user's.

**Test.**
- Unit clock or rows: the meat equals statsmodels `sandwich_covariance.S_hac_simple(u, nlags=h − 1, weights_func=weights_uniform)` to rounding (checked that this is the truncated window, *run*). The written-bandwidth form stays on `weights_bartlett`.
- Level: the cells above. Both sides of the floor: a stream built so a coefficient's truncated variance is below Bartlett's reads Bartlett's, one where it is above reads the truncated; the same for a Wald form on an indefinite and a definite meat.
- `f*`: the dense quadratic forms in numpy for the expected ratio at each width; identity at `f̂ ≤ 1`; the review's five overlap cells within a band of 5%.
- HSP-08: `horizon_span = H` on a unit clock equals `horizon_rows = H` to 1e-12.

**For the user (this reopens Q11).** Q11 chose Bartlett in time at `B = 2 · horizon_span`. My answer then gave positive semi-definiteness as the reason and did not weigh the taper's bias under a known overlap. The figures now:

| | Bartlett at `2H` (decided) | truncated at `H` (recommended) | trapezoid to `2H` (the review's) |
|---|---|---|---|
| se over truth, 4,000 rows, persistent feature | 0.89 to 0.91 | 0.97 to 0.99 | 0.97 to 0.99 |
| a 5% test, 4,000 rows | 6.8 to 8.0% on a persistent score (7.4% in the limit) | 4.6 to 5.6% | 5.0 to 5.9% |
| a 5% test, 30 horizon-lengths, persistent feature (intercept / slope) | 12.0 / 14.2% | 8.1 / 10.8% | 11.8 / 14.2% |
| meat not positive definite, 15 or more horizon-lengths | never | 0 to 0.12% of reads | 0 to 6% |
| the same at 5 to 10 horizon-lengths, 3 persistent features | never | 25 to 88% (Bartlett's value read) | 71 to 100% |
| horizon declared 1.5 times too short (*derived*) | 0.75 of the lag part | 0.89 | 0.98 |
| oracle on rows | statsmodels Bartlett | statsmodels uniform | a hand-written weight function |

The user's: whether to reverse the shape; which of the two unbiased forms; exception or pin for released `horizon_rows` states. The reach of the ring (`2H`) need not change for either.

## 3. FAC-02: `break_wald` under a horizon

**Answer.** The per-coefficient factor. One channel for each tested feature, its terms `x_j z` beside `z`, each with its own `(f_j, ν_j)`, and the distance formed over `D^½ V D^½`, `D = diag(f_j)`.

**First principles.**
- The variance of a coefficient under an overlap is the long-run variance of *its own score* `x_j e`. The score's autocorrelation at lag `l` is `ρ_x(l) ρ_e(l)`. For the intercept that is the residuals' factor `f`. For a feature with no memory it is 1. One scalar is right for exactly one kind of coefficient.
- The scalar makes the option do the opposite of what it says: on a white feature, declaring the horizon takes a slope test from 5% to 0.06% and a slope break of half a spread from 99.8% found to 3.4% (*review*). Features with little memory (returns, surprises) are the usual case.
- `D^½ V D^½` keeps what the factor was built for: each `f_j` is a positive ratio, so `D` is positive and the form is positive definite whenever `V` is. It is exact where the scores' long-run correlations equal their short-run ones.
- The full sandwich middle over the twin's coefficients is the better limit but is a different machine: a `k × k` HAC meat that can lose definiteness, for a difference of two fits with different memories, with cross terms. It gives up the property FAC-01 keeps. Not now.
- I checked the review's "slope's own factor 4.26" for the AR(0.9) feature under a 5-row overlap: `1 + 2 Σ 0.9^l (1 − l/5) = 4.258` (*derived*).

**What would change it.** A measured per-row cost that the user will not pay. Each channel does its own kernel sum over the ring, `O(L)` a scored row, so `k` features add `O(kL)`: at `k = 20`, `L = 40` that is of the order of the 840 to 1,050 ns `emit_breaks` costs today. It has not been measured, and no budget case covers `emit_breaks`. A cheaper form exists if needed: under the declared overlap `ρ_e(l) = 1 − l/h` is known, so `f_j = 1 + 2 Σ ρ_xj(l) (1 − l/h)` needs only the feature's own autocorrelation, and with an AR(1) reading of it one lag product a feature. That is a parametric assumption the channels do not make.

**Release.** BEFORE if the cost is measured first and accepted (unreleased factor, layout inside 74). If it cannot be measured in time, the sentence in the guide and the builder is BEFORE and is not optional: under a declared horizon `break_wald` is sized for coefficients whose scores persist across the horizon, and is conservative by up to the factor for one that does not.

**Outputs and states.** `break_wald` under a horizon. The state grows by `8 (L + 8)` bytes a tested feature, inside unreleased 74. Old states already restart the factor on load, so the new channels start empty under the same two exceptions; their text should name the channels.

**Test.** White and AR(0.9) features, `k = 1` and `2`, horizon declared: size within a band of 5% for each; a slope break of 0.5 found at least as often as the undeclared `k = 1` test finds it at equal size. Oracle: statsmodels OLS with `cov_type="HAC"` on the twin windows for each coefficient's own variance ratio. Which `ν` reads the `F`: the smallest `ν_j`, held on both sides of a feature whose `ν_j` is far below the others'.

**For the user.** The bytes (8 KB a stream at 20 features and 42 lags) and the per-row cost, once measured.

## 4. PY-02: the reference law for the HAC statistics

**Answer.** Yes to both parts.

**First principles.**
- A Bartlett variance over `L` lags of `n` rows is random and is biased down by the demeaning. The statistic's law with `b = (L + 1) / n` held fixed is Kiefer and Vogelsang's. The normal law is that law at `b → 0`, so it is less accurate at every `b > 0`. `t(n − 1)` is not the law at any `L > 0`: `n − 1` is the degrees of freedom of a variance with no lags.
- The review's verifier checked the polynomial against a simulation of the library's own statistic at seven values of `b`, within simulation error (*review*). I did not repeat it.
- Fixed-b does not remove truncation bias at a finite `L`. At `L = 2h` Bartlett still reads 5/6 of an `h`-row overlap. Only a bandwidth that grows against `h` removes it, and only fixed-b makes a wide bandwidth safe to read. So the advice and the reference go together; the verifier's table shows a wider bandwidth read against the normal is worse (10.8%, 14.7%).

**Why Bartlett here and truncation in answer 2.** Offline the sample size is known and the bandwidth can grow with it, so the taper's bias shrinks as `h / 3L` and fixed-b prices the noise exactly. Online the bandwidth is state tied to the horizon, so the bias is fixed at 1/6 forever. Same principle, different constraint.

**The parts.**
- `reference="fixed-b"`, the default where `lags > 0`. `lags = 0` keeps the normal law to the bit.
- p-values need the law, not four critical values: a small table of the limit law in `(b, |t|)`, simulated once and written as constants with its provenance.
- `clark_west`: the limit law is symmetric, so the one-sided p is half the two-sided tail.
- `giacomini_white` needs the `F`-type law for `q` restrictions, a table per `q`, and the decayed forms need `b` from the Kish count. Neither has been simulated by anyone. Both AFTER; until then their docstrings say the reading is the normal one and over-rejects.
- **`harvey_correction` is refused beside `fixed-b`.** Harvey, Leybourne and Newbold's factor is the unbiasing of the *rectangular* window at `h − 1`; the code applies it to a Bartlett statistic with `h = lags + 1` (*read*, `apply_hln_and_pvalue`). Fixed-b already carries Bartlett's bias, so stacking the two double-corrects.
- The advice `min(max(2h, ⌈1.3√n⌉), n/4 − 1)`, with the gate `n > 4 (lags + 1)` named in the null reason (RUN-07).
- The docstring's "no number of lags holds 5%" goes: 5.2 to 8.3% is reachable where it says 7.0 to 15.1%.

**What would change it.** For whole-frame calls the equal-weighted cosine estimator reads exactly through Student's t at its number of terms, which would give a closed-form p-value and scipy as oracle. It needs `n` before the pass, so it does not fit the chunked and lazy paths. A later option, not a replacement.

**Release.** BEFORE for `diebold_mariano`, `clark_west`, the advice and the docstring. A test documented at 5% that rejects 7 to 15% at the advised setting is a default clearly worse in ordinary use.

**Outputs and states.** `p_value` at `lags > 0`. The statistic does not move. No state.

**Test.** Size at `n` = 250, 500, 2,000 and `h` = 1, 5, 20, both sides of `lags = 0`. Oracles: statsmodels `S_hac_simple` for `S`; for the table, Kiefer and Vogelsang (2005)'s printed critical values read from the paper (not from memory), and an in-test numpy simulation of the limit functional at a few points within Monte-Carlo error. No Python library computes fixed-b p-values.

## 5. PY-07: `gram.solve(ridge=0)` on a singular system

**Answer.** Neither "minimum norm" nor "all NaN". Return the coefficients the data identify and NaN for the ones they do not.

**First principles.**
- At `ridge = 0` on a singular Gram the fit is unique and the coefficient vector is not: the solutions are a whole affine set. A number that is not a function of the data should not be returned. Today's output is one: 15.89 or −1.51 for the same rows in another order.
- A coefficient is identified exactly when its coordinate is zero in every null direction. Those coefficients are the same in every solution, in any coordinates and under any norm. The others are not numbers the data give.
- This is the toolkit's own convention. `coef_stats` already gives NaN for a column of no variance and reads the others "as a fit without it gives them"; `solve_subsets` gives NaN where the factorization fails; `features` refuses a column named twice because "only one of its two coefficients could be reported".
- The intercept is identified when the means are orthogonal to the null directions (yes for `x2 = x0 + x1`, no for `x2 = 100 x0 + 3`).

**The review's fix is not what it says** (*run*, `fable-c/py07_coords.py`). Dropping small eigenvalues in the equilibrated branch gives the minimum norm in *equilibrated* coordinates. With `x2 = 100 x0 + 3`:

| | `x0` | `x1` | `x2` | `x3` |
|---|---:|---:|---:|---:|
| ridge `1e-10` (the path near 0) | 0.0001 | 0.50017 | 0.00999 | 0.25329 |
| numpy `lstsq` | 0.0001 | 0.50017 | 0.00999 | 0.25329 |
| pseudo-inverse, equilibrated | 0.49975 | 0.50017 | 0.00500 | 0.25329 |

So it is neither continuous with a small ridge nor equal to numpy's `lstsq`, and the triage's test would fail on the first row it tried. The identified coefficients (`x1`, `x3`) agree in all three, which is the point.

**What would change it.** If `ridge = 0` is to mean "the limit of the ridge path", the answer is the minimum norm in the coordinates the ridge is applied in: raw without `standardize`, correlation form with it. That is a defensible contract and numpy, scipy, statsmodels and scikit-learn follow it, but it is a new convention for the toolkit, it needs the projection onto the raw null space in the equilibrated branch, and `solve_subsets` and `coef_stats` would have to follow. A later `rank_deficient="min_norm"` option is taste.

**Release.** BEFORE. Silently arbitrary coefficients on a duplicated column, about eight lines.

**Outputs and states.** Systems singular to the tolerance only. No state. The tolerance is `vif`'s, `d_max · k · eps` on the equilibrated eigenvalues: a condition, not a count.

**Test.** An exactly collinear system: the identified coefficients equal numpy and scipy `lstsq` to rounding and do not change with row order; the others are NaN; the intercept is NaN exactly when the means load on a null direction. A system just above the tolerance is unchanged to the bit. A spec at `ridge = 0` on collinear columns still reports its jittered split with its notice, and the docstring says the two differ there.

## 6. RUN-02 / STR-04: what `sigma` folds

**Answer.** Fold the squared recursive residual, `e² / (1 + h)`, from the first row the model can be read, gated or not. Report the row's own scale where a field is about the row.

**First principles.**
- `sigma` does two jobs that need two numbers. The noise scale `σ` (for `se_coef`, the drift scale, the ranking) and the predictive scale of the row shown, `σ sqrt(1 + h_t)` (for `zscore` and the interval). *This sentence gives the wrong reader list; see "Reconciliation with FABLE-A" at the end, which replaces it.* The raw fold is the average of *past* rows' predictive variances: too wide for the first, and for the second it is the past's inflation, not the row's.
- Brown, Durbin and Evans' recursive residual has variance `σ²` at every row from the first identified one, under Gaussian noise. So the fold is unbiased from the start, with nothing to wait for and no row counted.
- **"Start at the gate" is wrong twice.** It makes a gate move state, against task 278's rule, which is principled: a gate withholds output only. And it throws away rows that carry exact information. The defect is the fold's weight, not its start.
- The same division belongs in the robust meat. `se_coef_hc0` reads 1.15 to 1.21 of the truth because the meat takes the warm-up residuals at face value.

**Which inflation.** The principle is the row's own: `Var(e_t | X) = σ² (1 + h_t)` for any law of the features. The mean form, `1 + edf / (n_kish − edf − 1)`, is unbiased only on average over Gaussian features, but by the review's figures it does as well (median 0.99 to 1.00, 90th percentile 1.03 to 1.11). The per-row inflation exists (`row_error_inflation_with_prior_into`) but is computed today only where a reader asks for it (*read*). Turning it on for every stream is `O(k²)` a row a slot. That cost must be measured on the `ewridge_k5`, `k20` and `k200` cases before choosing, and the fold must not depend on an emit flag either way. Whichever is chosen must be the quantity EWR-01's gate reads: one quantity, two readers.

**What would change it.** A measured per-row cost above what the user accepts: then the mean form for the fold, and the per-row form only in `zscore`'s denominator where it is emitted.

**Release.** BEFORE if EWR-01's quantity lands before the release: the same lines, one Moves entry, one regeneration of the goldens. Moving the same outputs in two releases is the worse plan. The guide's HC0 figure is BEFORE regardless.

**Outputs and states.** `sigma`, `zscore`, `se_coef`, the robust standard errors, the drift scale, the conformal band and the selection, during warm-up, converging to today's values. Largest under a long memory: `zscore`'s spread goes from 0.71 to about 1 at row 100 with 10 features.

Old states: **a state flag, not an exception.** The precedent is in the same struct: `ungated_spread` is false in a file written before it, "which goes on folding only the residuals it reports, to the bit", and is not written while false (*read*, `stream.rs:587-597`). The same again: a flag set by a stream a spec builds, false in files of schema 73 and before, which go on with the raw fold. TRIAGE-B lists STR-04 as a possible exception; I do not think one is needed.

**Test.** Gaussian noise, `half_life=inf`, 3, 10 and 30 features: the median of `sigma` over the true noise within Monte-Carlo error of 1 at rows 100, 300 and 1,000; `zscore`'s standard deviation within error of 1; identical `sigma` under three gate settings (task 278's rule, already true). Oracles: statsmodels `RecursiveLS(...).fit().resid_recursive` for the recursive residuals, OLS `get_prediction` for the predictive variance, `cov_type="HC0"` for the meat.

## 7. RUN-05: "settled" with no decay

**Answer.** There is no such thing. The settled fraction is the share of the weight's ceiling reached, and without decay there is no ceiling. It was a stand-in for a different condition: that the quantity the notice judges is known well enough that the notice will not have to be taken back. State that condition on the judged quantity.

**The rule.** The notice judges the data share `c / (c + r)` against a threshold, which is `c < c₀` for a fixed `c₀`. The second moment `ĉ` from `ν` effective rows has a known sampling law. Fire when the upper confidence bound of the share is below the threshold: `ĉ ≤ c₀ · χ²_ν(α) / ν`, with `α` small and spent over looks at each doubling of `ν`, so the bound holds at every look. No row count: a share of 0.01 is decided within a handful of rows, a share of 0.45 needs hundreds, a share above the threshold never fires.

**What would change it.** If EWR-02 makes the unset ridge relative, the default can no longer be ridge-dominated and the notice matters only for a ridge the user wrote. It is still unreachable there under `half_life=inf`, so the fix stands, at low priority.

**Release.** AFTER, with EWR-02. Warnings only, no state. The decayed streams keep their rule: it is released and nothing about it is wrong.

**Test.** `half_life=inf`, feature spread `1e-4` against a written ridge: one warning, early. Spread 1: none in 10,000 streams (the false-notice rate is the test). Both sides of the threshold. Oracle: scipy `chi2.ppf`.

## 8. RUN-10 / TS-01: the form of the drift charge, and null targets

**Answer.** For a half-life, neither `q·D` nor `q·D²`.

**First principles.**
- A half-life is a discount. The only rule that makes `coef_half_life = h` mean `2^(−D/h)` at every spacing is `P⁻ = F P F`, `F = diag(2^(D / 2h_i))` (West and Harrison's discount form). It is `rls` at that half-life exactly, it is multiplicative so it is additive over a split gap, and it needs no "once per observation" bookkeeping.
- `q·D²` is not a process: no state evolution has increments of variance `D²` that are independent between observation intervals. That is why it is not additive over a split gap and needed the bookkeeping task 211 added. It matches `rls` to first order at one regular spacing and nowhere else: in a dense stream a gap of `D` keeps `1 / (1 + (ln 2 / h) D²)` of the information where a half-life means `2^(−D/h)` (*review*, run).
- `q·D` is a real process, a random walk in clock time. But its memory depends on how densely the target is observed (gain proportional to `sqrt(D)`, where `rls`'s is proportional to `D`), so it cannot honour a half-life either. It is the right meaning for an explicit `q`: a variance per unit of clock.
- So: `coef_half_life` is the discount; an explicit `q` is `q·D`; a reverting slot takes the Ornstein-Uhlenbeck variance over the gap, `q (1 − e^(−2θd)) / 2θ`, which is linear in a short gap where today's is quadratic.

**Null targets.** `gap_cap` should not bound the clock built up across rows without a target. It caps one step between consecutive rows, which is about the stream having been off. Rows without a target are rows: time passed and was seen. `rls` decays `2^(−D/h)` across them (0.697 across 25 at a half-life of 50 in the review's run), and after the change so does `kalman`, where it keeps 0.097 today. The lack of a cap was never the defect; the square was.

**What would change it.** TRIAGE-B's "capped at `p0`" is right in kind: a coefficient cannot be less known than before any data. Under the required `gap_cap` the discount is bounded by `2^(gap_cap / h)` a step anyway. If FABLE-B prefers West and Harrison's linear growth across a gap (`P + D · W`), the two agree to first order and differ by 1.69 against 2 at one half-life; I would take the exact discount because it has `rls` as an oracle to rounding.

**Release.** The placement of TS-01 is FABLE-B's and TRIAGE-B's (they say BEFORE). The docstring's promise that the half-life is the same "whether the target is seen on every row or one in ten" is false on an irregular clock and is BEFORE in any case.

**Outputs and states.** Every `kalman` output under `coef_half_life`, a little even at regular spacing (today's charge is within 1% of the exact one only under half a half-life). The forecast variance at a horizon and the smoother's reach move with it (SSP-05). Old states: **a config field with `serde(default)`** that reads a file of 73 or before as the old charge, so it continues to the bit; a new spec gets the discount. That is a pin, not an exception, and I prefer it here because this is a change of the model's definition, not of a diagnostic.

**Test.** `kalman(coef_half_life=h)` against `rls(half_life=h)` on the same rows at irregular stamps, to rounding, including across a gap of 0.1, 0.5 and 1 half-life and across 25 and 50 null targets. Third-party oracle: statsmodels `WLS` with weights `2^(−(T − t)/h)` on the stamps. A gap split by a zero-weight row gives the same state as the gap whole (hard rule 9).

**For the user.** Whether `q` keeps its name with a new unit (per unit of clock, where today it is per observation squared), or gets a new name and the old one is retired.

## 9. BRK-02: a floor on the spread's reliability

**Answer.** No floor. PLAN 596's removal stands.

**First principles.**
- Student's `t` at `ν` is the law of `v / s` when the spread's parts have a Gaussian density near zero. At small `ν` its far quantiles are set by how often the spread is near zero. A target on a grid puts far more mass there than any Gaussian, and no `ν` encodes that. So the failure is real and the review's account of it is right.
- `sqrt(2/ν) ≤ c` is a function of the weights alone. At equal weights it reads `ν ≥ 2/c²`: ten rows. It is the removed wait under another name, and the user's rule is that a row count is never the guard.
- It is also not a cure: the old build's first row at `ν ≥ 10` read 2.65% past 3 at half a spread a tick (*review*).
- The condition actually violated is about the data's resolution, which the library is not given and cannot learn from five rows.

**A candidate that respects the rule (not built, not measured).** Start the *spread* before the *score*. The diagnostics wait until the stream is 95% settled (*read*, `diag_ready`), so on a decayed stream the model has been running for more than four half-lives when the first row is scored, and the spread then starts from nothing. Recursive residuals are valid from the first identified row, so the spread could fold them from there while the CUSUMs still start at readiness. The first scored row would then have a `ν` of the breaks' own memory on any target, with nothing waited for. Two things to measure first: whether the pre-readiness recursive residuals bias the spread at the first scored row (they are the rows the diagnostics wait out), and what it does after a restart and under `half_life=inf`, where both start together and nothing is gained.

**What would change it.** A measurement showing coarse targets are common enough among users that the first rows' false flags matter more than nine rows of delay for everyone. That would be the user's exception to their own rule.

**Release.** AFTER. Low, and the first 5 to 20 scored rows on coarse targets only. The "exactly N(0,1) from the first row" text is BEFORE (BRK-04) and should say "for continuous noise".

**Test.** Target rounded to integers at 1 and 0.5 spreads a tick: `|z| > 3` in rows 1 to 5 within a stated band; continuous t(3) and Laplace rows unchanged. Oracle: scipy `t` and `norm` for the transform.

## 10. SSP-03: a reset and the smoother's open observations

**Answer.** A reset is not meant to discard them. Close every open observation and write it on the resetting row.

**First principles.**
- Observation `n`'s value is defined as the smoother over the rows learned before the clock reached `p(n) + Δ`. A reset ends the prefix: no later row will ever be learned by that model. So each open observation's value given everything that model will see is final at the reset.
- A reset discards the model, which is about the rows to come. The smoothed fields are about rows already learned.
- It is the rule `hmm` already applies at a break, and the read `smoothed_tail` gives at the end of a stream. The values have less look-ahead than `Δ`, and the stamps say so (`smoothed_for` against the row's).
- It holds for every kind of reset: a session reset, a step back, a drift reset. After a drift reset the old model's smoothed values are as valid as the filtered ones it already wrote.
- Out-of-sample holds: the values use only rows before the resetting row.

**What would change it.** If the fields were promised as "exactly `Δ` of look-ahead or nothing". They are not: the tail read and `hmm`'s break both write shorter ones.

**Release.** BEFORE for close-and-write: `smooth_span` is unreleased and the loss is 7.7% of rows on a 6.5-hour session with a 30-minute span. `hmm`'s tail read is a new frame shape, AFTER. The rows form (`smooth_lag`) writes one value a row and cannot hold several; it keeps its documented loss.

**Outputs and states.** Values appear on reset rows; none moves. The write belongs to the reset, so it happens whatever the row's weight (keep it apart from SSP-01's double write on a weight-0 row). No state, no rule-5 question.

**Test.** 120 rows, session change at 60, `session_gap="reset"`, `smooth_span=5`: observations 55 to 59 each written once, on row 60, for `kalman` and `hmm`; chunk sizes 1, 7 and whole. Oracles: statsmodels `KalmanSmoother` and hmmlearn `predict_proba` on rows 0 to 59.

## 11. PY-08: the exact decayed factor

**Answer.** The doc sentence now; the exact factor later, at `lags = 0` only.

- The exact factor at `lags = 0` is `1 − 2 W3 / (W1 W2) + W2 / W1²` (*derived*; at equal weights it is `(n − 1) / n`). For geometric weights the code's form deflates by `(1 − λ)` and the exact one by `(5/6)(1 − λ)`: 0.9659 against 0.9716 at a half-life of 20, which reproduces the review's 0.9654 and 0.9711. The gap is 0.6% of the variance, 0.3% of the statistic.
- At `lags > 0` no exact factor exists for this statistic: the factor is the rectangular window's and the statistic is Bartlett's (answer 4). Once fixed-b is the reference there, the correction is refused beside it.
- So the exact form is worth one more decayed sum only at `lags = 0`, and it is below any yardstick that matters. AFTER, low.

**Test.** Simulation at half-lives 20 and 200 (0.9711, 0.9971). No library computes a decayed factor; the definition is the oracle.

---

## Overlap with FABLE-A and FABLE-B

*Written before either file existed. The two "Reconciliation" sections at the end replace anything here that they contradict.*

Neither file existed when this was written. FABLE-A's scratch outputs were there and I read two of them: `fable-a-checks/f4_hac.out` orders the three kernels as answer 2 does (truncated closest to the truth and lowest in RMSE in all seven of its cells, the trapezoid most often indefinite), and `f1_sigma.out` shows the raw fold's z-scores at 0.47 to 0.63 of their intended spread through row 100 where its three other folds read about 1 from row 30, which is the direction answer 6 gives. Those are its checks, not its answer. What must agree once the files exist:

- **LIN-03 (FABLE-A).** Answer 2 here: truncated at the horizon for the sandwich, Bartlett where the user writes a bandwidth, `f*` for the breaks. If FABLE-A takes the review's trapezoid, the difference is the table in answer 2 and the under-declared-horizon row; it is the user's to choose between them and I have said which I would take and why.
- **EWR-01 and `sigma` (FABLE-A), STR-04 (FABLE-B).** Answer 6 here: the recursive fold, task 278's rule kept, a state flag for old files, and the fold's inflation the same quantity as the gate's. If either file starts the fold at the gate, I disagree for the two reasons given there.
- **TS-01 and `kalman` (FABLE-B).** Answer 8 here: the exact discount for `coef_half_life`, `q·D` for an explicit `q`, no cap on null runs, a config pin for old states. TRIAGE-B's F3 reads the same way.

## For the user, in one place

1. **Q11's kernel shape** (answer 2): keep Bartlett at `2H` with a stated 7.4% floor, or weigh the declared overlap at 1. If the second: truncated at `H` (my recommendation, on the run above) or the trapezoid to `2H` (the review's, safer when the horizon is declared too short).
2. **Rule-5 exceptions** for released diagnostics, recommended over pins: HSP-03's (states continue to the bit until their next capped gap or session change) and the rows form's kernel (answer 2). Both move diagnostics only; no prediction moves and no state byte changes.
3. **FAC-02's cost**: `8 (L + 8)` bytes a tested feature and a per-row cost not yet measured.
4. **`sigma`'s inflation** (answer 6): the row's own leverage or the mean form, after the cost is measured.
5. **`kalman`'s `q`** (answer 8): the same name with a new unit, or a new name.

## Reconciliation with FABLE-A (added after FABLE-A.md appeared)

FABLE-A.md was read after the sections above were written. It agrees with answer 2 (truncated at `h − 1`, Bartlett as the floor, `f*` for the breaks) and answer 7, and takes answer 6's flag for old states. It differs on one point of answer 6, and **it is right and answer 6 was wrong there.**

**The one rule both answers now hold.**

```text
S_t     = EW mean over rows s < t of  e_s² / eps_s²      (folded from the first row eps is finite, gated or not)
sigma_t = eps_t · sqrt(S_t)                               (the row scale)
```

- **Every reader reads the row scale `sigma_t`**: `zscore`, the interval, the drift scale, the ranking of `emit_selected` and `emit_averaged`, and `se_coef`.
- `sqrt(S)` alone, the noise scale, is read by nothing under the mean-form deflator FABLE-A chooses (`eps² = 1 + p / (n_kish − p − 1)`).
- `se_coef` may move to `sqrt(S)` only if the deflator becomes the exact one, which needs the squared-weight Gram (below). That is a later change with a measured cost, not part of this fix.
- Old states: the flag, as both files say.

**Why I change my answer.** Answer 6 gave `se_coef`, the drift scale and the ranking the noise scale. Three corrections:

1. *`se_coef`.* The noise scale is the right quantity in principle, and FABLE-A says so too. But it is safe only if `S` is unbiased, and under decay the mean form is a bound that deflates too much, so `sqrt(S)` reads low. Low is the unsafe side for a standard error. I had the review's figures for `half_life=inf` only, where the mean form is exact, and did not check decay.
2. *The ranking.* A selection among slots must rank on the error a slot is expected to make on the row, estimation error included. The noise scale would favour the slot with more coefficients. The row scale is right, whatever the deflator.
3. *The drift scale.* A detector standardizes the residual it is shown, so it wants that residual's own scale: the row scale.

**The figures that decide it** (*run*, `fable-c/sigma_scale.py`; EW least squares, 10 features and an intercept, unit noise, steady state; each number is the scale read over the true noise, 1 being right for `sqrt(S)`):

| half-life | `n_kish` | `sqrt(S)`, the bound `1 + p/(n_kish − p − 1)` | `sqrt(S)`, cheap per-row `(W2/W1) x'A⁻¹x` | `sqrt(S)`, exact per-row `x'A⁻¹G₂A⁻¹x` | `sqrt(S)`, `S3` second-order form | row scale `eps_t sqrt(S)` = today's fold |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 577 | 1.000 | 1.000 | 1.000 | 1.000 | 1.009 |
| 50 | 144 | 0.993 | 0.993 | 0.995 | 0.995 | 1.033 |
| 20 | 58 | 0.984 | 0.987 | 1.000 | 1.000 | 1.096 |
| 10 | 29 | 0.926 | 0.952 | 0.997 | 0.996 | 1.190 |
| 5 | 14.5 | 0.598 | 0.845 | 0.999 | 1.002 | 1.401 |

(Two more cells in `sigma_scale.out`: 3 features at a half-life of 5, and 30 features at 50; the `S3` form reads 0.998 and 1.003 there, the bound 0.955 and 0.985.)

- FABLE-A's two figures hold: 2.4% low at a half-life of 20 (1.6% here, 2.4% in `fable-b-checks/sigma.out`) and 31% low at 5 (40% here, with the intercept counted in `p`).
- **The per-row form answer 6 named does not rescue it.** The leverage scaled by the Kish ratio is low as well (0.845 at a half-life of 5). Only the exact sandwich leverage is unbiased, and it needs `G₂ = Σ w² x x'`, a second Gram the fit does not keep: a layout change and `O(k²)` a row. So "safe only with the per-row deflator" is too generous to my answer; it is safe only with the exact one.
- The row scale reads above the noise by `sqrt(1 + h̄)`: 1% at a half-life of 200, 3% at 50, 10% at 20. That is the safe side, and in a steady state it is the number the library emits today, so `se_coef` does not move there and only the warm-up changes.
- The `S3` second-order form (EWR-01's first candidate, `V = r + c r²`, `c = 3 − 2 S3 W / Q²`, one `f64`) is as good as the exact form in every settled-decay cell, down to a half-life of 5 with 10 features. See the next section: this is what separates FABLE-A from FABLE-B.

**What follows for answer 6's other lines.**
- "The same division belongs in the robust meat": only with the exact deflator, for the same reason. Under the mean form the robust meat must not be deflated by `eps²` under decay, or `se_coef_hc0` reads low. Dropping the warm-up's inflated residuals from the meat is FABLE-A's F1 and F3 to settle; the guide's 0.96 to 1.10 is corrected to what the library reads, before the release, either way.
- "Which inflation": the mean form now, as FABLE-A says. Answer 6 left it to a measured cost; with every reader on the row scale an error in `eps` cancels in a steady state, so the cheap form costs nothing there, and the exact form's cost buys only `se_coef`'s 1 to 10%.
- The test's oracle for `S` with no decay stays statsmodels (`OLS(...).fit().scale`, `recursive_olsresiduals`); under decay the test holds `sigma_t` against the realised row error, not `sqrt(S)` against the noise.

## Reconciliation with FABLE-B (FABLE-B.md appeared at 15:20 and was read)

**`sigma` (its F2).** FABLE-B holds the same fold and the same flag for old states, and it is the answer I first gave on the scale: `se_coef` reads `sqrt(S)` alone, because the row scale "counts the leverage twice". It gets there by choosing a different deflator from FABLE-A: EWR-01's first candidate, the `S3` form, where FABLE-A chooses the second, the bound. **So FABLE-A and FABLE-B conflict, and the conflict is one choice, not two.** The table above decides what follows from each:

| the fold's deflator | `sqrt(S)` in a settled decay, 10 features | so `se_coef` reads | settled `se_coef` against today | state |
|---|---|---|---|---|
| the bound (FABLE-A) | 0.984 at a half-life of 20, 0.926 at 10, 0.598 at 5 | the row scale `eps_t sqrt(S)` | unchanged | none |
| the `S3` form (FABLE-B) | 1.000, 0.996, 1.002 | `sqrt(S)` | falls by `sqrt(1 + V)`: 1% at a half-life of 200, 3% at 50, 9% at 20 | one `f64` a decay instance, in 74 |

- **The rule all three files can hold:** `se_coef` reads `sqrt(S)` where the deflator does not over-state the inflation, and the row scale where it is a bound. Never `sqrt(S)` under the bound.
- Both pairings are safe. FABLE-A's leaves `se_coef` wide by 1 to 10% in a settled stream, which is today's number. FABLE-B's is the right number and moves a released output in a settled stream.
- The two readers err on opposite sides. The gate is safe with a statistic that over-states the inflation (it withholds); the noise scale is safe with one that under-states it (it reads wide). A bound serves the first and harms the second. The `S3` form is a second-order truncation and a bound on neither side: FABLE-A has it at 0.93 against a true 0.88 at a half-life of 5 with 10 features (a little over), and opening the gate early on heavy-tailed weight profiles (under). In my settled-decay cells its `sqrt(S)` is within 0.5% of 1, which is the run's noise. "One statistic for both" is therefore a cost in one reader or the other unless the statistic is close to exact on the profile in hand; my cells are settled exponential decay only, and the two-block profile EWR-01 names (1.81 against 1.29) was not run here.
- **My recommendation.** For this release take FABLE-A's pairing whole: the bound for the gate and the fold, every reader on the row scale. It fixes the warm-up, moves nothing in a settled stream and adds no state. Take `sqrt(S)` for `se_coef` when `S3` is added, which my run says is enough (no per-row leverage and no second Gram are needed in a settled decay). If the coordinator takes `S3` into schema 74 now, the fold may read it while the gate keeps the bound, and `sigma_t` must then use the fold's own `eps` so that it cancels; that is two statistics, which both files argue against, and I would not do it in this release.
- This is for FABLE-A and FABLE-B's owner to settle, since the deflator is EWR-01's. The settled-stream move of `se_coef` (1 to 9% down) is the user's if FABLE-B's pairing is taken.

**`kalman` (its F3).** Agreement on every part of the model: the discount `P⁻ = F P F`, a user's `q` as `q·D`, the exact discretisation for a reverting slot, no cap of its own for a run of null targets, the cap at the prior. One difference, on rule 5:

- FABLE-B recommends asking the user for an **exception**: a pin keeps the defect running in every continued state and keeps `elapsed`, the old charge and its smoother path in the code for good.
- Answer 8 recommended a **pin** by a config field, because this is the model's definition and a continued bank's *predictions* move, not a diagnostic.
- I do not hold my side against FABLE-B's cost argument, which I had not weighed: the old rule is a mechanism (the per-covariance gap bookkeeping), not one branch. Both are sound; they differ in who bears the cost. It is the user's either way, and the fact the user needs is that under the exception a continued `kalman` bank's predictions change at the first gap after the upgrade, toward `rls`'s, where every other exception recommended in this file moves diagnostics only. A pin with a notice at load, retired at the next major version, is the middle course.
- Release: FABLE-B says BEFORE. Answer 8 left the placement to it, so there is no conflict.

**`sigma`'s rule 5.** All three files: a stored fold form or flag, the raw fold for files of 73 and before, no exception.
