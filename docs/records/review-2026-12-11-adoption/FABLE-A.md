<!-- kind: record -->
# FABLE-A (Fable, 2026-12-12): first-principles answers to TRIAGE-A's F1-F14

Analysis only. Code read at `rheon/main` = 2e11f3983 (extracted with `git archive`); glm's gate read
in slot 7 (`glm-gate-fable`, 1c1f110ab plus its working tree). No repo or slot source was edited and
nothing in the repo was built. Each claim is marked:

- *read*: from the code, the review or a record;
- *sim*: from a standalone numpy/scipy/scikit-learn script in `fable-a-checks/` beside this file
  (scripts and their outputs; they import nothing from the repo, so they check the arithmetic and
  the statistics, not the code);
- *derived*: algebra given here;
- *review*: a figure the review measured on the built library, not re-run by me;
- *verify*: needs one run against the code before it is relied on.

`FABLE-B.md` did not exist when this was written (looked for at the start, before the sigma
section and at 15:20). The sigma rule in F1 is written so that STR-04 and RUN-02 take it as it
stands: **one rule, stated once, in "The one sigma rule" below.** `FABLE-C.md` appeared while this
was being written; its answers 2 (the kernel), 6 (sigma) and 7 (RUN-05) overlap F4, F1 and F2 here.
They agree in substance, and each place below says what was taken from it and the one point where
the two differ (which scale `se_coef` reads, in F1). `fable-b-checks/sigma.out` was read too: it
measures the same folds and shows the same thing.

## Summary

| | Finding | Answer | When | Outputs moved | State, rule 5 | Left to the user |
|---|---|---|---|---|---|---|
| F1 | EWR-01, RUN-01 | Gate statistic `sqrt(1 + edf/(n_kish - edf - 1))` (candidate 2). It is exact where the fault is (equal weights) and an upper bound for every weight profile; candidate 1 opens early on heavy-tailed weights. No deterministic equivalent online. | before | warm-up `pred` nulls and reasons; `error_inflation` on every row (0.5% at `n_kish = 10 edf`, less above); `ewridge`, `ar`, `vector_ar`, `hawkes` | none for the gate | S3 refinement later: serves steady fits with `0.44 < H/edf < 0.69`; one f64 and a loader |
| F1 | EWR-04 | Own floor `n_kish >= k_total`, for the first solve only; the statistic decides serving. `min_weight` given stays a weight (rule 8). | before | first served row where the mean weight is not 1 | none | - |
| F1 | RUN-02, STR-04 | One sigma rule: fold `e^2 / eps^2`, read `sigma_t = eps_t sqrt(S_t)`, `eps` the gate's statistic on the count of unknowns. Every row from the first where `eps` is finite; no user gate enters. | before | `sigma`, `zscore`, `se_coef`, `hc2`, drift scale, conformal width, selection, during warm-up only | a flag, false in old files (the `ungated_spread` precedent): old fold to the bit, no exception | - |
| F2 | pattern A | The rule (five lines, below). Unset `ridge` is `1e-6 c_ii`; a given `ridge` keeps its units; `standardize` stays off. | before | every default-ridge `ewridge`, `huber`, `quantile` output (low digits at unit scale, the slope itself below sd 1e-2) | cfg marker, serde default "absolute": v73 states pinned by the loader, no exception | - |
| F2 | RUN-05 | Under the mean-scale ridge the support share does not grow with weight, so `settled_frac` guards nothing; the condition is FABLE-C's answer 7 (the share's upper bound below the threshold). | with B5 if it is in those lines, else after | one warning | none | - |
| F3 | LIN-02 | Confirmed: the bread is the matrix the fit inverts, at the sandwich's own weights. `P` per case below. | before | `se_coef_hc0/hc2/hac/cluster`, HAC Walds wherever a penalty is material; new non-null rows where `B` alone is singular | none | - |
| F4 | LIN-03, HSP-04, FAC-01 | Truncated at `h - 1` (Hansen-Hodrick) where the horizon is declared; Bartlett where only `robust_se_lags` is. Not the trapezoid. Same answer as FABLE-C's 2, whose floors and `f*` for the breaks are the mechanism. | before, every reader in one change | `se_coef_hac`, HAC Walds, CUSUMs and `break_wald` under a declared overlap | as FABLE-C's answer 2 | the trapezoid only if an under-declared horizon is weighed above noise |
| F5 | GAP-02 | Adopt. Under a term that does not decay (`prior_weight`, `ridge_scale="sum"`) the solve is taken at the read, at `W` decayed to the row. | before if the slot holds it | prior and sum-ridge specs: every row a little, the row after a gap a lot | no layout; continuation moves: exception for v73 prior cases | - |
| F6 | GAP-01 | The running maximum of the label time (full fix). If it cannot land, refuse the combination; never a warning alone. | before | leaked cells only | held-row layout; reconstructible at load from the held rows | - |
| F7 | GLM-01 | (a) age `beta/alpha`; (b) intercept out of `l1`/`l2`; (c) `standardize=True`; (d) `l2` unset = 0. All four are the pattern-A rule; (a) and (b) are the bug. | (a)(b) before; (c)(d) before if adopted | every decayed `ftrl`; (b), (c), (d) also at `inf` | no layout; loader seeds the aged prior at 0; exception for v73 decayed-ftrl cases | (c), (d): river's defaults stop being rheon's |
| F8 | GLM-03 | Adopt `inv_scaling, power=1, learning_rate=1` under a finite half-life. | before | `sgd` under a half-life with no rate given | cfg stores the rate: v73 pinned | - |
| F9 | COV-01 | Diagonal target, intensity from the correlation matrix. Default for `ew_class` and for `ew_cov`. | before (doc, option, `ew_class`); `ew_cov` default with it | shrunk `ew_cov`/`ew_class` outputs without a target given | LW needs the standardized fourth moment (new field); v73 pinned to `identity` | flipping `ew_cov`'s released default |
| F10 | COV-02 | Default `mi_mm`; negative readings stay. No p-value now. | before (default); null reference after | default `dependence` | cfg stores measures: v73 pinned | - |
| F11 | CEN-01 (+TREE-02) | Prior `ridge` rows of the pooled feature distribution, shift- and scale-free; width in `sigma_hat` units by the one sigma rule. | before | every bandit off unit scale | `2k + 1` doubles a group; v73 pinned absolute | - |
| F12 | CEN-02 | Per-feature standardized distance, `gamma = 1/k` on it; scales frozen when identified (SE of the log at most 1/4); rows before that teach the scale only. | before, or a warning now and the fix with PLAN 701 | default `krls` off unit scale | `3k + 1` doubles; v73 pinned to its `gamma` | the 1/4; about 32 rows withheld at a start |
| F13 | GATE-01 | Both. Start at `g(y_bar)` once the level's standard error meets the gate's own `max_se` (not 1/4: nothing is committed while a refit is pending); and a row after a cut step is not identified while the refit is pending. | before, after slot 7 | first rows of every `glm` with a refit | one flag a target; mid-buffer states | - |
| F14 | CEN-04 | Yes in principle: `lam` is a half-life spelled another way and `inf` is the limit of a long one; one schedule. | after (speed) or with B4/B5 | `inf` and `lam` at the default schedule, within the 1.4% bound | none (schedule in cfg) | the trade as triaged |

---

## F1. The warm-up gate, the own floor, and sigma (EWR-01, RUN-01, EWR-04, RUN-02; STR-04)

### The statistic

**Answer: candidate 2, `error_inflation = sqrt(1 + edf / (n_kish - edf - 1))`, infinite (withheld)
where the denominator is not positive.** The review's diagnosis is right; its order of preference
is not.

**Reasoning.**

1. *What the gate promises.* "Estimation variance no larger than the noise" is a statement about a
   row the fit has not seen: `V = E_x[x' A^-1 G_2 A^-1 x]`, `A = sum w z z'`, `G_2 = sum w^2 z z'`.
   `edf/n_kish` is the mean leverage of rows already in the fit. At equal weights the fresh row's
   is `k/(n - k - 1)` exactly for Gaussian features (the inverse-Wishart mean). *sim*
   (`f1_stat.out`, k = 10): at 12, 13, 16, 21, 30 rows the realised mean is 13.5, 4.96, 2.01, 1.00,
   0.525; candidate 2 reads 10.0, 5.00, 2.00, 1.00, 0.526; today's reads 0.83, 0.77, 0.63, 0.48,
   0.33.
2. *Candidate 2 is a bound, not only a formula for equal weights.* To second order
   `V = r + c r^2`, `r = edf/n_kish`, `c = 3 - 2 S_3 W / Q^2`. By Cauchy-Schwarz
   `S_3 W >= Q^2`, so `c <= 1` with equality only at equal weights: at a given Kish size, equal
   weights are the worst case. *sim* (`f1_adv.out`): over 2,017 weight profiles (two and three
   blocks, decay with a gap, heavy-tailed weights under decay) with a true `V` in (0.4, 3),
   candidate 2 was below the deterministic equivalent on none, and at its closest (equal weights)
   it equals the Monte Carlo mean (0.452 against 0.450); today's statistic was more than 10% below
   on 71%.
3. *Candidate 1 is not safe.* It is the better number on every decay profile (steady half-life 5,
   k = 10: 0.93 against a true 0.88, where candidate 2 reads 2.9). But it is a second-order form,
   and where `r` is near 1 the order after it decides. *sim*: on heavy-tailed weights with few
   rows it read 0.61 to 0.98 where the truth was 1.8 to 3.6 (five of the six worst cases, each
   checked by Monte Carlo), so it would serve them. A gate must not open early on a profile it
   cannot see; weights of that kind (inverse variance, dollar volume) are ordinary here.
4. *No deterministic equivalent online.* It needs every weight (`tau` solves
   `sum w tau/(1 + w tau) = k`), and it lacks the `-1`: at the gate point it reads 0.909 where the
   truth is 1.00, and 5.0 against 13.5 one row past interpolation (*sim*).
5. *No state.* Nothing to load, nothing to seed.

**What it costs: one regime, and it is the user's to weigh.** In a decayed steady state the truth
is `V = 2r/(1 - e^(-2r)) - 1` (*sim* agrees to three digits), which reaches 1 at `r = 0.797`.
Candidate 2 opens at `r = 1/2`. So:

| steady state, unit clock | `H < 0.35 edf` | `0.35 to 0.44 edf` | `0.44 to 0.69 edf` | above |
|---|---|---|---|---|
| true inflation | above 1.52 | 1.41 to 1.52 | 1.26 to 1.41 | below 1.26 |
| today | withheld | served (wrongly) | served | served |
| candidate 2 | withheld | withheld | **withheld, conservatively** | served |

A fit in the third column has fewer than two effective rows an unknown for good (10 features and
an intercept: a half-life of 5 to 8 rows; 200 features: 87 to 139 rows). Its estimation variance is
58 to 100% of the noise. Withholding it by default, with the reason named and
`max_error_inflation` there to open it, is a defensible default; serving it exactly needs `S_3`.
Heavy-tailed weights are the other conservative case: opening is later, never earlier (Pareto(1.5)
weights, 100 rows: reads 1.29, truth 0.26; at 400 rows 0.27 against 0.10).

**The refinement, if the user wants that band served** (taste and cost): `S_3` with `c` held to
`[1/3, 1]`, the range decay profiles span. *sim* (`f1_clamp.out`): of 812 profiles with a true `V`
above 1.1 it opened on one (read 0.93, truth 1.33). One f64 a decay instance; a v73 state seeds
`S_3 = Q^2/W` (which is `c = 1`, candidate 2's reading, exact at equal weights, washed out by
decay). After the release it costs a loader; it is not needed to fix the finding.

**Three things that go with it.**

- *The per-row rule needs no `1/(1 - h)`.* The review says `identify.rs`'s form "still lacks" that
  factor. It does not: `x' A^-1 x` of a row not yet learned is that row's out-of-sample variance
  ratio as it stands (exact at equal weights, first order under decay through `n_kish`). The
  factor turns an in-sample leverage into an out-of-sample one, and the rule never reads an
  in-sample one. PLAN 538 Q6 (the rule off by default, the user's) is not reopened: candidate 2 is
  O(1).
- *Heavy-tailed features.* The statistic is the Gaussian mean. *sim* (`f1_tails.out`), at the
  gate point `n = 2k + 1`: the realised mean leverage is 1.00 (Gaussian), 1.12 (t5), 1.37 (t3),
  2.07 (lognormal), each with a median below the Gaussian's. No O(1) statistic can see this; the
  per-row rule does. Say so in the docstring.
- *What moves that a reader may not expect.* A hard window shorter than `2 k_total + 1` rows never
  serves at the default (it has an inflation above `sqrt 2` by the gate's own meaning; today it is
  served). The emitted `error_inflation` rises on every row against today's: by 0.5% at
  `n_kish = 10 edf`, 2% at `5 edf`, 6% at `3 edf` (*derived*). A `max_error_inflation` a user set keeps its
  number and so shifts by the same amounts.

**Reopens.** WARMUP §5.8 and §7.4: their measurement ("within 2% down to `n_kish = 2.3 k_eff`")
was taken in steady decay, where `c = 1/3`; in warm-up `c = 1` and the gap is the table in item 1.

### The own floor (EWR-04, RUN-01)

**Answer: `n_kish >= k_total`, and only for the first solve.** A count of unknowns compared with a
sum of weights is the pattern-A fault (F2). Serving is then decided by the statistic, whose
denominator turns positive at `n_kish > edf + 1`; that is RUN-01's fix, with no second guard (under
`inf` the first served row is at `2 edf + 1`, not at `k_total`). The floor remains so that no
solve is taken on fewer rows than unknowns, which is a cost guard and nothing more. A `min_weight`
the user gives stays a weight and `weight_sum` is emitted as it is (rule 8 untouched).
`tests/test_weight_scale.py`'s known exception goes.

### The one sigma rule (RUN-02, STR-04, and EWR-01's second effect)

**Rule.** With `eps_s` the model's error inflation on row `s` (below), keep the decayed mean of the
deflated squares and read it at the row's own inflation:

```text
S_t  = EW mean over rows s < t of  e_s^2 / eps_s^2        (e_s the out-of-sample residual)
sigma_t = eps_t * sqrt(S_t)
```

- `S` estimates the noise variance; `sigma_t` is the standard deviation an out-of-sample residual
  has on the row it is shown on. That is what `zscore`, the drift scale, the conformal width and
  the ranking all want, and it is the documented meaning ("EW standard deviation of out-of-sample
  residuals") made true in warm-up. `se_coef` keeps reading `sigma_t`, as today.
- A row is folded from the first row on which `eps` is finite, whatever `min_weight`,
  `max_error_inflation` or any other gate says. Task 278's rule (a gate moves no diagnostic)
  holds, and RUN-02's observation (the same `sigma` under three gate settings) becomes correct
  behaviour: what was wrong was the face-value fold, not the independence.
- `eps_s^2 = 1 + p/(n_kish - p - 1)` with `p` the **count of coefficients the slot's solve
  determines** (`k_total` less dropped columns), not the exact `edf`. Reasons: the exact `edf` is
  taken lazily and only where a gate needs it (PLAN 140), so a deflator on it would make `sigma`
  depend on which outputs a spec asks for, which is GATE-02's kind of fault; and at the default
  ridge the two agree to 1e-6. On models with a per-row inflation of their own (`rls`, `kalman`,
  a cold-start prior) `eps` is that; on models with none it is 1 and nothing moves.
- **Why the O(1) mean form and not the per-row `1 + h_t`.** *sim* (`f1_sigma.out`; k = 10 and 30,
  no decay and half-life 200; A today, B this rule, D the exact per-row form):

  | row (k = 10, no decay) | 23 | 30 | 100 | 300 | 1,000 |
  |---|---|---|---|---|---|
  | A: sigma over the row's true scale, median / 90% | 1.72 / 4.55 | 1.71 / 4.20 | 1.37 / 2.54 | 1.18 / 1.71 | 1.10 / 1.29 |
  | B | 0.91 / 1.26 | 0.98 / 1.25 | 1.03 / 1.14 | 1.03 / 1.09 | 1.04 / 1.07 |
  | D | 0.96 / 1.32 | 0.99 / 1.22 | 1.03 / 1.14 | 1.03 / 1.09 | 1.04 / 1.07 |
  | zscore's spread, A / B / D | 0.47 / 1.10 / 1.04 | 0.50 / 1.02 / 1.00 | 0.63 / 0.98 / 1.00 | 0.78 / 1.00 / 1.00 | 0.85 / 0.96 / 0.95 |

  (The "true scale" is a median over 400 streams and is itself good to about 4%.) From the gate
  point on, B and D are the same to the noise of the run; D costs an O(k^2) leverage a row a slot
  and would differ by switch. Weighting each term by `1/eps^2` (C in the script) bought nothing.
- **An error in `eps` cancels in a steady state.** `sigma_t^2 = eps_t^2 * mean(e^2/eps^2)`; with
  `eps` constant this is the plain mean of `e^2`, today's number, however far the bound sits above
  the truth. So candidate 2's conservatism under fast decay does not reach `sigma` or `se_coef`.
  (It would if `se_coef` read `sqrt(S)` alone: 31% low at half-life 5, k = 10. It must not.)
- *Known limit, derived, not simulated:* under a ridge heavy enough that `edf` is far below `p`,
  the early rows are deflated too much and `sigma` reads low near the gate point (`edf` 2 of 10:
  about 7% at row 40), gone as `n` grows. The exact `edf` would remove it at a per-solve cost that
  must be measured first.

**Against FABLE-C's answer 6** (the same finding, asked there from the stream's side). The same
rule in shape: the deflated fold, the row's own scale reported, no start at the gate, no
dependence on an emit flag, one quantity with the gate's. Three points:

- *Which inflation.* FABLE-C leaves the per-row `1 + h_t` against the mean form to a measured
  cost. This file chooses the mean form now, for the table above, and because a default that
  costs an O(k^2) leverage a row a slot was declined once already (PLAN 538 Q6). If the cost is
  measured and accepted later the per-row form is the better number under heavy-tailed features
  (`fable-b-checks/sigma.out`: with t(3) features the mean form's noise scale reads 1.03 at row
  100 where the per-row form reads 1.00).
- *Which scale `se_coef` reads.* FABLE-C gives it the noise scale `sqrt(S)`. That is the right
  quantity, and it is safe only with an unbiased deflator. Under the mean form the bound deflates
  too much under decay, so `sqrt(S)` reads low: 2.4% at half-life 20 with 10 features
  (`fable-b-checks/sigma.out`: 0.976), 31% at half-life 5. Low is the unsafe side for a standard
  error. **So under the mean form `se_coef` keeps the row scale `eps_t sqrt(S)`**, which is
  today's reading in a steady state. It can move to `sqrt(S)` if and when the per-row form is
  adopted.
- *Old states.* FABLE-C's flag is the better mechanism and is taken here: a flag set by a stream a
  spec builds, false in files of schema 73 and before, which go on with the raw fold to the bit,
  as `ungated_spread` was added. No exception is then needed.

**For FABLE-B (STR-04, F2 there).** Take this rule as it is: the mean-inflation form, the fold in
`stream.rs` (`resid_var`) and the model's own (`sig2`) both; `sigma` per slot stays on the slot's
own decay; `read_floor` becomes "the first row `eps` is finite". The review's "fold
`e^2/(1 + h_t)` and report `sqrt(mean (1 + h_t))`" is the per-row form D, which is no better and
costs a leverage a row. One worker for both folds.

### When, what moves, tests

- **Before the release.** Default streams serve rows at 3 to 123 times the noise (*review*), and
  `docs/DIAGNOSTICS.md` states a range (`hc0` 0.96 to 1.10) the library does not meet (1.15 to
  1.21).
- **Outputs.** `ewridge`, `ar`, `vector_ar`, `hawkes` (one gate, `spec.rs:3708`): `pred` nulls and
  `withheld_reason` in warm-up; `error_inflation` everywhere as above; `sigma`, `zscore`,
  `se_coef`, `se_coef_hc2` (it divides by `eps`), drift, conformal, `emit_selected` during warm-up,
  converging to today's values.
- **State.** The gate: none. Sigma: `sig2` (`ewridge.rs`) and `resid_var` (`stream.rs`) hold `S`
  on a stream built under the new rule. **Old files: a flag** (FABLE-C's answer 6, the
  `ungated_spread` precedent), false in schema 73 and before, under which the raw fold continues
  to the bit. No rule-5 exception. A state past its warm-up loses nothing by keeping the old fold
  (under decay the two rules give the same number in a steady state). The alternative, converting
  at load by dividing the stored value by the current `eps^2`, moves bytes and would need the
  user's exception for the v73 cases of these four models; it buys nothing the flag does not.
  The model-level `sig2` needs the same flag in the model's cfg as the stream's fold has in the
  stream's state (*verify* where `ungated_spread` lives for the model's own sum).
- **Tests.**
  - Gate, Monte Carlo: the realised rms next-row error over the noise at the first served row is
    at most `sqrt 2` plus the run's tolerance, k = 3, 10, 50, no decay and half-life 500; both
    sides of `n_kish = 2 edf + 1`. Oracle: `scipy.stats.invwishart` mean for `k/(n - k - 1)`;
    in Rust `crate::oracle`'s LU for `x' G^-1 x`.
  - Bound: over a seeded family of weight profiles the statistic is never below the Monte Carlo
    `V` (the script's four kinds), extended tier.
  - Weights: scales 1e-3, 1e-2, 1, 100 give the same first served row and predictions to 1e-13.
  - Sigma: median `sigma` over the true scale in [0.9, 1.1] at the first served row and in
    [0.95, 1.05] from 1.5 times that row on, k = 3, 10, 30, no decay and half-life 200; `zscore`'s spread within 5% of 1; the same `sigma` under
    three gate settings (RUN-02's script, now as a pass). Oracle: statsmodels
    `OLS(...).fit().scale` on the rows seen for `S` (no decay), and
    `recursive_olsresiduals` for the per-row form it must agree with in distribution.
- **What would change the answer.** A real spec in the band `0.44 < H/edf < 0.69` (then the
  clamped `S_3`). A measured cost of the exact `edf` a solve low enough to use it in the deflator.

---

## F2. Pattern A: the rule, then each model

### The rule

1. **Equivariance.** With nothing set, a model's outputs do not change (or change covariantly)
   when one feature is multiplied by a constant, when the target is multiplied by a constant (and
   shifted, where the model has an intercept), when every weight is multiplied by a constant, and
   when the same decay is spelled another way. A default that breaks one of these is a defect.
2. **So a default that is compared with data is a pure number times a scale the model already
   tracks** at the moment of the comparison, read before the row: the feature's variance at the
   solve, the residual's spread, the Kish size, the weight held, the decay's own gain.
3. **Where that scale is not identified** (a feature with no spread, a single row), the
   comparison is not made: the term is dropped or the row is `not_identified`. No absolute number
   stands in. (This is ANSWERS-1 Q1 (a), generalised.)
4. **A value the user gives keeps the units its docstring names.** A released explicit setting is
   never re-read in other units; the relative form is reached by leaving the setting out or by
   `standardize`.
5. **The saved cfg marks which form it holds**, so a state continues the rule it was built under.

One test per model follows from 1: at defaults, each feature times 1e-4 to 1e4, the target times
1e-6 to 1e6, the weights times 1e-3 to 1e3, give the same served rows and the same predictions to
about 1e-9 relative (`tests/test_weight_scale.py`'s pattern, widened). It should be one
parametrised test over every builder, so a new model cannot skip it (`docs/EXTENDING.md`).

### Applied

- **`ewridge` (EWR-02): unset `ridge` = `1e-6 * c_ii`** on the centred diagonal at the solve (the
  raw second moment without an intercept). Not `standardize=True` as the default: that would
  re-read every explicit `ridge` in correlation units (rule 4), change what `prior_weight` counts
  and refuse `ridge_scale="sum"`. A column with `c_ii = 0` takes the standardizer's dropped-column
  rule (coefficient 0; a row off it reads an infinite leverage under the identification rule), not
  the jitter ladder: that is rule 3, and the worker must route it so. The identification rule's
  off-span leverage becomes `sum_i x_perp,i^2 / (1e-6 c_ii n_kish)`, free of units with no further
  change.
- **`huber`, `quantile` (GLM-02): the same**, `ridge * diag(C)` on their own weighted covariance
  when unset. One rule for the models that solve a Gram, where `standardize` changes only the
  penalty. (The recursions, `glm`, `expectile`, `sgd`, `pa`, default to `standardize=True` because
  there it changes the fit's path as well; that split is consistent.)
- **The support notice (RUN-05, RUN-03).** Under the mean-scale ridge the data's share,
  `c_ii/(c_ii + ridge)`, does not grow with the weight, so `settled_frac` guards nothing there.
  What the notice must wait for is its own judgement: FABLE-C's answer 7 states it (fire when the
  share's upper confidence bound is below the threshold, the level spent over doublings of the
  Kish count), and that is the condition to build; "from the first served row", which I would
  have written, is a weaker stand-in for it. Keep `settled_frac` only under `ridge_scale="sum"`,
  where the share does grow; under `sum` with no decay it grows for ever and the notice has
  nothing lasting to say. FABLE-C puts it after the release; if B5 is in those lines for RUN-03's
  wording it can ride there, and nothing is lost if it does not. After the relative default the notice can fire only on a ridge the user
  gave, so "lower ridge" is then addressed to the right reader; a jittered `ridge=0` fit names the
  jitter.
- **The own floor in weight units (EWR-04):** F1.
- **`sgd`'s rate (GLM-03):** F8. **`ftrl`'s penalties and `standardize` (GLM-01):** F7.
  **Shrinkage target (COV-01):** F9. **Bandit (CEN-01, TREE-02):** F11. **`krls` (CEN-02):** F12.
  **`glm`'s start at `eta = 0` (GATE-01):** F13; it is the same fault in the target's units.
- Triaged after the release, and the rule agrees: EWR-03 (jitter per column; after the relative
  default the default path no longer reaches the ladder), LIN-05 (penalties given are the user's),
  CEN-03 (a cap relative to the size).

### When, what moves, tests

- **Before.** At the defaults a feature of sd 1e-3 keeps half its slope (*review*).
- **Outputs.** Every `ewridge`, `huber`, `quantile` fit with no `ridge` given: by about
  `1e-6 (c_ii - 1)` relative where the variance is near 1 (so every such golden moves in its low
  digits and settles by the oracle), by the slope itself below sd 1e-2. Whichever of `ar`,
  `vector_ar`, `hawkes`, `lasso` resolve an unset ridge through the same line (*verify*, a grep of
  `1e-6`).
- **State.** A cfg field, serde default "absolute". A v73 state stored its resolved `1e-6` and
  continues absolute to the bit: **the loader pins it, no exception.** Core fixtures hold explicit
  cfgs and are untouched; a bank fixture whose spec leaves `ridge` out re-saves with the marker
  absent where a fresh v74 case has it set, which is the eighth exception's marked old rule, not an
  output exception. The worker checks which bank cases leave it out.
- **Tests.** The equivariance test above (both sides: sd 1e-2, 1e-3, 1e-4). Oracle: scikit-learn
  `Ridge(alpha = 1e-6 * W)` on standardized columns, mapped back; statsmodels `RLM(HuberT)` and
  `QuantReg` for the two robust fits (their ridge is 0; agreement to 1e-5 relative).
- **What would change it.** Nothing in the principle. If the dropped-column route for `c_ii = 0`
  proves to move windowed fits with an indicator that is off across a window, that is a finding
  about the route, to bring back.

---

## F3. The sandwich's bread (LIN-02)

**Answer: confirmed.** The coefficients are `b = (B + P)^-1 sum w z y`, so their sampling
covariance is `(B + P)^-1 M (B + P)^-1`. One sentence covers every case: **the bread is the matrix
the spec's own estimator inverts, formed at the sandwich's weights.**

| case | `P`, in the bread's (sum) units |
|---|---|
| `ridge_scale="mean"`, no `standardize` | `ridge * W_r` on the slopes, 0 on the intercept; `W_r` the bread's own weight sum |
| `standardize` | `ridge * W_r * d_i^2`, `d_i` the fit's scale of feature `i` (variance, or mean square without an intercept) |
| relative default (F2) | the same as `standardize` with `ridge = 1e-6` |
| `ridge_scale="sum"` | `ridge` as given, on every coefficient the fit penalizes (the intercept too, as the fit does) |
| `robust_se_half_life` other than the fit's | the same formulas with the bread's `W_r`. The sandwich at another half-life is already the covariance of the spec's estimator at that memory; under `"sum"` the penalty is the spec's absolute one |
| `prior_weight` | add `tau D`, the term the fit adds. The result is the covariance given the prior: the parent's own sampling error is not in it. Say so in the doc |
| `rls` | `delta * p`, `p` the product of the decays applied (what is left of `delta` in the model's own inverse). Negligible after warm-up under decay, permanent under `inf` |
| `huber`, `quantile` | the same `P` beside their own breads (`sum w 1{abs(e) <= c} z z'`; the Gram over `f(0)`) |

Two consequences to state in `DIAGNOSTICS.md`: the standard errors now exist where `B` alone does
not factor and the ridge fit is determined; and under a ridge that matters they describe the
penalized coefficient's spread, not its distance from the truth (a ridge estimate is biased, and no
sandwich sees that).

- **Before.** 1.3 to 13 times the true spread at ridge 0.03 to 3 (*review*).
- **Outputs.** `se_coef_hc0`, `hc2`, `hac`, `cluster` and the HAC Walds, wherever a penalty is
  material; at the default by about 1e-6 relative, so those goldens move in low digits and settle
  by the oracle. No state: `P` is the cfg times a weight the sandwich holds (without an intercept
  it must keep `W_r`; *verify* that it does).
- **Test.** Monte Carlo, SE over the true spread in [0.97, 1.04] at ridge 1e-6, 0.03, 0.3, 3, at
  the fit's half-life and at another, with and without `standardize`. Oracle: scikit-learn `Ridge`
  coefficients and a numpy sandwich on the same rows; in Rust `crate::oracle`'s LU on `B + P`.
  The duplicate-column case: non-null under a ridge.
- **What would change it.** A record that the unpenalized bread was meant (the phrase "the
  every-row unpenalized fit" in `RobustSeType`). Then it is a documented choice, as
  `gram.coef_stats` is; but `se_coef` beside it reads the model's own inverse with the ridge in
  it, so the two fields would describe different estimators.

---

## F4. The kernel where the horizon is declared (LIN-03, HSP-04, FAC-01)

**Answer: weight 1 on lags below the horizon and nothing after (Hansen and Hodrick 1980). Not the
trapezoid.** Keep Bartlett where the user gives `robust_se_lags` and no horizon: there the
structure is unknown and a positive semi-definite nonparametric window is the right default.

**Reasoning.** An `h`-row forward target makes the scores MA(`h - 1`): their autocovariances at
lag `h` and beyond are zero by construction. Bartlett shrinks the lags known to be non-zero and
spends half its budget on lags known to be zero; the trapezoid removes the first fault and keeps
the second, which is variance with no bias to buy. *sim* (`f4_hac.out`, 300 streams a row; SE of
the slope over its true spread, and its relative rmse):

| n, h, phi, k | Bartlett 2h | trapezoid to 2h | truncated h-1 |
|---|---|---|---|
| 4,000, 10, 0.98, 1 | 0.84 (0.18) | 0.91 (0.14) | 0.92 (0.12) |
| 600, 10, 0.98, 1 | 0.83 (0.26) | 0.88 (0.27) | 0.92 (0.23) |
| 600, 30, 0.98, 1 | 0.78 (0.33) | 0.79 (0.36) | 0.84 (0.31) |
| 300, 30, 0.98, 3 | 0.59 (0.48) | 0.57 (0.53) | 0.62 (0.47) |
| 600, 10, 0.5, 3 | 0.97 (0.16) | 0.98 (0.19) | 1.00 (0.17) |

The truncated window is closest to the truth on every row, and has the lowest rmse on every row
but the last, where the feature has little memory and there is no bias to remove (0.17 against
Bartlett's 0.16). By itself it needs half the lags. `fable-c/kernel_sim.out`, run independently,
shows the same order with test sizes (the slope's at 4,000 rows, `h = 10`, phi 0.98: 8.0%, 5.5%,
4.9% at a nominal 5%).

**Two things the table also says.**

- The kernel is the smaller error. At `n/h` of 10 or less every kernel reads 0.4 to 0.6 of the
  truth: too few independent blocks. That is PY-02's subject (fixed-b critical values), not this
  one, and the docs should not let the kernel change read as a cure for it.
- Positive semi-definiteness is lost. *sim*: the truncated meat was indefinite on 24% of streams
  at `n/h = 10` and 86% at `n/h = 5` with three features (the trapezoid: 69% and 100%), while its
  slope variance was non-positive on 0.7% and 6.7%. So the loss falls on the Wald forms far more
  than on `se_coef_hac`, and a floor is needed.

**The mechanism is FABLE-C's answer 2, and I take it whole.** It owns the kernel's three readers
and ran the fallbacks this file did not: for the sandwich, Bartlett's value as the floor (a
coefficient's variance is the larger of the two; a Wald form reads Bartlett's meat where the
truncated one is not positive definite); for the breaks' factor, Bartlett's ratio kept and its
closed form inverted (`f*`), because a window that can reach 0 gives `break_wald` a pole; a
written `robust_se_lags` or `robust_se_span` stays Bartlett. That is one principle (a declared
overlap is weighed at 1) in the form each reader can hold, which is what "one kernel or none"
should mean. Two notes from this side: the floor needs Bartlett's lags kept, so the state does
not halve on the rows form while the floor is there; and the test must sit on both sides of the
floor.

- **When.** Before, as FABLE-C has it, and in one change across the readers: two rules for the
  same declared overlap in one library would be worse than the one known bias of 8 to 16%.
- **Outputs.** `se_coef_hac`, the HAC Walds, the CUSUMs and `break_wald` under a declared
  overlap. State and rule 5: as FABLE-C's answer 2 states them; nothing in this file adds to it.
- **Test.** The Monte Carlo above at phi 0.98 and 0.5, h 10 and 30, n 600 and 4,000, with the
  size of the t test. Oracle: statsmodels `sandwich_covariance.S_hac_simple` (or `cov_hac`) with
  `weights_func=weights_uniform`, `nlags = h - 1`, on equal weights, as FABLE-C names it. Each
  floor on a seeded case from each side.
- **What would change it.** Evidence that users declare a horizon shorter than the true overlap
  (then lags past `h - 1` are not zero and Bartlett's reach is worth its bias): a measured case,
  not a possibility.

---

## F5. The prediction under a prior after a gap (GAP-02)

**Answer: adopt, as a statement about every term that does not decay.** TIME-RULES rule 3 lets the
shared part of the age be left out "because that part changes no fit". That is true of a system
whose every term scales with `W`; it is false of `(W S + ridge + tau D) beta = ...`, where `tau`
stands still while `W` falls. So under `prior_weight`, and under `ridge_scale="sum"` (an absolute
ridge beside a decayed Gram, the same structure), **the fit a row is predicted with is the
documented system at `W` decayed to that row.** Rule 3 then holds as written, and its exemption is
narrowed to the fits it is true of. Rule 8 is untouched: `weight_sum` is still the weight before
the row's own decay, and `min_weight` still reads it.

**Mechanism.** Not an extra solve: under those two settings take the scheduled solve at the read
(the first read after the fit falls due), with `W` at that row's clock; the machinery is the
window's (`FitAge::Due`, `settle_at`). A regular stream then pays nothing and the steady shift the
review measured (slope +0.824 against +0.794 at a step of 2) goes with the gap. Mark the fit due
as well when the clock alone has moved the data's share `W/(W + tau)` by more than the schedule's
share since the last solve; test that share, not the step, so a prior that is negligible either
way costs nothing.

- **When.** Before, if B1's slot holds it after GAP-01: the first row after every session open is
  predicted by a model the next row abandons (+0.908 against +0.115, *review*).
- **Outputs.** `ewridge` with `prior_from` or a column prior, or with `ridge_scale="sum"`: every
  row slightly under a short half-life, the row after a gap greatly, and every embargoed row up to
  the next learned one. No layout. The stored coefficients of a continued state differ, so **v73
  cases with a prior or a sum ridge need a rule-5 exception or the marked old rule.**
- **Test.** The review's `prior_gap.py` case against a numpy solve of the documented system at
  the decayed `W` (-0.161170); both sides of the share; `embargo = 10`; `ridge_scale="sum"`; and
  chunk invariance across the gap.
- **What would change it.** Nothing in the principle. A measured cost at the read on a wide
  prior bank, if the solve there cannot be shared.

## F6. The column prior under a per-row `label_clock` (GAP-01, mechanism only)

**Answer: the full fix.** The guarantee the docstring gives ("a value that holds a row's target
reaches no prediction before that target is known") is true exactly when a row's value is applied
only once every row that arrived no later than it is known. The running maximum of the label time
down the arrival order is that condition, stated as a condition. It is bounded by the rows inside
the longest delay, the bound the held rows already have.

Refusing the combination is the fallback if the slot cannot hold the fix, since rule 2 is a hard
rule. A warning alone is not an option. Refusal also blocks the one clean use (an upstream under
the same `label_clock`), so it is a stopgap and should say so.

A v73 state can be completed at load: a held row's running maximum needs only the label times of
the rows still held that arrived before it, since every released row is already known. What cannot
be undone is a value a v73 state already applied early. So no exception is needed unless a fixture
case has per-row delays and a column prior together (*verify* `held_prior_loader.rs`'s cases).

---

## F7. `ftrl` under a half-life (GLM-01)

**Answers.**

- **(a) Age `beta/alpha`: yes.** In FTRL-Proximal `1/eta_t = (beta + sqrt(n_t))/alpha` is the sum
  of the proximal weights, so `beta/alpha` is the weight of round 0's term,
  `sigma_0/2 |b - 0|^2`. The decayed objective discounts every round's term; leaving round 0's
  out makes it a ridge toward 0 that no row can outvote. Start `prox` at `beta/alpha` and drop
  `base` from the decayed rate. Continuous at `inf` (nothing ages, river's fit to the bit). No
  floor is needed after a gap that empties the sums: `zz` and `prox` fall together so the
  coefficient stands, and the next step is at most `alpha` a coordinate.
- **(b) Intercept out of `l1` and `l2`: yes, at every half-life.** A penalty on the level makes
  the fit depend on how the target is coded (a rate pulled to 1/2, a mean pulled to 0: the
  documented "5 settles at 4.65"), which is rule 1 of F2. `glm`, `expectile` and `ewridge` already
  leave it out. With (a) alone a 1% event still reads 3.1% at half-life 100 (*review*). The
  parity test with river keeps its meaning with `fit_intercept=False` and a column of ones.
- **(c) `standardize=True` as the default: yes** (reopens task 569). AdaGrad's step is the same
  size in every unit, which is the opposite of equivariance: a feature of spread 1e-3 needs a
  coefficient near 1e3 and gets there `alpha` at a time. `sgd` and `pa` already default to it.
- **(d) `l2` unset is 0, at every half-life.** Under decay the data's weight is bounded, so an
  absolute `l2` is a permanent prior of relative strength `(1 - lam) l2 / I`, `I` the coordinate's
  Fisher information a row. With (a), (b) and (c) in, `l2 = 1` still takes 13% of a slope at a 5%
  event and half-life 100, 22% at 50 (*derived*: `I/(I + (1 - lam) l2)`, `I = 0.0475`). `ftrl`
  needs no penalty to stay determined (the proximal terms do that), so the only principled unset
  value is none. Making it 0 only under a finite half-life would make `1e15` and `inf` differ.

**Which are the bug and which the rule.** (a) and (b) are what makes a click-rate model wrong at
its defaults (a 1% event read as 14.5%): before the release. (c) and (d) are pattern A applied; if
the pattern is adopted for this release they ride with it, and one move of `ftrl`'s defaults is
better than two. They end river's defaults being rheon's (river's stay reachable by setting them).

**One caution for the tests.** With no prior left, a rate whose memory holds one or two events is
not identified: `beta = 0, l2 = 0` read a 1% event as 0.48% at half-life 100 (*review*; 1.4
events in memory). That is the small sample, not a bias to fix with a penalty. Test where the
memory holds ten events or more.

- **Outputs.** Every `ftrl` under a half-life; under (b), (c), (d) every `ftrl` with an intercept
  or without the three settings given, `inf` included.
- **State.** No layout. A v73 state's `prox` lacks the aged `beta/alpha * p` and the state does not
  hold `p`: the loader takes it as 0, which is exact once the state is a few half-lives old and
  drops the damping early on a younger one. Outputs continue differently by design, so **v73
  decayed-ftrl cases need a rule-5 exception (the user's).** Under (c) and (d) the cfg stores the
  resolved values and pins a loaded state.
- **Test.** Intercept only, events at 1% and 5%, half-lives 1,000 and 10,000 (and 5% at 300),
  mean prediction within Monte Carlo error of the rate. Slopes at feature spreads 0.1, 1, 10:
  the same kept share. `half_life=inf`: river's `FTRLProximal` to the bit (the existing parity).
  Oracle for the decayed limit: statsmodels `GLM(Binomial, freq_weights = lam^age)` on the rows.
- **What would change it.** For (d): a use where `ftrl`'s `l2` default is relied on for stability
  at very wide `k`. Then give it a relative form (a share of the coordinate's own `n`), not an
  absolute 1.

## F8. `sgd`'s rate (GLM-03)

**Answer: adopt.** Under a finite half-life, `schedule="inv_scaling", power=1, learning_rate=1`:
the gain `1/(1 + lam n_eff)`, `1/t` over the first rows and `1 - lam` after. It is the gain the
model already gives its own level, and it is what makes `half_life` mean for `sgd`'s coefficients
what it means everywhere else (on standardized features LMS at step `mu` has a memory of `1/mu`
rows). With no half-life keep the constant.

*sim* (`misc.out`, k = 20, excess error over the noise in rows 200 to 2,000, 2,000 to 10,000 and
20,000 to 40,000):

| | constant 0.01 | the decay's gain | EW least squares, theory |
|---|---|---|---|
| H = 1,000, uncorrelated | 0.107, 0.115, 0.113 | 0.029, 0.008, 0.0067 | 0.0069 |
| H = 1,000, correlation 0.9 | 0.153, 0.127, 0.134 | 0.094, 0.044, 0.0087 | 0.0069 |
| H = 100, uncorrelated | 0.107, 0.115, 0.113 | 0.076, 0.077, 0.075 | 0.069 |
| H = 100, correlation 0.9 | 0.153, 0.127, 0.134 | 0.131, 0.084, 0.087 | 0.069 |

**The caveat is real and is the method's, not the rate's.** A first-order step converges along an
eigen-direction of size `l_i` in `1/((1 - lam) l_i)` rows. Where the truth lies along the weak
directions of strongly correlated features the new default is slower in mid-stream than 0.01
(*review*: 0.267 against 0.138 over rows 2,000 to 10,000 at H = 1,000, correlation 0.9; my truth
was drawn evenly and does not show it). Only a second-order method removes that, and the library
has one. Say so in the docstring: correlated features and a long half-life are `ewridge`'s case.

- **Before** (small): the model forgets in about 100 rows whatever `half_life` says.
- **Outputs.** `sgd` under a half-life with no rate or schedule given. The cfg stores the resolved
  rate and schedule, so v73 states are pinned; no exception.
- **Test.** Excess over the noise against `(1 - lam)(k + 1)/2` at k = 5, 20, 50 and H = 100,
  1,000, uncorrelated, within 15%; the correlated case as a named regression bound with its
  figure. Oracle: `ewridge` at the same half-life (the estimator it should track), and
  scikit-learn `SGDRegressor(learning_rate="constant")` for the path with no half-life.
- **What would change it.** The realistic sets of `ORACLE-COVERAGE.md` showing a worse tail error
  than 0.01 on most of them. Then keep `1 - lam` as the floor and slow the approach to it; the
  floor is the principle.

---

## F9. The shrinkage target (COV-01)

**Answer: the diagonal target, `(1 - s) S + s diag(S)`, with `s` computed on the correlation
matrix; the default for `ew_class` and for `ew_cov`.** `mu * I` stays as
`shrinkage_target="identity"`.

**Reasoning.** An estimator should be equivariant under the changes that leave its outputs'
meaning alone. `corr`, `partial_corr`, `mahal` and a discriminant are unchanged by a rescaling of
one feature, so the estimate behind them must satisfy `Sigma(D X) = D Sigma(X) D`. `mu * I` does
only when every feature shares a unit, which the model cannot know and the user can say. The
diagonal target leaves each variance alone and shrinks correlations toward 0 (Schaefer and
Strimmer 2005, their target D). It is what scikit-learn's
`LinearDiscriminantAnalysis(shrinkage="auto")` does (Ledoit-Wolf on standardized columns, scaled
back), which is the oracle `ew_class` should have had. *sim* (`misc.out`): the intensity on `R`
is the same number with one column in units of 1, 100 and 1e-4, and a correlation of -0.131 reads
-0.127 under the diagonal target at every unit against -0.126, -0.047 and -0.0001 under `mu * I`.

- OAS: the model's own intensity function called on `R` (`tr R = p`, `tr R^2` from the packed
  moments); no state. Use `shrink.rs`'s function, not a second transcription: my hand copy of
  Chen et al.'s Eq. 23 differs from the installed scikit-learn's by 8% in `s`.
- Ledoit-Wolf: the fourth moment of the standardized deviations, each row scaled at the variances
  before the row. One scalar sum in place of (or beside) `Fourth`.
- For `ew_cov` the flip moves a released default for specs that set `shrinkage` and no target.
  Rule 1 of F2 says flip. On features of one unit `mu * I` is the better estimator of the
  covariance itself (it shrinks the eigenvalues, which is Ledoit and Wolf's purpose), so the docs
  must point same-unit users to `"identity"`.

- **Before:** the docstring (its "same at every scale" is true of a common scale only), the
  option, and `ew_class`'s default. `ew_cov`'s default: with them if the user agrees.
- **Outputs.** `ew_class` under `shrinkage`; `ew_cov` under `shrinkage` with no target given;
  everything read from the shrunk matrix.
- **State.** The standardized fourth moment is a schema-74 field. A v73 state has no target in
  its cfg: the loader pins `"identity"`, and it continues to the bit. No exception.
- **Test.** Per-feature rescaling leaves `corr` to 1e-12 and scales `cov` exactly. Oracle:
  scikit-learn `OAS` and `LedoitWolf` on standardized columns scaled back (equal weights); and
  `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")` for `ew_class`. The
  `"identity"` parity tests stay as they are.
- **What would change it.** For `ew_cov` only: a measured count of released uses that rely on the
  eigenvalue shrinkage at the default. That is the user's call (below).

## F10. The default dependence measure (COV-02)

**Answer: `"mi_mm"`, negative readings left as they are; no p-value in this release.**

- The plug-in's bias under independence is `(B_x - 1)(B_y - 1)/(2 n_e)`, and the bin rule
  (`5 B^2 <= n_e`) holds it at 0.04 to 0.09 nats whatever the sample: a default that reads two
  independent columns as a Gaussian pair at correlation 0.3 to 0.4 (*review*). Miller-Madow costs
  no state and no variance.
- A corrected estimate of a quantity that cannot be negative must read below 0 about half the
  time at independence. Clamping it at 0 puts a bias back. Document that a negative value means
  no dependence found.
- The reference `2 n_e MI ~ chi2` holds for independent rows at equal weights. Under decay the
  Kish size is first order only, and on persistent features the effective sample is smaller still
  (TIME-03's fault in another place). An emitted p-value would be a test whose stated level is not
  its level. Offer the null mean and standard deviation after the release, once its level is
  measured under decay and persistence.

- **Before** (small). **Outputs:** `dependence` with `measures` unset. The cfg stores the
  measures, so v73 states are pinned.
- **Test.** Independent columns: the mean within 2 standard errors of 0 at windows 100, 300,
  1,000 and half-lives 50, 200, 1,000. Oracle: scikit-learn `mutual_info_score` on the same bins
  plus the occupied-cell correction; `scipy.stats.chi2_contingency(lambda_="log-likelihood")` for
  the G statistic at equal weights.
- **What would change it.** Nothing for the default.

---

## F11. The bandit's prior (CEN-01, with TREE-02)

**Answer: the prior is `ridge` pseudo-rows drawn from the pooled feature distribution, and the
width is in units of an estimated noise scale.**

- *The prior.* With the pooled running mean `m` and variance `v` of the context (pooled over arms:
  the context's marginal law does not depend on the arm, logged or chosen),

  ```text
  A_0 = ridge * [[1, m'], [m, m m' + diag(v)]]
  ```

  which is `ridge * I` on the standardized context `(x - m)/sqrt(v)`, written in the raw
  coordinates. It is unchanged by a rescaling and by a shift of any feature. The review's
  `ridge * diag(1, s_j^2)` is the same thing for centred features and is not shift-free
  otherwise; the cost is the same `2k + 1` doubles. `ridge` then counts rows, which is what
  "prior precision" already suggested, and `ridge = 1.0` becomes a sensible default.
- *Not decaying it is right.* Discounted LinUCB keeps its regularizer fixed; in row units one
  pseudo-row for ever is harmless. Only the unit was wrong.
- *Before it is identified.* A feature with no spread has no scale (F2, rule 3): its coordinate
  takes no prior and no coefficient, and the arms are pulled in turn until every `v_j > 0`.
- *The width (TREE-02).* Score `mean + alpha * sigma_hat * width`. `sigma_hat` by the one sigma
  rule of F1: the bandit already computes `h = z' A^-1 z` as its width squared, so the exact
  recursive residual `e^2/(1 + h)` is free here. The default `alpha` and the width under decay
  (TREE-10) are FABLE-B's F11; this answer fixes only that the prior and the width are one design
  and land together.
- `m` and `v` are read before the row and decay at the model's half-life, so chunk invariance and
  the zero-weight row hold as elsewhere.

- **Before:** at feature scale 1e-3 the default is a context-free bandit (*review*).
- **Outputs.** Every bandit whose features are not of unit spread and zero mean; unit-scale ones
  by the scale estimate's noise.
- **State.** `2k + 1` doubles a group and the sigma sums (schema 74). A v73 state's cfg has no
  marker: the loader pins the absolute `ridge` and it continues to the bit; no exception.
- **Test.** Slope ratio and regret equal across feature units 1, 1e-2, 1e-4 and across a shift of
  1,000; rewards times 1e-3 and 1e3 give the same pulls. Oracle: scikit-learn
  `Ridge(alpha=ridge)` on the standardized context, per arm, for the arm's coefficients.
- **What would change it.** Nothing in the principle.

## F12. `krls`'s width (CEN-02)

**Answer: a per-feature standardized distance with `gamma = 1/k` on it,
`exp(-(1/k) sum_j (x_j - y_j)^2 / v_j)`; the scales frozen once they are identified; the rows
before that teach the scales only.**

- *Per feature, not pooled.* scikit-learn's `"scale"` pools one variance over every entry; a
  price beside a return then gives the return no say, which is COV-01's fault again. Rule 1 of F2
  asks for each feature's own scale.
- *Frozen.* The dictionary's Gram, its inverse and the coefficients are all in one kernel; a
  width that moves afterwards makes them inconsistent and the rows to rebuild them are gone.
- *Frozen at a condition, not a count:* when each scale is identified, meaning the standard error
  of `ln v_j`, read from the feature's own fourth moment, is at most 1/4. That is the constant the
  `glm` level already uses for "identified" on a log scale, so the library has one such number,
  not two. Gaussian features reach it at 32 Kish rows, features with kurtosis 9 at 128.
- *Before the freeze* no atom is admitted and the prediction is withheld `not_identified`. No
  buffer, so the state stays bounded; what is lost is those rows' part in a dictionary of at most
  `max_atoms`.
- *How much precision matters.* *sim* (`misc.out`; kernel ridge on Friedman's first problem,
  ridge tuned): the test error at width multipliers 0.5, 0.8, 1, 1.25, 2 is 1.16, 1.24, 1.30,
  1.39, 1.71. An error of 25% in the scale costs about 6%; the convention itself (`m = 1`) sits
  19% above the best width tried. So 1/4 is not the weak point.
- A `gamma` the user gives stays absolute (rule 4). The health fields for the two silent ends
  ("no admission", "cap reached at once") are worth having either way: after the release.

- **When.** The default predicts the mean off unit scale and says nothing, which is a before by
  the triage's test. The fix is medium and PLAN 701 will study this model's defaults after the
  release. If B10 has no room: a `ReadinessWarning` when the dictionary holds one atom after the
  scale is known to be far from 1, or reaches the cap within its first `max_atoms` rows, and the
  fix with 701. That stopgap is honest; leaving it silent is not.
- **Outputs.** Default `krls` on features not of unit spread (today: the mean).
- **State.** `3k + 1` doubles (weight, means, variances, fourth moments), a frozen flag; schema
  74. A v73 state's cfg holds its resolved `gamma`: pinned, no exception.
- **Test.** Atoms and tail error equal across spreads 1e-3 to 1e3 and across mixed units; both
  sides of the freeze. Oracle: scikit-learn `KernelRidge(kernel="rbf", gamma=1/k)` on the columns
  standardized by the frozen scales, over the window.
- **Taste.** The 1/4 (at 1/8: 128 Gaussian rows withheld, an error of about 3% from the scale).

---

## F13. `glm`'s first rows (GATE-01), in the light of slot 7 and ANSWERS-1 Q1, Q2, Q6

**Answer: both of the review's repairs, each with one change.**

**Principle.** The gate's reading, `rho x'(G + P)^-1 x`, is the sampling variance of the fit of
the rows seen. It describes the estimate in hand only where that estimate is that fit. Two things
tell the model it is not, and both are its own evidence:

1. *The start.* `eta = 0` is a level of 1 in the target's units: an absolute constant compared
   with data (F2). A Gamma target is free of its unit in every other respect, and the capped
   recursion then needs about `ln(mean)` rows to arrive.
2. *A cut step.* The cap is 1 on the row's own `eta`; the gate's limit is a standard error of 1
   on `eta`. A step cut by the cap says the fit disagreed with a row by more than the gate allows
   an error to be.

**(1) Start the waiting recursion at `g(y_bar)`, at the gate's own limit, not at 1/4.** The level
mechanism exists (`wait_row`, `identify`: the first Fisher pass from `beta_0 = (g(y_bar), 0, ...)`,
read from sums) and is the refit's own start, so three paths begin at one point, as the review
says. But the no-refit path waits for a standard error of 1/4 because there the start is a
commit: its curvature stays in `G`. ANSWERS-1 Q2 item 3 is the distinction: a commit needs
precision, a served row leaves nothing behind. **While a refit is pending nothing is committed**
(the refit replaces all the start leaves), so the level should wait only as long as the gate would
withhold every row anyway: until the standard error of `g(y_bar)` is at most `max_se` (1 by
default), with the dispersion at its upper bound as the level reads it now. At 1/4 a Gamma waits
64 rows at the median (the module docs' own figure), which is the whole stretch before the commit
at three features; at the gate's limit it waits a few rows and the Poisson with a mean above 1
waits for its first positive target. The no-refit path keeps 1/4.

**(2) While a refit is pending, a row is not identified if the last learned step for its target
was cut by the cap.** One flag a target, set and cleared in the learn step, saved (chunk
invariance). Scope: only while `refit.done` is false. Not under a refit given up for budget (the
cap is then for good and the flag would withhold a row after every event), and not under the
user's `max_step`, which is a bounded-influence device: a cut there speaks of the row, not the
fit. On a rare-event stream the cost is one withheld row after each event until the commit.

**Why both.** (1) removes the dependence on the unit: the review's "Gamma, 1" row is (1) emulated,
0 rows off by a factor e at the median and 3 at worst, against 39 and 49. But "Poisson, 1", where
the start is already the level, still shows 12 rows at worst: slopes far from 0 leave cut steps
after a good level. (2) covers those. It is the same principle as ANSWERS-1 Q6's far target ("the
gate seeing a damaged fit; keep it"), and consistent with Q1 (a row no row has spoken for is not
identified) and with GATE-05 (no weight is not identified; slot 7 still answers true there).

**What slot 7 changes and does not.** Its dispersion (the deviance's bound over Pearson's floor)
and its decayed reading make the reading honest for a converged fit; they cannot see a
non-converged one, and `identified_at_mut` still returns true while a level waits (harmless: the
bank names those rows from `level_waits`). So GATE-01 stands after slot 7 merges, as the triage
says, and B7 builds on it.

- **Before** (a Poisson of mean 1e6 serves 28 rows off by more than a factor e, *review*; and the
  docstring's "the predictions before the refit are sound" is false as written).
- **Outputs.** The rows before the commit of every `glm` with a refit, every family: `pred`,
  `resid`, `withheld_reason`, `se_eta`. The fit after the commit is unchanged (the refit runs from
  its own start).
- **State.** The flag (schema 74) and the level's sums under a refit; a state saved while the
  buffer fills differs. `glm`'s v73 cases already changed under PLAN 607 and 693; the worker adds
  these to whatever those cases' rule-5 standing is, and none is needed for states past their
  commit.
- **Tests.**
  - Unit equivariance, exact for the Gamma: the target times 1e-6, 1, 1e6 gives the same served
    rows and the same `log(pred) - log(c)`. This is the test that fails today.
  - Calibration: over the rows served before the commit, the realised squared error of `eta`
    over the reading, by bins of the reading, at Poisson and Gamma means 1, 20, 500, 1e4, 1e6; no
    bin above 2. Oracle for the fit of the rows seen: statsmodels `GLM`.
  - The flag: both sides (a step just under and just over the cap), and a rare-event stream's
    count of withheld rows equal to its events before the commit.
  - Chunk invariance across the flag and across the level's identification.
- **What would change it.** For (2): the calibration with (1) alone showing no bin above 2 on the
  Poisson with large slopes. Then (2) is not needed and should not be added. Run (1) first.

## F14. The schedule under `inf` and `lam` (CEN-04, principle only)

**Answer: yes, one schedule.** The share rule compares the weight learned since the last solve
with the weight held and never reads the half-life. Two spellings of one model must be one model
(`lam = 0.5^(1/H)` is `half_life = H`: rule 1 of F2), and a default must be continuous in its
parameters (`1e15` and `inf` are the same fit to the last bit of the Gram). Per-row parity with
recursive least squares is a choice a user can ask for with `max_rows_between_solves = 1`; it is
not a reason for the default, and it does not explain `lam` at all.

It does not interact with F1's gate: below 72 rows the share is under one row and every row
solves, so the warm-up is unchanged.

When is the user's, on the triage's figures (2.4, 4.5, 8.7 times faster at 5, 20, 50 features;
predictions within 0.09 of the estimation error rms, 0.23 to 0.31 at most). The schedule is in the
cfg, so no state question arises. If B4 or B5 is in those lines anyway, it is three lines.

---

## For the user: taste and cost, with figures

1. **F1, the conservative band.** Candidate 2 withholds steady fits with `0.44 < H/edf < 0.69`
   whose true inflation is 1.26 to 1.41. Serving them needs `S_3` (one f64 a decay instance, a
   seed at load, 1 adversarial profile in 812 opened early at a true 1.33). Recommended: ship
   candidate 2; add `S_3` only if such a spec exists.
2. **F4.** Nothing beyond FABLE-C's own item: truncated at the horizon (both files) against the
   review's trapezoid, which is safer only where a horizon is declared too short. The gain is 0.84
   to 0.92 of the true SE at 4,000 rows; the truncated meat is indefinite on 24 to 86% of streams
   at ten or fewer blocks with three features, which is what the Bartlett floor is for.
3. **F7 (c) and (d).** `ftrl`'s `standardize=True` and `l2 = 0` when unset: river's defaults stop
   being rheon's. Without (d) a slope on a 5% event at half-life 100 keeps 87%.
4. **F9, `ew_cov`'s default target.** Flipping it moves a released default for every spec with
   `shrinkage` set and no target. Not flipping leaves a correlation of 0.9 read as 0.14 at a unit
   ratio of 100 for anyone who does not read the note.
5. **F12.** The 1/4 (32 Gaussian rows withheld at each start), and whether `krls` gets the fix
   now or a warning now and the fix with PLAN 701.
6. **F14.** As triaged.
7. **Rule-5 exceptions these answers need** (each the user's; the alternative in each case is the
   eighth exception's marked old rule): F5 (v73 cases with `prior_weight` or
   `ridge_scale="sum"`); F7 (v73 decayed-ftrl cases); F13 (glm states saved before their commit,
   with PLAN 693's). Pinned by the loader or a flag with no exception: F1's sigma (the flag), F2,
   F8, F9, F10, F11, F12. None: F1's gate, F3, F4 (as FABLE-C's answer 2 has it), F6
   (reconstructed at load, unless a fixture has per-row delays with a column prior), F14. F5 and
   F7 could take a flag in the same way (old files keep the old solve point; old files keep the
   fixed `beta/alpha`) if the user prefers no exception; the cost is old states that never get
   the fix.

## Not asked, found on the way

- The review's EWR-01 text says the per-row identification rule lacks a `1/(1 - h)` factor. It
  does not (F1). No change is needed there.
- `se_coef` and every reader of `sigma` must read `eps_t sqrt(S)`, never `sqrt(S)` alone: under
  candidate 2's bound `sqrt(S)` is 31% low at half-life 5 with 10 features (F1).
- A hard window shorter than `2 k_total + 1` rows stops serving at the default under F1. The
  readiness warning for a weight that "tops out below the floor" should cover it in the same
  words.
- Under F2's relative ridge a flat feature has a penalty of 0 and must take the dropped-column
  route. Today the absolute ridge hides that case; it should have a test of its own.
