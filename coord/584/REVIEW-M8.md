# REVIEW M8: `glm` and `expectile`

Code read at `rheon/main` 3d174eac1: every line of `crates/rheon-core/src/glm.rs` and `expectile.rs`, the parts of
`family.rs` and `clock_span.rs` they call, the wiring (`stream/model_cfgs.rs` `glm_cfg` / `expectile_cfg`,
`spec/models.rs`, `bank/refit_release.rs`, `bank.rs` `reserve_refits`, `bank/refusals.rs`), both Python builders
(`_spec_glm.py`, `_spec_expectile.py`), the MODELS / OUTPUTS / FEATURES rows and the CHANGELOG entries. The eleven Rust
test modules and the Python tests were read for coverage (every test's claim and what it asserts; the adaptive tests,
the three `should_panic` tests and the oracle designs line by line), not every arithmetic line of every helper. No build
was run. Numbers marked *replica* come from numpy re-implementations of the Rust formulas, kept with their outputs in
`.claude/coord/584/M8-evidence/` (`glm_replica.py`, `exp*.py`, `*.out`); they are not the Rust build's numbers. The
replica's commit rows were checked by hand against the Rust arithmetic for the 16-row case (M8-3).

## Verdict

The recursions are right: I re-derived the Fisher step, the decay identity, the log link's target guard (its root is
the row's exact proximal step, along the Fisher direction by Sherman-Morrison), the inverse and power links' exact step
and both of its roots, the expectile's one pass and its exact refit, and found each as the code has it. Hard rules 2,
3, 8 and 9 hold in both models, and the state checks on load are thorough. The weak parts are the defaults, which the
oracle tests never leave their comfortable design to probe (unit-scale features, means near 1.6, balanced 0/1 targets,
levels to 0.95). Three defaults fail on ordinary data: the ridge is an absolute number in the features' units in both
models, so a feature with a spread of 0.01 or 0.001 is all but ignored for tens of thousands of rows; `glm` penalizes
its intercept, which biases a rare-event rate upward by a factor of 1.6 at 10,000 rows; and the adaptive refit that
replaced the 200-row default (PLAN 587) commits where the ridge, not the data, makes every leverage small (at 16 rows
on an intercept-only rare-event stream, worse than the default it replaced), commits on a "decay plateau" with no
decay, and in `expectile` at a tail level commits with half a dozen rows above the fit. The adaptive default also
reserves the whole 256 KB cap for every group, so a panel wider than 1,280 groups leaves the rest with no refit. The
default configuration of both models has no state fixture, no golden and no contract case.

Counts: BUG 3, PRINCIPLE 7, TEST 2, DOC 2, USER 0.

## Findings

### M8-1 PRINCIPLE: the default ridge is an absolute number in the features' units, in both models
`crates/rheon-core/src/glm.rs:14-15, 700-708` (`G + R I`), `stream/model_cfgs.rs:2187` (`ridge` 1.0);
`expectile.rs:1521-1526` (`pen = ridge · W/S` on each slope), `stream/model_cfgs.rs:182` (1e-6);
`python/rheon/_spec_glm.py:83-85`, `_spec_expectile.py:60-66`.

What is wrong. `glm` adds `R = 1` to the diagonal of `G = Σ w W x̃x̃'`, which for a feature of spread `s` grows as
`n W s²`; `expectile` adds `1e-6 · W/S` to the mean-form Gram, whose slope entry is about `s²`. Neither reads the
feature's scale, and neither model has `standardize`. The `glm` docstring says the default "moves the fit by a small
share of a standard error next to a few hundred rows"; that holds only where `s` is near 1. The module docs warn about
the target's units under the inverse and power links and say nothing of the features' under any link.

Failure (replica; the penalized batch fit the recursion tracks is the same number, so this is the formula, not the
recursion). Poisson, `ln μ = 0.5 + 0.3 z`, the feature handed as `x = s·z`; the fitted effect per unit of `z`, truth 0.3:

| `s` | 2,000 rows | 20,000 rows | 200,000 rows |
|---|---|---|---|
| 1 | 0.296 | 0.304 | 0.302 |
| 0.01 | 0.076 | 0.236 | 0.293 |
| 0.001 | 0.001 | 0.010 | 0.077 |

`expectile`, `y = 1 + 2z + ε`, `x = s·z`, 4,000 rows, default ridge, effect per unit of `z` (truth 2.0): `s = 0.01` 1.96
(τ 0.5) and 1.91 (τ 0.9); `s = 0.001` 0.67 and 0.40; `s = 1e-4` 0.010 and 0.005. A one-minute return has a spread near
5e-4. Under decay the `glm` penalty fades only as the fit stops moving, and with `G ≪ R` each step is `1/R` of a Newton
step, so by the recursion's own form the coefficient closes about `W x²/R` of its gap a row: at `s = 0.001`, an
e-folding of several hundred thousand rows, whatever the half-life (derived, not simulated).

First principles. A penalty whose stated job is "keep every solve defined" must not depend on the units a column is
written in: the fit of `x` and of `1000 x` should predict the same. `R` should be `R` pseudo-rows in each feature's own
units: `R · m_i` on slope `i`, `m_i` the weighted mean square of feature `i` (k numbers, shared by the targets); in
`expectile`, `ridge · (W/S) · G_ii`, which the mean-form Gram already holds (a feature that is always 0 has no column and
takes coefficient 0). Then "`R = 1` is one pseudo-row" is true at every scale and the docstring's sentence holds.

Fix. Scale each slope's penalty by that feature's running mean square in both models (`glm`: k numbers of state, free
before the release since no release wrote a `glm` state); add a units row to both oracle suites (M8-11). The same
absolute 1e-6 is `quantile`'s default (`model_cfgs.rs:1770`, another part).

### M8-2 PRINCIPLE: `glm` penalizes the intercept, which biases the level toward `η = 0`
`glm.rs:49-50` ("The intercept is penalized with the slopes"), `:700-708`, `:1585` (the refit's `−R b` on every
coefficient); PLAN 500 ("the intercept penalized").

What is wrong. `R/2 · β₀²` pulls the intercept toward 0: a mean of 1 under the log link, a rate of 1/2 under the logit.
The pull is `R β₀ / (Σ w W + R)` in `η`. `ewridge` ("D = I minus the intercept slot"), `expectile`, glum, scikit-learn
and glmnet all leave the intercept out; the glum oracle has to be run with `fit_intercept=False` and a column of ones to
match (`tests/test_second_opinion_glm.py:119`). The module docs say that under the log link "a change of units moves
the intercept by its log alone"; the penalty on that intercept is exactly what the units then change.

Failure (the penalized optimum at the expected counts, closed form, `exp5_intercept_ridge.py`). An intercept-only fit:

| stream | rows | predicted mean over the true | shift in SEs |
|---|---|---|---|
| binomial, rate 0.1% | 10,000 | 1.64 | 1.57 |
| binomial, rate 0.1% | 100,000 | 1.07 | 0.66 |
| binomial, rate 1% | 1,000 | 1.42 | 1.13 |
| Poisson, mean 0.001 | 10,000 | 1.64 | 1.57 |
| Gamma, log, target in units where its mean is 1e6 | 300 | 0.956 | −1.10 |
| Gamma, log, mean 1e-8 (a variance) | 300 | 1.065 | 1.55 |

Click, default and fraud rates are the ordinary binomial case. The same pull sets the refit's fit of its first rows far
above a rare rate, which is what M8-3 then freezes into `G`.

First principles. The reason given for it, "R keeps every solve's G + R I positive definite, the first row's included",
does not need the intercept: with the slopes alone penalized, `v'(G + R D)v = 0` needs `v_s = 0` and `v₀ x̃₀ = 0`, so the
system is positive definite from the first learned row. Two places do read the intercept's ridge and need their own
answer: a refit of rows that are all zeros (the unpenalized intercept runs to the clip), and `prox_learn`'s solve before
the row from `G = 0` after a given-up refit (its `q` along the intercept is then infinite and the root is `g(y)`).

Fix. Leave the intercept out of the penalty, as every sibling does; for the all-zero refit and the empty `G`, hold the
intercept by a weak pseudo-observation at the family's own scale rather than a pull to `η = 0`. If the penalty stays,
the docstring's ridge paragraph must state the bias in these terms. `glm` is unreleased, so the move costs fixtures only.

### M8-3 BUG: the adaptive refit commits where the ridge, not the data, makes every leverage small
`glm.rs:249` (`ADAPTIVE_MIN_INIT`), `:1149-1160` (the rule), `:1765-1774` (the schedule); PLAN 587 A6.

What is wrong. The rule reads `h_i = c_i x̃'(G + R I)⁻¹x̃`. Where `Σ w W` is small beside `R`, `(G + R I)⁻¹ ≈ I/R` and
every `h_i ≈ W |x̃|²/R` is small because the penalty holds the fit, not because the rows do. The rule passes, the
start's cap is lifted, and the recursion goes on from a fit whose `μ` is far too large (pulled toward `η = 0`, M8-2);
the rows after it enter `G` at that `μ`'s weight, the "starved for good" case the module docs describe. Then the first
check's row, 16, is the commit row: a fixed row count deciding the start (CLAUDE.md, "No row counts").

Failure. Binomial, rate 0.09%, intercept only: at 16 rows (all zeros) the refit gives `β₀ = −1.97`, `W = 0.108`, `G =
1.73`, `h = 0.040 ≤ 1/16`, `edf = 0.63`, `n_kish = 16 ≥ 10.1`: committed (checked by hand against the Rust lines).
Replica, gap to the penalized batch fit in its SEs, median of 8 seeds (max):

| stream | rule | commit row | 20,000 rows | 200,000 rows |
|---|---|---|---|---|
| binomial 0.09%, intercept only | as coded | 16 | 5.30 (5.44) | 7.12 (7.67) |
| | `refit_rows = 200` (the default before 587) | 200 | 2.89 (2.99) | 3.17 (3.88) |
| | ridge's share ≤ 1/16 as well | 8,192-16,384 | 0.01 (0.33) | 0.22 (0.83) |
| Poisson mean 0.007, intercept only | as coded | 16 | 2.36 (2.88) | 1.21 (1.82) |
| | ridge's share ≤ 1/16 as well | 2,048 | 0.06 (0.26) | 0.04 (0.17) |
| binomial 0.09%, 3 coefficients | as coded | 256 | 2.74 (3.23) | 3.67 (3.85) |
| | ridge's share ≤ 1/16 as well | 8,192 (the cap) | 0.30 (0.46) | 0.63 (0.85) |
| Poisson mean 0.0025, 3 coefficients | as coded | 256 | 1.85 (2.50) | 1.33 (2.00) |
| | ridge's share ≤ 1/16 as well | 4,096-8,192 | 0.18 (0.44) | 0.16 (0.51) |

On the binomial rows the gap in SEs grows with the rows, against the docstring's "shrinks as 1/n" (`_spec_glm.py:304`,
MODELS.md:2204). At a rate of 1% and 3 coefficients the default is 0.68 SE (max 1.33) at 20,000 rows; on the oracle
suite's design (mean 1.6) the two rules commit at the same row and nothing moves.

First principles. "Determined" must mean determined by the data. The ridge is `k` pseudo-rows `√R e_i`, and the same
standard applied to them says no pseudo-row holds more than 1/16 of its own coefficient: `max_i R [(G + R I)⁻¹]_ii ≤
1/16`, which the check's factor gives for `k` more forward solves (`edf_of` already does them for the bulk). Waiting
longer exposes a second defect: each check fits its rows to convergence and, where the rule fails, throws the fit away
(`glm.rs:1156-1160`), so the rows until the next check are the capped recursion's from `β = 0`. With the stricter rule
alone the fit at 2,000 rows was 3.34 SE off while it waited (0.93 as coded). Keeping the check's `G` and `β` while the
buffer goes on filling costs nothing, and the commit is unchanged by it to the bit (the `glm` refit starts from
`g(ȳ)`, not from `β`; replica: coefficients equal). Binomial 0.4% and Poisson 0.007, 3 coefficients, 6 seeds:

| rule | gap at 2,000 / 10,000 / 50,000 rows, median SE | deviance of the first 10,000 predictions over the truth's |
|---|---|---|
| as coded | 0.93 / 1.18 / 0.95; 0.48 / 0.59 / 0.36 | 1.096; 1.095 |
| ridge's share, fits kept | 0.16 / 0.11 / 0.15; 0.17 / 0.19 / 0.18 | 1.065; 1.056 |

Fix. Add the ridge's-share condition to `primary` and `bulk_settled`, and on a failed check install the check's fit
and keep buffering. With M8-1 and M8-2 fixed the penalty holds less and the condition passes sooner. Tests: a
rare-event stream on both sides of the new condition, and the 16-row case.

### M8-4 BUG: the "decay plateau" commits with no decay, on heavy-tailed weights
`glm.rs:291-294, 1154-1155`; `expectile.rs:153-154, 1705-1706`.

What is wrong. The plateau is `n_kish ≤ 1.15 · n_kish at the last check`, `n_kish` read from the buffered weights
`v = w · decay`. It never asks whether anything decays. One heavy row arriving in the second half of a doubling lowers
`n_kish`, and the rule reads "the buffer has plateaued".

Failure (replica, `exp7_claims.py`; Poisson, 3 coefficients, `half_life = inf`, weights lognormal of log-spread σ, 40
seeds): σ = 1.5 commits by the plateau on 15 seeds, at as few as 32 rows, the fit's largest leverage a median 0.41
(max 0.73) against the cut of 1/16; σ = 2, 31 seeds, median 0.48 (max 0.87); σ = 2.5, 38 seeds. Trade sizes and
exposures used as weights have σ between 1 and 2.

First principles. A plateau is a statement about the clock: the rows held at the last check have lost their weight, so
more rows will not add to what the buffer holds. Under pure decay the coded test is exactly "those rows' weight has
fallen to under 7.5% of what it was" (`(1 + D)²/(1 + D²) ≤ 1.15` gives `D ≤ 0.075`). State it that way: the product of
the decay factors since the last check, one number a target in place of `prev_n_kish`, which no weight can move and
which is 1 with no decay.

Fix. Replace the Kish comparison by the decay since the last check in both models; test both sides (a heavy-tailed
weight stream with no decay does not commit by it; a half-life of 5 rows does).

### M8-5 PRINCIPLE: at a tail level `expectile`'s adaptive rule commits with a handful of rows above the fit
`expectile.rs:1697-1711` (Kish of the raw weights; the bulk rule with no third condition).

What is wrong. The fit's weights are `c = v · a`, `a = τ` above the fit and `1 − τ` below. At `τ = 0.99` the 1-3% of
rows above it weigh 99 times the rest, and they are the fit. The rule (a) counts the effective sample from `v`, which
the sides do not enter, and (b) lets up to 5% of rows sit above half the leverage cut as "outliers the bulk also
determines"; at a tail level those rows are by construction a few percent, so the bulk rule always passes. `glm`'s
third condition (the bulk determines half of `edf`) was not carried to `expectile`, and would not help: under a ridge
of 1e-6 the bulk's `edf` alone is `k` whenever it has rank.

Failure (replica, `exp3_expectile.py`, `exp3b_expectile_kept.py`; 3 coefficients, exponential noise, no decay; gap of
the fitted values to the exact batch expectile in the tests' yardstick `RMS · √(p/n)`):

| `τ` | rule | commit row, rows above the fit | 500 / 2,000 / 8,000 / 20,000 rows, median (max at 20,000) |
|---|---|---|---|
| 0.99 | as coded | 128, 6 | 2.29 / 1.89 / 2.02 / 1.73 (6.42) |
| 0.99 | Kish of `v·a`, fits kept | 1,024, 30 | 0.69 / 0.59 / 0.84 / 0.98 (4.28) |
| 0.999 | as coded | 96, 3 | 7.09 / 8.16 / 12.7 / 19.5 (28.0) |
| 0.999 | Kish of `v·a`, fits kept | 8,192 | 3.78 / 1.30 / 0.56 / 1.01 (4.02) |

At 0.999 the default's gap grows with the rows. (By the Kish count of its weights the expectile's own sampling
error at 0.999 is roughly 15 yardsticks, so 19.5 is roughly 1.3 of its SEs, and the fix leaves under 0.1.) At `τ ≤ 0.9` the two rules commit at the same row.

First principles. The effective sample of a weighted least-squares fit is the Kish count of the weights it uses,
`(Σ c)²/Σ c²`. With that count in `n_kish ≥ 16 · edf` the rule waits for about 16 rows per coefficient on the heavy
side, which is the identifiability condition at a tail. As in M8-3, the check's exact fit must be kept while the
buffer fills (without it the fit at 8,000 rows was 32.8 yardsticks off while it waited).

Fix. Kish of `v · a` in both conditions; install the check's fit and sums on a failed check. Tests at 0.99 and 0.999.

### M8-6 PRINCIPLE: the adaptive default reserves the whole cap for every group: 1,280 groups, where 587's predecessor admitted about 42,000
`glm.rs:830-833`, `expectile.rs:1257-1260` (`refit_reservation` = `adaptive_cap_rows`), `spec.rs:130` (320 MiB),
`bank/refit_release.rs:8-11`, `bank.rs:1723-1744`.

What is wrong. A group reserves the most its buffers can hold. Under the adaptive default that is `max_state_bytes`,
262,120 bytes at any feature count, where the 200-row default reserved `8 · 200 · (k + 2)`, 8,000 bytes at 3 features.
The 37th exception returns a reservation on the row the refit runs, which helps groups that arrive later. In a panel
every group's first row comes before any refit has run, so group 1,281 and every one after it gives its refit up for
good: under the log and logit links it keeps the start's cap of 1 for life, and in `expectile` it has no refit at all
(replica, `τ = 0.99`: 4.8 to 8.3 yardsticks without one against 0.5 to 1.3 with). The same holds for a spec that can
restart a group (`restart_after_step_back`, `drift_action="reset"`, ...), which keeps every reservation, and for groups
that go quiet before their refit runs. A panel of 3,000 symbols is ordinary here. What the buffer actually holds at
its commit is 256 to 512 rows at 3 to 5 coefficients (10 to 28 KB): the reservation is 10 to 25 times the use. One
notice is raised a bank, and `refit_given_up` counts them; the docstring gives no way to know that the default admits
1,280 groups.

First principles. The budget bounds memory held at once. The buffer grows by doubling, so its need is known at each
doubling: reserve the next doubling when it is asked for, in row order, and commit at the rows held when a doubling is
refused (the at-cap path already does exactly that). That bounds the same memory and admits every group to at least a
first check. It needs the row-order machinery of `refit_release.rs` at each doubling, not only at a group's first row.
A smaller step that needs none: an adaptive buffer's own cap in rows per coefficient, so the reservation scales with
`k` (replica: the rule passed at 256 to 512 rows for 3 to 5 coefficients on the ordinary designs; at 21 coefficients
the Poisson design ran to the 256 KB cap, 1,489 rows, before it passed).

Fix. Reserve by doubling, or cap the adaptive buffer by the coefficients; state the groups the default admits in both
docstrings. Add a test of a panel wider than the budget under the default spec.

### M8-7 PRINCIPLE: `expectile` at `τ = 1/2` buffers, reserves and refits for nothing
`stream/model_cfgs.rs:167-175`, `expectile.rs:191-204` (no `τ` in the default), `expectile.rs:1017-1026`.

At `τ = 1/2` every side weighs 1/2 and the one pass is the decayed least-squares fit to rounding (the module docs; the
test `at_one_half_one_pass_is_the_decayed_least_squares_fit`). The default still buffers up to 256 KB a group, reserves
it against `refit_budget`, and runs the leverage checks; the refit it commits changes last bits only. So a mean fit
over more than 1,280 groups raises the "gave its refit up" warning for a refit that does nothing. Fix: the default
refit is off at `τ = 1/2`, as it is under a window; an explicit `refit_rows` still runs.

### M8-8 TEST: the default configuration of both models has no state fixture, no golden and no contract case
`crates/rheon-core/tests/golden.rs:558, 582, 1321, 1346`, `golden_structured.rs:815, 895`, `cases/mod.rs:960, 6045`,
`model_contract/lower_floor.rs:600, 678` (every case sets `adaptive_refit: false`); `tests/state_fixtures/` (no file
holds `adaptive_refit`, `tried` or `prev_n_kish`); `lib.rs:1167` (schema 72, no note of the three fields).

PLAN 587 added `GlmCfg::adaptive_refit` / `ExpectileCfg::adaptive_refit` and the refit's `tried` and `prev_n_kish`,
all skipped when at their defaults, so no existing fixture's bytes moved and none was added. Hard rule 5 asks a fixture
to freeze every form a layout can take and a test to hold the new forms non-empty. The one state test is
`adaptive_refit_doubles_plateaus_caps_and_roundtrips`'s in-process save and load at row 20. The model contract (the
zero-weight probe, the `n_eff` recursion, the refusals, predict-is-the-step) never runs the configuration every bank
spec gets. Fix: fixtures `glm_adaptive` and `expectile_adaptive` saved between two checks (so `tried` and
`prev_n_kish`, or what M8-4 replaces it by, are non-zero) with the non-empty-forms entries; a contract case and a golden
row at the default; a schema note.

### M8-9 BUG (low; three kept `should_panic`s): each fix is free now and costs a loader or an exception after the release
`glm/review_tests.rs:493-535` (GLM-4 (1): the score `W (z − η)` keeps two digits at `η = 30`; GLM-4 (2): the binomial
weight `μ (1 − μ)` keeps three), `expectile/review_tests.rs:472-512` (EXP-2 (2): the one pass loses a feature at a
level of 1e6 with a spread of 1e-3; "only a state that keeps the features' centred moments fits it, a layout change").

Each is recorded as "a confirmed defect whose fix is the user's to allow", because the fix moves last bits or the
layout. Neither model has a released state (2.0.0 was schema 67; exception 36 dropped the kept `glm` states on that
ground). So today each fix costs regenerated fixtures; after the release the same fix is a rule-5 exception or a loader.
The closed-form score (`w μ^(1−p) (y − μ)` under the log link, `w (y − μ)` under the logit, with no `z`) and the weight
`e^−η/(1 + e^−η)²` are also fewer operations. The centred moments are what M8-1's fix keeps anyway (a feature's mean
square beside its mean). Fix all three with M8-1 and M8-2 in one move of the `glm` and `expectile` outputs.

### M8-10 PRINCIPLE (low): the log link's guard makes a row's step fall as its target rises, at the threshold
`glm.rs:1246-1259`. The parked question "the exact step below `p = 2`" (PLAN, parked GLM questions) with a new argument.

The guard fires where the Fisher step passes `ln y` and then lands on the proximal root, which is strictly short of
`ln y`. At `η = 0`, `q = 1` (replica): a Poisson target of 3.509 moves `η` by 1.255, and one of 3.516 moves it by
0.945; for the Gamma 1.255 and 0.717. At `q = 0.05` the drop is from 4.7 to 3.6 near `y = 110`. A row's influence
should not fall as its target grows. The Fisher step is one Newton pass on the row's own proximal equation from `η`,
and for `p ≤ 2` that equation is convex, so the pass overshoots the root on every upward row; the exact root on every
upward row is the continuous, monotone answer, and it is the step the guarded rows already take. Its cost is a root on
upward rows (4.4 passes on average where the guard fires), and it moves every log-link output, which is free before
the release. Above `p = 2` the row's deviance is not convex in `η` and the guard's bracket `(η, ln y]` is the right
domain. I class this PRINCIPLE rather than USER because the answer is determined; what remains the coordinator's is
whether to spend the per-row root, which needs the x86 and arm64 timing 581 left undone.

### M8-11 TEST: the oracle suites never leave the design the defaults were tuned on
`tests/test_second_opinion_glm.py:47-70, 296-331`, `tests/test_second_opinion_expectile.py:94-226, 299-315`,
`glm/tests.rs:700-806`, `glm/mutant_tests.rs:598-617`, `expectile/tests.rs:704-789`.

- Every `glm` oracle design has unit-scale features, an intercept of 0.5 (0.2 for the binomial) and means near 1.6; no
  rare-event stream, no feature in small units, no target whose mean is far from 1 under the log link. M8-1, M8-2 and
  M8-3 are invisible to all of them. The docstring's 0.47 / 0.20 SE figures are that design's.
- `expectile`'s refit is checked to `τ = 0.95` and its one pass at 0.1, 0.5 and 0.9, only under decay and only with
  `refit_rows` given: the default (adaptive, no decay) is checked against no batch fit at any level, and no test runs
  `τ ≥ 0.99`, where a tail model is used.
- The adaptive rule's primary condition (`h_max ≤ 1/16`, `n_kish ≥ 16 · edf`) and the plateau ratio have no test on
  both sides of their thresholds; only `bulk_settled` has (`mutant_tests.rs:604`). The two
  `adaptive_refit_doubles_...` tests assert `done` and `(16..=512).contains(&learned)`.
- `glm/tests.rs:702` says the commit "matches batch IRLS on those rows"; nothing asserts it. Hold the committed `β`
  and `G` to `batch()` by the oracle's LU, as `the_refit_is_the_batch_fit_of_its_rows` does for a count.
- `expectile`'s adaptive commit has no such check either, and its bulk rule no unit test.

### M8-12 PRINCIPLE (low): "`glm` has no window" rests on a reason that `expectile` disproves
`glm.rs:202-206`, `_spec_glm.py` Notes ("There is no window ..."), PLAN 500.

The docs say an exact window needs the window's rows (384 KB at 20 coefficients and 2,000 rows) "and no library
computes the windowed fit to check it against". `expectile`, built a task later, does exactly this: it holds the rows
under `max_state_bytes`, refits them on every row warm-started, and is checked against statsmodels on the window's
rows. The windowed GLM is statsmodels' `GLM` on the same rows. So by the standing rule (PLAN 538; the last commit on
main: "decay and a rolling window where feasible and checkable by an oracle") `glm` should take `window_rows` and
`window_size` the same way, at `passes · N · k²` a row. If it is left out for cost, the docs should say cost.

### M8-13 DOC: claims the code no longer keeps, and stale accounts of the default
- `_spec_glm.py:353-355` and `MODELS.md:2284-2286`: "the default refit commits only once every leverage is at most
  1/16, so only a target about 17 or more times its mean steps past 1". The same paragraphs list three other ways it
  commits (the bulk rule with leverages to 1, a plateau, the byte cap, which decided the Poisson design at 21
  coefficients); the leverage that bounds a row's step is that row's own, not the buffered rows'; and at a mean of
  0.05 every count of 1 is 20 times its mean. Replica: on calm Poisson rows of mean 0.05 with t(3) features, 10 rows
  of 73,728 stepped past 1 at `y/μ` from 2.7 to 5.3.
- `_spec_glm.py:83-85`: the ridge "moves the fit by a small share of a standard error next to a few hundred rows"
  (M8-1, M8-2); `:304` and `MODELS.md:2204`: the frozen-weight bias "shrinks as 1/n" (M8-3: it grows in SEs on a
  rare-event stream).
- `_spec_glm.py:383` and `_spec_expectile.py:279`: the state is "`refit_rows (features + 2)` more: 35 KB a target";
  under the default it is up to `max_state_bytes`, 256 KB a group (at 21 coefficients the replica's default always
  filled it: 1,489 rows).
- `_spec_glm.py:103`, `MODELS.md` (glm): the bulk rule is given without its third condition (`GlmCfg`'s own doc has it).
- `glm.rs:61-76` (the refit "(`refit_rows`, the default)"), `:198-201`, `:228-234` ("the default 210 rows"): the module
  docs never mention the adaptive refit; `model_cfgs.rs:134-137, 2119-2122` cite `default_*_refit_rows` as the default;
  `expectile/tests.rs:461` calls `max(200, 10 k)` "the default refit". `default_glm_refit_rows`,
  `default_glm_refit_rows_within` and `default_expectile_refit_rows` have no caller outside tests.
- `glm.rs:522-526`: the inverse and power links' refusal says "needs refit_rows above 0 or refit_span"; the plain
  remedy is to leave `refit_rows` out. Where the default is off because `max_state_bytes` holds fewer than `2k` rows,
  it says "refit_rows is 0", which the user never set.
- `max_state_bytes` means two things: in `glm` "the bytes a group's refit buffers may hold" (`glm.rs:384-386,
  840-851`; `G` and `β` are not counted, 131 KB a target at 180 features), in `expectile` "the bytes a group's state
  may hold" (sums included). One name should have one meaning.

### M8-14 DOC (552 and 537, the lists the brief asks for)
Fixed row counts in the part: `ADAPTIVE_MIN_INIT = 16` in both models (decisive where the rule passes vacuously,
M8-3); `DEFAULT_GLM_REFIT_ROWS` / `DEFAULT_EXPECTILE_REFIT_ROWS = 200` and `max(200, 10k)` (dead for the bank, M8-13);
"a row per coefficient" before a span refit runs (`glm.rs:1779`, `expectile.rs:2002`; under a ridge the fit is defined
without it, harmless); `expectile`'s `rows[j] < k` at `ridge = 0` (`expectile.rs:1515`; the pivot floor already says it,
harmless). The pass and halving caps (100, 40, 64, 50) are iteration counts, each counted in `solve_failures`.
State sized by the data: `glm`'s refit buffer (count: refused at the build; span: checked as it fills; adaptive:
`adaptive_cap_rows`, commits at the cap); `expectile`'s refit buffer (the same three), row window (the build), clock
window (as it runs). All bounded and checked. Two costs not stated: the buffered weights are decayed one multiply a
buffered row a row (`glm.rs:1755-1759`; `expectile.rs:1966-1969, 1981-1983`, there even with no decay), quadratic in
the buffer, about 4e12 multiplies if a 64 MiB buffer fills at one feature; one running scale a target would do it. And the
checks' scratch (`g`, `g_bulk`, the expectile's `seen` list of up to 50 side patterns) is allocated at each check.

## Checked and found sound

- The Fisher recursion and its decay identity `h_t = λh_{t−1} + (1−λ)Rβ_{t−1} + wWz x̃` (re-derived; `glm.rs:6-50`).
- `Family`: every `W`, `z`, link, inverse, deviance and support against the definitions; the Tweedie deviance's two guards.
- The target guard: `h` rises with slope at least 1 on `[η, ln y]` at every power; `q = q'/(1 − cq')`; the guarded
  move is the exact proximal step along the Fisher direction (Sherman-Morrison makes the two directions parallel); the
  smaller scale wins; a downward step is bounded by the leverage.
- `prox_root`: the Gamma's quadratic and both Tweedie branches from the row's deviance; `min(W(η), W(u))` is the weight
  at the larger `η`; `max_step` clamps the move.
- `refit_fit`: objective, score, the clip's flat region, the line search's two readings, the three stops.
- `expectile`: the mean-form update, the penalty `r W/S` on the slopes, the refit's loss and stops, the centred
  fallbacks, the sums rebuilt at the converged sides, the window's trim-then-read order.
- Hard rule 2 (prediction before the update, the refit after it) and rule 8 (`n_eff` before the row and its decay;
  each target's own weight at the gate; the window's weight under a window) in both models.
- Hard rule 9: `expectile` keeps the gap over zero-weight rows itself; `glm` decays `G` on such a row, which is the
  same total for a caller that steps from the previous row; the bank never steps a zero-weight row (`stream.rs:4660`).
- Hard rule 3: nothing in either model reads a chunk; the reservation rule is stated on rows (exception 37 re-derived:
  sound, with M8-6 as what it leaves).
- Restore: shapes, the buffer's mode, weights finite and not negative, the span and window caps; new fields carry
  `#[serde(default)]`; `step_cap` loads as `max_step`.
- Exception 36 (the dropped `v71` glm states): no release wrote one; consistent.
- The waiting rows on ordinary designs: keeping each check's fit changes the mean `|η̂ − η|` of the waiting rows by under
  10% either way at 5 and 21 coefficients (replica, `exp6_interim.py`); it matters only where the wait is long (M8-3, M8-5).
- Names: `family`, `link`, `var_power` are statsmodels'; `window_size` and `closed` are Polars'; no reader-facing
  docstring or message in the part cites the plan.
