//! Generalized linear models by recursive IRLS: Poisson, Gamma, binomial
//! and Tweedie regressions fitted one row at a time (docs/PLAN.md task 500;
//! the study: docs/records/STUDY-500-GLM.md on the branch `vm/study-500`,
//! not merged).
//!
//! **The recursion.** Each target `j` keeps a Gram `G` and its
//! coefficients `β`, `x̃ = [1, x]` (`x` without an intercept). Row `t`, of
//! weight `w` and clock step `Δ`, `λ = 2^(−Δ/half_life)`:
//!
//! ```text
//! η = x̃'β_{t−1}                      the fit before the row
//! μ, W, z at η                        the family's mean, Fisher weight and working response
//! pred = μ                            emitted before the update (out of sample)
//! G_t = λ G_{t−1} + w W x̃x̃'
//! β_t = β_{t−1} + (G_t + P_t)⁻¹ w W (z − η) x̃
//! ```
//!
//! with `W = 1/(g'(μ)² V(μ))` and `z = η + (y − μ) g'(μ)`
//! ([`crate::Family::working`]); `w W (z − η) x̃` is the row's score, formed
//! in closed form (`w (y − μ)` for the Poisson and the binomial). This is
//! one Fisher-scoring step a row, each past row's curvature frozen at the
//! fit that scored it.
//!
//! **A solve schedule** (`solve_every`; docs/PLAN.md task 607) holds the
//! coefficients between solves once a target's level is identified and its
//! refit has run: each row scored at the held fit, its guarded step summed,
//! one Fisher pass a solve (the `cadence` module has the equations).
//!
//! **The penalty** `P_t` is diagonal: 0 on the intercept and `R s_i` on
//! slope `i`, `s_i` (under `standardize`, the default for a new spec, the
//! feature's spread about its mean; in raw units 1; in a state without the
//! setting, the first release's form below) the feature's mean square over the rows that teach the
//! target (of positive weight, the target in the family's support),
//! decayed on the clock (`s' = s + f (x² − s)`, `f = w/(λ W + w)`, `W`
//! those rows' weight), each target its own: the rows its fit is of, so a
//! row with the target null moves its penalty, and so its fit, no more
//! than a row of weight 0 does (hard rule 9), and each target of a model
//! fits as a model of that target alone would. With one mean square
//! shared by the targets, a target's fit was re-solved on rows that did
//! not carry it, at a penalty its own rows had not set: after a stretch
//! where the other targets saw a feature 100 times as large, its slope
//! moved by 2% a row where it was null, past the truth.
//! So `R` is `R` pseudo-rows of each feature's own size, and of the rows'
//! decayed mean weight `m = Σ λ^a w / Σ λ^a` ([`crate::own_size`]): the
//! penalty is `R m s_i`, so the fit
//! of `x` and of `1000 x` predict the same, and so do the fits at weights
//! `w` and `1000 w`: a ridge in the features' raw
//! units all but ignored a feature of spread 0.001 for hundreds of
//! thousands of rows. The intercept is left out, as in `ewridge`,
//! `expectile`, glum and scikit-learn: a penalty on it pulls the level to
//! `η = 0`, a rate of 1/2 under the logit, and biased a rare-event rate
//! upward 1.6 times at 10,000 rows. The slopes' penalty alone keeps every
//! solve definite from the first learned row (`v'(G + P)v = 0` needs the
//! slopes 0 and then `v₀ x̃₀ = 0`); a solve that no row has given the
//! intercept any curvature (every row past the link's clip) holds it by
//! `R` toward the fit as it stands. A feature's mean square counts its
//! level as well as its spread, so centre a feature far from 0.
//!
//! The penalty moves with the features' mean squares, so before a row is
//! scored under the log and logit links the fit before it is re-solved at
//! the penalty `P_t` its features set (the inverse and power links take the
//! penalty as a pull to the fit before, a pull toward 0 being one toward no
//! mean): `(λG_{t−1} + P_t + H) β' = (λG_{t−1} + P_{t−1} + H) β_{t−1}`, `H`
//! the intercept held by `R` toward where it stands, and the row takes its
//! step from `β'` (its prediction is the fit before, `β_{t−1}`'s, as
//! [`OnlineModel::predict`] gives it). A slope fitted while its feature
//! had shown only small values is then not carried, at the size that small
//! penalty allowed, onto the first row where the feature is of its usual
//! size: without the re-solve, a recursion with no refit and no cap whose
//! feature's first draws were 0.009 and 0.04 took that slope to −10.5,
//! scored the next row (the feature at −0.41) at `μ = e⁴` and ended 138
//! standard errors from the batch fit at 300 rows. Without decay the sums
//! form `β_t = (G_t + P_t)⁻¹ h_t`, `h_t = h_{t−1} + H (β_{t−1} − β') + w W z
//! x̃`, step for step: the penalized objective
//!
//! ```text
//! F_t(β) = Σ_i w_i d(y_i, μ_i(β))/2 + Σ_i P_i β_i²/2
//! ```
//!
//! (`d` the family's unit deviance) with each row's curvature frozen,
//! statsmodels' `GLM` with `freq_weights` (a weight counts its row that
//! many times) penalized by `Σ P_i β_i²/2`, up to the intercept's hold,
//! which pulls toward the fits before and vanishes as the penalty stops
//! moving. Under decay `G` decays and the step's `P` does not, so the sums
//! are
//!
//! ```text
//! h_t = λ h_{t−1} + (1 − λ) P_{t−1} β_{t−1} + H (β_{t−1} − β') + w W z x̃,    h_t = (G_t + P_t) β_t
//! ```
//!
//! that is, a penalty toward 0 that ages as a row at the stream's start
//! does (each move of the penalty aging from its own row), and pulls toward
//! the fits before (`β_0 = 0` among them), whose weights sum to `1 − λ^t`
//! and which vanish as the fit stops moving. So a row of weight 0 decays
//! `G` and moves no coefficient, and the fit's target tends to the decayed
//! likelihood's own maximum, `GLM(freq_weights = λ^age)`, unpenalized.
//!
//! **The start.** Before about `k` rows the fit is underdetermined, and one
//! row can move `η` by tens. Measured over 50 seeds at 20 coefficients and
//! `R = 1`, with no remedy the recursion then either runs away -- a Gamma
//! row scored at a very negative `η` has a score of order `y e^|η|`, the
//! next step is enormous and the fit never returns (34 of 50 seeds) -- or
//! sticks: a Poisson row scored at a too-large `μ` enters `G` with the
//! weight `W = μ` of that fit, and without decay that direction is starved
//! for good (23 of 50). Two remedies hold every seed:
//!
//! - **the refit** (`refit_rows`; adaptive by default, below): each
//!   target's first learned rows are kept, and on the row that fills the
//!   buffer, after its prediction and update, they are fitted to
//!   convergence by penalized IRLS with step halving from `β_0 = (g(ȳ),
//!   0, …)`, at their decayed weights under the penalty `Σ P_i β_i²/2` of
//!   their own mean squares, the whole of it beside weights that have
//!   decayed, and `G` rebuilt at that fit: `G = Σ v_i W_i(β*) x̃_i x̃_i'`,
//!   `β = β*`. The buffer is then freed. Its largest gap to the batch fit
//!   at 100,000 rows was 0.20, 0.16 and 0.31 standard errors (Poisson,
//!   Gamma, Tweedie at `p = 1.5`, a refit of 210 rows, before the
//!   second-order term below; with it and the adaptive refit, 0.023, 0.057
//!   and 0.058 over 5 seeds).
//!   **The adaptive refit**, the default, needs no count: the buffer grows
//!   by doubling from `max(2k, 16)` rows and at each doubling the rows are
//!   fitted and checked, committing once the fit is determined by the data:
//!   every row's leverage `h_i = c_i x̃'(G + P)⁻¹x̃` at most 1/16 and the
//!   rows' Kish count at least 16 times the fit's degrees of freedom (or
//!   the bulk's rule, [`bulk_settled`]); and in either case no penalty's
//!   pseudo-row holding more than 1/16 of its own coefficient,
//!   `max_i P_i [(G + P)⁻¹]_ii ≤ 1/16`, since where the penalty, not the
//!   rows, holds the fit every leverage is small for that reason alone (a
//!   rare-event stream committed at 16 rows of zeros and stayed 5 to 7
//!   standard errors off). It commits too where the rows held at the last
//!   check have kept at most 7.5% of their weight under decay, more rows
//!   adding little ([`crate::refit_rule::DECAY_PLATEAU_KEPT`]), the fade
//!   spread over the rows since that check (the row midway through them
//!   keeps at least its square root, which a single clock gap fails;
//!   [`crate::refit_rule::plateaued`]). Whatever rule it meets, a check
//!   commits only where its replay passes, and never at the first check
//!   (*The replay and the slide*, below); where the buffer fills the room
//!   `max_state_bytes` gives it first, it slides rather than committing. A
//!   check that does not commit installs its fit, so the rows until the
//!   next check are the recursion's from it, which the next check's replay
//!   reads; the commit refits the buffer from its own start, so its fit
//!   does not depend on that. The buffer's
//!   weights are aged one multiply a buffered row a row, quadratic in the
//!   buffer, and each check allocates its scratch.
//!   While the buffer fills, the recursion runs held to a step cap of 1
//!   ([`WAITING_CAP`]), so the predictions before the refit are the capped
//!   recursion's rather than a runaway's; the refit then replaces all it
//!   left. A refit given up past a spec's budget replaces nothing, so under
//!   the log and logit links its target keeps that cap for good (under the
//!   inverse and power links the exact row step below takes the rows
//!   instead, with no such cap). `refit_clock = D` is the same refit over a span of the clock
//!   (docs/PLAN.md task 538): a target's rows from its first learned row
//!   through the first at least `D` clock units after it, once they hold a
//!   row per coefficient, `D` read off the rows' exact stamps
//!   ([`crate::clock_span::span_reached`]), `D + 1` rows on the row clock.
//!   How many rows that is the data decides, so the buffers are checked
//!   against [`GLM_GROUP_REFIT_CAP`] as they fill: a warning past half of
//!   it, once, and the row that would pass it learned by no target, nor any
//!   row after it ([`OnlineModel::state_over_cap`]);
//! - **the step cap** (`max_step`): a learned row whose own `η` would move
//!   by more than `c`, `|x̃'(β_t − β_{t−1})| > c`, has its step scaled to
//!   `c`. No buffer; without decay its gap was 2.9
//!   (Poisson) and 1.8 (Gamma) times the refit's in the worst seed, since
//!   the capped rows' weights stay in `G`, and with decay the same as the
//!   refit's.
//!
//! **The replay and the slide** (docs/PLAN.md task 815). The recursion
//! freezes each row's curvature and working response at the fit that
//! scored it, `η_i⁻ = x̃_i'β_{i−1}` (for a row of a committed buffer, the
//! commit's fit), so `β_n` solves the score equations with each row's score
//! replaced by its tangent there, and the batch fit `b̂` the score equations
//! themselves:
//!
//! ```text
//! Σ_i x̃_i [s_i(η_i⁻) − W_i⁻ (x̃_i'β_n − η_i⁻)] = 0       s_i the row's score in η
//! Σ_i x̃_i s_i(x̃_i'b̂) = 0
//! ```
//!
//! Their difference, without penalty, decay or the second-order term, is an
//! identity:
//!
//! ```text
//! G_n (β_n − b̂) = Σ_i x̃_i r_i,       r_i = s_i(η_i⁻) − s_i(η̂_i) − W_i⁻ (η̂_i − η_i⁻)
//! Poisson, log link:  r_i = μ_i⁻ (e^(d_i) − 1 − d_i),      d_i = x̃_i'(b̂ − β_{i−1})
//! ```
//!
//! Under the log link every term is at least 0 (`e^d ≥ 1 + d`), so nothing
//! a later row does cancels an earlier row's remainder: later rows only add
//! to `G_n`, the gap lasts, and it falls as `1/n` in the coefficient and as
//! `1/√n` in standard errors. Where the rows come in an order that tells
//! nothing of their targets, `d_i` is the fit's own sampling error, `E[W d²]
//! ≈ k/i`, the sum grows as `(k/2) ln(n/n₀)` and the gap is the
//! second-order term's, which the term above removes. Where the order tells
//! of the target -- a piece of survival time that ends in an event known
//! before the same piece of a survivor, a label that comes later for one
//! outcome than for the other -- the batch fit of the rows so far is itself
//! off by the rows at the stream's edge, `d_i` is of order 1, and each row
//! scored then keeps a remainder of order 1: on the survival stream of the
//! hazard-model how-to (entries over 50 time units, 45,799 pieces), the
//! one-pass fit ended 3.5 standard errors from statsmodels' fit of the same
//! rows on one coefficient, 0.02 on the same rows shuffled, and on a stream
//! of that kind sixteen times as long still 1.0.
//!
//! So an adaptive check commits only where the recursion would follow its
//! fit (the shared rule, [`crate::refit_rule::replay`]). At a check at `n`
//! rows the recursion has run the rows since the last check from that
//! check's installed fit, which is what a commit there would have left;
//! the check compares it, `β_rec`, with its own batch fit `b` of the same
//! rows:
//!
//! ```text
//! L² = (β_rec − b)'(G_n + P)(β_rec − b) / (u φ)     φ = 1 (Poisson, binomial, negative binomial), Pearson's dispersion otherwise
//! ```
//!
//! (`u` the weights' own size, *The gate*), the largest gap over every
//! direction in the batch fit's own standard errors, and commits only where
//! `L ≤ 1/4`, the library's line for a determined `η`
//! ([`crate::refit_rule::REPLAY_CUT`]). The first check has no last check
//! and does not commit. It reads no new state and runs no extra fit: a
//! quadratic form a check. It reads the damage a commit would do rather
//! than whether the rows are exchangeable, so it stays quiet on rows that
//! are dependent but tell nothing of their targets (Poisson rows with
//! AR(1) features at 0.95 read at most 0.04 at every doubling) and waits
//! longer on rows noisier than the family says, where the recursion lags
//! more. Its cost on an ordinary stream is its first checks: a commit
//! moves one or two doublings later. It reads the last doubling, not the
//! next: a stream that turns after its commit is not caught.
//!
//! **The slide.** A buffer that fills the room with its replay not passed
//! is not committed whatever its rows say, as it once was: its oldest
//! quarter of the room ([`crate::refit_rule::slide_block`]) is frozen at the
//! check's fit `b_z`, each row's Fisher weight `c` and score `s` there
//! summed into
//!
//! ```text
//! G_f = Σ c x̃x̃',    h_f = Σ (c x̃x̃'b_z + v s x̃)
//! ```
//!
//! and freed, and every later fit of the buffer minimises the rows held
//! beside the quadratic `½ b'G_f b − h_f'b` that stands for the frozen ones
//! (decayed as their weights are). Each check at a doubling of the learned
//! rows reads its replay as before, the recursion running from the last
//! doubling's fit; the one that passes commits with `G = G_f + Σ c x̃x̃'`
//! over the rows held and frees both. A row is then frozen at a batch fit
//! of the rows of a room around it, rather than at the fit before it, and
//! at a fit that does not inherit the recursion's own lag. A target that
//! reaches the room with its replay not passed is said once by the bank
//! and counted in `summary()`'s `refit_at_room`. Under the inverse and
//! power links the room commits instead: their deviance is far from a
//! quadratic away from the fit it was read at (one Gamma row a million
//! times the rest, under the inverse link, left a slid fit 0.7 from the
//! batch fit's), so the frozen rows would not stand for themselves; the
//! notice and the count are the same. The frozen sums cost
//! `8 (k(k+1)/2 + k)` bytes a target beside the room, and the room is held
//! until the replay passes: on a stream whose batch fit never settles (a
//! coefficient drifting with no decay asked), for the stream's life, and
//! there a `half_life`, whose decayed fit the recursion follows, is the
//! remedy. While it slides, a refit of the rows held each quarter of the
//! room (the CHANGELOG's Performance entry gives both costs measured).
//!
//! **The level** (with no refit; review 584, B1c). The intercept carries
//! no penalty, so the recursion's own start, every coefficient 0, sets the
//! level from its first rows alone, and their curvature stays in `G` at
//! the fits that scored them: a stream opening on zeros scores its next
//! rows far below their mean, and one opening on a far draw far from it,
//! where `W = μ^(2−p)` is far from the rows' own. With no refit and no cap
//! the bank's fit at 300 rows was then up to 5.7 standard errors from
//! statsmodels' at the Tweedie's `p = 1.2` and 34 at `p = 3`. So each
//! target's level waits, its predictions withheld and named
//! `not_identified`, until its rows identify it: the intercept-only fit's
//! `g(ȳ)`, `ȳ = Σ w y/Σ w` its MLE under every family with the log or logit
//! link, has a standard error of at most 1/4 on the log (or log-odds)
//! scale ([`level::Level::identified`]: the Poisson's and binomial's at
//! their dispersion of 1, the Gamma's and Tweedie's at the rows' Pearson
//! dispersion held to an upper bound, its 5% spent over the doublings of
//! the rows). It waits while every target is 0, and while every one is 1
//! under the binomial. While it waits, `G`'s slot holds `M = Σ w x̃x̃'` and
//! the level `Σ w y x̃`, `Σ w y²` and `Σ w²`, each decayed as its weights
//! are, and the row moves no coefficient; once identified the fit starts
//! from the first Fisher-scoring pass of those rows from `β₀ = (g(ȳ), 0,
//! …)`, where every row has one weight `W(ȳ)`, so it is read from the sums:
//!
//! ```text
//! G = W(ȳ) M,    β = β₀ + (G + P)⁻¹ a (Σ w y x̃ − ȳ Σ w x̃),    a = W(ȳ) g'(ȳ)
//! ```
//!
//! (`a` the score of a unit of `y − μ`; `P` the row's penalty). It is the
//! refit's own first pass, from the refit's own start, so with a refit
//! there is nothing to wait for and the level does not. Over the same 100
//! streams a family the gap fell to at most 3.8 standard errors at `p = 3`,
//! 2.6 at 2.5 and 1.4 elsewhere, the first rows withheld: 10 a stream at
//! the median for the Poisson, 64 for the Gamma, 47 to 96 for the Tweedie
//! at powers 1.2 to 3.
//!
//! **The second-order term** (Poisson and binomial; review 584). A row
//! scored at a fit that is itself uncertain, its curvature then frozen,
//! leaves a bias: with `δ = x̃'(β_{t−1} − β*)` the fit's error at the row,
//! the row's expected contribution to the score sums, expanded in `δ`, has
//! no first-order term and a second-order one, `½ x̃ W (μ''/μ') E[δ²]`,
//! since the frozen weight and the working response move together (`E[e^δ
//! δ] = v` under the log link): rows scored while the fit was high carry
//! more weight. Summed over a stream, `v ≈ k/(i μ̄)` at row `i`, it is a
//! gap to the batch fit of `k ln(n/n₀)/(2 μ̄ n)` on the intercept (`k`
//! coefficients, `μ̄` the stream's mean, `n₀` the row the fit started
//! from), measured to the digit on a Poisson stream at 3 coefficients
//! (1.84, 2.88 and 4.24 over `n` at 2,000, 8,000 and 32,000 rows, against
//! 1.81, 3.02 and 4.24 from the formula), and the whole of the gap there.
//! So under the two families whose dispersion is 1 by definition each
//! Fisher-step row is scored against the mean expected under the fit's own
//! uncertainty, the second-order extended Kalman filter's predicted
//! measurement:
//!
//! ```text
//! a' = (G_t + P)⁻¹ x̃,  q' = x̃'a'        the step's solve, of x̃ itself
//! q = q'/(1 − c q'),  a = a'/(1 − c q')     the same before the row (Sherman-Morrison, c = w W)
//! v = min(ρ max(q − Σ_i P_i a_i², 0), 1/16)
//! s' = w (y − μ) − ½ w μ''(η) v          μ'' = μ (Poisson), μ (1 − μ)(1 − 2μ) (binomial)
//! β_t = β_{t−1} + s' a'                     (scaled as any step: the caps, the exact step)
//! ```
//!
//! `q − Σ P a² = x̃'A G A x̃`, `A = (G + P)⁻¹`, is the sampling variance of
//! the penalized fit's `η` at the row: near 0 where the penalty, not the
//! rows, holds a direction (a category's first sighting), where `q` alone
//! is large. Its bound, a standard error of `η` of 1/4, is the adaptive
//! refit's line for a determined fit ([`ADAPTIVE_H_CUT`]): past it the
//! expansion describes nothing, so the term holds its value there and a row
//! moves its own `η` by at most `1/32` on its account; where `1 − c q'` is
//! not above 0 (the first learned row, `q` infinite) `v` is the bound.
//! Under a half-life `G⁻¹` overstates the variance, a row's weight in `G`
//! being its decay and in the variance its decay squared, so `ρ = λ d/
//! w_target`, `d ← λ² d + w` kept beside the target's weight `w_target ← λ
//! w_target + w` (one number a target), 1 to the bit without decay. The
//! variance is read at the weights over their own size `u` (*The gate*), as
//! `u ρ`: `G` counts each row by its weight and the scores' spread by its
//! square, so the fit's variance is the same at any factor on every weight,
//! and so is the term. Read at the weights themselves, as counts of rows,
//! it moved with that factor: over 20 Poisson streams of 4,000 rows at
//! log-normal weights the intercept's mean signed gap to statsmodels' batch
//! fit was 0.058 of its standard error at the weights as drawn and -1.17
//! at the weights times `2^-10` (the ridge with them), where at `u ρ` it is
//! 0.005 at both, as at weights of 1. The exact upward step below reads the same row, at the
//! target `y − ½ μ v`. There is no new solve: the step's own solve takes
//! `x̃` as its right side. With the term the intercept's mean signed gap to
//! statsmodels times `n` fell from 2.88 (50 seeds, 8,000 rows, the seeds'
//! spread 1.6) to 0.23 (20 seeds, spread 1.3), and at 20 coefficients the
//! worst of 5 seeds' gap from 0.23 to 0.10 standard errors at 10,000 rows
//! and from 0.13 to 0.023 at 100,000. It buys agreement
//! with the batch fit, and fitted totals that match the observed (a
//! canonical link's defining property, 0.07% to 0.18% high at 20
//! coefficients without it), not a smaller error against the true
//! coefficients: the batch fit's own first-order bias (Cordeiro and
//! McCullagh 1991) has the opposite sign, and at 3 coefficients the
//! intercept's root mean square error against the truth is the batch fit's
//! with or without the term. The Gamma and the Tweedie under the log link
//! carry the same term, but their `v` needs the dispersion, which the model
//! does not keep once its level is identified, so they take the Fisher
//! step as it is: a Poisson and a Tweedie at a power just above 1 differ by
//! this term.
//!
//! **The exact step under the log link** (docs/PLAN.md tasks 581 and 584).
//! The Fisher step moves the row's own `η` by
//!
//! ```text
//! δ = q' w μ^(1−p) (y − μ),      q' = x̃'(G_t + P)⁻¹x̃
//! ```
//!
//! (`p` the variance power, `V(μ) = μᵖ`: 1 for the Poisson, 2 for the
//! Gamma). Downward (`y < μ`) `δ ≥ −q' w W > −1`, bounded by the step's own
//! form; upward it grows as `y μ^(1−p)` without bound as `μ` falls, and
//! every runaway is an upward step. With neither the refit nor a cap, over
//! 100 seeded streams of 300 rows at 3 coefficients, the Fisher step passed
//! `|β|` 10 on 0, 17, 0, 1, 7, 35 and 64 of them (Poisson, Gamma, Tweedie
//! at `p` 1.2, 1.5, 1.8, 2.5, 3); and under the default spec, after its
//! refit, where the cap is off, one target 1000 times its draw at row 250
//! sent it past 10 on 14, 41, 17, 38 and 48 of 100 (Poisson, Gamma,
//! Tweedie at 1.5, 2.5, 3). And where it does not run away it is not
//! monotone in the target: a guard that fired only past `ln y` moved a
//! Poisson row at `η = 0`, `q = 1`, by 1.255 for a target of 3.509 and by
//! 0.945 for one of 3.516. So on every learned row the start's cap does not
//! hold (no refit, or once the refit has run), an upward row (`y > μ`)
//! takes the exact step: its `η` lands on the root `u` in `(η, ln y]` of
//! the row's own proximal problem `w f(u) + (u − η)²/(2q)`, `f` the half
//! unit deviance at `μ = e^u`, the step scaled as `max_step` scales one.
//! At a variance power of at most 2 (the Poisson, the Gamma, the Tweedie
//! below 2) every upward row takes it, which is continuous and monotone in
//! `y`; above 2 the row's deviance is not convex in `η` and only a row
//! whose step would pass `ln y` -- the minimum of the row's own deviance,
//! which no penalty asks it to pass -- takes it:
//!
//! ```text
//! h(u) = u − η + w q e^((1−p)u) (e^u − y) = 0,     q = q'/(1 − w W q') = x̃'(λG + P)⁻¹x̃
//! β_t = β_{t−1} + ((u − η)/δ) (G_t + P_t)⁻¹ w W (z − η) x̃
//! ```
//!
//! `q` is the one before the row, by Sherman-Morrison from the step
//! already solved (`q' = δ/s`, or `x̃'a'` itself where the second-order
//! term solved for `a'`), so there is no second solve; `G` takes the
//! row at `W(η)` as before. On `[η, ln y]` `h` rises with a slope of at
//! least 1 at every power, so `u` is unique ([`guard_root`]: Newton's
//! passes held to a bracket, on `h` and, left of the root, on its log;
//! an `exp` and an `expm1` a pass, 4 or 5 on average). Where a cap and the
//! exact step both scale a step the smaller scale wins. A downward row, and
//! above a power of 2 an upward one that stops short of `ln y` (settled by
//! `δ ≤ 1 − μ/y` without a `ln` where it can be), is the Fisher step's to
//! the bit. Its cost is that root on every upward row (the CHANGELOG's
//! Performance entry gives it). With neither remedy no seed of either set
//! passes 10. It is a floor, not a remedy: the first rows' curvature stays in
//! `G`, and the refit or a cap of 1 is still what makes the fit accurate
//! (in a simulation of the step at 21 coefficients and a mean near 55, the
//! guard alone left the Poisson's 90th-percentile seed of 40 17 standard
//! errors off where a cap of 1 left 3.3, and at `p = 3` it held 8 of 40
//! seeds under 10 where the cap held all 40). The logit link takes no guard: its score is `w (y − μ)`, so `|δ| ≤
//! q' w ≤ w |x̃|²/R` either way, and over 960 seeded streams (3 and 21
//! coefficients, means down to `e^−7`, 0/1 and fractional targets) the
//! Fisher step passed `|β|` 10 on none.
//!
//! **The exact row step under the inverse and power links** (docs/PLAN.md
//! task 581). These links give a mean only where `η > 0`, and the Fisher
//! step scores a row at the fit before it: a target far above its mean (a
//! Gamma target 1000 times it) pushes `β` past the domain's edge for the
//! rows around it, which then have no mean, teach nothing and so never
//! bring it back -- hundreds of null predictions after a refit that had
//! run, and a refit given up left every coefficient 0, no mean, null for
//! good. So once a target's refit has run or been given up, each of its
//! learned rows minimises its own penalized deviance exactly, in place of
//! one Newton step:
//!
//! ```text
//! β_t = argmin_b  w d(y, μ(x̃'b))/2 + (b − β_{t−1})'(G + P)(b − β_{t−1})/2      G after the row's decay
//! ```
//!
//! (`P` here holding the intercept by `R` as well: the step's penalty is a
//! pull to the fit before, the refit's at the start, so it damps the row's
//! step and biases no level). The minimum lies along `A x̃`, `A = (G +
//! P)⁻¹`: with `q = x̃'A x̃`
//! and `η = x̃'β_{t−1}`, the row's `η` moves to the one root `u > 0` of
//!
//! ```text
//! u − η + (w q/(p − 1)) (y − u^(−1/(p−1))) = 0       (p = 2 for the Gamma: u = (a + √(a² + 4wq))/2, a = η − w q y)
//! β_t = β_{t−1} + ((u − η)/q) A x̃
//! G_t = λ G_{t−1} + w min(W(η), W(u)) x̃x̃'              W(u) alone where η ≤ 0
//! ```
//!
//! ([`prox_root`]), where the fit before the row gives no mean, or `G` was
//! not built at a batch fit of the rows. Where it was (the refit's, or an
//! adaptive check's installed fit) and the fit gives a mean, `μ₀ = μ(η)`,
//! the pull is not left a quadratic in `η` (review 584). The rows' part of
//! it, `x̃'AGAx̃` of `q`, a share `ρ`, is the
//! expansion at the fit of the rows' own deviance, and the family's
//! curvature `W(η) = μ^p/(p − 1)²` grows without bound as `η` falls: as a
//! quadratic it let one Gamma target 1,000 times its mean, after the refit
//! of a stream at `η = 0.5`, take its `η` to about `1/y` and the whole fit
//! with it, and every later row then entered `G` at `W = 1/u²`, up to 1e15
//! where the truth's is 4 to 12, which held the fit at the domain's edge
//! for the rest of the stream (5 of 20 seeds of a 3,000-row stream, its
//! predictions 51 to 891 times the targets). So the rows' part is taken as
//! what it stands for, `n = ρ/(q W(η))` rows at the fit's mean, under the
//! family's own deviance, and the penalty's, `1 − ρ`, as the quadratic it
//! is:
//!
//! ```text
//! argmin_u  w d(y, μ(u))/2 + n d(μ₀, μ(u))/2 + (1 − ρ)(u − η)²/(2q)
//! = the root above at the target ȳ = (w y + n μ₀)/(w + n) and w q/(1 − ρ) in place of w q
//! ```
//!
//! (the deviance's minimum beside `n` rows at `μ₀` is their pooled mean
//! under a canonical link, [`pooled_root`] where `ρ = 1`). It agrees with
//! the quadratic to second order in the move, so one steady row is the same
//! to that order; summed over a stream the third-order term is not small:
//! the quadratic's intercept sat −0.10 of statsmodels' standard errors
//! below its fit at 3 coefficients and −0.28 at 21 (the mean signed gap
//! over 20 seeds), the deviance's −0.01 and −0.002. A far row moves the
//! mean as `n` rows of the fit's own allow: at row 1,500 the target above
//! moves its row's mean about three times, not a thousand. Over 20 seeds
//! the median prediction over the last 1,000 rows against the batch fit's
//! ran past 2 on none (the worst 1/0.71) where the quadratic's ran to 8.4.
//!
//! The form counts `n` rows at the row's own mean, which is what the past
//! rows are where they sit at its features (one parameter, a category's
//! own rows). Where they do not, the fit's `η` at the row is an
//! extrapolation, whose information is Gaussian in `η`, and the quadratic
//! is the right summary of it: `n` small is exactly that (the Gamma's fit
//! has a relative variance of `ρ²/n` in `η` there). In a rare category's
//! eleventh row, at features where the fit's `η` was 0.0006 against a
//! standard error of 0.02, `n` read 0.001: the deviance's form took the
//! row as replacing the past, its mean 1,518 → 4.6 where statsmodels' fit
//! went 1,091 → 31.7 with the row (the quadratic: 1,651 → 45.6), and the
//! category's slope stayed there, 4.58 standard errors off at the stream's
//! end against the quadratic's 1.40. So the form holds only where the
//! row's share of the pooled weight, its leverage in the pooled mean, is
//! at most the library's line for a determined fit, `w/(w + n) ≤`
//! [`ADAPTIVE_H_CUT`] (`n ≥ 15 w`: no row moves its own mean more than a
//! sixteenth of the way to its target), and `n` is finite; elsewhere the
//! step is the quadratic's, to the bit. The line is free of the target's
//! units at every power and of the weights' scale, and involves no count
//! of rows: a stream a million rows long has `n < 1` at a corner it has not
//! seen. Over 200 seeds of that stream the worst gap fell from 4.58 to 1.32
//! standard errors with the line anywhere from `n ≥ w/4` to `n ≥ 16 w`.
//!
//! **A far target at the refit.** The batch fit re-weights every row at
//! every pass; the recursion after it keeps each row's curvature at the fit
//! that scored it. A fit one row owns moves far as later rows dilute that
//! row, and under these links the curvature goes as `μᵖ`, so the committed
//! rows then count for more rows the further the fit has moved from them:
//! one parameter, `n₀` rows committed with a target far above the rest,
//! and the recursion's mean falls as `N^(−1/2)` where the batch fit's falls
//! as `N^(−1)`, a lag of `½ ln(N/n₀)` in `ln μ` (measured: 0.22 to 1.27 at
//! 500 to 3,000 rows after a commit at 256, against 0.33 to 1.23). So under
//! these links an adaptive check commits (by any of its rules, the plateau's
//! included) only while no row owns its fit: the row of largest `D_i = (v_i
//! s_i)² q_i/(1 − h_i)²` (Cook's distance without its dispersion, from the
//! check's own leverage pass), and its one-step deletion (Pregibon 1981),
//! `b − d`, `d = (G + P)⁻¹x̃_i v_i s_i/(1 − h_i)`, must move no buffer row's
//! `ln μ`, `|x̃_j'd|/((p − 1) η_j)`, by more than `√ADAPTIVE_H_CUT` = 1/4, the
//! line for a determined `ln μ`; a leverage of 1 owns the fit. One solve
//! and one pass of the buffer a check; nothing a row. A check that does not
//! commit still installs its fit as before, and the buffer's cap commits
//! whatever the rows say. On 20 seeds of a 3,000-row Gamma stream whose
//! first target is 1e6 the lag fell from 1.6 at the median and 14.4 at
//! worst to 0.21, and with a target 1,000 times its mean at row 30 from
//! 12.1 at worst to 0.06. It moves the handover, not the cause: a stream
//! that never stops being owned commits at the cap, and from there lags
//! as `½ ln(N/n_cap)`; the 0.21 left in that grid is the lag since its
//! last check at 2,048 rows, `½ ln(3000/2048) = 0.19`. Under
//! these links a fit that moves far after its refit commits (a far target
//! that dilutes, a level that drifts without decay) lags the batch fit by
//! about half the log of how far the batch fit has moved. A very short
//! half-life holds the commit too, its ordinary rows owning a fit of so few
//! effective rows: at 10 rows two of four streams had not committed in
//! 3,000 rows, their buffers growing toward the cap (at 20 rows all four
//! committed by 1,024). Once the pooled deviance step is active (`w/(w + n)
//! ≤ 1/16`), the stored curvature `G` is also re-read at the stepped fit `β₁`
//! before adding the row: under these links `W(η) = η^(−p/(p − 1))/(p − 1)²`,
//! so `β'Gβ = Σ v_i W_i η_i²` scales as `c²` under a uniform scale shift
//! `β → c β` (and for Gamma `p = 2`, `β'G(β)β ≡ Σ v_i` identically at every
//! `β`). Multiplying the decayed `G` by `(β₀'Gβ₀ / β₁'Gβ₁)^(p / (2 (p − 1)))`
//! moves the past rows' curvature with the fit (`0` extra state, exact on a
//! uniform level shift), curing the `½ ln(N/n₀)` stale-curvature lag past a
//! refit cap while leaving extrapolated rows (`w/(w + n) > 1/16`) and
//! out-of-domain steps untouched.
//!
//! A refit given up or failed leaves `G` the
//! rows' curvature at fits scored from the start, which stand for no rows
//! at the fit's mean: there the pull stays the quadratic (on the no-refit
//! Tweedie streams of `glm/prox_tests.rs`, the deviance's form took one
//! stream of 100 at `p = 1.8` to the domain's edge, 27 standard errors
//! off). The deviance is convex in `η` under a canonical link,
//! so `u` lies between `η` and `g(y)`: the step never overshoots the
//! target, and `u > 0` from any `η`, the start's `η = 0` of a given-up
//! refit included. The row's curvature enters `G` at the smaller of its
//! Fisher weights before and after its step, `W` falling as `η` rises:
//! beside `W(u)` alone, the smaller weight left the worst of 20 seeds up to
//! 3.5 times nearer statsmodels' fit, and never farther, over the 16
//! adversarial streams below (a simulation of the step, 2026-11-24). `max_step` still
//! holds the move `|u − η|`; the start's cap of 1 ([`WAITING_CAP`]) does
//! not, the exact step having no runaway to stop. While the refit waits,
//! these links' rows are learned as before (every coefficient 0 gives no
//! mean, so nothing is), and the log and logit links never take this step.
//! It costs a solve, as the Fisher step does, and a root: the Gamma's in
//! closed form, the Tweedie's by Newton's passes, two or three in a steady
//! stream. Its answer against statsmodels' `GLM` on adversarial streams is
//! `tests/test_second_opinion_glm_canonical.py`'s.
//!
//! **Under the inverse and power links the ridge is not free of the
//! target's units.** `Σ P_i β_i²/2` penalizes `β` on the link's scale, `1/μ`
//! (or `μ^(1−p)`): a target in units a hundredth as large has coefficients
//! a hundred times as large (`100^(p−1)` under the power link), which the
//! same `R` pulls toward 0 far harder, while the deviance does not change.
//! Under the log link a change of units moves the intercept by its log
//! alone. Scale such a target so that `η` is of order 1, or lower `ridge`.
//!
//! **The gate** (under `standardize` beside an intercept, the log and
//! logit links). A prediction is served where the fit determines it, its
//! linear predictor's error at the row at most 1 on `η`'s own scale (past
//! that, under the log link, the predicted mean's own expectation is off
//! by a factor above `e^½ ≈ 1.6487`, and its RMS relative error exceeds
//! `2.2565`), and withheld as `not_identified`
//! otherwise, the row still learned. The error is read as
//!
//! ```text
//! s² = u (ρ q + (1 − ρ) Σ_i P_i a_i²),    a = (G + P)⁻¹x̃,  q = x̃'a
//! reading = φ s²                       (the Poisson, the binomial: φ = 1)
//!         = max(φ̃ ν/χ²_(ν,0.05), φ̂_P) s²   (the Gamma, the Tweedie)
//!         = ∞                          where x departs from a feature of no spread
//! ```
//!
//! `s²` is the penalized fit's error averaged over the prior the penalty
//! states, without the dispersion: the scores' covariance under decay is
//! `ρ G` (`ρ = d/w_target`, 1 without decay) and the prior adds its squared
//! bias `A P A` whole, `A = (G + P)⁻¹`, so the error is `A(ρG + P)A`. Where
//! no row has moved a direction, the penalty alone answers it and `s²`
//! reads the prior's variance there: a feature at 3 for 25 rows queried at
//! 100 reads `97²/R`. `ρ q` alone scaled the prior's share by `ρ` as well,
//! so it fell as the rows were forgotten and the gate opened on a stretch
//! of null targets; with the prior whole, a row that teaches nothing never
//! lowers it.
//!
//! *The weights' size.* The rows are read at their weights over their own
//! size, `u = Q/d` (`Q ← λ² Q + w²` beside `d`, the mean weight of the rows
//! with each counted by its weight and its decay squared; `W/Q`'s inverse
//! without decay), so the error is `u` times the form above: `G` and the
//! ridge in units of the mean row, the scores' spread `Σ λ^(2 age) w² W
//! x̃x̃' ≈ u ρ G`, the weighted fit's own sandwich `G⁻¹BG⁻¹` collapsed where
//! the weights do not vary with the features (statsmodels' `var_weights`
//! HC0 is the oracle). Each row is one observation, and its weight says how
//! much it counts beside the others, not how precise its target is or how
//! many observations it stands for, so a factor on every weight moves no
//! reading of the rows (a row of `w` trials or exposure `w` reads about `√u`
//! too wide): read at the weights themselves, weights of `1e-3`
//! read every row's error 1,000 times too large, and 2,518 to 3,000 rows of
//! 3,000 were withheld where 15 to 51 were at weights of 1. `u` is 1 to the bit
//! while every weight has been 0 or 1. The ridge is `R` pseudo-rows of the
//! rows' decayed mean weight `m = Σ λ^a w / Σ λ^a` ([`crate::own_size`]),
//! `R m` (above): a prior worth `R` rows of the stream's mean weight, the
//! size at which, with the weights read as inverse variances, a prior of
//! `R` rows is the Bayes prior, whatever the weights' unit. Read as `R`
//! pseudo-rows of weight 1, weights of `1e-3` made it a thousand rows'
//! worth, its bias in no standard error, and every row was served while
//! `η̂ ± 1.96 se_eta` covered the true `η` 61% to 72% of the time. `m` is
//! 1 to the bit at weights of 0 and 1 under any half-life. It moves with
//! the rows as the features' mean squares do, and is read where they are:
//! the fit before a row is re-solved at the ridge the row leaves. The
//! rows' own reading, `u`, is read wherever the rows' information is: the
//! dispersion's
//! count `ν`, the refit's checks and the dispersion it hands over, the
//! observed events' bound, the error inflation and the second-order term.
//!
//! A feature with no spread over the target's rows has no scale: its
//! slope's penalty is `R` times its spread, so a move `dx` reads
//! `(dx)²/(R v)`, with no finite limit as `v` goes to 0. A row off that
//! feature's one value is not identified whatever `R`, and is withheld; a
//! row at it is unaffected. (The penalty's fallback to `R` in raw units
//! read `(dx)²/R`, which depended on the feature's units -- 3 → 3.5 served,
//! and withheld with the feature times 10 -- and was not monotone in what
//! the fit knew: an indicator's first sighting served, its second
//! withheld.) The fit's own penalty keeps that fallback, which the next
//! learned row replaces; only the gate's read changes.
//!
//! The Gamma's and the Tweedie's dispersion is estimated, since a limit
//! read at `φ = 1` means another thing on every stream: a Gamma of
//! coefficient of variation 2 has `φ = 4`, and a Tweedie's `q` scales with
//! the target's units (`W = μ^(2−p)`), so that only `φ q` is free of them
//! (amounts in cents read 10 times smaller than in dollars at `p = 1.5`).
//!
//! *The estimate* is the family's own, from the unit deviance, which
//! carries what the rows say about `φ` (for the Gamma, `Σ (ln(y/μ) − y/μ)`
//! is its shape's sufficient statistic given the mean): at a coefficient of
//! variation of 2 one row tells the likelihood as much as 22 tell Pearson's
//! second moment, whose few early squares, of a law of excess kurtosis
//! `6φ` for the Gamma, mostly fall far below their mean. Each row's
//! deviance is taken at the fit before it, out of sample, so it carries
//! the fit's error once, `(1 + h)`, `h = W s²`. That normalisation is
//! exact for a linear Gaussian model whose prior is true, and first order
//! here, worst where `h` is large: the first rows, whose predictive
//! variance is mostly the fit's own error, and whose deviance's lower tail
//! then reads the noise low. So a row counts by the noise's share of its
//! predictive variance, `k = 1/(1 + h)` (the smooth form of Pearson's
//! precise-rows rule below and of the level's wait; it needs no `φ`), and
//! the count is rows of noise information, which widens the bound exactly
//! where the estimate is thin:
//!
//! ```text
//! d̃ = d(y, μ̂) / (1 + h),   k = 1 / (1 + h)
//! S_D ← λ S_D + w k d̃,   W ← λ W + w k,   D = S_D / W,   ν = W / ρ
//! φ̃ = D                                          (the Tweedie: its saddlepoint estimate)
//! φ̃ = 1/a,  a = (3 − h_D + √((h_D − 3)² + 24 h_D)) / (12 h_D),  h_D = D/2   (the Gamma)
//! ```
//!
//! (the Gamma's `a` solves `ln a − ψ(a) = D/2`, its shape's likelihood
//! equation at the means, in a closed form within 1.4% of the root from
//! `φ = 0.01` to 50, so no special function is called on a row).
//! Counted whole, the rows under a count of 10 left the bound under the
//! true `φ` at twice its rate (12.2% of rows at a count of 2 to 5 for the
//! Gamma at a coefficient of variation of 2, at 95%); weighted, at most
//! 1.4% at any count (4.5% at 90%), and the rows served at a count of 2 to
//! 5 realise 1.03 times their reading where they realised 2.01.
//!
//! *The Tweedie's start.* Its dispersion is not identified before its first
//! positive target: zeros alone fix `μ^(2−p)/φ`, not `φ`, and as the fit
//! follows them down their deviance `2μ^(2−p)/(2−p)` goes to 0 with it.
//! So while its sums are empty a zero target does not start them (and the
//! gate withholds, reading an empty sum as unbounded), and a refit whose
//! buffer holds no positive target does not seed them. At `p = 1.1`, `φ = 4`
//! (70% of targets 0), 511 rows over 4,000 streams were served before any
//! positive target, and the rows under a count of 10 realised 2.25 and
//! 1.82 times their reading; started at the first positive target and
//! weighted, none, and at most 0.77. Its bound alone still falls under `φ`
//! on 7.5% of rows past a count of 50 (the mean deviance reads a sparse,
//! nearly Poisson Tweedie low, as the Poisson's does at small means); the
//! Pearson floor carries the reading there.
//!
//! *The bound, not the mean.* The gate decides on the estimate, so the
//! rows it serves are those where the estimate came out low: a mean is the
//! number to report and the wrong one to decide on, as the level decides
//! on a bound. The gate reads `φ̃`'s one-sided upper bound at the
//! confidence `c` (`dispersion_confidence`, 0.95 by default), `φ̃
//! ν/χ²_(ν, 1 − c)`, exact for a variance under normal theory, where a row
//! carries 1/2 of information on `ln φ`; the Gamma's and the Tweedie's
//! likelihood carries between 1/2 and 1 (the Gamma's `a²ψ′(a) − a`), so
//! the bound is conservative for their estimate whatever `φ`. In Wilson
//! and Hilferty's cube, `ν/χ² = (1 − c − z√c)⁻³`, `c = 2/(9ν)`, `z` the
//! normal quantile at the confidence (1.645 at 0.95, computed once), it
//! is one square root a row; at 0.95 the factor is 8.5 at `ν = 3`, 2.5
//! at 10, 1.44 at 50, unbounded as `ν` falls, with no cut on the count.
//!
//! *Pearson's estimate as a floor.* Its variance depends on the second
//! moment alone, so where the family's shape is wrong (log-normal amounts
//! fit as a Gamma) it is the consistent one, where the likelihood's
//! converges to the wrong number (0.34 of `φ` at a coefficient of
//! variation of 2); and it is what sees one far target, whose damage to
//! the fit the deviance, linear in it, does not. The gate reads `max(φ_U,
//! φ̂_P)`, `φ̂_P = S_P/W_P` from sums of their own over the rows whose fit
//! was precise, `φ_U s² ≤ 1/16` (a condition known before the row's target,
//! so it does not select the residual):
//!
//! ```text
//! r̃² = (y − μ̂)² / (V(μ̂) (1 + h)),   V = μ̂²/W
//! S_P ← λ S_P + w r̃²,   W_P ← λ W_P + w      (on the precise rows; aged on every row)
//! ```
//!
//! On the other rows the fit's error enters a squared residual `1 + 2φ`
//! times as strongly as `h` says, so a residual against a fit of a handful
//! of rows reads it many times over and, with no decay, stays in the sum.
//!
//! The sums decay on the fit's own clock, as `w_target` does, and a row of
//! weight 0, a null target or a departure from a feature of no spread only
//! ages them. They start from the refit's deviance and Pearson statistic at
//! its commit, on that fit's degrees of freedom, as `G` and `β` are handed
//! over; with no refit, from the level's Pearson statistic, the deviance's
//! sum at the mean deviance whose estimate is that same `φ̂` (the level
//! keeps no sum the deviance could be read from).
//!
//! Over 1,000 streams of 120 rows on the refit path, the rows served erred
//! at most 1.21 times their reading past a count of 5 and up to 1.6 times
//! at a count in (2, 5], where no estimate from five rows removes the
//! selection; under a count of 20 the read is not calibrated row by row.
//! Pearson's estimate through Student's `ν/(ν − 2)`, the first form, erred
//! up to 4 times its reading there and withheld a third of the rows the
//! gate at the true `φ` serves. One far target (1000 times its mean) shuts
//! the gate on the rows after it, whose fit it damaged: its reading is
//! well past the fit's error there, since a variance summary can say that
//! something is wrong but not how much, and with no decay it thins as the
//! damage does. The limit stays 1:
//! the gate withholds a prediction that carries no information, not one
//! short of a precision the user has not asked for, and a served row leaves
//! nothing behind (it is learned either way).
//!
//! **The offset** (`offset`, `exposure`; docs/PLAN.md task 803). A row may
//! carry a known part of its linear predictor, `η = x̃'β + o`, `o` its offset
//! plus the log of its exposure, handed in after its features. Every `η` above
//! holds it: the prediction (known before the target, so out of sample), the
//! step, the gate, the refit, whose buffered rows keep the offset and the
//! exposure as given (no log in the state). Under the log link a row of mean
//! `e^o μ` is, to the family's likelihood, a row of mean `μ` at another weight
//! (the Tweedie's unit deviance has `d(c y, c μ) = c^(2−p) d(y, μ)`), so the
//! level's sums take `y e^(−o)` at `w e^((2−p) o)`, their `Σ w²` the sum of `w`
//! times that weight, and the rows' own `Σ w` beside them for the spread's
//! degrees of freedom; the first Fisher pass is exact as before. Under any
//! other link no one level holds rows of different offsets, and the target
//! starts at once, as one without an intercept does, held by the gate. Under
//! the inverse and power links the curvature's rescale by `β' G β` assumes
//! `η = x̃'β` and is off. An exposure not above 0 has no log: the bank refuses
//! it, and the model reads a row it is handed with one as a row with a
//! feature it cannot read.
//!
//! **Rows that teach nothing.** A row of weight 0 decays `G` and learns
//! nothing; a target
//! that is absent or outside the family's support ([`crate::Family::takes`])
//! does the same for that target, and the bank refuses the chunk naming
//! such a value rather than hand it in. A row whose `η` gives no mean under
//! the inverse or power link (`η ≤ 0`) is not predicted; while the refit
//! waits it teaches the recursion nothing and still joins the refit's
//! buffer, and after the refit the exact step learns it like any other.
//!
//! **The state** is `k(k+1)/2 + k + 1` numbers a target (`G` packed, `β`,
//! the target's weight) and `n_features + 1` more (each feature's mean
//! square over the target's rows, and their weight), 4 more a target for
//! the Gamma's and the Tweedie's dispersion under the gate, the shared weight,
//! the squares `Q` beside it (a number and a power of two a target, *The
//! gate*), kept once: in the default `min_weight` floor's sums for Kish's
//! size where it keeps them, else once a row has weighed other than 0 or 1,
//! with no refit `k + 2` more a target while its level waits,
//! and until each target's refit runs its buffer of `n_features + 2`
//! numbers a row (one more each for an offset and an exposure): `refit_rows` rows under a count, and under the adaptive
//! default up to `max_state_bytes` a group, 256 KB, all targets together.
//! Bounded by the model's shape and the cap, never by the stream's length.
//! A spec's `refit_budget` reserves that cap for each group as the bank
//! first sees it, so the default budget of 320 MiB admits 1,280 groups'
//! refits at a time; a refit that has run returns its reservation.
//! There is no window. The window's sums would be each row's contribution
//! at the fit that scored it, so a window needs its rows, `(k + 4)`
//! numbers each (384 KB at 20 coefficients and 2,000 rows), refit to
//! convergence on every row at `passes · N · k²` a row; statsmodels'
//! `GLM` on the window's rows would check it, as `expectile`'s window is
//! checked. It is left out for that cost, not for want of a check.

use serde::{Deserialize, Serialize};

use crate::family::{Family, GlmFamily, GlmLink, Working};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::solve::dot_aug;
use crate::{Decay, RefitStatus, Stamp};
use level::Level;

mod cadence;
#[cfg(test)]
mod cadence_tests;
#[cfg(test)]
mod collapse_tests;
#[cfg(test)]
mod curvature_tests;
#[cfg(test)]
mod first_rows_tests;
#[cfg(test)]
mod gate_read_tests;
#[cfg(test)]
mod guard_tests;
mod level;
#[cfg(test)]
mod level_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod offset_tests;
#[cfg(test)]
mod ownership_tests;
#[cfg(test)]
mod prox_tests;
#[cfg(test)]
mod refit_clock_tests;
#[cfg(test)]
mod review_tests;
#[cfg(test)]
mod se_gate_tests;
#[cfg(test)]
mod second_order_tests;
#[cfg(test)]
mod standardize_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_584;
#[cfg(test)]
mod twin_tests;
#[cfg(test)]
mod weight_scale_tests;

/// The most IRLS passes a refit takes; one that takes them all is counted
/// in the model's `solve_failures`. Run to its rounding ([`refit_fit`]),
/// a refit of 210 rows at 20 features took at most 7 passes
/// for the Poisson, 33 for the Tweedie at `p = 1.5` and 75 for the Gamma
/// under the log link, whose Fisher scoring converges only linearly (50
/// seeds each, 2026-11-22; 9, 24 and 41 while it stopped at a step of
/// 1e-11).
pub const GLM_REFIT_PASSES: u32 = 100;

/// The step cap a target's rows are held to while its refit waits, below
/// `max_step` (the module docs): the cap the study found to hold every seed.
pub const WAITING_CAP: f64 = 1.0;

/// The least of [`default_glm_refit_rows`], kept for direct Rust callers.
pub const DEFAULT_GLM_REFIT_ROWS: u32 = 200;

/// Adaptive refit leverage ceiling (`h_max ≤ 1/16`, equivalently linear-
/// predictor Fisher SE `SE(η̂_i) ≤ σ_i / 4`, leave-one-out variance inflation
/// `1 / (1 − h_i) ≤ 16/15`, and Kish count `n_kish ≥ 16 · edf`).
const ADAPTIVE_H_CUT: f64 = crate::refit_rule::H_CUT;

/// The adaptive refit's rule for a fit whose largest leverage is past
/// [`ADAPTIVE_H_CUT`], the bulk's: at most one row in 20 above half the
/// cut, the rows' Kish count at least `edf / ADAPTIVE_H_CUT`, and the rows
/// at or under half the cut determining by themselves at least half of the
/// fit's `edf`: `edf_alone`, the effective degrees of freedom of their
/// information beside the ridge, `tr(G_b (G_b + R I)⁻¹)`. So a few rows of
/// high leverage may pin a direction the bulk also determines -- an
/// outlier's -- but not be what determines the fit. Under a Tweedie power
/// of 3, a target near 0 (`2.7e-15`) gave a 128-row fit whose `η` met that
/// row's and one other's `ln y`, every other row's `μ` far past its own and
/// its Fisher weight `μ^(2−p)` with it: `|β|` 29, the rest determining 0.94
/// of its 2.82. Where the bulk carries the fit the two are about equal (an
/// outlier's row at `h` 0.997: 2.96 of 2.99; the fits this rule settled
/// over the 500 default streams of `test_second_opinion_glm.py`).
fn bulk_settled(hi_count: usize, n_rows: usize, n_kish: f64, edf: f64, edf_alone: f64) -> bool {
    20 * hi_count <= n_rows && n_kish >= (1.0 / ADAPTIVE_H_CUT) * edf && 2.0 * edf_alone >= edf
}

/// `tr(G (G + P)⁻¹) = k − Σ_e P_e [(G + P)⁻¹]_ee`, the effective degrees of
/// freedom of the information `G` (packed lower) beside the penalty `P`
/// (its diagonal in `pen`), from the factor in `l`; `None` where `G + P`
/// has no factor.
fn edf_of(g: &[f64], pen: &[f64], k: usize, l: &mut Vec<f64>, v: &mut Vec<f64>) -> Option<f64> {
    if !factor_ridged(g, pen, k, l) {
        return None;
    }
    let mut tr = 0.0;
    for (e, p) in pen.iter().enumerate().take(k) {
        tr += p * inverse_diagonal(l, k, e, v);
    }
    Some(k as f64 - tr)
}

/// `[(L Lᵀ)⁻¹]_ee = |L⁻¹ e|²`, a forward solve of the unit vector `e`.
fn inverse_diagonal(l: &[f64], k: usize, e: usize, v: &mut Vec<f64>) -> f64 {
    v.resize(k, 0.0);
    v[..e].fill(0.0);
    for i in e..k {
        let mut s = if i == e { 1.0 } else { 0.0 };
        for m in e..i {
            s -= l[at(i, m)] * v[m];
        }
        v[i] = s / l[at(i, i)];
    }
    v[e..].iter().map(|t| t * t).sum::<f64>()
}

/// The largest share of its own coefficient a penalty's pseudo-row holds,
/// `max_e P_e [(G + P)⁻¹]_ee`, from the factor of `G + P` in `l`: the
/// leverage of the pseudo-row `√P_e e` in the fit. Where it is past
/// [`ADAPTIVE_H_CUT`] the penalty, not the rows, determines a coefficient,
/// and every row's leverage is small because the penalty holds the fit.
/// A coefficient no row touches (`G_ee = 0`: a feature 0 on every row) is
/// the penalty's whole, and stays so whatever rows come, so it is not
/// read: its slope is 0 and no row's prediction depends on it.
fn ridge_share(g: &[f64], l: &[f64], pen: &[f64], k: usize, v: &mut Vec<f64>) -> f64 {
    (0..k)
        .filter(|&e| pen[e] > 0.0 && g[at(e, e)] > 0.0)
        .map(|e| pen[e] * inverse_diagonal(l, k, e, v))
        .fold(0.0, f64::max)
}

/// The most bytes one group's refit buffers may hold, all its targets
/// together: 256 KB. The buffers are the one part of the state whose size
/// is not the model's shape alone, and their size is known from the
/// settings, `8 · targets · refit_rows · (features + 2)` bytes
/// ([`GlmCfg::refit_bytes`]), so a configuration past it is refused as it
/// is built, never found as the rows run.
pub const GLM_GROUP_REFIT_CAP: usize = crate::clock_span::DEFAULT_STATE_BYTES as usize;

/// Maximum rows per target that fit inside a group byte cap `cap` for GLM's
/// refit buffers (`8 · targets · rows · (features + 2) ≤ cap`).
pub fn adaptive_glm_refit_cap_rows(n_features: usize, n_targets: usize, cap: u64) -> u32 {
    let row_bytes = 8u64
        .saturating_mul(n_targets.max(1) as u64)
        .saturating_mul((n_features as u64).saturating_add(2));
    u32::try_from(cap / row_bytes.max(1)).unwrap_or(u32::MAX)
}

/// Whether the default adaptive refit is enabled for `n_features`,
/// `n_targets`, `fit_intercept` and group byte cap `cap`: enabled whenever
/// `cap` holds at least `2 k` rows per target (with no fixed feature-count
/// cliff), and off when `cap` is too small so `max_step = 1` stands in.
pub fn default_glm_adaptive_refit(
    n_features: usize,
    n_targets: usize,
    fit_intercept: bool,
    cap: u64,
) -> bool {
    default_glm_adaptive_refit_with(n_features, 0, n_targets, fit_intercept, cap)
}

/// [`default_glm_adaptive_refit`] for rows that carry `extras` values after
/// their features (an offset, an exposure), which a buffered row keeps.
pub fn default_glm_adaptive_refit_with(
    n_features: usize,
    extras: usize,
    n_targets: usize,
    fit_intercept: bool,
    cap: u64,
) -> bool {
    let k = (n_features + usize::from(fit_intercept)).max(1) as u32;
    adaptive_glm_refit_cap_rows(n_features + extras, n_targets, cap) >= 2u32.saturating_mul(k)
}

/// A fixed-count refit size held to [`GLM_GROUP_REFIT_CAP`], with no
/// feature-count cliff (bounded strictly by the byte cap).
pub fn default_glm_refit_rows(n_features: usize, n_targets: usize) -> u32 {
    default_glm_refit_rows_within(n_features, n_targets, GLM_GROUP_REFIT_CAP as u64)
}

/// [`default_glm_refit_rows`] held to a group's `max_state_bytes` of `cap`
/// (bounded strictly by `cap`, with no feature-count cliff).
pub fn default_glm_refit_rows_within(n_features: usize, n_targets: usize, cap: u64) -> u32 {
    let k = n_features as u32 + 1;
    let fits = adaptive_glm_refit_cap_rows(n_features, n_targets, cap);
    let rows = DEFAULT_GLM_REFIT_ROWS
        .max(10u32.saturating_mul(k))
        .min(fits);
    if rows < 2u32.saturating_mul(k) {
        0
    } else {
        rows
    }
}

/// The step cap a spec without one gets: off where the refit runs, 1 where
/// it does not (the study's cap 1 held all 50 seeds; cap 2 left one Poisson
/// seed 4.2 standard errors off).
pub fn default_glm_max_step(refit_rows: u32) -> f64 {
    if refit_rows > 0 { f64::INFINITY } else { 1.0 }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    pub family: GlmFamily,
    pub link: GlmLink,
    /// The Tweedie family's power `p`, or the negative binomial's `α` in
    /// `V(μ) = μ + α μ²`; read by no other family.
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub var_power: f64,
    /// `R`, the penalty `Σ R s_i β_i²/2` on the slopes on the sum scale,
    /// `s_i` each feature's mean square (the module docs): above 0.
    pub ridge: f64,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub min_weight: f64,
    /// Each target's first learned rows fitted to convergence, once; 0 is
    /// off (or delegated to `refit_clock` / `adaptive_refit`).
    pub refit_rows: u32,
    /// The most a learned row may move its own `η`; `inf` is no cap. A state
    /// of before it was renamed holds `step_cap`.
    #[serde(with = "crate::humanfloat::f64_or_tag", alias = "step_cap")]
    pub max_step: f64,
    /// The refit over a span of the clock in place of a count of rows: each
    /// target's rows from its first learned row through the first at least
    /// this many clock units after it (seconds on a temporal clock), once
    /// they hold a row per coefficient. `refit_rows` is 0 beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit_clock: Option<f64>,
    /// The bytes a group's refit buffers may hold, a count's checked as the
    /// model is built and a span's as they fill: `None` is
    /// [`GLM_GROUP_REFIT_CAP`], at most the run's max_total_bytes (docs/PLAN.md task 538).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Adaptive doubling refit gated on leverage (`h_max ≤ 1/16`, or ≥95% of
    /// rows at `h_i ≤ 1/32` whose information alone determines at least half
    /// of `edf`; either with `n_kish ≥ 16 · edf` and no penalty's pseudo-row
    /// holding more than 1/16 of its coefficient, or the rows of the last
    /// check faded under decay to 7.5% of their weight) and bounded strictly
    /// by `max_state_bytes` (the module docs).
    #[serde(default, skip_serializing_if = "is_false")]
    pub adaptive_refit: bool,
    /// What each slope's penalty is measured in (docs/PLAN.md task 607):
    /// `None`, the form of every state written before the setting, the
    /// feature's mean square about 0, `R s_i` (free of the feature's scale,
    /// not of its level); `Some(true)` its spread about its mean beside an
    /// intercept (its mean square without one), `ewridge`'s
    /// `standardize=True`, free of both; `Some(false)` the raw units, `R` on
    /// every slope, `ewridge`'s `standardize=False`. Absent when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standardize: Option<bool>,
    /// The solve cadence in clock units, as `expectile`'s (the `cadence`
    /// module): `None`, or at most 0, steps the fit on every row; above 0
    /// the coefficients are held between solves, which come once that much
    /// clock has passed since the last, `inf` never on the clock. Refused
    /// under the inverse and power links. Absent when not given.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::humanfloat::opt_f64_or_tag"
    )]
    pub solve_every: Option<f64>,
    /// The most rows with weight between two solves under a cadence, at
    /// least 1; `None` is no cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows_between_solves: Option<u32>,
    /// The one-sided confidence of the upper bound the gate reads the
    /// Gamma's and the Tweedie's dispersion at (the module docs, *The
    /// gate*), strictly between 0 and 1; [`DEFAULT_GLM_DISPERSION_CONFIDENCE`]
    /// by default, absent from the file at it, so a configuration or a
    /// state written before the setting reads the same.
    #[serde(
        default = "default_glm_dispersion_confidence",
        skip_serializing_if = "is_default_glm_dispersion_confidence"
    )]
    pub dispersion_confidence: f64,
    /// The gate's limit on the standard error of the linear predictor at a
    /// row, on `η`'s own scale (the module docs, *The gate*): above 0,
    /// `inf` no limit; [`DEFAULT_GLM_MAX_SE`] by default, absent from the
    /// file at it.
    #[serde(
        default = "default_glm_max_se",
        skip_serializing_if = "is_default_glm_max_se",
        with = "crate::humanfloat::f64_or_tag"
    )]
    pub max_se: f64,
    /// Emit each target's `se_eta`, the standard error of the linear
    /// predictor the gate reads ([`crate::Extra::Glm`]). Absent when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_se_eta: bool,
    /// Each row carries an offset after its features, added to the linear
    /// predictor: `η = x̃'β + o` (the module docs, *The offset*). Absent
    /// when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub offset: bool,
    /// Each row carries an exposure after its features (and after its
    /// offset where there is one), above 0, whose log is added to the
    /// linear predictor: `η = x̃'β + ln u`. Absent when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub exposure: bool,
}

fn default_glm_max_se() -> f64 {
    DEFAULT_GLM_MAX_SE
}

fn is_default_glm_max_se(c: &f64) -> bool {
    c.to_bits() == DEFAULT_GLM_MAX_SE.to_bits()
}

/// The default of [`GlmCfg::dispersion_confidence`]: the level's own 95%.
pub const DEFAULT_GLM_DISPERSION_CONFIDENCE: f64 = 0.95;

fn default_glm_dispersion_confidence() -> f64 {
    DEFAULT_GLM_DISPERSION_CONFIDENCE
}

fn is_default_glm_dispersion_confidence(c: &f64) -> bool {
    c.to_bits() == DEFAULT_GLM_DISPERSION_CONFIDENCE.to_bits()
}

impl GlmCfg {
    /// Whether the fit is solved on a cadence ([`Self::solve_every`] above
    /// 0) rather than stepped on every row.
    pub fn scheduled(&self) -> bool {
        self.solve_every.is_some_and(|e| e > 0.0)
    }

    /// Whether each target keeps its features' means: the spread about
    /// them is the penalty's scale ([`Self::standardize`] true, beside an
    /// intercept).
    pub fn keeps_means(&self) -> bool {
        self.standardize == Some(true) && self.fit_intercept
    }

    /// Whether the penalty is free of each feature's level beside an
    /// intercept (`standardize` `True` or `False`): the fit re-solved at a
    /// moved penalty leaves the intercept unheld while `G₀₀` keeps normal
    /// precision, since a hold of the intercept as it stands is a pull on
    /// the slopes once a feature sits far from 0. Under `False` the penalty
    /// moves only with the rows' mean weight: at weights of 0 and 1 never.
    pub fn penalty_free_of_level(&self) -> bool {
        self.standardize.is_some() && self.fit_intercept
    }

    /// Whether the gate reads the error of the linear predictor: under
    /// `standardize = true` beside an intercept, with the log or logit link.
    pub fn uses_gate(&self) -> bool {
        self.keeps_means() && self.link.defined_at_zero()
    }

    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// Whether each row carries an offset, an exposure or both after its
    /// features (the module docs, *The offset*).
    #[inline]
    pub fn has_offset(&self) -> bool {
        self.offset || self.exposure
    }

    /// The values a row carries after its features: its offset, then its
    /// exposure, each where the spec has one.
    #[inline]
    pub fn row_extras(&self) -> usize {
        usize::from(self.offset) + usize::from(self.exposure)
    }

    /// The numbers a refit buffer keeps a row: its features, its target, its
    /// weight decayed to now, and the values it carries after its features
    /// as it carried them ([`Self::row_extras`]), so the buffer holds what
    /// the row held and no logarithm.
    #[inline]
    pub fn buffer_width(&self) -> usize {
        self.n_features + 2 + self.row_extras()
    }

    /// The offset `o` that the values after a row's features give (its
    /// offset, plus the log of its exposure), added to its linear predictor:
    /// 0 with neither. Not finite where an exposure is not above 0 or a
    /// value is missing.
    #[inline]
    pub fn offset_of(&self, extras: &[f64]) -> f64 {
        let mut o = 0.0;
        let mut i = 0;
        if self.offset {
            o += extras.first().copied().unwrap_or(f64::NAN);
            i = 1;
        }
        if self.exposure {
            o += extras.get(i).copied().unwrap_or(f64::NAN).ln();
        }
        o
    }

    /// A row as the model is handed it split into its features and its
    /// offset ([`Self::offset_of`]; 0 where the spec has none).
    #[inline]
    pub fn split_row<'a>(&self, x: &'a [f64]) -> (&'a [f64], f64) {
        if self.has_offset() {
            let (f, e) = x.split_at(self.n_features.min(x.len()));
            (f, self.offset_of(e))
        } else {
            (x, 0.0)
        }
    }

    /// The linear predictor of a refit buffer's row at `b`: `x̃'b`, plus
    /// the row's offset where it carries one.
    #[inline]
    fn eta_buffered(&self, b: &[f64], row: &[f64]) -> f64 {
        let nf = self.n_features;
        let eta = dot_aug(b, &row[..nf], self.fit_intercept);
        if self.has_offset() {
            eta + self.offset_of(&row[nf + 2..])
        } else {
            eta
        }
    }

    /// Whether the first rows are refit, after a count, a span, or adaptively.
    pub fn refits(&self) -> bool {
        self.refit_rows > 0 || self.refit_clock.is_some() || self.adaptive_refit
    }

    /// Maximum rows per target an adaptive refit may buffer within [`Self::cap`].
    pub fn adaptive_cap_rows(&self) -> u32 {
        adaptive_glm_refit_cap_rows(
            self.n_features + self.row_extras(),
            self.n_targets,
            self.cap(),
        )
    }

    /// The bytes a group's refit buffers may hold: `max_state_bytes`, or
    /// [`GLM_GROUP_REFIT_CAP`], 256 KB.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(GLM_GROUP_REFIT_CAP as u64)
    }

    /// The most bytes one group's refit buffers hold: `refit_rows` rows of
    /// `n_features + 2` numbers for each target.
    pub fn refit_bytes(&self) -> usize {
        8usize
            .saturating_mul(self.n_targets)
            .saturating_mul(self.refit_rows as usize)
            .saturating_mul(self.buffer_width())
    }

    /// Whether one group's refit buffers fit [`GLM_GROUP_REFIT_CAP`]: the
    /// refusal names the bytes and the most `refit_rows` that fits.
    pub fn check_refit_cap(&self) -> Result<(), String> {
        let cap = usize::try_from(self.cap()).unwrap_or(usize::MAX);
        if self.refit_bytes() <= cap {
            return Ok(());
        }
        let fits = cap / (8 * self.n_targets.max(1) * self.buffer_width());
        Err(format!(
            "glm: refit_rows = {} holds {} rows of {} numbers for each of {}, {} bytes \
                 a group, past the cap of {cap} bytes a group's refit may hold \
                 (max_state_bytes). Set refit_rows to at most {fits}, to 0 for the step cap \
                 alone, or raise max_state_bytes.",
            self.refit_rows,
            self.refit_rows,
            self.buffer_width(),
            crate::model::count(self.n_targets, "target"),
            self.refit_bytes(),
        ))
    }

    pub fn family(&self) -> Family {
        Family {
            family: self.family,
            link: self.link,
            power: self.var_power,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("glm: {e}")));
        no.take(crate::model::check_dims(
            "glm",
            self.n_features,
            self.n_targets,
        ));
        no.take(self.family().check("glm"));
        no.take(crate::model::check_min_weight("glm", self.min_weight));
        if !(self.ridge > 0.0 && self.ridge.is_finite()) {
            no.refuse(format!(
                "glm: ridge must be above 0 and finite, but it is {}. Set ridge to a positive \
                 number, such as the default 1: it keeps every solve defined before the \
                 coefficients are determined.",
                self.ridge
            ));
        }
        let c = self.dispersion_confidence;
        if !(c > 0.0 && c < 1.0) {
            no.refuse(format!(
                "glm: dispersion_confidence must be strictly between 0 and 1, but it is {c}. \
                 Set it to the confidence of the upper bound on the dispersion that decides \
                 which predictions are withheld, such as the default 0.95."
            ));
        }
        if self.max_se.is_nan() || self.max_se <= 0.0 {
            no.refuse(format!(
                "glm: max_se must be above 0, but it is {}. Set it to the largest standard \
                 error, on the link's scale, at which a prediction is served, such as the \
                 default 1, or to inf for no limit.",
                self.max_se
            ));
        }
        if self.emit_se_eta && !self.uses_gate() {
            no.refuse(
                "glm: emit_se_eta emits the standard error that decides which predictions are \
                 withheld, which is read only under standardize=True beside an intercept with \
                 the log or logit link. Set those, or leave emit_se_eta out.",
            );
        }
        if self.max_step.is_nan() || self.max_step <= 0.0 {
            no.refuse(format!(
                "glm: max_step must be above 0, but it is {}. Set it to how far one row may \
                 move its own η, such as 1, or to inf for no cap.",
                self.max_step
            ));
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "glm",
            self.max_state_bytes,
        ));
        no.take(self.check_refit_cap());
        if let Some(d) = self.refit_clock {
            if !(d.is_finite() && d > 0.0) {
                no.refuse(format!(
                    "glm: refit_span must be a finite number of clock units above 0, but it is \
                     {d}. Give the span of clock whose rows the refit fits, or leave it out \
                     for refit_rows."
                ));
            }
            if self.refit_rows > 0 {
                no.refuse(format!(
                    "glm: refit_span and refit_rows = {} are two refits of the first rows, \
                     and a target is refit once. Leave one of them out.",
                    self.refit_rows
                ));
            }
        }
        if self.adaptive_refit {
            if self.refit_rows > 0 || self.refit_clock.is_some() {
                no.refuse(
                    "glm: adaptive_refit cannot be combined with explicit refit_rows or \
                     refit_span. Leave one mode out.",
                );
            }
            let min_rows = self.k_total().max(1) as u32;
            let cap_rows = self.adaptive_cap_rows();
            if self.n_targets > 0 && cap_rows < min_rows {
                no.refuse(format!(
                    "glm: adaptive_refit needs room for at least {min_rows} rows per target, \
                     but {} holds only {cap_rows}. Raise max_state_bytes, \
                     or set refit_rows = 0 for the step cap alone.",
                    crate::cap_words::cap_paren(self.cap())
                ));
            }
        }
        if !self.link.defined_at_zero() && (!self.refits() || !self.fit_intercept) {
            no.refuse(format!(
                "glm: the {} link needs a refit of the first rows and fit_intercept, but \
                 {}. Its mean is positive only where η is above 0, so the recursion's \
                 own start, every coefficient 0, gives none; the refit starts from the \
                 intercept at the link of the targets' mean. Leave refit_rows out for the \
                 default refit (or give it, or refit_span), keep the intercept, or use the \
                 log link.",
                self.link.name(),
                if !self.refits() {
                    "no refit runs (refit_rows is 0 and refit_span is not set, or \
                     max_state_bytes holds too few rows for the default refit)"
                } else {
                    "fit_intercept is off"
                }
            ));
        }
        if let Some(e) = self.solve_every {
            no.take(crate::model::check_solve_every("glm", e));
        }
        if self.max_rows_between_solves == Some(0) {
            no.refuse(
                "glm: max_rows_between_solves must be at least 1, but it is 0. Set it to the most \
                 rows between two solves, 1 for every row, or leave it out for no cap.",
            );
        }
        if self.scheduled() && !self.link.defined_at_zero() {
            no.refuse(
                "glm: solve_every holds the coefficients between solves, but the inverse and \
                 power links step each row exactly to keep the fit where it gives a mean, and \
                 a fit held past that edge gives none for a whole period. Leave solve_every \
                 out, or use the log link.",
            );
        }
        no.finish()
    }
}

/// One target's refit buffer: its learned rows, `n_features + 2` numbers
/// each -- the features, the target and the row's weight decayed to now --
/// until the refit runs or is given up, and how it went.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GlmRefit {
    rows: Vec<f64>,
    learned: u32,
    done: bool,
    passes: u32,
    failed: bool,
    over_budget: bool,
    /// Under a refit over a span of the clock, the stamp of the target's
    /// first learned row, from which the span runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    first: Option<Stamp>,
    /// Under adaptive refit, the row count of the previous doubling check;
    /// 0 before any check or when non-adaptive.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    tried: u32,
    /// Under adaptive refit, the share of their weight the rows held at
    /// the previous check keep now: the product of the decay factors since
    /// it, 1 with no decay ([`crate::refit_rule::DECAY_PLATEAU_KEPT`]).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    kept: f64,
    /// Under adaptive refit, the share of its weight the row midway
    /// through the rows since the previous check keeps now
    /// ([`crate::refit_rule::midway`]): the product of the decay factors
    /// since it, 1 before it comes. The plateau needs the fade spread over
    /// those rows, this at least the square root of `kept`
    /// ([`crate::refit_rule::plateaued`]). A state of schema 74 or earlier
    /// has none, and reads 1: the decay since its load.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    kept_mid: f64,
    /// While the refit is pending (`!done`), whether the last learned step for
    /// this target was cut by [`WAITING_CAP`]: a cut step says the fit
    /// disagreed with the row by more than the gate allows, so the following
    /// row is withheld as `not_identified` until an uncut step or a refit
    /// replaces it. Cleared when the refit finishes or is given up, so post-
    /// commit states omit it.
    #[serde(default, skip_serializing_if = "is_false")]
    cut_step: bool,
    /// While the refit is pending (`!done`), whether the initial start fell
    /// back to the bounded one-pass step from `g(ȳ)` (because fewer than
    /// `k_total` rows were buffered at `identify` or the penalized IRLS start
    /// was rejected for clipping / extreme leverage). Under a finite SE gate,
    /// rows are withheld as `not_identified` until a clean IRLS start installs
    /// or the refit commits (GATE-01). Cleared on install, commit, or give-up.
    #[serde(default, skip_serializing_if = "is_false")]
    fallback: bool,
    /// Under adaptive refit, while the buffer slides at the room's limit
    /// (the module docs, *The replay and the slide*): the oldest learned
    /// rows frozen out of `rows` at the batch fit of their time, `learned`
    /// counting them too, so the buffer holds `learned − frozen` rows. 0
    /// before the room is reached, and once the refit has run.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    frozen: u32,
    /// The frozen rows' information at the fit each was frozen at, packed
    /// lower, `k(k+1)/2` numbers, decayed as the buffer's weights are: the
    /// quadratic `½ b'G_f b − h_f'b` that stands for their deviance in every
    /// later fit of the buffer. Empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_gram: Vec<f64>,
    /// `h_f = Σ (c x̃ x̃'b_z + v s x̃)` over the frozen rows (`c` a row's
    /// Fisher weight, `s` its score, at the fit `b_z` it was frozen at),
    /// `k` numbers. Empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_score: Vec<f64>,
    /// Whether the refit reached the room's limit before its replay passed
    /// (the module docs): latched, counted in `summary()`'s
    /// `refit_at_room` whether or not it has committed since.
    #[serde(default, skip_serializing_if = "is_false")]
    at_room: bool,
    /// Under adaptive refit, whether the last doubling's replay passed
    /// while another rule held its commit back: the room's try between
    /// doublings then commits rather than sliding.
    #[serde(default, skip_serializing_if = "is_false")]
    replayed: bool,
}

fn one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl GlmRefit {
    /// The plateau's shares age by a row's decay factor `lam`: the last
    /// check's row's on every row, the midway row's once the buffer holds
    /// it ([`crate::refit_rule::midway`]). Before the first check neither
    /// is read, and the midway row's stays 1.
    fn age_kept(&mut self, lam: f64) {
        self.kept *= lam;
        if self.tried > 0 && self.learned > crate::refit_rule::midway(self.tried) {
            self.kept_mid *= lam;
        }
    }

    fn new() -> Self {
        Self {
            rows: Vec::new(),
            learned: 0,
            done: false,
            passes: 0,
            failed: false,
            over_budget: false,
            first: None,
            tried: 0,
            kept: 1.0,
            kept_mid: 1.0,
            cut_step: false,
            fallback: false,
            frozen: 0,
            frozen_gram: Vec::new(),
            frozen_score: Vec::new(),
            at_room: false,
            replayed: false,
        }
    }

    fn status(&self) -> RefitStatus {
        RefitStatus {
            learned: self.learned,
            done: self.done,
            passes: self.passes,
            abandoned: false,
            failed: self.failed,
            over_budget: self.over_budget,
            at_room: self.at_room,
        }
    }

    /// The rows the buffer holds: those learned less those frozen.
    fn held(&self) -> u32 {
        self.learned - self.frozen
    }

    /// The frozen rows' sums, where the buffer slides.
    fn frozen(&self) -> Option<Frozen<'_>> {
        (self.frozen > 0).then_some(Frozen {
            gram: &self.frozen_gram,
            score: &self.frozen_score,
        })
    }

    /// The frozen sums age with the buffer's weights.
    fn age_frozen(&mut self, lam: f64) {
        self.frozen_gram.iter_mut().for_each(|g| *g *= lam);
        self.frozen_score.iter_mut().for_each(|h| *h *= lam);
    }

    /// Free the buffer and the frozen sums: the refit has run.
    fn free(&mut self) {
        self.rows = Vec::new();
        self.replayed = false;
        self.frozen = 0;
        self.frozen_gram = Vec::new();
        self.frozen_score = Vec::new();
    }

    /// Whether the buffer's shape is its mode's: `learned` rows of `width`
    /// numbers while it waits, fewer than its cap/count, none once done.
    fn fits(&self, width: usize, cfg: &GlmCfg) -> bool {
        let clocked = cfg.refit_clock.is_some();
        let adaptive = cfg.adaptive_refit;
        if self.frozen > self.learned {
            return false;
        }
        let n = if self.done { 0 } else { self.held() as usize };
        let limit_ok = if self.done || clocked {
            true
        } else if adaptive {
            self.held() < cfg.adaptive_cap_rows().max(1)
        } else {
            self.learned < cfg.refit_rows.max(1)
        };
        let adaptive_fields_ok = if adaptive {
            // The midway row came after the last check's, so it keeps at
            // least as much: each keeps the product of the factors since it,
            // and rounding is monotone factor by factor.
            self.tried <= self.learned
                && (0.0..=1.0).contains(&self.kept)
                && (self.kept..=1.0).contains(&self.kept_mid)
        } else {
            self.tried == 0 && self.kept == 1.0 && self.kept_mid == 1.0
        };
        let k = cfg.k_total();
        let frozen_ok = if self.frozen == 0 {
            self.frozen_gram.is_empty() && self.frozen_score.is_empty()
        } else {
            adaptive
                && !self.done
                && self.frozen_gram.len() == k * (k + 1) / 2
                && self.frozen_score.len() == k
                && self
                    .frozen_gram
                    .iter()
                    .chain(&self.frozen_score)
                    .all(|v| v.is_finite())
        };
        n.checked_mul(width) == Some(self.rows.len())
            && limit_ok
            && adaptive_fields_ok
            && frozen_ok
            && (!self.done || !self.replayed)
            && (!self.done || !self.cut_step)
            && (!self.done || !self.fallback)
            && (clocked || self.first.is_none())
            // A span runs from the first row it holds.
            && (!clocked || self.done || self.learned == 0 || self.first.is_some())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Glm {
    cfg: GlmCfg,
    w_sum: f64,
    /// Per target, the weight of the rows that carried it in the family's
    /// support, decayed: what its `min_weight` is checked against.
    w_target: Vec<f64>,
    /// Per target, `w_target`'s sum with each weight's decay squared,
    /// `d ← λ² d + w` on the rows that age and add to `w_target`: under a
    /// half-life `G⁻¹` overstates the fit's variance by `w_target / λ d`,
    /// which the gate and the second-order term read ([`Glm::learn`]), each
    /// at the weights' own size ([`Glm::w_target_sq`]). Without decay it is
    /// `w_target` to the bit. No default: a state without it is not
    /// glm's at this schema, and one read as 0 would switch the term off.
    w_target_d2: Vec<f64>,
    /// Per target, `Q = Σw²` of the rows `w_target` sums, each weight's
    /// decay squared as in `w_target_d2` (`Q ← λ² Q + w²`): the weights' own
    /// size `u = Q / w_target_d2` ([`Glm::weight_unit`]), at which the gate
    /// reads the rows (the module docs, *The gate*), so that a factor on
    /// every weight moves no reading. The same sum as [`Glm::kish`]'s, so
    /// kept only while that one is not: from the first learned row whose
    /// weight is neither 0 nor 1, started there from `w_target_d2` (the same
    /// sum to the bit while every weight has been 0 or 1), and handed to
    /// `kish` when the floor takes up Kish's size. Empty, and not written,
    /// otherwise, where `Q` is `kish`'s or `w_target_d2` itself.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    w_target_sq: crate::sqsum::Squares,
    /// Per target, `G`'s lower triangle packed row by row.
    gram: Vec<Vec<f64>>,
    beta: Vec<Vec<f64>>,
    /// Per target with the refit on; empty with it off.
    refit: Vec<GlmRefit>,
    /// Solves that failed (`G + R I` not positive definite in floating
    /// point), refits that failed or ran to their pass cap, and exact row
    /// steps whose root ran to its pass cap.
    pub(crate) solve_failures: u64,
    /// Per target, per feature (`n_features` numbers a target, target by
    /// target), the feature's weighted mean square over the rows that teach
    /// that target (a row of positive weight whose target is in the
    /// family's support), decayed on the clock. The penalty on each of the
    /// target's slopes is `R` times it ([`penalty_of`]), so that `R` is `R`
    /// pseudo-rows in every feature's own units, read from the rows the
    /// target's fit is of: a row with the target null moves it no more than
    /// a row of weight 0 (hard rule 9), whatever the other targets carry.
    /// One target's is written as one target's always was; a state of
    /// schema 72 or earlier held one shared by every target, and loads with
    /// it copied to each.
    x_square: Vec<f64>,
    /// Per target, the weight of the rows its [`Self::x_square`] is the
    /// mean square of, decayed on every row: a number where there is one
    /// target, as before there was one a target.
    #[serde(with = "per_target_weight")]
    x_weight: Vec<f64>,
    /// Per target, per feature, laid out as [`Self::x_square`]: the
    /// feature's weighted mean over the same rows, under `standardize`
    /// beside an intercept ([`GlmCfg::keeps_means`]), where `x_square` holds
    /// the spread about it. Empty otherwise, so such a state writes none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    x_mean: Vec<f64>,
    /// Per target, under the gate of a family whose dispersion is estimated
    /// ([`Glm::tracks_dispersion`]), `[S_D, W, S_P, W_P]` target by target:
    /// the decayed sum of the rows' weighted recursive unit deviances and
    /// its weight, from which the family's estimate is read, and Pearson's
    /// sums over the rows whose fit was precise, the floor under it
    /// ([`Glm::age_dispersion`]). Empty otherwise, so such a state writes
    /// none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    dispersion: Vec<f64>,
    /// Per target, under the gate for Poisson and Binomial families, the
    /// decayed sum of weighted observed events `Σ λ^age w y` (GLF-04): bounds
    /// the plug-in Fisher information `G₀₀` in `reading_with` when the count is
    /// small so an upward-biased `μ̂` cannot understate its own SE. Empty for
    /// other families and for states loaded from schema <= 73.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    obs_events: Vec<f64>,
    /// Per target, under the gate for compound-Poisson Tweedie (`1 < p < 2`),
    /// `[S_pos, S_rows]` (decayed positive-row count and decayed teaching-row
    /// count; GLF-03): supplies the zero-fraction dispersion bound alongside
    /// the saddlepoint deviance when zeros dominate. Empty for other families
    /// and for states loaded from schema <= 73.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tweedie_pos: Vec<f64>,
    /// The normal quantile of [`GlmCfg::dispersion_confidence`], computed
    /// as the model is built or loaded ([`dispersion_z`]), not on a row.
    #[serde(skip)]
    bound_z: f64,
    /// Under a refit over a span of the clock: the clock summed from the
    /// rows' steps, a row's place where no stamp is handed.
    #[serde(default, skip_serializing_if = "is_zero")]
    own: f64,
    /// The bytes a row would have taken the refit buffers to, past
    /// [`GLM_GROUP_REFIT_CAP`]: from then on no row is learned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    #[serde(default, skip_serializing_if = "is_false")]
    warned: bool,
    /// With an intercept under the log or logit link, per target, its level's
    /// sums while the rows have not identified it (at `1/4` when no refit will
    /// replace the start, or `max_se` while a refit is pending; the module
    /// docs, *The level*); `None` once identified, and empty once every
    /// target's has.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    level: Vec<Option<Level>>,
    /// The solve cadence's place, under a `solve_every` above 0 (the
    /// `cadence` module); `None` where every row steps the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    schedule: Option<cadence::Schedule>,
    /// The next row's stamp, and a warning raised and not yet taken. Never
    /// state.
    #[serde(skip)]
    next: Option<Stamp>,
    #[serde(skip)]
    warning: Option<u64>,
    /// The first target whose adaptive refit reached the room with its
    /// replay not passed, not yet taken by the bank
    /// ([`Glm::take_room_notice`]). Never state: the latch is each
    /// target's `at_room`.
    #[serde(skip)]
    room_notice: Option<usize>,
    #[serde(skip)]
    work: Work,
    /// Per target, `Σw²` of the rows that carried it, aged as `w_target`
    /// by the square of the decay: kept while the default `min_weight`
    /// floor reads Kish's size `w_target² / Σw²`
    /// ([`OnlineModel::min_weight_kish`]), and empty, and not written,
    /// while the floor reads the weight (schema 75). The weights' own size
    /// reads it too while it is kept ([`Glm::weight_unit`]), so that a
    /// state saved with it goes on at the `u` of its history.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Per target, the mean weight `m = Σ λ^a w / Σ λ^a` of the rows of
    /// weight above 0 that carried it ([`crate::own_size`]): the size of
    /// the ridge's pseudo-row, `R m` ([`Glm::ridge_now`]). Empty, and not
    /// written, while every one is 1, which is every stream of weights 0
    /// and 1. A state saved without it reads 1 for its history and starts
    /// the mean at its first row of weight above 0 after the load.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
}

/// [`Glm::x_weight`] as a state file holds it: a number for a model of one
/// target, which is what every state of schema 72 or earlier holds (one
/// shared by the targets), and a list of one a target otherwise.
mod per_target_weight {
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
        match v {
            [w] => s.serialize_f64(*w),
            _ => v.serialize(s),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        struct Weights;
        impl<'de> Visitor<'de> for Weights {
            type Value = Vec<f64>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a weight, or a list of one a target")
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(vec![v])
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 16));
                while let Some(v) = seq.next_element::<f64>()? {
                    out.push(v);
                }
                Ok(out)
            }
        }
        d.deserialize_any(Weights)
    }
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// The scratch a row writes: not state.
#[derive(Debug, Clone, Default)]
struct Work {
    /// `x̃`.
    x: Vec<f64>,
    /// A Cholesky factor, packed as `G`.
    l: Vec<f64>,
    /// The new `G` of a learned row, before it is known finite.
    g: Vec<f64>,
    /// The row's score, then its step.
    s: Vec<f64>,
    d: Vec<f64>,
    /// The penalty's diagonal at the row: `R` times each feature's mean
    /// square on the slopes, 0 on the intercept ([`penalties_into`]).
    pen: Vec<f64>,
    /// The penalty's diagonal before the row's features moved the mean
    /// squares: what the fit before the row was solved at ([`Glm::rescale`]).
    pen_before: Vec<f64>,
    /// The ridge of the row's step, `R` times the rows' mean weight after
    /// the row ([`Glm::ridge_now`]): what the fit after it is solved
    /// at, and what the next row reads as the fit's penalty before it. Set
    /// for each target as its row is learned; `None` before any, where the
    /// state's own is read.
    ridge: Option<f64>,
    /// The penalty's diagonal at a gate's read from the cached factor
    /// ([`Glm::row_quad_and_rho_mut`]).
    pen_read: Vec<f64>,
    /// Per-target cached Cholesky factor of `gram[j] + pen` from the last
    /// [`Glm::learn`] under `keeps_means() && link.defined_at_zero()`, avoiding
    /// a second factorization per row for the prediction variance-inflation
    /// check ([`Glm::identified_at_mut`]). Never state; recomputed on demand
    /// after restore, refit or a non-teaching decay step.
    l_cache: Vec<Vec<f64>>,
    l_held: Vec<bool>,
    l_valid: Vec<bool>,
    /// The rows whose step the target guard scaled since the model was
    /// made or restored ([`Glm::guarded_rows`]).
    guarded: u64,
    /// The guard switched off, for the tests that hold the rows it leaves
    /// alone to the Fisher step's bits.
    #[cfg(test)]
    unguarded: bool,
    /// The second-order term switched off ([`Glm::learn`]): the Poisson's
    /// and binomial's rows then take the Fisher step of the code before
    /// it, to the bit, so the tests that hold the term can fail.
    #[cfg(test)]
    first_order: bool,
    /// The cadence's solve by the block's information share switched off
    /// (the `cadence` module), for the test that holds the cadence alone to
    /// its definition.
    #[cfg(test)]
    no_share_solve: bool,
    /// The exact step's pull to the fit before taken whole as the
    /// quadratic in `η`, the step before the rows' share of it took the
    /// family's own deviance ([`Glm::prox_learn`]), so the tests that hold
    /// the deviance's form can fail.
    #[cfg(test)]
    quadratic_pull: bool,
    /// The exact step's deviance form taken wherever the fit gives a mean,
    /// the row's share of the pooled weight not read ([`Glm::prox_learn`]),
    /// so the tests that hold that line can fail.
    #[cfg(test)]
    ungated_pull: bool,
    /// An adaptive check's commit under the inverse and power links taken
    /// whoever owns the fit ([`Glm::run_refit`]), so the tests that hold
    /// the ownership condition can fail.
    #[cfg(test)]
    unowned_commit: bool,
    /// Post-step curvature rescaling switched off ([`Glm::prox_learn`]), so
    /// the tests that hold the cure for the stale-curvature lag can compare
    /// directly against frozen curvature on the same seeds.
    #[cfg(test)]
    stale_curvature: bool,
    /// Every adaptive check's commit before the ownership condition, and
    /// the deletion's move it read ([`Glm::run_refit`]).
    #[cfg(test)]
    checks: Vec<Check>,
    /// The rows the exact step's pull stood for at the last row that read
    /// them ([`Glm::prox_learn`]).
    #[cfg(test)]
    pooled_n: f64,
    /// The cut-step gate switched off ([`Glm::is_cut`]), so tests can compare
    /// level identification alone against level identification plus the
    /// cut-step withhold while a refit is pending.
    #[cfg(test)]
    no_cut_gate: bool,
    /// The adaptive refit's replay read as passing at every try before the
    /// room ([`Glm::adaptive_check`]), so the tests that hold the other
    /// rules alone can read where those rules commit.
    #[cfg(test)]
    replay_off: bool,
}

/// An adaptive check as the tests read it: the buffer's rows, whether a
/// rule would commit, whether that rule was the plateau's, and how far the
/// most influential row's deletion moves a row's `ln μ` (0 where nothing
/// would commit, or under the log and logit links).
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
struct Check {
    rows: usize,
    commit: bool,
    plateau: bool,
    moved: f64,
    /// The replay statistic ([`crate::refit_rule::replay`]), infinite at a
    /// first try.
    replay: f64,
}

impl PartialEq for Work {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// `(u' A u, v' A v)` for `A` symmetric, its lower triangle packed row by
/// row in `a`, computed in a single pass over `a`.
#[inline]
fn quad_packed_pair(a: &[f64], u: &[f64], v: &[f64]) -> (f64, f64) {
    let mut su = 0.0;
    let mut sv = 0.0;
    for i in 0..u.len() {
        let row = i * (i + 1) / 2;
        let a_row = &a[row..row + i + 1];
        let (mut ou, mut ov) = (0.0, 0.0);
        for j in 0..i {
            let aij = a_row[j];
            ou += aij * u[j];
            ov += aij * v[j];
        }
        let aii = a_row[i];
        let ui = u[i];
        let vi = v[i];
        su += ui * (aii * ui + 2.0 * ou);
        sv += vi * (aii * vi + 2.0 * ov);
    }
    (su, sv)
}

#[inline]
fn quad_packed(a: &[f64], v: &[f64]) -> f64 {
    quad_packed_pair(a, v, v).0
}

/// Factor `(A + P) = L Lᵀ` into `l`, `P` the diagonal penalty in `pen`;
/// `false` where a pivot is not a positive, finite number.
fn factor_ridged(a: &[f64], pen: &[f64], k: usize, l: &mut Vec<f64>) -> bool {
    l.clear();
    l.resize(a.len(), 0.0);
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[at(i, j)];
            if i == j {
                s += pen[i];
            }
            for m in 0..j {
                s -= l[at(i, m)] * l[at(j, m)];
            }
            if i == j {
                if !(s > 0.0 && s.is_finite()) {
                    return false;
                }
                l[at(i, i)] = s.sqrt();
            } else {
                l[at(i, j)] = s / l[at(j, j)];
            }
        }
    }
    true
}

/// Solve `(A + P) x = b` for `A` symmetric, its lower triangle packed in
/// `a`, `P` the diagonal penalty in `pen`, by a Cholesky factor written
/// into `l`; `false` where a pivot is not a positive, finite number.
fn solve_ridged(
    a: &[f64],
    pen: &[f64],
    b: &[f64],
    k: usize,
    l: &mut Vec<f64>,
    x: &mut Vec<f64>,
) -> bool {
    if !factor_ridged(a, pen, k, l) {
        return false;
    }
    x.clear();
    x.extend_from_slice(b);
    for i in 0..k {
        let mut s = x[i];
        for m in 0..i {
            s -= l[at(i, m)] * x[m];
        }
        x[i] = s / l[at(i, i)];
    }
    for i in (0..k).rev() {
        let mut s = x[i];
        for m in i + 1..k {
            s -= l[at(m, i)] * x[m];
        }
        x[i] = s / l[at(i, i)];
    }
    x.iter().all(|v| v.is_finite())
}

/// The hold on the intercept in [`Glm::rescale`], `H = R²/(R + G₀₀)`, `G₀₀`
/// the rows' information on it as the decay leaves it: `R` pseudo-rows
/// where no row informs the intercept (a history decayed to nothing, whose
/// subnormal sums would otherwise decide it), and a share `H/(G₀₀ + H)` of
/// about `(R/G₀₀)²` once they do, so the re-solve keeps the level as the
/// objective at the new penalty does. A constant `R` held a share `R/G₀₀`
/// toward past fits on every row, and a glm 2,000 rows into a stream sat
/// 6% further from its batch fit.
#[inline]
fn intercept_hold(ridge: f64, g00: f64) -> f64 {
    ridge * ridge / (ridge + g00.max(0.0))
}

/// Minimum `G₀₀` for an unheld intercept re-solve under `standardize = true`
/// beside an intercept: `f64::MIN_POSITIVE / f64::EPSILON` (~1e-292), so `G₀₀`
/// and `√G₀₀` retain full normal precision. Below it `G` has decayed to
/// subnormal or zero and the intercept is held by `R` toward where it stands.
pub(super) const RESCALE_MIN_G00: f64 = f64::MIN_POSITIVE / f64::EPSILON;

thread_local! {
    /// Reusable scratch for `&self` row queries (`predict`,
    /// `row_error_inflation_into`, `error_inflation_into`), keeping them
    /// allocation-free after warm-up.
    static GLM_BUFS: std::cell::Cell<Option<Box<GlmBufs>>> =
        const { std::cell::Cell::new(None) };
}

/// Thread-local scratch lent to immutable [`Glm`] query methods.
#[derive(Default)]
struct GlmBufs {
    x: Vec<f64>,
    u: Vec<f64>,
    pen: Vec<f64>,
    l: Vec<f64>,
    a: Vec<f64>,
}

/// The gate's default limit on the error of the linear predictor at a row
/// (the module docs, *The gate*; [`GlmCfg::max_se`] squared):
/// `SE(η̂(x)) ≤ 1` on the link scale. Under
/// the log link, past `s² = 1` the predicted mean's own expectation
/// `E[μ̂/μ] = exp(s²/2)` exceeds `1.6487` and
/// its RMS relative error exceeds `2.2565`. Under `standardize = true` beside an
/// intercept with a log or logit link, rows past this ceiling are withheld as
/// `not_identified` while still being learned.
#[cfg(test)]
const LINEAR_PRED_VAR_CUT: f64 = DEFAULT_GLM_MAX_SE * DEFAULT_GLM_MAX_SE;

/// The default of [`GlmCfg::max_se`]: the square root of
/// [`LINEAR_PRED_VAR_CUT`].
pub const DEFAULT_GLM_MAX_SE: f64 = 1.0;

/// Whether a refit's buffer (rows of `nf` features, the target and its
/// weight) holds a positive target of positive weight, as a Tweedie's
/// dispersion needs to start; any buffer of another family.
fn holds_positive(cfg: &GlmCfg, rows: &[f64], nf: usize) -> bool {
    cfg.family != GlmFamily::Tweedie
        || rows
            .chunks_exact(cfg.buffer_width())
            .any(|r| r[nf] > 0.0 && r[nf + 1] > 0.0)
}

/// The numbers a target's dispersion keeps under the gate: `[S_D, W, S_P,
/// W_P]` ([`Glm::age_dispersion`]).
const DISPERSION_SUMS: usize = 4;

/// The family's dispersion estimate from a mean unit deviance `D`: the
/// Tweedie's saddlepoint estimate is `D` itself; the Gamma's is `1/a`, `a`
/// its shape's likelihood estimate at the means, the root of `ln a − ψ(a) =
/// D/2`, here in its closed form `a = (3 − h + √((h − 3)² + 24h))/(12h)`,
/// `h = D/2`, within 1.4% of the root from `φ = 0.01` to 50, so no special
/// function is called on a row. 0 at `D ≤ 0`.
fn dispersion_at(family: GlmFamily, d: f64) -> f64 {
    // NaN included.
    if d.is_nan() || d <= 0.0 {
        return 0.0;
    }
    match family {
        GlmFamily::Gamma => {
            let h = 0.5 * d;
            12.0 * h / (3.0 - h + ((h - 3.0) * (h - 3.0) + 24.0 * h).sqrt())
        }
        _ => d,
    }
}

/// The normal quantile of the dispersion bound's confidence `c`, computed
/// once as the model is built or loaded: `Φ⁻¹(c)`, 1.6449 at the default.
fn dispersion_z(c: f64) -> f64 {
    crate::special::ndtri(c)
}

/// The mean unit deviance whose estimate is `phi` ([`dispersion_at`]'s
/// inverse): `2φ(φ + 3)/(φ + 6)` for the Gamma (the closed form solved for
/// `h`), `φ` for the Tweedie.
fn deviance_at(family: GlmFamily, phi: f64) -> f64 {
    match family {
        GlmFamily::Gamma => 2.0 * phi * (phi + 3.0) / (phi + 6.0),
        _ => phi,
    }
}

/// What the dispersion estimate on a Kish count `ν` is multiplied by for
/// the gate, `z` the normal quantile of [`GlmCfg::dispersion_confidence`]
/// ([`dispersion_z`]): its one-sided upper bound, `ν/χ²_(ν, 1 − c)` (95%
/// by default), the bound
/// exact for a variance under normal theory, where a row carries 1/2 of
/// information on `ln φ`; the Gamma's and the Tweedie's likelihood carries
/// between 1/2 and 1, so the bound is conservative for their estimate at
/// any `φ`. In Wilson and Hilferty's cube, `(1 − c − z√c)⁻³`, `c = 2/(9ν)`,
/// `z` the normal's 95% point: one square root a row. 8.5 at `ν = 3`, 2.5
/// at 10, 1.44 at 50; infinite where the cube's base is not positive (`ν`
/// under about 1.4), with no cut on the count.
fn upper_bound_factor(nu: f64, z: f64) -> f64 {
    let c = 2.0 / (9.0 * nu);
    let b = 1.0 - c - z * c.sqrt();
    if nu > 0.0 && b > 0.0 {
        1.0 / (b * b * b)
    } else {
        f64::INFINITY
    }
}

/// The unit deviance `d(y, μ)` of a family under the log link with its
/// Fisher weight `w = W(η)` in hand: the Gamma's `2(−ln(y/μ) + (y − μ)/μ)`
/// ([`Family::unit_deviance`]); the Tweedie's from `μ^(2−p) = w` and
/// `μ^(1−p) = w/μ`, so only `y^(2−p)` is a power. Any other family's
/// through [`Family::unit_deviance`].
fn log_link_unit_deviance(fam: &crate::Family, y: f64, mu: f64, w: f64) -> f64 {
    match (fam.family, fam.link) {
        (GlmFamily::Tweedie, GlmLink::Log) => {
            let p = fam.power;
            let a = if y > 0.0 {
                y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p))
            } else {
                0.0
            };
            2.0 * (a - y * (w / mu) / (1.0 - p) + w / (2.0 - p))
        }
        _ => fam.unit_deviance(y, mu),
    }
}

/// `(q, s²)` at a row from the factor `l` of `G + P` and `u = L⁻¹x̃`
/// (`q = ‖u‖²`): `s² = ρ q + (1 − ρ) Σ_i P_i a_i²`, `a = L⁻ᵀu = (G + P)⁻¹x̃`,
/// the slopes' penalties alone (`skip` the intercept, whose hold is no
/// prior). It is the penalized fit's error at the row, averaged over the
/// prior the penalty states, without the dispersion: the decayed scores'
/// covariance is `ρ G` and the prior's squared bias `A P A` (`A = (G +
/// P)⁻¹`), so the error is `A (ρ G + P) A`; `q = x̃'A(G + P)Ax̃` is that
/// at `ρ = 1`. `ρ q` alone scaled the prior's share by `ρ` too, so it fell
/// as the rows were forgotten, toward 0 where the prior's own variance
/// stands: under a half-life of 40 rows its read was 1.18 times low on
/// prior-drawn coefficients, and 20 half-lives with no row read 0.009
/// where the error was 0.21. One backward substitution, only where `ρ <
/// 1`; `None` where `s²` is not finite.
fn read_of(
    l: &[f64],
    q: f64,
    rho: f64,
    u: &[f64],
    pen: &[f64],
    skip: usize,
    a: &mut Vec<f64>,
) -> Option<(f64, f64)> {
    if rho >= 1.0 {
        return Some((q, q));
    }
    let k = u.len();
    a.resize(k, 0.0);
    for i in (0..k).rev() {
        let mut s = u[i];
        for m in i + 1..k {
            s -= l[at(m, i)] * a[m];
        }
        a[i] = s / l[at(i, i)];
    }
    let prior: f64 = (skip..k).map(|i| pen[i] * a[i] * a[i]).sum();
    let s2 = rho * q + (1.0 - rho) * prior;
    (s2.is_finite() && s2 >= 0.0).then_some((q, s2))
}

/// Factor `A + P` with `P₀ = 0` when unpenalized and `a[0] >= RESCALE_MIN_G00`,
/// falling back to holding the intercept by `held` (`R`) when `a[0]` is below
/// normal precision or the unheld factor fails. When there is no unpenalized
/// intercept (`pen[0] > 0`), factors directly without checking `a[0]`. Returns
/// `Some(was_held)` on success, leaving `pen` restored to its entry values.
fn factor_held(a: &[f64], pen: &mut [f64], held: f64, k: usize, l: &mut Vec<f64>) -> Option<bool> {
    let unpenalized_intercept = pen.first() == Some(&0.0);
    if (!unpenalized_intercept || a[0] >= RESCALE_MIN_G00) && factor_ridged(a, pen, k, l) {
        return Some(false);
    }
    if held > 0.0 && unpenalized_intercept {
        pen[0] = held;
        let ok = factor_ridged(a, pen, k, l);
        pen[0] = 0.0;
        return ok.then_some(true);
    }
    None
}

/// Fill `dst` with the augmented feature vector `x̃` (`[1, x]` when
/// `fit_intercept` is true, else `x`).
#[inline]
fn fill_aug(x: &[f64], fit_intercept: bool, dst: &mut Vec<f64>) {
    dst.clear();
    if fit_intercept {
        dst.push(1.0);
    }
    dst.extend_from_slice(x);
}

/// `q(x) = x̃'(L Lᵀ)⁻¹x̃ = ‖L⁻¹x̃‖²` by one forward triangular substitution on
/// the packed lower Cholesky factor `l`, using scratch `u` of length `k`.
/// Returns `None` if `q` is not finite or negative.
#[inline]
fn quad_from_factor(l: &[f64], x_aug: &[f64], u: &mut [f64]) -> Option<f64> {
    let k = x_aug.len();
    for i in 0..k {
        let mut s = x_aug[i];
        for m in 0..i {
            s -= l[at(i, m)] * u[m];
        }
        u[i] = s / l[at(i, i)];
    }
    let q: f64 = u.iter().map(|t| t * t).sum();
    (q.is_finite() && q >= 0.0).then_some(q)
}

/// Whether `η` is at or past its link's clip ([`GlmLink::clip`]).
fn at_clip(fam: &Family, eta: f64) -> bool {
    let (lo, hi) = fam.link.clip();
    !(eta > lo && eta < hi)
}

/// The mean a fit at `η` predicts, `None` where the link gives none: the
/// inverse and power links at `η ≤ 0`, and the log link at `|η|` at or past
/// [`crate::family::ETA_CLIP`] (review 584, M10-15). The log link's mean is
/// formed at the clipped `η`, so past it every row would read `e^±30`
/// whatever the fit says: a Gamma of a notional with a mean of `4e14` read
/// `1.07e13` on every row, 37 times low, with nothing to say why. Such a
/// prediction is withheld instead, which the bank names
/// `outside_link_range`; dividing the target by a power of ten brings its
/// log-mean inside the range, and moves the intercept by the power's log
/// alone. The logit's clip leaves a probability `1e-13` from its bound and
/// withholds nothing.
fn predicted_mean(fam: &Family, eta: f64) -> Option<f64> {
    if fam.link == GlmLink::Log
        && eta.abs().partial_cmp(&crate::family::ETA_CLIP) != Some(std::cmp::Ordering::Less)
    {
        return None;
    }
    fam.mean(eta).map(|(_, mu)| mu)
}

/// `R` times a feature's mean square: the penalty on its slope, `R`
/// pseudo-rows of that feature's own size, so that the fit of `x` and of
/// `1000 x` predict the same. A feature that has been 0 on every row (or
/// that no row has reached) takes `R` itself: its slope is then held by the
/// penalty alone, the rows saying nothing of it. The mean square counts a
/// feature's level as well as its spread, so a feature far from 0 against
/// its spread (a price, a year) is penalized as a row of its level is: centre
/// it, or lower `ridge`. Its spread alone was the other candidate, and fails
/// at the start: the spread of the first two or three rows can be any small
/// number, and a slope penalized by it is all but free, so a recursion with
/// no refit and no cap interpolated its first rows with coefficients in the
/// hundreds (9 of 100 seeded Poisson streams at 3 coefficients, against
/// none under the mean square).
#[inline]
fn penalty_of(ridge: f64, mean_square: f64) -> f64 {
    if mean_square > 0.0 && mean_square.is_finite() {
        ridge * mean_square
    } else {
        ridge
    }
}

/// The penalty's diagonal into `pen`: 0 on the intercept, [`penalty_of`]
/// on each slope from the features' mean squares, at `ridge`: `R` pseudo-rows
/// of the rows' mean weight, `R m` ([`Glm::ridge_now`]).
fn penalties_into(cfg: &GlmCfg, ridge: f64, mean_square: &[f64], pen: &mut Vec<f64>) {
    pen.clear();
    if cfg.fit_intercept {
        pen.push(0.0);
    }
    // In raw units every slope takes `R` alone (`standardize = false`).
    if cfg.standardize == Some(false) {
        pen.extend(mean_square.iter().map(|_| ridge));
    } else {
        pen.extend(mean_square.iter().map(|&v| penalty_of(ridge, v)));
    }
}

/// [`penalties_into`] with the mean squares of a refit buffer's own rows at
/// their decayed weights: the penalty of the refit's objective.
fn buffer_penalties(cfg: &GlmCfg, rows: &[f64], nf: usize) -> Vec<f64> {
    let mut msq = vec![0.0; nf];
    let sv: f64 = rows
        .chunks_exact(cfg.buffer_width())
        .map(|r| r[nf + 1])
        .sum();
    if sv > 0.0 && sv.is_finite() {
        // Under `standardize` beside an intercept, the spread about the
        // rows' weighted mean: two passes, the mean first.
        let mut mean = vec![0.0; nf];
        if cfg.keeps_means() {
            for row in rows.chunks_exact(cfg.buffer_width()) {
                let v = row[nf + 1] / sv;
                for (m, x) in mean.iter_mut().zip(&row[..nf]) {
                    *m += v * x;
                }
            }
        }
        for row in rows.chunks_exact(cfg.buffer_width()) {
            let v = row[nf + 1] / sv;
            for ((s, x), m) in msq.iter_mut().zip(&row[..nf]).zip(&mean) {
                let d = x - m;
                *s += v * d * d;
            }
        }
        // A feature constant over the rows has no spread, whatever the
        // rounding of its weighted mean leaves (`1e-32` at a level of 3,
        // which would all but unpenalize a slope the rows cannot tell from
        // the intercept): 0, as the running recursion gives it exactly.
        if cfg.keeps_means() {
            for (i, s) in msq.iter_mut().enumerate() {
                let first = rows[i];
                if rows.chunks_exact(cfg.buffer_width()).all(|r| r[i] == first) {
                    *s = 0.0;
                }
            }
        }
    }
    let mut pen = Vec::with_capacity(cfg.k_total());
    penalties_into(cfg, cfg.ridge, &msq, &mut pen);
    pen
}

/// [`solve_ridged`]; where its factor fails with the intercept unpenalized
/// (no row has given the intercept any curvature: every row clipped, or
/// `G` empty after a refit given up), solved again with the intercept held
/// by `held`, `R` pseudo-rows of the intercept's column of ones, toward the
/// fit before rather than toward any level. `pen` is left as it came.
/// `None` where both fail; else whether the intercept was held.
fn solve_held(
    a: &[f64],
    pen: &mut [f64],
    held: f64,
    b: &[f64],
    k: usize,
    l: &mut Vec<f64>,
    x: &mut Vec<f64>,
) -> Option<bool> {
    if solve_ridged(a, pen, b, k, l, x) {
        return Some(false);
    }
    if held > 0.0 && pen.first() == Some(&0.0) {
        pen[0] = held;
        let ok = solve_ridged(a, pen, b, k, l, x);
        pen[0] = 0.0;
        return ok.then_some(true);
    }
    None
}

impl Glm {
    pub fn new(cfg: GlmCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let m = cfg.n_targets;
        Ok(Self {
            w_sum: 0.0,
            w_target: vec![0.0; m],
            w_target_d2: vec![0.0; m],
            w_target_sq: Default::default(),
            own_size: Vec::new(),
            gram: vec![vec![0.0; k * (k + 1) / 2]; m],
            beta: vec![vec![0.0; k]; m],
            refit: if cfg.refits() {
                vec![GlmRefit::new(); m]
            } else {
                Vec::new()
            },
            solve_failures: 0,
            x_square: vec![0.0; m * cfg.n_features],
            x_weight: vec![0.0; m],
            x_mean: if cfg.keeps_means() {
                vec![0.0; m * cfg.n_features]
            } else {
                Vec::new()
            },
            dispersion: if cfg.keeps_means()
                && cfg.link.defined_at_zero()
                && matches!(cfg.family, GlmFamily::Gamma | GlmFamily::Tweedie)
            {
                vec![0.0; DISPERSION_SUMS * m]
            } else {
                Vec::new()
            },
            obs_events: if cfg.keeps_means()
                && cfg.link.defined_at_zero()
                && matches!(cfg.family, GlmFamily::Poisson | GlmFamily::Binomial)
            {
                vec![0.0; m]
            } else {
                Vec::new()
            },
            tweedie_pos: if cfg.keeps_means()
                && cfg.link.defined_at_zero()
                && cfg.family == GlmFamily::Tweedie
                && cfg.var_power < 2.0
            {
                vec![0.0; 2 * m]
            } else {
                Vec::new()
            },
            bound_z: dispersion_z(cfg.dispersion_confidence),
            own: 0.0,
            over: None,
            warned: false,
            // Under an offset the rows' means differ by their offsets, which
            // the log link alone folds into one level exactly (the module
            // docs, *The offset*): under the logit the target starts at once,
            // as one without an intercept does, held by the gate.
            level: if !cfg.fit_intercept
                || !cfg.link.defined_at_zero()
                || (cfg.has_offset() && !power_log_link(&cfg.family()))
            {
                Vec::new()
            } else {
                vec![Some(Level::new(k, cfg.has_offset())); m]
            },
            schedule: cfg.scheduled().then(|| cadence::Schedule::new(m)),
            next: None,
            warning: None,
            room_notice: None,
            work: Work::default(),
            kish: Default::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &GlmCfg {
        &self.cfg
    }

    /// The target, by index, whose adaptive refit first reached the room
    /// `max_state_bytes` gives it while its replay had not passed (the
    /// module docs, *The replay and the slide*), once: said by the bank as
    /// a notice. Each target's latch is its [`RefitStatus::at_room`].
    pub fn take_room_notice(&mut self) -> Option<usize> {
        self.room_notice.take()
    }

    /// Whether a refit at its room slides (the module docs): every link
    /// defined at 0 does; under the inverse and power links the frozen
    /// rows' quadratic is no stand-in for their deviance away from the fit
    /// it was read at, and the room commits.
    pub fn refit_slides(&self) -> bool {
        self.cfg.family().link.defined_at_zero()
    }

    /// Per target, `[intercept, slopes…]` on the link's scale.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        self.beta.clone()
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, with nothing
    /// allocated: `false`, and `dst` untouched, where there is no row `j`
    /// or it is not `dst`'s length. The same numbers, to the bit.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        match self.beta.get(j) {
            Some(b) if b.len() == dst.len() => {
                dst.copy_from_slice(b);
                true
            }
            _ => false,
        }
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Per target, the weight of the rows it learned from.
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    /// The learned rows whose step the target guard scaled (the module
    /// docs, *The target guard*), since the model was made or restored:
    /// not state, a count for the tests and for a caller who asks how often
    /// it fires.
    pub fn guarded_rows(&self) -> u64 {
        self.work.guarded
    }

    /// Solves and refits that failed (the field's doc).
    pub fn solve_failures(&self) -> u64 {
        self.solve_failures
    }

    /// How each target's refit stands; empty with the refit off.
    pub fn refit_status(&self) -> Vec<RefitStatus> {
        self.refit.iter().map(GlmRefit::status).collect()
    }

    /// The bytes this model's refit buffers can hold at most: `refit_rows`
    /// rows of `n_features + 2` numbers a target, under a span of the clock
    /// or adaptive refit bounded by `max_state_bytes`; 0 with the refit off.
    pub fn refit_reservation(&self) -> usize {
        if self.refit.is_empty() {
            return 0;
        }
        if self.cfg.refit_clock.is_some() {
            return usize::try_from(self.cfg.cap()).unwrap_or(usize::MAX);
        }
        if self.cfg.adaptive_refit {
            let rows = self.cfg.adaptive_cap_rows() as usize;
            return self.cfg.n_targets * 8 * rows * self.cfg.buffer_width();
        }
        self.cfg.n_targets * 8 * self.cfg.refit_rows as usize * self.cfg.buffer_width()
    }

    /// The bytes the refit buffers hold, with `extra` more rows: each row's
    /// `n_features + 2` numbers, and under a span of the clock each
    /// target's first stamp.
    pub fn refit_held_bytes(&self, extra: usize) -> u64 {
        let held = self
            .refit
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.rows.len() as u64));
        let add = (extra as u64).saturating_mul(self.cfg.buffer_width() as u64);
        let stamps =
            (self.refit.len() as u64).saturating_mul(std::mem::size_of::<Option<Stamp>>() as u64);
        held.saturating_add(add)
            .saturating_mul(8)
            .saturating_add(stamps)
    }

    /// The run-time check of a refit over a span of the clock, over this
    /// model's fields ([`crate::clock_span::HeldCap`]).
    fn held_cap(&mut self) -> crate::clock_span::HeldCap<'_> {
        crate::clock_span::HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// Give every target's refit up before it begins, past a spec's refit
    /// budget: its rows are freed and it keeps the one-pass fit. Under the
    /// log and logit links that fit is held to the start's cap
    /// ([`WAITING_CAP`]) for good, since no refit will replace what the
    /// start leaves; under the inverse and power links, where every
    /// coefficient 0 gives no mean, the exact row step starts it from `η =
    /// 0` with no such cap (the module docs).
    pub fn refit_give_up(&mut self) {
        for r in self.refit.iter_mut().filter(|r| !r.done) {
            r.rows = Vec::new();
            r.done = true;
            r.over_budget = true;
            r.cut_step = false;
            r.fallback = false;
        }
    }

    /// The model with no target's level waiting: the recursion from every
    /// coefficient 0, for the tests that hold its arithmetic.
    #[cfg(test)]
    pub(crate) fn unlevelled(mut self) -> Self {
        self.level = Vec::new();
        self
    }

    /// Whether target `j`'s level waits for its rows to identify it (the
    /// module docs, *The level*).
    fn waits(&self, j: usize) -> bool {
        self.level.get(j).is_some_and(Option::is_some)
    }

    /// Clear target `j`'s waiting level, emptying `self.level` once no target
    /// waits.
    fn clear_level(&mut self, j: usize) {
        if let Some(slot) = self.level.get_mut(j) {
            *slot = None;
            if self.level.iter().all(Option::is_none) {
                self.level = Vec::new();
            }
        }
    }

    /// Whether target `j`'s last learned step while a refit is pending was
    /// cut by [`WAITING_CAP`], so the next row is withheld as
    /// `not_identified`.
    fn is_cut(&self, j: usize) -> bool {
        #[cfg(test)]
        if self.work.no_cut_gate {
            return false;
        }
        self.refit.get(j).is_some_and(|r| !r.done && r.cut_step)
    }

    /// Whether target `j` is still running on a fallback one-pass start while
    /// a refit is pending (GATE-01).
    fn is_fallback(&self, j: usize) -> bool {
        self.refit.get(j).is_some_and(|r| !r.done && r.fallback)
    }

    /// Whether target `j` is withheld by [`Self::is_fallback`] under a finite
    /// SE gate.
    fn fallback_withheld(&self, j: usize) -> bool {
        self.uses_se_gate() && self.cfg.max_se.is_finite() && self.is_fallback(j)
    }

    /// Whether a target's level waits for rows that identify it (the module
    /// docs, *The level*): its predictions are withheld, and a bank, which
    /// reads this before the row, names the row `not_identified`.
    pub fn level_waits(&self) -> bool {
        !self.level.is_empty()
    }

    /// Target `j`'s row while its level waits: its sums age and take the
    /// row (a target in the family's support at a weight above 0; one whose
    /// sums would not stay finite teaches nothing), and where they then
    /// identify the level, the fit starts from it ([`Self::identify`]).
    fn wait_row(&mut self, j: usize, lam: f64, weight: f64, teaching: Option<f64>, o: f64) {
        let k = self.cfg.k_total();
        let pending_refit = self.refit.get(j).is_some_and(|r| !r.done);
        let (se_cut, confidence) = if pending_refit {
            (self.cfg.max_se, self.cfg.dispersion_confidence)
        } else {
            (level::LEVEL_SE_CUT, level::LEVEL_CONFIDENCE)
        };
        let Self {
            gram, level, work, ..
        } = self;
        let Some(lv) = level[j].as_mut() else {
            return;
        };
        if lam != 1.0 {
            lv.decay(lam);
        }
        let Some(t) = teaching else {
            return;
        };
        // Under an offset the row joins at its rate, `y e^(−o)`, at the
        // weight `w e^((2−p) o)`: under the log link a row of mean `e^o μ`
        // is, to the family's likelihood, a row of mean `μ` at that weight
        // (the module docs, *The offset*).
        let (wt, t) = if lv.raw.is_some() {
            let p = variance_power(&self.cfg.family());
            (weight * ((2.0 - p) * o).exp(), t * (-o).exp())
        } else {
            (weight, t)
        };
        work.g.clear();
        work.g.extend_from_slice(&gram[j]);
        work.s.clear();
        work.s.extend_from_slice(&lv.xy);
        let x = &work.x;
        for i in 0..k {
            let cx = wt * x[i];
            for (m, xm) in x.iter().enumerate().take(i + 1) {
                work.g[at(i, m)] += cx * xm;
            }
            work.s[i] += cx * t;
        }
        let wy2 = lv.wy2 + wt * t * t;
        let w2 = lv.w2 + weight * wt;
        let raw = lv.raw.map(|r| r + weight);
        if !(work.g.iter().chain(&work.s).all(|v| v.is_finite())
            && wy2.is_finite()
            && w2.is_finite())
        {
            return;
        }
        std::mem::swap(&mut gram[j], &mut work.g);
        std::mem::swap(&mut lv.xy, &mut work.s);
        lv.wy2 = wy2;
        lv.w2 = w2;
        lv.raw = raw;
        if lv.identified(&self.cfg.family(), gram[j][0], se_cut, confidence) {
            self.identify(j);
        }
    }

    /// Fit target `j`'s pending refit buffer by penalized IRLS and install
    /// `(G, β)` when it converges without clipped rows and is not dominated by
    /// extreme-leverage rows (requires at least `k_total` buffered rows).
    /// Returns `true` when installed, clearing `fallback` and `cut_step`.
    fn try_install_start_irls(&mut self, j: usize) -> bool {
        let k = self.cfg.k_total();
        let nf = self.cfg.n_features;
        let row_w = self.cfg.buffer_width();
        let n_rows = self.refit[j].rows.len() / row_w;
        if n_rows < k {
            return false;
        }
        // The buffer holds the row being learned: its fit is at the ridge
        // that row leaves.
        let cfg = self.cfg_at(self.ridge_row(j));
        let Some((b, _, true)) = refit_fit(&cfg, &self.refit[j].rows, nf) else {
            return false;
        };
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let mut g = vec![0.0; k * (k + 1) / 2];
        let mut x = vec![1.0; k];
        let mut clipped = false;
        for row in self.refit[j].rows.chunks_exact(row_w) {
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(&b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                clipped = true;
                break;
            };
            if wk.eta != eta || at_clip(&fam, wk.eta) {
                clipped = true;
                break;
            }
            let c = row[nf + 1] * wk.w;
            for i in 0..k {
                for m in 0..=i {
                    g[at(i, m)] += c * x[i] * x[m];
                }
            }
        }
        let ok = !clipped && {
            let mut pen = buffer_penalties(&cfg, &self.refit[j].rows, nf);
            let held = if cfg.fit_intercept { cfg.ridge } else { 0.0 };
            let w = &mut self.work;
            if factor_held(&g, &mut pen, held, k, &mut w.l).is_some() {
                w.d.resize(k, 0.0);
                let h_cut = (2.0 * k as f64 / n_rows as f64).clamp(0.5 * ADAPTIVE_H_CUT, 0.5);
                let mut g_bulk = vec![0.0; k * (k + 1) / 2];
                let mut edf = 0.0_f64;
                for row in self.refit[j].rows.chunks_exact(row_w) {
                    x[off..].copy_from_slice(&row[..nf]);
                    let eta = self.cfg.eta_buffered(&b, row);
                    let Some(wk) = fam.working(eta, row[nf]) else {
                        continue;
                    };
                    let c = row[nf + 1] * wk.w;
                    if c <= 0.0 {
                        continue;
                    }
                    for (i, &xi) in x.iter().enumerate() {
                        let mut s = xi;
                        for m in 0..i {
                            s -= w.l[at(i, m)] * w.d[m];
                        }
                        w.d[i] = s / w.l[at(i, i)];
                    }
                    let quad: f64 = w.d.iter().map(|t| t * t).sum();
                    let h = (c * quad).min(1.0);
                    edf += h;
                    if h <= h_cut {
                        for i in 0..k {
                            for m in 0..=i {
                                g_bulk[at(i, m)] += c * x[i] * x[m];
                            }
                        }
                    }
                }
                if edf <= 0.0 {
                    false
                } else if n_rows <= 2 * k {
                    true
                } else {
                    let mut l_bulk = Vec::new();
                    let edf_alone = edf_of(&g_bulk, &pen, k, &mut l_bulk, &mut w.d).unwrap_or(0.0);
                    2.0 * edf_alone >= edf
                }
            } else {
                false
            }
        };
        if ok {
            self.gram[j] = g;
            self.beta[j] = b;
            self.refit[j].fallback = false;
            self.refit[j].cut_step = false;
            if let Some(valid) = self.work.l_valid.get_mut(j) {
                *valid = false;
            }
        }
        ok
    }

    /// Target `j`'s fit from its identified level: the first Fisher-scoring
    /// pass of the rows so far from `β₀ = (g(ȳ), 0, …)`, read from their
    /// sums, at one weight `W = W(ȳ)` for every row (the module docs, *The
    /// level*): `G = W Σ w x̃x̃'`, `β = β₀ + (G + P)⁻¹ a (Σ w y x̃ − ȳ Σ w x̃)`,
    /// `a = W g'(ȳ)` the score of a unit of `y − μ`. A solve that fails is
    /// counted and leaves `β₀`.
    fn identify(&mut self, j: usize) {
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let Some(lv) = self.level[j].take() else {
            return;
        };
        if self.level.iter().all(Option::is_none) {
            self.level = Vec::new();
        }
        let pending_refit = self.refit.get(j).is_some_and(|r| !r.done);
        if pending_refit {
            if self.try_install_start_irls(j) {
                return;
            }
            // Fallback to the bounded one-pass start from `g(ȳ)`: withhold
            // under a finite SE gate until exact penalized IRLS installs at
            // full algebraic rank (`k_total` rows), an adaptive check installs
            // a clean fit, or the refit commits (GATE-01).
            self.refit[j].fallback = true;
        }
        let ridge = self.ridge_row(j);
        let Self {
            cfg,
            gram,
            beta,
            work,
            solve_failures,
            dispersion,
            x_square,
            ..
        } = self;
        let g = &mut gram[j];
        let ybar = lv.xy[0] / g[0];
        // On a no-refit path (`LEVEL_SE_CUT = 1/4`, after many waiting rows),
        // the dispersion's sums start from the level's own Pearson statistic,
        // `Σ w (y − ȳ)²/V(ȳ)` on `Σw − Σw²/Σw` degrees of freedom, as `G` and
        // `β` start from its rows. While a refit is pending, the level opens
        // at `max_se` (often only a handful of rows, selected for low sample
        // spread), so seeding Pearson as deviance biases the heavy-tailed
        // dispersion bound low; leave `dispersion` at zero so the recursive
        // unit deviances after identification (and the refit's commit) supply
        // it directly.
        if !pending_refit
            && let Some(d) = dispersion.get_mut(DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1))
        {
            let (sw, swy) = (g[0], lv.xy[0]);
            let pearson = (lv.wy2 - swy * ybar).max(0.0) / fam.variance(ybar);
            let df = lv.raw_or(sw) - lv.w2 / sw;
            if pearson.is_finite() && df.is_finite() && df > 0.0 {
                let dev = df * deviance_at(fam.family, pearson / df);
                d.copy_from_slice(&[dev, df, pearson, df]);
            }
        }
        let eta0 = fam.start_eta(ybar);
        beta[j].iter_mut().for_each(|b| *b = 0.0);
        beta[j][0] = eta0;
        let Some(wk) = fam.working(eta0, ybar) else {
            g.iter_mut().for_each(|v| *v = 0.0);
            return;
        };
        let nf = cfg.n_features;
        if cfg.keeps_means() {
            penalties_into(cfg, ridge, &x_square[j * nf..(j + 1) * nf], &mut work.pen);
        }
        let a = wk.w * fam.link_deriv(wk.mu);
        work.s.clear();
        work.s
            .extend((0..k).map(|i| a * (lv.xy[i] - wk.mu * g[at(i, 0)])));
        work.s[0] = 0.0;
        g.iter_mut().for_each(|v| *v *= wk.w);
        if solve_ridged(g, &work.pen, &work.s, k, &mut work.l, &mut work.d) {
            for (b, d) in beta[j].iter_mut().zip(&work.d) {
                *b += d;
            }
        } else {
            *solve_failures += 1;
        }
    }

    /// The second-order term's inputs for target `j`'s row, scored at `wk`
    /// (the module docs, *The second-order term*): under the two families
    /// whose dispersion is 1, the Poisson and the binomial, the score is
    /// taken against the mean the fit's uncertainty expects; `None` under
    /// the others, whose Fisher step is as it was.
    fn second_order(&self, j: usize, wk: &Working, weight: f64, lam: f64) -> Option<SecondOrder> {
        let mu2 = match (self.cfg.family, self.cfg.link) {
            (GlmFamily::Poisson, GlmLink::Log) => wk.mu,
            (GlmFamily::Binomial, GlmLink::Logit) => wk.w * (1.0 - 2.0 * wk.mu),
            _ => return None,
        };
        Some(SecondOrder {
            w: weight,
            mu2,
            // At the weights over their own size, as the gate reads the
            // fit's error: the fit's variance does not move with a factor on
            // every weight, and nor does the term.
            rho: self.decay_share(j, lam, weight) * self.weight_unit(j),
        })
    }

    /// `ρ = λ d/w_target` from target `j`'s sums before the row: the share
    /// of `(G + P)⁻¹` that is the fit's variance under decay, a row's
    /// weight in `G` being its decay and in the variance its decay squared
    /// (the module docs, *The second-order term*). 1 where no row has
    /// carried the target, or where the history's weight is lost against
    /// the row's (`λ w_target + w = w`): a history the decay has all but
    /// forgotten is read as the one it underflows to, not by `d`, whose
    /// squared decay reaches 0 first and read `ρ = 0` there. 1 to the bit
    /// without decay, where `d` and `w_target` are the same sums.
    fn decay_share(&self, j: usize, lam: f64, weight: f64) -> f64 {
        let w = self.w_target[j];
        if w > 0.0 && lam * w + weight != weight {
            lam * self.w_target_d2[j] / w
        } else {
            1.0
        }
    }

    /// A row whose offset the model cannot read (an exposure not above 0,
    /// or a value missing) as a row with a feature that is not usable
    /// ([`crate::model::refused_step`]): nothing reported, and the row
    /// learned at weight 0 with every feature 0 and no offset, so the clock
    /// moves as on any row the model is handed.
    fn unread_row(&mut self, y: &[Option<f64>], d_clock: f64) -> Step {
        let zero = self.no_offset_row();
        let mut out = Step::default();
        self.step_row_into(&zero, y, d_clock, 0.0, &mut out);
        crate::model::reports_nothing(out)
    }

    /// [`Self::unread_row`]'s read, the model untouched.
    fn unread_prediction(&self, d_clock: f64) -> Step {
        crate::model::reports_nothing(self.predict(&self.no_offset_row(), d_clock))
    }

    /// A row of every feature 0 and an offset of 0 (an exposure of 1).
    fn no_offset_row(&self) -> Vec<f64> {
        let mut zero = vec![0.0; self.cfg.n_features + self.cfg.row_extras()];
        if self.cfg.exposure {
            *zero.last_mut().expect("an exposure's slot") = 1.0;
        }
        zero
    }

    /// Target `j`'s mean at the fit as it stands, or NaN where the link
    /// gives none ([`predicted_mean`]) or its level waits.
    fn mean_of(&self, j: usize, x: &[f64], o: f64) -> f64 {
        if self.waits(j) {
            return f64::NAN;
        }
        let eta = dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o;
        predicted_mean(&self.cfg.family(), eta).unwrap_or(f64::NAN)
    }

    /// Whether target `j`'s fit gives a mean at `x`: under the inverse and
    /// power links, `η > 0`.
    fn beta_has_mean(&self, j: usize, x: &[f64], o: f64) -> bool {
        let eta = dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o;
        self.cfg.family().mean(eta).is_some()
    }

    /// `ρ = d / w_target` from target `j`'s sums as they stand at a read
    /// (before the row's decay or weight): the share of `(G + P)⁻¹` that is
    /// the fit's variance under decay, 1 to the bit without decay and 1 where
    /// no weight is held or `d` has underflowed to 0.
    #[inline]
    fn decay_share_now(&self, j: usize) -> f64 {
        let w = self.w_target[j];
        let d = self.w_target_d2[j];
        if w > 0.0 && d > 0.0 {
            (d / w).min(1.0)
        } else {
            1.0
        }
    }

    /// The weights' own size for target `j`, `u = Q / d` (`Q = Σ λ^(2 age)
    /// w²`, [`Glm::w_target_sq`]; `d` = `w_target_d2`): the mean weight of
    /// its rows, each counted by its weight and its decay squared, `W/Q`'s
    /// inverse without decay. The gate reads the rows at their weights over
    /// `u` (the module docs, *The gate*), which no factor on every weight
    /// moves. 1 to the bit while every weight has been 0 or 1.
    #[inline]
    fn weight_unit(&self, j: usize) -> f64 {
        match self.squares() {
            Some(sq) => sq.share(j, self.w_target_d2[j]).unwrap_or(1.0),
            None => 1.0,
        }
    }

    /// Target `j`'s ridge between rows: `R` pseudo-rows of the rows' mean
    /// weight, `R m` ([`Glm::own_size`]), so a factor on every weight moves
    /// the penalty with the rows' information and no fit; `R` to the bit
    /// while every weight has been 0 or 1. The mean, not the gate's `u`:
    /// a prior of `R` rows is `R` rows of the stream's typical size, where
    /// `u` is larger by the weights' design effect `1 + cv²`, and a ridge
    /// sized by it would grow with the weights' spread.
    #[inline]
    pub(crate) fn ridge_now(&self, j: usize) -> f64 {
        self.cfg.ridge * crate::own_size::of(&self.own_size, j)
    }

    /// [`Glm::ridge_now`] after a row of `weight` that reaches target `j`
    /// (0 for one that does not), aged by `lam`: the same arithmetic the
    /// row's ageing runs ([`Glm::learn`]), to the bit.
    #[inline]
    fn ridge_after(&self, j: usize, lam: f64, weight: f64) -> f64 {
        let m = crate::own_size::of(&self.own_size, j);
        self.cfg.ridge * crate::own_size::after(m, lam * self.w_target[j], weight)
    }

    /// The ridge of target `j`'s step on the row being learned: the one set
    /// as it was learned ([`Work::ridge`]), else the state's.
    #[inline]
    fn ridge_row(&self, j: usize) -> f64 {
        self.work.ridge.unwrap_or_else(|| self.ridge_now(j))
    }

    /// The configuration at ridge `r`: the refit's objective and its
    /// helpers read `cfg.ridge` as the ridge in force.
    fn cfg_at(&self, r: f64) -> GlmCfg {
        GlmCfg {
            ridge: r,
            ..self.cfg.clone()
        }
    }

    /// The sums of squared weights the model keeps: the floor's
    /// ([`Glm::kish`]) where it keeps them, else the gate's own
    /// ([`Glm::w_target_sq`]); never both. `None` while neither is kept,
    /// where `Q` is `w_target_d2`.
    #[inline]
    fn squares(&self) -> Option<&crate::sqsum::Squares> {
        if self.kish.is_on() {
            Some(&self.kish)
        } else if self.w_target_sq.is_on() {
            Some(&self.w_target_sq)
        } else {
            None
        }
    }

    /// Target `j`'s decay variance share at a cadence's held factor `h`:
    /// `h.factor` is not decayed across zero-weight rows while `gram[j]`,
    /// `w_target[j]`, and `w_target_d2[j]` are, so rescale `ρ` by
    /// `G_last[0] / G_now[0]` when decay has aged `G` below the held factor.
    #[inline]
    fn decay_share_held(&self, j: usize, h: &cadence::Held) -> f64 {
        let rho = self.decay_share_now(j);
        if rho < 1.0 && !h.factor.is_empty() {
            let g_last = h.factor[0] * h.factor[0] - h.pen[0];
            let g_now = self.gram[j][0];
            if g_now > 0.0 && g_last > g_now {
                return (rho * (g_last / g_now)).min(1.0);
            }
        }
        rho
    }

    fn ensure_work(&mut self) {
        let k = self.cfg.k_total();
        if self.work.x.len() != k {
            self.work.x = vec![0.0; k];
            if self.cfg.fit_intercept {
                self.work.x[0] = 1.0;
            }
        }
        if self.uses_se_gate() && self.work.l_valid.len() != self.cfg.n_targets {
            let m = self.cfg.n_targets;
            let tri = k * (k + 1) / 2;
            self.work.l_cache = (0..m).map(|_| Vec::with_capacity(tri)).collect();
            self.work.l_held = vec![false; m];
            self.work.l_valid = vec![false; m];
        }
    }

    /// Whether predictions are checked against [`LINEAR_PRED_VAR_CUT`]:
    /// `standardize = true` beside an intercept under a link defined at 0
    /// (`log` or `logit`), where an early tiny feature spread produces a small
    /// slope penalty `R s_i` and can extrapolate wildly at a query row far
    /// outside the spread seen so far.
    #[inline]
    fn uses_se_gate(&self) -> bool {
        self.cfg.uses_gate()
    }

    /// [`Self::row_quad_and_rho_mut_raw`] with `s²` read at the weights over
    /// their own size `u` ([`Self::weight_unit`]): `u s²`, `G` and `P` each
    /// in units of the mean row, so that no factor on every weight moves it
    /// (the module docs, *The gate*). `q` as it stands.
    fn row_quad_and_rho_mut(&mut self, j: usize) -> Option<(f64, f64)> {
        let u = self.weight_unit(j);
        self.row_quad_and_rho_mut_raw(j).map(|(q, s2)| (q, u * s2))
    }

    /// [`Self::row_quad_and_rho_in_raw`] with `s²` at the weights over their
    /// own size, as [`Self::row_quad_and_rho_mut`].
    fn row_quad_and_rho_in(&self, j: usize, b: &mut GlmBufs) -> Option<(f64, f64)> {
        let u = self.weight_unit(j);
        self.row_quad_and_rho_in_raw(j, b)
            .map(|(q, s2)| (q, u * s2))
    }

    /// `(q(x), s²)` for target `j` using mutable `self.work` scratch (assumes
    /// `self.work.x` holds `x̃`, `ensure_work` has run, `!self.waits(j)`, and
    /// `self.w_target[j] > 0.0`): `q = x̃'(G + P)⁻¹x̃` and the estimator's
    /// error at the row without its dispersion, `s² = ρ q + (1 − ρ) Σ P_i
    /// a_i²`, `a = (G + P)⁻¹x̃` ([`read_of`]). Reuses the cached Cholesky
    /// factor from the previous row's `learn` or cadence's `Held::factor`
    /// with one forward triangular substitution, and one backward one where
    /// `ρ < 1`; zero heap allocations once warm.
    fn row_quad_and_rho_mut_raw(&mut self, j: usize) -> Option<(f64, f64)> {
        let k = self.cfg.k_total();
        if k == 0 {
            return None;
        }
        let nf = self.cfg.n_features;
        let skip = usize::from(self.cfg.fit_intercept);
        self.work.d.resize(k, 0.0);
        if self.on_cadence(j)
            && let Some(Some(h)) = self.schedule.as_ref().and_then(|s| s.held.get(j))
        {
            let q = quad_from_factor(&h.factor, &self.work.x, &mut self.work.d)?;
            let rho = self.decay_share_held(j, h);
            let w = &mut self.work;
            return read_of(&h.factor, q, rho, &w.d, &h.pen, skip, &mut w.s);
        }
        if self.work.l_valid.get(j).copied().unwrap_or(false) {
            let q = quad_from_factor(&self.work.l_cache[j], &self.work.x, &mut self.work.d)?;
            let rho = self.decay_share_now(j);
            let ridge = self.ridge_now(j);
            let w = &mut self.work;
            if rho < 1.0 {
                penalties_into(
                    &self.cfg,
                    ridge,
                    &self.x_square[j * nf..(j + 1) * nf],
                    &mut w.pen_read,
                );
            }
            return read_of(&w.l_cache[j], q, rho, &w.d, &w.pen_read, skip, &mut w.s);
        }
        let ridge = self.ridge_now(j);
        penalties_into(
            &self.cfg,
            ridge,
            &self.x_square[j * nf..(j + 1) * nf],
            &mut self.work.pen,
        );
        let held = if self.cfg.fit_intercept { ridge } else { 0.0 };
        let has_cache = self.work.l_valid.len() == self.cfg.n_targets;
        let l_dst = if has_cache {
            &mut self.work.l_cache[j]
        } else {
            &mut self.work.l
        };
        let was_held = factor_held(&self.gram[j], &mut self.work.pen, held, k, l_dst)?;
        if has_cache {
            self.work.l_held[j] = was_held;
            self.work.l_valid[j] = true;
        }
        let rho = self.decay_share_now(j);
        let w = &mut self.work;
        let l_ref = if has_cache {
            w.l_cache[j].as_slice()
        } else {
            w.l.as_slice()
        };
        let q = quad_from_factor(l_ref, &w.x, &mut w.d)?;
        read_of(l_ref, q, rho, &w.d, &w.pen, skip, &mut w.s)
    }

    /// Immutable version of [`Self::row_quad_and_rho_mut_raw`] using thread-local
    /// scratch `b` (assumes `b.x` holds `x̃`): bit-identical to the mutable
    /// path.
    fn row_quad_and_rho_in_raw(&self, j: usize, b: &mut GlmBufs) -> Option<(f64, f64)> {
        let k = self.cfg.k_total();
        if k == 0 {
            return None;
        }
        let nf = self.cfg.n_features;
        let skip = usize::from(self.cfg.fit_intercept);
        b.u.resize(k, 0.0);
        if self.on_cadence(j)
            && let Some(Some(h)) = self.schedule.as_ref().and_then(|s| s.held.get(j))
        {
            let q = quad_from_factor(&h.factor, &b.x, &mut b.u)?;
            let rho = self.decay_share_held(j, h);
            return read_of(&h.factor, q, rho, &b.u, &h.pen, skip, &mut b.a);
        }
        let ridge = self.ridge_now(j);
        penalties_into(
            &self.cfg,
            ridge,
            &self.x_square[j * nf..(j + 1) * nf],
            &mut b.pen,
        );
        if self.work.l_valid.get(j).copied().unwrap_or(false) {
            let l = &self.work.l_cache[j];
            let q = quad_from_factor(l, &b.x, &mut b.u)?;
            return read_of(l, q, self.decay_share_now(j), &b.u, &b.pen, skip, &mut b.a);
        }
        let held = if self.cfg.fit_intercept { ridge } else { 0.0 };
        factor_held(&self.gram[j], &mut b.pen, held, k, &mut b.l)?;
        let q = quad_from_factor(&b.l, &b.x, &mut b.u)?;
        read_of(
            &b.l,
            q,
            self.decay_share_now(j),
            &b.u,
            &b.pen,
            skip,
            &mut b.a,
        )
    }

    /// Whether target `j`'s dispersion is estimated for its gate: the
    /// Gamma's and the Tweedie's under the gate ([`Self::uses_se_gate`]).
    /// The Poisson's and the binomial's is 1 by definition.
    #[inline]
    fn tracks_dispersion(&self) -> bool {
        self.uses_se_gate() && matches!(self.cfg.family, GlmFamily::Gamma | GlmFamily::Tweedie)
    }

    /// Whether observed event counts are tracked for the Poisson/Binomial SE
    /// gate (GLF-04).
    #[inline]
    fn tracks_obs_events(&self) -> bool {
        // The events bound the intercept's information where it is the
        // canonical link's, `Σ w μ` and `Σ w μ(1 − μ)`.
        self.uses_se_gate()
            && matches!(
                (self.cfg.family, self.cfg.link),
                (GlmFamily::Poisson, GlmLink::Log) | (GlmFamily::Binomial, GlmLink::Logit)
            )
    }

    /// Whether positive-row counts are tracked for the compound-Poisson Tweedie
    /// zero-fraction dispersion bound (GLF-03).
    #[inline]
    fn tracks_tweedie_zeros(&self) -> bool {
        self.tracks_dispersion()
            && self.cfg.family == GlmFamily::Tweedie
            && self.cfg.var_power < 2.0
    }

    /// Target `j`'s dispersion estimate and its count, `(φ̃, ν)`: `φ̃` the
    /// family's estimate from the mean unit deviance `D = S_D / W`
    /// ([`dispersion_at`]) and `ν = W / (u ρ)`, the Kish count of the rows
    /// in the sums (`u` the weights' own size, [`Self::weight_unit`], so a
    /// factor on every weight moves no count). `None` where the family's
    /// dispersion is 1.
    fn dispersion_of(&self, j: usize) -> Option<(f64, f64)> {
        if !self.tracks_dispersion() {
            return None;
        }
        let d = &self.dispersion[DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1)];
        let phi = if d[1] > 0.0 {
            dispersion_at(self.cfg.family, d[0] / d[1])
        } else {
            0.0
        };
        Some((phi, d[1] / (self.decay_share_now(j) * self.weight_unit(j))))
    }

    /// Target `j`'s dispersion as the gate reads it: the family's estimate
    /// at its upper bound, `φ̃ ν/χ²_(ν, 1 − c)` at the confidence `c`
    /// ([`GlmCfg::dispersion_confidence`], [`upper_bound_factor`]),
    /// with Pearson's estimate from the precise rows, `S_P / W_P`, as its
    /// floor; infinite while the bound is not finite or the estimate is 0.
    /// The bound alone, without the floor, is the second value: the one a
    /// row's precision is judged by.
    fn dispersion_read(&self, j: usize) -> Option<(f64, f64)> {
        let (phi, nu) = self.dispersion_of(j)?;
        let f = upper_bound_factor(nu, self.bound_z);
        let dev_bound = if f.is_finite() && phi > 0.0 {
            phi * f
        } else {
            f64::INFINITY
        };
        // Compound-Poisson Tweedie (1 < p < 2) zero-fraction dispersion bound
        // (GLF-03): where zeros are common (q <= 0.75), saddlepoint deviance
        // understates φ; invert the exact compound-Poisson positive fraction
        // `q = 1 - exp(-G₀₀ / (S_rows · φ · (2 - p)))` into the same
        // chi-square upper bound and take `max(dev_bound, zero_bound)`.
        let zero_bound = if !self.tweedie_pos.is_empty() && !self.waits(j) {
            let s_pos = self.tweedie_pos[2 * j];
            let s_rows = self.tweedie_pos[2 * j + 1];
            if !(s_rows > 0.0 && s_pos > 0.0) {
                f64::INFINITY
            } else {
                let q = (s_pos / s_rows).min(1.0);
                if q > 0.75 {
                    0.0
                } else {
                    let nl = -(-q).ln_1p();
                    let g00 = self.gram[j][0];
                    // `G₀₀` over the weight of its rows: the rows' mean
                    // `μ^(2−p)`, whatever the weights' size. `S_rows`, a
                    // count of the same rows, is that weight to the bit while
                    // every weight has been 0 or 1 (`Q` the sum `d` itself).
                    let rows_w = if self
                        .squares()
                        .is_some_and(|sq| !sq.is_weight(j, self.w_target_d2[j]))
                    {
                        self.w_target[j]
                    } else {
                        s_rows
                    };
                    let phi_zero = (g00 / rows_w) / ((2.0 - self.cfg.var_power) * nl);
                    // The positive rows are counted, not weighed: their Kish
                    // count under the decay alone.
                    let k_eff = s_pos / self.decay_share_now(j);
                    let ratio = nl / q;
                    let nu_zero = 2.0 * k_eff * (1.0 - q) * ratio * ratio;
                    let f_zero = upper_bound_factor(nu_zero, self.bound_z);
                    if f_zero.is_finite() && phi_zero > 0.0 && phi_zero.is_finite() {
                        phi_zero * f_zero
                    } else {
                        f64::INFINITY
                    }
                }
            }
        } else {
            0.0
        };
        let bound = dev_bound.max(zero_bound);
        if !bound.is_finite() {
            return Some((f64::INFINITY, f64::INFINITY));
        }
        let d = &self.dispersion[DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1)];
        let floor = if d[3] > 0.0 { d[2] / d[3] } else { 0.0 };
        Some((bound.max(floor), bound))
    }

    /// Whether `x` departs, on a feature of no spread over target `j`'s rows,
    /// from that feature's one value: under `standardize` the penalty on a
    /// slope is `R` times its feature's spread, so a move `dx` reads `(dx)²/(R
    /// v)`, which has no finite limit as the spread `v` goes to 0. Such a
    /// feature has no scale, and a row off its value is not identified
    /// whatever `R` (the fit's penalty keeps its fallback of `R`, which the
    /// next learned row replaces; this is the gate's read alone).
    fn departs_flat(&self, j: usize, x: &[f64]) -> bool {
        let nf = self.cfg.n_features;
        let (Some(spread), Some(mean)) = (
            self.x_square.get(j * nf..(j + 1) * nf),
            self.x_mean.get(j * nf..(j + 1) * nf),
        ) else {
            return false;
        };
        spread
            .iter()
            .zip(mean)
            .zip(x)
            .any(|((v, m), xi)| *v == 0.0 && xi != m)
    }

    /// The gate's reading at `x` for target `j` from the estimator's error
    /// without its dispersion, `s²` ([`read_of`]): infinite where `x`
    /// departs from a feature of no spread ([`Self::departs_flat`]);
    /// `max(φ̃ ν/χ²_(ν, 0.05), φ̂_P) s²` where the dispersion is estimated
    /// ([`Self::dispersion_read`]); `s²` itself otherwise.
    fn reading_of(&self, j: usize, x: &[f64], o: f64, s2: f64) -> f64 {
        self.reading_with(j, x, o, s2, self.dispersion_read(j))
    }

    /// [`Self::reading_of`] with target `j`'s [`Self::dispersion_read`]
    /// given, `dr`, so a learned row reads it once for its gate and its
    /// Pearson sums.
    fn reading_with(&self, j: usize, x: &[f64], o: f64, s2: f64, dr: Option<(f64, f64)>) -> f64 {
        if self.departs_flat(j, x) {
            return f64::INFINITY;
        }
        let Some((phi, _)) = dr else {
            // Poisson/Binomial observed-count Fisher info bound (GLF-04): when
            // event counts are small, plug-in `G₀₀ = Σ w W(μ̂)` overstates
            // precision whenever `μ̂` overestimates the true rate. Bound `G₀₀`
            // by the exact trigamma information from observed weighted events.
            if !self.obs_events.is_empty() && self.has_mean(j, x, o) {
                // In units of the mean row ([`Self::weight_unit`]), as `s²`.
                let rho = self.decay_share_now(j) * self.weight_unit(j);
                let e = self.obs_events[j];
                let info_cap = match self.cfg.family {
                    GlmFamily::Poisson => (e - 0.5 * rho).max(0.0),
                    GlmFamily::Binomial => {
                        let e1 = e;
                        let e0 = (self.w_target[j] - e).max(0.0);
                        if e1 > 0.5 * rho && e0 > 0.5 * rho {
                            1.0 / (1.0 / (e1 - 0.5 * rho) + 1.0 / (e0 - 0.5 * rho))
                        } else {
                            0.0
                        }
                    }
                    _ => f64::INFINITY,
                };
                if info_cap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                    return f64::INFINITY;
                }
                let g00 = self.gram[j][0];
                if g00 > info_cap {
                    return s2 * (g00 / info_cap);
                }
            }
            return s2;
        };
        // A row the fit gives no mean (past the log link's clip) is withheld
        // for the link's range, which the dispersion does not mask: the
        // residuals of rows there cannot be formed, and those beside the
        // clip read the clip's misfit, not the family's spread (a Gamma
        // target of `1e14`, beyond `e^30`, read `φ̂ = 82`). It is read as at
        // `φ = 1`, as the Poisson's would be.
        if !self.has_mean(j, x, o) {
            return s2;
        }
        phi * s2
    }

    /// The gate's limit on the reading, [`GlmCfg::max_se`] squared: 1 by
    /// default ([`LINEAR_PRED_VAR_CUT`]).
    #[inline]
    fn gate_cut(&self) -> f64 {
        self.cfg.max_se * self.cfg.max_se
    }

    /// Whether target `j`'s fit gives a prediction at `x` ([`predicted_mean`]).
    fn has_mean(&self, j: usize, x: &[f64], o: f64) -> bool {
        let eta = dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o;
        predicted_mean(&self.cfg.family(), eta).is_some()
    }

    /// Mutable-scratch gate `reading ≤ c²` for [`Self::step_row_into`]
    /// (assumes `self.work.x` holds `x̃` and `ensure_work` has run), and the
    /// estimator's error `s²` it read, where it read one.
    fn identified_at_mut(
        &mut self,
        j: usize,
        x: &[f64],
        o: f64,
        dr: Option<(f64, f64)>,
    ) -> (bool, Option<(f64, f64)>) {
        if self.waits(j) {
            return (false, None);
        }
        if (self.is_cut(j) || self.fallback_withheld(j)) && self.has_mean(j, x, o) {
            return (false, None);
        }
        if !self.uses_se_gate() {
            return (true, None);
        }
        if self.w_target[j] <= 0.0 {
            return (false, None);
        }
        match self.row_quad_and_rho_mut(j) {
            Some((_, s2)) => {
                let r = self.reading_with(j, x, o, s2, dr);
                (r <= self.gate_cut(), Some((s2, r)))
            }
            None => (false, None),
        }
    }

    /// Immutable version of [`Self::identified_at_mut`] for [`Self::predict`]
    /// and cap-rejected reads: bit-identical to [`Self::identified_at_mut`].
    fn identified_at_ref(&self, j: usize, x: &[f64], o: f64) -> bool {
        if self.waits(j) {
            return false;
        }
        if (self.is_cut(j) || self.fallback_withheld(j)) && self.has_mean(j, x, o) {
            return false;
        }
        if !self.uses_se_gate() {
            return true;
        }
        if self.w_target[j] <= 0.0 {
            return false;
        }
        self.reading_at_ref(j, x, o)
            .is_some_and(|r| r <= self.gate_cut())
    }

    /// The gate's reading at `x` for target `j` ([`Self::reading_of`]), from
    /// an immutable read: `None` where the gate does not read the row (no
    /// gate, a level that waits, a pending cut step, no weight), NaN where no
    /// factor gives one.
    fn reading_at_ref(&self, j: usize, x: &[f64], o: f64) -> Option<f64> {
        if !self.uses_se_gate()
            || self.waits(j)
            || self.fallback_withheld(j)
            || self.is_cut(j)
            || self.w_target[j] <= 0.0
        {
            return None;
        }
        Some(crate::scratch::lend(&GLM_BUFS, |b| {
            fill_aug(x, self.cfg.fit_intercept, &mut b.x);
            match self.row_quad_and_rho_in(j, b) {
                Some((_, s2)) => self.reading_of(j, x, o, s2),
                None => f64::NAN,
            }
        }))
    }

    /// Each target's `se_eta` at `x` beside its prediction `pred`: the square
    /// root of the gate's reading where the prediction is served under the
    /// gate, NaN elsewhere ([`crate::Extra::Glm`]).
    fn se_eta_ref(&self, x: &[f64], o: f64, pred: &[f64]) -> Option<crate::Extra> {
        self.cfg.emit_se_eta.then(|| crate::Extra::Glm {
            se_eta: pred
                .iter()
                .enumerate()
                .map(|(j, p)| match self.reading_at_ref(j, x, o) {
                    Some(r) if p.is_finite() => r.sqrt(),
                    _ => f64::NAN,
                })
                .collect(),
        })
    }

    /// Target `j`'s row in its dispersion's sums (the module docs, *The
    /// gate*): `S_D ← λ S_D + w d̃`, `W ← λ W + w`, `d̃ = d(y, μ̂)/(1 + h)`
    /// the row's recursive unit deviance at the fit before it, `h = W s²`
    /// its fit's share of its variance; and, where the fit at the row was
    /// precise, `S_P ← λ S_P + w r̃²`, `W_P ← λ W_P + w`, `r̃² = (y − μ̂)² /
    /// (V(μ̂)(1 + h))`. `add` is `(w, d̃, r̃², precise)`; a row with none
    /// (weight 0, a null target, a fit that gives no mean) only ages them.
    fn age_dispersion(&mut self, j: usize, lam: f64, add: Option<(f64, f64, f64, bool, f64)>) {
        let d = &mut self.dispersion[DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1)];
        if lam != 1.0 {
            d.iter_mut().for_each(|v| *v *= lam);
        }
        // The family's sums weigh the row by the noise's share of its
        // predictive variance, `k = 1/(1 + h)`: a row whose variance is
        // mostly the fit's own error says that little about the noise.
        if let Some((w, dev, r2, precise, k)) = add {
            d[0] += w * k * dev;
            d[1] += w * k;
            if precise {
                d[2] += w * r2;
                d[3] += w;
            }
        }
    }

    /// Target `j`'s dispersion sums from its refit's committed fit: the
    /// deviance `Σ v d(y, μ)` and Pearson's statistic `Σ v (y − μ)²/V(μ)`
    /// over the buffer's rows, each on `Σ v − u edf` degrees of freedom
    /// (`w_sum` = `Σ v`; `u` the weights' own size, [`Self::weight_unit`], so
    /// that `edf` rows of the mean weight are spent, whatever the weights'
    /// scale), as `G` and `β` are handed over. Not where the family's
    /// dispersion is 1, nor where the fit leaves no degree of freedom (the
    /// sums then keep the rows' recursive residuals).
    fn seed_dispersion(
        &mut self,
        j: usize,
        deviance: f64,
        pearson: f64,
        w_sum: f64,
        edf: f64,
        positive: bool,
    ) {
        if !positive {
            return;
        }
        let df = w_sum - self.weight_unit(j) * edf;
        if let Some(d) = self
            .dispersion
            .get_mut(DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1))
            && deviance.is_finite()
            && deviance >= 0.0
            && pearson.is_finite()
            && pearson >= 0.0
            && df.is_finite()
            && df > 0.0
        {
            d.copy_from_slice(&[deviance, df, pearson, df]);
        }
    }

    /// Per-target row error inflation `√(1 + W(η̂(x)) s²(x))` into `out`,
    /// `s²` the estimator's error at the row without its dispersion
    /// ([`read_of`]). When `for_gate` is true, targets already withheld by
    /// the model's SE gate read `NaN` so the bank preserves
    /// `not_identified` rather than overwriting it with
    /// `above_max_error_inflation`.
    fn row_error_inflation_inner(&self, x: &[f64], for_gate: bool, out: &mut Vec<f64>) {
        let m = self.cfg.n_targets;
        out.clear();
        out.resize(m, f64::INFINITY);
        if x.len() != self.cfg.n_features + self.cfg.row_extras() || !crate::model::all_usable(x) {
            out.fill(f64::NAN);
            return;
        }
        let (x, o) = self.cfg.split_row(x);
        if !o.is_finite() {
            out.fill(f64::NAN);
            return;
        }
        let fam = self.cfg.family();
        let se_gated = for_gate && self.uses_se_gate();
        crate::scratch::lend(&GLM_BUFS, |b| {
            fill_aug(x, self.cfg.fit_intercept, &mut b.x);
            for (j, slot) in out.iter_mut().enumerate() {
                if self.waits(j) || self.w_target[j] <= 0.0 {
                    if for_gate && (self.waits(j) || self.uses_se_gate()) {
                        *slot = f64::NAN;
                    }
                    continue;
                }
                if for_gate && (self.is_cut(j) || self.fallback_withheld(j)) {
                    *slot = f64::NAN;
                    continue;
                }
                let eta = dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o;
                if predicted_mean(&fam, eta).is_none() {
                    *slot = f64::NAN;
                    continue;
                }
                let Some(w_fisher) = fam.fisher_weight(eta) else {
                    *slot = f64::NAN;
                    continue;
                };
                let Some((_, s2)) = self.row_quad_and_rho_in(j, b) else {
                    continue;
                };
                let passes = !se_gated || self.reading_of(j, x, o, s2) <= self.gate_cut();
                if !passes {
                    *slot = f64::NAN;
                    continue;
                }
                let h = w_fisher * s2;
                if h.is_finite() && h >= 0.0 {
                    *slot = (1.0 + h).sqrt();
                }
            }
        });
    }

    #[cfg(test)]
    pub(super) fn row_quad(&self, j: usize, x: &[f64]) -> Option<f64> {
        if self.waits(j) || self.w_target[j] <= 0.0 {
            return None;
        }
        crate::scratch::lend(&GLM_BUFS, |b| {
            fill_aug(x, self.cfg.fit_intercept, &mut b.x);
            self.row_quad_and_rho_in(j, b).map(|(q, _)| q)
        })
    }

    /// The estimator's error at `x` without its dispersion, `s²` ([`read_of`]).
    #[cfg(test)]
    pub(super) fn read_bracket(&self, j: usize, x: &[f64]) -> Option<f64> {
        if self.waits(j) || self.w_target[j] <= 0.0 {
            return None;
        }
        crate::scratch::lend(&GLM_BUFS, |b| {
            fill_aug(x, self.cfg.fit_intercept, &mut b.x);
            self.row_quad_and_rho_in(j, b).map(|(_, s2)| s2)
        })
    }

    /// The gate's reading at `x` ([`Self::reading_of`]).
    #[cfg(test)]
    pub(super) fn linear_predictor_var(&self, j: usize, x: &[f64]) -> Option<f64> {
        self.read_bracket(j, x)
            .map(|s2| self.reading_of(j, x, 0.0, s2))
    }

    /// Target `j`'s learned row: `G += c x̃x̃'` if the result and the score
    /// `s x̃` are finite (else the row teaches nothing and `false`), then
    /// the step `(G + P)⁻¹ s x̃`, `s = w W (z − η)`, held to the cap and,
    /// under the log link once the start's cap no longer holds the target,
    /// to the row's own target (`target`; the module docs, *The exact
    /// step under the log link*). Under the Poisson and the binomial
    /// (`second`) the score is taken against the mean the fit's own
    /// uncertainty expects, `s' = s − ½ w μ''(η) v` (the module docs, *The
    /// second-order term*): the solve is of `x̃` itself, `a' = (G_t +
    /// P)⁻¹x̃`, the step `s' a'`, and `v` is read off `a'` by
    /// [`row_variance`]. A solve that fails is counted and moves no
    /// coefficient.
    fn learn(
        &mut self,
        j: usize,
        c: f64,
        s: f64,
        target: Option<Target>,
        second: Option<SecondOrder>,
    ) -> bool {
        let k = self.cfg.k_total();
        let ridge = self.ridge_row(j);
        let Self {
            gram,
            beta,
            work,
            cfg,
            refit,
            solve_failures,
            ..
        } = self;
        #[cfg(test)]
        let second = second.filter(|_| !work.first_order);
        work.g.clear();
        work.g.extend_from_slice(&gram[j]);
        let x = &work.x;
        for i in 0..k {
            let cx = c * x[i];
            for (m, xm) in x.iter().enumerate().take(i + 1) {
                work.g[at(i, m)] += cx * xm;
            }
        }
        work.s.clear();
        work.s.extend(x.iter().map(|t| s * t));
        // A row whose new `G` or score is not finite teaches nothing, its
        // `x̃x̃'` included: kept without its step, one huge row's would
        // freeze its direction for good. A solve that fails on a finite
        // system keeps the row's `G`, as the rows before a definite `G`
        // must under a vanishing ridge.
        if !(work.g.iter().all(|v| v.is_finite()) && work.s.iter().all(|v| v.is_finite())) {
            return false;
        }
        // With the term the solve's right side is `x̃` itself: the step is
        // `s'` times it, and `v` needs it.
        if second.is_some() {
            work.s.clear();
            work.s.extend_from_slice(x);
        }
        std::mem::swap(&mut gram[j], &mut work.g);
        let held = if cfg.fit_intercept { ridge } else { 0.0 };
        let Some(was_held) = solve_held(
            &gram[j],
            &mut work.pen,
            held,
            &work.s,
            k,
            &mut work.l,
            &mut work.d,
        ) else {
            *solve_failures += 1;
            return true;
        };
        let along: f64 = x.iter().zip(&work.d).map(|(t, d)| t * d).sum();
        // `mult` multiplies the solved step: 1 where it is the score's own,
        // `s'` where it is `a'`; `qp` is `q' = x̃'a'`.
        let (mult, moved, qp, target) = match second {
            Some(so) => {
                let p0 = if was_held { held } else { work.pen[0] };
                let v = row_variance(along, c, &work.d, &work.pen, p0, so.rho);
                let half = 0.5 * so.mu2 * v;
                let s2 = s - so.w * half;
                // The exact step reads the same row: its target is `y −
                // Δ/w`, which only the step's root reads (it can be below
                // 0, and the support was the raw target's).
                let target = target.map(|t| Target { y: t.y - half, ..t });
                (s2, s2 * along, along, target)
            }
            None => (1.0, along, along / s, target),
        };
        // While the target's refit waits, its rows are held to the start's
        // cap as well: the refit replaces what they leave, and the
        // predictions made before it are then the capped recursion's. A
        // refit given up past the spec's budget never replaces them, so
        // its rows keep that cap for good, as a spec without a refit has.
        // Only while a refit is pending (`!r.done`) does a step cut by
        // `WAITING_CAP` mark the target's next row `not_identified`: not
        // under `over_budget` (where the cap is for good) and not under a
        // user's tighter `max_step` (a bounded-influence device).
        let pending = refit.get(j).is_some_and(|r| !r.done);
        let waiting = pending || refit.get(j).is_some_and(|r| r.over_budget);
        let cap = if waiting {
            cfg.max_step.min(WAITING_CAP)
        } else {
            cfg.max_step
        };
        let capped = moved.abs() > cap;
        if pending {
            refit[j].cut_step = moved.abs() > WAITING_CAP;
        }
        let mut scale = if capped { cap / moved.abs() } else { 1.0 };
        // The exact step under the log link, on the rows the start's cap
        // does not hold: an upward row lands on its own proximal root (at
        // a variance power above 2, only one whose step would pass `ln y`),
        // still held to the cap.
        #[cfg(test)]
        let target = target.filter(|_| !work.unguarded);
        if let Some(t) = target.filter(|_| !waiting && moved > 0.0)
            && let Some(delta) = t.exact(scale * moved, qp, c)
        {
            let exact = delta / moved;
            scale = if capped { exact.min(scale) } else { exact };
            work.guarded += 1;
        }
        let scale = scale * mult;
        for (b, d) in beta[j].iter_mut().zip(&work.d) {
            *b += scale * d;
        }
        // Cache `work.l` for the next row's SE gate and row error inflation
        // when the factor matches `factor_held`'s unheld/held rule
        // (`G₀₀ ≥ RESCALE_MIN_G00` or already held), avoiding a second
        // factorization per row.
        if cfg.keeps_means()
            && cfg.link.defined_at_zero()
            && work.l_valid.len() == cfg.n_targets
            && (was_held || !cfg.fit_intercept || gram[j][0] >= RESCALE_MIN_G00)
        {
            work.l_cache[j].clear();
            work.l_cache[j].extend_from_slice(&work.l);
            work.l_held[j] = was_held;
            work.l_valid[j] = true;
        }
        true
    }

    /// Target `j`'s learned row under the inverse or power link once its
    /// refit has run or been given up: the row's own penalized deviance
    /// minimised exactly (the module docs, *The exact row step*). With `P
    /// = (G + D)⁻¹` after the row's decay, `D` the penalty's diagonal
    /// holding the intercept by `R` as well, and `q = x̃'P x̃`, the row's
    /// `η` moves to the root `u > 0` of [`prox_root`] -- where the fit
    /// gives a mean, the rows' share of the pull taken as rows at it under
    /// the family's deviance, its target the pooled mean -- `β += ((u −
    /// η)/q) P x̃` (the move held to `max_step`), and `G += w W x̃x̃'`, `W` the
    /// smaller of the row's Fisher weights at `η` and at `u`. `false` where
    /// the row teaches nothing: a solve that fails (counted), or a root,
    /// weight or update that is not finite. `mean` is the family's mean at
    /// `η`, read once a row for its prediction too. `fitted`: `G` was built
    /// at a batch fit of the target's rows, so its rows stand for rows at
    /// the fit's mean.
    fn prox_learn(
        &mut self,
        j: usize,
        weight: f64,
        y: f64,
        eta: f64,
        mean: Option<f64>,
        fitted: bool,
    ) -> bool {
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let ridge = self.ridge_row(j);
        // `p − 1`, and `m = 1/(p − 1)`: `μ = u^(−m)`.
        let p1 = match fam.family {
            GlmFamily::Tweedie => fam.power - 1.0,
            _ => 1.0,
        };
        let Self {
            gram,
            beta,
            work,
            cfg,
            solve_failures,
            ..
        } = self;
        // The step's penalty is a pull to the fit before, the refit's at
        // the start (these links' start, every coefficient 0, gives no
        // mean), so it holds the intercept as well: beside the refit's
        // unpenalized fit it damps the row's step and biases no level.
        if cfg.fit_intercept {
            work.pen[0] = ridge;
        }
        let solved = solve_ridged(&gram[j], &work.pen, &work.x, k, &mut work.l, &mut work.d);
        // `Σ P_i a_i²`, `a = (G + P)⁻¹ x̃`: the penalty's share of the pull
        // along the step (the module docs).
        let pen_part: f64 = work.pen.iter().zip(&work.d).map(|(p, d)| p * d * d).sum();
        if cfg.fit_intercept {
            work.pen[0] = 0.0;
        }
        if !solved {
            *solve_failures += 1;
            return false;
        }
        // `q > 0` and finite wherever `c` is ([`prox_root`] has no root
        // otherwise): the row's weight is above 0.
        let q: f64 = work.x.iter().zip(&work.d).map(|(t, d)| t * d).sum();
        // The rows' share of the pull, `x̃'AGAx̃ / q`, and the rows it stands
        // for at the fit's mean; none where the fit gives no mean.
        let rows_share = if fitted && mean.is_some() {
            ((q - pen_part) / q).clamp(0.0, 1.0)
        } else {
            0.0
        };
        #[cfg(test)]
        let rows_share = if work.quadratic_pull { 0.0 } else { rows_share };
        // The rows the pull stands for, and whether the pull is theirs: the
        // deviance's form only where the row's share of the pooled weight,
        // its leverage in the pooled mean `w/(w + n)`, is at most the
        // library's line for a determined fit (the module docs, *The exact
        // row step*); elsewhere the fit does not know this row's mean and
        // the quadratic's call stands. An `n` not finite takes it too.
        let pooled_rows = match mean {
            Some(mu0) if rows_share > 0.0 => {
                let n = rows_share * eta * p1 * p1 / (q * mu0);
                #[cfg(test)]
                {
                    work.pooled_n = n;
                }
                let gated = n.is_finite() && weight <= ADAPTIVE_H_CUT * (weight + n);
                #[cfg(test)]
                let gated = gated || work.ungated_pull;
                gated.then_some((mu0, n))
            }
            _ => None,
        };
        let root = match pooled_rows {
            Some((mu0, n)) => {
                let pooled = (weight * y + n * mu0) / (weight + n);
                if rows_share < 1.0 {
                    prox_root(
                        eta,
                        q * (weight + n) / ((1.0 - rows_share) * p1),
                        pooled,
                        1.0 / p1,
                    )
                } else {
                    pooled_root(pooled, p1)
                }
            }
            None => prox_root(eta, weight * q / p1, y, 1.0 / p1),
        };
        let Some(r) = root else {
            return false;
        };
        // A root that ran to its pass cap stands, below the root as each
        // pass is, and is counted, as a refit that does is.
        if r.passes >= PROX_PASSES {
            *solve_failures += 1;
        }
        let u = r.u;
        // `W = μᵖ/(p − 1)² = μ/(η (p − 1)²)` (`μ^(p−1) = 1/η`; the Gamma's
        // `μ²`), which falls as `η` rises: the smaller of the two weights
        // is the one at the larger `η`, and `u`'s alone where `η ≤ 0`
        // gives none.
        let (eta_w, mu) = if eta <= u {
            (u, r.mu)
        } else {
            match mean {
                Some(mu) => (eta, mu),
                None => return false,
            }
        };
        let moved = (u - eta).clamp(-cfg.max_step, cfg.max_step);
        let scale = moved / q;
        if !scale.is_finite() {
            return false;
        }
        work.s.clear();
        work.s
            .extend(beta[j].iter().zip(&work.d).map(|(&b, &d)| b + scale * d));
        if !work.s.iter().all(|v| v.is_finite()) {
            return false;
        }
        // Re-read the past rows' curvature at the new fit when this step
        // was gated on the pooled deviance form (`w/(w + n) ≤ 1/16`): under
        // the inverse and power links `W(η) = η^(-p/(p - 1)) / (p - 1)²`,
        // so `β' G β = ∑ v_i W_i η_i²` scales as `c²` when every row's `η`
        // moves by a factor `c` (and for Gamma `p = 2`, `β' G(β) β ≡ ∑ v_i`
        // identically at every `β`). Scaling the decayed `G` by
        // `(β₀' G β₀ / β₁' G β₁)^(p / (2 (p - 1)))` keeps `G` tracking the
        // current curvature without distorting extrapolated or out-of-domain
        // rows where `pooled_rows` is `None`.
        let mut curv_scale = 1.0;
        // Under an offset `β' G β` is not `Σ v_i W_i η_i²` (each `η_i` holds
        // its row's offset too), so the past rows' curvature is not re-read.
        #[cfg(test)]
        let rescale_curv = !work.stale_curvature && !cfg.has_offset();
        #[cfg(not(test))]
        let rescale_curv = !cfg.has_offset();
        if rescale_curv && pooled_rows.is_some() && moved != 0.0 {
            let (q0, q1) = quad_packed_pair(&gram[j], &beta[j], &work.s);
            if q0 > 0.0 && q1 > 0.0 && q0.is_finite() && q1.is_finite() {
                let ratio = q0 / q1;
                let gamma = if p1 == 1.0 {
                    ratio
                } else {
                    ratio.powf(0.5 * (p1 + 1.0) / p1)
                };
                if gamma > 0.0 && gamma.is_finite() {
                    curv_scale = gamma;
                }
            }
        }
        let cw = weight * (mu / (eta_w * p1 * p1));
        let g_old = &gram[j];
        work.g.resize(g_old.len(), 0.0);
        let x = &work.x;
        for i in 0..k {
            let row = i * (i + 1) / 2;
            let cx = cw * x[i];
            let dst = &mut work.g[row..row + i + 1];
            let src = &g_old[row..row + i + 1];
            for m in 0..=i {
                dst[m] = src[m] * curv_scale + cx * x[m];
            }
        }
        if !work.g.iter().all(|v| v.is_finite()) {
            return false;
        }
        std::mem::swap(&mut gram[j], &mut work.g);
        std::mem::swap(&mut beta[j], &mut work.s);
        true
    }

    /// Target `j`'s mean squares of the features take the row (a row that
    /// teaches it, `weight` its weight, 0 for a row that does not; its
    /// features finite, as a stepped row's are), decayed on the clock, `v'
    /// = v + f (x² − v)`, `f = w / (λ W + w)` with `W` their weight, and the
    /// penalty's diagonal before and after the row is read from them into
    /// `work.pen_before` and `work.pen`. A row that does not teach `j` only
    /// ages `W`: [`Glm::step_row_into`] does that alone, as no step of `j`
    /// reads the penalty on such a row.
    fn learn_scales(&mut self, j: usize, x: &[f64], lam: f64, weight: f64) {
        let nf = self.cfg.n_features;
        // The fit before the row was solved at the state's ridge; the step
        // and the fit after it at the ridge the row leaves, `R` at the
        // weights' own size with the row in it.
        let before = self.ridge_now(j);
        let after = self.ridge_after(j, lam, weight);
        self.work.ridge = Some(after);
        let square = &mut self.x_square[j * nf..(j + 1) * nf];
        let w = &mut self.x_weight[j];
        penalties_into(&self.cfg, before, square, &mut self.work.pen_before);
        let total = lam * *w + weight;
        if weight > 0.0 && total > 0.0 && x.iter().all(|v| v.is_finite()) {
            let f = weight / total;
            match self.x_mean.get_mut(j * nf..(j + 1) * nf) {
                // The spread about the mean, by Welford's recursion at `f`:
                // `d = x − m`, `s' = (1 − f)(s + f d²)`, `m' = m + f d`.
                Some(mean) => {
                    for ((v, m), &xi) in square.iter_mut().zip(mean.iter_mut()).zip(x) {
                        let d = xi - *m;
                        *v = (1.0 - f) * (*v + f * d * d);
                        *m += f * d;
                    }
                }
                None => {
                    for (v, &xi) in square.iter_mut().zip(x) {
                        *v += f * (xi * xi - *v);
                    }
                }
            }
            *w = total;
        } else {
            *w *= lam;
        }
        penalties_into(&self.cfg, after, square, &mut self.work.pen);
    }

    /// Target `j`'s fit re-solved at the row's penalty before the row is
    /// scored (the module docs, *The penalty*): where the row's features
    /// moved the mean squares from `P` to `P'`, `(λG + P' + H) β' = (λG +
    /// P + H) β`, that is `β' = β − (λG + P' + H)⁻¹ (P' − P) β`, `G` already
    /// decayed and `H` the intercept held toward where it stands by
    /// [`intercept_hold`]: `R` where no row informs it, fading as they do.
    /// So a penalty that has grown pulls its share toward 0, as the
    /// objective at `P'` asks, before the row is scored: a slope fitted
    /// while its feature had shown only small values is not carried, at the
    /// size that small penalty allowed, onto the first row where the
    /// feature is of its usual size. A solve that fails is counted and moves
    /// nothing; `true` where the fit moved.
    fn rescale(&mut self, j: usize) -> bool {
        let k = self.cfg.k_total();
        let ridge = self.ridge_row(j);
        let Self {
            gram,
            beta,
            work,
            cfg,
            solve_failures,
            ..
        } = self;
        work.s.clear();
        work.s.extend(
            work.pen
                .iter()
                .zip(&work.pen_before)
                .zip(&beta[j])
                .map(|((p, q), b)| (p - q) * b),
        );
        if work.s.iter().all(|&v| v == 0.0) {
            return false;
        }
        let solved = if cfg.penalty_free_of_level() {
            // Under `standardize = true` (or `false`) beside an intercept, the penalty is
            // shift-invariant (`P₀ = 0`) and `β₀` carries `-Σ β_i m_i`. Holding
            // `β₀` toward its pre-rescale value by `R²/(R + G₀₀)` breaks shift
            // invariance and traps a large early-row intercept from a small
            // feature spread, preventing the slope from shrinking back when the
            // spread grows and poisoning `G` with huge Fisher weights. Solve
            // unheld whenever `G₀₀` carries normal precision; hold by `R` only
            // when `G` has no usable intercept curvature.
            if gram[j][0] >= RESCALE_MIN_G00 {
                solve_held(
                    &gram[j],
                    &mut work.pen,
                    ridge,
                    &work.s,
                    k,
                    &mut work.l,
                    &mut work.d,
                )
                .is_some()
            } else {
                work.pen[0] = ridge;
                let ok = solve_ridged(&gram[j], &work.pen, &work.s, k, &mut work.l, &mut work.d);
                work.pen[0] = 0.0;
                ok
            }
        } else {
            if cfg.fit_intercept {
                work.pen[0] = intercept_hold(ridge, gram[j][0]);
            }
            let ok = solve_ridged(&gram[j], &work.pen, &work.s, k, &mut work.l, &mut work.d);
            if cfg.fit_intercept {
                work.pen[0] = 0.0;
            }
            ok
        };
        if !solved {
            *solve_failures += 1;
            return false;
        }
        for (b, d) in beta[j].iter_mut().zip(&work.d) {
            *b -= d;
        }
        true
    }

    /// Target `j`'s refit, on the row that filled its buffer (fixed count or
    /// span), or at an adaptive doubling check (committing once leverage and
    /// Kish criteria hold, a decay/outlier plateau is reached, or the buffer
    /// hits `max_state_bytes`; under the inverse and power links every commit
    /// but the cap's only while no row owns the fit, [`deletion_move`]).
    /// An adaptive try at a doubling of the learned rows (the module docs):
    /// whether it committed. A try that does not commit installs its fit
    /// where the rows determine it, so the rows until the next try are the
    /// recursion's from it, which the next try's replay reads.
    fn adaptive_check(
        &mut self,
        j: usize,
        cfg_r: &GlmCfg,
        fit: Option<&(Vec<f64>, u32, bool)>,
        plateau_kept: bool,
    ) -> (bool, f64) {
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        // Every check starts the plateau's count again.
        let r = &mut self.refit[j];
        let had_check = r.tried > 0;
        r.tried = r.learned;
        r.kept = 1.0;
        r.kept_mid = 1.0;
        r.replayed = false;
        let Some((b, passes, true)) = fit else {
            return (false, f64::INFINITY);
        };
        let (b, passes) = (b.clone(), *passes);
        if self.refit[j].frozen > 0 {
            return self.sliding_check(j, cfg_r, b, passes, had_check);
        }
        // Build Gram at `b` and evaluate row leverages via its Cholesky
        // factor in O(n k² / 2) with zero sorting or heap allocation.
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let pen = buffer_penalties(cfg_r, &self.refit[j].rows, nf);
        let unit = self.weight_unit(j);
        let mut g = vec![0.0; k * (k + 1) / 2];
        let (mut w_sum, mut w2_sum) = (0.0_f64, 0.0_f64);
        // Pearson's sum, `Σ v (y − μ)²/V(μ)`, and whether a row sits on
        // the link's clip, where the fit has not found its mean.
        let (mut pearson, mut clipped) = (0.0_f64, false);
        // The deviance's sum, `Σ v d(y, μ)`, where the gate reads it.
        let (tracked, mut deviance) = (self.tracks_dispersion(), 0.0_f64);
        let rows = &self.refit[j].rows;
        let n_rows = rows.len() / (self.cfg.buffer_width());
        let x = &mut self.work.x;
        for row in rows.chunks_exact(self.cfg.buffer_width()) {
            let v = row[nf + 1];
            w_sum += v;
            w2_sum += v * v;
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(&b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta || at_clip(&fam, wk.eta) {
                clipped |= v > 0.0;
                continue;
            }
            let r = row[nf] - wk.mu;
            pearson += v * r * r / fam.variance(wk.mu);
            if tracked {
                deviance += v * fam.unit_deviance(row[nf], wk.mu);
            }
            let c = v * wk.w;
            for i in 0..k {
                for m in 0..=i {
                    g[at(i, m)] += c * x[i] * x[m];
                }
            }
        }
        if !factor_ridged(&g, &pen, k, &mut self.work.l) {
            return (false, f64::INFINITY);
        }
        let l = &self.work.l;
        let u = &mut self.work.d;
        // How much of its coefficient each penalty's pseudo-row holds:
        // where the penalty, not the rows, holds the fit, every row's
        // leverage is small for that reason alone.
        let share = ridge_share(&g, l, &pen, k, u);
        u.resize(k, 0.0);
        let (mut h_max, mut edf, mut hi_count) = (0.0_f64, 0.0_f64, 0usize);
        // The largest `x̃'(G + P)⁻¹x̃` over the rows, and over the bulk's.
        let (mut q_max, mut q_bulk) = (0.0_f64, 0.0_f64);
        // The information of the rows at or under half the cut.
        let mut g_bulk = vec![0.0; k * (k + 1) / 2];
        // Under the inverse and power links, the row whose deletion
        // moves the fit furthest in the information norm, `D = (v s)²
        // q/(1 − h)²` (Cook's distance without its dispersion): its
        // index and `v s/(1 − h)`, the one-step deletion's multiplier
        // (`ownership`). A leverage of 1 is owned outright.
        let influence = !fam.link.defined_at_zero();
        let (mut d_max, mut top) = (0.0_f64, None);
        for (i_row, row) in rows.chunks_exact(self.cfg.buffer_width()).enumerate() {
            let v = row[nf + 1];
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(&b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta {
                continue;
            }
            let c = v * wk.w;
            if c <= 0.0 {
                continue;
            }
            for i in 0..k {
                let mut s = x[i];
                for m in 0..i {
                    s -= l[at(i, m)] * u[m];
                }
                u[i] = s / l[at(i, i)];
            }
            let quad: f64 = u.iter().map(|t| t * t).sum();
            let h = (c * quad).min(1.0);
            if h > h_max {
                h_max = h;
            }
            if influence {
                // At `h = 1` the pull is not finite, and nor is the
                // deletion's move: the row owns the fit.
                let pull = v * wk.score / (1.0 - h);
                let d_i = if h >= 1.0 {
                    f64::INFINITY
                } else {
                    pull * pull * quad
                };
                if d_i > d_max {
                    d_max = d_i;
                    top = Some((i_row, pull));
                }
            }
            q_max = q_max.max(quad);
            edf += h;
            if h > 0.5 * ADAPTIVE_H_CUT {
                hi_count += 1;
            } else {
                q_bulk = q_bulk.max(quad);
                for i in 0..k {
                    for m in 0..=i {
                        g_bulk[at(i, m)] += c * x[i] * x[m];
                    }
                }
            }
        }
        let n_kish = if w2_sum > 0.0 {
            (w_sum * w_sum) / w2_sum
        } else {
            0.0
        };
        // Under the log and logit links `η` is in units of its own, a
        // ratio of means or of odds, so the fit is determined only where
        // its standard error at every row is at most a quarter of one:
        // `φ x̃'(G + P)⁻¹x̃ ≤ 1/16`, `φ` 1 for the Poisson and the
        // binomial and Pearson's estimate otherwise. The leverage alone
        // is relative to the row's own noise, which for a rare event is
        // vast: 16 rows of zeros, each of leverage 1/16, determine no rate.
        //
        // Both read the rows at the weights' own size `u`
        // ([`Glm::weight_unit`], 1 while every weight has been 0 or 1):
        // `G` counts each row by its weight, the scores' spread by its
        // square, so the error is `u φ q` and Pearson's degrees of
        // freedom `Σv − u edf`, neither moved by a factor on every weight.
        let phi = match fam.family {
            GlmFamily::Poisson | GlmFamily::Binomial | GlmFamily::NegativeBinomial => 1.0,
            _ if w_sum > unit * edf => pearson / (w_sum - unit * edf),
            _ => f64::INFINITY,
        };
        let precise = |q: f64| {
            !fam.link.defined_at_zero() || (!clipped && phi * (unit * q) <= ADAPTIVE_H_CUT)
        };
        let determined = share <= ADAPTIVE_H_CUT;
        let primary = determined
            && precise(q_max)
            && h_max <= ADAPTIVE_H_CUT
            && n_kish >= (1.0 / ADAPTIVE_H_CUT) * edf;
        // The bulk with no factor determines nothing alone.
        let mut l_bulk = Vec::new();
        let edf_alone = edf_of(&g_bulk, &pen, k, &mut l_bulk, u).unwrap_or(0.0);
        let bulk_settled =
            determined && precise(q_bulk) && bulk_settled(hi_count, n_rows, n_kish, edf, edf_alone);
        let decay_plateau = had_check && plateau_kept;
        // The replay (the module docs): the recursion run since the last
        // try, from that try's installed fit, against this try's batch fit,
        // in the batch fit's standard errors, `u φ (G + P)⁻¹`. The first try
        // has no last try to read it from, and does not commit.
        let replay = if had_check {
            crate::refit_rule::replay(&g, &pen, &self.beta[j], &b, unit * phi)
        } else {
            f64::INFINITY
        };
        let replayed = replay <= crate::refit_rule::REPLAY_CUT;
        // The check's fit, where its own rows' bulk determines it
        // (`2 edf_alone ≥ edf`) whether or not it commits: the rows
        // that wait for the next check are the recursion's from it, not
        // from the start the buffer began at. A fit a few rows hold (a
        // Tweedie target of `2.7e-15` at `p = 3` set `|β|` to 31) is not
        // installed, and the capped recursion goes on. The commit refits
        // the buffer from its own start, so it depends on neither.
        let commit = primary || bulk_settled || decay_plateau;
        // Under the inverse and power links no commit while one row owns
        // the fit (the module docs, *A far target at the refit*): the
        // recursion after it keeps each row's curvature at the fit that
        // scored it, so a fit one row's deletion would move far is
        // handed over at a curvature that is wrong for its rows.
        let moved = match top {
            Some((i, pull)) if commit => deletion_move(cfg_r, &b, rows, l, u, i, pull),
            _ => 0.0,
        };
        let owned = moved > ADAPTIVE_H_CUT.sqrt();
        #[cfg(test)]
        self.work.checks.push(Check {
            rows: n_rows,
            commit,
            plateau: decay_plateau,
            moved,
            replay,
        });
        #[cfg(test)]
        let owned = owned && !self.work.unowned_commit;
        let positive = holds_positive(&self.cfg, &self.refit[j].rows, nf);
        #[cfg(test)]
        let replayed = replayed || self.work.replay_off;
        let settled = commit && !owned;
        let commit = settled && replayed;
        self.refit[j].replayed = replayed;
        // Install the check's batch fit once its bulk determines it
        // (`edf > 0` and `2 edf_alone >= edf`, plus a positive target for
        // Tweedie), clearing any still-waiting level so the recursion
        // runs from the exact IRLS fit rather than staying blocked on an
        // intercept-only spread check.
        let was_fallback = self.refit[j].fallback;
        let installed = settled || (!clipped && edf > 0.0 && 2.0 * edf_alone >= edf && positive);
        if installed {
            self.clear_level(j);
            self.gram[j] = g;
            self.beta[j] = b;
            self.refit[j].cut_step = false;
            self.refit[j].fallback = false;
            if let Some(valid) = self.work.l_valid.get_mut(j) {
                *valid = false;
            }
            // While `fallback` withheld the start, dispersion took no
            // recursive rows; seed it from the clean IRLS fit so the gate
            // does not throw away the buffered rows' degrees of freedom.
            if was_fallback && !commit {
                self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
            }
        }
        if commit {
            let r = &mut self.refit[j];
            r.free();
            r.done = true;
            r.cut_step = false;
            r.fallback = false;
            r.passes = passes;
            self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
        }
        (commit, replay)
    }

    /// A try at a doubling while the buffer slides: the leverages were read
    /// before the room filled, and at the room only the replay decides. The
    /// try's fit, of the rows held beside the frozen rows' quadratic, is
    /// installed with `G = G_f + Σ c x̃x̃'` over the rows held at it, and
    /// commits where its replay passes; the first try does not.
    fn sliding_check(
        &mut self,
        j: usize,
        cfg_r: &GlmCfg,
        b: Vec<f64>,
        passes: u32,
        had_check: bool,
    ) -> (bool, f64) {
        let nf = self.cfg.n_features;
        let (read, g, sums) = self.replay_of(j, cfg_r, &b);
        let replay = if had_check { read } else { f64::INFINITY };
        let (pearson, deviance, w_sum, edf) = sums;
        #[cfg(test)]
        self.work.checks.push(Check {
            rows: self.refit[j].held() as usize,
            commit: replay <= crate::refit_rule::REPLAY_CUT,
            plateau: false,
            moved: 0.0,
            replay,
        });
        let commit = replay <= crate::refit_rule::REPLAY_CUT;
        let positive = holds_positive(&self.cfg, &self.refit[j].rows, nf);
        self.clear_level(j);
        self.gram[j] = g;
        self.beta[j] = b;
        self.refit[j].cut_step = false;
        self.refit[j].fallback = false;
        if let Some(valid) = self.work.l_valid.get_mut(j) {
            *valid = false;
        }
        if commit {
            let r = &mut self.refit[j];
            r.free();
            r.done = true;
            r.passes = passes;
            self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
        }
        (commit, replay)
    }

    /// The replay of target `j`'s recursion against a try's fit `b`
    /// ([`crate::refit_rule::replay`]): `L` read at `u φ`, `φ` 1 for the
    /// Poisson, binomial and negative binomial and the rows held's Pearson
    /// dispersion otherwise; with the information `G` at `b` (the frozen
    /// rows' with the rows held), and Pearson's sum, the deviance's, the
    /// rows held's weight and the fit's `edf`.
    fn replay_of(
        &mut self,
        j: usize,
        cfg_r: &GlmCfg,
        b: &[f64],
    ) -> (f64, Vec<f64>, (f64, f64, f64, f64)) {
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let pen = buffer_penalties(cfg_r, &self.refit[j].rows, nf);
        let unit = self.weight_unit(j);
        let (g, pearson, deviance, w_sum) = self.held_information(j, b);
        let edf = edf_of(&g, &pen, k, &mut self.work.l, &mut self.work.d).unwrap_or(k as f64);
        let phi = match fam.family {
            GlmFamily::Poisson | GlmFamily::Binomial | GlmFamily::NegativeBinomial => 1.0,
            _ if w_sum > unit * edf => pearson / (w_sum - unit * edf),
            _ => f64::INFINITY,
        };
        let replay = crate::refit_rule::replay(&g, &pen, &self.beta[j], b, unit * phi);
        (replay, g, (pearson, deviance, w_sum, edf))
    }

    /// The information of target `j`'s rows at the fit `b`: the frozen
    /// rows' `G_f` (where the buffer slides) and `Σ v W x̃x̃'` over the rows
    /// held, packed lower; and over the rows held, Pearson's sum `Σ v (y −
    /// μ)²/V(μ)`, the deviance's `Σ v d(y, μ)` where the gate reads it, and
    /// the weight. A row the link clips gives none of them but its weight.
    fn held_information(&mut self, j: usize, b: &[f64]) -> (Vec<f64>, f64, f64, f64) {
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let tracked = self.tracks_dispersion();
        let mut g = if self.refit[j].frozen > 0 {
            self.refit[j].frozen_gram.clone()
        } else {
            vec![0.0; k * (k + 1) / 2]
        };
        let (mut pearson, mut deviance, mut w_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        let x = &mut self.work.x;
        for row in self.refit[j].rows.chunks_exact(self.cfg.buffer_width()) {
            let v = row[nf + 1];
            w_sum += v;
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta {
                continue;
            }
            let r = row[nf] - wk.mu;
            pearson += v * r * r / fam.variance(wk.mu);
            if tracked {
                deviance += v * fam.unit_deviance(row[nf], wk.mu);
            }
            let c = v * wk.w;
            for i in 0..k {
                for m in 0..=i {
                    g[at(i, m)] += c * x[i] * x[m];
                }
            }
        }
        (g, pearson, deviance, w_sum)
    }

    /// The buffer at the room with the replay not passed: latched once, and
    /// said once by the bank ([`Glm::take_room_notice`]).
    fn reached_room(&mut self, j: usize) {
        let r = &mut self.refit[j];
        if !r.at_room {
            r.at_room = true;
            if self.room_notice.is_none() {
                self.room_notice = Some(j);
            }
        }
    }

    /// The slide (the module docs): the buffer's oldest
    /// [`crate::refit_rule::slide_block`] rows frozen at the try's fit `b`,
    /// their information and score at it added to the frozen sums, and
    /// freed. The recursion is not moved: it runs on from the last
    /// doubling's fit, which the next doubling's replay reads.
    fn slide(&mut self, j: usize, cfg_r: &GlmCfg, b: &[f64]) {
        let _ = cfg_r;
        let nf = self.cfg.n_features;
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let width = self.cfg.buffer_width();
        let block = crate::refit_rule::slide_block(self.cfg.adaptive_cap_rows());
        let r = &mut self.refit[j];
        let n = (block as usize).min(r.rows.len() / width);
        if r.frozen == 0 {
            r.frozen_gram = vec![0.0; k * (k + 1) / 2];
            r.frozen_score = vec![0.0; k];
        }
        let x = &mut self.work.x;
        for row in r.rows[..n * width].chunks_exact(width) {
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                continue;
            };
            if wk.eta != eta {
                continue;
            }
            let v = row[nf + 1];
            let c = v * wk.w;
            // `c x̃'b + v s`: the row's working response's part, `x̃'b`
            // without its offset.
            let lin: f64 = x[..k].iter().zip(b).map(|(xi, bi)| xi * bi).sum();
            let h = c * lin + v * wk.score;
            for i in 0..k {
                for m in 0..=i {
                    r.frozen_gram[at(i, m)] += c * x[i] * x[m];
                }
                r.frozen_score[i] += h * x[i];
            }
        }
        r.rows.drain(..n * width);
        r.frozen += n as u32;
    }

    fn run_refit(&mut self, j: usize, due: Option<RefitDue>) {
        // The buffer holds the row being learned: the refit's objective is
        // at the ridge that row leaves, `R` at the weights' own size.
        let cfg_r = self.cfg_at(self.ridge_row(j));
        let nf = self.cfg.n_features;
        // Read before the check starts the count again.
        let plateau_kept = crate::refit_rule::plateaued(self.refit[j].kept, self.refit[j].kept_mid);
        // A sliding buffer's fit starts from the recursion's: the frozen
        // rows hold most of the fit, and the rows held are its newest.
        let start = (self.refit[j].frozen > 0).then(|| self.beta[j].clone());
        let fit = refit_fit_with(
            &cfg_r,
            &self.refit[j].rows,
            nf,
            self.refit[j].frozen(),
            start.as_deref(),
        );
        if let Some(due) = due {
            let mut replay = f64::INFINITY;
            if due.doubling {
                let (committed, read) = self.adaptive_check(j, &cfg_r, fit.as_ref(), plateau_kept);
                if committed {
                    return;
                }
                replay = read;
            }
            if !due.room {
                return;
            }
            // At the room a try between doublings reads the last doubling's
            // replay: one read over a few rows would pass for want of rows
            // to lag on.
            if !due.doubling && self.refit[j].replayed {
                replay = 0.0;
            }
            // The room is full and the replay has not passed: the buffer
            // slides, its oldest rows frozen at the try's fit (the module
            // docs, *The replay and the slide*). Where the replay passed,
            // the recursion follows the rows, and the room commits whatever
            // the other rules said, as does a try with no converged fit to
            // freeze at.
            // Under the inverse and power links no row is frozen: a row's
            // deviance is no quadratic away from the fit it would be frozen
            // at, its curvature growing without bound as `η` falls (the
            // module docs, *The exact row step*), and the room commits,
            // said as the slide is.
            if replay > crate::refit_rule::REPLAY_CUT {
                self.reached_room(j);
                if let Some((b, _, true)) = &fit
                    && self.cfg.family().link.defined_at_zero()
                {
                    self.slide(j, &cfg_r, b);
                    return;
                }
            }
        }
        let k = self.cfg.k_total();
        let was_waiting = self.waits(j);
        self.clear_level(j);
        let rows = std::mem::take(&mut self.refit[j].rows);
        let frozen = std::mem::take(&mut self.refit[j].frozen_gram);
        let r = &mut self.refit[j];
        r.free();
        r.done = true;
        r.cut_step = false;
        r.fallback = false;
        match fit {
            Some((b, passes, converged)) => {
                r.passes = passes;
                if !converged {
                    self.solve_failures += 1;
                }
                let fam = self.cfg.family();
                let off = usize::from(self.cfg.fit_intercept);
                let tracked = self.tracks_dispersion();
                let g = &mut self.gram[j];
                g.fill(0.0);
                if frozen.len() == g.len() {
                    g.copy_from_slice(&frozen);
                }
                let x = &mut self.work.x;
                let (mut pearson, mut w_sum) = (0.0_f64, 0.0_f64);
                let mut deviance = 0.0_f64;
                for row in rows.chunks_exact(self.cfg.buffer_width()) {
                    x[off..].copy_from_slice(&row[..nf]);
                    let eta = self.cfg.eta_buffered(&b, row);
                    w_sum += row[nf + 1];
                    let Some(wk) = fam.working(eta, row[nf]) else {
                        continue;
                    };
                    // A row the link clips has no curvature in the fit's
                    // objective, flat in its `η` there ([`refit_fit`]): it
                    // gives `G` none, where its weight at the clip (`e³⁰`
                    // under the Poisson's log link) froze `G` for
                    // thousands of rows after the refit.
                    if wk.eta != eta {
                        continue;
                    }
                    let r = row[nf] - wk.mu;
                    pearson += row[nf + 1] * r * r / fam.variance(wk.mu);
                    if tracked {
                        deviance += row[nf + 1] * fam.unit_deviance(row[nf], wk.mu);
                    }
                    let c = row[nf + 1] * wk.w;
                    for i in 0..k {
                        for m in 0..=i {
                            g[at(i, m)] += c * x[i] * x[m];
                        }
                    }
                }
                self.beta[j] = b;
                if tracked {
                    let pen = buffer_penalties(&cfg_r, &rows, nf);
                    let w = &mut self.work;
                    if let Some(edf) = edf_of(&self.gram[j], &pen, k, &mut w.l, &mut w.d) {
                        let positive = holds_positive(&self.cfg, &rows, nf);
                        self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
                    }
                }
                if let Some(valid) = self.work.l_valid.get_mut(j) {
                    *valid = false;
                }
            }
            None => {
                r.failed = true;
                self.solve_failures += 1;
                if was_waiting {
                    self.gram[j].fill(0.0);
                }
            }
        }
    }
}

/// Why an adaptive try runs: the learned rows reached a doubling, the
/// buffer the room `max_state_bytes` gives it, or both.
#[derive(Debug, Clone, Copy)]
struct RefitDue {
    doubling: bool,
    room: bool,
}

/// How far the check's fit `b` moves without buffer row `i`, under the
/// inverse or power link: the one-step fit without it (Pregibon's
/// deletion) is `b − d`, `d = (G + P)⁻¹ x̃_i · pull`, `pull = v s/(1 − h)`
/// (its weight, score and leverage at `b`), solved from the factor of `G +
/// P` in `l`, and the move is the largest over the buffer's rows of the
/// move of their `ln μ`, `|x̃_j'd|/((p − 1) η_j)`; infinite where `d` is not
/// finite (a leverage of 1). The row owns the fit past `√ADAPTIVE_H_CUT` =
/// 1/4, the library's line for a determined `ln μ`. One solve and one pass
/// of the buffer; `d` is scratch.
fn deletion_move(
    cfg: &GlmCfg,
    b: &[f64],
    rows: &[f64],
    l: &[f64],
    d: &mut Vec<f64>,
    i: usize,
    pull: f64,
) -> f64 {
    let nf = cfg.n_features;
    let k = cfg.k_total();
    let off = usize::from(cfg.fit_intercept);
    let p1 = variance_power(&cfg.family()) - 1.0;
    d.resize(k, 0.0);
    d[0] = 1.0;
    d[off..].copy_from_slice(&rows[i * (cfg.buffer_width())..][..nf]);
    for r in 0..k {
        let mut s = d[r];
        for m in 0..r {
            s -= l[at(r, m)] * d[m];
        }
        d[r] = s / l[at(r, r)];
    }
    for r in (0..k).rev() {
        let mut s = d[r];
        for m in r + 1..k {
            s -= l[at(m, r)] * d[m];
        }
        d[r] = s / l[at(r, r)];
    }
    for v in d.iter_mut() {
        *v *= pull;
    }
    if !d.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    rows.chunks_exact(cfg.buffer_width())
        .map(|row| {
            let eta = cfg.eta_buffered(b, row);
            dot_aug(d, &row[..nf], cfg.fit_intercept).abs() / (p1 * eta)
        })
        .fold(0.0, f64::max)
}

/// The most Newton passes [`prox_root`] takes: a count rather than a test
/// of the step, so that a loop that stopped closing in would end, wrongly,
/// rather than never. Each pass at least doubles the distance from its
/// start while far from the root and is quadratic near it; the most taken
/// is the test's (`the_proximal_root_solves_its_equation`). The target
/// guard's root ([`guard_root`]) is held to the same count.
const PROX_PASSES: u32 = 64;

/// Whether the family's variance is a power of its mean under the log link
/// (the Poisson, the Gamma, the Tweedie): where the target guard's root and
/// the offset's fold into the level hold (the module docs).
pub(super) fn power_log_link(fam: &Family) -> bool {
    fam.link == GlmLink::Log && fam.family != GlmFamily::NegativeBinomial
}

/// The family's variance power `p`, `V(μ) = μᵖ`: 1 for the Poisson, 2 for
/// the Gamma, the Tweedie's own (the binomial's is not a power, and is
/// never read).
fn variance_power(fam: &Family) -> f64 {
    match fam.family {
        GlmFamily::Poisson => 1.0,
        GlmFamily::Gamma => 2.0,
        // `μ + α μ²` is no power: never read, as the binomial's.
        GlmFamily::NegativeBinomial => f64::NAN,
        _ => fam.power,
    }
}

/// The second-order term's inputs for a Poisson or binomial row (the
/// module docs, *The second-order term*): the row's weight `w`, the mean's
/// second derivative in `η` at the row, `μ''` (`μ` for the Poisson, `μ (1 −
/// μ)(1 − 2μ)` for the binomial), and `ρ`, the share of `G⁻¹` that is the
/// fit's variance under decay (1 without it).
#[derive(Debug, Clone, Copy)]
struct SecondOrder {
    w: f64,
    mu2: f64,
    rho: f64,
}

/// The fit's variance at the row, `v = min(ρ max(q − Σ P_i a_i², 0), 1/16)`:
/// `q − Σ P a² = x̃'A G A x̃`, `A = (G + P)⁻¹` with `G` before the row, the
/// sampling variance of the penalized fit's `η` there, near 0 where the
/// penalty, not the rows, holds the direction. `q` and `a` are read from
/// the solve after the row by Sherman-Morrison: `q = q'/(1 − c q')`, `a =
/// a'/(1 − c q')`, `a'` = `a_after`, `q'` = `qp`, `c = w W`. `P` is the
/// penalty as the solve used it: `p0` on its first entry. The bound is
/// [`ADAPTIVE_H_CUT`], a standard error of `η` of 1/4, the library's line
/// for a determined fit: past it the expansion describes nothing, and the
/// term holds its value there. Where `1 − c q'` is not above 0, or `v` is
/// not a number (an infinite `q` less an infinite sum), `v` is the bound,
/// its limit as `q` grows.
fn row_variance(qp: f64, c: f64, a_after: &[f64], pen: &[f64], p0: f64, rho: f64) -> f64 {
    let denom = 1.0 - c * qp;
    // Not above 0, a NaN included.
    if denom.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return ADAPTIVE_H_CUT;
    }
    let held: f64 = a_after
        .iter()
        .zip(pen)
        .enumerate()
        .map(|(i, (a, p))| if i == 0 { p0 } else { *p } * a * a)
        .sum();
    let spread = qp / denom - held / (denom * denom);
    // `NaN < 0` is false: a spread that is not a number stays one, and
    // `min` then takes the bound.
    let v = rho * if spread < 0.0 { 0.0 } else { spread };
    v.min(ADAPTIVE_H_CUT)
}

/// A learned row's own target under the log link, which the target guard
/// reads (the module docs): `η` as the row was scored (clipped), its mean
/// `μ = e^η`, the target `y`, the row's weight `w`, and the variance power
/// `p`, 1 for the Poisson and 2 for the Gamma.
#[derive(Debug, Clone, Copy)]
struct Target {
    eta: f64,
    mu: f64,
    y: f64,
    w: f64,
    p: f64,
}

impl Target {
    /// The move of the row's own `η` by its exact proximal step, where that
    /// replaces the Fisher step (the module docs, *The exact step under the
    /// log link*): on every upward row (`y > μ`) at a variance power of at
    /// most 2, and above 2 on one whose step `step` (after any cap) would
    /// carry `η` past `ln y`. The root of the row's proximal problem in
    /// `(η, ln y]` ([`guard_root`]). `None` on a downward row, and above a
    /// power of 2 where the step stops at or short of `ln y`. `qp` is `q' =
    /// x̃'(G_t + P)⁻¹x̃`, `G_t` holding the row's `c x̃x̃'`, read off the
    /// unscaled step as `δ/s` (or `x̃'a'` itself under the second-order
    /// term); the `q` before the row is `q'/(1 − c q')` by
    /// Sherman-Morrison, so no second solve is needed.
    fn exact(&self, step: f64, qp: f64, c: f64) -> Option<f64> {
        if self.y.is_nan() || self.y <= self.mu {
            return None;
        }
        if self.p > 2.0 {
            // `ln(y/μ) ≥ 1 − μ/y`, so a step of at most `1 − μ/y` stops
            // short of `ln y` without a `ln`.
            if step.is_nan() || step <= 1.0 - self.mu / self.y {
                return None;
            }
            if self.eta + step <= self.y.ln() {
                return None;
            }
        }
        let q = qp / (1.0 - c * qp);
        Some(guard_root(self.eta, self.w * q, self.p, self.y.ln()).0)
    }
}

/// The one root `δ` in `(0, ln y − η]`, `y > e^η`, of the row's proximal
/// problem under the log link, in the move `δ = u − η` of the row's `η`:
///
/// ```text
/// h(δ) = δ − wq G(η + δ) = 0,     G(u) = e^((1−p)u) (y − e^u),     wq = w q
/// ```
///
/// the stationary point of `w f(u) + (u − η)²/(2q)`, `f` the row's half
/// unit deviance at `μ = e^u` (`f'(u) = −G(u)`). On `[η, ln y]` `G ≥ 0`
/// falls, `G' = −e^((1−p)u) ((2 − p) e^u + (p − 1) y)` (above 2, `(2 − p)
/// e^u + (p − 1) y ≥ y` where `e^u ≤ y`), so `h` rises with a slope of at
/// least 1 from `h(0) ≤ 0` to `h(ln y − η) = ln y − η` through one root,
/// and `h(wq G(η)) ≥ 0` bounds it above as well. `G` is formed as `E ω`,
/// `E = e^(ln y + (1−p)u)` and `ω = 1 − e^(u − ln y)` (`expm1` of `(η −
/// ln y) + δ`), its exponents summed so that a target near the doubles'
/// largest and a mean at the clip stay in range; `δ` itself is never read
/// off `u − η`, so a small move keeps its digits.
///
/// Newton's passes run from the upper bound. Right of the root a pass is
/// Newton's on `h`; left of it, where `wq G` is a steep exponential and a
/// pass on `h` creeps by about `1/(p − 1)`, the larger of that pass and
/// one on `k(δ) = ln δ − ln(wq G(η + δ))`, which has the same root and is
/// nearly straight there. A pass that would leave the bracket the signs of
/// `h` have narrowed takes the false position of the bracket's ends
/// instead, or, after a false position, its midpoint. The passes stop
/// where one does not move or the bracket is at its rounding; at the pass
/// cap the point reached stands, inside the bracket. Each pass is one
/// `exp` and one `expm1`, and three `ln` left of the root; the most taken
/// is the test's (`guard_tests::the_guards_root_solves_its_equation`).
/// Where `wq` is not a positive, finite number (`1 − c q'` rounded to 0 or
/// below), the penalty has vanished and the root is `ln y` itself. Returns
/// the move and the passes taken, the evaluation at `δ = 0` counted.
fn guard_root(eta: f64, wq: f64, p: f64, ln_y: f64) -> (f64, u32) {
    let top = ln_y - eta;
    if !(wq > 0.0 && wq.is_finite()) {
        return (top, 0);
    }
    let gap = eta - ln_y;
    // `h(δ)`, `E` and `ω` at `δ`.
    let at = |d: f64| {
        let e = (ln_y + (1.0 - p) * (eta + d)).exp();
        let om = -(gap + d).exp_m1();
        (d - wq * e * om, e, om)
    };
    let (mut lo, mut hi) = (0.0, top);
    let mut h_lo = at(0.0).0;
    if -h_lo < hi {
        hi = -h_lo;
    }
    let mut h_hi = f64::NAN;
    let mut d = hi;
    let mut passes = 1;
    let mut fell = false;
    while passes < PROX_PASSES {
        passes += 1;
        let (h, e, om) = at(d);
        // `h'(δ) = 1 + wq E slope`.
        let slope = (2.0 - p) * (1.0 - om) + p - 1.0;
        let by_h = d - h / (1.0 + wq * e * slope);
        let next = if h > 0.0 {
            (hi, h_hi) = (d, h);
            by_h
        } else if h < 0.0 {
            (lo, h_lo) = (d, h);
            let k = d.ln() - wq.ln() - ln_y - (1.0 - p) * (eta + d) - om.ln();
            // A pass that is not a number (at `δ = 0`, or with `E` past
            // the doubles) gives way to the other.
            by_h.max(d - k / (1.0 / d + slope / om))
        } else {
            break;
        };
        if next == d {
            break;
        }
        if next > lo && next < hi {
            d = next;
            fell = false;
            continue;
        }
        if !fell && h_hi.is_finite() && h_lo.is_finite() {
            fell = true;
            let at_fp = lo - h_lo * (hi - lo) / (h_hi - h_lo);
            if at_fp > lo && at_fp < hi {
                d = at_fp;
                continue;
            }
        }
        fell = false;
        let mid = lo + 0.5 * (hi - lo);
        if !(mid > lo && mid < hi) {
            break;
        }
        d = mid;
    }
    (d, passes)
}

/// The row's `η` where the pull to the fit before is the rows' alone
/// ([`Glm::prox_learn`] with no penalty): the link at the pooled mean,
/// `u = μ^(1−p)`. `None` where it is not a positive, finite number.
fn pooled_root(mu: f64, p1: f64) -> Option<Root> {
    let u = if p1 == 1.0 { 1.0 / mu } else { mu.powf(-p1) };
    (u > 0.0 && u.is_finite() && mu > 0.0 && mu.is_finite()).then_some(Root { u, mu, passes: 0 })
}

/// [`prox_root`]'s answer: the row's new `η`, its mean `μ = u^(−m)`, and
/// the Newton passes it took (0 for the Gamma).
#[derive(Debug, Clone, Copy)]
struct Root {
    u: f64,
    mu: f64,
    passes: u32,
}

/// The row's `η` after the exact proximal step: the one `u > 0` with
///
/// ```text
/// f(u) = u − η + c (y − u^(−m)) = 0,    c = w q/(p − 1),  m = 1/(p − 1)
/// ```
///
/// (`p = 2`, `m = 1` for the Gamma), the stationary point of the row's
/// half deviance `w d(y, μ(u))/2` plus the step's penalty `(u − η)²/(2q)`
/// along `P x̃`. Under the canonical link the deviance is convex in `η`, so
/// the root is the minimum, and it lies between `η` and the link at `y`:
/// the step never overshoots. `f` rises from `−∞` at 0 and is concave, so
/// the root exists from any `η`. `None` where `c`, `y` or `η` is not
/// finite, or the root or its mean is not a positive, finite number.
///
/// The Gamma's root is the quadratic's, `u = (a + √(a² + 4c))/2`, `a = η
/// − c y`, written `2c/(√(a² + 4c) − a)` where `a < 0` so that it cancels
/// nothing. Otherwise Newton's passes run from a start `s` at or below the
/// root, `v = (c/2)^(1/(m+1))`:
///
/// ```text
/// a > 0, v ≤ a (c a^(−m) ≤ 2a):   s = a         f(s) = −c a^(−m) < 0
/// a ≥ 0, v > a; or a < 0, −a ≤ v: s = v         f(s) = a − v ≤ 0, or −a − v ≤ 0
/// a < 0, −a > v:                  s = (c/(−2a))^(1/m)   f(s) = s + a ≤ 0
/// ```
///
/// and `u ≥ s` bounds the root above by `a + c s^(−m)` (`a ≥ 0`) or
/// `(c/(s − a))^(1/m)` (`a < 0`). For `m < 1` (`p > 2`), and for `m > 1`
/// where `f` is nearly straight from `s` (its slope there, `1 + c m
/// s^(−m−1)`, at most 2), the passes run in `u`, from `s` upward: `f` is
/// concave and rising, so each stays below the root. Otherwise (`1 < p <
/// 2`) they run in the mean `μ = u^(−m)`, from the upper bound's mean
/// upward: `h(μ) = μ^(1−p) − c μ − a` is convex and falling, so each stays
/// below the root's mean. Far below the root a pass multiplies its variable
/// by about `1 + 1/m` in `u` and more than `1 + m` in `μ`, at least 2 either
/// way, where the other variable's could be as little as 1.01 (at `p =
/// 1.01` in `u`). In a steady stream, where `c` is small beside `a`, the
/// start `a` is within `c a^(−m)` of the root and two or three passes reach
/// its rounding.
fn prox_root(eta: f64, c: f64, y: f64, m: f64) -> Option<Root> {
    if !(c > 0.0 && c.is_finite() && y.is_finite() && eta.is_finite()) {
        return None;
    }
    let a = eta - c * y;
    let root = |u: f64, mu: f64, passes: u32| {
        (u > 0.0 && u.is_finite() && mu > 0.0 && mu.is_finite()).then_some(Root { u, mu, passes })
    };
    if m == 1.0 {
        let r = (a * a + 4.0 * c).sqrt();
        let u = if a >= 0.0 {
            0.5 * (a + r)
        } else {
            2.0 * c / (r - a)
        };
        return root(u, 1.0 / u, 0);
    }
    // The start `s` and its mean, `a^(−m)` read once where `s = a`.
    let am = if a > 0.0 { a.powf(-m) } else { f64::NAN };
    let (s, ms) = if c * am <= 2.0 * a {
        (a, am)
    } else {
        let v = (0.5 * c).powf(1.0 / (m + 1.0));
        let s = if -a <= v {
            v
        } else {
            (c / (-2.0 * a)).powf(1.0 / m)
        };
        (s, s.powf(-m))
    };
    let mut passes = 0;
    if m < 1.0 || c * m * ms <= s {
        let (mut u, mut mu) = (s, ms);
        while passes < PROX_PASSES {
            let next = u - (u - a - c * mu) / (1.0 + c * m * mu / u);
            if !(next > u && next.is_finite()) {
                break;
            }
            u = next;
            mu = u.powf(-m);
            passes += 1;
        }
        return root(u, mu, passes);
    }
    let hi = if a >= 0.0 {
        a + c * ms
    } else {
        (c / (s - a)).powf(1.0 / m)
    };
    // `u = μ^(1−p) = μ^(−1/m)`, at the start the bound itself.
    let e = -1.0 / m;
    let (mut u, mut mu) = (hi, hi.powf(-m));
    while passes < PROX_PASSES {
        let next = mu - (u - c * mu - a) / (e * u / mu - c);
        if !(next > mu && next.is_finite()) {
            break;
        }
        mu = next;
        u = mu.powf(e);
        passes += 1;
    }
    root(u, mu, passes)
}

/// The penalized objective over a buffer's rows at the penalty of their own
/// mean squares ([`buffer_penalties`]): [`objective_with`].
#[cfg(test)]
fn objective(cfg: &GlmCfg, fam: &Family, rows: &[f64], nf: usize, b: &[f64]) -> f64 {
    objective_with(
        cfg,
        fam,
        rows,
        nf,
        &buffer_penalties(cfg, rows, nf),
        b,
        None,
    )
}

/// A sliding buffer's frozen rows (the module docs, *The replay and the
/// slide*): their information `G_f`, packed lower, and `h_f`, which stand
/// for their deviance as the quadratic `½ b'G_f b − h_f'b` beside the rows
/// held, its gradient `G_f b − h_f`.
#[derive(Debug, Clone, Copy)]
struct Frozen<'a> {
    gram: &'a [f64],
    score: &'a [f64],
}

impl Frozen<'_> {
    /// `½ b'G_f b − h_f'b`.
    fn value(&self, b: &[f64]) -> f64 {
        0.5 * quad_packed(self.gram, b) - self.score.iter().zip(b).map(|(h, v)| h * v).sum::<f64>()
    }

    /// `(h_f − G_f b)'d`: the frozen rows' score at `b` along `d`.
    fn score_along(&self, b: &[f64], d: &[f64]) -> f64 {
        let k = b.len();
        let mut s = 0.0;
        for i in 0..k {
            let mut gb = 0.0;
            for (m, bm) in b.iter().enumerate() {
                gb += self.gram[if m <= i { at(i, m) } else { at(m, i) }] * bm;
            }
            s += (self.score[i] - gb) * d[i];
        }
        s
    }
}

/// The penalized objective `Σ v d(y, μ)/2 + Σ_i P_i b_i²/2` over a
/// buffer's rows, `P` the penalty's diagonal in `pen`, `inf` where a row's
/// `η` gives no mean.
fn objective_with(
    cfg: &GlmCfg,
    fam: &Family,
    rows: &[f64],
    nf: usize,
    pen: &[f64],
    b: &[f64],
    frozen: Option<Frozen<'_>>,
) -> f64 {
    let mut f = frozen.map_or(0.0, |z| z.value(b));
    for row in rows.chunks_exact(cfg.buffer_width()) {
        let eta = cfg.eta_buffered(b, row);
        let Some((_, mu)) = fam.mean(eta) else {
            return f64::INFINITY;
        };
        f += 0.5 * row[nf + 1] * fam.unit_deviance(row[nf], mu);
    }
    f + 0.5 * pen.iter().zip(b).map(|(p, v)| p * v * v).sum::<f64>()
}

/// `score(b)·d`, the score `Σ v W (z − η) x̃ − P b` at `b` read along
/// `d`: the objective's slope along `−d`. `None` where a row's `η` gives
/// no mean. A row whose `η` the link clips ([`crate::family::ETA_CLIP`])
/// has no score: the objective reads its clipped mean, flat in `η` there.
fn score_along(
    cfg: &GlmCfg,
    fam: &Family,
    rows: &[f64],
    nf: usize,
    pen: &[f64],
    b: &[f64],
    d: &[f64],
    frozen: Option<Frozen<'_>>,
) -> Option<f64> {
    let mut s = -b
        .iter()
        .zip(d)
        .zip(pen)
        .map(|((u, v), p)| p * u * v)
        .sum::<f64>()
        + frozen.map_or(0.0, |z| z.score_along(b, d));
    for row in rows.chunks_exact(cfg.buffer_width()) {
        let eta = cfg.eta_buffered(b, row);
        let wk = fam.working(eta, row[nf])?;
        if wk.eta != eta {
            continue;
        }
        s += row[nf + 1] * wk.score * dot_aug(d, &row[..nf], cfg.fit_intercept);
    }
    Some(s)
}

/// The halvings of a step the line search tries: from 1 to below `1e-12`,
/// `2⁻⁴⁰`. A count rather than a test of the step's size, so that a line
/// search that stopped halving would end, wrongly, rather than never.
const HALVINGS: u32 = 40;

/// How small a change of the objective, relative to `1 + |F|`, the line
/// search reads from the slopes rather than from `F` itself (the
/// [`refit_fit`] docs).
const UNSEEN: f64 = 1e-10;

/// A buffer's rows fitted by penalized IRLS with step halving, from the
/// intercept at the link of the targets' weighted mean: the fit, the
/// passes it took, and whether it converged. `None` where the start or a
/// pass is not finite.
///
/// Each pass solves `(G + R I) d = s` for the Fisher step `d` (`s` the
/// score) and halves `t` from 1 until `b + t d` does not raise the
/// objective `F`. Two things keep the answer the same on every platform,
/// whose `exp`, `ln` and `powf` differ in their last bits:
///
/// - **a change too small for `F` to show is read from the slopes.** Where
///   the step's predicted fall `t s'd (1 − t/2)` is under `1e-10 (1 + |F|)`,
///   `F`'s own rounding (its terms are far larger than their sum near the
///   fit) can hide or invert it, and a comparison of `F` would decide the
///   step by its last bits. There the step stands when the trapezoid rule
///   on the slopes at its two ends, exact for a quadratic, says `F` did not
///   rise: `s(b)'d + s(b + t d)'d ≥ 0`.
/// - **the fit runs to its rounding.** Fisher scoring converges only
///   linearly where the link is not the family's canonical one (the Gamma's
///   log link, 0.6 a pass in a fixture here), so a stop at a fixed step size
///   leaves the fit that step's multiple from its fixed point, and which
///   pass first passes the test is a last-bit matter: on 2026-11-21 such a
///   stop moved a Gamma fit's prediction by 2e-8 between macOS and x86-64.
///   It converges once the full step is at the fit's rounding, `4ε (1 +
///   max|b|)`; or under `1e-11 (1 + max|b|)` and no smaller than the pass
///   before's, which a contracting iteration reaches only at its rounding;
///   or once no step does not raise `F` where the full step's predicted
///   fall is below what `F` shows. No step lowering `F` where the full
///   step should is no convergence: the fit stands, reported unconverged.
///
/// The log and logit links clip `η` ([`crate::family::ETA_CLIP`]), so `F`
/// is flat in a row's `η` past the clip: there the row has no score, and
/// the start is held inside the clip. A target whose mean is past the clip
/// is then fitted at the clip's edge, the nearest mean the link gives.
fn refit_fit(cfg: &GlmCfg, rows: &[f64], nf: usize) -> Option<(Vec<f64>, u32, bool)> {
    refit_fit_with(cfg, rows, nf, None, None)
}

/// [`refit_fit`] beside a sliding buffer's frozen rows (`frozen`, their
/// quadratic added to the objective, its curvature to each pass), from
/// `start` where it is given and the objective is finite there, else from
/// the rows' level.
fn refit_fit_with(
    cfg: &GlmCfg,
    rows: &[f64],
    nf: usize,
    frozen: Option<Frozen<'_>>,
    start: Option<&[f64]>,
) -> Option<(Vec<f64>, u32, bool)> {
    let fam = cfg.family();
    let k = cfg.k_total();
    let off = usize::from(cfg.fit_intercept);
    let (mut sv, mut svy) = (0.0, 0.0);
    // Under an offset, `Σ v e^o` and `Σ v o` beside them: the start's level
    // is the rows' at no offset (the module docs, *The offset*).
    let (mut sve, mut svo) = (0.0, 0.0);
    for row in rows.chunks_exact(cfg.buffer_width()) {
        sv += row[nf + 1];
        svy += row[nf + 1] * row[nf];
        if cfg.has_offset() {
            let o = cfg.offset_of(&row[nf + 2..]);
            sve += row[nf + 1] * o.exp();
            svo += row[nf + 1] * o;
        }
    }
    let mut b = vec![0.0; k];
    if off == 1 && sv > 0.0 {
        // Held inside the clip of the log and logit links, where the
        // objective has a slope: past it the mean is flat in `η`.
        b[0] = match cfg.link {
            // Under an offset the log link's start is the intercept-only
            // Poisson fit's, `ln(Σ v y / Σ v e^o)`, the level of the rows'
            // rates.
            GlmLink::Log if cfg.has_offset() && sve > 0.0 && sve.is_finite() => fam
                .start_eta(svy / sve)
                .clamp(-crate::family::ETA_CLIP, crate::family::ETA_CLIP),
            GlmLink::Log | GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog => fam
                .start_eta(svy / sv)
                .clamp(-crate::family::ETA_CLIP, crate::family::ETA_CLIP),
            GlmLink::Inverse | GlmLink::Power => fam.start_eta(svy / sv) - svo / sv,
        };
    }
    let mut pen = buffer_penalties(cfg, rows, nf);
    let held = if cfg.fit_intercept { cfg.ridge } else { 0.0 };
    if let Some(s0) = start.filter(|s0| s0.len() == k && s0.iter().all(|v| v.is_finite()))
        && objective_with(cfg, &fam, rows, nf, &pen, s0, frozen).is_finite()
    {
        b.copy_from_slice(s0);
    }
    let mut f = objective_with(cfg, &fam, rows, nf, &pen, &b, frozen);
    if !f.is_finite() && off == 1 && sv > 0.0 && cfg.has_offset() && !cfg.link.defined_at_zero() {
        // Under the inverse and power links a mean needs `η > 0` on every
        // row: the level of the targets' mean, shifted past the lowest
        // offset, gives every row one.
        let lowest = rows
            .chunks_exact(cfg.buffer_width())
            .map(|row| cfg.offset_of(&row[nf + 2..]))
            .fold(f64::INFINITY, f64::min);
        b[0] = fam.start_eta(svy / sv) - lowest;
        f = objective_with(cfg, &fam, rows, nf, &pen, &b, frozen);
    }
    if !f.is_finite() {
        return None;
    }
    let (mut hess, mut grad, mut l, mut d) = (
        vec![0.0; k * (k + 1) / 2],
        vec![0.0; k],
        Vec::new(),
        Vec::new(),
    );
    let mut x = vec![1.0; k];
    let mut trial = vec![0.0; k];
    let mut last = f64::INFINITY;
    for pass in 1..=GLM_REFIT_PASSES {
        hess.fill(0.0);
        for ((g, bi), p) in grad.iter_mut().zip(&b).zip(&pen) {
            *g = -p * bi;
        }
        if let Some(z) = frozen {
            hess.copy_from_slice(z.gram);
            for i in 0..k {
                let mut gb = 0.0;
                for (m, bm) in b.iter().enumerate() {
                    gb += z.gram[if m <= i { at(i, m) } else { at(m, i) }] * bm;
                }
                grad[i] += z.score[i] - gb;
            }
        }
        for row in rows.chunks_exact(cfg.buffer_width()) {
            x[off..].copy_from_slice(&row[..nf]);
            let eta = cfg.eta_buffered(&b, row);
            let wk = fam.working(eta, row[nf])?;
            // A row the link clips has no slope or curvature in `F`, flat
            // in its `η` there: no score (`score_along`) and no weight, so
            // the step past the clip is the penalty's, back to its edge.
            let (c, s) = if wk.eta == eta {
                (row[nf + 1] * wk.w, row[nf + 1] * wk.score)
            } else {
                (0.0, 0.0)
            };
            for i in 0..k {
                for m in 0..=i {
                    hess[at(i, m)] += c * x[i] * x[m];
                }
                grad[i] += s * x[i];
            }
        }
        // Where no row gives the intercept curvature (every row past the
        // clip), the step holds it by `R` toward the fit as it stands: a
        // damping of the solve that leaves the objective, and so its
        // minimiser, as it was.
        solve_held(&hess, &mut pen, held, &grad, k, &mut l, &mut d)?;
        let size = b.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let full = d.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let floor = full <= 4.0 * f64::EPSILON * (1.0 + size);
        if floor || (full <= 1e-11 * (1.0 + size) && full >= last) {
            return Some((b, pass, true));
        }
        last = full;
        // `s'd = d'(G + R I)d`: the objective's fall along `d` at `t = 0`.
        let slope: f64 = grad.iter().zip(&d).map(|(g, v)| g * v).sum();
        let unseen = UNSEEN * (1.0 + f.abs());
        let mut t = 1.0;
        let mut fresh = f;
        let mut fell = false;
        for _ in 0..HALVINGS {
            for i in 0..k {
                trial[i] = b[i] + t * d[i];
            }
            fresh = objective_with(cfg, &fam, rows, nf, &pen, &trial, frozen);
            fell = if t * slope * (1.0 - 0.5 * t) > unseen {
                // A fall `F` should show and does not show at all: the step
                // crossed the link's clip, past which `F` is flat in every
                // row it moves (the intercept, unpenalized, has nothing to
                // hold it there). The fit stands, a minimiser: no step along
                // `d` lowers `F`.
                if fresh == f {
                    return Some((b, pass, true));
                }
                fresh < f
            } else {
                fresh.is_finite()
                    && score_along(cfg, &fam, rows, nf, &pen, &trial, &d, frozen)
                        .is_some_and(|at_t| slope + at_t >= 0.0)
            };
            if fell {
                break;
            }
            t *= 0.5;
        }
        // No step along `d` lowers `F`: the fit is a minimiser only where
        // the full step's predicted fall is itself too small for `F` to
        // show. Otherwise the step left the link's domain or crossed a
        // clip, and the fit stands unconverged, counted.
        if !fell {
            return Some((b, pass, 0.5 * slope <= unseen));
        }
        b.copy_from_slice(&trial);
        f = fresh;
    }
    Some((b, GLM_REFIT_PASSES, false))
}

impl OnlineModel for Glm {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): a fit whose link gives no mean at the row, the only null it writes past its floor and its wait.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        out.withhold_nan(crate::Reason::OutsideLinkRange);
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): a target's
    /// level its rows do not yet identify.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.level_waits() {
            crate::Reason::NotIdentified
        } else {
            crate::Reason::None
        }
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.w_target);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    /// The floor's sums are the gate's ([`Glm::squares`]): taken up from
    /// the gate's own where it keeps them, else from `w_target_d2` (the sum
    /// of the squares to the bit while every weight has been 0 or 1, decay
    /// and all, so the floor reads what a stream that kept them from its
    /// first row reads); dropped to the gate's own where they say more than
    /// `w_target_d2` does.
    fn set_min_weight_kish(&mut self, on: bool) {
        if on {
            if !self.kish.is_on() {
                self.kish = if self.w_target_sq.is_on() {
                    std::mem::take(&mut self.w_target_sq)
                } else {
                    crate::sqsum::Squares::as_counts(&self.w_target_d2)
                };
            }
        } else if self.kish.is_on() {
            let sq = std::mem::take(&mut self.kish);
            if !sq.is_weights(&self.w_target_d2) {
                self.w_target_sq = sq;
            }
        }
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&self.w_target, out)
    }

    /// Stream-average error inflation `√(1 + edf / n_kish)` per target, with
    /// `edf = tr(G (G + P)⁻¹) = k − Σ_i P_i [(G + P)⁻¹]_ii` and
    /// `1 / n_kish = u ρ / w_target = Q / w_target²` (`u` the weights' own
    /// size, [`Glm::weight_unit`]): the weighted stream average of the
    /// per-row leverage `W(x) s²(x)`. Infinite while
    /// a target waits on its level, has no weight, or has no factor.
    fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        let m = self.cfg.n_targets;
        let k = self.cfg.k_total();
        let nf = self.cfg.n_features;
        out.clear();
        out.resize(m, f64::INFINITY);
        if k == 0 {
            return true;
        }
        crate::scratch::lend(&GLM_BUFS, |b| {
            b.u.resize(k, 0.0);
            for (j, slot) in out.iter_mut().enumerate() {
                let w = self.w_target[j];
                if self.waits(j) || w <= 0.0 {
                    continue;
                }
                let ridge = self.ridge_now(j);
                let held = if self.cfg.fit_intercept { ridge } else { 0.0 };
                let (l_slice, p0, pen_slice) = if self.on_cadence(j)
                    && let Some(Some(h)) = self.schedule.as_ref().and_then(|s| s.held.get(j))
                {
                    (h.factor.as_slice(), h.pen[0], h.pen.as_slice())
                } else {
                    penalties_into(
                        &self.cfg,
                        ridge,
                        &self.x_square[j * nf..(j + 1) * nf],
                        &mut b.pen,
                    );
                    if self.work.l_valid.get(j).copied().unwrap_or(false) {
                        let p0 = if self.work.l_held[j] { held } else { b.pen[0] };
                        (self.work.l_cache[j].as_slice(), p0, b.pen.as_slice())
                    } else {
                        let Some(was_held) =
                            factor_held(&self.gram[j], &mut b.pen, held, k, &mut b.l)
                        else {
                            continue;
                        };
                        let p0 = if was_held { held } else { b.pen[0] };
                        (b.l.as_slice(), p0, b.pen.as_slice())
                    }
                };
                let mut shrink = 0.0;
                let mut ok = true;
                for i in 0..k {
                    let pi = if i == 0 { p0 } else { pen_slice[i] };
                    if pi == 0.0 {
                        continue;
                    }
                    b.u[i] = 1.0 / l_slice[at(i, i)];
                    let mut diag = b.u[i] * b.u[i];
                    for r in i + 1..k {
                        let mut s = 0.0;
                        for c in i..r {
                            s -= l_slice[at(r, c)] * b.u[c];
                        }
                        let ur = s / l_slice[at(r, r)];
                        b.u[r] = ur;
                        diag += ur * ur;
                    }
                    if !diag.is_finite() {
                        ok = false;
                        break;
                    }
                    shrink += pi * diag;
                }
                if !ok {
                    continue;
                }
                let edf = (k as f64 - shrink).clamp(0.0, k as f64);
                let inv_n_kish = self.decay_share_now(j) * self.weight_unit(j) / w;
                let h_avg = edf * inv_n_kish;
                if h_avg.is_finite() && h_avg >= 0.0 {
                    *slot = (1.0 + h_avg).sqrt();
                }
            }
        });
        true
    }

    /// Per-row noise-gate statistic `√(1 + W(η̂(x)) ρ q(x))` per target, with
    /// `NaN` for targets already withheld by the model's SE gate so the bank
    /// keeps `not_identified` as the reason.
    fn error_inflation_gate_into(
        &self,
        x: &[f64],
        _d_clock: f64,
        out: &mut Vec<f64>,
        _limit: f64,
    ) -> bool {
        self.row_error_inflation_inner(x, true, out);
        true
    }

    /// Per-row error inflation `√(1 + W(η̂(x)) ρ q(x))` per target, `O(k²)` on
    /// the cached or held factor.
    fn row_error_inflation_into(&self, x: &[f64], _d_clock: f64, out: &mut Vec<f64>) -> bool {
        self.row_error_inflation_inner(x, false, out);
        true
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // The values after the features: the row's offset. One the model
        // cannot read (an exposure not above 0, which the bank refuses) is
        // a row it cannot read: nothing reported, learned at weight 0.
        let x_row = x;
        let (x, o) = self.cfg.split_row(x_row);
        if !o.is_finite() {
            *out = self.unread_row(y, d_clock);
            return;
        }
        // A weight below 0, which a caller may hand the model directly
        // (the bank refuses one), is a weight of 0.
        let weight = weight.max(0.0);
        let m = self.cfg.n_targets;
        let nf = self.cfg.n_features;
        let fam = self.cfg.family();
        let n_eff = self.w_sum;
        out.pred.clear();
        out.pred.resize(m, f64::NAN);
        // A refit over a span of the clock: check the cap before mutating
        // `own` or any target's state, and once over the cap leave every field
        // untouched on subsequent rows (including zero-weight rows).
        let handed = self.next.take();
        let rejected = self.over.is_some()
            || (self.cfg.refit_clock.is_some() && weight > 0.0 && {
                let joining = self
                    .refit
                    .iter()
                    .zip(y)
                    .filter(|(r, t)| !r.done && t.is_some_and(|t| fam.takes(t)))
                    .count();
                let with = self.refit_held_bytes(joining);
                let cap = self.cfg.cap();
                !self.held_cap().admit(with, cap)
            });
        if rejected {
            if let Some(sc) = self.schedule.as_mut() {
                sc.since.discard_next();
            }
            let mut not_id = false;
            for (j, p) in out.pred.iter_mut().enumerate() {
                if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                    if !self.identified_at_ref(j, x, o) {
                        *p = f64::NAN;
                        not_id = true;
                    } else {
                        *p = self.mean_of(j, x, o);
                    }
                }
            }
            if not_id {
                out.withhold(crate::Reason::NotIdentified);
            }
            out.n_eff = n_eff;
            out.extra = self.se_eta_ref(x, o, &out.pred);
            return;
        }
        self.ensure_work();
        let lam = self.cfg.decay.factor(d_clock);
        let off = usize::from(self.cfg.fit_intercept);
        self.work.x[off..].copy_from_slice(x);
        // The cadence's clock moves on every row; a row of weight 0 is no
        // row of its cap and never solves.
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.step(d_clock);
            if weight > 0.0 {
                sc.rows = sc.rows.saturating_add(1);
                sc.weight += weight;
            }
        }
        let now = self.cfg.refit_clock.map(|_| {
            self.own += d_clock;
            handed.unwrap_or(Stamp::from(self.own))
        });
        let p = self.cfg.k_total();
        let log_power = variance_power(&fam);
        let adaptive = self.cfg.adaptive_refit;
        // `se_eta`'s slots, the last row's buffer reused.
        let emit_se = self.cfg.emit_se_eta;
        let mut se_eta = match out.extra.take() {
            Some(crate::Extra::Glm { se_eta }) if emit_se => se_eta,
            _ => Vec::new(),
        };
        se_eta.clear();
        if emit_se {
            se_eta.resize(m, f64::NAN);
        }
        for (j, &yj) in y.iter().enumerate().take(m) {
            let eta = dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o;
            let mean = fam.mean(eta).map(|(_, mu)| mu);
            let mut s2 = None;
            // The dispersion as the gate reads it, once for the row's gate and
            // its Pearson sums (`None` where it is not kept).
            let dr = self.dispersion_read(j);
            if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                let (served, read) = self.identified_at_mut(j, x, o, dr);
                s2 = read.map(|r| r.0);
                let reading = read.map(|r| r.1);
                if served {
                    out.pred[j] = predicted_mean(&fam, eta).unwrap_or(f64::NAN);
                    if emit_se
                        && out.pred[j].is_finite()
                        && let Some(r) = reading
                    {
                        se_eta[j] = r.sqrt();
                    }
                } else {
                    out.pred[j] = f64::NAN;
                    out.withhold(crate::Reason::NotIdentified);
                }
            }
            let teaching = yj.filter(|&t| weight > 0.0 && fam.takes(t));
            // The row's recursive residual joins its target's dispersion,
            // read at the fit before the row as its prediction is. A row off
            // a feature with no spread has no `s²`: the fit gives no scale
            // to its departure, so its residual reads nothing of the family's
            // spread, and what it would add depends on the feature's units.
            if self.tracks_dispersion() {
                let mut add = None;
                if let Some(t) = teaching
                    && !self.waits(j)
                    && !self.is_fallback(j)
                    && self.w_target[j] > 0.0
                    && !self.departs_flat(j, x)
                    && let Some(s2) = s2.or_else(|| self.row_quad_and_rho_mut(j).map(|r| r.1))
                    && let Some(mu) = predicted_mean(&fam, eta)
                    && let Some(w_f) = fam.fisher_weight(eta)
                {
                    let one_h = 1.0 + w_f * s2;
                    let r = t - mu;
                    let r2 = r * r * w_f / (mu * mu * one_h);
                    let dev = log_link_unit_deviance(&fam, t, mu, w_f) / one_h;
                    // Pearson's sums take the row only where the fit at it
                    // was precise, a condition known before its target.
                    let precise = dr.is_some_and(|(_, bound)| bound * s2 <= ADAPTIVE_H_CUT);
                    // A Tweedie's dispersion is not identified by zeros
                    // alone: they fix `μ^(2−p)/φ`, not `φ`, and their
                    // deviance falls to 0 as the fit follows them down. Its
                    // sums start at its first positive target.
                    let starts = !(fam.family == GlmFamily::Tweedie
                        && t <= 0.0
                        && self.dispersion[DISPERSION_SUMS * j + 1] == 0.0);
                    if r2.is_finite() && dev.is_finite() && starts {
                        add = Some((weight, dev.max(0.0), r2, precise, one_h.recip()));
                    }
                }
                self.age_dispersion(j, lam, add);
            }
            // The clock first: `G` decays on every row.
            let decayed = lam != 1.0;
            if decayed {
                self.gram[j].iter_mut().for_each(|v| *v *= lam);
            }
            if (decayed || teaching.is_some())
                && let Some(valid) = self.work.l_valid.get_mut(j)
            {
                *valid = false;
            }
            // The penalty's scales are the target's own rows': a row with
            // the target null, outside the family's support or of weight 0
            // teaches it nothing, and only ages their weight, whatever the
            // other targets carry.
            if teaching.is_some() {
                self.learn_scales(j, x, lam, weight);
            } else {
                self.x_weight[j] *= lam;
                self.work.ridge = Some(self.ridge_now(j));
            }
            // The refit's buffer ages with the sums, and keeps every row
            // that carried the target in the family's support, whether or
            // not the fit before it gave a mean. Update it before `wait_row`
            // so `identify` sees the full buffer through this row; the refit
            // check itself runs after the row's step below.
            let mut refit_due = None;
            if let Some(r) = self.refit.get_mut(j).filter(|r| !r.done) {
                if decayed {
                    for row in r.rows.chunks_exact_mut(self.cfg.buffer_width()) {
                        row[nf + 1] *= lam;
                    }
                    if adaptive {
                        r.age_kept(lam);
                        r.age_frozen(lam);
                    }
                }
                if let Some(t) = teaching {
                    r.rows.extend_from_slice(x);
                    r.rows.push(t);
                    r.rows.push(weight);
                    r.rows.extend_from_slice(&x_row[nf..]);
                    r.learned = r.learned.saturating_add(1);
                    let (due, adaptive_check) = if self.cfg.adaptive_refit {
                        // A try at each doubling of the learned rows, and one
                        // where the buffer fills the room, which slides it
                        // while its replay refuses (the module docs).
                        let next_due = if r.tried == 0 {
                            crate::refit_rule::first_check(p, u32::MAX)
                        } else {
                            crate::refit_rule::next_check(r.tried, u32::MAX)
                        };
                        let doubling = r.learned >= next_due;
                        let frozen = crate::refit_rule::frozen_rows(
                            r.frozen,
                            p * (p + 3) / 2,
                            self.cfg.buffer_width(),
                        );
                        let room = r.held().saturating_add(frozen) >= self.cfg.adaptive_cap_rows();
                        (doubling || room, Some(RefitDue { doubling, room }))
                    } else {
                        let d = match (self.cfg.refit_clock, now) {
                            (Some(span), Some(now)) => {
                                let first = *r.first.get_or_insert(now);
                                r.learned as usize >= p.max(1)
                                    && crate::clock_span::span_reached(now, first, span)
                            }
                            _ => r.learned >= self.cfg.refit_rows,
                        };
                        (d, None)
                    };
                    if due {
                        refit_due = Some(adaptive_check);
                    }
                }
            }
            // A level its rows have not identified gives no mean and takes
            // no step: the row joins its sums (the module docs, *The level*),
            // and has already joined any pending refit buffer above so the
            // commit fits every row from the start.
            let was_waiting = self.waits(j);
            if was_waiting {
                out.pred[j] = f64::NAN;
                self.wait_row(j, lam, weight, teaching, o);
            } else if self.on_cadence(j) {
                // On a solve cadence the row is scored at the held fit and its
                // step joins the block (the `cadence` module).
                self.cadence_row(j, eta, teaching, weight, lam);
            } else {
                // Under the inverse and power links, once the refit has run or
                // been given up, the row's own deviance is minimised exactly
                // (the module docs), and so is a row an adaptive check's
                // installed fit gives a mean at, while the refit waits: the
                // Fisher step from that fit took a stream's `η` past 0 on rows
                // the exact step keeps above it (review 584). Every other link,
                // and these before a check or where the fit gives no mean, take
                // the Fisher step, scored at the fit re-solved at the penalty
                // the row's features set (after its prediction, which is the
                // fit before the row's update).
                let exact = !fam.link.defined_at_zero()
                    && self
                        .refit
                        .get(j)
                        .is_none_or(|r| r.done || (r.tried > 0 && self.beta_has_mean(j, x, o)));
                // Under the inverse and power links a penalty's pull toward 0
                // is a pull toward no mean (`η = 0`): their steps take the
                // penalty as a pull to the fit before, so the fit is not
                // re-solved at a moved penalty. A row that does not teach the
                // target moves no penalty of its.
                let eta = if teaching.is_some()
                    && !exact
                    && fam.link.defined_at_zero()
                    && self.rescale(j)
                {
                    dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o
                } else {
                    eta
                };
                if exact {
                    if let Some(t) = teaching {
                        // `G` built at a batch fit of the target's rows (its
                        // refit's, or an adaptive check's installed one), not at
                        // a refit given up or failed (the module docs).
                        let fitted = self.refit.get(j).is_some_and(|r| {
                            (r.done && !r.over_budget && !r.failed) || (!r.done && r.tried > 0)
                        });
                        self.prox_learn(j, weight, t, eta, mean, fitted);
                    }
                } else if let Some((t, wk)) = teaching.and_then(|t| Some((t, fam.working(eta, t)?)))
                {
                    let c = weight * wk.w;
                    let score = weight * wk.score;
                    // Under the log link the step is held to the row's own
                    // target as well (the module docs, *The target guard*).
                    let target = power_log_link(&fam).then_some(Target {
                        eta: wk.eta,
                        mu: wk.mu,
                        y: t,
                        w: weight,
                        p: log_power,
                    });
                    let second = self.second_order(j, &wk, weight, lam);
                    self.learn(j, c, score, target, second);
                }
            }
            if let Some(due) = refit_due {
                self.run_refit(j, due);
            } else if !was_waiting
                && self.is_fallback(j)
                && teaching.is_some()
                && self.refit[j].learned >= p as u32
            {
                // Deferred exact IRLS start once the pending refit buffer
                // reaches algebraic rank `k_total` (GATE-01): replaces the
                // withheld one-pass fallback as soon as a clean fit installs.
                self.try_install_start_irls(j);
            }
        }
        self.w_sum = lam * self.w_sum + weight;
        // The ridge's mean weight, from the weight each target held before
        // the row, as [`Glm::ridge_after`] read it for the row's step.
        if weight > 0.0 {
            let m = self.cfg.n_targets;
            for (j, yj) in y.iter().enumerate().take(m) {
                if yj.is_some_and(|t| fam.takes(t)) {
                    crate::own_size::learn(
                        &mut self.own_size,
                        m,
                        j,
                        lam * self.w_target[j],
                        weight,
                    );
                }
            }
        }
        crate::model::age_target_weights(
            &mut self.w_target,
            |j| y[j].is_some_and(|t| fam.takes(t)),
            lam,
            weight,
        );
        // The squares part from `w_target_d2` at the first row whose
        // weight's square is not itself: the two sums to the bit until then.
        // The floor's sums, where kept, are the same sums already.
        if !self.kish.is_on() && !self.w_target_sq.is_on() && weight != 0.0 && weight != 1.0 {
            self.w_target_sq = crate::sqsum::Squares::as_counts(&self.w_target_d2);
        }
        crate::model::age_target_weights(
            &mut self.w_target_d2,
            |j| y[j].is_some_and(|t| fam.takes(t)),
            lam * lam,
            weight,
        );
        if self.w_target_sq.is_on() {
            self.w_target_sq
                .age(|j| y[j].is_some_and(|t| fam.takes(t)), lam, weight);
        }
        if self.kish.is_on() {
            self.kish
                .age(|j| y[j].is_some_and(|t| fam.takes(t)), lam, weight);
        }
        if !self.obs_events.is_empty() {
            for (j, e) in self.obs_events.iter_mut().enumerate() {
                *e *= lam;
                if weight > 0.0
                    && let Some(t) = y[j].filter(|&t| fam.takes(t))
                {
                    *e += weight * t;
                }
            }
        }
        if !self.tweedie_pos.is_empty() {
            for (slot, &yj) in self
                .tweedie_pos
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(y.iter().take(m))
            {
                slot[0] *= lam;
                slot[1] *= lam;
                if weight > 0.0
                    && let Some(t) = yj.filter(|&t| fam.takes(t))
                {
                    slot[1] += 1.0;
                    if t > 0.0 {
                        slot[0] += 1.0;
                    }
                }
            }
        }
        if weight > 0.0 {
            self.run_cadence();
        }
        out.n_eff = n_eff;
        out.extra = emit_se.then_some(crate::Extra::Glm { se_eta });
        if now.is_some() {
            let with = self.refit_held_bytes(0);
            let cap = self.cfg.cap();
            self.held_cap().note(with, cap);
        }
    }

    /// A refit over a span of the clock learns its rows' stamps: they
    /// decide where it closes.
    fn stamp_next(&mut self, stamp: Stamp) {
        if self.cfg.refit_clock.is_some() {
            self.next = Some(stamp);
        }
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.stamp_next(stamp);
        }
    }

    /// On the row clock the solve cadence counts from a row before the
    /// first, as `max_rows_between_solves` does.
    fn stamp_next_on_rows(&mut self, stamp: Stamp) {
        if self.cfg.refit_clock.is_some() {
            self.next = Some(stamp);
        }
        if let Some(sc) = self.schedule.as_mut() {
            sc.since.stamp_next_on_rows(stamp);
        }
    }

    /// An explicit `solve_every`'s first period also solves by the
    /// weight's share ([`crate::since::FirstPeriod`]).
    fn set_first_period_by_share(&mut self, on: bool) {
        let every = self.cfg.solve_every.unwrap_or(0.0);
        if let Some(sc) = self.schedule.as_mut() {
            sc.first_period = on && crate::since::explicit_cadence(None, every);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_warned(&self) -> bool {
        self.warned
    }

    fn mark_state_warned(&mut self) {
        self.warned = true;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg
            .refit_clock
            .is_some()
            .then(|| (self.refit_held_bytes(0), self.cfg.cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        self.cfg.refit_clock.is_some().then(|| {
            self.refit_held_bytes(self.cfg.n_targets)
                .saturating_sub(self.refit_held_bytes(0))
        })
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let x_row = x;
        let (x, o) = self.cfg.split_row(x_row);
        if !o.is_finite() {
            return self.unread_prediction(d_clock);
        }
        let mut withheld = crate::Reason::None;
        let pred = (0..self.cfg.n_targets)
            .map(|j| {
                if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                    if !self.identified_at_ref(j, x, o) {
                        withheld = crate::Reason::NotIdentified;
                        f64::NAN
                    } else {
                        self.mean_of(j, x, o)
                    }
                } else {
                    f64::NAN
                }
            })
            .collect::<Vec<f64>>();
        let extra = self.se_eta_ref(x, o, &pred);
        Step {
            withheld,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.w_sum,
            extra,
        }
    }

    fn state(&self) -> State {
        State::new(ModelState::Glm(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Glm(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("glm", m.cfg.validate())?;
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                // Schema 72's loader (PLAN 635): one mean square and its
                // weight, shared by the targets, are each target's from the
                // load. Each target's penalty at the load is the one 2.1.0
                // read, and from there each takes only its own rows.
                if s.schema_version < 73 && n > 1 {
                    let nf = m.cfg.n_features;
                    if m.x_square.len() == nf && m.x_weight.len() == 1 {
                        m.x_square = m.x_square.repeat(n);
                        m.x_weight = m.x_weight.repeat(n);
                    }
                }
                // A state written before the gate estimated the Gamma's and
                // the Tweedie's dispersion: its sums start from none, and the
                // gate withholds until their count bounds the estimate.
                m.bound_z = dispersion_z(m.cfg.dispersion_confidence);
                let tracked = m.tracks_dispersion();
                if tracked && m.dispersion.is_empty() {
                    m.dispersion = vec![0.0; DISPERSION_SUMS * n];
                }
                let width = m.cfg.buffer_width();
                let shaped = m.dispersion.len() == if tracked { DISPERSION_SUMS * n } else { 0 }
                    && (m.obs_events.is_empty()
                        || (m.tracks_obs_events() && m.obs_events.len() == n))
                    && (m.tweedie_pos.is_empty()
                        || (m.tracks_tweedie_zeros() && m.tweedie_pos.len() == 2 * n))
                    && m.w_target.len() == n
                    && m.w_target_d2.len() == n
                    && m.w_target_sq.fits(n)
                    && m.kish.fits(n)
                    // One sum of the squares, never two.
                    && !(m.w_target_sq.is_on() && m.kish.is_on())
                    && crate::own_size::fits(&m.own_size, n)
                    && m.gram.len() == n
                    && m.gram.iter().all(|g| g.len() == k * (k + 1) / 2)
                    && m.beta.len() == n
                    && m.beta.iter().all(|b| b.len() == k)
                    && m.x_square.len() == n * m.cfg.n_features
                    && m.x_weight.len() == n
                    && m.x_mean.len()
                        == if m.cfg.keeps_means() {
                            n * m.cfg.n_features
                        } else {
                            0
                        }
                    && m.refit.len() == if m.cfg.refits() { n } else { 0 }
                    && m.refit.iter().all(|r| r.fits(width, &m.cfg))
                    // Only a span's buffers can be stopped at the cap.
                    && (m.over.is_none() || m.cfg.refit_clock.is_some())
                    // A level waits only with an intercept under the log or
                    // logit link (the log alone under an offset), while its
                    // target has not yet completed a refit, and the list is
                    // emptied once no target's does.
                    && (m.level.is_empty()
                        || (m.level.len() == n
                            && m.cfg.fit_intercept
                            && m.cfg.link.defined_at_zero()
                            && (!m.cfg.has_offset() || power_log_link(&m.cfg.family()))
                            && m.level.iter().any(Option::is_some)
                            && m.level.iter().enumerate().all(|(j, l)| match l {
                                None => true,
                                Some(lv) => {
                                    lv.sound(k, m.cfg.has_offset())
                                        && m.refit
                                            .get(j)
                                            .is_none_or(|r| !r.done || r.over_budget)
                                }
                            })));
                if !shaped {
                    return Err(crate::model::damaged(
                        "glm",
                        "its running sums have the wrong shape",
                    ));
                }
                // Weights and span cap (review 2026-11-23, STATE-3): every
                // weight is finite and at least 0 (a buffered row's weight may
                // decay to 0 on a long gap), and a span with buffered rows
                // stays within `max_state_bytes`.
                let non_neg = |v: f64| v.is_finite() && v >= 0.0;
                let weights_ok = non_neg(m.w_sum)
                    && non_neg(m.own)
                    && m.w_target.iter().copied().all(non_neg)
                    && m.w_target_d2.iter().copied().all(non_neg)
                    && m.x_square.iter().copied().all(non_neg)
                    && m.x_weight.iter().copied().all(non_neg)
                    && m.x_mean.iter().all(|v| v.is_finite())
                    && m.dispersion.iter().copied().all(non_neg)
                    && m.obs_events.iter().copied().all(non_neg)
                    && m.tweedie_pos.iter().copied().all(non_neg)
                    && m.tweedie_pos
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|c| c[0] <= c[1] + 1e-12 * c[1].max(1.0))
                    && match &m.schedule {
                        None => !m.cfg.scheduled(),
                        Some(sc) => m.cfg.scheduled() && sc.sound(n, k),
                    }
                    && m.refit.iter().all(|r| {
                        r.rows.chunks_exact(width).all(|row| {
                            // The weight, then the row's offset and
                            // exposure as it carried them: an exposure a
                            // stream wrote is above 0.
                            non_neg(row[m.cfg.n_features + 1])
                                && (!m.cfg.exposure || row[width - 1] > 0.0)
                        })
                    });
                if !weights_ok {
                    return Err(crate::model::damaged(
                        "glm",
                        "its saved weights hold a value no stream writes",
                    ));
                }
                if m.cfg.refit_clock.is_some() && m.refit.iter().any(|r| !r.rows.is_empty()) {
                    let bytes = m.refit_held_bytes(0);
                    let cap = m.cfg.cap();
                    if bytes > cap {
                        return Err(crate::model::damaged(
                            "glm",
                            format!("it holds {bytes} bytes, past max_state_bytes of {cap}"),
                        ));
                    }
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "glm",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }
}
