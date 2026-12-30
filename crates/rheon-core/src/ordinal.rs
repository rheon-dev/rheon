//! Ordinal regression by a cumulative-link model fitted online: the class
//! of a row among `C` ordered classes from its features, statsmodels'
//! `OrderedModel` one row at a time.
//!
//! **The model.** With thresholds `θ_1 < … < θ_{C−1}`, slopes `β`, a row's
//! features `x` and its offset `o` (0 without one), and a latent
//! distribution `F` (`link`: logistic, normal, or the minimum extreme value
//! `1 − exp(−e^u)`),
//!
//! ```text
//! η = x'β + o
//! P(y ≤ c | x) = F(θ_c − η),     θ_0 = −∞, θ_C = +∞
//! p_c = F(θ_{c+1} − η) − F(θ_c − η)                 (classes counted from 0)
//! ```
//!
//! There is no intercept: the thresholds are the levels. Each `p_c` is
//! formed in logarithms from the tail it lies in (`ordinal/link.rs`), and
//! the thresholds are stored as statsmodels stores them, the first plus the
//! logarithms of the increments, `a_1 = θ_1`, `a_j = ln(θ_j − θ_{j−1})`, so
//! no step can carry a threshold past the next.
//!
//! **The prediction** is each class's probability `p_c` and the most
//! probable class (the first on a tie), read before the row is learned
//! (out of sample by construction).
//!
//! **The recursion.** Fisher scoring one row at a time, as `glm`'s: each
//! row's expected information enters a Gram `G` at the fit that scored it,
//! in linear gap coordinates `γ = (θ_1, θ_2 − θ_1, …, θ_{C−1} − θ_{C−2}, β)`
//! (linearly related to `(θ, β)` by the unit lower-triangular prefix-sum
//! matrix `T`, in which the log-likelihood is concave for every log-concave
//! `F`, Pratt 1981), and the fit takes one Newton step a row. Storing `G`
//! and solving in `γ` isolates a narrow threshold gap `d_c → 0`'s `O(1/d_c)`
//! expected (and `O(1/d_c²)` observed) information onto the single diagonal
//! entry `(c, c)` while off-diagonal entries stay `O(1)`, keeping the
//! Jacobi-scaled information matrix well-conditioned for arbitrarily small
//! gaps. Row `t`, class `c`, weight `w`, decay `λ`:
//!
//! ```text
//! A_c = f(θ_c − η)/p_c,  B_c = f(θ_{c+1} − η)/p_c          (0 at an infinite threshold)
//! u_c = B_c − A_c                                           (evaluated cancellation-free)
//! s_γ = ∂ ln p_c / ∂γ:  s_γ[l] = u_c (l < c),  s_γ[c] = B_c (c < C−1),  ∂/∂β = −u_c x
//! I_γ = Σ_c p_c s_{γ,c} s_{γ,c}'                            the row's expected information in γ
//! G_t = λ G_{t−1} + w I_γ(φ_{t−1})
//! Δp_c = ½ (f'(θ_{c+1} − η) v_c − f'(θ_c − η) v_{c−1})     second-order bias shift (v_j capped at 1/16)
//! b_γ = Σ_c Δp_c s_{γ,c}                                    exact Bartlett/separable bias term
//! g   = w (s_γ − b_γ) + Σ_c κ_c(t) s_{γ,c}(x̄_t) − Σ_c κ'_c s_{γ,c}(x̄_t') − a_t (R m_t s_t − R m_t' s_t') ∘ β
//! Δγ = (G_t + P_t)⁻¹ g
//! ```
//!
//! Scoring each row at the uncertain pre-step fit freezes its curvature there,
//! which introduces a second-order attenuation bias toward zero; because
//! `p_c = F(u_c) − F(u_{c−1})` is separable across cuts, all cross derivatives
//! vanish and the exact correction `b_γ` needs only the pre-row cut variances
//! `v_j = Var(θ̂_j − η̂)` (recovered from `H_t`'s Cholesky factor by symmetric
//! Woodbury in the gap-cut basis `u~ = (u_0, d_1, …, d_{q−1})` so narrow gaps
//! keep full precision, with `v_j` capped by a shared scalar at `1/16` and gap
//! differences guarded against stale `G` via PSD diagonal congruence). At two
//! classes with the logit link, `b_γ` equals `glm`'s binomial second-order term
//! identically.
//!
//! `κ`, `a`, `P_t` and the rest the prior's (below) as the row leaves it,
//! and `κ'_c = max((1 − ρ) R m_t'/C − m_c, 0)` the last step's top-up as
//! the decay has left it, `ρ = 1 − Π λ` the decay since that step (`m_c`
//! the class's weight before the row): the past rows' score, zero at the
//! last step's fit, decays with them, and the prior's part of the gradient
//! is only its own move, so the step's gradient is the decayed objective's
//! own. `Δγ` is
//! solved in linear gap coordinates, and each increment `g = θ_j − θ_{j−1}`,
//! asked to move by `δ = Δγ_j`, opens by `δ` itself and closes by the factor
//! `e^(δ/g)`, a barrier a gap that would close shrinks against rather than
//! crosses (C¹ at `δ = 0`). The barrier on the opening side too, `g
//! e^(δ/g)`, grew a gap of 0.01 asked to open by 0.5 to `0.01 e^50`: under
//! a half-life of 10 rows, or after a clock gap of 10 half-lives, the
//! thresholds went to `inf` and never returned. Without decay the fit tends
//! to the penalized maximum likelihood fit of rows the model can produce
//! (a row it gives a probability near 0 is taken once, at the exact step
//! below, and never scored again, where the batch fit rescores it at every
//! pass); under a half-life it follows the maximum likelihood fit of the rows
//! at their decayed weights, the prior faded from it (below). It is one
//! pass, so at a short half-life it is near that maximum and not at it: at 4
//! classes and 10 features an excess log loss of 0.31 nats against the batch
//! fit's 0.23 at a half-life of 5 rows, and 0.091 against 0.098 at 20.
//!
//! **The exact row step.** A row's score grows without bound as its class
//! lies further in a tail under the probit and the cloglog -- the probit's
//! Mills ratio as `|u|`, the cloglog's top class as `e^(θ − η)`, where its
//! expected information is all but 0 -- so the Fisher step can overshoot
//! without bound: one cloglog row 3 standard deviations down the linear
//! index, in the top class, sent a threshold to 51,927, and at 3.5 to
//! `inf`. The prior's pseudo-rows (below) are scored the same way, at the
//! mean row, and after a clock gap that forgets the rows their gradient
//! re-enters nearly whole against almost no information: a cloglog fit
//! whose mean row gave the top classes `2·10⁻⁷` and `8·10⁻²²` took a Fisher
//! step to slopes of `(−37, 21, −30)` and three equal thresholds, and was
//! served broken for the rest of the stream (2 streams in 6 from a gap of
//! 10 half-lives). So, as `glm`'s exact step under the log link, every row
//! takes the step along the Fisher direction `Δ` scaled by the `t` in `(0,
//! 1]` that maximizes what the step knows exactly, the row's own
//! log-likelihood and the top-up's pseudo-rows, beside the quadratic that
//! stands for the rest of `H` (the past rows, the rest of the prior's
//! pseudo-rows and its ridge),
//!
//! ```text
//! ψ(t) = w ln p_y(φ + tΔ) + Σ_c κ_c ln p_c(x̄; φ + tΔ)
//!        + t (g − w s_y − Σ_c κ_c s_c(x̄))'Δ − ½ t² Δ'(H − w I − Σ_c κ_c O_c)Δ
//! ```
//!
//! concave in `t` (each `ln p_c` is in `(θ, η)`), with `ψ'(0) = g'Δ > 0`
//! and `ψ''(0) = −Δ'HΔ`: `t = 1`, the Fisher step to
//! the bit, wherever `ψ'(1) ≥ 0`, and otherwise the root of `ψ'`
//! (`ordinal/fit.rs`'s `exact_scale`). It is the batch fit's halving rule
//! in one dimension: no step lowers the part of the objective it can
//! evaluate. `ψ'` reads `−∞` where the thresholds at `φ + tΔ` are not
//! strictly increasing, so the root lies before a gap would close and a
//! gap shrinks by at most `e⁻¹` a row: a class present but rare holds no
//! pseudo-row and only a quadratic in `G`, and a step taken whole past its
//! gap's 0 closed it in the doubles (cloglog, a half-life of 50 rows, upper
//! classes of 1.8% and 1.0%: every stream of six), after which no step was
//! finite. In linear gap coordinates `γ`, even if a rare class's gap shrinks
//! to `10⁻¹³` its information sits cleanly on its own diagonal entry and
//! Cholesky stays well-conditioned with zero failed steps.
//!
//! **The prior** keeps every fit's likelihood bounded and its maximum
//! unique, whatever the rows, and fades from a fit whose rows place it. It
//! has two parts, `R = ridge` rows of the weights' own size `m`
//! ([`crate::own_size`]) each:
//!
//! ```text
//! π(φ) = Σ_c κ_c ln p_c(x̄, ō) − a Σ_i R m s_i β_i²/2,     κ_c = max(R m/C − m_c, 0)
//! ```
//!
//! *The pseudo-rows are a floor on each class's own weight*: class `c` gets
//! `κ_c` pseudo-rows at the learned rows' mean features and offset, `m_c`
//! its decayed learned weight. A class no row has taken gets `R/C` of a
//! row, its share the pseudo-rows' rather than a threshold at infinity; a
//! class holding `R/C` of a row of its own gets none, so a fit whose
//! classes are all present is the decayed likelihood's alone; a class
//! going quiet slides from one to the other continuously. It is the
//! additive smoothing of the class counts in the form `max(count, floor)`
//! rather than `count + floor`.
//!
//! *The ridge ages with the rows, as `glm`'s penalty does*: `R m s_i
//! β_i²/2` on each slope, `s_i` its feature's spread about its mean
//! (decayed as the rows are; `10⁻⁶` of its mean square at least, so a
//! feature constant over the rows is held, and 1 for one that is 0 on
//! every row), whole at every batch fit (`a = 1`), then `a ← λ a` on each
//! row that ages the fit once the start has committed. It holds the slopes
//! while the rows cannot (a separable start) and fades as a row at the
//! stream's start does; without decay it never fades, a share `R/n`.
//!
//! *The solve's matrix keeps the prior whole*, as `glm`'s does:
//!
//! ```text
//! P = Σ_c κ_c O_c(x̄) + (R m − Σ_c κ_c) I_0(x̄) + diag(R m s_i)
//! O_c = α j_a j_a' + β j_b j_b' + A B (j_b − j_a)(j_b − j_a)'
//! ```
//!
//! `O_c = −∇² ln p_c` the top-up's own curvature (`α = A(A − B + r(a))`,
//! `β = B(B − A − r(b))`, `a`, `b` the class's lower and upper cut values
//! `θ − η̄` with gradients `j_a`, `j_b`, and `r = f'/f`, positive
//! semi-definite for a log-concave `f`), and `I_0(x̄)` the expected
//! information at the prior's own uniform `1/C` class shares
//! (`θ_j = F⁻¹((j + 1)/C)`, `f_j = f(θ_j)`). What fades is the gradient,
//! which decides where the fit goes; the matrix decides how far one row
//! moves it and what the gate reads, and with `I_0(x̄)` and the ridge in it
//! stays strictly positive definite even when the fit is extreme at the
//! mean row (where `I(x̄)` evaluated at the fit vanishes). Read by the
//! expected information instead, a pseudo-row of an empty class carries
//! almost none of its own curvature (`p_c` near 0), and without decay the
//! class's gap closed decades under the objective's optimum (`10⁻⁶` at the
//! mean row against `10⁻⁴` after 3,000 rows); by `O_c` it stays within a
//! decade.
//!
//! Under a half-life a fixed prior never becomes small, the rows' weight
//! being bounded at `1/(1 − λ)`, and either part alone held the fit off
//! the decayed likelihood's maximum: by 0.25 to 3.1 standard errors at
//! half-lives of 20 to 300 rows, the slopes at 0.48 to 0.98 of it, most
//! under the cloglog, whose pseudo-row in a class the fit holds near
//! impossible at the mean row is a mislabelled row of unbounded score.
//! With both parts fading the objective's optimum is the decayed
//! likelihood's own. The prior sits at the rows' mean, not at 0, so its
//! pull is free of the features' level.
//!
//! **The start** (statsmodels' batch fit on the first rows, then the
//! recursion from it). The recursion from no fit runs away: a class far
//! from the fit scores the next row at a large `|η|` and sticks. So the
//! first learned rows are kept and fitted to convergence by the batch fit
//! below, the way `glm`'s adaptive refit fits its own: tried at `max(2m,
//! 16)` learned rows (`m = C − 1 + k`), then at each doubling, and where the
//! buffer fills the room `max_state_bytes` gives it (`refit_rule`'s module
//! docs). A try at a doubling installs its converged fit and the rows'
//! information at it, so the rows to the next try are the recursion's from
//! it, and commits -- the buffer freed, the one pass on its own from then
//! -- where the data determine the fit, read from its information `H = G +
//! P`:
//!
//! - every row's leverage `h_i = v_i Σ_c p_c s_c'H⁻¹s_c` at most 1/16, and
//!   the rows 16 a degree of freedom (or the bulk's rule: at most one row
//!   in 20 above 1/32), `refit_rule`'s `Leverage::settled`, and the prior
//!   holding at most 1/16 of any coordinate the rows touch, `max_e
//!   [H⁻¹P_o]_ee ≤ 1/16`, so that a slope the rows cannot tell from the
//!   others (a feature constant or collinear over them) holds the start.
//!   Here `H = G + P_o` and `P_o = Σ_c κ_c O_c + diag(R m s_i)`, the prior's
//!   part of the objective the batch fit maximized: the pseudo-rows above
//!   the top-up are the solve's damping, in no objective, and the replay
//!   reads its standard errors from the same `H`;
//! - every threshold's level placed to a quarter of a standard error, the
//!   level rule below at `1/4`. A leverage is an expectation over the
//!   classes, so a class the rows rarely take leaves every leverage small
//!   while one more row in it would move its threshold by a standard error;
//! - and the recursion run since the last try within a quarter of a
//!   standard error of the try's batch fit (the replay,
//!   `refit_rule::replay`, at the weights' own size `Σv²/Σv`), so the first
//!   try never commits. The ridge is whole in the start's recursion, as in
//!   its batch fits: the last step's ridge enters the gradient at the
//!   decay since it, as the rows' gradient that balanced it has decayed and
//!   the ridge has not, so the replay does not read a fading ridge as a
//!   disagreement (it did, and a start of strong slopes under a half-life
//!   of 600 rows ran to its room and said, falsely, that the fits differ);
//!   it ages from the commit;
//! - or, in place of all three, the decay's plateau: the rows of the last
//!   try faded to 7.5% of their weight, the fade spread over the rows since
//!   (`refit_rule::plateaued`). More rows then add nothing: under a
//!   half-life the rows' Kish count stops near `2h/ln 2`, and where that is
//!   under what the level rule asks the start would otherwise wait for the
//!   room, a byte cap acting as a count of rows (half-lives of 10 to 30
//!   rows waited 5,461 rows, then served the fit they had withheld).
//!
//! No count of rows enters any rule.
//!
//! **The slide.** A buffer that fills its room with its replay not passed
//! at the last doubling is not committed whatever its rows say: its oldest
//! quarter of the room (`refit_rule::slide_block`, more where the frozen
//! sums would leave the buffer past it) is frozen at the try's fit `b_z`,
//! each row's information `v I` and score `v s` there summed into
//!
//! ```text
//! G_f = Σ v I_γ,    h_f = Σ (v I_γ γ_z + v s_γ)    in γ = (θ_1, d_2, …, d_{C−1}, β)
//! ```
//!
//! and freed; every later batch fit maximizes the rows held beside the
//! quadratic `h_f'γ − ½ γ'G_f γ` that stands for the frozen ones (decayed
//! as their weights are), starting from the recursion's fit. The
//! log-likelihood is concave in `(θ, β)` for all three links, so the
//! quadratic stands for the rows it replaces near the fit, as under
//! `glm`'s log and logit links. While the buffer slides a try at a
//! doubling commits on its replay alone, or at the plateau (the leverages
//! were read before the room filled), and installs `G = G_f + Σ v I` over
//! the rows held; the room's tries between doublings commit where the last
//! doubling's replay passed, and otherwise slide again. Committing at the
//! room instead left a fit of 30 features 0.28 standard errors from the
//! batch fit at 5,000 rows and one of 100 features 1.85, where a room
//! large enough for the rules left 0.05 and 0.33. The room is reached at
//! most once a stream with the replay not passed, said once by the bank
//! and counted in `summary()`'s `refit_at_room`. The frozen sums cost
//! `8 (m(m+1)/2 + m)` bytes beside the rows held, within the room, and a
//! buffer can slide for the stream's life on a stream whose batch fit
//! never settles, within the room and `max_total_bytes` both. A try at the
//! room whose batch fit did not converge commits that fit, said and
//! counted in `solve_failures`, as `glm`'s does; one whose fit is not
//! finite commits the recursion's where one is installed, and otherwise
//! forgets the oldest rows as a slide frees them, so the buffer never
//! passes its room.
//!
//! **Serving** is split from the commit, and is read at each row. The
//! probabilities and the class open and shut together: a row is served
//! where a batch fit has been installed and what its probabilities are
//! expected to cost is within `max_se² / 8` nats (`max_se` 1 by default,
//! `glm`'s); it is withheld as `not_identified` otherwise, and still
//! learned. The coefficients have a stricter test of their own. The
//! leverage rules, the prior's share, the replay and the plateau are rules
//! for the commit, about the one pass and the buffer, and do not decide what
//! is served: as serving rules they withheld a fit of 6 parameters until 256
//! to 1,024 rows that `glm` serves from row 8, at a log loss no better than
//! the one they withheld, and the plateau served 63 parameters on 29 rows of
//! weight for the stream's life, at three to ten times the class shares' log
//! loss.
//!
//! *The cut values.* Each `θ_j − η` at the row has the gradient `a_j =
//! (1_{0..=j}, 0, −x)` in linear gap coordinates `γ` (matching `(e_j, −x)` in
//! `(θ, β)`), and their covariance is read as `glm` reads its linear
//! predictor's variance, from the fit's information `H = G + P` at the fit,
//!
//! ```text
//! V_ij = u (r a_i'b_j + (1 − r) b_i'P b_j),    b_j = H⁻¹a_j
//! r = d/W,  u = Σw²/d,                          d = Σ λ^(2 age) w
//! ```
//!
//! the penalized fit's error averaged over the prior the penalty states:
//! under decay the scores' covariance is `r G` (`glm`'s `ρ`) and the prior
//! adds its squared bias whole, at the weights over their own size `u`, so
//! no factor on every weight moves it (`u = r = 1` without decay at weights
//! of 1). `H` is read as the last step formed it, `P` at the fit before that
//! step (as `glm`'s gate reads its last step's factor), so the gate costs
//! `C` triangular solves a read, under decay `C − 1` more, and no factor of
//! its own; a read whose state has moved since (a row that aged it without a
//! step, a state loaded from a file) forms the same matrix from the state,
//! to the bit. Factored at every read, it doubled a row's cost.
//!
//! *Their cost to the row.* The gradient of `ln p_c` over the cut values is
//! `g_c = B_c e_c − A_c e_{c−1}` (`A_c = f(θ_{c−1} − η)/p_c`, `B_c = f(θ_c −
//! η)/p_c`, a missing end's 0), so each pair's log-odds has the variance
//! `s_ab² = (g_a − g_b)'V(g_a − g_b)`. With `π_c = max(w_c, R m/C) / Σ_c
//! max(w_c, R m/C)` the class's share of the learned weight, the prior's own
//! row under each, and over the pairs of classes
//!
//! ```text
//! m = p_a + p_b,   ℓ = |ln p_a − ln p_b|,   t = max(ℓ − s_ab, 0)
//! r = m² e^−t/(1 + e^−t)²,   c = max(p_a p_b, min(π_a, π_b) m)
//! E_row   = ½ Σ_{a<b} (min(r, c) v_ab + r (s_ab² − v_ab))
//! E_share = ½ Σ_{a<b} π_a π_b s̃_ab²
//! ```
//!
//! `E_row` is the row's expected excess log loss, each pair weighed one
//! standard error nearer to even odds, where the fitted probabilities of a
//! thin fit are overconfident. `v_ab` is the part of `s_ab²` the thresholds
//! have were the slopes known, `V` read from `H`'s and `P`'s threshold
//! blocks alone: the classes' counts place that part, so it is weighed at
//! most at the classes' share, and the shared slope's part never is
//! (`class_risk.rs`). The thresholds come first in `H`, so its factor and
//! its solves hold that block's already; it is read where a share can cap a
//! pair (`p_a + p_b > 4 min(π_a, π_b)`). [`ClassSeGate::Probability`] holds it alone to `max_se²
//! / 8`, and [`ClassSeGate::Link`], the default, `E_share` too, so a row
//! the features place sharply is withheld while its log-odds are unsure. A
//! row that departs from a feature of no spread over the learned rows is
//! withheld, as `glm`'s is: that slope's ridge `R m s_i` has no scale.
//!
//! *The link's scale.* `s̃_ab²` is `s_ab²` under the logit. Through the
//! cumulative log-odds `A_c = h_{c−1} F_{c−1}S_{c−1}/p_c` and `B_c = h_c
//! F_cS_c/p_c` with `h = f/(F S)`, where `F S/p` is bounded and `h` carries
//! the link: 1 under the logit, near `|u|` in the probit's tails and near
//! `e^u` in the cloglog's upper one. `E_row`'s weights bound `h²`; the
//! shares do not, and read at the row they shut the soundest rows, where the
//! lowest class is all but certain, and kept the worst. So `s̃²` reads each
//! `h_j` at the stream's cumulative share `P_j = π_0 + … + π_j`, `k_j =
//! f(F⁻¹(P_j))/(P_j(1 − P_j))`, `1 − P_j` summed from the classes above, so
//! that a class no row has taken leaves it above 0:
//! [`ClassSeGate::Link`] holds the error on the link's scale. A class deep
//! in a tail then has log-odds less sure than the gate reads, by `h/k`:
//! under the cloglog, at a cut value's standard error of 0.03, a class at
//! `10⁻¹⁶` is known to a factor of 3.
//!
//! Holding each cut value and each class's share to `max_se` instead
//! withheld every row while one class was rare or had stopped coming, though
//! the rows' probabilities were sound: at 4 classes, the top one 0.1% of the
//! rows, and a half-life of 100 rows it served 2.6% of rows, where this
//! serves all of them at an excess log loss of 0.007. And the loss adds over
//! the classes where a cut's own error does not, so at 8 classes, 10
//! features and a half-life of 20 rows it served rows averaging 0.131 nats.
//!
//! *What it does not see* is a change of regime: a class's first rows after
//! the fit has settled without it, or a signal that dies. A class listed
//! that no row has taken is served at the share the prior gives it. Where
//! the start commits with such a class the bank says once which, and that a
//! label that never takes it should not list it.
//!
//! *The coefficients* are reported ([`Ordinal::reports`]) where a batch fit
//! is installed and the learned rows place every class's share and every
//! threshold's level: with `w_c` the weight of class `c`, `w_j` that of the
//! classes at or below threshold `j`, `W` all of it and `Σw²` the weights'
//! squares, the effective counts `m = w W/Σw²` and `M = W²/Σw²` give each
//! binomial, every class's own and every threshold's cumulative one, `glm`'s
//! binomial level rule
//!
//! ```text
//! 1/(m − ½) + 1/(M − m − ½) ≤ max_se²,       m, M − m > ½
//! ```
//!
//! (the exact, trigamma, variance of the log-odds of the share), which no
//! single row on one side meets. For the first and last class the two forms
//! are one; for a middle class neither implies the other. A class listed
//! that no row takes is not identified wherever it lies, its share the
//! prior's alone (a gap `a_c` with no row in the class has its maximum at
//! `−∞`, the log-odds of a binomial with no event), so its thresholds are
//! withheld for as long as none does.
//!
//! **The batch fit**: Newton's method in linear gap coordinates `γ` on the
//! penalized log-likelihood `Σ_i v_i ln p_{y_i} + π`, its Hessian the rows'
//! observed curvature `Σ_i v_i Tᵀ O_{y_i} T + G_f` plus `P_o`, the objective's
//! own curvature (each `ln p_c` is concave in `(θ, η)`, so `H_obs` is positive
//! semi-definite; if an extreme gap makes `H_obs` fail Cholesky's pivot floor
//! or overflow `A B`, the pass falls back to expected Fisher information
//! `H_F`),
//! each step mapped as above and halved until the objective does not fall,
//! from the last try's fit, or at the first try from `β = 0` and the
//! thresholds at the classes' cumulative shares,
//! `θ_c = F⁻¹(N_{≤c}/N) + ō`, each class's weight floored at its `R m/C`
//! pseudo-rows. Its top-up is the rows' (a class holding `R m/C` of a row
//! has none) and its ridge whole. It stops at
//! a Newton decrement `g'H⁻¹g` below `10⁻²⁰` of the rows' weight, or where
//! its step no longer moves it, or no halving of it holds, at a decrement
//! below `10⁻¹⁰` of it (converged), or after 100 passes (not converged,
//! counted in `solve_failures`, and tried again at the next doubling).
//! From about `10⁻¹⁵` a step raises the objective by `g'H⁻¹g/2`, under
//! the rounding of the objective's sum over the rows, so from `10⁻¹⁰`, five
//! decades above, a step is
//! judged by the objective's slope along it instead, which the gradient
//! resolves to `10⁻³²` of the weight: it does not fall where `ℓ'(0) +
//! ℓ'(t) > 0`, the trapezoid of the slope, exact for the quadratic the
//! objective is that near its optimum. Using the observed curvature gives
//! quadratic convergence (hard cloglog fits that contracted linearly at
//! 0.74–0.80 a pass under Fisher scoring now converge in under 10 passes).
//! After the loop, `Fitted.gram` is filled with the rows' expected Fisher
//! information `Σ_i v_i I + G_f` at the fit it stopped at, which the
//! recursion and the commit rules read.
//!
//! **Far from 0.** `G` holds a feature's products as given, and the part of
//! them that places its slope is what is left once the thresholds are taken
//! out: a share `1/(1 + r²)` of the diagonal at `r` spreads from 0, less than
//! its rounding past some 1e7. So the model reads every feature about a
//! reference `ρ` near its rows, `x − ρ` wherever `x` stands above, 0 at
//! first. The thresholds make that a change of coordinates and no change of
//! the fit: `θ_c − β'x = (θ_c − β'ρ) − β'(x − ρ)`, and the prior reads the
//! mean row and the spreads, which move with it. A reference moves to its
//! feature's mean where the learned mean `m` about it and the spread `s` have
//! `m² > 256 s`, 16 spreads ([`crate::reference`]), read before each try of
//! the start and after each row a fit learns. What the state holds about the
//! old one is carried by `δ = fl(ρ + m) − ρ`, the change the rounded
//! reference made: with `S` the identity and `δ_i` times `θ_1` in the row of
//! slope `i`,
//!
//! ```text
//! G ← S G S',    h_f ← S h_f,    G_f ← S G_f S',    θ_1 ← θ_1 − β'δ,    m ← m − δ
//! ```
//!
//! and the gaps and slopes stay. A move loses at most `log2(257)` bits and
//! leaves `m = 0`, so moves do not chain. A feature of one value is a column
//! of zeros from the start's first try. A stream on which the test never
//! passes holds no reference and its numbers are as they were without one.
//! The buffer keeps its rows as they came; a try reads a copy about the
//! references. The thresholds are reported at the features' own 0, `θ_c +
//! β'ρ`: at a level of `L` spreads they carry `L` times a slope's error and
//! the rounding of a number `L` long, which no prediction reads. A state
//! saved before references were held has its sums about 0 and goes on from
//! them, moved at its next learned row. At `r` spreads the move leaves
//! `1/(1 + r²)` of a slope's diagonal, and the rounding of `n` rows' sums is
//! some `sqrt(n) ε` of it ([`reference::rounding`]): past `r² = 1/(sqrt(n)
//! ε)`, 5.6e6 spreads at 20,000 rows and 2.1e6 at a million, what is left
//! holds no digit, and can be no information matrix at all. Such a feature's
//! information is stated again from the moments, which kept theirs: `s_i`
//! times the first threshold's, and 0 beside a feature whose product with it
//! is within the rounding too. The slope stays where it was, held as firmly
//! as its rows held it, and moves as new rows outweigh them. The same is
//! done, the farthest feature first, while `G + P` has no factor though it
//! had one before the move. Where it had none before, no step was being
//! taken, and the information of a feature past the rounding is set to 0
//! instead: new rows place the slope.
//!
//! **Decay** is `glm`'s: `G`, the weights, the classes' weights (their
//! squares' sum and `d` by `λ²`), the buffered rows' weights, a slide's
//! frozen sums and, once the start has committed, the ridge's age `a` age
//! by `λ` on every row; the top-up follows the class weights.
//!
//! **A history of less than one row.** On a row that teaches the fit,
//! after its prediction and before its decay, where the start has tried a
//! fit (committed, or pending past its first try, so a fit can be served)
//! and the learned rows, aged by the row's decay, weigh less than one of
//! their own and less than the row itself (`λ W < m` and `λ W < w`,
//! `refit_rule::forgotten`), the fit starts
//! again as a new stream starts: its parameters, `G`, the weights and class
//! weights, the moments, the top-up (all of it, every class empty), the
//! ridge's age 1 and the start armed. The row's prediction is the held
//! fit's, made before its class was known. A fit of less than one row is
//! a fit of nothing: a strong cloglog carried across a gap of 20
//! half-lives ran its slopes to `10¹⁴` on one stream in six, under either
//! form of the prior. It counts no rows and no gap: a long gap and a
//! stretch of null labels are one condition. The second clause is what
//! the failure turns on, a row's share `w/(λW + w)` of the moments near 1
//! (every stream's second row has `λW ≥ w`); with it no unit of the
//! weights can make a history of many rows read as none, as `m` read at 1
//! beside weights of `10⁻⁴` would. A pending start reads the line from its
//! first try on, when a fit can be served: before it, the start's buffer is
//! what guards the first rows, and from it no restart can repeat until the
//! next first try, `max(2m, 16)` rows on. The start is a model's own, so a
//! restart always arms it again; the room's latch stays, the room counted
//! and said once in the stream's life. A pending start whose buffer its
//! decay has emptied (a gap past about 1,000 half-lives) starts again so.
//!
//! **A fit no row can move** starts again the same way, counted as a
//! failed solve: one that gives a listed class no probability at the
//! prior's own mean row, in the doubles (its thresholds not strictly
//! increasing, or a class unscored at `x̄`), read from the state on each
//! row that teaches an installed fit. Under the cloglog `ln p` of an upper
//! class is `−e^u`, not finite past `u = 709`; a fit out there scores no
//! contrary row, and a row whose class is unscored is skipped, so no row
//! moves it. It is reached where a few rows of weight throw the fit far
//! (half-lives of 3 and 5 rows: 8,219 failed steps of 12,000 on one
//! stream). A far row on a healthy fit does not trip it, the mean row being
//! scored still.
//!
//! **Rows that teach nothing.** A row of weight 0, a null label or a class
//! outside the declared ones is predicted and learns nothing; it ages the
//! state by its clock step, which at the bank a row of weight 0 does not
//! take (hard rule 9). A row observed in a class whose probability is 0 in
//! the doubles (a fit far past it) cannot be scored: it moves no fit, and
//! enters only the weights and the prior's means.
//!
//! **The state**: `G` packed, `m(m + 1)/2` numbers, the parameters and
//! the fit the gate reads its information at, `2m`, the features' and the
//! offset's means and the features' spreads `2k + 1`, their references where
//! one is held, `k` more, the class weights
//! `C`, their squares' sum and `d`, the ridge's age, and a few weights:
//! `8(m(m + 1)/2 + 2m + 2k + C + 4) + ~100` bytes, and `8k` with references. Until the start commits,
//! its buffer: `k + 3` numbers a row (`k + 4` with an offset) and, once it
//! slides, the frozen sums `m(m + 3)/2`, together within the room
//! `max_state_bytes` gives it, 256 KiB a group by default, as `glm`'s refit
//! buffer. Bounded by the model's shape and the cap, never by the stream's
//! length. There is no
//! window: its sums would be each row's information at the fit that
//! scored it, so a window needs its rows refit on every row.
//!
//! **Math library.** The platform's `exp`, `ln`, `ln_1p` and `exp_m1`; the
//! probit's `Φ` is `crate::special`'s, a special function with no platform
//! counterpart (`ordinal/link.rs`). The batch fit's steps near its
//! optimum, a comparison at the rounding that decided a discrete outcome,
//! are judged by the gradient rather than the objective's last bits (*The
//! batch fit*). Its stop at `10⁻²⁰` is still a comparison of a value that
//! carries about `10⁻⁵` of relative noise between platforms: a fit within
//! that of the line (about `4·10⁻⁶` of fits) can stop a pass apart, about
//! `10⁻¹⁰` relative in its numbers.

use serde::{Deserialize, Serialize};

use crate::class_risk::{Class, ClassRisk, Variance, may_cap, shares_into};
use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};
use crate::reference::{self, Columns, Move, Own, Reference};
use crate::refit_rule;
use crate::{ClassSeGate, Decay, RefitStatus};

#[cfg(test)]
mod end_share_tests;
#[cfg(test)]
mod far_tests;
mod fit;
#[cfg(test)]
mod gate_tests;
mod link;
mod pairs;

pub(crate) use fit::probit_observed_mid;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod prior_tests;
#[cfg(test)]
mod probe_tests;
#[cfg(test)]
mod recheck_tests;
#[cfg(test)]
mod review_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod undone_tests;

pub use link::OrdinalLink;

use fit::{Cats, Prior, Problem, at};

const KIND: &str = "ordinal";

/// The default `ridge`: one pseudo-row.
pub const DEFAULT_ORDINAL_RIDGE: f64 = 1.0;

/// A feature's spread is read as at least this share of its mean square,
/// which a feature about its reference passes (the module docs, *Far from
/// 0*).
const SPREAD_FLOOR: f64 = 1e-6;

/// The settings of an [`Ordinal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrdinalCfg {
    pub n_features: usize,
    /// The ordered classes the label takes, as indices `0..n_classes`
    /// (`>= 2`), lowest first.
    pub n_classes: usize,
    pub link: OrdinalLink,
    pub decay: Decay,
    /// `R`, the prior's pseudo-rows (the module docs): above 0.
    pub ridge: f64,
    pub min_weight: f64,
    /// Each row carries an offset after its features, added to `η`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub offset: bool,
    /// The bytes the start's buffer may hold, 8 a number: `None` is 256
    /// KiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// The gate's limit (the module docs, *Serving*): a row is served
    /// where its expected excess log loss is at most `max_se² / 8`, what
    /// two classes at even odds have at a log-odds' standard error of
    /// `max_se`. Above 0, `inf` no limit; [`DEFAULT_ORDINAL_MAX_SE`] by
    /// default, absent from the file at it.
    #[serde(
        default = "default_ordinal_max_se",
        skip_serializing_if = "is_default_ordinal_max_se",
        with = "crate::humanfloat::f64_or_tag"
    )]
    pub max_se: f64,
    /// What the gate holds to that limit; absent from the file at its
    /// default.
    #[serde(default, skip_serializing_if = "ClassSeGate::is_default")]
    pub se_gate: ClassSeGate,
}

/// The default `max_se`: `glm`'s.
pub const DEFAULT_ORDINAL_MAX_SE: f64 = crate::glm::DEFAULT_GLM_MAX_SE;

fn default_ordinal_max_se() -> f64 {
    DEFAULT_ORDINAL_MAX_SE
}

fn is_default_ordinal_max_se(c: &f64) -> bool {
    c.to_bits() == DEFAULT_ORDINAL_MAX_SE.to_bits()
}

impl Default for OrdinalCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_classes: 3,
            link: OrdinalLink::Logit,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: DEFAULT_ORDINAL_RIDGE,
            min_weight: 0.0,
            offset: false,
            max_state_bytes: None,
            max_se: DEFAULT_ORDINAL_MAX_SE,
            se_gate: ClassSeGate::Link,
        }
    }
}

impl OrdinalCfg {
    /// The thresholds, `C − 1`.
    pub fn n_thresholds(&self) -> usize {
        self.n_classes.saturating_sub(1)
    }

    /// The fit's coordinates, `m = C − 1 + k`.
    pub fn n_params(&self) -> usize {
        self.n_thresholds() + self.n_features
    }

    /// The numbers a buffered row keeps: its features, its offset, its
    /// class, its weight and the decay product at its arrival.
    pub fn buffer_width(&self) -> usize {
        self.n_features + 3 + usize::from(self.offset)
    }

    /// The cap the state is held to.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// The rows the start's buffer has room for: the cap over a row's
    /// bytes, 8 a number, as `glm`'s refit counts its buffer.
    pub fn room_rows(&self) -> u32 {
        u32::try_from(self.cap() / (8 * self.buffer_width() as u64)).unwrap_or(u32::MAX)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_classes < 2 {
            return Err(format!(
                "{KIND}: it needs at least 2 classes, but it has {}. List every class the \
                 label column holds, lowest first.",
                self.n_classes
            ));
        }
        if self.n_features == 0 {
            return Err(format!(
                "{KIND}: it needs at least one feature, since the thresholds alone model \
                 only the classes' shares. Name a feature column."
            ));
        }
        if !(self.ridge > 0.0 && self.ridge.is_finite()) {
            return Err(format!(
                "{KIND}: ridge must be a finite number above 0, but it is {}. It is the \
                 prior's pseudo-rows, which keep every fit's likelihood bounded. Give one \
                 above 0, or leave ridge out for its default of {DEFAULT_ORDINAL_RIDGE}.",
                self.ridge
            ));
        }
        if self.max_se.is_nan() || self.max_se <= 0.0 {
            return Err(format!(
                "{KIND}: max_se must be above 0, but it is {}. Set it to the largest standard \
                 error of a log-odds, at even odds between two classes, at which a row is served, \
                 such as the default {DEFAULT_ORDINAL_MAX_SE}, or to inf for no limit.",
                self.max_se
            ));
        }
        crate::model::check_min_weight(KIND, self.min_weight)?;
        self.decay.check().map_err(|e| format!("{KIND}: {e}"))?;
        // The first try's rows, and beside them the sums a slide keeps.
        let m = self.n_params();
        let wd = self.buffer_width();
        let first = refit_rule::first_check(m, u32::MAX);
        let frozen = refit_rule::frozen_rows(1, m * (m + 3) / 2, wd);
        if self.room_rows() < first.saturating_add(frozen) {
            // The sums are kept in whole rows of the buffer's width.
            let need = 8 * wd as u64 * (u64::from(first) + u64::from(frozen));
            return Err(format!(
                "{KIND}: its start needs room for {first} rows of {wd} numbers and the {} \
                 numbers that stand for the rows it frees, the room of {frozen} rows more, \
                 {need} bytes, past {}. Use fewer features or classes, or {}.",
                m * (m + 3) / 2,
                crate::cap_words::cap_of(self.cap()),
                crate::cap_words::raise_at_least_clause(need)
            ));
        }
        Ok(())
    }
}

/// The start's buffer and where it stands (the module docs, *The start*).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Start {
    /// The buffered rows, each [`OrdinalCfg::buffer_width`] numbers.
    rows: Vec<f64>,
    /// The product of every row's decay since the buffer began: a row's
    /// weight now is its weight times this over the product at its arrival.
    decay: f64,
    /// The rows the start has learned, those frozen out by the slide with
    /// them: its tries come at their doublings.
    learned: u32,
    /// The learned rows at the last try at a doubling, 0 before any.
    tried: u32,
    /// [`Self::decay`] at the last try.
    decay_tried: f64,
    /// [`Self::decay`] at the arrival of the row midway from the last try
    /// to the next ([`refit_rule::midway`]): the plateau's `kept_mid`.
    decay_mid: f64,
    /// A try installed its fit: the recursion runs from it.
    installed: bool,
    /// The last try at a doubling read its replay passed, or the plateau:
    /// a try at the room between doublings commits on it.
    replayed: bool,
    /// The start committed; the buffer is freed.
    done: bool,
    /// The passes of the last batch fit.
    passes: u32,
    /// The buffer reached its room with its replay not passed (said once
    /// by the bank).
    at_room: bool,
    /// The rows frozen out of the buffer by the slide.
    #[serde(default)]
    frozen: u32,
    /// The frozen rows' information `G_f`, packed lower in linear gap
    /// coordinates `γ = (θ_0, d_1, …, d_{q−1}, β)`; empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_gram: Vec<f64>,
    /// The frozen rows' `h_f = Σ (v I_γ γ_z + v s_γ)` at the fits `γ_z` they
    /// were frozen at; empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_score: Vec<f64>,
}

impl Start {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            decay: 1.0,
            learned: 0,
            tried: 0,
            decay_tried: 1.0,
            decay_mid: 1.0,
            installed: false,
            replayed: false,
            done: false,
            passes: 0,
            at_room: false,
            frozen: 0,
            frozen_gram: Vec::new(),
            frozen_score: Vec::new(),
        }
    }

    /// Free the buffer and the frozen sums: the start has committed, or the
    /// decay has emptied it.
    fn free(&mut self) {
        self.rows = Vec::new();
        self.decay = 1.0;
        self.frozen = 0;
        self.frozen_gram = Vec::new();
        self.frozen_score = Vec::new();
    }
}

/// Scratch a row reuses, no part of a state.
#[derive(Debug, Clone, Default)]
struct Work {
    /// A row's features about the references.
    near: Vec<f64>,
    theta: Vec<f64>,
    cats: Cats,
    g: Vec<f64>,
    old: Vec<f64>,
    h: Vec<f64>,
    l: Vec<f64>,
    d: Vec<f64>,
    cand: Vec<f64>,
    ridge: Vec<f64>,
    ridge_old: Vec<f64>,
    kappa: Vec<f64>,
    kappa_old: Vec<f64>,
    /// Each class's share of the learned weight, the gate's.
    shares: Vec<f64>,
    share_ratios: pairs::ShareRatios,
    exact: (Vec<f64>, Cats, Cats),
    /// Scratch for the second-order bias term (zero saved state, zero allocs
    /// in steady state).
    so: SecondOrderWork,
    /// The factor of the gate's `H = G + P` at [`Ordinal::step_at`], which
    /// the last step formed, while `read_ok` holds: no state has moved
    /// since. Otherwise the gate forms it from the state, to the bit the
    /// same.
    read_l: Vec<f64>,
    read_ok: bool,
    /// Lazy cached Cholesky factor of `H = G + P` for `&self` `predict()` calls
    /// when `read_ok` is false (e.g. after `restore()`). Cleared on `&mut self`
    /// mutations.
    predict_l: crate::OnceCache<Option<Vec<f64>>>,
    #[cfg(test)]
    hook: Hook,
}

thread_local! {
    /// Reusable scratch for `&self` [`Ordinal::predict`] calls, avoiding
    /// per-row `Work::default()` heap allocations.
    static PREDICT_WORK: std::cell::Cell<Option<Box<Work>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    pub(super) static GATE_FACTORS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Pre-sized scratch buffers for the one-pass second-order bias shift in gap
/// coordinates `γ = (θ_0, d_1, …, d_{q−1}, β)`.
#[derive(Debug, Clone, Default)]
struct SecondOrderWork {
    m_ut: Vec<f64>,
    u_mat: Vec<f64>,
    lanes: Vec<[f64; 2]>,
    b_pre: Vec<f64>,
    q_post: Vec<f64>,
    lq: Vec<f64>,
    s_mat: Vec<f64>,
    ls: Vec<f64>,
    q_tmp: Vec<f64>,
    q_pre: Vec<f64>,
    p_quad: Vec<f64>,
    /// The cut values' covariance at the row, packed: the gate's.
    v_cov: Vec<f64>,
    /// The same were the slopes known, and the columns it is formed from.
    v_lev: Vec<f64>,
    lev_mat: Vec<f64>,
    v_cut: Vec<f64>,
    dv_cut: Vec<f64>,
    gam: Vec<f64>,
    fp_cut: Vec<f64>,
    b_shift: Vec<f64>,
    bilin: fit::BilinearScratch,
    cats: Cats,
}

/// Test-only switches that force the start's rare paths.
#[cfg(test)]
#[derive(Debug, Clone, Default)]
struct Hook {
    /// `G + P` reads as without a factor once a reference is held.
    no_factor_moved: bool,
    /// Every replay reads as not passed.
    replay_refused: bool,
    /// Every batch fit reads as not finite.
    nonfinite: bool,
    /// Every batch fit reads as not converged.
    unconverged: bool,
    /// The fit never starts again ([`Ordinal::forgets`]).
    no_restart: bool,
    /// Turn off the second-order bias term to compare against first-order
    /// Fisher scoring.
    first_order: bool,
    /// Every step's factorization fails.
    factor_fails: bool,
}

/// Ordinal (cumulative-link) regression fitted online (the module docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ordinal {
    cfg: OrdinalCfg,
    /// `[a_1 … a_{C−1}, β_1 … β_k]` (the module docs), of the features about
    /// [`Self::about`].
    params: Vec<f64>,
    /// `G`, packed lower in linear gap coordinates
    /// `γ = (θ_0, d_1, …, d_{q−1}, β)`; all 0 until the start installs a fit.
    gram: Vec<f64>,
    /// The weight before the row, decayed: `n_eff`.
    w_sum: f64,
    /// The weight of the rows that carried a class.
    w_label: f64,
    /// The learned rows' weight in each class, decayed: the level rule's
    /// counts (the module docs, *Serving*).
    class_w: Vec<f64>,
    /// `Σw²` of the learned rows, decayed by `λ²`.
    class_w2: f64,
    /// `Σw` of the learned rows, each weight's decay squared (`d ← λ² d +
    /// w`): the gate's decay share `ρ = d/W` and the weights' own size `u =
    /// Σw²/d` (the module docs, *Serving*). The learned weight itself to
    /// the bit without decay.
    w_d2: f64,
    /// `Σw²` of those rows, while the default floor reads Kish's size.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// The weights' own size ([`crate::own_size`]); empty while it is 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// The features' references `ρ`, which the fit, `G`, the frozen sums and
    /// [`Self::mean`] are about (the module docs, *Far from 0*); none held,
    /// and nothing written, while every one is 0.
    #[serde(default, skip_serializing_if = "Reference::is_empty")]
    about: Reference,
    /// The learned rows' mean features, about their references, then their
    /// mean offset.
    mean: Vec<f64>,
    /// The learned rows' feature spreads about their means.
    spread: Vec<f64>,
    /// `1 − Π λ` since the last step: what the decay has taken of the last
    /// step's top-up (the module docs, *The prior*).
    pull: f64,
    /// The ridge's age `a`: 1 at each batch fit installed, then `λ a` on
    /// each row that ages the fit once the start has committed; the
    /// ridge's share of the gradient (the module docs, *The prior*).
    ridge_age: f64,
    /// The fit, stored form, at which the last step read the prior's
    /// information `P` (the fit before it), or the installed batch fit:
    /// the gate reads `H = G + P` there, the matrix that step factored, so
    /// it costs a read no factor of its own (the module docs, *Serving*).
    /// Empty before any fit is installed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    step_at: Vec<f64>,
    start: Start,
    solve_failures: u64,
    /// The start committed at its room, its rules unmet, and the bank has
    /// not yet said so ([`Ordinal::take_room_notice`]). Never state: the
    /// latch is [`RefitStatus::at_room`].
    #[serde(skip)]
    room_notice: bool,
    /// The start committed with a class no learned row has taken, and the
    /// bank has not yet said so ([`Ordinal::take_class_notice`]). Never
    /// state.
    #[serde(skip)]
    class_notice: bool,
    #[serde(skip)]
    work: Work,
}

impl PartialEq for Ordinal {
    fn eq(&self, o: &Self) -> bool {
        self.cfg == o.cfg
            && self.params == o.params
            && self.gram == o.gram
            && self.w_sum == o.w_sum
            && self.w_label == o.w_label
            && self.class_w == o.class_w
            && self.class_w2 == o.class_w2
            && self.w_d2 == o.w_d2
            && self.kish == o.kish
            && self.own_size == o.own_size
            && self.about == o.about
            && self.mean == o.mean
            && self.spread == o.spread
            && self.pull == o.pull
            && self.ridge_age == o.ridge_age
            && self.step_at == o.step_at
            && self.start == o.start
            && self.solve_failures == o.solve_failures
    }
}

/// A row as the model is handed it: its features and its offset.
#[inline]
fn split<'a>(cfg: &OrdinalCfg, x: &'a [f64]) -> (&'a [f64], f64) {
    let k = cfg.n_features;
    let o = if cfg.offset {
        x.get(k).copied().unwrap_or(0.0)
    } else {
        0.0
    };
    (&x[..k.min(x.len())], o)
}

impl Ordinal {
    pub fn new(cfg: OrdinalCfg) -> Result<Self, String> {
        cfg.validate()?;
        let (q, k, m) = (cfg.n_thresholds(), cfg.n_features, cfg.n_params());
        // The first threshold at 0, each increment 1: read by nothing
        // before the first try replaces it.
        let mut params = vec![0.0; m];
        params[..q].fill(0.0);
        Ok(Self {
            params,
            gram: vec![0.0; m * (m + 1) / 2],
            w_sum: 0.0,
            w_label: 0.0,
            class_w: vec![0.0; cfg.n_classes],
            class_w2: 0.0,
            w_d2: 0.0,
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            about: Reference::default(),
            mean: vec![0.0; k + 1],
            spread: vec![0.0; k],
            pull: 0.0,
            ridge_age: 1.0,
            step_at: Vec::new(),
            start: Start::new(),
            solve_failures: 0,
            room_notice: false,
            class_notice: false,
            work: Work::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &OrdinalCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The weight of the rows that carried a class.
    pub fn labeled_weight(&self) -> f64 {
        self.w_label
    }

    /// The thresholds `θ_1 … θ_{C−1}`.
    pub fn thresholds(&self) -> Vec<f64> {
        let mut t = Vec::new();
        fit::thresholds_into(&self.params[..self.cfg.n_thresholds()], &mut t);
        if !self.about.is_empty() {
            let rise = self.rise_at_references();
            for t in &mut t {
                *t += rise;
            }
        }
        t
    }

    /// `β'ρ`, what a threshold at the features' own 0 has over one at their
    /// references.
    fn rise_at_references(&self) -> f64 {
        let ab = self.slopes().iter().zip(&self.about.x);
        ab.map(|(b, r)| b * r).sum()
    }

    /// The slopes `β`.
    pub fn slopes(&self) -> &[f64] {
        &self.params[self.cfg.n_thresholds()..]
    }

    /// The stored parameters, statsmodels' form: `[a_1 … a_{C−1}, β]`, the
    /// first threshold at the features' references.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// The one target's coefficients, `[β_1 … β_k, θ_1 … θ_{C−1}]`:
    /// statsmodels' order, the thresholds themselves.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let mut row = self.slopes().to_vec();
        row.extend(self.thresholds());
        vec![row]
    }

    /// [`Self::coefficients`]' row written into `dst`: `false` where `j`
    /// is not 0 or `dst` is not its length.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        if j != 0 || dst.len() != self.cfg.n_params() {
            return false;
        }
        let q = self.cfg.n_thresholds();
        let k = self.cfg.n_features;
        dst[..k].copy_from_slice(self.slopes());
        let mut t = 0.0;
        for (j, &a) in self.params[..q].iter().enumerate() {
            t = if j == 0 { a } else { t + a.exp() };
            dst[k + j] = t;
        }
        if !self.about.is_empty() {
            let rise = self.rise_at_references();
            for t in &mut dst[k..] {
                *t += rise;
            }
        }
        true
    }

    /// Whether the start has committed: the rows determine the fit.
    pub fn started(&self) -> bool {
        self.start.done
    }

    /// Whether the coefficients are reported (the module docs, *Serving*):
    /// a batch fit is installed, and the learned rows place every class's
    /// share and every threshold's level to `max_se`. The probabilities
    /// have a gate of their own, read at each row ([`Ordinal::gate_passes`]).
    pub fn reports(&self) -> bool {
        self.start.installed && levels_placed(&self.class_w, self.class_w2, self.cfg.max_se)
    }

    /// `Some(c)`, the first class no learned row has taken, where the start
    /// committed with it so, once: said by the bank as a notice naming the
    /// remedy. Its probability is the prior's, and the coefficients are
    /// withheld, while no row takes it.
    pub fn take_class_notice(&mut self) -> Option<usize> {
        if !std::mem::take(&mut self.class_notice) {
            return None;
        }
        self.class_w.iter().position(|&w| w == 0.0)
    }

    /// The rows the start's buffer holds now.
    pub fn held_rows(&self) -> u32 {
        self.buffered()
    }

    /// The rows the start's buffer holds.
    pub fn buffered(&self) -> u32 {
        (self.start.rows.len() / self.cfg.buffer_width()) as u32
    }

    /// Batch fits that did not converge, and steps that were not finite.
    pub fn solve_failures(&self) -> u64 {
        self.solve_failures
    }

    /// How the start stands, as `glm`'s refit reports it.
    pub fn refit_status(&self) -> Vec<RefitStatus> {
        vec![RefitStatus {
            learned: self.buffered(),
            done: self.start.done,
            passes: self.start.passes,
            abandoned: false,
            failed: false,
            over_budget: false,
            at_room: self.start.at_room,
        }]
    }

    /// `Some(0)`, the one target, where the start committed at its room
    /// before the rows determined the fit, once: said by the bank as a
    /// notice. The latch is [`RefitStatus::at_room`].
    pub fn take_room_notice(&mut self) -> Option<usize> {
        std::mem::take(&mut self.room_notice).then_some(0)
    }

    /// The bytes the start's buffer holds now, its frozen sums with it, 8
    /// a number.
    pub fn buffer_bytes(&self) -> u64 {
        let s = &self.start;
        8 * (s.rows.len() + s.frozen_gram.len() + s.frozen_score.len()) as u64
    }

    /// The room's rows the frozen sums take ([`refit_rule::frozen_rows`]).
    fn frozen_room(&self) -> u32 {
        let m = self.cfg.n_params();
        refit_rule::frozen_rows(self.start.frozen, m * (m + 3) / 2, self.cfg.buffer_width())
    }

    /// The weights' own size.
    fn unit(&self) -> f64 {
        crate::own_size::of(&self.own_size, 0)
    }

    /// The prior's weight in rows of the stream, `R m` (the module docs,
    /// *The prior*): its pseudo-rows' and its ridge's, read here alone.
    #[inline]
    fn prior_rows(cfg: &OrdinalCfg, unit: f64) -> f64 {
        cfg.ridge * unit
    }

    /// The ridge's diagonal `R m s_i` from the spreads, into `out`.
    fn ridge_into(cfg: &OrdinalCfg, unit: f64, mean: &[f64], spread: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for (&s, &mu) in spread.iter().zip(mean) {
            let floor = SPREAD_FLOOR * (s + mu * mu);
            let s = if s > floor {
                s
            } else if floor > 0.0 {
                floor
            } else {
                1.0
            };
            out.push(Self::prior_rows(cfg, unit) * s);
        }
    }

    /// The top-up into `out`: each class's pseudo-rows `κ_c = max(s R m/C −
    /// m_c, 0)`, a floor on its own decayed weight `m_c` (the module docs,
    /// *The prior*); `s` is `1 − ρ` for the last step's as the decay has
    /// left it, 1 otherwise.
    fn kappa_into(cfg: &OrdinalCfg, unit: f64, class_w: &[f64], s: f64, out: &mut Vec<f64>) {
        let each = s * Self::prior_rows(cfg, unit) / cfg.n_classes as f64;
        out.clear();
        out.extend(class_w.iter().map(|&m| (each - m).max(0.0)));
    }

    /// The class probabilities and the most probable class at `x` into
    /// `pred` from the fit as it stands, or NaN where it is withheld:
    /// `false` where the gate withheld it ([`Ordinal::gate_passes`]).
    fn read(&self, x: &[f64], floor: f64, pred: &mut Vec<f64>, w: &mut Work) -> bool {
        self.read_with_factor(x, floor, pred, None, false, w)
    }

    /// [`Self::read`] optionally borrowing a cached factor `cached` or
    /// populating `self.work.predict_l` under `&self` `predict()`.
    fn read_with_factor(
        &self,
        x: &[f64],
        floor: f64,
        pred: &mut Vec<f64>,
        cached: Option<&[f64]>,
        use_predict_cache: bool,
        w: &mut Work,
    ) -> bool {
        let nc = self.cfg.n_classes;
        pred.clear();
        pred.resize(1 + nc, f64::NAN);
        if !self.start.installed || !self.kish.meets(0, self.w_label, floor) {
            return true;
        }
        let (xf, o) = split(&self.cfg, x);
        let mut near = std::mem::take(&mut w.near);
        let xf = self.about.near(xf, &mut near);
        let q = self.cfg.n_thresholds();
        fit::thresholds_into(&self.params[..q], &mut w.theta);
        let eta = xf
            .iter()
            .zip(&self.params[q..])
            .fold(o, |s, (a, b)| s + a * b);
        w.cats.eval(self.cfg.link, &w.theta, eta);
        let served = self.gate_passes(xf, cached, use_predict_cache, w);
        w.near = near;
        if !served {
            return false;
        }
        let mut best = 0;
        for c in 0..nc {
            pred[1 + c] = w.cats.p[c];
            if w.cats.p[c] > w.cats.p[best] {
                best = c;
            }
        }
        pred[0] = best as f64;
        true
    }

    /// Whether the row's probabilities are served (the module docs,
    /// *Serving*), read where the row's classes stand in `w.cats`. The cut
    /// values' `θ_j − η` covariance at `x` is read from the fit's
    /// information `H = G + P` (`P` at [`Ordinal::step_at`], the matrix the
    /// last step factored) as `glm` reads its index's variance,
    ///
    /// ```text
    /// V_ij = u (r a_i'b_j + (1 − r) b_i'P b_j),   b_j = H⁻¹a_j,  a_j = (e_j, −x)
    /// ```
    ///
    /// with `r = d/W` and `u = Σw²/d` (`d` the learned weights with their
    /// decay squared); each pair of classes' log-odds has its variance from
    /// it ([`pairs::log_odds_variance`]), and [`ClassRisk`] holds what they
    /// cost the row's probabilities to `max_se² / 8`. A row that departs
    /// from a feature of no spread over the learned rows is withheld: that
    /// slope has no scale (its ridge `R m s_i` is 0 in the limit, so such a
    /// row reads `∞`).
    fn gate_passes(
        &self,
        xf: &[f64],
        cached: Option<&[f64]>,
        use_predict_cache: bool,
        w: &mut Work,
    ) -> bool {
        let cut = self.cfg.max_se;
        if cut == f64::INFINITY {
            return true;
        }
        let (q, k, m) = (
            self.cfg.n_thresholds(),
            self.cfg.n_features,
            self.cfg.n_params(),
        );
        if self
            .spread
            .iter()
            .zip(&self.mean)
            .zip(xf)
            .any(|((s, mu), x)| *s == 0.0 && x != mu)
        {
            return false;
        }
        let total: f64 = self.class_w.iter().sum();
        let (d, sq) = (self.w_d2, self.class_w2);
        if !(total > 0.0 && d > 0.0 && sq > 0.0) {
            return false;
        }
        let rho = (d / total).min(1.0);
        let u = sq / d;
        let unit = self.unit();
        let link = self.cfg.link;
        Self::ridge_into(&self.cfg, unit, &self.mean, &self.spread, &mut w.ridge);
        let read_at = if self.step_at.is_empty() {
            &self.params
        } else {
            &self.step_at
        };
        fit::thresholds_into(&read_at[..q], &mut w.theta);
        let beta = &read_at[q..];
        Self::kappa_into(&self.cfg, unit, &self.class_w, 1.0, &mut w.kappa);
        let prior = Prior {
            kappa: &w.kappa,
            rows: Self::prior_rows(&self.cfg, unit),
            mean: &self.mean[..k],
            offset: self.mean[k],
            ridge: &w.ridge,
            age: self.ridge_age,
        };
        let read_l: &[f64] = match cached {
            Some(l) => l,
            None if use_predict_cache => {
                let Some(l) = self
                    .work
                    .predict_l
                    .get_or_init(|| {
                        #[cfg(test)]
                        GATE_FACTORS.with(|c| c.set(c.get() + 1));
                        w.h.clone_from(&self.gram);
                        prior.info_into(link, &w.theta, beta, &mut w.so.cats, &mut w.h);
                        let mut l = Vec::new();
                        fit::factor(&w.h, m, &mut l).then_some(l)
                    })
                    .as_deref()
                else {
                    return false;
                };
                l
            }
            None => {
                if !w.read_ok {
                    #[cfg(test)]
                    GATE_FACTORS.with(|c| c.set(c.get() + 1));
                    w.h.clone_from(&self.gram);
                    prior.info_into(link, &w.theta, beta, &mut w.so.cats, &mut w.h);
                    if !fit::factor(&w.h, m, &mut w.read_l) {
                        return false;
                    }
                    w.read_ok = true;
                }
                &w.read_l
            }
        };
        // `U = L⁻¹[a_0 … a_{q−1}]`. In gap coordinates `γ`, `Tᵀ a_j =
        // (1_{0..=j}, 0, −x)`: the unit columns are solved apart, then
        // summed onto `L⁻¹(0, −x)`, which every cut shares.
        w.d.clear();
        w.d.resize(q, 0.0);
        w.d.extend(xf.iter().map(|v| -v));
        fit::forward(read_l, &mut w.d);
        let so = &mut w.so;
        so.u_mat.clear();
        so.u_mat.resize(q * m, 0.0);
        for j in 0..q {
            so.u_mat[j * m + j] = 1.0;
        }
        fit::half_solve_cols(read_l, &mut so.u_mat, m, fit::Half::Forward, &mut so.lanes);
        for col in so.u_mat.chunks_exact_mut(m) {
            for (v, sum) in col.iter_mut().zip(&mut w.d) {
                *sum += *v;
                *v = *sum;
            }
        }
        so.v_cov.clear();
        so.v_cov.resize(q * (q + 1) / 2, 0.0);
        for i in 0..q {
            for j in 0..=i {
                let (ui, uj) = (&so.u_mat[i * m..(i + 1) * m], &so.u_mat[j * m..(j + 1) * m]);
                so.v_cov[at(i, j)] = ui.iter().zip(uj).map(|(a, b)| a * b).sum();
            }
        }
        let nc = self.cfg.n_classes;
        let floor = Self::prior_rows(&self.cfg, unit) / nc as f64;
        shares_into(&self.class_w, floor, &mut w.shares);
        // The cuts' covariance were the slopes known, from `H`'s block of the
        // thresholds alone: they come first, so its factor is `L`'s first
        // rows and its solves the first numbers of these.
        // Read where the share can cap a pair.
        let levels = may_cap(&w.cats.p, &w.shares);
        if levels {
            so.lev_mat.clear();
            so.lev_mat.resize(q * m, 0.0);
            for (lev, col) in so.lev_mat.chunks_exact_mut(m).zip(so.u_mat.chunks_exact(m)) {
                lev[..q].copy_from_slice(&col[..q]);
            }
            so.v_lev.clear();
            for i in 0..q {
                for j in 0..=i {
                    let (ui, uj) = (&so.lev_mat[i * m..i * m + q], &so.lev_mat[j * m..j * m + q]);
                    so.v_lev.push(ui.iter().zip(uj).map(|(a, b)| a * b).sum());
                }
            }
            if rho < 1.0 {
                for lev in so.lev_mat.chunks_exact_mut(m) {
                    fit::backward(&read_l[..q * (q + 1) / 2], &mut lev[..q]);
                }
                prior.bilinear(
                    link,
                    &w.theta,
                    beta,
                    &mut so.cats,
                    &so.lev_mat,
                    m,
                    &mut so.bilin,
                    &mut so.p_quad,
                );
                for (v, bias) in so.v_lev.iter_mut().zip(&so.p_quad) {
                    *v = rho * *v + (1.0 - rho) * bias;
                }
            }
        }
        if rho < 1.0 {
            fit::half_solve_cols(read_l, &mut so.u_mat, m, fit::Half::Backward, &mut so.lanes);
            prior.bilinear(
                link,
                &w.theta,
                beta,
                &mut so.cats,
                &so.u_mat,
                m,
                &mut so.bilin,
                &mut so.p_quad,
            );
            for (v, bias) in so.v_cov.iter_mut().zip(&so.p_quad) {
                *v = rho * *v + (1.0 - rho) * bias;
            }
        }
        let mut risk = ClassRisk::new(cut, self.cfg.se_gate);
        let class = |c: usize| Class {
            p: w.cats.p[c],
            share: w.shares[c],
        };
        // The logit's factor is 1 at every row, so its two variances are one.
        let by_link = self.cfg.se_gate == ClassSeGate::Link && link != OrdinalLink::Logit;
        if by_link {
            w.share_ratios.read(link, &w.cats, &w.shares);
        }
        let own = (&w.cats.a[..], &w.cats.b[..]);
        let at_shares = (&w.share_ratios.lo[..], &w.share_ratios.hi[..]);
        for b in 1..nc {
            for a in 0..b {
                let gap = (w.cats.logp[a] - w.cats.logp[b]).abs();
                let var = |r, cov| u * pairs::log_odds_variance(&w.cats, r, cov, a, b);
                let row = var(own, &w.so.v_cov);
                let share = if by_link {
                    var(at_shares, &w.so.v_cov)
                } else {
                    row
                };
                // Two equal weights can round apart where no share caps.
                let level = || {
                    if levels { var(own, &w.so.v_lev) } else { 0.0 }
                };
                if !risk.add(class(a), class(b), gap, Variance { row, share }, level) {
                    return false;
                }
            }
        }
        true
    }

    /// The row's class index, `None` where absent or no class.
    fn label(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.first().copied().flatten()?;
        if v.is_nan() || v < 0.0 || v.fract() != 0.0 || v >= self.cfg.n_classes as f64 {
            return None;
        }
        Some(v as usize)
    }

    /// The prior's gradient at the parameters as they stand, from the
    /// moments `mean`, `spread`, the class weights and size `unit`, into
    /// `work.old` (`old`: the last step's prior as the decay has left it,
    /// its top-up `κ'_c = max((1 − ρ) R m'/C − m_c, 0)`, before the row) or
    /// `work.g` (the prior the row leaves, `κ_c = max(R m/C − m_c, 0)`);
    /// the ridge at its age `a` in both (the module docs, *The prior*).
    fn prior_grad(&mut self, unit: f64, old: bool) {
        let q = self.cfg.n_thresholds();
        let m = self.cfg.n_params();
        let w = &mut self.work;
        let (ridge, kappa, out) = if old {
            (&mut w.ridge_old, &mut w.kappa_old, &mut w.old)
        } else {
            (&mut w.ridge, &mut w.kappa, &mut w.g)
        };
        let keep = if old { 1.0 - self.pull } else { 1.0 };
        // The ridge's age: whole in every batch fit of the start, so the
        // last step's ridge enters at the decay since it, as the rows'
        // gradient that balanced it has decayed and the ridge has not; from
        // the commit it ages with the rows, both read at its age.
        let age = if old && !self.start.done {
            keep
        } else {
            self.ridge_age
        };
        Self::ridge_into(&self.cfg, unit, &self.mean, &self.spread, ridge);
        Self::kappa_into(&self.cfg, unit, &self.class_w, keep, kappa);
        out.clear();
        out.resize(m, 0.0);
        fit::thresholds_into(&self.params[..q], &mut w.theta);
        let k = self.cfg.n_features;
        let prior = Prior {
            kappa,
            rows: Self::prior_rows(&self.cfg, unit),
            mean: &self.mean[..k],
            offset: self.mean[k],
            ridge,
            age,
        };
        prior.grad_into(
            self.cfg.link,
            &w.theta,
            &self.params[q..],
            &mut w.cats,
            1.0,
            out,
        );
    }

    /// The moments after a learned row of weight `weight` over the labeled
    /// weight `held` it decays: `f = w/(held + w)`, `μ += f d`, `s = (1 −
    /// f)(s + f d²)`.
    fn learn_moments(&mut self, x: &[f64], o: f64, held: f64, weight: f64) {
        let f = weight / (held + weight);
        let k = self.cfg.n_features;
        for (i, &xi) in x.iter().enumerate().take(k) {
            let d = xi - self.mean[i];
            self.mean[i] += f * d;
            self.spread[i] = (1.0 - f) * (self.spread[i] + f * d * d);
        }
        if self.cfg.offset {
            self.mean[k] += f * (o - self.mean[k]);
        }
    }

    /// One Newton step of the recursion on a learned row (the module docs),
    /// `work.old` holding the prior's gradient at the last step's prior and
    /// `scale_pre` the pre-row variance multiplier `u_pre · ρ_pre`.
    fn step_fit(&mut self, x: &[f64], o: f64, c: usize, weight: f64, unit: f64, scale_pre: f64) {
        let q = self.cfg.n_thresholds();
        let m = self.cfg.n_params();
        let link = self.cfg.link;
        // The prior's gradient as the row leaves it, into `work.g`.
        self.prior_grad(unit, false);
        let w = &mut self.work;
        fit::thresholds_into(&self.params[..q], &mut w.theta);
        let beta = &self.params[q..];
        let eta = x.iter().zip(beta).fold(o, |s, (a, b)| s + a * b);
        w.cats.eval(link, &w.theta, eta);
        if !w.cats.scored(c) {
            return;
        }
        fit::add_info_gap_m(
            link,
            &w.theta,
            eta,
            &w.cats,
            x,
            weight,
            &mut self.gram,
            &mut w.so.m_ut,
        );
        for (g, o) in w.g.iter_mut().zip(&w.old) {
            *g -= o;
        }
        let se = weight * fit::score_gap(link, &w.theta, eta, &w.cats, c, weight, &mut w.g);
        for (g, &xi) in w.g[q..].iter_mut().zip(x) {
            *g += se * xi;
        }
        w.h.clone_from(&self.gram);
        let k = self.cfg.n_features;
        let prior = Prior {
            kappa: &w.kappa,
            rows: Self::prior_rows(&self.cfg, unit),
            mean: &self.mean[..k],
            offset: self.mean[k],
            ridge: &w.ridge,
            age: self.ridge_age,
        };
        prior.info_into(link, &w.theta, beta, &mut w.so.cats, &mut w.h);
        // The gate reads `H` where this step read it.
        self.step_at.clone_from(&self.params);
        #[cfg(test)]
        let failed = w.hook.factor_fails;
        #[cfg(not(test))]
        let failed = false;
        if failed || !fit::factor(&w.h, m, &mut w.l) {
            // No step: the prior's pull keeps the decay since the last
            // step that was taken.
            self.solve_failures += 1;
            return;
        }
        w.read_l.clone_from(&w.l);
        w.read_ok = true;
        #[cfg(test)]
        let do_second = !w.hook.first_order;
        #[cfg(not(test))]
        let do_second = true;
        if do_second {
            apply_second_order(
                link, &w.theta, beta, eta, x, weight, scale_pre, &w.cats, &w.l, &prior, &mut w.so,
                &mut w.g,
            );
        }
        w.d.clone_from(&w.g);
        fit::solve(&w.l, &mut w.d);
        let gd: f64 = w.g.iter().zip(&w.d).map(|(a, b)| a * b).sum();
        // The exact step (the module docs, *The exact row step*): the row
        // and the top-up read exactly along `Δγ`, the rest of `H` as a
        // quadratic. `w.cats` was left intact at `(theta, eta)` because
        // `prior` evaluated at `mean` in `w.so.cats`.
        let deta: f64 = x.iter().zip(&w.d[q..]).map(|(a, b)| a * b).sum();
        let row: f64 = (0..=q)
            .filter(|&c| w.cats.p[c] > 0.0)
            .map(|c| {
                let v = fit::along(link, &w.theta, eta, &w.cats, c, deta, &w.d);
                w.cats.p[c] * v * v
            })
            .sum();
        let t = fit::exact_scale(
            link,
            &w.cats,
            &w.theta,
            beta,
            eta,
            x,
            &w.d,
            gd,
            row,
            weight,
            c,
            &prior,
            &mut w.exact,
        );
        fit::apply_step(&self.params, &w.d, q, t, &mut w.cand);
        if w.cand.iter().all(|v| v.is_finite()) {
            // Keep each closing threshold increment above the `f64` rounding
            // floor of `|θ_{j−1}| + |η̄|` so IEEE-754 addition never rounds
            // `θ_j = θ_{j−1} + e^{a_j}` down to `θ_{j−1}` (false `dead()`).
            if q > 1 {
                let eta_bar = self.mean[..k]
                    .iter()
                    .zip(&w.cand[q..])
                    .fold(self.mean[k], |s, (mu, b)| s + mu * b)
                    .abs();
                let mut th = w.cand[0];
                for j in 1..q {
                    let floor = 64.0 * f64::EPSILON * (1.0 + th.abs() + eta_bar);
                    if w.d[j] < 0.0 && floor.is_finite() && w.cand[j].exp() < floor {
                        w.cand[j] = w.cand[j].max(floor.ln());
                    }
                    th += w.cand[j].exp();
                }
            }
            std::mem::swap(&mut self.params, &mut w.cand);
            self.pull = 0.0;
        } else {
            // Not finite: no step either, and the pull is kept.
            self.solve_failures += 1;
        }
    }

    /// Whether the fit, on a row of weight `weight` that teaches it with
    /// decay `lam`, starts again (the module docs, *A history of less than
    /// one row*): its start has tried a fit (committed, or pending with a
    /// try run, so a fit can be served), and its learned rows, aged by the
    /// row's decay, weigh less than one of their own
    /// ([`refit_rule::forgotten`]) and less than the row itself.
    fn forgets(&self, lam: f64, weight: f64) -> bool {
        #[cfg(test)]
        if self.work.hook.no_restart {
            return false;
        }
        let held = lam * self.w_label;
        refit_rule::forgotten(held, self.unit())
            && held < weight
            && (self.start.done || self.start.tried > 0)
            && !self.fresh()
    }

    /// Whether the fit gives a listed class no probability at the prior's
    /// own mean row, in the doubles: its thresholds not strictly increasing,
    /// or a class unscored at `x̄` (the module docs, *A fit no row can
    /// move*). A fit out there scores no contrary row, and a row whose
    /// class is unscored is skipped, so no row can move it. Read from the
    /// state alone; a far row on a healthy fit does not trip it, the mean
    /// row being scored still.
    fn dead(&mut self) -> bool {
        let (q, k) = (self.cfg.n_thresholds(), self.cfg.n_features);
        let w = &mut self.work;
        fit::thresholds_into(&self.params[..q], &mut w.theta);
        if w.theta.iter().any(|v| !v.is_finite()) || w.theta.windows(2).any(|p| p[0] >= p[1]) {
            return true;
        }
        // `η̄` as the prior reads it ([`Prior::eta`]).
        let eta = self.mean[..k]
            .iter()
            .zip(&self.params[q..])
            .fold(self.mean[k], |s, (m, b)| s + m * b);
        if !eta.is_finite() {
            return true;
        }
        w.cats.eval(self.cfg.link, &w.theta, eta);
        !(0..=q).all(|c| w.cats.scored(c))
    }

    /// Whether the fit is as [`Ordinal::new`] left it, as far as a row can
    /// tell: no labeled weight, no curvature and no row learned.
    fn fresh(&self) -> bool {
        self.w_label == 0.0 && self.gram.iter().all(|&g| g == 0.0) && self.start.learned == 0
    }

    /// Start again as [`Ordinal::new`] starts (the module docs, *A history
    /// of less than one row*): the parameters, `G`, the labeled and class
    /// weights and their squares, the rows' own size, the moments and the
    /// references, the prior's top-up (every class empty, so all of it) and
    /// its ridge's age, and the start's buffer armed again. The shared weight
    /// `n_eff`, the counts and the room's latch go on.
    fn restart(&mut self) {
        let fresh = Self::new(self.cfg.clone()).expect("a validated cfg");
        self.params = fresh.params;
        self.gram = fresh.gram;
        self.w_label = 0.0;
        self.class_w = fresh.class_w;
        self.class_w2 = 0.0;
        self.w_d2 = 0.0;
        if self.kish.is_on() {
            self.kish.clear(0);
        }
        self.own_size = Vec::new();
        self.about = fresh.about;
        self.mean = fresh.mean;
        self.spread = fresh.spread;
        self.pull = 0.0;
        self.ridge_age = 1.0;
        self.step_at = Vec::new();
        // The room's latch stays: the room was reached in the stream's
        // life, and is counted and said once.
        let at_room = self.start.at_room;
        self.start = Start::new();
        self.start.at_room = at_room;
        self.class_notice = false;
        self.work.read_ok = false;
    }

    /// Move the references where a feature's mean about its own is more than
    /// 16 of its spreads from it (the module docs, *Far from 0*).
    #[inline]
    fn settle_levels(&mut self) {
        if reference::any_far(&self.mean[..self.cfg.n_features], &self.spread) {
            self.move_levels();
        }
    }

    /// The move [`Self::settle_levels`] found due, and what it left no digit
    /// of stated again (the module docs, *Far from 0*).
    #[cold]
    fn move_levels(&mut self) {
        let k = self.cfg.n_features;
        let by = Move::of_levels(&self.mean[..k], &self.spread);
        let far = reference::farthest_first(&by.x, &self.spread);
        let reach = reference::reaches(&self.mean[..k], &self.spread);
        let stood = self.step_at.is_empty() || self.solvable();
        if self.carry(by) {
            self.restate_lost(&far, &reach, stood);
        }
    }

    /// State again each moved feature whose information about its old
    /// reference was within its sums' rounding: as its rows' spread has it
    /// where the steps were being solved (`stood`), and as nothing where they
    /// were not, for then no fit was going on and new rows place the slope.
    /// Where they were and the matrix moved has no factor, the farthest
    /// feature first is stated alone until it has one, and if none of them
    /// gives it one the sums stay as they were carried.
    fn restate_lost(&mut self, far: &[usize], reach: &[f64], stood: bool) {
        let held: f64 = self.class_w.iter().sum();
        let spread = self.spread.clone();
        let columns = Columns {
            of: self.columns(),
            reach,
            spread: &spread,
            share: reference::rounding(held * held / self.class_w2),
        };
        let own = if stood { Own::Spread } else { Own::None };
        for &i in far {
            if columns.lost(i, i) {
                self.restate(&columns, i, own);
            }
        }
        if stood && !self.step_at.is_empty() && !self.solvable() {
            let s = &self.start;
            let carried = (
                self.gram.clone(),
                s.frozen_gram.clone(),
                s.frozen_score.clone(),
            );
            let cured = far.iter().any(|&i| {
                self.restate(&columns, i, Own::Alone);
                self.solvable()
            });
            if !cured {
                (self.gram, self.start.frozen_gram, self.start.frozen_score) = carried;
            }
        }
        self.work.read_ok = false;
    }

    /// Each number of the information, by its level, the first threshold's,
    /// and its column.
    fn columns(&self) -> Vec<(usize, usize)> {
        let q = self.cfg.n_thresholds();
        let column = |p: usize| (0, (p + 1).saturating_sub(q));
        (0..self.cfg.n_params()).map(column).collect()
    }

    /// Column `i` of the information, and of a slide's frozen sums, stated
    /// again at the fit's slope.
    fn restate(&mut self, columns: &Columns, i: usize, own: Own) {
        columns.restate(i, own, &mut self.gram, &mut [], &[]);
        let s = &mut self.start;
        if !s.frozen_gram.is_empty() {
            let (g, h) = (&mut s.frozen_gram, &mut s.frozen_score);
            columns.restate(i, own, g, h, &self.params);
        }
    }

    /// Whether `G + P`, the matrix the next step starts from, has a factor.
    fn solvable(&self) -> bool {
        #[cfg(test)]
        if self.work.hook.no_factor_moved && !self.about.is_empty() {
            return false;
        }
        let (q, k, m) = (
            self.cfg.n_thresholds(),
            self.cfg.n_features,
            self.cfg.n_params(),
        );
        let unit = self.unit();
        let (mut ridge, mut kappa, mut theta) = (Vec::new(), Vec::new(), Vec::new());
        Self::ridge_into(&self.cfg, unit, &self.mean, &self.spread, &mut ridge);
        Self::kappa_into(&self.cfg, unit, &self.class_w, 1.0, &mut kappa);
        fit::thresholds_into(&self.step_at[..q], &mut theta);
        let prior = Prior {
            kappa: &kappa,
            rows: Self::prior_rows(&self.cfg, unit),
            mean: &self.mean[..k],
            offset: self.mean[k],
            ridge: &ridge,
            age: self.ridge_age,
        };
        let (mut h, mut l) = (self.gram.clone(), Vec::new());
        let beta = &self.step_at[q..];
        prior.info_into(self.cfg.link, &theta, beta, &mut Cats::default(), &mut h);
        fit::factor(&h, m, &mut l)
    }

    /// Move the references by `by`'s levels, with everything the state
    /// holds about the references carried across: `G ← S G S'` and the frozen
    /// sums' `h_f ← S h_f`, `S` adding `δ_i` times the first threshold's
    /// number to slope `i`'s (a slope's score is `−x` times the thresholds');
    /// the first threshold `θ_1 − β'δ`; and the means. The gaps and slopes
    /// stay. `false`, and nothing moved, where a number would pass the largest
    /// double.
    fn carry(&mut self, mut by: Move) -> bool {
        let (q, k) = (self.cfg.n_thresholds(), self.cfg.n_features);
        let mut about = self.about.clone();
        if !about.go(&mut by) {
            return false;
        }
        let mut c = vec![0.0; q];
        c.extend_from_slice(&by.x);
        let (mut gram, mut params) = (self.gram.clone(), self.params.clone());
        let mut step_at = self.step_at.clone();
        let mut frozen_gram = self.start.frozen_gram.clone();
        let mut frozen_score = self.start.frozen_score.clone();
        reference::shift_levels(0, &c, &mut gram, &mut []);
        reference::shift_level(0, &c, &mut params);
        if !step_at.is_empty() {
            reference::shift_level(0, &c, &mut step_at);
        }
        if !frozen_gram.is_empty() {
            reference::shift_levels(0, &c, &mut frozen_gram, &mut frozen_score);
        }
        let sound = about.sound(k, true)
            && [&gram, &params, &step_at, &frozen_gram, &frozen_score]
                .into_iter()
                .flatten()
                .all(|v| v.is_finite());
        if !sound {
            return false;
        }
        self.about = about;
        self.gram = gram;
        self.params = params;
        self.step_at = step_at;
        self.start.frozen_gram = frozen_gram;
        self.start.frozen_score = frozen_score;
        for (m, d) in self.mean.iter_mut().zip(&by.x) {
            *m -= d;
        }
        self.work.read_ok = false;
        true
    }

    /// The buffered rows' weights now, `w · D_now / D_i`.
    fn buffer_weights(&self) -> Vec<f64> {
        let wd = self.cfg.buffer_width();
        let now = self.start.decay;
        self.start
            .rows
            .chunks_exact(wd)
            .map(|r| r[wd - 2] * (now / r[wd - 1]))
            .collect()
    }

    /// The first try's start: `β = 0` and the thresholds at the classes'
    /// cumulative shares with the prior's pseudo-rows in them (the module
    /// docs, *The batch fit*).
    fn cold_start(&self, v: &[f64], unit: f64) -> Vec<f64> {
        let (q, k, nc) = (
            self.cfg.n_thresholds(),
            self.cfg.n_features,
            self.cfg.n_classes,
        );
        let wd = self.cfg.buffer_width();
        let mut by_class = vec![0.0; nc];
        for (r, &vi) in self.start.rows.chunks_exact(wd).zip(v) {
            by_class[r[wd - 3] as usize] += vi;
        }
        // Each class's weight floored at its pseudo-rows' (the module docs,
        // *The prior*).
        let each = Self::prior_rows(&self.cfg, unit) / nc as f64;
        for b in &mut by_class {
            *b = b.max(each);
        }
        let total: f64 = by_class.iter().sum();
        let mut params = vec![0.0; q + k];
        let mut cum = 0.0;
        let mut prev = 0.0;
        for j in 0..q {
            cum += by_class[j];
            let t = self.cfg.link.quantile(cum / total) + self.mean[k];
            params[j] = if j == 0 { t } else { (t - prev).ln() };
            prev = t;
        }
        params
    }

    /// A try of the start at the buffer's rows (the module docs, *The
    /// start* and *The slide*): at a doubling of the learned rows, where the
    /// buffer fills its room, or both. It reads the rows about the
    /// references, which it first moves where a feature has gone from its own.
    fn try_start(&mut self, doubling: bool, room: bool) {
        self.settle_levels();
        if self.about.is_empty() {
            self.try_rows(doubling, room);
            return;
        }
        let near = self.about.rows(&self.start.rows, self.cfg.buffer_width());
        let mut given = std::mem::replace(&mut self.start.rows, near);
        self.try_rows(doubling, room);
        // A try frees the oldest rows, or all of them: those left are kept
        // as they were given.
        let left = self.start.rows.len();
        if left > 0 {
            given.drain(..given.len() - left);
            self.start.rows = given;
        }
    }

    /// [`Self::try_start`] on a buffer that holds its rows about the
    /// references.
    fn try_rows(&mut self, doubling: bool, room: bool) {
        let (q, k) = (self.cfg.n_thresholds(), self.cfg.n_features);
        let link = self.cfg.link;
        let v = self.buffer_weights();
        let unit = self.unit();
        let (mut ridge, mut kappa) = (Vec::new(), Vec::new());
        Self::ridge_into(&self.cfg, unit, &self.mean, &self.spread, &mut ridge);
        Self::kappa_into(&self.cfg, unit, &self.class_w, 1.0, &mut kappa);
        let cold = self.cold_start(&v, unit);
        let sliding = self.start.frozen > 0;
        // The plateau is read before the try starts its count again.
        let plateau = doubling && self.start.tried > 0 && self.plateaued();
        let had_try = self.start.tried > 0;
        let prob = Problem {
            link,
            q,
            k,
            offset: self.cfg.offset,
            rows: &self.start.rows,
            width: self.cfg.buffer_width(),
            v: &v,
            // A batch fit holds the ridge whole (its age 1).
            prior: Prior {
                kappa: &kappa,
                rows: Self::prior_rows(&self.cfg, unit),
                mean: &self.mean[..k],
                offset: self.mean[k],
                ridge: &ridge,
                age: 1.0,
            },
            frozen: sliding.then(|| fit::Frozen {
                gram: &self.start.frozen_gram,
                score: &self.start.frozen_score,
            }),
        };
        // From the recursion's fit where it is the better start on these
        // rows (always, where the buffer slides: the frozen rows hold most
        // of the fit), else from the cold start, and from the other where
        // the first does not converge: the recursion between tries runs on a
        // few rows' information, and a row it cannot weigh yet can throw it
        // far off, where Fisher scoring makes no headway.
        let (mut theta, mut cats) = (Vec::new(), Cats::default());
        let warm = self
            .start
            .installed
            .then(|| self.params.clone())
            .filter(|p| {
                sliding
                    || prob.objective(p, &mut theta, &mut cats)
                        > prob.objective(&cold, &mut theta, &mut cats)
            });
        let mut fitted = prob.fit(warm.as_deref().unwrap_or(&cold));
        if !fitted.converged && warm.is_some() {
            let again = prob.fit(&cold);
            if again.converged {
                fitted = again;
            }
        }
        #[cfg(test)]
        {
            let hook = &self.work.hook;
            fitted.converged &= !hook.unconverged;
            if hook.nonfinite {
                fitted.params[0] = f64::NAN;
            }
        }
        let finite = fitted.params.iter().all(|p| p.is_finite())
            && fitted.gram.iter().all(|g| g.is_finite());
        let ok = finite && fitted.converged;
        // What a try at a doubling reads of its converged fit: the replay
        // (not at the first try), and whether the rows determine the fit.
        let read = (doubling && ok).then(|| {
            let replay = if had_try {
                self.replay(&prob, &fitted)
            } else {
                f64::INFINITY
            };
            (replay, self.settled_rules(&prob, &fitted))
        });
        self.start.passes = fitted.passes;
        if !fitted.converged {
            self.solve_failures += 1;
        }
        let mut commit = false;
        if doubling {
            self.start.tried = self.start.learned;
            self.start.decay_tried = self.start.decay;
            self.start.replayed = false;
        }
        if let Some((replay, rules)) = read {
            #[cfg(test)]
            let replay = if self.work.hook.replay_refused {
                f64::INFINITY
            } else {
                replay
            };
            let passed = replay <= refit_rule::REPLAY_CUT;
            // At the plateau more rows add nothing: it stands in for every
            // other rule. While the buffer slides, only the replay reads
            // (the leverages were read before the room filled), as `glm`'s.
            commit = plateau
                || (passed
                    && (sliding
                        || (rules && levels_placed(&self.class_w, self.class_w2, LEVEL_SE_CUT))));
            self.start.replayed = passed || plateau;
            self.install(&fitted);
        }
        let mut keep_recursion = false;
        if !commit && room {
            if self.start.replayed && finite {
                // The replay passed: the recursion follows the rows, and the
                // room commits whatever the other rules read.
                commit = true;
            } else {
                self.reach_room();
                if ok {
                    self.slide(&fitted.params, &v);
                    return;
                } else if finite {
                    // No converged fit to freeze at: the room commits the
                    // batch fit as it stands, said and counted.
                    commit = true;
                } else if self.start.installed {
                    commit = true;
                    keep_recursion = true;
                } else {
                    // Nothing to commit or freeze at: the oldest rows go,
                    // as the decay forgets them, so the buffer keeps its
                    // room.
                    let n = self.slide_rows();
                    self.start.rows.drain(..n * self.cfg.buffer_width());
                    return;
                }
            }
        }
        if commit {
            if !keep_recursion {
                self.install(&fitted);
            }
            self.start.done = true;
            // A class no learned row has taken when the rows have
            // determined the rest: said once (the module docs, *Serving*).
            self.class_notice = self.class_w.contains(&0.0);
            self.start.free();
        }
    }

    /// Hand the recursion a batch fit: its parameters and its rows'
    /// information at it.
    fn install(&mut self, fitted: &fit::Fitted) {
        self.params.clone_from(&fitted.params);
        self.gram.clone_from(&fitted.gram);
        self.step_at.clone_from(&fitted.params);
        self.work.read_ok = false;
        self.pull = 0.0;
        self.ridge_age = 1.0;
        self.start.installed = true;
    }

    /// The buffer reached its room with its replay not passed: latched, and
    /// said once by the bank ([`Ordinal::take_room_notice`]).
    fn reach_room(&mut self) {
        if !self.start.at_room {
            self.start.at_room = true;
            self.room_notice = true;
        }
    }

    /// The rows a slide frees: enough oldest rows to leave a quarter of the
    /// post-freeze usable capacity (`room - frozen`) free after allocating
    /// the frozen sums, at most every row.
    fn slide_rows(&self) -> usize {
        let m = self.cfg.n_params();
        let wd = self.cfg.buffer_width();
        let room = self.cfg.room_rows() as usize;
        let held = self.buffered() as usize;
        let frozen = refit_rule::frozen_rows(1, m * (m + 3) / 2, wd) as usize;
        let usable = room.saturating_sub(frozen);
        if usable == 0 {
            return held;
        }
        let block = refit_rule::slide_block(usable as u32) as usize;
        held.saturating_sub(usable.saturating_sub(block)).min(held)
    }

    /// The slide (the module docs): the buffer's oldest rows frozen at the
    /// try's fit `params` (stored form), each row's information `v I_γ` and
    /// score `v s_γ` there summed into `G_f` and `h_f = Σ (v I_γ γ_z + v s_γ)`,
    /// `γ_z` the fit in linear gap coordinates, and freed. The recursion is
    /// not moved.
    fn slide(&mut self, params: &[f64], v: &[f64]) {
        let (q, k, m) = (
            self.cfg.n_thresholds(),
            self.cfg.n_features,
            self.cfg.n_params(),
        );
        let wd = self.cfg.buffer_width();
        let n = self.slide_rows();
        let gamma = fit::gamma_of(params, q);
        let mut theta = Vec::new();
        fit::thresholds_into(&params[..q], &mut theta);
        let beta = &params[q..];
        let mut info = vec![0.0; m * (m + 1) / 2];
        let mut score = vec![0.0; m];
        let (mut cats, mut s) = (Cats::default(), Vec::new());
        for (r, &vi) in self.start.rows[..n * wd].chunks_exact(wd).zip(v) {
            if vi <= 0.0 {
                continue;
            }
            let x = &r[..k];
            let o = if self.cfg.offset { r[k] } else { 0.0 };
            let y = r[wd - 3] as usize;
            let eta = x.iter().zip(beta).fold(o, |a, (x, b)| a + x * b);
            cats.eval(self.cfg.link, &theta, eta);
            if !cats.scored(y) {
                continue;
            }
            fit::add_info_gap(self.cfg.link, &theta, eta, &cats, x, vi, &mut info);
            fit::full_score_gap(self.cfg.link, &theta, eta, &cats, y, x, &mut s);
            for (a, b) in score.iter_mut().zip(&s) {
                *a += vi * b;
            }
        }
        let st = &mut self.start;
        if st.frozen == 0 {
            st.frozen_gram = vec![0.0; m * (m + 1) / 2];
            st.frozen_score = vec![0.0; m];
        }
        for (i, h) in st.frozen_score.iter_mut().enumerate() {
            *h += score[i] + fit::sym_row(&info, i, &gamma);
        }
        for (g, a) in st.frozen_gram.iter_mut().zip(&info) {
            *g += a;
        }
        st.rows.drain(..n * wd);
        st.frozen = st.frozen.saturating_add(n as u32);
    }

    /// The objective's information at the batch fit, `G + P_o`, packed, and
    /// its prior part `P_o`: the top-up's own curvature and the ridge
    /// ([`Prior::objective_info_into`]), what the fit's optimum is held by.
    /// The pseudo-rows above the top-up are the solve's damping, in no
    /// objective, so neither the replay nor the prior's share reads them.
    fn info_at(prob: &Problem<'_>, fitted: &fit::Fitted) -> (Vec<f64>, Vec<f64>) {
        let m = prob.m();
        let (mut theta, mut cats) = (Vec::new(), Cats::default());
        fit::thresholds_into(&fitted.params[..prob.q], &mut theta);
        let mut p = vec![0.0; m * (m + 1) / 2];
        prob.prior.objective_info_into(
            prob.link,
            &theta,
            &fitted.params[prob.q..],
            &mut cats,
            &mut p,
        );
        let h: Vec<f64> = fitted.gram.iter().zip(&p).map(|(g, p)| g + p).collect();
        (h, p)
    }

    /// The replay (the module docs): the recursion's fit `b_rec` against the
    /// try's batch fit, in the batch fit's standard errors at the weights'
    /// own size `Σv²/Σv`.
    fn replay(&self, prob: &Problem<'_>, fitted: &fit::Fitted) -> f64 {
        let (h, _) = Self::info_at(prob, fitted);
        let q = prob.q;
        let rec = fit::gamma_of(&self.params, q);
        let b = fit::gamma_of(&fitted.params, q);
        let (s1, s2) = prob
            .v
            .iter()
            .fold((0.0, 0.0), |(a, b), &v| (a + v, b + v * v));
        refit_rule::replay(&h, &[], &rec, &b, s2 / s1)
    }

    /// The leverage rules and the prior's share (the module docs): whether
    /// the try's rows determine its fit.
    fn settled_rules(&self, prob: &Problem<'_>, fitted: &fit::Fitted) -> bool {
        let m = prob.m();
        let (h, p) = Self::info_at(prob, fitted);
        let mut l = Vec::new();
        if !fit::factor(&h, m, &mut l) {
            return false;
        }
        let Some(lev) = leverage(prob, &fitted.params, &l) else {
            return false;
        };
        if !lev.settled(prob.n()) {
            return false;
        }
        // The prior's share of each coordinate the rows touch.
        let mut col = vec![0.0; m];
        for e in (0..m).filter(|&e| fitted.gram[at(e, e)] > 0.0) {
            for (i, c) in col.iter_mut().enumerate() {
                *c = if i >= e { p[at(i, e)] } else { p[at(e, i)] };
            }
            fit::solve(&l, &mut col);
            if col[e].is_nan() || col[e] > refit_rule::H_CUT {
                return false;
            }
        }
        true
    }

    /// The decay's plateau since the last try (`refit_rule::plateaued`).
    fn plateaued(&self) -> bool {
        let now = self.start.decay;
        refit_rule::plateaued(now / self.start.decay_tried, now / self.start.decay_mid)
    }

    /// Hold the buffer's decay product clear of the underflow: rescaled,
    /// with every row's product at arrival, once it falls below `1e-150`.
    /// A row whose weight has fallen below `1e-300` of a new row's, which
    /// the rescaled product cannot hold, is forgotten, as the decay forgets
    /// it; the oldest go first. A buffer the decay empties (a gap past the
    /// underflow) starts again from no fit.
    fn renormalize(&mut self) {
        let now = self.start.decay;
        if now >= 1e-150 {
            return;
        }
        let wd = self.cfg.buffer_width();
        let gone = self
            .start
            .rows
            .chunks_exact(wd)
            .take_while(|r| {
                let v = r[wd - 1] / now;
                v.is_nan() || v > 1e300
            })
            .count();
        self.start.rows.drain(..gone * wd);
        for r in self.start.rows.chunks_exact_mut(wd) {
            r[wd - 1] /= now;
        }
        self.start.decay_tried = (self.start.decay_tried / now).min(f64::MAX);
        self.start.decay_mid = (self.start.decay_mid / now).min(f64::MAX);
        self.start.decay = 1.0;
        if self.start.rows.is_empty() {
            // Every row forgotten, the frozen ones with them: the fit starts
            // again as a new stream does, the class weights and the fit
            // with the rows. The room's latch stays.
            self.restart();
        }
    }

    fn check_restored(&self) -> Result<(), StateError> {
        let cfg = &self.cfg;
        let (k, m, nc) = (cfg.n_features, cfg.n_params(), cfg.n_classes);
        let wd = cfg.buffer_width();
        let s = &self.start;
        if self.params.len() != m
            || self.gram.len() != m * (m + 1) / 2
            || self.mean.len() != k + 1
            || self.spread.len() != k
            || !self.about.levels_only(k, true)
            || !self.kish.fits(1)
            || !crate::own_size::fits(&self.own_size, 1)
            || !s.rows.len().is_multiple_of(wd)
            || (s.done && !(s.rows.is_empty() && s.frozen == 0))
            || s.rows.len() / wd + self.frozen_room() as usize > cfg.room_rows() as usize
            || self.class_w.len() != nc
            || (s.frozen == 0 && !(s.frozen_gram.is_empty() && s.frozen_score.is_empty()))
            || (s.frozen > 0
                && (s.frozen_gram.len() != m * (m + 1) / 2 || s.frozen_score.len() != m))
            || s.frozen > s.learned
        {
            return Err(crate::model::damaged(
                KIND,
                "its running sums have the wrong shape",
            ));
        }
        let finite = |v: &f64| v.is_finite();
        let non_negative = |v: &f64| v.is_finite() && *v >= 0.0;
        let row_ok = |r: &[f64]| {
            let y = r[wd - 3];
            r[..wd - 3].iter().all(finite)
                && y >= 0.0
                && y.fract() == 0.0
                && y < nc as f64
                && r[wd - 2] > 0.0
                && r[wd - 2].is_finite()
                && r[wd - 1] > 0.0
        };
        if !self.params.iter().all(finite)
            || !self.gram.iter().all(finite)
            || !self.mean.iter().all(finite)
            || !self.spread.iter().all(non_negative)
            || !non_negative(&self.w_sum)
            || !non_negative(&self.w_label)
            || !(0.0..=1.0).contains(&self.pull)
            || !(s.decay > 0.0 && s.decay.is_finite())
            || s.decay_tried.is_nan()
            || s.decay_tried <= 0.0
            || s.decay_mid.is_nan()
            || s.decay_mid <= 0.0
            || !self.class_w.iter().all(non_negative)
            || !non_negative(&self.class_w2)
            || !non_negative(&self.w_d2)
            || !(0.0..=1.0).contains(&self.ridge_age)
            || !(self.step_at.is_empty() || self.step_at.len() == m)
            || !self.step_at.iter().all(finite)
            || !s.frozen_gram.iter().chain(&s.frozen_score).all(finite)
            || !s.rows.chunks_exact(wd).all(row_ok)
        {
            return Err(crate::model::damaged(
                KIND,
                "its running sums hold a value no stream writes",
            ));
        }
        Ok(())
    }
}

/// One-pass second-order bias shift in gap coordinates `γ = (θ_0, d_1, …,
/// d_{q−1}, β)`: subtracts `w b_γ = w Σ_c Δp_c s_{γ, c}` from `g` using the
/// pre-row cut covariance `Σ~_pre = scale_pre · (Q~_pre − B~_preᵀ P B~_pre)`
/// recovered via zero-allocation SPD Woodbury in the gap-cut basis `u~ =
/// (θ_0 − η, d_1, …, d_{q−1})`. Skips cleanly if `S = I_q − w L_Qᵀ M_{u~} L_Q`
/// fails the pivot floor (singular pre-row `H_pre`) or yields non-finite values.
#[allow(clippy::too_many_arguments)]
fn apply_second_order(
    link: OrdinalLink,
    theta: &[f64],
    beta: &[f64],
    eta: f64,
    x: &[f64],
    weight: f64,
    scale_pre: f64,
    cats: &Cats,
    l: &[f64],
    prior: &Prior<'_>,
    so: &mut SecondOrderWork,
    g: &mut [f64],
) {
    let q = theta.len();
    let m = q + x.len();
    if q == 0 || !(scale_pre > 0.0 && scale_pre.is_finite()) {
        return;
    }
    let qq = q * (q + 1) / 2;
    // 1. `U~' = L⁻¹ E~` (`q` columns of length `m`, col `j ≥ 1` starts at row `j`).
    so.u_mat.clear();
    so.u_mat.resize(q * m, 0.0);
    so.u_mat[0] = 1.0;
    for (dst, &xi) in so.u_mat[q..m].iter_mut().zip(x) {
        *dst = -xi;
    }
    for j in 1..q {
        so.u_mat[j * m + j] = 1.0;
    }
    fit::half_solve_cols(l, &mut so.u_mat, m, fit::Half::Forward, &mut so.lanes);
    // 2. `Q~' = (U~')ᵀ U~'` (packed lower `q × q`, strictly SPD when `H_t` is).
    so.q_post.clear();
    so.q_post.resize(qq, 0.0);
    for a in 0..q {
        let ca = &so.u_mat[a * m..(a + 1) * m];
        let row = at(a, 0);
        for b in 0..=a {
            let cb = &so.u_mat[b * m..(b + 1) * m];
            so.q_post[row + b] = ca[a..m].iter().zip(&cb[a..m]).map(|(u, v)| u * v).sum();
        }
    }
    if !fit::factor(&so.q_post, q, &mut so.lq) {
        return;
    }
    // 3. `S = I_q − w L_Qᵀ M_{u~} L_Q` (symmetric, eigenvalues in `(0, 1]`).
    so.q_tmp.clear();
    so.q_tmp.resize(q * q, 0.0);
    for c in 0..q {
        for i in 0..q {
            let mut s = 0.0;
            for r in c..q {
                let m_ir = if i >= r {
                    so.m_ut[at(i, r)]
                } else {
                    so.m_ut[at(r, i)]
                };
                s += m_ir * so.lq[at(r, c)];
            }
            so.q_tmp[c * q + i] = s;
        }
    }
    so.s_mat.clear();
    so.s_mat.resize(qq, 0.0);
    for a in 0..q {
        let row = at(a, 0);
        for b in 0..=a {
            let mut s = 0.0;
            for r in a..q {
                s += so.lq[at(r, a)] * so.q_tmp[b * q + r];
            }
            so.s_mat[row + b] = if a == b {
                1.0 - weight * s
            } else {
                -weight * s
            };
        }
    }
    if !fit::factor(&so.s_mat, q, &mut so.ls) || !(0..q).all(|i| so.ls[at(i, i)] >= 1e-6) {
        return;
    }
    // 4. `W = L_S⁻¹ L_Qᵀ`, `Q~_pre = Wᵀ W` (guaranteed symmetric PSD).
    for c in 0..q {
        let col = &mut so.q_tmp[c * q..(c + 1) * q];
        for (r, dst) in col.iter_mut().enumerate().take(c + 1) {
            *dst = so.lq[at(c, r)];
        }
        for dst in &mut col[c + 1..q] {
            *dst = 0.0;
        }
        fit::forward(&so.ls, col);
    }
    so.q_pre.clear();
    so.q_pre.resize(qq, 0.0);
    for a in 0..q {
        let wa = &so.q_tmp[a * q..(a + 1) * q];
        let row = at(a, 0);
        for b in 0..=a {
            let wb = &so.q_tmp[b * q..(b + 1) * q];
            so.q_pre[row + b] = wa.iter().zip(wb).map(|(u, v)| u * v).sum();
        }
    }
    // 5. `B~' = L⁻ᵀ U~'` in place, then `B~_pre = B~' (I_q + w M_{u~} Q~_pre)`.
    fit::half_solve_cols(l, &mut so.u_mat, m, fit::Half::Backward, &mut so.lanes);
    for b in 0..q {
        for a in 0..q {
            let mut s = 0.0;
            for r in 0..q {
                let m_ar = if a >= r {
                    so.m_ut[at(a, r)]
                } else {
                    so.m_ut[at(r, a)]
                };
                let q_rb = if r >= b {
                    so.q_pre[at(r, b)]
                } else {
                    so.q_pre[at(b, r)]
                };
                s += m_ar * q_rb;
            }
            so.q_tmp[b * q + a] = if a == b { 1.0 + weight * s } else { weight * s };
        }
    }
    so.b_pre.clear();
    so.b_pre.resize(q * m, 0.0);
    for b in 0..q {
        let dst = &mut so.b_pre[b * m..(b + 1) * m];
        for a in 0..q {
            let cab = so.q_tmp[b * q + a];
            let src = &so.u_mat[a * m..(a + 1) * m];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += cab * s;
            }
        }
    }
    // 6. Subtract prior share `B~_preᵀ P B~_pre`, scale by `scale_pre`, apply
    //    the shared cut-variance cap `H_CUT` and a PSD diagonal congruence
    //    `D Σ~_pre D` on gap coordinates `c ≥ 1` so stale `G_pre` on a rapidly
    //    shrinking gap never blows up `Δv_c / d_c`, and read `v_j` and
    //    cancellation-free `Δv_c = v_c − v_{c−1}`.
    prior.bilinear(
        link,
        theta,
        beta,
        &mut so.cats,
        &so.b_pre,
        m,
        &mut so.bilin,
        &mut so.p_quad,
    );
    for (q_v, &p_v) in so.q_pre.iter_mut().zip(&so.p_quad) {
        *q_v = scale_pre * (*q_v - p_v);
    }
    if !so.q_pre.iter().all(|v| v.is_finite()) {
        return;
    }
    // Raw cut variances to find the shared scalar clamp `alpha`.
    let mut v_cur = so.q_pre[at(0, 0)].max(0.0);
    let mut v_max = v_cur;
    for c in 1..q {
        let row = at(c, 0);
        let off: f64 = so.q_pre[row..row + c].iter().sum();
        v_cur = (v_cur + so.q_pre[row + c] + 2.0 * off).max(0.0);
        v_max = v_max.max(v_cur);
    }
    if !(v_max > 0.0 && v_max.is_finite()) {
        return;
    }
    let v_max_clamped = v_max.min(refit_rule::H_CUT);
    let alpha = (refit_rule::H_CUT / v_max).min(1.0);
    if alpha < 1.0 {
        for v in &mut so.q_pre {
            *v *= alpha;
        }
    }
    so.v_cut.clear();
    so.v_cut.resize(q, 0.0);
    so.dv_cut.clear();
    so.dv_cut.resize(q, 0.0);
    so.gam.clear();
    so.gam.resize(q, 1.0);
    so.v_cut[0] = so.q_pre[at(0, 0)].max(0.0);
    for c in 1..q {
        let row = at(c, 0);
        let a_c = so.q_pre[row + c];
        let b_c = 2.0
            * so.q_pre[row..row + c]
                .iter()
                .zip(&so.gam[..c])
                .map(|(s, g)| s * g)
                .sum::<f64>();
        let d_c = theta[c] - theta[c - 1];
        let v_scale = (so.v_cut[c - 1] + d_c * v_max_clamped).min(v_max_clamped);
        let cap = v_scale * d_c;
        let g = if d_c > 0.0 && cap.is_finite() {
            let mut g = 1.0_f64;
            if a_c > cap {
                g = g.min((cap / a_c).sqrt());
            }
            let dv_at_g = g * (g * a_c + b_c);
            if dv_at_g.abs() > cap {
                let bound = g * a_c.abs() + b_c.abs();
                if bound > 0.0 {
                    g = (cap / bound).min(g);
                }
            }
            g
        } else {
            0.0
        };
        so.gam[c] = g;
        let dv = g * (g * a_c + b_c);
        let raw = so.v_cut[c - 1] + dv;
        if raw >= 0.0 {
            so.v_cut[c] = raw;
            so.dv_cut[c] = dv;
        } else {
            so.dv_cut[c] = -so.v_cut[c - 1];
            so.v_cut[c] = 0.0;
        }
    }
    let v_max2 = so.v_cut.iter().copied().fold(0.0_f64, f64::max);
    if !(v_max2 > 0.0 && v_max2.is_finite()) {
        return;
    }
    if v_max2 > refit_rule::H_CUT {
        let s = refit_rule::H_CUT / v_max2;
        for v in &mut so.v_cut {
            *v *= s;
        }
        for dv in &mut so.dv_cut {
            *dv *= s;
        }
    }
    // 7. Assemble `b_γ = Σ_c Δp_c s_{γ, c}` with cancellation-free `Δp_c` and
    //    subtract `w b_γ` from `g`.
    so.fp_cut.clear();
    for (j, &tj) in theta.iter().enumerate() {
        so.fp_cut.push(cats.density_deriv_at(link, j, tj - eta));
    }
    so.b_shift.clear();
    so.b_shift.resize(q, 0.0);
    let mut b_eta = 0.0;
    for c in 0..=q {
        if !cats.scored(c) {
            continue;
        }
        let dp = if c == 0 {
            0.5 * so.fp_cut[0] * so.v_cut[0]
        } else if c == q {
            -0.5 * so.fp_cut[q - 1] * so.v_cut[q - 1]
        } else {
            let fp_a = so.fp_cut[c - 1];
            let fp_b = so.fp_cut[c];
            let dfp = fit::density_deriv_diff(link, theta[c - 1] - eta, theta[c] - eta, fp_a, fp_b);
            0.5 * (0.5 * (fp_b + fp_a) * so.dv_cut[c] + dfp * 0.5 * (so.v_cut[c] + so.v_cut[c - 1]))
        };
        if dp != 0.0 && dp.is_finite() {
            b_eta += dp * fit::score_gap(link, theta, eta, cats, c, dp, &mut so.b_shift);
        }
    }
    if so.b_shift.iter().all(|v| v.is_finite()) && b_eta.is_finite() {
        for (gi, &si) in g[..q].iter_mut().zip(&so.b_shift) {
            *gi -= weight * si;
        }
        let w_be = weight * b_eta;
        for (gi, &xi) in g[q..].iter_mut().zip(x) {
            *gi -= w_be * xi;
        }
    }
}

/// The standard error of a threshold's level on the log-odds scale at or
/// under which the rows place it for the start to commit: `glm`'s level
/// rule, a quarter.
const LEVEL_SE_CUT: f64 = 0.25;

/// Whether the learned rows place every class's share and every
/// threshold's level to `cut` (the module docs, *Serving*), `glm`'s
/// binomial level rule on each class's own binomial and each threshold's
/// cumulative one: with `w` the weight in the class, or in the classes at
/// or below the threshold, `W` all of it and `w2` the weights' squares, the
/// effective counts `m = w W/w2` and `M = W²/w2` give the log-odds of the
/// share an exact (trigamma) variance of about
///
/// ```text
/// 1/(m − ½) + 1/(M − m − ½) ≤ cut²
/// ```
///
/// so a class or a threshold with no row on one side, or a single event,
/// is never placed: a class listed that no row takes, first, middle or
/// last, withholds the coefficients for as long as no row takes it, its
/// share the prior's alone (`glm`'s binomial with no event is not identified for its
/// life).
fn levels_placed(class_w: &[f64], w2: f64, cut: f64) -> bool {
    let total: f64 = class_w.iter().sum();
    if !(total > 0.0 && total.is_finite() && w2 > 0.0) {
        return false;
    }
    let scale = total / w2;
    let need = cut * cut;
    let all = total * scale;
    // Each class's own binomial: a middle class no row takes is not
    // identified either, whatever the thresholds' cumulative shares say.
    let classes = class_w.iter().all(|&w| {
        let (m1, m0) = (w * scale, (all - w * scale).max(0.0));
        m1 > 0.5 && m0 > 0.5 && 1.0 / (m1 - 0.5) + 1.0 / (m0 - 0.5) <= need
    });
    if !classes {
        return false;
    }
    let mut below = 0.0;
    let mut above = total;
    class_w[..class_w.len() - 1].iter().all(|&w| {
        below += w;
        above -= w;
        let (m1, m0) = (below * scale, above.max(0.0) * scale);
        // A threshold with no row on one side: the T1 case above.
        if !(m1 > 0.5 && m0 > 0.5) {
            return false;
        }
        1.0 / (m1 - 0.5) + 1.0 / (m0 - 0.5) <= need
    })
}

/// Each buffered row's leverage `v_i Σ_c p_c |L⁻¹s_c|²` at the fit, `l`
/// the factor of `H = G + P` (the module docs), read as `refit_rule`'s
/// rules read a fit's.
fn leverage(prob: &Problem<'_>, params: &[f64], l: &[f64]) -> Option<refit_rule::Leverage> {
    let q = prob.q;
    let (mut theta, mut cats, mut s) = (Vec::new(), Cats::default(), Vec::new());
    fit::thresholds_into(&params[..q], &mut theta);
    let beta = &params[q..];
    let (mut h_max, mut edf, mut hi, mut s1, mut s2) = (0.0_f64, 0.0, 0usize, 0.0, 0.0);
    for i in 0..prob.n() {
        let v = prob.v[i];
        s1 += v;
        s2 += v * v;
        if v <= 0.0 {
            continue;
        }
        let (x, eta, _) = prob.row(i, beta);
        cats.eval(prob.link, &theta, eta);
        let mut h = 0.0;
        for c in 0..=q {
            if cats.p[c] > 0.0 {
                fit::full_score_gap(prob.link, &theta, eta, &cats, c, x, &mut s);
                fit::forward(l, &mut s);
                h += cats.p[c] * s.iter().map(|t| t * t).sum::<f64>();
            }
        }
        let h = (v * h).min(1.0);
        h_max = h_max.max(h);
        edf += h;
        if h > 0.5 * refit_rule::H_CUT {
            hi += 1;
        }
    }
    (s1 > 0.0 && s1.is_finite() && h_max.is_finite()).then_some(refit_rule::Leverage {
        h_max,
        edf,
        hi_count: hi,
        n_kish: s1 * s1 / s2,
    })
}

impl OnlineModel for Ordinal {
    /// The start's wait: no batch fit is installed.
    #[inline]
    fn own_reason(&self) -> Reason {
        if self.start.installed {
            Reason::None
        } else {
            Reason::NotIdentified
        }
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.push(self.w_label);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &[self.w_label]);
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&[self.w_label], out)
    }

    fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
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
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        let lam = self.cfg.decay.factor(d_clock);
        let n_eff = self.w_sum;
        let mut work = std::mem::take(&mut self.work);
        let gated = !self.read(x, self.cfg.min_weight, &mut out.pred, &mut work);
        self.work = work;
        self.work.predict_l.clear();
        if gated {
            out.withhold(Reason::NotIdentified);
        }
        // Age the state by the row's clock step.
        if lam != 1.0 {
            self.work.read_ok = false;
            for g in &mut self.gram {
                *g *= lam;
            }
            self.pull = lam * self.pull + (1.0 - lam);
            for c in &mut self.class_w {
                *c *= lam;
            }
            self.class_w2 *= lam * lam;
            self.w_d2 *= lam * lam;
            // The ridge ages once the start has committed: its tries hold
            // it whole, as their batch fits do.
            if self.start.done {
                self.ridge_age *= lam;
            }
            if !self.start.done {
                let s = &mut self.start;
                s.decay *= lam;
                for g in s.frozen_gram.iter_mut().chain(&mut s.frozen_score) {
                    *g *= lam;
                }
                self.renormalize();
            }
        }
        let label = self.label(y);
        if let Some(c) = label.filter(|_| weight > 0.0) {
            let (given, o) = split(&self.cfg, x);
            if self.forgets(lam, weight) {
                self.restart();
            } else if self.start.installed && self.dead() {
                // A fit no row can move, counted as a failed solve.
                self.solve_failures += 1;
                self.restart();
            }
            let mut near = std::mem::take(&mut self.work.near);
            let xf = self.about.near(given, &mut near);
            let held = lam * self.w_label;
            let steps = self.start.installed;
            self.work.read_ok = false;
            let scale_pre = if steps {
                // The prior at the last step, and pre-row variance multiplier
                // `u_pre * rho_pre`, before the row updates weights or moments.
                let unit_old = self.unit();
                self.prior_grad(unit_old, true);
                let sp = if held > 0.0
                    && held + weight != weight
                    && self.w_d2 > 0.0
                    && self.class_w2 > 0.0
                {
                    let rho = (self.w_d2 / held).min(1.0);
                    (self.class_w2 / self.w_d2) * rho
                } else {
                    unit_old
                };
                if sp.is_finite() && sp > 0.0 {
                    sp
                } else {
                    unit_old
                }
            } else {
                0.0
            };
            let unit = crate::own_size::learn(&mut self.own_size, 1, 0, held, weight, late);
            self.learn_moments(xf, o, held, weight);
            self.class_w[c] += weight;
            self.class_w2 += weight * weight;
            // `Σ λ^2a w`: the weight handed holds one `λ^a` of a late row.
            self.w_d2 += crate::own_size::aged(weight, late);
            if steps {
                self.step_fit(xf, o, c, weight, unit, scale_pre);
            }
            if !self.start.done {
                let m = self.cfg.n_params();
                let s = &mut self.start;
                s.rows.extend_from_slice(given);
                if self.cfg.offset {
                    s.rows.push(o);
                }
                s.rows.extend_from_slice(&[c as f64, weight, s.decay]);
                if s.tried > 0 && s.learned == refit_rule::midway(s.tried) {
                    s.decay_mid = s.decay;
                }
                s.learned = s.learned.saturating_add(1);
                // A try at each doubling of the learned rows, and one where
                // the buffer fills its room, which slides it while its
                // replay refuses (the module docs).
                let next = if s.tried == 0 {
                    refit_rule::first_check(m, u32::MAX)
                } else {
                    refit_rule::next_check(s.tried, u32::MAX)
                };
                let doubling = s.learned >= next;
                let room = self.buffered() + self.frozen_room() >= self.cfg.room_rows();
                if doubling || room {
                    self.try_start(doubling, room);
                }
            }
            self.work.near = near;
            // Before a fit is installed the start's tries read the test.
            if self.start.installed {
                self.settle_levels();
            }
        }
        self.w_sum = lam * self.w_sum + weight;
        let carried = label.is_some();
        self.w_label = lam * self.w_label + if carried { weight } else { 0.0 };
        if self.kish.is_on() {
            self.kish.age(|_| carried, lam, weight);
        }
        out.n_eff = n_eff;
        out.extra = None;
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
        let mut pred = Vec::new();
        let cached = self.work.read_ok.then_some(self.work.read_l.as_slice());
        let gated = crate::scratch::lend(&PREDICT_WORK, |scratch| {
            !self.read_with_factor(x, self.cfg.min_weight, &mut pred, cached, true, scratch)
        });
        let mut out = Step {
            pred,
            n_eff: self.w_sum,
            ..Step::default()
        };
        if gated {
            out.withhold(Reason::NotIdentified);
        }
        out
    }

    fn grown_bytes(&self) -> Option<u64> {
        Some(self.buffer_bytes() + 8 * self.about.numbers() as u64)
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn state(&self) -> State {
        State::new(ModelState::Ordinal(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Ordinal(m) => {
                let m = (**m).clone();
                crate::model::check_cfg(KIND, m.cfg.validate())?;
                m.check_restored()?;
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: KIND,
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        1
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }
}

#[cfg(test)]
#[path = "ordinal/serving_tests.rs"]
mod serving_tests;

#[cfg(test)]
#[path = "ordinal/restore_tests.rs"]
mod restore_tests;

#[cfg(test)]
#[path = "ordinal/levels_tests.rs"]
mod levels_tests;

#[cfg(test)]
#[path = "ordinal/equality_tests.rs"]
mod equality_tests;

#[cfg(test)]
#[path = "ordinal/config_tests.rs"]
mod config_tests;

#[cfg(test)]
#[path = "ordinal/accessor_tests.rs"]
mod accessor_tests;

#[cfg(test)]
#[path = "ordinal/moment_tests.rs"]
mod moment_tests;

#[cfg(test)]
#[path = "ordinal/start_tests.rs"]
mod start_tests;

#[cfg(test)]
#[path = "ordinal/step_tests.rs"]
mod step_tests;
