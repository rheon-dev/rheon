//! Multinomial (softmax) logistic regression fitted online: the class of a
//! row among `C` unordered classes from its features, statsmodels' `MNLogit`
//! and scikit-learn's `LogisticRegression` one row at a time.
//!
//! **The model.** Each class `c` has coefficients `β_c` on `x̃ = [1, x]`
//! (`x̃ = x` without an intercept), each row may carry a known offset `o_c`
//! for each class (a utility the features do not explain, 0 without one),
//! and
//!
//! ```text
//! z_c = β_c'x̃ + o_c,     p_c = e^{z_c} / Σ_d e^{z_d}
//! ```
//!
//! The softmax reads only the classes' differences, so the coefficients are
//! kept on the plane `Σ_c β_c = 0` (scikit-learn's symmetric form; the
//! ridge's own optimum lies there): statsmodels' `MNLogit` reports `β_c −
//! β_0`, the same fit against the first class. An offset the same for
//! every class cancels, and one the same on every row is an intercept's;
//! only one that moves with the row and the class tells the fit anything.
//!
//! **The prediction** is each class's probability `p_c` and the most
//! probable class (the first on a tie), read before the row is learned (out
//! of sample by construction).
//!
//! **The information.** A row's Fisher information is `(diag p − pp') ⊗
//! x̃x̃'`, singular along the classes' common shift. The recursion keeps it
//! in the first class's frame, the coordinates `θ_c = β_c − β_0` of the
//! classes after the first (statsmodels' `MNLogit`'s), where it is `(diag
//! p₋ − p₋p₋') ⊗ x̃x̃'` over `f = (C − 1) k̃` coordinates (`p₋` those
//! classes' probabilities), positive definite: block `(a, b)` holds `w
//! p_a(1[a = b] − p_b) x̃x̃'`. A step there moves `β_c` by `Δθ_c` (`Δθ_0 =
//! 0`), centred.
//!
//! *Not a cheaper information.* The recursion's step is `H_t⁻¹ s_t`, a
//! stochastic approximation with gain `H_t⁻¹`; with any other gain `Γ_t ≈
//! A/t` it is still consistent, but its error's covariance is `A`-weighted,
//! so it sits a fixed share of a standard error from the batch fit of the
//! same rows however many rows come, and only `A = H⁻¹` (Newton's gain)
//! closes that gap. Two cheaper informations were measured against the
//! batch fit of the same rows (3 features, 5 or 6 seeds, the start a batch
//! fit at `4C(k + 1)` rows):
//!
//! - Böhning's (1992) bound `diag p − pp' ≤ ½(I − 11'/C)`, one `k̃ × k̃` Gram
//!   for every class: at equal probabilities its gain is `2/C` of Newton's,
//!   under the `1/2` below which the error falls slower than the root of the
//!   rows; it ended 7.8 to 25 of statsmodels' standard errors from the batch
//!   fit at two classes, 39 to 65 at three and 13 to 18 at ten.
//! - Each class's diagonal block alone, `C` Grams of `p_c(1 − p_c) x̃x̃'`
//!   scaled by `C/(C − 1)` (exact at two classes and at equal
//!   probabilities): the mean gap a coefficient held at 0.12 to 0.15 of a
//!   standard error at three classes and 0.14 to 0.18 at five from 5,000 to
//!   40,000 rows, the worst 0.4 and 0.9, where the full information's fell
//!   from 0.075 to 0.055 and from 0.074 to 0.046.
//!
//! **The recursion.** Each learned row's information enters `G` at the fit
//! that scored it, and the fit takes one Newton step a row, its length
//! exact (below). Row `t`, class `y`, weight `w`, decay `λ`, in the first
//! class's frame:
//!
//! ```text
//! G ← λ G + w (diag p₋ − p₋p₋') ⊗ x̃x̃'                p at the fit before the row
//! g = w (e_y − p − ½ μ''[V_pre]) ⊗ x̃ + ∇π_t − ∇π'_t
//! Δθ = (G + P_t)⁻¹ g₋,    β_c ← β_c + t Δθ_c (Δθ_0 = 0),    β ← β − mean_c β_c
//! ```
//!
//! `g₋` the classes' after the first (each coordinate of `g` sums to 0 over
//! the classes, so they are its gradient in the frame), `∇π_t` the prior's
//! gradient (below) as the row leaves it and `∇π'_t` the last step's as the
//! decay has left it: the past rows' score, zero at the last step's fit,
//! decays by `λ` while the step re-reads the prior, so the step's gradient
//! is the decayed objective's own. The second-order debiasing term
//! `−½ w μ''_c[V_pre] x̃` corrects the `O(1/n)` Jensen attenuation bias of
//! plugging the pre-row estimate `β̂_{t−1}` into the nonlinear softmax mean:
//! `μ''_c[V] = p_c (v_c − Σ_k p_k v_k)` with `v_c = (e_c − p)' V (e_c − p)`
//! sums to zero over classes, matches `glm`'s binomial term at `C = 2`,
//! scales uniformly so `max_c v_c ≤ 1/16` (preserving class symmetry), and
//! reads the pre-row contrast covariance `V_pre` from the step's Cholesky
//! factor via a `(C − 1) × (C − 1)` Woodbury identity in zero extra state
//! bytes. `P_t` is the prior's information. The
//! step factors `G + P_t`, `f³/6` multiply-adds a row. Without decay the fit
//! tends to the penalized maximum likelihood fit of the rows; under a
//! half-life it follows the maximum likelihood fit of the rows at their
//! decayed weights `w λ^age`, the prior there only where a class has too
//! little weight of its own (below). It is one pass, so at a short half-life
//! it is near that maximum and not at it: at 4 even classes and 10 features
//! an excess log loss of 0.065 nats against the batch fit's 0.063 at a
//! half-life of 100 rows, 0.30 against 0.24 at 20 and 0.72 against 0.41 at
//! 5; with the slopes five times as large, at 20 rows, 0.14 against 0.29.
//!
//! **The exact step.** The Newton direction `Δ` is kept and its length `t
//! ∈ (0, 1]` taken where the row's own log-likelihood, the prior's
//! pseudo-rows' and the past rows' quadratic `t g_past'Δ − ½ t² Δ'(λG + the
//! rest of P)Δ` stop rising along it:
//!
//! ```text
//! ψ(t) = w ln p_y(β + tΔ; x) + Σ_c κ_c ln q_c(β + tΔ) + t (g − w s_y − Σ κ_c s_c(x̄))'Δ − ½ t² h0
//! h0   = Δ'(λG)Δ + (R m − K) Δ'I(x̄)Δ + Σ ridge Δ²
//! ```
//!
//! concave in `t`, `ψ'(0) = g'Δ` and `ψ''(0) = −Δ'HΔ`, so `t = 1` wherever
//! the Newton step is already right, which on ordinary rows it is to three
//! digits. Without it the step had no guard: after the weight had decayed
//! to a fraction of a row, a row scored at a fit saturated against it has
//! no information and a score of 1, so the step was `1/(λG)`, and the fit
//! never came back (a half-life of 200 rows, a gap of 15 half-lives or
//! more and a surprising first row after it: 7 streams of 8 ran to log
//! losses of 450 and coefficients of `1e7`). Each evaluation is two
//! softmaxes over the classes' scores, `O(C)`.
//!
//! **A history of less than one row.** On a row of weight `w` that teaches
//! it, once a try of its start has run, where the rows it has learned, aged
//! by the row's decay, weigh less than one of their own and less than the
//! row, `λ W < m` and `λ W < w` (`m` the rows' own mean weight, the prior's
//! [`crate::own_size`]; `glm`'s line), the model starts again as
//! [`Multinomial::new`] starts it -- the information, the coefficients, the
//! class weights, the features' moments, the prior's age -- and learns the
//! row as its first, its start armed again. The second clause reads the
//! history in the weights' own units, so no reading of `m` makes a fit of
//! many light rows read as none; where it fails the row moves the moments by
//! at most half, as every stream's second row does. The
//! row's prediction is the held fit's: it was made before the row's class
//! was known. A fit of less than one row of weight is a fit of nothing, and
//! every reason the start guards its first rows holds again: the spreads
//! the ridge reads collapse with the weight, the step reads its pull to the
//! fits before as the rows' information, and a fit saturated against the
//! next row absorbs it (gaps of 12 half-lives or more latched 1 to 7
//! streams of 8 without it). The line counts no rows and no gap: a gap of
//! the clock and a stretch of null labels are the same condition. It is
//! read while the start waits too, once a try has run: a try's fit is
//! installed and may be served, and a buffer aged under one row is a buffer
//! of nothing. Before the first try a history of less than one row is what
//! the start's guards are for (every stream's second row has one) and
//! nothing is served, so it is not read there; read from the second
//! buffered row instead, a dense stream at a half-life under 1.44 rows
//! would start again on every other row and never try. A stream whose
//! history before each labelled row is always under one row (dense at a
//! half-life under about 1.44 rows, or one label in ten at a half-life of
//! 5) never holds one: it buffers, tries once, starts again on the next
//! row, and serves nothing, its state bounded by its first try's rows.
//!
//! **The prior** keeps every fit's likelihood bounded and its maximum
//! unique, whatever the rows: pseudo-rows at the learned rows' mean row
//! `x̄` (and mean offsets), and a ridge `R m s_i β_ci²/2` on each class's
//! slope `i`, `s_i` its feature's spread about its mean (decayed as the
//! rows are; `10⁻⁶` of its mean square at least, and 1 for a feature 0 on
//! every row), `R` the `ridge`, `m` the weights' own size. Its two parts do
//! different jobs, so they decay differently:
//!
//! ```text
//! κ_c = max(R m/C − m_c, 0)                 the pseudo-rows of class c, a floor on its weight
//! π(β) = Σ_c κ_c ln q_c(β) − a Σ_c Σ_i R m s_i β_ci²/2,    q = p(x̄)
//! a ← 1 at a batch fit and a restart,   a ← λ a on each aged row once the start is over
//! ```
//!
//! `m_c` the class's decayed learned weight. The pseudo-rows are a floor:
//! a class holding `R/C` of a row of its own has none, so a fit whose
//! classes are all present is the likelihood's alone, and an empty class
//! has `R/C` rows' worth, enough to hold its intercept finite and its
//! probability at the share the floor gives it rather than at zero. A class
//! going quiet slides from one to the other as its weight decays. The
//! ridge holds the slopes while the rows cannot (classes the features
//! separate at the start), whole at every batch fit, and fades as a row at
//! the stream's start does (`glm`'s penalty). Without decay `a` stays 1 and
//! the ridge is a share `R/n` of the rows that falls as they come. A prior
//! that did not decay stayed `R` rows beside the `h/ln 2` rows of weight a
//! half-life `h` holds: at half-lives of 100 and 300 rows it held the fit
//! 0.5 and 0.3 of a standard error from the decayed likelihood's maximum
//! in the mean, 1.9 and 1.3 with the slopes doubled, the slopes at 0.75 to
//! 0.9 of the maximum's.
//!
//! The matrix a step solves with keeps the prior whole: `R m` pseudo-rows'
//! information `R m (diag q₋ − q₋q₋') ⊗ x̄̃x̄̃'` and the ridge's `(I −
//! 11'/C) ⊗ diag(R m s)` on the slopes, so it is never singular in a
//! direction the rows have left. What fades is the gradient, which decides
//! where the fit goes; the matrix decides how far one row moves it and what
//! the gate reads. For the softmax the pseudo-row's own curvature is the
//! same for every class, `−∇² ln q_c = (diag q − qq') ⊗ x̄̃x̄̃'`, so the
//! top-up's curvature is this matrix's too. Placing the pseudo-rows at the
//! mean row `x̄` is the unique `O(k)`-state location that keeps the prior
//! globally concave (using the marginal log-share `ln p̄_c` over past rows
//! instead subtracts `Cov(s_c)` from the information and loses concavity).
//!
//! **The start** (a batch fit of the first rows, then the recursion from
//! it). The first learned rows are kept and fitted to convergence (below),
//! tried at `max(2f, 16)` learned rows (`f = (C − 1) k̃`), then at each doubling,
//! and where the buffer fills the room `max_state_bytes` gives it
//! (`refit_rule`'s module docs). A try at a doubling installs its converged
//! fit and the rows' information at it, so the rows to the next try are the
//! recursion's from it, and commits -- the buffer freed, the one pass on
//! its own from then -- where the data determine the fit, read from its
//! information `H = G + P` (`P` the batch objective's own curvature, the
//! top-up's `K = Σ κ_c` pseudo-rows and the ridge):
//!
//! - every row's leverage `h_i = v_i tr((M_i ⊗ x̃_i x̃_i') H⁻¹)` at most 1/16
//!   and the rows 16 a degree of freedom (or the bulk's rule),
//!   `refit_rule`'s `Leverage::settled`, read in the first class's frame
//!   (`M_i = diag p₋ − p₋p₋'`), and the prior holding at most 1/16 of any
//!   coordinate the rows touch, `max_e [H⁻¹P]_ee ≤ 1/16`;
//! - every class's level placed to a quarter of a standard error on the
//!   log-odds scale (the level rule below at `1/4`). A class the rows
//!   rarely take leaves every leverage small while one more row of it would
//!   move its intercept by a standard error;
//! - and the recursion run since the last try within a quarter of a
//!   standard error of the try's batch fit `b`: `L² = (b_rec − b)'H(b)(b_rec
//!   − b)/u ≤ 1/16` on the exact information `H` (a product with the rows,
//!   no matrix), `u = Σv²/Σv` the weights' own size, so the first try
//!   never commits. The ridge is whole (`a = 1`) until the commit, so the
//!   recursion and the batch fit read the same objective: the recursion's
//!   is `λ L_{t−1} + ℓ_t + ridge`, its last step's ridge aged with the
//!   rows, so each step adds the ridge's gradient back at `1 − λ`. Ageing
//!   the ridge in the recursion and not in the batch fit read the ridge's
//!   fade as the recursion's error: 0.6 to 2.7 at twice the slopes and
//!   half-lives of 100 and 300 rows, where it is 0.2 to 0.5;
//! - or, in place of all three, the decay's plateau: the rows of the last
//!   try faded to 7.5% of their weight, the fade spread over the rows since
//!   (`refit_rule::plateaued`). More rows then add nothing: under a
//!   half-life the rows' Kish count stops near `2h/ln 2`, and where that is
//!   under what the level rule asks the start would otherwise wait for the
//!   room, a byte cap acting as a count of rows (half-lives of 5 to 20 rows
//!   waited 5,461 rows, then served the fit they had withheld; at 2 to 3.5
//!   rows the room was never reached, and nothing was ever served).
//!
//! No count of rows enters any rule. What is served is the gate's business
//! (*Serving*), not the commit's.
//!
//! **The slide.** A buffer that fills its room with its replay not passed
//! at the last doubling is not committed whatever its rows say: its oldest
//! rows (enough to leave a quarter of the usable post-freeze room free,
//! [`refit_rule::slide_block`]) are frozen at a Firth (1993) bias-reduced
//! expansion center `b_z` (three damped Newton steps from the try's fit,
//! countering high-dimensional logistic MLE inflation in zero extra state
//! bytes), each row's information `v I` and score `v s` there summed, in the
//! first class's frame, into
//!
//! ```text
//! G_f = Σ v I,    h_f = Σ (v I θ_z + v s)
//! ```
//!
//! and freed; every later batch fit maximizes the rows held beside the
//! quadratic `h_f'θ − ½ θ'G_f θ` that stands for the frozen ones (decayed
//! as their weights are), starting from the recursion's fit. The softmax
//! log-likelihood is concave, so the quadratic stands for the rows it
//! replaces near the fit, as under `glm`'s logit. While the buffer slides a
//! try at a doubling commits on its replay alone, or at the plateau, and
//! installs `G = G_f + Σ v I` over the rows held; the room's tries between
//! doublings commit where the last doubling's replay passed, and otherwise
//! slide again. Committing at the room instead left the fit 0.2 to 0.6 of
//! a standard error from the batch fit of the same rows at 20 to 60
//! features, where a room large enough for the rules left 0.06 to 0.15.
//! The frozen sums take `f(f + 1)/2 + f` numbers within the room beside the
//! rows held; where they and a first try's rows do not fit in it, the room
//! commits the try's fit as it stands. The room is reached at most once a
//! start with its replay not passed, said once by the bank and counted in
//! `summary()`'s `refit_at_room`.
//!
//! **Serving** is split from the commit, and is read at each row. The
//! probabilities and the class open and shut together: a row is served
//! where a batch fit has been installed and what its probabilities are
//! expected to cost is within `max_se² / 8` nats (`max_se` 1 by default,
//! `glm`'s); it is withheld as `not_identified` otherwise, and still
//! learned. The coefficients have a stricter test of their own.
//!
//! *The contrasts.* Each `z_a − z_b` at the row has the gradient `v_ab =
//! (e_a − e_b) ⊗ x̃` in the first class's frame (`e_0 = 0`), and its error
//! is read as `glm` reads its linear predictor's, from the fit's
//! information `H = G + P`,
//!
//! ```text
//! s_ab² = u (r q_ab + (1 − r) b_ab'P b_ab),    b_ab = H⁻¹v_ab,  q_ab = v_ab'b_ab
//! r = d/W,  u = Σw²/d,                          d = Σ λ^(2 age) w
//! ```
//!
//! the penalized fit's error averaged over the prior the penalty states:
//! under decay the scores' covariance is `r G` and the prior adds its
//! squared bias whole, at the weights over their own size `u`, so no factor
//! on every weight moves it. At two classes it is `glm`'s binomial
//! `se_eta`. `H` is read as the last step formed it, `P` at the fit before
//! that step, so the gate costs `C − 1` triangular solves a read (twice
//! that under decay) and no factor of its own; a read whose state has moved
//! since (a row that aged it without a step, a state loaded from a file)
//! forms the same matrix from the state, to the bit.
//!
//! *Their cost to the row.* With `π_c = max(w_c, R m/C) / Σ_c max(w_c, R
//! m/C)` the class's share of the learned weight, the prior's own row under
//! each, and over the pairs of classes
//!
//! ```text
//! m = p_a + p_b,   ℓ = |z_a − z_b|,   t = max(ℓ − s_ab, 0)
//! r = m² e^−t/(1 + e^−t)²,   c = max(p_a p_b, min(π_a, π_b) m)
//! E_row   = ½ Σ_{a<b} (min(r, c) v_ab + r (s_ab² − v_ab))
//! E_share = ½ Σ_{a<b} π_a π_b s_ab²
//! ```
//!
//! `E_row` is the row's expected excess log loss, each pair weighed one
//! standard error nearer to even odds, where the fitted probabilities of a
//! thin fit are overconfident. `v_ab` is the part of `s_ab²` the two
//! classes' intercepts have were the slopes known, the same expression of
//! `H`'s and `P`'s intercept blocks (`(C − 1)²`, one small factor, read
//! where a share can cap a pair, `p_a + p_b > 4 min(π_a, π_b)`):
//! a class's count places that part, so it is weighed at most at the
//! classes' share, and the slopes' part never is (`class_risk.rs`). [`ClassSeGate::Probability`] holds it alone to `max_se²
//! / 8`, and [`ClassSeGate::Link`], the default, `E_share` too: the
//! contrasts' errors weighed by how much of the stream each touches, so a
//! row the features place sharply is withheld while its log-odds are
//! unsure. At two classes of even share that is `s <= max_se`. A row that
//! departs from a feature of no spread over the learned rows is withheld:
//! that slope's ridge `R m s_i` has no scale.
//!
//! Holding every contrast and every class's share to `max_se` instead
//! withheld every row while one class was rare or had stopped coming, though
//! the rows' probabilities were sound: at 4 classes, one of them 0.1% of the
//! rows, and a half-life of 100 rows it served 1.5% of rows, where this
//! serves 98.6% at an excess log loss of 0.011. The fitted weight `p_a p_b`
//! instead of the robust one opened on the overconfident rows of overfitted
//! fits: at 4 even classes, 10 features and a half-life of 5 rows it served
//! 3.7% of rows at 1.56 nats.
//!
//! *What it does not see* is a change of regime: a class's first rows after
//! the fit has settled without it, or a signal that dies. A class listed
//! that no row has taken is served at the share the prior gives it.
//!
//! *The coefficients* are log-odds, and a class the rows do not place has
//! none, so they are reported ([`Multinomial::reports`]) where a batch fit
//! is installed and the learned rows place every class's share: with `w_c`
//! the weight of class `c`, `W` all of it and `Σw²` the weights' squares,
//! the effective counts `n = w_c W/Σw²` and `N = W²/Σw²` give each class's
//! binomial `glm`'s level rule
//!
//! ```text
//! 1/(n − ½) + 1/(N − n − ½) ≤ max_se²,       n, N − n > ½
//! ```
//!
//! (the exact, trigamma, variance of the log-odds of the share), which no
//! single row on one side meets.
//!
//! **The batch fit**: Newton's method on the penalized log-likelihood `Σ_i
//! v_i ln p_{y_i} + π` (with `a = 1`), each direction `H⁻¹g` solved on the
//! plane by conjugate gradients on the exact information (a product with
//! the rows a pass, `C k̃` numbers a row) preconditioned by each class's
//! diagonal block, `Ĥ_c = (C/(C − 1)) Σ v p_c(1 − p_c) x̃x̃'` with the
//! prior's part. For one row `diag p − pp'` is the Laplacian of the
//! complete graph on the classes with edge weights `p_c p_d`, and its
//! diagonal its degrees, so on the directions the blocks hold apart from
//! the null one the full information lies within `[(C − 1)/C, 2(C − 1)/C]`
//! of `Ĥ` (each nonzero eigenvalue of `I + diag(r) − qq'`, `r_c = p_c/(1 −
//! p_c)`, `q_c² = r_c`, is at least 1 by interlacing, and they sum to `C`).
//! Each step is halved until the objective does not fall, from the last
//! try's fit, or at the first try from no slopes and the intercepts at the
//! classes' log shares, each at least its floor `R m/C`. It stops at a
//! Newton decrement `g'H⁻¹g` below `10⁻²⁰` of the rows' weight, or where
//! its step no longer moves it at a decrement below `10⁻¹⁰` of it
//! (converged), or after 100 passes (not converged, counted in
//! `solve_failures`, and tried again at the next doubling; at the room an
//! unconverged try is never installed — the last converged recursion fit is
//! committed if one exists, otherwise the oldest buffered rows are dropped
//! while the model withholds).
//!
//! **Far from 0.** `G` holds a feature's products as given, and the part of
//! them that places its slope is what is left once the intercept is taken
//! out: a share `1/(1 + r²)` of the diagonal at `r` spreads from 0, less than
//! its rounding past some 1e7. So the model reads every feature about a
//! reference `ρ` near its rows, `x − ρ` wherever `x` stands above, one for
//! all the classes and 0 at first. Beside an intercept that is a change of
//! coordinates and no change of the fit: `β_c0 + β_c'x = (β_c0 + β_c'ρ) +
//! β_c'(x − ρ)`, and the prior reads the mean row and the spreads, which move
//! with it. A reference moves to its feature's mean where the learned mean
//! `m` about it and the spread `s` have `m² > 256 s`, 16 spreads
//! ([`crate::reference`]), read before each try of the start and after each
//! row a fit learns. What the state holds about the old one is carried by
//! `δ = fl(ρ + m) − ρ`, the change the rounded reference made: with `S` the
//! identity less `δ_i` times a class's level in the row of its slope `i`,
//!
//! ```text
//! G ← S G S',    h_f ← S h_f,    G_f ← S G_f S',    β_c0 ← β_c0 + β_c'δ,    m ← m − δ
//! ```
//!
//! A move loses at most `log2(257)` bits and leaves `m = 0`, so moves do not
//! chain. A feature of one value is a column of zeros from the start's first
//! try. A stream on which the test never passes holds no reference and its
//! numbers are as they were without one. The buffer keeps its rows as they
//! came; a try reads a copy about the references. The coefficients are
//! reported at the features' own 0, `β_c0 − β_c'ρ`: at a level of `L` spreads
//! that intercept carries `L` times a slope's error and the rounding of a
//! number `L` long, which no prediction reads. Without an intercept a shift of
//! a feature is another model, so no reference is held, and the ridge there
//! reads `10⁻⁶` of a feature's mean square where the spread is less
//! (`SPREAD_FLOOR`); with one the floor is never the larger once a row's work
//! is done. A state saved before references were held has its sums about 0
//! and goes on from them, moved at its next learned row. At `r` spreads the
//! move leaves `1/(1 + r²)` of a slope's diagonal, and the rounding of `n` rows' sums is some `sqrt(n) ε` of it
//! ([`reference::rounding`]): past `r² = 1/(sqrt(n) ε)`, 5.6e6 spreads at
//! 20,000 rows and 2.1e6 at a million, what is left holds no digit, and can
//! be no information matrix at all. Such a feature's information is stated
//! again from the moments, which kept theirs: `s_i` times the levels', and 0
//! beside a feature whose product with it is within the rounding too. The
//! slope stays where it was, held as firmly as its rows held it, and moves as
//! new rows outweigh them. The same is done, the farthest feature first,
//! while `G + P` has no factor though it had one before the move. Where it
//! had none before, no step was being taken, and the information of a feature
//! past the rounding is set to 0 instead: new rows place the slope.
//!
//! **Decay** is `glm`'s: the information, the weights, the class weights
//! (their squares' sum and `d` by `λ²`), the buffered rows' weights, a
//! slide's frozen sums and, once the start is over, the ridge's age `a`
//! age by `λ` on every row.
//!
//! **Rows that teach nothing.** A row of weight 0, a null label or a class
//! outside the declared ones is predicted and learns nothing; it ages the
//! state by its clock step, which at the bank a row of weight 0 does not
//! take (hard rule 9).
//!
//! **The state**: the information, `f(f + 1)/2` numbers for `f = (C − 1)
//! k̃`, the coefficients and the fit the gate reads `P` at, `2 C k̃`, the
//! features' moments `2k` (and the offsets' means, `C` more), their
//! references where one is held, `k` more, the class weights `C`, and a few
//! weights: `8(f(f + 1)/2 + 2 C k̃ + 2k + C) + ~150` bytes, and `8k` with
//! references (20 features: 2.9 KB at two classes, 8.6 KB at three, 147 KB at
//! ten). Beside it the dense Cholesky factor of `G + P` the gate reads (`f²` numbers plus
//! its `f`-element diagonal and solver scratch) and the gate's solves,
//! `3(C − 1)f`, kept between rows in working memory and counted with the
//! buffer. Until the start commits, its
//! buffer: `k + 3` numbers a row (`k + C + 3` with offsets) and, once it
//! slides, the frozen sums, together within the room `max_state_bytes`
//! gives it, 256 KiB a group by default, as `glm`'s refit buffer;
//! `max_state_bytes` also bounds the information on its own. Bounded by the
//! model's shape and the cap, never by the stream's length. There is no
//! window: its sums would be each row's information at the fit that scored
//! it, so a window needs its rows refit on every row.
//!
//! **Math library.** The platform's `exp` and `ln`: the probabilities are a
//! continuous function of them. A comparison at their rounding decides an
//! outcome only in the start's rules and the batch fit's stop (`cand ==
//! params`), which a last bit moves only at a tie.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};
use crate::reference::{self, Columns, Move, Own, Reference};
use crate::refit_rule;
use crate::{ClassSeGate, Decay, RefitStatus};

#[cfg(test)]
mod cost_tests;
#[cfg(test)]
mod far_tests;
mod fit;
mod gate;
#[cfg(test)]
mod gate_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod probe_tests;
mod restart;
#[cfg(test)]
mod review_tests;
mod start;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod undone_tests;

use fit::{Prior, Scratch, at, augment, packed};

const KIND: &str = "multinomial";

/// The default `ridge`: one pseudo-row.
pub const DEFAULT_MULTINOMIAL_RIDGE: f64 = 1.0;

/// The default `max_se`: `glm`'s.
pub const DEFAULT_MULTINOMIAL_MAX_SE: f64 = crate::glm::DEFAULT_GLM_MAX_SE;

/// A feature's spread is read as at least this share of its mean square
/// (the module docs, *Far from 0*).
const SPREAD_FLOOR: f64 = 1e-6;

/// The standard error of a class's level on the log-odds scale at or under
/// which the rows place it for the start's commit: `glm`'s level rule, a
/// quarter.
const LEVEL_SE_CUT: f64 = 0.25;

fn yes() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_max_se() -> f64 {
    DEFAULT_MULTINOMIAL_MAX_SE
}

fn is_default_max_se(c: &f64) -> bool {
    c.to_bits() == DEFAULT_MULTINOMIAL_MAX_SE.to_bits()
}

/// The settings of a [`Multinomial`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultinomialCfg {
    pub n_features: usize,
    /// The classes the label takes, as indices `0..n_classes` (`>= 2`).
    pub n_classes: usize,
    /// Each class has an intercept.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub fit_intercept: bool,
    pub decay: Decay,
    /// `R`, the prior's pseudo-rows (the module docs): above 0.
    pub ridge: f64,
    pub min_weight: f64,
    /// The bytes the start's buffer may hold, 8 a number, and the most the
    /// information may take: `None` is 256 KiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// The gate's limit (the module docs, *Serving*): a row is served
    /// where its expected excess log loss is at most `max_se² / 8`, what
    /// two classes at even odds have at a log-odds' standard error of
    /// `max_se`. Above 0, `inf` no limit; [`DEFAULT_MULTINOMIAL_MAX_SE`] by
    /// default, absent from the file at it.
    #[serde(
        default = "default_max_se",
        skip_serializing_if = "is_default_max_se",
        with = "crate::humanfloat::f64_or_tag"
    )]
    pub max_se: f64,
    /// What the gate holds to that limit; absent from the file at its
    /// default.
    #[serde(default, skip_serializing_if = "ClassSeGate::is_default")]
    pub se_gate: ClassSeGate,
    /// Each row carries one offset a class after its features, added to
    /// that class's score (the module docs, *The model*). Absent when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub offset: bool,
}

impl Default for MultinomialCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_classes: 3,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: DEFAULT_MULTINOMIAL_RIDGE,
            min_weight: 0.0,
            max_state_bytes: None,
            max_se: DEFAULT_MULTINOMIAL_MAX_SE,
            se_gate: ClassSeGate::Link,
            offset: false,
        }
    }
}

impl MultinomialCfg {
    /// A class's coefficients, `k̃ = k + 1` with an intercept.
    pub fn kt(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// The fit's coordinates, `m = C k̃`.
    pub fn n_params(&self) -> usize {
        self.n_classes * self.kt()
    }

    /// The information's coordinates in the first class's frame, `(C −
    /// 1) k̃`.
    pub fn n_frame(&self) -> usize {
        (self.n_classes - 1) * self.kt()
    }

    /// The offsets a row carries after its features: one a class, or none.
    pub fn n_offsets(&self) -> usize {
        if self.offset { self.n_classes } else { 0 }
    }

    /// The batch fit's block preconditioner's scale `s = (C − 1)/C` (the
    /// module docs).
    pub fn s_cut(&self) -> f64 {
        (self.n_classes as f64 - 1.0) / self.n_classes as f64
    }

    /// The numbers a buffered row keeps: its features, its offsets, its
    /// class, its weight and the decay product at its arrival.
    pub fn buffer_width(&self) -> usize {
        self.n_features + self.n_offsets() + 3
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

    /// The numbers a slide's frozen sums take: `G_f` packed and `h_f`.
    pub fn frozen_numbers(&self) -> usize {
        let f = self.n_frame();
        packed(f) + f
    }

    /// The bytes of the fixed state: the information, the coefficients and
    /// the fit the gate reads at, the features' moments, the offsets'
    /// means, the class weights.
    pub fn fixed_bytes(&self) -> u64 {
        let (f, kt, nc, k) = (
            self.n_frame() as u64,
            self.kt() as u64,
            self.n_classes as u64,
            self.n_features as u64,
        );
        let info = f.saturating_mul(f.saturating_add(1)) / 2;
        info.saturating_add(2u64.saturating_mul(nc).saturating_mul(kt))
            .saturating_add(2 * k)
            .saturating_add(self.n_offsets() as u64)
            .saturating_add(nc)
            .saturating_mul(8)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_classes < 2 {
            return Err(format!(
                "{KIND}: it needs at least 2 classes, but it has {}. List every class the \
                 label column holds.",
                self.n_classes
            ));
        }
        if self.n_features == 0 && !self.fit_intercept {
            return Err(format!(
                "{KIND}: it needs a feature or an intercept, since with neither every class \
                 has the same probability. Name a feature column, or fit the intercept."
            ));
        }
        if !(self.ridge > 0.0 && self.ridge.is_finite()) {
            return Err(format!(
                "{KIND}: ridge must be a finite number above 0, but it is {}. It is the \
                 prior's pseudo-rows, which keep every fit's likelihood bounded. Give one \
                 above 0, or leave ridge out for its default of {DEFAULT_MULTINOMIAL_RIDGE}.",
                self.ridge
            ));
        }
        if self.max_se.is_nan() || self.max_se <= 0.0 {
            return Err(format!(
                "{KIND}: max_se must be above 0, but it is {}. Set it to the largest standard \
                 error at which a row is served, or leave it out for its default of \
                 {DEFAULT_MULTINOMIAL_MAX_SE}, or to inf for no limit.",
                self.max_se
            ));
        }
        crate::model::check_min_weight(KIND, self.min_weight)?;
        self.decay.check().map_err(|e| format!("{KIND}: {e}"))?;
        let fixed = self.fixed_bytes();
        if fixed > self.cap() {
            return Err(format!(
                "{KIND}: its information takes {fixed} bytes a group ({} classes, {} \
                 coefficients a class), above {}, which bounds the information and, apart \
                 from it, the start's buffer. Use fewer features or classes, or {}.",
                self.n_classes,
                self.kt(),
                crate::cap_words::cap_of(self.cap()),
                crate::cap_words::raise_at_least_clause(fixed)
            ));
        }
        let first = refit_rule::first_check(self.n_frame(), u32::MAX);
        if self.room_rows() < first {
            let need = 8 * self.buffer_width() as u64 * u64::from(first);
            return Err(format!(
                "{KIND}: its start needs room for {first} rows of {} numbers, {need} bytes, past \
                 {}. Use fewer features or classes, or {}.",
                self.buffer_width(),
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
    /// The buffered rows, each [`MultinomialCfg::buffer_width`] numbers.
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
    frozen: u32,
    /// The frozen rows' information `G_f` in the first class's frame,
    /// packed; empty while `frozen` is 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_info: Vec<f64>,
    /// The frozen rows' `h_f = Σ (v I θ_z + v s)` at the fits `θ_z` they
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
            frozen_info: Vec::new(),
            frozen_score: Vec::new(),
        }
    }

    /// Free the buffer and the frozen sums: the start has committed, or the
    /// decay has emptied it.
    fn free(&mut self) {
        self.rows = Vec::new();
        self.decay = 1.0;
        self.frozen = 0;
        self.frozen_info = Vec::new();
        self.frozen_score = Vec::new();
    }
}

/// Pre-sized scratch for the per-row second-order debiasing Woodbury solve
/// (`(C − 1) × (C − 1)` packed triangles and work arrays), zero heap
/// allocations on steady-state rows and no part of a saved state.
#[derive(Debug, Clone, Default)]
struct SecondOrderWork {
    lq: Vec<f64>,
    ls: Vec<f64>,
    q_pre: Vec<f64>,
    p_prime: Vec<f64>,
    v_mat: Vec<f64>,
    w_mat: Vec<f64>,
    c_tr: Vec<f64>,
    u_buf: Vec<f64>,
    vp: Vec<f64>,
    vc: Vec<f64>,
    mu2: Vec<f64>,
}

/// Scratch a row reuses, no part of a state.
#[derive(Debug, Clone)]
struct Work {
    s: Scratch,
    /// A row's features about the references.
    near: Vec<f64>,
    xt: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    /// Each class's share of the learned weight, the gate's.
    shares: Vec<f64>,
    /// The intercepts' information, its factor, and its inverse: the gate's.
    level_l: Vec<f64>,
    level: Vec<f64>,
    g: Vec<f64>,
    old: Vec<f64>,
    d: Vec<f64>,
    ridge: Vec<f64>,
    ridge_old: Vec<f64>,
    kappa: Vec<f64>,
    kappa_old: Vec<f64>,
    /// The dense lower Cholesky factor of `H = G + P` at [`Multinomial::step_at`],
    /// lazily sized to `f × f`, while `read_ok` holds: no state has moved since.
    /// Otherwise the gate forms it from the state, to the bit the same.
    ld: faer::Mat<f64>,
    /// Original diagonal of `H = G + P` before factorization, for the pivot-floor check.
    diag: Vec<f64>,
    /// Reusable faer Cholesky scratch for orders above 80.
    chol_work: crate::solve::CholWork,
    read_ok: bool,
    /// Lazy cached dense Cholesky factor of `H = G + P` for `&self` `predict()`
    /// calls when `read_ok` is false (e.g. after `restore()`). Cleared on
    /// `&mut self` mutations.
    predict_ld: crate::OnceCache<Option<faer::Mat<f64>>>,
    /// The gate's batched solves, lazily sized to `f × (C − 1)`:
    /// `rhs` holds `L⁻¹ V`, `gb` holds `H⁻¹ V`, `gpb` holds `P H⁻¹ V`.
    rhs: faer::Mat<f64>,
    gb: faer::Mat<f64>,
    gpb: faer::Mat<f64>,
    /// Hoisted `b_a' P b_a` for each contrast `a = 0..C − 1`.
    diag_pb: Vec<f64>,
    /// Scratch for the second-order debiasing term.
    so: SecondOrderWork,
    /// Scratch for the exact step length (`dz`, `zr`, `dzb`, `zb`), zero per-row allocs.
    dz: Vec<f64>,
    zr: Vec<f64>,
    dzb: Vec<f64>,
    zb: Vec<f64>,
    /// The restarts since the model was made or restored (the module
    /// docs, *A history of less than one row*): a count, not state.
    restarts: u64,
    #[cfg(test)]
    hook: Hook,
}

impl Default for Work {
    fn default() -> Self {
        Self {
            s: Scratch::default(),
            near: Vec::new(),
            xt: Vec::new(),
            z: Vec::new(),
            p: Vec::new(),
            shares: Vec::new(),
            level_l: Vec::new(),
            level: Vec::new(),
            g: Vec::new(),
            old: Vec::new(),
            d: Vec::new(),
            ridge: Vec::new(),
            ridge_old: Vec::new(),
            kappa: Vec::new(),
            kappa_old: Vec::new(),
            ld: faer::Mat::new(),
            diag: Vec::new(),
            chol_work: crate::solve::CholWork::default(),
            read_ok: false,
            predict_ld: crate::OnceCache::new(),
            rhs: faer::Mat::new(),
            gb: faer::Mat::new(),
            gpb: faer::Mat::new(),
            diag_pb: Vec::new(),
            so: SecondOrderWork::default(),
            dz: Vec::new(),
            zr: Vec::new(),
            dzb: Vec::new(),
            zb: Vec::new(),
            restarts: 0,
            #[cfg(test)]
            hook: Hook::default(),
        }
    }
}

thread_local! {
    /// Reusable scratch for `&self` [`Multinomial::predict`] calls, avoiding
    /// per-row `Work::default()` heap allocations.
    static PREDICT_WORK: std::cell::Cell<Option<Box<Work>>> =
        const { std::cell::Cell::new(None) };
}

/// Test-only switches that force rare paths.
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
    /// The restart's line is never read.
    no_restart: bool,
    /// Every step takes its full Newton length.
    no_exact: bool,
    /// The weights' own size is held where it stands: a row of weight `ε`
    /// then moves the prior by `O(ε)`, as a row counted at its weight would.
    keep_unit: bool,
    /// Each try at a doubling with a converged fit: its replay statistic
    /// (before `replay_refused` reads it) and whether the plateau stood.
    tries: Vec<(f64, bool)>,
    /// Every step's factorization fails.
    factor_fails: bool,
    /// Skip the second-order debiasing term (for comparing first-order vs
    /// second-order on the same stream).
    first_order: bool,
}

/// Multinomial (softmax) logistic regression fitted online (the module
/// docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Multinomial {
    cfg: MultinomialCfg,
    /// `[β_0 … β_{C−1}]`, each `k̃` numbers, summing to 0 over the classes,
    /// of the features about [`Self::about`].
    params: Vec<f64>,
    /// The information `G` in the first class's frame, packed lower over
    /// its `(C − 1) k̃` coordinates; all 0 until the start installs a fit.
    info: Vec<f64>,
    /// The weight before the row, decayed: `n_eff`.
    w_sum: f64,
    /// The weight of the rows that carried a class.
    w_label: f64,
    /// The learned rows' weight in each class, decayed: the level rule's
    /// counts and the prior's floor (the module docs).
    class_w: Vec<f64>,
    /// `Σw²` of the learned rows, decayed by `λ²`.
    class_w2: f64,
    /// `Σw` of the learned rows, each weight's decay squared (`d ← λ² d +
    /// w`): the gate's decay share `r = d/W` and the weights' own size `u
    /// = Σw²/d` (the module docs, *Serving*).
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
    /// The features' references `ρ`, which the fit, the information, the
    /// frozen sums and [`Self::mean`] are about (the module docs, *Far from
    /// 0*); none held, and nothing written, while every one is 0.
    #[serde(default, skip_serializing_if = "Reference::is_empty")]
    about: Reference,
    /// The learned rows' mean features, about their references, then their
    /// mean offsets.
    mean: Vec<f64>,
    /// The learned rows' feature spreads about their means.
    spread: Vec<f64>,
    /// `1 − Π λ` since the last step: the decay the last step's prior
    /// gradient has taken since.
    pull: f64,
    /// The ridge's age `a` in the gradient (the module docs, *The prior*):
    /// 1 at a batch fit, `λ a` on each aged row once the start is over.
    ridge_age: f64,
    /// The fit at which the last step read the prior's information `P`
    /// (the fit before it), or the installed batch fit: the gate reads `H =
    /// G + P` there, the matrix that step factored. Empty before any fit
    /// is installed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    step_at: Vec<f64>,
    start: Start,
    solve_failures: u64,
    /// The start reached its room with its replay not passed, and the bank
    /// has not yet said so ([`Multinomial::take_room_notice`]). Never
    /// state: the latch is [`RefitStatus::at_room`].
    #[serde(skip)]
    room_notice: bool,
    #[serde(skip)]
    work: Work,
}

impl PartialEq for Multinomial {
    fn eq(&self, o: &Self) -> bool {
        self.cfg == o.cfg
            && self.params == o.params
            && self.info == o.info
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

/// A row as the model is handed it: its features and its offsets (empty
/// without them).
#[inline]
fn split<'a>(cfg: &MultinomialCfg, x: &'a [f64]) -> (&'a [f64], &'a [f64]) {
    let k = cfg.n_features.min(x.len());
    let o = cfg.n_offsets().min(x.len() - k);
    (&x[..k], &x[k..k + o])
}

impl Multinomial {
    pub fn new(cfg: MultinomialCfg) -> Result<Self, String> {
        cfg.validate()?;
        let (k, m, f) = (cfg.n_features, cfg.n_params(), cfg.n_frame());
        Ok(Self {
            params: vec![0.0; m],
            info: vec![0.0; packed(f)],
            w_sum: 0.0,
            w_label: 0.0,
            class_w: vec![0.0; cfg.n_classes],
            class_w2: 0.0,
            w_d2: 0.0,
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            about: Reference::default(),
            mean: vec![0.0; k + cfg.n_offsets()],
            spread: vec![0.0; k],
            pull: 0.0,
            ridge_age: 1.0,
            step_at: Vec::new(),
            start: Start::new(),
            solve_failures: 0,
            room_notice: false,
            work: Work::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &MultinomialCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The weight of the rows that carried a class.
    pub fn labeled_weight(&self) -> f64 {
        self.w_label
    }

    /// The learned rows' weight in each class, decayed.
    pub fn class_weights(&self) -> &[f64] {
        &self.class_w
    }

    /// The stored coefficients, `[β_0 … β_{C−1}]`, each `[intercept,
    /// slopes]` (no intercept without one), summing to 0 over the classes,
    /// the intercepts at the features' references.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// The one label's coefficients: each class's `[intercept, slopes]` in
    /// turn, scikit-learn's symmetric form.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let mut row = self.params.clone();
        self.levels_at_zero(&mut row);
        vec![row]
    }

    /// Each class's intercept in `row` moved from the references to the
    /// features' own 0: `β_c0 − Σ_i β_ci ρ_i`.
    fn levels_at_zero(&self, row: &mut [f64]) {
        if self.about.is_empty() {
            return;
        }
        for b in row.chunks_exact_mut(self.cfg.kt()) {
            let rise: f64 = b[1..].iter().zip(&self.about.x).map(|(b, r)| b * r).sum();
            b[0] -= rise;
        }
    }

    /// [`Self::coefficients`]' row written into `dst`: `false` where `j`
    /// is not 0 or `dst` is not its length.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        if j != 0 || dst.len() != self.params.len() {
            return false;
        }
        dst.copy_from_slice(&self.params);
        self.levels_at_zero(dst);
        true
    }

    /// Whether the start has committed: the buffer is freed and the one
    /// pass runs on its own.
    pub fn started(&self) -> bool {
        self.start.done
    }

    /// Whether the coefficients are reported (the module docs, *Serving*):
    /// a batch fit is installed, and the learned rows place every class's
    /// share to `max_se`. The probabilities have a gate of their own, read
    /// at each row.
    pub fn reports(&self) -> bool {
        self.start.installed && levels_placed(&self.class_w, self.class_w2, self.cfg.max_se)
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

    /// `Some(0)`, the one label, where the start reached its room with its
    /// replay not passed, once: said by the bank as a notice. The latch is
    /// [`RefitStatus::at_room`].
    pub fn take_room_notice(&mut self) -> Option<usize> {
        std::mem::take(&mut self.room_notice).then_some(0)
    }

    /// The bytes the start's buffer and a slide's frozen sums hold now, 8 a
    /// number.
    pub fn buffer_bytes(&self) -> u64 {
        let s = &self.start;
        8 * (s.rows.len() + s.frozen_info.len() + s.frozen_score.len()) as u64
    }

    /// The bytes the dense Cholesky factor, its diagonal and scratch, and the
    /// gate's batched solves take, kept between rows once a fit is installed
    /// (the module docs, *The state*).
    pub fn factor_bytes(&self) -> u64 {
        if self.start.installed {
            // Dense `f × f` factor, `f`-element diagonal, the gate's and
            // second-order term's three `f × (C − 1)` buffers, the `O(q²)`
            // second-order Woodbury scratch, and faer's Cholesky scratch above
            // order 80.
            let f = self.cfg.n_frame();
            let nc = self.cfg.n_classes;
            let q = nc - 1;
            let so_nums = 5 * packed(q) + 2 * q * q + q + 3 * nc;
            let nums = f * f + f + 3 * q * f + so_nums;
            8 * nums as u64 + crate::solve::cholesky_multinomial_scratch_bytes(f) as u64
        } else {
            0
        }
    }

    /// The weights' own size.
    fn unit(&self) -> f64 {
        crate::own_size::of(&self.own_size, 0)
    }

    /// The prior's weight in rows of the stream, `R m`.
    #[inline]
    fn prior_rows(cfg: &MultinomialCfg, unit: f64) -> f64 {
        cfg.ridge * unit
    }

    /// The ridge's diagonal `R m s_i` from the spreads, into `out`.
    fn ridge_into(
        cfg: &MultinomialCfg,
        unit: f64,
        mean: &[f64],
        spread: &[f64],
        out: &mut Vec<f64>,
    ) {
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

    /// The top-up `κ_c = max(scale R m/C − m_c, 0)` into `out` (the module
    /// docs, *The prior*).
    fn kappa_into(
        cfg: &MultinomialCfg,
        unit: f64,
        scale: f64,
        class_w: &[f64],
        out: &mut Vec<f64>,
    ) {
        let floor = scale * Self::prior_rows(cfg, unit) / cfg.n_classes as f64;
        out.clear();
        out.extend(class_w.iter().map(|&w| (floor - w).max(0.0)));
    }

    /// The learned rows' mean features and mean offsets.
    fn mean_parts(&self) -> (&[f64], &[f64]) {
        self.mean.split_at(self.cfg.n_features)
    }

    /// The class probabilities and the most probable class at `x` into
    /// `pred` from the fit as it stands, or NaN where it is withheld:
    /// `false` where the gate withheld it ([`Multinomial::gate_passes`]).
    fn read(&self, x: &[f64], floor: f64, pred: &mut Vec<f64>, w: &mut Work) -> bool {
        self.read_with_factor(x, floor, pred, None, false, w)
    }

    /// [`Self::read`] borrowing a cached dense factor `cached` immutably when
    /// available, or populating `self.work.predict_ld` when `use_predict_cache`
    /// holds (so [`OnlineModel::predict`] factors `H` at most once after
    /// `restore()` and never re-factors while `self.work.read_ok` holds).
    fn read_with_factor(
        &self,
        x: &[f64],
        floor: f64,
        pred: &mut Vec<f64>,
        cached: Option<faer::MatRef<'_, f64>>,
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
        augment(self.cfg.fit_intercept, xf, &mut w.xt);
        fit::softmax(&self.params, self.cfg.kt(), &w.xt, o, &mut w.z, &mut w.p);
        let served = self.gate_passes(xf, cached, use_predict_cache, w);
        w.near = near;
        if !served {
            return false;
        }
        let mut best = 0;
        for c in 0..nc {
            pred[1 + c] = w.p[c];
            if w.p[c] > w.p[best] {
                best = c;
            }
        }
        pred[0] = best as f64;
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

    /// The last step's prior gradient as the decay has left it, at the
    /// moments before the row and the size `unit`: the top-up `κ'_c =
    /// max((1 − ρ) R m/C − m_c, 0)` on the class weights the decay has
    /// left (`ρ` the pull) and the ridge at its age, into `work.old`.
    fn prior_grad_old(&mut self, unit: f64) {
        let m = self.cfg.n_params();
        let keep = 1.0 - self.pull;
        let w = &mut self.work;
        Self::kappa_into(&self.cfg, unit, keep, &self.class_w, &mut w.kappa_old);
        Self::ridge_into(
            &self.cfg,
            unit,
            &self.mean[..self.cfg.n_features],
            &self.spread,
            &mut w.ridge_old,
        );
        w.old.clear();
        w.old.resize(m, 0.0);
        let (mean, off) = self.mean.split_at(self.cfg.n_features);
        let prior = Prior {
            weight: Self::prior_rows(&self.cfg, unit),
            kappa: &w.kappa_old,
            // After the commit the ridge's age carries the decay since the
            // last step; while the start waits it is held whole, and the
            // last step's ridge is aged here as the rows are, so the step
            // adds its gradient back at `1 − λ` (the module docs, *The
            // start*).
            age: if self.start.done {
                self.ridge_age
            } else {
                keep
            },
            mean,
            off,
            ridge: &w.ridge_old,
        };
        prior.grad_into(
            self.cfg.fit_intercept,
            &self.params,
            self.cfg.kt(),
            1.0,
            &mut w.s,
            &mut w.old,
        );
    }

    /// The moments after a learned row of weight `weight` over the labeled
    /// weight `held` it decays: `f = w/(held + w)`, `μ += f d`, `s = (1 −
    /// f)(s + f d²)`; the offsets' means alike.
    fn learn_moments(&mut self, x: &[f64], o: &[f64], held: f64, weight: f64) {
        let f = weight / (held + weight);
        let k = self.cfg.n_features;
        for (i, &xi) in x.iter().enumerate().take(k) {
            let d = xi - self.mean[i];
            self.mean[i] += f * d;
            self.spread[i] = (1.0 - f) * (self.spread[i] + f * d * d);
        }
        for (mo, &oc) in self.mean[k..].iter_mut().zip(o) {
            *mo += f * (oc - *mo);
        }
    }

    /// One Newton step of the recursion on a learned row, its length exact
    /// (the module docs), `work.old` holding the last step's prior gradient
    /// as the decay has left it, and `scale_pre = u_pre ρ_pre` read before the
    /// row updated the weight sums.
    fn step_fit(&mut self, x: &[f64], o: &[f64], y: usize, weight: f64, unit: f64, scale_pre: f64) {
        let (kt, nc, f) = (self.cfg.kt(), self.cfg.n_classes, self.cfg.n_frame());
        let icpt = self.cfg.fit_intercept;
        let k = self.cfg.n_features;
        let w = &mut self.work;
        Self::ridge_into(&self.cfg, unit, &self.mean[..k], &self.spread, &mut w.ridge);
        Self::kappa_into(&self.cfg, unit, 1.0, &self.class_w, &mut w.kappa);
        let (mean, off) = self.mean.split_at(k);
        let prior = Prior {
            weight: Self::prior_rows(&self.cfg, unit),
            kappa: &w.kappa,
            age: self.ridge_age,
            mean,
            off,
            ridge: &w.ridge,
        };
        // The prior's gradient as the row leaves it, less the last step's.
        w.g.clear();
        w.g.resize(nc * kt, 0.0);
        prior.grad_into(icpt, &self.params, kt, 1.0, &mut w.s, &mut w.g);
        for (g, o) in w.g.iter_mut().zip(&w.old) {
            *g -= o;
        }
        augment(icpt, x, &mut w.xt);
        fit::softmax(&self.params, kt, &w.xt, o, &mut w.z, &mut w.p);
        fit::add_full_info(&w.p, &w.xt, weight, &mut self.info);
        for c in 0..nc {
            let r = weight * (f64::from(u8::from(c == y)) - w.p[c]);
            for (g, &xi) in w.g[c * kt..(c + 1) * kt].iter_mut().zip(&w.xt) {
                *g += r * xi;
            }
        }
        // `H = G + P` in the first class's frame, unpacked directly into dense
        // `w.ld` and factored by blocked SIMD Cholesky; leaves `w.s.xt/z/p`
        // holding the mean row's evaluation for the exact step below.
        // The gate reads `H` where this step read it.
        self.step_at.clone_from(&self.params);
        let prior_weight = prior.weight;
        #[cfg(test)]
        let failed = w.hook.factor_fails;
        #[cfg(not(test))]
        let failed = false;
        if failed
            || !fit::factor_dense(
                &self.info,
                &prior,
                icpt,
                &self.params,
                kt,
                f,
                &mut w.s,
                &mut w.ld,
                &mut w.diag,
                &mut w.chol_work,
            )
        {
            // No step: the prior's pull keeps the decay since the last
            // step that was taken.
            w.read_ok = false;
            self.solve_failures += 1;
            return;
        }
        w.read_ok = true;
        #[cfg(test)]
        let skip_so = w.hook.first_order;
        #[cfg(not(test))]
        let skip_so = false;
        if !skip_so {
            apply_second_order(prior_weight, icpt, kt, nc, f, weight, scale_pre, w);
        }
        w.d.clear();
        w.d.resize(kt, 0.0);
        w.d.extend_from_slice(&w.g[kt..]);
        fit::solve_dense(w.ld.as_ref(), &mut w.d[kt..]);
        // `g'Δ` before the centring, which moves no probability and no
        // product with `g` (each coordinate of `g` sums to 0).
        let gd: f64 = w.g[kt..].iter().zip(&w.d[kt..]).map(|(a, b)| a * b).sum();
        let past = fit::sym_quad(&self.info, &w.d[kt..])
            - weight * fit::fisher_quad(&w.p, &w.xt, &w.d, kt, &mut w.s.u);
        fit::center(&mut w.d, kt, nc);
        // The exact step: the row and the top-up read exactly along `Δ`,
        // the past rows and the rest of the matrix as a quadratic.
        let t = {
            #[cfg(test)]
            let full = w.hook.no_exact;
            #[cfg(not(test))]
            let full = false;
            if full {
                1.0
            } else {
                w.dz.clear();
                w.dz.extend(
                    w.d.chunks_exact(kt)
                        .map(|dc| dc.iter().zip(&w.xt).map(|(a, b)| a * b).sum::<f64>()),
                );
                w.zr.clone_from(&w.z);
                // `factor_dense` already evaluated `prior.at_mean`, leaving
                // `x̄̃` in `w.s.xt`, its scores in `w.s.z` and probabilities in `w.s.p`.
                let total: f64 = w.kappa.iter().sum();
                let pseudo = (prior_weight - total).max(0.0)
                    * fit::fisher_quad(&w.s.p, &w.s.xt, &w.d, kt, &mut w.s.u);
                w.dzb.clear();
                w.dzb.extend(
                    w.d.chunks_exact(kt)
                        .map(|dc| dc.iter().zip(&w.s.xt).map(|(a, b)| a * b).sum::<f64>()),
                );
                w.zb.clone_from(&w.s.z);
                let h0 = past + pseudo + fit::ridge_quad(&w.ridge, icpt, kt, &w.d);
                fit::exact_scale(
                    &w.zr, &w.dz, y, weight, &w.zb, &w.dzb, &w.kappa, gd, h0, &mut w.s,
                )
            }
        };
        let mut ok = true;
        for (b, d) in self.params.iter_mut().zip(&w.d) {
            let v = *b + t * d;
            ok &= v.is_finite();
            *b = v;
        }
        if ok {
            self.pull = 0.0;
            fit::center(&mut self.params, kt, nc);
        } else {
            // Not finite: the step is undone, and the prior's pull kept, as
            // where the factor fails.
            self.params.clone_from(&self.step_at);
            self.solve_failures += 1;
        }
    }

    /// Move the references where a feature's mean about its own is more than
    /// 16 of its spreads from it (the module docs, *Far from 0*). Without an
    /// intercept a level is no change of coordinates, and none is held.
    #[inline]
    fn settle_levels(&mut self) {
        let k = self.cfg.n_features;
        if self.cfg.fit_intercept && reference::any_far(&self.mean[..k], &self.spread) {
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
                self.info.clone(),
                s.frozen_info.clone(),
                s.frozen_score.clone(),
            );
            let cured = far.iter().any(|&i| {
                self.restate(&columns, i, Own::Alone);
                self.solvable()
            });
            if !cured {
                (self.info, self.start.frozen_info, self.start.frozen_score) = carried;
            }
        }
        self.work.read_ok = false;
    }

    /// Each number of the information, by its class's level and its column.
    fn columns(&self) -> Vec<(usize, usize)> {
        let kt = self.cfg.kt();
        (0..self.cfg.n_frame())
            .map(|p| (p - p % kt, p % kt))
            .collect()
    }

    /// Column `i` of the information, and of a slide's frozen sums, stated
    /// again at the fit's slope.
    fn restate(&mut self, columns: &Columns, i: usize, own: Own) {
        columns.restate(i, own, &mut self.info, &mut [], &[]);
        let s = &mut self.start;
        if !s.frozen_info.is_empty() {
            let mut theta = Vec::new();
            fit::to_frame(&self.params, self.cfg.kt(), &mut theta);
            columns.restate(i, own, &mut s.frozen_info, &mut s.frozen_score, &theta);
        }
    }

    /// Whether `G + P`, the matrix the next step starts from, has a factor.
    fn solvable(&mut self) -> bool {
        let mut work = std::mem::take(&mut self.work);
        let stands = self.form_factor(&mut work);
        self.work = work;
        #[cfg(test)]
        if self.work.hook.no_factor_moved && !self.about.is_empty() {
            return false;
        }
        stands
    }

    /// Move the references by `by`'s levels, with everything the state
    /// holds about the references carried across: for each class after the
    /// first, `G ← S G S'` and the frozen sums' `h_f ← S h_f`, `S` taking
    /// `δ_i` times the class's level from its slope `i`; each class's
    /// intercept `β_c0 + Σ_i β_ci δ_i`; and the means. `false`, and nothing
    /// moved, where a number would pass the largest double.
    fn carry(&mut self, mut by: Move) -> bool {
        let k = self.cfg.n_features;
        let (kt, nc) = (self.cfg.kt(), self.cfg.n_classes);
        let mut about = self.about.clone();
        if !about.go(&mut by) {
            return false;
        }
        let (mut info, mut params) = (self.info.clone(), self.params.clone());
        let mut step_at = self.step_at.clone();
        let mut frozen_info = self.start.frozen_info.clone();
        let mut frozen_score = self.start.frozen_score.clone();
        let mut c = Vec::new();
        for a in 0..nc {
            // The class's block, its level first, among the coordinates of
            // `f` numbers in the first class's frame or of all the classes'.
            let block = |n: usize, at: usize, c: &mut Vec<f64>| {
                c.clear();
                c.resize(n, 0.0);
                for (c, d) in c[at + 1..at + kt].iter_mut().zip(&by.x) {
                    *c = -d;
                }
            };
            block(nc * kt, a * kt, &mut c);
            reference::shift_level(a * kt, &c, &mut params);
            if !step_at.is_empty() {
                reference::shift_level(a * kt, &c, &mut step_at);
            }
            if a > 0 {
                let level = (a - 1) * kt;
                block(self.cfg.n_frame(), level, &mut c);
                reference::shift_levels(level, &c, &mut info, &mut []);
                if !frozen_info.is_empty() {
                    reference::shift_levels(level, &c, &mut frozen_info, &mut frozen_score);
                }
            }
        }
        let sound = about.sound(k, true)
            && [&info, &params, &step_at, &frozen_info, &frozen_score]
                .into_iter()
                .flatten()
                .all(|v| v.is_finite());
        if !sound {
            return false;
        }
        self.about = about;
        self.info = info;
        self.params = params;
        self.step_at = step_at;
        self.start.frozen_info = frozen_info;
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

    fn check_restored(&self) -> Result<(), StateError> {
        let cfg = &self.cfg;
        let (k, m, nc, f) = (cfg.n_features, cfg.n_params(), cfg.n_classes, cfg.n_frame());
        let wd = cfg.buffer_width();
        let s = &self.start;
        let frozen_ok = if s.frozen == 0 {
            s.frozen_info.is_empty() && s.frozen_score.is_empty()
        } else {
            s.frozen_info.len() == packed(f) && s.frozen_score.len() == f
        };
        if self.params.len() != m
            || self.info.len() != packed(f)
            || self.mean.len() != k + cfg.n_offsets()
            || self.spread.len() != k
            || !self.about.levels_only(k, cfg.fit_intercept)
            || self.class_w.len() != nc
            || !(self.step_at.is_empty() || self.step_at.len() == m)
            || !self.kish.fits(1)
            || !crate::own_size::fits(&self.own_size, 1)
            || !s.rows.len().is_multiple_of(wd)
            || (s.done && !(s.rows.is_empty() && s.frozen == 0))
            || !frozen_ok
            || s.rows.len() / wd + self.frozen_room() as usize > cfg.room_rows() as usize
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
            || !self.info.iter().all(finite)
            || !self.step_at.iter().all(finite)
            || !self.mean.iter().all(finite)
            || !self.spread.iter().all(non_negative)
            || !self.class_w.iter().all(non_negative)
            || !non_negative(&self.class_w2)
            || !non_negative(&self.w_d2)
            || !non_negative(&self.w_sum)
            || !non_negative(&self.w_label)
            || !(0.0..=1.0).contains(&self.pull)
            || !(0.0..=1.0).contains(&self.ridge_age)
            || !(s.decay > 0.0 && s.decay.is_finite())
            || s.decay_tried.is_nan()
            || s.decay_tried <= 0.0
            || s.decay_mid.is_nan()
            || s.decay_mid <= 0.0
            || !s.frozen_info.iter().chain(&s.frozen_score).all(finite)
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

/// Subtract the second-order debiasing shift `½ w μ''_c[V_pre] x̃` from `w.g`
/// using the post-row dense Cholesky factor `w.ld` of `H_post = H_pre + w E M E'`
/// via a zero-allocation packed `(C − 1) × (C − 1)` Woodbury identity:
///
/// ```text
/// U' = L⁻¹ E,    Q' = U'ᵀ U' = L_Q L_Qᵀ,    S = I − w L_Qᵀ M L_Q = L_S L_Sᵀ
/// W = L_S⁻¹ L_Qᵀ,   Q_pre = Wᵀ W,   C_tr = I + w M Q_pre
/// B' = L⁻ᵀ U',   P' = B'ᵀ (P B'),   V_pre = scale_pre (Q_pre − C_trᵀ P' C_tr)
/// ```
///
/// Leaves `w.ld` and `w.s.xt`/`w.s.z`/`w.s.p` untouched so the cached factor
/// and the exact step length read them directly. Skips cleanly if `x̃ == 0`,
/// `scale_pre ≤ 0`, or `Q'` / `S` fails Cholesky.
#[allow(clippy::too_many_arguments)]
fn apply_second_order(
    prior_weight: f64,
    icpt: bool,
    kt: usize,
    nc: usize,
    f: usize,
    weight: f64,
    scale_pre: f64,
    w: &mut Work,
) {
    if !(weight > 0.0 && weight.is_finite() && scale_pre > 0.0 && scale_pre.is_finite()) {
        return;
    }
    if w.xt.iter().all(|&v| v == 0.0) {
        return;
    }
    let q = nc - 1;
    let qq = packed(q);
    let l = w.ld.as_ref();

    // 1. Batched `U' = L⁻¹ E` into `w.rhs` (`f × q`), stripped for zero allocs.
    if w.rhs.nrows() != f || w.rhs.ncols() != q {
        w.rhs = faer::Mat::zeros(f, q);
    } else {
        w.rhs.fill(0.0);
    }
    for a in 0..q {
        w.rhs.col_as_slice_mut(a)[a * kt..(a + 1) * kt].copy_from_slice(&w.xt);
    }
    let strip = fit::tri_strip(f, q);
    let mut c0 = 0;
    while c0 < q {
        let width = strip.min(q - c0);
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            l,
            w.rhs.as_mut().subcols_mut(c0, width),
            faer::Par::Seq,
        );
        c0 += width;
    }

    // 2. Packed `Q' = U'ᵀ U'` and its Cholesky `Q' = L_Q L_Qᵀ`.
    let so = &mut w.so;
    so.lq.clear();
    so.lq.resize(qq, 0.0);
    for a in 0..q {
        let ua = w.rhs.col_as_slice(a);
        for b in 0..=a {
            let ub = w.rhs.col_as_slice(b);
            so.lq[at(a, b)] = ua.iter().zip(ub).map(|(x, y)| x * y).sum();
        }
    }
    if !fit::factor_in_place(&mut so.lq, q) {
        return;
    }

    // 3. Packed symmetric `S = I_q − w L_Qᵀ M L_Q = L_S L_Sᵀ`, using
    //    `M = diag(p₋) − p₋ p₋'` directly in `O(q³ / 6)`.
    so.u_buf.clear();
    for a in 0..q {
        let mut acc = 0.0;
        for i in a..q {
            acc += w.p[i + 1] * so.lq[at(i, a)];
        }
        so.u_buf.push(acc);
    }
    so.ls.clear();
    so.ls.resize(qq, 0.0);
    for a in 0..q {
        for b in 0..=a {
            let mut dot = 0.0;
            for i in a..q {
                dot += w.p[i + 1] * so.lq[at(i, a)] * so.lq[at(i, b)];
            }
            let lm = dot - so.u_buf[a] * so.u_buf[b];
            so.ls[at(a, b)] = if a == b {
                1.0 - weight * lm
            } else {
                -weight * lm
            };
        }
    }
    if !fit::factor_in_place(&mut so.ls, q) || !(0..q).all(|i| so.ls[at(i, i)] >= 1e-6) {
        return;
    }

    // 4. `W = L_S⁻¹ L_Qᵀ` (column-major `q × q`), `Q_pre = Wᵀ W`.
    so.w_mat.clear();
    so.w_mat.resize(q * q, 0.0);
    for c in 0..q {
        let col = &mut so.w_mat[c * q..(c + 1) * q];
        for (r, dst) in col.iter_mut().enumerate().take(c + 1) {
            *dst = so.lq[at(c, r)];
        }
        fit::forward(&so.ls, col);
    }
    so.q_pre.clear();
    so.q_pre.resize(qq, 0.0);
    for a in 0..q {
        let wa = &so.w_mat[a * q..(a + 1) * q];
        for b in 0..=a {
            let wb = &so.w_mat[b * q..(b + 1) * q];
            so.q_pre[at(a, b)] = wa.iter().zip(wb).map(|(x, y)| x * y).sum();
        }
    }

    // 5. Prior share `P' = B'ᵀ (P B')` with `B' = L⁻ᵀ U'` in `w.gb` and `P B'`
    //    in `w.gpb`, leaving `w.s.xt`/`w.s.z`/`w.s.p` untouched.
    if w.gb.nrows() != f || w.gb.ncols() != q {
        w.gb = faer::Mat::zeros(f, q);
    }
    w.gb.copy_from(&w.rhs);
    let mut c0 = 0;
    while c0 < q {
        let width = strip.min(q - c0);
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            l.transpose(),
            w.gb.as_mut().subcols_mut(c0, width),
            faer::Par::Seq,
        );
        c0 += width;
    }
    if w.gpb.nrows() != f || w.gpb.ncols() != q {
        w.gpb = faer::Mat::zeros(f, q);
    }
    let p_frame = Prior {
        weight: prior_weight,
        kappa: &[],
        age: 1.0,
        mean: &[],
        off: &[],
        ridge: &w.ridge,
    };
    for a in 0..q {
        let ba = w.gb.col_as_slice(a);
        let pba = w.gpb.col_as_slice_mut(a);
        p_frame.frame_mul_at(icpt, kt, ba, &mut w.s, pba);
    }
    so.p_prime.clear();
    so.p_prime.resize(qq, 0.0);
    for a in 0..q {
        let ba = w.gb.col_as_slice(a);
        for b in 0..=a {
            let pbb = w.gpb.col_as_slice(b);
            so.p_prime[at(a, b)] = ba.iter().zip(pbb).map(|(x, y)| x * y).sum();
        }
    }

    // 6. `C_tr = I_q + w M Q_pre` (column-major `q × q`) and
    //    `V_pre = scale_pre (Q_pre − C_trᵀ P' C_tr)`.
    so.c_tr.clear();
    so.c_tr.resize(q * q, 0.0);
    for b in 0..q {
        let mut mp = 0.0;
        for k in 0..q {
            let qkb = if k >= b {
                so.q_pre[at(k, b)]
            } else {
                so.q_pre[at(b, k)]
            };
            mp += w.p[k + 1] * qkb;
        }
        let col = &mut so.c_tr[b * q..(b + 1) * q];
        for (a, dst) in col.iter_mut().enumerate() {
            let qab = if a >= b {
                so.q_pre[at(a, b)]
            } else {
                so.q_pre[at(b, a)]
            };
            let mq = w.p[a + 1] * (qab - mp);
            *dst = if a == b {
                1.0 + weight * mq
            } else {
                weight * mq
            };
        }
    }
    so.v_mat.clear();
    so.v_mat.resize(qq, 0.0);
    for b in 0..q {
        let cb = &so.c_tr[b * q..(b + 1) * q];
        fit::sym_mul(&so.p_prime, cb, &mut so.u_buf);
        for a in b..q {
            let ca = &so.c_tr[a * q..(a + 1) * q];
            let p_ab: f64 = ca.iter().zip(&so.u_buf).map(|(x, y)| x * y).sum();
            so.v_mat[at(a, b)] = scale_pre * (so.q_pre[at(a, b)] - p_ab);
        }
    }
    if !so.v_mat.iter().all(|v| v.is_finite()) {
        return;
    }

    // 7. `μ''_c[V_pre]` with shared `H_CUT` cap, subtracted from `w.g`.
    fit::mu2_from_v(
        &w.p,
        &so.v_mat,
        Some(refit_rule::H_CUT),
        &mut so.vp,
        &mut so.vc,
        &mut so.mu2,
    );
    if !so.mu2.iter().all(|v| v.is_finite()) {
        return;
    }
    let half_w = 0.5 * weight;
    for c in 0..nc {
        let shift = half_w * so.mu2[c];
        if shift != 0.0 {
            for (g, &xi) in w.g[c * kt..(c + 1) * kt].iter_mut().zip(&w.xt) {
                *g -= shift * xi;
            }
        }
    }
}

/// Whether the learned rows place every class's share to `cut` on the
/// log-odds scale (the module docs, *Serving*): with `W` the classes'
/// weight and `Σw²` its squares, each class's effective count `n = w_c
/// W/Σw²` of `N = W²/Σw²` meets `glm`'s binomial level rule
///
/// ```text
/// 1/(n − ½) + 1/(N − n − ½) ≤ cut²,     n, N − n > ½
/// ```
///
/// so a class with no row on one side, or a single row, is never placed:
/// a class listed that no row takes withholds the coefficients for as long
/// as no row takes it, its share the prior's alone.
fn levels_placed(class_w: &[f64], w2: f64, cut: f64) -> bool {
    let total: f64 = class_w.iter().sum();
    if !(total > 0.0 && total.is_finite() && w2 > 0.0) {
        return false;
    }
    let scale = total / w2;
    let need = cut * cut;
    let all = total * scale;
    class_w.iter().all(|&w| {
        let (m1, m0) = (w * scale, (all - w * scale).max(0.0));
        m1 > 0.5 && m0 > 0.5 && 1.0 / (m1 - 0.5) + 1.0 / (m0 - 0.5) <= need
    })
}

impl OnlineModel for Multinomial {
    /// The fit is not served at any row: no batch fit is installed.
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
        self.work.predict_ld.clear();
        if gated {
            out.withhold(Reason::NotIdentified);
        }
        let label = self.label(y);
        let teaching = label.filter(|_| weight > 0.0);
        // A fit whose rows weigh less than one of their own starts again
        // here, after the row's prediction from the fit it held and before
        // the row's decay, and learns the row as its first (the module
        // docs, *A history of less than one row*).
        if teaching.is_some() && self.forgets(lam, weight) {
            self.restart();
        }
        // Age the state by the row's clock step.
        if lam != 1.0 {
            self.work.read_ok = false;
            for g in &mut self.info {
                *g *= lam;
            }
            self.pull = lam * self.pull + (1.0 - lam);
            for c in &mut self.class_w {
                *c *= lam;
            }
            self.class_w2 *= lam * lam;
            self.w_d2 *= lam * lam;
            if self.start.done {
                self.ridge_age *= lam;
            } else {
                let s = &mut self.start;
                s.decay *= lam;
                for g in s.frozen_info.iter_mut().chain(&mut s.frozen_score) {
                    *g *= lam;
                }
                self.renormalize();
            }
        }
        if let Some(c) = teaching {
            let (given, o) = split(&self.cfg, x);
            let mut near = std::mem::take(&mut self.work.near);
            let xf = self.about.near(given, &mut near);
            let held = lam * self.w_label;
            let steps = self.start.installed;
            self.work.read_ok = false;
            let mut scale_pre = 0.0;
            if steps {
                // The prior at the last step, and pre-row `u_pre ρ_pre`,
                // before the row moves the weight sums.
                let unit_old = self.unit();
                self.prior_grad_old(unit_old);
                scale_pre = if held > 0.0
                    && held + weight != weight
                    && self.w_d2 > 0.0
                    && self.class_w2 > 0.0
                {
                    let rho = (self.w_d2 / held).min(1.0);
                    (self.class_w2 / self.w_d2) * rho
                } else {
                    unit_old
                };
            }
            #[cfg(test)]
            let keep = self.work.hook.keep_unit;
            #[cfg(not(test))]
            let keep = false;
            let unit = if keep {
                self.unit()
            } else {
                crate::own_size::learn(&mut self.own_size, 1, 0, held, weight, late)
            };
            self.learn_moments(xf, o, held, weight);
            self.class_w[c] += weight;
            self.class_w2 += weight * weight;
            // `Σ λ^2a w`: the weight handed holds one `λ^a` of a late row.
            self.w_d2 += crate::own_size::aged(weight, late);
            if steps {
                self.step_fit(xf, o, c, weight, unit, scale_pre);
            }
            if !self.start.done {
                self.buffer_row(given, o, c, weight);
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
        _y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let saved = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            refused
        } else {
            let mut pred = Vec::new();
            let mut out = Step::default();
            let mut work = std::mem::take(&mut self.work);
            let gated = !self.read(x, floor, &mut pred, &mut work);
            self.work = work;
            if gated {
                out.withhold(Reason::NotIdentified);
            }
            out.pred = pred;
            out.n_eff = self.w_sum;
            out
        };
        self.cfg.min_weight = saved;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut pred = Vec::new();
        let mut out = Step::default();
        let cached = self.work.read_ok.then(|| self.work.ld.as_ref());
        let gated = crate::scratch::lend(&PREDICT_WORK, |scratch| {
            !self.read_with_factor(x, self.cfg.min_weight, &mut pred, cached, true, scratch)
        });
        if gated {
            out.withhold(Reason::NotIdentified);
        }
        out.pred = pred;
        out.n_eff = self.w_sum;
        out
    }

    fn grown_bytes(&self) -> Option<u64> {
        Some(self.buffer_bytes() + self.factor_bytes() + 8 * self.about.numbers() as u64)
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn state(&self) -> State {
        State::new(ModelState::Multinomial(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Multinomial(m) => {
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
mod accessor_tests;

#[cfg(test)]
mod restore_tests;

#[cfg(test)]
mod settings_tests;
