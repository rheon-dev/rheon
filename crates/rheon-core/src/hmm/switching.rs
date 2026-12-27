//! `hmm` with a target: Markov-switching regression and Markov-switching
//! autoregression in the intercept form (PLAN 806).
//!
//! Each hidden regime `l` regresses the target on the row's regressors
//! `z` -- an intercept where `fit_intercept` is on, the features, and the
//! target's last `p` values under `order = p` -- with its own coefficients
//! and variance:
//!
//! ```text
//! yₜ | zₜ, sₜ = l  ~  N(zₜ'βₗ, σₗ²)
//! ```
//!
//! A coefficient that does not switch is one number shared by every regime,
//! and so is the variance under `switching_variance = false`, as in
//! statsmodels' `MarkovRegression`. Under `order = p` this is the
//! Markov-switching intercept autoregression, `yₜ = νₛₜ + Σᵢ φᵢ,ₛₜ yₜ₋ᵢ +
//! εₜ` (Krolzig's MSI-AR): the lags are regressors, the chain stays `K`
//! states, and statsmodels' `MarkovRegression` with the lags as `exog`
//! computes the same filter. Hamilton's mean form, `yₜ − μₛₜ = Σᵢ φᵢ (yₜ₋ᵢ −
//! μₛₜ₋ᵢ)` (`MarkovAutoregression`), filters over `K^(p+1)` joint states and
//! has no closed-form M-step; PLAN 817 holds it, with its cost.
//!
//! # The filter
//!
//! Hamilton's, as the Gaussian `hmm`'s (`hmm.rs`), with the regime's
//! density of the target in place of the state's density of the features:
//!
//! ```text
//! p̃ₗ = Σₖ pₖ Πₖₗ                    μₗ = z'βₗ
//! pred = Σₗ p̃ₗ μₗ                   fₗ = N(y | μₗ, σₗ²)
//! loglik = ln Σₗ p̃ₗ fₗ              pₗ ← p̃ₗ fₗ / Σ
//! ```
//!
//! At given parameters this is exact. A row whose target is absent steps
//! the chain without evidence, `p ← p̃`, and learns nothing.
//!
//! # Learning: online EM
//!
//! The parameters are an online EM's (Cappé 2011, "Online EM algorithm for
//! hidden Markov models", J. Comput. Graph. Stat. 20(3)). The complete-data
//! statistics of a row are, for the regime it is in, `w·(z z', z y, y², 1)`,
//! and for the transition into it, `w·1{sₜ₋₁ = a, sₜ = b}`. The model keeps
//! their decayed sums' expectations *conditioned on the current regime*,
//! `ρ(k) = E[Σ λ^age w s | sₜ = k, y₀..ₜ]`, by the forward recursion
//!
//! ```text
//! r(i | k) = pᵢ Πᵢₖ / p̃ₖ                       the regime before, given the one now
//! ρₜ(k) = Σᵢ r(i | k) · λ ρₜ₋₁(i) + w · s(i, k, yₜ)
//! Ŝ = Σₖ pₜ(k) ρₜ(k)
//! ```
//!
//! which at fixed parameters is the exact smoothed expectation of the
//! decayed statistic given every row so far -- what a batch E-step reads --
//! at `O(K³·D)` a row (`D` the statistic's length). The M-step reads `Ŝ`
//! aged to the row:
//!
//! ```text
//! (G, b, c, n)ₗ = Ŝ's regime-l block       Σ w z z', Σ w z ỹ, Σ w ỹ², Σ w
//! RSSₗ(β) = cₗ − 2β'bₗ + β'Gₗβ
//! Pₗ(β) = r [(z̄ₗ'(β − β̄ₗ))² + Σⱼ vⱼ (βⱼ − β̄ₗⱼ)²]   j over the slopes, z̄ₗ = Σwz/Σw
//! vⱼ = Σₗ Σw(zⱼ − z̄ₗⱼ)² / Σₗ nₗ             a regime's rows about its own mean, pooled
//! β = argmin Σₗ ωₗ [RSSₗ(β) + Pₗ(β)]       ωₗ = 1/σₗ² where the variances switch
//! σₗ² = (RSSₗ + P₀ψₗ)/(nₗ + P₀)             or pooled over ℓ when it is shared
//! Πₖₗ = (Ŝₖₗ + τₖₗ)/Σₗ(Ŝₖₗ + τₖₗ)
//! ```
//!
//! with `r = precision_prior` a ridge toward the prior's coefficients `β̄`,
//! and `P₀ = prior_rows` rows of a prior variance `ψ`: given parameters, or
//! the seed's fit. Without them a regime the rows have left keeps
//! no fit: its Gram is singular and its residual variance 0, where the
//! likelihood is unbounded.
//!
//! # Where the ridge pulls
//!
//! `z̄ₗ` is the regressors' mean in regime `l` (its first entry, the
//! intercept's, is 1), so the ridge's first term is `r` rows that lie on the
//! prior's line at the regime's own mean: it pulls the regression's *level
//! there*. A ridge on the intercept itself, `(β₀ − β̄₀)²`, pulls the level at
//! `z = 0`, which for a feature at `c` with a spread of 1 is a penalty of
//! about `r c²` on the slope: at `r = 1e-3` and `c = 1,000` it outweighs a
//! thousand rows. At the mean, moving a feature's origin (or the target's,
//! under lags) moves `β₀` and `β̄₀` by the same line and nothing else, where
//! the intercept switches or the feature's slope is shared.
//! Without an intercept the line passes through 0 by definition, 0 is the
//! model's own origin, and the ridge is `r Σⱼ vⱼ(βⱼ − β̄ⱼ)²` with `vⱼ =
//! Σwzⱼ²/Σw`, the spread about it. A shared intercept beside a slope that
//! switches is such an origin too -- the regimes' lines cross at that
//! feature's 0 -- so there the model itself, not the ridge, depends on it.
//!
//! About its own mean each regime's level is orthogonal to its slopes. With
//! `Sₗ`, `s_xy` the sums about the means and `ᾱₗ = z̄ₗ'β̄ₗ`, an intercept that
//! switches gives
//!
//! ```text
//! level at z̄ₗ = ᾱₗ + nₗ (ȳₗ − ᾱₗ)/(nₗ + r)
//! slopes      = β̄ + (Σₗ ωₗ (Sₗ + rV))⁻¹ Σₗ ωₗ (s_xy,ₗ − Sₗβ̄)      l alone where they switch
//! ```
//!
//! and a shared one stays in the slopes' system.
//!
//! # The sums' origin, and their rounding
//!
//! The sums about the means are formed from raw ones, so a regressor at `c`
//! from the raw sums' origin, with spread `d`, has its sums read to about
//! `ε(c/d)²`, and a prediction can move by a few thousand times that share of
//! the target's spread: a few thousandths at `c = 10⁵ d`. So the raw sums are
//! `Σ w (z − o)(z − o)'` about an origin `o` ([`SwitchingCfg::origin`]): each
//! feature's and each lag's middle value over the held rows of the start, or
//! its value on the first learned row from given parameters. The line about
//! it is the user's with the level `β₀ + Σⱼ oⱼβⱼ`, and `β₀` is reported. That
//! needs an intercept to take `Σⱼ oⱼβⱼ` up in each regime: `o` is 0 without
//! one, and for a slope that switches beside a shared one. A regressor
//! constant since the origin was taken has sums of exactly 0.
//!
//! The origin does not move. A middle value is within a few spreads of the
//! rows after it where the regressor's level stays, and one that drifts is
//! read as its distance from the origin says: a clock in seconds at a row a
//! second and a half-life of 300 is `10⁵` spreads away after 1.4 years.
//!
//! A regressor whose spread in a regime is within `(16 + 4C)ε` of the raw sum
//! it was taken from is not told from a constant, whose sums' rounding can
//! leave that much ([`pivot_floor`]): it keeps the prior's coefficient, and so
//! does one whose pivot is, a sum of the regressors before it. `C` counts the
//! rows whose rounding the regime's sums carry ([`folds_after`]): the rows'
//! decayed count `N` on a steady stream, and more after a gap or a run of
//! null targets, which take the weight and leave the rounding its share. A
//! varying regressor rounds at random and keeps some digits up to about three
//! times further away, but its sums do not say which of the two it is.
//!
//! A regime of no weight has no mean, so no level to pull: under a shared
//! intercept a term for it would pull the line at `z = 0`. A weight under the
//! normal doubles counts as none, since its sums have lost their digits.
//!
//! # The slopes' ridge has no units
//!
//! `vⱼ` makes `r` a count of rows for a slope as it is for the level: `r`
//! rows whose feature is as spread as the stream's, each on the prior's line.
//! A slope alone, over `n` rows of that spread, is `β̄ + (β̂ − β̄) n/(n + r)`,
//! the level's own share. `r` on the bare slopes would be in the feature's
//! squared units: a feature of spread `1e-4` has `n·1e-8` of its own against `r`, so 400 rows at
//! `r = 1e-3` leave its slope 0.004 of the least squares'. With `vⱼ`, a
//! feature times `a` has its slope over `a`, a target times `a` its
//! coefficients times `a`, and no prediction moves.
//!
//! `vⱼ` is the pooled variance: each regime's rows about their own mean, one
//! number for all regimes, so that a slope that is shared, one that switches,
//! and one of a regime of few rows are pulled by one measure. It is read from
//! the sums the step has, and a decay leaves it, a ratio of them, as it is.
//! The variance about one mean of all rows would not move with the
//! responsibilities, but regimes `D` spreads apart add `D²/4` to it, and
//! their slopes are pulled by `r(1 + D²/4)` rows: at 150 rows a regime and
//! `r = 1` the slopes' median error went from 0.019 to 0.044 at `D = 3` and to
//! 0.30 at `D = 10`, where the pooled variance left it at 0.019.
//!
//! A feature with no spread in any regime has `vⱼ = 0` and no row in the
//! system: its pivot is at the floor, and its coefficient the prior's. Under
//! a shared intercept a feature that tells the regimes apart exactly still
//! has the levels: they fix a shared slope, and one fewer switching slopes
//! than there are regimes; the last keeps the prior's.
//!
//! # What a step raises
//!
//! Given the responsibilities and the variances `φ` in force, let
//!
//! ```text
//! Q(β, σ²; φ) = −½ Σₗ [(nₗ + P₀) ln σₗ² + (RSSₗ(β) + P₀ψₗ)/σₗ²] − ½ Σₗ Pₗ(β)/φₗ
//! ```
//!
//! the expected log-likelihood, the variances' prior, and a normal prior on
//! the level at `z̄ₗ` and on each slope times `√vⱼ`, whose variance is
//! `φₗ/r`, held at the variances in force. The coefficients above maximize
//! `Q` at `σ² = φ`, and the variances then maximize it at those
//! coefficients, so the step raises `Q(·; φ)` (two conditional
//! maximizations: ECM, Meng and Rubin 1993). `Pₗ` is in no variance. Were
//! its scale the `σ²` being fitted, `Pₗ` would join `RSSₗ`, and a level that
//! has moved `Δ` from the prior's line would add `rΔ²/(nₗ + P₀)` to the
//! variance for as long as it stays there: the line is the start's, so on a
//! target that drifts the variance would grow with the square of the drift,
//! where the filter needs the spread about the fit.
//!
//! `φ`, `z̄ₗ` and `vⱼ` move between steps, so no one function rises through the
//! iterations. A mean pooled over the regimes would hold `z̄ₗ` still, but
//! there a regime far from the pool has the fault above again: with two
//! regimes' features 50 spreads apart and `r = 0.01` it took the slopes'
//! median error from 0.05 to 0.13.
//!
//! `ỹ = y − y₀`, `y₀` the first learned target, under an intercept: a shift
//! the intercept absorbs, which keeps the residual sum from cancelling at a
//! target far from 0. The start's pooled fit pulls its level toward it.
//!
//! What this gives up against statsmodels' batch fit: each row's statistic is
//! weighed by the parameters in force when it came, not by the final ones,
//! so the online fit is the batch MLE only in the limit of a slow decay at a
//! converged fit; EM finds a local optimum, and the regimes are found up to a
//! permutation; and the prior's `r` and `P₀` move the answer by their share
//! of the weight.
//!
//! # The start
//!
//! Given `coefs` and `variances`, the model filters from the first row, and
//! those parameters are the prior's centre. Otherwise it holds its first
//! `warm_rows` learned rows (or `warm_span` of the clock), as the Gaussian
//! `hmm` holds rows to seed its states, and fits them by batch EM to
//! convergence: a pooled ridge regression, its rows cut into `K` bins of
//! equal weight by their residual (by its size, where only the variance
//! switches), each bin's fit the regime's start, then forward-backward
//! E-steps and the M-step above until the likelihood still to come is at the
//! likelihood's rounding, or a pass's gain at the arithmetic's. A start that
//! ends with more than [`SOUND`] to come, at the iteration cap or in the
//! arithmetic's rounding, is a solve failure, and is served. The online
//! statistics then start from one pass of the recursion over the held rows at
//! the fit, so the first online row continues the batch fit.
//!
//! No likelihood says when the passes have settled. The held rows' own falls
//! on some passes: the M-step weighs a row by its age, where the likelihood
//! does not, and it raises the priors' share too. With the priors' share added
//! it still falls, since the ridge is about means and at variances that move
//! between passes. What every pass does raise is the `Q` of its own
//! responsibilities, by
//!
//! ```text
//! g = Q(θ_new; φ) − Q(θ_old; φ) = ½ δ'Hδ + (the variances' and the chances')  ≥ 0,
//! ```
//!
//! `δ` the coefficients' step and `H` their information, so `g` is the step in
//! the fit's own measure, and is 0 at a fixed point alone ([`MStep::gain`],
//! [`chances_gain`]). A small step is not a small distance where the passes
//! close slowly. Near the fixed point each step is `ρ` times the one before,
//! `ρ² = g/g_before`, and `1 − ρ` is the share of the pass's information `I_c`
//! (`H` and the like) that the rows hold once the regimes are not known,
//! `I_obs`. At a distance `e` along that direction
//!
//! ```text
//! g = ½ (1 − ρ)² e'I_c e,        the likelihood still to come = ½ e'I_obs e = g/(1 − ρ),
//! ```
//!
//! which is half the squared distance in standard errors. The passes end where
//! that is within the likelihood's rounding ([`settled`]).

use serde::{Deserialize, Serialize};

use super::{Hmm, RowWork};

/// The batch EM's iteration cap at the seeding. The model goes on from a fit
/// that has not settled by then, and counts a solve failure where more than
/// [`SOUND`] was still to come.
pub(super) const SEED_ITERATIONS: usize = 1000;

/// The likelihood still to come, per row of mean weight, within which a start
/// is at its maximum for every use. A fit `z` standard errors from its maximum
/// has given up `½z²` of log-likelihood, so this is `½(10⁻³)²`: a thousandth
/// of a standard error, far under what the rows themselves leave open.
const SOUND: f64 = 5e-7;

/// The settings that make an [`Hmm`] a Markov-switching regression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwitchingCfg {
    /// An intercept, the first regressor (`fit_intercept`).
    pub intercept: bool,
    /// Lags of the target as regressors, after the features.
    pub order: usize,
    /// Whether each regressor's coefficient switches, in regressor order:
    /// the intercept, the features, the lags.
    pub switching: Vec<bool>,
    /// Whether each regime has its own variance.
    pub switching_variance: bool,
    /// Given coefficients, `K` rows of the regressors, row-major.
    pub coefs: Option<Vec<f64>>,
    /// Given variances, one per regime.
    pub variances: Option<Vec<f64>>,
}

impl SwitchingCfg {
    /// The regressors: the intercept, `d` features and the lags.
    pub fn n_regressors(&self, d: usize) -> usize {
        usize::from(self.intercept) + d + self.order
    }

    /// One regime's statistic: `z z'`'s packed lower triangle, `z y`, `y²`
    /// and the weight.
    pub fn stat_len(m: usize) -> usize {
        m * (m + 1) / 2 + m + 2
    }

    /// The statistics' origin of each regressor, from values of them: the
    /// value where the intercept takes a shift of it up -- it switches, or the
    /// slope does not -- and 0 elsewhere, where the model's lines meet at the
    /// user's 0.
    fn origin(&self, z: &[f64]) -> Vec<f64> {
        let free = |j: usize| self.intercept && j > 0 && (self.switching[0] || !self.switching[j]);
        z.iter()
            .enumerate()
            .map(|(j, v)| if free(j) { *v } else { 0.0 })
            .collect()
    }

    /// The state's bytes at `k` regimes and `m` regressors, `None` past
    /// 64 bits: coefficients, the prior's centre, variances and the prior's
    /// (`2·K·m + 2·K`), the lags, and Cappé's statistics, `K²·D` for the
    /// emissions with the `K` counts of their rounding and the `m` origins, and
    /// `K³` for the transitions, where they learn.
    pub fn bytes(k: usize, m: usize, order: usize, learn: bool, learn_t: bool) -> Option<u64> {
        let (k, m) = (k as u64, m as u64);
        let d = (m.checked_mul(m.checked_add(1)?)? / 2)
            .checked_add(m)?
            .checked_add(2)?;
        let mut n = k
            .checked_mul(m)?
            .checked_mul(2)?
            .checked_add(k.checked_mul(2)?)?
            .checked_add(order as u64)?
            .checked_add(2)?;
        if learn {
            n = n
                .checked_add(k.checked_mul(k)?.checked_mul(d)?)?
                .checked_add(k)?
                .checked_add(m)?;
        }
        if learn_t {
            n = n.checked_add(k.checked_mul(k)?.checked_mul(k)?)?;
        }
        n.checked_mul(8)
    }

    /// The checks of the regression's own settings at `k` regimes and `d`
    /// features.
    pub(super) fn validate(&self, k: usize, d: usize, learn: bool, no: &mut crate::Refusals) {
        let m = self.n_regressors(d);
        if m == 0 {
            no.refuse(
                "hmm: a target needs at least one term to regress on, but there is none: no feature, no \
                 intercept and no lag. Name a feature, turn fit_intercept on, or set order.",
            );
            return;
        }
        if self.switching.len() != m {
            no.refuse(format!(
                "hmm: the switching flags must hold one value for each of the {m} terms \
                 (the intercept, the features, then the lags), but they hold {}. Give one flag \
                 for each.",
                self.switching.len()
            ));
            return;
        }
        match (&self.coefs, &self.variances) {
            (Some(c), Some(v)) => {
                let mut shaped = true;
                if c.len() != k * m {
                    shaped = false;
                    no.refuse(format!(
                        "hmm: coefs must hold one row of {m} coefficients for each of the {k} \
                         regimes (the intercept first, then the features, then the lags), but \
                         it has {} values. Give {} values, in row order.",
                        c.len(),
                        k * m
                    ));
                }
                if v.len() != k {
                    shaped = false;
                    no.refuse(format!(
                        "hmm: variances must hold one variance for each of the {k} regimes, but \
                         it has {} values. Give {k} values.",
                        v.len()
                    ));
                }
                if let Some(bad) = c.iter().find(|x| !x.is_finite()) {
                    no.refuse(format!(
                        "hmm: coefs must be finite, but it holds {bad}. Replace {bad} with a \
                         finite value."
                    ));
                }
                if let Some(bad) = v.iter().find(|x| !(x.is_finite() && **x > 0.0)) {
                    no.refuse(format!(
                        "hmm: each of variances must be finite and above 0, but it holds {bad}. \
                         Give each regime a positive variance."
                    ));
                }
                if shaped {
                    for (j, sw) in self.switching.iter().enumerate() {
                        if !sw && (1..k).any(|l| c[l * m + j] != c[j]) {
                            no.refuse(format!(
                                "hmm: term {j} (counting from 0) does not switch, so every \
                                 regime's coefficient on it is the same number, but coefs gives \
                                 the regimes different ones. Give the same value in each row, or \
                                 let it switch."
                            ));
                        }
                    }
                    if !self.switching_variance && v.iter().any(|x| *x != v[0]) {
                        no.refuse(
                            "hmm: the variance does not switch, so every regime's is the same \
                             number, but variances gives the regimes different ones. Give the \
                             same value for each, or set switching_variance on.",
                        );
                    }
                }
            }
            (None, None) => {
                if !learn {
                    no.refuse(
                        "hmm: with learn off, a target's regimes need coefs and variances to \
                         filter with, but neither is given. Give coefs and variances, or turn \
                         learn on so the model fits its first rows.",
                    );
                }
            }
            (c, _) => no.refuse(format!(
                "hmm: coefs and variances must be given together, but only {} is. Give both, or \
                 leave out both.",
                if c.is_some() { "coefs" } else { "variances" }
            )),
        }
    }
}

/// Working space kept between rows, never state: shown by no `Debug`,
/// compared equal always, and not copied.
#[derive(Default)]
pub(super) struct SwWork {
    z: Vec<f64>,
    /// `z` about the statistics' origin.
    dz: Vec<f64>,
    coef: Vec<f64>,
    var: Vec<f64>,
    mu: Vec<f64>,
    stats: Vec<f64>,
    solve: Solve,
    r: Vec<f64>,
    next_e: Vec<f64>,
    next_t: Vec<f64>,
    stat: Vec<f64>,
}

impl Clone for SwWork {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for SwWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for SwWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SwWork")
    }
}

/// The M-step's normal equations, and each regime's sums about its means.
#[derive(Default)]
struct Solve {
    n: Vec<f64>,
    h: Vec<f64>,
    /// Each unknown's pivot floor.
    floor: Vec<f64>,
    /// The unknown each regime's terms are, `K*m`.
    at: Vec<usize>,
    /// The terms with no spread, in the regime being centred.
    flat: Vec<bool>,
    /// Each slope's `v`, its regressor's variance about each regime's mean,
    /// pooled over the regimes (its mean square, without an intercept).
    spread: Vec<f64>,
    /// Each regime's `z̄`, `K*m`; 0 without an intercept.
    mean: Vec<f64>,
    /// Each regime's `Σ w (z − z̄)(z − z̄)'`, `K*m*m`, lower triangles.
    s: Vec<f64>,
    /// Each regime's `Σ w (z − z̄)(ỹ − ȳ)`, `K*m`.
    sxy: Vec<f64>,
    /// Each regime's weight (0 where it has no sums), `ȳ`, `Σ w (ỹ − ȳ)²`
    /// and `ᾱ`.
    level: Vec<[f64; 4]>,
}

/// The share of a raw sum that a pivot formed from it must exceed, at sums
/// that carry the rounding of `folds` rows ([`folds_after`]): the most that
/// can leave of a regressor with no spread. A row rounds each sum twice, at
/// its decay and at its addition, by `ε/2` of it at most, and `Σwz² −
/// (Σwz)²/Σw` reads four sums' worth of that; equal rows round alike, so it
/// does add up (a constant feature leaves up to about `1.3ε` a row). The 16 is
/// the last row's own way there: its products, the mixing over the regimes and
/// the means. NumPy's rank tolerance grows with the rows for the same reason.
/// A pivot below it is not told from a constant's, whose coefficient would be
/// the quotient of two roundings.
fn pivot_floor(folds: f64) -> f64 {
    (16.0 + 4.0 * folds) * f64::EPSILON
}

/// The rows whose rounding a regime's sums carry, once a learned row adds
/// `added` to the `held` weight, aged to the row. The old sums' rounding comes
/// through at their share of the new ones, and the row adds its own; a row
/// that teaches nothing adds its own too, since it decays the sums. The count
/// is kept, not read from the weight, because a decay scales the sums and
/// their rounding alike: after a gap the weight is a row's and the rounding
/// still that of all the rows before.
fn folds_after(folds: f64, held: f64, added: f64) -> f64 {
    let all = held + added;
    if all > 0.0 {
        folds * (held / all) + 1.0
    } else {
        0.0
    }
}

impl Solve {
    /// Regime `l`'s entry `(i, j)` of `s`.
    #[inline]
    fn about(&self, m: usize, l: usize, i: usize, j: usize) -> f64 {
        let (a, b) = if i >= j { (i, j) } else { (j, i) };
        self.s[(l * m + a) * m + b]
    }
}

fn default_unit_size() -> f64 {
    1.0
}

fn is_unit_size(v: &f64) -> bool {
    *v == 1.0
}

/// The regression's state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Switching {
    /// The coefficients the last learned row left, `K*m` row-major.
    pub(super) coef: Vec<f64>,
    /// The variances the last learned row left, one per regime.
    pub(super) var: Vec<f64>,
    /// The prior's coefficients `β̄`, `K*m`.
    pub(super) centre: Vec<f64>,
    /// The prior's variances `ψ`, one per regime.
    pub(super) psi: Vec<f64>,
    /// Cappé's emission statistics, `K*K*D`: conditioned on the regime now
    /// (outer), each regime's statistic (inner). Empty where nothing learns.
    pub(super) rho_e: Vec<f64>,
    /// The rows whose rounding each regime's statistic carries
    /// ([`folds_after`]). Empty where nothing learns.
    pub(super) folds: Vec<f64>,
    /// The origin of each regressor in the statistics
    /// ([`SwitchingCfg::origin`]), 0 before the first learned row. Empty where
    /// nothing learns.
    pub(super) origin: Vec<f64>,
    /// Cappé's transition statistics, `K*K*K`: conditioned on the regime now
    /// (outer), the `K*K` counts. Empty where transitions do not learn.
    pub(super) rho_t: Vec<f64>,
    /// The target's last values, newest first, at most `order`; `None`
    /// where a row's target was absent.
    pub(super) lags: Vec<Option<f64>>,
    /// `y₀`, the shift of the statistics' target under an intercept: the
    /// first learned target. `None` before it, and without an intercept.
    pub(super) y0: Option<f64>,
    /// The stream's decayed mean row weight ([`crate::own_size`]), scaling
    /// `precision_prior`, `prior_rows`, and `transition_prior` so scaling all
    /// weights by a positive constant leaves every fit and prediction invariant.
    #[serde(default = "default_unit_size", skip_serializing_if = "is_unit_size")]
    pub(super) own_size: f64,
    #[serde(skip)]
    pub(super) work: SwWork,
}

/// What a read found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SwRead {
    /// Not seeded: every output null.
    NotSeeded,
    /// A lag the row's regressors need is not in hand.
    NoLags,
    /// A density or the M-step failed.
    Failed,
    /// Read; the update has what it needs. `true` where the target was there.
    Read(bool),
}

impl Switching {
    fn new(k: usize, m: usize, cfg: &SwitchingCfg, learn: bool, learn_t: bool) -> Self {
        let d = SwitchingCfg::stat_len(m);
        let (coef, var) = match (&cfg.coefs, &cfg.variances) {
            (Some(c), Some(v)) => (c.clone(), v.clone()),
            _ => (vec![0.0; k * m], vec![1.0; k]),
        };
        Self {
            centre: coef.clone(),
            psi: var.clone(),
            coef,
            var,
            rho_e: if learn {
                vec![0.0; k * k * d]
            } else {
                Vec::new()
            },
            folds: if learn { vec![0.0; k] } else { Vec::new() },
            origin: if learn { vec![0.0; m] } else { Vec::new() },
            rho_t: if learn_t {
                vec![0.0; k * k * k]
            } else {
                Vec::new()
            },
            lags: Vec::new(),
            y0: None,
            own_size: 1.0,
            work: SwWork::default(),
        }
    }

    /// Whether every saved field has the shape `k`, `m` and the settings
    /// give it, and holds a value a stream writes.
    pub(super) fn is_valid(&self, k: usize, m: usize, order: usize, learn: bool, lt: bool) -> bool {
        let d = SwitchingCfg::stat_len(m);
        let pos = |v: &f64| v.is_finite() && *v > 0.0;
        self.coef.len() == k * m
            && self.centre.len() == k * m
            && self.var.len() == k
            && self.psi.len() == k
            && self.rho_e.len() == if learn { k * k * d } else { 0 }
            && self.folds.len() == if learn { k } else { 0 }
            && self.folds.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.origin.len() == if learn { m } else { 0 }
            && self.origin.iter().all(|v| v.is_finite())
            && self.rho_t.len() == if lt { k * k * k } else { 0 }
            && self.lags.len() <= order
            && self.lags.iter().flatten().all(|v| v.is_finite())
            && self.coef.iter().chain(&self.centre).all(|v| v.is_finite())
            && self.var.iter().all(pos)
            && self.psi.iter().all(pos)
            && self.rho_e.iter().chain(&self.rho_t).all(|v| v.is_finite())
            && self.rho_t.iter().all(|v| *v >= 0.0)
            && self.y0.is_none_or(f64::is_finite)
            && pos(&self.own_size)
    }

    /// The row's regressors into `z`: `false` where a lag is not in hand.
    fn regressors(&self, cfg: &SwitchingCfg, x: &[f64], z: &mut Vec<f64>) -> bool {
        z.clear();
        if cfg.intercept {
            z.push(1.0);
        }
        z.extend_from_slice(x);
        if self.lags.len() < cfg.order || self.lags.iter().any(Option::is_none) {
            return false;
        }
        z.extend(self.lags.iter().flatten());
        true
    }
}

/// A row's regressors about the statistics' origin, into `out`.
fn about_origin(z: &[f64], origin: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.extend(z.iter().zip(origin).map(|(z, o)| z - o));
}

/// The middle one of the values: one of them, so a constant's is the constant
/// to the bit, and one wild row is not it.
fn middle(values: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `w` times the row's statistic, added to `dst`: `z z'`'s packed lower
/// triangle, `z ỹ`, `ỹ²`, `1`.
fn add_stat(dst: &mut [f64], z: &[f64], yt: f64, w: f64) {
    let m = z.len();
    let mut at = 0;
    for i in 0..m {
        let wi = w * z[i];
        for zj in &z[..=i] {
            dst[at] += wi * zj;
            at += 1;
        }
    }
    for zi in z {
        dst[at] += w * zi * yt;
        at += 1;
    }
    dst[at] += w * yt * yt;
    dst[at + 1] += w;
}

/// `G`'s entry `(i, j)` from its packed lower triangle.
#[inline]
fn packed(g: &[f64], i: usize, j: usize) -> f64 {
    let (a, b) = if i >= j { (i, j) } else { (j, i) };
    g[a * (a + 1) / 2 + b]
}

/// Cholesky of the `n*n` row-major symmetric matrix in place (its lower
/// triangle). A pivot not above its `floor` has no digit left: its unknown
/// leaves the system (an infinite pivot, which [`cholesky_solve`] reads as an
/// answer of 0). `false` at a pivot that is not finite.
fn cholesky(a: &mut [f64], n: usize, floor: &[f64]) -> bool {
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= a[j * n + k] * a[j * n + k];
        }
        if !s.is_finite() {
            return false;
        }
        let d = if s > floor[j] {
            s.sqrt()
        } else {
            f64::INFINITY
        };
        a[j * n + j] = d;
        for i in (j + 1)..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}

/// Solve `L L' x = b` in place in `b`, `L` from [`cholesky`].
fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// The M-step's inputs beside the statistics.
pub(super) struct MStep<'a> {
    pub(super) cfg: &'a SwitchingCfg,
    pub(super) k: usize,
    pub(super) m: usize,
    /// The rows whose rounding each regime's sums carry ([`folds_after`]).
    pub(super) folds: &'a [f64],
    pub(super) ridge: f64,
    pub(super) p0: f64,
    /// The prior's coefficients: one number a term that does not switch, as
    /// the coefficients are.
    pub(super) centre: &'a [f64],
    pub(super) psi: &'a [f64],
    /// The variances in force, the weights of a coupled step.
    pub(super) var_in: &'a [f64],
    pub(super) y0: f64,
    /// What the regressors are about in `stats` ([`SwitchingCfg::origin`]).
    /// The centre and the coefficients are about the user's 0.
    pub(super) origin: &'a [f64],
}

impl MStep<'_> {
    /// The parameters of `stats` (`K*D`, each regime's block),
    /// into `coef` and `var`: `false` where a system is not finite or a
    /// variance is not positive, and the outputs are then not to be read.
    fn solve(&self, stats: &[f64], coef: &mut Vec<f64>, var: &mut Vec<f64>, s: &mut Solve) -> bool {
        let (k, m, sw) = (self.k, self.m, &self.cfg.switching);
        let dl = SwitchingCfg::stat_len(m);
        let tri = m * (m + 1) / 2;
        let r = self.ridge;
        // The first slope, and whether each regime has its own level.
        let first = usize::from(self.cfg.intercept);
        let own_level = self.cfg.intercept && sw[0];
        let joint_level = self.cfg.intercept && !sw[0];
        self.centred(stats, s);
        // The terms the system holds: a level of its own is solved apart.
        let from = usize::from(own_level);
        let w = sw[from..].iter().filter(|v| **v).count();
        let shared = m - from - w;
        // One system per regime where nothing is shared, else one for all.
        let (systems, nt) = if shared == 0 {
            (k, w)
        } else {
            (1, shared + k * w)
        };
        // The unknown of each regime's terms, `K*m`: the shared ones first.
        s.at.clear();
        for l in 0..k {
            let mut next = (0, if shared == 0 { 0 } else { shared + l * w });
            for (j, own) in sw.iter().enumerate() {
                let of = if *own { &mut next.1 } else { &mut next.0 };
                s.at.push(*of);
                *of += usize::from(j >= from);
            }
        }
        let coupled = shared > 0 && self.cfg.switching_variance;
        // `coef` holds the deviation from the prior until the variances are read.
        coef.clear();
        coef.resize(k * m, 0.0);
        var.clear();
        var.resize(k, 0.0);
        for system in 0..systems {
            let regimes = if shared == 0 {
                system..system + 1
            } else {
                0..k
            };
            s.n.clear();
            s.n.resize(nt * nt, 0.0);
            s.h.clear();
            s.h.resize(nt, 0.0);
            s.floor.clear();
            s.floor.resize(nt, 0.0);
            for l in regimes.clone() {
                let om = if coupled { 1.0 / self.var_in[l] } else { 1.0 };
                let g = &stats[l * dl..l * dl + tri];
                let tol = pivot_floor(self.folds[l]);
                let [n, ybar, _, abar] = s.level[l];
                for i in from..m {
                    let pi = s.at[l * m + i];
                    s.floor[pi] += om * tol * packed(g, i, i);
                    for j in from..m {
                        let pj = s.at[l * m + j];
                        if pj > pi {
                            continue;
                        }
                        let mut v = s.about(m, l, i, j);
                        if i == j && i >= first {
                            v += r * s.spread[i];
                        }
                        if joint_level {
                            // The regime's level is `Σⱼ z̄ₗⱼ uⱼ`: no term, its
                            // means all 0, where the regime has none.
                            v += (n + r) * s.mean[l * m + i] * s.mean[l * m + j];
                        }
                        s.n[pi * nt + pj] += om * v;
                    }
                    let mut h = s.sxy[l * m + i];
                    for j in first..m {
                        h -= s.about(m, l, i, j) * self.centre[l * m + j];
                    }
                    if joint_level {
                        h += n * (ybar - abar) * s.mean[l * m + i];
                    }
                    s.h[pi] += om * h;
                }
            }
            if !cholesky(&mut s.n, nt, &s.floor) {
                return false;
            }
            cholesky_solve(&s.n, nt, &mut s.h);
            for l in regimes {
                for j in from..m {
                    coef[l * m + j] = s.h[s.at[l * m + j]];
                }
            }
        }
        // The variances, from each regime's residual sum.
        let (mut rss_all, mut n_all) = (0.0, 0.0);
        for l in 0..k {
            let u = &mut coef[l * m..(l + 1) * m];
            let [_, ybar, syy, abar] = s.level[l];
            let n = stats[l * dl + tri + m + 1];
            let level = if own_level {
                n * (ybar - abar) / (n + r)
            } else if joint_level {
                (0..m).map(|j| s.mean[l * m + j] * u[j]).sum()
            } else {
                0.0
            };
            let mut rss = syy + n * (ybar - abar - level) * (ybar - abar - level);
            for i in first..m {
                let b = self.centre[l * m + i] + u[i];
                let mut row = 0.0;
                for j in first..m {
                    row += s.about(m, l, i, j) * (self.centre[l * m + j] + u[j]);
                }
                rss += b * (row - 2.0 * s.sxy[l * m + i]);
            }
            let rss = rss.max(0.0);
            rss_all += rss;
            n_all += n;
            if self.cfg.switching_variance {
                var[l] = (rss + self.p0 * self.psi[l]) / (n + self.p0);
            }
            // A level of its own back at 0, as the intercept, and a shared one
            // from the origin.
            if own_level {
                u[0] = level - (first..m).map(|j| s.mean[l * m + j] * u[j]).sum::<f64>();
            }
            if self.cfg.intercept {
                u[0] -= (first..m).map(|j| self.origin[j] * u[j]).sum::<f64>();
            }
        }
        if !self.cfg.switching_variance {
            let v = (rss_all + self.p0 * self.psi[0]) / (n_all + self.p0);
            var.iter_mut().for_each(|x| *x = v);
        }
        for (c, b) in coef.iter_mut().zip(self.centre) {
            *c += b;
        }
        var.iter().all(|v| v.is_finite() && *v > 0.0) && coef.iter().all(|v| v.is_finite())
    }

    /// Each regime's sums about its own means, from the raw ones; about 0
    /// without an intercept. A feature's spread is held to [`pivot_floor`] of
    /// its raw sum here, before a ridge is on it: a ridge of the rounding's own size
    /// would lift the pivot past the floor and leave the slope half of it.
    fn centred(&self, stats: &[f64], s: &mut Solve) {
        let (k, m) = (self.k, self.m);
        let dl = SwitchingCfg::stat_len(m);
        let tri = m * (m + 1) / 2;
        s.mean.clear();
        s.mean.resize(k * m, 0.0);
        s.s.clear();
        s.s.resize(k * m * m, 0.0);
        s.sxy.clear();
        s.sxy.resize(k * m, 0.0);
        s.level.clear();
        s.flat.clear();
        s.flat.resize(m, false);
        for l in 0..k {
            let g = &stats[l * dl..l * dl + tri];
            let b = &stats[l * dl + tri..l * dl + tri + m];
            let (yy, n) = (stats[l * dl + tri + m], stats[l * dl + tri + m + 1]);
            // A regime no row has reached, or one its rows left so long ago
            // that its sums are under the normal doubles, has none to read.
            if n < f64::MIN_POSITIVE {
                s.level.push([0.0; 4]);
                continue;
            }
            if self.cfg.intercept {
                for j in 0..m {
                    s.mean[l * m + j] = packed(g, 0, j) / n;
                }
            }
            let ybar = if self.cfg.intercept { b[0] / n } else { 0.0 };
            let tol = pivot_floor(self.folds[l]);
            // The intercept's own row about its mean is 0.
            let slopes = usize::from(self.cfg.intercept)..m;
            for i in slopes.clone() {
                let mi = s.mean[l * m + i];
                let raw = packed(g, i, i);
                // A constant, to the sums' rounding, has no row or column. A
                // sum past the doubles is not one: the solve is to fail on it.
                s.flat[i] = raw.is_finite() && raw - mi * packed(g, 0, i) <= tol * raw;
                if s.flat[i] {
                    continue;
                }
                for j in (slopes.start..=i).filter(|&j| !s.flat[j]) {
                    s.s[(l * m + i) * m + j] = packed(g, i, j) - mi * packed(g, 0, j);
                }
                s.sxy[l * m + i] = b[i] - mi * b[0];
            }
            let abar = if self.cfg.intercept {
                let at_origin: f64 = slopes
                    .clone()
                    .map(|j| self.origin[j] * self.centre[l * m + j])
                    .sum();
                self.centre[l * m] - self.y0
                    + at_origin
                    + slopes
                        .map(|j| s.mean[l * m + j] * self.centre[l * m + j])
                        .sum::<f64>()
            } else {
                0.0
            };
            s.level.push([n, ybar, yy - ybar * b[0], abar]);
        }
        s.spread.clear();
        s.spread.resize(m, 0.0);
        let total: f64 = s.level.iter().map(|v| v[0]).sum();
        if total > 0.0 {
            for j in usize::from(self.cfg.intercept)..m {
                let sum: f64 = (0..k).map(|l| s.about(m, l, j, j)).sum();
                s.spread[j] = sum / total;
            }
        }
    }
}

impl MStep<'_> {
    /// What the step from `from` (coefficients, variances in force) to `to`,
    /// [`Self::solve`]'s answer, raises `Q` by (the module docs), `s` the
    /// sums that solve left. Each part is a square or [`excess`], so none is
    /// the difference of two large numbers: the coefficients' is the
    /// quadratic they minimize, about its minimum,
    ///
    /// ```text
    /// ½ Σₗ (1/φₗ) [(nₗ + r)(z̄ₗ'δₗ)² + δₗ'Sₗδₗ + r Σⱼ vⱼ δₗⱼ²],    δ = β_old − β_new
    /// ```
    ///
    /// and a variance's is `½ (nₗ + P₀)(x − 1 − ln x)`, `x = σ²_new/σ²_old`.
    fn gain(&self, s: &Solve, from: (&[f64], &[f64]), to: (&[f64], &[f64])) -> f64 {
        let (k, m, r) = (self.k, self.m, self.ridge);
        let first = usize::from(self.cfg.intercept);
        let of_variance = |n: f64, l: usize| (n + self.p0) * excess(to.1[l] / from.1[l] - 1.0);
        let (mut twice, mut n_all) = (0.0, 0.0);
        for l in 0..k {
            let n = s.level[l][0];
            let d = |j: usize| from.0[l * m + j] - to.0[l * m + j];
            let mut q = 0.0;
            if self.cfg.intercept && n > 0.0 {
                // The level at the regime's mean, the mean about the user's 0.
                let level = d(0)
                    + (first..m)
                        .map(|j| (self.origin[j] + s.mean[l * m + j]) * d(j))
                        .sum::<f64>();
                q += (n + r) * level * level;
            }
            for i in first..m {
                let row: f64 = (first..m).map(|j| s.about(m, l, i, j) * d(j)).sum();
                q += d(i) * (row + r * s.spread[i] * d(i));
            }
            twice += q / self.var_in[l];
            n_all += n;
            if self.cfg.switching_variance {
                twice += of_variance(n, l);
            }
        }
        if !self.cfg.switching_variance {
            twice += of_variance(n_all, 0);
        }
        0.5 * twice
    }

    /// The gain that rounding alone gives a pass at a fixed point, to the size
    /// of it, at the answer `coef` and `var` and the sums `s` it was solved
    /// from. A coefficient is off by `ε` of itself, and a sum of `N` rows
    /// (`folds`), rounded at each, by about `ε√N`, so
    ///
    /// ```text
    /// ½ε² Σₗ { (nₗ + r)/σₗ² [Σⱼ |βₗⱼ| (|z̄ₗⱼ| + √(Sₗⱼⱼ/nₗ))]²         the line, about the user's 0
    ///          + Nₗ (Σwỹ²/σₗ²) Σⱼ Σwz̃ⱼ² / (Sₗⱼⱼ + r vⱼ)              the slopes, from sums about the origin
    ///          + Nₗ (Σwỹ²/σₗ²)² / (nₗ + P₀) }                        the variance
    /// ```
    ///
    /// which is under the likelihood's rounding until a term of the line is
    /// some `10⁹` of the regime's standard deviations, or the target's spread
    /// some `10⁴`. Past that no pass's gain need fall within the likelihood's
    /// rounding, however many there are.
    ///
    /// Not counted: what a slope's own centred sum loses where the sums are
    /// about 0 and the feature is not ([`SwitchingCfg::origin`]).
    fn rounding(&self, s: &Solve, coef: &[f64], var: &[f64]) -> f64 {
        let (k, m, r) = (self.k, self.m, self.ridge);
        let first = usize::from(self.cfg.intercept);
        let mut twice = 0.0;
        for l in (0..k).filter(|&l| s.level[l][0] > 0.0) {
            let [n, ybar, syy, _] = s.level[l];
            let yy = (syy + n * ybar * ybar) / var[l];
            let mut line = if self.cfg.intercept {
                coef[l * m].abs()
            } else {
                0.0
            };
            let mut slopes = 0.0;
            for j in first..m {
                let (mean, about) = (s.mean[l * m + j], s.about(m, l, j, j));
                line += coef[l * m + j].abs()
                    * ((self.origin[j] + mean).abs() + (about / n).max(0.0).sqrt());
                let held = about + r * s.spread[j];
                if held > 0.0 {
                    slopes += (about + n * mean * mean) / held;
                }
            }
            let sums = yy * slopes + yy * yy / (n + self.p0);
            twice += (n + r) / var[l] * line * line + self.folds[l] * sums;
        }
        0.5 * f64::EPSILON * f64::EPSILON * twice
    }
}

/// `u − ln(1 + u)`, 0 at 0 and above it elsewhere.
fn excess(u: f64) -> f64 {
    u - u.ln_1p()
}

/// What the chances' step raises `Q` by, from the matrix `old` to `new`, the
/// counts with their prior over their row sums `size`: `Σₖ Zₖ Σₗ [Πₖₗ
/// ln(Πₖₗ/Π⁰ₖₗ) − Πₖₗ + Π⁰ₖₗ]`, whose last two terms sum to 0 over a row and
/// leave each term at or above 0.
fn chances_gain(old: &[f64], new: &[f64], size: &[f64]) -> f64 {
    let k = size.len();
    let term = |(o, n): (&f64, &f64)| {
        if *n > 0.0 {
            n * excess(o / n - 1.0)
        } else {
            *o
        }
    };
    (0..k)
        .map(|i| {
            let row = i * k..(i + 1) * k;
            size[i]
                * old[row.clone()]
                    .iter()
                    .zip(&new[row])
                    .map(term)
                    .sum::<f64>()
        })
        .sum()
}

/// Whether the start's passes have settled at a pass whose gain is `g`, after
/// one whose gain was `before` (none at the first pass): it moved nothing past
/// `rounding`, the gain rounding gives ([`MStep::rounding`]), or the likelihood
/// still to come is within `tol` ([`to_come_within`]).
fn settled(g: f64, before: Option<f64>, tol: f64, rounding: f64) -> bool {
    g <= rounding || to_come_within(g, before, tol)
}

/// Whether the likelihood still to come after a pass whose gain is `g`, at the
/// rate `ρ = √(g/before)` of it and the pass before, `g/(1 − ρ)`, is within
/// `limit`. A gain that does not shrink shows no rate, so it is not.
fn to_come_within(g: f64, before: Option<f64>, limit: f64) -> bool {
    before.is_some_and(|b| g < b && g <= limit * (1.0 - (g / b).sqrt()))
}

/// Whether a start that ends at a pass of gain `g` is at its maximum for every
/// use, within [`SOUND`] of it. Where the pass gained nothing past `rounding`,
/// that is what the arithmetic resolves: the rounding's own gain, or a fall,
/// which in exact arithmetic no pass has. Elsewhere it is the likelihood still
/// to come, whose rounding `tol` may be the larger over a great many rows.
fn sound(g: f64, before: Option<f64>, tol: f64, rounding: f64) -> bool {
    if g <= rounding {
        rounding.max(-g) <= SOUND
    } else {
        to_come_within(g, before, SOUND.max(tol))
    }
}

/// `ln N(y | μ, σ²)`.
#[inline]
fn log_normal(y: f64, mu: f64, var: f64) -> f64 {
    let e = y - mu;
    -0.5 * ((2.0 * std::f64::consts::PI * var).ln() + e * e / var)
}

impl Hmm {
    /// The regression's settings, where the model has a target.
    pub fn switching_cfg(&self) -> Option<&SwitchingCfg> {
        self.cfg.switching()
    }

    pub(super) fn sw(&self) -> Option<&Switching> {
        self.extras.as_deref().and_then(|e| e.switching.as_deref())
    }

    fn sw_mut(&mut self) -> Option<&mut Switching> {
        self.extras
            .as_deref_mut()
            .and_then(|e| e.switching.as_deref_mut())
    }

    /// The regressors, where the model has a target.
    pub fn n_regressors(&self) -> Option<usize> {
        self.cfg
            .switching()
            .map(|c| c.n_regressors(self.cfg.n_features))
    }

    /// Each regime's coefficients then its variance, as the last learned row
    /// left them, where the model has a target.
    pub fn regime_fit(&self, l: usize) -> Option<Vec<f64>> {
        let (sw, m) = (self.sw()?, self.n_regressors()?);
        let mut out = sw.coef[l * m..(l + 1) * m].to_vec();
        out.push(sw.var[l]);
        Some(out)
    }

    /// The prior variance's rows, `P₀`: `prior_rows`, 1 by default.
    fn sw_p0(&self) -> f64 {
        self.cfg.prior_rows.unwrap_or(1.0)
    }

    fn sw_learns(&self) -> bool {
        self.cfg.learn
    }

    /// The regression's state at the build.
    pub(super) fn switching_state(cfg: &super::HmmCfg) -> Option<Box<Switching>> {
        let sc = cfg.switching()?;
        let m = sc.n_regressors(cfg.n_features);
        let learn_t = cfg.learn && cfg.tvtp.is_none();
        Some(Box::new(Switching::new(cfg.k, m, sc, cfg.learn, learn_t)))
    }

    /// `Ŝ`'s emission blocks, `Σₖ pₖ (lam · ρₑ(k))`, into `stats`.
    fn sw_expected(sw: &Switching, p: &[f64], k: usize, lam: f64, stats: &mut Vec<f64>) {
        let dd = sw.rho_e.len() / (k * k).max(1);
        stats.clear();
        stats.resize(k * dd, 0.0);
        for (kk, &pk) in p.iter().enumerate() {
            let block = &sw.rho_e[kk * k * dd..(kk + 1) * k * dd];
            for (o, v) in stats.iter_mut().zip(block) {
                *o += pk * (lam * v);
            }
        }
    }

    /// The parameters in force at a row whose clock decays by `lam`, into
    /// `work.coef` and `work.var`: the M-step of the statistics aged to the
    /// row where the model learns, the fixed ones where it does not.
    fn sw_params_into(&self, lam: f64, work: &mut SwWork) -> bool {
        let sw = self.sw().expect("switching");
        let sc = self.cfg.switching().expect("switching");
        if !self.sw_learns() {
            work.coef.clone_from(&sw.coef);
            work.var.clone_from(&sw.var);
            return true;
        }
        let (k, m) = (self.cfg.k, sc.n_regressors(self.cfg.n_features));
        Self::sw_expected(sw, &self.p, k, lam, &mut work.stats);
        let unit = sw.own_size;
        let ms = MStep {
            cfg: sc,
            k,
            m,
            folds: &sw.folds,
            ridge: self.cfg.precision_prior * unit,
            p0: self.sw_p0() * unit,
            centre: &sw.centre,
            psi: &sw.psi,
            var_in: &sw.var,
            y0: sw.y0.unwrap_or(0.0),
            origin: &sw.origin,
        };
        ms.solve(&work.stats, &mut work.coef, &mut work.var, &mut work.solve)
    }

    /// The row's outputs under a target, written over `out`, with what the
    /// update needs in `work` and `sw_work`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sw_read_into(
        &self,
        x: &[f64],
        y: Option<f64>,
        exog: Option<f64>,
        lam: f64,
        out: &mut Vec<f64>,
        work: &mut RowWork,
        sw_work: &mut SwWork,
    ) -> SwRead {
        let k = self.cfg.k;
        let smooth = self.smoother().is_some();
        let n_out = Self::n_outputs_full(k, smooth, true);
        let nan = |out: &mut Vec<f64>| {
            out.clear();
            out.resize(n_out, f64::NAN);
        };
        if !self.seeded {
            nan(out);
            return SwRead::NotSeeded;
        }
        let sw = self.sw().expect("switching");
        let sc = self.cfg.switching().expect("switching");
        let m = sc.n_regressors(self.cfg.n_features);
        if !sw.regressors(sc, x, &mut sw_work.z) {
            nan(out);
            return SwRead::NoLags;
        }
        self.transition_at_into(exog, lam, work);
        if !self.sw_params_into(lam, sw_work) {
            nan(out);
            return SwRead::Failed;
        }
        let RowWork {
            pi,
            pred,
            logf,
            f_cur,
            post,
            terms,
            exps,
            ..
        } = work;
        pred.clear();
        pred.resize(k, 0.0);
        for (kk, &pk) in self.p.iter().enumerate() {
            for (l, o) in pred.iter_mut().enumerate() {
                *o += pk * pi[kk * k + l];
            }
        }
        sw_work.mu.clear();
        for l in 0..k {
            let beta = &sw_work.coef[l * m..(l + 1) * m];
            sw_work
                .mu
                .push(beta.iter().zip(&sw_work.z).map(|(b, z)| b * z).sum::<f64>());
        }
        let mean: f64 = pred.iter().zip(&sw_work.mu).map(|(p, mu)| p * mu).sum();
        logf.clear();
        let loglik = if let Some(y) = y {
            logf.extend((0..k).map(|l| log_normal(y, sw_work.mu[l], sw_work.var[l])));
            terms.clear();
            terms.extend((0..k).map(|l| {
                if pred[l] > 0.0 {
                    pred[l].ln() + logf[l]
                } else {
                    f64::NEG_INFINITY
                }
            }));
            let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if !top.is_finite() {
                nan(out);
                return SwRead::Failed;
            }
            exps.clear();
            exps.extend(terms.iter().map(|v| (v - top).exp()));
            let z: f64 = exps.iter().sum();
            post.clear();
            post.extend(exps.iter().map(|e| e / z));
            top + z.ln()
        } else {
            // No evidence: every regime's density is 1.
            logf.resize(k, 0.0);
            post.clone_from(pred);
            f64::NAN
        };
        let mut best = 0;
        for l in 1..k {
            if pred[l] > pred[best] {
                best = l;
            }
        }
        out.clear();
        out.extend_from_slice(&self.p);
        out.extend_from_slice(pred);
        out.push(best as f64);
        out.push(loglik);
        out.push(mean);
        if let Some(sm) = self.smoother() {
            let top_f = logf
                .iter()
                .zip(pred.iter())
                .filter(|(_, p)| **p > 0.0)
                .map(|(v, _)| *v)
                .fold(f64::NEG_INFINITY, f64::max);
            f_cur.clear();
            f_cur.extend(logf.iter().map(|v| (v - top_f).min(0.0).exp()));
            let start = out.len();
            out.resize(start + k, f64::NAN);
            if sm.span().is_none() {
                sm.read(pi, f_cur, &mut out[start..start + k]);
            }
        }
        if self.n_eff < self.cfg.min_weight {
            nan(out);
        }
        SwRead::Read(y.is_some())
    }

    /// `predict` under a target: the read at the row's decay, nothing moved.
    pub(super) fn sw_predict(
        &self,
        x: &[f64],
        y: Option<f64>,
        exog: Option<f64>,
        d_clock: f64,
    ) -> crate::Step {
        let mut out = crate::Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: Vec::new(),
            n_eff: self.n_eff,
            extra: None,
        };
        let mut work = RowWork::default();
        let mut sw_work = SwWork::default();
        let lam = self.counts_lam(d_clock);
        let lam_e = if self.sw_learns() {
            self.cfg.decay.factor(d_clock)
        } else {
            1.0
        };
        // The emission statistics age by the row's decay as the counts do;
        // the read takes one factor, so where only one of them learns the
        // other's is 1 and reads nothing.
        let lam = if self.cfg.tvtp.is_some() { lam_e } else { lam };
        if self.sw_read_into(x, y, exog, lam, &mut out.pred, &mut work, &mut sw_work)
            == SwRead::NoLags
        {
            out.withheld = crate::Reason::WarmRows;
        }
        out
    }

    /// A usable row's step under a target.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sw_step_in(
        &mut self,
        x: &[f64],
        y: Option<f64>,
        exog: Option<f64>,
        d_clock: f64,
        weight: f64,
        out: &mut crate::Step,
        work: &mut RowWork,
    ) {
        let learn = self.sw_learns();
        let lam = self.cfg.decay.factor(d_clock);
        // Every decayed sum ages over the row's clock before it is read, on
        // every row, as the Gaussian model's counts do: a zero-weight row
        // ages them as the gap it sits in would.
        if learn {
            self.a.iter_mut().for_each(|v| *v *= lam);
            let sw = self.sw_mut().expect("switching");
            sw.rho_e.iter_mut().for_each(|v| *v *= lam);
            sw.rho_t.iter_mut().for_each(|v| *v *= lam);
        }
        let mut sw_work = std::mem::take(&mut self.sw_mut().expect("switching").work);
        let read = self.sw_read_into(x, y, exog, 1.0, &mut out.pred, work, &mut sw_work);
        out.n_eff = self.n_eff;
        out.extra = None;
        if read == SwRead::NoLags {
            out.withheld = crate::Reason::WarmRows;
        }
        for (_, w) in &mut self.buffer {
            *w *= lam;
        }
        if weight <= 0.0 {
            let emitted_ok =
                self.seeded && matches!(read, SwRead::Read(_)) && self.smoothed_read(&out.pred);
            self.n_eff *= lam;
            if let Some(sm) = self.smoother_mut() {
                sm.zero_weight(emitted_ok);
            }
            self.sw_mut().expect("switching").work = sw_work;
            return;
        }
        let before = self.n_eff;
        self.n_eff = lam * before + if y.is_some() { weight } else { 0.0 };
        let has_z = read != SwRead::NoLags && {
            let sw = self.sw().expect("switching");
            let sc = self.cfg.switching().expect("switching");
            sw.regressors(sc, x, &mut sw_work.z)
        };
        if !self.seeded {
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            if let (true, Some(yv)) = (has_z, y) {
                let held: f64 = self.buffer.iter().map(|(_, w)| *w).sum();
                let sw = self.sw_mut().expect("switching");
                sw.own_size = crate::own_size::after(sw.own_size, held, weight);
                let mut row = sw_work.z.clone();
                row.push(yv);
                if self.cfg.tvtp.is_some() {
                    row.push(exog.filter(|v| v.is_finite()).unwrap_or(0.0));
                }
                self.buffer.push((row, weight));
            }
            self.sw_push_lag(y);
            let span = self.cfg.warm_clock.zip(self.row_stamp);
            let due = match span {
                Some((d, now)) => crate::clock_span::start_due(
                    &mut self.warm_first,
                    now,
                    d,
                    self.buffer.len(),
                    self.cfg.k,
                ),
                None => self.buffer.len() >= self.cfg.warm_rows,
            };
            if span.is_some() {
                let (bytes, cap) = (self.warm_bytes(self.buffer.len()), self.warm_cap());
                self.held_cap().note(bytes, cap);
            }
            self.sw_mut().expect("switching").work = sw_work;
            if due && !self.buffer.is_empty() {
                self.sw_seed();
            }
            return;
        }
        if learn && !(y.is_some() && matches!(read, SwRead::Read(_))) {
            // The row's decay rounded the sums, and it adds no weight.
            let sw = self.sw_mut().expect("switching");
            sw.folds.iter_mut().for_each(|c| *c += 1.0);
        }
        let SwRead::Read(_) = read else {
            if read == SwRead::Failed {
                self.solve_failures += 1;
            }
            // A row the model could not read teaches nothing, and the chain
            // stays where it was.
            self.n_eff = lam * before;
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            self.sw_push_lag(y);
            self.sw_mut().expect("switching").work = sw_work;
            return;
        };
        if learn {
            if y.is_some() {
                let dl = SwitchingCfg::stat_len(self.n_regressors().expect("switching"));
                let held: f64 = sw_work.stats.chunks_exact(dl).map(|s| s[dl - 1]).sum();
                let sw = self.sw_mut().expect("switching");
                sw.own_size = crate::own_size::after(sw.own_size, held, weight);
                for (l, c) in sw.folds.iter_mut().enumerate() {
                    let n = sw_work.stats[(l + 1) * dl - 1];
                    *c = folds_after(*c, n, weight * work.post[l]);
                }
            }
            self.sw_update(y, weight, work, &mut sw_work);
        }
        let emitted_ok = self.smoothed_read(&out.pred);
        self.smooth_advance(work, emitted_ok);
        std::mem::swap(&mut self.p, &mut work.post);
        self.sw_push_lag(y);
        if learn {
            // The fit after the row, which `coef` reports and the next row's
            // coupled step weighs by.
            let ok = self.sw_params_into(1.0, &mut sw_work);
            let sw = self.sw_mut().expect("switching");
            if ok {
                sw.coef.clone_from(&sw_work.coef);
                sw.var.clone_from(&sw_work.var);
            } else {
                self.solve_failures += 1;
            }
        }
        self.sw_mut().expect("switching").work = sw_work;
    }

    /// The target into the lag ring, newest first; `None` where it is absent.
    fn sw_push_lag(&mut self, y: Option<f64>) {
        let order = self.cfg.switching().map_or(0, |c| c.order);
        if order == 0 {
            return;
        }
        let sw = self.sw_mut().expect("switching");
        sw.lags.insert(0, y);
        sw.lags.truncate(order);
    }

    /// Cappé's recursion over the row: `ρ(k) ← Σᵢ r(i|k) ρ(i) + w s(i, k,
    /// y)` from the row's `Π` and `p̃` in `work`, then `a = Σₖ pₖ ρₜ(k)`
    /// at the row's filtered `p` (`work.post`). The statistics have aged
    /// already.
    fn sw_update(&mut self, y: Option<f64>, weight: f64, work: &RowWork, sw_work: &mut SwWork) {
        let k = self.cfg.k;
        let m = self.n_regressors().expect("switching");
        let dl = SwitchingCfg::stat_len(m);
        // `r(i|k)`, `K*K` with `k` outer.
        sw_work.r.clear();
        sw_work.r.resize(k * k, 0.0);
        for kk in 0..k {
            let den = work.pred[kk];
            for i in 0..k {
                sw_work.r[kk * k + i] = if den > 0.0 {
                    self.p[i] * work.pi[i * k + kk] / den
                } else {
                    self.p[i]
                };
            }
        }
        sw_work.stat.clear();
        sw_work.stat.resize(dl, 0.0);
        if let Some(yv) = y {
            let sc = self.cfg.switching().expect("switching");
            // The first learned row is the origin where no start chose one.
            if sc.intercept && self.sw().expect("switching").y0.is_none() {
                let origin = sc.origin(&sw_work.z);
                let sw = self.sw_mut().expect("switching");
                (sw.y0, sw.origin) = (y, origin);
            }
            let sw = self.sw().expect("switching");
            about_origin(&sw_work.z, &sw.origin, &mut sw_work.dz);
            let yt = yv - sw.y0.unwrap_or(0.0);
            add_stat(&mut sw_work.stat, &sw_work.dz, yt, weight);
        }
        let sw = self.sw_mut().expect("switching");
        let kd = k * dl;
        sw_work.next_e.clear();
        sw_work.next_e.resize(k * kd, 0.0);
        for kk in 0..k {
            let dst = &mut sw_work.next_e[kk * kd..(kk + 1) * kd];
            for i in 0..k {
                let r = sw_work.r[kk * k + i];
                if r == 0.0 {
                    continue;
                }
                for (o, v) in dst.iter_mut().zip(&sw.rho_e[i * kd..(i + 1) * kd]) {
                    *o += r * v;
                }
            }
            if y.is_some() {
                for (o, v) in dst[kk * dl..(kk + 1) * dl].iter_mut().zip(&sw_work.stat) {
                    *o += v;
                }
            }
        }
        std::mem::swap(&mut sw.rho_e, &mut sw_work.next_e);
        if !sw.rho_t.is_empty() {
            let kt = k * k;
            sw_work.next_t.clear();
            sw_work.next_t.resize(k * kt, 0.0);
            for kk in 0..k {
                let dst = &mut sw_work.next_t[kk * kt..(kk + 1) * kt];
                for i in 0..k {
                    let r = sw_work.r[kk * k + i];
                    if r == 0.0 {
                        continue;
                    }
                    for (o, v) in dst.iter_mut().zip(&sw.rho_t[i * kt..(i + 1) * kt]) {
                        *o += r * v;
                    }
                }
                if y.is_some() {
                    for a in 0..k {
                        dst[a * k + kk] += weight * sw_work.r[kk * k + a];
                    }
                }
            }
            std::mem::swap(&mut sw.rho_t, &mut sw_work.next_t);
            let rho_t = std::mem::take(&mut sw.rho_t);
            self.a.iter_mut().for_each(|v| *v = 0.0);
            for (kk, &pk) in work.post.iter().enumerate() {
                for (o, v) in self.a.iter_mut().zip(&rho_t[kk * kt..(kk + 1) * kt]) {
                    *o += pk * v;
                }
            }
            self.sw_mut().expect("switching").rho_t = rho_t;
        }
    }
}

impl Hmm {
    /// A break in the lag ring (a session change, a capped gap): the lags
    /// start over, and nothing else moves.
    pub(super) fn sw_clear_lags(&mut self) {
        if let Some(sw) = self.sw_mut() {
            sw.lags.clear();
        }
    }

    /// A loaded state with a target, checked as `restore` checks the
    /// Gaussian one: every field the shape its settings give it, and every
    /// weight a value a stream writes.
    pub(super) fn sw_restored(self) -> Result<Self, crate::StateError> {
        let sc = self.cfg.switching().expect("switching");
        let (k, d) = (self.cfg.k, self.cfg.n_features);
        let m = sc.n_regressors(d);
        let width = m + 1 + usize::from(self.cfg.tvtp.is_some());
        let learn_t = self.cfg.learn && self.cfg.tvtp.is_none();
        let smoother_ok = match (self.cfg.smooth_lag(), self.smoother()) {
            (Some(lag), Some(sm)) => sm.is_valid(k, lag, self.cfg.tvtp.is_some()),
            (None, Some(sm)) if self.cfg.smooth_span().is_some() => {
                sm.span() == self.cfg.smooth_span() && sm.is_valid(k, 0, self.cfg.tvtp.is_some())
            }
            // Under a span, a state holds its smoother.
            (None, None) => self.cfg.smooth_span().is_none(),
            _ => false,
        };
        let non_neg = |v: f64| v.is_finite() && v >= 0.0;
        let shaped = self.states.is_empty()
            && self.diag_states.is_empty()
            && self.factor_states.is_empty()
            && self.spherical_states().is_empty()
            && self.data_w().is_empty()
            && self.stabilized.is_none()
            && self.p.len() == k
            && self.a.len() == k * k
            && self.buffer.iter().all(|(x, _)| x.len() == width)
            && !(self.seeded && !self.buffer.is_empty())
            && self.place.is_some()
                == (self.cfg.warm_clock.is_some() || self.cfg.smooth_span().is_some())
            && !(self.warm_first.is_some() && self.cfg.warm_clock.is_none())
            && !(self.over.is_some()
                && self.cfg.warm_clock.is_none()
                && self.cfg.smooth_span().is_none())
            && smoother_ok
            && self
                .sw()
                .is_some_and(|sw| sw.is_valid(k, m, sc.order, self.cfg.learn, learn_t));
        if !shaped {
            return Err(crate::model::damaged(
                "hmm",
                "its saved values have the wrong shape",
            ));
        }
        let weights_ok = non_neg(self.n_eff)
            && self.p.iter().copied().all(non_neg)
            && self.p.iter().sum::<f64>() > 0.0
            && self.a.iter().copied().all(non_neg)
            && self
                .buffer
                .iter()
                .all(|(x, w)| non_neg(*w) && x.iter().all(|v| v.is_finite()));
        if !weights_ok {
            return Err(crate::model::damaged(
                "hmm",
                "its saved weights hold a value no stream writes",
            ));
        }
        if self.cfg.warm_clock.is_some() {
            let bytes = self.warm_bytes(self.buffer.len());
            let cap = self.warm_cap();
            if bytes > cap {
                return Err(crate::model::damaged(
                    "hmm",
                    format!("it holds {bytes} bytes, past its warm-up cap of {cap}"),
                ));
            }
        }
        Ok(self)
    }
}

/// One row the seeding holds: regressors, target, exogenous value, weight.
pub(super) struct HeldRow<'a> {
    pub(super) z: &'a [f64],
    pub(super) y: f64,
    pub(super) exog: Option<f64>,
    pub(super) w: f64,
}

impl Hmm {
    /// The rows the seeding holds, read from the buffer.
    fn sw_held(&self, m: usize) -> Vec<HeldRow<'_>> {
        let tvtp = self.cfg.tvtp.is_some();
        self.buffer
            .iter()
            .map(|(row, w)| HeldRow {
                z: &row[..m],
                y: row[m],
                exog: tvtp.then(|| row[m + 1]),
                w: *w,
            })
            .collect()
    }

    /// The chances' step: the counts are `trans`, and what they raise `Q` by.
    pub(super) fn sw_chances(&mut self, trans: &[f64]) -> f64 {
        let (k, unit) = (self.cfg.k, self.sw().expect("switching").own_size);
        let old = self.transition();
        self.a.copy_from_slice(trans);
        let count = |i: usize, j: usize| trans[i * k + j] + unit * self.prior(i, j);
        let size: Vec<f64> = (0..k).map(|i| (0..k).map(|j| count(i, j)).sum()).collect();
        chances_gain(&old, &self.transition(), &size)
    }

    /// Seed the regimes from the held rows by batch EM (the module docs).
    pub(super) fn sw_seed(&mut self) {
        let k = self.cfg.k;
        let sc = self.cfg.switching().expect("switching").clone();
        let m = sc.n_regressors(self.cfg.n_features);
        let dl = SwitchingCfg::stat_len(m);
        let unit = self.sw().expect("switching").own_size;
        let ridge = self.cfg.precision_prior * unit;
        let p0 = self.sw_p0() * unit;
        let rows_owned: Vec<(Vec<f64>, f64, Option<f64>, f64)> = self
            .sw_held(m)
            .iter()
            .map(|r| (r.z.to_vec(), r.y, r.exog, r.w))
            .collect();
        let held: Vec<HeldRow<'_>> = rows_owned
            .iter()
            .map(|(z, y, e, w)| HeldRow {
                z,
                y: *y,
                exog: *e,
                w: *w,
            })
            .collect();
        let y0 = if sc.intercept { held[0].y } else { 0.0 };
        let mid: Vec<f64> = (0..m)
            .map(|j| middle(held.iter().map(|r| r.z[j])))
            .collect();
        let origin = sc.origin(&mid);
        let mut dz = Vec::new();
        // Each sum below is over every held row, however little of it.
        let folds = vec![held.len() as f64; k];
        // The pooled ridge fit, its residuals, and their variance.
        let mut pooled = vec![0.0; dl];
        for r in &held {
            about_origin(r.z, &origin, &mut dz);
            add_stat(&mut pooled, &dz, r.y - y0, r.w);
        }
        let mut s = Solve::default();
        let mut pc = Vec::new();
        let mut pv = Vec::new();
        let one = SwitchingCfg {
            switching: vec![true; m],
            switching_variance: true,
            ..sc.clone()
        };
        let zeros = vec![0.0; m];
        let (one_psi, one_var) = ([1.0], [1.0]);
        let pooled_ms = MStep {
            cfg: &one,
            k: 1,
            m,
            folds: &folds[..1],
            ridge,
            p0: 0.0,
            centre: &zeros,
            psi: &one_psi,
            var_in: &one_var,
            y0: 0.0,
            origin: &origin,
        };
        // `pc` is in shifted units here: the centre is 0 and `y₀` is 0.
        let ok = pooled_ms.solve(&pooled, &mut pc, &mut pv, &mut s);
        let resid: Vec<f64> = held
            .iter()
            .map(|r| {
                let fit: f64 = if ok {
                    r.z.iter().zip(&pc).map(|(z, b)| z * b).sum()
                } else {
                    0.0
                };
                r.y - y0 - fit
            })
            .collect();
        let wsum: f64 = held.iter().map(|r| r.w).sum();
        let rmean = held.iter().zip(&resid).map(|(r, e)| r.w * e).sum::<f64>() / wsum;
        let mut v = held
            .iter()
            .zip(&resid)
            .map(|(r, e)| r.w * (e - rmean) * (e - rmean))
            .sum::<f64>()
            / wsum;
        if !(v > 0.0 && v.is_finite()) {
            // A target the regressors fit exactly: a variance at the rounding
            // of the target's scale, so that every density is finite.
            let scale = held.iter().map(|r| r.w * (r.y - y0).powi(2)).sum::<f64>() / wsum;
            v = f64::EPSILON * (1.0 + scale);
        }
        // The pooled fit in the target's units, every regime's prior centre.
        let mut centre = vec![0.0; k * m];
        for l in 0..k {
            for j in 0..m {
                centre[l * m + j] =
                    if ok { pc[j] } else { 0.0 } + if sc.intercept && j == 0 { y0 } else { 0.0 };
            }
        }
        let psi = vec![v; k];
        // The rows cut into `K` bins of equal weight by their residual, or
        // its size where only the variance switches.
        let any_switch = sc.switching.iter().any(|v| *v);
        let mut order: Vec<usize> = (0..held.len()).collect();
        let key = |i: usize| if any_switch { resid[i] } else { resid[i].abs() };
        order.sort_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
        let mut stats = vec![0.0; k * dl];
        let mut cum = 0.0;
        for &i in &order {
            let r = &held[i];
            let mid = cum + 0.5 * r.w;
            cum += r.w;
            let l = ((mid / wsum * k as f64) as usize).min(k - 1);
            about_origin(r.z, &origin, &mut dz);
            add_stat(&mut stats[l * dl..(l + 1) * dl], &dz, r.y - y0, r.w);
        }
        let mut coef = Vec::new();
        let mut var = Vec::new();
        let start = MStep {
            cfg: &sc,
            k,
            m,
            folds: &folds,
            ridge,
            p0,
            centre: &centre,
            psi: &psi,
            var_in: &psi,
            y0,
            origin: &origin,
        };
        if !start.solve(&stats, &mut coef, &mut var, &mut s) {
            coef.clone_from(&centre);
            var.clone_from(&psi);
            self.solve_failures += 1;
        }
        let learn_t = self.cfg.tvtp.is_none();
        self.a.iter_mut().for_each(|v| *v = 0.0);
        // Batch EM: forward-backward at the parameters, the M-step of what it
        // expects, until the steps end (`settled`).
        let mut before = None;
        let mut at_maximum = false;
        let mut trans = vec![0.0; k * k];
        for _ in 0..SEED_ITERATIONS {
            let Some(ll) =
                self.sw_forward_backward(&held, &coef, &var, (y0, &origin), &mut stats, &mut trans)
            else {
                self.solve_failures += 1;
                break;
            };
            let mut gain = if learn_t {
                self.sw_chances(&trans)
            } else {
                0.0
            };
            let ms = MStep {
                cfg: &sc,
                k,
                m,
                folds: &folds,
                ridge,
                p0,
                centre: &centre,
                psi: &psi,
                var_in: &var,
                y0,
                origin: &origin,
            };
            let (mut c2, mut v2) = (Vec::new(), Vec::new());
            if !ms.solve(&stats, &mut c2, &mut v2, &mut s) {
                self.solve_failures += 1;
                break;
            }
            // In log-likelihood units, whatever the weights' scale, and held to
            // the rounding of the likelihood's size.
            gain = (gain + ms.gain(&s, (&coef, &var), (&c2, &v2))) / unit;
            let rounding = ms.rounding(&s, &c2, &v2) / unit;
            coef = c2;
            var = v2;
            let tol = 1e3 * f64::EPSILON * (1.0 + ll.abs());
            // Read off the last pass there is, at the cap too.
            at_maximum = sound(gain, before, tol, rounding);
            if settled(gain, before, tol, rounding) {
                break;
            }
            before = Some(gain);
        }
        if !at_maximum {
            self.solve_failures += 1;
        }
        // The online statistics from one pass of the recursion at the fit,
        // which is the batch E-step's expectation conditioned on the last
        // held row's regime.
        self.seeded = true;
        {
            let sw = self.sw_mut().expect("switching");
            sw.coef.clone_from(&coef);
            sw.var.clone_from(&var);
            sw.centre.clone_from(&coef);
            sw.psi.clone_from(&var);
            sw.folds.clone_from(&folds);
        }
        self.sw_replay(&held, &coef, &var, (y0, &origin));
        self.buffer.clear();
        if let Some(sm) = self.smoother_mut() {
            sm.discard_row();
        }
    }

    /// Cappé's recursion over `held` from the start, at fixed parameters --
    /// `coef`, `var`, and the `Π` the counts in force give -- leaving the
    /// statistics, the counts and the filter of the rows at them (`y₀` the
    /// statistics' shift).
    pub(super) fn sw_replay(
        &mut self,
        held: &[HeldRow<'_>],
        coef: &[f64],
        var: &[f64],
        (y0, origin): (f64, &[f64]),
    ) {
        let k = self.cfg.k;
        let m = coef.len() / k;
        {
            let intercept = self.cfg.switching().is_some_and(|c| c.intercept);
            let sw = self.sw_mut().expect("switching");
            sw.rho_e.iter_mut().for_each(|v| *v = 0.0);
            sw.rho_t.iter_mut().for_each(|v| *v = 0.0);
            sw.y0 = intercept.then_some(y0);
            sw.origin.copy_from_slice(origin);
        }
        // `Π` is the fit's throughout: the counts it is read from are put
        // back for each row's read, and the recursion's left at the end.
        let counts = self.a.clone();
        self.p.iter_mut().for_each(|v| *v = 1.0 / k as f64);
        let mut work = RowWork::default();
        let mut sw_work = SwWork::default();
        for r in held {
            let after = std::mem::replace(&mut self.a, counts.clone());
            self.transition_at_into(r.exog, 1.0, &mut work);
            self.a = after;
            sw_work.z.clear();
            sw_work.z.extend_from_slice(r.z);
            let RowWork { pi, pred, post, .. } = &mut work;
            pred.clear();
            pred.resize(k, 0.0);
            for (kk, &pk) in self.p.iter().enumerate() {
                for (l, o) in pred.iter_mut().enumerate() {
                    *o += pk * pi[kk * k + l];
                }
            }
            let terms: Vec<f64> = (0..k)
                .map(|l| {
                    let mu: f64 = coef[l * m..(l + 1) * m]
                        .iter()
                        .zip(r.z)
                        .map(|(b, z)| b * z)
                        .sum();
                    if pred[l] > 0.0 {
                        pred[l].ln() + log_normal(r.y, mu, var[l])
                    } else {
                        f64::NEG_INFINITY
                    }
                })
                .collect();
            let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            post.clear();
            if top.is_finite() {
                let e: Vec<f64> = terms.iter().map(|t| (t - top).exp()).collect();
                let zsum: f64 = e.iter().sum();
                post.extend(e.iter().map(|v| v / zsum));
            } else {
                post.clone_from(pred);
            }
            self.sw_update(Some(r.y), r.w, &work, &mut sw_work);
            std::mem::swap(&mut self.p, &mut work.post);
        }
    }

    /// One forward-backward pass over the held rows at the parameters:
    /// each regime's expected statistic into `stats` (`K*D`), the expected
    /// transitions into `trans` (`K*K`), and the log-likelihood. `None` where
    /// a row has no density under any regime the chain can be in. A regime
    /// whose filtered share is under the least double at a row is out of the
    /// pass from there, as it is out of the filter.
    pub(super) fn sw_forward_backward(
        &self,
        held: &[HeldRow<'_>],
        coef: &[f64],
        var: &[f64],
        (y0, origin): (f64, &[f64]),
        stats: &mut [f64],
        trans: &mut [f64],
    ) -> Option<f64> {
        let k = self.cfg.k;
        let n = held.len();
        let m = coef.len() / k;
        let dl = SwitchingCfg::stat_len(m);
        let mut work = RowWork::default();
        let mut pis = Vec::with_capacity(n * k * k);
        // `p̃ₜ`, each regime's chance before its row, and `αₜ`, after it.
        let mut reach = vec![0.0; n * k];
        let mut alpha = vec![0.0; n * k];
        let mut terms = vec![0.0; k];
        let mut ll = 0.0;
        let mut prev = vec![1.0 / k as f64; k];
        for (t, r) in held.iter().enumerate() {
            self.transition_at_into(r.exog, 1.0, &mut work);
            pis.extend_from_slice(&work.pi);
            // Each regime's `ln p̃ + ln f` about the largest, as the filter
            // reads a row (`read_into`).
            for l in 0..k {
                let mu: f64 = coef[l * m..(l + 1) * m]
                    .iter()
                    .zip(r.z)
                    .map(|(b, z)| b * z)
                    .sum();
                let p: f64 = prev
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p * work.pi[i * k + l])
                    .sum();
                reach[t * k + l] = p;
                // `-inf` for a regime the chain cannot be in.
                terms[l] = p.ln() + log_normal(r.y, mu, var[l]);
            }
            let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let row = &mut alpha[t * k..(t + 1) * k];
            for (a, v) in row.iter_mut().zip(&terms) {
                *a = (v - top).exp();
            }
            // At least 1, the largest term's own; a NaN where no regime has a
            // density (`-inf` less itself), or the parameters are none.
            let z: f64 = row.iter().sum();
            if z.is_nan() {
                return None;
            }
            ll += top + z.ln();
            row.iter_mut().for_each(|a| *a /= z);
            prev.copy_from_slice(&alpha[t * k..(t + 1) * k]);
        }
        stats.iter_mut().for_each(|v| *v = 0.0);
        trans.iter_mut().for_each(|v| *v = 0.0);
        // Backward by the chain's own chances (Kim 1994): given the regime at a
        // row, the one before it does not depend on the rows after, so
        // `ξₜ(i, j) = γₜ(j) αₜ₋₁(i) Πᵢⱼ / p̃ₜ(j)` and `γₜ₋₁(i) = Σⱼ ξₜ(i, j)`.
        // It reads no density, so it loses only what the filter loses.
        let uniform = vec![1.0 / k as f64; k];
        let mut g = alpha[(n - 1) * k..].to_vec();
        let mut next = vec![0.0; k];
        let mut dz = Vec::new();
        for t in (0..n).rev() {
            let r = &held[t];
            about_origin(r.z, origin, &mut dz);
            for l in 0..k {
                add_stat(&mut stats[l * dl..(l + 1) * dl], &dz, r.y - y0, r.w * g[l]);
            }
            // From the uniform start at the first row, as the online
            // recursion takes it.
            let before = if t == 0 {
                &uniform[..]
            } else {
                &alpha[(t - 1) * k..t * k]
            };
            let pi = &pis[t * k * k..(t + 1) * k * k];
            next.iter_mut().for_each(|v| *v = 0.0);
            for j in (0..k).filter(|&j| reach[t * k + j] > 0.0) {
                for i in 0..k {
                    // The quotient first: at most 1, however small `p̃` is.
                    let xi = g[j] * (before[i] * pi[i * k + j] / reach[t * k + j]);
                    trans[i * k + j] += r.w * xi;
                    next[i] += xi;
                }
            }
            // Its sum stays 1, to a rounding a row.
            std::mem::swap(&mut g, &mut next);
        }
        Some(ll)
    }
}

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
#[path = "switching/ae_tests.rs"]
mod ae_tests;
#[cfg(test)]
mod tests_about;
#[cfg(test)]
mod tests_folds;
#[cfg(test)]
mod tests_origin;
#[cfg(test)]
mod tests_reach;
#[cfg(test)]
mod tests_settled;
