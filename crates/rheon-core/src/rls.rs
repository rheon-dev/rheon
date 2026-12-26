//! Recursive least squares (docs/PLAN.md §4.2), in square-root information
//! (QR) form.
//!
//! The model is decayed ridge least squares solved exactly every row -- the
//! `ridge_scale` mode of [`crate::EwRidge`], which the agreement test exploits:
//!
//! ```text
//! A   <- lam A   + w z z^T          A_0 = delta m I
//! b_j <- lam b_j + w y_j z          b_0 = delta m coef0_j
//! beta_j = A^-1 b_j
//! ```
//!
//! with `m` the rows' mean weight (*The prior's unit*, below; 1 at weights
//! of 0 and 1).
//!
//! Neither `A` nor its inverse `P` is stored. The state is the Cholesky factor
//! `R` of `A` (upper triangular, `A = R^T R`) and `u_j = R^-T b_j`; a row is
//! folded in by the `k` Givens rotations that re-triangularize the stacked
//! matrix, and the coefficients come from one back-substitution:
//!
//! ```text
//! R <- sqrt(lam) R,   u_j <- sqrt(lam) u_j                (decay)
//! [ R        u    ]       [ R'  u' ]
//! [ sw z^T   sw y ]  =  Q [ 0   e  ]      sw = sqrt(w)     (rotations)
//! beta_j = R'^-1 u'_j                                     (back-substitution)
//! ```
//!
//! This is O(k^2) per row, like the textbook gain/covariance recursion
//! `P <- (P - g z^T P) / lam`, which is what this model used to be. That
//! recursion is unfit for unbounded streams (docs/IMPROVEMENTS.md C5): the
//! one-ulp asymmetry between `g_i (Pz)_j` and `g_j (Pz)_i` is never touched
//! by the rank-1 downdate and is multiplied by `1/lam` every row, so `P` is
//! garbage after ~60 half-lives on any data; and a row whose information
//! exceeds the prior's by `1/ulp` in some direction (a feature ~1e8 times its
//! usual scale) cancels that direction of `P` to zero or to rounding noise,
//! and a zero never regrows because the only growth `P` has is
//! multiplicative -- the coefficient is frozen for good. Rotations are
//! orthogonal: nothing cancels, an outlier's information decays with
//! `sqrt(lam)` per row like everything else, and every later row is kept.
//!
//! `delta` is the classic RLS prior strength (`P_0 = I / delta`, i.e.
//! `A_0 = delta I`), and the intercept is penalized too. It is
//! [`crate::EwRidge`]'s `ridge` under `ridge_scale = "sum"`, a prior on the
//! sums that fades as the rows arrive, and **not** its default `ridge`, a
//! penalty on the means that never fades; the two were one name until
//! docs/PLAN.md task 195 (N11; review round 4, CA7). Its unit is the
//! features' squared, summed: `A` is `Σ w z zᵀ`.
//!
//! **The prior's unit** (PLAN 788). `delta` is a count of rows of the
//! stream's own size, the learned rows' decayed mean weight `m = Σ λ^a w /
//! Σ λ^a` ([`crate::own_size`]), so the prior due is `δ T m` (`T` the
//! decays' product, [`Rls::faded`]) and a factor on every weight moves no
//! fit. `m` moves with the rows, and a multiple of the identity added to a
//! factored matrix is `k` rank-1 changes, `O(k³)`, so the factor holds the
//! prior at the mean it was last sized at, `δ T sized`, and re-sizes it to
//! `δ T m` (`k` rows `√|Δ| e_i`, right-hand sides `√|Δ| coef_prior_ji`,
//! rotated in, or out by hyperbolic rotations where `Δ = δ T (m − sized)`
//! is below 0) only when
//!
//! ```text
//! √δ · T · |m − sized| / m  >  0.001 · √(W / m)        W the learned rows' weight
//! ```
//!
//! the prior's error, acting on coefficients of the size the prior states,
//! against `0.001` of the noise in the weighted sums: to first order the
//! prediction stays within `0.001` of its own standard error of the one a
//! prior re-sized every row gives, with no count of rows in the rule. At
//! weights of 0 and 1, or all `c`, `m` never moves and nothing is re-sized;
//! measured on simulated streams of uneven weight, three in four of the
//! first hundred rows re-size at `delta` 1 and almost none after the first
//! thousand, and over 100,000 rows of five features `rls` costs 1.02 times
//! an absolute prior's instructions at a half-life of 200 and 1.03 without
//! decay. The comparison decides a discrete outcome
//! from a decay the platform's math library forms (`λ = 0.5^(Δt/h)`): on a
//! tie at the rounding two platforms can re-size a row apart, which moves
//! the rows after it by up to `0.001` of their standard error rather than
//! by ulps (the first of the math library's four cases; `docs/TESTING.md`).
//! It agrees with [`crate::EwRidge`]'s `ridge_scale = "sum"`, which adds
//! `δ T m` at its solve, exactly at weights of 0 and 1, at constant weights
//! and at every factor of a power of two on the weights, and within that
//! share of the standard error otherwise. The sums read a row of weight `k`
//! as `k` copies at its stamp; the prior's count does not, since `m` counts
//! rows and the row of weight `k` is one row of it: every row at weight
//! `k` is `k` copies of every row under `δ k`, and at uneven weights the two
//! part by the prior's share, which fades with it.
//!
//! **A feature that holds one value winds the fit up** (docs/PLAN.md task
//! 217). The prior fades with the sums, so nothing holds a coefficient in a
//! direction the data stop exciting. A feature held at a value `c` other
//! than 0 shows the fit only `intercept + c·slope`. The information that
//! tells the slope from the intercept, `v = (−c, 1)`, then decays by `lam`
//! a row with nothing to renew it, while each row's rotations add rounding
//! at the size of the direction the row does excite. Once `vᵀ A v` is under
//! that rounding, the slope is read from it and wanders. Measured on
//! `tests/held_values.rs`'s stream (`half_life` 20 rows, `delta` 1, noise
//! 0.17; a feature that moved for 300 rows, held for 150 half-lives, then
//! moved again for 10):
//!
//! ```text
//! held at        slope while held     first past 1   pred − y once it moves (rms / worst)
//! 0.87           −3.1e13 .. 3.0e13    54 half-lives  3.1e11 / 4.4e12
//! 1,000          −8.3e9  .. 8.1e9     43             8.3e7  / 1.2e9
//! 1e8            −4.6e5  .. 4.5e5     62             4.6e3  / 6.5e4
//! 0.37, row 0 on −3.0e13 .. 3.1e13    50             7.0e11 / 9.9e12
//! 0              0.41    .. 0.53      never          0.20   / 0.74
//! ```
//!
//! A feature constant from its first row winds up as one held after moving
//! does (at 1,000 and 1e8 from 59 and 76 half-lives). The fit holds for
//! some 30 half-lives in every case measured. Held at exactly 0, the
//! feature excites nothing in that direction, both of its sums decay
//! alike, and the slope stays where it was. [`crate::EwRidge`]'s default
//! `ridge` is a penalty on the means that never fades, and it centres each
//! feature: on the same streams its slope stays between 0 and 0.51 and its
//! error once the feature moves is 0.19 to 0.20 rms, at every level and
//! from the first row. Use it for a long-running stream whose features can
//! go quiet.
//!
//! **A long step** (PLAN 923). Decay scales `A` and `b` alike, so it leaves
//! the coefficients and takes their precision. Taken whole over a long gap
//! it leaves nothing of `A`, the next rows are fitted exactly, and `m` rows
//! after it the error is about `k / (m - k - 1)` noise variances, though
//! the coefficients the gap began with may still have been good. So a step
//! stops where the fit would be left too few rows to hold them:
//!
//! ```text
//! lam = lam^d                                     where lam^d n >= L or n < L
//!     = L / n                                     elsewhere
//! n = W / m       W the learned rows' weight, m their mean: the rows held
//! L = min((k - q) / 4, (n_kish - 1) / 2)          q equality constraints
//! ```
//!
//! *A quarter row a coefficient.* Let the old fit be good, and keep it at
//! weight `p` in each direction. After `j` rows of weight `w` the estimate
//! in one direction carries `j w^2 / (p + j w)^2` of the noise's variance,
//! at most `w / (4 p)`, reached at `j w = p`; over `k` of them at most `k w
//! / (4 p)`. That stays within the noise's own variance, on every row after
//! the gap, where `p >= k w / 4`. So `(k - q) / 4` rows is where the most
//! the new rows can add to the error is one row's noise, and no constant is
//! chosen. The sum over directions takes the new rows' second moments to be
//! the old ones', whatever those are, and their weights too: features ten
//! times larger after the gap read up to 19.9 noise variances (ten
//! features; 209 at the whole decay). `w` is the size of the rows to come,
//! which the state knows as the mean weight `m`: a single row's own weight
//! would let one light row forget the rest. The fit still forgets a truth
//! that moved: `k` rows after the gap the old rows are a fifth of what is
//! held, or less.
//!
//! *What an even clock leaves.* Rows of equal weight a constant `lam` apart
//! have `n_kish = (1 + lam) / (1 - lam)` and `n = 1 / (1 - lam)`, so
//! `(n_kish - 1) / 2 = lam n` is what one more such step leaves. On such a
//! clock the second term of `L` so keeps the half-life the spec asks for at
//! any length. Without it a half-life under about `k / 6` rows would be
//! lengthened on every row, and the first `k / 4` rows of a stream would not
//! decay. At uneven weights or steps the two part, and a half-life that
//! short is lengthened on some rows: at ten features and exponential steps,
//! 59% of them at a half-life of the mean step, 8% at three, none at 20.
//!
//! Every sum of the fit decays by the same `lam`. `weight_sum`, which counts
//! the rows of a null target too, goes on by `lam^d` and is no less than the
//! fit's weight: the weight a row reports covers the rows its fit is read
//! from, and a run of null targets, over which the fit is held at `L`, does
//! not pile up in it undecayed. The start gate's counts do not age. A row
//! that comes late keeps the decay of its own age. The comparison decides on
//! rounded values, so a difference under `2^-40` of `n` keeps `lam^d`.
//!
//! Null policy deviation, documented: a row with ANY null target is predict-only
//! for all targets, because `R` is shared across targets and a per-target
//! update would desynchronize it.
//!
//! **Readiness (docs/PLAN.md task 116; docs/WARMUP-AND-CONVERGENCE.md
//! §2.1).** The fit is linear in the past targets, `beta = A⁻¹ b`, so for
//! homoskedastic noise of variance `σ²` the estimation variance of the
//! prediction at `z` is, exactly,
//!
//! ```text
//! Var(z' beta) = σ² z' A⁻¹ G₂ A⁻¹ z,    G₂ = Σ λ^(2i) w_i² z_i z_i'
//! ```
//!
//! (the prior's `delta λ^t` in `b` is a constant, not a variance). For a
//! design whose covariance is constant over the memory window,
//! `G₂ = (s₂ / s₁) G` with `G = Σ λ^i w_i z_i z_i'` the data's part of `A`,
//! `s₁ = Σ λ^i w_i` the weight of the rows the fit learned and
//! `s₂ = Σ λ^(2i) w_i²` the same sum squared, one `f64` of state decayed by
//! `λ²` and fed `w²` on the rows the fit learns, on the same capped clock.
//! `A⁻¹ G A⁻¹ ≤ A⁻¹` (the prior only adds to `A`), so
//!
//! ```text
//! h(z) = z' A⁻¹ z · s₂ / s₁ = ‖R⁻ᵀ z‖² · s₂ / s₁,    error_inflation = sqrt(1 + h)
//! ```
//!
//! bounds the variance over `σ²` from above: one forward substitution
//! against the kept factor, `O(k²)`, the opt-in row field. This is
//! `ewridge`'s `x' Σ̂⁻¹ x / n_kish` in sum form: `Σ̂ = A / s₁`,
//! `n_kish = s₁² / s₂`.
//!
//! **The noise gate.** A spec's model reads `ewridge`'s bound, a row the
//! fit has not seen ([`crate::InflationForm::Bound`]), as a start gate
//! ([`crate::start_gate`]): at the rows learned since the fit started, not
//! aged by the decay,
//!
//! ```text
//! error_inflation = sqrt(1 + e / (N - e - 1)),    N = Σ min(1, w / w̄)
//! ```
//!
//! with `w̄` the rows' decayed mean weight, the row's own in it, and `N` at
//! most `Σ min(w, w̄)` over the mean weight now, so rows far lighter than
//! those after them stop counting. It is
//! judged after each row the fit learns, and once under the limit the gate
//! stays open. Aged with the fit instead, `N` tops out at `(1 + λ)/(1 − λ)`
//! (14.5 rows at `half_life = 5`), so a short memory never passed `2 e + 1`
//! and every row was withheld of fits whose settled error is 0.67 to 1.0 of
//! the noise (10 features, half-lives of 5 and 7), which more rows do not
//! change. What the fit's own memory costs it is the statistic the model
//! reports once the gate is open, the in-sample form below. A gap long
//! enough to fade the fit away does not close the gate: the rows after it
//! are held by `min_weight` alone, on the quarter row a coefficient that
//! *A long step* leaves and the rows since.
//!
//! The bound is
//! infinite while `N <= e + 1`: the mean of an inverse Wishart matrix at
//! equal weights, which bounds every weight profile (`crate::inflation`),
//! so the default gate at `√2` opens once `N > 2 e + 1`. Here `e` is the effective coefficient count the
//! rows have determined, crediting the fading prior `α I` (`α = δ T sized`,
//! `sized` the mean weight the factor's prior was sized at, `T` =
//! [`Rls::faded`]). For an unconstrained fit (`A = G + α I`, `tr(A) =
//! ‖R‖²_F`), Cauchy-Schwarz gives `tr(A⁻¹) >= k² / tr(A)`, so
//!
//! ```text
//! e = k (1 - k α / ‖R‖²_F)    clamped to [0, k]
//! ```
//!
//! is the least upper bound on the hat trace `tr(G A⁻¹) = k - α tr(A⁻¹)`
//! from `tr(A)` alone, exact when `A ∝ I`, scale-free across weight
//! scalings (both `α` and `‖R‖²_F` scale with `sized`), and `k` once the
//! prior fades (`T -> 0`) or in a state without `faded`. Under linear
//! equality constraints (`q > 0`), `e = k - q`: scaling `k - q` by
//! `1 - k α / ‖R‖²_F` can under-count the constrained hat trace when a
//! constrained direction is unexcited. It scans `R`, `O(k²)`, on the rows
//! of the start alone. It takes the prior at its word and does not detect
//! a misspecified prior. The rows already fitted average `h` to
//! `(k - q) / n_kish`, the form a state saved before schema 76 goes on reading
//! ([`crate::InflationForm::InSample`]): at `√2` it opens at
//! `n_kish > k - q`, where an unseen row's error is still well above the
//! noise. Measured against a simulation's true mean (400 streams, unit
//! weights, five features), the three rows the in-sample form served first
//! carried an estimation error of 1.26 times the noise variance, the
//! bound's first three 0.62.
//!
//! **Coefficient standard errors** (`se_coef`). By the same collapse,
//! `Cov(beta) = σ² (s₂ / s₁) A⁻¹`, also from above: [`OnlineModel::coef_variance`]
//! reports `(s₂ / s₁) diag(A⁻¹)` over `σ²`, `diag(A⁻¹)_i = ‖R⁻ᵀ e_i‖²`,
//! `O(k³)` on the `coef` schedule only.

use serde::{Deserialize, Serialize};

use crate::Decay;
use crate::lincon::{
    ConstraintProj, LinearConstraints, ProjScratch, solve_upper_t_packed, system_constraint_matrix,
};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::own_size::{Resized, TakenOut};
use crate::solve::dot_aug;
use crate::start_gate::StartGate;

pub(crate) mod absent;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlsCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    /// Prior strength: `A_0 = delta m I`, `delta` rows of the learned rows'
    /// mean weight `m`, in the units of `Σ w z zᵀ` (the module docs); 0 is
    /// no prior.
    pub delta: f64,
    /// Initial coefficients per target (length `k_total`), default zeros.
    pub coef_prior: Option<Vec<Vec<f64>>>,
    pub min_weight: f64,
    /// Linear equality constraints `R β = r` on the slope coefficients
    /// (never the intercept). Skipped when absent, so pre-existing states
    /// keep bit-identical bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<LinearConstraints>,
}

impl RlsCfg {
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("rls: {e}")));
        no.take(crate::model::check_dims(
            "rls",
            self.n_features,
            self.n_targets,
        ));
        // Finite too, as the spec layer has it: at `inf` every rotation is
        // skipped and every coefficient is 0 (review 2026-10-06, CA6).
        if !(self.delta.is_finite() && self.delta >= 0.0) {
            no.refuse(format!(
                "rls: delta must be finite and at least 0, but it is {}. Set delta to 0, the \
                 default, for a fit with no prior, or to a positive value: the larger it is, \
                 the longer the coefficients stay near their prior.",
                self.delta
            ));
        }
        if self.delta == 0.0 && self.coef_prior.is_some() {
            no.refuse(
                "rls: coef_prior is given with delta = 0, which gives it no weight. Set delta \
                 to the rows the prior counts for, such as 1, or leave out coef_prior."
                    .to_string(),
            );
        }
        no.take(crate::model::check_min_weight("rls", self.min_weight));
        if let Some(c) = &self.coef_prior {
            // The prior enters `u_0 = sqrt(delta) * prior`, and a non-finite
            // entry there never leaves the QR state; `ewridge` refused it,
            // this did not (review 2026-09-18, B4).
            no.take(crate::model::check_coef_prior(
                "rls",
                c,
                self.n_targets,
                self.k_total(),
                self.fit_intercept,
            ));
        }
        if let Some(lc) = &self.constraints {
            no.take(lc.validate("rls", self.n_features));
        }
        no.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rls {
    cfg: RlsCfg,
    /// Cholesky factor of the decayed information matrix, `A = R^T R`: upper
    /// triangular, diagonal `>= 0`, kept as the packed upper triangle, row by
    /// row, `k(k+1)/2` entries (`base`). A saved state holds it as the full
    /// `k*k` square with a zero lower triangle (`square`), so the file does
    /// not depend on the packing.
    #[serde(with = "square")]
    r: Vec<f64>,
    /// `u_j = R^-T b_j` per target, each `k_total`: the rotated right-hand side.
    u: Vec<Vec<f64>>,
    /// Coefficients per target, `R^-1 u_j`, refreshed after every update.
    beta: Vec<Vec<f64>>,
    w_sum: f64,
    /// Per target, the weight of the rows the fit learned from, decayed:
    /// what its `min_weight` is checked against (hard rule 8, docs/PLAN.md
    /// task 115 (d)). The fit learns from a row only when every target is
    /// present, so the entries move together. `w_sum` stood in for it, so
    /// rows with a null target counted toward a fit they never reached.
    w_target: Vec<f64>,
    /// `s₂ = Σ λ^(2i) w_i²` over the rows the fit learned: decayed by `λ²`
    /// on every row and fed `w²` where the fit learns, so Kish's sample
    /// size behind the fit is `w_target² / s₂` (the module doc; schema 45).
    s2: f64,
    seen: bool,
    #[serde(skip)]
    zbuf: Vec<f64>,
    #[serde(skip)]
    ybuf: Vec<f64>,
    /// What is left of the prior `δ I` in `A`, over `δ`: the product of the
    /// decays the sums have aged by, which a robust sandwich adds to its
    /// bread as `δ p` ([`OnlineModel::bread_penalty_into`]). `None` in a
    /// state saved before it, whose sandwich then reads its bread alone.
    /// Written always, before `s2_scale`, the one field skipped at its
    /// default, which stays last.
    #[serde(default)]
    faded: Option<f64>,
    /// `s2`'s power of two, `s₂ = s2 · 4^s2_scale` ([`crate::sqsum`]): 0,
    /// and not written, while the weights square to doubles; at weights of
    /// `1e-200` the squares were 0 and the Kish ratio absent for good
    /// (review 2026-11-23, REG-12). Schema 72.
    #[serde(default, skip_serializing_if = "crate::sqsum::is_zero")]
    s2_scale: i32,
    /// The equality constraints' projection against `r` as the last solve
    /// left it ([`ProjCache`]); not part of the state.
    #[serde(skip)]
    proj: ProjCache,
    /// Whether `min_weight` reads Kish's size of the rows the fit learned,
    /// `w_target² / s₂`, rather than their weight
    /// ([`OnlineModel::min_weight_kish`]): set from the spec, where the floor
    /// is the default, and not part of the state, whose sums say the same.
    #[serde(skip)]
    min_weight_kish: bool,
    /// The noise gate's statistic ([`crate::InflationForm`]): `Bound`, a row
    /// the fit has not seen, which a spec sets; `InSample`, the rows already
    /// fitted, in a state saved before schema 76, which goes on reading it,
    /// and not written (the module doc).
    #[serde(default, skip_serializing_if = "crate::inflation::is_in_sample")]
    inflation_form: crate::InflationForm,
    /// The rows' mean weight and the one the prior in the factor was sized
    /// at ([`PriorUnit`]; the module doc, *The prior's unit*). `None`, and
    /// not written, while both are 1, which is every stream of weights 0
    /// and 1, and every state saved before it, which reads its history at
    /// a mean weight of 1, as it was fitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prior_unit: Option<PriorUnit>,
    /// The start gate under [`crate::InflationForm::Bound`] (the module
    /// doc), one for the fit, whose targets learn the same rows: empty, and
    /// not written, under the in-sample form.
    #[serde(default, skip_serializing_if = "StartGate::is_off")]
    start: StartGate,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// The last row learned started the fit again ([`Rls::start_again`]),
    /// until the caller has read it ([`Rls::take_started_again`]). Not part
    /// of the state: a caller reads it on the row's own step.
    #[serde(skip)]
    started_again: bool,
    /// Without a prior, the folds whose rounding the factor's entries carry
    /// ([`absent`], `D`); 0, and not written, with one.
    #[serde(default, skip_serializing_if = "is_none_folded")]
    folds: f64,
    /// Without a prior, a bound on `tr A`; not part of the state.
    #[serde(skip)]
    trace: TraceBound,
}

/// A number no smaller than `tr A = ‖R‖²_F`, past its rounding, carried from
/// row to row so that a rotation tells an entry well above its column's
/// rounding with one comparison ([`absent`]). It decides only whether the
/// exact test is made, so no output turns on it, and two models are equal
/// whatever they hold. `None` in a model just built or loaded, which forms it.
#[derive(Debug, Clone, Copy, Default)]
struct TraceBound(Option<f64>);

impl PartialEq for TraceBound {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// `rls`'s prior in rows of the stream's own size: the rows' decayed mean
/// weight `m = Σ λ^a w / Σ λ^a` over the rows the fit learned
/// ([`crate::own_size`]), and `sized`, the mean weight the prior the factor
/// holds was last sized at, `δ T sized` (`T` = [`Rls::faded`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct PriorUnit {
    pub(crate) mean: f64,
    pub(crate) sized: f64,
}

/// Whether no fold is counted ([`Rls::folds`]).
fn is_none_folded(folds: &f64) -> bool {
    *folds == 0.0
}

/// Whether [`ProjCache`] holds the projection against the factor `r` as it
/// now stands.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum ProjState {
    /// Not built against this `r`: a reader builds its own.
    #[default]
    Stale,
    /// Built against this `r`.
    Fresh,
    /// This `r` has no projection (`C R⁻¹ R⁻ᵀ Cᵀ` singular).
    Singular,
}

/// The equality constraints' projection, built by the solve that moved `r`
/// and read by the diagnostics of the rows after it, which each rebuilt it
/// (12 allocations a row at 20 features and one constraint). Every write to
/// `r` marks it stale; a clone starts stale; two models are equal whatever
/// they cache. The lists of the projection are kept and written in place by
/// the next solve.
#[derive(Debug, Default)]
struct ProjCache {
    proj: Option<ConstraintProj>,
    state: ProjState,
}

impl Clone for ProjCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for ProjCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[cfg(test)]
thread_local! {
    /// The `O(k²)` reads of the determined coefficient count on this thread
    /// ([`Rls::gate_count`]).
    static GATE_COUNTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The steps on this thread that left the cheap test for the floor's
    /// arithmetic ([`floored_decay`]).
    static FLOORS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The rotations on this thread that left the trace cut for the exact
    /// rounding check ([`absent::is_rounding`]).
    static ROUNDING_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// The lists a row's solve and diagnostics work in ([`RlsBufs`]), lent
    /// to each call ([`crate::scratch::lend`]) and left here for the next.
    static RLS_BUFS: std::cell::Cell<Option<Box<RlsBufs>>> =
        const { std::cell::Cell::new(None) };
}

/// What `Rls`'s solve and row readers work in, a list formed and dropped
/// per call otherwise: each is cleared and sized before it is read, so a
/// call gives the bits one with lists of its own gave.
#[derive(Default)]
struct RlsBufs {
    /// The row `[1, x]`.
    z: Vec<f64>,
    /// Forward substitution `Rᵀ v = z`.
    v: Vec<f64>,
    /// The solution `A⁻¹ z`.
    u: Vec<f64>,
    /// A unit vector, and the diagonal of the inverse.
    e: Vec<f64>,
    diag: Vec<f64>,
    /// The whitened row, for the projected form.
    a: Vec<f64>,
    proj: ProjScratch,
    q: Vec<f64>,
}

/// The decay of a step that takes the `n` rows held to under `quarter`, a
/// quarter row a free coefficient, where `kish` is Kish's size of them:
///
/// ```text
/// L = min(quarter, (kish − 1) / 2)       L / n   where  n >= L > λ n,   else λ
/// ```
///
/// On an even clock at equal weights `(kish − 1) / 2 = λ n` once the memory
/// has settled, and less before, so the rounding alone would choose there: a
/// difference under `2^-40` of either side is that rounding.
#[cold]
#[inline(never)]
fn floored_decay(lam: f64, n: f64, quarter: f64, kish: f64) -> f64 {
    const ROUNDING: f64 = 1.0 / (1u64 << 40) as f64;
    #[cfg(test)]
    FLOORS_READ.with(|c| c.set(c.get() + 1));
    let line = quarter.min(0.5 * (kish - 1.0));
    if n >= line * (1.0 - ROUNDING) && line - lam * n > ROUNDING * n {
        (line / n).min(1.0)
    } else {
        lam
    }
}

/// Where row `i` of the packed upper triangle of a `k x k` factor starts,
/// shifted so that entry `(i, j)`, `j >= i`, is `r[base(k, i) + j]`: the
/// rows above it hold `k + (k-1) + ... + (k-i+1)` entries, less the `i`
/// columns that precede its diagonal.
#[inline(always)]
const fn base(k: usize, i: usize) -> usize {
    i * (2 * k - i - 1) / 2
}

/// The packed upper triangle's length for a `k x k` factor.
#[inline]
const fn packed_len(k: usize) -> usize {
    k * (k + 1) / 2
}

/// A factor in a saved state: the full `k*k` row-major square, lower
/// triangle zero, which is what the model held before it was packed, so the
/// bytes of a state do not move.
mod square {
    use super::{base, packed_len};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn unpack(packed: &[f64], k: usize) -> Vec<f64> {
        let mut sq = vec![0.0; k * k];
        for i in 0..k {
            sq[i * k + i..(i + 1) * k].copy_from_slice(&packed[base(k, i) + i..base(k, i) + k]);
        }
        sq
    }

    pub(super) fn pack(sq: &[f64], k: usize) -> Vec<f64> {
        let mut packed = Vec::with_capacity(packed_len(k));
        for i in 0..k {
            packed.extend_from_slice(&sq[i * k + i..(i + 1) * k]);
        }
        packed
    }

    pub fn serialize<S: Serializer>(r: &[f64], s: S) -> Result<S::Ok, S::Error> {
        // `k(k+1)/2` entries: `8 len + 1` is the square of `2k + 1`.
        let k = ((8 * r.len() + 1).isqrt() - 1) / 2;
        if packed_len(k) != r.len() {
            return Err(serde::ser::Error::custom(
                "rls: the factor has the wrong shape",
            ));
        }
        unpack(r, k).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let sq = Vec::<f64>::deserialize(d)?;
        let k = sq.len().isqrt();
        if k * k != sq.len() {
            return Err(serde::de::Error::custom(
                "rls: its running sums have the wrong shape",
            ));
        }
        Ok(pack(&sq, k))
    }
}

/// The 0 a coefficient that came out not finite is set to. A call, so that
/// the finite test is a branch the processor guesses and runs past, where a
/// select would put the test on the chain the next coefficient waits on.
#[cold]
#[inline(never)]
fn zero_unseen() -> f64 {
    std::hint::black_box(0.0)
}

/// The size from which the columns go four at a time, below it two: a wider
/// block saves the passes over the rows above it, and costs registers and
/// code a short factor does not repay.
const WIDE: usize = 32;

/// `beta_t = R^-1 u_t` for `N` targets, by back-substitution (`Rls::solve`).
///
/// Coefficient `i`'s sum starts from `u_i` and takes off `R_ij b_j` for
/// `j = k-1` down to `i+1`, in that order. The terms are taken off as the
/// `b_j` arrive, in blocks of columns, instead of in one pass over row `i`
/// when `i` is reached: the same subtractions of the same products in the
/// same order. What the next coefficient waits on is then its last
/// subtraction and its division, where it waited on the whole pass over its
/// row; the sums of the rows above are chains of their own, beside it. The
/// `N` targets share each pass over `R`, and their divisions run side by
/// side.
fn solve_block<const N: usize>(r: &[f64], k: usize, betas: &mut [Vec<f64>; N], us: &[Vec<f64>; N]) {
    let mut acc = [0.0; N];
    for t in 0..N {
        betas[t][..k].copy_from_slice(&us[t][..k]);
        acc[t] = betas[t][k - 1];
    }
    if k >= WIDE {
        solve_sweep::<N, 4>(r, k, betas, &mut acc);
    } else {
        solve_sweep::<N, 2>(r, k, betas, &mut acc);
    }
}

/// The columns of `R`, `B` at a time from the last, then what is left. Each
/// block takes the rows of the factor from the end and gives back what is
/// before them, which is where the next block's rows end.
#[inline(always)]
fn solve_sweep<const N: usize, const B: usize>(
    r: &[f64],
    k: usize,
    betas: &mut [Vec<f64>; N],
    acc: &mut [f64; N],
) {
    let mut rest = r;
    let mut j = k;
    while j >= B {
        rest = solve_columns::<N, B>(rest, k, betas, acc, j);
        j -= B;
    }
    match j {
        3 => _ = solve_columns::<N, 3>(rest, k, betas, acc, j),
        2 => _ = solve_columns::<N, 2>(rest, k, betas, acc, j),
        1 => _ = solve_columns::<N, 1>(rest, k, betas, acc, j),
        _ => {}
    }
}

/// `B` coefficients, `j-1` down to `j-B`, for `N` targets (`solve_block`):
/// each one's sum is finished from the terms of the block's earlier
/// columns, its division taken, and then every row above the block has the
/// block's `B` terms taken off in one pass over it, the next coefficient's
/// row first, kept in `acc`. `rest` is the factor up to the end of row `j-1`;
/// what it gives back is the factor up to the end of row `j-B-1`.
#[inline(always)]
fn solve_columns<'a, const N: usize, const B: usize>(
    mut rest: &'a [f64],
    k: usize,
    betas: &mut [Vec<f64>; N],
    acc: &mut [f64; N],
    j: usize,
) -> &'a [f64] {
    assert!(B <= j && j <= k);
    let mut b = [[0.0; N]; B];
    // The block's rows, `j-1` down to `j-B`: row `m` is `k - m` entries, one
    // more than the row after it, and each is cut off the end of what is left.
    // `len` is carried, not found from `m` on each row: derived, it costs a
    // hundred instructions a step of `R^-1 u` at 20 columns (x86-64).
    let mut len = k - j + 1;
    #[allow(clippy::explicit_counter_loop)]
    for c in 0..B {
        let m = j - 1 - c;
        let (head, row) = rest.split_at(rest.len() - len);
        rest = head;
        len += 1;
        let d = row[0];
        for t in 0..N {
            let mut a = if c == 0 { acc[t] } else { betas[t][m] };
            for (q, bq) in b.iter().enumerate().take(c) {
                a -= row[c - q] * bq[t];
            }
            let x = if d > 0.0 { a / d } else { 0.0 };
            b[c][t] = if x.is_finite() { x } else { zero_unseen() };
            betas[t][m] = b[c][t];
        }
    }
    let top = j - B;
    if top == 0 {
        return rest;
    }
    // The rows above, `top-1` down to 0. Each one's `B` entries, columns
    // `j-B..j`, are one window of the packed triangle, `back` entries before
    // the end of its row, and the window of the row above is `k - m` entries
    // earlier than this one's: carried as an index, which one test against
    // the last window that fits holds from both sides (an index that
    // stepped below 0 has wrapped to a number above it).
    let back = k - j + B;
    let last = rest.len().checked_sub(B).unwrap();
    let mut at = rest.len() - back;
    let bs: [&mut [f64]; N] = betas.each_mut().map(|v| &mut v[..top]);
    let m = top - 1;
    assert!(at <= last);
    let w = &rest[at..at + B];
    for t in 0..N {
        let mut a = bs[t][m];
        for (q, bq) in b.iter().enumerate() {
            a -= w[B - 1 - q] * bq[t];
        }
        acc[t] = a;
    }
    for (stride, m) in (k - m..).zip((0..m).rev()) {
        at = at.wrapping_sub(stride);
        assert!(at <= last);
        let w = &rest[at..at + B];
        for t in 0..N {
            let mut a = bs[t][m];
            for (q, bq) in b.iter().enumerate() {
                a -= w[B - 1 - q] * bq[t];
            }
            bs[t][m] = a;
        }
    }
    rest
}

/// The working row `z` (zero before `from`) and its targets `y` taken out
/// of the packed factor `r` and the rotated right-hand sides `u` by
/// hyperbolic rotations, `RᵀR − z zᵀ` and `Rᵀu_j − z y_j`, in the mixed form
/// (Golub & Van Loan, 6.5.4): row `i`'s pivot `ρ = √(r_ii² − z_i²)`, `c =
/// ρ / r_ii`, `s = z_i / r_ii`, each later entry `r' = (r − s z) / c`, `z' =
/// c z − s r'`. Where a pivot is left within the rounding of the `rows`
/// rows the factor holds ([`crate::own_size::unresolved`]), or is no number
/// above 0, `r` and `u` are part-way: the caller keeps its own copy.
fn downdate(
    r: &mut [f64],
    z: &mut [f64],
    u: &mut [Vec<f64>],
    y: &mut [f64],
    from: usize,
    rows: f64,
) -> TakenOut {
    let k = z.len();
    for i in from..k {
        let zi = z[i];
        let at = base(k, i);
        if zi == 0.0 {
            continue;
        }
        let rii = r[at + i];
        let squares = (rii - zi) * (rii + zi);
        if !(squares.is_finite() && rii > 0.0) {
            return TakenOut::Refused;
        }
        if crate::own_size::unresolved(squares, rii * rii, rows) {
            return TakenOut::Unresolved;
        }
        let rho = squares.sqrt();
        let (c, s) = (rho / rii, zi / rii);
        r[at + i] = rho;
        z[i] = 0.0;
        for j in i + 1..k {
            let rij = (r[at + j] - s * z[j]) / c;
            r[at + j] = rij;
            z[j] = c * z[j] - s * rij;
        }
        for (uj, yj) in u.iter_mut().zip(y.iter_mut()) {
            let ui = (uj[i] - s * *yj) / c;
            uj[i] = ui;
            *yj = c * *yj - s * ui;
        }
    }
    TakenOut::Whole
}

/// Folds the working row (`zbuf`, `ybuf`) into `R` and `u` by the `k`
/// rotations, taking up the decay (`root = sqrt(lam)`) as each row of
/// `R` and entry of `u` is read: the same products in the same order as a
/// pass over `R` and `u` before the rotations. The next rotation's
/// working entry is the one the rotation just made, kept in a register
/// instead of being read back from `zbuf`, which is the chain's
/// critical path.
#[inline(never)]
fn fold<const DECAY: bool>(
    r: &mut [f64],
    zbuf: &mut [f64],
    u: &mut [Vec<f64>],
    ybuf: &mut [f64],
    root: f64,
) {
    fold_from::<DECAY, false>(r, zbuf, u, ybuf, root, [0, NONE], 0.0);
}

/// [`fold`] without a prior: an entry that is its column's rounding is 0
/// ([`absent`]). The rotations stop at an entry small enough to be one, and
/// go on from it once the exact test has been made.
#[inline(never)]
fn fold_bare<const DECAY: bool>(
    r: &mut [f64],
    zbuf: &mut [f64],
    u: &mut [Vec<f64>],
    ybuf: &mut [f64],
    root: f64,
    (trace, folds): (f64, f64),
) {
    let k = zbuf.len();
    // Twice the bound of the exact test, for the rounding of `trace`.
    let cut = 2.0 * f64::EPSILON * trace;
    let mut at = [0, NONE];
    for _ in 0..=k {
        let i = fold_from::<DECAY, true>(r, zbuf, u, ybuf, root, at, cut);
        if i == k {
            return;
        }
        at = [i, i];
        #[cfg(test)]
        ROUNDING_READS.with(|c| c.set(c.get() + 1));
        if absent::is_rounding(r, k, i, root * r[base(k, i) + i], &zbuf[..=i], folds) {
            zbuf[i] = 0.0;
        }
    }
}

/// `Σ v²` in four sums side by side, for the bound on `tr A` alone, whose
/// rounding decides nothing.
#[inline]
fn sum_squares(v: &[f64]) -> f64 {
    let (fours, rest) = v.as_chunks::<4>();
    let mut acc = [0.0; 4];
    for c in fours {
        for (a, x) in acc.iter_mut().zip(c) {
            *a += x * x;
        }
    }
    rest.iter().fold(acc.iter().sum(), |a, x| a + x * x)
}

/// Whether a sum of squares is a normal finite number: one comparison of its
/// bits, which order as the numbers do from 0 up, with a NaN past infinity.
#[inline(always)]
fn is_normal_square(v: f64) -> bool {
    const LEAST: u64 = f64::MIN_POSITIVE.to_bits();
    v.to_bits().wrapping_sub(LEAST) < f64::INFINITY.to_bits() - LEAST
}

/// Whether entry `i` is not the one [`fold_from`] has been told of. A call, so
/// that a rotation makes the one comparison that seldom holds.
#[cold]
#[inline(never)]
fn untested(i: usize, at: [usize; 2]) -> bool {
    i != at[1]
}

/// No entry of a row.
const NONE: usize = usize::MAX;

/// The rotations of [`fold`] from the first of `at` on. Under `BARE` each
/// leaves its sine in the entry it takes to 0, and one whose entry's square
/// is within `cut` is not made: its index is returned, unless it is the second
/// of `at`, the entry that has been tested. `k` once every one is made.
#[inline(always)]
fn fold_from<const DECAY: bool, const BARE: bool>(
    r: &mut [f64],
    zbuf: &mut [f64],
    u: &mut [Vec<f64>],
    ybuf: &mut [f64],
    root: f64,
    at: [usize; 2],
    cut: f64,
) -> usize {
    let k = zbuf.len();
    let from = if BARE { at[0] } else { 0 };
    let mut zi = zbuf.get(from).copied().unwrap_or(0.0);
    // Row `i` is `k - i` entries, from its diagonal, and the next row
    // follows it: each is cut off the front of what is left.
    let mut rest = if BARE {
        &mut r[base(k, from) + from..]
    } else {
        r
    };
    for i in from..k {
        let (row, tail) = std::mem::take(&mut rest).split_at_mut(k - i);
        rest = tail;
        // The entry the next rotation starts from, as the rotations
        // before this one left it; this rotation replaces it.
        let zrow = &mut zbuf[i..];
        let mut znext = if i + 1 < k { zrow[1] } else { 0.0 };
        let rotation = 'rotation: {
            if zi == 0.0 {
                break 'rotation None;
            }
            if BARE && zi * zi <= cut && untested(i, at) {
                return i;
            }
            let mut rii = row[0];
            if DECAY {
                rii *= root;
            }
            let squares = rii * rii + zi * zi;
            let mut rho = squares.sqrt();
            if !is_normal_square(squares) {
                // Squares that overflowed (inputs beyond 1e154), or that
                // are subnormal or 0 (below 1e-154), where the plain root
                // has lost its bits or is 0/0: `hypot` scales internally
                // (a subnormal sum cost 1.4e-5 of a slope, task 158).
                rho = rii.hypot(zi);
                if !(rho > 0.0 && rho.is_finite()) {
                    break 'rotation None;
                }
            }
            Some((rho, rii / rho, zi / rho))
        };
        let Some((rho, c, s)) = rotation else {
            // Nothing to rotate: the row is only decayed.
            if DECAY {
                for v in row.iter_mut() {
                    *v *= root;
                }
                for u in u.iter_mut() {
                    u[i] *= root;
                }
                if BARE {
                    absent::clear_if_out(row, u, i);
                }
            }
            zi = znext;
            continue;
        };
        row[0] = rho;
        zrow[0] = if BARE { s } else { 0.0 };
        if i + 1 < k {
            // The first entry of the row, apart: its working entry is
            // the next rotation's.
            let mut a = row[1];
            if DECAY {
                a *= root;
            }
            let b = znext;
            row[1] = c * a + s * b;
            znext = c * b - s * a;
            zrow[1] = znext;
            // Two disjoint slices, so the loop has no bounds checks to
            // clear and nothing to alias: it vectorizes.
            let r_rest = &mut row[2..];
            let z_rest = &mut zrow[2..][..r_rest.len()];
            for (rij, zj) in r_rest.iter_mut().zip(z_rest.iter_mut()) {
                let (mut a, b) = (*rij, *zj);
                if DECAY {
                    a *= root;
                }
                *rij = c * a + s * b;
                *zj = c * b - s * a;
            }
        }
        for (u, yb) in u.iter_mut().zip(ybuf.iter_mut()) {
            let mut ui = u[i];
            if DECAY {
                ui *= root;
            }
            u[i] = c * ui + s * *yb;
            *yb = c * *yb - s * ui;
        }
        zi = znext;
    }
    k
}

impl Rls {
    /// `predict`'s answer for a row whose features are usable, written
    /// over `out`: the step reads it before the update into the caller's
    /// buffer.
    fn predict_into(&self, x: &[f64], out: &mut Step) {
        let pred = &mut out.pred;
        pred.clear();
        pred.resize(self.cfg.n_targets, f64::NAN);
        if self.seen {
            let kish = self.kish_rows();
            for ((p, beta), w) in pred.iter_mut().zip(&self.beta).zip(&self.w_target) {
                let met = match kish {
                    Some(n) => crate::sqsum::kish_meets(n, self.cfg.min_weight),
                    None => *w >= self.cfg.min_weight,
                };
                if met {
                    *p = dot_aug(beta, x, self.cfg.fit_intercept);
                }
            }
        }
        out.n_eff = self.w_sum;
        out.extra = None;
    }

    pub fn new(cfg: RlsCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let root = cfg.delta.sqrt();
        let mut r = vec![0.0; packed_len(k)];
        for i in 0..k {
            r[base(k, i) + i] = root;
        }
        let beta = cfg
            .coef_prior
            .clone()
            .unwrap_or_else(|| vec![vec![0.0; k]; cfg.n_targets]);
        // A_0 = delta I, b_0 = delta coef_prior  =>  u_0 = R_0^-T b_0 = sqrt(delta) coef_prior.
        let u = beta
            .iter()
            .map(|b| b.iter().map(|v| root * v).collect())
            .collect();
        Ok(Self {
            r,
            u,
            beta,
            w_sum: 0.0,
            w_target: vec![0.0; cfg.n_targets],
            s2: 0.0,
            seen: false,
            zbuf: vec![0.0; k],
            ybuf: vec![0.0; cfg.n_targets],
            s2_scale: 0,
            faded: Some(1.0),
            proj: ProjCache::default(),
            min_weight_kish: false,
            inflation_form: crate::InflationForm::InSample,
            prior_unit: None,
            start: StartGate::default(),
            row_age: Default::default(),
            started_again: false,
            folds: 0.0,
            trace: TraceBound::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &RlsCfg {
        &self.cfg
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn merge_info(
        &self,
    ) -> Result<(&[f64], &[Vec<f64>], f64, &[f64], f64, bool), String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err("rls: cannot shard-merge states with decay. Set half_life to inf.".into());
        }
        let s2 = crate::sqsum::value(self.s2, self.s2_scale);
        Ok((&self.r, &self.u, self.w_sum, &self.w_target, s2, self.seen))
    }

    pub(crate) fn from_merged_info(
        template: &Self,
        r: Vec<f64>,
        u: Vec<Vec<f64>>,
        w_sum: f64,
        w_target: Vec<f64>,
        s2: f64,
        seen: bool,
    ) -> Self {
        let mut out = Self::new(template.cfg.clone()).expect("template cfg is valid");
        out.r = r;
        out.u = u;
        out.w_sum = w_sum;
        out.w_target = w_target;
        out.s2 = s2;
        out.s2_scale = 0;
        out.seen = seen;
        out.min_weight_kish = template.min_weight_kish;
        out.set_inflation_form(template.inflation_form);
        if out.bare() && seen {
            out.folds = absent::FOLDS_OF_A_SUM;
        }
        out.solve();
        out
    }

    /// The rows' mean weight and the one the factor's prior was sized at,
    /// `(m, sized)` ([`PriorUnit`]): `(1, 1)` while every weight has been 0
    /// or 1.
    #[inline]
    pub(crate) fn prior_unit(&self) -> (f64, f64) {
        self.prior_unit.map_or((1.0, 1.0), |p| (p.mean, p.sized))
    }

    /// Set the mean weight a shard merge pooled, the prior sized at it.
    pub(crate) fn set_prior_unit(&mut self, m: f64) {
        self.prior_unit = (m != 1.0).then_some(PriorUnit { mean: m, sized: m });
    }

    /// Set the start gate a shard merge pooled, opened where the merged
    /// rows open it.
    pub(crate) fn set_start(&mut self, start: StartGate) {
        self.start = start;
        self.open_start();
    }

    /// The start gate, for a shard merge.
    pub(crate) fn start(&self) -> &StartGate {
        &self.start
    }

    /// Open the start gate where the rows counted have pinned the fit: the
    /// count's ratio first, `O(1)`, then the determined coefficients'.
    fn open_start(&mut self) {
        if !self.start.is_closed(0) {
            return;
        }
        let (mean, held) = (self.prior_unit().0, self.held_rows());
        if self.start.opens(0, self.free_count(), mean, held)
            || self.start.opens(0, self.gate_count(), mean, held)
        {
            self.start.open(0);
        }
    }

    /// Kish's size of the rows the fit holds, `s₁² / s₂` at their decayed
    /// weights; 0 before it has learned one.
    fn held_rows(&self) -> f64 {
        let s1 = self.w_target.first().copied().unwrap_or(0.0);
        crate::sqsum::count(s1, self.s2, self.s2_scale).unwrap_or(0.0)
    }

    /// The decay of a step whose own is `lam`, `λ^d`: that, stopped where it
    /// would take the rows the fit holds through a quarter row a free
    /// coefficient ([`floored_decay`]; the module doc, *A long step*). Two
    /// products and a compare on a step that leaves more.
    #[inline]
    fn step_decay(&self, lam: f64) -> f64 {
        let held = self.w_target.first().copied().unwrap_or(0.0);
        let mean = self.prior_unit().0;
        let quarter = 0.25 * self.free_count();
        if lam == 1.0 || lam * held >= quarter * mean {
            return lam;
        }
        floored_decay(lam, held / mean, quarter, self.held_rows())
    }

    /// The coefficients less the equality constraints on them.
    fn free_count(&self) -> f64 {
        let q = self
            .cfg
            .constraints
            .as_ref()
            .map_or(0, LinearConstraints::n_constraints);
        self.cfg.k_total().saturating_sub(q) as f64
    }

    /// The mean weight after a learned row of `weight` over the weight
    /// `held` the fit held before it, aged; and the prior re-sized to `δ T
    /// m` where the one the factor holds, `δ T sized`, is off it by more
    /// than [`crate::own_size::RESIZE_SHARE`] of the noise in the sums (the module doc, *The
    /// prior's unit*). Called after the row's rotations, before the solve.
    /// `late` is the decay a row learned late has already taken. `false`,
    /// with nothing changed, where the fit is to start again
    /// ([`Resized::StartAgain`]).
    fn learn_unit(&mut self, held: f64, weight: f64, late: Option<f64>) -> bool {
        let (m0, sized) = self.prior_unit();
        let own = crate::own_size::own(weight, late);
        if own == m0 && m0 == sized {
            // The stream's mean weight again, the prior sized at it: every
            // row of weights 0 and 1.
            return true;
        }
        let m = crate::own_size::next(m0, held, weight, late);
        let mut sized = sized;
        if self.bare() {
            // No prior to size.
            sized = m;
        } else if let Some(t) = self.faded {
            let delta = self.cfg.delta;
            let rows = self.w_target.first().copied().unwrap_or(0.0) / m;
            if crate::own_size::resize_due(delta, t, m, sized, rows) {
                match self.resize(t, m, sized, own) {
                    Resized::Moved => sized = m,
                    Resized::Kept => {}
                    Resized::StartAgain => return false,
                }
            }
        }
        self.prior_unit = (m != 1.0 || sized != 1.0).then_some(PriorUnit { mean: m, sized });
        true
    }

    /// The model as [`Rls::new`] makes it, its settings kept: the prior at a
    /// weight of 1, no row in any sum, the start gate closed. A state saved
    /// while the prior was sized at a weight of 1 can hold rows under that
    /// prior's last digits, which no factor gives back ([`Rls::resize`]);
    /// its sums go with them, since the weight a row reports, and every
    /// floor and gate, are of the rows the fit is read from.
    fn start_again(&mut self) {
        debug_assert!(!self.bare());
        self.prior_alone(1.0, 1.0);
        for (j, beta) in self.beta.iter_mut().enumerate() {
            match &self.cfg.coef_prior {
                Some(c) => beta.copy_from_slice(&c[j]),
                None => beta.fill(0.0),
            }
        }
        self.w_sum = 0.0;
        self.w_target.fill(0.0);
        (self.s2, self.s2_scale) = (0.0, 0);
        self.faded = Some(1.0);
        self.prior_unit = None;
        self.start.restart(0);
        self.seen = false;
        self.started_again = true;
    }

    /// Whether the fit started again on a row learned since this was last
    /// read: that row is then the first of a new model. What a caller sums
    /// beside the model over the rows before it describes a fit that is gone.
    pub fn take_started_again(&mut self) -> bool {
        std::mem::take(&mut self.started_again)
    }

    /// Before the first row the fit learns, the factor is the prior alone:
    /// it is set at the row's own weight outright, `R = √(δ T m) I` and `u_j
    /// = √(δ T m) coef_prior_j` with `T` the prior's share before the row
    /// (`faded`, the row's own decay left to its fold), where a re-size
    /// would rotate `δ T (m − 1)` into `δ T` and round otherwise than the
    /// same stream at weights times a power of four.
    fn size_first(&mut self, faded: Option<f64>, held: f64, weight: f64, late: Option<f64>) {
        let (m0, sized) = self.prior_unit();
        let m = crate::own_size::next(m0, held, weight, late);
        let Some(t) = faded.filter(|_| m != sized) else {
            return;
        };
        if self.prior_alone(t, m) {
            self.prior_unit = (m != 1.0).then_some(PriorUnit { mean: m, sized: m });
        }
    }

    /// The factor of the prior alone at `t` of its strength and a mean
    /// weight of `m`: `R = √(δ t m) I`, `u_j = √(δ t m) coef_prior_j`.
    /// `false`, with nothing changed, where that root is no number above 0.
    fn prior_alone(&mut self, t: f64, m: f64) -> bool {
        let k = self.cfg.k_total();
        let root = (self.cfg.delta * t * m).sqrt();
        if !(root > 0.0 && root.is_finite()) {
            return false;
        }
        self.r.fill(0.0);
        for i in 0..k {
            self.r[base(k, i) + i] = root;
        }
        for (j, u) in self.u.iter_mut().enumerate() {
            for (i, v) in u.iter_mut().enumerate() {
                *v = self.cfg.coef_prior.as_ref().map_or(0.0, |c| root * c[j][i]);
            }
        }
        self.proj.state = ProjState::Stale;
        true
    }

    /// The prior in the factor moved from `δ t sized` to `δ t m`: `δ_r I`
    /// added to `A` and `δ_r coef_prior_j` to each `b_j`, `δ_r = δ t (m −
    /// sized)` (below 0 taken out): `k` rows `√|δ_r| e_i` with right-hand sides
    /// `√|δ_r| coef_prior_ji`, rotated in by Givens rotations, or out by
    /// hyperbolic ones. A downdate is posed on the prior left in `A`, which
    /// is above `|δ_r|`. Where the old prior hid the rows held
    /// ([`crate::own_size::hidden`]), or a pivot is left within its own
    /// rounding ([`crate::own_size::unresolved`]), the fit is to start
    /// again: a state saved while the prior was sized at a weight of 1,
    /// whose rows weigh under `1e-13` or so. `own` is the newest row's
    /// weight, which a new model's prior is sized at. A factor that is not
    /// finite, or a new prior that would be no number, is left as it is.
    fn resize(&mut self, t: f64, m: f64, sized: f64, own: f64) -> Resized {
        let k = self.cfg.k_total();
        let delta_r = self.cfg.delta * t * (m - sized);
        let root = delta_r.abs().sqrt();
        if !(root > 0.0 && root.is_finite()) {
            return Resized::Kept;
        }
        let n = self.cfg.n_targets;
        self.ensure_buffers();
        if delta_r > 0.0 {
            for i in 0..k {
                self.zbuf.fill(0.0);
                self.zbuf[i] = root;
                for j in 0..n {
                    self.ybuf[j] = self.cfg.coef_prior.as_ref().map_or(0.0, |c| root * c[j][i]);
                }
                self.fold_row::<false>(1.0);
            }
            return Resized::Moved;
        }
        let first = (self.cfg.delta * own).sqrt();
        let again = if first > 0.0 && first.is_finite() {
            Resized::StartAgain
        } else {
            Resized::Kept
        };
        let held = self.w_target.first().copied().unwrap_or(0.0);
        let rows = crate::own_size::rows_of(self.held_rows(), held, own);
        let prior = self.cfg.delta * t * sized;
        let pivots = (0..k).map(|i| self.r[base(k, i) + i]);
        if crate::own_size::hidden(held, rows, sized, prior, pivots) {
            return again;
        }
        let (mut r, mut u) = (self.r.clone(), self.u.clone());
        for i in 0..k {
            self.zbuf.fill(0.0);
            self.zbuf[i] = root;
            for j in 0..n {
                self.ybuf[j] = self.cfg.coef_prior.as_ref().map_or(0.0, |c| root * c[j][i]);
            }
            match downdate(&mut r, &mut self.zbuf, &mut u, &mut self.ybuf, i, rows) {
                TakenOut::Whole => {}
                TakenOut::Unresolved => return again,
                TakenOut::Refused => return Resized::Kept,
            }
        }
        self.proj.state = ProjState::Stale;
        self.r = r;
        self.u = u;
        Resized::Moved
    }

    /// Learn a row every target of which is present: folded into the factor
    /// at its weight, `lam` its decay, the prior sized to the mean with it.
    /// `held` is the weight the fit held before it, aged, and `faded` the
    /// prior's share then. `false` where the fit is to start again with this
    /// row its first ([`Rls::learn_unit`]).
    #[allow(clippy::too_many_arguments)]
    fn learn_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        lam: f64,
        held: f64,
        faded: Option<f64>,
        weight: f64,
        late: Option<f64>,
    ) -> bool {
        if !self.seen {
            self.size_first(faded, held, weight, late);
        }
        // The working row is sqrt(w) [z, y]; each rotation zeroes one of
        // its entries against the matching row of R and moves what was
        // there down into the rest of the working row.
        let sw = weight.sqrt();
        let off = usize::from(self.cfg.fit_intercept);
        if self.cfg.fit_intercept {
            self.zbuf[0] = sw;
        }
        for (z, v) in self.zbuf[off..].iter_mut().zip(x) {
            *z = v * sw;
        }
        for (yb, yj) in self.ybuf.iter_mut().zip(y) {
            *yb = sw * yj.unwrap();
        }
        if lam != 1.0 {
            self.fold_row::<true>(lam.sqrt());
        } else {
            self.fold_row::<false>(1.0);
        }
        if self.bare() {
            self.folds = absent::folds_after(self.folds, held, weight);
        }
        if !self.learn_unit(held, weight, late) {
            return false;
        }
        if self.start.any_closed() {
            let own = crate::own_size::own(weight, late);
            self.start.count(0, own, self.prior_unit().0);
            self.open_start();
        }
        self.solve();
        self.seen = true;
        true
    }

    /// Start the model again with this row its first, of no step from any
    /// row before it.
    #[cold]
    fn learn_as_first(&mut self, x: &[f64], y: &[Option<f64>], weight: f64, late: Option<f64>) {
        self.start_again();
        self.w_sum = weight;
        self.w_target.fill(weight);
        crate::sqsum::add(&mut self.s2, &mut self.s2_scale, 1.0, weight);
        self.learn_row(x, y, 1.0, 0.0, Some(1.0), weight, late);
    }

    pub fn coefficients(&self) -> &[Vec<f64>] {
        &self.beta
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Per target, the weight of the rows the fit learned from: what its
    /// `min_weight` is checked against.
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    fn ensure_buffers(&mut self) {
        let k = self.cfg.k_total();
        if self.zbuf.len() != k {
            self.zbuf = vec![0.0; k];
        }
        if self.ybuf.len() != self.cfg.n_targets {
            self.ybuf = vec![0.0; self.cfg.n_targets];
        }
    }

    /// Whether the fit has no prior ([`absent`]).
    #[inline]
    fn bare(&self) -> bool {
        self.cfg.delta == 0.0
    }

    /// Without a prior, what a pass of decay took out of the normal doubles
    /// is a direction the fit no longer holds ([`absent::ran_out`]).
    fn clear_run_out(&mut self) {
        let k = self.cfg.k_total();
        let mut cleared = false;
        for i in 0..k {
            let at = base(k, i);
            cleared |= absent::clear_if_out(&mut self.r[at + i..at + k], &mut self.u, i);
        }
        if cleared {
            self.solve();
        }
    }

    /// The factor the constraints are met in ([`absent::metric`]).
    fn metric(&self) -> std::borrow::Cow<'_, [f64]> {
        if self.bare() {
            absent::metric(&self.r, self.cfg.k_total())
        } else {
            (&self.r[..]).into()
        }
    }

    /// Folds the working row (`zbuf`, `ybuf`) into `R` and `u` ([`fold`]).
    fn fold_row<const DECAY: bool>(&mut self, root: f64) {
        self.proj.state = ProjState::Stale;
        let k = self.cfg.k_total();
        if self.bare() {
            let row = sum_squares(&self.zbuf[..k]);
            let trace = if root == 0.0 {
                row
            } else {
                let held = self.trace.0.unwrap_or_else(|| 2.0 * absent::trace(&self.r));
                root * root * held + row
            };
            self.trace.0 = trace.is_finite().then_some(trace);
            fold_bare::<DECAY>(
                &mut self.r,
                &mut self.zbuf[..k],
                &mut self.u,
                &mut self.ybuf,
                root,
                (trace, self.folds),
            );
            return;
        }
        fold::<DECAY>(
            &mut self.r,
            &mut self.zbuf[..k],
            &mut self.u,
            &mut self.ybuf,
            root,
        );
    }

    /// Build the equality-constraint projector against the current upper-triangular
    /// Cholesky factor `R`, or `None` if no constraints are set or `R A⁻¹ Rᵀ` is singular.
    fn constraint_proj(&self) -> Option<ConstraintProj> {
        let lc = self.cfg.constraints.as_ref()?;
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        let z: Vec<usize> = (0..k).collect();
        let s = vec![1.0; k];
        let c_mat = system_constraint_matrix(lc, &z, &s, off)?;
        let r = self.metric();
        ConstraintProj::from_upper_packed(&r, k, c_mat, lc.rhs.clone(), lc.n_constraints())
    }

    /// `f` on the constraint projection against `r` as it stands: the one
    /// the last solve kept where that is of this `r`, a fresh build where
    /// it is not (a row that decayed without learning, a model just loaded).
    fn with_proj<T>(&self, f: impl FnOnce(Option<&ConstraintProj>) -> T) -> T {
        match self.proj.state {
            ProjState::Fresh => f(self.proj.proj.as_ref()),
            ProjState::Singular => f(None),
            ProjState::Stale => f(self.constraint_proj().as_ref()),
        }
    }

    /// The cache brought to this `r`, its lists written in place once it
    /// holds a projection ([`ConstraintProj::refresh_upper_packed`]).
    fn refresh_proj(&mut self, sc: &mut ProjScratch) {
        let Some(lc) = self.cfg.constraints.as_ref() else {
            return;
        };
        let k = self.cfg.k_total();
        let r = if self.cfg.delta == 0.0 {
            absent::metric(&self.r, k)
        } else {
            (&self.r[..]).into()
        };
        if let Some(proj) = self.proj.proj.as_mut() {
            self.proj.state = if proj.refresh_upper_packed(&r, sc) {
                ProjState::Fresh
            } else {
                ProjState::Singular
            };
            return;
        }
        let off = usize::from(self.cfg.fit_intercept);
        let z: Vec<usize> = (0..k).collect();
        let s = vec![1.0; k];
        let built = system_constraint_matrix(lc, &z, &s, off).and_then(|c_mat| {
            ConstraintProj::from_upper_packed(&r, k, c_mat, lc.rhs.clone(), lc.n_constraints())
        });
        self.proj.state = if built.is_some() {
            ProjState::Fresh
        } else {
            ProjState::Singular
        };
        self.proj.proj = built;
    }

    /// `beta_j = R^-1 u_j` by back-substitution, projected onto `R_c beta = r`
    /// when constraints are configured. A zero pivot is a direction
    /// no row has ever excited after the prior has decayed away entirely
    /// (`sqrt(delta) lam_acc^(1/2)` underflows after ~2000 half-lives without
    /// data): the coefficient there is set to zero rather than to `0/0`.
    fn solve(&mut self) {
        let k = self.cfg.k_total();
        if k == 0 {
            return;
        }
        let mut betas = &mut self.beta[..];
        let mut us = &self.u[..];
        // Targets in blocks that go down `R` together: their chains are
        // independent, so one's division runs under the other's.
        while !betas.is_empty() {
            let n = match betas.len() {
                1 => 1,
                2 | 3 => 2,
                _ => 4,
            };
            let (b, brest) = betas.split_at_mut(n);
            let (u, urest) = us.split_at(n);
            match n {
                1 => solve_block::<1>(&self.r, k, b.try_into().unwrap(), u.try_into().unwrap()),
                2 => solve_block::<2>(&self.r, k, b.try_into().unwrap(), u.try_into().unwrap()),
                _ => solve_block::<4>(&self.r, k, b.try_into().unwrap(), u.try_into().unwrap()),
            }
            betas = brest;
            us = urest;
        }
        if self.cfg.constraints.is_some() {
            crate::scratch::lend(&RLS_BUFS, |bufs| {
                self.refresh_proj(&mut bufs.proj);
                match (self.proj.state, self.proj.proj.as_ref()) {
                    (ProjState::Fresh, Some(proj)) => {
                        for b in &mut self.beta {
                            proj.project_solution_in(b, &mut bufs.q);
                        }
                    }
                    _ => {
                        for b in &mut self.beta {
                            b.fill(f64::NAN);
                        }
                    }
                }
            });
        }
    }

    /// `‖R⁻ᵀ z‖² = z' A⁻¹ z` by forward substitution against the kept
    /// factor, `Rᵀ v = z`. Infinite where `z` leans on a direction whose
    /// pivot is 0 -- one no row has excited since the prior decayed away --
    /// and NaN where `z` is not a number.
    #[cfg(test)]
    fn leverage(&self, z: &[f64]) -> f64 {
        self.leverage_in(z, &mut Vec::new())
    }

    /// [`Self::leverage`], the forward substitution formed in `v`.
    fn leverage_in(&self, z: &[f64], v: &mut Vec<f64>) -> f64 {
        let k = self.cfg.k_total();
        v.clear();
        v.resize(k, 0.0);
        let mut h = 0.0;
        for i in 0..k {
            let mut acc = z[i];
            // Column `i` of each row above: `base(k, m) + i`, and `base`
            // grows by `k - m - 1` from one row to the next.
            let mut at = i;
            for (m, vm) in v.iter().enumerate().take(i) {
                acc -= self.r[at] * vm;
                at += k - m - 1;
            }
            let d = self.r[at];
            if self.bare() && self.leans_on_rounding(i, acc, d, h) {
                continue;
            }
            if d > 0.0 {
                v[i] = acc / d;
            } else if acc != 0.0 {
                return f64::INFINITY;
            }
            h += v[i] * v[i];
        }
        h
    }

    /// Without a prior, whether what is left of a row at pivot `i` is its
    /// column's rounding ([`absent`]), asked where it is more than the pivot
    /// `d`: under that it adds less than a row's own share to the leverage.
    #[inline]
    fn leans_on_rounding(&self, i: usize, acc: f64, d: f64, h: f64) -> bool {
        acc.abs() > d && absent::is_rounding_at(&self.r, self.cfg.k_total(), i, acc, h, self.folds)
    }

    /// `diag(A⁻¹)_i = ‖R⁻ᵀ e_i‖²`, the unit row formed in `e`. Without a
    /// prior it is the fit's without the directions no row has excited,
    /// whose coefficients are held at 0: infinite for one of those.
    fn inverse_diagonal(&self, i: usize, e: &mut Vec<f64>, v: &mut Vec<f64>) -> f64 {
        let k = self.cfg.k_total();
        e.clear();
        e.resize(k, 0.0);
        e[i] = 1.0;
        if !self.bare() {
            return self.leverage_in(e, v);
        }
        if self.r[base(k, i) + i] <= 0.0 {
            return f64::INFINITY;
        }
        v.clear();
        v.resize(k, 0.0);
        for j in i..k {
            let d = self.r[base(k, j) + j];
            if d > 0.0 {
                let acc = (i..j).fold(e[j], |a, m| a - self.r[base(k, m) + j] * v[m]);
                v[j] = acc / d;
            }
        }
        v.iter().map(|vi| vi * vi).sum()
    }

    /// Solve `A u = z` (`A = Rᵀ R`) via forward substitution `Rᵀ v = z` and
    /// backward substitution `R u = v`, returning `z' A⁻¹ z`, with `u` formed
    /// in `u`, and `v` in `v`. Returns
    /// `None` if a pivot is missing where `z` has weight or entries are non-finite.
    fn solve_gram_in(&self, z: &[f64], v: &mut Vec<f64>, u: &mut Vec<f64>) -> Option<f64> {
        let k = self.cfg.k_total();
        v.clear();
        v.resize(k, 0.0);
        let mut h = 0.0;
        for i in 0..k {
            let mut acc = z[i];
            let mut at = i;
            for (m, vm) in v.iter().enumerate().take(i) {
                acc -= self.r[at] * vm;
                at += k - m - 1;
            }
            let d = self.r[at];
            if self.bare() && self.leans_on_rounding(i, acc, d, h) {
                continue;
            }
            if d > 0.0 {
                v[i] = acc / d;
            } else if acc != 0.0 {
                return None;
            }
            h += v[i] * v[i];
        }
        if !h.is_finite() {
            return None;
        }
        u.clear();
        u.resize(k, 0.0);
        for i in (0..k).rev() {
            let row = base(k, i);
            let mut acc = v[i];
            for (j, &uj) in u.iter().enumerate().take(k).skip(i + 1) {
                acc -= self.r[row + j] * uj;
            }
            let d = self.r[row + i];
            if d > 0.0 {
                u[i] = acc / d;
            } else if acc != 0.0 {
                return None;
            }
        }
        u.iter().all(|v| v.is_finite()).then_some(h)
    }

    /// Kish's size of the rows the fit learned, `s₁² / s₂`, where the
    /// `min_weight` floor reads it ([`OnlineModel::min_weight_kish`]): the
    /// same for every target, as every target learns the same rows; 0
    /// before the fit has learned one. `None` where the floor reads the
    /// weight.
    #[inline]
    fn kish_rows(&self) -> Option<f64> {
        self.min_weight_kish.then(|| self.held_rows())
    }

    /// `s₂ / s₁`, the Kish ratio of the rows the fit learned (the module
    /// doc): `None` before it has learned one.
    fn kish_ratio(&self) -> Option<f64> {
        let s1 = self.w_target.first().copied().unwrap_or(0.0);
        crate::sqsum::per_weight(s1, self.s2, self.s2_scale)
    }

    /// Effective coefficient count `e` the rows have determined under
    /// [`crate::InflationForm::Bound`] (the module doc): for an unconstrained
    /// fit, `k * (1 - k * alpha / ||R||_F^2)` clamped to `[0, k]`, where
    /// `alpha = delta * faded * sized` (`sized` the mean weight the factor's
    /// prior was sized at) and `||R||_F^2 = tr(A)`. Under linear equality
    /// constraints (`q > 0`), returns the conservative free count `k - q`:
    /// scaling `k - q` by `1 - k * alpha / ||R||_F^2` can under-count the
    /// constrained hat trace when a constrained direction is unexcited.
    /// Returns `k` if `faded` is absent or any term is non-positive or
    /// non-finite.
    pub(crate) fn gate_count(&self) -> f64 {
        #[cfg(test)]
        GATE_COUNTS.with(|c| c.set(c.get() + 1));
        if self.cfg.constraints.is_some() {
            return self.free_count();
        }
        let kf = self.cfg.k_total() as f64;
        let Some(faded) = self.faded else {
            return kf;
        };
        let (_, m_ref) = self.prior_unit();
        let alpha = self.cfg.delta * faded * m_ref;
        if !(alpha > 0.0 && alpha.is_finite()) {
            return kf;
        }
        let norm2: f64 = self.r.iter().map(|v| v * v).sum();
        if !(norm2 > 0.0 && norm2.is_finite()) {
            return kf;
        }
        let e = kf * (1.0 - kf * alpha / norm2);
        if e.is_finite() { e.clamp(0.0, kf) } else { kf }
    }

    /// The start gate's ratio while it is closed, `sqrt(1 + e / (N - e -
    /// 1))` (the module doc); `None` once it is open, or under the
    /// in-sample form.
    fn start_ratio(&self) -> Option<f64> {
        let n = self.start.size(0, self.prior_unit().0, self.held_rows())?;
        Some(crate::bound_ratio(self.gate_count(), n))
    }

    /// `sqrt(1 + (k_total - q) / n_kish)`, the rows the fit holds at their
    /// decayed weights; infinite before it has learned one.
    fn in_sample_ratio(&self) -> f64 {
        let s1 = self.w_target.first().copied().unwrap_or(0.0);
        match self.kish_ratio() {
            Some(r) => (1.0 + self.free_count() * r / s1).sqrt(),
            None => f64::INFINITY,
        }
    }
}

impl OnlineModel for Rls {
    /// The prior's unit and the squares' power of two, each written only from
    /// the first row that gives it something to hold.
    fn unsolved_fit_bytes(&self) -> u64 {
        let unit = if self.prior_unit.is_none() {
            // Two numbers and their header.
            crate::encoded_len::encoded_len_bound(&[1.0f64; 2]) + 5
        } else {
            0
        };
        unit + if self.s2_scale == 0 { 9 } else { 0 }
    }

    /// Each target's own weight, the rows that carried it, for the bank's
    /// per-target `min_weight` gate: without it the bank checked a list of
    /// thresholds against the shared `n_eff` (task 158, E14).
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.w_target);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    /// The sum of squares is kept for the noise gate whatever the floor,
    /// so the floor reads it from the first row, a loaded state's too.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        match self.kish_rows() {
            Some(n) => {
                out.resize(self.cfg.n_targets, n);
                true
            }
            None => false,
        }
    }

    /// The same for every target, as the fit learns every target on the
    /// same rows. While the start gate is closed, its ratio, `sqrt(1 + e /
    /// (N - e - 1))` at the rows since the start; once it has opened, and
    /// under [`crate::InflationForm::InSample`], `sqrt(1 + (k_total - q) /
    /// n_kish)` at the fit's own memory (the module doc). Infinite before
    /// the fit has learned a row.
    fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        let ratio = self.start_ratio().unwrap_or_else(|| self.in_sample_ratio());
        out.resize(self.cfg.n_targets, ratio);
        true
    }

    /// Under the bound the start gate's: a closed one's ratio, `O(k²)`, and
    /// 1 once it has opened. Under the in-sample form the stream's
    /// statistic.
    fn error_inflation_gate_into(
        &self,
        _x: &[f64],
        _d_clock: f64,
        out: &mut Vec<f64>,
        _limit: f64,
    ) -> bool {
        out.clear();
        let ratio = if self.start.is_off() {
            self.in_sample_ratio()
        } else {
            self.start_ratio().unwrap_or(1.0)
        };
        out.resize(self.cfg.n_targets, ratio);
        true
    }

    fn set_inflation_form(&mut self, form: crate::InflationForm) {
        self.inflation_form = form;
        self.start.set_on(form.is_bound(), 1);
    }

    fn set_inflation_limit(&mut self, limit: f64) {
        self.start.set_limit(limit);
    }

    /// `sqrt(1 + ‖R⁻ᵀ z‖² s₂ / s₁)`, the row's leverage against the kept
    /// factor (the module doc), projected onto the constraint nullspace when
    /// constraints are set. Infinite before the fit has learned a row.
    fn row_error_inflation_into(&self, x: &[f64], _d_clock: f64, out: &mut Vec<f64>) -> bool {
        let ratio = match self.kish_ratio() {
            Some(r) => crate::scratch::lend(&RLS_BUFS, |b| {
                let k = self.cfg.k_total();
                let RlsBufs { z, v, a, proj, .. } = b;
                z.clear();
                if self.cfg.fit_intercept {
                    z.push(1.0);
                }
                z.extend_from_slice(x);
                if self.cfg.constraints.is_some() {
                    self.with_proj(|p| match p {
                        Some(p) => {
                            a.clear();
                            a.resize(k, 0.0);
                            if solve_upper_t_packed(&self.metric(), k, z, a) {
                                (1.0 + p.projected_quad_from_whitened_in(a, &mut proj.t) * r).sqrt()
                            } else {
                                f64::INFINITY
                            }
                        }
                        None => f64::NAN,
                    })
                } else {
                    (1.0 + self.leverage_in(z, v) * r).sqrt()
                }
            }),
            None => f64::INFINITY,
        };
        out.clear();
        out.resize(self.cfg.n_targets, ratio);
        true
    }

    fn row_gram_leverage_into(
        &self,
        x: &[f64],
        d_clock: f64,
        need_vec: bool,
        h_unit: &mut Vec<f64>,
        g_inv_x: &mut Vec<f64>,
        diag_g_inv: &mut Vec<f64>,
    ) -> bool {
        let m = self.cfg.n_targets;
        let k = self.cfg.k_total();
        h_unit.clear();
        h_unit.resize(m, f64::NAN);
        if need_vec {
            g_inv_x.clear();
            g_inv_x.resize(m * k, f64::NAN);
            diag_g_inv.clear();
            diag_g_inv.resize(m * k, f64::NAN);
        }
        let lam = self.step_decay(self.cfg.decay.factor(d_clock));
        let s1 = self.w_target.first().copied().unwrap_or(0.0);
        if !(lam > 0.0 && lam.is_finite() && s1 > 0.0) {
            return true;
        }
        crate::scratch::lend(&RLS_BUFS, |bufs| {
            let RlsBufs {
                z,
                v,
                u,
                e,
                diag,
                proj: sc,
                ..
            } = bufs;
            z.clear();
            if self.cfg.fit_intercept {
                z.push(1.0);
            }
            z.extend_from_slice(x);
            if self.cfg.constraints.is_some() {
                // The row moves the constrained fit, whose inverse is the
                // projected one, `A_c⁻¹ = R⁻¹ (I − W Wᵀ) R⁻ᵀ`, as the error
                // inflation and the coefficients' variance read it: the plain
                // `A⁻¹` would count the directions the constraints fix.
                let r = self.metric();
                return self.with_proj(|proj| {
                    let Some(proj) = proj else {
                        return true;
                    };
                    let Some(h_raw) = proj.projected_solve_upper_in(&r, z, sc, u) else {
                        return true;
                    };
                    let h = h_raw / lam;
                    if h.is_finite() {
                        h_unit.fill(h);
                    }
                    if need_vec {
                        proj.projected_inverse_diagonal_upper_fixed_in(&r, sc, diag);
                        for t in 0..m {
                            let off = t * k;
                            for i in 0..k {
                                g_inv_x[off + i] = u[i] / lam;
                                diag_g_inv[off + i] = diag[i] / lam;
                            }
                        }
                    }
                    true
                });
            }
            if !need_vec {
                let h = self.leverage_in(z, v) / lam;
                if h.is_finite() {
                    h_unit.fill(h);
                }
                return true;
            }
            let Some(h_raw) = self.solve_gram_in(z, v, u) else {
                return true;
            };
            let h = h_raw / lam;
            if h.is_finite() {
                h_unit.fill(h);
            }
            diag.clear();
            for i in 0..k {
                diag.push(self.inverse_diagonal(i, e, v) / lam);
            }
            for t in 0..m {
                let off = t * k;
                for i in 0..k {
                    g_inv_x[off + i] = u[i] / lam;
                    diag_g_inv[off + i] = diag[i];
                }
            }
            true
        })
    }

    /// `(s₂ / s₁) diag(A⁻¹)` (or `diag(A_c⁻¹)` under constraints) per target,
    /// over the noise variance (the module doc): `None` before the fit has learned a row.
    fn bread_penalty_into(&self, slot: usize, _w: f64, out: &mut Vec<f64>) -> bool {
        let Some(p) = self.faded.filter(|_| slot < self.cfg.n_targets) else {
            return false;
        };
        out.clear();
        out.resize(self.cfg.k_total(), self.cfg.delta * p * self.prior_unit().1);
        // Without a prior a column with no pivot has its coefficient held at
        // 0 ([`absent`]); under constraints they place it.
        if self.bare() && self.cfg.constraints.is_none() {
            let k = self.cfg.k_total();
            for (i, p) in out.iter_mut().enumerate() {
                if self.r[base(k, i) + i] == 0.0 {
                    *p = f64::INFINITY;
                }
            }
        }
        true
    }

    fn coef_variance(&self) -> Option<crate::CoefVariance> {
        let r = self.kish_ratio()?;
        let k = self.cfg.k_total();
        let diag: Vec<f64> = if self.cfg.constraints.is_some() {
            let proj = self.constraint_proj()?;
            proj.projected_inverse_diagonal_upper(&self.metric())
                .into_iter()
                .map(|v| v * r)
                .collect()
        } else {
            let (mut e, mut v) = (Vec::new(), Vec::new());
            (0..k)
                .map(|i| self.inverse_diagonal(i, &mut e, &mut v) * r)
                .collect()
        };
        Some(crate::CoefVariance::PerNoise(vec![
            diag;
            self.cfg.n_targets
        ]))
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
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        self.ensure_buffers();
        let plain = self.cfg.decay.factor(d_clock);
        let lam = self.step_decay(plain);

        // ---- predict (state before the update) ----
        self.predict_into(x, out);

        // ---- decay ----
        // A <- lam A, b <- lam b  =>  R <- sqrt(lam) R, u <- sqrt(lam) u. The
        // coefficients are invariant to it. Skipped when lam == 1 (no-op).
        // A row that learns takes it up in `fold_row`, row by row, where the
        // rotation reads each entry.
        let decays = lam != 1.0;
        let root = if decays { lam.sqrt() } else { 1.0 };
        // The weight of every row, those that teach nothing among them, ages
        // by the clock: the fit's own at the least, which it is where every
        // row taught.
        self.w_sum *= plain;
        if lam != plain {
            let held = self.w_target.first().copied().unwrap_or(0.0);
            self.w_sum = self.w_sum.max(lam * held);
        }
        self.w_sum += weight;
        // The prior's share before this row's decay, which the first learned
        // row's factor is set at: the fold below decays it with the row.
        let faded_before = self.faded;
        if let Some(p) = &mut self.faded {
            *p *= lam;
        }
        let learns = weight > 0.0 && y.iter().all(Option::is_some);
        let held = lam * self.w_target.first().copied().unwrap_or(0.0);
        crate::model::age_target_weights(&mut self.w_target, |_| learns, lam, weight);
        // Kish's squared-weight sum, on the rows the fit learns (the module
        // doc): decayed by `λ²` on every row, as the weights by `λ`.
        let w = if learns { weight } else { 0.0 };
        crate::sqsum::add(&mut self.s2, &mut self.s2_scale, lam, w);

        // ---- update (only when every target is present) ----
        if learns {
            if !self.learn_row(x, y, lam, held, faded_before, weight, late) {
                self.learn_as_first(x, y, weight, late);
            }
        } else if decays {
            self.proj.state = ProjState::Stale;
            self.trace.0 = self.trace.0.map(|t| lam * t);
            for v in &mut self.r {
                *v *= root;
            }
            for u in &mut self.u {
                for v in u.iter_mut() {
                    *v *= root;
                }
            }
            if self.bare() {
                self.clear_run_out();
            }
        }
    }

    /// The prediction at another `min_weight` floor, set for the read and
    /// put back ([`OnlineModel::predict_with_floor`]).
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
        let mut out = Step::default();
        self.predict_into(x, &mut out);
        out
    }

    fn state(&self) -> State {
        State::new(ModelState::Rls(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Rls(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("rls", m.cfg.validate())?;
                let (n, k) = (m.cfg.n_targets, m.cfg.k_total());
                let rows = |v: &[Vec<f64>]| v.len() == n && v.iter().all(|r| r.len() == k);
                // A factor or a per-target vector of the wrong length loaded
                // and panicked on the first `step`'s indexing (review
                // 2026-09-18, B3).
                if m.r.len() != packed_len(k) || !rows(&m.u) || !rows(&m.beta) {
                    return Err(crate::model::damaged(
                        "rls",
                        "its running sums have the wrong shape",
                    ));
                }
                if !m.start.fits(usize::from(m.inflation_form.is_bound())) {
                    return Err(crate::model::damaged(
                        "rls",
                        "its noise gate's count of rows is missing, or is not a number of at \
                         least 0",
                    ));
                }
                if m.w_target.len() != n {
                    return Err(crate::model::damaged(
                        "rls",
                        "its saved target weights have the wrong shape",
                    ));
                }
                // A sum of squared weights is finite and not negative; one
                // that is not reads Kish's size as NaN or below zero.
                if !(m.s2.is_finite() && m.s2 >= 0.0 && crate::sqsum::scale_fits(m.s2_scale)) {
                    return Err(crate::model::damaged(
                        "rls",
                        format!(
                            "its saved sum of squared row weights is {}, where it must be \
                             finite and at least 0",
                            m.s2
                        ),
                    ));
                }
                // Weights, pivots, and factor entries (review 2026-11-23,
                // STATE-3): every weight is finite and at least 0; diagonal
                // pivots are finite and >= 0 under decay (where an unexcited
                // direction legitimately underflows to 0) or without a prior
                // (where it has none) and strictly > 0 otherwise; every entry of R, u, and beta is finite.
                let non_neg = |v: f64| v.is_finite() && v >= 0.0;
                if !non_neg(m.w_sum) || !m.w_target.iter().copied().all(non_neg) {
                    return Err(crate::model::damaged(
                        "rls",
                        "its saved weights hold a value no stream writes",
                    ));
                }
                let may_be_absent = m.cfg.decay.factor(1.0) < 1.0 || m.bare();
                let pivots_ok = (0..k).all(|i| {
                    let d = m.r[base(k, i) + i];
                    d.is_finite() && if may_be_absent { d >= 0.0 } else { d > 0.0 }
                });
                let beta_ok = if m.cfg.constraints.is_some() {
                    m.beta.iter().all(|row| {
                        row.iter().all(|v| v.is_finite()) || row.iter().all(|v| v.is_nan())
                    })
                } else {
                    m.beta.iter().flatten().all(|v| v.is_finite())
                };
                let entries_ok = m.r.iter().all(|v| v.is_finite())
                    && m.u.iter().flatten().all(|v| v.is_finite())
                    && beta_ok;
                if !pivots_ok || !entries_ok {
                    return Err(crate::model::damaged(
                        "rls",
                        "its factor holds a value no stream writes",
                    ));
                }
                if m.prior_unit.is_some_and(|p| {
                    !(non_neg(p.mean) && p.mean > 0.0 && non_neg(p.sized) && p.sized > 0.0)
                }) {
                    return Err(crate::model::damaged(
                        "rls",
                        "its saved mean weight is not a positive number",
                    ));
                }
                if !non_neg(m.folds) {
                    return Err(crate::model::damaged(
                        "rls",
                        "its count of the rows behind its rounding is not a number of at least 0",
                    ));
                }
                m.ensure_buffers();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "rls",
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

#[cfg(test)]
#[path = "rls_resize_tests.rs"]
mod resize_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Kish's ratio `s₂ / s₁` at weights too small to square in a double
    /// (review 2026-11-23, REG-12): at every weight times `2^-664` it is
    /// the unit stream's times `2^-664`, to the bit, where the sum of squares
    /// was 0 and the ratio, the error inflation and `se_coef` absent.
    #[test]
    fn the_kish_ratio_holds_at_weights_too_small_to_square() {
        use crate::OnlineModel;
        let tiny = crate::sqsum::ldexp(1.0, -664);
        let run = |scale: f64| {
            let mut m = Rls::new(RlsCfg {
                n_features: 1,
                n_targets: 1,
                fit_intercept: true,
                decay: Decay::Halflife(20.0),
                delta: 1e-3,
                coef_prior: None,
                min_weight: 0.0,
                constraints: None,
            })
            .unwrap();
            for i in 0..50 {
                let x = f64::from(i % 7) - 3.0;
                m.step(
                    &[x],
                    &[Some(0.5 * x + 1.0)],
                    1.0,
                    scale * (1.0 + f64::from(i % 3)),
                );
            }
            m.kish_ratio()
        };
        let (unit, small) = (run(1.0).unwrap(), run(tiny).expect("a ratio"));
        assert_eq!(small.to_bits(), (unit * tiny).to_bits());
    }
    use crate::oracle::CanonBits;

    /// Under equality constraints a row's leverage, `A_c⁻¹ z` and
    /// `diag(A_c⁻¹)` are the constrained fit's, which the reduced model --
    /// the free coefficients' own regression -- computes exactly: a slope
    /// fixed at 0 is the model without its feature, and `β₀ + β₁ = 1` is
    /// the regression of `y − x₁` on `x₀ − x₁`, mapped back by `β₁ = 1 −
    /// β₀` (review 2026-12-05, THY-11). The unconstrained factor's read was
    /// 42.7 times the reduced model's Cook's distance and moved a fixed slope.
    #[test]
    fn constrained_gram_leverage_is_the_reduced_models() {
        use crate::OnlineModel;
        let cfg = |k: usize, constraints: Option<LinearConstraints>| RlsCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(40.0),
            delta: 1e-10,
            coef_prior: None,
            min_weight: 0.0,
            constraints,
        };
        let rows: Vec<(f64, f64, f64)> = (0..120)
            .map(|i| {
                let t = f64::from(i);
                let (x0, x1) = ((0.7 * t).sin() * 2.0, (1.3 * t + 0.4).cos() * 1.5);
                (x0, x1, 1.0 + 0.7 * x1 + 0.3 * (2.9 * t).sin())
            })
            .collect();
        // (constraint row, rhs, the reduced feature and target of a row, the
        // map from the reduced coefficients (intercept, θ) to the full three)
        type Reduce = fn(f64, f64, f64) -> (f64, f64);
        type Lift = fn(f64, f64) -> [f64; 3];
        let cases: [(Vec<f64>, f64, Reduce, Lift); 2] = [
            (vec![1.0, 0.0], 0.0, |_, x1, y| (x1, y), |b, t| [b, 0.0, t]),
            (
                vec![1.0, 1.0],
                1.0,
                |x0, x1, y| (x0 - x1, y - x1),
                |b, t| [b, t, -t],
            ),
        ];
        for (row, rhs, reduce, lift) in cases {
            let lc = LinearConstraints {
                matrix: vec![row.clone()],
                rhs: vec![rhs],
            };
            let mut full = Rls::new(cfg(2, Some(lc))).unwrap();
            let mut red = Rls::new(cfg(1, None)).unwrap();
            for &(x0, x1, y) in &rows {
                full.step(&[x0, x1], &[Some(y)], 1.0, 1.0);
                let (xr, yr) = reduce(x0, x1, y);
                red.step(&[xr], &[Some(yr)], 1.0, 1.0);
            }
            let (x0, x1) = (8.0, -0.6);
            let (xr, _) = reduce(x0, x1, 0.0);
            let (mut hf, mut gf, mut df) = (Vec::new(), Vec::new(), Vec::new());
            let (mut hr, mut gr, mut dr) = (Vec::new(), Vec::new(), Vec::new());
            for need_vec in [false, true] {
                assert!(full.row_gram_leverage_into(
                    &[x0, x1],
                    3.0,
                    need_vec,
                    &mut hf,
                    &mut gf,
                    &mut df
                ));
                assert!(red.row_gram_leverage_into(
                    &[xr],
                    3.0,
                    need_vec,
                    &mut hr,
                    &mut gr,
                    &mut dr
                ));
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * b.abs().max(1e-6);
                assert!(close(hf[0], hr[0]), "{row:?} h {} vs {}", hf[0], hr[0]);
                if need_vec {
                    let (g_want, d_want) = (lift(gr[0], gr[1]), lift(dr[0], dr[1]));
                    for i in 0..3 {
                        assert!(
                            close(gf[i], g_want[i]),
                            "{row:?} g[{i}] {gf:?} vs {g_want:?}"
                        );
                        // The variance of `-θ` is θ's own.
                        assert!(
                            close(df[i], d_want[i].abs()),
                            "{row:?} diag[{i}] {df:?} vs {d_want:?}"
                        );
                    }
                }
            }
        }
    }

    /// A state whose vectors are not the cfg's is refused, where it loaded
    /// and panicked on the first `step` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = Rls::new(rls_cfg(2, 1, 100.0, 1.0)).unwrap();
        let mut s = m.state();
        let ModelState::Rls(inner) = &mut s.model else {
            unreachable!()
        };
        inner.r.pop();
        match Rls::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }
    use crate::{EwRidge, EwRidgeCfg};

    /// A target's `min_weight` counts only the rows the fit learned from,
    /// and `n_eff` stays every row's (hard rule 8, docs/PLAN.md task 115
    /// (d)): with ten rows of no target it predicted from the one row after.
    /// The fit learns only when every target is present, so the second
    /// target's null on row 11 holds both back a row, and a zero-weight row
    /// (row 12) only ages them.
    #[test]
    fn min_periods_counts_only_the_rows_the_fit_learned_from() {
        let mut c = rls_cfg(2, 2, f64::INFINITY, 1.0);
        c.min_weight = 3.0;
        let mut m = Rls::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..17usize {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y0 = (i >= 10).then(|| x[0] - x[1]);
            let y1 = (i >= 10 && i != 11).then(|| x[0] + x[1]);
            let out = m.step(&x, &[y0, y1], 1.0, if i == 12 { 0.0 } else { 1.0 });
            assert_eq!(out.n_eff, (i - usize::from(i > 12)) as f64, "row {i}");
            assert!(out.pred.iter().all(|p| p.is_nan() == (i < 15)), "row {i}");
            let served = m.predict(&x, 1.0).pred;
            assert!(served.iter().all(|p| p.is_nan() == (i < 14)), "row {i}");
        }
        assert_eq!(m.target_weights(), &[5.0, 5.0]);
    }

    /// The factor is held as a packed triangle and saved as the full square
    /// with a zero lower triangle: the file is the one the square layout
    /// wrote, and it loads back to the same bits. A factor whose length is
    /// no square is refused on load.
    #[test]
    fn the_factor_is_saved_as_the_square_it_was() {
        for k in [2usize, 3, 4, 8, 21] {
            let mut m = Rls::new(rls_cfg(k - 1, 2, 30.0, 1.0)).unwrap();
            let mut s = 5u64;
            for _ in 0..40 {
                let x: Vec<f64> = (0..k - 1).map(|_| lcg(&mut s)).collect();
                m.step(&x, &[Some(x.iter().sum()), Some(lcg(&mut s))], 1.0, 1.0);
            }
            assert_eq!(m.r.len(), k * (k + 1) / 2);
            let v = serde_json::to_value(&m).unwrap();
            let sq: Vec<f64> = serde_json::from_value(v["r"].clone()).unwrap();
            assert_eq!(sq.len(), k * k);
            for i in 0..k {
                for j in 0..k {
                    let want = if j >= i { m.r[base(k, i) + j] } else { 0.0 };
                    assert_eq!(sq[i * k + j].to_bits(), want.to_bits(), "k={k} ({i},{j})");
                }
            }
            let back: Rls = serde_json::from_value(v.clone()).unwrap();
            assert_eq!(bits(&back.r), bits(&m.r), "k={k}");
            let mut bad = v;
            bad["r"].as_array_mut().unwrap().pop();
            let err = serde_json::from_value::<Rls>(bad).unwrap_err().to_string();
            assert!(err.contains("wrong shape"), "{err}");
        }
    }

    /// A state without target weights is refused, where it loaded with each
    /// target at the shared weight -- the layout of schema 19, which this
    /// build refuses by its version, and the repair a damaged file reached
    /// (docs/PLAN.md task 198).
    #[test]
    fn a_state_without_target_weights_is_refused() {
        let mut m = Rls::new(rls_cfg(2, 1, 50.0, 1.0)).unwrap();
        let mut s = 7u64;
        for i in 0..8 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[(i >= 5).then(|| x[0])], 1.0, 1.0);
        }
        assert!(m.target_weights()[0] < m.n_eff());
        let mut v = serde_json::to_value(&m).unwrap();
        assert!(v.as_object_mut().unwrap().remove("w_target").is_some());
        let err = serde_json::from_value::<Rls>(v).unwrap_err().to_string();
        assert!(err.contains("missing field `w_target`"), "{err}");
        let mut short = serde_json::to_value(&m).unwrap();
        short["w_target"] = serde_json::json!([]);
        let old: Rls = serde_json::from_value(short).unwrap();
        let err = Rls::restore(&State::new(ModelState::Rls(Box::new(old)))).unwrap_err();
        assert!(err.to_string().contains("wrong shape"), "{err}");
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn rls_cfg(k: usize, m: usize, hl: f64, ridge: f64) -> RlsCfg {
        RlsCfg {
            n_features: k,
            n_targets: m,
            fit_intercept: true,
            decay: Decay::Halflife(hl),
            delta: ridge,
            coef_prior: None,
            min_weight: 0.0,
            constraints: None,
        }
    }

    /// A model of `k` features (no intercept) and `m` targets, for the tests
    /// that set its factor and vectors directly.
    fn bare(k: usize, m: usize) -> Rls {
        Rls::new(RlsCfg {
            n_features: k,
            n_targets: m,
            fit_intercept: false,
            decay: Decay::Halflife(100.0),
            delta: 1.0,
            coef_prior: None,
            min_weight: 0.0,
            constraints: None,
        })
        .unwrap()
    }

    /// A value for a test vector: mostly an ordinary one, sometimes one the
    /// arithmetic has special cases for.
    fn odd(state: &mut u64, special: f64) -> f64 {
        let v = lcg(state);
        let pick = (lcg(state).abs() * 1e6) as u32 % 100;
        let rare = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1e-310,
            -1e-310,
            1e200,
            -1e200,
            1e-200,
            f64::MIN_POSITIVE,
            f64::MAX,
        ];
        if f64::from(pick) < special * 100.0 {
            rare[pick as usize % rare.len()]
        } else {
            v
        }
    }

    /// The back-substitution as it was before the sums were taken off as
    /// the coefficients arrived: coefficient `i`'s sum, from the far end of
    /// the row, one pass when row `i` is reached.
    fn solve_serial(r: &[f64], u: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
        u.iter()
            .map(|u| {
                let mut beta = vec![0.0; k];
                for i in (0..k).rev() {
                    let row = i * k;
                    let mut acc = u[i];
                    for (rij, bj) in r[row + i + 1..row + k].iter().zip(&beta[i + 1..]).rev() {
                        acc -= rij * bj;
                    }
                    let d = r[row + i];
                    let b = if d > 0.0 { acc / d } else { 0.0 };
                    beta[i] = if b.is_finite() { b } else { 0.0 };
                }
                beta
            })
            .collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.canon_bits()).collect()
    }

    /// The right-looking back-substitution against the serial one, to the
    /// bit: each coefficient's sum is the same subtractions of the same
    /// products in the same order, whatever the entries are (signed zeros,
    /// infinities, NaN, overflow, pivots that are 0, negative or NaN), for
    /// every size and every count of targets (blocks of 4, 2 and 1).
    #[test]
    fn the_back_substitution_is_the_serial_one_to_the_bit() {
        let mut state = 99u64;
        for k in (1..=40).chain([63, 64, 65]) {
            for m in [1, 2, 3, 4, 5, 6, 7, 8, 9] {
                for special in [0.0, 0.03, 0.3] {
                    let mut model = bare(k, m);
                    let mut sq = vec![0.0; k * k];
                    for i in 0..k {
                        for j in i..k {
                            sq[i * k + j] = odd(&mut state, special);
                        }
                        // A pivot that is usually positive.
                        if lcg(&mut state) > -0.5 {
                            sq[i * k + i] = 0.5 + lcg(&mut state).abs();
                        }
                    }
                    model.r = square::pack(&sq, k);
                    for u in model.u.iter_mut() {
                        for v in u.iter_mut() {
                            *v = odd(&mut state, special);
                        }
                    }
                    let want = solve_serial(&sq, &model.u, k);
                    model.solve();
                    for (t, (got, want)) in model.beta.iter().zip(&want).enumerate() {
                        assert_eq!(
                            bits(got),
                            bits(want),
                            "k={k} m={m} special={special} target {t}"
                        );
                    }
                }
            }
        }
    }

    /// The decay and the rotations as they were: a pass over `R` and `u`
    /// first (when there is a decay), then each rotation reading the working
    /// entry back from the buffer.
    fn fold_serial(
        r: &mut [f64],
        u: &mut [Vec<f64>],
        z: &mut [f64],
        y: &mut [f64],
        k: usize,
        root: Option<f64>,
    ) {
        if let Some(s) = root {
            for i in 0..k {
                for v in &mut r[i * k + i..(i + 1) * k] {
                    *v *= s;
                }
            }
            for u in u.iter_mut() {
                for v in u.iter_mut() {
                    *v *= s;
                }
            }
        }
        for i in 0..k {
            let zi = z[i];
            if zi == 0.0 {
                continue;
            }
            let row = i * k;
            let rii = r[row + i];
            let squares = rii * rii + zi * zi;
            let mut rho = squares.sqrt();
            if !(squares >= f64::MIN_POSITIVE && squares.is_finite()) {
                rho = rii.hypot(zi);
                if !(rho > 0.0 && rho.is_finite()) {
                    continue;
                }
            }
            let (c, s) = (rii / rho, zi / rho);
            r[row + i] = rho;
            z[i] = 0.0;
            for j in i + 1..k {
                let (a, b) = (r[row + j], z[j]);
                r[row + j] = c * a + s * b;
                z[j] = c * b - s * a;
            }
            for (u, yb) in u.iter_mut().zip(y.iter_mut()) {
                let ui = u[i];
                u[i] = c * ui + s * *yb;
                *yb = c * *yb - s * ui;
            }
        }
    }

    /// The fold with the decay taken up row by row and the working entry
    /// carried, against a decay pass and rotations reading it back, to the
    /// bit: `R`, `u`, the working row and the targets' entries, with and
    /// without a decay, whatever the entries are (zeros that skip a
    /// rotation, squares that overflow or underflow, NaN, infinities).
    #[test]
    fn the_fold_is_the_decay_pass_and_the_rotations_to_the_bit() {
        let mut state = 7u64;
        for k in (1..=40).chain([63, 64, 65]) {
            for m in [1, 2, 3] {
                for special in [0.0, 0.05, 0.3] {
                    for root in [None, Some(0.973), Some(0.0), Some(1e-170)] {
                        let mut model = bare(k, m);
                        let mut sq = vec![0.0; k * k];
                        for i in 0..k {
                            for j in i..k {
                                sq[i * k + j] = odd(&mut state, special);
                            }
                            if lcg(&mut state) > -0.5 {
                                sq[i * k + i] = lcg(&mut state).abs();
                            }
                        }
                        model.r = square::pack(&sq, k);
                        for u in model.u.iter_mut() {
                            for v in u.iter_mut() {
                                *v = odd(&mut state, special);
                            }
                        }
                        for z in model.zbuf.iter_mut() {
                            *z = odd(&mut state, special);
                            if lcg(&mut state) > 0.6 {
                                *z = 0.0;
                            }
                        }
                        for y in model.ybuf.iter_mut() {
                            *y = odd(&mut state, special);
                        }
                        let (mut r, mut u) = (sq, model.u.clone());
                        let (mut z, mut y) = (model.zbuf.clone(), model.ybuf.clone());
                        fold_serial(&mut r, &mut u, &mut z, &mut y, k, root);
                        match root {
                            Some(s) => model.fold_row::<true>(s),
                            None => model.fold_row::<false>(1.0),
                        }
                        let ctx = format!("k={k} m={m} special={special} root={root:?}");
                        assert_eq!(bits(&square::unpack(&model.r, k)), bits(&r), "R, {ctx}");
                        assert_eq!(bits(&model.zbuf), bits(&z), "working row, {ctx}");
                        assert_eq!(bits(&model.ybuf), bits(&y), "targets, {ctx}");
                        for (got, want) in model.u.iter().zip(&u) {
                            assert_eq!(bits(got), bits(want), "u, {ctx}");
                        }
                    }
                }
            }
        }
    }

    /// One step as it was before the decay was folded into the rotations
    /// (task 416): the decay a pass over `R` and `u` first, the rotations
    /// after it, the coefficients by the serial back-substitution; a row
    /// that learns nothing scales the unpacked square's upper triangle and
    /// `u` by `sqrt(lam)`.
    fn step_serial(m: &mut Rls, x: &[f64], y: &[Option<f64>], d_clock: f64, weight: f64) {
        let k = m.cfg.k_total();
        let plain = m.cfg.decay.factor(d_clock);
        let lam = m.step_decay(plain);
        let mut z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
        m.w_sum = (plain * m.w_sum).max(lam * m.w_target[0]) + weight;
        let learns = weight > 0.0 && y.iter().all(Option::is_some);
        let held = lam * m.w_target.first().copied().unwrap_or(0.0);
        crate::model::age_target_weights(&mut m.w_target, |_| learns, lam, weight);
        let w = if learns { weight } else { 0.0 };
        crate::sqsum::add(&mut m.s2, &mut m.s2_scale, lam, w);
        let faded_before = m.faded;
        if let Some(p) = &mut m.faded {
            *p *= lam;
        }
        let root = (lam != 1.0).then(|| lam.sqrt());
        if learns && !m.seen {
            m.size_first(faded_before, held, weight, None);
        }
        let mut r = square::unpack(&m.r, k);
        if learns {
            let sw = weight.sqrt();
            for v in &mut z {
                *v *= sw;
            }
            let mut yb: Vec<f64> = y.iter().map(|v| sw * v.unwrap()).collect();
            fold_serial(&mut r, &mut m.u, &mut z, &mut yb, k, root);
            // The prior's unit, the model's own code on the folded factor
            // (PLAN 788): what this test holds is the fold's order.
            m.r = square::pack(&r, k);
            m.learn_unit(held, weight, None);
            r = square::unpack(&m.r, k);
            m.beta = solve_serial(&r, &m.u, k);
            m.seen = true;
        } else if let Some(s) = root {
            for i in 0..k {
                for v in &mut r[i * k + i..(i + 1) * k] {
                    *v *= s;
                }
            }
            for u in m.u.iter_mut() {
                for v in u.iter_mut() {
                    *v *= s;
                }
            }
        }
        m.r = square::pack(&r, k);
    }

    /// Review 459, C9: the step with task 416's `else if decays` branch (a
    /// row that learns nothing scales `R` and `u` in place) against the
    /// serial order, every state byte after every row: a zero-weight first
    /// row, null targets, clock steps of 0, 1 and 7, three targets, and k of
    /// 1, 2, 3, 5 and 33.
    #[test]
    fn a_step_leaves_the_state_of_the_serial_order_after_every_row() {
        let mut state = 416u64;
        for k in [1usize, 2, 3, 5, 33] {
            for hl in [30.0, f64::INFINITY] {
                let cfg = RlsCfg {
                    decay: Decay::Halflife(hl),
                    ..rls_cfg(k, 3, 30.0, 1.0)
                };
                let mut fast = Rls::new(cfg.clone()).unwrap();
                let mut serial = Rls::new(cfg).unwrap();
                let (mut skipped, mut learned) = (0, 0);
                for row in 0..300 {
                    let x: Vec<f64> = (0..k).map(|_| lcg(&mut state)).collect();
                    let y: Vec<Option<f64>> = (0..3)
                        .map(|j| {
                            let v = x.iter().sum::<f64>() * (j + 1) as f64 + 0.1 * lcg(&mut state);
                            (lcg(&mut state) > -0.8).then_some(v)
                        })
                        .collect();
                    let weight = if row == 0 || lcg(&mut state) < -0.9 {
                        0.0
                    } else {
                        1.0 + lcg(&mut state).abs()
                    };
                    let d_clock = [0.0, 1.0, 7.0][row % 3];
                    if weight > 0.0 && y.iter().all(Option::is_some) {
                        learned += 1;
                    } else {
                        skipped += 1;
                    }
                    let mut out = Step::default();
                    fast.step_into(&x, &y, d_clock, weight, &mut out);
                    step_serial(&mut serial, &x, &y, d_clock, weight);
                    assert_eq!(
                        rmp_serde::to_vec(&fast).unwrap(),
                        rmp_serde::to_vec(&serial).unwrap(),
                        "k={k} hl={hl} row {row}: the state"
                    );
                }
                assert!(
                    skipped > 30 && learned > 100,
                    "{skipped} skipped, {learned} learned"
                );
            }
        }
    }

    #[test]
    fn cfg_validation_rejects_each_bad_field() {
        let bad = |f: &dyn Fn(&mut RlsCfg), want: &str| {
            let mut c = rls_cfg(2, 1, 100.0, 1.0);
            f(&mut c);
            match c.validate() {
                Err(e) => assert!(e.contains(want), "wanted {want:?}, got {e:?}"),
                Ok(()) => panic!("expected rejection mentioning {want:?}"),
            }
        };
        bad(
            &|c| c.n_features = 0,
            "needs at least one feature and one target",
        );
        bad(
            &|c| c.n_targets = 0,
            "needs at least one feature and one target",
        );
        bad(&|c| c.delta = -1.0, "delta must be finite and at least 0");
        bad(
            &|c| c.delta = f64::NAN,
            "delta must be finite and at least 0",
        );
        // coef_prior is one vector per target, each of length k_total (2 + intercept).
        bad(
            &|c| c.coef_prior = Some(vec![vec![0.0; 3], vec![0.0; 3]]),
            "coef_prior must hold one list of 3 coefficients",
        );
        bad(
            &|c| c.coef_prior = Some(vec![vec![0.0; 2]]),
            "coef_prior must hold one list of 3 coefficients",
        );
        // A non-finite entry enters `u_0 = sqrt(delta) * prior` and the QR
        // state never recovers; `ewridge` refuses it, this did not (review
        // 2026-09-18, B4).
        bad(
            &|c| c.coef_prior = Some(vec![vec![0.0, f64::NAN, 0.0]]),
            "coef_prior must be finite",
        );
        bad(
            &|c| c.coef_prior = Some(vec![vec![f64::INFINITY, 0.0, 0.0]]),
            "coef_prior must be finite",
        );
        let mut ok = rls_cfg(2, 1, 100.0, 1.0);
        ok.coef_prior = Some(vec![vec![1.0, 2.0, 3.0]]);
        ok.validate().unwrap();
        rls_cfg(2, 1, 100.0, 1.0).validate().unwrap();

        // Every problem at once, each a line of its own.
        let mut two = rls_cfg(2, 1, 100.0, 1.0);
        two.delta = -0.5;
        two.min_weight = -1.0;
        let e = two.validate().unwrap_err();
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(
            lines[0].starts_with("rls: delta must be finite and at least 0"),
            "{e}"
        );
        assert!(
            lines[1].starts_with("rls: min_weight must be at least 0"),
            "{e}"
        );
    }

    #[test]
    fn a_zero_weight_row_is_pure_decay() {
        let mut m = Rls::new(rls_cfg(2, 1, 10.0, 1.0)).unwrap();
        let mut s = 97u64;
        for i in 0..40 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(
                &x,
                &[Some(x[0] - x[1])],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        let beta = m.beta.clone();
        let w = m.w_sum;
        m.step(&[0.4, -0.2], &[Some(-500.0)], 1.0, 0.0);
        assert_eq!(m.beta, beta, "weight 0 must not move the fit");
        let lam = 0.5f64.powf(1.0 / 10.0);
        assert!((m.w_sum - w * lam).abs() < 1e-12);
    }

    /// docs/PLAN.md §9 class 1: RLS and EW-ridge with `solve_every` = 1 row and
    /// the matching decaying prior agree to float precision at weights of 1
    /// and at constant weights, where the rows' mean weight never moves
    /// (PLAN 788). At uneven weights `rls` holds its prior lazily, sized at
    /// a mean weight within [`crate::own_size::RESIZE_SHARE`] of the noise
    /// in the sums of the one due (held after every row,
    /// [`assert_held_lazily`]), and `ewridge` adds it at the solve: the two
    /// part by the lag, 5.4e-4 measured here, held to 1e-3. The rule
    /// reads the lag against coefficients the size the prior states; this
    /// stream's are hundreds of times that, so the gap reads larger than
    /// that share of the prediction's error. Times a power of two the
    /// uneven gap is the same to 1e-12.
    #[test]
    fn agrees_with_ewridge_solved_every_row() {
        let even = agreement_with_ewridge(&|_| 1.0);
        assert!(even < 1e-9, "weights of 1: {even}");
        let constant = agreement_with_ewridge(&|_| 0.37);
        assert!(constant < 1e-9, "constant weights: {constant}");
        let uneven = agreement_with_ewridge(&|r: f64| 0.5 + r.abs());
        assert!(uneven < 1e-3, "uneven weights: {uneven}");
        let doubled = agreement_with_ewridge(&|r: f64| 1024.0 * (0.5 + r.abs()));
        assert!((doubled - uneven).abs() <= 1e-12, "{doubled} {uneven}");
    }

    /// The largest gap between `rls`'s predictions and `ewridge`'s under
    /// `ridge_scale` on one stream, each row's weight `weight(r)` of a draw.
    fn agreement_with_ewridge(weight: &dyn Fn(f64) -> f64) -> f64 {
        let (k, hl, ridge) = (3usize, 40.0, 0.7);
        let mut rls = Rls::new(rls_cfg(k, 2, hl, ridge)).unwrap();
        let mut ew = EwRidge::new(EwRidgeCfg {
            n_features: k,
            n_targets: 2,
            fit_intercept: true,
            decay: Decay::Halflife(hl),
            ridge: vec![ridge],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: true,
            session_shrink: None,
            long_half_life: None,
            coef_prior: None,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: crate::TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap();

        let mut s = 99u64;
        let mut max_diff: f64 = 0.0;
        for i in 0..400 {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
            let y0 = 1.5 * x[0] - x[1] + 0.3 + 0.05 * lcg(&mut s);
            let y1 = 0.2 * x[2] + 0.01 * lcg(&mut s);
            let d = if i == 0 { 0.0 } else { 0.5 + lcg(&mut s).abs() };
            let w = weight(lcg(&mut s));
            let a = rls.step(&x, &[Some(y0), Some(y1)], d, w);
            let b = ew.step(&x, &[Some(y0), Some(y1)], d, w);
            assert_held_lazily(&rls, i);
            if i > 5 {
                for j in 0..2 {
                    assert!(a.pred[j].is_finite() && b.pred[j].is_finite());
                    max_diff = max_diff.max((a.pred[j] - b.pred[j]).abs());
                }
            }
        }
        if std::env::var_os("RHEON_PRINT_AGREEMENT").is_some() {
            eprintln!("rls against ewridge: {max_diff:e}");
        }
        max_diff
    }

    /// The prior `rls` holds after row `i` is off the one due by no more
    /// than the re-size rule lets it be (the module doc, *The prior's
    /// unit*).
    fn assert_held_lazily(rls: &Rls, i: usize) {
        let (m, sized) = rls.prior_unit();
        let t = rls.faded.unwrap_or(1.0);
        let rows = rls.w_target[0] / m;
        assert!(
            !crate::own_size::resize_due(rls.cfg.delta, t, m, sized, rows),
            "row {i}: the prior sized at {sized}, the mean weight {m}"
        );
    }

    /// The same agreement where the target is null on some rows
    /// (docs/PLAN.md task 81). RLS learns a row only when its target is
    /// there and decays on every row, which is EW-ridge under `target_gaps =
    /// "own_rows"`: its Gram skips the target's null rows and ages over them.
    /// Under `"pairwise"` the Gram is over every row, and the two part. To
    /// 1e-9 at a constant weight; at uneven weights within the lag of
    /// `rls`'s lazily sized prior (PLAN 788; 9.3e-4 measured, held to 2e-3).
    #[test]
    fn agrees_with_ewridge_on_a_stream_with_gaps() {
        for (uneven, bound) in [(false, 1e-9), (true, 2e-3)] {
            agrees_with_ewridge_on_a_stream_with_gaps_at(uneven, bound);
        }
    }

    fn agrees_with_ewridge_on_a_stream_with_gaps_at(uneven: bool, bound: f64) {
        let (k, hl, ridge) = (3usize, 40.0, 0.7);
        let mut rls = Rls::new(rls_cfg(k, 1, hl, ridge)).unwrap();
        let cfg = EwRidgeCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(hl),
            ridge: vec![ridge],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: true,
            session_shrink: None,
            long_half_life: None,
            coef_prior: None,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: crate::TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        };
        let mut own = EwRidge::new(cfg.clone()).unwrap();
        let mut pairwise = EwRidge::new(EwRidgeCfg {
            target_gaps: crate::TargetGaps::Pairwise,
            ..cfg
        })
        .unwrap();

        let mut s = 101u64;
        let (mut max_diff, mut apart, mut rows) = (0.0f64, 0.0f64, 0);
        for i in 0..400 {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
            let y = 1.5 * x[0] - x[1] + 0.3 + 0.05 * lcg(&mut s);
            // Missing on a schedule and where a feature is high.
            let y = (i % 4 != 2 && x[2] < 0.5).then_some(y);
            let d = if i == 0 { 0.0 } else { 0.5 + lcg(&mut s).abs() };
            let r = lcg(&mut s);
            let w = if uneven { 0.5 + r.abs() } else { 0.6 };
            let a = rls.step(&x, &[y], d, w);
            assert_held_lazily(&rls, i);
            let b = own.step(&x, &[y], d, w);
            let p = pairwise.step(&x, &[y], d, w);
            assert_eq!(a.pred[0].is_finite(), b.pred[0].is_finite(), "row {i}");
            assert_eq!(a.n_eff, b.n_eff, "row {i}: both count every row");
            if a.pred[0].is_finite() {
                rows += 1;
                max_diff = max_diff.max((a.pred[0] - b.pred[0]).abs());
                apart = apart.max((a.pred[0] - p.pred[0]).abs());
            }
        }
        assert!(rows > 350, "{rows} rows compared");
        if std::env::var_os("RHEON_PRINT_AGREEMENT").is_some() {
            eprintln!("rls against ewridge across gaps, uneven {uneven}: {max_diff:e}");
        }
        assert!(
            max_diff < bound,
            "uneven {uneven}: max pred difference {max_diff}"
        );
        assert!(
            apart > 1e-3,
            "a Gram over every row should not agree: {apart}"
        );
    }

    /// `agrees_with_ewridge_solved_every_row` with a `coef_prior` and
    /// `min_weight = 0` on both sides, compared from the first row. The
    /// review (2026-09-12, S10) read EW-ridge as predicting `x · prior` on
    /// row 0 while RLS waits for its first learned row; EW-ridge waits too
    /// -- it has no fit before its first solve, and gates each target on
    /// the target's own weight -- so the two agree on every row, and on
    /// which rows have a prediction. To 1e-9 at a constant weight; at uneven
    /// weights within the lag of `rls`'s lazily sized prior, whose re-size
    /// moves the prior's centre with it (PLAN 788; 2.5e-4 measured, held to
    /// 1e-3).
    #[test]
    fn agrees_with_ewridge_from_the_first_row_with_a_prior() {
        for (uneven, bound) in [(false, 1e-9), (true, 1e-3)] {
            agrees_with_ewridge_from_the_first_row_with_a_prior_at(uneven, bound);
        }
    }

    fn agrees_with_ewridge_from_the_first_row_with_a_prior_at(uneven: bool, bound: f64) {
        let (k, hl, ridge) = (3usize, 40.0, 0.7);
        let prior = vec![vec![0.3, 1.0, -0.5, 0.2]];
        let mut rc = rls_cfg(k, 1, hl, ridge);
        rc.coef_prior = Some(prior.clone());
        let mut rls = Rls::new(rc).unwrap();
        let mut ew = EwRidge::new(EwRidgeCfg {
            n_features: k,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(hl),
            ridge: vec![ridge],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: true,
            session_shrink: None,
            long_half_life: None,
            coef_prior: Some(prior),
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: crate::TargetGaps::OwnRows,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        })
        .unwrap();

        let mut s = 99u64;
        let (mut max_diff, mut first) = (0.0f64, None);
        for i in 0..200 {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
            let y = 1.5 * x[0] - x[1] + 0.3 + 0.05 * lcg(&mut s);
            let d = if i == 0 { 0.0 } else { 0.5 + lcg(&mut s).abs() };
            let r = lcg(&mut s);
            let w = if uneven { 0.5 + r.abs() } else { 0.6 };
            let a = rls.step(&x, &[Some(y)], d, w);
            let b = ew.step(&x, &[Some(y)], d, w);
            assert_held_lazily(&rls, i);
            assert_eq!(
                a.pred[0].is_finite(),
                b.pred[0].is_finite(),
                "row {i}: rls {}, ewridge {}",
                a.pred[0],
                b.pred[0]
            );
            if a.pred[0].is_finite() {
                if first.is_none() {
                    first = Some(i);
                }
                max_diff = max_diff.max((a.pred[0] - b.pred[0]).abs());
            }
        }
        assert_eq!(
            first,
            Some(1),
            "both predict from the row after the first learned one"
        );
        if std::env::var_os("RHEON_PRINT_AGREEMENT").is_some() {
            eprintln!("rls against ewridge with a prior, uneven {uneven}: {max_diff:e}");
        }
        assert!(
            max_diff < bound,
            "uneven {uneven}: max pred difference {max_diff}"
        );
    }

    #[test]
    fn recovers_static_beta() {
        let mut m = Rls::new(rls_cfg(2, 1, f64::INFINITY, 1e-6)).unwrap();
        let mut s = 21u64;
        for i in 0..300 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 2.0 * x[0] - 0.5 * x[1] + 1.0;
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let b = &m.coefficients()[0];
        assert!((b[0] - 1.0).abs() < 1e-6);
        assert!((b[1] - 2.0).abs() < 1e-6);
        assert!((b[2] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn null_target_is_predict_only() {
        let mut m = Rls::new(rls_cfg(1, 2, 100.0, 1.0)).unwrap();
        let mut s = 31u64;
        for i in 0..40 {
            let x = [lcg(&mut s)];
            m.step(
                &x,
                &[Some(x[0]), Some(-x[0])],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        let before = m.beta.clone();
        let (r_before, u_before, w_before) = (m.r.clone(), m.u.clone(), m.w_sum);
        let lam = 0.5f64.powf(1.0 / 100.0);
        let st = m.step(&[0.5], &[Some(1.0), None], 1.0, 1.0);
        assert!(st.pred.iter().all(|p| p.is_finite()));
        assert_eq!(
            m.beta, before,
            "a null target must not update any coefficient"
        );
        // RLS shares one information factor across targets, so it cannot
        // update some and not others -- but the row is not ignored: the weight
        // advances and the forgetting factor still rescales R and u.
        assert!((m.w_sum - (w_before * lam + 1.0)).abs() < 1e-12);
        let root = lam.sqrt();
        for (a, b) in m.r.iter().zip(&r_before) {
            assert!(
                (a - b * root).abs() < 1e-9 * (1.0 + b.abs()),
                "R must still be rescaled by the decay"
            );
        }
        for (a, b) in m.u.iter().flatten().zip(u_before.iter().flatten()) {
            assert!(
                (a - b * root).abs() < 1e-9 * (1.0 + b.abs()),
                "u must still be rescaled by the decay"
            );
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut m1 = Rls::new(rls_cfg(2, 1, 50.0, 0.5)).unwrap();
        let mut s = 41u64;
        let rows: Vec<([f64; 2], f64)> = (0..80)
            .map(|_| {
                let x = [lcg(&mut s), lcg(&mut s)];
                (x, x[0] - x[1])
            })
            .collect();
        for (i, (x, y)) in rows[..40].iter().enumerate() {
            m1.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let bytes = rmp_serde::to_vec(&m1.state()).unwrap();
        let mut m2 = Rls::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        for (x, y) in &rows[40..] {
            assert_eq!(
                m1.step(x, &[Some(*y)], 1.0, 1.0).pred,
                m2.step(x, &[Some(*y)], 1.0, 1.0).pred
            );
        }
    }

    /// Task 158: the same rows at a power of two of the scale, with the
    /// prior moved with them, are the same fit -- `A` and every `b_j` scale
    /// by its square, so `beta = A^-1 b` does not move. `pre`, a clock
    /// step, feeds the scaled model two zero-weight rows of it first, which
    /// decay its prior to the scale's square of the twin's.
    fn assert_scale_free(cfg: RlsCfg, twin: RlsCfg, scale: f64, pre: Option<f64>) {
        let mut scaled = Rls::new(cfg).unwrap();
        let mut unit = Rls::new(twin).unwrap();
        if let Some(d) = pre {
            for _ in 0..2 {
                scaled.step(&[0.0, 0.0], &[Some(0.0)], d, 0.0);
            }
        }
        let mut s = 5u64;
        for _ in 0..30 {
            let u = [lcg(&mut s), lcg(&mut s)];
            let v = 2.0 * u[0] - u[1] + 0.1 * lcg(&mut s);
            scaled.step(&[scale * u[0], scale * u[1]], &[Some(scale * v)], 0.0, 1.0);
            unit.step(&u, &[Some(v)], 0.0, 1.0);
        }
        let (a, b) = (&scaled.coefficients()[0], &unit.coefficients()[0]);
        assert!((b[0] - 2.0).abs() < 0.2, "the fixture is a fit: {b:?}");
        for i in 0..2 {
            assert!(
                (a[i] - b[i]).abs() <= 1e-12 * b[i].abs(),
                "at {scale:e}, slot {i}: {} against {}",
                a[i],
                b[i]
            );
        }
    }

    fn origin_cfg(hl: f64, ridge: f64) -> RlsCfg {
        RlsCfg {
            fit_intercept: false,
            ..rls_cfg(2, 1, hl, ridge)
        }
    }

    /// A rotation whose squares overflow is taken by `hypot`, which scales
    /// internally. Rows at `2^700`, past the input bound, put the squares
    /// there, the fit then the one the same rows give at scale 1; they are
    /// refused now (task 183), and a usable row's squares, at most `1e300`,
    /// overflow only beside a factor already near the top of the range. So
    /// the factor is scaled: `R` and every `u` times `2^700`, which leaves
    /// the fit where it was, and a usable row is rotated into it. Beside that
    /// factor the row weighs `2^-1400` of what it would at scale 1, so the
    /// fit does not move. The plain root of the overflowed squares made the
    /// diagonal infinite, and the fit followed it.
    #[test]
    fn a_row_whose_squares_overflow_is_rotated_in_by_hypot() {
        let mut m = Rls::new(origin_cfg(f64::INFINITY, 1.0)).unwrap();
        let mut s = 5u64;
        for _ in 0..30 {
            let u = [lcg(&mut s), lcg(&mut s)];
            let v = 2.0 * u[0] - u[1] + 0.1 * lcg(&mut s);
            m.step(&u, &[Some(v)], 0.0, 1.0);
        }
        let before = m.coefficients()[0].clone();
        assert!(
            (before[0] - 2.0).abs() < 0.2,
            "the fixture is a fit: {before:?}"
        );
        let scale = 2f64.powi(700);
        m.r.iter_mut().for_each(|v| *v *= scale);
        m.u.iter_mut().flatten().for_each(|v| *v *= scale);
        m.solve();
        assert!((m.r[0] * m.r[0]).is_infinite(), "the squares overflow");
        m.step(&[0.5, -0.25], &[Some(1.3)], 0.0, 1.0);
        let after = &m.coefficients()[0];
        for i in 0..2 {
            assert!(
                (after[i] - before[i]).abs() <= 1e-12 * before[i].abs(),
                "slot {i}: {} against {}",
                after[i],
                before[i]
            );
        }
    }

    /// A row whose squares underflow to 0 (`2^-560`) is rotated in by `hypot`
    /// too, where `0/0` would have poisoned the factor. Two zero-weight rows
    /// of 560 half-lives first take the prior's factor to `2^-560` with the
    /// rows, so the scaled system is the unit one times `2^-1120`.
    #[test]
    fn a_row_whose_squares_underflow_is_rotated_in_by_hypot() {
        let scale = 2f64.powi(-560);
        assert_eq!(scale * scale, 0.0, "the squares underflow");
        assert_scale_free(
            origin_cfg(1.0, 1.0),
            origin_cfg(f64::INFINITY, 1.0),
            scale,
            Some(560.0),
        );
    }

    /// A row whose squares are subnormal (`2^-530`: not 0, but below
    /// `f64::MIN_POSITIVE`) has lost most of their bits, so it is rotated in
    /// by `hypot` too. The plain root was taken there, since it is positive
    /// and finite, and the slope came out 1.4e-5 off (docs/PLAN.md task 158).
    #[test]
    fn a_row_whose_squares_are_subnormal_is_rotated_in_by_hypot() {
        let scale = 2f64.powi(-530);
        let square = scale * scale;
        assert!(
            square > 0.0 && square < f64::MIN_POSITIVE,
            "the squares are subnormal"
        );
        assert_scale_free(
            origin_cfg(1.0, 1.0),
            origin_cfg(f64::INFINITY, 1.0),
            scale,
            Some(530.0),
        );
    }

    /// A rotation whose `hypot` itself overflows (two entries at `1.5e308`)
    /// cannot be represented, and was not taken in that direction: two rows
    /// on `y = x` gave the line's slope, 1. Rows at `1.5e308` are past the
    /// input bound, and refused now as a row of weight 0 (task 183), so
    /// neither moves the fit off the prior's. The guard stays, though no
    /// usable row reaches it: a usable row's entry is at most `1e150`, and
    /// beside a diagonal of at most `√f64::MAX` its `hypot` is finite.
    #[test]
    fn a_rotation_that_overflows_is_not_taken() {
        let mut m = Rls::new(RlsCfg {
            n_features: 1,
            ..origin_cfg(f64::INFINITY, 1.0)
        })
        .unwrap();
        let x = 1.5e308f64;
        assert!(x.hypot(x).is_infinite(), "the second rotation overflows");
        let prior = m.clone();
        for _ in 0..2 {
            let out = m.step(&[x], &[Some(x)], 0.0, 1.0);
            assert!(out.pred[0].is_nan(), "{out:?}");
        }
        assert_eq!(m.coefficients(), prior.coefficients(), "the prior's fit");
        assert_eq!(m.w_sum, prior.w_sum, "and no weight");
    }

    /// Task 158: each per-target vector is held to the cfg's count and to
    /// its width on load, the count and the width each on its own.
    #[test]
    fn a_state_whose_target_vectors_are_the_wrong_shape_is_refused() {
        let m = Rls::new(rls_cfg(2, 1, 100.0, 1.0)).unwrap();
        type Spoil = (&'static str, fn(&mut Rls));
        let cases: [Spoil; 4] = [
            ("one u too many", |m| m.u.push(vec![0.0; 3])),
            ("a short u", |m| m.u[0].truncate(2)),
            ("one beta too many", |m| m.beta.push(vec![0.0; 3])),
            ("a short beta", |m| m.beta[0].truncate(2)),
        ];
        for (what, spoil) in cases {
            let mut bad = m.clone();
            spoil(&mut bad);
            let s = State::new(ModelState::Rls(Box::new(bad)));
            match Rls::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{what}: {e}"),
                other => panic!("{what}: {other:?}"),
            }
        }
        assert!(Rls::restore(&m.state()).is_ok());
    }

    // ---- readiness (docs/PLAN.md task 116) ----

    /// The information matrix `A = Σ λ^(t−i) w_i z_i z_i' + delta λ^t I` and
    /// `s₁ = Σ λ^(t−i) w_i`, `s₂ = Σ λ^(2(t−i)) w_i²` over the rows the fit
    /// learned, written from the module doc: rows one clock unit apart at a
    /// literal `λ` (so every power is exact), a zero-weight row and a null
    /// target among them, which learn nothing and age everything.
    fn by_definition(
        rows: &[(Vec<f64>, Option<f64>, f64)],
        lam: f64,
        delta: f64,
    ) -> (Vec<f64>, f64, f64) {
        let k = rows[0].0.len() + 1;
        let mut a = vec![0.0; k * k];
        let (mut s1, mut s2, mut prior) = (0.0, 0.0, delta);
        for (i, (x, y, w)) in rows.iter().enumerate() {
            let l = if i == 0 { 1.0 } else { lam };
            a.iter_mut().for_each(|v| *v *= l);
            prior *= l;
            s1 *= l;
            s2 *= l * l;
            if y.is_some() && *w > 0.0 {
                let z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
                for r in 0..k {
                    for c in 0..k {
                        a[r * k + c] += w * z[r] * z[c];
                    }
                }
                s1 += w;
                s2 += w * w;
            }
        }
        for r in 0..k {
            a[r * k + r] += prior;
        }
        (a, s1, s2)
    }

    /// The rounding [`by_definition`] leaves in `A`, `s₁` and `s₂`, read
    /// off its run (docs/PLAN.md task 274): each decay one rounding of the
    /// partial sum (two for `s₂`, `λ²` rounded first), each term two of its
    /// products and the addition one of the sum it makes (Higham §3.3).
    fn definition_errors(
        rows: &[(Vec<f64>, Option<f64>, f64)],
        lam: f64,
        delta: f64,
    ) -> (Vec<f64>, f64, f64) {
        use crate::oracle::U;
        let k = rows[0].0.len() + 1;
        let (mut a, mut e) = (vec![0.0; k * k], vec![0.0; k * k]);
        let (mut s1, mut s2, mut prior) = (0.0f64, 0.0f64, delta);
        let (mut e1, mut e2, mut ep) = (0.0, 0.0, 0.0);
        for (i, (x, y, w)) in rows.iter().enumerate() {
            let l = if i == 0 { 1.0 } else { lam };
            for (v, ev) in a.iter_mut().zip(e.iter_mut()) {
                *v *= l;
                *ev = l * *ev + U * v.abs();
            }
            prior *= l;
            ep = l * ep + U * prior;
            s1 *= l;
            e1 = l * e1 + U * s1;
            s2 *= l * l;
            e2 = l * l * e2 + 2.0 * U * s2;
            if y.is_some() && *w > 0.0 {
                let z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
                for r in 0..k {
                    for c in 0..k {
                        let t = w * z[r] * z[c];
                        a[r * k + c] += t;
                        e[r * k + c] += 2.0 * U * t.abs() + U * a[r * k + c].abs();
                    }
                }
                s1 += w;
                e1 += U * s1;
                s2 += w * w;
                e2 += U * w * w + U * s2;
            }
        }
        for r in 0..k {
            e[r * k + r] += ep + U * (a[r * k + r] + prior).abs();
        }
        (e, e1, e2)
    }

    /// The rounding [`Rls`]' square-root information form leaves in `A =
    /// RᵀR`, `s₁` and `s₂`, carried along its run (docs/PLAN.md task 274):
    ///
    /// - the decay `R ← fl(√λ)·R` is `λ(1 + 2δ)` on `A` with `|δ| ≤ u` the
    ///   same on every row: a row learned `n` decays ago is weighed within
    ///   `2nu` of its weight, as the prior is, which moves `z'A⁻¹z` by
    ///   `Σ θᵣωᵣ(x'zᵣ)²`, `x = A⁻¹z` -- no rounding of `A`'s entries one by
    ///   one; the product's own rounding of each entry of `R` is `2u√(aᵢᵢaⱼⱼ)`
    ///   of `A` (Cauchy–Schwarz on `RᵀR`);
    /// - a row's `k` Givens rotations are backward stable, `‖Δsⱼ‖ ≤
    ///   γ_{6k}‖sⱼ‖` on each column of the stacked `[√λR; √w zᵀ]` (Higham,
    ///   Lemma 19.8, and Lemma 19.7's constants), so `|ΔA| ≤ 2γ_{6k}·
    ///   √(aᵢᵢaⱼⱼ)` of the new `A`, and `√w`'s rounding and `z`'s scaling by
    ///   it `2u` more of each term; each error then decays with `A`;
    /// - `s₁` and `s₂` as the definition's.
    struct Track {
        k: usize,
        intercept: bool,
        a: Vec<f64>,
        e: Vec<f64>,
        /// The rows learned: `z`, the weight now, and its decays since.
        rows: Vec<(Vec<f64>, f64, u32)>,
        prior: (f64, u32),
        s1: (f64, f64),
        s2: (f64, f64),
    }

    impl Track {
        fn new(k: usize, intercept: bool, delta: f64) -> Self {
            use crate::oracle::U;
            let mut a = vec![0.0; k * k];
            let mut e = vec![0.0; k * k];
            for i in 0..k {
                a[i * k + i] = delta;
                // `R₀ = √δ I`, its root one rounding.
                e[i * k + i] = 2.0 * U * delta;
            }
            Self {
                k,
                intercept,
                a,
                e,
                rows: Vec::new(),
                prior: (delta, 0),
                s1: (0.0, 0.0),
                s2: (0.0, 0.0),
            }
        }

        fn dd(&self) -> Vec<f64> {
            let k = self.k;
            (0..k * k)
                .map(|ij| (self.a[(ij / k) * (k + 1)] * self.a[(ij % k) * (k + 1)]).sqrt())
                .collect()
        }

        fn update(&mut self, x: &[f64], learns: bool, w: f64, lam: f64) {
            use crate::oracle::{U, gamma};
            let k = self.k;
            if lam != 1.0 {
                self.a.iter_mut().for_each(|v| *v *= lam);
                let dd = self.dd();
                for (e, d) in self.e.iter_mut().zip(dd) {
                    *e = lam * *e + 2.0 * U * d;
                }
                for r in self.rows.iter_mut() {
                    r.1 *= lam;
                    r.2 += 1;
                }
                self.prior.0 *= lam;
                self.prior.1 += 1;
            }
            let (s1, e1) = self.s1;
            let n1 = lam * s1 + if learns { w } else { 0.0 };
            self.s1 = (n1, lam * e1 + U * (lam * s1 + n1));
            let (s2, e2) = self.s2;
            let n2 = lam * lam * s2 + if learns { w * w } else { 0.0 };
            self.s2 = (
                n2,
                lam * lam * e2 + U * (2.0 * lam * lam * s2 + n2) + U * w * w,
            );
            if learns {
                let z: Vec<f64> = (self.intercept.then_some(1.0))
                    .into_iter()
                    .chain(x.iter().copied())
                    .collect();
                for r in 0..k {
                    for c in 0..k {
                        self.a[r * k + c] += w * z[r] * z[c];
                    }
                }
                let dd = self.dd();
                for (ij, (e, d)) in self.e.iter_mut().zip(dd).enumerate() {
                    let t = (w * z[ij / k] * z[ij % k]).abs();
                    *e += 2.0 * gamma(6 * k) * d + 2.0 * U * t;
                }
                self.rows.push((z, w, 0));
            }
        }

        /// How far the model's `vᵀA⁻¹v`-shaped readings move with its `A`:
        /// `|x|ᵀΔA|x|` for the entries' errors and `Σ θᵣωᵣ(x'zᵣ)²` for the
        /// rows' weights, `x = A⁻¹v`.
        fn moved(&self, x: &[f64]) -> f64 {
            use crate::oracle::{U, abs_form};
            let structured: f64 = self
                .rows
                .iter()
                .map(|(z, w, n)| {
                    let p: f64 = z.iter().zip(x).map(|(a, b)| a * b).sum();
                    2.0 * f64::from(*n) * U * w * p * p
                })
                .sum::<f64>()
                + 2.0
                    * f64::from(self.prior.1)
                    * U
                    * self.prior.0
                    * x.iter().map(|v| v * v).sum::<f64>();
            abs_form(x, &self.e, x) + structured
        }
    }

    /// The model's `‖R⁻ᵀv‖²`: its substitution's backward error, `2γ_k·
    /// √(aᵢᵢaⱼⱼ)` of `A = RᵀR` (Higham, Theorem 8.5, and Cauchy–Schwarz),
    /// through `|x|ᵀ·|ΔA|·|x|` (`x = A⁻¹v`), and its sum of squares, `γ_k q`.
    fn solve_err(a: &[f64], x: &[f64], q: f64) -> f64 {
        use crate::oracle::gamma;
        let k = x.len();
        let dd: Vec<f64> = (0..k * k)
            .map(|ij| 2.0 * gamma(k) * (a[(ij / k) * (k + 1)] * a[(ij % k) * (k + 1)]).sqrt())
            .collect();
        crate::oracle::abs_form(x, &dd, x) + gamma(k) * q
    }

    fn readiness_rows(n: usize) -> Vec<(Vec<f64>, Option<f64>, f64)> {
        let mut s = 41u64;
        (0..n)
            .map(|i| {
                let x = vec![2.0 * lcg(&mut s), lcg(&mut s) - 0.5];
                let y = (i % 9 != 4).then(|| 1.0 + x[0] - 3.0 * x[1] + 0.3 * lcg(&mut s));
                let w = if i % 7 == 2 {
                    0.0
                } else {
                    0.5 + lcg(&mut s).abs()
                };
                (x, y, w)
            })
            .collect()
    }

    /// The row field is `sqrt(1 + z' A⁻¹ z · s₂ / s₁)` and the gate
    /// `sqrt(1 + k_total s₂ / s₁²)`, each read before the row, against `A`,
    /// `s₁` and `s₂` from their definition and `A⁻¹` from `crate::oracle`'s
    /// LU; after the row, the coefficient variances over the noise are
    /// `(s₂ / s₁) diag(A⁻¹)` (the module doc).
    #[test]
    fn the_readiness_statistics_are_the_definitions() {
        for delta in [1e-6, 5.0] {
            let mut c = rls_cfg(2, 1, 1.0, delta);
            c.decay = Decay::Lam(0.97);
            let mut m = Rls::new(c).unwrap();
            let rows = readiness_rows(200);
            let mut out = Vec::new();
            // Task 274: each reading within both sides' rounding, where it
            // was `1e-10` relative: `A`'s ([`Track`], [`definition_errors`])
            // through `|x|ᵀΔA|x|`, `x = A⁻¹v`, the model's triangular solve
            // against `R` (`2γ_k√(aᵢᵢaⱼⱼ)` of `A`, and its sum of squares'
            // `γ_k`), the oracle's own, and the ratio `s₂/s₁`'s.
            // Measured on aarch64 (macOS): at most 0.093 (the row field) and 0.025 (the
            // variances) of the bound.
            use crate::oracle::U;
            let mut tr = Track::new(3, true, delta);
            for (i, (x, y, w)) in rows.iter().enumerate() {
                let d = if i == 0 { 0.0 } else { 1.0 };
                if i > 0 {
                    // The prior is `δ T` rows of the mean weight the factor
                    // was sized at (PLAN 788).
                    let p = delta * m.prior_unit().1;
                    let (a, s1, s2) = by_definition(&rows[..i], 0.97, p);
                    let (ea, e1, e2) = definition_errors(&rows[..i], 0.97, p);
                    let z = [1.0, x[0], x[1]];
                    let q = crate::oracle::quad_form(&a, &z);
                    let want = (1.0 + q * s2 / s1).sqrt();
                    assert!(m.row_error_inflation_into(x, d, &mut out));
                    let xs = crate::oracle::solve(&a, &z);
                    let dq = tr.moved(&xs)
                        + crate::oracle::abs_form(&xs, &ea, &xs)
                        + solve_err(&a, &xs, q)
                        + crate::oracle::quad_form_error(&a, &z);
                    let r = s2 / s1;
                    let dr =
                        r * (tr.s1.1 / tr.s1.0 + tr.s2.1 / tr.s2.0 + e1 / s1 + e2 / s2 + 2.0 * U);
                    let bound = (dq * r + q * dr) / (2.0 * want) + 6.0 * U * want;
                    crate::oracle::assert_within(
                        out[0],
                        want,
                        bound,
                        format_args!("row field at row {i}"),
                    );
                    let gate = (1.0 + 3.0 * s2 / (s1 * s1)).sqrt();
                    assert!(m.error_inflation_into(&mut out));
                    assert!((out[0] - gate).abs() <= 1e-12 * gate, "row {i}");
                }
                m.step(x, &[*y], d, *w);
                let lam = if i == 0 { 1.0 } else { 0.97 };
                tr.update(x, y.is_some() && *w > 0.0, *w, lam);
                let p = delta * m.prior_unit().1;
                let (a, s1, s2) = by_definition(&rows[..=i], 0.97, p);
                let (ea, e1, e2) = definition_errors(&rows[..=i], 0.97, p);
                let inv = crate::oracle::inverse(&a);
                let own = crate::oracle::inverse_error(&a);
                let Some(crate::CoefVariance::PerNoise(v)) = m.coef_variance() else {
                    panic!("rls's variances are over the noise");
                };
                let r = s2 / s1;
                let dr = r * (tr.s1.1 / tr.s1.0 + tr.s2.1 / tr.s2.0 + e1 / s1 + e2 / s2 + 2.0 * U);
                for (j, got) in v[0].iter().enumerate() {
                    let q = inv[j * 3 + j];
                    let want = r * q;
                    let cj: Vec<f64> = (0..3).map(|m| inv[m * 3 + j]).collect();
                    let dq = tr.moved(&cj)
                        + crate::oracle::abs_form(&cj, &ea, &cj)
                        + solve_err(&a, &cj, q)
                        + own[j * 3 + j];
                    let bound = dq * r + q * dr + 2.0 * U * want;
                    crate::oracle::assert_within(
                        *got,
                        want,
                        bound,
                        format_args!("variance {j} at row {i}"),
                    );
                }
            }
        }
    }

    /// Before the fit has learned a row there is no Kish size: the ratio is
    /// infinite, and nothing is estimated. A zero-weight first row learns
    /// nothing (hard rule 9).
    #[test]
    fn before_a_learned_row_the_statistics_are_infinite() {
        let mut m = Rls::new(rls_cfg(2, 1, 50.0, 1.0)).unwrap();
        let mut out = Vec::new();
        assert!(m.error_inflation_into(&mut out) && out[0].is_infinite());
        assert!(m.row_error_inflation_into(&[1.0, 2.0], 0.0, &mut out) && out[0].is_infinite());
        assert_eq!(m.coef_variance(), None);
        m.step(&[1.0, 2.0], &[Some(3.0)], 0.0, 0.0);
        assert!(m.error_inflation_into(&mut out) && out[0].is_infinite());
        m.step(&[1.0, 2.0], &[Some(3.0)], 1.0, 1.0);
        assert!(m.error_inflation_into(&mut out) && out[0].is_finite());
    }

    /// `‖R⁻ᵀ z‖²` is infinite where `z` leans on a direction whose pivot is
    /// 0, and only there (the module doc; docs/PLAN.md task 220). A feature
    /// held at exactly 0 excites nothing: its column of `R` stays 0 above
    /// the diagonal, and its pivot, the prior alone, halves each row at `λ =
    /// 1/4` until it underflows to 0. Before and after, the other
    /// coefficients' variances and a row with the feature at 0 read what a
    /// fit without the feature reads on the same rows, to the bit, its
    /// factor being that fit's; once the pivot is 0, the feature's own
    /// variance and a row with the feature at 1 read infinite.
    #[test]
    fn a_direction_no_row_excites_is_infinite_only_where_a_row_leans_on_it() {
        let make = |k: usize| {
            let mut c = rls_cfg(k, 1, 1.0, 1.0);
            c.decay = Decay::Lam(0.25);
            Rls::new(c).unwrap()
        };
        let (mut m, mut without) = (make(2), make(1));
        let variances = |m: &Rls| match m.coef_variance() {
            Some(crate::CoefVariance::PerNoise(v)) => v[0].clone(),
            other => panic!("{other:?}"),
        };
        let (mut s, mut out, mut alone) = (53u64, Vec::new(), Vec::new());
        let mut rows = 0;
        loop {
            let x = lcg(&mut s);
            let y = Some(1.0 + 2.0 * x + 0.1 * lcg(&mut s));
            m.step(&[x, 0.0], &[y], 1.0, 1.0);
            without.step(&[x], &[y], 1.0, 1.0);
            rows += 1;
            let (v, w) = (variances(&m), variances(&without));
            assert_eq!(v[..2], w[..], "row {rows}");
            m.row_error_inflation_into(&[0.3, 0.0], 1.0, &mut out);
            without.row_error_inflation_into(&[0.3], 1.0, &mut alone);
            assert_eq!(out, alone, "row {rows}");
            if m.r[base(3, 2) + 2] == 0.0 {
                assert!(v[2].is_infinite(), "{v:?}");
                break;
            }
            assert!(rows < 1100, "row {rows}: {v:?}");
        }
        assert!(rows > 1000, "the pivot underflowed after {rows} rows");
        m.row_error_inflation_into(&[0.3, 1.0], 1.0, &mut out);
        assert!(out[0].is_infinite(), "{out:?}");
    }

    /// Kish's size is `s₁² / s₂`, and there is none without a learned
    /// weight and a squared-weight sum both above 0 (the module doc;
    /// docs/PLAN.md task 220). `s₂` decays by `λ²` where `s₁` decays by
    /// `λ`, and its power of two takes the decay where `λ²` would take it
    /// below the doubles (`crate::sqsum`), so across a gap of zero-weight
    /// rows Kish's size holds while `s₁` is above 0: at `λ = 1/4` it used to
    /// fade to 0 after some 270 rows, with `s₁` near `2^-540` (review
    /// 2026-11-23, COV-4). Once `s₁` is 0 the fit reads as one that has
    /// learned nothing, as `ewridge`'s and `lasso`'s do where their `Σ w²`
    /// is 0 -- infinite, and no variance -- not as one of infinitely many
    /// rows, ready, and of variance 0. A state whose learned weight is 0
    /// has none either, whatever its squared-weight sum holds.
    #[test]
    fn a_squared_weight_sum_faded_to_0_reads_no_kish_size() {
        let mut c = rls_cfg(1, 1, 1.0, 1.0);
        c.decay = Decay::Lam(0.25);
        let mut m = Rls::new(c).unwrap();
        let mut s = 59u64;
        for _ in 0..20 {
            let x = lcg(&mut s);
            m.step(&[x], &[Some(0.5 - x + 0.1 * lcg(&mut s))], 1.0, 1.0);
        }
        let mut out = Vec::new();
        assert!(m.error_inflation_into(&mut out) && out[0].is_finite());
        let kish = |m: &Rls| {
            let s1 = m.w_target[0];
            crate::sqsum::count(s1, m.s2, m.s2_scale)
        };
        let before = kish(&m).unwrap();
        // Past the line a step stops at, as a state of an earlier version
        // can be: from there it fades to 0.
        m.w_target[0] *= 0.25f64.powi(5);
        m.s2 *= 0.0625f64.powi(5);
        let mut gap = 5;
        while m.w_target[0] >= f64::MIN_POSITIVE {
            let n = kish(&m).unwrap();
            assert!(
                (n - before).abs() <= 1e-12 * before,
                "row {gap}: {n} against {before}"
            );
            m.step(&[0.2], &[Some(0.3)], 1.0, 0.0);
            gap += 1;
        }
        assert!((505..520).contains(&gap), "{gap}");
        // A subnormal `s₁` has lost its last bits: it counts as none.
        assert_eq!(kish(&m), Some(0.0));
        while m.w_target[0] > 0.0 {
            m.step(&[0.2], &[Some(0.3)], 1.0, 0.0);
        }
        assert!(
            m.error_inflation_into(&mut out) && out[0].is_infinite(),
            "{out:?}"
        );
        assert!(m.row_error_inflation_into(&[0.2], 1.0, &mut out) && out[0].is_infinite());
        assert_eq!(m.coef_variance(), None);
        let mut none = m.clone();
        (none.w_target[0], none.s2) = (0.0, 1.0);
        assert!(
            none.error_inflation_into(&mut out) && out[0].is_infinite(),
            "{out:?}"
        );
        assert!(none.row_error_inflation_into(&[0.2], 1.0, &mut out) && out[0].is_infinite());
        assert_eq!(none.coef_variance(), None);
    }

    /// The squared-weight sum a state carries is a finite number of at
    /// least 0, each break refused alone (docs/PLAN.md task 220): a NaN, a
    /// number below 0 and an infinity. 0 itself loads.
    #[test]
    fn a_squared_weight_sum_below_0_or_not_finite_is_refused() {
        let m = Rls::new(rls_cfg(1, 1, 50.0, 1.0)).unwrap();
        for bad in [f64::NAN, -1.0, f64::NEG_INFINITY, f64::INFINITY] {
            let mut spoiled = m.clone();
            spoiled.s2 = bad;
            let s = State::new(ModelState::Rls(Box::new(spoiled)));
            match Rls::restore(&s) {
                Err(StateError::Invalid(e)) => {
                    assert!(e.contains("sum of squared row weights"), "{bad}: {e}");
                }
                other => panic!("{bad}: {other:?}"),
            }
        }
        assert!(Rls::restore(&m.state()).is_ok());
    }

    /// Task 252: without an intercept the row field is `sqrt(1 + x' A⁻¹ x ·
    /// s₂ / s₁)` over the features alone, `A` from its definition with no
    /// intercept column and its quadratic form from `crate::oracle`'s LU.
    #[test]
    fn without_an_intercept_the_row_field_reads_the_features_alone() {
        let (lam, delta) = (0.97, 0.5);
        let mut c = rls_cfg(2, 1, 1.0, delta);
        c.decay = Decay::Lam(lam);
        c.fit_intercept = false;
        let mut m = Rls::new(c).unwrap();
        let rows = readiness_rows(60);
        let k = 2;
        let mut a = vec![0.0; k * k];
        let (mut s1, mut s2, mut prior) = (0.0, 0.0, delta);
        // Task 274: within both sides' rounding, where it was `1e-10`
        // relative, as `the_readiness_statistics_are_the_definitions` holds
        // it: the model's `A` carried along its run ([`Track`]), these sums'
        // read off theirs, each decay and term as [`definition_errors`]
        // counts them.
        // Measured on aarch64 (macOS): at most 0.090 of the bound.
        use crate::oracle::U;
        let mut tr = Track::new(k, false, delta);
        let mut ea = vec![0.0; k * k];
        let (mut e1, mut e2, mut ep) = (0.0, 0.0, 0.0);
        let mut out = Vec::new();
        for (i, (x, y, w)) in rows.iter().enumerate() {
            let d = if i == 0 { 0.0 } else { 1.0 };
            if s1 > 0.0 {
                let mut ap = a.clone();
                let mut eap = ea.clone();
                // The prior is `δ T` rows of the mean weight the factor was
                // sized at (PLAN 788).
                let unit = m.prior_unit().1;
                for r in 0..k {
                    ap[r * k + r] += prior * unit;
                    eap[r * k + r] += ep * unit + U * ap[r * k + r].abs();
                }
                // Read before the row, against the rows before it (the
                // row's own decay scales `A` and `s₂ / s₁` alike, and
                // cancels).
                let q = crate::oracle::quad_form(&ap, x);
                let want = (1.0 + q * s2 / s1).sqrt();
                assert!(m.row_error_inflation_into(x, d, &mut out));
                let xs = crate::oracle::solve(&ap, x);
                let dq = tr.moved(&xs)
                    + crate::oracle::abs_form(&xs, &eap, &xs)
                    + solve_err(&ap, &xs, q)
                    + crate::oracle::quad_form_error(&ap, x);
                let r = s2 / s1;
                let dr = r * (tr.s1.1 / tr.s1.0 + tr.s2.1 / tr.s2.0 + e1 / s1 + e2 / s2 + 2.0 * U);
                let bound = (dq * r + q * dr) / (2.0 * want) + 6.0 * U * want;
                crate::oracle::assert_within(
                    out[0],
                    want,
                    bound,
                    format_args!("row field at row {i}"),
                );
            }
            m.step(x, &[*y], d, *w);
            let l = if i == 0 { 1.0 } else { lam };
            tr.update(x, y.is_some() && *w > 0.0, *w, l);
            for (v, ev) in a.iter_mut().zip(ea.iter_mut()) {
                *v *= l;
                *ev = l * *ev + U * v.abs();
            }
            prior *= l;
            ep = l * ep + U * prior;
            s1 *= l;
            e1 = l * e1 + U * s1;
            s2 *= l * l;
            e2 = l * l * e2 + 2.0 * U * s2;
            if y.is_some() && *w > 0.0 {
                for r in 0..k {
                    for cc in 0..k {
                        let t = w * x[r] * x[cc];
                        a[r * k + cc] += t;
                        ea[r * k + cc] += 2.0 * U * t.abs() + U * a[r * k + cc].abs();
                    }
                }
                s1 += w;
                e1 += U * s1;
                s2 += w * w;
                e2 += U * w * w + U * s2;
            }
        }
        assert!(s1 > 0.0, "the fit learned");
    }

    /// STATE-3: impossible pivots, non-finite factor/fit entries, and bad
    /// weights in an `rls` state are refused on load. Under decay, a pivot
    /// that genuinely underflowed to 0.0 on an unexcited direction still
    /// round-trips; under no decay, a zero pivot is impossible and refused.
    #[test]
    fn state_3_bad_pivots_and_weights_are_refused_on_load() {
        // No decay: diagonal pivots start at sqrt(delta) > 0 and only grow.
        let mut no_decay = Rls::new(rls_cfg(2, 1, f64::INFINITY, 1.0)).unwrap();
        let mut rng = 42u64;
        for _ in 0..5 {
            let x = [lcg(&mut rng), lcg(&mut rng)];
            no_decay.step(&x, &[Some(x[0] - x[1])], 1.0, 1.0);
        }
        assert!(Rls::restore(&no_decay.state()).is_ok());
        let k = no_decay.cfg.k_total();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut damaged = no_decay.clone();
            damaged.r[base(k, 1) + 1] = bad;
            match Rls::restore(&damaged.state()) {
                Err(StateError::Invalid(e)) => {
                    assert!(e.contains("damaged"), "no-decay pivot {bad}: {e}");
                }
                other => panic!("no-decay pivot = {bad}: {other:?}"),
            }
        }

        // With decay: an unexcited feature genuinely reaches pivot 0.0 and
        // must still round-trip; negative/NaN/infinite pivots are refused.
        let mut c = rls_cfg(2, 1, 1.0, 1.0);
        c.decay = Decay::Lam(0.25);
        let mut decaying = Rls::new(c).unwrap();
        let mut i = 0u64;
        while decaying.r[base(k, 2) + 2] > 0.0 {
            let x0 = (i % 5) as f64 - 2.0;
            decaying.step(&[x0, 0.0], &[Some(1.0 + x0)], 1.0, 1.0);
            i += 1;
            // An unexcited pivot halves every row: 0 within about 1,100.
            assert!(i < 10_000, "the unexcited pivot never reached 0");
        }
        assert_eq!(decaying.r[base(k, 2) + 2], 0.0);
        assert!(Rls::restore(&decaying.state()).is_ok());
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let mut damaged = decaying.clone();
            damaged.r[base(k, 2) + 2] = bad;
            assert!(
                Rls::restore(&damaged.state()).is_err(),
                "decay pivot = {bad}"
            );
        }

        // Non-finite off-diagonal / u / beta and negative/non-finite weights.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            type Edit = (&'static str, fn(&mut Rls, f64));
            let edits: [Edit; 3] = [
                ("off-diag r", |r, v| r.r[base(r.cfg.k_total(), 0) + 1] = v),
                ("u", |r, v| r.u[0][0] = v),
                ("beta", |r, v| r.beta[0][0] = v),
            ];
            for (name, edit) in edits {
                let mut damaged = no_decay.clone();
                edit(&mut damaged, bad);
                assert!(Rls::restore(&damaged.state()).is_err(), "{name} = {bad}");
            }
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            for (name, edit) in [
                ("w_sum", (|r: &mut Rls, v| r.w_sum = v) as fn(&mut Rls, f64)),
                ("w_target", |r: &mut Rls, v| r.w_target[0] = v),
            ] {
                let mut damaged = no_decay.clone();
                edit(&mut damaged, bad);
                assert!(Rls::restore(&damaged.state()).is_err(), "{name} = {bad}");
            }
        }
    }

    /// The constraint projection a solve keeps ([`ProjCache`]) is the one a
    /// reader would build: at every row of a stream with rows that learn,
    /// rows that only decay (which leave it stale) and rows of no weight,
    /// the model's leverage, solve and diagonal read the bits a clone's
    /// do, a clone starting with no projection and building its own.
    #[test]
    fn a_kept_projection_reads_the_bits_a_fresh_one_does() {
        use crate::OnlineModel;
        let mut m = Rls::new(RlsCfg {
            constraints: Some(LinearConstraints {
                matrix: vec![vec![1.0, 1.0, 0.0, 0.0], vec![0.0, 1.0, -1.0, 0.0]],
                rhs: vec![1.5, 0.25],
            }),
            n_features: 4,
            ..rls_cfg(4, 1, 50.0, 1.0)
        })
        .unwrap();
        let mut state = 7u64;
        let (mut saw_fresh, mut saw_stale) = (false, false);
        for i in 0..200 {
            let x: Vec<f64> = (0..4).map(|_| lcg(&mut state)).collect();
            let y = if i % 7 == 3 {
                None
            } else {
                Some(x[0] - 2.0 * x[2] + 0.1 * lcg(&mut state))
            };
            let weight = if i % 11 == 5 { 0.0 } else { 1.0 };
            let fresh = m.clone();
            for need_vec in [false, true] {
                let read = |m: &Rls| {
                    let (mut h, mut g, mut d) = (Vec::new(), Vec::new(), Vec::new());
                    m.row_gram_leverage_into(&x, 1.0, need_vec, &mut h, &mut g, &mut d);
                    [h, g, d].concat()
                };
                assert_eq!(
                    bits(&read(&m)),
                    bits(&read(&fresh)),
                    "row {i}, vecs {need_vec}"
                );
            }
            let (mut a, mut b) = (Vec::new(), Vec::new());
            m.row_error_inflation_into(&x, 1.0, &mut a);
            fresh.row_error_inflation_into(&x, 1.0, &mut b);
            assert_eq!(bits(&a), bits(&b), "row {i}, inflation");
            match m.proj.state {
                ProjState::Fresh => saw_fresh = true,
                ProjState::Stale => saw_stale = true,
                ProjState::Singular => {}
            }
            m.step(&x, &[y], 1.0, weight);
        }
        assert!(saw_fresh && saw_stale, "both states were read");
    }
    /// A model whose state its settings fix at the first row reports no
    /// grown bytes ([`crate::OnlineModel::grown_bytes`]): none, not 0 or 1.
    #[test]
    fn a_model_whose_settings_fix_its_state_has_no_grown_bytes() {
        use crate::OnlineModel;
        let mut m = Rls::new(RlsCfg {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(20.0),
            delta: 1e-3,
            coef_prior: None,
            min_weight: 0.0,
            constraints: None,
        })
        .unwrap();
        assert_eq!(m.grown_bytes(), None);
        m.step(&[1.0], &[Some(2.0)], 1.0, 1.0);
        assert_eq!(m.grown_bytes(), None);
    }
}

#[cfg(test)]
mod absent_tests;
#[cfg(test)]
mod floor_tests;
#[cfg(test)]
mod gate_tests;
#[cfg(test)]
mod leverage_tests;
#[cfg(test)]
mod merge_info_tests;
#[cfg(test)]
mod survivor_tests;

#[cfg(test)]
mod definition_tests;

#[cfg(test)]
#[path = "rls_prior_size_tests.rs"]
mod prior_size_tests;
