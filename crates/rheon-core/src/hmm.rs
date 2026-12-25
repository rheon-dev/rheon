//! `hmm`: a Gaussian hidden Markov model, filtered online
//! (docs/ENHANCEMENTS.md E60).
//!
//! `ew_class` classifies a row against labelled Gaussians. An `hmm` does the
//! same arithmetic with **no labels**: the state is hidden, and what carries
//! information from one row to the next is a transition matrix. That is the
//! difference between "which regime does this row look like" and "which
//! regime are we in", and the second is usually the question.
//!
//! # The filter
//!
//! Hamilton's, one row at a time. Before the row, from the filtered `p` the
//! previous row left (uniform `1/K` before the first):
//!
//! ```text
//! p̃ₗ = Σₖ pₖ·Πₖₗ                                   the predicted state
//! fₗ = N(x | μₗ, Sₗ)                                the state's density
//! loglik = ln Σₗ p̃ₗ·fₗ                              the row's surprise
//! pₗ ← p̃ₗ·fₗ / Σ                                    the filtered state
//! ```
//!
//! `p`, `p̃`, `argmax p̃` and `loglik` are all read from the state *before*
//! the row is learned from, so they are safe as features for that same row,
//! and *after* its clock: the transition counts `A` below decay over the
//! row's clock before `Π` is read from them. So a zero-weight row ages them
//! as the gap it sits in would, and the next row reads what it would were
//! that row not there (hard rule 9). The row read `Π` before its own decay,
//! and a zero-weight row's decay before the next one; against the
//! pseudo-count `τ`, which does not decay, that moved the fit (docs/PLAN.md
//! task 214). After a gap that takes the counts to nothing, `Π` is the
//! prior's mean. The states need no such step: a row that adds no weight
//! moves no mean, co-moment or prior scale, which are all a density reads.
//! Under `covariance_type = "diag"` a state keeps its variances alone
//! ([`EwCovDiag`]), `O(d)` a row and held: the density reads no
//! covariance, and each variance's step reads no other entry, so the
//! numbers are the ones a state keeping its whole matrix gave, to the bit.
//! The densities go through the factorization, forms and softmax path
//! `ew_class` uses (`quad_forms_logdet`'s, to the bit). `Sₗ`, the matrix a
//! state reads, is its co-moments `Σₗ` and a prior, so that a state's
//! centred co-moments, which start at zero, never leave it without a
//! density:
//!
//! - under `tied`, and in a model that does not learn, the same decaying
//!   `precision_prior` ridge as `ew_class`'s, `Sₗ = Σₗ + rₗI`, `rₗ` the
//!   ridge's share of the state's weight;
//! - under `full`, `diag` and `spherical` in a model that learns, a
//!   stabilized prior worth `P₀` (`prior_rows`, `d` by default) rows at
//!   `Ψ`: under `full` the features' pooled within-state covariance
//!   `diag(√ψ)·R·diag(√ψ)`, under `diag` `diag(ψ)`, `ψ` their pooled
//!   variances, tracked by a winsorized step: with `W` the state's weight
//!   after the row's decay, `Sₗ = (W·Σₗ + P₀·Ψ)/(W + P₀)`, and the ridge
//!   only where every `ψ` is 0 ([`Stabilized`] has the recursion and its
//!   factor form). Where the states were given, each state's prior is
//!   the covariance it was given, `Gₗ`, rescaled feature by feature as the
//!   rows have moved from it: `Sₗ = (W·Σₗ + P₀·diag(√ψ)·Gₗ·diag(√ψ))/(W +
//!   P₀)`, `ψ` then in units of the given variances and 1 at the start.
//!
//! # Learning
//!
//! Each state's accumulator takes the row at weight `w·pₗ`. The
//! responsibilities sum to `w`, so the model's `n_eff` is the shared
//! recursion untouched.
//!
//! The transition matrix is learned from the **filtered joint of
//! consecutive states**:
//!
//! ```text
//! Aₖₗ ← λ·Aₖₗ                                       the row's decay, before the read
//! Πₖₗ = (Aₖₗ + τ) / Σₗ(Aₖₗ + τ)                     the matrix the row reads
//! ξₖₗ = pₖ(t−1)·Πₖₗ·fₗ / Σ_{k'l'} p_{k'}(t−1)·Π_{k'l'}·f_{l'}
//! Aₖₗ ← Aₖₗ + w·ξₖₗ
//! ```
//!
//! with `τ` a Dirichlet pseudo-count per cell, which is what keeps a
//! never-visited row of `Π` a distribution. A transition is one row: `Π`
//! applies once per row whatever the clock between rows, so a weekend is one
//! step, and `A` decays on the clock but grows by `w` per row, so the
//! staying probability rises with the rows' density (docs/PLAN.md task 146). **Not** the EW mean of
//! `pₖ(t−1)·pₗ(t)/pₖ(t−1)`: that ratio is `pₗ(t)`, whose mean does not
//! depend on `k` and cannot identify a transition matrix at all.
//!
//! With `tvtp` the matrix is a function of an exogenous column instead,
//! `Πₖₗ(t) = softmaxₗ(Aₖₗ + Bₖₗ·zₜ)` from fixed coefficients, and the
//! count-based learning is off.
//!
//! # The factor form
//!
//! A state's density reads `Mₗ = Sₗ` through its Cholesky factor.
//! Below [`Hmm::FACTOR_FROM`] features (13) a state keeps its co-moments and
//! the factor is made afresh, `O(d³)`, on the row after each learned one.
//! Under `full` at 13 features or more, a seeded state keeps the factor
//! itself as its state ([`EwFactor`]) and the learned row moves it, `O(d²)`.
//! With `a = λW/(λW + w)` and `b = w/(λW + w)` the state's mean-form step
//! (`W` its weight, `w = w_row·pₗ`) and `δ` the row's deviation from its
//! means before the row, under the ridge the accumulator's
//! `M' = a·M + a·b·δδᵀ` (its ridge's scale decaying by the same `a`) is held
//! as
//!
//! ```text
//! M  = σ·L Lᵀ                   σ in [1/4, 1]
//! σ' = a·σ
//! L' L'ᵀ = L Lᵀ + (b/σ)·δδᵀ     plane rotations, column by column
//! σ' < 1/4:  L ← 2⁻ᵉ·L,  σ' ← 4ᵉ·σ'   (exact; M unmoved)
//! ln det M = 2·Σⱼ ln Lⱼⱼ + d·ln σ,   δᵀM⁻¹δ = |L⁻¹δ|²/σ
//! ```
//!
//! The factor taken up at the seeding is the one the co-moments' read
//! made, to the bit; from the first learned row the reads part from a
//! refactorization's in their last bits (`hmm/factor.rs` has the rest).
//! Under the stabilized prior the factor holds `(W·Σₗ + F)/(W + P₀)`, the
//! decay and the row are its scale and a rotation, and the prior as
//! factored, `F` (`diag(f)`, or `diag(√f)·R_f·diag(√f)` under a shape or
//! the pooled target), is moved back to its target by one factorization of
//! each state when it drifts more than `τ = 1/16` from it ([`Stabilized`]).
//! The rotations cost about 0.92 of a factorization at 13 features, 0.75
//! at 20 and 0.5 at 32, and more than it below 13, which is why the form
//! starts there.

use serde::Deserialize;

use crate::clock_span::{HeldCap, Place, start_due};
use crate::cluster::dist2;
use crate::cluster::kmeans::seed_centres;
use crate::solve::{FactorWork, QuadWork, SpdFactor};
use crate::{Decay, EwCov, EwCovDiag, SeedRule};

mod conjugate;
mod factor;
pub use factor::EwFactor;
mod options;
#[cfg(test)]
use HmmCovariance as Covariance;
use options::HmmExtras;
pub use options::{HmmCfgExtras, HmmCovariance, HmmParams};
mod smooth;
use smooth::HmmSmoother;
mod spherical;
pub use spherical::EwCovSpherical;
mod stabilized;
mod switching;
use stabilized::Shape;
pub use stabilized::Stabilized;
pub use switching::SwitchingCfg;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HmmCfg {
    pub n_features: usize,
    /// Hidden states, `2 ..= MAX_K`.
    pub k: usize,
    pub decay: Decay,
    pub covariance: HmmCovariance,
    /// Ridge on every state covariance, finite and `> 0`; decays with the
    /// state's own data, as `ew_class`'s does. Required: a state's centred
    /// co-moments start at zero. Under `full` and `diag` in a model that
    /// learns, the states forget toward a prior instead ([`Stabilized`]),
    /// and this is the ridge only where every feature's pooled variance is
    /// 0.
    pub precision_prior: f64,
    pub min_weight: f64,
    /// Update the states and the transition counts. `false` filters with
    /// what it was given and learns nothing.
    pub learn: bool,
    /// Dirichlet pseudo-count per cell of the transition matrix.
    pub transition_prior: f64,
    /// A `K*K` row-stochastic matrix `Π₀`, the Dirichlet prior's mean: each
    /// cell's pseudo-count is `τ·K·Π₀[r][c]` in place of `τ`, and the learned
    /// counts start at zero (see `prior`); `None` is uniform. Refused beside
    /// `tvtp`, which learns no count.
    pub transition: Option<Vec<f64>>,
    /// State means, `K*d` row-major: given, there is no warm-up. The pair
    /// enters the accumulators at **weight 1** -- one row's worth -- so the
    /// given means are a starting point that the stream washes out under
    /// `learn = true` -- within about one half-life under a finite one, since
    /// the pair weighs one row -- and are held exactly under `learn = false`.
    pub means: Option<Vec<f64>>,
    /// State covariances, `K*d*d` row-major, beside `means`. Under `full`
    /// and `diag` in a model that learns they are also each state's prior,
    /// worth `prior_rows` rows for as long as the model runs: a state reads
    /// the matrix it was given on the first row, and again when it has no
    /// data left ([`Stabilized`], "Given states").
    pub covs: Option<Vec<f64>>,
    /// Learned rows buffered before the states are seeded from them.
    pub warm_rows: usize,
    pub seed_rule: SeedRule,
    pub seed: u64,
    /// `(A, B)`, each `K*K` row-major: with them, `Π(t) =
    /// softmaxₗ(Aₖₗ + Bₖₗ·zₜ)` from an exogenous column and the counts are
    /// not learned.
    pub tvtp: Option<(Vec<f64>, Vec<f64>)>,
    /// `P₀`, the rows of weight the stabilized prior of each `full` or
    /// `diag` state's covariance is worth ([`Stabilized`]), finite and
    /// `> 0`; `None` is `n_features`. Refused under `tied` and in a model
    /// that does not learn, which take no prior. Absent from a state of
    /// schema 69 or earlier, which loads with `None`.
    #[serde(default)]
    pub prior_rows: Option<f64>,
    /// The warm-up over a span of the clock in place of `warm_rows`
    /// (docs/PLAN.md task 538): the learned rows from the first through
    /// the first at least this many clock units after it, once they are at
    /// least `k` ([`crate::clock_span::start_due`]), held to
    /// [`crate::KMeans::WARM_BUDGET_MIB`] as they come. Written only when
    /// set, so a state without it keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_clock: Option<f64>,
    /// Optional extensions (`smooth_lag`, `max_state_bytes`, `params`,
    /// `means_weight`, `covariance_prior`, `covariance_weight`), kept in one
    /// field so pre-existing states keep their exact bytes.
    #[serde(default)]
    pub extras: Option<Box<HmmCfgExtras>>,
}

impl HmmCfg {
    /// Whether the stabilized prior's target is the pooled within-state
    /// covariance ([`Stabilized`], "The prior's target"): under `full`,
    /// where no shape is given.
    fn takes_pooled_target(&self) -> bool {
        // A test's stand-in for a build before the pooled target.
        #[cfg(test)]
        if tests_584::DIAGONAL_TARGET.with(std::cell::Cell::get) {
            return false;
        }
        matches!(self.covariance, HmmCovariance::Full) && self.prior_shape().is_none()
    }

    /// The shape of each state's prior under stabilized forgetting: the
    /// given covariances, where they are given and are not the same
    /// multiple of the identity for every state ([`Stabilized`], "Given
    /// states").
    fn prior_shape(&self) -> Option<Shape> {
        // A test's stand-in for a build before the shape: the diagonal
        // prior under given states too.
        #[cfg(test)]
        if tests_shape::NO_SHAPE.with(std::cell::Cell::get) {
            return None;
        }
        match self.covariance {
            HmmCovariance::Spherical => self
                .covs
                .as_deref()
                .and_then(|c| Shape::of_spherical(c, self.k)),
            HmmCovariance::Diagonal => self
                .covs
                .as_deref()
                .and_then(|c| Shape::of(c, self.k, self.n_features, true)),
            HmmCovariance::Full => self
                .covs
                .as_deref()
                .and_then(|c| Shape::of(c, self.k, self.n_features, false)),
            HmmCovariance::Shared => None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("hmm: {e}")));
        let regression = self.switching().is_some();
        if self.n_features == 0 && !regression {
            no.refuse(
                "hmm: the model needs at least one feature, but it has none. Name at least one \
                 column in features.",
            );
        }
        if self.k < 2 {
            no.refuse(format!(
                "hmm: n_components must be at least 2, since one state is not a chain of states, \
                 but it is {}. Set n_components to 2 or more.",
                self.k
            ));
        }
        // Before anything reads `k * k` (review 2026-10-06, CF2's sibling).
        no.take(Hmm::check_k(self.k));
        // Every size below is read from the features and the states.
        no.stop_here()?;
        // The chain's bytes, which `n_components` sizes and the count
        // ceiling alone did not hold (review 584, X3-3): the transition
        // matrix, its counts and a third `K²`, and each state's moments.
        let cap = self
            .max_state_bytes()
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
        let chain = match self.switching() {
            Some(sc) => Hmm::checked_regression_bytes(
                self.k,
                sc.n_regressors(self.n_features),
                sc.order,
                self.learn,
                self.learn && self.tvtp.is_none(),
            ),
            None => Hmm::checked_chain_bytes(self.k, self.n_features),
        };
        match chain {
            None => {
                no.refuse(format!(
                    "hmm: n_components = {} over {} features overflows a 64-bit byte count in its \
                     transition matrices and its states' moments. Lower n_components.",
                    self.k, self.n_features
                ));
            }
            Some(chain) if chain > cap => {
                no.refuse(format!(
                    "hmm: n_components = {} over {} features holds {chain} bytes a group in its \
                     transition matrices and its states' moments, past {cap_w0}. \
                     Lower n_components, or {}.",
                    self.k,
                    self.n_features,
                    crate::cap_words::raise_at_least_clause(chain),
                    cap_w0 = crate::cap_words::cap_of(cap)
                ));
            }
            Some(_) => {}
        }
        if !(self.precision_prior.is_finite() && self.precision_prior > 0.0) {
            no.refuse(format!(
                "hmm: precision_prior must be finite and above 0, but it is {}: each state's \
                 covariance starts at zero, which has no density without it. Set \
                 precision_prior to a finite positive value.",
                self.precision_prior
            ));
        }
        let eff = self.effective_params();
        if let Some(p) = self.prior_rows {
            if !(p.is_finite() && p > 0.0) {
                no.refuse(format!(
                    "hmm: prior_rows must be finite and above 0, but it is {p}: it is how many \
                     rows of weight each state's prior covariance is worth. Set prior_rows to a \
                     finite positive value, or leave it out for the number of features."
                ));
            }
            if !regression && (!eff.c || matches!(self.covariance, HmmCovariance::Shared)) {
                no.refuse(format!(
                    "hmm: prior_rows does not apply {}, which takes no prior: a state's \
                     covariance forgets toward the prior only under covariance_type \"full\", \
                     \"diag\" or \"spherical\" when covariances are learned. Leave prior_rows \
                     out{}.",
                    if eff.c {
                        "under covariance_type \"tied\""
                    } else if !self.learn {
                        "with learn off"
                    } else {
                        "when covariances are not learned"
                    },
                    if eff.c {
                        ", or set covariance_type to \"full\", \"diag\" or \"spherical\""
                    } else if !self.learn {
                        ", or turn learn on"
                    } else {
                        ", or include 'c' in params"
                    }
                ));
            }
        }
        if !(self.transition_prior.is_finite() && self.transition_prior >= 0.0) {
            no.refuse(format!(
                "hmm: transition_prior must be finite and at least 0, but it is {}. Set \
                 transition_prior to 0, or to a finite positive value.",
                self.transition_prior
            ));
        }
        if self.min_weight.is_nan() || self.min_weight < 0.0 {
            no.refuse(format!(
                "hmm: min_weight must be at least 0, but it is {}. Set min_weight to 0, or to a \
                 positive weight.",
                self.min_weight
            ));
        }
        let (k, d) = (self.k, self.n_features);
        if let Some(p) = &self.transition {
            if p.len() != k * k {
                no.refuse(format!(
                    "hmm: transition must be a {k} by {k} matrix, but it has {} values. Give {} \
                     values, in row order.",
                    p.len(),
                    k * k
                ));
            } else {
                let bad: Vec<String> = (0..k)
                    .filter(|r| {
                        let row = &p[r * k..(r + 1) * k];
                        row.iter().any(|v| *v < 0.0 || !v.is_finite())
                            || (row.iter().sum::<f64>() - 1.0).abs() > 1e-9
                    })
                    .map(|r| r.to_string())
                    .collect();
                if !bad.is_empty() {
                    no.refuse(format!(
                        "hmm: each row of transition must hold finite values of at least 0 that \
                         sum to 1, but {} (counting from 0) {}. Set each row to the chances of \
                         moving from that state to each state.",
                        if bad.len() == 1 {
                            format!("row {}", bad[0])
                        } else {
                            format!("rows {}", bad.join(", "))
                        },
                        if bad.len() == 1 { "does not" } else { "do not" }
                    ));
                }
            }
        }
        if let Some(sc) = self.switching() {
            sc.validate(k, d, self.learn, &mut no);
            if self.means.is_some() || self.covs.is_some() {
                no.refuse(
                    "hmm: means and covs are a Gaussian state's, and a model with a target has                      regimes of a regression instead. Give coefs and variances, or leave the                      target out.",
                );
            }
        }
        match (&self.means, &self.covs) {
            (_, _) if regression && self.switching().is_some_and(|c| c.coefs.is_some()) => {
                if self.warm_clock.is_some() {
                    no.refuse(
                        "hmm: warm_span does not apply when coefs and variances are given,                          since the regimes are then not fitted from the first rows. Leave                          warm_span out, or leave out coefs and variances.",
                    );
                }
            }
            (Some(m), Some(c)) if !regression => {
                let mut shaped = true;
                if m.len() != k * d {
                    shaped = false;
                    no.refuse(format!(
                        "hmm: means must hold one row of {d} values for each of the {k} states, \
                         but it has {} values. Give {} values, in row order.",
                        m.len(),
                        k * d
                    ));
                }
                let spherical = matches!(self.covariance, HmmCovariance::Spherical);
                if spherical {
                    if c.len() != k {
                        shaped = false;
                        no.refuse(format!(
                            "hmm: under covariance_type=\"spherical\", covs must hold one positive \
                             variance for each of the {k} states, but it has {} values. Give {k} \
                             values.",
                            c.len()
                        ));
                    }
                } else if c.len() != k * d * d {
                    shaped = false;
                    no.refuse(format!(
                        "hmm: covs must hold a {d} by {d} matrix for each of the {k} states, but \
                         it has {} values. Give {} values, each state's matrix in row order.",
                        c.len(),
                        k * d * d
                    ));
                }
                let bad_m = m.iter().find(|v| !v.is_finite());
                let bad_c = c.iter().find(|v| !v.is_finite());
                for (name, v) in [("means", bad_m), ("covs", bad_c)] {
                    if let Some(v) = v {
                        no.refuse(format!(
                            "hmm: {name} must be finite, but it holds {v}. Replace {v} with a \
                             finite value."
                        ));
                    }
                }
                // Given states are not seeded, so there is no warm-up to
                // span, as the spec says (review 2026-11-23, HMM-5).
                if self.warm_clock.is_some() {
                    no.refuse(
                        "hmm: warm_span does not apply when means and covs are given, since \
                         the states are then not seeded from the first rows. Leave warm_span \
                         out, or leave out means and covs.",
                    );
                }
                if bad_m.is_none() && bad_c.is_none() && shaped {
                    if spherical {
                        for (s, &v) in c.iter().enumerate() {
                            if v <= 0.0 {
                                no.refuse(format!(
                                    "hmm: the spherical variance in covs for state {s} (counting \
                                     from 0) must be above 0, but it is {v}. Give a positive \
                                     variance for each state."
                                ));
                            }
                        }
                    } else {
                        // A state covariance that will not factorize has no
                        // density, so every row would be a solve failure and
                        // every output a null, with nothing said.
                        for s in 0..k {
                            let block = &c[s * d * d..(s + 1) * d * d];
                            let asymmetric = (0..d)
                                .flat_map(|i| ((i + 1)..d).map(move |j| (i, j)))
                                .map(|(i, j)| (i, j, block[i * d + j], block[j * d + i]))
                                .find(|&(_, _, a, b)| {
                                    (a - b).abs() > 1e-12 * (1.0 + a.abs().max(b.abs()))
                                });
                            if let Some((i, j, a, b)) = asymmetric {
                                no.refuse(format!(
                                    "hmm: the matrix in covs for state {s} (counting from 0) must \
                                     be symmetric, but its entry at row {i}, column {j} is {a}, \
                                     and at row {j}, column {i} is {b}. Set the two entries equal."
                                ));
                            } else if !matches!(SpdFactor::of(block, d), Some(f) if f.attempts() == 0)
                            {
                                no.refuse(format!(
                                    "hmm: the matrix in covs for state {s} (counting from 0) must \
                                     be positive definite, but it is not, and a state with no \
                                     density is never chosen. Give a positive definite matrix, \
                                     such as a diagonal one of positive variances."
                                ));
                            }
                        }
                    }
                }
            }
            (None, None) | (Some(_), Some(_)) => {
                if !regression && (!self.learn || self.params() == Some("")) {
                    no.refuse(
                        "hmm: with learn off, the model needs means and covs to filter with, but \
                         neither is given. Give means and covs, or turn learn on so the model \
                         seeds its states.",
                    );
                }
                if let Some(d) = self.warm_clock
                    && !(d.is_finite() && d > 0.0)
                {
                    no.refuse(format!(
                        "hmm: warm_span must be a finite number of clock units above 0, but it \
                         is {d}. Give the span of clock whose rows seed the states, or leave it \
                         out for warm_rows."
                    ));
                }
                if self.warm_rows < k {
                    no.refuse(format!(
                        "hmm: warm_rows must be at least n_components ({k}) to seed that many \
                         states, but it is {}. Set warm_rows to {k} or more.",
                        self.warm_rows
                    ));
                }
                // The buffer holds `warm_rows` rows before the seeding, and
                // the seeding copies it once more: held to `kmeans`' budget,
                // in its words, where it grew until memory ran out (review
                // 584, M2-5). A warm-up over a span is held as rows come.
                // The budget is the default's bound: a written
                // max_state_bytes past it is the budget (PLAN 700).
                // A target's held row is its regressors, the target and the
                // exogenous value.
                let width = self
                    .switching()
                    .map_or(d, |c| c.n_regressors(d) + usize::from(self.tvtp.is_some()));
                let mib = crate::KMeans::warm_mib(self.warm_rows, width);
                let limit = crate::budget::mib_within(
                    crate::KMeans::WARM_BUDGET_MIB,
                    self.max_state_bytes(),
                );
                let lift = crate::budget::lift(self.max_state_bytes());
                if self.warm_clock.is_none() && mib > limit {
                    let most = (limit / crate::KMeans::warm_mib(1, width)).floor();
                    let (rows, over) = (self.warm_rows, crate::budget::mib_over(mib, limit));
                    no.refuse(if most >= k as f64 {
                        format!(
                            "hmm: the first {rows} rows, which seed the states, would take {over} \
                             MiB at {d} features, over the {limit} MiB limit. Set warm_rows to \
                             {most} or below, and at least n_components, or use fewer \
                             features{lift}."
                        )
                    } else {
                        format!(
                            "hmm: the first {rows} rows, which seed the states, would take {over} \
                             MiB at {d} features, over the {limit} MiB limit. Use fewer features, \
                             or lower n_components and warm_rows to {most} or below{lift}."
                        )
                    });
                }
            }
            (m, _) => no.refuse(format!(
                "hmm: means and covs must be given together, but only {} is. Give both, or \
                 leave out both.",
                if m.is_some() { "means" } else { "covs" }
            )),
        }
        if let Some((a, b)) = &self.tvtp {
            if a.len() != k * k || b.len() != k * k {
                no.refuse(format!(
                    "hmm: tvtp_coef must hold two {k} by {k} matrices, but they have {} and {} \
                     values. Give {} values for each, in row order.",
                    a.len(),
                    b.len(),
                    k * k
                ));
            }
            // Every row's transitions are a softmax of `A + B z`: one value
            // that is not finite makes each of them NaN (review 2026-11-23,
            // SPEC-2).
            if let Some(v) = a.iter().chain(b).find(|v| !v.is_finite()) {
                no.refuse(format!(
                    "hmm: tvtp_coef must be finite, but it holds {v}. Replace {v} with a \
                     finite value."
                ));
            }
        }
        // Under `tvtp` the counts are not learned, so the prior they would
        // be spread over is read by nothing (review 2026-10-06, CE4).
        if self.tvtp.is_some() && self.transition.is_some() {
            no.refuse(
                "hmm: transition does not apply under tvtp_coef, which reads each row's \
                 transitions from exog_tvtp and learns no transition counts. Leave transition \
                 out, or leave out tvtp_coef.",
            );
        }
        self.validate_extras(&mut no);
        no.finish()
    }
}

/// A row's working space, kept between rows (task 304): 11 of the 15
/// allocations a learned row of two states made afresh, the last four being
/// the forms' columns before them. Every vector is written in full before it
/// is read, so a row reads as it would from new ones, to the bit. Beside the
/// scratch it holds what [`Hmm::read_into`] hands the update: the filtered
/// posterior after the row, the per-state log densities the transition
/// counts need, and the `Π` the row read, which the counts' joint is formed
/// from (task 270, D-7: built again for the update, it was the same matrix
/// to the bit).
#[derive(Default)]
pub(super) struct RowWork {
    /// `Π`, `K*K` row-major.
    pub(super) pi: Vec<f64>,
    /// `p̃`, the state probabilities before the row's density.
    pub(super) pred: Vec<f64>,
    /// `ln fₗ` per state.
    pub(super) logf: Vec<f64>,
    /// Scaled emission likelihoods `exp(ln fₗ − max ln f)` for the smoother.
    pub(super) f_cur: Vec<f64>,
    /// The filtered posterior; it changes places with the model's `p`.
    pub(super) post: Vec<f64>,
    /// A transition row before it is normalised, or `ln p̃ₗfₗ`.
    pub(super) terms: Vec<f64>,
    /// The exponentials of `terms`, or of the densities about their largest.
    pub(super) exps: Vec<f64>,
    /// The filtered joint of consecutive states, `K*K` row-major.
    pub(super) joint: Vec<f64>,
    /// The row's deviation from a state's mean.
    pub(super) delta: Vec<f64>,
    /// The column a state's quadratic form is solved in; under the shared
    /// covariance, the columns of every state's.
    pub(super) quad: QuadWork,
    /// Under the shared covariance (task 316): the states' weights, the
    /// shared matrix, the row's deviation from each state's mean, `d*K`
    /// state-major, and each state's quadratic form.
    pub(super) weights: Vec<f64>,
    pub(super) shared: Vec<f64>,
    pub(super) deltas: Vec<f64>,
    pub(super) forms: Vec<f64>,
    /// The shared matrix's factor's working space: faer's scratch, and the
    /// factor the last row gave back, which the next row's is written over.
    pub(super) shared_work: FactorWork,
}

/// Per-state Cholesky factors for the `full` shape: built on demand and
/// dropped whenever a state changes. Derived state -- a pure function of the
/// accumulators -- so it is neither serialized (rebuilt after a load) nor
/// compared. The same cache `ew_class` keeps; the
/// win is the `learn = false` scorer, which never changes a state and so
/// factorizes each state once rather than on every row (review 2026-09-18).
///
/// Beside the factors it keeps the working space their rebuilding needs
/// (task 298): a learned row drops every factor and the next row builds
/// each again, so the dropped factors are kept and written over, with
/// faer's scratch ([`FactorWork`]), where each was made afresh on every
/// factorization. Each is written in full before it is read, and is made
/// from the state's packed triangle with no square laid out, so a factor
/// is the one [`SpdFactor::of`] gives of the ridged square, to the bit. The working space is
/// shown by no `Debug` (a state's digest reads the model's), and a copy
/// keeps none of it.
#[derive(Default)]
struct Factors {
    held: Vec<Option<SpdFactor>>,
    work: FactorWork,
    /// Boxed so that taking it for a row moves a pointer, not nine vectors.
    row: Option<Box<RowWork>>,
}

/// The factors; a copy keeps no working space.
impl Clone for Factors {
    fn clone(&self) -> Self {
        Self {
            held: self.held.clone(),
            ..Self::default()
        }
    }
}

impl PartialEq for Factors {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The factors, as `derive(Debug)` wrote the cache when it held them alone:
/// the working space is not shown.
impl std::fmt::Debug for Factors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Factors").field(&self.held).finish()
    }
}

impl Factors {
    /// The ready factor for state `s`, or `None` if it must be built.
    fn peek(&self, s: usize) -> Option<&SpdFactor> {
        self.held.get(s).and_then(Option::as_ref)
    }

    /// Store state `s`'s factor, sizing the cache to `k` states first, in
    /// the list it kept.
    fn set(&mut self, s: usize, k: usize, f: Option<SpdFactor>) {
        if self.held.len() != k {
            self.held.clear();
            self.held.resize_with(k, || None);
        }
        self.held[s] = f;
    }

    /// Drop every factor; the next `ensure_factors` rebuilds, so a stale
    /// factor is never read. The factors are kept for it to write over:
    /// as many as the cache held, so never more than one a state.
    fn clear(&mut self) {
        // Nothing held (a `diag` model, or states that are their factors):
        // the drain below, empty, was 7% of a stabilized `diag` row.
        if self.held.is_empty() {
            return;
        }
        // Each slot emptied in place, the list kept at its length, so the
        // next row's [`Self::set`] writes into it rather than sizing it again
        // (task 583).
        let Self { held, work, .. } = self;
        for slot in held.iter_mut() {
            if let Some(f) = slot.take() {
                work.give(f);
            }
        }
    }
}

/// A Gaussian hidden Markov model; see the module docs.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hmm {
    pub(super) cfg: HmmCfg,
    /// One accumulator per state under `full` and `tied`; empty under
    /// `diag`, whose states are [`Self::diag_states`], and under `spherical`.
    pub(super) states: Vec<EwCov>,
    /// The filtered posterior left by the last learned row.
    pub(super) p: Vec<f64>,
    /// Decayed counts of the filtered joint, `K*K` row-major.
    pub(super) a: Vec<f64>,
    /// EW weight of every accepted row.
    pub(super) n_eff: f64,
    /// Rows waiting to seed the states, with their weights.
    pub(super) buffer: Vec<(Vec<f64>, f64)>,
    pub(super) seeded: bool,
    /// Rows the filter could not evaluate, and the seeding's `lloyd` runs
    /// that stopped at their cap short of a fixed point.
    pub solve_failures: u64,
    /// One accumulator per state under `diag`, its variances alone; empty
    /// under the other shapes. Empty in a state saved before schema 66,
    /// whose `diag` states were whole in `states`: it loads as their
    /// diagonals (`restore`). Written always, as every state saved since
    /// holds it.
    #[serde(default)]
    pub(super) diag_states: Vec<EwCovDiag>,
    /// The `full` shape's per-state factors between rows; see [`Factors`].
    #[serde(skip)]
    factors: Factors,
    /// Under `full` at [`Self::FACTOR_FROM`] features or more, once the
    /// states are seeded: each state as its weight, means and the Cholesky
    /// factor of its matrix, moved by each learned row ([`EwFactor`]), and
    /// [`Self::states`] empty. Empty in every other shape and width, and
    /// before the seeding. Written always since schema 70. A state of
    /// schema 69 wrote it only where it was not empty, and loads with it
    /// empty where it is absent. A `full` state of schema 68 or earlier at
    /// that width holds co-moments, and loads as their factor (`restore`).
    #[serde(default)]
    pub(super) factor_states: Vec<EwFactor>,
    /// Stabilized forgetting of the states' covariances ([`Stabilized`]):
    /// under `full`, `diag` and `spherical` when covariances learn without
    /// conjugate priors, and `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) stabilized: Option<Box<Stabilized>>,
    /// Under a warm-up over a span of the clock (task 538): the model's
    /// place on the clock, the warm-up's first stamp and its cap, each
    /// written only when it holds something.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) place: Option<Place>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) warm_first: Option<crate::Stamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    #[serde(default)]
    warned: bool,
    /// Optional state extensions (`spherical_states`, fixed-lag `smoother`,
    /// conjugate `data_w`), kept in one trailing field so pre-existing states
    /// keep their exact bytes.
    #[serde(default)]
    extras: Option<Box<HmmExtras>>,
    /// The row's place, from [`OnlineModel::step_into`] to the step, a
    /// warning not yet taken, and a test's smaller cap. Never state.
    #[serde(skip)]
    row_stamp: Option<crate::Stamp>,
    #[serde(skip)]
    warning: Option<u64>,
    #[serde(skip)]
    cap_for_test: Option<u64>,
}

impl Hmm {
    /// The bytes of the warm-up buffer at `rows` rows, as `kmeans` counts
    /// its own ([`crate::KMeans::warm_mib`]).
    fn warm_bytes(&self, rows: usize) -> u64 {
        let width = self.cfg.switching().map_or(self.cfg.n_features, |c| {
            c.n_regressors(self.cfg.n_features) + usize::from(self.cfg.tvtp.is_some())
        });
        (crate::KMeans::warm_mib(rows, width) * f64::from(1 << 20)) as u64
    }

    /// A `warm_span`'s cap in bytes: `max_state_bytes`, the group's cap,
    /// else every model's default (review 584, X3 rule 2: a warm-up over a
    /// span is a state the data sizes, held to the group's cap like any
    /// other; it held 256 MiB a group, a thousand times the fit it seeds,
    /// with no setting to lower it). The smoother is sized by its settings
    /// and checked against the same cap when the model is built.
    fn warm_cap(&self) -> u64 {
        self.cap_for_test
            .or_else(|| self.cfg.max_state_bytes())
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// Checked bytes `k` states over `d` features hold whatever the rows,
    /// returning `None` on 64-bit integer overflow.
    pub fn checked_chain_bytes(k: usize, d: usize) -> Option<u64> {
        let (k, d) = (k as u64, d as u64);
        let tri = d.checked_mul(d.checked_add(1)?)? / 2;
        let moments = tri.checked_add(d.checked_mul(2)?)?;
        k.checked_mul(k)?
            .checked_mul(24)?
            .checked_add(k.checked_mul(8)?.checked_mul(moments)?)
    }

    /// The bytes `k` states over `d` features hold whatever the rows:
    /// `24 K² + 8 K (d (d + 1)/2 + 2 d)`, three `K²` matrices and each
    /// state's mean, variances and covariance (review 584, X3-3).
    pub fn chain_bytes(k: usize, d: usize) -> u64 {
        Self::checked_chain_bytes(k, d).unwrap_or(u64::MAX)
    }

    /// Checked bytes a model with a target holds whatever the rows: the
    /// chain's three `K²` matrices and filter, and the regression's
    /// ([`SwitchingCfg::bytes`]) at `m` regressors; `None` past 64 bits.
    pub fn checked_regression_bytes(
        k: usize,
        m: usize,
        order: usize,
        learn: bool,
        learn_t: bool,
    ) -> Option<u64> {
        let k64 = k as u64;
        k64.checked_mul(k64)?
            .checked_mul(24)?
            .checked_add(k64.checked_mul(8)?)?
            .checked_add(SwitchingCfg::bytes(k, m, order, learn, learn_t)?)
    }

    /// [`Self::checked_regression_bytes`], saturating.
    pub fn regression_bytes(k: usize, m: usize, order: usize, learn: bool, learn_t: bool) -> u64 {
        Self::checked_regression_bytes(k, m, order, learn, learn_t).unwrap_or(u64::MAX)
    }

    /// Bytes held by one group's fixed-lag smoother for `k` states and lag
    /// `lag`, its ring keeping each row's transition matrix under `tvtp`.
    pub fn smoother_bytes(k: usize, lag: usize, tvtp: bool) -> u64 {
        HmmSmoother::bytes(k, lag, tvtp)
    }

    /// Whether the row's read gave a smoothed posterior: its last `k`
    /// outputs, which a failed read, a gated one and a smoother read that
    /// failed all leave NaN (review 584, M2-8: a step that failed was
    /// reported as emitted).
    fn smoothed_read(&self, pred: &[f64]) -> bool {
        let k = self.cfg.k;
        pred.len() >= k && pred[pred.len() - k..].iter().all(|v| v.is_finite())
    }

    fn smoother(&self) -> Option<&HmmSmoother> {
        self.extras.as_deref().and_then(|e| e.smoother.as_ref())
    }

    fn smoother_mut(&mut self) -> Option<&mut HmmSmoother> {
        self.extras.as_deref_mut().and_then(|e| e.smoother.as_mut())
    }

    /// Hold the warm-up to `bytes` in place of its cap, for a test.
    #[cfg(test)]
    pub(crate) fn set_cap_for_test(&mut self, bytes: u64) {
        self.cap_for_test = Some(bytes);
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// The smoother on the clock's ring's bytes with `more` rows past those
    /// it holds; `None` without it.
    fn span_ring_bytes(&self, more: usize) -> Option<u64> {
        let rows = self.smoother()?.span_rows()?;
        Some(HmmSmoother::span_bytes(
            self.cfg.k,
            rows + more,
            self.cfg.tvtp.is_some(),
        ))
    }

    /// A learned row into the smoother's ring. Under `smooth_span` the
    /// ring's bytes are checked as the row goes in: past half of the cap a
    /// warning, once; past the cap the row is not taken, and the caller
    /// refuses the run.
    fn smooth_advance(&mut self, work: &RowWork, emitted_ok: bool) {
        if let Some(with) = self.span_ring_bytes(1) {
            let cap = self.warm_cap();
            if !self.held_cap().admit(with, cap) {
                return;
            }
            self.held_cap().note(with, cap);
        }
        let stamp = self.row_stamp;
        if let Some(sm) = self.smoother_mut() {
            sm.advance(&work.pi, &work.f_cur, &work.post, emitted_ok, stamp);
        }
    }

    /// The most hidden states: `k²`, the transition matrix's cells, and
    /// its bytes, `24 k²`, are counted in 64 bits. `k` sizes what is built
    /// before the first row -- the transition matrix and its counts, `k²`
    /// cells each, and a state's accumulators `k` times -- and those bytes
    /// are held to the group's `max_state_bytes` ([`Self::chain_bytes`]),
    /// which bounds memory at every `k` below this (`k = 2^62` with
    /// `warm_rows = 2^62` was once accepted and grew memory without bound,
    /// review 2026-10-06, CF2's sibling). This bound was 1,024 until every
    /// memory bound became the user's to raise (PLAN 700): the cap is the
    /// memory bound, and this one only keeps the count in its integers.
    pub const MAX_K: usize = 1 << 28;

    /// The fewest features at which a `full` state keeps the Cholesky
    /// factor of its matrix as its state and moves it by each learned row
    /// ([`EwFactor`]), where a narrower one keeps its co-moments and
    /// factorizes them after each learned row. Measured over 2 states, the
    /// factor's rotations cost about 0.92 of a factorization's time at 13
    /// features, 0.75 at 20 and 0.5 at 32 (Apple M4 Pro and AMD EPYC alike,
    /// two function layouts each), and 1.05 to 1.07 at 4 and 8, where the
    /// factorization is the cheaper.
    pub const FACTOR_FROM: usize = 13;

    /// `k` held to [`Self::MAX_K`], in the words every layer that checks it
    /// says: the core's `validate` and the spec's.
    pub fn check_k(k: usize) -> Result<(), String> {
        if k > Self::MAX_K {
            return Err(format!(
                "hmm: n_components must be at most {}, but it is {k}: the transition matrix's \
                 k² cells are counted in 64 bits. Lower n_components to {} or below.",
                Self::MAX_K,
                Self::MAX_K
            ));
        }
        Ok(())
    }

    /// A model of `cfg`. Under `full` and `diag`, in a model that learns,
    /// each state's covariance forgets toward a prior worth `prior_rows`
    /// rows, `d` by default ([`Stabilized`]).
    pub fn new(cfg: HmmCfg) -> Result<Self, String> {
        let p0 = cfg.prior_rows.unwrap_or(cfg.n_features as f64);
        // A test's stand-in for a build before stabilized forgetting.
        #[cfg(test)]
        if tests_stabilized::NO_PRIOR.with(std::cell::Cell::get) {
            return Self::build(cfg, None);
        }
        Self::build(cfg, Some(p0))
    }

    /// [`Self::new`] read through co-moments at every width: the exact
    /// recursion, `O(d³)` a row, which the factor form moves its prior
    /// toward lazily; for the tests.
    #[cfg(test)]
    pub(crate) fn new_comoments(cfg: HmmCfg) -> Result<Self, String> {
        let mut m = tests_factor::old(|| Self::new(cfg))?;
        if let Some(st) = m.stabilized.as_deref_mut() {
            st.comoments = true;
        }
        Ok(m)
    }

    /// The stabilized prior, where it is in force: set, the states seeded and
    /// covariances learned without conjugate priors.
    pub fn stabilized(&self) -> Option<&Stabilized> {
        self.stabilized.as_deref().filter(|_| {
            self.seeded && self.cfg.effective_params().c && !self.uses_conjugate_covars()
        })
    }

    fn build(cfg: HmmCfg, prior_rows: Option<f64>) -> Result<Self, String> {
        cfg.validate()?;
        let (k, d) = (cfg.k, cfg.n_features);
        let eff = cfg.effective_params();
        let conjugate = cfg.has_covariance_prior() && eff.c;
        let means_weight = cfg.means_weight();
        // No window reads a run here, so none is kept (docs/PLAN.md task
        // 128; review 2026-09-26, C3).
        let regression = cfg.switching().is_some();
        let diagonal = matches!(cfg.covariance, HmmCovariance::Diagonal) && !regression;
        let spherical = matches!(cfg.covariance, HmmCovariance::Spherical) && !regression;
        // Reserve the transition matrix (`k * k`), state probabilities (`k`)
        // and per-state container fallibly BEFORE looping over `k` states, so
        // an unallocatable `k` fails immediately with Err instead of burning
        // gigabytes and aborting with OOM.
        let kk = k.checked_mul(k).ok_or_else(|| {
            "hmm: transition matrix size overflows addressable memory. Lower n_components."
                .to_string()
        })?;
        let a = crate::cap_words::try_vec_zeroed("hmm", kk, 0.0)?;
        let p = crate::cap_words::try_vec_zeroed("hmm", k, 1.0 / k as f64)?;
        let data_w = if conjugate {
            crate::cap_words::try_vec_zeroed("hmm", k, 0.0)?
        } else {
            Vec::new()
        };
        let mut states = if !spherical && !diagonal {
            crate::cap_words::try_vec_with_capacity("hmm", k)?
        } else {
            Vec::new()
        };
        let mut diag_states = if diagonal {
            crate::cap_words::try_vec_with_capacity("hmm", k)?
        } else {
            Vec::new()
        };
        let mut spherical_states = if spherical {
            crate::cap_words::try_vec_with_capacity("hmm", k)?
        } else {
            Vec::new()
        };
        for i in 0..k {
            if regression {
                break;
            }
            let given = cfg.means.as_ref().zip(cfg.covs.as_ref());
            let mean = given.map(|(m, _)| &m[i * d..(i + 1) * d]);
            if spherical {
                let cov = given.map(|(_, c)| c[i]);
                let state = match (mean, cov) {
                    (Some(m), Some(v)) => EwCovSpherical::from_moments(
                        d,
                        means_weight,
                        m,
                        if conjugate { 0.0 } else { v },
                        cfg.precision_prior,
                    )?,
                    _ => EwCovSpherical::with_precision_prior(d, cfg.precision_prior)?,
                };
                spherical_states.push(state);
            } else if diagonal {
                let cov = given.map(|(_, c)| &c[i * d * d..(i + 1) * d * d]);
                // The given matrix's diagonal: all of it the shape reads.
                let state = match (mean, cov) {
                    (Some(m), Some(c)) => {
                        let v: Vec<f64> = if conjugate {
                            vec![0.0; d]
                        } else {
                            (0..d).map(|j| c[j * d + j]).collect()
                        };
                        EwCovDiag::from_moments(d, means_weight, m, &v, cfg.precision_prior)?
                    }
                    _ => EwCovDiag::with_precision_prior(d, cfg.precision_prior)?,
                };
                diag_states.push(state.without_runs());
            } else {
                let cov = given.map(|(_, c)| &c[i * d * d..(i + 1) * d * d]);
                let state = match (mean, cov) {
                    (Some(m), Some(c)) => {
                        let zeros;
                        let slice = if conjugate {
                            zeros = vec![0.0; d * d];
                            zeros.as_slice()
                        } else {
                            c
                        };
                        EwCov::from_moments(d, means_weight, m, slice, cfg.precision_prior)?
                    }
                    _ => EwCov::with_precision_prior(d, cfg.precision_prior)?,
                };
                states.push(state.without_runs());
            }
        }
        let seeded = match cfg.switching() {
            Some(sc) => sc.coefs.is_some(),
            None => cfg.means.is_some(),
        };
        let smoother = match (cfg.smooth_lag(), cfg.smooth_span()) {
            (_, Some(span)) => Some(HmmSmoother::new_span(span, cfg.tvtp.is_some())),
            (Some(lag), None) => Some(HmmSmoother::new(lag, cfg.tvtp.is_some())),
            (None, None) => None,
        };
        let ex = HmmExtras {
            spherical_states,
            smoother,
            data_w,
            switching: Self::switching_state(&cfg),
        };
        let extras = (!ex.is_empty()).then(|| Box::new(ex));
        let mut m = Self {
            p,
            a,
            n_eff: 0.0,
            buffer: Vec::new(),
            seeded,
            solve_failures: 0,
            factors: Factors::default(),
            states,
            diag_states,
            factor_states: Vec::new(),
            stabilized: None,
            place: (cfg.warm_clock.is_some() || cfg.smooth_span().is_some()).then(Place::default),
            warm_first: None,
            over: None,
            warned: false,
            extras,
            row_stamp: None,
            warning: None,
            cap_for_test: None,
            cfg,
        };
        let shape = matches!(
            m.cfg.covariance,
            HmmCovariance::Full | HmmCovariance::Diagonal | HmmCovariance::Spherical
        );
        if let Some(p0) = prior_rows.filter(|_| shape && eff.c && !conjugate && !regression) {
            let stab_d = if spherical { 1 } else { d };
            let st = Stabilized::new(
                p0,
                stab_d,
                m.cfg.decay,
                m.cfg.precision_prior,
                m.cfg.prior_shape(),
            );
            m.stabilized = Some(Box::new(if m.cfg.takes_pooled_target() {
                st.with_pooled()
            } else {
                st
            }));
            if m.seeded {
                m.seed_stabilized();
            }
        }
        m.take_up_factors();
        Ok(m)
    }

    /// Whether the states are held as factors ([`Self::factor_states`]).
    fn factored(&self) -> bool {
        !self.factor_states.is_empty()
    }

    /// Whether this configuration permits the Cholesky factor form (`full`,
    /// not conjugate priors, and under explicit `params` both `'m'` and `'c'`
    /// enabled).
    fn allows_factor_form(&self) -> bool {
        if !matches!(self.cfg.covariance, HmmCovariance::Full) || self.uses_conjugate_covars() {
            return false;
        }
        let eff = self.cfg.effective_params();
        if self.cfg.params().is_some() {
            eff.m && eff.c
        } else {
            true
        }
    }

    /// Once the states are seeded, under `full` at [`Self::FACTOR_FROM`]
    /// features or more: each state's factor of `C + s·r·I` made from its
    /// co-moments -- the factor the cache builds, to the bit, so the rows
    /// up to the next learned one read what the co-moments gave them --
    /// becomes the state ([`EwFactor::take_up`]). A factorization that fails
    /// leaves every state in its co-moments, which the next row tries again
    /// (`ensure_factors`), and fails as the co-moments' read fails.
    fn take_up_factors(&mut self) {
        // The width first: a state below it never takes up a factor, and
        // this runs every row (task 583).
        if self.cfg.n_features < Self::FACTOR_FROM
            || self.factored()
            || !self.seeded
            || !self.allows_factor_form()
        {
            return;
        }
        // A test's stand-in for a build before the factor form.
        #[cfg(test)]
        if tests_factor::COMOMENTS_ONLY.with(std::cell::Cell::get) {
            return;
        }
        let d = self.cfg.n_features;
        let mut held = Vec::with_capacity(self.states.len());
        if self
            .stabilized
            .as_deref()
            .is_some_and(Stabilized::comoments)
        {
            return;
        }
        let learn_c = self.cfg.effective_params().c;
        if let Some(st) = self.stabilized.as_deref_mut().filter(|_| learn_c) {
            // `(W·C + P₀Ψ)/(W + P₀)`, every coordinate's prior topped up.
            let p0 = st.prior_rows;
            let mut add = vec![0.0; d];
            for (s, cov) in self.states.iter().enumerate() {
                let t = cov.n_eff() + p0;
                let m = cov.n_eff() / t;
                let c = cov.comoments().packed();
                let work = &mut self.factors.work;
                let f = match (st.pooled_tri(), st.prior_tri(s)) {
                    // `m·C + T/(W + P₀)`, the pooled target in rows.
                    (Some(tt), _) => work.factor_shrunk_plus(c, m, 1.0 / t, tt, d),
                    (None, None) => {
                        for (a, &p) in add.iter_mut().zip(st.psi()) {
                            *a = p0 * p / t;
                        }
                        work.factor_shrunk(c, m, &add, d)
                    }
                    // `(W·C + P₀·R·G·R)/(W + P₀)`, the state's own shape.
                    (None, Some(g)) => {
                        for (a, &p) in add.iter_mut().zip(st.psi()) {
                            *a = (p0 * p / t).sqrt();
                        }
                        work.factor_shrunk_toward(c, m, &add, g, d)
                    }
                };
                match f {
                    Some(f) => held.push(EwFactor::take_up_stabilized(cov, f)),
                    None => return,
                }
            }
            st.hold_all();
            self.factors.clear();
            self.factors.work.drop_spares();
            self.states.clear();
            self.factor_states = held;
            return;
        }
        for cov in &self.states {
            let r = self.cfg.precision_prior * cov.precision_scale();
            match self
                .factors
                .work
                .factor_ridged(cov.comoments().packed(), r, d)
            {
                Some(f) => held.push(EwFactor::take_up(cov, f)),
                None => return,
            }
        }
        self.factors.clear();
        self.factors.work.drop_spares();
        self.states.clear();
        self.factor_states = held;
    }

    /// Build the `full` shape's per-state factors from the current (pre-row)
    /// accumulators so `read` reuses them instead of factorizing every row.
    /// A no-op for the other shapes and before seeding; the state-updating
    /// paths `clear` the cache, so under `learn = false` it is built once.
    fn ensure_factors(&mut self) {
        if !self.seeded
            || !matches!(self.cfg.covariance, HmmCovariance::Full)
            || self.uses_conjugate_covars()
        {
            return;
        }
        // The factor form's factors are its state; a take-up that failed
        // is tried again first.
        self.take_up_factors();
        if self.factored() {
            return;
        }
        let (k, d) = (self.cfg.k, self.cfg.n_features);
        let Self {
            cfg,
            states,
            factors,
            ..
        } = self;
        for (s, cov) in states.iter().enumerate() {
            if factors.peek(s).is_none() {
                // Factorized in the cache's working space, from the packed
                // triangle: the factor `SpdFactor::of` gives of the same
                // matrix ([`Self::matrix_of`]), to the bit, with no square
                // laid out.
                let r = cfg.precision_prior * cov.precision_scale();
                let f = factors.work.factor_ridged(cov.comoments().packed(), r, d);
                factors.set(s, k, f);
            }
        }
    }

    pub fn cfg(&self) -> &HmmCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.n_eff
    }

    /// True once the states exist: given, or seeded from the first
    /// `warm_rows` learned rows. Until then every row reports nothing.
    pub fn seeded(&self) -> bool {
        self.seeded
    }

    /// The filtered posterior over states, as the next row will read it.
    pub fn filtered(&self) -> &[f64] {
        &self.p
    }

    /// The accumulator of state `s` under `full` and `tied`; `None` under
    /// `diag`, whose states keep no covariance ([`Self::state_diag`]), and
    /// where the states are held as factors ([`Self::state_factor`]).
    pub fn state_cov(&self, s: usize) -> Option<&EwCov> {
        self.states.get(s)
    }

    /// State `s` as its factor form under `full` at [`Self::FACTOR_FROM`]
    /// features or more once seeded ([`EwFactor`]); `None` elsewhere
    /// ([`Self::state_cov`]).
    pub fn state_factor(&self, s: usize) -> Option<&EwFactor> {
        self.factor_states.get(s)
    }

    /// The accumulator of state `s` under `diag`, its variances alone;
    /// `None` under the other shapes ([`Self::state_cov`]).
    pub fn state_diag(&self, s: usize) -> Option<&EwCovDiag> {
        self.diag_states.get(s)
    }

    /// The accumulator of state `s` under `spherical`, its scalar variance
    /// alone; `None` under the other shapes.
    pub fn state_spherical(&self, s: usize) -> Option<&EwCovSpherical> {
        self.spherical_states().get(s)
    }

    /// The mean of state `s`, in every shape.
    pub fn state_means(&self, s: usize) -> &[f64] {
        if let Some(f) = self.factor_states.get(s) {
            return f.means();
        }
        if let Some(c) = self.states.get(s) {
            return c.means();
        }
        if let Some(c) = self.diag_states.get(s) {
            return c.means();
        }
        self.spherical_states()[s].means()
    }

    /// The Dirichlet pseudo-count of cell `(r, c)`.
    ///
    /// A flat `τ` when no `transition` was given, and `τ·K·Π₀[r][c]` when
    /// one was: the row's prior mass is `τ·K` either way, and with no
    /// counts yet `Π` is exactly `Π₀`. Starting the
    /// *counts* at `τ·K·Π₀` instead would give `(K·Π₀ + 1)/(2K)`, not `Π₀`,
    /// and a cell of `Π₀` below `1/K` would need a negative count, so the
    /// shape is in the prior.
    fn prior(&self, r: usize, c: usize) -> f64 {
        let (k, tau) = (self.cfg.k, self.cfg.transition_prior);
        match &self.cfg.transition {
            Some(p) => tau * k as f64 * p[r * k + c],
            None => tau,
        }
    }

    /// The transition matrix in force, `K*K` row-major: the counts plus the
    /// Dirichlet prior, normalised. Under `tvtp` this is the count-based
    /// one, which that mode does not use. The counts as the last row left
    /// them: the next row reads them aged by its clock first (the module
    /// docs).
    pub fn transition(&self) -> Vec<f64> {
        self.transition_aged(1.0)
    }

    /// The transition matrix with the counts aged by `lam` -- the one a row
    /// whose clock decays by `lam` reads (docs/PLAN.md task 214): the step
    /// ages the counts and reads them at `1`, and `predict` reads them at the
    /// row's `lam` without ageing them, by the same product, so the two agree
    /// to the bit. `1` reads the counts as they stand.
    fn transition_aged(&self, lam: f64) -> Vec<f64> {
        let mut out = Vec::new();
        self.transition_aged_into(lam, &mut out, &mut Vec::new());
        out
    }

    /// [`Self::transition_aged`], written over `out`, each row formed in `row`.
    fn transition_aged_into(&self, lam: f64, out: &mut Vec<f64>, row: &mut Vec<f64>) {
        let k = self.cfg.k;
        out.clear();
        out.resize(k * k, 0.0);
        for r in 0..k {
            row.clear();
            row.extend((0..k).map(|c| lam * self.a[r * k + c] + self.prior(r, c)));
            let z: f64 = row.iter().sum();
            for (c, v) in row.iter().enumerate() {
                out[r * k + c] = if z > 0.0 {
                    v / z
                } else {
                    // No counts and no prior mass (`τ = 0`): the prior's
                    // mean, `Π₀` or uniform, which is what the row is at
                    // every `τ > 0` before a count (task 158).
                    match &self.cfg.transition {
                        Some(p) => p[r * k + c],
                        None => 1.0 / k as f64,
                    }
                };
            }
        }
    }

    /// The exogenous value rides in `y[0]` when `tvtp` is configured: the
    /// plumbing declares it like `weight`, and the model reads one number.
    fn exog_of(&self, y: &[Option<f64>]) -> Option<f64> {
        let at = usize::from(self.cfg.switching().is_some());
        self.cfg
            .tvtp
            .as_ref()
            .and_then(|_| y.get(at).copied().flatten())
    }

    /// The target, `y[0]`, where the model has one.
    fn target_of(&self, y: &[Option<f64>]) -> Option<f64> {
        self.cfg
            .switching()
            .and_then(|_| y.first().copied().flatten())
    }

    /// `Π(t)` from the exogenous value, when `tvtp` is configured; else the
    /// counts' matrix with the counts aged by `lam` ([`Self::transition_aged`]).
    #[cfg(test)]
    fn transition_at(&self, exog: Option<f64>, lam: f64) -> Vec<f64> {
        let mut work = RowWork::default();
        self.transition_at_into(exog, lam, &mut work);
        work.pi
    }

    /// [`Self::transition_at`], written over the working space's `pi`.
    fn transition_at_into(&self, exog: Option<f64>, lam: f64, work: &mut RowWork) {
        let k = self.cfg.k;
        let RowWork {
            pi, terms, exps, ..
        } = work;
        let Some((a, b)) = &self.cfg.tvtp else {
            self.transition_aged_into(lam, pi, terms);
            return;
        };
        let z = exog.filter(|v| v.is_finite()).unwrap_or(0.0);
        pi.clear();
        pi.resize(k * k, 0.0);
        for r in 0..k {
            terms.clear();
            terms.extend((0..k).map(|c| a[r * k + c] + b[r * k + c] * z));
            let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            exps.clear();
            exps.extend(terms.iter().map(|v| (v - top).exp()));
            let sum: f64 = exps.iter().sum();
            for (c, e) in exps.iter().enumerate() {
                pi[r * k + c] = e / sum;
            }
        }
    }

    fn ridge(&self, s: usize) -> f64 {
        let scale = if let Some(c) = self.states.get(s) {
            c.precision_scale()
        } else if let Some(f) = self.factor_states.get(s) {
            f.precision_scale()
        } else if let Some(c) = self.diag_states.get(s) {
            c.precision_scale()
        } else {
            self.spherical_states()[s].precision_scale()
        };
        self.cfg.precision_prior * scale
    }

    /// `C_s + r_s I`'s lower triangle, which the factorization reads
    /// (`SpdFactor::of`); the upper one holds no meaning.
    fn state_matrix(&self, s: usize) -> Vec<f64> {
        let mut m = Vec::new();
        self.state_matrix_into(s, &mut m);
        m
    }

    /// [`Self::state_matrix`], written over `m`.
    fn state_matrix_into(&self, s: usize, m: &mut Vec<f64>) {
        if let Some(st) = self.stabilized() {
            let cov = &self.states[s];
            let d = self.cfg.n_features;
            let (scale, add) = st.shrink_of(cov.n_eff());
            let c = cov.comoments().packed();
            m.clear();
            m.resize(d * d, 0.0);
            if let Some(tt) = st.pooled_tri() {
                // `m·C + T/(W + P₀)`, as `factor_shrunk_plus` forms it.
                let a = 1.0 / (cov.n_eff() + st.prior_rows);
                for i in 0..d {
                    let at = crate::ewcov::row_at(i);
                    for j in 0..=i {
                        m[i * d + j] = scale * c[at + j] + a * tt[at + j];
                    }
                }
                return;
            }
            for i in 0..d {
                let at = crate::ewcov::row_at(i);
                for j in 0..=i {
                    m[i * d + j] = scale * c[at + j];
                }
                match st.prior_tri(s) {
                    None => m[i * d + i] += add(i),
                    // `R·G·R`, as `factor_shrunk_toward` forms it.
                    Some(g) => {
                        let ri = add(i).sqrt();
                        for j in 0..=i {
                            m[i * d + j] += (ri * add(j).sqrt()) * g[at + j];
                        }
                    }
                }
            }
            return;
        }
        Self::matrix_of(&self.cfg, &self.states[s], m);
    }

    /// The state matrix of the state whose accumulator is `cov`, written
    /// over `m`: its ridge is [`Self::ridge`]'s.
    /// Its lower triangle alone, which the factorization reads, into `m`
    /// kept at `d²` ([`crate::LowerTriangle::ridged_lower_into`]).
    fn matrix_of(cfg: &HmmCfg, cov: &EwCov, m: &mut Vec<f64>) {
        let r = cfg.precision_prior * cov.precision_scale();
        cov.comoments().ridged_lower_into(m, r);
    }

    /// `ln fₗ` per state, or `None` when a factorization failed or a density
    /// is not finite: a row past the double's range, or one holding a NaN,
    /// whose quadratic form is NaN in every shape (task 181).
    ///
    /// The Gaussian constant `−(d/2)·ln 2π` is included, so `loglik` is a
    /// density and not a density up to a constant.
    #[cfg(test)]
    fn log_densities(&self, x: &[f64]) -> Option<Vec<f64>> {
        let mut work = RowWork::default();
        let ok = if self.stabilized().is_some() {
            self.log_densities_into::<true>(x, 1.0, &mut work)
        } else {
            self.log_densities_into::<false>(x, 1.0, &mut work)
        };
        ok.then_some(work.logf)
    }

    /// [`Self::log_densities`], written over the working space's `logf`:
    /// whether there is a density. `S`: under stabilized forgetting
    /// ([`Self::stabilized`]); a constant, so today's build of it is
    /// compiled as it was without that. `lam_cov` ages conjugate covariance
    /// weights during `&self` `predict` (1.0 during `step_in`, which ages
    /// them before calling `read_into`).
    fn log_densities_into<const S: bool>(
        &self,
        x: &[f64],
        lam_cov: f64,
        work: &mut RowWork,
    ) -> bool {
        if self.uses_conjugate_covars() {
            return self.conjugate_log_densities_into(x, lam_cov, work);
        }
        let (k, d) = (self.cfg.k, self.cfg.n_features);
        let base = -0.5 * d as f64 * std::f64::consts::TAU.ln();
        let RowWork {
            logf: out,
            delta,
            quad,
            weights,
            shared: m,
            deltas,
            forms,
            shared_work,
            ..
        } = work;
        out.clear();
        out.resize(k, f64::NEG_INFINITY);
        match self.cfg.covariance {
            HmmCovariance::Spherical => {
                let sp_states = self.spherical_states();
                if let Some(st) = self.stabilized().filter(|_| S) {
                    return Self::spherical_stabilized(st, sp_states, x, base, out);
                }
                let df = d as f64;
                for (s, (o, sp)) in out.iter_mut().zip(sp_states).enumerate() {
                    let v = sp.var() + self.ridge(s);
                    let sq = sp.sq_dist(x);
                    *o = base - 0.5 * df * v.ln() - 0.5 * sq / v;
                }
            }
            HmmCovariance::Diagonal => {
                if let Some(st) = self.stabilized().filter(|_| S) {
                    return Self::diag_stabilized(st, &self.diag_states, x, base, out);
                }
                for (s, (o, cov)) in out.iter_mut().zip(&self.diag_states).enumerate() {
                    let r = self.ridge(s);
                    let (mut log_det, mut q) = (0.0, 0.0);
                    for (i, xi) in x.iter().enumerate() {
                        let v = cov.var(i) + r;
                        let dv = cov.deviation(i, *xi);
                        log_det += v.ln();
                        q += dv * dv / v;
                    }
                    *o = base - 0.5 * log_det - 0.5 * q;
                }
            }
            HmmCovariance::Shared => {
                // One matrix, weighted by the states' own weights, and every
                // state's quadratic form against it from one factorization.
                // Each in the row's kept working space, written in full
                // before it is read (task 316): a row allocates nothing.
                weights.clear();
                weights.extend(self.states.iter().map(EwCov::n_eff));
                let total: f64 = weights.iter().sum();
                m.clear();
                m.resize(d * d, 0.0);
                for (s, &w) in weights.iter().enumerate() {
                    let pi = if total > 0.0 {
                        w / total
                    } else {
                        1.0 / k as f64
                    };
                    // The lower triangle, which the factorization reads.
                    let cl = self.states[s].comoments().packed();
                    for i in 0..d {
                        let at = crate::ewcov::row_at(i);
                        for j in 0..=i {
                            m[i * d + j] += pi * cl[at + j];
                        }
                    }
                    for i in 0..d {
                        m[i * d + i] += pi * self.ridge(s);
                    }
                }
                deltas.clear();
                deltas.resize(d * k, 0.0);
                for (s, state) in self.states.iter().enumerate() {
                    for (i, &xi) in x.iter().enumerate() {
                        deltas[s * d + i] = state.deviation(i, xi);
                    }
                }
                // `quad_forms_logdet(m, deltas, d, k)` to the bit: the
                // factor `SpdFactor::of` gives, written over the last row's,
                // and its forms in the kept columns.
                let Some(f) = shared_work.factor(m, d) else {
                    return false;
                };
                f.quad_forms_into(deltas, d, k, quad, forms);
                let log_det = f.log_det();
                shared_work.give(f);
                for (s, o) in out.iter_mut().enumerate() {
                    *o = base - 0.5 * log_det - 0.5 * forms[s];
                }
            }
            HmmCovariance::Full if self.factored() => {
                // Each state's factor is its state ([`EwFactor`]).
                delta.clear();
                delta.resize(d, 0.0);
                for (o, f) in out.iter_mut().zip(&self.factor_states) {
                    for (i, (dv, &xi)) in delta.iter_mut().zip(x).enumerate() {
                        *dv = f.deviation(i, xi);
                    }
                    let (log_det, q) = f.read(delta, quad);
                    *o = base - 0.5 * log_det - 0.5 * q;
                }
            }
            HmmCovariance::Full => {
                delta.clear();
                delta.resize(d, 0.0);
                for (s, o) in out.iter_mut().enumerate() {
                    let cov = &self.states[s];
                    for (i, (dv, &xi)) in delta.iter_mut().zip(x).enumerate() {
                        *dv = cov.deviation(i, xi);
                    }
                    // The cached factor when `ensure_factors` has built it
                    // (the same `SpdFactor::of` on the same matrix, so the
                    // result is bit-identical); otherwise built here, which is
                    // the `&self` predict path and the failure case.
                    let built;
                    let f = match self.factors.peek(s) {
                        Some(f) => f,
                        None => {
                            let Some(f) = SpdFactor::of(&self.state_matrix(s), d) else {
                                return false;
                            };
                            built = f;
                            &built
                        }
                    };
                    // `quad_forms(delta, d, 1)[0]` to the bit, in a kept column.
                    *o = base - 0.5 * f.log_det() - 0.5 * f.quad_form(delta, quad);
                }
            }
        }
        out.iter().all(|v| v.is_finite())
    }

    /// Output slot labels in emission order: `filtered_state<k>`,
    /// `predicted_state<k>`, `state`, `loglik`.
    pub fn labels(k: usize) -> Vec<String> {
        Self::labels_with(k, false)
    }

    /// Output slot labels, appending `smoothed_state<k>` when `smooth` is set.
    pub fn labels_with(k: usize, smooth: bool) -> Vec<String> {
        let mut out: Vec<String> = (0..k).map(|s| format!("filtered_state{s}")).collect();
        out.extend((0..k).map(|s| format!("predicted_state{s}")));
        out.push("state".into());
        out.push("loglik".into());
        if smooth {
            out.extend((0..k).map(|s| format!("smoothed_state{s}")));
        }
        out
    }

    pub fn n_outputs_for(k: usize) -> usize {
        2 * k + 2
    }

    pub fn n_outputs_with(k: usize, smooth: bool) -> usize {
        if smooth { 3 * k + 2 } else { 2 * k + 2 }
    }

    /// Output slot labels with `pred`, the target's prediction, after
    /// `loglik` where the model has a target.
    pub fn labels_full(k: usize, smooth: bool, target: bool) -> Vec<String> {
        let mut out = Self::labels_with(k, false);
        if target {
            out.push("pred".into());
        }
        if smooth {
            out.extend((0..k).map(|s| format!("smoothed_state{s}")));
        }
        out
    }

    /// [`Self::labels_full`]'s length.
    pub fn n_outputs_full(k: usize, smooth: bool, target: bool) -> usize {
        Self::n_outputs_with(k, smooth) + usize::from(target)
    }

    /// The row's outputs. `lam` ages the transition counts as they are read:
    /// `1` from the step, which has aged them already, and the row's decay
    /// from `predict`, which may not. `lam_cov` does the same for conjugate
    /// covariance weights.
    fn read(&self, x: &[f64], exog: Option<f64>, lam: f64, lam_cov: f64) -> Vec<f64> {
        let mut out = Vec::new();
        let mut work = RowWork::default();
        if self.stabilized().is_some() {
            self.read_into::<true>(x, exog, lam, lam_cov, &mut out, &mut work);
        } else {
            self.read_into::<false>(x, exog, lam, lam_cov, &mut out, &mut work);
        }
        out
    }

    /// [`Self::read`], the outputs written over `out`: whether `work` now
    /// holds what the update needs ([`RowWork`]). `S` as in
    /// [`Self::log_densities_into`].
    fn read_into<const S: bool>(
        &self,
        x: &[f64],
        exog: Option<f64>,
        lam: f64,
        lam_cov: f64,
        out: &mut Vec<f64>,
        work: &mut RowWork,
    ) -> bool {
        let k = self.cfg.k;
        let smooth = self.smoother().is_some();
        let n_out = Self::n_outputs_with(k, smooth);
        let nan = |out: &mut Vec<f64>| {
            out.clear();
            out.resize(n_out, f64::NAN);
        };
        if !self.seeded {
            nan(out);
            return false;
        }
        self.transition_at_into(exog, lam, work);
        if !self.log_densities_into::<S>(x, lam_cov, work) {
            nan(out);
            return false;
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
        // `p̃ₗ = Σₖ pₖ Πₖₗ`.
        pred.clear();
        pred.resize(k, 0.0);
        for (kk, &pk) in self.p.iter().enumerate() {
            for (l, o) in pred.iter_mut().enumerate() {
                *o += pk * pi[kk * k + l];
            }
        }
        // `ln Σ p̃ f` about the maximum, so a very small density does not
        // underflow to `-inf` before the sum.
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
            return false;
        }
        exps.clear();
        exps.extend(terms.iter().map(|v| (v - top).exp()));
        let z: f64 = exps.iter().sum();
        let loglik = top + z.ln();
        post.clear();
        post.extend(exps.iter().map(|e| e / z));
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
        if let Some(sm) = self.smoother() {
            // Scaled about the largest density among the states the chain
            // can reach on this row, each at most 1: a state it cannot reach
            // reads in the backward pass only for states the filter gives
            // nothing, so its value moves no smoothed posterior, where a
            // scale it set left every reachable state 0 past 745 nats
            // (review 584, M2-8).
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
        // `min_weight` gates what is *reported*, never what is learned: a
        // gated row still moves the filter, as it does in every other model
        // here. Returning `None` instead withheld the row from the update
        // and counted it as a solve failure, so under decay a filter whose
        // `n_eff` plateaued below `min_weight` never learned at all.
        if self.n_eff < self.cfg.min_weight {
            nan(out);
        }
        true
    }

    /// Seed the states from the buffer, `kmeans`' recipe: choose centres
    /// under `seed_rule`, then replay the buffer through them as hard
    /// assignments so each state starts with real moments. Distances are in
    /// units of each feature's spread over the buffer ([`spread_metric`])
    /// where the configuration says so, and in the features' own otherwise;
    /// the moments are the raw rows' either way. Each `lloyd` run
    /// that stopped at its cap short of a fixed point is counted in
    /// `solve_failures`, as `kmeans` counts them.
    fn seed(&mut self) {
        let (k, d) = (self.cfg.k, self.cfg.n_features);
        let rows: Vec<Vec<f64>> = self.buffer.iter().map(|(x, _)| x.clone()).collect();
        let w: Vec<f64> = self.buffer.iter().map(|(_, w)| *w).collect();
        let mw = if self.cfg.seed_spread() {
            spread_metric(&rows, &w, d)
        } else {
            vec![1.0; d]
        };
        let Some((centres, cap_hits)) =
            seed_centres(&rows, &w, k, self.cfg.seed_rule, self.cfg.seed, true, &mw)
        else {
            return;
        };
        self.solve_failures += cap_hits;
        let buffered = std::mem::take(&mut self.buffer);
        for (x, wi) in &buffered {
            let mut best = 0;
            let mut best_d = f64::INFINITY;
            for (s, c) in centres.iter().enumerate() {
                let dist = dist2(c, x, &mw);
                if dist < best_d {
                    best_d = dist;
                    best = s;
                }
            }
            if let Some(state) = self.states.get_mut(best) {
                state.update(x, 1.0, *wi);
            } else if let Some(state) = self.diag_states.get_mut(best) {
                state.update(x, 1.0, *wi);
            } else {
                self.spherical_states_mut()[best].update(x, 1.0, *wi);
            }
            if let Some(g) = self.data_w_mut().get_mut(best) {
                *g += *wi;
            }
        }
        self.seeded = true;
        if self.stabilized.is_some() {
            self.seed_stabilized();
        }
        self.factors.clear();
        self.take_up_factors();
    }

    /// The factor a row of clock `d_clock` ages the transition counts by
    /// before reading them: its decay where transition counts learn, and `1`
    /// where they do not, which never ages them.
    fn counts_lam(&self, d_clock: f64) -> f64 {
        if self.cfg.effective_params().t {
            self.cfg.decay.factor(d_clock)
        } else {
            1.0
        }
    }

    /// The factor a row of clock `d_clock` ages conjugate covariance weights by
    /// during `&self` `predict` (`1` outside conjugate mode).
    fn cov_lam(&self, d_clock: f64) -> f64 {
        if self.uses_conjugate_covars() {
            self.cfg.decay.factor(d_clock)
        } else {
            1.0
        }
    }

    /// Age every state over a row it does not learn: a zero-weight update,
    /// which moves no mean and no co-moment and ages the weights by `lam`.
    fn age_states(&mut self, x: &[f64], lam: f64) {
        for f in self.factor_states.iter_mut() {
            f.age(lam);
        }
        for s in self.states.iter_mut() {
            s.update(x, lam, 0.0);
        }
        for s in self.diag_states.iter_mut() {
            s.update(x, lam, 0.0);
        }
        for s in self.spherical_states_mut().iter_mut() {
            s.update(x, lam, 0.0);
        }
    }

    /// Age state weights alone (`decay`), leaving covariances and prior scales
    /// bit-equal. Used when means learn with covariances frozen, and before
    /// reading under conjugate covariance priors.
    fn decay_state_weights(&mut self, lam: f64) {
        for s in self.states.iter_mut() {
            s.decay(lam);
        }
        for s in self.diag_states.iter_mut() {
            s.decay(lam);
        }
        for s in self.spherical_states_mut().iter_mut() {
            s.decay(lam);
        }
    }

    /// Update state accumulators on a learned row according to `(learn_m, learn_c)`.
    fn update_states(&mut self, x: &[f64], lam: f64, weight: f64, work: &mut RowWork) {
        let eff = self.cfg.effective_params();
        match (eff.m, eff.c) {
            (true, true) => {
                for (s, cov) in self.states.iter_mut().enumerate() {
                    cov.update(x, lam, weight * work.post[s]);
                }
                for (s, cov) in self.diag_states.iter_mut().enumerate() {
                    cov.update(x, lam, weight * work.post[s]);
                }
                for (s, cov) in self.spherical_states_mut().iter_mut().enumerate() {
                    cov.update(x, lam, weight * work.post[s]);
                }
                let prior = self.cfg.precision_prior;
                for (s, f) in self.factor_states.iter_mut().enumerate() {
                    if !f.update(x, lam, weight * work.post[s], prior, &mut work.delta) {
                        self.solve_failures += 1;
                    }
                }
            }
            (true, false) => {
                for (s, cov) in self.states.iter_mut().enumerate() {
                    cov.update_mean_only(x, lam, weight * work.post[s]);
                }
                for (s, cov) in self.diag_states.iter_mut().enumerate() {
                    cov.update_mean_only(x, lam, weight * work.post[s]);
                }
                for (s, cov) in self.spherical_states_mut().iter_mut().enumerate() {
                    cov.update_mean_only(x, lam, weight * work.post[s]);
                }
            }
            (false, true) => {
                for (s, cov) in self.states.iter_mut().enumerate() {
                    cov.update_cov_only(x, lam, weight * work.post[s]);
                }
                for (s, cov) in self.diag_states.iter_mut().enumerate() {
                    cov.update_cov_only(x, lam, weight * work.post[s]);
                }
                for (s, cov) in self.spherical_states_mut().iter_mut().enumerate() {
                    cov.update_cov_only(x, lam, weight * work.post[s]);
                }
            }
            (false, false) => {}
        }
    }

    /// Add a learned row's filtered joint, `ξ(k, l) ∝ pₖ Πₖₗ fₗ`, to the
    /// counts, from what its read left in the working space. The densities
    /// are read about the largest of all the states, and where the chain
    /// cannot reach that one (transitions of exactly 0) the joint can fall
    /// out of the doubles while the row has a posterior, which is read about
    /// the largest term it has. The joint is then `ξ(k, l) = P(l | x) pₖ Πₖₗ
    /// / p̃ₗ`, the same number: a row the filter learns counts by its weight.
    #[inline]
    fn learn_counts(&mut self, weight: f64, work: &mut RowWork) {
        let k = self.cfg.k;
        let RowWork {
            pi,
            pred,
            logf,
            post,
            exps: scaled,
            joint,
            ..
        } = work;
        let top = logf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        scaled.clear();
        scaled.extend(logf.iter().map(|v| (v - top).exp()));
        joint.clear();
        joint.resize(k * k, 0.0);
        let mut z = 0.0;
        for kk in 0..k {
            for l in 0..k {
                let v = self.p[kk] * pi[kk * k + l] * scaled[l];
                joint[kk * k + l] = v;
                z += v;
            }
        }
        if z >= f64::MIN_POSITIVE {
            for (a, j) in self.a.iter_mut().zip(joint.iter()) {
                *a += weight * j / z;
            }
            return;
        }
        for kk in 0..k {
            for l in (0..k).filter(|&l| pred[l] > 0.0) {
                let from = self.p[kk] * pi[kk * k + l] / pred[l];
                self.a[kk * k + l] += weight * post[l] * from;
            }
        }
    }

    /// A usable row's step, in the working space ([`RowWork`]).
    fn step_in(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut crate::Step,
        work: &mut RowWork,
    ) {
        let eff = self.cfg.effective_params();
        let conjugate = self.uses_conjugate_covars();
        self.ensure_factors();
        let lam = self.cfg.decay.factor(d_clock);
        // The chain as the row's clock leaves it: the counts decay over the
        // clock since the last row before `Π` is read, on every row, so a
        // zero-weight row ages them as the gap it sits in would and the next
        // row reads what it would were that row not there (hard rule 9).
        if eff.t {
            self.a.iter_mut().for_each(|v| *v *= lam);
        }
        // Under conjugate covariance priors, age weights before the read (as
        // stabilized forgetting does) so a zero-weight row and the gap it sits
        // in read identically against the non-decaying prior.
        if conjugate && self.seeded {
            self.decay_state_weights(lam);
            self.data_w_mut().iter_mut().for_each(|g| *g *= lam);
        }
        let read = self.read_into::<false>(x, self.exog_of(y), 1.0, 1.0, &mut out.pred, work);
        out.n_eff = self.n_eff;
        out.extra = None;
        // The warm-up rows age as `n_eff` does, so the states the replay seeds
        // weigh what `n_eff` does.
        for (_, w) in &mut self.buffer {
            *w *= lam;
        }
        if weight <= 0.0 {
            let emitted_ok = self.seeded && read && self.smoothed_read(&out.pred);
            self.n_eff *= lam;
            if !conjugate {
                if eff.c {
                    self.age_states(x, lam);
                    self.factors.clear();
                } else if eff.m {
                    self.decay_state_weights(lam);
                }
            }
            if let Some(sm) = self.smoother_mut() {
                sm.zero_weight(emitted_ok);
            }
            return;
        }
        // A warm-up over a span of the clock: its cap was checked atomically
        // in `step_into` before any state mutated.
        let span = self.cfg.warm_clock.zip(self.row_stamp);
        let before = self.n_eff;
        self.n_eff = lam * before + weight;
        if !self.seeded {
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            self.buffer.push((x.to_vec(), weight));
            let due = match span {
                Some((d, now)) => {
                    start_due(&mut self.warm_first, now, d, self.buffer.len(), self.cfg.k)
                }
                None => self.buffer.len() >= self.cfg.warm_rows,
            };
            if span.is_some() {
                let (bytes, cap) = (self.warm_bytes(self.buffer.len()), self.warm_cap());
                self.held_cap().note(bytes, cap);
            }
            if due {
                self.seed();
            }
            return;
        }
        if !read {
            self.solve_failures += 1;
            self.n_eff = lam * before;
            if !conjugate {
                if eff.c {
                    self.age_states(x, lam);
                    self.factors.clear();
                } else if eff.m {
                    self.decay_state_weights(lam);
                }
            }
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            return;
        }
        if eff.t {
            self.learn_counts(weight, work);
        }
        if conjugate {
            for (g, &p) in self.data_w_mut().iter_mut().zip(&work.post) {
                *g += weight * p;
            }
            self.update_states(x, 1.0, weight, work);
            self.factors.clear();
        } else if eff.m || eff.c {
            self.update_states(x, lam, weight, work);
            if eff.c {
                self.factors.clear();
            }
        }
        let emitted_ok = self.smoothed_read(&out.pred);
        self.smooth_advance(work, emitted_ok);
        // The posterior is the next row's `p`, and the `p` it replaces the
        // next row's buffer.
        std::mem::swap(&mut self.p, &mut work.post);
    }

    /// [`Self::step_in`] under stabilized forgetting, the states seeded and
    /// covariances learned ([`Self::stabilized`]): they age before the read
    /// and learn the row at `λ = 1` after it.
    #[inline(never)]
    fn step_in_stabilized(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut crate::Step,
        work: &mut RowWork,
    ) {
        let eff = self.cfg.effective_params();
        debug_assert!(self.seeded && eff.c && self.buffer.is_empty());
        let lam = self.cfg.decay.factor(d_clock);
        let saved = self.age_stabilized(lam, work, weight <= 0.0);
        self.ensure_factors_stabilized();
        if eff.t {
            self.a.iter_mut().for_each(|v| *v *= lam);
        }
        let read = self.read_into::<true>(x, self.exog_of(y), 1.0, 1.0, &mut out.pred, work);
        if saved.is_some() {
            self.restore_stabilized(saved);
        }
        out.n_eff = self.n_eff;
        out.extra = None;
        if weight <= 0.0 {
            let emitted_ok = read && self.smoothed_read(&out.pred);
            self.n_eff *= lam;
            self.observe_stabilized(d_clock, 0.0);
            self.factors.clear();
            if let Some(sm) = self.smoother_mut() {
                sm.zero_weight(emitted_ok);
            }
            return;
        }
        let before = self.n_eff;
        self.n_eff = lam * before + weight;
        if !read {
            self.solve_failures += 1;
            self.n_eff = lam * before;
            self.observe_stabilized(d_clock, 0.0);
            self.factors.clear();
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            return;
        }
        if eff.t {
            self.learn_counts(weight, work);
        }
        self.learn_stabilized(x, weight, d_clock, work);
        let emitted_ok = self.smoothed_read(&out.pred);
        self.smooth_advance(work, emitted_ok);
        // The posterior is the next row's `p`, and the `p` it replaces the
        // next row's buffer.
        std::mem::swap(&mut self.p, &mut work.post);
    }
}

/// The metric the start parts its rows `x` of weights `w` in: `1/vⱼ` a
/// feature, `vⱼ` its weighted variance over them, so that no feature's unit
/// decides the states. A feature that is one number over the rows of any
/// weight, or whose variance or its inverse is no double, tells no states
/// apart and has 0. The variance is read from the first row of
/// weight, so that one number leaves exactly none.
fn spread_metric(x: &[Vec<f64>], w: &[f64], d: usize) -> Vec<f64> {
    let total: f64 = w.iter().sum();
    let mean = |f: &dyn Fn(&[f64]) -> f64| {
        let terms = x.iter().zip(w).map(|(x, w)| w * f(x));
        terms.sum::<f64>() / total
    };
    (0..d)
        .map(|j| {
            let from = x.iter().zip(w).find(|(_, w)| **w > 0.0);
            let from = from.map_or(0.0, |(x, _)| x[j]);
            let m = mean(&|x| x[j] - from);
            let v = mean(&|x| (x[j] - from - m) * (x[j] - from - m));
            let inverse = 1.0 / v;
            if v.is_finite() && inverse.is_finite() {
                inverse
            } else {
                0.0
            }
        })
        .collect()
}

/// What a zero-weight row's move before its read changed, put back after
/// it ([`Hmm::age_stabilized`]).
struct Transient {
    factors: Vec<EwFactor>,
    held: Vec<f64>,
    held_corr: Vec<f64>,
    drift: f64,
}

/// Stabilized forgetting's steps ([`Stabilized`]).
impl Hmm {
    /// `ŝ` from the states' variances, pooled by their weights, and `V`
    /// their total weight. `comoments`: a factor form's states' co-moments
    /// ([`EwFactor::comoments_under`]), read in place of states it does not
    /// keep.
    fn seed_stabilized_with(&mut self, comoments: &[Vec<f64>]) {
        let spherical = matches!(self.cfg.covariance, HmmCovariance::Spherical);
        let d = self.cfg.n_features;
        let stab_d = if spherical { 1 } else { d };
        let mut pooled = vec![0.0; stab_d];
        let wants_cross = self.stabilized.as_deref().is_some_and(Stabilized::pooled);
        let mut cross = vec![
            0.0;
            if wants_cross {
                stabilized::strict_at(d)
            } else {
                0
            }
        ];
        // `w·C` off the diagonal into `cross`, `C` packed as an accumulator
        // packs it.
        let add_cross = |cross: &mut [f64], w: f64, c: &[f64]| {
            if cross.is_empty() {
                return;
            }
            for i in 1..d {
                let (at, ct) = (stabilized::strict_at(i), crate::ewcov::row_at(i));
                for j in 0..i {
                    cross[at + j] += w * c[ct + j];
                }
            }
        };
        let mut total = 0.0;
        let shape = self.stabilized.as_deref().and_then(Stabilized::shape);
        let unit = |s: usize, i: usize, v: f64| match shape {
            Some(g) => v / g.diag(s)[i],
            None => v,
        };
        if spherical {
            for (s, sp) in self.spherical_states().iter().enumerate() {
                let w = sp.n_eff();
                if w > 0.0 {
                    pooled[0] += w * unit(s, 0, sp.var());
                    total += w;
                }
            }
        } else {
            for s in 0..self.cfg.k {
                // A state of no weight adds nothing to the pool, where `0·∞`
                // would add a NaN (review 2026-11-23, HMM-1).
                let w = match (self.states.get(s), comoments.get(s)) {
                    (Some(c), _) if c.n_eff() == 0.0 => 0.0,
                    (None, Some(_)) if self.factor_states[s].n_eff() == 0.0 => 0.0,
                    (None, None) if self.diag_states[s].n_eff() == 0.0 => 0.0,
                    (Some(c), _) => {
                        for (p, i) in pooled.iter_mut().zip(0..d) {
                            *p += c.n_eff() * unit(s, i, c.var(i));
                        }
                        add_cross(&mut cross, c.n_eff(), c.comoments().packed());
                        c.n_eff()
                    }
                    (None, Some(c)) => {
                        let w = self.factor_states[s].n_eff();
                        for (p, i) in pooled.iter_mut().zip(0..d) {
                            let v = crate::solve::clamp_rounding(c[crate::ewcov::row_at(i) + i]);
                            *p += w * unit(s, i, v);
                        }
                        add_cross(&mut cross, w, c);
                        w
                    }
                    (None, None) => {
                        let c = &self.diag_states[s];
                        for (p, i) in pooled.iter_mut().zip(0..d) {
                            *p += c.n_eff() * unit(s, i, c.var(i));
                        }
                        c.n_eff()
                    }
                };
                total += w;
            }
        }
        if total > 0.0 {
            pooled.iter_mut().for_each(|p| *p /= total);
            cross.iter_mut().for_each(|p| *p /= total);
        }
        if let Some(st) = self.stabilized.as_deref_mut() {
            st.seed_with(&pooled, &cross, total);
        }
    }

    /// [`Self::seed_stabilized_with`] from the states the model keeps.
    fn seed_stabilized(&mut self) {
        self.seed_stabilized_with(&[]);
    }

    /// A state of schema 69 or earlier under `full` or `diag` that learns,
    /// which kept no prior, put under one worth `p0` rows: seeded from its
    /// states as the seeding seeds it, where they are seeded. A factor form
    /// held under the ridge is read back as its co-moments, `σ·L Lᵀ` less
    /// the ridge it has reached, and taken up again under the prior, every
    /// coordinate at its target.
    fn stabilize_loaded(&mut self, p0: f64) {
        let d = self.cfg.n_features;
        // The shape a build before kept, so such a state reads on as it
        // did: none for the same diagonal in every state
        // ([`Shape::kept_before`]).
        let st = Stabilized::new(
            p0,
            d,
            self.cfg.decay,
            self.cfg.precision_prior,
            self.cfg.prior_shape().filter(Shape::kept_before),
        );
        // Seeded from its states as the seeding seeds it: under the pooled
        // target where this build would take one.
        let pooled = matches!(self.cfg.covariance, HmmCovariance::Full) && st.shape().is_none();
        self.stabilized = Some(Box::new(if pooled { st.with_pooled() } else { st }));
        if !self.seeded {
            return;
        }
        let prior = self.cfg.precision_prior;
        let comoments: Vec<Vec<f64>> = self
            .factor_states
            .iter()
            .map(|f| f.comoments_under(prior * f.precision_scale()))
            .collect();
        self.seed_stabilized_with(&comoments);
        let Self {
            factor_states,
            stabilized,
            factors,
            ..
        } = self;
        let Some(st) = stabilized.as_deref_mut() else {
            return;
        };
        if factor_states.is_empty() {
            return;
        }
        st.hold_all();
        let shaped = st.prior_tri(0).is_some();
        for (s, (f, c)) in factor_states.iter_mut().zip(&comoments).enumerate() {
            match shaped.then_some(()) {
                None => {
                    let (m, add) = st.shrink(f.n_eff());
                    f.retake_stabilized(c, m, add, &mut factors.work);
                }
                Some(_) => {
                    let (m, r, g) = st.shrink_roots(f.n_eff(), s);
                    f.retake_stabilized_shaped(c, m, r, g, &mut factors.work);
                }
            }
        }
        factors.work.drop_spares();
    }

    /// The row's decay, before its read: every state's weight by `λ`; in
    /// the factor form each matrix's scale with it and the factored prior,
    /// and, where any coordinate's prior is then more than `τ` from its
    /// target, every coordinate moved to `1 + τ/2` of it in every state by
    /// one factorization a state ([`EwFactor::shift_prior`]; to the target
    /// itself where a state's scale left the normal range and it started
    /// again at its prior).
    ///
    /// Where `transient` (a row of weight 0) the moves serve its read
    /// alone: the states and `f` as they stood before them are handed back
    /// for the caller to put back after the read, so a zero-weight row
    /// leaves the factors as the gap it sits in would, to rounding (hard
    /// rule 9). A row that starts a state again keeps them.
    #[inline(never)]
    fn age_stabilized(
        &mut self,
        lam: f64,
        work: &mut RowWork,
        transient: bool,
    ) -> Option<Transient> {
        // `update(x, lam, 0)`'s numbers, to the bit, in `O(1)`: the weight
        // ages and `a = λW/λW = 1` moves nothing else.
        for s in self.states.iter_mut() {
            s.decay(lam);
        }
        for s in self.diag_states.iter_mut() {
            s.decay(lam);
        }
        for s in self.spherical_states_mut().iter_mut() {
            s.decay(lam);
        }
        self.factors.clear();
        if !self.factored() {
            return None;
        }
        let st = self.stabilized.as_deref_mut()?;
        let p0 = st.prior_rows;
        // A state that starts again at its prior holds all of it, so every
        // coordinate is moved to its target in the others (rare: a gap of a
        // thousand half-lives).
        let all = self.factor_states.iter().any(|f| f.ages_out(lam, p0));
        // A restart is at the target itself, which `settle_all(all)` then
        // moves every coordinate to: under the pooled target its `R`.
        if all {
            st.refresh_corr();
        }
        let restarts: Vec<bool> = self
            .factor_states
            .iter_mut()
            .enumerate()
            .map(|(s, f)| f.age_stabilized(lam, p0, st.psi(), st.prior_tri(s)))
            .filter(|_| all)
            .collect();
        let (all, due) = st.age(lam, all);
        let saved = (transient && !all && due).then(|| Transient {
            factors: self.factor_states.clone(),
            held: st.held.clone(),
            held_corr: st.held_corr.clone(),
            drift: st.drift(),
        });
        // Every coordinate at once, by one factorization a state, whenever
        // any is due.
        if due {
            st.settle_all(all);
            for (s, f) in self.factor_states.iter_mut().enumerate() {
                let restarted = restarts.get(s).copied().unwrap_or(false);
                if restarted {
                    continue;
                }
                let fw = &mut self.factors.work;
                let moved = match st.moved_tris(s) {
                    None => f.shift_prior(st.moves(), p0, &mut work.delta, fw),
                    Some(g) => f.shift_prior_shaped(st.roots(), g, p0, &mut work.delta, fw),
                };
                if !moved {
                    f.restart_at_prior(&st.held, 1.0 / (f.n_eff() + p0), st.held_tri(s));
                    // Counted where the restart is kept: moves handed back
                    // are made again by the next learned row, which counts
                    // its own failure (review 2026-11-23, HMM-4).
                    if saved.is_none() {
                        self.solve_failures += 1;
                    }
                }
            }
        }
        saved
    }

    /// What [`Self::age_stabilized`] handed back, put back.
    #[inline(never)]
    fn restore_stabilized(&mut self, saved: Option<Transient>) {
        if let (Some(t), Some(st)) = (saved, self.stabilized.as_deref_mut()) {
            self.factor_states = t.factors;
            st.put_back(t.held, t.held_corr, t.drift);
        }
    }

    /// The `diag` states' log densities under stabilized forgetting, each
    /// variance `(W·v + P₀ψ)/(W + P₀)`, into `out`: whether all are finite.
    #[inline(never)]
    fn diag_stabilized(
        st: &Stabilized,
        states: &[EwCovDiag],
        x: &[f64],
        base: f64,
        out: &mut [f64],
    ) -> bool {
        let (p0, psi) = (st.prior_rows, st.psi());
        if let Some(shape) = st.shape() {
            // Each state's prior variance is its given one, rescaled.
            for (s, (o, cov)) in out.iter_mut().zip(states).enumerate() {
                let t = cov.n_eff() + p0;
                let (m, a) = (cov.n_eff() / t, p0 / t);
                let g = shape.diag(s);
                let (mut log_det, mut q) = (0.0, 0.0);
                for (i, xi) in x.iter().enumerate() {
                    let v = m * cov.var(i) + a * (psi[i] * g[i]);
                    let dv = cov.deviation(i, *xi);
                    log_det += v.ln();
                    q += dv * dv / v;
                }
                *o = base - 0.5 * log_det - 0.5 * q;
            }
            return out.iter().all(|v| v.is_finite());
        }
        for (o, cov) in out.iter_mut().zip(states) {
            let t = cov.n_eff() + p0;
            let (m, a) = (cov.n_eff() / t, p0 / t);
            let (mut log_det, mut q) = (0.0, 0.0);
            for (i, xi) in x.iter().enumerate() {
                let v = m * cov.var(i) + a * psi[i];
                let dv = cov.deviation(i, *xi);
                log_det += v.ln();
                q += dv * dv / v;
            }
            *o = base - 0.5 * log_det - 0.5 * q;
        }
        out.iter().all(|v| v.is_finite())
    }

    /// [`Self::ensure_factors`] under stabilized forgetting.
    fn ensure_factors_stabilized(&mut self) {
        if !self.seeded || !matches!(self.cfg.covariance, HmmCovariance::Full) {
            return;
        }
        self.take_up_factors();
        if self.factored() {
            return;
        }
        let (k, d) = (self.cfg.k, self.cfg.n_features);
        let Self {
            states,
            factors,
            stabilized,
            ..
        } = self;
        if let Some(st) = stabilized.as_deref_mut() {
            Self::factors_stabilized(st, states, factors, k, d);
        }
    }

    /// The `full` states' factors in co-moments under stabilized
    /// forgetting, each of `(W·C + P₀Ψ)/(W + P₀)`.
    #[inline(never)]
    fn factors_stabilized(
        st: &mut Stabilized,
        states: &[EwCov],
        factors: &mut Factors,
        k: usize,
        d: usize,
    ) {
        if st.pooled_tri().is_some() {
            return Self::factors_stabilized_pooled(st, states, factors, k, d);
        }
        if st.prior_tri(0).is_some() {
            return Self::factors_stabilized_shaped(st, states, factors, k, d);
        }
        for (s, cov) in states.iter().enumerate() {
            if factors.peek(s).is_none() {
                let (m, add) = st.shrink(cov.n_eff());
                let f = factors
                    .work
                    .factor_shrunk(cov.comoments().packed(), m, add, d);
                factors.set(s, k, f);
            }
        }
    }

    /// [`Self::factors_stabilized`] under the pooled target: each state's
    /// factor of `m·C + T/(W + P₀)`, `T = P₀·Ψ`.
    #[inline(never)]
    fn factors_stabilized_pooled(
        st: &Stabilized,
        states: &[EwCov],
        factors: &mut Factors,
        k: usize,
        d: usize,
    ) {
        let tt = st.pooled_tri().unwrap_or(&[]);
        for (s, cov) in states.iter().enumerate() {
            if factors.peek(s).is_none() {
                let t = cov.n_eff() + st.prior_rows;
                let f = factors.work.factor_shrunk_plus(
                    cov.comoments().packed(),
                    cov.n_eff() / t,
                    1.0 / t,
                    tt,
                    d,
                );
                factors.set(s, k, f);
            }
        }
    }

    /// [`Self::factors_stabilized`] under a shape: each state's factor of
    /// `(W·C + P₀·R·G_s·R)/(W + P₀)`, `R = diag(√ψ)`.
    #[inline(never)]
    fn factors_stabilized_shaped(
        st: &mut Stabilized,
        states: &[EwCov],
        factors: &mut Factors,
        k: usize,
        d: usize,
    ) {
        for (s, cov) in states.iter().enumerate() {
            if factors.peek(s).is_none() {
                let c = cov.comoments().packed();
                let (m, r, g) = st.shrink_roots(cov.n_eff(), s);
                let f = factors.work.factor_shrunk_toward(c, m, r, g, d);
                factors.set(s, k, f);
            }
        }
    }

    /// A row that teaches the states nothing: `V` decays.
    fn observe_stabilized(&mut self, d_clock: f64, w: f64) {
        if let Some(st) = self.stabilized.as_deref_mut() {
            st.observe(d_clock, w, &[]);
            debug_assert!(w == 0.0);
        }
    }

    /// A learned row under stabilized forgetting, its states aged already
    /// ([`Self::age_stabilized`]): each state learns it at `λ = 1` and
    /// weight `w·pₗ`, and `ŝ` takes the row's squared deviations from the
    /// means before it.
    #[inline(never)]
    fn learn_stabilized(&mut self, x: &[f64], weight: f64, d_clock: f64, work: &mut RowWork) {
        let Some(mut st) = self.stabilized.take() else {
            return;
        };
        let post = &work.post;
        let spherical = matches!(self.cfg.covariance, HmmCovariance::Spherical);
        let mut e = std::mem::take(&mut st.e);
        e.clear();
        e.resize(if spherical { 1 } else { x.len() }, 0.0);
        // A state the row is not in adds nothing, where `0·∞` would add a
        // NaN (review 2026-11-23, HMM-1); a sum past the doubles is refused
        // by `observe`.
        fn add(e: &mut [f64], x: &[f64], p: f64, dev: impl Fn(usize, f64) -> f64) {
            if p == 0.0 {
                return;
            }
            for (i, (ei, &xi)) in e.iter_mut().zip(x).enumerate() {
                let dv = dev(i, xi);
                *ei += p * dv * dv;
            }
        }
        if spherical {
            // Each feature's squared deviation, winsorized as `observe`
            // winsorizes a coordinate, then their mean: the scalar `ψ` is
            // every feature's variance.
            let shape = st.shape();
            let ec = &mut work.delta;
            ec.clear();
            ec.resize(x.len(), 0.0);
            for (s, (&p, sp)) in post.iter().zip(self.spherical_states()).enumerate() {
                if p == 0.0 {
                    continue;
                }
                let g = shape.map_or(1.0, |sh| sh.diag(s)[0]);
                for (i, (ei, &xi)) in ec.iter_mut().zip(x).enumerate() {
                    let dv = sp.deviation(i, xi);
                    *ei += p * (dv * dv / g);
                }
            }
            let cap = stabilized::CAP * st.psi()[0];
            let held = st.scale().1 > 0.0 && st.bounded();
            #[cfg(test)]
            let held = held && !stabilized::unbounded();
            let sum: f64 = ec
                .iter()
                .map(|&v| if held && v > cap { cap } else { v })
                .sum();
            e[0] = sum / x.len() as f64;
        } else if st.pooled() {
            // `e` and the cross products `E` off the diagonal, from each
            // state's deviations.
            let d = x.len();
            let mut eo = std::mem::take(&mut st.eo);
            eo.clear();
            eo.resize(stabilized::strict_at(d), 0.0);
            let dv = &mut work.delta;
            for (s, &p) in post.iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                dv.clear();
                match (self.states.get(s), self.factor_states.get(s)) {
                    (Some(c), _) => {
                        dv.extend(x.iter().enumerate().map(|(i, &xi)| c.deviation(i, xi)))
                    }
                    (None, Some(f)) => {
                        dv.extend(x.iter().enumerate().map(|(i, &xi)| f.deviation(i, xi)))
                    }
                    (None, None) => continue,
                }
                for i in 0..d {
                    let pi = p * dv[i];
                    e[i] += pi * dv[i];
                    let at = stabilized::strict_at(i);
                    for (o, &dj) in eo[at..at + i].iter_mut().zip(&dv[..i]) {
                        *o += pi * dj;
                    }
                }
            }
            st.eo = eo;
        } else {
            match st.shape() {
                None => {
                    for (s, &p) in post.iter().enumerate() {
                        match (self.states.get(s), self.factor_states.get(s)) {
                            (Some(c), _) => add(&mut e, x, p, |i, xi| c.deviation(i, xi)),
                            (None, Some(f)) => add(&mut e, x, p, |i, xi| f.deviation(i, xi)),
                            (None, None) => {
                                let c = &self.diag_states[s];
                                add(&mut e, x, p, |i, xi| c.deviation(i, xi))
                            }
                        }
                    }
                }
                // Under a shape, each state's squared deviations in units of
                // its given variances.
                Some(shape) => {
                    fn add_in(
                        e: &mut [f64],
                        x: &[f64],
                        p: f64,
                        g: &[f64],
                        dev: impl Fn(usize, f64) -> f64,
                    ) {
                        if p == 0.0 {
                            return;
                        }
                        for (i, ((ei, &xi), &gi)) in e.iter_mut().zip(x).zip(g).enumerate() {
                            let dv = dev(i, xi);
                            *ei += p * (dv * dv / gi);
                        }
                    }
                    for (s, &p) in post.iter().enumerate() {
                        let g = shape.diag(s);
                        match (self.states.get(s), self.factor_states.get(s)) {
                            (Some(c), _) => add_in(&mut e, x, p, g, |i, xi| c.deviation(i, xi)),
                            (None, Some(f)) => add_in(&mut e, x, p, g, |i, xi| f.deviation(i, xi)),
                            (None, None) => {
                                let c = &self.diag_states[s];
                                add_in(&mut e, x, p, g, |i, xi| c.deviation(i, xi))
                            }
                        }
                    }
                }
            }
        }
        let learn_m = self.cfg.effective_params().m;
        if learn_m {
            for (s, cov) in self.states.iter_mut().enumerate() {
                cov.update(x, 1.0, weight * post[s]);
            }
            for (s, cov) in self.diag_states.iter_mut().enumerate() {
                cov.update(x, 1.0, weight * post[s]);
            }
            for (s, sp) in self.spherical_states_mut().iter_mut().enumerate() {
                sp.update(x, 1.0, weight * post[s]);
            }
            let p0 = st.prior_rows;
            for (s, f) in self.factor_states.iter_mut().enumerate() {
                let prior = (&st.held[..], st.held_tri(s));
                if !f.update_stabilized(x, weight * post[s], p0, prior, &mut work.delta) {
                    self.solve_failures += 1;
                }
            }
        } else {
            for (s, cov) in self.states.iter_mut().enumerate() {
                cov.update_cov_only(x, 1.0, weight * post[s]);
            }
            for (s, cov) in self.diag_states.iter_mut().enumerate() {
                cov.update_cov_only(x, 1.0, weight * post[s]);
            }
            for (s, sp) in self.spherical_states_mut().iter_mut().enumerate() {
                sp.update_cov_only(x, 1.0, weight * post[s]);
            }
        }
        st.observe(d_clock, weight, &e);
        st.e = e;
        self.stabilized = Some(st);
        self.factors.clear();
    }

    /// `predict` under stabilized forgetting: the step's read, on a copy
    /// aged as the step ages the states before it.
    fn predict_stabilized(&self, x: &[f64], exog: Option<f64>, d_clock: f64) -> crate::Step {
        let mut c = self.clone();
        let lam = self.cfg.decay.factor(d_clock);
        c.age_stabilized(lam, &mut RowWork::default(), false);
        c.ensure_factors_stabilized();
        crate::Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: c.read(x, exog, self.counts_lam(d_clock), 1.0),
            n_eff: self.n_eff,
            extra: None,
        }
    }
    /// Set `smooth_span`'s exact nanosecond length for temporal clocks.
    pub fn span_set_ns(&mut self, ns: Option<i128>) {
        if let Some(sm) = self.smoother_mut() {
            sm.set_span_ns(ns);
        }
    }

    /// Close every open `smooth_span` observation whose stamp `now` is at
    /// least `smooth_span - delay` (or `len_ns` in exact nanoseconds on a
    /// temporal clock) past.
    pub fn span_close_at_ns(&mut self, now: crate::Stamp, delay: f64, len_ns: Option<i128>) {
        if let Some(sm) = self.smoother_mut()
            && let Some(span) = sm.span()
        {
            sm.close(now, span - delay, len_ns);
        }
    }

    /// Close every observation still open in the `smooth_span` ring (e.g.
    /// before a reset).
    pub fn span_close_all(&mut self) {
        if let Some(sm) = self.smoother_mut() {
            sm.close_all();
        }
    }

    /// Prepend previously closed `smooth_span` values ahead of any already
    /// waiting to be written.
    pub fn push_span_closed(&mut self, rows: Vec<crate::SmoothedRow>) {
        if let Some(sm) = self.smoother_mut() {
            sm.push_closed(rows);
        }
    }
}

impl crate::OnlineModel for Hmm {
    /// The model's own wait ([`crate::OnlineModel::own_reason`]): seeding: the rows it holds to place its states.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.seeded() {
            crate::Reason::None
        } else {
            crate::Reason::WarmRows
        }
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut crate::Step,
    ) {
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): learned as a row of weight 0, which counts no
        // failure, takes no warm-up row and moves no `p`; an exogenous value
        // that is not usable is absent (docs/PLAN.md task 183).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            *out = refused;
            return;
        }
        // Check the warm-up span's cap atomically before stepping `place` or
        // aging `a`, `buffer`, or `n_eff`; once over the cap, no later row
        // mutates any field either.
        let rejected = self.over.is_some()
            || (!self.seeded && self.cfg.warm_clock.is_some() && weight > 0.0 && {
                let (with, cap) = (self.warm_bytes(self.buffer.len() + 1), self.warm_cap());
                !self.held_cap().admit(with, cap)
            });
        if rejected {
            if let Some(p) = self.place.as_mut() {
                p.discard_next();
            }
            if let Some(sm) = self.smoother_mut() {
                sm.discard_row();
            }
            if self.cfg.switching().is_some() {
                *out = self.sw_predict(x, self.target_of(y), self.exog_of(y), d_clock);
            } else if self.stabilized().is_some() {
                *out = self.predict_stabilized(x, self.exog_of(y), d_clock);
            } else {
                self.ensure_factors();
                let mut work = self.factors.row.take().unwrap_or_default();
                let lam = self.counts_lam(d_clock);
                let lam_cov = self.cov_lam(d_clock);
                self.read_into::<false>(x, self.exog_of(y), lam, lam_cov, &mut out.pred, &mut work);
                out.n_eff = self.n_eff;
                out.extra = None;
                self.factors.row = Some(work);
            }
            return;
        }
        // The row's place, for a warm-up over a span of the clock and the
        // smoother on the clock, whose spans a row of weight closes before
        // it is read.
        self.row_stamp = self.place.as_mut().map(|p| p.step(d_clock));
        if weight > 0.0
            && let Some(now) = self.row_stamp
            && let Some(sm) = self.smoother_mut()
            && let Some(span) = sm.span()
        {
            let span_ns = sm.span_ns();
            sm.close(now, span, span_ns);
        }
        let mut work = self.factors.row.take().unwrap_or_default();
        // Stabilized forgetting's own step, out of line, so today's is
        // compiled as it was without it.
        if self.cfg.switching().is_some() {
            let (target, exog) = (self.target_of(y), self.exog_of(y));
            self.sw_step_in(x, target, exog, d_clock, weight, out, &mut work);
        } else if self.stabilized().is_some() {
            self.step_in_stabilized(x, y, d_clock, weight, out, &mut work);
        } else {
            self.step_in(x, y, d_clock, weight, out, &mut work);
        }
        self.factors.row = Some(work);
    }

    /// A warm-up over a span of the clock reads the row's stamp (task 538).
    fn stamp_next(&mut self, stamp: crate::Stamp) {
        if let Some(p) = self.place.as_mut() {
            p.hand(stamp);
        }
    }

    fn label_next(&mut self, label: crate::ClockValue) {
        if let Some(sm) = self.smoother_mut() {
            sm.label_next(label);
        }
    }

    fn smooth_close(&mut self, now: crate::Stamp, delay: f64) {
        self.span_close_at_ns(now, delay, None);
    }

    fn take_span_smoothed(&mut self, out: &mut Vec<crate::SmoothedRow>) -> bool {
        self.smoother_mut().is_some_and(|sm| sm.take_closed(out))
    }

    fn smoothed_into(&self, out: &mut crate::Smoothed) -> bool {
        let Some(sm) = self.smoother() else {
            return false;
        };
        sm.fill_smoothed(out);
        true
    }

    fn clear_lags(&mut self) {
        if let Some(sm) = self.smoother_mut() {
            sm.clear();
        }
        self.sw_clear_lags();
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|b| (b, self.warm_cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|b| (b, self.warm_cap()))
    }

    fn state_warned(&self) -> bool {
        self.warned
    }

    fn mark_state_warned(&mut self) {
        self.warned = true;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        match (self.cfg.extras.as_deref_mut(), cap) {
            (Some(e), _) => e.max_state_bytes = cap,
            (None, Some(_)) => {
                self.cfg.extras = Some(Box::new(HmmCfgExtras {
                    max_state_bytes: cap,
                    ..Default::default()
                }));
            }
            (None, None) => {}
        }
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        // A warm-up over a span, while it holds its rows, and the smoother
        // on the clock's ring.
        let warm = (self.cfg.warm_clock.is_some() && !self.seeded)
            .then(|| self.warm_bytes(self.buffer.len()));
        let ring = self.span_ring_bytes(0);
        (warm.is_some() || ring.is_some()).then(|| {
            (
                warm.unwrap_or(0).saturating_add(ring.unwrap_or(0)),
                self.warm_cap(),
            )
        })
    }

    fn state_row_bytes(&self) -> Option<u64> {
        let warm = (self.cfg.warm_clock.is_some() && !self.seeded).then(|| {
            self.warm_bytes(self.buffer.len() + 1)
                .saturating_sub(self.warm_bytes(self.buffer.len()))
        });
        let ring = self
            .span_ring_bytes(1)
            .zip(self.span_ring_bytes(0))
            .map(|(a, b)| a - b);
        warm.max(ring)
    }

    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        if self.cfg.warm_clock.is_some() && !self.seeded {
            return None;
        }
        self.smoother()
            .and_then(HmmSmoother::span)
            .map(|span| crate::ClockSpanBound {
                span,
                span_ns: None,
                inclusive: false,
                clears_on_gap: true,
            })
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> crate::Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let exog = self.cfg.tvtp.as_ref().map(|_| 0.0);
        if self.cfg.switching().is_some() {
            return self.sw_predict(x, None, exog, d_clock);
        }
        if self.stabilized().is_some() {
            return self.predict_stabilized(x, exog, d_clock);
        }
        crate::Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: self.read(x, exog, self.counts_lam(d_clock), self.cov_lam(d_clock)),
            n_eff: self.n_eff,
            extra: None,
        }
    }

    /// The exogenous value rides in `y[0]` under `tvtp`, and `Π(t)` is a
    /// function of it, so the answer depends on it exactly as the step's
    /// does: absent where it is not usable,
    /// as the step reads it.
    fn predict_with(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> crate::Step {
        if let Some(refused) = crate::model::refused_predict_with(self, x, y, d_clock) {
            return refused;
        }
        if self.cfg.switching().is_some() {
            return self.sw_predict(x, self.target_of(y), self.exog_of(y), d_clock);
        }
        if self.stabilized().is_some() {
            return self.predict_stabilized(x, self.exog_of(y), d_clock);
        }
        crate::Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: self.read(
                x,
                self.exog_of(y),
                self.counts_lam(d_clock),
                self.cov_lam(d_clock),
            ),
            n_eff: self.n_eff,
            extra: None,
        }
    }

    fn state(&self) -> crate::State {
        crate::State::new(crate::ModelState::Hmm(Box::new(self.clone())))
    }

    fn restore(s: &crate::State) -> Result<Self, crate::StateError> {
        crate::check_schema(s)?;
        match &s.model {
            crate::ModelState::Hmm(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("hmm", m.cfg.validate())?;
                if m.cfg.switching().is_some() {
                    return m.sw_restored();
                }
                let (k, d) = (m.cfg.k, m.cfg.n_features);
                let eff = m.cfg.effective_params();
                let conjugate = m.uses_conjugate_covars();
                let diagonal = matches!(m.cfg.covariance, HmmCovariance::Diagonal);
                let spherical = matches!(m.cfg.covariance, HmmCovariance::Spherical);
                // A `diag` state saved before schema 66 kept every state's
                // whole co-moments, of which the shape read the diagonal
                // alone: it loads as those diagonals, and goes on to the bit
                // (`EwCovDiag`'s module says why).
                if diagonal
                    && s.schema_version < 66
                    && m.diag_states.is_empty()
                    && m.states.len() == k
                    && m.states.iter().all(|s| s.has_shape(d) && !s.has_pending())
                {
                    m.diag_states = m.states.iter().map(EwCovDiag::of).collect();
                    m.states.clear();
                }
                let sp_len = m.spherical_states().len();
                let factored = m.factored();
                let (kept, other) = if spherical {
                    (
                        sp_len,
                        m.states.len() + m.diag_states.len() + m.factor_states.len(),
                    )
                } else if diagonal {
                    (
                        m.diag_states.len(),
                        m.states.len() + m.factor_states.len() + sp_len,
                    )
                } else if factored {
                    (
                        m.factor_states.len(),
                        m.states.len() + m.diag_states.len() + sp_len,
                    )
                } else {
                    (m.states.len(), m.diag_states.len() + sp_len)
                };
                let smoother_ok = match (m.cfg.smooth_lag(), m.smoother()) {
                    (Some(lag), Some(sm)) => sm.is_valid(k, lag, m.cfg.tvtp.is_some()),
                    (None, Some(sm)) if m.cfg.smooth_span().is_some() => {
                        sm.span() == m.cfg.smooth_span() && sm.is_valid(k, 0, m.cfg.tvtp.is_some())
                    }
                    (None, None) => true,
                    _ => false,
                };
                let data_w_ok = if conjugate {
                    m.data_w().len() == k && m.data_w().iter().all(|v| v.is_finite() && *v >= 0.0)
                } else {
                    m.data_w().is_empty()
                };
                if kept != k
                    || other != 0
                    || (factored && (!m.allows_factor_form() || !m.seeded || d < Self::FACTOR_FROM))
                    || m.states.iter().any(|s| !s.has_shape(d))
                    || m.diag_states.iter().any(|s| !s.has_shape(d))
                    || m.spherical_states().iter().any(|s| !s.has_shape(d))
                    || m.factor_states.iter().any(|f| f.order() != d)
                    || m.p.len() != k
                    || m.a.len() != k * k
                    || m.buffer.iter().any(|(x, _)| x.len() != d)
                    || (m.seeded && !m.buffer.is_empty())
                    || m.place.is_some()
                        != (m.cfg.warm_clock.is_some() || m.cfg.smooth_span().is_some())
                    || (m.warm_first.is_some() && m.cfg.warm_clock.is_none())
                    || (m.over.is_some()
                        && m.cfg.warm_clock.is_none()
                        && m.cfg.smooth_span().is_none())
                    || !smoother_ok
                    || !data_w_ok
                {
                    return Err(crate::model::damaged(
                        "hmm",
                        "its saved values have the wrong shape",
                    ));
                }
                let non_neg = |v: f64| v.is_finite() && v >= 0.0;
                let weights_ok = non_neg(m.n_eff)
                    && m.p.iter().copied().all(non_neg)
                    && m.p.iter().sum::<f64>() > 0.0
                    && m.a.iter().copied().all(non_neg)
                    && m.buffer.iter().all(|(_, w)| non_neg(*w))
                    && m.states.iter().all(EwCov::has_valid_weights)
                    && m.diag_states.iter().all(EwCovDiag::has_valid_weights)
                    && m.spherical_states()
                        .iter()
                        .all(EwCovSpherical::has_valid_weights)
                    && m.factor_states
                        .iter()
                        .all(|f| non_neg(f.n_eff()) && non_neg(f.precision_scale()));
                if !weights_ok {
                    return Err(crate::model::damaged(
                        "hmm",
                        "its saved weights hold a value no stream writes",
                    ));
                }
                if m.cfg.warm_clock.is_some() {
                    let bytes = m.warm_bytes(m.buffer.len());
                    let cap = m.warm_cap();
                    if bytes > cap {
                        return Err(crate::model::damaged(
                            "hmm",
                            format!("it holds {bytes} bytes, past its warm-up cap of {cap}"),
                        ));
                    }
                }
                // No window reads a run here (review 2026-09-26, C3 and C4).
                m.states.iter_mut().for_each(EwCov::set_runs_off);
                m.diag_states.iter_mut().for_each(EwCovDiag::set_runs_off);
                let wants = eff.c
                    && !conjugate
                    && matches!(
                        m.cfg.covariance,
                        HmmCovariance::Full | HmmCovariance::Diagonal | HmmCovariance::Spherical
                    );
                let p0 = m.cfg.prior_rows.unwrap_or(d as f64);
                let stab_d = if spherical { 1 } else { d };
                let (decay, fallback) = (m.cfg.decay, m.cfg.precision_prior);
                let factored = m.factored();
                let fits = match (wants, m.stabilized.as_deref_mut()) {
                    (true, Some(st)) => {
                        s.schema_version >= 70
                            && st.rebuild(
                                p0,
                                stab_d,
                                decay,
                                fallback,
                                m.cfg.prior_shape(),
                                m.cfg.takes_pooled_target(),
                            )
                            && st.held.is_empty() != factored
                    }
                    (true, None) => {
                        if s.schema_version >= 70 {
                            false
                        } else {
                            m.stabilize_loaded(p0);
                            true
                        }
                    }
                    (false, st) => st.is_none(),
                };
                if !fits {
                    return Err(crate::model::damaged(
                        "hmm",
                        "its saved prior does not fit its configuration",
                    ));
                }
                if s.schema_version < 69 && m.states.iter().all(|c| !c.has_pending()) {
                    m.take_up_factors();
                }
                Ok(m)
            }
            other => Err(crate::StateError::WrongModel {
                expected: "hmm",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        usize::from(self.cfg.switching().is_some())
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        Self::n_outputs_full(
            self.cfg.k,
            self.cfg.smooth_lag().is_some() || self.cfg.smooth_span().is_some(),
            self.cfg.switching().is_some(),
        )
    }
}

#[cfg(test)]
mod tests_522;
#[cfg(test)]
mod tests_factor;

#[cfg(test)]
mod tests_counts;

#[cfg(test)]
mod tests_seed;

#[cfg(test)]
mod tests_stabilized;

#[cfg(test)]
mod tests_shape;

#[cfg(test)]
mod tests_span;

#[cfg(test)]
mod tests_smooth_span;

#[cfg(test)]
mod review_tests;

#[cfg(test)]
mod tests_584;

#[cfg(test)]
mod tests {
    use super::*;

    /// A state whose vectors are not the cfg's is refused, where it loaded
    /// and panicked on the first `step` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = Hmm::new(cfg(2, 2)).unwrap();
        let mut s = m.state();
        let ModelState::Hmm(inner) = &mut s.model else {
            unreachable!()
        };
        inner.p.pop();
        match Hmm::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }
    use crate::{EwClass, EwClassCfg, OnlineModel};

    /// A `diag` model keeps each state's variances alone and no matrix. A
    /// `diag` state of schema 64, which kept whole matrices, loads as their
    /// diagonals (no frozen fixture holds one: the schema-65 set that did,
    /// of the same layout, went with the unreleased schemas in task 791);
    /// the same layout at schema 67, one holding both lists, a short one,
    /// or a whole shape holding diagonals, is refused (task 327).
    #[test]
    fn a_diagonal_state_keeps_its_variances_and_an_old_one_loads_as_them() {
        use crate::{ModelState, StateError};
        let diag = HmmCfg {
            covariance: Covariance::Diagonal,
            ..cfg(3, 2)
        };
        let mut m = Hmm::new(diag.clone()).unwrap();
        for (x, _) in stream(60, 5, 7) {
            let x = [x[0], x[1], x[0] - x[1]];
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.seeded && m.states.is_empty() && m.diag_states.len() == 2);
        assert!(
            m.diag_states
                .iter()
                .all(|s| s.has_shape(3) && s.n_eff() > 0.0)
        );
        let whole: Vec<EwCov> = (0..2)
            .map(|i| {
                EwCov::from_moments(3, 1.5 + i as f64, &[0.5, 1.0, -1.0], &[2.0; 9], 1e-2)
                    .unwrap()
                    .without_runs()
            })
            .collect();
        let old = |schema: u32, edit: &dyn Fn(&mut Hmm)| {
            let mut s = m.state();
            s.schema_version = schema;
            let ModelState::Hmm(inner) = &mut s.model else {
                unreachable!()
            };
            // A state before schema 70 keeps no prior.
            inner.stabilized = None;
            edit(inner);
            Hmm::restore(&s)
        };
        let as_64 = |h: &mut Hmm| {
            h.diag_states.clear();
            h.states = whole.clone();
        };
        let back = old(64, &as_64).unwrap();
        assert!(back.states.is_empty());
        let want: Vec<EwCovDiag> = whole.iter().map(EwCovDiag::of).collect();
        assert_eq!(back.diag_states, want);
        // A state still holding a block of rows is no whole matrix: it does
        // not load as a diagonal, and the state is refused.
        let mut pending = whole[1].clone();
        pending.set_block_rows(4);
        pending.update(&[0.5, 0.5, 0.5], 1.0, 1.0);
        assert!(pending.has_pending() && pending.has_shape(3));
        type Edit<'a> = (u32, &'a dyn Fn(&mut Hmm));
        let refused: [Edit; 5] = [
            (67, &as_64),
            (67, &|h| h.states = whole.clone()),
            (67, &|h| {
                h.diag_states.pop();
            }),
            (64, &|h| h.cfg.covariance = Covariance::Full),
            (64, &|h| {
                as_64(h);
                h.states[1] = pending.clone();
            }),
        ];
        for (i, (schema, edit)) in refused.into_iter().enumerate() {
            match old(schema, edit) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{i}: {e}"),
                other => panic!("{i}: {other:?}"),
            }
        }
        // The whole shapes load as they were, with no diagonal list.
        let full = Hmm::new(cfg(3, 2)).unwrap();
        let mut s = full.state();
        s.schema_version = 64;
        let ModelState::Hmm(inner) = &mut s.model else {
            unreachable!()
        };
        inner.stabilized = None;
        let back = Hmm::restore(&s).unwrap();
        assert!(back.diag_states.is_empty() && back.states.len() == 2);
    }

    /// A row whose densities are all non-finite cannot be scored or learned,
    /// but it still happened: it must age `n_eff`, the counts and the states
    /// together, as a zero-weight row does -- not advance `n_eff` alone
    /// (review 2026-09-18). At `half_life = inf` (lam = 1) that means `n_eff`
    /// does not move on the failed row. A state whose moments hold a NaN,
    /// which no factorization takes, forces the failure of a usable row. A
    /// huge but finite feature, `1e300`, forced it by overflowing the
    /// quadratic form; it is past the input bound, and now refused before it
    /// is read, a row of weight 0 counted nowhere (task 183).
    #[test]
    fn a_row_that_fails_to_score_does_not_advance_n_eff() {
        let mut m = Hmm::new(cfg(2, 2)).unwrap();
        for (x, _) in &stream(200, 11, 40) {
            crate::OnlineModel::step(&mut m, x, &[], 1.0, 1.0);
        }
        let (n_eff_before, fails) = (m.n_eff, m.solve_failures);
        crate::OnlineModel::step(&mut m, &[1e300, 1e300], &[], 1.0, 1.0);
        assert_eq!(m.solve_failures, fails, "a row past the bound is refused");
        assert_eq!(m.n_eff, n_eff_before);
        m.states[1].update(&[f64::NAN, f64::NAN], 1.0, 1.0);
        m.factors.clear();
        let n_eff_before = m.n_eff;
        let sum_before: f64 = (0..2).map(|s| m.n_eff_of(s)).sum();
        let fails = m.solve_failures;
        crate::OnlineModel::step(&mut m, &[0.5, 0.5], &[], 1.0, 1.0);
        assert_eq!(m.solve_failures, fails + 1, "the row did not fail to score");
        assert_eq!(m.n_eff, n_eff_before, "a failed row advanced n_eff alone");
        let sum_after: f64 = (0..2).map(|s| m.n_eff_of(s)).sum();
        assert_eq!(
            sum_after, sum_before,
            "a failed row moved the state weights"
        );
        // The factor form (task 479), whose state no NaN reaches: states
        // given a spread of 1e-300 learn rows on their means, which move no
        // factor, and a row at 1e90 overflows every quadratic form.
        let d = 13;
        let mut m = Hmm::new(HmmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            precision_prior: 1e-300,
            ..tests_factor::given(d, 1e-300)
        })
        .unwrap();
        for i in 0..20 {
            let at = if (i / 5) % 2 == 0 { -3.0 } else { 3.0 };
            crate::OnlineModel::step(&mut m, &vec![at; d], &[], 1.0, 1.0);
        }
        assert!(m.factored() && m.solve_failures == 0 && m.n_eff == 20.0);
        // The row's decay and the prior's move before its read, which a
        // row that fails to score keeps, as the next read would make them;
        // nothing it learns.
        let mut aged = m.clone();
        aged.age_stabilized(1.0, &mut RowWork::default(), false);
        let held = aged.factor_states.clone();
        let out = crate::OnlineModel::step(&mut m, &vec![1e90; d], &[], 1.0, 1.0);
        assert!(out.pred.iter().all(|v| v.is_nan()));
        assert_eq!(m.solve_failures, 1, "the row did not fail to score");
        assert_eq!(m.n_eff, 20.0, "a failed row advanced n_eff alone");
        assert_eq!(m.factor_states, held, "a failed row moved the states");
    }

    impl Hmm {
        /// State `s`'s weight, in every shape.
        fn n_eff_of(&self, s: usize) -> f64 {
            if let Some(f) = self.factor_states.get(s) {
                return f.n_eff();
            }
            match self.states.get(s) {
                Some(c) => c.n_eff(),
                None => self.diag_states[s].n_eff(),
            }
        }

        /// State `s`'s means and its co-moments as kept: the whole matrix
        /// under `full` and `tied`, the diagonal under `diag`.
        fn moments_of(&self, s: usize) -> (Vec<f64>, Vec<f64>) {
            match self.states.get(s) {
                Some(c) => (c.means().to_vec(), c.comoments().to_full()),
                None => {
                    let c = &self.diag_states[s];
                    (c.means().to_vec(), c.comoments().to_vec())
                }
            }
        }

        /// The states, in either accumulator.
        fn n_states(&self) -> usize {
            self.states.len() + self.diag_states.len()
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn cfg(d: usize, k: usize) -> HmmCfg {
        HmmCfg {
            n_features: d,
            k,
            decay: Decay::Halflife(f64::INFINITY),
            covariance: Covariance::Full,
            precision_prior: 1e-3,
            min_weight: 0.0,
            learn: true,
            transition_prior: 1.0,
            transition: None,
            means: None,
            covs: None,
            warm_rows: 20,
            seed_rule: SeedRule::First,
            seed: 7,
            tvtp: None,
            prior_rows: None,
            warm_clock: None,
            extras: None,
        }
    }

    /// Two well-separated Gaussian blobs, visited in runs.
    fn stream(n: usize, seed: u64, run: usize) -> Vec<(Vec<f64>, usize)> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                let g = (i / run) % 2;
                let c = if g == 0 { -3.0 } else { 3.0 };
                (vec![c + lcg(&mut s), c + lcg(&mut s)], g)
            })
            .collect()
    }

    /// `seeded` is what the bank names a row's `below_warm_rows` by: false
    /// through the `warm_rows`-th learned row, which reports nothing and
    /// seeds the states, true from then; true from the first row with the
    /// states given. A row of weight 0 is not learned, and does not count.
    #[test]
    fn seeded_turns_at_the_warm_rows_th_learned_row() {
        let mut m = Hmm::new(cfg(2, 2)).unwrap();
        let rows = stream(25, 3, 5);
        for (i, (x, _)) in rows.iter().enumerate() {
            assert!(!m.seeded(), "row {i}: not before the 21st step");
            let w = if i == 4 { 0.0 } else { 1.0 };
            let out = m.step(x, &[], 1.0, w);
            assert!(
                out.pred.iter().all(|v| v.is_nan()),
                "row {i} reports nothing"
            );
            if i == 20 {
                break;
            }
        }
        assert!(m.seeded(), "the 20th learned row seeds the states");
        assert!(m.step(&rows[21].0, &[], 1.0, 1.0).pred[0].is_finite());
        let mut given = cfg(2, 2);
        given.means = Some(vec![-3.0, -3.0, 3.0, 3.0]);
        given.covs = Some(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        assert!(
            Hmm::new(given).unwrap().seeded(),
            "given states need no rows"
        );
    }

    /// The `lloyd` seeding's runs that stop at their cap short of a fixed
    /// point are each counted in `solve_failures`, as `kmeans` counts them
    /// (task 278, D7); at the default cap the runs reach theirs and count
    /// nothing, and the other rules iterate nothing to count.
    #[test]
    fn a_seeding_run_stopped_at_the_cap_is_a_solve_failure() {
        use crate::OnlineModel;
        use crate::cluster::kmeans::{LLOYD_CAP, LLOYD_MAX_ITERS, LLOYD_RESTARTS};
        let seeded = |rule: SeedRule| {
            let mut m = Hmm::new(HmmCfg {
                seed_rule: rule,
                ..cfg(2, 2)
            })
            .unwrap();
            for (x, _) in stream(20, 3, 5) {
                m.step(&x, &[], 1.0, 1.0);
            }
            assert!(m.seeded());
            m.solve_failures
        };
        assert_eq!(seeded(SeedRule::Lloyd), 0);
        LLOYD_CAP.with(|c| c.set(1));
        let short = seeded(SeedRule::Lloyd);
        let others = [SeedRule::First, SeedRule::Farthest, SeedRule::Kmeanspp].map(seeded);
        LLOYD_CAP.with(|c| c.set(LLOYD_MAX_ITERS));
        assert_eq!(short, LLOYD_RESTARTS as u64);
        assert_eq!(others, [0, 0, 0]);
    }

    /// The warm-up replay gives each state its rows' weights as the clock has
    /// aged them, as `n_eff` has: at seeding, the states' weights sum to
    /// `n_eff`. They took the raw weights, replayed at `lam = 1`, so a state
    /// began heavier than its rows' age warranted, and its `precision_prior`
    /// ridge weaker (review 2026-09-12, V25).
    #[test]
    fn the_seeded_states_weigh_what_n_eff_does() {
        let mut c = cfg(2, 2);
        c.decay = Decay::Halflife(10.0);
        let mut m = Hmm::new(c).unwrap();
        let mut s = 5u64;
        for (i, (x, _)) in stream(20, 17, 5).iter().enumerate() {
            let w = 0.5 + lcg(&mut s).abs();
            m.step(x, &[], if i == 0 { 0.0 } else { 1.0 }, w);
        }
        assert!(m.seeded, "twenty rows seed the states");
        let total: f64 = (0..2).map(|j| m.n_eff_of(j)).sum();
        assert!(
            (total - m.n_eff()).abs() <= 1e-12 * m.n_eff(),
            "{total} in the states, {} in n_eff",
            m.n_eff()
        );
    }

    /// With a uniform `Π` and `learn = false`, the filter is the classifier:
    /// `p̃` is flat, so `p ∝ f` -- exactly what `ew_class`'s posterior is
    /// when its classes carry equal weight, at the same ridge. The
    /// classifier's ridge is its `precision_prior` times each class's decayed
    /// prior scale, 1/100 after 100 rows a class, and `from_moments` starts
    /// the hmm's scale at 1, so the hmm is built at the classifier's
    /// `precision_prior` times that scale.
    ///
    /// On classes that overlap (blobs at ±0.5 with noise of ±1), whose
    /// posteriors are numbers between 0 and 1, so the ridge and the prior
    /// both show in them. Blobs at ±3 decided every posterior to 1e-32, and
    /// the test passed with the hmm's ridge 100 times the classifier's
    /// (review 2026-10-05, CD3): that ridge is the control here, and must
    /// show.
    ///
    /// Not bit-identical: `ew_class` adds `ln π_c` to each log density
    /// before the softmax and this does not, and adding then subtracting a
    /// constant inside a softmax is not the identity in f64. `1e-12` is what
    /// the two orders of operations agree to.
    #[test]
    fn a_uniform_chain_is_the_classifier() {
        use crate::OnlineModel;
        let d = 2;
        let mut cls = EwClass::new(EwClassCfg {
            n_features: d,
            n_classes: 2,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            covariance: crate::Covariance::Full,
            precision_prior: 1e-3,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        })
        .unwrap();
        let mut s = 3u64;
        let rows: Vec<(Vec<f64>, usize)> = (0..200)
            .map(|i| {
                let c = if i % 2 == 0 { -0.5 } else { 0.5 };
                (vec![c + lcg(&mut s), c + lcg(&mut s)], i % 2)
            })
            .collect();
        for (x, g) in &rows {
            cls.step(x, &[Some(*g as f64)], 1.0, 1.0);
        }
        // Exactly balanced classes: `ln π_c` is then the same f64 for both,
        // so the only difference left is the softmax's own arithmetic; and
        // the two classes' prior scales are the same double.
        assert_eq!(cls.class_weights()[0], cls.class_weights()[1]);
        let scale = cls.class_cov(0).unwrap().precision_scale();
        assert_eq!(scale, cls.class_cov(1).unwrap().precision_scale());
        assert!((scale - 0.01).abs() < 1e-12, "100 rows a class: {scale}");
        let means: Vec<f64> = (0..2)
            .flat_map(|c| cls.class_cov(c).unwrap().means().to_vec())
            .collect();
        let covs: Vec<f64> = (0..2)
            .flat_map(|c| cls.class_cov(c).unwrap().comoments().to_full())
            .collect();
        let build = |precision_prior: f64| {
            Hmm::new(HmmCfg {
                learn: false,
                means: Some(means.clone()),
                covs: Some(covs.clone()),
                precision_prior,
                ..cfg(d, 2)
            })
            .unwrap()
        };
        let mut hmm = build(1e-3 * scale);
        let mut control = build(1e-3);
        let (mut open, mut off) = (0, 0.0f64);
        // The classifier frozen: each row scored by both from fixed moments.
        for (x, _) in &rows {
            let a = cls.predict(x, 1.0);
            hmm.step(x, &[], 1.0, 1.0);
            control.step(x, &[], 1.0, 1.0);
            // `ew_class`: [class, p_0, p_1]. The hmm's filtered posterior
            // after the row is `p̃ f` normalised, which with a flat `p̃` is
            // the classifier's posterior for the row.
            for (c, &got) in hmm.filtered().iter().enumerate() {
                let want = a.pred[1 + c];
                assert!((got - want).abs() < 1e-12, "state {c}: {got} vs {want}");
                if (0.05..0.95).contains(&want) {
                    open += 1;
                }
                off = off.max((control.filtered()[c] - want).abs());
            }
        }
        assert!(open > 100, "the posteriors are not decided: {open}");
        assert!(
            off > 1e-6,
            "a ridge 100 times the classifier's shows: {off:e}"
        );
    }

    /// A longhand Hamilton filter at fixed parameters.
    /// Each state's log density is the Gaussian of its own moments, under
    /// every covariance kind, written out with explicit indices for two
    /// features and two states: the deviation from the pair and the ridge
    /// added to each variance. The full and shared densities are faer's
    /// (`crate::oracle::gaussian_log_density`, an eigendecomposition no
    /// model's Cholesky shares), where a 2x2 inverse by hand stood (review
    /// 2026-10-06, CF8); the diagonal one is a product of the univariate
    /// densities, its definition.
    #[test]
    fn log_densities_are_the_gaussians_of_each_state() {
        let (d, k) = (2usize, 2usize);
        let x = [0.3, -0.2];
        for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            let m = Hmm::new(HmmCfg {
                learn: false,
                covariance,
                means: Some(vec![-3.0, -2.0, 3.0, 2.5]),
                covs: Some(vec![1.0, 0.3, 0.3, 2.0, 1.5, -0.2, -0.2, 0.8]),
                ..cfg(d, k)
            })
            .unwrap();
            let got = m.log_densities(&x).unwrap();
            let base = -0.5 * d as f64 * std::f64::consts::TAU.ln();
            assert_eq!(m.n_states(), k, "{covariance:?}");
            let total: f64 = (0..k).map(|s| m.n_eff_of(s)).sum();
            let mut shared = vec![0.0; 4];
            for (s, state) in m.states.iter().enumerate() {
                let pi = if total > 0.0 {
                    state.n_eff() / total
                } else {
                    0.5
                };
                for (j, c) in state.comoments().to_full().iter().enumerate() {
                    shared[j] += pi * c;
                }
                shared[0] += pi * m.ridge(s);
                shared[3] += pi * m.ridge(s);
            }
            for (s, &got_s) in got.iter().enumerate() {
                let dv = match (m.state_cov(s), m.state_diag(s)) {
                    (Some(c), _) => [c.deviation(0, x[0]), c.deviation(1, x[1])],
                    (_, Some(c)) => [c.deviation(0, x[0]), c.deviation(1, x[1])],
                    _ => unreachable!(),
                };
                let r = m.ridge(s);
                let want = match covariance {
                    Covariance::Diagonal => {
                        let state = m.state_diag(s).unwrap();
                        let (v0, v1) = (state.var(0) + r, state.var(1) + r);
                        base - 0.5 * (v0.ln() + v1.ln())
                            - 0.5 * (dv[0] * dv[0] / v0 + dv[1] * dv[1] / v1)
                    }
                    Covariance::Shared => crate::oracle::gaussian_log_density(&shared, &dv),
                    Covariance::Full => {
                        let mut mat = m.state_cov(s).unwrap().comoments().to_full();
                        mat[0] += r;
                        mat[3] += r;
                        crate::oracle::gaussian_log_density(&mat, &dv)
                    }
                    Covariance::Spherical => unreachable!(),
                };
                // Task 274: the model's one Cholesky factor against the
                // oracle's eigendecomposition, each side's rounding bounded
                // (`crate::oracle`); the diagonal shape, the same formula on
                // both sides, twice its rounding -- each `ln` the
                // platform's, each quotient two roundings, the two sums and
                // the combination. It was `1e-9` relative.
                // Measured on aarch64 (macOS): at most 0.059 of the bound (the diagonal shape
                // equal to the bit; the result moved by 100u of itself fails it, 7.9 times).
                let bound = match covariance {
                    Covariance::Diagonal => {
                        let state = m.state_diag(s).unwrap();
                        let (v0, v1) = (state.var(0) + r, state.var(1) + r);
                        let lv = v0.ln().abs() + v1.ln().abs();
                        let qv = dv[0] * dv[0] / v0 + dv[1] * dv[1] / v1;
                        use crate::oracle::{LIBM, U, gamma};
                        2.0 * (0.5 * (LIBM * U + gamma(2)) * lv
                            + 0.5 * gamma(4) * qv
                            + (LIBM * U + U) * base.abs()
                            + gamma(2) * (base.abs() + 0.5 * lv + 0.5 * qv))
                    }
                    Covariance::Shared => {
                        crate::oracle::cholesky_log_density_error(&shared, &dv)
                            + crate::oracle::gaussian_log_density_error(&shared, &dv)
                    }
                    Covariance::Full => {
                        let mut mat = m.state_cov(s).unwrap().comoments().to_full();
                        mat[0] += r;
                        mat[3] += r;
                        crate::oracle::cholesky_log_density_error(&mat, &dv)
                            + crate::oracle::gaussian_log_density_error(&mat, &dv)
                    }
                    Covariance::Spherical => unreachable!(),
                };
                crate::oracle::assert_within(
                    got_s,
                    want,
                    bound,
                    format_args!("{covariance:?}, state {s}"),
                );
            }
        }
    }

    /// The tied shape's densities at sizes where `d·d` and `d + d`, and
    /// `d·k` and `d + k`, part: the pooled matrix and the states'
    /// deviations are sized by products, and at `d = k = 2`, where every
    /// other tied test sits, a sum is the same number (task 318). One
    /// feature and three states, three features and two, two and three,
    /// three and four, four and three; the states learned from rows of
    /// unequal weights, so the pool's weights are unequal too, then scored
    /// against faer's Gaussian of the pool (`crate::oracle`) within each
    /// side's bounded rounding.
    #[test]
    fn tied_densities_hold_where_features_and_states_differ() {
        for (d, k) in [(1usize, 3usize), (3, 2), (2, 3), (3, 4), (4, 3)] {
            let mut seed = 11 + (d * 10 + k) as u64;
            let means: Vec<f64> = (0..k * d)
                .map(|i| (i / d) as f64 * 2.5 - 2.0 + 0.3 * (i % d) as f64)
                .collect();
            let mut covs = Vec::with_capacity(k * d * d);
            for s in 0..k {
                for i in 0..d {
                    for j in 0..d {
                        covs.push(if i == j {
                            1.0 + 0.4 * s as f64 + 0.2 * i as f64
                        } else {
                            0.1 * (s + 1) as f64 / (1 + i + j) as f64
                        });
                    }
                }
            }
            let mut m = Hmm::new(HmmCfg {
                covariance: Covariance::Shared,
                decay: Decay::Halflife(30.0),
                means: Some(means),
                covs: Some(covs),
                ..cfg(d, k)
            })
            .unwrap();
            for i in 0..80 {
                let c = (i / 7 % k) as f64 * 2.5 - 2.0;
                let x: Vec<f64> = (0..d).map(|_| c + lcg(&mut seed)).collect();
                let w = if i % 5 == 0 { 0.3 } else { 1.0 };
                let out = m.step(&x, &[], 1.0, w);
                assert!(out.pred.iter().all(|v| v.is_finite()), "{d}x{k}, row {i}");
            }
            let x: Vec<f64> = (0..d).map(|i| 0.4 - 0.3 * i as f64).collect();
            let got = m.log_densities(&x).unwrap();
            assert_eq!(got.len(), k, "{d}x{k}: one density a state");
            let total: f64 = m.states.iter().map(EwCov::n_eff).sum();
            assert!(total > 0.0, "{d}x{k}: the states carry weight");
            let mut shared = vec![0.0; d * d];
            for (s, state) in m.states.iter().enumerate() {
                let pi = state.n_eff() / total;
                for (j, c) in state.comoments().to_full().iter().enumerate() {
                    shared[j] += pi * c;
                }
                for i in 0..d {
                    shared[i * d + i] += pi * m.ridge(s);
                }
            }
            for (s, state) in m.states.iter().enumerate() {
                let dv: Vec<f64> = (0..d).map(|i| state.deviation(i, x[i])).collect();
                let want = crate::oracle::gaussian_log_density(&shared, &dv);
                let bound = crate::oracle::cholesky_log_density_error(&shared, &dv)
                    + crate::oracle::gaussian_log_density_error(&shared, &dv);
                crate::oracle::assert_within(
                    got[s],
                    want,
                    bound,
                    format_args!("{d} features, {k} states: state {s}"),
                );
            }
        }
    }

    #[test]
    fn the_filter_is_the_longhand_recursion() {
        let (d, k) = (2usize, 2usize);
        let means = vec![-3.0, -3.0, 3.0, 3.0];
        let covs = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let pi = vec![0.9, 0.1, 0.2, 0.8];
        let mut m = Hmm::new(HmmCfg {
            learn: false,
            means: Some(means.clone()),
            covs: Some(covs.clone()),
            transition: Some(pi.clone()),
            transition_prior: 1.0,
            ..cfg(d, k)
        })
        .unwrap();
        assert!(
            m.transition()
                .iter()
                .zip(&pi)
                .all(|(a, b)| (a - b).abs() < 1e-12),
            "a given matrix is the prior mean: {:?}",
            m.transition()
        );
        let ridge = 1e-3;
        let mut p = vec![0.5, 0.5];
        for (x, _) in stream(120, 5, 3) {
            let step = m.step(&x, &[], 1.0, 1.0);
            // Longhand: predict, weight by the density, normalise.
            let pred: Vec<f64> = (0..k)
                .map(|l| (0..k).map(|kk| p[kk] * pi[kk * k + l]).sum())
                .collect();
            let f: Vec<f64> = (0..k)
                .map(|l| {
                    let (mut q, mut ld) = (0.0, 0.0);
                    for i in 0..d {
                        let v = covs[l * d * d + i * d + i] + ridge;
                        let dv = x[i] - means[l * d + i];
                        q += dv * dv / v;
                        ld += v.ln();
                    }
                    (-0.5 * (d as f64 * std::f64::consts::TAU.ln() + ld + q)).exp()
                })
                .collect();
            let z: f64 = (0..k).map(|l| pred[l] * f[l]).sum();
            for c in 0..k {
                assert!((step.pred[c] - p[c]).abs() < 1e-12, "filtered_state{c}");
                assert!(
                    (step.pred[k + c] - pred[c]).abs() < 1e-12,
                    "predicted_state{c}"
                );
            }
            assert!((step.pred[2 * k + 1] - z.ln()).abs() < 1e-9, "loglik");
            p = (0..k).map(|l| pred[l] * f[l] / z).collect();
        }
    }

    /// The chain is learned: a stream that stays in a state gives a
    /// transition matrix with a heavy diagonal.
    #[test]
    fn the_transition_matrix_is_learned_from_the_filtered_joint() {
        let mut m = Hmm::new(HmmCfg {
            warm_rows: 40,
            seed_rule: SeedRule::Lloyd,
            ..cfg(2, 2)
        })
        .unwrap();
        for (x, _) in stream(4000, 11, 100) {
            m.step(&x, &[], 1.0, 1.0);
        }
        let pi = m.transition();
        assert!(pi[0] > 0.9 && pi[3] > 0.9, "{pi:?}");
        assert!(pi[1] < 0.1 && pi[2] < 0.1, "{pi:?}");
        // And the states found the blobs.
        let mut centres: Vec<f64> = (0..2).map(|s| m.state_means(s)[0]).collect();
        centres.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            (centres[0] + 3.0).abs() < 0.3 && (centres[1] - 3.0).abs() < 0.3,
            "{centres:?}"
        );
    }

    #[test]
    fn predict_is_the_step_without_the_step() {
        let mut m = Hmm::new(cfg(2, 2)).unwrap();
        for (x, _) in stream(200, 13, 5) {
            let want = m.predict(&x, 1.0);
            let before = m.clone();
            let got = m.step(&x, &[], 1.0, 1.0);
            assert_eq!(want.n_eff, got.n_eff);
            assert!(
                want.pred
                    .iter()
                    .zip(&got.pred)
                    .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())),
                "{:?} vs {:?}",
                want.pred,
                got.pred
            );
            let _ = before;
        }
    }

    #[test]
    fn a_zero_weight_first_row_is_legal_and_teaches_nothing() {
        let mut m = Hmm::new(cfg(2, 2)).unwrap();
        let step = m.step(&[1e6, -1e6], &[], 1.0, 0.0);
        assert_eq!(step.n_eff, 0.0);
        assert!(step.pred.iter().all(|v| v.is_nan()));
        assert_eq!(m.filtered(), &[0.5, 0.5]);
        assert!(m.states.iter().all(|s| s.n_eff() == 0.0));
        // And it goes on learning.
        for (x, _) in stream(200, 17, 4) {
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.filtered().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_zero_weight_row_mid_stream_moves_nothing_but_the_clock() {
        let mut m = Hmm::new(cfg(2, 2)).unwrap();
        for (x, _) in stream(200, 19, 4) {
            m.step(&x, &[], 1.0, 1.0);
        }
        let p = m.filtered().to_vec();
        let a = m.a.clone();
        m.step(&[1e6, -1e6], &[], 1.0, 0.0);
        assert_eq!(m.filtered(), &p[..]);
        // No decay in this configuration, so the counts do not move either.
        assert_eq!(m.a, a);
    }

    /// Hard rule 9: a zero-weight row is clock alone, so a stream with one
    /// inside a gap and the same stream without it, its clock carried into
    /// the next row, report the same numbers after every row (docs/PLAN.md
    /// task 214). The row read the transition matrix from counts its own
    /// decay had not reached, `(A + τ)/Σ`, so a zero-weight row that aged the
    /// counts first left the next row reading `(λA + τ)/Σ`: the contract
    /// test's fit moved 1.2e-5. Without the Dirichlet pseudo-count (`τ = 0`)
    /// the two agreed to rounding, the states' precision prior included,
    /// which ages on the clock alone. Every shape, with and without a given
    /// `Π₀`, seeding through the warm-up and from given states.
    #[test]
    fn a_zero_weight_row_is_clock_alone() {
        for covariance in [Covariance::Full, Covariance::Diagonal, Covariance::Shared] {
            for given in [false, true] {
                let c = HmmCfg {
                    decay: Decay::Halflife(15.0),
                    covariance,
                    transition: given.then(|| vec![0.85, 0.15, 0.3, 0.7]),
                    means: given.then(|| vec![-2.0, -2.0, 2.0, 2.0]),
                    covs: given.then(|| vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
                    ..cfg(2, 2)
                };
                let case = format!("{covariance:?}, given {given}");
                let (mut with, mut without) = (Hmm::new(c.clone()).unwrap(), Hmm::new(c).unwrap());
                let mut carried = 0.0;
                let mut compared = 0;
                for (i, (x, _)) in stream(240, 23, 9).into_iter().enumerate() {
                    let d = match i {
                        0 => 0.0,
                        _ if i % 11 == 4 => 4.0,
                        _ => 1.0,
                    };
                    if i > 2 && matches!(i % 13, 5 | 6) {
                        with.step(&x, &[], d, 0.0);
                        carried += d;
                        continue;
                    }
                    let a = with.step(&x, &[], d, 1.0);
                    let b = without.step(&x, &[], d + carried, 1.0);
                    carried = 0.0;
                    let close = |u: &[f64], v: &[f64]| {
                        u.len() == v.len()
                            && u.iter().zip(v).all(|(p, q)| {
                                (p.is_nan() && q.is_nan())
                                    || (p - q).abs() <= 1e-12 * (1.0 + q.abs())
                            })
                    };
                    assert!(
                        close(&a.pred, &b.pred),
                        "{case}, row {i}: {:?} against {:?}",
                        a.pred,
                        b.pred
                    );
                    assert!(
                        close(&with.transition(), &without.transition()),
                        "{case}, row {i}: the transition {:?} against {:?}",
                        with.transition(),
                        without.transition()
                    );
                    assert!(
                        close(with.filtered(), without.filtered()),
                        "{case}, row {i}"
                    );
                    compared += usize::from(a.pred.iter().all(|v| v.is_finite()));
                }
                assert!(compared > 150, "{case}: {compared} rows reported");
            }
        }
    }

    /// The row reads the chain as its clock leaves it: the transition counts
    /// decay over the row's clock before `Π` is read, so `p̃ = p·Π` with
    /// `Π = (λA + τ)/Σ`, and after a gap that takes the counts to nothing the
    /// predicted state is `p·Π₀`, the prior's mean (docs/PLAN.md task 214).
    /// The counts the row then adds are those decayed counts plus its joint.
    #[test]
    fn a_row_reads_the_chain_after_its_decay() {
        let pi0 = [0.85, 0.15, 0.3, 0.7];
        let c = HmmCfg {
            decay: Decay::Halflife(15.0),
            transition: Some(pi0.to_vec()),
            ..cfg(2, 2)
        };
        let tau = c.transition_prior;
        let mut m = Hmm::new(c.clone()).unwrap();
        // Runs of 6 rows, so every count holds several switches' worth.
        let rows = stream(200, 29, 6);
        for (i, (x, _)) in rows.iter().enumerate() {
            m.step(x, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert!(m.a.iter().all(|v| *v > 1.0), "{:?}", m.a);
        for gap in [3.0, 1e5] {
            let mut m = m.clone();
            let lam = c.decay.factor(gap);
            let p = m.filtered().to_vec();
            let pi: Vec<f64> = (0..2)
                .flat_map(|r| {
                    let row: Vec<f64> = (0..2)
                        .map(|col| lam * m.a[r * 2 + col] + tau * 2.0 * pi0[r * 2 + col])
                        .collect();
                    let z: f64 = row.iter().sum();
                    row.into_iter().map(move |v| v / z)
                })
                .collect();
            if gap > 1e4 {
                assert_eq!(lam, 0.0);
                assert!(
                    pi.iter().zip(&pi0).all(|(u, v)| (u - v).abs() < 1e-15),
                    "{pi:?}"
                );
            }
            let want: Vec<f64> = (0..2)
                .map(|l| (0..2).map(|k| p[k] * pi[k * 2 + l]).sum())
                .collect();
            let x = &rows[5].0;
            let served = m.predict(x, gap).pred;
            let step = m.step(x, &[], gap, 1.0);
            for l in 0..2 {
                assert!(
                    (step.pred[2 + l] - want[l]).abs() <= 1e-14,
                    "gap {gap}: predicted_{l} {} against {}",
                    step.pred[2 + l],
                    want[l]
                );
                assert_eq!(
                    served[2 + l].to_bits(),
                    step.pred[2 + l].to_bits(),
                    "gap {gap}"
                );
            }
        }
    }

    #[test]
    fn nothing_is_reported_before_the_states_are_seeded() {
        let mut m = Hmm::new(HmmCfg {
            warm_rows: 30,
            ..cfg(2, 2)
        })
        .unwrap();
        for (i, (x, _)) in stream(60, 23, 3).into_iter().enumerate() {
            let step = m.step(&x, &[], 1.0, 1.0);
            if i < 30 {
                assert!(step.pred.iter().all(|v| v.is_nan()), "row {i}");
            }
        }
        assert!(m.seeded);
        assert!(
            m.states.iter().all(|s| s.n_eff() > 0.0),
            "seeded from the buffer"
        );
    }

    #[test]
    fn tvtp_reads_the_exogenous_column() {
        let a = vec![0.0, 0.0, 0.0, 0.0];
        let b = vec![0.0, 5.0, 0.0, 0.0];
        let m = Hmm::new(HmmCfg {
            learn: false,
            means: Some(vec![-3.0, -3.0, 3.0, 3.0]),
            covs: Some(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
            tvtp: Some((a, b)),
            ..cfg(2, 2)
        })
        .unwrap();
        // z = 0: both rows uniform. z = 1: row 0 leans hard to state 1.
        let flat = m.transition_at(Some(0.0), 1.0);
        assert!((flat[0] - 0.5).abs() < 1e-12 && (flat[1] - 0.5).abs() < 1e-12);
        let leaning = m.transition_at(Some(1.0), 1.0);
        assert!(leaning[1] > 0.99, "{leaning:?}");
        assert!((leaning[2] - 0.5).abs() < 1e-12, "row 1 does not move");
    }

    /// `Π(z) = softmax(A + B·z)` row by row at three states, each entry
    /// held to the softmax written out here (task 307: every test of
    /// `tvtp` ran at two states, where `k + k` and `k * k` agree), and a
    /// step reads it: its predicted states are `pΠ`.
    #[test]
    fn tvtp_is_the_rows_softmax_at_three_states() {
        let a = vec![0.0, 1.0, -1.0, 0.5, 0.0, 0.25, -2.0, 0.0, 1.5];
        let b = vec![1.0, 0.0, -0.5, 0.0, 2.0, 0.0, 0.25, -1.0, 0.0];
        let m = Hmm::new(HmmCfg {
            learn: false,
            means: Some(vec![-3.0, -3.0, 0.0, 0.0, 3.0, 3.0]),
            covs: Some(vec![
                1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
            ]),
            tvtp: Some((a.clone(), b.clone())),
            ..cfg(2, 3)
        })
        .unwrap();
        for z in [0.0, 0.7, -1.3] {
            let pi = m.transition_at(Some(z), 1.0);
            assert_eq!(pi.len(), 9);
            for r in 0..3 {
                let e: Vec<f64> = (0..3)
                    .map(|c| (a[r * 3 + c] + b[r * 3 + c] * z).exp())
                    .collect();
                let total: f64 = e.iter().sum();
                for c in 0..3 {
                    let want = e[c] / total;
                    let got = pi[r * 3 + c];
                    assert!(
                        (got - want).abs() <= 1e-15,
                        "z {z}, ({r}, {c}): {got} vs {want}"
                    );
                }
            }
        }
        let mut stepped = m.clone();
        let p = stepped.p.clone();
        let pi = m.transition_at(Some(0.7), 1.0);
        let out = stepped.step(&[0.1, -0.2], &[Some(0.7)], 1.0, 1.0);
        for l in 0..3 {
            let want: f64 = (0..3).map(|kk| p[kk] * pi[kk * 3 + l]).sum();
            assert!(
                (out.pred[3 + l] - want).abs() <= 1e-15,
                "state {l}: {:?}",
                out.pred
            );
        }
    }

    /// A copy keeps the factors the cache holds, so a scorer copied keeps
    /// what it factorized, and none of the working space (task 307); in the
    /// factor form (task 479) the factors are the state, which a copy keeps
    /// whole, with no cache and still none of the working space.
    #[test]
    fn a_copy_keeps_the_factors_and_no_working_space() {
        let mut wide = Hmm::new(HmmCfg {
            learn: false,
            ..tests_factor::given(13, 1.0)
        })
        .unwrap();
        wide.step(&[0.1; 13], &[], 1.0, 1.0);
        assert!(wide.factors.row.is_some());
        let copy = wide.clone();
        assert!(copy.factored() && copy.factor_states == wide.factor_states);
        assert!(copy.factors.held.is_empty() && copy.factors.row.is_none());
        assert_eq!(copy.factors.work.kept(), 0);
        let mut scorer = Hmm::new(given(HmmCfg {
            learn: false,
            ..cfg(2, 2)
        }))
        .unwrap();
        scorer.step(&[0.1, 0.2], &[], 1.0, 1.0);
        assert!(scorer.factors.row.is_some());
        let copy = scorer.clone();
        assert_eq!(copy.factors.held.len(), 2);
        assert_eq!(copy.factors.held, scorer.factors.held);
        assert!(copy.factors.held.iter().all(Option::is_some));
        assert!(copy.factors.row.is_none());
        assert_eq!(copy.factors.work.kept(), 0);
    }

    #[test]
    fn the_labels_and_slot_count_follow_k() {
        assert_eq!(
            Hmm::labels(2),
            [
                "filtered_state0",
                "filtered_state1",
                "predicted_state0",
                "predicted_state1",
                "state",
                "loglik"
            ]
        );
        assert_eq!(Hmm::n_outputs_for(2), 6);
        assert_eq!(Hmm::n_outputs_for(4), 10);
    }

    /// Every problem at once: two bad settings are both named, one to a
    /// line.
    #[test]
    fn a_configuration_with_two_problems_reports_both() {
        let e = Hmm::new(HmmCfg {
            precision_prior: 0.0,
            warm_rows: 1,
            ..cfg(2, 2)
        })
        .unwrap_err();
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(lines[0].starts_with("hmm: precision_prior must be"), "{e}");
        assert!(
            lines[1].starts_with("hmm: warm_rows must be at least"),
            "{e}"
        );
    }

    #[test]
    fn a_bad_configuration_is_refused_by_name() {
        let bad = |c: HmmCfg, msg: &str| {
            let e = Hmm::new(c).unwrap_err();
            assert!(e.contains(msg), "{e}");
        };
        bad(
            HmmCfg { k: 1, ..cfg(2, 1) },
            "n_components must be at least 2",
        );
        bad(
            HmmCfg {
                warm_rows: 1025,
                ..cfg(2, 1025)
            },
            "past max_state_bytes of 262144",
        );
        bad(
            HmmCfg {
                precision_prior: 0.0,
                ..cfg(2, 2)
            },
            "precision_prior must be finite and above 0",
        );
        bad(
            HmmCfg {
                learn: false,
                ..cfg(2, 2)
            },
            "with learn off, the model needs means and covs",
        );
        bad(
            HmmCfg {
                means: Some(vec![0.0; 4]),
                ..cfg(2, 2)
            },
            "means and covs must be given together, but only means is",
        );
        bad(
            HmmCfg {
                transition: Some(vec![0.5, 0.4, 0.5, 0.5]),
                ..cfg(2, 2)
            },
            "but row 0 (counting from 0) does not",
        );
        bad(
            HmmCfg {
                warm_rows: 1,
                ..cfg(2, 2)
            },
            "warm_rows must be at least n_components",
        );
        // Given states that cannot be filtered
        // with. Two 2x2 blocks, the first one wrong in each case.
        let given = |c: Vec<f64>| HmmCfg {
            means: Some(vec![-1.0, -1.0, 1.0, 1.0]),
            covs: Some(c),
            ..cfg(2, 2)
        };
        bad(
            given(vec![1.0, 0.5, 0.4, 1.0, 1.0, 0.0, 0.0, 1.0]),
            "the matrix in covs for state 0 (counting from 0) must be symmetric",
        );
        bad(
            given(vec![1.0, 2.0, 2.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
            "the matrix in covs for state 0 (counting from 0) must be positive definite",
        );
        bad(
            HmmCfg {
                means: Some(vec![f64::NAN, 0.0, 1.0, 1.0]),
                ..given(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
            },
            "means must be finite, but it holds NaN",
        );
        // Task 252: no columns, and a transition, means or covs of the
        // wrong size for `k` states over `d` columns, each named with the
        // size it should have been and the size it was.
        bad(
            HmmCfg {
                n_features: 0,
                ..cfg(2, 2)
            },
            "hmm: the model needs at least one feature, but it has none",
        );
        bad(
            HmmCfg {
                transition: Some(vec![0.5; 6]),
                ..cfg(2, 2)
            },
            "hmm: transition must be a 2 by 2 matrix, but it has 6 values",
        );
        bad(
            HmmCfg {
                means: Some(vec![0.0; 3]),
                ..given(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
            },
            "hmm: means must hold one row of 2 values for each of the 2 states, but it has 3 values",
        );
        bad(
            given(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
            "hmm: covs must hold a 2 by 2 matrix for each of the 2 states, but it has 7 values",
        );
    }

    /// `k` sizes the transition matrix, `k²` cells, its counts and `k`
    /// states' accumulators before the first row, so it has a ceiling, 2^10,
    /// refused by name with its value before anything is built: `k = 2^62`
    /// with `warm_rows = 2^62` grew memory without bound, and a transition
    /// beside it would have overflowed `k * k`. Below the ceiling the cap
    /// holds the memory: 1,025 states, past the 1,024 the count was once
    /// held to, build under a cap that takes them (PLAN 700), and a state
    /// that carries a `k` past the ceiling is refused at load.
    #[test]
    fn k_past_the_ceiling_is_refused_by_name() {
        for k in [Hmm::MAX_K + 1, 1 << 40, 1 << 62] {
            for transition in [None, Some(vec![0.5; 4])] {
                let Err(e) = Hmm::new(HmmCfg {
                    warm_rows: k,
                    transition,
                    ..cfg(2, k)
                }) else {
                    panic!("accepted k = {k}")
                };
                assert!(
                    e.contains(&format!(
                        "hmm: n_components must be at most 268435456, but it is {k}"
                    )),
                    "{e}"
                );
            }
        }
        // The states' matrices are held to the cap (review 584, X3-3): past
        // the default at 1,024 states, and taken under a cap that holds
        // them on both sides of the 1,024 once a ceiling; one byte below
        // their bytes is refused.
        for k in [1024usize, 1025] {
            assert!(
                Hmm::new(HmmCfg {
                    warm_rows: k,
                    ..cfg(2, k)
                })
                .is_err_and(|e| e.contains("transition matrices"))
            );
            let need = Hmm::chain_bytes(k, 2);
            let at = |cap: u64| {
                Hmm::new(HmmCfg {
                    warm_rows: k,
                    extras: Some(Box::new(HmmCfgExtras {
                        max_state_bytes: Some(cap),
                        ..Default::default()
                    })),
                    ..cfg(2, k)
                })
            };
            assert_eq!(at(need).unwrap().transition().len(), k * k);
            assert!(at(need - 1).is_err_and(|e| e.contains("transition matrices")));
        }
        let mut state = Hmm::new(cfg(2, 2)).unwrap().state();
        let crate::ModelState::Hmm(inner) = &mut state.model else {
            unreachable!()
        };
        inner.cfg.k = Hmm::MAX_K + 1;
        let Err(crate::StateError::Invalid(e)) = Hmm::restore(&state) else {
            panic!("a state with k past the ceiling loaded")
        };
        assert!(e.contains("n_components must be at most 268435456"), "{e}");
    }

    /// Under `tvtp` the matrix is `softmax(A + B·z)` and the counts are not
    /// learned, so a `transition` prior beside it is read by nothing: refused
    /// by name, where it was taken and ignored (review 2026-10-06, CE4).
    #[test]
    fn a_transition_beside_tvtp_is_refused_by_name() {
        let tvtp = Some((vec![0.0; 4], vec![0.0; 4]));
        let Err(e) = Hmm::new(HmmCfg {
            transition: Some(vec![0.9, 0.1, 0.2, 0.8]),
            tvtp: tvtp.clone(),
            ..cfg(2, 2)
        }) else {
            panic!("accepted")
        };
        assert!(
            e.contains("hmm: transition") && e.contains("tvtp_coef"),
            "{e}"
        );
        assert!(Hmm::new(HmmCfg { tvtp, ..cfg(2, 2) }).is_ok());
    }

    /// An `hmm` has no window, so its states' accumulators keep no runs, as
    /// every other owner without a window keeps none (docs/PLAN.md task 128;
    /// review 2026-09-26, C3).
    #[test]
    fn an_hmm_keeps_no_runs() {
        let m = Hmm::new(cfg(2, 2)).unwrap();
        assert!(m.states.iter().all(|s| !s.keeps_runs()));
    }

    // The mutation survivors of the weekly pass (docs/PLAN.md task 158).

    /// Two states given at `±3` in two columns, unit covariances.
    fn given(c: HmmCfg) -> HmmCfg {
        HmmCfg {
            means: Some(vec![-3.0, -3.0, 3.0, 3.0]),
            covs: Some(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
            ..c
        }
    }

    /// The configuration's edges, each where the docs put it, and the shapes
    /// read at `k = 3`, where `k·k`, `k·d` and `k + k` part.
    #[test]
    fn the_configuration_edges_are_where_the_docs_put_them() {
        let bad = |c: HmmCfg, msg: &str| {
            let e = Hmm::new(c).unwrap_err();
            assert!(e.contains(msg), "{e}");
        };
        for tau in [-1.0, f64::INFINITY] {
            bad(
                HmmCfg {
                    transition_prior: tau,
                    ..cfg(2, 2)
                },
                "transition_prior must be finite and at least 0",
            );
        }
        bad(
            HmmCfg {
                min_weight: -1.0,
                ..cfg(2, 2)
            },
            "min_weight must be at least 0",
        );
        // A row that sums to one with a negative cell is not a distribution.
        bad(
            HmmCfg {
                transition: Some(vec![1.5, -0.5, 0.5, 0.5]),
                ..cfg(2, 2)
            },
            "but row 0 (counting from 0) does not",
        );
        bad(
            HmmCfg {
                tvtp: Some((vec![0.0; 3], vec![0.0; 4])),
                ..cfg(2, 2)
            },
            "tvtp_coef must hold two 2 by 2 matrices",
        );
        bad(
            HmmCfg {
                tvtp: Some((vec![0.0; 4], vec![0.0; 3])),
                ..cfg(2, 2)
            },
            "tvtp_coef must hold two 2 by 2 matrices",
        );
        // Three states in two columns, every shape right, a cell of zero;
        // and the same states under `tvtp`, which takes no `transition`
        // (review 2026-10-06, CE4).
        let eye = [1.0, 0.0, 0.0, 1.0];
        let given = HmmCfg {
            learn: false,
            means: Some(vec![-3.0, 0.0, 0.0, 0.0, 3.0, 0.0]),
            covs: Some(eye.repeat(3)),
            ..cfg(2, 3)
        };
        let m = Hmm::new(HmmCfg {
            transition: Some(vec![1.0, 0.0, 0.0, 0.2, 0.5, 0.3, 0.0, 0.5, 0.5]),
            ..given.clone()
        })
        .unwrap();
        assert_eq!(m.transition().len(), 9);
        let m = Hmm::new(HmmCfg {
            tvtp: Some((vec![0.1; 9], vec![0.2; 9])),
            ..given
        })
        .unwrap();
        assert_eq!(m.transition().len(), 9);
        // `warm_rows` of `k` exactly seeds `k` states.
        let mut m = Hmm::new(HmmCfg {
            warm_rows: 3,
            ..cfg(2, 3)
        })
        .unwrap();
        for x in [[-3.0, 0.0], [0.0, 0.0], [3.0, 0.0]] {
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.seeded);
    }

    /// A state covariance is held to symmetry cell by cell, each upper entry
    /// against its lower one, to `1e-12` of the larger plus `1e-12`. Of
    /// three columns, an asymmetry in `[1][2]` alone is found and named; one
    /// at the tolerance exactly is rounding and is taken, as is one under it
    /// at a large scale or a tiny one.
    #[test]
    fn a_state_covariance_is_symmetric_to_a_tolerance() {
        let with = |first: Vec<f64>| {
            let d = if first.len() == 9 { 3 } else { 2 };
            let mut covs = first;
            covs.extend((0..d * d).map(|ij| f64::from(ij / d == ij % d)));
            HmmCfg {
                means: Some((0..2 * d).map(|i| i as f64).collect()),
                covs: Some(covs),
                ..cfg(d, 2)
            }
        };
        let e = Hmm::new(with(vec![4.0, 1.0, 0.5, 1.0, 4.0, 0.9, 0.5, 0.5, 4.0])).unwrap_err();
        assert!(
            e.contains(
                "state 0 (counting from 0) must be symmetric, but its entry at row 1, column 2 is 0.9, and at row 2, column 1 is 0.5"
            ),
            "{e}"
        );
        let mut c = 1e-12f64;
        while 1e-12 * (1.0 + c) != c {
            c = 1e-12 * (1.0 + c);
        }
        assert_eq!((0.0 - c).abs(), 1e-12 * (1.0 + 0.0f64.max(c)));
        Hmm::new(with(vec![1.0, 0.0, c, 1.0])).unwrap();
        Hmm::new(with(vec![1e7, 1e6, 1e6 * (1.0 + 1e-13), 1e7])).unwrap();
        Hmm::new(with(vec![1.0, 0.0, 5e-13, 1.0])).unwrap();
    }

    /// With no prior mass (`transition_prior = 0`), no counts yet and no
    /// `Π₀` given, a row of `Π` has nothing to normalise and is uniform, the
    /// flat prior's mean, and the filter runs.
    #[test]
    fn a_transition_row_with_no_mass_is_uniform() {
        for k in [2, 3] {
            let mut m = Hmm::new(HmmCfg {
                learn: false,
                transition_prior: 0.0,
                means: Some((0..2 * k).map(|i| i as f64).collect()),
                covs: Some([1.0, 0.0, 0.0, 1.0].repeat(k)),
                ..cfg(2, k)
            })
            .unwrap();
            let u = 1.0 / k as f64;
            assert_eq!(m.transition(), vec![u; k * k]);
            let out = m.step(&[0.5, 0.5], &[], 1.0, 1.0);
            assert!(out.pred.iter().all(|v| v.is_finite()), "{out:?}");
        }
    }

    /// With no prior mass (`transition_prior = 0`) and a `Π₀` given, a row
    /// with no counts is `Π₀`: the row `(counts + τ·K·Π₀)/(its sum)` is `Π₀`
    /// at every `τ > 0` before a count, and so its limit at 0. Under `learn =
    /// false` the filter then runs on the matrix it was given, where it ran
    /// on a uniform one and never used `Π₀` (docs/PLAN.md task 158).
    #[test]
    fn a_row_with_no_mass_is_the_given_matrix() {
        let pi0 = vec![0.9, 0.1, 0.2, 0.8];
        let mut m = Hmm::new(given(HmmCfg {
            learn: false,
            transition_prior: 0.0,
            transition: Some(pi0.clone()),
            ..cfg(2, 2)
        }))
        .unwrap();
        assert_eq!(m.transition(), pi0);
        // From the uniform start, p̃ = [1/2, 1/2]·Π₀ = [0.55, 0.45]; a uniform
        // chain would give [0.5, 0.5].
        let out = m.step(&[0.0, 0.0], &[], 1.0, 1.0);
        assert!(
            (out.pred[2] - 0.55).abs() < 1e-12,
            "p̃ {:?}",
            &out.pred[2..4]
        );
        assert!(
            (out.pred[3] - 0.45).abs() < 1e-12,
            "p̃ {:?}",
            &out.pred[2..4]
        );
    }

    /// Under `tvtp` the filter is Hamilton's with `Π(t) = softmaxₗ(Aₖₗ +
    /// Bₖₗ·zₜ)`, `zₜ` the row's exogenous value from `y[0]`, and 0 where it is
    /// missing or not finite: the longhand at fixed states, every row, from
    /// `step` and from `predict_with`.
    #[test]
    fn tvtp_filters_with_the_matrix_of_each_rows_exogenous_value() {
        let (d, k) = (2usize, 2usize);
        let (a, b) = (vec![0.5, -0.3, 0.1, 0.8], vec![0.2, 1.5, -0.7, 0.4]);
        let mut m = Hmm::new(given(HmmCfg {
            learn: false,
            tvtp: Some((a.clone(), b.clone())),
            ..cfg(d, k)
        }))
        .unwrap();
        let ridge = 1e-3;
        let zs = [
            Some(0.3),
            Some(-2.0),
            None,
            Some(1.7),
            Some(f64::NAN),
            Some(0.6),
        ];
        let mut p = vec![0.5, 0.5];
        for (t, (x, _)) in stream(60, 7, 4).into_iter().enumerate() {
            let y = [zs[t % zs.len()]];
            let z = y[0].filter(|v| v.is_finite()).unwrap_or(0.0);
            let pi: Vec<f64> = (0..k * k)
                .map(|rc| {
                    let r = rc / k;
                    let num = (a[rc] + b[rc] * z).exp();
                    let den: f64 = (0..k)
                        .map(|c| (a[r * k + c] + b[r * k + c] * z).exp())
                        .sum();
                    num / den
                })
                .collect();
            let pred: Vec<f64> = (0..k)
                .map(|l| (0..k).map(|kk| p[kk] * pi[kk * k + l]).sum())
                .collect();
            let f: Vec<f64> = (0..k)
                .map(|l| {
                    let c = if l == 0 { -3.0 } else { 3.0 };
                    let q: f64 = x.iter().map(|xi| (xi - c).powi(2) / (1.0 + ridge)).sum();
                    (-0.5
                        * (d as f64 * std::f64::consts::TAU.ln()
                            + d as f64 * (1.0 + ridge).ln()
                            + q))
                        .exp()
                })
                .collect();
            let zsum: f64 = (0..k).map(|l| pred[l] * f[l]).sum();
            let shown = m.predict_with(&x, &y, 1.0).pred;
            let step = m.step(&x, &y, 1.0, 1.0).pred;
            assert_eq!(shown, step, "row {t}");
            for c in 0..k {
                assert!(
                    (step[k + c] - pred[c]).abs() < 1e-12,
                    "row {t}: predicted_state{c}"
                );
            }
            assert!(
                (step[2 * k + 1] - zsum.ln()).abs() < 1e-9,
                "row {t}: loglik"
            );
            p = (0..k).map(|l| pred[l] * f[l] / zsum).collect();
        }
    }

    /// The softmax is taken about the largest logit, so logits in the
    /// hundreds give the distribution they define rather than `inf / inf`.
    #[test]
    fn tvtp_logits_in_the_hundreds_are_a_distribution() {
        let m = Hmm::new(given(HmmCfg {
            learn: false,
            tvtp: Some((vec![1000.0, 999.0, 0.0, 0.0], vec![0.0; 4])),
            ..cfg(2, 2)
        }))
        .unwrap();
        let pi = m.transition_at(Some(0.0), 1.0);
        let e = (-1.0f64).exp();
        assert!((pi[0] - 1.0 / (1.0 + e)).abs() < 1e-15, "{pi:?}");
        assert!((pi[1] - e / (1.0 + e)).abs() < 1e-15, "{pi:?}");
    }

    /// `shared` pools the states' covariances by their weights, `πₛ = nₛ/Σn`
    /// -- and by `1/K` when no state has any weight, here after a gap the
    /// decay took the whole history in -- and scores every state against the
    /// pool: the Gaussian from the test oracle's eigendecomposition
    /// (`crate::oracle`), nothing shared with the model's Cholesky, from the
    /// model's own states.
    #[test]
    fn shared_pools_the_states_by_their_weights_or_evenly_with_none() {
        let mut m = Hmm::new(given(HmmCfg {
            covariance: Covariance::Shared,
            decay: Decay::Halflife(1.0),
            ..cfg(2, 2)
        }))
        .unwrap();
        // Unequal weights: most rows near the second state.
        for (i, (x, _)) in stream(40, 3, 10).into_iter().enumerate() {
            let w = if i % 10 < 3 { 0.2 } else { 1.0 };
            m.step(&x, &[], 0.1, w);
        }
        let x = [0.4, -0.7];
        let want = |m: &Hmm| -> Vec<f64> {
            let weights: Vec<f64> = m.states.iter().map(EwCov::n_eff).collect();
            let total: f64 = weights.iter().sum();
            let mut pool = vec![0.0; 4];
            for (s, state) in m.states.iter().enumerate() {
                let pi = if total > 0.0 { weights[s] / total } else { 0.5 };
                for (p, c) in pool.iter_mut().zip(state.comoments().to_full()) {
                    *p += pi * c;
                }
                pool[0] += pi * m.ridge(s);
                pool[3] += pi * m.ridge(s);
            }
            m.states
                .iter()
                .map(|s| {
                    let delta = [s.deviation(0, x[0]), s.deviation(1, x[1])];
                    crate::oracle::gaussian_log_density(&pool, &delta)
                })
                .collect()
        };
        // Task 274: the model's one Cholesky factor of the pool against the
        // oracle's eigendecomposition of it, each side's rounding bounded
        // (`crate::oracle`); the pool itself is the same sums on both
        // sides. It was `1e-9` relative.
        // Measured on aarch64 (macOS): at most 0.083 of the bound.
        let bound = |m: &Hmm, s: usize| -> f64 {
            let weights: Vec<f64> = m.states.iter().map(EwCov::n_eff).collect();
            let total: f64 = weights.iter().sum();
            let mut pool = vec![0.0; 4];
            for (t, state) in m.states.iter().enumerate() {
                let pi = if total > 0.0 { weights[t] / total } else { 0.5 };
                for (p, c) in pool.iter_mut().zip(state.comoments().to_full()) {
                    *p += pi * c;
                }
                pool[0] += pi * m.ridge(t);
                pool[3] += pi * m.ridge(t);
            }
            let st = &m.states[s];
            let delta = [st.deviation(0, x[0]), st.deviation(1, x[1])];
            crate::oracle::cholesky_log_density_error(&pool, &delta)
                + crate::oracle::gaussian_log_density_error(&pool, &delta)
        };
        let w: Vec<f64> = m.states.iter().map(EwCov::n_eff).collect();
        assert!(
            (w[0] - w[1]).abs() > 0.1 * (w[0] + w[1]),
            "the weights are unequal: {w:?}"
        );
        let (got, expect) = (m.log_densities(&x).unwrap(), want(&m));
        for s in 0..2 {
            crate::oracle::assert_within(got[s], expect[s], bound(&m, s), "pooled density");
        }
        // A gap of two thousand half-lives: every state's weight is 0.
        m.step(&x, &[], 2000.0, 0.0);
        assert!(m.states.iter().all(|s| s.n_eff() == 0.0));
        let (got, expect) = (m.log_densities(&x).unwrap(), want(&m));
        for s in 0..2 {
            crate::oracle::assert_within(got[s], expect[s], bound(&m, s), "pooled density");
        }
        let fails = m.solve_failures;
        let out = m.step(&x, &[], 1.0, 1.0);
        assert!(out.pred.iter().all(|v| v.is_finite()), "{out:?}");
        assert_eq!(m.solve_failures, fails);
    }

    /// The predicted state is the first maximum of `p̃`: on the first row,
    /// with a uniform chain, `p̃` is flat and the state is 0.
    #[test]
    fn a_tie_in_the_predicted_state_reports_the_first() {
        let mut m = Hmm::new(given(HmmCfg {
            learn: false,
            ..cfg(2, 2)
        }))
        .unwrap();
        let out = m.step(&[2.0, 2.0], &[], 1.0, 1.0);
        assert_eq!(out.pred[2], out.pred[3], "p̃ is flat");
        assert_eq!(out.pred[4], 0.0);
    }

    /// The warm-up replay assigns each buffered row to its nearest centre,
    /// the first on a tie: a row midway between the two first rows goes to
    /// the first state.
    #[test]
    fn a_seeding_row_midway_goes_to_the_first_centre() {
        let mut m = Hmm::new(HmmCfg {
            warm_rows: 3,
            seed_rule: SeedRule::First,
            ..cfg(2, 2)
        })
        .unwrap();
        for x in [[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]] {
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.seeded);
        assert_eq!(m.n_eff_of(0), 2.0);
        assert_eq!(m.n_eff_of(1), 1.0);
    }

    /// A row of no weight, a row past the input bound -- a row of weight 0
    /// by the rule every model keeps (`OnlineModel`, task 183) -- and a row
    /// that fails to score, against a state whose moments hold a NaN, age
    /// the transition counts by the row's decay: one half-life halves them.
    /// Only the failure is counted; the row past the bound, `1e300`, was
    /// itself the failing row, its quadratic form overflowing.
    #[test]
    fn a_row_that_learns_nothing_ages_the_counts() {
        for (x, w, broken) in [
            ([0.5, 0.5], 0.0, false),
            ([1e300, 1e300], 1.0, false),
            ([0.5, 0.5], 1.0, true),
        ] {
            let case = format!("{x:?} at weight {w}");
            let mut m = Hmm::new(HmmCfg {
                decay: Decay::Halflife(10.0),
                ..cfg(2, 2)
            })
            .unwrap();
            for (row, _) in stream(200, 11, 40) {
                m.step(&row, &[], 1.0, 1.0);
            }
            if broken {
                m.states[1].update(&[f64::NAN, f64::NAN], 1.0, 1.0);
                m.factors.clear();
            }
            let (a, fails) = (m.a.clone(), m.solve_failures);
            assert!(a.iter().all(|v| *v > 0.0));
            m.step(&x, &[], 10.0, w);
            let halved: Vec<f64> = a.iter().map(|v| 0.5 * v).collect();
            assert_eq!(m.a, halved, "{case}");
            assert_eq!(m.solve_failures, fails + u64::from(broken), "{case}");
        }
        // The factor form (task 479): the broken row is one that overflows
        // every quadratic form against states of spread 1e-300, kept there
        // by rows on their means, in runs, so every transition is counted.
        let d = 13;
        for (x, w, broken) in [(0.5, 0.0, false), (1e300, 1.0, false), (1e90, 1.0, true)] {
            let case = format!("{d} features, {x} at weight {w}");
            let mut m = Hmm::new(HmmCfg {
                decay: Decay::Halflife(10.0),
                precision_prior: 1e-300,
                ..tests_factor::given(d, 1e-300)
            })
            .unwrap();
            for i in 0..40 {
                let at = if (i / 5) % 2 == 0 { -3.0 } else { 3.0 };
                m.step(&vec![at; d], &[], 1.0, 1.0);
            }
            assert!(m.factored(), "{case}");
            let (a, fails) = (m.a.clone(), m.solve_failures);
            assert!(a.iter().all(|v| *v > 0.0), "{case}: {a:?}");
            m.step(&vec![x; d], &[], 10.0, w);
            let halved: Vec<f64> = a.iter().map(|v| 0.5 * v).collect();
            assert_eq!(m.a, halved, "{case}");
            assert_eq!(m.solve_failures, fails + u64::from(broken), "{case}");
        }
    }

    /// A row whose feature is not usable cannot be scored or learned, in
    /// every covariance shape: it reports nulls and is a row of weight 0, by
    /// the rule every model keeps (`OnlineModel`) -- `n_eff`, the counts and
    /// each state's weight decay by the row's `lam`, no mean or co-moment
    /// moves, `p` stays, no failure is counted -- and the rows after it are
    /// scored. Its state is the same row's at weight 0, its feature finite,
    /// byte for byte. Under `full` and `shared` the quadratic form's clamp,
    /// `f64::max(NaN, 0.0)`, read the row as a form of 0, sitting on every
    /// state's mean, and it was learned; under `diagonal` its NaN density
    /// refused it, and the ageing's zero-weight update formed `0 · NaN` in
    /// every co-moment, as it did on a row of no weight in every shape (task
    /// 181). Task 181 counted a failure for such a row with a weight, which
    /// a row of weight 0 does not (task 183).
    #[test]
    fn a_row_that_is_not_a_number_moves_nothing_in_any_shape() {
        let decay = Decay::Halflife(10.0);
        let lam = decay.factor(1.0);
        let bytes = |m: &Hmm| rmp_serde::to_vec(&m.state()).unwrap();
        for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            for (x, w) in [
                ([f64::NAN, 0.5], 1.0),
                ([0.5, f64::NAN], 1.0),
                ([f64::NAN, 0.5], 0.0),
                ([2.0 * crate::INPUT_BOUND, 0.5], 1.0),
            ] {
                let case = format!("{covariance:?}, {x:?} at weight {w}");
                let mut m = Hmm::new(HmmCfg {
                    decay,
                    covariance,
                    ..cfg(2, 2)
                })
                .unwrap();
                for (row, _) in stream(200, 11, 40) {
                    m.step(&row, &[], 1.0, 1.0);
                }
                let before = m.clone();
                let finite = x.map(|v| if crate::usable(v) { v } else { 0.25 });
                let mut no_weight = m.clone();
                no_weight.step(&finite, &[], 1.0, 0.0);
                let out = m.step(&x, &[], 1.0, w);
                assert!(out.pred.iter().all(|v| v.is_nan()), "{case}: {out:?}");
                assert_eq!(bytes(&m), bytes(&no_weight), "{case}");
                assert_eq!(m.solve_failures, before.solve_failures, "{case}");
                assert_eq!(m.n_eff, lam * before.n_eff, "{case}");
                assert_eq!(m.p, before.p, "{case}");
                let aged: Vec<f64> = before.a.iter().map(|v| lam * v).collect();
                assert_eq!(m.a, aged, "{case}");
                assert_eq!(m.n_states(), 2, "{case}");
                for s in 0..2 {
                    assert_eq!(m.moments_of(s), before.moments_of(s), "{case}, state {s}");
                    assert_eq!(m.n_eff_of(s), lam * before.n_eff_of(s), "{case}, state {s}");
                }
                for (row, _) in stream(20, 12, 40) {
                    let out = m.step(&row, &[], 1.0, 1.0);
                    assert!(out.pred.iter().all(|v| v.is_finite()), "{case}: {out:?}");
                }
                assert_eq!(m.solve_failures, before.solve_failures, "{case}");
            }
        }
    }

    /// A row that is not usable before the states are seeded is refused as
    /// one after them is (`a_row_that_is_not_a_number_moves_nothing_in_any_
    /// shape`): nulls, the clock aged -- `n_eff` and every buffered weight
    /// by the row's `lam` -- no failure, and it is not buffered, so seeding
    /// never replays it into a state. It was buffered, the replay put its NaN
    /// in a state, and every row after the seeding was a failure: rows 21 to
    /// 39 of 40 (task 182, which counted a failure for it with a weight; a
    /// row of weight 0 counts none, task 183).
    #[test]
    fn a_warm_up_row_that_is_not_a_number_is_refused_and_not_buffered() {
        let decay = Decay::Halflife(10.0);
        let lam = decay.factor(1.0);
        for (bad, w) in [
            ([f64::NAN, 0.5], 1.0),
            ([0.5, f64::INFINITY], 1.0),
            ([f64::NAN, 0.5], 0.0),
            ([0.5, -2.0 * crate::INPUT_BOUND], 1.0),
        ] {
            let case = format!("{bad:?} at weight {w}");
            let mut m = Hmm::new(HmmCfg { decay, ..cfg(2, 2) }).unwrap();
            for (i, (row, _)) in stream(40, 3, 10).iter().enumerate() {
                if i != 5 {
                    let out = m.step(row, &[], 1.0, 1.0);
                    if i > 20 {
                        assert!(
                            out.pred.iter().all(|v| v.is_finite()),
                            "{case}, row {i}: {out:?}"
                        );
                    }
                    continue;
                }
                let before = m.clone();
                let out = m.step(&bad, &[], 1.0, w);
                assert!(out.pred.iter().all(|v| v.is_nan()), "{case}: {out:?}");
                assert_eq!(m.solve_failures, 0, "{case}");
                assert_eq!(m.n_eff, lam * before.n_eff, "{case}");
                let aged: Vec<(Vec<f64>, f64)> = before
                    .buffer
                    .iter()
                    .map(|(x, v)| (x.clone(), lam * v))
                    .collect();
                assert_eq!(m.buffer, aged, "{case}");
                assert!(!m.seeded, "{case}");
            }
            assert!(m.seeded, "{case}");
            assert_eq!(m.solve_failures, 0, "{case}");
        }
    }

    /// The filtered joint `ξ` sums to one over its cells, so a learned row
    /// adds its weight to the counts -- also a row far from every state,
    /// whose densities are each too small to be a double; the reference the
    /// joint is scaled about cancels.
    #[test]
    fn a_row_far_from_every_state_still_adds_its_weight_to_the_counts() {
        let mut m = Hmm::new(given(cfg(2, 2))).unwrap();
        let x = [40.0, 40.0];
        let logf = m.log_densities(&x).unwrap();
        assert!(logf.iter().all(|l| l.exp() == 0.0), "{logf:?}");
        let before: f64 = m.a.iter().sum();
        let out = m.step(&x, &[], 1.0, 0.7);
        assert!(out.pred.iter().all(|v| v.is_finite()), "{out:?}");
        let after: f64 = m.a.iter().sum();
        assert!(
            (after - (before + 0.7)).abs() < 1e-12,
            "{before} -> {after}"
        );
    }

    /// A row whose most likely state the chain gives no way to reach (no
    /// prior mass, and counts that never left the first state) is a row of
    /// the state it can be in, however unlikely there: the whole of its
    /// weight is a transition from the first state to itself.
    #[test]
    fn a_row_the_chain_cannot_reach_teaches_the_counts_the_state_it_can() {
        let mut m = Hmm::new(given(HmmCfg {
            transition_prior: 0.0,
            ..cfg(2, 2)
        }))
        .unwrap();
        // Far on the first state's side, lightly: the filter lands on it
        // exactly, and the counts learn only "from either state to it".
        m.step(&[-80.0, -80.0], &[], 1.0, 1e-6);
        assert_eq!(m.filtered(), &[1.0, 0.0]);
        assert_eq!(m.transition(), vec![1.0, 0.0, 1.0, 0.0]);
        // Far on the second state's side: its density is the larger by more
        // than a double spans, and `p̃` gives it nothing.
        let x = [80.0, 80.0];
        let logf = m.log_densities(&x).unwrap();
        assert!((logf[0] - logf[1]).exp() == 0.0, "{logf:?}");
        let a = m.a.clone();
        let out = m.step(&x, &[], 1.0, 1.0);
        assert_eq!(&out.pred[2..4], &[1.0, 0.0], "p̃");
        assert_eq!(m.a, vec![a[0] + 1.0, a[1], a[2], a[3]]);
        assert!(m.transition().iter().all(|v| v.is_finite()));
        let next = m.step(&[-3.0, -3.0], &[], 1.0, 1.0);
        assert!(next.pred.iter().all(|v| v.is_finite()), "{next:?}");
    }

    /// Each shape check refuses alone: too few states, a short count
    /// matrix; and the shapes that are right restore, at `k = 3`, and with
    /// rows still buffered for the warm-up. The factor cache is derived, so
    /// a model with its factors built equals itself read back without them.
    #[test]
    fn each_shape_check_refuses_alone_and_the_right_shapes_restore() {
        use crate::{ModelState, StateError};
        let refuse = |edit: &dyn Fn(&mut Hmm)| {
            let mut s = Hmm::new(cfg(2, 2)).unwrap().state();
            let ModelState::Hmm(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            match Hmm::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
                other => panic!("{other:?}"),
            }
        };
        refuse(&|m| {
            m.states.pop();
        });
        refuse(&|m| {
            m.a.pop();
        });
        let three = Hmm::new(cfg(2, 3)).unwrap();
        assert_eq!(Hmm::restore(&three.state()).unwrap(), three);
        let mut warming = Hmm::new(cfg(2, 2)).unwrap();
        for (x, _) in stream(5, 3, 2) {
            warming.step(&x, &[], 1.0, 1.0);
        }
        assert_eq!(warming.buffer.len(), 5);
        assert_eq!(Hmm::restore(&warming.state()).unwrap(), warming);
        let mut scorer = Hmm::new(given(HmmCfg {
            learn: false,
            ..cfg(2, 2)
        }))
        .unwrap();
        scorer.step(&[0.1, 0.2], &[], 1.0, 1.0);
        assert!(scorer.factors.peek(0).is_some(), "the cache is built");
        let bytes = rmp_serde::to_vec(&scorer.state()).unwrap();
        let back = Hmm::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert!(back.factors.peek(0).is_none(), "and not written");
        assert_eq!(back, scorer);
        // The factor form (task 479): a factor a state, of the cfg's width,
        // with no co-moments beside them, and only where it is taken up --
        // under `full`, seeded, at `FACTOR_FROM` features or more.
        let wide = Hmm::new(tests_factor::given(13, 1.0)).unwrap();
        assert!(wide.factored());
        assert_eq!(Hmm::restore(&wide.state()).unwrap(), wide);
        let narrow = EwFactor::take_up(
            &EwCov::with_precision_prior(12, 1.0).unwrap(),
            SpdFactor::scaled_identity(12, 1.0).unwrap(),
        );
        let refuse_wide = |edit: &dyn Fn(&mut Hmm)| {
            let mut s = wide.state();
            let ModelState::Hmm(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            match Hmm::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
                other => panic!("{other:?}"),
            }
        };
        refuse_wide(&|m| {
            m.factor_states.pop();
        });
        refuse_wide(&|m| m.factor_states[1] = narrow.clone());
        refuse_wide(&|m| m.states = vec![EwCov::new(13), EwCov::new(13)]);
        refuse_wide(&|m| m.seeded = false);
        refuse_wide(&|m| m.cfg.covariance = Covariance::Shared);
        let mut s = Hmm::new(tests_factor::given(12, 1.0)).unwrap().state();
        let ModelState::Hmm(inner) = &mut s.model else {
            unreachable!()
        };
        assert!(!inner.factored());
        inner.states.clear();
        inner.factor_states = vec![narrow.clone(), narrow.clone()];
        match Hmm::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "12: {e}"),
            other => panic!("12: {other:?}"),
        }
    }

    /// The factors rebuilt in the cache's kept working space -- the factors
    /// a learned row dropped and faer's scratch -- are the
    /// ones a cache built afresh gives, to the bit: every output of every
    /// row, a zero-weight row's among them, and the state's `Debug`, which
    /// shows none of the working space (task 298). The kept model writes
    /// over a dropped factor on every learned row once seeded.
    #[test]
    fn factors_rebuilt_in_the_kept_working_space_are_the_fresh_ones() {
        let mut kept = Hmm::new(cfg(2, 3)).unwrap();
        let mut fresh = kept.clone();
        let mut written_over = 0;
        for (i, (x, _)) in stream(400, 7, 30).iter().enumerate() {
            let w = if i % 37 == 5 { 0.0 } else { 1.0 };
            fresh.factors.work = FactorWork::default();
            fresh.factors.row = None;
            written_over += usize::from(kept.factors.work.kept() == 3);
            let a = kept.step(x, &[], 1.0, w);
            let b = fresh.step(x, &[], 1.0, w);
            let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.pred), bits(&b.pred), "row {i}");
            assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
        }
        assert!(kept.seeded && written_over > 300, "{written_over}");
        assert_eq!(
            format!("{:?}", kept.state()),
            format!("{:?}", fresh.state())
        );
        let shown = format!("{kept:?}");
        assert!(shown.contains("factors: Factors(") && !shown.contains("FactorWork"));
        // The factor form (task 479) builds no factor: its kept working
        // space is the row's and the one matrix the prior's move factorizes
        // in, and a fresh one reads the same bits.
        let d = 13;
        let mut kept = Hmm::new(tests_factor::wide(d, Decay::Halflife(30.0))).unwrap();
        let mut fresh = kept.clone();
        for (i, (x, dt)) in tests_factor::blobs(d, 400, 7).iter().enumerate() {
            let w = if i % 37 == 5 { 0.0 } else { 1.0 };
            fresh.factors.work = FactorWork::default();
            fresh.factors.row = None;
            let a = kept.step(x, &[], *dt, w);
            let b = fresh.step(x, &[], *dt, w);
            let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.pred), bits(&b.pred), "{d} features, row {i}");
            assert_eq!(
                a.n_eff.to_bits(),
                b.n_eff.to_bits(),
                "{d} features, row {i}"
            );
        }
        assert!(kept.factored() && kept.factors.held.is_empty());
        assert_eq!(
            kept.factors.work.kept(),
            1,
            "the prior's move's matrix alone"
        );
        assert_eq!(kept, fresh);
    }

    /// The factor cache is the `full` shape's, built once the states are
    /// seeded (`ensure_factors`): a `diagonal` model builds none, nor does a
    /// `full` one still warming up.
    #[test]
    fn only_a_seeded_full_model_builds_factors() {
        let mut diag = Hmm::new(given(HmmCfg {
            learn: false,
            covariance: Covariance::Diagonal,
            ..cfg(2, 2)
        }))
        .unwrap();
        diag.step(&[0.1, 0.2], &[], 1.0, 1.0);
        assert!(diag.factors.peek(0).is_none(), "diagonal");
        let mut warming = Hmm::new(cfg(2, 2)).unwrap();
        warming.step(&[0.1, 0.2], &[], 1.0, 1.0);
        assert!(!warming.seeded);
        assert!(warming.factors.peek(0).is_none(), "warming up");
        let mut full = Hmm::new(given(HmmCfg {
            learn: false,
            ..cfg(2, 2)
        }))
        .unwrap();
        full.step(&[0.1, 0.2], &[], 1.0, 1.0);
        assert!(full.factors.peek(0).is_some() && full.factors.peek(1).is_some());
        // At `FACTOR_FROM` features the factors are the states (task 479):
        // the cache builds none, and a model still warming up holds neither.
        let mut wide = Hmm::new(HmmCfg {
            learn: false,
            ..tests_factor::given(13, 1.0)
        })
        .unwrap();
        wide.step(&[0.1; 13], &[], 1.0, 1.0);
        assert!(wide.factored() && wide.factors.peek(0).is_none());
        let mut warming = Hmm::new(tests_factor::wide(13, Decay::Halflife(5.0))).unwrap();
        warming.step(&[0.1; 13], &[], 1.0, 1.0);
        assert!(!warming.seeded && !warming.factored());
        assert!(warming.factors.peek(0).is_none(), "warming up");
    }

    /// Task 252: a filter that does not learn, handed a row of no weight and
    /// a row whose density no state gives a finite value -- a quadratic form
    /// overflowing against states of spread `1e-300` -- ages `n_eff` by the
    /// step's decay and leaves its states and its filtered probabilities
    /// exactly where they were; the second is counted as a failure and reads
    /// nulls.
    #[test]
    fn a_filter_that_does_not_learn_leaves_its_states_on_every_row_it_ages() {
        let mut m = Hmm::new(HmmCfg {
            learn: false,
            decay: Decay::Lam(0.5),
            precision_prior: 1e-300,
            means: Some(vec![0.0, 1.0]),
            covs: Some(vec![1e-300, 1e-300]),
            ..cfg(1, 2)
        })
        .unwrap();
        // One usable row, near the second state, so the probabilities move
        // off the prior and `n_eff` is 1.
        let first = m.step(&[1.0], &[], 0.0, 1.0);
        assert!(first.pred.iter().all(|v| v.is_finite()), "{first:?}");
        assert_eq!(m.n_eff(), 1.0);
        let (states, p, failures) = (m.states.clone(), m.p.clone(), m.solve_failures);

        let idle = m.step(&[0.5], &[], 1.0, 0.0);
        assert_eq!(idle.n_eff, 1.0, "read before the row's decay");
        assert_eq!(m.n_eff(), 0.5, "aged by lam");
        assert_eq!(
            (&m.states, &m.p),
            (&states, &p),
            "nothing learned or filtered"
        );
        assert_eq!(m.solve_failures, failures);

        let far = m.step(&[1e90], &[], 1.0, 1.0);
        assert!(far.pred.iter().all(|v| v.is_nan()), "{far:?}");
        assert_eq!(m.solve_failures, failures + 1, "the row is a failure");
        assert_eq!(m.n_eff(), 0.25, "aged by lam, nothing added");
        assert_eq!(
            (&m.states, &m.p),
            (&states, &p),
            "nothing learned or filtered"
        );
    }

    /// `Π = (λN + τₖₗ)/Σₗ(λN + τₖₗ)` written by hand from the counts `N`
    /// the model keeps, `τₖₗ = τ·K·Π₀[k][l]` with a `transition` given and a
    /// flat `τ` without, at `τ` = 0, 0.3 and 5 and `K` = 2 and 3 (task 278,
    /// b08). The other tests run `τ = 1`, where a `τ` read as 1 passes, or
    /// `τ = 0` with no counts, where every `τ` gives the same matrix. Three
    /// reads each: the matrix as the counts stand, the predicted state of a
    /// row after a gap (`p̃ = p·Π` from the counts that gap has aged), and the
    /// counts that row leaves, `λN + w·ξ` with `ξₖₗ = pₖ·Πₖₗ·fₗ / Σ` from the
    /// states' densities before the row. Each `τ` gives its own matrix.
    #[test]
    fn the_transition_is_the_decayed_counts_plus_the_prior_written_by_hand() {
        let close = |got: &[f64], want: &[f64], tol: f64, what: &str| {
            assert_eq!(got.len(), want.len(), "{what}");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= tol * w.abs().max(1.0),
                    "{what}[{i}]: {g} against {w}"
                );
            }
        };
        for k in [2usize, 3] {
            let pi0: Vec<f64> = if k == 2 {
                vec![0.85, 0.15, 0.3, 0.7]
            } else {
                vec![0.7, 0.2, 0.1, 0.25, 0.5, 0.25, 0.1, 0.3, 0.6]
            };
            for given in [false, true] {
                let mut matrices: Vec<Vec<f64>> = Vec::new();
                for tau in [0.0, 0.3, 5.0] {
                    let c = HmmCfg {
                        decay: Decay::Halflife(15.0),
                        transition_prior: tau,
                        transition: given.then(|| pi0.clone()),
                        warm_rows: 40,
                        seed_rule: SeedRule::Lloyd,
                        ..cfg(2, k)
                    };
                    let prior = |r: usize, col: usize| {
                        if given {
                            tau * k as f64 * pi0[r * k + col]
                        } else {
                            tau
                        }
                    };
                    let hand = |lam: f64, n: &[f64]| -> Vec<f64> {
                        (0..k)
                            .flat_map(|r| {
                                let row: Vec<f64> = (0..k)
                                    .map(|col| lam * n[r * k + col] + prior(r, col))
                                    .collect();
                                let z: f64 = row.iter().sum();
                                assert!(z > 0.0, "row {r} of the counts has mass");
                                row.into_iter().map(move |v| v / z)
                            })
                            .collect()
                    };
                    let mut m = Hmm::new(c.clone()).unwrap();
                    let rows = stream(200, 29, 12);
                    for (i, (x, _)) in rows.iter().enumerate() {
                        m.step(x, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                    }
                    let what = format!("k {k}, given {given}, tau {tau}");
                    assert!(m.seeded(), "{what}");
                    // Evidence the counts are there to be read: they hold
                    // about a half-life's rows (21.6 at the limit of a
                    // half-life of 15 rows). At `τ = 0` one row of them is
                    // nearly empty, 3e-4: the chain learned on its first
                    // row that the other state is unreachable (reported in
                    // task 278, b08); the formula is read there all the same.
                    let total: f64 = m.a.iter().sum();
                    assert!(total > 10.0, "{what}: N holds {total}");
                    close(&m.transition(), &hand(1.0, &m.a), 1e-15, &what);

                    let gap = 3.0;
                    let lam = c.decay.factor(gap);
                    let pi = hand(lam, &m.a);
                    let p = m.filtered().to_vec();
                    let x = rows[5].0.clone();
                    // The densities about the largest, which cancels in `ξ`'s
                    // normalisation: a far state's own underflows to 0. Read
                    // after the row's decay, as the row reads them: under the
                    // prior a state's matrix moves with its weight.
                    let mut aged = m.clone();
                    aged.age_stabilized(lam, &mut RowWork::default(), false);
                    aged.ensure_factors_stabilized();
                    let logf = aged.log_densities(&x).unwrap();
                    let top = logf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let f: Vec<f64> = logf.iter().map(|v| (v - top).exp()).collect();
                    let n_before = m.a.clone();
                    let w = 0.7;
                    let out = m.step(&x, &[], gap, w);
                    let want_pred: Vec<f64> = (0..k)
                        .map(|l| (0..k).map(|kk| p[kk] * pi[kk * k + l]).sum())
                        .collect();
                    close(&out.pred[k..2 * k], &want_pred, 1e-14, &what);
                    let mut xi = vec![0.0; k * k];
                    for kk in 0..k {
                        for l in 0..k {
                            xi[kk * k + l] = p[kk] * pi[kk * k + l] * f[l];
                        }
                    }
                    let z: f64 = xi.iter().sum();
                    let want_n: Vec<f64> = n_before
                        .iter()
                        .zip(&xi)
                        .map(|(n, j)| lam * n + w * j / z)
                        .collect();
                    close(&m.a, &want_n, 1e-12, &what);
                    matrices.push(m.transition());
                }
                for i in 0..matrices.len() {
                    for j in 0..i {
                        assert_ne!(
                            matrices[i], matrices[j],
                            "k {k}, given {given}: tau moved nothing"
                        );
                    }
                }
            }
        }
    }

    /// CAP-01 / CAP-02 / CAP-05 (c): over-1-GiB HMM refusal names both
    /// `max_state_bytes` and `max_total_bytes`, and unallocatable `k` under a
    /// huge cap fails cleanly via fallible allocation instead of aborting.
    #[test]
    fn cap01_cap05_hmm_over_1gib_names_total_and_fallible_alloc() {
        let mut big = cfg(1, 12_000);
        big.extras = Some(Box::new(HmmCfgExtras {
            max_state_bytes: Some(1 << 20),
            ..Default::default()
        }));
        let err = Hmm::new(big).unwrap_err();
        assert!(
            err.contains("max_state_bytes") && err.contains("max_total_bytes"),
            "{err}"
        );

        let mut unalloc = cfg(1, 200_000_000);
        unalloc.warm_rows = 200_000_000;
        unalloc.extras = Some(Box::new(HmmCfgExtras {
            max_state_bytes: Some(u64::MAX),
            ..Default::default()
        }));
        let err = Hmm::new(unalloc).unwrap_err();
        assert!(
            err.contains("cannot allocate") || err.contains("max_state_bytes"),
            "{err}"
        );
    }
}
