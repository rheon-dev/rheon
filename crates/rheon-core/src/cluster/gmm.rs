//! A Gaussian mixture fitted by exponentially weighted online EM (Cappé and
//! Moulines 2009), scikit-learn's `GaussianMixture` one row at a time.
//!
//! **The step.** Each component is an exponentially weighted mean and
//! covariance (the mean form [`EwCov`], or [`EwCovDiag`] for `diag`), fed
//! the row at weight `w r_j`, `r_j` its responsibility read from the
//! parameters before the row, so a row's responsibilities and log-density
//! are out of sample:
//!
//! ```text
//! log ρ_j = log π_j − ½ (k log 2π + log det Σ̂_j + (x − μ_j)ᵀ Σ̂_j⁻¹ (x − μ_j))
//! r_j     = exp(log ρ_j − max_l log ρ_l) / Σ_l exp(log ρ_l − max_l log ρ_l)
//! log f   = max_l log ρ_l + log Σ_l exp(log ρ_l − max_l log ρ_l)
//! each j: W_j' = λ W_j + w r_j,  μ_j' = μ_j + (w r_j / W_j') (x − μ_j),
//!         C_j' = (λ W_j / W_j') (C_j + (w r_j / W_j') δ δᵀ)
//! read:   π_j = W_j / Σ_l W_l,   Σ̂_j = C_j + reg_covar · I
//! ```
//!
//! `C_j` is the weighted covariance about the component's own mean, the
//! M-step's `Σ_i r_ij (x_i − μ_j)(x_i − μ_j)ᵀ / N_j`, and `reg_covar` is
//! added to its diagonal as scikit-learn adds it. Each covariance is
//! factorized afresh from the stored moments on every row, so the factors
//! are derived state: a state loaded mid-stream refactorizes to the same
//! bits. A component of no weight takes no row (`π_j = 0`).
//!
//! **`tied`.** One covariance every component shares, the M-step's
//! `Σ_j Σ_i r_ij (x_i − μ_j)(x_i − μ_j)ᵀ / N`: the components' covariances
//! summed at their weights, `C_W = Σ_j W_j C_j / W`, `W = Σ_j W_j`. The step
//! above is linear in each component's scatter `W_j C_j`, so their sum takes
//! every component's step at once, in `k (k + 1) / 2` numbers and with no
//! `C_j` kept:
//!
//! ```text
//! C_W' = (λ W / W') C_W + Σ_j (λ W_j / W_j') (w r_j / W') δ_j δ_jᵀ,   W' = Σ_j W_j'
//! read:  Σ̂ = C_W + reg_covar · I
//! ```
//!
//! Every term is a weight times a square, so nothing cancels at any
//! separation of the components. A component with `w r_j = 0` adds nothing
//! (and its `W_j'` may be 0, so its term is not formed); with `W' = 0` the
//! row is the decay alone of nothing, and `C_W` stays. The form read as the
//! total covariance less the components' spread about the total mean lost
//! the shared covariance once `(separation / σ)² ε` reached 1, past about
//! `1e7` noise scales.
//!
//! **The start.** Online EM needs a start, and the start's weight decides
//! the fit, so the model buffers its learned rows (bounded by
//! `max_state_bytes`) and fits batch EM to the buffer at each doubling of
//! it: a seeded k-means++ start, then EM until the mean log-likelihood
//! moves by less than `tol`, the best of `n_init` starts kept. It starts
//! when three conditions hold, and never at a count of rows:
//!
//! 1. every component is identified: its responsibility mass holds Kish's
//!    effective count above the parameters it carries, and its covariance
//!    before `reg_covar` stays positive definite less `reg_covar · I`;
//! 2. `K` components are told apart: the fit with `K` beats the fit with
//!    `K − 1` by BIC by at least `delta_bic` (10 by default, Kass and
//!    Raftery's "very strong" evidence), and out of sample too: the last
//!    try's two fits, scored on the rows added since, which neither saw,
//!    give `2 n' (ℓ̄_K − ℓ̄_{K−1}) ≥ delta_bic` (`ℓ̄` a fit's weighted mean
//!    log-density on those rows, `n'` their Kish size): twice a
//!    prequential log Bayes factor, on BIC's own scale. A start opens once,
//!    so the held-out factor's evidence is spent over its tries: the `j`-th
//!    held-out test needs `delta_bic + 2 ln (j (j + 1))`, a Bayes factor
//!    `j (j + 1)` times larger, so by Ville's inequality the chance any try
//!    passes where `K − 1` components are the truth is at most
//!    `e^{−delta_bic/2}` over the whole wait, not that much each try. BIC is asymptotic
//!    in `n / p`; a buffer of half again as many rows as parameters can
//!    pass it with a component pinned to a few rows, a likelihood
//!    singularity BIC rewards, while the held-out score is valid at any
//!    count of rows and blind to that singularity;
//! 3. the fit has stopped moving: the rows added since the last try score,
//!    under the new fit, at most `3 p / n` above their score under the last
//!    try's (`p` the free parameters, `n` the buffer's Kish size). At a
//!    fixed point the last fit, from half the rows, loses `p / n` out of
//!    sample on them and the new fit's in-sample optimism on them adds
//!    `p / (2 n)` (AIC's reading of a likelihood's optimism), so `3 p / n`
//!    is twice what a converged fit gains; a fit still moving gains a
//!    constant a row.
//!
//! The fit then enters at its rows' weight, its components ordered by
//! weight, largest first, ties by the first mean coordinate, and that order
//! is fixed for the rest of the run. Until then every row is withheld,
//! naming the condition that failed; a buffer that reaches its bound is
//! withheld with its own reason and never forced to start.

// Each guard compares as `!(x > 0.0)` so a NaN fails it with the rest.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use serde::{Deserialize, Serialize};

use super::summary::SplitMix64;
use crate::clock::Decay;
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{EwCov, EwCovDiag, SpdFactor};

/// The shape of each component's covariance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GmmCovariance {
    /// A whole `k × k` matrix a component.
    Full,
    /// Its diagonal alone: `k` variances a component.
    Diag,
    /// One variance a component, the mean of its `k` variances.
    Spherical,
    /// One `k × k` matrix every component shares.
    Tied,
}

impl GmmCovariance {
    /// The free parameters of `kk` components' covariances.
    fn params(self, k: usize, kk: usize) -> usize {
        match self {
            Self::Full => kk * k * (k + 1) / 2,
            Self::Diag => kk * k,
            Self::Spherical => kk,
            Self::Tied => k * (k + 1) / 2,
        }
    }

    /// The numbers a component's covariance takes in a [`Fit`]'s `covs`:
    /// `k × k` row-major, `k` variances or one; `tied`'s one `k × k` is
    /// shared, at the front.
    fn per(self, k: usize) -> usize {
        match self {
            Self::Full => k * k,
            Self::Diag => k,
            Self::Spherical => 1,
            Self::Tied => 0,
        }
    }

    /// Where component `j`'s covariance starts in a [`Fit`]'s `covs`.
    fn at(self, k: usize, j: usize) -> usize {
        j * self.per(k)
    }
}

/// Regularization floor added to each covariance diagonal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GmmRegCovar {
    /// `1e-6` times each feature's variance in the start buffer (`diag`,
    /// `tied`, and `full`), or `1e-6` times the mean variance (`spherical`),
    /// fixed at the start and stored (review 2026-12-11, REG-05; FABLE-B §F9).
    Scale,
    /// Explicit absolute variance floor added to every diagonal entry
    /// (scikit-learn's `reg_covar` meaning).
    Absolute(f64),
}

impl GmmRegCovar {
    /// The relative factor applied to each feature's start-buffer variance
    /// under [`Self::Scale`].
    pub const SCALE_FACTOR: f64 = 1e-6;
}

impl Serialize for GmmRegCovar {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Scale => s.serialize_str("scale"),
            Self::Absolute(v) => s.serialize_f64(v),
        }
    }
}

impl<'de> Deserialize<'de> for GmmRegCovar {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = GmmRegCovar;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a number, or \"scale\"")
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<GmmRegCovar, E> {
                Ok(GmmRegCovar::Absolute(v))
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<GmmRegCovar, E> {
                Ok(GmmRegCovar::Absolute(v as f64))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<GmmRegCovar, E> {
                Ok(GmmRegCovar::Absolute(v as f64))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<GmmRegCovar, E> {
                match v {
                    "scale" => Ok(GmmRegCovar::Scale),
                    _ => Err(E::custom(format!(
                        "must be a number or \"scale\", but it is {v:?}. Use one of those."
                    ))),
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// The settings of a mixture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GmmCfg {
    pub n_features: usize,
    pub n_components: usize,
    pub covariance: GmmCovariance,
    /// Added to each covariance's diagonal: [`GmmRegCovar::Scale`] (`"scale"`,
    /// default: `1e-6` times each feature's start-buffer variance, or their
    /// mean under `spherical`) or an explicit absolute variance floor.
    pub reg_covar: GmmRegCovar,
    /// The BIC margin by which `K` components must beat `K − 1` to start.
    pub delta_bic: f64,
    /// Batch EM starts the start tries, the best kept.
    pub n_init: usize,
    /// The seed of the start's k-means++ draws.
    pub seed: u64,
    /// The start's batch EM: the most iterations, and the change in the
    /// mean log-likelihood it stops at.
    pub max_iter: usize,
    pub tol: f64,
    /// The most bytes the start's buffer may hold.
    pub max_state_bytes: u64,
    /// The decay over the clock, as every model takes it.
    pub decay: Decay,
    /// The weight before the row below which nothing is reported.
    pub min_weight: f64,
}

impl GmmCfg {
    /// The most components a spec may name: one `p_<j>` field each.
    pub const MAX_COMPONENTS: usize = 1 << 16;

    /// Default settings for `K` components of `k` features (`reg_covar="scale"`).
    pub fn new(n_features: usize, n_components: usize, covariance: GmmCovariance) -> Self {
        Self {
            n_features,
            n_components,
            covariance,
            reg_covar: GmmRegCovar::Scale,
            delta_bic: 10.0,
            n_init: 1,
            seed: 0,
            max_iter: 100,
            tol: 1e-3,
            max_state_bytes: crate::clock_span::DEFAULT_STATE_BYTES,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
        }
    }

    fn check(&self) -> Result<(), String> {
        if self.n_features == 0 {
            return Err(
                "gmm: n_features must be at least 1, but it is 0. Give one or more \
                        feature columns."
                    .into(),
            );
        }
        if self.n_components == 0 {
            return Err(
                "gmm: n_components must be at least 1, but it is 0. Give the number \
                        of components."
                    .into(),
            );
        }
        if self.n_components > Self::MAX_COMPONENTS {
            return Err(format!(
                "gmm: n_components must be at most {}, but it is {}. Give fewer components: each \
                 is a field of the output.",
                Self::MAX_COMPONENTS,
                self.n_components
            ));
        }
        self.decay.check().map_err(|e| format!("gmm: {e}"))?;
        if let GmmRegCovar::Absolute(v) = self.reg_covar
            && !(v.is_finite() && v > 0.0)
        {
            return Err(format!(
                "gmm: reg_covar must be \"scale\" or a finite number above 0, but it is {v}. \
                 Use \"scale\" for a floor relative to each feature's variance, or give a small \
                 positive floor such as 1e-6."
            ));
        }
        if !(self.delta_bic.is_finite() && self.delta_bic >= 0.0) {
            return Err(format!(
                "gmm: delta_bic must be a finite number of at least 0, but it is {}. Give the \
                 strength of evidence the start needs, such as 10.",
                self.delta_bic
            ));
        }
        if self.n_init == 0 || self.max_iter == 0 {
            return Err("gmm: n_init and max_iter must each be at least 1. Give 1 or more.".into());
        }
        if !(self.min_weight.is_finite() && self.min_weight >= 0.0) {
            return Err(format!(
                "gmm: min_weight must be a finite number of at least 0, but it is {}. Give 0, or \
                 the weight a fit needs before it is read.",
                self.min_weight
            ));
        }
        crate::clock_span::check_max_state_bytes("gmm", Some(self.max_state_bytes))?;
        // The components and the two fits kept between tries are sized by
        // the shape: held to the cap at the call, beside one buffered row.
        let fixed = self.fixed_bytes();
        let need = self.rows_to_identify();
        let min_bytes = fixed.saturating_add(need.saturating_mul(self.row_bytes()));
        let raise = format!(
            ", or {}",
            crate::cap_words::raise_at_least_clause(min_bytes)
        );
        if fixed.saturating_add(self.row_bytes()) > self.max_state_bytes {
            return Err(format!(
                "gmm: {} components of {} features hold {fixed} bytes in their parameters and \
                 the fits the start keeps, past {}. Give fewer components or \
                 features{raise}.",
                self.n_components,
                self.n_features,
                crate::cap_words::cap_of(self.max_state_bytes)
            ));
        }
        // Condition 1 needs each component's Kish count past its share of
        // the parameters: a buffer that cannot hold `K` such counts can never
        // start, whatever its data.
        let rows = (self.max_state_bytes - fixed) / self.row_bytes();
        if rows < need {
            return Err(format!(
                "gmm: the start's buffer holds {rows} rows under {}, and \
                 {} components of {} features need more than {} rows each to be identified \
                 ({need} in all), so it could never start. Give fewer components or \
                 features, or a smaller covariance type{raise}.",
                crate::cap_words::cap_of(self.max_state_bytes),
                self.n_components,
                self.n_features,
                need / self.n_components as u64 - 1,
            ));
        }
        if !(self.tol.is_finite() && self.tol > 0.0) {
            return Err(format!(
                "gmm: tol must be a finite number above 0, but it is {}. Give a small positive \
                 tolerance, such as 1e-3.",
                self.tol
            ));
        }
        Ok(())
    }

    /// The free parameters of the mixture: weights, means and covariances.
    fn params(&self) -> usize {
        let (k, kk) = (self.n_features, self.n_components);
        (kk - 1) + kk * k + self.covariance.params(k, kk)
    }

    /// The bytes one buffered row holds: its features and its weight.
    fn row_bytes(&self) -> u64 {
        8 * (self.n_features as u64 + 1)
    }

    /// The bytes the shape sizes: the components' weights, means and
    /// covariances, held three times (the started components, and the last
    /// try's fit with `K` and with `K − 1` components), their Kish counts
    /// beside them.
    pub fn fixed_bytes(&self) -> u64 {
        let (k, kk) = (self.n_features as u64, self.n_components as u64);
        let cov = self.covariance.params(self.n_features, self.n_components) as u64;
        let one = 8 * (3 * kk + kk * k + cov);
        3u64.saturating_mul(one)
    }

    /// The fewest rows that can pass condition 1: each component's Kish
    /// count above its share of the parameters, `k + params / K`.
    fn rows_to_identify(&self) -> u64 {
        let (k, kk) = (self.n_features, self.n_components);
        let need = k as f64 + self.covariance.params(k, kk) as f64 / kk as f64;
        (need.floor() as u64 + 1).saturating_mul(kk as u64)
    }
}

/// Why a row is withheld before the start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GmmWait {
    /// No start has been tried yet.
    WarmUp,
    /// A component of the last try held too little weight to identify it,
    /// or its covariance needed the floor to stay positive definite.
    NotIdentified,
    /// `K` components did not beat `K − 1` by `delta_bic`, by BIC on the
    /// buffer or out of sample on the rows since the last try.
    NotSeparated,
    /// The fit moved more than its optimism between the last two tries.
    Moving,
    /// The buffer reached `max_state_bytes` without a start. Written by no
    /// stream since the buffer keeps its newest rows past its cap and the
    /// start goes on being tried; kept so a state that holds it loads.
    OverCap,
}

/// The components, each a mean-form accumulator. `spherical` keeps each
/// component's `k` variances and reads their mean, which the step moves
/// exactly as the M-step's mean of the diagonal; `tied` keeps each
/// component's weight and mean, and the shared covariance `C_W` (the
/// module docs) in `pooled`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum Comps {
    Full(Vec<EwCov>),
    Diag(Vec<EwCovDiag>),
    Spherical(Vec<EwCovDiag>),
    Tied {
        comps: Vec<EwCovDiag>,
        /// `C_W`, the components' covariances summed at their weights over
        /// the total, as its lower triangle by rows, `k (k + 1) / 2`.
        /// Empty in a state of schema 72, which [`Gmm::restore`] fills
        /// from `total`.
        #[serde(default)]
        pooled: Vec<f64>,
        /// Schema 72's form: every row's moments, from which the shared
        /// covariance was read as the total less the components' spread
        /// about the total mean. Read once, at the load, into `pooled`, and
        /// never written.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<Box<EwCov>>,
        /// Each component's deviation from its mean before the row: not
        /// state.
        #[serde(skip)]
        dev: crate::ewcov::Scratch,
    },
}

impl Comps {
    fn mass(&self) -> Vec<f64> {
        match self {
            Comps::Full(c) => c.iter().map(EwCov::n_eff).collect(),
            Comps::Diag(c) | Comps::Spherical(c) | Comps::Tied { comps: c, .. } => {
                c.iter().map(EwCovDiag::n_eff).collect()
            }
        }
    }

    /// Learns a row at weight `w r_j` in each component (`tied`'s total at
    /// `w`), or ages them all where `resp` is `None`.
    fn update(&mut self, x: &[f64], lam: f64, w: f64, resp: Option<&[f64]>) {
        let at = |j: usize| resp.map_or(0.0, |r| w * r[j]);
        match self {
            Comps::Full(c) => {
                for (j, e) in c.iter_mut().enumerate() {
                    e.update(x, lam, at(j));
                }
            }
            Comps::Diag(c) | Comps::Spherical(c) => {
                for (j, e) in c.iter_mut().enumerate() {
                    e.update(x, lam, at(j));
                }
            }
            Comps::Tied {
                comps, pooled, dev, ..
            } => {
                pool(pooled, &mut dev.0, comps, x, lam, at);
                for (j, e) in comps.iter_mut().enumerate() {
                    e.update(x, lam, at(j));
                }
            }
        }
    }
}

/// `tied`'s step of `C_W` (the module docs), before the components take
/// theirs: `c` the lower triangle by rows, `v(j)` component `j`'s weight
/// `w r_j` for the row. Each component of weight adds `g_j δ_j δ_jᵀ`,
/// `g_j = (λ W_j / W_j') (v_j / W')`, the first on the decay `λ W / W'` of
/// what is held, in the order of the products of `EwCov`'s step, so one
/// component of all the weight takes its step to the bit. `O(K' k²)` for
/// the `K'` components of weight: one where the components are apart.
fn pool(
    c: &mut [f64],
    d: &mut Vec<f64>,
    comps: &[EwCovDiag],
    x: &[f64],
    lam: f64,
    v: impl Fn(usize) -> f64,
) {
    let (mut before, mut after) = (0.0, 0.0);
    for (j, e) in comps.iter().enumerate() {
        before += e.n_eff();
        after += lam * e.n_eff() + v(j);
    }
    // No weight held and none added (hard rule 9): `C_W` stays.
    if !(after > 0.0) {
        return;
    }
    let a = lam * before / after;
    let mut decayed = false;
    for (j, e) in comps.iter().enumerate() {
        let vj = v(j);
        if !(vj > 0.0) {
            continue;
        }
        let wj = lam * e.n_eff();
        let g = (wj / (wj + vj)) * (vj / after);
        d.clear();
        d.extend(x.iter().enumerate().map(|(i, &xi)| e.deviation(i, xi)));
        let mut at = 0;
        for (i, &di) in d.iter().enumerate() {
            let g_di = g * di;
            let row = &mut c[at..=at + i];
            if decayed {
                for (cj, &dj) in row.iter_mut().zip(d.iter()) {
                    *cj += g_di * dj;
                }
            } else {
                for (cj, &dj) in row.iter_mut().zip(d.iter()) {
                    *cj = a * *cj + g_di * dj;
                }
            }
            at += i + 1;
        }
        decayed = true;
    }
    // A row no component took (its read failed, or of weight 0) is the
    // decay alone, which moves no mean-form covariance: `C_W` stays.
}

/// The read of one covariance with `reg_covar`: its factor, its variances
/// or its one variance, and its log-determinant.
enum Scorer {
    Full(SpdFactor),
    Diag(Vec<f64>, f64),
    Spherical(f64, f64),
    /// A component of no weight, never read.
    None,
}

impl Scorer {
    /// Component `j`'s scorer from `covs` (before `floor`), laid out as
    /// a [`Fit`]'s are; `None` where a full or tied covariance does not
    /// factorize.
    fn of(cfg: &GmmCfg, floor: &[f64], covs: &[f64], j: usize) -> Option<Self> {
        let k = cfg.n_features;
        let at = cfg.covariance.at(k, j);
        Some(match cfg.covariance {
            GmmCovariance::Full | GmmCovariance::Tied => {
                let mut m = covs[at..at + k * k].to_vec();
                for (i, &r) in floor.iter().enumerate() {
                    m[i * k + i] += r;
                }
                Scorer::Full(SpdFactor::of(&m, k)?)
            }
            GmmCovariance::Diag => {
                let v: Vec<f64> = covs[at..at + k]
                    .iter()
                    .zip(floor)
                    .map(|(c, &r)| c + r)
                    .collect();
                let ld = v.iter().map(|x| x.ln()).sum();
                Scorer::Diag(v, ld)
            }
            GmmCovariance::Spherical => {
                let v = covs[at] + floor[0];
                Scorer::Spherical(v, k as f64 * v.ln())
            }
        })
    }

    /// Every component's scorer, `tied`'s factor computed once.
    fn all(cfg: &GmmCfg, floor: &[f64], covs: &[f64], weights: &[f64]) -> Option<Vec<Self>> {
        let mut out = Vec::with_capacity(weights.len());
        for (j, &w) in weights.iter().enumerate() {
            if !(w > 0.0) {
                out.push(Scorer::None);
            } else if cfg.covariance == GmmCovariance::Tied
                && let Some(first) = out.iter().find(|s| matches!(s, Scorer::Full(_)))
            {
                let Scorer::Full(f) = first else {
                    unreachable!()
                };
                out.push(Scorer::Full(f.clone()));
            } else {
                out.push(Scorer::of(cfg, floor, covs, j)?);
            }
        }
        Some(out)
    }

    fn log_det(&self) -> f64 {
        match self {
            Scorer::Full(f) => f.log_det(),
            Scorer::Diag(_, ld) | Scorer::Spherical(_, ld) => *ld,
            Scorer::None => f64::NAN,
        }
    }

    /// The squared Mahalanobis distances of `n` deviations, `n × k`.
    fn quads(&self, d: &[f64], k: usize, n: usize) -> Vec<f64> {
        match self {
            Scorer::Full(f) => f.quad_forms(d, k, n),
            Scorer::Diag(v, _) => (0..n)
                .map(|r| (0..k).map(|i| d[r * k + i].powi(2) / v[i]).sum())
                .collect(),
            Scorer::Spherical(v, _) => (0..n)
                .map(|r| (0..k).map(|i| d[r * k + i].powi(2) / v).sum())
                .collect(),
            Scorer::None => vec![f64::NAN; n],
        }
    }
}

/// A batch fit: weights, means, and covariances before `reg_covar` (full:
/// `k × k` row-major each; diag: `k` each; spherical: one each; tied: one
/// `k × k` for all), with each component's mass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fit {
    pub weights: Vec<f64>,
    pub means: Vec<f64>,
    pub covs: Vec<f64>,
    pub mass: Vec<f64>,
    /// Each component's Kish effective count of its rows' weights `w r_j`.
    pub eff: Vec<f64>,
}

/// A row's read: each component's responsibility, the most responsible
/// component, the row's log-density, and its Mahalanobis distance to that
/// component.
#[derive(Debug, Clone, PartialEq)]
pub struct GmmRead {
    pub resp: Vec<f64>,
    pub cluster: usize,
    pub log_density: f64,
    pub dist: f64,
}

/// A read the state cannot give, whatever the row: a covariance with
/// `reg_covar` that does not factorize. Reported as
/// [`crate::Reason::IllConditioned`], and the model starts again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Unfactored;

/// A Gaussian mixture by online EM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gmm {
    cfg: GmmCfg,
    /// The components once started; `None` before the start.
    comps: Option<Comps>,
    /// The start's buffer: each learned row's features and its weight,
    /// decayed to the latest row.
    buf_x: Vec<f64>,
    buf_w: Vec<f64>,
    /// The buffer's length at which the next start is tried.
    next_try: usize,
    /// The rows taken since the last try, once the buffer is full: the
    /// buffer then keeps its newest rows, and a try follows each time the
    /// rows since the last equal the buffer's, as a doubling would.
    #[serde(default)]
    since_try: usize,
    /// The last try's fit and the buffer's length then, for conditions 2
    /// and 3.
    last_fit: Option<(Fit, usize)>,
    /// The last try's fit with `K − 1` components, for condition 2; `None`
    /// where it gave none (or `K` is 1).
    last_fewer: Option<Fit>,
    wait: GmmWait,
    /// The held-out tests of condition 2 made and not passed: the next is
    /// the `held_out_tests + 1`-th, read at its share of the evidence.
    #[serde(default)]
    held_out_tests: u32,
    /// The weight of the rows learned, by the shared recursion
    /// `n ← λ n + w` (hard rule 8).
    n: f64,
    /// Per-feature covariance floor fixed at the start (length `k` once
    /// started, empty before the start; under `Spherical` every entry holds
    /// the common scalar floor). Empty in pre-74 states, which
    /// [`Gmm::restore`] fills with the saved absolute `cfg.reg_covar`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    reg_floor: Vec<f64>,
}

const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// The `j`-th held-out test's cut (from 1) on twice the log Bayes factor:
/// `delta_bic + 2 ln (j (j + 1))`, the factor `j (j + 1)` times
/// `e^{delta_bic/2}`, so the levels `e^{−delta_bic/2} / (j (j + 1))` sum to
/// `e^{−delta_bic/2}` over every try (the module docs, condition 2).
pub(crate) fn held_out_cut(delta_bic: f64, j: u32) -> f64 {
    let j = f64::from(j.max(1));
    delta_bic + 2.0 * libm::log(j * (j + 1.0))
}

impl Gmm {
    pub fn new(cfg: GmmCfg) -> Result<Self, String> {
        cfg.check()?;
        Ok(Self {
            cfg,
            comps: None,
            buf_x: Vec::new(),
            buf_w: Vec::new(),
            next_try: 1,
            since_try: 0,
            last_fit: None,
            last_fewer: None,
            wait: GmmWait::WarmUp,
            held_out_tests: 0,
            n: 0.0,
            reg_floor: Vec::new(),
        })
    }

    pub fn cfg(&self) -> &GmmCfg {
        &self.cfg
    }

    /// The per-feature covariance floor fixed at the start (`None` before the
    /// start).
    pub fn reg_floor(&self) -> Option<&[f64]> {
        self.started().then_some(self.reg_floor.as_slice())
    }

    pub fn started(&self) -> bool {
        self.comps.is_some()
    }

    /// Why rows are withheld, before the start; `None` once started.
    pub fn wait(&self) -> Option<GmmWait> {
        (!self.started()).then_some(self.wait)
    }

    /// The weight of the rows learned, `n ← λ n + w`, read before a row:
    /// `n_eff`, the same in every model (hard rule 8). Once started it is
    /// the components' weight `Σ_j W_j`.
    pub fn n_eff(&self) -> f64 {
        self.n
    }

    /// The bytes the start's buffer holds.
    pub fn buffer_bytes(&self) -> u64 {
        self.buf_w.len() as u64 * self.cfg.row_bytes()
    }

    /// Each component's weight `π_j`, mean and covariance with `reg_covar`
    /// (full `k × k` row-major, or the diagonal), in the fixed order.
    pub fn parameters(&self) -> Option<Fit> {
        let k = self.cfg.n_features;
        let floor = self.reg_floor.as_slice();
        let mut fit = self.moments()?;
        let (per, n) = match self.cfg.covariance {
            GmmCovariance::Tied => (k * k, 1),
            c => (c.per(k), self.cfg.n_components),
        };
        for j in 0..n {
            let c = &mut fit.covs[j * per..(j + 1) * per];
            match self.cfg.covariance {
                GmmCovariance::Full | GmmCovariance::Tied => {
                    for (i, &r) in floor.iter().enumerate() {
                        c[i * k + i] += r;
                    }
                }
                GmmCovariance::Diag => {
                    for (v, &r) in c.iter_mut().zip(floor) {
                        *v += r;
                    }
                }
                GmmCovariance::Spherical => {
                    c[0] += floor[0];
                }
            }
        }
        Some(fit)
    }

    /// [`Self::parameters`] before `reg_covar`, laid out as a batch fit's.
    fn moments(&self) -> Option<Fit> {
        let (k, kk) = (self.cfg.n_features, self.cfg.n_components);
        let comps = self.comps.as_ref()?;
        let mass = comps.mass();
        let total: f64 = mass.iter().sum();
        let weights: Vec<f64> = mass
            .iter()
            .map(|m| if total > 0.0 { m / total } else { 0.0 })
            .collect();
        let mut means = Vec::with_capacity(kk * k);
        let mut covs = Vec::new();
        match comps {
            Comps::Full(c) => {
                for e in c {
                    means.extend_from_slice(e.means());
                    for i in 0..k {
                        for j in 0..k {
                            covs.push(e.cov(i, j));
                        }
                    }
                }
            }
            Comps::Diag(c) => {
                for e in c {
                    means.extend_from_slice(e.means());
                    covs.extend((0..k).map(|i| e.comoment(i)));
                }
            }
            Comps::Spherical(c) => {
                for e in c {
                    means.extend_from_slice(e.means());
                    covs.push((0..k).map(|i| e.comoment(i)).sum::<f64>() / k as f64);
                }
            }
            Comps::Tied {
                comps: c, pooled, ..
            } => {
                for e in c {
                    means.extend_from_slice(e.means());
                }
                covs = vec![0.0; k * k];
                let mut at = 0;
                for i in 0..k {
                    for (j, &v) in pooled[at..=at + i].iter().enumerate() {
                        covs[i * k + j] = v;
                        covs[j * k + i] = v;
                    }
                    at += i + 1;
                }
            }
        }
        let eff = mass.clone();
        Some(Fit {
            weights,
            means,
            covs,
            mass,
            eff,
        })
    }

    /// The row's read from the current components, or `None` before the
    /// start or where no component can score it.
    pub fn read(&self, x: &[f64]) -> Option<GmmRead> {
        self.read_checked(x).ok().flatten()
    }

    /// [`Self::read`], telling a read the state cannot give from one the
    /// row cannot take: [`Unfactored`] where a covariance with `reg_covar`
    /// does not factorize, which no row can be scored against; `Ok(None)`
    /// before the start, with no weight, or where no component scores the
    /// row.
    fn read_checked(&self, x: &[f64]) -> Result<Option<GmmRead>, Unfactored> {
        let Some(comps) = self.comps.as_ref() else {
            return Ok(None);
        };
        let (k, kk) = (self.cfg.n_features, self.cfg.n_components);
        let floor = self.reg_floor.as_slice();
        let mass = comps.mass();
        let total: f64 = mass.iter().sum();
        if total <= 0.0 {
            return Ok(None);
        }
        let mut logp = vec![f64::NEG_INFINITY; kk];
        let mut quad = vec![f64::NAN; kk];
        let mut delta = vec![0.0; k];
        let mut m = vec![0.0; k * k];
        // `spherical` and `tied` read through the moments, `tied`'s factor
        // once a row.
        let shared = match comps {
            Comps::Spherical(_) | Comps::Tied { .. } => {
                let fit = self.moments().ok_or(Unfactored)?;
                Some(Scorer::all(&self.cfg, floor, &fit.covs, &fit.weights).ok_or(Unfactored)?)
            }
            _ => None,
        };
        for j in 0..kk {
            if mass[j] <= 0.0 {
                continue;
            }
            let (log_det, q) = match comps {
                Comps::Spherical(c) | Comps::Tied { comps: c, .. } => {
                    let e = &c[j];
                    for (i, d) in delta.iter_mut().enumerate() {
                        *d = e.deviation(i, x[i]);
                    }
                    let s = &shared.as_ref().expect("read above")[j];
                    (s.log_det(), s.quads(&delta, k, 1)[0])
                }
                Comps::Full(c) => {
                    let e = &c[j];
                    for (i, d) in delta.iter_mut().enumerate() {
                        *d = e.deviation(i, x[i]);
                    }
                    for i in 0..k {
                        for l in 0..k {
                            m[i * k + l] = e.cov(i, l) + if i == l { floor[i] } else { 0.0 };
                        }
                    }
                    let f = SpdFactor::of(&m, k).ok_or(Unfactored)?;
                    (f.log_det(), f.quad_forms(&delta, k, 1)[0])
                }
                Comps::Diag(c) => {
                    let e = &c[j];
                    let (mut log_det, mut q) = (0.0, 0.0);
                    for (i, &xi) in x.iter().enumerate() {
                        let v = e.comoment(i) + floor[i];
                        let d = e.deviation(i, xi);
                        log_det += v.ln();
                        q += d * d / v;
                    }
                    (log_det, q)
                }
            };
            quad[j] = q;
            logp[j] = (mass[j] / total).ln() - 0.5 * (k as f64 * LN_2PI + log_det + q);
        }
        let Some((resp, log_density)) = normalize(&logp) else {
            return Ok(None);
        };
        let cluster = argmax(&resp);
        Ok(Some(GmmRead {
            resp,
            cluster,
            log_density,
            dist: quad[cluster].sqrt(),
        }))
    }

    /// Learns a row of weight `w` after a decay `lam`: the online EM step
    /// once started, else the buffer and, at its doublings, a try of the
    /// start. A direct caller's row of weight 0 decays the weights and
    /// learns nothing; a stream hands the model none.
    pub fn learn(&mut self, x: &[f64], w: f64, lam: f64) {
        let read = self.read_checked(x);
        self.learn_checked(x, w, lam, read);
    }

    /// [`Self::learn_read`] from a read that may have failed for the state:
    /// where a covariance does not factorize, no row can be scored against
    /// the components again (they are aged by every row they cannot score,
    /// which moves no ratio between them), so a row of weight goes back to
    /// the start, the first of a new buffer, and the rows from there are
    /// withheld until a fit starts again. A row of weight 0 learns nothing
    /// and leaves the components as they are (hard rule 9).
    fn learn_checked(
        &mut self,
        x: &[f64],
        w: f64,
        lam: f64,
        read: Result<Option<GmmRead>, Unfactored>,
    ) {
        match read {
            Ok(read) => self.learn_read(x, w, lam, read.as_ref()),
            Err(Unfactored) if w > 0.0 => {
                self.restart();
                self.learn_read(x, w, 1.0, None);
            }
            Err(Unfactored) => self.learn_read(x, w, lam, None),
        }
    }

    /// Back to the start: no components, an empty buffer, no weight.
    fn restart(&mut self) {
        self.comps = None;
        self.buf_x.clear();
        self.buf_w.clear();
        self.next_try = 1;
        self.since_try = 0;
        self.last_fit = None;
        self.last_fewer = None;
        self.wait = GmmWait::WarmUp;
        self.n = 0.0;
        self.reg_floor.clear();
    }

    /// [`Self::learn`] with the row's read already taken from the state
    /// before the row.
    fn learn_read(&mut self, x: &[f64], w: f64, lam: f64, read: Option<&GmmRead>) {
        // A history the decay took to 0, or to the subnormal range of the
        // row it meets, is forgotten (`gaps::decay_into`'s rule): the model
        // goes back to its start, with the row the first of a new buffer.
        let held = self.comps.is_some() || !self.buf_w.is_empty();
        if held && w > 0.0 && lam * self.n <= w * f64::MIN_POSITIVE {
            self.restart();
            return self.learn_read(x, w, 1.0, None);
        }
        self.n = lam * self.n + w;
        if let Some(comps) = self.comps.as_mut() {
            // Started: the online EM step, or, where no component could score
            // the row, an ageing of them all.
            comps.update(x, lam, w, read.map(|r| r.resp.as_slice()));
            return;
        }
        for v in &mut self.buf_w {
            *v *= lam;
        }
        if w <= 0.0 {
            return;
        }
        let k = self.cfg.n_features;
        let room = self.cfg.max_state_bytes - self.cfg.fixed_bytes();
        let full = |len: usize| (len as u64 + 1) * self.cfg.row_bytes() > room;
        if full(self.buf_w.len()) {
            // The buffer keeps its newest rows. Under a decay a row whose
            // weight is under the rounding of the buffer's total is in no
            // sum, and leaves first; then, or with no decay, the oldest.
            let total: f64 = self.buf_w.iter().sum();
            let gone = self
                .buf_w
                .iter()
                .take_while(|&&v| v <= total * f64::EPSILON)
                .count()
                .max(1)
                .min(self.buf_w.len());
            self.buf_w.drain(..gone);
            self.buf_x.drain(..gone * k);
            if let Some((_, at)) = self.last_fit.as_mut() {
                *at = at.saturating_sub(gone);
            }
        }
        self.buf_x.extend_from_slice(x);
        self.buf_w.push(w);
        let len = self.buf_w.len();
        if self.next_try == usize::MAX {
            self.since_try += 1;
            if self.since_try >= len {
                self.since_try = 0;
                self.try_start();
            }
        } else if len >= self.next_try || full(len) {
            // At its doublings, and once more on the row that fills it, so
            // no buffered row goes untried; past that, on its renewals.
            self.next_try = if full(len) { usize::MAX } else { 2 * len };
            self.try_start();
        }
    }

    /// Fits the buffer and starts if the three conditions hold.
    fn try_start(&mut self) {
        let cfg = &self.cfg;
        let (k, kk) = (cfg.n_features, cfg.n_components);
        let previous = self.last_fit.take();
        let previous_fewer = self.last_fewer.take();
        let Some((floor, sd)) = buffer_floor_and_sd(cfg, &self.buf_x, &self.buf_w) else {
            self.wait = GmmWait::NotIdentified;
            return;
        };
        let sd_slice = sd.as_deref();
        let warm = previous.as_ref().map(|(f, _)| f);
        let fit = best_fit(cfg, &floor, sd_slice, &self.buf_x, &self.buf_w, kk, warm);
        let n = self.buf_w.len();
        let Some((fit, converged)) = fit else {
            self.wait = GmmWait::NotIdentified;
            return;
        };
        // `K − 1` components' fit, kept for the next try's held-out test.
        let fewer = (kk > 1)
            .then(|| {
                best_fit(
                    cfg,
                    &floor,
                    sd_slice,
                    &self.buf_x,
                    &self.buf_w,
                    kk - 1,
                    None,
                )
            })
            .flatten()
            .map(|(f, _)| f);
        self.last_fewer = fewer.clone();
        let size = kish(&self.buf_w);
        if !identified(cfg, &floor, &fit) {
            // Not carried: the next try's EM does not start from a fit its
            // rows do not identify, nor is it the held-out test's.
            self.wait = GmmWait::NotIdentified;
            return;
        }
        self.last_fit = Some((fit.clone(), n));
        if kk > 1 {
            // A missing `K − 1` fit is no evidence `K` beats it.
            let Some(fewer) = fewer.as_ref() else {
                self.wait = GmmWait::NotSeparated;
                return;
            };
            let bic = |f: &Fit, c: usize| {
                let p = (c - 1) + c * k + cfg.covariance.params(k, c);
                -2.0 * size * mean_loglik(cfg, &floor, f, &self.buf_x, &self.buf_w)
                    + p as f64 * size.ln()
            };
            if !(bic(fewer, kk - 1) - bic(&fit, kk) >= cfg.delta_bic) {
                self.wait = GmmWait::NotSeparated;
                return;
            }
        }
        if !converged {
            self.wait = GmmWait::Moving;
            return;
        }
        let Some((prev, at)) = previous else {
            self.wait = GmmWait::Moving;
            return;
        };
        let (new_x, new_w) = (&self.buf_x[at * k..], &self.buf_w[at..]);
        let held_out = mean_loglik(cfg, &floor, &prev, new_x, new_w);
        // Condition 2 out of sample: the last try's two fits on the rows
        // neither saw, as a log Bayes factor on `delta_bic`'s scale. Where
        // the last try gave no `K − 1` fit there is no such evidence.
        if kk > 1 {
            let Some(prev_fewer) = previous_fewer.as_ref() else {
                self.wait = GmmWait::NotSeparated;
                return;
            };
            let margin =
                kish(new_w) * (held_out - mean_loglik(cfg, &floor, prev_fewer, new_x, new_w));
            self.held_out_tests = self.held_out_tests.saturating_add(1);
            if !(2.0 * margin >= held_out_cut(cfg.delta_bic, self.held_out_tests)) {
                self.wait = GmmWait::NotSeparated;
                return;
            }
        }
        let gain = mean_loglik(cfg, &floor, &fit, new_x, new_w) - held_out;
        if !(gain <= 3.0 * cfg.params() as f64 / size) {
            self.wait = GmmWait::Moving;
            return;
        }
        self.start(&fit, floor);
    }

    /// Enters `fit` at its rows' weight, its components by weight, largest
    /// first, ties by the first mean coordinate, fixing `floor` for the run.
    fn start(&mut self, fit: &Fit, floor: Vec<f64>) {
        let (k, kk) = (self.cfg.n_features, self.cfg.n_components);
        let mut order: Vec<usize> = (0..kk).collect();
        order.sort_by(|&a, &b| {
            fit.mass[b]
                .total_cmp(&fit.mass[a])
                .then(fit.means[a * k].total_cmp(&fit.means[b * k]))
        });
        let comps = match self.cfg.covariance {
            GmmCovariance::Full => Comps::Full(
                order
                    .iter()
                    .map(|&j| {
                        let cov = &fit.covs[j * k * k..(j + 1) * k * k];
                        EwCov::at_moments(k, fit.mass[j], &fit.means[j * k..(j + 1) * k], cov)
                            .without_runs()
                    })
                    .collect(),
            ),
            GmmCovariance::Diag => Comps::Diag(
                order
                    .iter()
                    .map(|&j| {
                        let v = &fit.covs[j * k..(j + 1) * k];
                        EwCovDiag::at_moments(k, fit.mass[j], &fit.means[j * k..(j + 1) * k], v)
                            .without_runs()
                    })
                    .collect(),
            ),
            // Each of the `k` variances at the component's one: their mean,
            // which is what is read, moves as the M-step's mean does.
            GmmCovariance::Spherical => Comps::Spherical(
                order
                    .iter()
                    .map(|&j| {
                        let v = vec![fit.covs[j]; k];
                        EwCovDiag::at_moments(k, fit.mass[j], &fit.means[j * k..(j + 1) * k], &v)
                            .without_runs()
                    })
                    .collect(),
            ),
            GmmCovariance::Tied => {
                // The shared covariance's lower triangle, each entry taken
                // from the upper one, as the batch M-step sums it.
                let pooled = (0..k)
                    .flat_map(|i| (0..=i).map(move |j| (i, j)))
                    .map(|(i, j)| fit.covs[j * k + i])
                    .collect();
                let diag: Vec<f64> = (0..k).map(|i| fit.covs[i * k + i]).collect();
                Comps::Tied {
                    comps: order
                        .iter()
                        .map(|&j| {
                            let mu = &fit.means[j * k..(j + 1) * k];
                            EwCovDiag::at_moments(k, fit.mass[j], mu, &diag).without_runs()
                        })
                        .collect(),
                    pooled,
                    total: None,
                    dev: crate::ewcov::Scratch::default(),
                }
            }
        };
        self.comps = Some(comps);
        self.reg_floor = floor;
        self.buf_x = Vec::new();
        self.buf_w = Vec::new();
        self.last_fit = None;
        self.last_fewer = None;
    }
}

/// The covariance floor and optional per-feature seeding scale for `try_start`:
///
/// - Under [`GmmRegCovar::Absolute`], every diagonal entry takes that constant
///   and k-means++ keeps unscaled Euclidean distances (exact 2.1.0 parity).
/// - Under [`GmmRegCovar::Scale`], each feature takes `1e-6 * var_f` (`diag`,
///   `tied`, `full`) and k-means++ scales coordinate `f` by `1 / sd_f` so the
///   start is equivariant under independent per-feature rescaling; `spherical`
///   takes `1e-6 * mean(var_f)` and scales isotropically by `1 / sqrt(mean)`.
///   Returns `None` where the buffer variance is zero or non-finite.
fn buffer_floor_and_sd(
    cfg: &GmmCfg,
    xs: &[f64],
    ws: &[f64],
) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    let k = cfg.n_features;
    match cfg.reg_covar {
        GmmRegCovar::Absolute(v) => Some((vec![v; k], None)),
        GmmRegCovar::Scale => {
            let n = ws.len();
            let w_sum: f64 = ws.iter().sum();
            if !(w_sum > 0.0 && w_sum.is_finite()) || n == 0 {
                return None;
            }
            let mut mean = vec![0.0; k];
            for (r, &w) in ws.iter().enumerate() {
                for i in 0..k {
                    mean[i] += w * xs[r * k + i];
                }
            }
            for m in &mut mean {
                *m /= w_sum;
            }
            let mut sd = vec![0.0; k];
            let mut var = vec![0.0; k];
            for i in 0..k {
                let mi = mean[i];
                let mut max_dev = 0.0f64;
                for r in 0..n {
                    max_dev = max_dev.max((xs[r * k + i] - mi).abs());
                }
                if !(max_dev > 0.0 && max_dev.is_finite()) {
                    continue;
                }
                let mut sum_sq = 0.0f64;
                for (r, &w) in ws.iter().enumerate() {
                    let u = (xs[r * k + i] - mi) / max_dev;
                    sum_sq += w * u * u;
                }
                let s = max_dev * (sum_sq / w_sum).sqrt();
                sd[i] = s;
                var[i] = s * s;
            }
            match cfg.covariance {
                GmmCovariance::Full | GmmCovariance::Diag | GmmCovariance::Tied => {
                    let floor: Vec<f64> =
                        var.iter().map(|&v| GmmRegCovar::SCALE_FACTOR * v).collect();
                    if floor.iter().any(|&f| !(f > 0.0 && f.is_finite()))
                        || sd.iter().any(|&s| !(s > 0.0 && s.is_finite()))
                    {
                        return None;
                    }
                    Some((floor, Some(sd)))
                }
                GmmCovariance::Spherical => {
                    let v_mean = var.iter().sum::<f64>() / k as f64;
                    let f = GmmRegCovar::SCALE_FACTOR * v_mean;
                    let s = v_mean.sqrt();
                    if !(f > 0.0 && f.is_finite() && s > 0.0 && s.is_finite()) {
                        return None;
                    }
                    Some((vec![f; k], Some(vec![s; k])))
                }
            }
        }
    }
}

/// The responsibilities and the log of the normalizer, about the largest
/// term; `None` where no term is finite.
fn normalize(logp: &[f64]) -> Option<(Vec<f64>, f64)> {
    let top = logp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return None;
    }
    let mut r: Vec<f64> = logp.iter().map(|&l| (l - top).exp()).collect();
    let s: f64 = r.iter().sum();
    for v in &mut r {
        *v /= s;
    }
    Some((r, top + s.ln()))
}

fn argmax(r: &[f64]) -> usize {
    let mut best = 0;
    for (j, &v) in r.iter().enumerate() {
        if v > r[best] {
            best = j;
        }
    }
    best
}

/// Kish's effective count of weights.
fn kish(w: &[f64]) -> f64 {
    let s: f64 = w.iter().sum();
    let q: f64 = w.iter().map(|v| v * v).sum();
    if q > 0.0 { s * s / q } else { 0.0 }
}

/// Each row's log-density terms under `fit` (with `floor`), into
/// `logp` (`n × K`); `None` where a covariance does not factorize.
fn log_terms(
    cfg: &GmmCfg,
    floor: &[f64],
    fit: &Fit,
    xs: &[f64],
    logp: &mut Vec<f64>,
) -> Option<()> {
    let (k, kk) = (cfg.n_features, fit.weights.len());
    let n = xs.len() / k;
    logp.clear();
    logp.resize(n * kk, f64::NEG_INFINITY);
    let scorers = Scorer::all(cfg, floor, &fit.covs, &fit.weights)?;
    let mut d = vec![0.0; n * k];
    for (j, s) in scorers.iter().enumerate() {
        if fit.weights[j] <= 0.0 {
            continue;
        }
        let mu = &fit.means[j * k..(j + 1) * k];
        let lw = fit.weights[j].ln();
        for r in 0..n {
            for i in 0..k {
                d[r * k + i] = xs[r * k + i] - mu[i];
            }
        }
        let q = s.quads(&d, k, n);
        let ld = s.log_det();
        for r in 0..n {
            logp[r * kk + j] = lw - 0.5 * (k as f64 * LN_2PI + ld + q[r]);
        }
    }
    Some(())
}

/// The weighted mean log-density of rows under `fit`; `-inf` where it
/// cannot score them.
fn mean_loglik(cfg: &GmmCfg, floor: &[f64], fit: &Fit, xs: &[f64], ws: &[f64]) -> f64 {
    let mut logp = Vec::new();
    if log_terms(cfg, floor, fit, xs, &mut logp).is_none() {
        return f64::NEG_INFINITY;
    }
    let kk = fit.weights.len();
    let (mut s, mut t) = (0.0, 0.0);
    for (r, &w) in ws.iter().enumerate() {
        let Some((_, l)) = normalize(&logp[r * kk..(r + 1) * kk]) else {
            return f64::NEG_INFINITY;
        };
        s += w * l;
        t += w;
    }
    if t > 0.0 { s / t } else { f64::NEG_INFINITY }
}

/// The M-step from responsibilities `resp` (`n × K`): `None` where a
/// component holds no weight.
fn m_step(cfg: &GmmCfg, xs: &[f64], ws: &[f64], resp: &[f64], kk: usize) -> Option<Fit> {
    let k = cfg.n_features;
    let n = ws.len();
    let mut mass = vec![0.0; kk];
    let mut sq = vec![0.0; kk];
    let mut means = vec![0.0; kk * k];
    for r in 0..n {
        for j in 0..kk {
            let v = ws[r] * resp[r * kk + j];
            mass[j] += v;
            sq[j] += v * v;
            for i in 0..k {
                means[j * k + i] += v * xs[r * k + i];
            }
        }
    }
    if mass.iter().any(|&m| !(m > 0.0)) {
        return None;
    }
    for j in 0..kk {
        for i in 0..k {
            means[j * k + i] /= mass[j];
        }
    }
    // Each component's own covariance about its mean (`k × k` for `full`
    // and `tied`, `k` variances for `diag` and `spherical`), over its mass;
    // `spherical` then takes the variances' mean, and `tied` the components'
    // sum over the total mass, as scikit-learn's M-steps do.
    let whole = matches!(cfg.covariance, GmmCovariance::Full | GmmCovariance::Tied);
    let per = if whole { k * k } else { k };
    let mut covs = vec![0.0; kk * per];
    for r in 0..n {
        for j in 0..kk {
            let v = ws[r] * resp[r * kk + j];
            let mu = &means[j * k..(j + 1) * k];
            if whole {
                for a in 0..k {
                    let da = xs[r * k + a] - mu[a];
                    for b in 0..k {
                        covs[j * per + a * k + b] += v * da * (xs[r * k + b] - mu[b]);
                    }
                }
            } else {
                for a in 0..k {
                    let da = xs[r * k + a] - mu[a];
                    covs[j * per + a] += v * da * da;
                }
            }
        }
    }
    let total: f64 = mass.iter().sum();
    match cfg.covariance {
        GmmCovariance::Full | GmmCovariance::Diag => {
            for j in 0..kk {
                for c in &mut covs[j * per..(j + 1) * per] {
                    *c /= mass[j];
                }
            }
        }
        GmmCovariance::Spherical => {
            covs = (0..kk)
                .map(|j| covs[j * k..(j + 1) * k].iter().sum::<f64>() / (k as f64 * mass[j]))
                .collect();
        }
        GmmCovariance::Tied => {
            covs = (0..k * k)
                .map(|i| (0..kk).map(|j| covs[j * per + i]).sum::<f64>() / total)
                .collect();
        }
    }
    let weights = mass.iter().map(|m| m / total).collect();
    let eff = mass.iter().zip(&sq).map(|(m, q)| m * m / q).collect();
    Some(Fit {
        weights,
        means,
        covs,
        mass,
        eff,
    })
}

/// Batch EM on the rows from `n_init` seeded k-means++ starts, and from
/// `warm` (the last try's fit) where given; `None` where no start gives a
/// fit. The fits are ranked by whether condition 1 identifies them, then by
/// mean log-likelihood: a likelihood is unbounded at a component its rows do
/// not identify (each missing dimension adds about 6.9 nats a row at the
/// floor `reg_covar`), so it cannot rank such a fit against one that passes
/// (review 584 M19-1). With the fit, whether its EM converged within
/// `max_iter`.
fn best_fit(
    cfg: &GmmCfg,
    floor: &[f64],
    sd: Option<&[f64]>,
    xs: &[f64],
    ws: &[f64],
    kk: usize,
    warm: Option<&Fit>,
) -> Option<(Fit, bool)> {
    let n = ws.len();
    if n < kk {
        return None;
    }
    let mut rng = SplitMix64::new(cfg.seed);
    let mut best: Option<((Fit, bool), (bool, f64))> = None;
    let mut keep = |fit: (Fit, bool)| {
        let score = (
            identified(cfg, floor, &fit.0),
            mean_loglik(cfg, floor, &fit.0, xs, ws),
        );
        let better = |b: &(bool, f64)| (score.0 && !b.0) || (score.0 == b.0 && score.1 > b.1);
        if score.1.is_finite() && best.as_ref().is_none_or(|(_, b)| better(b)) {
            best = Some((fit, score));
        }
    };
    if let Some(start) = warm.filter(|f| f.weights.len() == kk)
        && let Some(fit) = em(cfg, floor, xs, ws, start.clone())
    {
        keep(fit);
    }
    for _ in 0..cfg.n_init {
        if let Some(fit) =
            kmeanspp(cfg, xs, ws, kk, &mut rng, sd).and_then(|f| em(cfg, floor, xs, ws, f))
        {
            keep(fit);
        }
    }
    best.map(|(f, _)| f)
}

/// A seeded k-means++ start over the weighted rows, each row to its nearest
/// centre, and the M-step on those labels. scikit-learn's
/// `init_params="k-means++"` gives responsibility 1 to the `K` seed rows
/// alone; every row to its nearest seed is the better start.
fn kmeanspp(
    cfg: &GmmCfg,
    xs: &[f64],
    ws: &[f64],
    kk: usize,
    rng: &mut SplitMix64,
    sd: Option<&[f64]>,
) -> Option<Fit> {
    let k = cfg.n_features;
    let n = ws.len();
    let dist_sq = |r: usize, c: usize| -> f64 {
        match sd {
            Some(s) => (0..k)
                .map(|i| ((xs[r * k + i] - xs[c * k + i]) / s[i]).powi(2))
                .sum(),
            None => (0..k)
                .map(|i| (xs[r * k + i] - xs[c * k + i]).powi(2))
                .sum(),
        }
    };
    {
        let mut centres: Vec<usize> = vec![rng.choice(ws)];
        let mut d2 = vec![f64::INFINITY; n];
        while centres.len() < kk {
            let c = *centres.last().expect("one centre");
            for (r, slot) in d2.iter_mut().enumerate() {
                *slot = (*slot).min(dist_sq(r, c));
            }
            let p: Vec<f64> = (0..n).map(|r| ws[r] * d2[r]).collect();
            if !(p.iter().sum::<f64>() > 0.0) {
                return None;
            }
            centres.push(rng.choice(&p));
        }
        let mut resp = vec![0.0; n * kk];
        for r in 0..n {
            let mut bj = 0;
            let mut bd = f64::INFINITY;
            for (j, &c) in centres.iter().enumerate() {
                let d = dist_sq(r, c);
                if d < bd {
                    bd = d;
                    bj = j;
                }
            }
            resp[r * kk + bj] = 1.0;
        }
        m_step(cfg, xs, ws, &resp, kk)
    }
}

/// Batch EM from `fit` until the mean log-likelihood moves by less than
/// `tol`, or `max_iter` iterations; `None` where a step leaves a component
/// with no weight or a covariance that does not factorize. With the fit,
/// whether it converged: a fit that ran to `max_iter` is not one.
fn em(cfg: &GmmCfg, floor: &[f64], xs: &[f64], ws: &[f64], mut fit: Fit) -> Option<(Fit, bool)> {
    let kk = fit.weights.len();
    let n = ws.len();
    let mut resp = vec![0.0; n * kk];
    let mut logp = Vec::new();
    let mut ll = f64::NEG_INFINITY;
    for _ in 0..cfg.max_iter {
        log_terms(cfg, floor, &fit, xs, &mut logp)?;
        let (mut s, mut t) = (0.0, 0.0);
        for r in 0..n {
            let (rr, l) = normalize(&logp[r * kk..(r + 1) * kk])?;
            resp[r * kk..(r + 1) * kk].copy_from_slice(&rr);
            s += ws[r] * l;
            t += ws[r];
        }
        let new_ll = s / t;
        fit = m_step(cfg, xs, ws, &resp, kk)?;
        let moved = (new_ll - ll).abs();
        ll = new_ll;
        if moved < cfg.tol {
            return Some((fit, true));
        }
    }
    Some((fit, false))
}

/// Condition 1: each component's Kish count exceeds its parameters, and its
/// covariance stays positive definite less `diag(floor)`.
fn identified(cfg: &GmmCfg, floor: &[f64], fit: &Fit) -> bool {
    let k = cfg.n_features;
    let kk = fit.weights.len();
    // A component's share of the covariance parameters: `tied`'s shared
    // matrix counts once, split over the components.
    let need = k as f64 + cfg.covariance.params(k, kk) as f64 / kk as f64;
    let pd = |c: &[f64]| {
        let mut m = c.to_vec();
        for (i, &r) in floor.iter().enumerate() {
            m[i * k + i] -= r;
        }
        strictly_pd(&m, k)
    };
    if cfg.covariance == GmmCovariance::Tied && !pd(&fit.covs[..k * k]) {
        return false;
    }
    for j in 0..kk {
        if !(fit.eff[j] > need) {
            return false;
        }
        let at = cfg.covariance.at(k, j);
        let held = match cfg.covariance {
            GmmCovariance::Full => pd(&fit.covs[at..at + k * k]),
            GmmCovariance::Diag => fit.covs[at..at + k].iter().zip(floor).all(|(&v, &r)| v > r),
            GmmCovariance::Spherical => fit.covs[at] > floor[0],
            GmmCovariance::Tied => true,
        };
        if !held {
            return false;
        }
    }
    true
}

/// Whether a symmetric matrix is positive definite, by a plain Cholesky
/// that takes no jitter.
fn strictly_pd(a: &[f64], k: usize) -> bool {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[i * k + j];
            for p in 0..j {
                s -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                if !(s > 0.0) {
                    return false;
                }
                l[i * k + i] = s.sqrt();
            } else {
                l[i * k + j] = s / l[j * k + j];
            }
        }
    }
    true
}

/// The slots a row reports: `cluster`, `loglik`, `dist`, then each
/// component's responsibility.
pub const GMM_LEAD_SLOTS: usize = 3;

impl Gmm {
    /// Output slot labels in emission order.
    pub fn labels(n_components: usize) -> Vec<String> {
        let mut out = vec!["cluster".to_string(), "loglik".into(), "dist".into()];
        out.extend((0..n_components).map(|j| format!("p_{j}")));
        out
    }

    /// One row a component, in the fixed order: its weight `π_j`, its mean,
    /// then its covariance with `reg_covar` (full: the upper triangle by
    /// rows, `Σ_00, Σ_01, …, Σ_11, …`; diag: the variances; spherical: its
    /// one variance; tied: the shared upper triangle, on every row). `None`
    /// before the start.
    pub fn coefficients(&self) -> Option<Vec<Vec<f64>>> {
        let fit = self.parameters()?;
        let (k, cov) = (self.cfg.n_features, self.cfg.covariance);
        Some(
            (0..self.cfg.n_components)
                .map(|j| {
                    let mut row = vec![fit.weights[j]];
                    row.extend_from_slice(&fit.means[j * k..(j + 1) * k]);
                    let at = cov.at(k, j);
                    match cov {
                        GmmCovariance::Full | GmmCovariance::Tied => {
                            for a in 0..k {
                                row.extend_from_slice(&fit.covs[at + a * k + a..at + (a + 1) * k]);
                            }
                        }
                        _ => row.extend_from_slice(&fit.covs[at..at + cov.per(k)]),
                    }
                    row
                })
                .collect(),
        )
    }

    /// The row's read after a decay `lam`: none where the decay leaves the
    /// history below the smallest normal double, which the row forgets.
    fn read_after(&self, x: &[f64], lam: f64) -> Result<Option<GmmRead>, Unfactored> {
        if lam * self.n < f64::MIN_POSITIVE {
            return Ok(None);
        }
        self.read_checked(x)
    }

    /// The row's slots from its read, NaN where it is withheld.
    fn write(&self, read: Option<&GmmRead>, n_before: f64, pred: &mut Vec<f64>) {
        pred.clear();
        pred.resize(GMM_LEAD_SLOTS + self.cfg.n_components, f64::NAN);
        if let Some(r) = read.filter(|_| n_before >= self.cfg.min_weight) {
            pred[0] = r.cluster as f64;
            pred[1] = r.log_density;
            pred[2] = r.dist;
            pred[GMM_LEAD_SLOTS..].copy_from_slice(&r.resp);
        }
    }

    /// Schema 72's `tied` state into 73's: `C_W` is the covariance 72
    /// read, `C − Σ_j π_j (μ_j − m)(μ_j − m)ᵀ` from the total's moments, in
    /// 72's arithmetic, so the first read after the load is 72's to the bit.
    /// Where the total held the components' covariance whole (one
    /// component, whose mean is the total's), it continues to the bit.
    fn pool_total(&mut self) {
        let k = self.cfg.n_features;
        let Some(Comps::Tied {
            comps,
            pooled,
            total,
            ..
        }) = self.comps.as_mut()
        else {
            return;
        };
        let Some(t) = total.take() else {
            return;
        };
        if !pooled.is_empty() || !t.has_shape(k) {
            // Both forms, or a total of another shape: left for the shape
            // check to refuse.
            *total = Some(t);
            return;
        }
        let mass: Vec<f64> = comps.iter().map(EwCovDiag::n_eff).collect();
        let sum: f64 = mass.iter().sum();
        let m = t.means();
        let mut covs: Vec<f64> = (0..k * k).map(|i| t.cov(i / k, i % k)).collect();
        for (j, e) in comps.iter().enumerate() {
            let p = if sum > 0.0 { mass[j] / sum } else { 0.0 };
            let mu = e.means();
            for a in 0..k {
                for b in a..k {
                    let v = covs[a * k + b] - p * (mu[a] - m[a]) * (mu[b] - m[b]);
                    covs[a * k + b] = v;
                    covs[b * k + a] = v;
                }
            }
        }
        *pooled = (0..k)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| covs[i * k + j])
            .collect();
    }

    fn has_shape(&self) -> bool {
        let (k, kk) = (self.cfg.n_features, self.cfg.n_components);
        let comps = match &self.comps {
            None => true,
            Some(Comps::Full(c)) => {
                self.cfg.covariance == GmmCovariance::Full
                    && c.len() == kk
                    && c.iter().all(|e| e.has_shape(k))
            }
            Some(Comps::Diag(c)) => {
                self.cfg.covariance == GmmCovariance::Diag
                    && c.len() == kk
                    && c.iter().all(|e| e.has_shape(k))
            }
            Some(Comps::Spherical(c)) => {
                self.cfg.covariance == GmmCovariance::Spherical
                    && c.len() == kk
                    && c.iter().all(|e| e.has_shape(k))
            }
            Some(Comps::Tied {
                comps,
                pooled,
                total,
                ..
            }) => {
                self.cfg.covariance == GmmCovariance::Tied
                    && comps.len() == kk
                    && comps.iter().all(|e| e.has_shape(k))
                    && pooled.len() == k * (k + 1) / 2
                    && total.is_none()
            }
        };
        // The last try's fits are scored on the rows since, so each holds
        // its components' numbers and the rows it saw are in the buffer.
        let fit = |f: &Fit, c: usize| {
            let covs = match self.cfg.covariance {
                GmmCovariance::Full => c * k * k,
                GmmCovariance::Diag => c * k,
                GmmCovariance::Spherical => c,
                GmmCovariance::Tied => k * k,
            };
            [f.weights.len(), f.mass.len(), f.eff.len()] == [c; 3]
                && f.means.len() == c * k
                && f.covs.len() == covs
        };
        let last = self
            .last_fit
            .as_ref()
            .is_none_or(|(f, at)| fit(f, kk) && *at <= self.buf_w.len());
        let fewer = self
            .last_fewer
            .as_ref()
            .is_none_or(|f| kk > 1 && fit(f, kk - 1));
        // Weights a stream writes: finite and at least 0, in the components
        // and the buffer (review 584 M19-9).
        let weights = match &self.comps {
            None => true,
            Some(Comps::Full(c)) => c.iter().all(EwCov::has_valid_weights),
            Some(Comps::Diag(c) | Comps::Spherical(c)) => {
                c.iter().all(EwCovDiag::has_valid_weights)
            }
            Some(Comps::Tied { comps, .. }) => comps.iter().all(EwCovDiag::has_valid_weights),
        };
        let floor_ok = match &self.comps {
            None => self.reg_floor.is_empty(),
            Some(_) => {
                self.reg_floor.len() == k
                    && self.reg_floor.iter().all(|&v| v.is_finite() && v > 0.0)
                    && (self.cfg.covariance != GmmCovariance::Spherical
                        || self.reg_floor.iter().all(|&v| v == self.reg_floor[0]))
            }
        };
        comps
            && floor_ok
            && weights
            && last
            && fewer
            && self.next_try >= 1
            && self.buf_w.iter().all(|w| w.is_finite() && *w >= 0.0)
            && self.buf_x.iter().all(|v| v.is_finite())
            && self.buf_x.len() == self.buf_w.len() * k
            && (self.comps.is_none() || self.buf_w.is_empty())
            && self.n.is_finite()
            && self.n >= 0.0
    }
}

impl OnlineModel for Gmm {
    /// The fixed state and the start's buffer as it stands.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.cfg.fixed_bytes().saturating_add(self.buffer_bytes()))
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its start, by the condition that holds it.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        self.wait().map_or(crate::Reason::None, |w| match w {
            GmmWait::WarmUp => crate::Reason::WarmRows,
            GmmWait::NotIdentified => crate::Reason::NotIdentified,
            GmmWait::NotSeparated => crate::Reason::NotSeparated,
            GmmWait::Moving => crate::Reason::NotConverged,
            GmmWait::OverCap => crate::Reason::AboveMaxStateBytes,
        })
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
        let lam = self.cfg.decay.factor(d_clock);
        let n_before = self.n;
        // Decay moves no weight ratio, mean or covariance, so the read
        // before it is the read after it: `predict`'s.
        let read = self.read_after(x, lam);
        self.write(
            read.as_ref().ok().and_then(Option::as_ref),
            n_before,
            &mut out.pred,
        );
        if read.is_err() {
            out.withhold(crate::Reason::IllConditioned);
        }
        let w = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            0.0
        };
        self.learn_checked(x, w, lam, read);
        out.n_eff = n_before;
        out.extra = None;
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut pred = Vec::new();
        let lam = self.cfg.decay.factor(d_clock);
        let read = self.read_after(x, lam);
        self.write(
            read.as_ref().ok().and_then(Option::as_ref),
            self.n,
            &mut pred,
        );
        Step {
            withheld: if read.is_err() {
                crate::Reason::IllConditioned
            } else {
                crate::Reason::None
            },
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.n,
            extra: None,
        }
    }

    /// A summary that stops growing at its cap, so a load under a larger
    /// cap lets it grow on, and nothing is refused (review 584, P5-1).
    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap.unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
    }

    fn state(&self) -> State {
        State::new(ModelState::Gmm(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Gmm(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("gmm", m.cfg.check())?;
                // Schema 72's loader (PLAN 641): `tied`'s shared covariance
                // read the way 72 read it, the total less the components'
                // spread about the total mean, once, as `C_W`. A state of 73
                // holds no total.
                if s.schema_version < 73 {
                    m.pool_total();
                }
                // Pre-74 loader (review 2026-12-11, REG-05): started states
                // before schema 74 hold no `reg_floor` vector and used their
                // saved absolute `reg_covar` (1e-6 by default).
                if s.schema_version < 74
                    && m.comps.is_some()
                    && m.reg_floor.is_empty()
                    && let GmmRegCovar::Absolute(v) = m.cfg.reg_covar
                {
                    m.reg_floor = vec![v; m.cfg.n_features];
                }
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "gmm",
                        "its saved values have the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "gmm",
                found: other.kind(),
            }),
        }
    }

    /// Zero: `gmm` regresses nothing, as `kmeans` does.
    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        GMM_LEAD_SLOTS + self.cfg.n_components
    }
}

#[cfg(test)]
#[path = "gmm/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
#[path = "gmm/read_tests.rs"]
mod read_tests;

#[cfg(test)]
#[path = "gmm/fit_tests.rs"]
mod fit_tests;

#[cfg(test)]
#[path = "gmm/shape_tests.rs"]
mod shape_tests;

#[cfg(test)]
#[path = "gmm_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "gmm_tied_tests.rs"]
mod tied_tests;
