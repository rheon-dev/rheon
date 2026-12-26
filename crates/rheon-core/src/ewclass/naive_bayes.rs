//! `ew_class`'s discrete naive Bayes likelihoods (PLAN 808): multinomial,
//! Bernoulli, complement and categorical, beside the Gaussian forms the
//! covariance shapes give (`covariance_type = "diag"` is Gaussian naive
//! Bayes, and stays the one path for it).
//!
//! Every form's sufficient statistics are weighted counts, and each class
//! keeps them in mean form, as a `diag` class keeps its means: an
//! [`EwCovDiag`] over the row the likelihood reads, `x` itself
//! (multinomial, complement), its indicators `1[x_j > binarize]`
//! (Bernoulli) or one indicator per declared category of each feature
//! (categorical, `Σ_j m_j` slots). The class's count of slot `j` is then
//! its weight times its mean, `S_cj = n_c · μ_cj`, so a class that does not
//! learn a row decays in `O(1)` (its weight alone), and the window, the
//! late labels, the Kish floor and the first rows are the `diag` shape's
//! own. Only the means are stepped ([`EwCovDiag::update_mean_only`]): no
//! form reads a variance.
//!
//! A row is scored on the counts decayed to its own clock, `λ` the step
//! from the last row: `N_c = λ n_c`, `S_cj = λ n_c μ_cj`. That is the fit
//! scikit-learn's estimators give on every learned row before it with
//! `sample_weight = w · 0.5^(age / half_life)`, the same `alpha`, `binarize`
//! and `norm`:
//!
//! ```text
//! prior        ln π_c = ln(n_c / Σ n)            (or the fixed priors)
//! multinomial  ℓ_c = ln π_c + Σ_j x_j [ln(S_cj + α) − ln(Σ_i S_ci + α p)]
//! Bernoulli    ℓ_c = ln π_c + Σ_j [b_j ln(S_cj + α) + (1 − b_j) ln(N_c − S_cj + α)]
//!                    − p ln(N_c + 2α),           b_j = 1[x_j > binarize]
//! complement   A_j = Σ_c S_cj,  r_cj = A_j − S_cj + α,  L_cj = ln(r_cj / Σ_i r_ci)
//!              ℓ_c = −Σ_j x_j L_cj                (no prior)
//!              ℓ_c = Σ_j x_j L_cj / Σ_i L_ci      (norm)
//! categorical  ℓ_c = ln π_c + Σ_j [ln(S_c,j,x_j + α) − ln(N_c + α m_j)]
//! ```
//!
//! A class no row has carried scores `−∞` (posterior 0), as under every
//! shape. A row the likelihood cannot read -- a count below 0 under
//! multinomial or complement, a code that is not one of its feature's
//! categories under categorical -- reports nothing, names its reason, and
//! is learned as a row of weight 0 (hard rule 9), as `garch` refuses an
//! input below 0.
//!
//! State: each class keeps `24 k'` bytes of means, their low parts and the
//! unused variances (`k' = p`, or `Σ_j m_j` under categorical), and about
//! 100 bytes besides; held to `max_state_bytes`
//! ([`NaiveBayes::state_bytes`]).

use serde::{Deserialize, Serialize};

use super::{EwClass, EwClassCfg};
use crate::ewcov::EwCovDiag;

/// A discrete naive Bayes likelihood for [`EwClass`]; see the
/// [module docs](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Likelihood {
    /// Counts: scikit-learn's `MultinomialNB`.
    Multinomial,
    /// Indicators `x > binarize`: scikit-learn's `BernoulliNB`.
    Bernoulli,
    /// Counts, scored by the other classes' counts: scikit-learn's
    /// `ComplementNB`.
    Complement,
    /// Category codes `0..m_j`: scikit-learn's `CategoricalNB`.
    Categorical,
}

impl Likelihood {
    pub fn name(self) -> &'static str {
        match self {
            Likelihood::Multinomial => "multinomial",
            Likelihood::Bernoulli => "bernoulli",
            Likelihood::Complement => "complement",
            Likelihood::Categorical => "categorical",
        }
    }

    /// `s` as a likelihood: `None` for `"gaussian"`, the covariance shapes'
    /// own; a refusal naming the words otherwise.
    pub fn parse(s: &str) -> Result<Option<Self>, String> {
        match s {
            "gaussian" => Ok(None),
            "multinomial" => Ok(Some(Likelihood::Multinomial)),
            "bernoulli" => Ok(Some(Likelihood::Bernoulli)),
            "complement" => Ok(Some(Likelihood::Complement)),
            "categorical" => Ok(Some(Likelihood::Categorical)),
            other => Err(format!(
                "likelihood must be \"gaussian\", \"multinomial\", \"bernoulli\", \
                 \"complement\" or \"categorical\", but it is {other:?}. Use one of those words."
            )),
        }
    }
}

/// The bytes [`EwClass`] holds a class's accumulator in beside its slots:
/// its weight, Kish sum, scales, prior, count and the vectors' lengths.
const CLASS_FIXED_BYTES: u64 = 96;

/// A discrete likelihood's settings ([`crate::EwClassOpts::naive_bayes`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NaiveBayes {
    pub likelihood: Likelihood,
    /// Additive smoothing, finite and `> 0`: scikit-learn's `alpha`, not
    /// decayed.
    pub alpha: f64,
    /// The Bernoulli threshold: a feature above it is a 1. Present exactly
    /// under `bernoulli`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binarize: Option<f64>,
    /// Complement only: scikit-learn's `norm`, each class's weights divided
    /// by their sum.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub norm: bool,
    /// Categorical only: each feature's count of categories `m_j >= 1`; a
    /// feature's value is its code, an integer in `0..m_j`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub n_categories: Vec<usize>,
    /// The bytes the classes may hold; absent for the larger of the
    /// group's default cap and the multinomial state at this width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl NaiveBayes {
    /// The slots each class keeps: `p`, or `Σ_j m_j` under categorical.
    pub fn width(&self, n_features: usize) -> usize {
        match self.likelihood {
            Likelihood::Categorical => self
                .n_categories
                .iter()
                .fold(0usize, |a, &m| a.saturating_add(m)),
            _ => n_features,
        }
    }

    /// The bytes `n_classes` classes of `width` slots hold, without a
    /// window: `C · (24 k' + 96)`. A window adds each slot's run, `16 k'` a
    /// class, and its snapshots, held by `window_budget`.
    pub fn state_bytes(n_classes: usize, width: usize, windowed: bool) -> u64 {
        let per_slot = if windowed { 40 } else { 24 };
        (n_classes as u64).saturating_mul(
            (width as u64)
                .saturating_mul(per_slot)
                .saturating_add(CLASS_FIXED_BYTES),
        )
    }

    /// The cap the classes are held to.
    pub fn cap(&self, cfg: &EwClassCfg) -> u64 {
        let default = Self::state_bytes(cfg.n_classes, cfg.n_features, cfg.window.is_some());
        crate::clock_span::settings_cap(self.max_state_bytes, default)
    }

    /// The settings' own refusals, beside `cfg`'s and the options'.
    pub(super) fn check(
        &self,
        cfg: &EwClassCfg,
        opts: &super::EwClassOpts,
        no: &mut crate::Refusals,
    ) {
        let lk = self.likelihood.name();
        if !(self.alpha.is_finite() && self.alpha > 0.0) {
            no.refuse(format!(
                "ew_class: alpha must be finite and above 0, but it is {}. Set alpha to the \
                 count each slot starts with, such as 1.",
                self.alpha
            ));
        }
        match (self.likelihood, self.binarize) {
            (Likelihood::Bernoulli, None) => no.refuse(
                "ew_class: likelihood \"bernoulli\" needs binarize, the threshold above which a \
                 feature is a 1. Set binarize, such as 0.",
            ),
            (Likelihood::Bernoulli, Some(b)) if !b.is_finite() => no.refuse(format!(
                "ew_class: binarize must be finite, but it is {b}. Set binarize to the \
                 threshold above which a feature is a 1."
            )),
            (Likelihood::Bernoulli, Some(_)) | (_, None) => {}
            (_, Some(_)) => no.refuse(format!(
                "ew_class: binarize applies only under likelihood \"bernoulli\", but likelihood \
                 is {lk:?}. Leave binarize out."
            )),
        }
        if self.norm && self.likelihood != Likelihood::Complement {
            no.refuse(format!(
                "ew_class: norm applies only under likelihood \"complement\", but likelihood is \
                 {lk:?}. Leave norm out."
            ));
        }
        if self.likelihood == Likelihood::Categorical {
            if self.n_categories.len() != cfg.n_features {
                no.refuse(format!(
                    "ew_class: n_categories must give one count of categories per feature ({}), \
                     but it gives {}. List each feature's number of categories.",
                    cfg.n_features,
                    self.n_categories.len()
                ));
            } else if self.n_categories.contains(&0) {
                no.refuse(
                    "ew_class: n_categories must each be at least 1. Give each feature the \
                     number of categories its codes 0, 1, ... name.",
                );
            }
        } else if !self.n_categories.is_empty() {
            no.refuse(format!(
                "ew_class: n_categories applies only under likelihood \"categorical\", but \
                 likelihood is {lk:?}. Leave n_categories out."
            ));
        }
        if cfg.covariance != super::Covariance::Diagonal {
            no.refuse(format!(
                "ew_class: likelihood {lk:?} reads each feature alone, so it takes \
                 covariance_type \"diag\", but it is {:?}. Leave covariance_type out.",
                cfg.covariance.name()
            ));
        }
        if cfg.precision_prior != 0.0 {
            no.refuse(format!(
                "ew_class: precision_prior is the Gaussian likelihood's ridge, but likelihood is \
                 {lk:?}, which alpha smooths. Leave precision_prior out."
            ));
        }
        for (key, set) in [
            ("reg_param", opts.reg_param.is_some()),
            ("var_smoothing", opts.var_smoothing.is_some()),
            ("shrinkage", cfg.shrinkage.is_some()),
        ] {
            if set {
                no.refuse(format!(
                    "ew_class: {key} regularizes a Gaussian likelihood, but likelihood is \
                     {lk:?}. Leave {key} out."
                ));
            }
        }
        if self.likelihood == Likelihood::Complement && opts.priors.is_some() {
            no.refuse(
                "ew_class: likelihood \"complement\" reads no class prior, so priors would be \
                 ignored. Leave priors out.",
            );
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "ew_class",
            self.max_state_bytes,
        ));
        if self.max_state_bytes != Some(0) {
            let width = self.width(cfg.n_features);
            let bytes = Self::state_bytes(cfg.n_classes, width, cfg.window.is_some());
            let cap = self.cap(cfg);
            if bytes > cap {
                no.refuse(format!(
                    "ew_class: the classes hold {bytes} bytes for {} classes of {width} slots, \
                     past {cap}. Lower n_categories, or raise max_state_bytes.",
                    cfg.n_classes
                ));
            }
        }
    }

    /// The reason a row is refused, where this likelihood cannot read it.
    pub(super) fn refuses(&self, x: &[f64]) -> Option<crate::Reason> {
        match self.likelihood {
            Likelihood::Multinomial | Likelihood::Complement => x
                .iter()
                .any(|&v| v < 0.0)
                .then_some(crate::Reason::FeatureNegative),
            Likelihood::Bernoulli => None,
            Likelihood::Categorical => x
                .iter()
                .zip(&self.n_categories)
                .any(|(&v, &m)| !(v >= 0.0 && v.fract() == 0.0 && v < m as f64))
                .then_some(crate::Reason::FeatureNotACategory),
        }
    }

    /// Whether the row a class learns is other than `x`.
    pub(super) fn transforms(&self) -> bool {
        matches!(
            self.likelihood,
            Likelihood::Bernoulli | Likelihood::Categorical
        )
    }

    /// The row a class learns, into `out`: the indicators (Bernoulli), or
    /// one indicator per category (categorical). `x` is one the likelihood
    /// reads ([`Self::refuses`]).
    pub(super) fn transform_into(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        match self.likelihood {
            Likelihood::Bernoulli => {
                let t = self.binarize.unwrap_or(0.0);
                out.extend(x.iter().map(|&v| if v > t { 1.0 } else { 0.0 }));
            }
            Likelihood::Categorical => {
                out.resize(self.width(x.len()), 0.0);
                let mut at = 0;
                for (&v, &m) in x.iter().zip(&self.n_categories) {
                    out[at + v as usize] = 1.0;
                    at += m;
                }
            }
            Likelihood::Multinomial | Likelihood::Complement => out.extend_from_slice(x),
        }
    }

    /// Every seen class's score into `ell` (pre-filled with `−∞`), from the
    /// classes `diag` and their weights `weights`, the counts decayed to the
    /// row by `lam`. `log_prior` is read for every form but complement;
    /// `sums` is a working buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scores(
        &self,
        x: &[f64],
        lam: f64,
        diag: &[EwCovDiag],
        weights: &[f64],
        log_prior: impl Fn(usize) -> f64,
        sums: &mut Vec<f64>,
        ell: &mut [f64],
    ) {
        let a = self.alpha;
        // A slot's count at the row, `λ n_c μ_cj`, the mean with its low
        // part, floored at 0 against rounding.
        let count = |cov: &EwCovDiag, n: f64, j: usize| (n * -cov.deviation(j, 0.0)).max(0.0);
        let seen = |c: usize| weights[c] > 0.0;
        match self.likelihood {
            Likelihood::Multinomial => {
                let p = x.len() as f64;
                for (c, cov) in diag.iter().enumerate().filter(|(c, _)| seen(*c)) {
                    let n = lam * weights[c];
                    let (mut total, mut s, mut xs) = (0.0, 0.0, 0.0);
                    for (j, &xj) in x.iter().enumerate() {
                        let sj = count(cov, n, j);
                        total += sj;
                        if xj != 0.0 {
                            s += xj * (sj + a).ln();
                            xs += xj;
                        }
                    }
                    ell[c] = log_prior(c) + s - xs * (total + a * p).ln();
                }
            }
            Likelihood::Bernoulli => {
                let t = self.binarize.unwrap_or(0.0);
                let p = x.len() as f64;
                for (c, cov) in diag.iter().enumerate().filter(|(c, _)| seen(*c)) {
                    let n = lam * weights[c];
                    let mut s = 0.0;
                    for (j, &xj) in x.iter().enumerate() {
                        let sj = count(cov, n, j).min(n);
                        s += if xj > t {
                            (sj + a).ln()
                        } else {
                            ((n - sj).max(0.0) + a).ln()
                        };
                    }
                    ell[c] = log_prior(c) + s - p * (n + 2.0 * a).ln();
                }
            }
            Likelihood::Complement => {
                // Every class's counts summed, a class of no weight adding 0.
                sums.clear();
                sums.resize(x.len(), 0.0);
                for (c, cov) in diag.iter().enumerate().filter(|(c, _)| seen(*c)) {
                    let n = lam * weights[c];
                    for (j, a_j) in sums.iter_mut().enumerate() {
                        *a_j += count(cov, n, j);
                    }
                }
                for (c, cov) in diag.iter().enumerate().filter(|(c, _)| seen(*c)) {
                    let n = lam * weights[c];
                    let r = |j: usize| (sums[j] - count(cov, n, j)).max(0.0) + a;
                    let z: f64 = (0..x.len()).map(r).sum();
                    let (mut lsum, mut dot) = (0.0, 0.0);
                    for (j, &xj) in x.iter().enumerate() {
                        let l = (r(j) / z).ln();
                        lsum += l;
                        dot += xj * l;
                    }
                    ell[c] = if self.norm && lsum != 0.0 {
                        dot / lsum
                    } else {
                        -dot
                    };
                }
            }
            Likelihood::Categorical => {
                for (c, cov) in diag.iter().enumerate().filter(|(c, _)| seen(*c)) {
                    let n = lam * weights[c];
                    let (mut s, mut at) = (0.0, 0);
                    for (&v, &m) in x.iter().zip(&self.n_categories) {
                        s += (count(cov, n, at + v as usize) + a).ln() - (n + a * m as f64).ln();
                        at += m;
                    }
                    ell[c] = log_prior(c) + s;
                }
            }
        }
    }
}

impl EwClass {
    /// The discrete likelihood, where the spec names one.
    #[inline]
    pub(super) fn naive_bayes(&self) -> Option<&NaiveBayes> {
        self.opts.as_ref().and_then(|o| o.naive_bayes.as_ref())
    }

    /// The slots each class keeps: the features, or the categories.
    pub(super) fn class_width(&self) -> usize {
        self.naive_bayes()
            .map_or(self.cfg.n_features, |nb| nb.width(self.cfg.n_features))
    }

    /// The likelihood, as its word: `"gaussian"` under the covariance
    /// shapes.
    pub fn likelihood(&self) -> &'static str {
        self.naive_bayes()
            .map_or("gaussian", |nb| nb.likelihood.name())
    }
}
