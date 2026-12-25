//! Extended and unscented Kalman filters for generalized linear observations
//! on [`Kalman`] (docs/PLAN.md task 497; design record:
//! `docs/records/NONLINEAR-FILTERS-DESIGN.md`).
//!
//! State-space model (linear transition, scalar single-index observation):
//!
//! ```text
//! transition   β_n = Φ(D_n) β_{n-1} + u_n,   u_n ~ N(0, Q(D_n))
//!              Φ(D) = diag(2^(-D/r_i)),  Q(D) = diag(q_i g_i(D)²)
//! observation  η_n = z_n' β_n,   μ_n = g⁻¹(η_n),
//!              y_n | η_n ~ family(μ_n, φ V(μ_n) / w_n)
//! ```
//!
//! **The start (review 584, M1-1).** The intercept's prior is diffuse, as
//! the linear filter's is: open, its variance 0, until the target's first
//! observation `y` starts the level ([`Kalman::level_start`]). Its analogue
//! through the link of the linear diffuse step is the Laplace posterior of a
//! flat prior on the intercept given that observation: the index is set to
//! `g(μ₀)` at the slopes' prior, `μ₀` the mean the observation puts the level
//! at -- `y` where it lies inside the link's domain, and for a count of 0 or
//! an outcome of 0 or 1 the Jeffreys posterior mean given it, `1/(2w)` or
//! `(w y + 1/2) / (w + 1)` ([`KalmanObs::start_mean`]) -- with the variance
//! `R / m²` of that reading. A start of 0 (or 1) with one linearized step
//! moved the index linearly in `y` where the answer is `g(y)`: on counts of
//! mean 50 the first prediction was 4.4e10, at 1,000 the clip's 1.07e13 for
//! 497 rows, and under the inverse link any first Gamma `y > 3` left `b_0 ≤
//! 0`, after which no row had a mean and the filter learned nothing again
//! (884 of 1,000 streams at a mean of 5).
//!
//! **The update.** The row reads `β` only through `η = z'β`, so its
//! posterior mode lies along `P⁻ z`: the scalar problem
//! `min_δ δ²/(2 z'P⁻z) + w d(y, g⁻¹(η̃ + δ)) / (2φ)`, solved by Newton's
//! method on the row's own curvature (Fisher scoring where it is not
//! positive) to the index's rounding, with a line search that never leaves
//! the link's domain ([`Kalman::iterated_step`]). Its first step from the
//! prior, Fisher's, is the extended Kalman filter's; past the log and logit
//! links' clip the row's likelihood is flat and teaches nothing; iterated it is the iterated EKF, whose mode a link's curvature
//! does not move off, and it cannot land on `η ≤ 0`. The unscented filter's
//! step stands where its sigma points keep to the domain and its posterior
//! index is no less likely under the row than the prior's; elsewhere the row
//! takes the iterated step. A row whose prior index has no mean (`η̃ ≤ 0`
//! under the inverse or power link) withholds its prediction, which the bank
//! names `not_identified`, and still teaches the filter, from the
//! observation's own index.
//!
//! **The unscented step's weights (review 2026-12-05, THY-06).** Merwe's
//! scaled sigma points weigh the centre's mean by `1 − k/c` and its
//! covariance by `1 − k/c + 1 − α² + β`, `c = α² (k + κ)`. Below `α = 1`
//! the first is negative, and with `κ < 0` or `β < 0` so can the second be,
//! and the quadrature can then give what no distribution has. Each row where
//! it does reads the extended filter instead, as a failed Cholesky does: a
//! mean outside the link's range (a probability of −17 at `α = 0.1`) or a
//! negative expected variance gives the extended filter's prediction,
//! variance and step ([`KalmanObs::holds_mean`]); an update whose posterior
//! `P⁻ − C Cᵀ / s` would not be positive definite -- exactly where `c δᵀδ ≥
//! s`, `δ` the pairs' weighted mean differences -- takes the iterated step
//! and reads the extended filter's predictive variance. With `κ ≥ 0` and
//! `β ≥ 0` no posterior loses its definiteness, and with `c ≥ k` as well
//! (`α ≥ 1` at `κ = 0`, the defaults among them) every mean weight is at
//! least 0, so the mean and the noise stay a distribution's and every row
//! is unscented as before.
//!
//! Every transcendental (`exp`, `ln`, `pow`, `exp2`, `expm1`) in this module
//! calls the `libm` crate compiled from source in this build
//! ([`crate::LibmMath`], [`crate::Decay::portable_factor`]), never the
//! platform's math library: clipped EKF streams amplify a one-ulp difference
//! to `1e-10`, and using `libm` keeps every output and saved state bit-exact
//! across macOS, Linux and Windows.

use serde::{Deserialize, Serialize};

use super::{Kalman, KalmanCfg, a_number_or_none, forms, matvec_sym as matvec, transit};
use crate::family::{ETA_CLIP, Family, GlmFamily, GlmLink, LibmMath};
use crate::{Decay, Step};

/// `sqrt(3)` for the 3-point Gauss-Hermite scalar-index UKF rule.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// Observation distribution of a [`Kalman`] filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KalmanFamily {
    /// Constant-variance Gaussian (`V(μ) = 1`).
    #[default]
    Gaussian,
    /// Counts (`V(μ) = μ`, `y ≥ 0`).
    Poisson,
    /// Proportions or 0/1 outcomes (`V(μ) = μ(1 − μ)`, `0 ≤ y ≤ 1`).
    Binomial,
    /// Positive amounts (`V(μ) = μ²`, `y > 0`).
    Gamma,
    /// Power-variance family (`V(μ) = μᵖ`, `p > 1`, `p ≠ 2`).
    Tweedie,
}

/// Link function `η = g(μ)` relating the observation mean to `z'β`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KalmanLink {
    /// `μ = η` (Gaussian only).
    #[default]
    Identity,
    /// `μ = e^η`, `η` clipped to `±30`.
    Log,
    /// `μ = 1 / (1 + e^(−η))`, `η` clipped to `±30`.
    Logit,
    /// `μ = 1 / η`, defined for `η > 0` (Gamma only).
    Inverse,
    /// `μ = η^(1/(1 − p))`, defined for `η > 0` (Tweedie only).
    Power,
}

/// Filtering recursion for a [`Kalman`] model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KalmanFilter {
    /// Exact linear Kalman filter (`gaussian` with `identity` link only).
    #[default]
    Linear,
    /// Extended Kalman filter (closed-form Jacobian at the prior mean).
    Ekf,
    /// Unscented Kalman filter (sigma-point update).
    Ukf,
}

/// Sigma-point quadrature rule for [`KalmanFilter::Ukf`].
///
/// Default is [`UkfRule::ScalarIndex`]: measured against the exact filtering
/// posterior (the `k = 2` grid filter across 9 settings, the `k = 5` particle
/// filter across 3 families, and statsmodels' static MAP at `k = 2, 5, 20`),
/// the 3-point Gauss-Hermite rule along `η = z'β` is closer on 8 of 9 grid
/// settings (up to 2.4x closer on binomial), 7 of 9 static settings and the
/// Poisson particle filter, is invariant to feature ordering (`1.7e-15` vs
/// `7.6%` for `merwe` at `k = 20`), and runs in `O(k²)` with 3 link calls
/// instead of `O(k³)` with `2k + 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UkfRule {
    /// Three-point Gauss-Hermite rule along `η = z'β` (`O(k²)`).
    #[default]
    ScalarIndex,
    /// Full Merwe scaled sigma points (`2k + 1` points via Cholesky, `O(k³)`).
    Merwe,
}

/// How [`KalmanFilter::Ukf`] forms the observation variance `R`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UkfNoise {
    /// Expected observation variance over the sigma points: `φ Σ Wm_i V(ζ_i) / w`.
    #[default]
    Expected,
    /// Plug-in variance at the prior mean: `φ V(g⁻¹(η̃)) / w`, as in the EKF.
    Plugin,
}

impl KalmanFamily {
    pub fn name(self) -> &'static str {
        match self {
            KalmanFamily::Gaussian => "gaussian",
            KalmanFamily::Poisson => "poisson",
            KalmanFamily::Binomial => "binomial",
            KalmanFamily::Gamma => "gamma",
            KalmanFamily::Tweedie => "tweedie",
        }
    }

    pub fn default_link(self) -> KalmanLink {
        match self {
            KalmanFamily::Gaussian => KalmanLink::Identity,
            KalmanFamily::Binomial => KalmanLink::Logit,
            KalmanFamily::Poisson | KalmanFamily::Gamma | KalmanFamily::Tweedie => KalmanLink::Log,
        }
    }

    pub fn links(self) -> &'static [KalmanLink] {
        match self {
            KalmanFamily::Gaussian => &[KalmanLink::Identity, KalmanLink::Log, KalmanLink::Logit],
            KalmanFamily::Poisson => &[KalmanLink::Log],
            KalmanFamily::Binomial => &[KalmanLink::Logit],
            KalmanFamily::Gamma => &[KalmanLink::Log, KalmanLink::Inverse],
            KalmanFamily::Tweedie => &[KalmanLink::Log, KalmanLink::Power],
        }
    }
}

impl KalmanLink {
    pub fn name(self) -> &'static str {
        match self {
            KalmanLink::Identity => "identity",
            KalmanLink::Log => "log",
            KalmanLink::Logit => "logit",
            KalmanLink::Inverse => "inverse",
            KalmanLink::Power => "power",
        }
    }

    /// Whether the link gives a mean at `η = 0`.
    pub fn defined_at_zero(self) -> bool {
        matches!(
            self,
            KalmanLink::Identity | KalmanLink::Log | KalmanLink::Logit
        )
    }
}

impl KalmanFilter {
    pub fn name(self) -> &'static str {
        match self {
            KalmanFilter::Linear => "linear",
            KalmanFilter::Ekf => "ekf",
            KalmanFilter::Ukf => "ukf",
        }
    }
}

impl UkfRule {
    pub fn name(self) -> &'static str {
        match self {
            UkfRule::ScalarIndex => "scalar_index",
            UkfRule::Merwe => "merwe",
        }
    }
}

impl UkfNoise {
    pub fn name(self) -> &'static str {
        match self {
            UkfNoise::Expected => "expected",
            UkfNoise::Plugin => "plugin",
        }
    }
}

/// Nonlinear observation and filter settings for [`KalmanCfg`].
///
/// The default is the linear Gaussian identity filter (`filter = Linear`,
/// `family = Gaussian`, `link = Identity`). [`KalmanCfg`]'s serializer skips
/// this field at its default so every linear `kalman` state file keeps its
/// exact bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KalmanObs {
    pub family: KalmanFamily,
    pub link: KalmanLink,
    /// Tweedie variance power `p` (`> 1`, finite, `≠ 2`); `None` for other families.
    pub var_power: Option<f64>,
    /// Fixed dispersion `φ > 0` for non-Gaussian families (default `1.0`).
    pub dispersion: f64,
    pub filter: KalmanFilter,
    pub ukf_rule: UkfRule,
    /// Merwe scaled sigma-point spread `α > 0` (default `1.0`).
    pub ukf_alpha: f64,
    /// Merwe distribution parameter `β` (default `2.0`).
    pub ukf_beta: f64,
    /// Merwe secondary scaling parameter `κ` (default `0.0`).
    pub ukf_kappa: f64,
    pub ukf_noise: UkfNoise,
}

impl Default for KalmanObs {
    fn default() -> Self {
        Self {
            family: KalmanFamily::Gaussian,
            link: KalmanLink::Identity,
            var_power: None,
            dispersion: 1.0,
            filter: KalmanFilter::Linear,
            ukf_rule: UkfRule::ScalarIndex,
            ukf_alpha: 1.0,
            ukf_beta: 2.0,
            ukf_kappa: 0.0,
            ukf_noise: UkfNoise::Expected,
        }
    }
}

impl KalmanObs {
    /// True when every field is at the linear Gaussian default (skipped on write).
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// True when the observation is Gaussian with the identity link.
    #[inline]
    pub fn is_gaussian_identity(&self) -> bool {
        self.family == KalmanFamily::Gaussian && self.link == KalmanLink::Identity
    }

    /// True when the filter is the exact linear Kalman filter.
    #[inline]
    pub fn is_linear(&self) -> bool {
        self.filter == KalmanFilter::Linear
    }

    /// The underlying [`Family`] for the four non-Gaussian GLM families, or
    /// `None` for `Gaussian`.
    pub fn glm_family(&self) -> Option<Family> {
        let family = match self.family {
            KalmanFamily::Gaussian => return None,
            KalmanFamily::Poisson => GlmFamily::Poisson,
            KalmanFamily::Binomial => GlmFamily::Binomial,
            KalmanFamily::Gamma => GlmFamily::Gamma,
            KalmanFamily::Tweedie => GlmFamily::Tweedie,
        };
        let link = match self.link {
            KalmanLink::Log => GlmLink::Log,
            KalmanLink::Logit => GlmLink::Logit,
            KalmanLink::Inverse => GlmLink::Inverse,
            KalmanLink::Power => GlmLink::Power,
            KalmanLink::Identity => return None,
        };
        Some(Family {
            family,
            link,
            power: self.var_power.unwrap_or(0.0),
        })
    }

    /// Whether `y` lies in this family's support (`-0.0` is 0).
    #[inline]
    pub fn takes(&self, y: f64) -> bool {
        if !y.is_finite() {
            return false;
        }
        match self.glm_family() {
            Some(f) => f.takes(y),
            None => true,
        }
    }

    /// `μ = g⁻¹(η)` and clipped `η` through `libm`, or `None` when undefined
    /// (`η` non-finite, or `η ≤ 0` under inverse/power links).
    #[inline]
    pub fn mean_libm(&self, eta: f64) -> Option<(f64, f64)> {
        if !eta.is_finite() {
            return None;
        }
        match self.link {
            KalmanLink::Identity => Some((eta, eta)),
            KalmanLink::Log => {
                let e = eta.clamp(-ETA_CLIP, ETA_CLIP);
                let mu = libm::exp(e);
                (mu.is_finite() && mu > 0.0).then_some((e, mu))
            }
            KalmanLink::Logit => {
                let e = eta.clamp(-ETA_CLIP, ETA_CLIP);
                let mu = 1.0 / (1.0 + libm::exp(-e));
                (mu.is_finite() && mu > 0.0).then_some((e, mu))
            }
            KalmanLink::Inverse | KalmanLink::Power => {
                self.glm_family()?.mean_with::<LibmMath>(eta)
            }
        }
    }

    /// The indices the link forms a mean of its own at: `±ETA_CLIP` under the
    /// log and logit links, past which the mean is flat, every number under
    /// the others.
    pub(super) fn clip(&self) -> (f64, f64) {
        match self.link {
            KalmanLink::Log | KalmanLink::Logit => (-ETA_CLIP, ETA_CLIP),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// `dμ/dη = 1 / g'(μ)` at `μ = g⁻¹(η̃)` through `libm`.
    #[inline]
    pub fn inv_link_deriv_libm(&self, mu: f64) -> f64 {
        match self.link {
            KalmanLink::Identity => 1.0,
            KalmanLink::Log => mu,
            KalmanLink::Logit => mu * (1.0 - mu),
            KalmanLink::Inverse => -(mu * mu),
            KalmanLink::Power => self
                .glm_family()
                .map_or(f64::NAN, |f| f.inv_link_deriv_with::<LibmMath>(mu)),
        }
    }

    /// `V(μ)` through `libm`.
    #[inline]
    pub fn variance_libm(&self, mu: f64) -> f64 {
        match self.glm_family() {
            Some(f) => f.variance_with::<LibmMath>(mu),
            None => 1.0,
        }
    }

    /// The observation's own curvature in `η`, `−∂²ℓ/∂η²` at `μ = g⁻¹(η)`
    /// for a target `y` at weight `w` and scale `φ`:
    ///
    /// ```text
    /// (w / φ) [ m² / V − (y − μ) (m₂ / V − m² V' / V²) ]
    /// ```
    ///
    /// with `m = dμ/dη`, `m₂ = d²μ/dη²` and `V' = dV/dμ`; its expectation,
    /// the Fisher information `w m² / (φ V)`, where `y` is the mean. Newton's
    /// method reads it; on a link that is not canonical the two part, and
    /// Fisher scoring converges only linearly, at a rate `1 − H/F` that a
    /// target far from the mean takes near 1 (`Kalman::iterated_step`).
    pub fn observed_curvature_libm(&self, y: f64, mu: f64, w: f64, phi: f64) -> f64 {
        let (m, v) = (self.inv_link_deriv_libm(mu), self.variance_libm(mu));
        self.curvature_at(y, mu, m, v, w, phi)
    }

    /// [`Self::observed_curvature_libm`] from `m = dμ/dη` and `V(μ)` in hand.
    #[inline]
    fn curvature_at(&self, y: f64, mu: f64, m: f64, v: f64, w: f64, phi: f64) -> f64 {
        let m2 = match self.link {
            KalmanLink::Identity => 0.0,
            KalmanLink::Log => mu,
            KalmanLink::Logit => mu * (1.0 - mu) * (1.0 - 2.0 * mu),
            KalmanLink::Inverse => 2.0 * mu * mu * mu,
            KalmanLink::Power => {
                // `μ = η^a`, `a = 1/(1 − p)`: `m₂ = a (a − 1) μ^(2p − 1)`.
                let p = self.var_power.unwrap_or(1.5);
                let a = 1.0 / (1.0 - p);
                a * (a - 1.0) * libm::pow(mu, 2.0 * p - 1.0)
            }
        };
        let dv = match self.family {
            KalmanFamily::Gaussian => 0.0,
            KalmanFamily::Poisson => 1.0,
            KalmanFamily::Binomial => 1.0 - 2.0 * mu,
            KalmanFamily::Gamma => 2.0 * mu,
            KalmanFamily::Tweedie => {
                let p = self.var_power.unwrap_or(1.5);
                p * libm::pow(mu, p - 1.0)
            }
        };
        (w / phi) * (m * m / v - (y - mu) * (m2 / v - m * m * dv / (v * v)))
    }

    /// `η = g(μ)` through `libm`, or `None` where it is not a number.
    pub fn link_libm(&self, mu: f64) -> Option<f64> {
        let eta = match self.link {
            KalmanLink::Identity => mu,
            KalmanLink::Log => libm::log(mu),
            KalmanLink::Logit => libm::log(mu / (1.0 - mu)),
            KalmanLink::Inverse | KalmanLink::Power => self.glm_family()?.link_with::<LibmMath>(mu),
        };
        eta.is_finite().then_some(eta)
    }

    /// The unit deviance `d(y, μ)` through `libm`: the observation's
    /// negative log-likelihood is `w d / (2 φ)` and terms in `y` alone. The
    /// Gaussian's is `(y − μ)²`.
    pub fn deviance_libm(&self, y: f64, mu: f64) -> f64 {
        match self.glm_family() {
            Some(f) => f.unit_deviance_with::<LibmMath>(y, mu),
            None => (y - mu) * (y - mu),
        }
    }

    /// The mean one observation `y` at weight `w` puts the level at, which a
    /// target's first observation starts its intercept from
    /// ([`Kalman::level_start`]): `y` itself where it lies inside the link's
    /// domain. A count of 0 has no logarithm, and an outcome of 0 or 1 no
    /// logit: there the start is the mean of the Jeffreys posterior given
    /// the one observation, `1 / (2 w)` for a Poisson rate (and a Tweedie's
    /// zero), `(w y + 1/2) / (w + 1)` for a binomial proportion. A Gaussian
    /// target outside the log or logit link's domain gives no start: the
    /// intercept waits for one that does.
    pub fn start_mean(&self, y: f64, w: f64) -> Option<f64> {
        let inside = match self.family {
            KalmanFamily::Poisson | KalmanFamily::Tweedie => {
                return Some(if y > 0.0 { y } else { 0.5 / w });
            }
            KalmanFamily::Binomial => {
                return Some(if y > 0.0 && y < 1.0 {
                    y
                } else {
                    (w * y + 0.5) / (w + 1.0)
                });
            }
            KalmanFamily::Gamma => y > 0.0,
            KalmanFamily::Gaussian => match self.link {
                KalmanLink::Log => y > 0.0,
                KalmanLink::Logit => y > 0.0 && y < 1.0,
                _ => true,
            },
        };
        inside.then_some(y)
    }

    /// Whether `μ` lies in the closed range of the means the link gives:
    /// `[0, 1]` under the logit, `[0, ∞)` under the log, inverse and power
    /// links, every number under the identity. A mean the unscented rule
    /// averages from them with weights of either sign can leave it
    /// ([`eval_ukf`]).
    pub fn holds_mean(&self, mu: f64) -> bool {
        match self.link {
            KalmanLink::Identity => true,
            KalmanLink::Logit => (0.0..=1.0).contains(&mu),
            KalmanLink::Log | KalmanLink::Inverse | KalmanLink::Power => mu >= 0.0,
        }
    }

    /// Observation scale `φ`: `obs_var` (or `sigma2`) for Gaussian, `dispersion`
    /// for the non-Gaussian families.
    #[inline]
    fn obs_scale(&self, cfg: &KalmanCfg, sigma2: f64) -> f64 {
        match self.family {
            KalmanFamily::Gaussian => cfg.obs_var.unwrap_or(sigma2),
            _ => self.dispersion,
        }
    }

    /// Validate `self` and its interactions with the rest of `cfg`.
    pub(super) fn validate(&self, cfg: &KalmanCfg, no: &mut crate::Refusals) {
        if !self.family.links().contains(&self.link) {
            let takes: Vec<&str> = self.family.links().iter().map(|l| l.name()).collect();
            let lead = format!(
                "kalman: the {} family takes the link {}, but it was given {}.",
                self.family.name(),
                takes.join(" or "),
                self.link.name(),
            );
            let rest = format!(
                "Set link to one of those, or leave it out for the family's default, {}.",
                self.family.default_link().name(),
            );
            no.refuse(match (self.family, self.link) {
                (KalmanFamily::Binomial, KalmanLink::Log) => format!(
                    "{lead} The log link's mean e^η must stay below 1, and nothing in the fit \
                     keeps it there. {rest}"
                ),
                _ => format!("{lead} {rest}"),
            });
        }

        if self.family == KalmanFamily::Tweedie {
            match self.var_power {
                Some(p) if p > 1.0 && p.is_finite() && p != 2.0 => {}
                Some(p) => no.refuse(format!(
                    "kalman: the Tweedie family's var_power must be above 1, finite and not 2, \
                     but it is {p}. Set var_power between 1 and 2 for a count of positive \
                     amounts with exact zeros, such as 1.5, or above 2; for a power of 1 or 2 \
                     use the poisson or gamma family."
                )),
                None => no.refuse(
                    "kalman: the Tweedie family needs var_power, but it is not set. Set \
                     var_power to a finite number above 1 and not 2, such as 1.5.",
                ),
            }
        } else if self.var_power.is_some() {
            no.refuse(format!(
                "kalman: var_power is the Tweedie family's power, but family is {:?}, which \
                 reads none. Leave var_power out, or set family=\"tweedie\".",
                self.family.name()
            ));
        }

        if !(self.dispersion.is_finite() && self.dispersion > 0.0) {
            no.refuse(format!(
                "kalman: dispersion must be finite and above 0, but it is {}. Set dispersion to \
                 a finite positive scale parameter, such as 1.",
                self.dispersion
            ));
        } else if self.family == KalmanFamily::Gaussian && self.dispersion != 1.0 {
            no.refuse(
                "kalman: dispersion is for the non-Gaussian families, but family is \"gaussian\". \
                 Set obs_var for a Gaussian observation variance, or leave dispersion out.",
            );
        }

        if self.filter == KalmanFilter::Linear && !self.is_gaussian_identity() {
            no.refuse(format!(
                "kalman: filter=\"linear\" applies only to family=\"gaussian\" with \
                 link=\"identity\", not family={:?} with link={:?}. Set filter=\"ekf\" or \
                 filter=\"ukf\".",
                self.family.name(),
                self.link.name()
            ));
        }

        if self.filter != KalmanFilter::Linear && self.is_gaussian_identity() {
            no.refuse(kalman_gaussian_identity_refusal("kalman", self.filter));
        }

        if !self.is_gaussian_identity() {
            if self.family == KalmanFamily::Gaussian {
                if cfg.obs_var.is_none() {
                    no.refuse(format!(
                        "kalman: family=\"gaussian\" with link={:?} needs a fixed obs_var, \
                         because the nonlinear filter reads P on an absolute scale. Set obs_var \
                         to a finite positive variance.",
                        self.link.name()
                    ));
                }
            } else if cfg.obs_var.is_some() {
                no.refuse(format!(
                    "kalman: obs_var cannot be set with family={:?}: the observation variance is \
                     the family's variance scaled by dispersion. Leave obs_var out and set \
                     dispersion instead.",
                    self.family.name()
                ));
            }

            if cfg.q.is_none() || !cfg.half_life.is_empty() {
                no.refuse(
                    "kalman: a nonlinear observation family needs an explicit q and cannot use \
                     coef_half_life: coef_half_life's gain matching assumes a constant Gaussian \
                     information per row. Give q (one finite variance per coefficient) and leave \
                     out coef_half_life.",
                );
            }

            if !self.link.defined_at_zero() && !cfg.fit_intercept {
                no.refuse(format!(
                    "kalman: the {} link gives a mean only where η > 0, and without an intercept \
                     every coefficient starts at 0. Set fit_intercept=True, or use the log link.",
                    self.link.name()
                ));
            }

            if cfg.share_p {
                no.refuse(
                    "kalman: share_p cannot be used with a nonlinear observation: each target's \
                     Jacobian and observation variance depend on its own coefficients, so targets \
                     cannot share one covariance. Leave share_p=False.",
                );
            }

            if !cfg.horizons.is_empty() {
                no.refuse(
                    "kalman: forecast_spans is only supported for family=\"gaussian\" with \
                     link=\"identity\", whose mean and integral are linear in the coefficients. \
                     Leave out forecast_spans.",
                );
            }
        }

        if !self.is_linear() || !self.is_gaussian_identity() {
            let reason = if !self.is_linear() {
                format!("not filter={:?}", self.filter.name())
            } else {
                format!(
                    "not family={:?} with link={:?}",
                    self.family.name(),
                    self.link.name()
                )
            };
            if cfg.emit_loglik {
                no.refuse(format!(
                    "kalman: emit_loglik applies only to filter=\"linear\" (with \
                     family=\"gaussian\" and link=\"identity\"), {reason}: the Gaussian \
                     innovation log-likelihood assumes a linear Gaussian observation. Leave \
                     emit_loglik=False, or set filter=\"linear\"."
                ));
            }
            if cfg.emit_mahal {
                no.refuse(format!(
                    "kalman: emit_mahal applies only to filter=\"linear\" (with \
                     family=\"gaussian\" and link=\"identity\"), {reason}: the Gaussian \
                     innovation Mahalanobis distance assumes a linear Gaussian observation. Leave \
                     emit_mahal=False, or set filter=\"linear\"."
                ));
            }
        }

        if !(self.ukf_alpha.is_finite() && self.ukf_alpha > 0.0) {
            no.refuse(format!(
                "kalman: ukf_alpha must be finite and above 0, but it is {}. Set ukf_alpha to a \
                 finite positive sigma-point spread, such as the default 1.",
                self.ukf_alpha
            ));
        }
        if !self.ukf_beta.is_finite() {
            no.refuse(format!(
                "kalman: ukf_beta must be finite, but it is {}. Set ukf_beta to a finite number, \
                 such as the default 2.",
                self.ukf_beta
            ));
        }
        if !self.ukf_kappa.is_finite() {
            no.refuse(format!(
                "kalman: ukf_kappa must be finite, but it is {}. Set ukf_kappa to a finite \
                 number, such as the default 0.",
                self.ukf_kappa
            ));
        } else if self.filter == KalmanFilter::Ukf && self.ukf_rule == UkfRule::Merwe {
            let k_int = cfg.checked_k_total().unwrap_or(usize::MAX);
            let k = k_int as f64;
            let c = self.ukf_alpha * self.ukf_alpha * (k + self.ukf_kappa);
            if !(k + self.ukf_kappa > 0.0 && c > 0.0 && c.is_finite()) {
                no.refuse(format!(
                    "kalman: the Merwe sigma-point scale must be finite and above 0, but with \
                     k = {}, ukf_alpha = {} and ukf_kappa = {} it is {c}. Raise ukf_kappa above \
                     -{} or adjust ukf_alpha.",
                    k_int, self.ukf_alpha, self.ukf_kappa, k_int
                ));
            }
        }
    }
}

/// The refusal of `filter="ekf"` or `"ukf"` with `family="gaussian"` and
/// `link="identity"`, for `who` (the model, or a spec): the observation is
/// linear, so the linear filter is exact, the extended step's Jacobian is
/// the observation itself and the unscented step's sigma points recover the
/// same mean and variance (review 584, M1-9). Both layers say it in these
/// words.
pub fn kalman_gaussian_identity_refusal(who: &str, flt: KalmanFilter) -> String {
    format!(
        "{who}: filter={:?} with family=\"gaussian\" and link=\"identity\" is the linear Kalman \
         filter: the observation is linear in the coefficients, so the exact filter needs no \
         linearization. Set filter=\"linear\", or leave filter out.",
        flt.name()
    )
}

/// Helper to serialize `Vec<f64>` through [`crate::humanfloat::vec_f64_or_tag`].
struct VecF64OrTag<'a>(&'a [f64]);

impl Serialize for VecF64OrTag<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        crate::humanfloat::vec_f64_or_tag::serialize(self.0, s)
    }
}

/// Custom [`Serialize`] for [`KalmanCfg`]: skips trailing optional fields
/// (`noise_units`, `forecast_spans`, `obs`, `coef_prior`, `emit_loglik`,
/// `emit_mahal`, `calibrated_noise`) when at their defaults so every existing `kalman` state file
/// keeps its exact bytes, while always writing every earlier optional field
/// whenever a later one is written: the layout saved states hold
/// ([`Kalman`]'s `Serialize` says why the rule is kept).
impl Serialize for KalmanCfg {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let has_calibrated = self.calibrated_noise;
        let has_mahal = self.emit_mahal || has_calibrated;
        let has_loglik = self.emit_loglik || has_mahal;
        let has_coef_prior = self.coef_prior.is_some() || has_loglik;
        let has_obs = !self.obs.is_default() || has_coef_prior;
        let has_horizons = !self.horizons.is_empty() || has_obs;
        let has_noise_units = self.noise_units || has_horizons;
        let n = 13
            + usize::from(has_noise_units)
            + usize::from(has_horizons)
            + usize::from(has_obs)
            + usize::from(has_coef_prior)
            + usize::from(has_loglik)
            + usize::from(has_mahal)
            + usize::from(has_calibrated);
        let mut st = s.serialize_struct("KalmanCfg", n)?;
        st.serialize_field("n_features", &self.n_features)?;
        st.serialize_field("n_targets", &self.n_targets)?;
        st.serialize_field("fit_intercept", &self.fit_intercept)?;
        st.serialize_field("decay", &self.decay)?;
        st.serialize_field("half_life", &VecF64OrTag(&self.half_life))?;
        st.serialize_field("q", &self.q)?;
        st.serialize_field("obs_var", &self.obs_var)?;
        st.serialize_field("p0", &self.p0)?;
        st.serialize_field("share_p", &self.share_p)?;
        st.serialize_field("min_weight", &self.min_weight)?;
        st.serialize_field("revert_half_life", &VecF64OrTag(&self.revert_half_life))?;
        st.serialize_field("standardize", &self.standardize)?;
        st.serialize_field("min_weight_holds_learning", &self.min_weight_holds_learning)?;
        if has_noise_units {
            st.serialize_field("noise_units", &self.noise_units)?;
        } else {
            st.skip_field("noise_units")?;
        }
        if has_horizons {
            st.serialize_field("forecast_spans", &self.horizons)?;
        } else {
            st.skip_field("forecast_spans")?;
        }
        if has_obs {
            st.serialize_field("obs", &self.obs)?;
        } else {
            st.skip_field("obs")?;
        }
        if has_coef_prior {
            st.serialize_field("coef_prior", &self.coef_prior)?;
        } else {
            st.skip_field("coef_prior")?;
        }
        if has_loglik {
            st.serialize_field("emit_loglik", &self.emit_loglik)?;
        } else {
            st.skip_field("emit_loglik")?;
        }
        if has_mahal {
            st.serialize_field("emit_mahal", &self.emit_mahal)?;
        } else {
            st.skip_field("emit_mahal")?;
        }
        if has_calibrated {
            st.serialize_field("calibrated_noise", &self.calibrated_noise)?;
        } else {
            st.skip_field("calibrated_noise")?;
        }
        st.end()
    }
}

/// Preallocated scratch buffers for UKF sigma points (split from `p_prior`
/// so `eval_ukf` can borrow `&work.p_prior` and `&mut work.ukf` simultaneously).
#[derive(Debug, Clone, Default)]
struct UkfScratch {
    chol: Vec<f64>,
    idx: Vec<usize>,
    mu_p: Vec<f64>,
    mu_m: Vec<f64>,
    cross: Vec<f64>,
}

/// Preallocated scratch buffers for EKF/UKF steps (never serialized).
#[derive(Debug, Clone, Default)]
pub(super) struct NonlinearWork {
    p_prior: Vec<f64>,
    ukf: UkfScratch,
    y_ok: Vec<Option<f64>>,
}

impl PartialEq for NonlinearWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl NonlinearWork {
    fn ensure(&mut self, k: usize, m: usize) {
        if self.p_prior.len() != k * k {
            self.p_prior.resize(k * k, 0.0);
            self.ukf.chol.resize(k * k, 0.0);
            self.ukf.idx.reserve(k);
            self.ukf.mu_p.resize(k, 0.0);
            self.ukf.mu_m.resize(k, 0.0);
            self.ukf.cross.resize(k, 0.0);
        }
        if self.y_ok.len() != m {
            self.y_ok.resize(m, None);
        }
    }
}

/// Result of evaluating one UKF quadrature on `(eta0, P⁻, z)`.
struct UkfEval {
    /// Predicted mean `ζ̄` (or EKF's `μ̃` on fallback).
    pred: f64,
    /// Centre mean `μ_0 = g⁻¹(η̃_0)`.
    mu0: f64,
    /// `true` if Cholesky failed or a sigma point left `η > 0` under
    /// inverse/power: the row takes the iterated step on the same state
    /// (`Kalman::iterated_step`).
    fallback_ekf: bool,
    /// Scalar-index values (used when `rule == ScalarIndex` and `!fallback_ekf`).
    sc_delta: f64,
    sc_mu_p: f64,
    sc_mu_m: f64,
    /// Active dimension `n` for Merwe (points stored in `work.chol`, `work.idx`,
    /// `work.mu_p`, `work.mu_m`).
    merwe_n: usize,
    /// Merwe's variance term `v` of the noise `R = φ v / w`: the expected
    /// `Σ Wᵐᵢ V(μᵢ)`, or the plug-in `V(μ₀)`; 0 for the other rule.
    merwe_v: f64,
}

/// Lower-triangular Cholesky `A = L Lᵀ` in place on the lower triangle of `a`
/// (`n x n` row-major). Returns `false` if any pivot is not finite and `> 0`.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for l in 0..j {
            d -= a[j * n + l] * a[j * n + l];
        }
        if !(d > 0.0 && d.is_finite()) {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for l in 0..j {
                s -= a[i * n + l] * a[j * n + l];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}

/// Symmetric rank-1 downdate `P <- P - s K K'`, mirroring the upper triangle
/// to the lower triangle so `P` stays bit-symmetric across every update.
fn take_rank1_sym(p: &mut [f64], gain: &[f64], s: f64) {
    let k = gain.len();
    for i in 0..k {
        let sgi = s * gain[i];
        for j in i..k {
            let v = p[i * k + j] - sgi * gain[j];
            p[i * k + j] = v;
            if j != i {
                p[j * k + i] = v;
            }
        }
    }
}

/// Portable gap noise `g_i(d)²` using `libm::expm1`.
/// Portable Ornstein-Uhlenbeck variance factor for slot `i` over clock step `d`
/// using `libm::expm1` only: `d` for a random walk (`revert_half_life = inf`)
/// and `(1 - phi^(2 d)) / (1 - phi^2)` with `phi = 2^(-1 / r)` for a reverting
/// slot (`revert_half_life = r`).
pub(super) fn ou_factor_portable(cfg: &KalmanCfg, i: usize, d: f64) -> f64 {
    if d == 0.0 {
        return 0.0;
    }
    let r = cfg.revert_of(i);
    if r.is_infinite() {
        return d;
    }
    let a = 2.0 * std::f64::consts::LN_2 / r;
    if a <= 1e-15 && a * d <= 1e-15 {
        return d;
    }
    let denom = -libm::expm1(-a);
    if denom == 0.0 {
        return d;
    }
    let num = -libm::expm1(-a * d);
    num / denom
}

/// Portable transition factor `2^(-d / r_i)` using `Decay::portable_factor`.
fn phi_portable(cfg: &KalmanCfg, i: usize, d_clock: f64) -> f64 {
    Decay::Halflife(cfg.revert_of(i)).portable_factor(d_clock)
}

/// Fast random-walk (`!cfg.reverts()`) process noise addition `Q * d` in
/// anchor coordinates directly on dense `k x k` matrix `p`, reading `p[diag]
/// != 0.0` inline without a `sized_before` copy or `ou_factor_portable` calls.
#[allow(clippy::too_many_arguments)]
fn add_noise_rw_to(
    cfg: &KalmanCfg,
    q: &[f64],
    d: f64,
    open: bool,
    map_a: &[f64],
    map_c: &[f64],
    p: &mut [f64],
) {
    let k = cfg.k_total();
    let off = usize::from(cfg.fit_intercept);
    if !cfg.standardize {
        let start = if open { off } else { 0 };
        let mut diag = start * (k + 1);
        for &qi in &q[start..k] {
            let qd = qi * d;
            if qd != 0.0 && p[diag] != 0.0 {
                p[diag] += qd;
            }
            diag += k + 1;
        }
        return;
    }
    if off == 1 && !open {
        let qd0 = q[0] * d;
        if qd0 != 0.0 && p[0] != 0.0 {
            p[0] += qd0;
        }
        let mut corner = 0.0;
        let mut diag = k + 1;
        for i in 1..k {
            let qd = q[i] * d;
            if qd != 0.0 && p[diag] != 0.0 {
                let a = map_a[i];
                let v = map_c[i] / a;
                corner += v * v * qd;
                let o = -v * qd / a;
                p[i] += o;
                p[i * k] += o;
                p[diag] += qd / (a * a);
            }
            diag += k + 1;
        }
        if corner != 0.0 {
            p[0] += corner;
        }
    } else {
        let mut diag = off * (k + 1);
        for i in off..k {
            let qd = q[i] * d;
            if qd != 0.0 && p[diag] != 0.0 {
                let a = map_a[i];
                p[diag] += qd / (a * a);
            }
            diag += k + 1;
        }
    }
}

/// Add process noise `Q * ou_factor(r_i, d)` in anchor coordinates to a dense
/// `k x k` matrix `p`, respecting `open` (unstarted level) and `sized_before`
/// (slots sized before `transition` ran).
#[allow(clippy::too_many_arguments)]
pub(super) fn add_noise_to(
    cfg: &KalmanCfg,
    q: &[f64],
    d: f64,
    open: bool,
    sized_before: &[bool],
    map_a: &[f64],
    map_c: &[f64],
    p: &mut [f64],
) {
    if d == 0.0 {
        return;
    }
    let k = cfg.k_total();
    let off = usize::from(cfg.fit_intercept);
    let single_revert = cfg.revert_half_life.len() == 1;
    let shared_gap = if single_revert {
        ou_factor_portable(cfg, 0, d)
    } else {
        0.0
    };
    let mut corner = 0.0;
    for (i, &qi) in q.iter().enumerate().take(k) {
        let gap = if single_revert {
            shared_gap
        } else {
            ou_factor_portable(cfg, i, d)
        };
        let qd = qi * gap;
        if qd == 0.0 || !sized_before[i] {
            continue;
        }
        if !cfg.standardize {
            if !(open && i < off) {
                p[i * k + i] += qd;
            }
            continue;
        }
        if i < off {
            if !open {
                p[i * k + i] += qd;
            }
            continue;
        }
        let a = map_a[i];
        if off == 1 && !open {
            let v = map_c[i] / a;
            corner += v * v * qd;
            let o = -v * qd / a;
            p[i] += o;
            p[i * k] += o;
        }
        p[i * k + i] += qd / (a * a);
    }
    if corner != 0.0 {
        p[0] += corner;
    }
}

/// Evaluate UKF quadrature (`ScalarIndex` or `Merwe`) at `(eta0, p_prior, zs)`.
/// Returns `None` if `obs.mean_libm(eta0)` is undefined (`η_0 ≤ 0` under
/// inverse/power links, or non-finite).
fn eval_ukf(
    obs: &KalmanObs,
    eta0: f64,
    p_prior: &[f64],
    zs: &[f64],
    pz: &mut [f64],
    work: &mut UkfScratch,
) -> Option<UkfEval> {
    let (_, mu0) = obs.mean_libm(eta0)?;
    let k = zs.len();
    match obs.ukf_rule {
        UkfRule::ScalarIndex => {
            matvec(p_prior, zs, pz);
            let zpz: f64 = zs.iter().zip(pz.iter()).map(|(z, p)| z * p).sum();
            let s2 = crate::solve::clamp_rounding(zpz);
            if !(s2 >= 0.0 && s2.is_finite()) {
                return Some(UkfEval {
                    pred: a_number_or_none(mu0),
                    mu0,
                    fallback_ekf: true,
                    sc_delta: 0.0,
                    sc_mu_p: mu0,
                    sc_mu_m: mu0,
                    merwe_n: 0,
                    merwe_v: 0.0,
                });
            }
            if s2 == 0.0 {
                return Some(UkfEval {
                    pred: a_number_or_none(mu0),
                    mu0,
                    fallback_ekf: false,
                    sc_delta: 0.0,
                    sc_mu_p: mu0,
                    sc_mu_m: mu0,
                    merwe_n: 0,
                    merwe_v: 0.0,
                });
            }
            let delta = SQRT_3 * s2.sqrt();
            let (Some((_, mu_p)), Some((_, mu_m))) =
                (obs.mean_libm(eta0 + delta), obs.mean_libm(eta0 - delta))
            else {
                return Some(UkfEval {
                    pred: a_number_or_none(mu0),
                    mu0,
                    fallback_ekf: true,
                    sc_delta: 0.0,
                    sc_mu_p: mu0,
                    sc_mu_m: mu0,
                    merwe_n: 0,
                    merwe_v: 0.0,
                });
            };
            let zbar = (2.0 / 3.0) * mu0 + (1.0 / 6.0) * (mu_p + mu_m);
            Some(UkfEval {
                pred: a_number_or_none(zbar),
                mu0,
                fallback_ekf: false,
                sc_delta: delta,
                sc_mu_p: mu_p,
                sc_mu_m: mu_m,
                merwe_n: 0,
                merwe_v: 0.0,
            })
        }
        UkfRule::Merwe => {
            work.idx.clear();
            for i in 0..k {
                if p_prior[i * k + i] > 0.0 {
                    work.idx.push(i);
                }
            }
            let n = work.idx.len();
            if n == 0 {
                return Some(UkfEval {
                    pred: a_number_or_none(mu0),
                    mu0,
                    fallback_ekf: false,
                    sc_delta: 0.0,
                    sc_mu_p: mu0,
                    sc_mu_m: mu0,
                    merwe_n: 0,
                    merwe_v: 0.0,
                });
            }
            let kf = k as f64;
            let c = obs.ukf_alpha * obs.ukf_alpha * (kf + obs.ukf_kappa);
            let lam_u = c - kf;
            work.chol.truncate(n * n);
            if work.chol.len() < n * n {
                work.chol.resize(n * n, 0.0);
            }
            for r in 0..n {
                let ir = work.idx[r];
                for col in 0..=r {
                    let ic = work.idx[col];
                    work.chol[r * n + col] = c * p_prior[ir * k + ic];
                }
            }
            if !cholesky(&mut work.chol, n) {
                return Some(UkfEval {
                    pred: a_number_or_none(mu0),
                    mu0,
                    fallback_ekf: true,
                    sc_delta: 0.0,
                    sc_mu_p: mu0,
                    sc_mu_m: mu0,
                    merwe_n: 0,
                    merwe_v: 0.0,
                });
            }
            for col in 0..n {
                let mut d_col = 0.0;
                for r in col..n {
                    d_col += zs[work.idx[r]] * work.chol[r * n + col];
                }
                let (Some((_, mp)), Some((_, mm))) =
                    (obs.mean_libm(eta0 + d_col), obs.mean_libm(eta0 - d_col))
                else {
                    return Some(UkfEval {
                        pred: a_number_or_none(mu0),
                        mu0,
                        fallback_ekf: true,
                        sc_delta: 0.0,
                        sc_mu_p: mu0,
                        sc_mu_m: mu0,
                        merwe_n: 0,
                        merwe_v: 0.0,
                    });
                };
                work.mu_p[col] = mp;
                work.mu_m[col] = mm;
            }
            let wi = 0.5 / c;
            let wm0_eff = lam_u / c + 2.0 * (k - n) as f64 * wi;
            let mut sum_pairs = 0.0;
            for col in 0..n {
                sum_pairs += work.mu_p[col] + work.mu_m[col];
            }
            let zbar = wm0_eff * mu0 + wi * sum_pairs;
            let v = match obs.ukf_noise {
                UkfNoise::Plugin => obs.variance_libm(mu0),
                UkfNoise::Expected => {
                    let mut sv = 0.0;
                    for col in 0..n {
                        sv += obs.variance_libm(work.mu_p[col]) + obs.variance_libm(work.mu_m[col]);
                    }
                    wm0_eff * obs.variance_libm(mu0) + wi * sv
                }
            };
            // Below `α = 1` the centre's mean weight `1 − k/c` is negative,
            // and the quadrature can give a mean outside the link's range
            // (a probability of −17 at `α = 0.1`) or a negative variance:
            // no distribution has either, so the row reads the extended
            // filter's, as where a sigma point leaves the link's domain.
            // Every weight is at least 0 at `α ≥ 1`, `κ ≥ 0`, where
            // neither can happen.
            if (zbar.is_finite() && !obs.holds_mean(zbar)) || v < 0.0 {
                return Some(UkfEval {
                    pred: a_number_or_none(mu0),
                    mu0,
                    fallback_ekf: true,
                    sc_delta: 0.0,
                    sc_mu_p: mu0,
                    sc_mu_m: mu0,
                    merwe_n: 0,
                    merwe_v: 0.0,
                });
            }
            Some(UkfEval {
                pred: a_number_or_none(zbar),
                mu0,
                fallback_ekf: false,
                sc_delta: 0.0,
                sc_mu_p: 0.0,
                sc_mu_m: 0.0,
                merwe_n: n,
                merwe_v: v,
            })
        }
    }
}

/// Why [`ukf_gain`] gives no gain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoGain {
    /// The innovation variance or the gain is not a positive number.
    Undefined,
    /// Merwe's update would leave a posterior that is not positive definite:
    /// `c Σ δᵢ² ≥ s` (the module doc, "The unscented step's weights").
    Indefinite,
}

/// Compute UKF innovation variance `S_z + R_eff` and gain `K` into `gain`,
/// given a completed [`UkfEval`]. Returns `Ok((s_inn, r_eff, zbar))` if the
/// update is well-defined and finite, and why not otherwise.
#[allow(clippy::too_many_arguments)]
fn ukf_gain(
    obs: &KalmanObs,
    ev: &UkfEval,
    r_scale: f64,
    weight: f64,
    pz: &[f64],
    work: &mut UkfScratch,
    gain: &mut [f64],
) -> Result<(f64, f64, f64), NoGain> {
    let k = gain.len();
    let zbar = ev.pred;
    if !zbar.is_finite() {
        return Err(NoGain::Undefined);
    }
    match obs.ukf_rule {
        UkfRule::ScalarIndex => {
            let (w0, w1) = (2.0 / 3.0, 1.0 / 6.0);
            let v_term = match obs.ukf_noise {
                UkfNoise::Plugin => obs.variance_libm(ev.mu0),
                UkfNoise::Expected => {
                    w0 * obs.variance_libm(ev.mu0)
                        + w1 * (obs.variance_libm(ev.sc_mu_p) + obs.variance_libm(ev.sc_mu_m))
                }
            };
            let r_eff = (r_scale * v_term) / weight;
            let (d0, dp, dm) = (ev.mu0 - zbar, ev.sc_mu_p - zbar, ev.sc_mu_m - zbar);
            let s_inn = w0 * d0 * d0 + w1 * (dp * dp + dm * dm) + r_eff;
            let slope = if ev.sc_delta > 0.0 {
                (ev.sc_mu_p - ev.sc_mu_m) / (2.0 * ev.sc_delta)
            } else {
                0.0
            };
            if !(r_eff > 0.0
                && r_eff.is_finite()
                && s_inn > 0.0
                && s_inn.is_finite()
                && slope.is_finite())
            {
                return Err(NoGain::Undefined);
            }
            let scale = slope / s_inn;
            for i in 0..k {
                gain[i] = scale * pz[i];
            }
            gain.iter()
                .all(|g| g.is_finite())
                .then_some((s_inn, r_eff, zbar))
                .ok_or(NoGain::Undefined)
        }
        UkfRule::Merwe => {
            let n = ev.merwe_n;
            let kf = k as f64;
            let c = obs.ukf_alpha * obs.ukf_alpha * (kf + obs.ukf_kappa);
            let lam_u = c - kf;
            let wi = 0.5 / c;
            let wm0 = lam_u / c;
            let wc0 = wm0 + (1.0 - obs.ukf_alpha * obs.ukf_alpha + obs.ukf_beta);
            let wc0_eff = wc0 + 2.0 * (k - n) as f64 * wi;
            let r_eff = (r_scale * ev.merwe_v) / weight;
            let d0 = ev.mu0 - zbar;
            let mut sz_pairs = 0.0;
            for col in 0..n {
                let dp = work.mu_p[col] - zbar;
                let dm = work.mu_m[col] - zbar;
                sz_pairs += dp * dp + dm * dm;
            }
            let s_inn = wc0_eff * d0 * d0 + wi * sz_pairs + r_eff;
            if !(r_eff > 0.0 && r_eff.is_finite() && s_inn > 0.0 && s_inn.is_finite()) {
                return Err(NoGain::Undefined);
            }
            work.cross[..k].fill(0.0);
            let mut wdiff_sq = 0.0;
            for col in 0..n {
                let wdiff = wi * (work.mu_p[col] - work.mu_m[col]);
                wdiff_sq += wdiff * wdiff;
                for r in col..n {
                    work.cross[work.idx[r]] += wdiff * work.chol[r * n + col];
                }
            }
            // With `C = √c L δ` and `P⁻ = L Lᵀ`, `P⁺ = P⁻ − C Cᵀ / s =
            // L (I − c δ δᵀ / s) Lᵀ`, positive definite exactly when `c δᵀδ
            // < s`. A negative centre weight (`κ < 0` or `β < 0`) can break
            // it; `κ ≥ 0`, `β ≥ 0` cannot, since `s_z − c δᵀδ = (β − α²) d₀² +
            // Σ aᵢ² / c ≥ β d₀²` (`d₀ = μ₀ − ζ̄`, `aᵢ` the pair's mean less
            // `μ₀`, by Cauchy-Schwarz on `ζ̄ − μ₀ = Σ aᵢ / c`).
            if (c * wdiff_sq).partial_cmp(&s_inn) != Some(std::cmp::Ordering::Less) {
                return Err(NoGain::Indefinite);
            }
            for (g, &cr) in gain.iter_mut().zip(&work.cross[..k]) {
                *g = cr / s_inn;
            }
            gain.iter()
                .all(|g| g.is_finite())
                .then_some((s_inn, r_eff, zbar))
                .ok_or(NoGain::Undefined)
        }
    }
}

/// The Newton steps [`RowPosterior::mode`] takes on one row before it brackets
/// the mode instead: never reached where they converge quadratically, but
/// where the row's curvature is not positive the steps are Fisher scoring's,
/// which can close on the mode too slowly to reach it (a Tweedie target of
/// power 2.5 under the log link, far below its mean).
const MAX_NEWTON_STEPS: usize = 100;

/// The square of a thousandth: a Newton decrement is the step it stands for,
/// squared, in the posterior's own standard deviations, and one of at most a
/// thousandth of them is lost in the coefficients' uncertainty. A row whose
/// objective has no digits to show such a step keeps the index it has.
const COSMETIC: f64 = 1e-6;

/// One row's posterior in its index: the prior `N(η, v)` and the target `y`
/// at `weight` and scale `φ` ([`Kalman::iterated_step`]).
pub(super) struct RowPosterior<'a> {
    pub(super) obs: &'a KalmanObs,
    pub(super) eta: f64,
    pub(super) v: f64,
    pub(super) y: f64,
    pub(super) weight: f64,
    pub(super) phi: f64,
}

#[cfg(test)]
thread_local! {
    /// The rows whose mode was bracketed ([`RowPosterior::bracketed`]).
    pub(super) static BRACKETS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where a row's posterior has its mode, the minimum of `f` downhill of the
/// prior: `δ` from the prior's index and the mean there.
struct RowMode {
    delta: f64,
    mu: f64,
    /// Whether the likelihood is flat on the mode's far side: at the link's
    /// clip or past it, where the row says nothing of how far past.
    flat: bool,
}

impl RowPosterior<'_> {
    /// `(μ, f(δ))`, `None` where the link has no mean or `f` is no number.
    #[inline(always)]
    fn at(&self, d: f64) -> Option<(f64, f64)> {
        let (_, mu) = self.obs.mean_libm(self.eta + d)?;
        let f = d * d / (2.0 * self.v)
            + self.weight * self.obs.deviance_libm(self.y, mu) / (2.0 * self.phi);
        f.is_finite().then_some((mu, f))
    }

    /// `f'(δ)` inside the clip, `μ` the mean there.
    #[inline]
    fn slope(&self, d: f64, mu: f64) -> f64 {
        let (m, var) = (self.obs.inv_link_deriv_libm(mu), self.obs.variance_libm(mu));
        d / self.v - self.weight * (self.y - mu) * m / (self.phi * var)
    }

    /// The posterior's mode ([`Kalman::iterated_step`]'s docs), `None` where
    /// the row gives none.
    #[inline(always)]
    fn mode(&self, cached_mu0: Option<f64>) -> Option<RowMode> {
        let &Self {
            obs,
            eta,
            v,
            y,
            weight,
            phi,
        } = self;
        let (lo, hi) = obs.clip();
        let past = eta < lo || eta > hi;
        // The side of the clip `η + δ` stands on, 0 inside it.
        let side = |e: f64| {
            if lo < e && e < hi {
                0.0
            } else if e >= hi {
                1.0
            } else {
                -1.0
            }
        };
        let mut edge = side(eta);
        let mu0_opt = cached_mu0.or_else(|| obs.mean_libm(eta).map(|(_, mu)| mu));
        let (mut delta, mut mu, mut f) = match mu0_opt {
            Some(mu0) => {
                // `d = 0.0`: `eta + 0.0 == eta`, reusing `mu0` avoids redundant
                // `mean_libm` (`libm::exp`) evaluations on every row.
                let f0 = 0.0 / (2.0 * v) + weight * obs.deviance_libm(y, mu0) / (2.0 * phi);
                if !f0.is_finite() {
                    return None;
                }
                (0.0, mu0, f0)
            }
            None => {
                let start = obs.start_mean(y, weight).and_then(|mu| obs.link_libm(mu))?;
                let d0 = start - eta;
                let (mu0, f0) = self.at(d0)?;
                (d0, mu0, f0)
            }
        };
        // From past the clip the search starts at the bound, and what it
        // finds inside must beat the flat side's least, the prior's index.
        let (stay, mu_stay) = (f, mu);
        if past {
            delta = eta.clamp(lo, hi) - eta;
            (mu, f) = self.at(delta)?;
        }
        // The rounding `f` is read at: a decrease below it is no decrease
        // the doubles can show, and a step at the index's rounding no step.
        let floor = |f: f64| 4.0 * f64::EPSILON * (1.0 + f.abs());
        let mut flat = false;
        let mut settled = false;
        for _ in 0..MAX_NEWTON_STEPS {
            let m = obs.inv_link_deriv_libm(mu);
            let var = obs.variance_libm(mu);
            let grad = delta / v - weight * (y - mu) * m / (phi * var);
            // At the clip, `f` still falling outward and rising past it.
            if grad * edge < 0.0 {
                (flat, settled) = (true, true);
                break;
            }
            // Newton's step where the row's curvature is positive, the
            // posterior's own (quadratic convergence on any link); Fisher
            // scoring's where it is not, away from the mode on a link that
            // is not canonical, which still descends.
            let fisher = 1.0 / v + weight * m * m / (phi * var);
            let newton = 1.0 / v + obs.curvature_at(y, mu, m, var, weight, phi);
            let fisher = if newton > 0.0 && newton.is_finite() {
                newton
            } else {
                fisher
            };
            let decrement = grad * grad / fisher;
            let step = -grad / fisher;
            // The step alone: the slope's square may pass the doubles where
            // the step is one, and then no decrease is enough and the mode is
            // bracketed below.
            if !step.is_finite() || step.abs() <= f64::EPSILON * (1.0 + (eta + delta).abs()) {
                settled = true;
                break;
            }
            // Backtracking from the whole step: sufficient decrease, or,
            // where the decrement is below `f`'s rounding, the whole step
            // inside the domain, `f` no longer able to judge it (a unit
            // deviance's terms cancel to a few ulps of their size, past `f`'s
            // own rounding). Fisher scoring is Newton's
            // method only on a canonical link and converges linearly on
            // another, so `δ` is settled by its step reaching the rounding
            // floor, not by `f`'s: a decrement at `f`'s rounding leaves `δ`
            // about `√u` off. A step past the clip is held to it.
            let near = decrement <= floor(f);
            let mut t = 1.0;
            let mut moved = false;
            let mut held = false;
            while t * step.abs() > f64::EPSILON * (1.0 + (eta + delta).abs()) {
                let mut cand = delta + t * step;
                let mut t_cand = t;
                let mut to = 0.0;
                if !(lo < eta + cand && eta + cand < hi) {
                    // Held to the clip, and tried there once.
                    if held {
                        t *= 0.5;
                        continue;
                    }
                    held = true;
                    to = step.signum();
                    cand = (eta + cand).clamp(lo, hi) - eta;
                    t_cand = (cand - delta) / step;
                }
                if let Some((muc, fc)) = self.at(cand)
                    && (fc <= f - 1e-4 * t_cand * decrement || near)
                {
                    (delta, mu, f, edge) = (cand, muc, fc, to);
                    moved = true;
                    break;
                }
                if near {
                    break;
                }
                t *= 0.5;
            }
            if !moved {
                // No step lowers `f`: at the mode, or where `f`'s own digits
                // are fewer than the step needs (a binomial's `ln(1 − μ)`
                // near `μ = 1`), which the slope settles where the step left
                // to take is one the posterior can tell.
                settled = near || decrement <= COSMETIC;
                break;
            }
        }
        if !settled {
            (delta, mu, flat) = self.bracketed(delta, mu)?;
            if past {
                f = self.at(delta)?.1;
            }
        }
        if past && f >= stay {
            return Some(RowMode {
                delta: 0.0,
                mu: mu_stay,
                flat: true,
            });
        }
        Some(RowMode { delta, mu, flat })
    }

    /// The minimum of `f` downhill of `δ`, whose mean is `μ`, by bracketing
    /// and bisecting the sign change of `f'`, which its prior's term makes
    /// sure of: `(δ, μ, flat)`. `f` can fall all the way to the clip, whose
    /// far side is flat, or, on a link with a domain of its own, so near the
    /// domain's edge that the index cannot show the sign change: the last
    /// index inside is the mode then, to the index's rounding, with the
    /// row's own curvature.
    pub(super) fn bracketed(&self, delta: f64, mu: f64) -> Option<(f64, f64, bool)> {
        #[cfg(test)]
        BRACKETS.with(|c| c.set(c.get() + 1));
        let (lo, hi) = self.obs.clip();
        let eta = self.eta;
        let slope = |d: f64| -> Option<(f64, f64)> {
            let (_, mu) = self.obs.mean_libm(eta + d)?;
            let g = self.slope(d, mu);
            (!g.is_nan()).then_some((mu, g))
        };
        let down = -self.slope(delta, mu).signum();
        let (mut near, mut mu_near) = (delta, mu);
        let mut width = f64::EPSILON.sqrt() * (1.0 + (eta + delta).abs());
        let mut far;
        loop {
            let to = (eta + near + down * width).clamp(lo, hi);
            far = to - eta;
            if !self.obs.link.defined_at_zero() && eta + far <= 0.0 {
                // Halfway to the edge of the link's domain.
                far = 0.5 * (eta + near) - eta;
            }
            let Some((mu_far, g)) = slope(far) else {
                return Some((near, mu_near, false));
            };
            if g * down >= 0.0 {
                break;
            }
            if to == lo || to == hi {
                return Some((far, mu_far, true));
            }
            if far == near {
                return Some((near, mu_near, false));
            }
            (near, mu_near) = (far, mu_far);
            width *= 2.0;
        }
        loop {
            let mid = near + 0.5 * (far - near);
            if mid == near || mid == far {
                break;
            }
            if slope(mid)?.1 * down < 0.0 {
                near = mid;
            } else {
                far = mid;
            }
        }
        Some((near, slope(near)?.0, false))
    }
}

impl Kalman {
    /// Whether target `j`'s intercept is open, waiting for the observation
    /// that starts its level ([`Self::level_start`]): a nonlinear filter
    /// with an intercept whose variance is 0.
    pub(super) fn level_open(&self, j: usize) -> bool {
        !self.cfg.obs.is_gaussian_identity() && self.cfg.fit_intercept && !self.sized::<false>(j, 0)
    }

    /// The level's start on target `j`'s first observation `y` (the module
    /// doc, "The start"): the analogue through the link of the linear
    /// filter's diffuse intercept, the Laplace posterior of a flat prior on
    /// the intercept given the one observation. The index is set to `g(μ₀)`,
    /// `μ₀` the mean the observation puts the level at
    /// ([`KalmanObs::start_mean`]), at the slopes' prior, `b_0 += g(μ₀) −
    /// η̃`, and the intercept takes the variance of that reading, `R / m²`
    /// with `R = φ V(μ₀) / w` and `m = dμ/dη` at `μ₀`, beside the slopes'
    /// `z' P z`: the diffuse step's `P_00 = z' P z + R / m²`, `P_0i = −(P
    /// z)_i`. A start the observation does not give leaves it open, and so
    /// does an observation past every mean the link gives (`|g(μ₀)| > 30`
    /// under the log or logit link): the likelihood is flat past the clip,
    /// so it says the level is there or further and does not place it.
    pub(super) fn level_start(&mut self, j: usize, y: f64, weight: f64, r_scale: f64) -> bool {
        let obs = &self.cfg.obs;
        let Some(mu0) = obs.start_mean(y, weight) else {
            return false;
        };
        let (lo, hi) = obs.clip();
        let Some(eta0) = obs.link_libm(mu0).filter(|e| (lo..=hi).contains(e)) else {
            return false;
        };
        let m0 = obs.inv_link_deriv_libm(mu0);
        let r0 = r_scale * obs.variance_libm(mu0) / weight / (m0 * m0);
        let zpz = self.read_pz::<false>(j);
        let s = crate::solve::clamp_rounding(zpz) + r0;
        let shift = eta0 - self.zb[j];
        if !(s > 0.0 && s.is_finite() && shift.is_finite()) {
            return false;
        }
        self.beta[j][0] += shift;
        super::diffuse_step(&mut self.p[j], &self.pz, s);
        true
    }

    /// The unscented step on target `j` from its quadrature `ev`: `false`,
    /// with nothing moved, where the gain is not a set of numbers or the
    /// posterior's index has no mean under the link, which the iterated
    /// step then takes ([`Self::iterated_step`]).
    fn ukf_step(
        &mut self,
        j: usize,
        y: f64,
        weight: f64,
        r_scale: f64,
        ev: &UkfEval,
        work: &mut UkfScratch,
    ) -> bool {
        let obs = &self.cfg.obs;
        let Ok((s_inn, _, zbar)) =
            ukf_gain(obs, ev, r_scale, weight, &self.pz, work, &mut self.gain)
        else {
            return false;
        };
        let err = y - zbar;
        if !err.is_finite() {
            return false;
        }
        // The posterior's index, `η̃ + δ`, must have a mean, and the row's
        // own posterior along `P z` must find it no less likely than the
        // prior's (`f(δ) ≤ f(0)`, [`Self::iterated_step`]'s objective): an
        // unscented step from a wide prior on a count of 50 can land
        // `e^24` off, which the iterated step does not.
        let delta = err
            * self
                .zs
                .iter()
                .zip(&self.gain)
                .map(|(z, g)| z * g)
                .sum::<f64>();
        let eta = self.zb[j];
        // Past the clip every sigma point can read one mean, whose gain is 0
        // whatever the target, and an index there is one the row did not
        // place: the iterated step holds it to the clip.
        let (lo, hi) = obs.clip();
        if !(lo..=hi).contains(&eta) || !(lo..=hi).contains(&(eta + delta)) {
            return false;
        }
        // `P z`: the scalar-index rule's quadrature read it already, the
        // full rule's did not.
        if obs.ukf_rule == UkfRule::Merwe {
            matvec(&self.p[j], &self.zs, &mut self.pz);
        }
        let v = crate::solve::clamp_rounding(
            self.zs
                .iter()
                .zip(&self.pz)
                .map(|(z, p)| z * p)
                .sum::<f64>(),
        );
        let f_at = |d: f64| -> Option<f64> {
            let (_, mu) = obs.mean_libm(eta + d)?;
            let f = d * d / (2.0 * v) + weight * obs.deviance_libm(y, mu) / (2.0 * r_scale);
            f.is_finite().then_some(f)
        };
        match (f_at(0.0), f_at(delta)) {
            (Some(f0), Some(f1)) if f1 <= f0 => {}
            _ => return false,
        }
        for (b, g) in self.beta[j].iter_mut().zip(&self.gain) {
            *b += g * err;
        }
        take_rank1_sym(&mut self.p[j], &self.gain, s_inn);
        true
    }

    /// The iterated step on target `j` (the module doc, "The update"): the
    /// row reads `β` only through `η = z'β`, so its posterior mode lies
    /// along `P z` and solves the scalar problem
    ///
    /// ```text
    /// min_δ  f(δ) = δ² / (2 v) + w d(y, g⁻¹(η̃ + δ)) / (2 φ),   v = z' P⁻ z
    /// ```
    ///
    /// by Newton's method, `δ ← δ − f'(δ) / H(δ)` with `H = 1/v` plus the
    /// row's own curvature (`KalmanObs::observed_curvature_libm`) where that
    /// is positive, else Fisher scoring's `F = 1/v + w m² / (φ V)`, with a
    /// backtracking line search that never leaves the link's domain (the
    /// likelihood is `−∞` outside it), taking the whole step where the
    /// decrement `f'² / H` is below what `f`'s rounding resolves, and stops
    /// where the step reaches the index's rounding or no step decreases `f`
    /// in the doubles. Fisher scoring alone converges only linearly on a
    /// link that is not canonical, at `1 − H/F`: a Gamma target 2.5 times
    /// its mean under the log link took it to 0.9, and a hundred steps left
    /// the mode 4e-6 off. Its first step from `δ = 0`, Fisher's, is the
    /// extended Kalman filter's; iterated to the mode it is the iterated
    /// EKF's posterior, which the link's curvature does not move off. From an index with no
    /// mean it starts at the observation's own, `g(μ₀)` (`KalmanObs::
    /// start_mean`). Then `b ← b⁻ + (δ / v) P z` and `P ← P⁻ − s K Kᵀ` with
    /// `K = m P z / s`, `s = m² v + φ V / w`, read at the mode. `false`, with
    /// nothing moved, where the row gives no step.
    ///
    /// Under the log and logit links the mean is flat past `|η| = 30`, so
    /// `f` there is its prior's term and a constant, and its least on that
    /// side is at the bound, or at the prior's own index where that lies
    /// past it. A step past the bound is held to it, and a prior past it is
    /// searched from it, inward. Where the least is on the flat side the row
    /// says only that the index is there or further: the curvature it gives
    /// is 0, so `P` stays as it was, and a row whose prior is already there
    /// moves nothing. Read with `m = μ` there, as inside, each such row took
    /// `P` down as a count of `e^30` would, while no step it proposed lowered
    /// `f`, and the filter never moved again.
    ///
    /// Where the row's own curvature is not positive, Newton's steps can
    /// close on the mode too slowly to reach it in [`MAX_NEWTON_STEPS`]:
    /// or stop short of it, by more than a thousandth of the posterior's
    /// standard deviation, where `f` has too few digits to show a decrease:
    /// the sign change of `f'` is then bracketed and bisected
    /// ([`RowPosterior::bracketed`]), which `δ/v` makes sure is there.
    #[inline(never)]
    pub(super) fn iterated_step(
        &mut self,
        j: usize,
        y: f64,
        weight: f64,
        r_scale: f64,
        cached_mu0: Option<f64>,
    ) -> bool {
        let obs = self.cfg.obs.clone();
        matvec(&self.p[j], &self.zs, &mut self.pz);
        let v = crate::solve::clamp_rounding(
            self.zs
                .iter()
                .zip(&self.pz)
                .map(|(z, p)| z * p)
                .sum::<f64>(),
        );
        if !(v > 0.0 && v.is_finite()) {
            return false;
        }
        let phi = r_scale;
        let row = RowPosterior {
            obs: &obs,
            eta: self.zb[j],
            v,
            y,
            weight,
            phi,
        };
        let Some(RowMode { delta, mu, flat }) = row.mode(cached_mu0) else {
            return false;
        };
        let along = delta / v;
        let m = obs.inv_link_deriv_libm(mu);
        let r = phi * obs.variance_libm(mu) / weight;
        let s = m * m * v + r;
        if !(s > 0.0 && s.is_finite() && r > 0.0 && along.is_finite() && m.is_finite()) {
            return false;
        }
        for (g, pz) in self.gain.iter_mut().zip(&self.pz) {
            *g = m * pz / s;
        }
        if !self.gain.iter().all(|g| g.is_finite()) {
            return false;
        }
        for (b, pz) in self.beta[j].iter_mut().zip(&self.pz) {
            *b += along * pz;
        }
        if !flat {
            take_rank1_sym(&mut self.p[j], &self.gain, s);
        }
        true
    }

    /// Whether target `j`'s prediction on the row `x`, `d_clock` after the
    /// last, is withheld because the mean is undefined at the prior's index
    /// -- `η̃ ≤ 0` under the inverse or power link -- where the filter would
    /// otherwise predict: the fit gives no mean at the row's features. The
    /// row still teaches the filter (`Kalman::iterated_step`).
    pub fn mean_undefined_at(&self, x: &[f64], d_clock: f64) -> bool {
        if self.cfg.obs.link.defined_at_zero() || !crate::model::all_usable(x) {
            return false;
        }
        let pred = self.predict_nonlinear(x, d_clock);
        self.mean_undefined_in(&pred.pred, x, d_clock)
    }

    /// [`Self::mean_undefined_at`] for a read whose predictions are `pred`.
    pub(super) fn mean_undefined_in(&self, pred: &[f64], x: &[f64], d_clock: f64) -> bool {
        if self.cfg.obs.link.defined_at_zero() || !crate::model::all_usable(x) {
            return false;
        }
        let k = self.cfg.k_total();
        let zs = self.anchored(x);
        let reverts = self.cfg.reverts();
        (0..self.cfg.n_targets).any(|j| {
            if !pred.get(j).is_some_and(|p| p.is_nan()) || !self.predicts(j) {
                return false;
            }
            let mut b = self.beta[j].clone();
            if reverts {
                let phi: Vec<f64> = (0..k)
                    .map(|i| phi_portable(&self.cfg, i, d_clock))
                    .collect();
                let live: Vec<bool> = (0..k).map(|i| self.is_live_as::<false>(i)).collect();
                let (mut a, mut c, mut g) = (vec![1.0; k], vec![0.0; k], vec![0.0; k]);
                if self.cfg.standardize {
                    self.map_into(&live, &mut a, &mut c);
                }
                let coupled = self.coupling(&phi, &c, &live, &mut g);
                transit(&mut b, &phi, coupled.then_some(&g[..]));
            }
            let eta: f64 =
                zs.iter().zip(&b).map(|(z, b)| z * b).sum::<f64>() + self.prior_offset_now(j, x);
            self.cfg.obs.mean_libm(eta).is_none()
        })
    }

    /// Ensure nonlinear scratch buffers are sized.
    fn ensure_nl_work(&mut self) {
        let k = self.cfg.k_total();
        let m = self.cfg.n_targets;
        self.nl_work
            .get_or_insert_with(|| Box::new(NonlinearWork::default()))
            .ensure(k, m);
    }

    /// Advance `b`, `P`, and any smoother across clock step `d_clock` for a
    /// nonlinear filter using portable `libm` transcendentals only:
    ///
    /// - Reversion (`revert_half_life < inf`): `b <- Phi_a b` and smoother
    ///   pending `A <- Phi_a A`.
    /// - Explicit `q`: `P <- Phi_a P Phi_aᵀ + Q_a * ou_factor(r, d_clock)`.
    /// - `coef_half_life` (discount form): `P <- S_a P S_aᵀ` capped at `p0`,
    ///   taking `phi` on pinned slots (`h_i = inf`).
    fn age_nonlinear_portable(&mut self, d_clock: f64) {
        if d_clock == 0.0 {
            return;
        }
        let k = self.cfg.k_total();
        let m = self.cfg.n_targets;
        let reverts = self.cfg.reverts();
        let mut g = std::mem::take(&mut self.gbuf);
        let coupled = if reverts {
            if self.cfg.revert_half_life.len() == 1 {
                self.phi.fill(phi_portable(&self.cfg, 0, d_clock));
            } else {
                for (i, ph) in self.phi.iter_mut().enumerate() {
                    *ph = phi_portable(&self.cfg, i, d_clock);
                }
            }
            self.check_revert_underflow(d_clock);
            let coupled = self.coupling(&self.phi, &self.map_c, &self.live, &mut g);
            let g_opt = coupled.then_some(&g[..]);
            for b in &mut self.beta {
                transit(b, &self.phi, g_opt);
            }
            if let Some(s) = self.smoother.as_deref_mut() {
                s.transit(&self.phi, g_opt);
            }
            coupled
        } else {
            false
        };
        if self.cfg.q.is_some() {
            if !reverts && let Some(ref q_vec) = self.cfg.q {
                for j in 0..m {
                    if forms::unsized_of::<false>(&self.p[j], k) {
                        continue;
                    }
                    let open = self.level_open(j);
                    add_noise_rw_to(
                        &self.cfg,
                        q_vec,
                        d_clock,
                        open,
                        &self.map_a,
                        &self.map_c,
                        &mut self.p[j],
                    );
                }
                self.gbuf = g;
                return;
            }
            let g_opt = coupled.then_some(&g[..]);
            let mut sized_before = std::mem::take(&mut self.sized_buf);
            sized_before.resize(k, false);
            let mut q = std::mem::take(&mut self.qbuf);
            self.q_held_into(1.0, &mut q);
            for j in 0..m {
                if self.is_unsized_as::<false>(j) {
                    continue;
                }
                let open = self.level_open(j);
                for (i, sb) in sized_before.iter_mut().enumerate() {
                    *sb = self.sized::<false>(j, i);
                }
                if reverts {
                    forms::transit_cov::<false>(&mut self.p[j], &self.phi, g_opt, &mut self.vbuf);
                }
                add_noise_to(
                    &self.cfg,
                    &q,
                    d_clock,
                    open,
                    &sized_before,
                    &self.map_a,
                    &self.map_c,
                    &mut self.p[j],
                );
            }
            self.qbuf = q;
            self.sized_buf = sized_before;
        } else {
            let cached_f = self.cached_scalar_discount_f(d_clock);
            let mut p_all = std::mem::take(&mut self.p);
            let mut diag = std::mem::take(&mut self.diagbuf);
            let mut scale = std::mem::take(&mut self.scalebuf);
            let mut v = std::mem::take(&mut self.vbuf);
            let cap = self.cfg.p0;
            for p_j in p_all.iter_mut() {
                if forms::unsized_of::<false>(p_j, k) {
                    continue;
                }
                self.apply_discount_with_f::<false>(
                    p_j,
                    d_clock,
                    cap,
                    &self.map_a,
                    &self.map_c,
                    &self.phi,
                    &mut diag,
                    &mut scale,
                    &mut g,
                    &mut v,
                    cached_f,
                );
            }
            self.p = p_all;
            self.diagbuf = diag;
            self.scalebuf = scale;
            self.vbuf = v;
        }
        self.gbuf = g;
    }

    /// Size newly-usable slots of covariance `pi` and report `(added, seeded)`
    /// — whether any slot was newly sized and whether any slope was seeded from
    /// `coef_prior`.
    fn size_slots_counting(&mut self, pi: usize, noise: f64, intercept: bool) -> (bool, bool) {
        let v = self.cfg.p0 * noise;
        if !(v > 0.0 && v.is_finite()) {
            return (false, false);
        }
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        let mut added = false;
        let mut seeded = false;
        for i in 0..k {
            if self.sized::<false>(pi, i) || !self.current_scale(i).1 {
                continue;
            }
            if i < off {
                if intercept {
                    self.add_slot_as::<false>(pi, 0, v, 1.0, None);
                    self.live[0] = true;
                    added = true;
                }
                continue;
            }
            if !self.live[i] {
                self.anchor_slot_here(i);
            }
            let a = self.map_a[i];
            // `open` is the linear filter's alone: here the intercept waits
            // for the observation that starts the level, and a slope's
            // variance on it would read as a level already started, at 0.
            let open = self.level_open(pi);
            let cc = (off == 1 && !open).then(|| self.map_c[i] / a);
            self.add_slot_as::<false>(pi, i, v, a, cc);
            self.live[i] = true;
            added = true;
            seeded |= self.seed_standardized_slot_prior(pi, i, off, open);
        }
        if seeded {
            self.refresh_zb_for_cov(pi);
        }
        (added, seeded)
    }

    /// Predictive variance `pred_var(x)` for non-Gaussian-identity observations.
    pub(super) fn pred_var_nonlinear(&self, x: &[f64]) -> Vec<f64> {
        let k = self.cfg.k_total();
        let zs = self.anchored(x);
        let obs = &self.cfg.obs;
        let r_scale = obs.obs_scale(&self.cfg, 1.0);
        let mut pz = vec![0.0; k];
        let mut work = NonlinearWork::default();
        work.ensure(k, self.cfg.n_targets);
        (0..self.cfg.n_targets)
            .map(|j| {
                let pi = if self.cfg.share_p { 0 } else { j };
                // As `predicts`: no prediction, so no variance of one, while
                // the covariance is unsized or the level waits for its start.
                if self.is_unsized_as::<false>(pi) || self.level_open(pi) {
                    return f64::NAN;
                }
                let p = self.covariance_now(pi);
                let mut eta0: f64 = zs.iter().zip(&self.beta[j]).map(|(z, b)| z * b).sum();
                if self.cfg.coef_prior.is_some() && self.cfg.standardize {
                    eta0 += self.prior_offset_now(j, x);
                }
                match obs.filter {
                    KalmanFilter::Ekf => {
                        let Some((_, mu)) = obs.mean_libm(eta0) else {
                            return f64::NAN;
                        };
                        let m = obs.inv_link_deriv_libm(mu);
                        let v = obs.variance_libm(mu);
                        matvec(&p, &zs, &mut pz);
                        let zpz: f64 = zs.iter().zip(&pz).map(|(z, pv)| z * pv).sum();
                        a_number_or_none(m * m * zpz + r_scale * v)
                    }
                    KalmanFilter::Ukf => {
                        let Some(ev) = eval_ukf(obs, eta0, &p, &zs, &mut pz, &mut work.ukf) else {
                            return f64::NAN;
                        };
                        // The extended filter's, where the row's unscented
                        // reading is no distribution's: its update would
                        // leave `P` indefinite, so `s` is below the variance
                        // its own cross-covariance implies.
                        let extended = |pz: &mut [f64]| {
                            let m = obs.inv_link_deriv_libm(ev.mu0);
                            let v = obs.variance_libm(ev.mu0);
                            matvec(&p, &zs, pz);
                            let zpz: f64 = zs.iter().zip(pz.iter()).map(|(z, pv)| z * pv).sum();
                            a_number_or_none(m * m * zpz + r_scale * v)
                        };
                        if ev.fallback_ekf {
                            return extended(&mut pz);
                        }
                        let mut gain = vec![0.0; k];
                        match ukf_gain(obs, &ev, r_scale, 1.0, &pz, &mut work.ukf, &mut gain) {
                            Ok((s, _, _)) => a_number_or_none(s),
                            Err(NoGain::Indefinite) => extended(&mut pz),
                            Err(NoGain::Undefined) => f64::NAN,
                        }
                    }
                    KalmanFilter::Linear => f64::NAN,
                }
            })
            .collect()
    }

    /// `OnlineModel::predict` for EKF and UKF (bit-identical to `step_nonlinear`).
    #[inline(never)]
    pub(super) fn predict_nonlinear(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let m = self.cfg.n_targets;
        let k = self.cfg.k_total();
        let n_eff = self.stats.n_eff();
        let mut pred = vec![f64::NAN; m];
        let mut withheld = crate::Reason::None;
        if self.floor_met() {
            let zs = self.anchored(x);
            let reverts = self.cfg.reverts();
            let live: Vec<bool> = (0..k).map(|i| self.is_live_as::<false>(i)).collect();
            let (mut map_a, mut map_c) = (vec![1.0; k], vec![0.0; k]);
            if self.cfg.standardize {
                self.map_into(&live, &mut map_a, &mut map_c);
            }
            let (phi, g, coupled) = if reverts {
                let phi: Vec<f64> = (0..k)
                    .map(|i| phi_portable(&self.cfg, i, d_clock))
                    .collect();
                let mut g = vec![0.0; k];
                let coupled = self.coupling(&phi, &map_c, &live, &mut g);
                (phi, g, coupled)
            } else {
                (vec![1.0; k], vec![0.0; k], false)
            };
            let g_opt = coupled.then_some(&g[..]);
            let mut vbuf = vec![0.0; k];
            let mut diagbuf = vec![0.0; k];
            let mut scalebuf = vec![1.0; k];
            let mut g_disc = vec![0.0; k];
            let mut pz = vec![0.0; k];
            let mut qbuf = vec![0.0; k];
            if self.cfg.q.is_some() {
                self.q_held_into(1.0, &mut qbuf);
            }
            let mut sized_before = vec![false; k];
            let mut work = NonlinearWork::default();
            work.ensure(k, m);
            let obs = &self.cfg.obs;

            let mut any_seen = false;
            for (j, slot) in pred.iter_mut().enumerate() {
                let pi = if self.cfg.share_p { 0 } else { j };
                if self.wj[j] <= 0.0 {
                    continue;
                }
                any_seen = true;
                let mut p_now = self.p[pi].clone();
                if d_clock != 0.0 && !forms::unsized_of::<false>(&p_now, k) {
                    if self.cfg.q.is_some() {
                        let open = self.level_open(pi);
                        for (i, sb) in sized_before.iter_mut().enumerate() {
                            *sb = self.sized::<false>(pi, i);
                        }
                        if reverts {
                            forms::transit_cov::<false>(&mut p_now, &phi, g_opt, &mut vbuf);
                        }
                        add_noise_to(
                            &self.cfg,
                            &qbuf,
                            d_clock,
                            open,
                            &sized_before,
                            &map_a,
                            &map_c,
                            &mut p_now,
                        );
                    } else {
                        self.apply_discount_in::<false>(
                            &mut p_now,
                            d_clock,
                            self.cfg.p0,
                            &map_a,
                            &map_c,
                            &phi,
                            &mut diagbuf,
                            &mut scalebuf,
                            &mut g_disc,
                            &mut vbuf,
                        );
                    }
                }
                if forms::unsized_of::<false>(&p_now, k)
                    || (!self.cfg.obs.is_gaussian_identity()
                        && self.cfg.fit_intercept
                        && !forms::sized_in::<false>(&p_now, k, 0))
                {
                    withheld = crate::Reason::WarmRows;
                    continue;
                }
                let mut eta0: f64 = if reverts && d_clock != 0.0 {
                    let mut b = self.beta[j].clone();
                    transit(&mut b, &phi, g_opt);
                    zs.iter().zip(&b).map(|(z, bv)| z * bv).sum()
                } else {
                    zs.iter().zip(&self.beta[j]).map(|(z, bv)| z * bv).sum()
                };
                if self.cfg.coef_prior.is_some() && self.cfg.standardize {
                    eta0 += self.prior_offset::<false>(j, &p_now, x);
                }
                match obs.filter {
                    KalmanFilter::Ekf => {
                        if let Some((_, mu)) = obs.mean_libm(eta0) {
                            *slot = a_number_or_none(mu);
                        }
                    }
                    KalmanFilter::Ukf => {
                        if let Some(ev) = eval_ukf(obs, eta0, &p_now, &zs, &mut pz, &mut work.ukf) {
                            *slot = ev.pred;
                        }
                    }
                    KalmanFilter::Linear => {}
                }
            }
            if !any_seen && withheld == crate::Reason::None {
                withheld = crate::Reason::WarmRows;
            }
            if !self.cfg.horizons.is_empty() {
                let ahead = self.ahead_of_the_read(&pred, x, &zs, reverts, &phi, g_opt, None);
                pred.extend_from_slice(&ahead);
            }
        }
        let per = 3 * self.cfg.horizons.len();
        pred.resize(m * (1 + per), f64::NAN);
        Step {
            withheld,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff,
            extra: None,
        }
    }

    /// `OnlineModel::step_into` for EKF and UKF (all transcendentals via `libm`).
    #[inline(never)]
    pub(super) fn step_nonlinear(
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
        if self.smoother.is_some() {
            self.smooth_begin(d_clock, weight);
        }
        self.ensure_buffers();
        self.ensure_nl_work();

        let m = self.cfg.n_targets;
        let decay = self.cfg.decay;
        let lam = self
            .decay_cache
            .get_or(d_clock, |d| decay.portable_factor(d));

        if self.cfg.fit_intercept {
            self.zbuf[0] = 1.0;
            self.zbuf[1..].copy_from_slice(x);
        } else {
            self.zbuf.copy_from_slice(x);
        }

        self.moments_gap += d_clock;
        let gap_moments = self.moments_gap;

        if self.cfg.standardize {
            self.mark_live::<false>();
            if !self.map_fresh {
                self.form_map();
            }
        }

        self.age_nonlinear_portable(d_clock);

        let mut zs = std::mem::take(&mut self.zs);
        self.anchored_into(&self.zbuf, &self.live, &mut zs);
        self.zs = zs;

        for (zb, b) in self.zb.iter_mut().zip(&self.beta) {
            *zb = self.zs.iter().zip(b).map(|(z, bv)| z * bv).sum();
        }
        // A prior slope not yet in the coordinates is an offset on its raw
        // feature (review 584, M1-3).
        if self.cfg.coef_prior.is_some() && self.cfg.standardize {
            let off = usize::from(self.cfg.fit_intercept);
            for j in 0..m {
                self.zb[j] += self.prior_offset::<false>(j, &self.p[j], &self.zbuf[off..]);
            }
        }

        let n_eff = self.stats.n_eff();
        let ready = self.floor_met();
        let pred = &mut out.pred;
        pred.clear();
        pred.resize(m, f64::NAN);

        let mut work = self.nl_work.take().expect("ensured above");

        // A row observes target `j` at a weight above 0 and a target in the
        // family's support. Whether the mean is defined at the prior's index
        // does not decide it: the step starts from an index that has one
        // (`Kalman::iterated_step`).
        for (slot, &yj_opt) in work.y_ok[..m].iter_mut().zip(y) {
            *slot = yj_opt.filter(|&yj| weight > 0.0 && self.cfg.obs.takes(yj));
        }
        // The nonlinear filters read no noise estimate: the observation's
        // scale is the family's (`dispersion`, or a Gaussian's `obs_var`).
        self.noise.fill(1.0);
        let r_scale = self.cfg.obs.obs_scale(&self.cfg, 1.0);

        let mut post_unsized = false;
        let mut any_seen = false;
        // One covariance a target: a nonlinear observation refuses `share_p`
        // and `forecast_spans`, and a Gaussian one on the identity link is
        // the linear filter's (`KalmanObs::validate`).
        for (j, pred_slot) in pred.iter_mut().enumerate() {
            any_seen |= self.wj[j] > 0.0;
            let predicts = self.predicts_as::<false>(j);
            if !predicts && self.wj[j] > 0.0 {
                post_unsized = true;
            }
            let wants_pred = (ready || !self.cfg.min_weight_holds_learning) && predicts;
            let obs = self.cfg.obs.clone();
            let mut cached_ukf: Option<UkfEval> = None;
            let mut cached_ekf_mu: Option<f64> = None;

            if let Some(yj) = work.y_ok[j] {
                // Compute `pred` BEFORE sizing any new slots (Rule 2 + predict parity).
                if obs.filter == KalmanFilter::Ekf {
                    if wants_pred && let Some((_, mu)) = obs.mean_libm(self.zb[j]) {
                        *pred_slot = a_number_or_none(mu);
                        cached_ekf_mu = Some(mu);
                    }
                } else if wants_pred {
                    let ev = eval_ukf(
                        &obs,
                        self.zb[j],
                        &self.p[j],
                        &self.zs,
                        &mut self.pz,
                        &mut work.ukf,
                    );
                    if let Some(ref e) = ev {
                        *pred_slot = e.pred;
                    }
                    cached_ukf = ev;
                }

                // Size newly-usable slopes (if any); the intercept is left
                // open for its first observation (`Kalman::level_start`).
                let newly_sized = if self.cfg.standardize {
                    self.size_slots_counting(j, 1.0, false).0
                } else if self.is_unsized_as::<false>(j) {
                    self.size_whole(j, self.cfg.p0, usize::from(self.cfg.fit_intercept));
                    true
                } else {
                    false
                };
                if newly_sized {
                    cached_ukf = None;
                    cached_ekf_mu = None;
                }

                // Smoother links pending `(b_n, P_n)` to `(b⁻_{n+1}, P⁻_{n+1})`.
                if self.smoother.is_some() {
                    self.smooth_link_one(j);
                }

                // Observation update: the level's start on the target's
                // first observation, then the unscented step where its
                // sigma points keep to the link's domain and its posterior
                // index has a mean, else the iterated step.
                if self.level_open(j) {
                    self.level_start(j, yj, weight, r_scale);
                } else {
                    let ukf_done = obs.filter == KalmanFilter::Ukf && {
                        let ev = cached_ukf.or_else(|| {
                            eval_ukf(
                                &obs,
                                self.zb[j],
                                &self.p[j],
                                &self.zs,
                                &mut self.pz,
                                &mut work.ukf,
                            )
                        });
                        ev.filter(|ev| !ev.fallback_ekf).is_some_and(|ev| {
                            self.ukf_step(j, yj, weight, r_scale, &ev, &mut work.ukf)
                        })
                    };
                    if !ukf_done {
                        self.iterated_step(j, yj, weight, r_scale, cached_ekf_mu);
                    }
                }

                // EW residual variance & target weight.
                let aged = lam * self.wsig[j];
                self.wsig[j] = aged;
                if pred_slot.is_finite() {
                    let resid = yj - *pred_slot;
                    let ws_new = aged + weight;
                    let s2 = (aged * self.sig2[j] + weight * resid * resid) / ws_new;
                    if s2.is_finite() {
                        self.sig2[j] = s2;
                        self.wsig[j] = ws_new;
                    }
                }
                self.wj[j] = lam * self.wj[j] + weight;
                if self.kish.is_on() {
                    self.kish.add_to(j, lam, weight);
                }

                if self.smoother.is_some() {
                    self.smooth_observe_one(j, ready);
                }
            } else {
                // Row does not observe target `j`: `P[j]` already aged by `d_clock`.
                if wants_pred {
                    match obs.filter {
                        KalmanFilter::Ekf => {
                            if let Some((_, mu)) = obs.mean_libm(self.zb[j]) {
                                *pred_slot = a_number_or_none(mu);
                            }
                        }
                        KalmanFilter::Ukf => {
                            if let Some(ev) = eval_ukf(
                                &obs,
                                self.zb[j],
                                &self.p[j],
                                &self.zs,
                                &mut self.pz,
                                &mut work.ukf,
                            ) {
                                *pred_slot = ev.pred;
                            }
                        }
                        KalmanFilter::Linear => {}
                    }
                }
                self.wj[j] *= lam;
                self.wsig[j] *= lam;
                if self.kish.is_on() {
                    self.kish.decay(j, lam);
                }
            }
        }
        if ready && (post_unsized || !any_seen) {
            out.withhold(crate::Reason::WarmRows);
        }
        self.nl_work = Some(work);
        self.finish_nonlinear_row(lam, gap_moments, weight, ready, n_eff, &[], out);
    }

    /// Finalize a nonlinear row: stats update, re-map, definiteness check,
    /// horizons and `min_weight` gate.
    #[allow(clippy::too_many_arguments)]
    fn finish_nonlinear_row(
        &mut self,
        lam: f64,
        gap_moments: f64,
        weight: f64,
        ready: bool,
        n_eff: f64,
        ahead: &[f64],
        out: &mut Step,
    ) {
        if self.keeps_history(gap_moments) {
            let had = lam * self.stats.n_eff() / self.cfg.decay.portable_factor(gap_moments);
            self.stats
                .update_keeping(&self.zbuf, lam, weight, weight, had);
        } else {
            self.stats.update(&self.zbuf, lam, weight);
        }
        self.age_shared_kish(lam, weight);
        if weight > 0.0 {
            self.moments_gap = 0.0;
        }
        if self.cfg.standardize && weight > 0.0 {
            self.follow_the_moments();
        }
        for pi in 0..self.p.len() {
            if self.lost_definiteness::<false>(pi) {
                self.size_again(pi);
            }
        }
        out.pred.extend_from_slice(ahead);
        if !ready {
            out.pred.fill(f64::NAN);
        }
        out.n_eff = n_eff;
        out.extra = None;
    }
}

#[cfg(test)]
mod clip_edge_tests;
#[cfg(test)]
mod line_search_floor_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod newton_step_tests;

#[cfg(test)]
mod tests {
    /// Every transcendental in `kalman/nonlinear.rs` calls the `libm` crate,
    /// never the platform's math library (matching `garch::tests::no_platform_math_library_is_called`).
    #[test]
    fn no_platform_math_library_is_called() {
        let src = include_str!("nonlinear.rs");
        let code: String = src
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let platform = [
            ".ln(", ".ln_1p(", ".log(", ".log2(", ".log10(", ".exp(", ".exp2(", ".exp_m1(",
            ".powf(", ".powi(", ".sin(", ".cos(", ".tan(", ".sinh(", ".cosh(", ".tanh(", ".asin(",
            ".acos(", ".atan(", ".atan2(", ".cbrt(", ".hypot(", "f64::ln", "f64::exp", "f64::pow",
        ];
        for call in platform {
            assert!(
                !code.contains(call),
                "kalman/nonlinear.rs calls `{call}`: route it through `libm`"
            );
        }
    }

    /// Merwe's gain is defined only where the noise `R` and the innovation
    /// variance `S` are each a normal positive number: `R = 0` is none
    /// whatever else holds, and `S = 0` beside an `R` above 0 (a negative
    /// centre weight cancelling it) is none, and not an indefinite
    /// posterior.
    #[test]
    fn a_merwe_gain_needs_a_noise_and_a_variance_above_0() {
        use crate::kalman::nonlinear::*;
        let obs = |beta: f64| KalmanObs {
            ukf_rule: UkfRule::Merwe,
            ukf_beta: beta,
            ..KalmanObs::default()
        };
        // One feature, no pair: the centre weight is `1 − α² + β + 1`.
        let gain = |beta: f64, v: f64, d0: f64, r_scale: f64, weight: f64| {
            let ev = UkfEval {
                pred: 0.0,
                mu0: d0,
                fallback_ekf: false,
                sc_delta: 0.0,
                sc_mu_p: 0.0,
                sc_mu_m: 0.0,
                merwe_n: 0,
                merwe_v: v,
            };
            let mut g = [0.0];
            let got = ukf_gain(
                &obs(beta),
                &ev,
                r_scale,
                weight,
                &[1.0],
                &mut UkfScratch {
                    cross: vec![0.0],
                    ..UkfScratch::default()
                },
                &mut g,
            );
            (got, g[0])
        };
        // `β = 2`: the centre weight is 3, `S = 3 d₀² + R`.
        let (ok, g) = gain(2.0, 4.0, 1.0, 1.0, 2.0);
        assert_eq!(ok, Ok((3.0 + 2.0, 2.0, 0.0)));
        assert_eq!(g, 0.0);
        // No noise: no gain, though the variance is above 0.
        assert_eq!(gain(2.0, 0.0, 1.0, 1.0, 2.0).0, Err(NoGain::Undefined));
        assert_eq!(gain(2.0, 4.0, 1.0, 0.0, 2.0).0, Err(NoGain::Undefined));
        assert_eq!(
            gain(2.0, 4.0, 1.0, 1.0, f64::INFINITY).0,
            Err(NoGain::Undefined)
        );
        assert_eq!(
            gain(2.0, f64::INFINITY, 1.0, 1.0, 2.0).0,
            Err(NoGain::Undefined)
        );
        // `β = −2`: the centre weight is −1 and `S = −d₀² + R = 0`.
        assert_eq!(gain(-2.0, 2.0, 1.0, 1.0, 2.0).0, Err(NoGain::Undefined));
        assert_eq!(gain(-2.0, 4.0, 1.0, 1.0, 2.0).0, Ok((1.0, 2.0, 0.0)));
        assert_eq!(gain(-2.0, 1.0, 1.0, 1.0, 2.0).0, Err(NoGain::Undefined));
    }
}
#[cfg(test)]
mod mode_do_tests;
