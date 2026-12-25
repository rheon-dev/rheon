//! Exponential-family distributions and their links, for the generalized
//! linear models (`glm`; docs/PLAN.md task 500), written once so that a
//! later model that needs a family's variance, link or deviance -- a
//! dynamic GLM in a state-space filter, a point process's likelihood step
//! -- reads the same functions.
//!
//! A family is a variance function `V(μ)` and a unit deviance `d(y, μ)`;
//! a link is `η = g(μ)` with its inverse and derivative. Together they give
//! the two numbers iteratively reweighted least squares (IRLS, Fisher
//! scoring) reads at a linear predictor `η`:
//!
//! ```text
//! μ = g⁻¹(η)
//! W = 1 / (g'(μ)² V(μ))          the Fisher weight
//! z = η + (y − μ) g'(μ)           the working response
//! ```
//!
//! | family | `V(μ)` | `y` | links (default first) |
//! |---|---|---|---|
//! | Poisson | `μ` | `y ≥ 0` | log (canonical); identity `μ`; square root `√μ` |
//! | Gamma | `μ²` | `y > 0` | log; inverse `1/μ` (canonical); identity `μ` |
//! | binomial | `μ(1 − μ)` | `0 ≤ y ≤ 1` | logit (canonical); probit `Φ⁻¹(μ)`; complementary log-log `ln(−ln(1 − μ))`; identity `μ` |
//! | Tweedie, power `p` | `μᵖ` | `y ≥ 0` for `1 < p < 2`, `y > 0` for `p > 2` | log; power `μ^(1−p)` (canonical); identity `μ` at `p = 3` (inverse Gaussian) |
//! | negative binomial (NB2), `α` given | `μ + α μ²` | `y ≥ 0` | log; identity `μ` |
//!
//! The unit deviances, `0·ln 0 = 0`:
//!
//! ```text
//! Poisson    d = 2 (y ln(y/μ) − (y − μ))
//! Gamma      d = 2 (−ln(y/μ) + (y − μ)/μ)
//! binomial   d = 2 (y ln(y/μ) + (1 − y) ln((1 − y)/(1 − μ)))
//! Tweedie    d = 2 (y^(2−p)/((1−p)(2−p)) − y μ^(1−p)/(1−p) + μ^(2−p)/(2−p))
//! NB2        d = 2 (y ln(y/μ) − (y + 1/α) ln((1 + α y)/(1 + α μ)))
//! ```
//!
//! The inverse Gaussian is the Tweedie family at `p = 3`: `V(μ) = μ³` and
//! `d = (y − μ)²/(y μ²)`, and its canonical link `μ⁻²` is the power link.
//!
//! These are statsmodels' `Poisson`, `Gamma`, `Binomial`,
//! `Tweedie(var_power=p)` and `NegativeBinomial(alpha=α)` with their `Log`,
//! `InversePower`, `Logit`, `probit`, `CLogLog`, `Power(1 − p)`, `Identity`
//! and `Sqrt` links; `tests/test_second_opinion_glm.py` and
//! `tests/test_glm_links_families.py` hold `W`, `z`, `d` and the fits to
//! statsmodels' family objects.
//!
//! **The log and logit links clip `η` to `±30`** ([`ETA_CLIP`]) before
//! `μ` is formed, so `μ` stays finite and, for the logit, inside `(0, 1)`,
//! where the weight is positive; the working response is formed at the
//! clipped `η`. The probit and the complementary log-log clip where their
//! mean is as near its bound as the logit's at 30, about `1e-13`
//! ([`GlmLink::clip`]); their weight and score are formed from `η` (`φ(η)`
//! and `Φ(−η)`; `e^η e^(−e^η)` and `e^(−e^η)`), not from `1 − μ`, which
//! near 1 keeps few digits. The probit's `Φ` is the `libm` crate's `erfc`,
//! a special function with no platform counterpart. **The inverse, power,
//! identity and square-root links need `η` inside their open domain**: `η > 0`
//! (`0 < η < 1` for the binomial's identity). At any other `η` the link gives
//! no mean ([`Family::working`] returns `None`), and a model withholds the
//! prediction and learns nothing from the row rather than clamp it.
//!
//! The binomial's log link (the relative-risk model) is not offered: its
//! mean `e^η` must stay below 1 and nothing in IRLS keeps it there. Its
//! own start `η = 0` is `μ = 1`, where the weight `μ/(1 − μ)` is infinite,
//! and statsmodels and glum both fail on a well-specified problem of it.
//!
//! **Math library.** [`StdMath`] calls the platform's `exp`, `ln`, `powf`,
//! `exp_m1` and `ln_1p` (used by `glm`). [`LibmMath`] calls `libm::exp`,
//! `libm::log`, `libm::pow`, `libm::expm1` and `libm::log1p` for recursive
//! nonlinear Kalman filters where last-bit differences accumulate across
//! rows. The probit's `Φ` is `crate::special`'s, through the `libm` crate's
//! `erfc`, which the platform does not offer.

use serde::{Deserialize, Serialize};

/// The most `|η|` the log and logit links take before forming `μ`: `e^30`
/// is about `1.1e13`, and a logit's `μ` at `±30` is `1e-13` from its bound.
pub const ETA_CLIP: f64 = 30.0;

/// The most `|η|` the probit takes: `Φ(−7.35)` is `1e-13` (the module
/// docs).
pub const PROBIT_CLIP: f64 = 7.35;

/// The most `η` the complementary log-log takes: `1 − μ = e^(−e^3.4)` is
/// `1e-13` (the module docs).
pub const CLOGLOG_CLIP: f64 = 3.4;

/// Provider for the transcendental functions [`Family`] calls (`exp`, `ln`,
/// `powf`).
///
/// [`StdMath`] calls the platform's math library, keeping `glm`'s outputs
/// bit-identical to before this trait was introduced. [`LibmMath`] calls
/// the `libm` crate compiled from source in this build, so every platform
/// takes the same bits (the nonlinear Kalman filters, where a last-bit
/// difference on a clipped stream grows to `1e-10`).
pub trait FamilyMath {
    fn exp(x: f64) -> f64;
    fn ln(x: f64) -> f64;
    fn powf(x: f64, y: f64) -> f64;
    /// `e^x − 1`, its digits kept near `x = 0`.
    fn exp_m1(x: f64) -> f64;
    /// `ln(1 + x)`, its digits kept near `x = 0`.
    fn ln_1p(x: f64) -> f64;
}

/// The platform's math library (`f64::exp`, `f64::ln`, `f64::powf`).
pub struct StdMath;

impl FamilyMath for StdMath {
    #[inline(always)]
    fn exp(x: f64) -> f64 {
        x.exp()
    }

    #[inline(always)]
    fn ln(x: f64) -> f64 {
        x.ln()
    }

    #[inline(always)]
    fn powf(x: f64, y: f64) -> f64 {
        x.powf(y)
    }

    #[inline(always)]
    fn exp_m1(x: f64) -> f64 {
        x.exp_m1()
    }

    #[inline(always)]
    fn ln_1p(x: f64) -> f64 {
        x.ln_1p()
    }
}

/// The `libm` crate's `exp`, `log` and `pow`: bit-identical across macOS,
/// Linux and Windows.
pub struct LibmMath;

impl FamilyMath for LibmMath {
    #[inline(always)]
    fn exp(x: f64) -> f64 {
        libm::exp(x)
    }

    #[inline(always)]
    fn ln(x: f64) -> f64 {
        libm::log(x)
    }

    #[inline(always)]
    fn powf(x: f64, y: f64) -> f64 {
        libm::pow(x, y)
    }

    #[inline(always)]
    fn exp_m1(x: f64) -> f64 {
        libm::expm1(x)
    }

    #[inline(always)]
    fn ln_1p(x: f64) -> f64 {
        libm::log1p(x)
    }
}

/// A family: the variance function and the unit deviance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmFamily {
    /// Counts, `V(μ) = μ`.
    Poisson,
    /// Positive amounts, `V(μ) = μ²`.
    Gamma,
    /// Proportions or 0/1 outcomes, `V(μ) = μ(1 − μ)`.
    Binomial,
    /// `V(μ) = μᵖ`, `p` the family's power: for `1 < p < 2` a Poisson sum
    /// of Gamma amounts, with an exact zero.
    Tweedie,
    /// Overdispersed counts (NB2), `V(μ) = μ + α μ²`, `α` given (the
    /// family's `power` slot holds it).
    NegativeBinomial,
}

/// A link, `η = g(μ)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmLink {
    /// `η = ln μ`.
    Log,
    /// `η = ln(μ/(1 − μ))`.
    Logit,
    /// `η = 1/μ`, the Gamma family's canonical link.
    Inverse,
    /// `η = μ^(1−p)`, the Tweedie family's canonical link.
    Power,
    /// `η = ln(−ln(1 − μ))`, the complementary log-log: a binomial event
    /// of a Poisson count's first arrival, `μ = 1 − e^(−e^η)`.
    #[serde(rename = "cloglog")]
    CLogLog,
    /// `η = Φ⁻¹(μ)`, the standard normal's quantile.
    Probit,
    /// `η = μ`, the identity link (`μ > 0`; `0 < μ < 1` for the binomial).
    Identity,
    /// `η = √μ`, the square-root link for the Poisson (`μ = η²`, `η > 0`).
    Sqrt,
}

impl GlmFamily {
    /// The family's name as a spec writes it.
    pub fn name(self) -> &'static str {
        match self {
            GlmFamily::Poisson => "poisson",
            GlmFamily::Gamma => "gamma",
            GlmFamily::Binomial => "binomial",
            GlmFamily::Tweedie => "tweedie",
            GlmFamily::NegativeBinomial => "negative_binomial",
        }
    }

    /// The family's default link: the log for the three positive families,
    /// the logit for the binomial.
    pub fn default_link(self) -> GlmLink {
        match self {
            GlmFamily::Binomial => GlmLink::Logit,
            _ => GlmLink::Log,
        }
    }

    /// The links the family takes, its default first. (The Tweedie family
    /// also takes [`GlmLink::Identity`] at `var_power = 3`, the inverse
    /// Gaussian; [`Family::allowed_links`] carries that pair.)
    pub fn links(self) -> &'static [GlmLink] {
        match self {
            GlmFamily::Poisson => &[GlmLink::Log, GlmLink::Identity, GlmLink::Sqrt],
            GlmFamily::Gamma => &[GlmLink::Log, GlmLink::Inverse, GlmLink::Identity],
            GlmFamily::Binomial => &[
                GlmLink::Logit,
                GlmLink::Probit,
                GlmLink::CLogLog,
                GlmLink::Identity,
            ],
            GlmFamily::Tweedie => &[GlmLink::Log, GlmLink::Power],
            GlmFamily::NegativeBinomial => &[GlmLink::Log, GlmLink::Identity],
        }
    }
}

impl GlmLink {
    /// The link's name as a spec writes it.
    pub fn name(self) -> &'static str {
        match self {
            GlmLink::Log => "log",
            GlmLink::Logit => "logit",
            GlmLink::Inverse => "inverse",
            GlmLink::Power => "power",
            GlmLink::CLogLog => "cloglog",
            GlmLink::Probit => "probit",
            GlmLink::Identity => "identity",
            GlmLink::Sqrt => "sqrt",
        }
    }

    /// Whether the link's mean is defined at `η = 0`, and at every `η`: the
    /// log's, the logit's, the probit's and the complementary log-log's
    /// are; the inverse's, the power's, the identity's and the square-root's
    /// are not.
    pub fn defined_at_zero(self) -> bool {
        matches!(
            self,
            GlmLink::Log | GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog
        )
    }

    /// The most `|η|` the link takes before forming `μ` (the module docs):
    /// [`ETA_CLIP`] for the log and the logit; for the probit and the
    /// complementary log-log, where the tail is thinner, the `η` at which
    /// the mean is as near its bound as the logit's at `ETA_CLIP`, about
    /// `1e-13`: `Φ(−7.35)` and `e^(−e^3.4)`, below the clip of `−30` on
    /// the complementary log-log's long side.
    pub fn clip(self) -> (f64, f64) {
        match self {
            GlmLink::Probit => (-PROBIT_CLIP, PROBIT_CLIP),
            GlmLink::CLogLog => (-ETA_CLIP, CLOGLOG_CLIP),
            _ => (-ETA_CLIP, ETA_CLIP),
        }
    }
}

/// The two numbers IRLS reads at a linear predictor, and the mean.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Working {
    /// `μ = g⁻¹(η)`, `η` clipped under the log and logit links.
    pub mu: f64,
    /// The Fisher weight `W = 1/(g'(μ)² V(μ))`, above 0.
    pub w: f64,
    /// The working response `z = η + (y − μ) g'(μ)`.
    pub z: f64,
    /// The score a unit of row weight gives, `W (z − η) = (y − μ)/(g'(μ)
    /// V(μ))`, in closed form (the [`Family::working`] table): formed
    /// through `z` it would keep only the digits of `y − μ` that survive
    /// `η`'s rounding, two at `η = 30`.
    pub score: f64,
    /// `η` as `μ` was formed from it: clipped under the log and logit links.
    pub eta: f64,
}

/// A family with its link and, for the Tweedie family, its power.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Family {
    pub family: GlmFamily,
    pub link: GlmLink,
    /// The Tweedie power `p`, or the negative binomial's `α`; read by no
    /// other family.
    pub power: f64,
}

impl Family {
    /// A family with its link, or why not: a link the family does not take,
    /// or a Tweedie power that is not above 1, or is exactly 2. `who` leads
    /// the message.
    pub fn new(who: &str, family: GlmFamily, link: GlmLink, power: f64) -> Result<Self, String> {
        let f = Self {
            family,
            link,
            power,
        };
        f.check(who)?;
        Ok(f)
    }

    /// The links this family-and-power takes, its default first: the
    /// family's own [`GlmFamily::links`], plus [`GlmLink::Identity`] for
    /// the inverse Gaussian (`Tweedie` at `var_power = 3`).
    pub fn allowed_links(&self) -> &'static [GlmLink] {
        if self.family == GlmFamily::Tweedie && self.power == 3.0 {
            &[GlmLink::Log, GlmLink::Power, GlmLink::Identity]
        } else {
            self.family.links()
        }
    }

    /// [`Self::new`]'s check of a family already built (a saved state's).
    pub fn check(&self, who: &str) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if self.family == GlmFamily::Tweedie && self.link == GlmLink::Identity {
            if self.power != 3.0 {
                no.refuse(format!(
                    "{who}: the tweedie family takes the link log or power at var_power = {}, \
                     and takes identity only at var_power = 3 (the inverse Gaussian family). \
                     Set var_power to 3, use the inverse_gaussian family, or set link to log \
                     or power.",
                    self.power,
                ));
            }
        } else if !self.allowed_links().contains(&self.link) {
            let takes: Vec<&str> = self.allowed_links().iter().map(|l| l.name()).collect();
            let lead = format!(
                "{who}: the {} family takes the link {}, but it was given {}.",
                self.family.name(),
                takes.join(" or "),
                self.link.name(),
            );
            let rest = format!(
                "Set link to one of those, or leave it out for the family's default, {}.",
                self.family.default_link().name(),
            );
            no.refuse(match (self.family, self.link) {
                (GlmFamily::Binomial, GlmLink::Log) => format!(
                    "{lead} The log link's mean e^η must stay below 1, and nothing in the fit \
                     keeps it there. {rest}"
                ),
                _ => format!("{lead} {rest}"),
            });
        }
        if self.family == GlmFamily::NegativeBinomial {
            let a = self.power;
            if !(a > 0.0 && a.is_finite()) {
                no.refuse(format!(
                    "{who}: the negative binomial family's alpha must be above 0 and finite, \
                     but it is {a}. Set alpha to the overdispersion, the share of the mean's \
                     square in the variance, or use the poisson family where there is none."
                ));
            }
        }
        if self.family == GlmFamily::Tweedie {
            let p = self.power;
            if !(p > 1.0 && p.is_finite()) || p == 2.0 {
                no.refuse(format!(
                    "{who}: the Tweedie family's var_power must be above 1, finite and not 2, \
                     but it is {p}. Set var_power between 1 and 2 for a count of positive \
                     amounts with exact zeros, such as 1.5, or above 2; for a power of 1 or 2 \
                     use the poisson or gamma family."
                ));
            }
        }
        no.finish()
    }

    /// `V(μ)`, through the platform's math library.
    #[inline(always)]
    pub fn variance(&self, mu: f64) -> f64 {
        self.variance_with::<StdMath>(mu)
    }

    /// `V(μ)`, through math provider `M`.
    #[inline(always)]
    pub fn variance_with<M: FamilyMath>(&self, mu: f64) -> f64 {
        match self.family {
            GlmFamily::Poisson => mu,
            GlmFamily::Gamma => mu * mu,
            GlmFamily::Binomial => mu * (1.0 - mu),
            GlmFamily::Tweedie => M::powf(mu, self.power),
            GlmFamily::NegativeBinomial => mu + self.power * mu * mu,
        }
    }

    /// Whether `y` is in the family's support: a count is never negative,
    /// a Gamma amount (and a Tweedie one at `p > 2`) is above 0, and a
    /// binomial proportion is in `[0, 1]`; none is infinite. `-0.0` is 0.
    pub fn takes(&self, y: f64) -> bool {
        y.is_finite()
            && match self.family {
                GlmFamily::Poisson | GlmFamily::NegativeBinomial => y >= 0.0,
                GlmFamily::Gamma => y > 0.0,
                GlmFamily::Binomial => (0.0..=1.0).contains(&y),
                GlmFamily::Tweedie if self.power > 2.0 => y > 0.0,
                GlmFamily::Tweedie => y >= 0.0,
            }
    }

    /// What [`Self::takes`] refuses, in words for a message.
    pub fn support(&self) -> &'static str {
        match self.family {
            GlmFamily::Poisson | GlmFamily::NegativeBinomial => "a count, which is never negative",
            GlmFamily::Gamma => "a positive amount, above 0",
            GlmFamily::Binomial => "a proportion, from 0 to 1",
            GlmFamily::Tweedie if self.power > 2.0 => {
                "a positive amount, above 0, at a var_power above 2"
            }
            GlmFamily::Tweedie => "an amount, which is never negative",
        }
    }

    /// `g(μ)`, through the platform's math library.
    #[inline(always)]
    pub fn link(&self, mu: f64) -> f64 {
        self.link_with::<StdMath>(mu)
    }

    /// `g(μ)`, through math provider `M`.
    #[inline(always)]
    pub fn link_with<M: FamilyMath>(&self, mu: f64) -> f64 {
        match self.link {
            GlmLink::Log => M::ln(mu),
            GlmLink::Logit => M::ln(mu / (1.0 - mu)),
            GlmLink::Inverse => 1.0 / mu,
            GlmLink::Power => M::powf(mu, 1.0 - self.power),
            GlmLink::CLogLog => M::ln(-M::ln_1p(-mu)),
            GlmLink::Probit => crate::special::ndtri(mu),
            GlmLink::Identity => mu,
            GlmLink::Sqrt => mu.sqrt(),
        }
    }

    /// `g'(μ)`, through the platform's math library.
    #[inline(always)]
    pub fn link_deriv(&self, mu: f64) -> f64 {
        self.link_deriv_with::<StdMath>(mu)
    }

    /// `g'(μ)`, through math provider `M`.
    #[inline(always)]
    pub fn link_deriv_with<M: FamilyMath>(&self, mu: f64) -> f64 {
        match self.link {
            GlmLink::Log => 1.0 / mu,
            GlmLink::Logit => 1.0 / (mu * (1.0 - mu)),
            GlmLink::Inverse => -1.0 / (mu * mu),
            GlmLink::Power => {
                let q = 1.0 - self.power;
                q * M::powf(mu, q - 1.0)
            }
            GlmLink::CLogLog | GlmLink::Probit => 1.0 / self.inv_link_deriv_with::<M>(mu),
            GlmLink::Identity => 1.0,
            GlmLink::Sqrt => 0.5 / mu.sqrt(),
        }
    }

    /// `dμ/dη = 1 / g'(μ)` at `μ = g⁻¹(η)`, through math provider `M`:
    /// `μ` for the log link, `μ(1 − μ)` for the logit, `−μ²` for the
    /// inverse, `1` for the identity, `2√μ` for the square root, and
    /// `1 / g'(μ)` for the Tweedie power link.
    #[inline(always)]
    pub fn inv_link_deriv_with<M: FamilyMath>(&self, mu: f64) -> f64 {
        match self.link {
            GlmLink::Log => mu,
            GlmLink::Logit => mu * (1.0 - mu),
            GlmLink::Inverse => -(mu * mu),
            GlmLink::Power => 1.0 / self.link_deriv_with::<M>(mu),
            // `e^η (1 − μ)`, `e^η = −ln(1 − μ)`.
            GlmLink::CLogLog => -M::ln_1p(-mu) * (1.0 - mu),
            GlmLink::Probit => normal_pdf::<M>(crate::special::ndtri(mu)),
            GlmLink::Identity => 1.0,
            GlmLink::Sqrt => 2.0 * mu.sqrt(),
        }
    }

    /// `μ = g⁻¹(η)` and `η` as it was read, or `None` where the link gives
    /// no valid finite mean: `η` not finite, `η ≤ 0` under the inverse,
    /// power, identity and square-root links, or `η ≥ 1` under the
    /// binomial's identity link. The log, logit, probit and complementary
    /// log-log clip `η` first.
    #[inline(always)]
    pub fn mean(&self, eta: f64) -> Option<(f64, f64)> {
        self.mean_with::<StdMath>(eta)
    }

    /// [`Self::mean`] through math provider `M`.
    #[inline(always)]
    pub fn mean_with<M: FamilyMath>(&self, eta: f64) -> Option<(f64, f64)> {
        if !eta.is_finite() {
            return None;
        }
        let (eta, mu) = match self.link {
            GlmLink::Log => {
                let e = eta.clamp(-ETA_CLIP, ETA_CLIP);
                (e, M::exp(e))
            }
            GlmLink::Logit => {
                let e = eta.clamp(-ETA_CLIP, ETA_CLIP);
                (e, 1.0 / (1.0 + M::exp(-e)))
            }
            GlmLink::CLogLog => {
                let e = eta.clamp(-ETA_CLIP, CLOGLOG_CLIP);
                (e, -M::exp_m1(-M::exp(e)))
            }
            GlmLink::Probit => {
                let e = eta.clamp(-PROBIT_CLIP, PROBIT_CLIP);
                (e, crate::special::norm_cdf(e))
            }
            GlmLink::Inverse if eta > 0.0 => (eta, 1.0 / eta),
            GlmLink::Power if eta > 0.0 => (eta, M::powf(eta, 1.0 / (1.0 - self.power))),
            GlmLink::Identity if self.family == GlmFamily::Binomial => {
                if eta > 0.0 && eta < 1.0 {
                    (eta, eta)
                } else {
                    return None;
                }
            }
            GlmLink::Identity if eta > 0.0 => (eta, eta),
            GlmLink::Sqrt if eta > 0.0 => (eta, eta * eta),
            GlmLink::Inverse | GlmLink::Power | GlmLink::Identity | GlmLink::Sqrt => return None,
        };
        (mu.is_finite() && mu > 0.0).then_some((eta, mu))
    }

    /// The Fisher weight `W = 1/(g'(μ)² V(μ))` at `η` without needing a
    /// target `y`, matching [`Self::working`]'s closed form to the bit;
    /// `None` where the link gives no mean or the weight is not a positive,
    /// finite number.
    #[inline(always)]
    pub fn fisher_weight(&self, eta: f64) -> Option<f64> {
        self.fisher_weight_with::<StdMath>(eta)
    }

    /// [`Self::fisher_weight`] through math provider `M`.
    #[inline(always)]
    pub fn fisher_weight_with<M: FamilyMath>(&self, eta: f64) -> Option<f64> {
        let (eta, mu) = self.mean_with::<M>(eta)?;
        let w = match (self.family, self.link) {
            (GlmFamily::Poisson, GlmLink::Log) => mu,
            (GlmFamily::Gamma, GlmLink::Log) => 1.0,
            (GlmFamily::Gamma, GlmLink::Inverse) => mu * mu,
            (GlmFamily::Binomial, GlmLink::Logit) => {
                let e = M::exp(-eta);
                let one_e = 1.0 + e;
                e / (one_e * one_e)
            }
            (GlmFamily::Tweedie, GlmLink::Log) => M::powf(mu, 2.0 - self.power),
            (GlmFamily::Tweedie, GlmLink::Power) => {
                let q = 1.0 - self.power;
                M::powf(mu, self.power) / (q * q)
            }
            (GlmFamily::NegativeBinomial, GlmLink::Log) => mu / (1.0 + self.power * mu),
            (GlmFamily::Binomial, GlmLink::CLogLog | GlmLink::Probit) => {
                let (d, nu) = self.tail_with::<M>(eta);
                d * d / (mu * nu)
            }
            (GlmFamily::Poisson, GlmLink::Identity) => 1.0 / mu,
            (GlmFamily::Poisson, GlmLink::Sqrt) => 4.0,
            (GlmFamily::Gamma, GlmLink::Identity) => 1.0 / (mu * mu),
            (GlmFamily::Binomial, GlmLink::Identity) => 1.0 / (mu * (1.0 - mu)),
            (GlmFamily::NegativeBinomial, GlmLink::Identity) => {
                1.0 / (mu * (1.0 + self.power * mu))
            }
            (GlmFamily::Tweedie, GlmLink::Identity) if self.power == 3.0 => 1.0 / (mu * mu * mu),
            _ => {
                let d = self.link_deriv_with::<M>(mu);
                let v = self.variance_with::<M>(mu);
                1.0 / (d * d * v)
            }
        };
        (w.is_finite() && w > 0.0).then_some(w)
    }

    /// The working weight and response at `η` for a target `y`: `None`
    /// where the link gives no mean ([`Self::mean`]) or the weight is not
    /// a positive, finite number. Each pair's closed form, with the score
    /// `W (z − η)`:
    ///
    /// ```text
    /// Poisson, log     W = μ          z = η + (y − μ)/μ                    score = y − μ
    /// Gamma, log       W = 1          z = η + (y − μ)/μ                    score = (y − μ)/μ
    /// Gamma, inverse   W = μ²         z = η − (y − μ)/μ²                   score = μ − y
    /// binomial, logit  W = e/(1 + e)² z = η + (y − μ)/W,  e = e^(−η)       score = (y e − (1 − y))/(1 + e)
    /// Tweedie, log     W = μ^(2−p)    z = η + (y − μ)/μ                    score = μ^(1−p) (y − μ)
    /// Tweedie, power   W = μᵖ/q²      z = η + (y − μ) q μ^(q−1),  q = 1 − p  score = (y − μ)/q
    /// ```
    ///
    /// The binomial's weight and score are formed from `e^(−η)`, not from
    /// `1 − μ`, which at `η = 30` is `1e-13` read off 1 and keeps three
    /// digits.
    #[inline(always)]
    pub fn working(&self, eta: f64, y: f64) -> Option<Working> {
        self.working_with::<StdMath>(eta, y)
    }

    /// [`Self::working`] through math provider `M`.
    #[inline(always)]
    pub fn working_with<M: FamilyMath>(&self, eta: f64, y: f64) -> Option<Working> {
        let (eta, mu) = self.mean_with::<M>(eta)?;
        let (w, z, score) = match (self.family, self.link) {
            (GlmFamily::Poisson, GlmLink::Log) => (mu, eta + (y - mu) / mu, y - mu),
            (GlmFamily::Gamma, GlmLink::Log) => {
                let r = (y - mu) / mu;
                (1.0, eta + r, r)
            }
            (GlmFamily::Gamma, GlmLink::Inverse) => (mu * mu, eta - (y - mu) / (mu * mu), mu - y),
            (GlmFamily::Binomial, GlmLink::Logit) => {
                let e = M::exp(-eta);
                let one_e = 1.0 + e;
                let v = e / (one_e * one_e);
                let score = (y * e - (1.0 - y)) / one_e;
                (v, eta + score / v, score)
            }
            (GlmFamily::Tweedie, GlmLink::Log) => (
                M::powf(mu, 2.0 - self.power),
                eta + (y - mu) / mu,
                M::powf(mu, 1.0 - self.power) * (y - mu),
            ),
            (GlmFamily::Tweedie, GlmLink::Power) => {
                let q = 1.0 - self.power;
                (
                    M::powf(mu, self.power) / (q * q),
                    eta + (y - mu) * q * M::powf(mu, q - 1.0),
                    (y - mu) / q,
                )
            }
            (GlmFamily::NegativeBinomial, GlmLink::Log) => {
                let one = 1.0 + self.power * mu;
                (mu / one, eta + (y - mu) / mu, (y - mu) / one)
            }
            (GlmFamily::Binomial, GlmLink::CLogLog | GlmLink::Probit) => {
                // `dμ/dη = d`, `1 − μ = ν`, each from `η` (not from `1 −
                // μ`, which near 1 keeps few digits).
                let (d, nu) = self.tail_with::<M>(eta);
                let v = mu * nu;
                let score = (y - mu) * d / v;
                (d * d / v, eta + (y - mu) / d, score)
            }
            (GlmFamily::Poisson, GlmLink::Identity) => (1.0 / mu, y, (y - mu) / mu),
            (GlmFamily::Poisson, GlmLink::Sqrt) => {
                (4.0, eta + 0.5 * (y - mu) / eta, 2.0 * (y - mu) / eta)
            }
            (GlmFamily::Gamma, GlmLink::Identity) => {
                let m2 = mu * mu;
                (1.0 / m2, y, (y - mu) / m2)
            }
            (GlmFamily::Binomial, GlmLink::Identity) => {
                let v = mu * (1.0 - mu);
                (1.0 / v, y, (y - mu) / v)
            }
            (GlmFamily::NegativeBinomial, GlmLink::Identity) => {
                let v = mu * (1.0 + self.power * mu);
                (1.0 / v, y, (y - mu) / v)
            }
            (GlmFamily::Tweedie, GlmLink::Identity) if self.power == 3.0 => {
                let m3 = mu * mu * mu;
                (1.0 / m3, y, (y - mu) / m3)
            }
            // A pair `check` refuses: the general form.
            _ => {
                let d = self.link_deriv_with::<M>(mu);
                let v = self.variance_with::<M>(mu);
                (1.0 / (d * d * v), eta + (y - mu) * d, (y - mu) / (d * v))
            }
        };
        (w.is_finite() && w > 0.0 && z.is_finite() && score.is_finite()).then_some(Working {
            mu,
            w,
            z,
            eta,
            score,
        })
    }

    /// The unit deviance `d(y, μ)` (the module docs), `0 · ln 0 = 0`.
    ///
    /// Two forms guard the doubles' range, each only where the plain one
    /// fails, so every other deviance keeps its bits: the Gamma's
    /// `ln(y/μ)` is `ln y − ln μ` where `y/μ` underflows to 0 or overflows;
    /// the Tweedie's is formed by logarithms where the plain sum is not
    /// finite or `μ^(1−p)` is below the normal doubles
    /// (`tweedie_deviance_by_logs`), and is the `μ` term alone at `y = 0`.
    /// Either is then `+∞` only where the deviance is past the largest
    /// double.
    #[inline(always)]
    pub fn unit_deviance(&self, y: f64, mu: f64) -> f64 {
        self.unit_deviance_with::<StdMath>(y, mu)
    }

    /// [`Self::unit_deviance`] through math provider `M`.
    #[inline(always)]
    pub fn unit_deviance_with<M: FamilyMath>(&self, y: f64, mu: f64) -> f64 {
        // `y ln(y/m)`, 0 at `y = 0`.
        let xlogy = |y: f64, m: f64| if y == 0.0 { 0.0 } else { y * M::ln(y / m) };
        match self.family {
            GlmFamily::Poisson => 2.0 * (xlogy(y, mu) - (y - mu)),
            GlmFamily::Gamma => {
                let q = y / mu;
                let l = if q > 0.0 && q.is_finite() {
                    M::ln(q)
                } else {
                    M::ln(y) - M::ln(mu)
                };
                2.0 * (-l + (y - mu) / mu)
            }
            GlmFamily::Binomial => 2.0 * (xlogy(y, mu) + xlogy(1.0 - y, 1.0 - mu)),
            // `2 (y ln(y/μ) − (y + 1/α) ln((1 + α y)/(1 + α μ)))`.
            GlmFamily::NegativeBinomial => {
                let a = self.power;
                2.0 * (xlogy(y, mu) - (y + 1.0 / a) * M::ln((1.0 + a * y) / (1.0 + a * mu)))
            }
            GlmFamily::Tweedie => {
                let p = self.power;
                let a = if y > 0.0 {
                    M::powf(y, 2.0 - p) / ((1.0 - p) * (2.0 - p))
                } else {
                    0.0
                };
                let mu_q = M::powf(mu, 1.0 - p);
                let d = 2.0 * (a - y * mu_q / (1.0 - p) + M::powf(mu, 2.0 - p) / (2.0 - p));
                // Below the normal doubles `μ^(1−p)` has lost its digits, or
                // is 0, and `y` times it with them.
                if d.is_finite() && mu_q >= f64::MIN_POSITIVE {
                    return d;
                }
                if y == 0.0 {
                    // The third term alone, without `0 · μ^(1−p)`.
                    return 2.0 * M::powf(mu, 2.0 - p) / (2.0 - p);
                }
                tweedie_deviance_by_logs::<M>(p, y, mu)
            }
        }
    }

    /// Under the probit and the complementary log-log, `dμ/dη` and `1 − μ`
    /// at `η` (already clipped), each formed from `η`: `φ(η)` and `Φ(−η)`;
    /// `e^η e^(−e^η)` and `e^(−e^η)`.
    #[inline(always)]
    fn tail_with<M: FamilyMath>(&self, eta: f64) -> (f64, f64) {
        match self.link {
            GlmLink::Probit => (normal_pdf::<M>(eta), crate::special::norm_cdf(-eta)),
            _ => {
                let e = M::exp(eta);
                let nu = M::exp(-e);
                (e * nu, nu)
            }
        }
    }

    /// The start of a batch fit's intercept: `g` at the weighted mean of
    /// the targets, held inside the family's open range where the mean is
    /// at its edge (all zeros, all ones), so `g` is finite.
    #[inline(always)]
    pub fn start_eta(&self, ybar: f64) -> f64 {
        self.start_eta_with::<StdMath>(ybar)
    }

    /// [`Self::start_eta`] through math provider `M`.
    #[inline(always)]
    pub fn start_eta_with<M: FamilyMath>(&self, ybar: f64) -> f64 {
        let m = match self.family {
            GlmFamily::Binomial => ybar.clamp(1e-12, 1.0 - 1e-12),
            _ => ybar.max(1e-12),
        };
        self.link_with::<M>(m)
    }
}

/// The Tweedie deviance at a positive `y`, formed by logarithms, for where a
/// term of the plain sum leaves the doubles and the deviance need not. With `l = ln(y/μ)`, `r = 2 − p` and `q = p − 1`
///
/// ```text
/// d = 2 μ^r B / q,   B = (e^l − 1) − (e^(r l) − 1)/r
/// ```
///
/// `B` is 0 at the mean and above it beside. Where a part of `B` is past the
/// largest double, `ln B` is read off the greatest of its exponentials:
///
/// ```text
/// l < 0:           B = e^(r l)/(−r)              (only for r < 0), and μ^r e^(r l) = y^r
/// l > 0, r < 0:    B = e^l                       and μ^r e^l = y μ^(−q)
/// l > 0, r > 0:    B = e^l (1 − q − e^(−q l))/r
/// ```
///
/// each to a part in `e^709`.
#[cold]
#[inline(never)]
fn tweedie_deviance_by_logs<M: FamilyMath>(p: f64, y: f64, mu: f64) -> f64 {
    let (r, q) = (2.0 - p, p - 1.0);
    let ratio = y / mu;
    let l = if (ratio - 1.0).abs() <= 0.5 {
        M::ln_1p((y - mu) / mu)
    } else if ratio >= f64::MIN_POSITIVE && ratio.is_finite() {
        M::ln(ratio)
    } else {
        // Past the doubles, or below the normal ones with its digits lost.
        M::ln(y) - M::ln(mu)
    };
    let b = M::exp_m1(l) - M::exp_m1(r * l) / r;
    let ln_mu_b = if b.is_finite() {
        if b <= 0.0 {
            // The mean itself, to the doubles.
            return 0.0;
        }
        r * M::ln(mu) + M::ln(b)
    } else if l < 0.0 {
        r * M::ln(y) - M::ln(-r)
    } else {
        let ln_e = M::ln(y) - q * M::ln(mu);
        if r < 0.0 {
            ln_e
        } else {
            ln_e + M::ln(-M::exp_m1(-q * l) - q) - M::ln(r)
        }
    };
    M::exp(std::f64::consts::LN_2 + ln_mu_b - M::ln(q))
}

/// The standard normal density `φ(z) = e^(−z²/2)/√(2π)`.
#[inline(always)]
fn normal_pdf<M: FamilyMath>(z: f64) -> f64 {
    M::exp(-0.5 * z * z)
        * (0.5 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2)
}

#[cfg(test)]
#[path = "family_link_tests.rs"]
mod link_tests;

#[cfg(test)]
#[path = "family_ends_tests.rs"]
mod ends_tests;

#[cfg(test)]
#[path = "family_range_tests.rs"]
pub(crate) mod range_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn fam(family: GlmFamily, link: GlmLink, p: f64) -> Family {
        Family::new("glm", family, link, p).unwrap()
    }

    fn every() -> Vec<Family> {
        vec![
            fam(GlmFamily::Poisson, GlmLink::Log, 0.0),
            fam(GlmFamily::Gamma, GlmLink::Log, 0.0),
            fam(GlmFamily::Gamma, GlmLink::Inverse, 0.0),
            fam(GlmFamily::Binomial, GlmLink::Logit, 0.0),
            fam(GlmFamily::Tweedie, GlmLink::Log, 1.5),
            fam(GlmFamily::Tweedie, GlmLink::Power, 1.5),
            fam(GlmFamily::Tweedie, GlmLink::Log, 2.5),
            fam(GlmFamily::Tweedie, GlmLink::Power, 3.0),
            fam(GlmFamily::Binomial, GlmLink::Probit, 0.0),
            fam(GlmFamily::Binomial, GlmLink::CLogLog, 0.0),
            fam(GlmFamily::NegativeBinomial, GlmLink::Log, 0.7),
            fam(GlmFamily::Poisson, GlmLink::Identity, 0.0),
            fam(GlmFamily::Poisson, GlmLink::Sqrt, 0.0),
            fam(GlmFamily::Gamma, GlmLink::Identity, 0.0),
            fam(GlmFamily::Binomial, GlmLink::Identity, 0.0),
            fam(GlmFamily::NegativeBinomial, GlmLink::Identity, 0.7),
            fam(GlmFamily::Tweedie, GlmLink::Identity, 3.0),
        ]
    }

    /// **The probit's and the complementary log-log's tails keep their
    /// digits**: at each clip the weight and the score are positive and
    /// finite and the mean is within `1e-12` of its bound, the weight formed
    /// from `η` matching `φ(η)²/(Φ(η) Φ(−η))` (the probit's, from `erfc`) to
    /// `1e-12`; and a negative binomial's `α` must be above 0 and finite.
    #[test]
    fn the_new_links_tails_keep_their_digits() {
        let probit = fam(GlmFamily::Binomial, GlmLink::Probit, 0.0);
        let cloglog = fam(GlmFamily::Binomial, GlmLink::CLogLog, 0.0);
        for (f, (lo, hi)) in [
            (probit, (-PROBIT_CLIP, PROBIT_CLIP)),
            (cloglog, (-ETA_CLIP, CLOGLOG_CLIP)),
        ] {
            assert_eq!(f.link.clip(), (lo, hi));
            for eta in [lo, hi, lo - 5.0, hi + 5.0] {
                for y in [0.0, 1.0] {
                    let wk = f.working(eta, y).unwrap();
                    assert!(wk.w > 0.0 && wk.w.is_finite(), "{f:?} at {eta}");
                    assert!(wk.score.is_finite(), "{f:?} at {eta}");
                    assert!(wk.eta == eta.clamp(lo, hi), "{f:?} at {eta}");
                }
            }
            let at_hi = f.mean(hi).unwrap().1;
            assert!(1.0 - at_hi < 1e-12 && at_hi < 1.0, "{f:?}: {at_hi}");
        }
        for eta in [-7.0_f64, -2.0, 0.0, 1.5, 7.0] {
            let phi = (-0.5 * eta * eta).exp() / (2.0 * std::f64::consts::PI).sqrt();
            let lower = 0.5 * libm::erfc(-eta / 2f64.sqrt());
            let upper = 0.5 * libm::erfc(eta / 2f64.sqrt());
            let want = phi * phi / (lower * upper);
            let got = probit.fisher_weight(eta).unwrap();
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "probit at {eta}: {got} vs {want}"
            );
        }
        for a in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let e = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Log, a).unwrap_err();
            assert!(e.contains("alpha must be above 0"), "{e}");
        }
        assert!(Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Logit, 1.0).is_err());
    }

    /// Each closed form of `working` is the general `W = 1/(g'² V)`, with
    /// `z = η` plus `(y − μ) g'`, from the family's own variance and link
    /// derivative, and `g(μ)` gives back the `η` the mean was formed at. The two sides share
    /// the libm calls only through `μ`, so they agree to a few ulps of the
    /// terms: 1e-13 relative covers the powf and the divisions.
    #[test]
    fn the_closed_forms_are_the_general_ones() {
        for f in every() {
            for &eta in &[0.05, 0.3, 1.2, 2.5] {
                let eta = if f.link.defined_at_zero() {
                    eta - 0.6
                } else if f.family == GlmFamily::Binomial && f.link == GlmLink::Identity {
                    eta * 0.35
                } else {
                    eta
                };
                let y = if f.family == GlmFamily::Binomial {
                    0.3
                } else {
                    1.7
                };
                let wk = f.working(eta, y).unwrap();
                let d = f.link_deriv(wk.mu);
                let w = 1.0 / (d * d * f.variance(wk.mu));
                let z = eta + (y - wk.mu) * d;
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-13 * (1.0 + b.abs());
                assert!(close(wk.w, w), "{f:?} at {eta}: W {} vs {w}", wk.w);
                assert!(close(wk.z, z), "{f:?} at {eta}: z {} vs {z}", wk.z);
                assert!(close(f.link(wk.mu), eta), "{f:?}: g(μ) {}", f.link(wk.mu));
            }
        }
    }

    /// The unit deviance is 0 at `μ = y` and its derivative in `μ` is
    /// `−2 (y − μ)/V(μ)`, the definition of a family's deviance: checked by
    /// a central difference, whose error at a step of 1e-6 is below 1e-8 of
    /// the derivative's size for these smooth functions.
    #[test]
    fn the_deviance_is_the_familys() {
        for f in every() {
            let y = if f.family == GlmFamily::Binomial {
                0.3
            } else {
                1.7
            };
            assert!(f.unit_deviance(y, y).abs() < 1e-14, "{f:?}");
            for &mu in &[0.2, 0.45, 0.8] {
                let mu = if f.family == GlmFamily::Binomial {
                    mu
                } else {
                    mu * 4.0
                };
                let h = 1e-6;
                let num = (f.unit_deviance(y, mu + h) - f.unit_deviance(y, mu - h)) / (2.0 * h);
                let want = -2.0 * (y - mu) / f.variance(mu);
                assert!(
                    (num - want).abs() < 1e-7 * (1.0 + want.abs()),
                    "{f:?} at μ {mu}: {num} vs {want}"
                );
            }
        }
    }

    #[test]
    fn a_link_the_family_does_not_take_is_refused_by_name() {
        let e = Family::new("glm", GlmFamily::Binomial, GlmLink::Log, 0.0).unwrap_err();
        assert!(
            e.contains("takes the link logit") && e.contains("below 1"),
            "{e}"
        );
        let e = Family::new("glm", GlmFamily::Poisson, GlmLink::Inverse, 0.0).unwrap_err();
        assert!(e.contains("poisson family takes the link log"), "{e}");
        let e = Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 1.5).unwrap_err();
        assert!(e.contains("var_power = 3"), "{e}");
        let e = Family::new("glm", GlmFamily::Gamma, GlmLink::Sqrt, 0.0).unwrap_err();
        assert!(e.contains("gamma family takes the link log"), "{e}");
        Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap();
        for p in [1.0, 2.0, 0.5, f64::NAN, f64::INFINITY] {
            let e = Family::new("glm", GlmFamily::Tweedie, GlmLink::Log, p).unwrap_err();
            assert!(e.contains("var_power must be above 1"), "{p}: {e}");
        }
        // The power is the Tweedie family's alone.
        Family::new("glm", GlmFamily::Gamma, GlmLink::Log, f64::NAN).unwrap();
    }

    #[test]
    fn the_support_is_the_familys() {
        let p = fam(GlmFamily::Poisson, GlmLink::Log, 0.0);
        assert!(p.takes(0.0) && p.takes(-0.0) && p.takes(3.0) && !p.takes(-1e-300));
        let g = fam(GlmFamily::Gamma, GlmLink::Log, 0.0);
        assert!(!g.takes(0.0) && g.takes(1e-300));
        let b = fam(GlmFamily::Binomial, GlmLink::Logit, 0.0);
        assert!(b.takes(0.0) && b.takes(1.0) && b.takes(0.5) && !b.takes(1.0 + 1e-15));
        let t = fam(GlmFamily::Tweedie, GlmLink::Log, 1.5);
        assert!(t.takes(0.0) && !t.takes(-1.0));
        let t = fam(GlmFamily::Tweedie, GlmLink::Log, 2.5);
        assert!(!t.takes(0.0) && t.takes(2.0));
    }

    /// The log and logit clip `η`; the inverse and power links give no
    /// mean at `η ≤ 0`, and none of the four at an `η` that is not finite.
    #[test]
    fn the_mean_is_clipped_or_withheld() {
        let p = fam(GlmFamily::Poisson, GlmLink::Log, 0.0);
        assert_eq!(p.mean(50.0), Some((ETA_CLIP, ETA_CLIP.exp())));
        assert_eq!(p.mean(-50.0), Some((-ETA_CLIP, (-ETA_CLIP).exp())));
        let b = fam(GlmFamily::Binomial, GlmLink::Logit, 0.0);
        let (_, mu) = b.mean(1e3).unwrap();
        assert!(mu < 1.0 && b.working(1e3, 1.0).unwrap().w > 0.0);
        for f in [
            fam(GlmFamily::Gamma, GlmLink::Inverse, 0.0),
            fam(GlmFamily::Tweedie, GlmLink::Power, 1.5),
            fam(GlmFamily::Poisson, GlmLink::Identity, 0.0),
            fam(GlmFamily::Poisson, GlmLink::Sqrt, 0.0),
            fam(GlmFamily::Gamma, GlmLink::Identity, 0.0),
            fam(GlmFamily::NegativeBinomial, GlmLink::Identity, 0.5),
            fam(GlmFamily::Tweedie, GlmLink::Identity, 3.0),
        ] {
            assert!(f.mean(0.0).is_none() && f.mean(-1.0).is_none(), "{f:?}");
            assert!(f.working(-1.0, 1.0).is_none(), "{f:?}");
            assert!(f.mean(0.5).is_some(), "{f:?}");
        }
        let bid = fam(GlmFamily::Binomial, GlmLink::Identity, 0.0);
        assert!(bid.mean(0.0).is_none() && bid.mean(-0.1).is_none());
        assert!(bid.mean(1.0).is_none() && bid.mean(1.5).is_none());
        assert_eq!(bid.mean(0.4), Some((0.4, 0.4)));
        assert!(bid.working(1.0, 0.5).is_none() && bid.working(0.0, 0.5).is_none());
        for f in every() {
            assert!(f.mean(f64::NAN).is_none() && f.mean(f64::INFINITY).is_none());
        }
    }

    #[test]
    fn the_start_is_the_links_value_at_the_mean() {
        let b = fam(GlmFamily::Binomial, GlmLink::Logit, 0.0);
        assert!(b.start_eta(0.0).is_finite() && b.start_eta(1.0).is_finite());
        assert_eq!(b.start_eta(0.5), 0.0);
        let p = fam(GlmFamily::Poisson, GlmLink::Log, 0.0);
        assert!(p.start_eta(0.0).is_finite());
        assert_eq!(p.start_eta(1.0), 0.0);
        let g = fam(GlmFamily::Gamma, GlmLink::Inverse, 0.0);
        assert_eq!(g.start_eta(4.0), 0.25);
    }

    /// The family's default link is the logit for the binomial and the log
    /// for each of the others.
    #[test]
    fn the_default_link_is_the_canonical_one_for_the_binomial_alone() {
        assert_eq!(GlmFamily::Binomial.default_link(), GlmLink::Logit);
        for f in [GlmFamily::Poisson, GlmFamily::Gamma, GlmFamily::Tweedie] {
            assert_eq!(f.default_link(), GlmLink::Log, "{f:?}");
        }
    }

    /// The words a refusal gives for a target outside the support, by
    /// family, and for a Tweedie power either side of 2.
    #[test]
    fn the_support_is_said_in_the_familys_words() {
        let say = |family, link, p| fam(family, link, p).support();
        assert_eq!(
            say(GlmFamily::Poisson, GlmLink::Log, 0.0),
            "a count, which is never negative"
        );
        assert_eq!(
            say(GlmFamily::Gamma, GlmLink::Log, 0.0),
            "a positive amount, above 0"
        );
        assert_eq!(
            say(GlmFamily::Binomial, GlmLink::Logit, 0.0),
            "a proportion, from 0 to 1"
        );
        assert_eq!(
            say(GlmFamily::Tweedie, GlmLink::Log, 1.5),
            "an amount, which is never negative"
        );
        assert_eq!(
            say(GlmFamily::Tweedie, GlmLink::Log, 2.5),
            "a positive amount, above 0, at a var_power above 2"
        );
        assert_eq!(
            say(GlmFamily::Tweedie, GlmLink::Power, 3.0),
            "a positive amount, above 0, at a var_power above 2"
        );
    }

    /// A mean is a positive, finite number or none: the inverse link's
    /// `1/η` is infinite at a subnormal `η`, and the power link's `η^(1/(1
    /// − p))` underflows to 0 at a huge one (`p = 1.5`: `η⁻²`); neither is
    /// a mean, beside the ordinary `η` that gives one.
    #[test]
    fn a_mean_that_is_infinite_or_zero_is_none() {
        let inv = fam(GlmFamily::Gamma, GlmLink::Inverse, 0.0);
        assert_eq!(inv.mean(0.5), Some((0.5, 2.0)));
        assert!(
            (1.0 / std::hint::black_box(1e-320_f64)).is_infinite(),
            "the premise: 1/η overflows"
        );
        assert!(inv.mean(1e-320).is_none());
        let pow = fam(GlmFamily::Tweedie, GlmLink::Power, 1.5);
        assert_eq!(pow.mean(2.0), Some((2.0, 0.25)));
        assert_eq!(1e200_f64.powf(-2.0), 0.0, "the premise: η⁻² underflows");
        assert!(pow.mean(1e200).is_none());
    }

    /// Each pair's closed form is the table in [`Family::working`]'s docs,
    /// to the bit: the same arithmetic, not the general form's, whose
    /// divisions round differently.
    #[test]
    fn each_closed_form_is_its_tables_row() {
        for &eta in &[0.05_f64, 0.3, 1.2, 2.5] {
            let (y, e): (f64, f64) = (1.7, eta - 0.6);
            let f = fam(GlmFamily::Poisson, GlmLink::Log, 0.0);
            let mu = e.exp();
            let wk = f.working(e, y).unwrap();
            assert_eq!(wk.w.to_bits(), mu.to_bits(), "Poisson W at {e}");
            assert_eq!(wk.z.to_bits(), (e + (y - mu) / mu).to_bits(), "Poisson z");
            assert_eq!(wk.score.to_bits(), (y - mu).to_bits(), "Poisson score");

            let f = fam(GlmFamily::Gamma, GlmLink::Log, 0.0);
            let wk = f.working(e, y).unwrap();
            assert_eq!(wk.w, 1.0, "Gamma log W");
            assert_eq!(wk.z.to_bits(), (e + (y - mu) / mu).to_bits(), "Gamma z");
            assert_eq!(wk.score.to_bits(), ((y - mu) / mu).to_bits(), "Gamma score");

            let f = fam(GlmFamily::Gamma, GlmLink::Inverse, 0.0);
            let mu = 1.0 / eta;
            let wk = f.working(eta, y).unwrap();
            assert_eq!(wk.w.to_bits(), (mu * mu).to_bits(), "Gamma inverse W");
            assert_eq!(
                wk.z.to_bits(),
                (eta - (y - mu) / (mu * mu)).to_bits(),
                "Gamma inverse z at {eta}"
            );
            assert_eq!(
                wk.score.to_bits(),
                (mu - y).to_bits(),
                "Gamma inverse score"
            );

            let f = fam(GlmFamily::Binomial, GlmLink::Logit, 0.0);
            let ex = (-e).exp();
            let mu = 1.0 / (1.0 + ex);
            let v = ex / ((1.0 + ex) * (1.0 + ex));
            let score = (0.3 * ex - 0.7) / (1.0 + ex);
            let wk = f.working(e, 0.3).unwrap();
            assert_eq!(wk.mu.to_bits(), mu.to_bits(), "binomial mu");
            assert_eq!(wk.w.to_bits(), v.to_bits(), "binomial W");
            assert_eq!(wk.score.to_bits(), score.to_bits(), "binomial score");
            assert_eq!(wk.z.to_bits(), (e + score / v).to_bits(), "binomial z");
            // The same numbers as the textbook forms, to rounding.
            assert!((v - mu * (1.0 - mu)).abs() <= 4.0 * f64::EPSILON * v);
            assert!((score - (0.3 - mu)).abs() <= 8.0 * f64::EPSILON);

            let p = 1.5;
            let f = fam(GlmFamily::Tweedie, GlmLink::Log, p);
            let mu = e.exp();
            let wk = f.working(e, y).unwrap();
            assert_eq!(wk.w.to_bits(), mu.powf(2.0 - p).to_bits(), "Tweedie log W");
            assert_eq!(wk.z.to_bits(), (e + (y - mu) / mu).to_bits(), "Tweedie z");
            assert_eq!(
                wk.score.to_bits(),
                (mu.powf(1.0 - p) * (y - mu)).to_bits(),
                "Tweedie score"
            );

            let f = fam(GlmFamily::Tweedie, GlmLink::Power, p);
            let (q, mu) = (1.0 - p, eta.powf(1.0 / (1.0 - p)));
            let wk = f.working(eta, y).unwrap();
            assert_eq!(wk.w.to_bits(), (mu.powf(p) / (q * q)).to_bits(), "power W");
            assert_eq!(
                wk.z.to_bits(),
                (eta + (y - mu) * q * mu.powf(q - 1.0)).to_bits(),
                "power z at {eta}"
            );
            assert_eq!(wk.score.to_bits(), ((y - mu) / q).to_bits(), "power score");
        }
    }

    /// A pair `check` refuses (here a Poisson family under the inverse
    /// link, built as a literal) gets the general form `W = 1/(g'² V)`,
    /// `z = η + (y − μ) g'`, score `(y − μ)/(g' V)`. At `η = 1/2`, `μ = 2`,
    /// `g' = −1/4`, `V = 2`: `W = 8`, `z = 1/2 − 1/4` and the score −2 at `y
    /// = 3`; every number is exact.
    #[test]
    fn a_pair_the_family_refuses_gets_the_general_form() {
        let f = Family {
            family: GlmFamily::Poisson,
            link: GlmLink::Inverse,
            power: 0.0,
        };
        let wk = f.working(0.5, 3.0).unwrap();
        assert_eq!((wk.mu, wk.w, wk.z, wk.eta), (2.0, 8.0, 0.25, 0.5));
        // `(y − μ)/(g' V) = 1/(−1/2)`.
        assert_eq!(wk.score, -2.0);
    }

    /// A weight that is 0, infinite or not a number, or a response that is
    /// not finite, gives no working pair, where the mean itself is fine:
    /// the Tweedie family at `p = 100` has `W = μ⁻⁹⁸`, which underflows at
    /// `η = 30` and overflows at `η = −30`, with the response finite.
    #[test]
    fn a_weight_or_response_that_is_not_a_number_to_learn_from_is_none() {
        let t = fam(GlmFamily::Tweedie, GlmLink::Log, 100.0);
        for eta in [30.0, -30.0] {
            let mu = t.mean(eta).unwrap().1;
            let w = mu.powf(2.0 - 100.0);
            let z = eta + (1.0 - mu) / mu;
            assert!(z.is_finite() && !(w.is_finite() && w > 0.0), "η {eta}: {w}");
            assert!(t.working(eta, 1.0).is_none(), "η {eta}");
        }
        let p = fam(GlmFamily::Poisson, GlmLink::Log, 0.0);
        assert!(p.working(0.4, 2.0).is_some());
        assert!(p.working(0.4, f64::INFINITY).is_none());
        assert!(p.working(0.4, f64::NAN).is_none());
    }

    /// The Tweedie deviance's first term is 0 at `y = 0`, the convention
    /// `0 · ln 0 = 0` carries over: at `p = 3`, `μ = 2` the deviance is
    /// `2 μ^(2−p)/(2−p) = −1`, not the infinity `0^(2−p)` would give.
    #[test]
    fn the_tweedie_deviance_drops_its_first_term_at_zero() {
        let t = fam(GlmFamily::Tweedie, GlmLink::Log, 3.0);
        assert_eq!(t.unit_deviance(0.0, 2.0), -1.0);
    }

    /// `inv_link_deriv_with` is `1 / link_deriv_with` for every family and
    /// link, under both `StdMath` and `LibmMath`, and `LibmMath` agrees with
    /// `StdMath` to rounding.
    #[test]
    fn libm_math_matches_std_math_and_inv_link_deriv() {
        for f in every() {
            for &raw in &[0.05_f64, 0.3, 1.2, 2.5] {
                let eta = if f.link.defined_at_zero() {
                    raw - 0.6
                } else if f.family == GlmFamily::Binomial && f.link == GlmLink::Identity {
                    raw * 0.35
                } else {
                    raw
                };
                let (e_std, mu_std) = f.mean_with::<StdMath>(eta).unwrap();
                let (e_lib, mu_lib) = f.mean_with::<LibmMath>(eta).unwrap();
                assert_eq!(e_std, e_lib);
                assert!(
                    (mu_std - mu_lib).abs() <= 1e-14 * (1.0 + mu_std.abs()),
                    "{f:?} at {eta}: mean {mu_std} vs {mu_lib}"
                );
                let v_std = f.variance_with::<StdMath>(mu_lib);
                let v_lib = f.variance_with::<LibmMath>(mu_lib);
                assert!(
                    (v_std - v_lib).abs() <= 1e-14 * (1.0 + v_std.abs()),
                    "{f:?}: var {v_std} vs {v_lib}"
                );
                let dm = f.inv_link_deriv_with::<LibmMath>(mu_lib);
                let recip = 1.0 / f.link_deriv_with::<LibmMath>(mu_lib);
                assert!(
                    (dm - recip).abs() <= 1e-14 * (1.0 + recip.abs()),
                    "{f:?}: dmu/deta {dm} vs 1/g' {recip}"
                );
            }
        }
    }

    /// Every generic `*_with<M>` method in `family.rs` calls only `M`'s
    /// transcendentals: platform math calls appear solely inside `StdMath`.
    #[test]
    fn generic_family_calls_no_platform_math_outside_std_math() {
        let src = include_str!("family.rs");
        let code = src.split("#[cfg(test)]").next().unwrap();
        // Strip the `impl FamilyMath for StdMath { ... }` block and comments.
        let (before, rest) = code
            .split_once("impl FamilyMath for StdMath")
            .expect("StdMath impl");
        let after = rest
            .split_once("pub struct LibmMath;")
            .expect("LibmMath follows StdMath")
            .1;
        let checked: String = format!("{before}\n{after}")
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let platform = [
            ".ln(", ".ln_1p(", ".log(", ".log2(", ".log10(", ".exp(", ".exp2(", ".exp_m1(",
            ".powf(", ".powi(", ".sin(", ".cos(", ".tan(", "f64::ln", "f64::exp", "f64::pow",
        ];
        for call in platform {
            assert!(
                !checked.contains(call),
                "family.rs calls `{call}` outside `StdMath`"
            );
        }
    }

    /// The score is the slope in `η` of the row's log likelihood,
    /// `−d(y, μ(η))/2`, and the Fisher weight under the negative binomial's
    /// log link and every other closed form is the one `working` gives
    /// where the two agree by definition: a central difference at 1e-6 is
    /// within 1e-7 of the slope for these smooth functions.
    #[test]
    fn the_score_is_the_slope_of_the_deviance() {
        for f in every() {
            let y = if f.family == GlmFamily::Binomial {
                0.3
            } else {
                1.7
            };
            let eta = if f.family == GlmFamily::Binomial && f.link == GlmLink::Identity {
                0.45
            } else if f.link.defined_at_zero() {
                0.4
            } else {
                1.2
            };
            let d = |eta: f64| f.unit_deviance(y, f.mean(eta).unwrap().1);
            let h = 1e-6;
            let want = -(d(eta + h) - d(eta - h)) / (4.0 * h);
            let got = f.working(eta, y).unwrap().score;
            assert!(
                (got - want).abs() < 1e-7 * (1.0 + want.abs()),
                "{f:?}: {got} vs {want}"
            );
        }
    }

    /// The negative binomial's log link takes its closed forms,
    /// `W = μ/(1 + αμ)` with `z = η + (y − μ)/μ`, for the working weight
    /// and the Fisher weight alike, to the bit.
    #[test]
    fn the_negative_binomials_closed_forms_are_taken() {
        let a = 0.7;
        let f = fam(GlmFamily::NegativeBinomial, GlmLink::Log, a);
        for i in 0..40 {
            let eta = -2.0 + 0.1 * f64::from(i);
            let mu = eta.exp();
            let w = mu / (1.0 + a * mu);
            assert_eq!(
                f.fisher_weight(eta).unwrap().to_bits(),
                w.to_bits(),
                "{eta}"
            );
            let wk = f.working(eta, 1.7).unwrap();
            assert_eq!(wk.w.to_bits(), w.to_bits(), "{eta}");
            assert_eq!(wk.z.to_bits(), (eta + (1.7 - mu) / mu).to_bits(), "{eta}");
        }
    }

    /// The Gamma's deviance takes `ln(y/μ)` where the ratio is a number a
    /// logarithm reads, to the bit, and `ln y − ln μ` where it underflows.
    #[test]
    fn the_gammas_deviance_guards_a_ratio_out_of_range() {
        let f = fam(GlmFamily::Gamma, GlmLink::Log, 0.0);
        for i in 1..60 {
            let (y, mu) = (1.7, 0.05 * f64::from(i));
            let want = 2.0 * (-(y / mu).ln() + (y - mu) / mu);
            assert_eq!(f.unit_deviance(y, mu).to_bits(), want.to_bits(), "{mu}");
        }
        // `y/μ = 1e-600` is 0: `−ln y + ln μ = 600 ln 10`.
        let got = f.unit_deviance(1e-300, 1e300);
        let want = 2.0 * (600.0 * std::f64::consts::LN_10 - 1.0);
        assert!((got - want).abs() < 1e-12 * want, "{got}");
    }

    /// Where the Tweedie deviance's two terms in `μ` are each past the
    /// largest double, it is formed from their factor: `+∞` here.
    #[test]
    fn the_tweedie_deviance_past_the_doubles_is_infinite() {
        let f = fam(GlmFamily::Tweedie, GlmLink::Log, 30.0);
        let mu = (-30.0_f64).exp();
        assert_eq!(f.unit_deviance(1.0, mu), f64::INFINITY);
    }

    #[test]
    fn the_portable_logarithm_is_the_natural_one() {
        assert_eq!(<LibmMath as FamilyMath>::ln(2.0), std::f64::consts::LN_2);
        assert_eq!(<LibmMath as FamilyMath>::ln(1.0), 0.0);
    }
}

#[cfg(test)]
#[path = "family_deviance_tests.rs"]
mod deviance_tests;
