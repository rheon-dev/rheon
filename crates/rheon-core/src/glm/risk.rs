//! The logit gate on the probability's own scale ([`GlmSeGate::Probability`],
//! docs/PLAN.md task 864).
//!
//! The default gate withholds a row whose log-odds has a standard error `s`
//! above `max_se`. A probability near 0 or 1 hardly moves with its log-odds,
//! so such a row's probability can be well determined where its log-odds is
//! not. Under this setting a row past `max_se` is judged by the expected
//! error of its probability instead:
//!
//! ```text
//! serve  iff  s <= max_se   or   R(eta, mu, s) <= R(0, 0, max_se)
//! R(eta, mu, s) = E[KL(F(Z) || F(eta))],   Z ~ N(mu, s²),   F the logistic
//! ```
//!
//! the expected excess log loss, in nats, of serving `F(eta)` when the true
//! log-odds is `Z`: 0.0937 at the limit's default of 1.
//!
//! **The shrinkage.** Centred on the prediction itself, `mu = eta`, the rule
//! takes an extreme log-odds at its word, and the extreme ones of a thin fit
//! are mostly its error. So `mu` pulls the prediction toward the target's
//! recent mean log-odds, by the share of the predictions' spread that their
//! standard errors do not account for (the empirical-Bayes estimate for
//! means of unequal known variances):
//!
//! ```text
//! m = A1/A0,  c = max(0, 1 − A0/A2),  mu = m + c (eta − m)
//! A0 ← λ A0 + w,  A1 ← λ A1 + w eta,  A2 ← λ A2 + w z²,  z = (eta − m)/s
//! ```
//!
//! `m` in `z` is the mean of the rows before (`z = 0` on the first, which has
//! none). All three sums are of the first degree in the weights, so no
//! factor on every weight moves `m` or `c`. With no row in the sums the rule
//! has no mean to pull toward and serves by `max_se` alone.
//!
//! **Which rows enter.** The rows that teach the target (weight above 0, the
//! target present and in the family's support), each at the weight it is
//! learned at, and only where the fit before it gave a reading: not while the
//! level waits, on a step cut short, on a start fallen back, on the row a
//! target starts again at, nor off a feature of no spread. Whether the row
//! was served, and the `min_weight` floor, do not enter. `eta` and `s` are
//! read before the row's target, as its prediction is; a row learned after it
//! was predicted is read at the fit that learns it. Every other row ages
//! the sums or leaves them, as it does the target's weight.
//!
//! **The integral** has no closed form. With `A` the softplus and `H` the
//! Bernoulli entropy, `KL = A(eta) − eta F(z) − H(z)`, and `F = Φ(z/c) + D`
//! with `D` and `H` falling as `e^−|z|`. So past `s = 1`
//!
//! ```text
//! R = A(eta) − eta Φ(mu/√(c² + s²)) − h Σ_k φ_s(kh − mu) [eta D(kh) + H(kh)]
//! ```
//!
//! on a fixed grid of step `h = 1/2`, tabled once, where the trapezoid rule's
//! error is about `e^(−2π²/h + π²/(2s²))`. Below 1 the normal is narrower
//! than the grid, and the nodes move with it, `z = mu + s t` at the same
//! step in `t`, whose error is about `e^(−2π²/(s h) + π²/(2s²))`. Against
//! quadrature at 30 digits over `|eta|, |mu| <= 30` and `s` from 0.01 to 1e6
//! each is within 3e-14 of `1 + R`, and below 1, where a small `max_se`
//! makes the limit itself small, within 1e-12 of `R` (`risk_tests.rs`).
//!
//! `Φ` is the `libm` crate's `erfc`, a special function with no platform
//! counterpart.

use super::*;

/// What a `glm`'s gate under the logit link compares with
/// [`GlmCfg::max_se`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmSeGate {
    /// The standard error of the log-odds.
    #[default]
    LogOdds,
    /// The expected error of the probability, where the log-odds' standard
    /// error is past the limit.
    Probability,
}

impl GlmSeGate {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// `[A0, A1, A2]` a target.
pub(super) const RISK_SUMS: usize = 3;

/// The step of both quadratures.
const STEP: f64 = 0.5;
/// The tables' nodes, `0, h, …, 40`: `H(40)` is 2e-16.
const NODES: usize = 81;
/// The scale of the normal distribution function taken out of the logistic.
const PROBIT: f64 = 1.7;
/// Standard deviations a node may lie from the mean: `φ(8.5)` is 8e-17.
const REACH: f64 = 8.5;

#[inline]
fn softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

/// `Φ(x)`.
#[inline]
fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// `(D, H)` at the nodes `k h`, `k >= 0`: `D` is odd and `H` even.
fn tables() -> &'static [(f64, f64); NODES] {
    static TABLES: std::sync::OnceLock<[(f64, f64); NODES]> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        std::array::from_fn(|k| {
            let z = k as f64 * STEP;
            // `1 − F(z)`, and `D` as a difference of upper tails.
            let q = (-z).exp() / (1.0 + (-z).exp());
            (norm_cdf(-z / PROBIT) - q, softplus(-z) + z * q)
        })
    })
}

/// `R(eta, mu, s) = E[KL(F(Z) || F(eta))]`, `Z ~ N(mu, s²)`, in nats (the
/// module docs): `s` above 0 and finite.
pub(super) fn risk(eta: f64, mu: f64, s: f64) -> f64 {
    if s < 1.0 {
        narrow(eta, mu, s)
    } else {
        wide(eta, mu, s)
    }
}

/// [`risk`] on nodes that move with the normal, for `s` below 1.
pub(super) fn narrow(eta: f64, mu: f64, s: f64) -> f64 {
    // `KL` is unchanged with both signs turned: `q = F(eta) <= 1/2` keeps
    // `1 + q (e^d − 1)` away from 0.
    let (eta, mu) = if eta > 0.0 { (-eta, -mu) } else { (eta, mu) };
    let q = eta.exp() / (1.0 + eta.exp());
    let at = |t: f64| {
        let z = mu + s * t;
        let d = z - eta;
        let p = 1.0 / (1.0 + (-z).exp());
        (-0.5 * t * t).exp() * (p * d - (q * d.exp_m1()).ln_1p())
    };
    let n = (REACH / STEP) as u32;
    let sum: f64 = (1..=n)
        .rev()
        .map(|k| {
            let t = f64::from(k) * STEP;
            at(t) + at(-t)
        })
        .sum();
    (sum + at(0.0)) * STEP / std::f64::consts::TAU.sqrt()
}

/// [`risk`] on the tabled nodes, for `s` of 1 and above.
pub(super) fn wide(eta: f64, mu: f64, s: f64) -> f64 {
    let table = tables();
    let last = NODES as f64 - 1.0;
    let lo = ((mu - REACH * s) / STEP).ceil().max(-last);
    let hi = ((mu + REACH * s) / STEP).floor().min(last);
    let mut sum = 0.0;
    if lo <= hi {
        // The normal's density by its recurrence outward from the node
        // nearest the mean, `g(k + 1)/g(k)` itself falling by `rho`.
        let mid = (mu / STEP).round().clamp(lo, hi);
        let a = (mid * STEP - mu) / s;
        let b = STEP / s;
        let rho = (-b * b).exp();
        let start = (-0.5 * a * a).exp();
        let mut side = |dir: f64, end: f64, skip: bool| {
            let mut g = start;
            let mut ratio = (-b * (dir * a + 0.5 * b)).exp();
            let n = (dir * (end - mid)) as i64;
            for i in 0..=n {
                if i > 0 || !skip {
                    let k = mid + dir * i as f64;
                    let (d, h) = table[k.abs() as usize];
                    let d = if k < 0.0 { -d } else { d };
                    sum += g * (eta * d + h);
                }
                g *= ratio;
                ratio *= rho;
            }
        };
        side(1.0, hi, false);
        side(-1.0, lo, true);
        sum *= STEP / (s * std::f64::consts::TAU.sqrt());
    }
    // `A(eta) − eta Φ`, by the tail that keeps `eta`'s own size out of it.
    let u = mu / PROBIT.hypot(s);
    let level = (-eta.abs()).exp().ln_1p() + eta.abs() * norm_cdf(-u * eta.signum());
    level - sum
}

impl Glm {
    /// The limit [`Self::serves_by_risk`] reads, `R(0, 0, max_se)`, under
    /// [`GlmSeGate::Probability`] and a finite `max_se`; 0 otherwise.
    pub(super) fn risk_cut(cfg: &GlmCfg) -> f64 {
        if cfg.keeps_risk() {
            risk(0.0, 0.0, cfg.max_se)
        } else {
            0.0
        }
    }

    /// Whether the gate serves target `j` at `x` on its reading `r`
    /// ([`Self::reading_of`]): at most the limit, or past it by the
    /// probability's expected error where the spec asks for it.
    #[inline]
    pub(super) fn passes(&self, j: usize, x: &[f64], o: f64, r: f64) -> bool {
        r <= self.gate_cut() || (!self.risk_sums.is_empty() && self.serves_by_risk(j, x, o, r))
    }

    /// The log-odds the row is served at: its probability is formed at the
    /// link's clip.
    fn log_odds(&self, j: usize, x: &[f64], o: f64) -> f64 {
        let eta = dot_aug(&self.beta[j], x, self.cfg.fit_intercept) + o;
        eta.clamp(-crate::family::ETA_CLIP, crate::family::ETA_CLIP)
    }

    #[cold]
    fn serves_by_risk(&self, j: usize, x: &[f64], o: f64, r: f64) -> bool {
        let [a0, a1, a2] = self.risk_sums_of(j);
        let s = r.sqrt();
        if !(a0 > 0.0 && s.is_finite()) {
            return false;
        }
        let eta = self.log_odds(j, x, o);
        let m = a1 / a0;
        let c = if a2 > a0 { 1.0 - a0 / a2 } else { 0.0 };
        risk(eta, m + c * (eta - m), s) <= self.risk_cut
    }

    fn risk_sums_of(&self, j: usize) -> [f64; RISK_SUMS] {
        std::array::from_fn(|i| self.risk_sums[RISK_SUMS * j + i])
    }

    /// Target `j`'s sums on a row that decays by `lam`: `weight` is the row's
    /// where it may enter them (the module docs), `reading` the gate's where
    /// the row's prediction read it. Called before the row moves the fit.
    #[inline(never)]
    pub(super) fn age_risk(
        &mut self,
        j: usize,
        x: &[f64],
        o: f64,
        lam: f64,
        weight: Option<f64>,
        reading: Option<f64>,
    ) {
        let [a0, a1, a2] = self.risk_sums_of(j);
        let mut next = [lam * a0, lam * a1, lam * a2];
        if let Some(w) = weight
            && let Some(r) = reading.or_else(|| self.reading_at_ref(j, x, o))
            && r.is_finite()
            && r > 0.0
        {
            let eta = self.log_odds(j, x, o);
            let d = if a0 > 0.0 { eta - a1 / a0 } else { 0.0 };
            let with = [next[0] + w, next[1] + w * eta, next[2] + w * (d * d / r)];
            if with.iter().all(|v| v.is_finite()) {
                next = with;
            }
        }
        self.risk_sums[RISK_SUMS * j..RISK_SUMS * (j + 1)].copy_from_slice(&next);
    }

    /// Whether a loaded state's sums are ones a stream writes.
    pub(super) fn risk_sums_shaped(&self) -> bool {
        let n = if self.cfg.keeps_risk() {
            RISK_SUMS * self.cfg.n_targets
        } else {
            0
        };
        self.risk_sums.len() == n
    }

    pub(super) fn risk_sums_sound(&self) -> bool {
        self.risk_sums
            .iter()
            .enumerate()
            .all(|(i, v)| v.is_finite() && (i % RISK_SUMS == 1 || *v >= 0.0))
    }
}
