//! A target's level before its rows identify it (the module docs, *The
//! level*): the sums the first Fisher-scoring pass from the level reads,
//! and the standard error that says when the level is identified.

use serde::{Deserialize, Serialize};

use crate::family::{Family, GlmFamily};

/// The standard error of the level, on the scale its mean is free on (the
/// log, the log-odds under the binomial), at or under which the rows
/// identify it: the level known to a factor of `e^(1/4)`, 1.28, at one
/// standard error. It is the adaptive refit's quarter, which holds a
/// row's linear predictor to a quarter of its own noise (`ADAPTIVE_H_CUT`
/// = 1/16 its leverage), here on the level alone, whose noise is the
/// stream's. The rows that wait enter `G` at the Fisher weight of that
/// level, `W(ȳ) = ȳ^(2−p)` under the log link, which a level off by one
/// standard error moves by at most `e^(|2−p|/4)`, a quarter at `p = 3`.
pub(super) const LEVEL_SE_CUT: f64 = 0.25;

/// The confidence at which an estimated dispersion must put the level's
/// standard error under [`LEVEL_SE_CUT`] over a stream's whole start, every
/// waiting row's look together ([`Level::identified`]).
pub(super) const LEVEL_CONFIDENCE: f64 = 0.95;

/// A waiting target's sums beyond `G`'s slot, which holds `Σ w x̃x̃'` until
/// the level is identified: `Σ w y x̃` (its first entry `Σ w y`, `G`'s first
/// `Σ w`), and for the level's spread `Σ w y²` and `Σ w²`. Each decays as
/// its weights do; `k + 2` numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Level {
    pub(super) xy: Vec<f64>,
    pub(super) wy2: f64,
    pub(super) w2: f64,
    /// Under an offset, `Σ w` of the rows' own weights, decayed: the rows
    /// join the other sums at their rates (`y e^(−o)` at the weight `w
    /// e^((2−p) o)`, the module docs, *The offset*), and `w2` holds `Σ w ·
    /// w e^((2−p) o)`, so the spread's degrees of freedom read this beside
    /// them. Absent without an offset, where it is `G`'s `Σ w`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) raw: Option<f64>,
}

impl Level {
    pub(super) fn new(k: usize, offset: bool) -> Self {
        Self {
            xy: vec![0.0; k],
            wy2: 0.0,
            w2: 0.0,
            raw: offset.then_some(0.0),
        }
    }

    /// `Σ w` of the rows' own weights where the rows join at their rates
    /// (an offset), else `sw`, `G`'s `Σ w`.
    pub(super) fn raw_or(&self, sw: f64) -> f64 {
        self.raw.unwrap_or(sw)
    }

    /// The sums age a row: `λ` on each weight, `λ²` on each squared one.
    /// The level's standard error does not move: `ȳ`, the spread and the
    /// Kish count are each a ratio of sums of one degree.
    pub(super) fn decay(&mut self, lam: f64) {
        self.xy.iter_mut().for_each(|v| *v *= lam);
        self.wy2 *= lam;
        self.w2 *= lam * lam;
        if let Some(r) = self.raw.as_mut() {
            *r *= lam;
        }
    }

    /// Whether every sum is a finite number and every weight's at least 0,
    /// as a stream leaves them (a restored state's check).
    pub(super) fn sound(&self, k: usize, offset: bool) -> bool {
        self.raw.is_some() == offset
            && self.raw.is_none_or(|r| r.is_finite() && r >= 0.0)
            && self.xy.len() == k
            && self.xy.iter().all(|v| v.is_finite())
            && self.wy2.is_finite()
            && self.wy2 >= 0.0
            && self.w2.is_finite()
            && self.w2 >= 0.0
    }

    /// Whether the rows identify the level: the standard error of `g(ȳ)`,
    /// `ȳ = Σ w y / Σ w` (`sw` = `Σ w`), on the log scale (the log-odds
    /// under the binomial) at most `se_cut` ([`LEVEL_SE_CUT`] = 1/4 when no
    /// refit will replace the start, or the gate's own `max_se` while a refit
    /// is pending). `ȳ` is the
    /// intercept-only fit's MLE under every family and power with the log
    /// or logit link (its score, `Σ w (y − μ) μ^(1−p)` at one `μ`, is 0
    /// there), and by the delta method
    ///
    /// ```text
    /// SE = √(φ V(ȳ) Σw²) / Σw / ȳ          (/ (ȳ (1 − ȳ)) under the binomial)
    /// ```
    ///
    /// `V` the family's variance function. The Poisson's and the
    /// binomial's dispersion is 1, so their level is identified once
    /// `ȳ`'s own variance says so. The Gamma's and the Tweedie's `φ` is
    /// read from the rows, Pearson's `φ̂ = Σ w (y − ȳ)²/V(ȳ) / (Σw − Σw²/Σw)`
    /// (so `φ̂ V(ȳ)` is the rows' unbiased spread at their reliability
    /// weights, and the SE the intercept-only sandwich's), and it is held
    /// to an upper bound at `confidence`: `ν φ̂/φ` is about `χ²` on `ν = (Σw)²/Σw² − 1`
    /// degrees of freedom, and the level waits while `P(χ²_ν ≤ ν φ̂/φ*) >
    /// α_n`, `φ*` the dispersion at which the SE is the cut. The check is
    /// made on every waiting row, and a test at 5% made on each would pass
    /// by chance far more often than on 5% of streams: two rows of nearly
    /// one value give a `φ̂` of all but 0 (under the Tweedie at `p = 3`,
    /// two draws of 0.00252 and 0.00257 where the mean was about 2 started
    /// a fit 15 standard errors from statsmodels' at 300 rows). The looks
    /// are far from independent, though: the spread at `n` rows and at `2n`
    /// share half their rows, and one at `n + 1` all but one, so a start
    /// makes about one new look a doubling of its rows. The `1 − confidence`
    /// is spent over the doublings, `α = (1 − confidence) · 6/(π² k²)` at a
    /// Kish count of `n`, `k = 1 + log₂ n` (`Σ 6/(π² k²) = 1` over `k`):
    /// 0.76% at two rows, 0.11% at 20, 0.025% at 1,000 (at 0.95). A spend of
    /// `6/(π² n²)` a row, a union bound over every look, never identified a
    /// level whose rows' coefficient of variation was above about 1.1 under a
    /// half-life of 20, where the Kish count stops near 58 and each look's
    /// share keeps falling.
    ///
    /// The level waits while every target is 0 (the log's MLE is at `−∞`),
    /// every one is 1 under the binomial, or the rows' Kish count is 1 or
    /// less (one row says nothing of its spread).
    pub(super) fn identified(&self, fam: &Family, sw: f64, se_cut: f64, confidence: f64) -> bool {
        let swy = self.xy.first().copied().unwrap_or(0.0);
        if !(sw > 0.0 && sw.is_finite() && self.w2 > 0.0) {
            return false;
        }
        let ybar = swy / sw;
        // `Σw` times the scale's derivative's inverse at `ȳ`: `Σ w y`.
        let scaled = match fam.family {
            GlmFamily::Binomial => swy * (1.0 - ybar),
            _ => swy,
        };
        if scaled.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return false;
        }
        // `Var(ȳ) ≤ (cut · scale)²`, `Var(ȳ) = σ² Σw²/(Σw)²`: the most
        // the spread `σ² = φ V(ȳ)` may be.
        let most = (se_cut * scaled).powi(2) / self.w2;
        if most.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return false;
        }
        match fam.family {
            // Exact trigamma variance of `ln(ȳ)` (`ψ₁(m) ≈ 1 / (m - 0.5)`) and
            // `logit(ȳ)` (`ψ₁(m₁) + ψ₁(m₀)`) on effective weighted event counts
            // (GLF-04): requires at least 2 events at `se_cut = 1` and 17 at
            // `se_cut = 0.25`, preventing identification on a single event.
            GlmFamily::Poisson => {
                let m = swy * sw / self.w2;
                m > 0.5 && 1.0 / (m - 0.5) <= se_cut * se_cut
            }
            // The Poisson's count of events, and the overdispersion's own
            // share: `Var(ln ȳ) = (1/μ + α) Σw²/(Σw)²` at `μ = ȳ`.
            GlmFamily::NegativeBinomial => {
                let m = swy * sw / self.w2;
                m > 0.5 && 1.0 / (m - 0.5) + fam.power * self.w2 / (sw * sw) <= se_cut * se_cut
            }
            GlmFamily::Binomial => {
                let m1 = swy * sw / self.w2;
                let m0 = (sw - swy) * sw / self.w2;
                m1 > 0.5 && m0 > 0.5 && 1.0 / (m1 - 0.5) + 1.0 / (m0 - 0.5) <= se_cut * se_cut
            }
            _ => {
                // Under an offset the spread's degrees of freedom are the
                // rows' own, `Σw − Σ w w'/Σw'`, in rows of `Σw'/Σ w w'`.
                let nu = match self.raw {
                    None => sw * sw / self.w2 - 1.0,
                    Some(raw) => (raw - self.w2 / sw) * sw / self.w2,
                };
                if nu.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                    return false;
                }
                let spread = (self.wy2 - swy * ybar).max(0.0) / (self.raw_or(sw) - self.w2 / sw);
                // This look's share of `1 − confidence`: the `k`th doubling
                // of the rows' Kish count `n`, `k = 1 + log₂ n`.
                let k = 1.0 + (nu + 1.0).log2();
                let alpha = (1.0 - confidence) * 6.0 / (std::f64::consts::PI.powi(2) * k * k);
                crate::special::gammainc(0.5 * nu, 0.5 * nu * spread / most) <= alpha
            }
        }
    }
}

#[cfg(test)]
#[path = "level_identified_tests.rs"]
mod identified_tests;
