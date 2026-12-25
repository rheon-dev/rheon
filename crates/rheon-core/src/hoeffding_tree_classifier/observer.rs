//! Gaussian per-feature-per-class observer and split criteria for
//! [`super::HoeffdingTreeClassifier`].
//!
//! Every transcendental (`erf`, `log`, `log2`, `exp`) goes through the pure-Rust
//! `libm` crate so that split decisions, child statistics, probabilities and
//! saved states are bit-identical across macOS, Linux and Windows.

use serde::{Deserialize, Serialize};

use super::SplitCriterion;

/// `ln(2 * pi) / 2`, matching `river`'s Gaussian log-density constant.
pub(crate) const HALF_LOG_TAU: f64 = 0.918_938_533_204_672_7;

/// `sqrt(2)`, matching `river`'s Gaussian CDF scaling.
const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// Packed byte size of one [`GaussianObs`]: five `f64` values (`n`, `mean`,
/// `s`, `min`, `max`).
pub(crate) const GAUSSIAN_OBS_BYTES: u64 = 40;

/// Log Gaussian density at `x` of mean `mean` and variance `v`, or `-inf`
/// when `v` is not positive or the quadratic term overflows.
#[inline]
pub(crate) fn log_pdf_at(x: f64, mean: f64, v: f64) -> f64 {
    if v > 0.0 {
        let d = x - mean;
        let q = d * d / (-2.0 * v);
        if q.is_finite() {
            q - HALF_LOG_TAU - 0.5 * libm::log(v)
        } else {
            f64::NEG_INFINITY
        }
    } else {
        f64::NEG_INFINITY
    }
}

/// Packed byte size of one [`NzObs`]: three `f64` values (`n`, `mean`, `s`).
pub(crate) const NZ_OBS_BYTES: u64 = 24;

/// The weighted Welford step both [`GaussianObs`] and [`NzObs`] take, op for
/// op: so a feature's nonzero statistics, derived from its full observer at
/// the first row that mixes zeros and nonzeros, are the ones an observer of
/// its nonzero rows alone would hold, to the bit. Both take clipped values
/// ([`super::split::clip_to_nonzero_span`]).
#[inline(always)]
fn welford(n_ref: &mut f64, mean: &mut f64, s: &mut f64, x: f64, w: f64) {
    let m_old = *mean;
    let n = *n_ref + w;
    *n_ref = n;
    let ratio = w / n;
    let upd = m_old + ratio * (x - m_old);
    *mean = if upd.is_finite() {
        upd
    } else {
        m_old * (1.0 - ratio) + x * ratio
    };
    let c = w * (x - m_old) * (x - *mean);
    if c.is_finite() {
        if c > 0.0 {
            let ns = *s + c;
            *s = if ns.is_finite() { ns } else { f64::MAX };
        }
    } else if x != m_old {
        *s = f64::MAX;
    }
}

/// One class's statistics of a feature's nonzero values at a leaf (the
/// hurdle naive Bayes leaf): their weight `n`, mean and sum of squared
/// deviations `s`, by the same Welford step as [`GaussianObs`], each value
/// held to the span of the nonzero ones before it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct NzObs {
    /// Weight of the class's rows with a nonzero value.
    pub n: f64,
    /// Weighted mean of those values.
    pub mean: f64,
    /// Weighted sum of their squared deviations.
    pub s: f64,
}

impl NzObs {
    /// The nonzero statistics of a class whose every row so far was nonzero:
    /// its full observer's.
    #[inline]
    pub fn of_full(o: &GaussianObs) -> Self {
        Self {
            n: o.n,
            mean: o.mean,
            s: o.s,
        }
    }

    /// Update with one nonzero value `x`, clipped by the caller, at positive normal weight `w`.
    #[inline]
    pub fn update(&mut self, x: f64, w: f64) {
        welford(&mut self.n, &mut self.mean, &mut self.s, x, w);
    }

    /// Structural validity check for restore.
    pub fn is_valid(&self) -> bool {
        self.n.is_finite()
            && self.n >= 0.0
            && self.mean.is_finite()
            && self.s.is_finite()
            && self.s >= 0.0
    }
}

/// Per-feature, per-class Gaussian sufficient statistics at an active leaf.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct GaussianObs {
    /// Total positive weight seen by this observer.
    pub n: f64,
    /// Weighted mean of the feature values.
    pub mean: f64,
    /// Weighted sum of squared deviations (Welford; variance `s / (n - 1)`).
    pub s: f64,
    /// Minimum feature value observed (0.0 when `n == 0.0`).
    pub min: f64,
    /// Maximum feature value observed (0.0 when `n == 0.0`).
    pub max: f64,
}

impl GaussianObs {
    /// Update with one observation `(x, w)` of positive normal weight `w`.
    #[inline]
    pub fn update(&mut self, x: f64, w: f64) {
        if self.n == 0.0 {
            self.min = x;
            self.max = x;
        } else {
            if x < self.min {
                self.min = x;
            }
            if x > self.max {
                self.max = x;
            }
        }
        welford(&mut self.n, &mut self.mean, &mut self.s, x, w);
    }

    /// Sample variance with `ddof = 1` on the weight (`s / (n - 1)` when `n > 1`).
    #[inline]
    pub fn var(&self) -> f64 {
        if self.n > 1.0 {
            let v = self.s / (self.n - 1.0);
            if v.is_finite() && v > 0.0 { v } else { 0.0 }
        } else {
            0.0
        }
    }

    /// Reliability-weights variance denominator `n - w2 / n` (`0.0` when
    /// `n <= 0`, `w2 <= 0`, or `n^2 <= w2`), invariant across features of one
    /// class in a leaf.
    #[inline]
    pub fn var_denom(&self, w2: f64) -> f64 {
        if self.n > 0.0 && w2 > 0.0 {
            let d = self.n - w2 / self.n;
            if d > 0.0 {
                return d;
            }
        }
        0.0
    }

    /// Reliability-weights variance `s / d` from a precomputed [`Self::var_denom`],
    /// bit-identical to [`Self::var_w2`].
    #[inline]
    pub fn var_at_denom(&self, d: f64) -> f64 {
        if d > 0.0 {
            let v = self.s / d;
            if v.is_finite() && v > 0.0 {
                return v;
            }
        }
        0.0
    }

    /// The reliability-weights variance `s / (n - w2 / n)`, with `w2` the
    /// squared weights of the observer's rows (Kish's `W2`, kept once per
    /// leaf and class: every observer of a class sees that class's rows at
    /// the same weights), or `0.0` unless `n^2 > w2`. At unit weights `w2 / n`
    /// is exactly 1, so it is [`Self::var`] to the bit, as it is at any
    /// weight with `w2 = n` (weights read as counts).
    #[inline]
    pub fn var_w2(&self, w2: f64) -> f64 {
        self.var_at_denom(self.var_denom(w2))
    }

    /// Log Gaussian PDF at `x`, or `-inf` when variance is zero.
    #[inline]
    pub fn log_pdf(&self, x: f64) -> f64 {
        self.log_pdf_at_var(x, self.var())
    }

    /// [`Self::log_pdf`] at the variance [`Self::var_w2`] of `w2`.
    #[inline]
    pub fn log_pdf_w2(&self, x: f64, w2: f64) -> f64 {
        self.log_pdf_at_var(x, self.var_w2(w2))
    }

    /// [`Self::log_pdf_w2`] from a precomputed [`Self::var_denom`],
    /// bit-identical to [`Self::log_pdf_w2`].
    #[inline]
    pub fn log_pdf_at_denom(&self, x: f64, d: f64) -> f64 {
        self.log_pdf_at_var(x, self.var_at_denom(d))
    }

    #[inline]
    fn log_pdf_at_var(&self, x: f64, v: f64) -> f64 {
        log_pdf_at(x, self.mean, v)
    }

    /// Gaussian CDF at `x` via pure-Rust `libm::erf`, or `0.0` when standard
    /// deviation is zero.
    #[cfg(test)]
    #[inline]
    pub fn cdf(&self, x: f64) -> f64 {
        self.cdf_at_var(x, self.var())
    }

    /// [`Self::cdf`] at the variance [`Self::var_w2`] of `w2`.
    #[inline]
    pub fn cdf_w2(&self, x: f64, w2: f64) -> f64 {
        self.cdf_at_var(x, self.var_w2(w2))
    }

    #[inline]
    fn cdf_at_var(&self, x: f64, v: f64) -> f64 {
        let sd = v.sqrt();
        if sd > 0.0 {
            0.5 * (1.0 + libm::erf((x - self.mean) / sd / SQRT_2))
        } else {
            0.0
        }
    }

    /// Structural validity check for `STATE-3` restore.
    pub fn is_valid(&self) -> bool {
        self.n.is_finite()
            && self.n >= 0.0
            && self.mean.is_finite()
            && self.s.is_finite()
            && self.s >= 0.0
            && self.min.is_finite()
            && self.max.is_finite()
            && (self.n == 0.0 || self.min <= self.max)
    }
}

/// Shannon entropy in base-2 bits, matching `river`'s Rust order of operations:
/// `(-sum_c n_c log2(n_c) + N log2(N)) / N`.
#[inline]
pub(crate) fn entropy(counts: &[f64]) -> f64 {
    let mut e = 0.0;
    let mut t = 0.0;
    for &c in counts {
        if c > 0.0 {
            e -= c * libm::log2(c);
            t += c;
        }
    }
    if t == 0.0 {
        0.0
    } else {
        (e + t * libm::log2(t)) / t
    }
}

/// Gini impurity `1 - sum_c (n_c / N)^2`, matching `river`'s Rust backend.
#[inline]
fn gini_impurity(counts: &[f64]) -> f64 {
    let mut t = 0.0;
    for &c in counts {
        t += c;
    }
    if t == 0.0 {
        return 1.0;
    }
    let mut sq = 0.0;
    for &c in counts {
        let p = c / t;
        sq += p * p;
    }
    1.0 - sq
}

/// Merit of a binary split `(left, right)` from parent `counts`.
#[inline]
pub(crate) fn split_merit(
    counts: &[f64],
    left: &[f64],
    right: &[f64],
    lw: f64,
    rw: f64,
    criterion: SplitCriterion,
) -> f64 {
    let tot = lw + rw;
    if tot <= 0.0 {
        return 0.0;
    }
    match criterion {
        SplitCriterion::InfoGain => {
            entropy(counts) - (lw * entropy(left) + rw * entropy(right)) / tot
        }
        // The impurity's reduction, as the enum documents it: the null
        // split's merit is then 0, the merit of not splitting, where river's
        // `1 − (weighted child impurity)` scores any binary split of two
        // classes at least 0.5 and the null never competed (review 584
        // M20-4). Differences between features are unchanged.
        SplitCriterion::Gini => {
            gini_impurity(counts) - (lw * gini_impurity(left) + rw * gini_impurity(right)) / tot
        }
        SplitCriterion::Hellinger => {
            let tn = left[0] + right[0];
            let tp = left[1] + right[1];
            if tn <= 0.0 || tp <= 0.0 {
                return 0.0;
            }
            let a = (left[0] / tn).sqrt() - (left[1] / tp).sqrt();
            let b = (right[0] / tn).sqrt() - (right[1] / tp).sqrt();
            (a * a + b * b).sqrt()
        }
    }
}
