//! Per-feature scale estimation and condition-based freeze for automatic
//! standardized kernel distance in [`super::Krls`].
//!
//! When `gamma` is left unset on a non-linear kernel (`rbf`, `laplacian`,
//! `poly`), `krls` evaluates the kernel at `gamma = 1 / k` on per-feature
//! standardized coordinates `x_j / sqrt(v_j)`, where `v_j` is feature `j`'s
//! variance frozen once every feature's log-variance standard error falls at
//! or below `scale_precision` (default `0.25`):
//!
//! ```text
//! SE(ln v_j) = sqrt((beta*_j - 1) / n_kish) <= scale_precision
//! ```
//!
//! where `n_kish = (sum w_i)^2 / sum w_i^2` is Kish's effective sample size
//! of positive-weight rows and `beta*_j - 1` is feature `j`'s finite-sample
//! bias-corrected, Gaussian-shrunk fourth-moment excess
//! ([`crate::breaks::shrunk_excess`]). Gaussian features (`beta* = 3`) freeze
//! near `n_kish = 32` at `0.25` (`128` at `0.125`); heavy-tailed features
//! (`kappa = 9`) freeze near `n_kish = 128`. Before the freeze, positive-weight
//! rows update only the scale moments (`n_atoms == 0`, predictions withheld as
//! `not_identified`); once frozen, `inv_sd[j] = 1 / sqrt(v_j)` is held fixed
//! for the life of the model so the dictionary's Gram matrix stays in one
//! consistent kernel.
//!
//! Central moments `(m2, m3, m4)` follow Pebay's exact online weighted
//! recursion with a per-feature power-of-two shift `2^{shift[j]}` so extreme
//! feature magnitudes (`1e-100` to `1e100`) never overflow or underflow `d^4`.

use serde::{Deserialize, Serialize};

use crate::comp;
use crate::held_median::frexp;
use crate::sqsum::{self, ldexp};

/// Default target standard error of `ln v_j` (`1/4`) at which per-feature
/// scales freeze when `gamma` is unset.
pub const DEFAULT_SCALE_PRECISION: f64 = 0.25;

/// Safe operating bounds for scaled deviations `r_s = r * 2^{-s}` and moments
/// `(m2, m4)`: inside these, `r_s^4` stays inside `[2^-400, 2^400]`, far from
/// `f64::MIN_POSITIVE` and `f64::MAX`.
const SAFE_D_LO: f64 = f64::from_bits((1023 - 100) << 52);
const SAFE_D_HI: f64 = f64::from_bits((1023 + 100) << 52);
const SAFE_M2_LO: f64 = f64::from_bits((1023 - 200) << 52);
const SAFE_M2_HI: f64 = f64::from_bits((1023 + 200) << 52);
const SAFE_M4_LO: f64 = f64::from_bits((1023 - 400) << 52);
const SAFE_M4_HI: f64 = f64::from_bits((1023 + 400) << 52);

/// Exact weighted online central moments (2nd, 3rd, 4th) tracked until the
/// per-feature scales freeze.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ScaleMoments {
    /// Accumulated positive row weight `W = sum w_i`.
    pub w_sum: f64,
    /// Mantissa of `sum w_i^2 = q_sum * 4^q_scale`.
    pub q_sum: f64,
    /// Compensated weighted means `mean[j] + mean_lo[j]`, length `k`.
    pub mean: Vec<f64>,
    pub mean_lo: Vec<f64>,
    /// Weighted 2nd central moments of `(x_j - mean_j) * 2^{-shift[j]}`, length `k`.
    pub m2: Vec<f64>,
    /// Weighted 3rd central moments of `(x_j - mean_j) * 2^{-shift[j]}`, length `k`.
    pub m3: Vec<f64>,
    /// Weighted 4th central moments of `(x_j - mean_j) * 2^{-shift[j]}`, length `k`.
    pub m4: Vec<f64>,
    /// Per-feature power-of-two shift so `m2 * 4^s`, `m3 * 8^s`, `m4 * 16^s`
    /// are the true central moments, length `k`.
    pub shift: Vec<i32>,
    /// Power-of-two scale of `q_sum` (`0` and omitted for ordinary weights).
    /// Must stay the last field so positional msgpack encodings skip it cleanly.
    #[serde(default, skip_serializing_if = "sqsum::is_zero")]
    pub q_scale: i32,
}

impl ScaleMoments {
    pub fn new(k: usize) -> Self {
        Self {
            w_sum: 0.0,
            q_sum: 0.0,
            q_scale: 0,
            mean: vec![0.0; k],
            mean_lo: vec![0.0; k],
            m2: vec![0.0; k],
            m3: vec![0.0; k],
            m4: vec![0.0; k],
            shift: vec![0; k],
        }
    }

    /// Update running central moments with one positive-weight row `(x, w)`.
    pub fn update(&mut self, x: &[f64], w: f64) {
        if !(w > 0.0 && w.is_finite()) {
            return;
        }
        let w_old = self.w_sum;
        let w_new = w_old + w;
        if !(w_new > 0.0 && w_new.is_finite()) {
            return;
        }
        sqsum::add(&mut self.q_sum, &mut self.q_scale, 1.0, w);
        self.w_sum = w_new;

        if w_old == 0.0 {
            self.mean.copy_from_slice(x);
            self.mean_lo.fill(0.0);
            self.m2.fill(0.0);
            self.m3.fill(0.0);
            self.m4.fill(0.0);
            self.shift.fill(0);
            return;
        }

        let a = w_old / w_new;
        let b = w / w_new;
        if b == 0.0 {
            return;
        }
        if a == 0.0 {
            self.mean.copy_from_slice(x);
            self.mean_lo.fill(0.0);
            self.m2.fill(0.0);
            self.m3.fill(0.0);
            self.m4.fill(0.0);
            self.shift.fill(0);
            return;
        }

        let ab = a * b;
        let a3_plus_b3 = a * a - ab + b * b;

        for (j, &xi) in x.iter().enumerate() {
            let d = comp::dev(xi, self.mean[j], self.mean_lo[j]);
            let r = comp::resolved(d, xi, self.mean[j]);
            comp::step_toward(&mut self.mean[j], &mut self.mean_lo[j], xi, d, a, b);

            let mut m2_old = self.m2[j];
            let mut m3_old = self.m3[j];
            let mut m4_old = self.m4[j];
            if m2_old == 0.0 && r == 0.0 {
                continue;
            }

            let s_old = i64::from(self.shift[j]);
            let mut rs = if s_old == 0 { r } else { ldexp(r, -s_old) };
            let r_safe = rs == 0.0 || (SAFE_D_LO..=SAFE_D_HI).contains(&rs.abs());
            let m2_safe = m2_old == 0.0 || (SAFE_M2_LO..=SAFE_M2_HI).contains(&m2_old);
            let m4_safe = m4_old == 0.0 || (SAFE_M4_LO..=SAFE_M4_HI).contains(&m4_old);

            if !(r_safe && m2_safe && m4_safe) {
                let mut s_new = i64::MIN;
                if r != 0.0 {
                    let (_, er) = frexp(r.abs());
                    s_new = s_new.max(er);
                }
                if m2_old > 0.0 {
                    let (_, em2) = frexp(m2_old);
                    s_new = s_new.max(s_old + em2.div_euclid(2));
                }
                if m4_old > 0.0 {
                    let (_, em4) = frexp(m4_old);
                    s_new = s_new.max(s_old + em4.div_euclid(4));
                }
                if s_new != i64::MIN {
                    let s_new = s_new.clamp(-1100, 1100);
                    let ds = s_new - s_old;
                    if ds != 0 {
                        m2_old = ldexp(m2_old, -2 * ds);
                        m3_old = ldexp(m3_old, -3 * ds);
                        m4_old = ldexp(m4_old, -4 * ds);
                        self.shift[j] = s_new as i32;
                    }
                    rs = ldexp(r, -s_new);
                }
            }

            let rs2 = rs * rs;
            let m2_new = a * m2_old + ab * rs2;
            let m3_new = a * m3_old - 3.0 * ab * rs * m2_old + ab * (a - b) * rs2 * rs;
            let m4_new = a * m4_old - 4.0 * ab * rs * m3_old
                + 6.0 * ab * b * rs2 * m2_old
                + ab * a3_plus_b3 * (rs2 * rs2);

            self.m2[j] = if m2_new > 0.0 { m2_new } else { 0.0 };
            self.m3[j] = m3_new;
            self.m4[j] = if m4_new > 0.0 { m4_new } else { 0.0 };
        }
    }

    /// Check whether every feature's log-variance standard error is at or
    /// below `precision`; if so, return the frozen inverse standard deviations
    /// `1 / sqrt(v_j)` (length `k`).
    pub fn try_freeze(&self, precision: f64) -> Option<Vec<f64>> {
        let n_kish = sqsum::count(self.w_sum, self.q_sum, self.q_scale)?;
        if !(n_kish > 1.0 && n_kish.is_finite()) {
            return None;
        }
        let k = self.m2.len();
        let mut inv_sd = Vec::with_capacity(k);
        for j in 0..k {
            let m2 = self.m2[j];
            if !crate::variance_is_usable(m2, m2) {
                return None;
            }
            let inv_sd_j = ldexp(1.0 / m2.sqrt(), -i64::from(self.shift[j]));
            if !(inv_sd_j > 0.0 && inv_sd_j.is_finite()) {
                return None;
            }
            let m2_sq = m2 * m2;
            let b2 = if m2_sq > 0.0 && m2_sq.is_finite() && self.m4[j].is_finite() {
                self.m4[j] / m2_sq
            } else {
                let (_, e) = frexp(m2);
                let m2_n = ldexp(m2, -e);
                let m4_n = ldexp(self.m4[j], -2 * e);
                m4_n / (m2_n * m2_n)
            };
            if !b2.is_finite() {
                return None;
            }
            let excess = crate::breaks::shrunk_excess(b2, 1.0, n_kish);
            if !(excess.is_finite() && (excess / n_kish).sqrt() <= precision) {
                return None;
            }
            inv_sd.push(inv_sd_j);
        }
        Some(inv_sd)
    }

    /// Whether observing `(x, w)` would freeze the scales (non-mutating; used
    /// only on the cold clock-window `HeldCap` boundary).
    #[cold]
    pub fn would_freeze_after(&self, x: &[f64], w: f64, precision: f64) -> bool {
        let mut copy = self.clone();
        copy.update(x, w);
        copy.try_freeze(precision).is_some()
    }

    pub fn has_shape(&self, k: usize) -> bool {
        self.mean.len() == k
            && self.mean_lo.len() == k
            && self.m2.len() == k
            && self.m3.len() == k
            && self.m4.len() == k
            && self.shift.len() == k
            && self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.q_sum.is_finite()
            && self.q_sum >= 0.0
            && sqsum::scale_fits(self.q_scale)
            && self.mean.iter().all(|v| v.is_finite())
            && self.mean_lo.iter().all(|v| v.is_finite())
            && self.m2.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.m3.iter().all(|v| v.is_finite())
            && self.m4.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.shift.iter().all(|&s| sqsum::scale_fits(s))
    }
}

/// Lifecycle of automatic per-feature kernel scaling: warming up until every
/// feature's log-variance SE meets `scale_precision`, then permanently frozen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) enum ScaleState {
    Warming(ScaleMoments),
    Frozen {
        /// Frozen per-feature inverse standard deviations `1 / sqrt(v_j)`,
        /// length `k`, strictly positive and finite.
        inv_sd: Vec<f64>,
    },
}

impl ScaleState {
    pub fn new(k: usize) -> Self {
        Self::Warming(ScaleMoments::new(k))
    }

    /// Upper-bound state bytes for `k` features (warming moments + header).
    pub const fn max_bytes(k: usize) -> u64 {
        24u64.saturating_add(44u64.saturating_mul(k as u64))
    }

    #[inline]
    pub fn is_frozen(&self) -> bool {
        matches!(self, Self::Frozen { .. })
    }

    #[inline]
    pub fn inv_sd(&self) -> Option<&[f64]> {
        match self {
            Self::Frozen { inv_sd } => Some(inv_sd),
            Self::Warming(_) => None,
        }
    }

    /// Observe positive-weight row `(x, w)` while warming and freeze once the
    /// precision criterion holds for all features. Returns `true` if frozen
    /// after this call.
    pub fn observe_and_maybe_freeze(&mut self, x: &[f64], w: f64, precision: f64) -> bool {
        match self {
            Self::Frozen { .. } => true,
            Self::Warming(m) => {
                m.update(x, w);
                if let Some(inv_sd) = m.try_freeze(precision) {
                    *self = Self::Frozen { inv_sd };
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn has_shape(&self, k: usize) -> bool {
        match self {
            Self::Warming(m) => m.has_shape(k),
            Self::Frozen { inv_sd } => {
                inv_sd.len() == k && inv_sd.iter().all(|v| v.is_finite() && *v > 0.0)
            }
        }
    }
}

#[cfg(test)]
#[path = "scale_tests.rs"]
mod tests;
