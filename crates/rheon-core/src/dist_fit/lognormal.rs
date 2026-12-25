//! Lognormal distribution for `dist_fit`, matching `scipy.stats.lognorm`:
//! with fixed lower bound `floc` (default `0.0`), `scale = exp(μ)` and shape
//! `s > 0` (the standard deviation of `ln(y − floc)`), for `x = y − floc > 0`,
//!
//! ```text
//! ln f(y) = −ln x − ln s − ½ ln 2π − ½ ((ln x − μ) / s)²
//! ```
//!
//! **Continuous fit (`resolution = None`).** Because `ln(y − floc) ~ N(μ, s²)`,
//! the weighted maximum-likelihood fit is exact in one pass and `O(1)` state
//! via a single [`crate::EwDiag`] on `ln(y − floc)` (32 bytes per target, no
//! start buffer, exact shard merge): `μ` is the weighted mean and `s` is the
//! root of the weighted variance (`ddof = 0`).
//!
//! **Lattice fit (`resolution = Some(h)`).** When `resolution = h > 0` is set,
//! `y = floc` is legal (`[floc, floc + h/2]` has probability `F(floc + h/2)`),
//! so the model fits the exact interval likelihood `Σ ω_i ln(F(y_i + h/2) −
//! F(y_i − h/2))` in `θ = (μ, ln s)` via [`super::fit2::Fit2`].
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use super::fit2::{Family2, Packed2, Theta2};
use super::lattice::{
    HALF_LN_TAU, INV_SQRT_TAU, Shape, interval_log_prob, mid_pit, mills_ratio,
    normal_interval_ll_score, positive_lattice_info,
};
use super::start::Start;
use crate::special::{ndtri, norm_cdf};

/// Lower bound on shape `s` under lattice `resolution` fitting.
pub(super) const S_MIN: f64 = 1e-4;
/// Upper bound on shape `s` under lattice `resolution` fitting.
pub(super) const S_MAX: f64 = 50.0;

/// Continuous log density `ln f(floc + x)` for `x = y − floc`.
/// Returns `-inf` for `x <= 0`.
pub(super) fn log_density(x: f64, mu: f64, s: f64) -> f64 {
    if !(x > 0.0 && s > 0.0) {
        return f64::NEG_INFINITY;
    }
    let lx = libm::log(x);
    let u = (lx - mu) / s;
    -lx - libm::log(s) - HALF_LN_TAU - 0.5 * u * u
}

/// `(F(floc + x), S(floc + x))`, exact in both tails; `(0.0, 1.0)` for `x <= 0`.
pub(super) fn cdf_sf(x: f64, mu: f64, s: f64) -> (f64, f64) {
    if x <= 0.0 || x.is_nan() {
        return (0.0, 1.0);
    }
    let u = (libm::log(x) - mu) / s;
    (norm_cdf(u), norm_cdf(-u))
}

/// Quantile offset `q_p − floc = exp(μ + s Φ⁻¹(p))`.
pub(super) fn ppf_offset(p: f64, mu: f64, s: f64) -> f64 {
    libm::exp(mu + s * ndtri(p))
}

/// Lower expected shortfall offset `E[X | X ≤ q_α] = exp(μ + s²/2) Φ(a − s) / α`
/// where `a = Φ⁻¹(α)`. Uses Mills' ratio when `a − s < −5` so `s²/2` cancels
/// analytically and `inf * 0 = NaN` cannot occur for large `s`.
pub(super) fn lower_es_offset(alpha: f64, mu: f64, s: f64) -> f64 {
    let a = ndtri(alpha);
    let w = a - s;
    if w >= -5.0 {
        libm::exp(mu + 0.5 * s * s) * norm_cdf(w) / alpha
    } else {
        let z = -w;
        libm::exp(mu + s * a - 0.5 * a * a) * mills_ratio(z) * INV_SQRT_TAU / alpha
    }
}

/// Interval log probability and mid-PIT `(mid_pit, ln P_h)` for `y` under
/// lattice step `h > 0`.
pub(super) fn lattice_scores(y: f64, floc: f64, mu: f64, s: f64, h: f64) -> (f64, f64) {
    let half = 0.5 * h;
    let ax = (y - half - floc).max(0.0);
    let bx = (y + half - floc).max(0.0);
    let (fa, _) = cdf_sf(ax, mu, s);
    let (fb, _) = cdf_sf(bx, mu, s);
    let pit = mid_pit(fa, fb);
    if bx <= ax || bx.is_nan() || ax.is_nan() {
        return (pit, f64::NEG_INFINITY);
    }
    let za = if ax > 0.0 {
        (libm::log(ax) - mu) / s
    } else {
        f64::NEG_INFINITY
    };
    let zb = (libm::log(bx) - mu) / s;
    let ll = normal_interval_ll_score(za, zb)
        .map(|(l, _, _)| l)
        .unwrap_or_else(|| {
            interval_log_prob(ax, bx, |x| cdf_sf(x, mu, s), |x| log_density(x, mu, s))
        });
    (pit, ll)
}

/// Lognormal family under lattice `resolution = h > 0`, fitted in
/// `θ = (μ, ln s)`.
pub(super) struct LognormalLattice {
    pub(super) floc: f64,
    pub(super) h: f64,
}

impl LognormalLattice {
    fn ln_s_bounds() -> (f64, f64) {
        (libm::log(S_MIN), libm::log(S_MAX))
    }
}

impl Family2 for LognormalLattice {
    fn param_box(&self, _floc: Option<f64>) -> (Theta2, Theta2) {
        let (lo_s, hi_s) = Self::ln_s_bounds();
        ([f64::NEG_INFINITY, lo_s], [f64::INFINITY, hi_s])
    }

    fn eval(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
        let [mu, ln_s] = *theta;
        let s = libm::exp(ln_s);
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        let half = 0.5 * self.h;
        let ax = (y - half - self.floc).max(0.0);
        let bx = y + half - self.floc;
        if !(bx > ax && bx > 0.0) {
            return None;
        }
        let za = if ax > 0.0 {
            (libm::log(ax) - mu) / s
        } else {
            f64::NEG_INFINITY
        };
        let zb = (libm::log(bx) - mu) / s;
        let (ll, gc, gs) = normal_interval_ll_score(za, zb)?;
        let g = [gc / s, gs];
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }

    fn info(&self, theta: &Theta2) -> Option<Packed2> {
        let [mu, ln_s] = *theta;
        let s = libm::exp(ln_s);
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        let cont = [1.0 / (s * s), 0.0, 2.0];
        // Never short-circuit to continuous info if bin 0 `[floc, floc + h/2]`
        // holds non-negligible mass (`>= 1e-4`), or if `h` is coarse relative
        // to the spread `exp(mu) * s`.
        let (f0, _) = cdf_sf(0.5 * self.h, mu, s);
        let scale_hint = if f0 >= 1e-4 { 0.0 } else { libm::exp(mu) * s };
        positive_lattice_info(
            self.floc,
            if scale_hint == 0.0 {
                self.h
            } else {
                scale_hint
            },
            self.h,
            cont,
            &Shape {
                mode: libm::exp(mu - s * s),
                bulk: mu,
                width: s,
                left: s,
            },
            |y| self.eval(y, theta),
            |y| self.eval(y, theta),
            |x| cdf_sf(x - self.floc, mu, s),
            |d| {
                let u = (libm::log(d) - mu) / s;
                Some((log_density(d, mu, s), [u / s, u * u - 1.0]))
                    .filter(|(lf, g)| lf.is_finite() && g[1].is_finite())
            },
        )
    }

    fn initial_guess(
        &self,
        start: &Start,
        w: f64,
        _kappa: f64,
        _floc: Option<f64>,
    ) -> Option<Theta2> {
        let rows = start.rows_slice();
        let floor_x = 0.25 * self.h;
        let mut mean_x = 0.0;
        let mut mean_l = 0.0;
        for r in rows {
            let wt = r[1] / w;
            let x = (r[0] - self.floc).max(0.0);
            mean_x += wt * x;
            mean_l += wt * libm::log(x.max(floor_x));
        }
        let mut var_x = 0.0;
        let mut var_l = 0.0;
        for r in rows {
            let wt = r[1] / w;
            let x = (r[0] - self.floc).max(0.0);
            let dx = x - mean_x;
            var_x += wt * dx * dx;
            let dl = libm::log(x.max(floor_x)) - mean_l;
            var_l += wt * dl * dl;
        }
        if var_x <= 0.0 || !var_x.is_finite() {
            return None;
        }
        let s0 = libm::sqrt(var_l).clamp(S_MIN.max(0.05), S_MAX.min(10.0));
        let th = [mean_l, libm::log(s0)];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &Theta2) -> Vec<Theta2> {
        vec![[1.0, 0.0], [0.0, 1.0]]
    }

    fn theta_in_bounds(&self, theta: &Theta2, _floc: Option<f64>) -> bool {
        let (lo_s, hi_s) = Self::ln_s_bounds();
        theta[0].is_finite() && (lo_s..=hi_s).contains(&theta[1])
    }
}

#[cfg(test)]
mod mutant_ao_lattice_tests;
#[cfg(test)]
mod mutant_ao_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_es_handles_large_shape_without_nan_and_stays_below_quantile() {
        for &s in &[0.1, 0.5, 1.0, 3.0, 10.0, 40.0] {
            for &alpha in &[1e-8, 0.01, 0.05, 0.5, 0.95] {
                let q = ppf_offset(alpha, 0.5, s);
                let es = lower_es_offset(alpha, 0.5, s);
                assert!(!es.is_nan(), "s={s} alpha={alpha}: es is NaN");
                if q.is_finite() {
                    assert!(
                        es.is_finite() && es >= 0.0 && es <= q * (1.0 + 1e-12),
                        "s={s} alpha={alpha}: es={es} q={q}"
                    );
                }
            }
        }
        // Continuity across the `a - s = -5` switch.
        let alpha = 0.05;
        let a = ndtri(alpha);
        let s_switch = a + 5.0;
        let left = lower_es_offset(alpha, 0.3, s_switch - 1e-7);
        let right = lower_es_offset(alpha, 0.3, s_switch + 1e-7);
        assert!(
            (left - right).abs() / left < 1e-5,
            "discontinuity at switch: {left} vs {right}"
        );
    }

    #[test]
    fn lattice_scores_match_finite_differences_including_floc_boundary() {
        let fam = LognormalLattice { floc: 1.0, h: 0.5 };
        let th = [0.4, libm::log(0.7)];
        let eps = 1e-6;
        for &y in &[1.0, 1.5, 2.5, 5.0, 20.0] {
            let (ll, g) = fam.eval(y, &th).expect("eval");
            assert!(ll.is_finite() && ll <= 0.0, "y={y}: ll={ll}");
            for k in 0..2 {
                let mut tp = th;
                let mut tm = th;
                tp[k] += eps;
                tm[k] -= eps;
                let fd = (fam.eval(y, &tp).unwrap().0 - fam.eval(y, &tm).unwrap().0) / (2.0 * eps);
                assert!(
                    (g[k] - fd).abs() <= 1e-7 * (1.0 + fd.abs()),
                    "y={y} k={k}: got={} fd={fd}",
                    g[k]
                );
            }
        }
    }
}
