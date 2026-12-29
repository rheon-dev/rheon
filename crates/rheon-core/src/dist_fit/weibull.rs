//! Weibull minimum distribution (`scipy.stats.weibull_min`) for `dist_fit`:
//! with fixed lower bound `floc` (default `0.0`), `scale = λ > 0` and shape
//! `c > 0` (`c_<t>`), for `x = y − floc > 0`, `w = ln x − ln λ`, and
//! `u = (x / λ)^c = exp(c w)`:
//!
//! ```text
//! ln f(y) = ln c − ln λ + (c − 1) w − u
//! ```
//!
//! **Stepped coordinates `θ = (ln λ, ln c)`:**
//!
//! ```text
//! ∂ℓ/∂ln λ = c (u − 1),                 ∂ℓ/∂ln c = 1 + (1 − u) ln u
//! −∂²ℓ/∂(ln λ)² = c² u,                 −∂²ℓ/∂ln λ ∂ln c = c (1 − u − u ln u)
//! −∂²ℓ/∂(ln c)² = u (ln u)² + (u − 1) ln u
//! ```
//!
//! **Closed-form expected Fisher information** (with `u ~ Exp(1)`):
//!
//! ```text
//! I_{ln λ, ln λ} = c²,    I_{ln λ, ln c} = −c (1 − γ_E),    I_{ln c, ln c} = π²/6 + (1 − γ_E)²
//! ```
//!
//! (equivalently in `(ln λ, c)`: `c²`, `−(1 − γ_E)`, `(π²/6 + (1 − γ_E)²)/c²`,
//! with constant determinant `det I(ln λ, ln c) = (π²/6) c² > 0`).
//!
//! **CDF, quantile, and lower expected shortfall:**
//!
//! ```text
//! F(y) = 1 − exp(−u) = −expm1(−u),    S(y) = exp(−u)
//! q_p  = floc + λ (−ln(1 − p))^{1/c}
//! ES_α = floc + λ Γ(1 + 1/c) P(1 + 1/c, −ln(1 − α)) / α
//! ```
//!
//! **Lattice fit (`resolution = Some(h)`).** The interval probability factors
//! cleanly without cancellation or tail underflow as
//! `ln P_h = −u_a + ln(−expm1(−(u_b − u_a)))`, with closed-form scores in both
//! coordinates.
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use super::fit2::{Family2, Packed2, Theta2};
use super::lattice::{GL8, Shape, mid_pit, positive_lattice_info};
use super::start::Start;
use crate::special::{gammainc, ln_gamma};

/// Euler–Mascheroni constant `γ_E`.
#[allow(clippy::approx_constant)]
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// `1 − γ_E`.
const ONE_MINUS_GAMMA: f64 = 1.0 - EULER_GAMMA;
/// `π²/6 + (1 − γ_E)²`.
const I_LNC_LNC: f64 =
    std::f64::consts::PI * std::f64::consts::PI / 6.0 + ONE_MINUS_GAMMA * ONE_MINUS_GAMMA;
/// `π / √6`, Gumbel standard-deviation conversion for `ln(x)`.
const PI_OVER_SQRT6: f64 = 1.282_549_830_161_864;

/// Lower bound on Weibull shape `c`.
pub(super) const C_MIN: f64 = 0.02;
/// Upper bound on Weibull shape `c`.
pub(super) const C_MAX: f64 = 1e4;

/// Continuous log density `ln f(floc + x)` for `x = y − floc`.
/// Returns `-inf` for `x <= 0`.
pub(super) fn log_density(x: f64, ln_scale: f64, ln_c: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return f64::NEG_INFINITY;
    }
    let c = libm::exp(ln_c);
    let w = libm::log(x) - ln_scale;
    let cw = c * w;
    let u = libm::exp(cw);
    ln_c - ln_scale + (c - 1.0) * w - u
}

/// `(F(floc + x), S(floc + x))`, exact in both tails; `(0.0, 1.0)` for `x <= 0`.
pub(super) fn cdf_sf(x: f64, ln_scale: f64, ln_c: f64) -> (f64, f64) {
    if x <= 0.0 || x.is_nan() {
        return (0.0, 1.0);
    }
    let c = libm::exp(ln_c);
    let u = libm::exp(c * (libm::log(x) - ln_scale));
    if !u.is_finite() {
        return (1.0, 0.0);
    }
    (-libm::expm1(-u), libm::exp(-u))
}

/// Quantile offset `q_p − floc = λ (−ln(1 − p))^{1/c}`.
pub(super) fn ppf_offset(p: f64, ln_scale: f64, ln_c: f64) -> f64 {
    let c = libm::exp(ln_c);
    let t = -libm::log1p(-p);
    libm::exp(ln_scale + libm::log(t) / c)
}

/// Lower expected shortfall offset `E[X | X ≤ q_α] = λ Γ(1 + 1/c) P(1 + 1/c, t_α) / α`
/// where `t_α = −ln(1 − α)`. Uses the exact `Γ`-free power series in log space
/// whenever `t_α ≤ a + 1` so `Γ(1 + 1/c) · P` never forms `inf * 0 = NaN` even
/// for small `c`.
pub(super) fn lower_es_offset(alpha: f64, ln_scale: f64, ln_c: f64) -> f64 {
    let c = libm::exp(ln_c);
    let t = -libm::log1p(-alpha);
    let a = 1.0 + 1.0 / c;
    if t <= a + 1.0 {
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..400 {
            term *= t / (a + k as f64);
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        let ln_val =
            ln_scale + a * libm::log(t) - t - libm::log(a) - libm::log(alpha) + libm::log(sum);
        libm::exp(ln_val)
    } else {
        let p = gammainc(a, t);
        let ln_val = ln_scale + ln_gamma(a) + libm::log(p) - libm::log(alpha);
        libm::exp(ln_val)
    }
}

/// Closed-form expected Fisher information in `(ln scale, ln c)`, packed `[00, 01, 11]`.
pub(super) fn expected_info(ln_c: f64) -> Packed2 {
    let c = libm::exp(ln_c);
    [c * c, -c * ONE_MINUS_GAMMA, I_LNC_LNC]
}

/// Continuous log density, score, and observed information at `x = y − floc > 0`.
pub(super) fn eval_cont(x: f64, theta: &Theta2) -> Option<(f64, Theta2, Packed2)> {
    if x <= 0.0 || x.is_nan() {
        return None;
    }
    let [ln_s, ln_c] = *theta;
    let c = libm::exp(ln_c);
    let w = libm::log(x) - ln_s;
    let cw = c * w;
    let u = libm::exp(cw);
    if !(c.is_finite() && u.is_finite()) {
        return None;
    }
    let ll = ln_c - ln_s + (c - 1.0) * w - u;
    let g = [c * (u - 1.0), 1.0 + (1.0 - u) * cw];
    let obs = [
        c * c * u,
        c * (1.0 - u - u * cw),
        u * cw * cw + (u - 1.0) * cw,
    ];
    let ok = ll.is_finite() && g.iter().all(|v| v.is_finite()) && obs.iter().all(|v| v.is_finite());
    ok.then_some((ll, g, obs))
}

/// The cell `[y − h/2, y + h/2]` above `floc`, cut at 0, as its lower edge and
/// its width. The width is the step's own wherever the cell is whole: the
/// difference of the two edges is a multiple of `y`'s last place, 2% off at a
/// step of 0.01 around `10¹²`.
fn lattice_cell(y: f64, floc: f64, h: f64) -> (f64, f64) {
    let half = 0.5 * h;
    let ax = y - half - floc;
    if ax > 0.0 {
        (ax, h)
    } else {
        (0.0, y + half - floc)
    }
}

/// Exact interval log probability and score in `(ln scale, ln c)` on `[ax, ax +
/// width]` (`ax ≥ 0`, `width > 0`).
///
/// The width enters only as `r = c ln(1 + width/ax)`, the cell's length in `c
/// ln x`: the two edges' logarithms agree in all the digits but those of
/// `width/ax`, so their difference would lose the cell far from `floc`.
pub(super) fn eval_interval(ax: f64, width: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
    if !(width > 0.0 && ax >= 0.0) {
        return None;
    }
    let [ln_s, ln_c] = *theta;
    let c = libm::exp(ln_c);
    if !(c > 0.0 && c.is_finite()) {
        return None;
    }
    let (cwa, ua) = if ax > 0.0 {
        let cw = c * (libm::log(ax) - ln_s);
        (cw, libm::exp(cw))
    } else {
        (0.0, 0.0)
    };
    // `ln(bx/ax)`, infinite on the boundary bin, which has no lower edge to
    // cancel against.
    let ratio = libm::log1p(width / ax);
    let (cwb, ub, du) = if c * ratio < std::f64::consts::LN_2 {
        // `ub < 2 ua`: the difference `ua (e^r − 1)`, with none taken.
        let du = ua * libm::expm1(c * ratio);
        (cwa + c * ratio, ua + du, du)
    } else {
        let cw = c * (libm::log(ax + width) - ln_s);
        let ub = libm::exp(cw);
        (cw, ub, ub - ua)
    };
    // The boundary bin (`ax = 0`, `ua = 0`) takes the closed form at any `ub`,
    // however small.
    if ua.is_finite() && ub.is_finite() && (ax <= 0.0 || du > 1e-6 * ub.max(1.0)) {
        let d = -libm::expm1(-du);
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        let e_neg = libm::exp(-du);
        let ll = -ua + libm::log(d);
        // Cancellation-free `c (ua − ub e^{−du}) / d = c (ua − du e^{−du} / d)`.
        let g0 = c * (ua - du * e_neg / d);
        let term_b = if e_neg > 0.0 { ub * cwb * e_neg } else { 0.0 };
        let term_a = if ax > 0.0 { ua * cwa } else { 0.0 };
        let g1 = (term_b - term_a) / d;
        if ll.is_finite() && g0.is_finite() && g1.is_finite() {
            return Some((ll, [g0, g1]));
        }
    }
    // Narrow interval or overflow in `ub`: exact log-space Gauss–Legendre in
    // `w = ln x − ln λ` (note `f(x) dx = c exp(c w − exp(c w)) dw`).
    if ax <= 0.0 {
        return None;
    }
    let half = 0.5 * ratio;
    let mid = libm::log(ax) - ln_s + half;
    let mut ls = [0.0; 8];
    let mut ws = [0.0; 8];
    let mut gs = [[0.0; 2]; 8];
    let mut lmax = f64::NEG_INFINITY;
    for (idx, &(node, wt)) in GL8.iter().enumerate() {
        for (s_i, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let w = mid + sign * half * node;
            let cw = c * w;
            let u = libm::exp(cw);
            if !u.is_finite() {
                return None;
            }
            let l = ln_c + cw - u;
            let slot = 2 * idx + s_i;
            ls[slot] = l;
            ws[slot] = half * wt;
            gs[slot] = [c * (u - 1.0), 1.0 + (1.0 - u) * cw];
            if l > lmax {
                lmax = l;
            }
        }
    }
    if !lmax.is_finite() {
        return None;
    }
    let mut sum_w = 0.0;
    let mut sum_g = [0.0; 2];
    for i in 0..8 {
        let ew = ws[i] * libm::exp(ls[i] - lmax);
        sum_w += ew;
        sum_g[0] += ew * gs[i][0];
        sum_g[1] += ew * gs[i][1];
    }
    if !(sum_w > 0.0 && sum_w.is_finite()) {
        return None;
    }
    let ll = lmax + libm::log(sum_w);
    let g = [sum_g[0] / sum_w, sum_g[1] / sum_w];
    (ll.is_finite() && g[0].is_finite() && g[1].is_finite()).then_some((ll, g))
}

/// Interval `(mid_pit, ln P_h)` for `y` under lattice step `h > 0`.
pub(super) fn lattice_scores(y: f64, floc: f64, ln_scale: f64, ln_c: f64, h: f64) -> (f64, f64) {
    let (ax, width) = lattice_cell(y, floc, h);
    let (fa, _) = cdf_sf(ax, ln_scale, ln_c);
    let (fb, _) = cdf_sf(ax + width, ln_scale, ln_c);
    let pit = mid_pit(fa, fb);
    let ll = eval_interval(ax, width, &[ln_scale, ln_c])
        .map(|(l, _)| l)
        .unwrap_or(f64::NEG_INFINITY);
    (pit, ll)
}

fn ln_c_bounds() -> (f64, f64) {
    (libm::log(C_MIN), libm::log(C_MAX))
}

/// Continuous Weibull family (`resolution = None`), fitted in `θ = (ln scale, ln c)`.
pub(super) struct WeibullCont {
    pub(super) floc: f64,
}

impl Family2 for WeibullCont {
    fn param_box(&self, _floc: Option<f64>) -> (Theta2, Theta2) {
        let (lo_c, hi_c) = ln_c_bounds();
        ([f64::NEG_INFINITY, lo_c], [f64::INFINITY, hi_c])
    }

    fn eval(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
        eval_cont(y - self.floc, theta).map(|(ll, g, _)| (ll, g))
    }

    fn observed_info(&self, y: f64, theta: &Theta2) -> Option<Packed2> {
        eval_cont(y - self.floc, theta).map(|(_, _, obs)| obs)
    }

    fn info(&self, theta: &Theta2) -> Option<Packed2> {
        let i = expected_info(theta[1]);
        i.iter().all(|v| v.is_finite()).then_some(i)
    }

    fn initial_guess(
        &self,
        start: &Start,
        w: f64,
        _kappa: f64,
        _floc: Option<f64>,
    ) -> Option<Theta2> {
        // Exact Gumbel method-of-moments on `ln(y − floc)`:
        // `E[ln X] = ln λ − γ_E / c`, `Var(ln X) = π² / (6 c²)`.
        let rows = start.rows_slice();
        let mut mean_l = 0.0;
        for r in rows {
            let x = r[0] - self.floc;
            if x <= 0.0 || x.is_nan() {
                return None;
            }
            mean_l += (r[1] / w) * libm::log(x);
        }
        let mut var_l = 0.0;
        for r in rows {
            let d = libm::log(r[0] - self.floc) - mean_l;
            var_l += (r[1] / w) * d * d;
        }
        if !(var_l > 0.0 && var_l.is_finite()) {
            return None;
        }
        let c0 = (PI_OVER_SQRT6 / libm::sqrt(var_l)).clamp(C_MIN, C_MAX);
        let ln_s0 = mean_l + EULER_GAMMA / c0;
        let th = [ln_s0, libm::log(c0)];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &Theta2) -> Vec<Theta2> {
        vec![[1.0, 0.0], [0.0, 1.0]]
    }

    fn theta_in_bounds(&self, theta: &Theta2, _floc: Option<f64>) -> bool {
        let (lo_c, hi_c) = ln_c_bounds();
        theta[0].is_finite() && (lo_c..=hi_c).contains(&theta[1])
    }
}

/// Lattice Weibull family (`resolution = Some(h)`), fitted in `θ = (ln scale, ln c)`.
pub(super) struct WeibullLattice {
    pub(super) floc: f64,
    pub(super) h: f64,
}

impl Family2 for WeibullLattice {
    fn param_box(&self, _floc: Option<f64>) -> (Theta2, Theta2) {
        let (lo_c, hi_c) = ln_c_bounds();
        ([f64::NEG_INFINITY, lo_c], [f64::INFINITY, hi_c])
    }

    fn eval(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
        let (ax, width) = lattice_cell(y, self.floc, self.h);
        eval_interval(ax, width, theta)
    }

    fn info(&self, theta: &Theta2) -> Option<Packed2> {
        let [ln_s, ln_c] = *theta;
        let c = libm::exp(ln_c);
        let scale = libm::exp(ln_s);
        if !(c > 0.0 && c.is_finite() && scale > 0.0 && scale.is_finite()) {
            return None;
        }
        let cont = expected_info(ln_c);
        let (f0, _) = cdf_sf(0.5 * self.h, ln_s, ln_c);
        let scale_hint = if f0 >= 1e-4 {
            self.h
        } else {
            scale / c.max(1.0)
        };
        positive_lattice_info(
            self.floc,
            scale_hint,
            self.h,
            cont,
            &Shape {
                // `((c − 1)/c)^(1/c)` of the scale.
                mode: if c > 1.0 {
                    scale * libm::exp(libm::log1p(-1.0 / c) / c)
                } else {
                    0.0
                },
                bulk: ln_s,
                width: 1.0 / c,
                left: 1.0 / c,
            },
            |y| self.eval(y, theta),
            |y| self.eval(y, theta),
            |x| cdf_sf(x - self.floc, ln_s, ln_c),
            |d| eval_cont(d, theta).map(|(lf, g, _)| (lf, g)),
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
        let c0 = if var_l > 0.0 {
            (PI_OVER_SQRT6 / libm::sqrt(var_l)).clamp(C_MIN.max(0.1), C_MAX.min(100.0))
        } else {
            1.0
        };
        let ln_s0 = mean_l + EULER_GAMMA / c0;
        let th = [ln_s0, libm::log(c0)];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &Theta2) -> Vec<Theta2> {
        vec![[1.0, 0.0], [0.0, 1.0]]
    }

    fn theta_in_bounds(&self, theta: &Theta2, _floc: Option<f64>) -> bool {
        let (lo_c, hi_c) = ln_c_bounds();
        theta[0].is_finite() && (lo_c..=hi_c).contains(&theta[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cont_scores_hessian_and_fisher_match_derivatives_and_oracle_solve() {
        let eps = 1e-6;
        for &(scale, c) in &[(1.0, 0.5), (2.5, 1.0), (0.4, 2.2), (5.0, 6.0)] {
            let th = [libm::log(scale), libm::log(c)];
            for &x in &[0.1, 0.7, 1.8, 5.0] {
                let (ll, g, obs) = eval_cont(x, &th).expect("eval");
                assert!(ll.is_finite());
                for k in 0..2 {
                    let mut tp = th;
                    let mut tm = th;
                    tp[k] += eps;
                    tm[k] -= eps;
                    let (lp, gp, _) = eval_cont(x, &tp).unwrap();
                    let (lm, gm, _) = eval_cont(x, &tm).unwrap();
                    let fd_g = (lp - lm) / (2.0 * eps);
                    assert!(
                        (g[k] - fd_g).abs() <= 1e-7 * (1.0 + fd_g.abs()),
                        "score mismatch: got={} fd={fd_g}",
                        g[k]
                    );
                    let fd_h0 = -(gp[0] - gm[0]) / (2.0 * eps);
                    let fd_h1 = -(gp[1] - gm[1]) / (2.0 * eps);
                    let h0 = if k == 0 { obs[0] } else { obs[1] };
                    let h1 = if k == 0 { obs[1] } else { obs[2] };
                    assert!((h0 - fd_h0).abs() <= 1e-6 * (1.0 + fd_h0.abs()));
                    assert!((h1 - fd_h1).abs() <= 1e-6 * (1.0 + fd_h1.abs()));
                }
            }
            // Verify expected Fisher solve matches `crate::oracle::solve`.
            let i = expected_info(th[1]);
            let mat = vec![i[0], i[1], i[1], i[2]];
            let rhs = [1.3, -0.7];
            let oracle_x = crate::oracle::solve(&mat, &rhs);
            let got =
                super::super::trusted::solve(&[[i[0], i[1]], [i[1], i[2]]], &rhs, [true, true])
                    .unwrap();
            assert!((got[0] - oracle_x[0]).abs() < 1e-13);
            assert!((got[1] - oracle_x[1]).abs() < 1e-13);
        }
    }

    /// The boundary bin `[floc, floc + h/2]` has probability
    /// `1 − exp(−u_b)` however small `u_b` is: with no lower edge there is no
    /// difference to cancel, so a bin far below the scale is scored and
    /// learned, not dropped as if it had no probability.
    #[test]
    fn a_boundary_bin_far_below_the_scale_has_its_probability() {
        let fam = WeibullLattice { floc: 0.0, h: 1.0 };
        let eps = 1e-6;
        for &(scale, c) in &[(100.0, 3.0), (1000.0, 2.0), (50.0, 6.0)] {
            let th = [libm::log(scale), libm::log(c)];
            let ub: f64 = (0.5_f64 / scale).powf(c);
            assert!(ub < 1e-6, "the case must sit below the narrow-bin guard");
            let (ll, g) = fam
                .eval(0.0, &th)
                .expect("the boundary bin has a probability");
            let want = (-(-ub).exp_m1()).ln();
            assert!(
                (ll - want).abs() <= 1e-12 * want.abs(),
                "ll={ll} want={want}"
            );
            for k in 0..2 {
                let mut tp = th;
                let mut tm = th;
                tp[k] += eps;
                tm[k] -= eps;
                let fd =
                    (fam.eval(0.0, &tp).unwrap().0 - fam.eval(0.0, &tm).unwrap().0) / (2.0 * eps);
                assert!(
                    (g[k] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                    "k={k}: {} vs {fd}",
                    g[k]
                );
            }
            let (_, score) = lattice_scores(0.0, 0.0, th[0], th[1], 1.0);
            assert!((score - want).abs() <= 1e-12 * want.abs());
        }
    }

    #[test]
    fn interval_scores_match_finite_differences_and_es_is_finite_for_small_c() {
        let eps = 1e-6;
        for &(scale, c, h) in &[(1.5, 0.5, 0.5), (2.0, 1.0, 0.5), (3.0, 2.5, 1.0)] {
            let fam = WeibullLattice { floc: 0.5, h };
            let th = [libm::log(scale), libm::log(c)];
            for &y in &[0.5, 1.0, 2.0, 5.0, 12.0] {
                let (ll, g) = fam.eval(y, &th).expect("eval");
                assert!(ll.is_finite() && ll <= 0.0);
                for k in 0..2 {
                    let mut tp = th;
                    let mut tm = th;
                    tp[k] += eps;
                    tm[k] -= eps;
                    let fd =
                        (fam.eval(y, &tp).unwrap().0 - fam.eval(y, &tm).unwrap().0) / (2.0 * eps);
                    assert!(
                        (g[k] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                        "c={c} y={y} k={k}: got={} fd={fd}",
                        g[k]
                    );
                }
            }
        }
        // Small c ES never forms inf * 0 = NaN.
        for &c in &[0.02, 0.05, 0.2, 1.0, 5.0] {
            for &alpha in &[1e-6, 0.05, 0.5, 0.95] {
                let q = ppf_offset(alpha, 0.3, libm::log(c));
                let es = lower_es_offset(alpha, 0.3, libm::log(c));
                assert!(!es.is_nan(), "c={c} alpha={alpha}: es is NaN");
                if q.is_finite() {
                    assert!(es.is_finite() && es >= 0.0 && es <= q * (1.0 + 1e-12));
                }
            }
        }
    }
}

#[cfg(test)]
mod am_tests;
#[cfg(test)]
mod mutant_tests;
