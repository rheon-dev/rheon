//! One target's generalized error fit for `dist_fit`: the weighted maximum
//! likelihood of `θ = (loc, ln scale, ν)`, stepped one row at a time, as the
//! Student's t's is (`t_fit`).
//!
//! **The start** is the method of moments on the kurtosis. For the standard
//! GED, `κ(ν) = E z⁴ / (E z²)² = Γ(5/ν) Γ(1/ν) / Γ(3/ν)²`, decreasing in
//! `ν`. The sample's `κ` is solved for `ν` by bisection on `ln ν` over the
//! search's bounds, and the scale from the variance:
//!
//! ```text
//! ν₀ = κ⁻¹(κ_sample),   ln s₀ = ½ ln σ² + ln(s/σ)(ν₀),   loc₀ = the mean (or floc)
//! ```
//!
//! taken on the first learned row whose checks pass: a positive, finite
//! variance and kurtosis, a finite start, and a scale the start's own
//! information pins down: the standard error of `ln s` at most 1/4, a
//! precision and not a count.
//!
//! **Each learned row** of weight `w > 0` moves the fit to the maximum of the
//! quadratic the rows before it make, at their decayed weight `λW` and the
//! expected (Fisher) information at the fit before the row, plus the row's
//! own log density:
//!
//! ```text
//! θ_n = argmax_θ  w log f(y_n; θ) − ½ λW (θ − θ_{n−1})ᵀ I(θ_{n−1}) (θ − θ_{n−1}),   ν ∈ [ν_min, ν_max]
//! ```
//!
//! Each step is Fisher scoring on that objective: the direction solves
//! `(λW I(θ_{n−1}) + w I(θ)) d = ∇`, and the step is halved until the
//! objective rises, so every accepted step increases it. The row stops the
//! iteration on its decrement, when the gain a further step promises is below
//! `10⁻¹⁵ w`, or where halving finds no gain.
//!
//! **Convergence.** With `H = W I(θ)` and the surrogate of every learned row,
//! `Σ ω [g_i − J_i (θ − θ_i)]` with `J_i` the row's expected information at
//! the fit it was learned at, the Newton decrement `Gᵀ H⁻¹ G` is twice the log
//! likelihood a step to the maximum would gain. The fit is converged while it
//! is at most what sampling noise puts between the truth and the maximum at
//! 95%, `χ²_p(0.95) Σω²/W`.
//!
//! **The shape.** The normal is `ν = 2`, an interior point of the parameter
//! set. The Wald statistic `(ν − 2)² / Var(ν)`, with `Var(ν) = [H⁻¹]_νν Σω²/W`,
//! is `χ²₁` under the normal; the shape is identified while it exceeds the
//! `χ²₁` 95% quantile, 3.8415.

use serde::{Deserialize, Serialize};

use super::super::t_fit::third_fourth;
use super::{expected_info, ln_scale_per_sigma, log_density, scores};
use crate::EwDiag;
use crate::special::{digamma, ln_gamma, trigamma};

/// The shape's lower bound. `ν = ½` is where the location's information
/// diverges (its score has variance `Γ(2 − 1/ν)/Γ(1/ν)`, finite only for
/// `ν > ½`), so the search stays strictly above it.
pub(super) const NU_MIN: f64 = 0.55;
/// The shape's upper bound: `ν = 200` is a box to within a part in 10⁵.
pub(super) const NU_MAX: f64 = 200.0;
/// `χ²_p`'s 0.95 quantile, `p = 1, 2, 3` (`scipy.stats.chi2.ppf(0.95, p)`).
const CHI2_95: [f64; 3] = [
    3.841_458_820_694_124,
    5.991_464_547_107_979,
    7.814_727_903_251_178,
];
/// `χ²₁`'s 0.95 quantile, the Wald test of the normal's `ν = 2`.
const WALD_95: f64 = 3.841_458_820_694_124;
/// The largest standard error of the start's `ln scale` at which it is taken.
const START_SE: f64 = 0.25;
/// A safety bound on one row's iterations: the decrement or a failed
/// halving stops it first.
const MAX_NEWTON: usize = 64;
/// The smallest step a halving tries, `2⁻³⁰`.
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

/// Why a started GED fit reports less than all it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GedStatus {
    /// Not started, or the decrement is above the noise.
    NotConverged,
    /// Converged, but the Wald test does not tell the shape from the normal's.
    ShapeUnidentified,
    /// Everything reports.
    Identified,
}

/// One target's GED fit. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct GedFit {
    /// `Σ ω²`, every learned row's squared weight, decayed by `λ²`.
    w2: f64,
    /// The weighted central third and fourth moments, as the t's are.
    c3: f64,
    c4: f64,
    /// The fit, from the moment start on.
    fit: Option<GedState>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GedState {
    /// `(loc, ln scale, ν)`.
    theta: [f64; 3],
    /// The surrogate's gradient at `theta`.
    grad: [f64; 3],
    /// Its curvature, `Σ ω J_i`, packed `[00, 01, 02, 11, 12, 22]`.
    curv: [f64; 6],
}

type Mat = [[f64; 3]; 3];

/// `Σ`'s packed upper triangle as a symmetric matrix.
fn full(p: &[f64; 6]) -> Mat {
    [[p[0], p[1], p[2]], [p[1], p[3], p[4]], [p[2], p[4], p[5]]]
}

/// The expected information of `w` rows at `θ`, packed as [`full`] reads it.
/// The location's entry is `I(ν)/s²` (the standardized GED's, `s = 1`).
fn info_at(w: f64, theta: &[f64; 3]) -> [f64; 6] {
    let s2 = libm::exp(2.0 * theta[1]);
    let [i_mm, _, _, i_ss, i_sn, i_nn] = expected_info(theta[2]);
    [w * i_mm / s2, 0.0, 0.0, w * i_ss, w * i_sn, w * i_nn]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mat_vec(m: &Mat, v: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| dot(&m[i], v))
}

/// `Σ` as the packed upper triangle is added to `acc`, weighted by `w`.
fn axpy(acc: &mut [f64; 6], w: f64, p: &[f64; 6]) {
    for (a, b) in acc.iter_mut().zip(p) {
        *a += w * b;
    }
}

/// The inverse of a symmetric 3×3 by cofactors, `None` when singular.
fn inv3(m: &Mat) -> Option<Mat> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !(det.is_finite() && det != 0.0) {
        return None;
    }
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let inv = [[c00, c10, c20], [c01, c11, c21], [c02, c12, c22]];
    Some(inv.map(|r| r.map(|v| v / det)))
}

/// `M x = b` on the free coordinates (the others held at 0), by Gaussian
/// elimination with partial pivoting; `None` if a pivot vanishes or the
/// answer is not finite.
fn solve(m: &Mat, b: &[f64; 3], free: [bool; 3]) -> Option<[f64; 3]> {
    let idx: Vec<usize> = (0..3).filter(|&i| free[i]).collect();
    let k = idx.len();
    if k == 0 {
        return Some([0.0; 3]);
    }
    let mut a: Vec<Vec<f64>> = idx
        .iter()
        .map(|&i| {
            let mut row: Vec<f64> = idx.iter().map(|&j| m[i][j]).collect();
            row.push(b[i]);
            row
        })
        .collect();
    for col in 0..k {
        let piv = (col..k).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if !(a[piv][col].abs() > 0.0) {
            return None;
        }
        a.swap(col, piv);
        for r in col + 1..k {
            let f = a[r][col] / a[col][col];
            for c in col..=k {
                let v = a[col][c];
                a[r][c] -= f * v;
            }
        }
    }
    let mut x = [0.0; 3];
    for col in (0..k).rev() {
        let mut s = a[col][k];
        for c in col + 1..k {
            s -= a[col][c] * x[idx[c]];
        }
        x[idx[col]] = s / a[col][col];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The log likelihood of `y` at `θ` and its score `(∂/∂μ, ∂/∂ln s, ∂/∂ν)`,
/// per unit weight; `None` where a term is not finite.
fn eval(y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
    let s = libm::exp(theta[1]);
    let nu = theta[2];
    let z = (y - theta[0]) / s;
    if !z.is_finite() {
        return None;
    }
    let ll = log_density(z, nu) - theta[1];
    let [d_mu, d_lns, d_nu] = scores(z, nu);
    let sc = [d_mu / s, d_lns, d_nu];
    (ll.is_finite() && sc.iter().all(|v| v.is_finite())).then_some((ll, sc))
}

/// The row's observed information per unit weight, `−∂²ℓ/∂θ²`, packed as
/// [`full`] reads it, from `T = |z|^ν` and `u = ln|z|`:
///
/// ```text
/// O_μμ = ν(ν−1) T/(z² s²),  O_μ,ln s = ν² T/(z s),  O_μ,ν = −(T/z)(1 + ν u)/s
/// O_ln s,ln s = ν² T,       O_ln s,ν = −T(1 + ν u),
/// O_νν = g² + 2g³ψ(g) + g⁴ψ′(g) + T u²,   g = 1/ν
/// ```
///
/// `None` at `z = 0`, where the row's terms are not all finite.
fn obs_at(y: f64, theta: &[f64; 3]) -> Option<[f64; 6]> {
    let s = libm::exp(theta[1]);
    let a = theta[2];
    let z = (y - theta[0]) / s;
    if z == 0.0 || !z.is_finite() {
        return None;
    }
    let g = 1.0 / a;
    let t = libm::pow(z.abs(), a);
    let u = z.abs().ln();
    let o_mm = a * (a - 1.0) * t / (z * z * s * s);
    let o_ms = a * a * t / (z * s);
    let o_ma = -(t / z) * (1.0 + a * u) / s;
    let o_ss = a * a * t;
    let o_sa = -t * (1.0 + a * u);
    let o_aa = g * g + 2.0 * g * g * g * digamma(g) + g.powi(4) * trigamma(g) + t * u * u;
    let o = [o_mm, o_ms, o_ma, o_ss, o_sa, o_aa];
    o.iter().all(|v| v.is_finite()).then_some(o)
}

/// `κ(ν) = Γ(5/ν) Γ(1/ν) / Γ(3/ν)²`, the standardized GED's kurtosis.
fn kappa(nu: f64) -> f64 {
    let g = 1.0 / nu;
    libm::exp(ln_gamma(5.0 * g) + ln_gamma(g) - 2.0 * ln_gamma(3.0 * g))
}

/// The shape whose kurtosis is `target`, by bisection on `ln ν` over the
/// search's bounds: the bound it lies past when it is outside them.
fn shape_for_kappa(target: f64) -> f64 {
    if target >= kappa(NU_MIN) {
        return NU_MIN;
    }
    if target <= kappa(NU_MAX) {
        return NU_MAX;
    }
    let (mut lo, mut hi) = (NU_MIN.ln(), NU_MAX.ln());
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if kappa(mid.exp()) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).exp()
}

impl GedFit {
    pub(super) fn new() -> Self {
        Self {
            w2: 0.0,
            c3: 0.0,
            c4: 0.0,
            fit: None,
        }
    }

    pub(super) fn started(&self) -> bool {
        self.fit.is_some()
    }

    /// `(loc, scale, ν)`, once started.
    pub(super) fn params(&self) -> Option<(f64, f64, f64)> {
        self.fit
            .as_ref()
            .map(|f| (f.theta[0], libm::exp(f.theta[1]), f.theta[2]))
    }

    /// Every sum ages by the row's decay `lam`; the fit does not move.
    pub(super) fn decay(&mut self, lam: f64) {
        self.w2 *= lam * lam;
        if let Some(f) = &mut self.fit {
            for v in &mut f.curv {
                *v *= lam;
            }
            for v in &mut f.grad {
                *v *= lam;
            }
        }
    }

    /// The third and fourth moments take the row `x` (already shifted by
    /// `floc`) of weight `w > 0`, as the t's do.
    pub(super) fn learn_moments(&mut self, m: &EwDiag, x: f64, lam: f64, w: f64) {
        self.w2 += w * w;
        (self.c3, self.c4) = third_fourth(self.c3, self.c4, m, x, lam, w);
    }

    /// The moment start, tried on a learned row once the shared accumulator
    /// `m` has taken it: whether it was taken.
    pub(super) fn try_start(&mut self, m: &EwDiag, floc: Option<f64>) -> bool {
        let (hi, lo) = m.mean_pair(0);
        let mean = hi + lo;
        let c2 = m.var(0);
        let (loc, var, kappa_s) = match floc {
            None => (mean, c2, self.c4 / (c2 * c2)),
            Some(f) => {
                let raw2 = c2 + mean * mean;
                let m2 = mean * mean;
                let raw4 = self.c4 + 4.0 * mean * self.c3 + 6.0 * m2 * c2 + m2 * m2;
                (f, raw2, raw4 / (raw2 * raw2))
            }
        };
        if !(var > 0.0 && var.is_finite() && kappa_s.is_finite() && kappa_s > 0.0) {
            return false;
        }
        let nu = shape_for_kappa(kappa_s);
        let ln_s = 0.5 * libm::log(var) + ln_scale_per_sigma(nu);
        if !ln_s.is_finite() {
            return false;
        }
        let theta = [loc, ln_s, nu];
        let w0 = m.n_eff();
        let info = info_at(w0, &theta);
        let Some(inv) = inv3(&full(&info)) else {
            return false;
        };
        let se2 = inv[1][1] * self.w2 / w0;
        if !(info.iter().all(|v| v.is_finite()) && se2 <= START_SE * START_SE) {
            return false;
        }
        self.fit = Some(GedState {
            theta,
            grad: [0.0; 3],
            curv: info,
        });
        true
    }

    /// Learn the row `y` of weight `w > 0`, the sums already decayed and
    /// `w_before` the weight of the rows before it at the row's decay. A row
    /// whose terms are not finite at the fit is not learned.
    pub(super) fn learn(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool) {
        let Some(st) = &mut self.fit else { return };
        let Some((ll0, sc0)) = eval(y, &st.theta) else {
            return;
        };
        let theta = st.theta;
        let prior = full(&info_at(w_before, &theta));
        let delta = |c: &[f64; 3]| [0, 1, 2].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &[f64; 3]| {
            let d = delta(c);
            let hd = mat_vec(&prior, &d);
            w * ll - 0.5 * dot(&d, &hd)
        };
        let mut cur = theta;
        let mut e = (ll0, sc0);
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2].map(|k| w * e.1[k] - hd[k]);
            let mut free = [!fixed_loc, true, true];
            if (cur[2] <= NU_MIN && gr[2] <= 0.0) || (cur[2] >= NU_MAX && gr[2] >= 0.0) {
                free[2] = false;
            }
            let here = full(&info_at(w, &cur));
            let mut m = prior;
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += here[i][j];
                }
            }
            let Some(step) = solve(&m, &gr, free) else {
                break;
            };
            let dec = dot(&step, &gr);
            if dec.is_nan() || 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2].map(|k| cur[k] + t * step[k]);
                c[2] = c[2].clamp(NU_MIN, NU_MAX);
                if let Some(ec) = eval(y, &c) {
                    let v = value(ec.0, &c);
                    if v > val {
                        cur = c;
                        val = v;
                        e = ec;
                        moved = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if !moved {
                break;
            }
        }
        // The surrogate's gradient moves with the fit along its curvature
        // (decayed, before the row joins it), then takes the row's score.
        let d = delta(&cur);
        let cd = mat_vec(&full(&st.curv), &d);
        for ((gk, ek), ck) in st.grad.iter_mut().zip(&e.1).zip(&cd) {
            *gk += w * ek - ck;
        }
        // The location's observed curvature is unbounded at a data point
        // where `ν < 2` (`|z|^(ν−2)` at `z = 0`), so it is taken expected.
        let mut obs = obs_at(y, &cur).unwrap_or_else(|| info_at(1.0, &cur));
        obs[0] = info_at(1.0, &cur)[0];
        axpy(&mut st.curv, w, &obs);
        st.theta = cur;
    }

    /// The fit's standing, read against the target's weight `w_sum`.
    pub(super) fn status(&self, w_sum: f64, fixed_loc: bool) -> GedStatus {
        let Some(st) = &self.fit else {
            return GedStatus::NotConverged;
        };
        let kish = self.w2 / w_sum;
        let h = full(&info_at(w_sum, &st.theta));
        let g = st.grad;
        let nu = st.theta[2];
        let mut free = [!fixed_loc, true, true];
        if (nu <= NU_MIN && g[2] <= 0.0) || (nu >= NU_MAX && g[2] >= 0.0) {
            free[2] = false;
        }
        let Some(step) = solve(&h, &g, free) else {
            return GedStatus::NotConverged;
        };
        let dec = dot(&step, &g);
        let p = free.iter().filter(|f| **f).count();
        if dec.is_nan() || dec > kish * CHI2_95[p - 1] {
            return GedStatus::NotConverged;
        }
        let Some(inv) = inv3(&h) else {
            return GedStatus::ShapeUnidentified;
        };
        let var = inv[2][2] * kish;
        if var > 0.0 && (nu - 2.0) * (nu - 2.0) > WALD_95 * var {
            GedStatus::Identified
        } else {
            GedStatus::ShapeUnidentified
        }
    }

    /// Whether the state's numbers are of a shape and kind a fit can hold:
    /// a restored file's check.
    pub(super) fn sound(&self) -> bool {
        self.fit
            .as_ref()
            .is_none_or(|f| (NU_MIN..=NU_MAX).contains(&f.theta[2]))
    }
}

#[cfg(test)]
mod tests;
