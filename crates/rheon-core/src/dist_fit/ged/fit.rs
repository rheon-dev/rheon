//! One target's generalized error fit for `dist_fit`: the weighted maximum
//! likelihood of `θ = (loc, ln scale, ν)`, stepped one row at a time.
//!
//! **The start** is the normal's: `ν₀ = 2`, `loc₀` the mean (or `floc`) and
//! `scale₀` from the variance, taken on the first learned row whose start
//! information pins the scale down: the standard error of `ln scale` at most
//! 1/4, a precision and not a count. The moment start on the kurtosis was
//! replaced: on early data its `κ` lies past the search and the start
//! jumped to the search's edge, so the rows after it were learned at
//! `|z|^200` (the design record, `docs/records/GED-GUARD.md`).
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
//! Each step is Fisher scoring on that objective, halved until the objective
//! rises; the row stops on its decrement, on a gain below `10⁻¹⁵ w`, or where
//! halving finds no gain.
//!
//! **Convergence: the trusted-share decrement** (`docs/records/GED-GUARD.md`).
//! The state keeps an anchor `θ_a` and three sums over the rows learned since
//! the anchor: `G_T` (the score, transported to the current fit by the
//! curvature), `C_T` (the curvature) and `W_T` (the weight). After a row moves
//! the fit from `θ'` by `d` to `θ`:
//!
//! ```text
//! C'_T = C_T + W_T [I(θ) − I(θ')]
//! G_T ← G_T − ½ (C_T + C'_T) d + w g(y; θ),   C_T ← C'_T + w J(y; θ),   W_T ← W_T + w
//! ```
//!
//! with `I` the expected information of one row and `J` the row's observed
//! information: the location row is expected (`I_μμ`, zero cross terms),
//! since the observed cross terms are unbounded at a data point where
//! `ν < 1`. The trusted rows' curvature moves with the fit by its
//! expectation, and the score is carried by the mean of the curvature at the
//! step's two ends: a curvature left at the fits the rows were learned at
//! goes stale as the shape moves from the start's, and its error in `G_T`
//! only grows. A row whose update stops short of its first-order condition
//! has stopped on the cusp of its own density at `z = 0`, where the
//! location's score takes every value for `ν ≤ 1`; its `g_μ` is then the
//! one that condition picks, the prior's pull `[λW I(θ') d]_μ / w`. A fit that has moved away from its anchor is re-anchored:
//! when `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2` (twice the per-row Kullback–Leibler
//! divergence), `θ_a ← θ` and the three sums are zeroed. The fit is converged
//! iff `W_T ≥ W/2` and `(W/W_T²) G_Tᵀ I(θ)⁻¹ G_T ≤ χ²_p(0.95) Σω²/W`.
//!
//! **The shape.** The normal is `ν = 2`, an interior point of the parameter
//! set. The Wald statistic `(ν − 2)² / Var(ν)`, with `Var(ν) = [H⁻¹]_νν Σω²/W`
//! and `H = W I(θ)`, is `χ²₁` under the normal; the shape is identified while
//! it exceeds the `χ²₁` 95% quantile, 3.8415.

use serde::{Deserialize, Serialize};

use super::{expected_info, ln_scale_per_sigma, log_density, scores};
use crate::EwDiag;
use crate::special::{digamma, trigamma};

/// The shape's lower bound. `ν = ½` is where the location's information
/// diverges (its score has variance `Γ(2 − 1/ν)/Γ(1/ν)`, finite only for
/// `ν > ½`), so the search stays strictly above it.
pub(super) const NU_MIN: f64 = 0.55;
/// The shape's upper bound: `ν = 200` is a box to within a part in 10⁵.
pub(super) const NU_MAX: f64 = 200.0;
/// The start's shape: the normal's.
const NU_START: f64 = 2.0;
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
/// The trust radius: `(θ − θ_a)ᵀ I (θ − θ_a)` above which the anchor moves.
const TRUST_RADIUS2: f64 = 0.2;
/// A safety bound on one row's iterations: the decrement or a failed
/// halving stops it first.
const MAX_NEWTON: usize = 64;
/// The smallest step a halving tries, `2⁻³⁰`.
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

/// Why a started GED fit reports less than all it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::dist_fit) enum GedStatus {
    /// Not started, or the trusted share is under a half or the decrement is
    /// above the noise.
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
    /// The fit, from the start on.
    fit: Option<GedState>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GedState {
    /// `(loc, ln scale, ν)`.
    theta: [f64; 3],
    /// The anchor, the fit the trusted sums are taken at.
    anchor: [f64; 3],
    /// The trusted score sum `G_T`.
    g_t: [f64; 3],
    /// The trusted curvature sum `C_T`, packed `[00, 01, 02, 11, 12, 22]`.
    c_t: [f64; 6],
    /// The trusted weight `W_T`.
    w_t: f64,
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

/// `acc += w p` on packed symmetric matrices.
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
#[allow(clippy::needless_range_loop)] // row and column indices into a 3 x 4 tableau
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
        let d = a[piv][col].abs();
        if d.is_nan() || d <= 0.0 {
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
/// `None` at `z = 0`.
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

/// The row's curvature `J` for the trusted sum: the location row expected,
/// zero cross terms (see the module docs), the rest observed. At a row where
/// the observed is undefined (`z = 0`), the expected.
fn curvature_at(y: f64, theta: &[f64; 3]) -> [f64; 6] {
    let e = info_at(1.0, theta);
    match obs_at(y, theta) {
        Some(o) => [e[0], 0.0, 0.0, o[3], o[4], o[5]],
        None => e,
    }
}

impl GedFit {
    pub(in crate::dist_fit) fn new() -> Self {
        Self { w2: 0.0, fit: None }
    }

    pub(in crate::dist_fit) fn started(&self) -> bool {
        self.fit.is_some()
    }

    /// `(loc, scale, ν)`, once started.
    pub(in crate::dist_fit) fn params(&self) -> Option<(f64, f64, f64)> {
        self.fit
            .as_ref()
            .map(|f| (f.theta[0], libm::exp(f.theta[1]), f.theta[2]))
    }

    /// Every sum ages by the row's decay `lam`; the fit does not move.
    pub(in crate::dist_fit) fn decay(&mut self, lam: f64) {
        self.w2 *= lam * lam;
        if let Some(f) = &mut self.fit {
            for v in &mut f.c_t {
                *v *= lam;
            }
            for v in &mut f.g_t {
                *v *= lam;
            }
            f.w_t *= lam;
        }
    }

    /// Every learned row's weight, before or after the start: `Σ ω²` takes
    /// its square.
    pub(in crate::dist_fit) fn count(&mut self, w: f64) {
        self.w2 += w * w;
    }

    /// The normal's start, tried on a learned row once the shared accumulator
    /// `m` has taken it: whether it was taken. The shape starts at
    /// [`NU_START`]; the start's information must pin the scale to a standard
    /// error of at most [`START_SE`].
    pub(in crate::dist_fit) fn try_start(&mut self, m: &EwDiag, floc: Option<f64>) -> bool {
        let (hi, lo) = m.mean_pair(0);
        let mean = hi + lo;
        let var = match floc {
            None => m.var(0),
            Some(_) => {
                // The second moment about `floc`, the mean of `y − floc` being `mean`.
                m.var(0) + mean * mean
            }
        };
        let loc = floc.unwrap_or(mean);
        if !(var > 0.0 && var.is_finite()) {
            return false;
        }
        let nu = NU_START;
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
            anchor: theta,
            g_t: [0.0; 3],
            c_t: [0.0; 6],
            w_t: 0.0,
        });
        true
    }

    /// Learn the row `y` of weight `w > 0`, the sums already decayed and
    /// `w_before` the weight of the rows before it at the row's decay. A row
    /// whose terms are not finite at the fit is not learned.
    pub(in crate::dist_fit) fn learn(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool) {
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
        // Whether the row's objective reached its first-order condition:
        // the loop stopped on the decrement, not on a failed halving or the
        // iteration bound.
        let mut stationary = false;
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
            if dec.is_nan() {
                break;
            }
            if 0.5 * dec <= 1e-15 * w {
                stationary = true;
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
        // The trusted sums take the row at the fit it was learned to: the
        // score, transported from the fit before the row by the curvature.
        let d = delta(&cur);
        // Where the row's update stopped short of its first-order condition,
        // it stopped on the cusp of its own density at `z = 0` (a kink for
        // `ν ≤ 1`, where the location's score `ν|z|^(ν−1)/s` takes every
        // value): no ascent is left, yet the score there is as large as the
        // halving got close to the cusp, and no transport removes it. Its
        // location score is then the subgradient the first-order condition
        // picks, the prior's pull `[λW I(θ_{n−1}) d]_μ`; the scale's and the
        // shape's are smooth there.
        let mut row = e.1;
        if !stationary && w > 0.0 {
            row[0] = mat_vec(&prior, &d)[0] / w;
        }
        // The trusted rows' curvature moves with the fit: each row's change
        // over the step is taken as its expectation, `W_T [I(θ_n) − I(θ_{n−1})]`,
        // and the score is transported by the mean of the curvature at the
        // two ends. A curvature left at the fits the rows were learned at
        // goes stale as the shape moves, and its error in `G_T` only grows.
        // The change is taken as a difference first, so a fit that does not
        // move leaves the curvature exactly as it was.
        let (i_new, i_old) = (info_at(st.w_t, &cur), info_at(st.w_t, &theta));
        let c_before = st.c_t;
        for ((c, a), b) in st.c_t.iter_mut().zip(&i_new).zip(&i_old) {
            *c += a - b;
        }
        let mut c_mid = c_before;
        axpy(&mut c_mid, 1.0, &st.c_t);
        let cd = mat_vec(&full(&c_mid), &d).map(|v| 0.5 * v);
        for ((gk, ek), ck) in st.g_t.iter_mut().zip(&row).zip(&cd) {
            *gk += w * ek - ck;
        }
        axpy(&mut st.c_t, w, &curvature_at(y, &cur));
        st.w_t += w;
        st.theta = cur;
        // The trust radius: a fit that has moved far from its anchor by the
        // information's measure starts the sums again from itself.
        let da = [0, 1, 2].map(|k| cur[k] - st.anchor[k]);
        let radius2 = dot(&da, &mat_vec(&full(&info_at(1.0, &cur)), &da));
        if radius2 > TRUST_RADIUS2 {
            st.anchor = cur;
            st.g_t = [0.0; 3];
            st.c_t = [0.0; 6];
            st.w_t = 0.0;
        }
    }

    /// The fit's standing, read against the target's weight `w_sum`: the
    /// trusted-share decrement, then the shape's Wald test.
    pub(in crate::dist_fit) fn status(&self, w_sum: f64, fixed_loc: bool) -> GedStatus {
        let Some(st) = &self.fit else {
            return GedStatus::NotConverged;
        };
        if w_sum.is_nan() || w_sum <= 0.0 || st.w_t < 0.5 * w_sum {
            return GedStatus::NotConverged;
        }
        let kish = self.w2 / w_sum;
        let nu = st.theta[2];
        let info = full(&info_at(1.0, &st.theta));
        let mut free = [!fixed_loc, true, true];
        if (nu <= NU_MIN && st.g_t[2] <= 0.0) || (nu >= NU_MAX && st.g_t[2] >= 0.0) {
            free[2] = false;
        }
        let Some(x) = solve(&info, &st.g_t, free) else {
            return GedStatus::NotConverged;
        };
        let p = free.iter().filter(|f| **f).count();
        let stat = w_sum / (st.w_t * st.w_t) * dot(&st.g_t, &x);
        if stat.is_nan() || stat > kish * CHI2_95[p - 1] {
            return GedStatus::NotConverged;
        }
        // The Wald test at the fit: `H = W I(θ)`.
        let h = full(&info_at(w_sum, &st.theta));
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
    pub(in crate::dist_fit) fn sound(&self) -> bool {
        self.fit
            .as_ref()
            .is_none_or(|f| (NU_MIN..=NU_MAX).contains(&f.theta[2]) && f.w_t >= 0.0)
    }
}

#[cfg(test)]
mod tests;
