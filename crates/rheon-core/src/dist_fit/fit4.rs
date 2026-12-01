//! One target's fit of a four-parameter family for `dist_fit` (Johnson's SU,
//! the normal inverse Gaussian): the weighted maximum likelihood of `θ =
//! (loc, ln scale, θ₂, θ₃)`, stepped one row at a time, with the trusted-share
//! convergence guard. The family supplies its log density and scores, its
//! expected information, the row's curvature, its start at the normal's
//! moments and the bounds of its tail coordinate `θ₃` ([`Family4`]); the
//! scheme is the generalized error distribution's (`ged::fit`), in four
//! coordinates.
//!
//! **The start** is taken on the first learned row whose start information
//! pins the scale down: the family at its start shape with the normal's
//! mean (or `floc`) and variance, and the standard error of `ln scale` by
//! the start's information about the location and scale, the shape held, at
//! most 1/4: a precision, not a count.
//!
//! **Each learned row** of weight `w > 0` moves the fit to the maximum of the
//! quadratic the rows before it make, at their decayed weight `λW` and the
//! expected information at the fit before the row, plus the row's own log
//! density:
//!
//! ```text
//! θ_n = argmax_θ  w log f(y_n; θ) − ½ λW (θ − θ_{n−1})ᵀ I(θ_{n−1}) (θ − θ_{n−1}),   θ₃ ∈ [lo, hi]
//! ```
//!
//! Each step is Fisher scoring on that objective, in the metric `(λW + w)
//! I(θ_{n−1})`, halved until the objective rises; the row stops on its
//! decrement, on a gain below `10⁻¹⁵ w`, or where halving finds no gain.
//! The expected information has no closed form in either family; it is a
//! quadrature (each family's module), taken once a learned row at the fit
//! the row leaves and kept with it.
//!
//! **Convergence: the trusted-share decrement.** The state keeps an anchor
//! `θ_a` and three sums over the rows learned since it: `G_T` (the score,
//! transported to the current fit by the curvature), `C_T` (the curvature)
//! and `W_T` (the weight). After a row moves the fit by `d`:
//!
//! ```text
//! G_T ← G_T − C_T d + w g(y; θ),   C_T ← C_T + w J(y; θ),   W_T ← W_T + w
//! ```
//!
//! When `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2` (twice the per-row Kullback–Leibler
//! divergence between the two fits) the anchor moves to `θ` and the sums
//! restart. The fit is converged iff `W_T ≥ W/2` and `(W/W_T²) G_Tᵀ I(θ)⁻¹ G_T
//! ≤ χ²_p(0.95) Σω²/W`, over the `p` coordinates not held at a bound. At a
//! converged fit the statistic is `χ²_p (1 − s)/s` times the Kish factor with
//! `s = W_T/W`, which at `s = ½` is the bound's 5%.
//!
//! **The shape.** The normal is each family's limit, not a point of its
//! parameter set (Johnson's SU at `δ → ∞`, the normal inverse Gaussian at
//! `ζ → ∞`), so no Wald test on `θ` has the normal for its null. The test is
//! the score (Lagrange multiplier) test of the normal against skewness and
//! excess kurtosis, Jarque and Bera's (1980), on the target's weighted
//! moments at their Kish size `n = W²/Σω²`, and one-sided in the kurtosis,
//! which neither family takes below the normal's:
//!
//! ```text
//! LM = n (S²/6 + max(K, 0)²/24),   identified iff LM > 5.1384
//! ```
//!
//! with `S` the skewness and `K` the excess kurtosis (under a fixed location
//! the efficient forms about it, `(m₃ − 3 m₁ m₂)/m₂^{3/2}` and `m₄/m₂² − 3`
//! of the raw moments `mₖ` about `floc`). Under the normal `S√(n/6)` and
//! `K√(n/24)` are independent standard normals, so `LM` is `½χ²₁ + ½χ²₂`, whose
//! 95% quantile is 5.1384 (Self and Liang 1987).

use serde::{Deserialize, Serialize};

use super::t_fit::{TStatus, third_fourth};
use crate::EwDiag;

/// `χ²_p`'s 0.95 quantile, `p = 1, …, 4` (`scipy.stats.chi2.ppf(0.95, p)`).
const CHI2_95: [f64; 4] = [
    3.841_458_820_694_124,
    5.991_464_547_107_979,
    7.814_727_903_251_178,
    9.487_729_036_781_154,
];
/// `½χ²₁ + ½χ²₂`'s 0.95 quantile, the one-sided score test of the normal.
const LM_95: f64 = 5.138_380_785_321_448_5;
/// The largest standard error of the start's `ln scale` at which it is taken.
const START_SE: f64 = 0.25;
/// The trust radius: `(θ − θ_a)ᵀ I (θ − θ_a)` above which the anchor moves.
const TRUST_RADIUS2: f64 = 0.2;
/// A safety bound on one row's iterations: the decrement or a failed
/// halving stops it first.
const MAX_NEWTON: usize = 64;
/// The smallest step a halving tries, `2⁻³⁰`.
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

pub(super) type Theta = [f64; 4];
/// A symmetric 4×4 matrix's upper triangle, `[00, 01, 02, 03, 11, 12, 13, 22,
/// 23, 33]`.
pub(super) type Packed = [f64; 10];
type Mat = [[f64; 4]; 4];

/// What a four-parameter family supplies to [`Fit4`].
pub(super) trait Family4 {
    /// The tail coordinate `θ₃`'s bounds.
    const LO: f64;
    const HI: f64;
    /// The family's own parameters at the stepped `θ`, as its density,
    /// quantile and shortfall read them: `θ` itself unless the family steps
    /// in other coordinates.
    fn natural(theta: &Theta) -> Theta {
        *theta
    }
    /// The log density of `y` at `θ` and its scores, per unit weight; `None`
    /// where a term is not finite.
    fn eval(y: f64, theta: &Theta) -> Option<(f64, [f64; 4])>;
    /// The expected information per unit weight at `θ`, packed; `None` where
    /// it is not finite.
    fn info(theta: &Theta) -> Option<Packed>;
    /// The row's curvature for the trusted sum, given the expected
    /// information `info` at `θ`.
    fn curvature(y: f64, theta: &Theta, info: &Packed) -> Packed;
    /// The start: the family at its start shape with the location `loc` and
    /// the variance `var`.
    fn start(loc: f64, var: f64) -> Option<Theta>;
}

/// Why a started four-parameter fit reports less than all it has: the t's
/// reasons ([`TStatus`]).
pub(super) type Status = TStatus;

/// One target's four-parameter fit. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Fit4 {
    /// `Σ ω²`, every learned row's squared weight, decayed by `λ²`.
    w2: f64,
    /// The weighted central third and fourth moments, normalized by the
    /// weight (of `y − floc` under a fixed location): the shape's test.
    c3: f64,
    c4: f64,
    /// The fit, from the start on.
    fit: Option<State4>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct State4 {
    /// `(loc, ln scale, θ₂, θ₃)`.
    theta: Theta,
    /// The expected information per unit weight at `theta`.
    info: Packed,
    /// The anchor, the fit the trusted sums are taken at.
    anchor: Theta,
    /// The trusted score sum `G_T`.
    g_t: [f64; 4],
    /// The trusted curvature sum `C_T`, packed.
    c_t: Packed,
    /// The trusted weight `W_T`.
    w_t: f64,
}

pub(super) fn full(p: &Packed) -> Mat {
    [
        [p[0], p[1], p[2], p[3]],
        [p[1], p[4], p[5], p[6]],
        [p[2], p[5], p[7], p[8]],
        [p[3], p[6], p[8], p[9]],
    ]
}

/// The packed outer product `v vᵀ`.
pub(super) fn outer(v: &[f64; 4]) -> Packed {
    [
        v[0] * v[0],
        v[0] * v[1],
        v[0] * v[2],
        v[0] * v[3],
        v[1] * v[1],
        v[1] * v[2],
        v[1] * v[3],
        v[2] * v[2],
        v[2] * v[3],
        v[3] * v[3],
    ]
}

fn dot(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn mat_vec(m: &Mat, v: &[f64; 4]) -> [f64; 4] {
    [0, 1, 2, 3].map(|i| dot(&m[i], v))
}

fn scaled(m: &Mat, s: f64) -> Mat {
    m.map(|r| r.map(|v| v * s))
}

/// `M x = b` on the free coordinates (the others held at 0), by Gaussian
/// elimination with partial pivoting; `None` if a pivot vanishes or the
/// answer is not finite.
#[allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]
pub(super) fn solve(m: &Mat, b: &[f64; 4], free: [bool; 4]) -> Option<[f64; 4]> {
    let mut idx = [0usize; 4];
    let mut k = 0;
    for (i, f) in free.iter().enumerate() {
        if *f {
            idx[k] = i;
            k += 1;
        }
    }
    let mut a = [[0.0f64; 5]; 4];
    for r in 0..k {
        for c in 0..k {
            a[r][c] = m[idx[r]][idx[c]];
        }
        a[r][4] = b[idx[r]];
    }
    for col in 0..k {
        let piv = (col..k).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if !(a[piv][col].abs() > 0.0) {
            return None;
        }
        a.swap(col, piv);
        for r in col + 1..k {
            let f = a[r][col] / a[col][col];
            for c in col..k {
                let v = a[col][c];
                a[r][c] -= f * v;
            }
            let v = a[col][4];
            a[r][4] -= f * v;
        }
    }
    let mut x = [0.0; 4];
    for col in (0..k).rev() {
        let mut s = a[col][4];
        for c in col + 1..k {
            s -= a[col][c] * x[idx[c]];
        }
        x[idx[col]] = s / a[col][col];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The coordinates a step or a test moves: the location unless fixed, and
/// the tail unless it sits at a bound with `g` pointing out of the box.
fn free_at<F: Family4>(theta: &Theta, g: &[f64; 4], fixed_loc: bool) -> [bool; 4] {
    let t = theta[3];
    let held = (t <= F::LO && g[3] <= 0.0) || (t >= F::HI && g[3] >= 0.0);
    [!fixed_loc, true, true, !held]
}

/// The one-sided score test of the normal (the module docs) on the moments
/// `m` and the third and fourth `c3`, `c4`, at the Kish size `n`.
fn lm_statistic(m: &EwDiag, c3: f64, c4: f64, n: f64, fixed_loc: bool) -> f64 {
    let (hi, lo) = m.mean_pair(0);
    let mean = hi + lo;
    let c2 = m.var(0);
    let (skew, kurt) = if fixed_loc {
        let r2 = c2 + mean * mean;
        let r3 = c3 + 3.0 * mean * c2 + mean * mean * mean;
        let r4 = c4 + 4.0 * mean * c3 + 6.0 * mean * mean * c2 + mean.powi(4);
        (
            (r3 - 3.0 * mean * r2) / (r2 * libm::sqrt(r2)),
            r4 / (r2 * r2) - 3.0,
        )
    } else {
        (c3 / (c2 * libm::sqrt(c2)), c4 / (c2 * c2) - 3.0)
    };
    n * (skew * skew / 6.0 + kurt.max(0.0).powi(2) / 24.0)
}

impl Fit4 {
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

    /// `θ`, once started.
    pub(super) fn theta(&self) -> Option<Theta> {
        self.fit.as_ref().map(|f| f.theta)
    }

    /// The family's own parameters ([`Family4::natural`]), once started.
    pub(super) fn natural<F: Family4>(&self) -> Option<Theta> {
        self.fit.as_ref().map(|f| F::natural(&f.theta))
    }

    /// Every sum ages by the row's decay `lam`; the fit does not move.
    pub(super) fn decay(&mut self, lam: f64) {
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

    /// A learned row's weight and its third and fourth moments, read against
    /// the shared accumulator `m` before it takes the row `x` (of `y − floc`
    /// under a fixed location).
    pub(super) fn learn_moments(&mut self, m: &EwDiag, x: f64, lam: f64, w: f64) {
        self.w2 += w * w;
        (self.c3, self.c4) = third_fourth(self.c3, self.c4, m, x, lam, w);
    }

    /// The family's start, tried on a learned row once the shared accumulator
    /// `m` has taken it: whether it was taken.
    pub(super) fn try_start<F: Family4>(&mut self, m: &EwDiag, floc: Option<f64>) -> bool {
        let (hi, lo) = m.mean_pair(0);
        let mean = hi + lo;
        let var = match floc {
            None => m.var(0),
            Some(_) => m.var(0) + mean * mean,
        };
        let loc = floc.unwrap_or(mean);
        if !(var > 0.0 && var.is_finite()) {
            return false;
        }
        let Some(theta) = F::start(loc, var) else {
            return false;
        };
        let Some(info) = F::info(&theta) else {
            return false;
        };
        let w0 = m.n_eff();
        // The standard error of ln scale with the shape held: the location
        // and scale block of (W I)⁻¹, at the Kish factor.
        let free = [floc.is_none(), true, false, false];
        let Some(col) = solve(&scaled(&full(&info), w0), &[0.0, 1.0, 0.0, 0.0], free) else {
            return false;
        };
        let se2 = col[1] * self.w2 / w0;
        if !(se2 > 0.0 && se2 <= START_SE * START_SE) {
            return false;
        }
        self.fit = Some(State4 {
            theta,
            info,
            anchor: theta,
            g_t: [0.0; 4],
            c_t: [0.0; 10],
            w_t: 0.0,
        });
        true
    }

    /// Learn the row `y` of weight `w > 0`, the sums already decayed and
    /// `w_before` the weight of the rows before it at the row's decay. A row
    /// whose terms are not finite at the fit is not learned.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn learn<F: Family4>(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool) {
        let Some(st) = &mut self.fit else { return };
        let Some((ll0, sc0)) = F::eval(y, &st.theta) else {
            return;
        };
        let theta = st.theta;
        let i_prev = full(&st.info);
        let prior = scaled(&i_prev, w_before);
        let metric = scaled(&i_prev, w_before + w);
        let delta = |c: &Theta| [0, 1, 2, 3].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &Theta| {
            let d = delta(c);
            w * ll - 0.5 * dot(&d, &mat_vec(&prior, &d))
        };
        let mut cur = theta;
        let mut e = (ll0, sc0);
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2, 3].map(|k| w * e.1[k] - hd[k]);
            let free = free_at::<F>(&cur, &gr, fixed_loc);
            let Some(step) = solve(&metric, &gr, free) else {
                break;
            };
            let dec = dot(&step, &gr);
            if dec.is_nan() || 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2, 3].map(|k| cur[k] + t * step[k]);
                c[3] = c[3].clamp(F::LO, F::HI);
                if let Some(ec) = F::eval(y, &c) {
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
        // The information at the fit the row leaves; a fit where it is not
        // finite is not taken, and the row is learned at the fit before it.
        let (cur, info) = match F::info(&cur) {
            Some(i) => (cur, i),
            None => match F::eval(y, &theta) {
                Some(e0) => {
                    e = e0;
                    (theta, st.info)
                }
                None => return,
            },
        };
        // The trusted sums take the row at the fit it was learned to: the
        // score, transported from the fit before the row by the curvature.
        let d = delta(&cur);
        let cd = mat_vec(&full(&st.c_t), &d);
        for ((gk, ek), ck) in st.g_t.iter_mut().zip(&e.1).zip(&cd) {
            *gk += w * ek - ck;
        }
        for (a, b) in st.c_t.iter_mut().zip(F::curvature(y, &cur, &info)) {
            *a += w * b;
        }
        st.w_t += w;
        st.theta = cur;
        st.info = info;
        // The trust radius: a fit that has moved far from its anchor by the
        // information's measure starts the sums again from itself.
        let da = [0, 1, 2, 3].map(|k| cur[k] - st.anchor[k]);
        let radius2 = dot(&da, &mat_vec(&full(&info), &da));
        if !(radius2 <= TRUST_RADIUS2) {
            st.anchor = cur;
            st.g_t = [0.0; 4];
            st.c_t = [0.0; 10];
            st.w_t = 0.0;
        }
    }

    /// The fit's standing, read against the target's weight `w_sum` and its
    /// moments `m`: the trusted-share decrement, then the shape's score test.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn status<F: Family4>(&self, w_sum: f64, m: &EwDiag, fixed_loc: bool) -> Status {
        let Some(st) = &self.fit else {
            return Status::NotConverged;
        };
        if !(w_sum > 0.0) || st.w_t < 0.5 * w_sum {
            return Status::NotConverged;
        }
        let kish = self.w2 / w_sum;
        let free = free_at::<F>(&st.theta, &st.g_t, fixed_loc);
        let Some(x) = solve(&full(&st.info), &st.g_t, free) else {
            return Status::NotConverged;
        };
        let p = free.iter().filter(|f| **f).count();
        let stat = w_sum / (st.w_t * st.w_t) * dot(&st.g_t, &x);
        if stat.is_nan() || stat > kish * CHI2_95[p - 1] {
            return Status::NotConverged;
        }
        let lm = lm_statistic(m, self.c3, self.c4, w_sum / kish, fixed_loc);
        if lm > LM_95 {
            Status::Identified
        } else {
            Status::ShapeUnidentified
        }
    }

    /// Whether the state's numbers are of a shape and kind a fit can hold:
    /// a restored file's check.
    pub(super) fn sound<F: Family4>(&self) -> bool {
        self.fit.as_ref().is_none_or(|f| {
            (F::LO..=F::HI).contains(&f.theta[3])
                && f.w_t >= 0.0
                && f.theta.iter().chain(&f.info).all(|v| v.is_finite())
        })
    }
}

#[cfg(test)]
mod tests;
