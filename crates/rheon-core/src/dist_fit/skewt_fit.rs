//! One target's fit of Hansen's skewed t for `dist_fit`: the weighted
//! maximum likelihood of `loc` (the mean), `scale` (the standard deviation
//! `σ`), `η = 1/ν` and `λ`, stepped one row at a time (`skew_t` has the
//! density). The scheme is the t's (`t_fit`); what differs is below.
//!
//! **The coordinates** stepped are `θ = (loc, ln s, η, λ)` with `s = σ √(1
//! − 2η)`, the scale of the t inside the density as scipy writes the t, not
//! `ln σ`. Near `ν = 2` the standard deviation and the tail are nearly one
//! direction of the likelihood: the information's `(ln σ, η)` block has a
//! determinant three parts in ten thousand of its diagonal's product at
//! `ν = 2.05`, so a quadratic about the fit is cheap far along it, and a
//! row at the centre once moved `ln σ` by −20 for almost nothing. In `ln s`
//! the block is the t's own, well conditioned; a change of coordinates
//! moves no maximum, only the quadratic each row is stepped against.
//!
//! **The start** is the t's (`start`): the maximum of the weighted
//! likelihood of the rows learned so far, from the normal (`η = λ = 0`) at
//! their weighted median and median absolute deviation, taken once that
//! maximum's own information pins `ln σ` and the skew `λ` to standard
//! errors of at most 1/4 each, all four coordinates free. The skew's
//! precision is held as the scale's is: a start whose skew is as uncertain
//! as its whole range is a start the rows do not yet determine. A start
//! from moments with `λ₀ = 0` was replaced: from 0 the fit walked to a skew
//! near its bound for half-lives (its `λ` 0.87 after 600 rows and 0.97
//! after 5,700 of a stream at 0.98, the walk and not the trust radius
//! withholding the rows near the bound). The convergence check is anchored
//! at the start with no trusted rows, as the t's.
//!
//! A maximum held on the skew's edge, `|λ| = 0.99`, has its skew's
//! precision read from the profile likelihood, not the information there
//! (`start`): the rows on the short side carry the skew's information with
//! a factor `1/(1 − |λ|)`, so at the edge it reads a standard error about a
//! seventh of an interior maximum's at the same rows. 30 rows of a skewed
//! t(5) at `λ = 0.3` once had their maximum on `(η, λ) = (0, 0.99)`, read
//! both errors under 1/4 and started there, and the fit was still withheld
//! as not converged 6,000 rows on; their profile does not pin the edge, and
//! the stream now starts at row 48, off it, and converges by row 96.
//!
//! **Each learned row** of weight `w > 0` moves the fit to the maximum of
//! the quadratic the rows before it make, at their decayed weight `λW` and
//! the information at the fit, plus the row's own log density:
//!
//! ```text
//! θ_n = argmax_θ  w log f(y_n; θ) − ½ λW (θ − θ_{n−1})ᵀ I(θ_{n−1}) (θ − θ_{n−1})
//! η ∈ [0, 1/2.05],   λ ∈ [−0.99, 0.99]
//! ```
//!
//! with `I` the closed expected information. The maximum is found as the
//! t's is: Newton's method on the row's observed information (the expected
//! plus the observed's excess on the diagonal where the observed is not
//! positive definite), with step halving and the shape held in its bounds;
//! it stops on the decrement, when the gain a further step promises is
//! below `10⁻¹⁵ w`, or where halving finds no gain.
//!
//! **Convergence.** As the t's: the trusted-share decrement (`trusted`),
//! in the four stepped coordinates, each row's curvature its observed
//! information there; `not_converged` while the trusted rows hold under
//! half the weight or `(W/W_T²) G_Tᵀ I(θ)⁻¹ G_T` exceeds `χ²_p(0.95)
//! Σω²/W` over the coordinates not held at a bound, the step to the
//! maximum held in the box `η ∈ [0, ETA_MAX]`, `λ ∈ [−LAM_MAX, LAM_MAX]`.
//!
//! **The shape.** `(η, λ) = (0, 0)` is the normal. `λ = 0` is inside the
//! parameter set and regular there (the information is positive definite),
//! while `η = 0` is its boundary, as for the t. The shape is identified
//! while the joint Wald statistic `sᵀ V⁻¹ s`, `s = (η, λ)`, `V` the `(η, λ)`
//! block of `(W I)⁻¹ Σω²/W`, exceeds the 95% quantile of its law under the
//! normal: one parameter on the boundary and one inside make it `½χ²₁ +
//! ½χ²₂` (Self and Liang 1987), whose 95% quantile is 5.1384. A target
//! whose test does not reject is `shape_unidentified`, its `loc` and
//! `scale` reported.
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use serde::{Deserialize, Serialize};

use super::lattice;
use super::skew_t::{ETA_MAX, LAM_MAX, Shape};
use super::start::{Likelihood, Start, kappa_after};
use super::t_fit::TStatus;
#[cfg(test)]
use super::trusted::CHI2_95;
use super::trusted::{self, Row, Trusted, step_in_box};

/// `½χ²₁ + ½χ²₂`'s 0.95 quantile (by `scipy.optimize.brentq` on the two
/// survival functions).
const WALD2_95: f64 = 5.138_380_785_321_448_5;
/// A safety bound on one row's iterations: the decrement or a failed
/// halving stops it first.
const MAX_STEPS: usize = 64;
/// The smallest step fraction halving tries.
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

type Mat = [[f64; 4]; 4];

/// One target's skewed-t fit. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct SkewTFit {
    /// The Kish ratio `Σω²/W²` of every learned row (`start` has its
    /// recursion).
    kappa: f64,
    /// The fit, from the start on.
    fit: Option<SkewTState>,
    /// The start's buffered rows, until it is taken.
    start: Start,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SkewTState {
    /// `(loc, ln s, η, λ)`, `s = σ √(1 − 2η)`.
    theta: [f64; 4],
    /// The anchor, the fit the trusted sums are taken at.
    anchor: [f64; 4],
    /// The trusted score sum `G_T`.
    g_t: [f64; 4],
    /// The trusted curvature sum `C_T`, packed `[00, 01, 02, 03, 11, 12,
    /// 13, 22, 23, 33]`.
    c_t: [f64; 10],
    /// The trusted weight `W_T`.
    w_t: f64,
}

impl SkewTState {
    fn trusted(&mut self) -> Trusted<'_, 4, 10> {
        Trusted {
            anchor: &mut self.anchor,
            g_t: &mut self.g_t,
            c_t: &mut self.c_t,
            w_t: &mut self.w_t,
        }
    }
}

fn full(p: &[f64; 10]) -> Mat {
    [
        [p[0], p[1], p[2], p[3]],
        [p[1], p[4], p[5], p[6]],
        [p[2], p[5], p[7], p[8]],
        [p[3], p[6], p[8], p[9]],
    ]
}

fn mat_vec(m: &Mat, v: &[f64; 4]) -> [f64; 4] {
    [0, 1, 2, 3].map(|i| (0..4).map(|k| m[i][k] * v[k]).sum())
}

fn dot(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    (0..4).map(|k| a[k] * b[k]).sum()
}

/// `m⁻¹ b` on the coordinates `free` names, 0 on the others; `None` where
/// that block is not positive definite.
fn chol_solve(m: &Mat, b: &[f64; 4], free: [bool; 4]) -> Option<[f64; 4]> {
    let idx: Vec<usize> = (0..4).filter(|&i| free[i]).collect();
    let n = idx.len();
    let mut l = [[0.0f64; 4]; 4];
    for i in 0..n {
        for j in 0..=i {
            let mut s = m[idx[i]][idx[j]];
            for (a, b) in l[i][..j].iter().zip(&l[j][..j]) {
                s -= a * b;
            }
            if i == j {
                if !(s > 0.0 && s.is_finite()) {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0f64; 4];
    for i in 0..n {
        let mut s = b[idx[i]];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut out = [0.0f64; 4];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= l[k][i] * out[idx[k]];
        }
        out[idx[i]] = s / l[i][i];
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// `ln σ`, the log standard deviation, at `θ = (loc, ln s, η, λ)`:
/// `ln s − ½ ln(1 − 2η)`.
fn ln_sd(theta: &[f64; 4]) -> f64 {
    theta[1] - 0.5 * libm::log1p(-2.0 * theta[2])
}

/// `W I(θ)`, the expected information of the weight `w` at `θ`, packed,
/// in the stepped coordinates.
fn info_at(w: f64, theta: &[f64; 4]) -> [f64; 10] {
    let sh = Shape::new(theta[2], theta[3]);
    let v = 1.0 - 2.0 * theta[2];
    to_kernel(&scaled_info(w, &sh.info(&sh.derivs()), ln_sd(theta)), v)
}

/// `Mᵀ A M` for a packed `A` in `(loc, ln σ, η, λ)`, with `M = ∂(loc, ln σ,
/// η, λ)/∂(loc, ln s, η, λ)` the identity but `∂ln σ/∂η = 1/v`, `v = 1 −
/// 2η`: the information moved to the stepped coordinates.
fn to_kernel(a: &[f64; 10], v: f64) -> [f64; 10] {
    let m = full(a);
    let mut out = [0.0; 10];
    let mut at = 0;
    for r in 0..4 {
        for c in r..4 {
            let mut x = m[r][c];
            if c == 2 {
                x += m[r][1] / v;
            }
            if r == 2 {
                x += m[1][c] / v;
            }
            if r == 2 && c == 2 {
                x += m[1][1] / (v * v);
            }
            out[at] = x;
            at += 1;
        }
    }
    out
}

/// The information at `σ = 1` times `w`, its `loc` entries moved to the
/// scale `exp(ln_s)`.
fn scaled_info(w: f64, i: &[f64; 10], ln_s: f64) -> [f64; 10] {
    let s = libm::exp(ln_s);
    let mut out = [0.0; 10];
    for (k, (o, v)) in out.iter_mut().zip(i).enumerate() {
        let v = match k {
            0 => v / (s * s),
            1..=3 => v / s,
            _ => *v,
        };
        *o = w * v;
    }
    out
}

/// One row's log density, scores, observed and expected information at
/// `θ`, in `θ`'s own units; `None` where any is not finite, which the fit
/// then does not learn.
struct Eval {
    ll: f64,
    g: [f64; 4],
    obs: [f64; 10],
    exp: [f64; 10],
}

/// The same in the stepped coordinates `(loc, ln s, η, λ)`: by the chain
/// rule through `ln σ = ln s − ½ ln(1 − 2η)`, whose second derivative in
/// `η`, `2/v²`, adds `−2 g_{ln σ}/v²` to the observed information's `η, η`.
fn eval(y: f64, theta: &[f64; 4]) -> Option<Eval> {
    let [loc, _, eta, lam] = *theta;
    let ln_s = ln_sd(theta);
    let v = 1.0 - 2.0 * eta;
    let s = libm::exp(ln_s);
    let z = (y - loc) / s;
    let sh = Shape::new(eta, lam);
    let d = sh.derivs();
    let (g, obs) = sh.row(z, &d);
    let mut obs = to_kernel(&scaled_info(1.0, &obs, ln_s), v);
    obs[7] -= 2.0 * g[1] / (v * v);
    let e = Eval {
        ll: sh.log_density(z) - ln_s,
        g: [g[0] / s, g[1], g[2] + g[1] / v, g[3]],
        obs,
        exp: to_kernel(&scaled_info(1.0, &sh.info(&d), ln_s), v),
    };
    let finite = e.ll.is_finite()
        && e.g.iter().all(|v| v.is_finite())
        && e.obs.iter().chain(&e.exp).all(|v| v.is_finite());
    finite.then_some(e)
}

/// The coordinates a step may move: `loc` unless it is fixed, and each
/// shape parameter unless it sits at a bound with the gradient pushing it
/// out.
fn free_at(theta: &[f64; 4], g: &[f64; 4], fixed_loc: bool) -> [bool; 4] {
    let held = |v: f64, lo: f64, hi: f64, g: f64| (v <= lo && g <= 0.0) || (v >= hi && g >= 0.0);
    [
        !fixed_loc,
        true,
        !held(theta[2], 0.0, ETA_MAX, g[2]),
        !held(theta[3], -LAM_MAX, LAM_MAX, g[3]),
    ]
}

/// The parameter box `[lo, hi]` the sample's maximum is sought in: `η` in
/// `[0, ETA_MAX]`, `λ` in `[−LAM_MAX, LAM_MAX]`, a fixed location held
/// where it is.
pub(super) fn bounds(theta: &[f64; 4], fixed_loc: bool) -> ([f64; 4], [f64; 4]) {
    let (l0, h0) = if fixed_loc {
        (theta[0], theta[0])
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    (
        [l0, f64::NEG_INFINITY, 0.0, -LAM_MAX],
        [h0, f64::INFINITY, ETA_MAX, LAM_MAX],
    )
}

fn clamp_shape(c: &mut [f64; 4]) {
    c[2] = c[2].clamp(0.0, ETA_MAX);
    c[3] = c[3].clamp(-LAM_MAX, LAM_MAX);
}

#[cfg(test)]
impl SkewTFit {
    pub(super) fn theta(&self) -> Option<[f64; 4]> {
        self.fit.as_ref().map(|f| f.theta)
    }

    /// The exact Newton decrement of the whole weighted log likelihood at
    /// the fit over `rows` (value, decayed weight) and its noise bound, as
    /// the t's.
    pub(super) fn exact_decrement(
        &self,
        rows: &[(f64, f64)],
        fixed_loc: bool,
    ) -> Option<(f64, f64)> {
        let th = self.theta()?;
        let mut g = [0.0; 4];
        let (mut w, mut w2) = (0.0, 0.0);
        for &(y, om) in rows {
            let e = eval(y, &th)?;
            for (gk, ek) in g.iter_mut().zip(&e.g) {
                *gk += om * ek;
            }
            w += om;
            w2 += om * om;
        }
        let (lo, hi) = bounds(&th, fixed_loc);
        let (dec, p) = trusted::exact_box_decrement(&g, &info_at(w, &th), &th, &lo, &hi)?;
        Some((dec, trusted::CHI2_95[p - 1] * w2 / w))
    }
}

/// The skewed t's likelihood as its start fits it (`start`).
struct SkewTLikelihood;

impl Likelihood<4, 10> for SkewTLikelihood {
    fn ll_score(&self, y: f64, theta: &[f64; 4]) -> Option<(f64, [f64; 4])> {
        let [loc, _, eta, lam] = *theta;
        let ln_s = ln_sd(theta);
        let v = 1.0 - 2.0 * eta;
        let s = libm::exp(ln_s);
        let z = (y - loc) / s;
        let sh = Shape::new(eta, lam);
        let (g, _) = sh.row(z, &sh.derivs());
        let ll = sh.log_density(z) - ln_s;
        let g = [g[0] / s, g[1], g[2] + g[1] / v, g[3]];
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }

    fn info(&self, theta: &[f64; 4]) -> Option<[f64; 10]> {
        let i = info_at(1.0, theta);
        i.iter().all(|v| v.is_finite()).then_some(i)
    }

    fn shape_box(&self) -> ([f64; 4], [f64; 4]) {
        ([0.0, 0.0, 0.0, -LAM_MAX], [0.0, 0.0, ETA_MAX, LAM_MAX])
    }

    /// The normal: no tail, no skew, the guess's scale.
    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 4]> {
        let th = [loc, libm::log(sd), 0.0, 0.0];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    /// `ln σ = ln s − ½ ln(1 − 2η)` and the skew `λ`.
    fn pinned(&self, theta: &[f64; 4]) -> Vec<[f64; 4]> {
        let v = 1.0 - 2.0 * theta[2];
        vec![[0.0, 1.0, 1.0 / v, 0.0], [0.0, 0.0, 0.0, 1.0]]
    }
}

/// Skewed-t interval log-probability and score at `y` under lattice step `h`,
/// splitting at the density's piece boundary `x = b z + a = 0`.
fn eval_lattice(y: f64, theta: &[f64; 4], h: f64) -> Option<(f64, [f64; 4])> {
    let [loc, _, eta, lam] = *theta;
    let ln_s = ln_sd(theta);
    let v = 1.0 - 2.0 * eta;
    let s = libm::exp(ln_s);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let sh = Shape::new(eta, lam);
    let d = sh.derivs();
    let kink = loc - s * sh.a / sh.b;
    let half = 0.5 * h;
    lattice::interval_eval(
        y - half,
        y + half,
        &[kink],
        s,
        |x| sh.cdf_sf((x - loc) / s),
        |x| {
            let z = (x - loc) / s;
            let (g, _) = sh.row(z, &d);
            let ll = sh.log_density(z) - ln_s;
            Some((ll, [g[0] / s, g[1], g[2] + g[1] / v, g[3]]))
        },
    )
}

/// Phase-averaged lattice expected Fisher information of the skewed t at
/// `theta` and step `h`, per unit weight.
fn info_lattice(theta: &[f64; 4], h: f64) -> Option<[f64; 10]> {
    let [loc, _, eta, lam] = *theta;
    let ln_s = ln_sd(theta);
    let v = 1.0 - 2.0 * eta;
    let s = libm::exp(ln_s);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let sh = Shape::new(eta, lam);
    let d = sh.derivs();
    let cont = info_at(1.0, theta);
    lattice::phase_avg_info(
        loc,
        s,
        h,
        cont,
        |y| eval_lattice(y, theta, h),
        |x| sh.cdf_sf((x - loc) / s),
        |x| {
            let z = (x - loc) / s;
            let (g, _) = sh.row(z, &d);
            Some([g[0] / s, g[1], g[2] + g[1] / v, g[3]])
        },
    )
}

struct SkewTLatticeLikelihood {
    h: f64,
}

impl Likelihood<4, 10> for SkewTLatticeLikelihood {
    fn ll_score(&self, y: f64, theta: &[f64; 4]) -> Option<(f64, [f64; 4])> {
        eval_lattice(y, theta, self.h)
    }

    fn info(&self, theta: &[f64; 4]) -> Option<[f64; 10]> {
        info_lattice(theta, self.h)
    }

    fn shape_box(&self) -> ([f64; 4], [f64; 4]) {
        ([0.0, 0.0, 0.0, -LAM_MAX], [0.0, 0.0, ETA_MAX, LAM_MAX])
    }

    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 4]> {
        if !(sd > 0.0 && sd.is_finite()) {
            return None;
        }
        let s = sd.max(0.25 * self.h);
        let th = [loc, libm::log(s), 0.0, 0.0];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, theta: &[f64; 4]) -> Vec<[f64; 4]> {
        let v = 1.0 - 2.0 * theta[2];
        vec![[0.0, 1.0, 1.0 / v, 0.0], [0.0, 0.0, 0.0, 1.0]]
    }
}

impl SkewTFit {
    /// The start's buffer, whose rows the group's cap bounds
    /// ([`super::DistFitCfg::start_rows`]).
    pub(crate) fn start_mut(&mut self) -> &mut Start {
        &mut self.start
    }

    /// The rows the start's buffer holds.
    pub(crate) fn start_len(&self) -> usize {
        self.start.rows.len()
    }

    pub(super) fn new() -> Self {
        Self {
            kappa: 0.0,
            fit: None,
            start: Start::default(),
        }
    }

    pub(super) fn started(&self) -> bool {
        self.fit.is_some()
    }

    /// `(loc, scale, η, λ)`, once started, `scale` the standard deviation.
    pub(super) fn params(&self) -> Option<(f64, f64, f64, f64)> {
        self.fit.as_ref().map(|f| {
            (
                f.theta[0],
                libm::exp(ln_sd(&f.theta)),
                f.theta[2],
                f.theta[3],
            )
        })
    }

    /// Every sum and every buffered weight ages by the row's decay `lam`;
    /// the fit does not move.
    pub(super) fn decay(&mut self, lam: f64) {
        if let Some(f) = &mut self.fit {
            f.trusted().decay(lam);
        }
        self.start.decay(lam);
    }

    /// A learned row of weight `w > 0` meets the weight `lw = λW` of the
    /// rows before it: the Kish ratio takes it.
    pub(super) fn count(&mut self, lw: f64, w: f64) {
        self.kappa = kappa_after(self.kappa, lw, w);
    }

    /// The start (`start`), tried on a learned row `y` of weight `w > 0`
    /// once it is buffered, at most `bound` rows held: whether it was
    /// taken.
    pub(super) fn try_start(&mut self, y: f64, w: f64, bound: usize, floc: Option<f64>) -> bool {
        self.start.push(y, w, bound);
        let Some((theta, _)) = self.start.fit(&SkewTLikelihood, floc) else {
            return false;
        };
        self.fit = Some(SkewTState {
            theta,
            anchor: theta,
            g_t: [0.0; 4],
            c_t: [0.0; 10],
            w_t: 0.0,
        });
        self.start = Start::default();
        true
    }

    /// Learn the row `y` of weight `w > 0`, the sums already decayed and
    /// `w_before` the weight of the rows before it at the row's decay. A row
    /// whose terms are not finite at the fit is not learned.
    pub(super) fn learn(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool) {
        let Some(st) = &mut self.fit else { return };
        let Some(mut e) = eval(y, &st.theta) else {
            return;
        };
        let h = full(&info_at(w_before, &st.theta));
        let theta = st.theta;
        let mut cur = theta;
        let delta = |c: &[f64; 4]| [0, 1, 2, 3].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &[f64; 4]| {
            let d = delta(c);
            w * ll - 0.5 * dot(&d, &mat_vec(&h, &d))
        };
        let mut val = value(e.ll, &cur);
        for _ in 0..MAX_STEPS {
            let hd = mat_vec(&h, &delta(&cur));
            let gr = [0, 1, 2, 3].map(|k| w * e.g[k] - hd[k]);
            let free = free_at(&cur, &gr, fixed_loc);
            let mut m_obs = h;
            let mut m_fish = h;
            let (o, x) = (full(&e.obs), full(&e.exp));
            for i in 0..4 {
                for j in 0..4 {
                    m_obs[i][j] += w * o[i][j];
                    m_fish[i][j] += w * x[i][j];
                }
                // the observed's excess on the diagonal, where it is larger
                m_fish[i][i] += w * (o[i][i] - x[i][i]).max(0.0);
            }
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, -LAM_MAX],
                [f64::INFINITY, f64::INFINITY, ETA_MAX, LAM_MAX],
            );
            let Some((step, _)) = step_in_box(&cur, &lo, &hi, free, |f| {
                chol_solve(&m_obs, &gr, f).or_else(|| chol_solve(&m_fish, &gr, f))
            }) else {
                break;
            };
            let dec = dot(&step, &gr);
            if dec.is_nan() {
                break;
            }
            if 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2, 3].map(|k| cur[k] + t * step[k]);
                clamp_shape(&mut c);
                if let Some(ec) = eval(y, &c) {
                    let v = value(ec.ll, &c);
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
        // The trusted sums (`trusted` has the scheme): the row's own score,
        // a row whose update stopped short included (the density is smooth
        // in the location).
        let d = delta(&cur);
        let row = Row {
            step: d,
            w,
            score: e.g,
            curvature: e.obs,
            moved: Some((info_at(st.w_t, &cur), info_at(st.w_t, &theta))),
        };
        st.theta = cur;
        st.trusted().take(&row, &cur, &info_at(1.0, &cur));
    }

    /// The start under lattice `resolution = h`.
    pub(super) fn try_start_lattice(
        &mut self,
        y: f64,
        w: f64,
        bound: usize,
        floc: Option<f64>,
        h: f64,
    ) -> bool {
        self.start.push(y, w, bound);
        let lik = SkewTLatticeLikelihood { h };
        let Some((theta, _)) = self.start.fit(&lik, floc) else {
            return false;
        };
        self.fit = Some(SkewTState {
            theta,
            anchor: theta,
            g_t: [0.0; 4],
            c_t: [0.0; 10],
            w_t: 0.0,
        });
        self.start = Start::default();
        true
    }

    /// Learn `y` under lattice `resolution = h` by Fisher scoring.
    pub(super) fn learn_lattice(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool, h: f64) {
        let Some(st) = &mut self.fit else { return };
        let Some(mut e) = eval_lattice(y, &st.theta, h) else {
            return;
        };
        let Some(i_old) = info_lattice(&st.theta, h) else {
            return;
        };
        let i_old_m = full(&i_old);
        let prior = i_old_m.map(|r| r.map(|v| v * w_before));
        let metric = i_old_m.map(|r| r.map(|v| v * (w_before + w)));
        let theta = st.theta;
        let mut cur = theta;
        let delta = |c: &[f64; 4]| [0, 1, 2, 3].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &[f64; 4]| {
            let d = delta(c);
            w * ll - 0.5 * dot(&d, &mat_vec(&prior, &d))
        };
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_STEPS {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2, 3].map(|k| w * e.1[k] - hd[k]);
            let free = free_at(&cur, &gr, fixed_loc);
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, -LAM_MAX],
                [f64::INFINITY, f64::INFINITY, ETA_MAX, LAM_MAX],
            );
            let Some((step, _)) =
                step_in_box(&cur, &lo, &hi, free, |f| trusted::solve(&metric, &gr, f))
            else {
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
                clamp_shape(&mut c);
                if let Some(ec) = eval_lattice(y, &c, h) {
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
        let (cur, i_new) = match info_lattice(&cur, h) {
            Some(i) => (cur, i),
            None => match eval_lattice(y, &theta, h) {
                Some(e0) => {
                    e = e0;
                    (theta, i_old)
                }
                None => return,
            },
        };
        let row = Row {
            step: delta(&cur),
            w,
            score: e.1,
            curvature: i_new,
            moved: Some((i_new.map(|v| v * st.w_t), i_old.map(|v| v * st.w_t))),
        };
        st.theta = cur;
        st.trusted().take(&row, &cur, &i_new);
    }

    /// Standing under lattice `resolution = h`.
    pub(super) fn status_lattice(&self, w_sum: f64, fixed_loc: bool, h: f64) -> TStatus {
        let Some(st) = &self.fit else {
            return TStatus::NotConverged;
        };
        let Some(unit) = info_lattice(&st.theta, h) else {
            return TStatus::NotConverged;
        };
        let bounds = bounds(&st.theta, fixed_loc);
        if !trusted::converged_in(
            &st.g_t, st.w_t, &unit, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            return TStatus::NotConverged;
        }
        let kish = self.kappa;
        let m = full(&unit);
        let all = [!fixed_loc, true, true, true];
        let (Some(ce), Some(cl)) = (
            trusted::solve(&m, &[0.0, 0.0, 1.0, 0.0], all),
            trusted::solve(&m, &[0.0, 0.0, 0.0, 1.0], all),
        ) else {
            return TStatus::NotConverged;
        };
        let (vee, vel, vll) = (ce[2] * kish, 0.5 * (ce[3] + cl[2]) * kish, cl[3] * kish);
        let det = vee * vll - vel * vel;
        let (eta, lam) = (st.theta[2], st.theta[3]);
        let wald = (vll * eta * eta - 2.0 * vel * eta * lam + vee * lam * lam) / det;
        if det > 0.0 && wald > WALD2_95 {
            TStatus::Identified
        } else {
            TStatus::ShapeUnidentified
        }
    }

    /// The fit's standing, read against the target's weight `w_sum`: the
    /// trusted-share decrement, then the shape's Wald test.
    pub(super) fn status(&self, w_sum: f64, fixed_loc: bool) -> TStatus {
        let Some(st) = &self.fit else {
            return TStatus::NotConverged;
        };
        let bounds = bounds(&st.theta, fixed_loc);
        let unit = info_at(1.0, &st.theta);
        if !trusted::converged_in(
            &st.g_t, st.w_t, &unit, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            return TStatus::NotConverged;
        }
        self.shape_status(&st.theta, fixed_loc)
    }

    /// The shape's joint Wald test at the fit `theta`, once converged: the
    /// `(η, λ)` block of `(W I)⁻¹ Σω²/W`, read per unit weight as that of
    /// `I⁻¹ κ`.
    fn shape_status(&self, theta: &[f64; 4], fixed_loc: bool) -> TStatus {
        let kish = self.kappa;
        let h = full(&info_at(1.0, theta));
        // The (η, λ) block of (W I)⁻¹ over every fitted coordinate.
        let all = [!fixed_loc, true, true, true];
        let (Some(ce), Some(cl)) = (
            chol_solve(&h, &[0.0, 0.0, 1.0, 0.0], all),
            chol_solve(&h, &[0.0, 0.0, 0.0, 1.0], all),
        ) else {
            return TStatus::NotConverged;
        };
        let (vee, vel, vll) = (ce[2] * kish, 0.5 * (ce[3] + cl[2]) * kish, cl[3] * kish);
        let det = vee * vll - vel * vel;
        let (eta, lam) = (theta[2], theta[3]);
        let wald = (vll * eta * eta - 2.0 * vel * eta * lam + vee * lam * lam) / det;
        if det > 0.0 && wald > WALD2_95 {
            TStatus::Identified
        } else {
            TStatus::ShapeUnidentified
        }
    }

    /// Whether the state's numbers are of a shape and kind a fit can hold:
    /// a restored file's check.
    pub(super) fn sound(&self) -> bool {
        (0.0..=1.0 + 1e-12).contains(&self.kappa)
            && self.start.sound(4)
            && self.fit.as_ref().is_none_or(|f| {
                (0.0..=ETA_MAX).contains(&f.theta[2])
                    && (-LAM_MAX..=LAM_MAX).contains(&f.theta[3])
                    && f.w_t >= 0.0
                    && f.theta
                        .iter()
                        .chain(&f.anchor)
                        .chain(&f.g_t)
                        .chain(&f.c_t)
                        .chain([&f.w_t])
                        .all(|v| v.is_finite())
            })
    }
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "skewt_fit/definition_tests.rs"]
mod definition_tests;
