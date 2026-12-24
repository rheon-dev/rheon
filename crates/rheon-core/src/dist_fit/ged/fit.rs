//! One target's generalized error fit for `dist_fit`: the weighted maximum
//! likelihood of `θ = (loc, ln scale, ν)`, stepped one row at a time.
//!
//! **The start** is the maximum of the weighted likelihood of the rows
//! learned so far (`start` has the scheme), from the normal's shape `ν = 2`
//! at their weighted median and median absolute deviation, taken once that
//! maximum's own information pins `ln scale` to a standard error of at most
//! 1/4 with the shape free: a precision and not a count. A start at the
//! normal's shape with the variance's scale was replaced: from there the
//! row recursion walks to a heavy sample's maximum slowly, and one wild row
//! owns the variance. Its first replacement, a moment start on the
//! kurtosis, had its `κ` lie past the search on early data, so the start
//! jumped to the search's edge.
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
//! only grows. A row whose update stopped short of its first-order
//! condition on the cusp of its own density at `z = 0`, where the
//! location's score takes every value for `ν ≤ 1`, takes the `g_μ` that
//! condition picks, the prior's pull `[λW I(θ') d]_μ / w`; any other row,
//! stopped short or not, keeps its own score, the true term of the sum. A
//! fit that has moved away from its anchor is re-anchored:
//! when `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2` (twice the per-row Kullback–Leibler
//! divergence), `θ_a ← θ` and the three sums are zeroed. The fit is converged
//! iff `W_T ≥ W/2` and `(W/W_T²) G_Tᵀ I(θ)⁻¹ G_T ≤ χ²_p(0.95) Σω²/W`.
//!
//! **The shape.** The normal is `ν = 2`, an interior point of the parameter
//! set. The Wald statistic `(ν − 2)² / Var(ν)`, with `Var(ν) = [H⁻¹]_νν Σω²/W`
//! and `H = W I(θ)`, is `χ²₁` under the normal; the shape is identified while
//! it exceeds the `χ²₁` 95% quantile, 3.8415.
//!
//! **Math library.** Calls `libm` alongside [`crate::dist_fit`] because the
//! start optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use serde::{Deserialize, Serialize};

use super::super::lattice;
use super::super::start::{Likelihood, Start, kappa_after};
use super::super::trusted::{
    self, Row, Trusted, dot, first_order_location, mat_vec, solve, step_in_box,
};
use super::{expected_info, ln_scale_per_sigma, log_density, scores};
use crate::special::{digamma, trigamma};

/// The shape's lower bound. `ν = ½` is where the location's information
/// diverges (its score has variance `Γ(2 − 1/ν)/Γ(1/ν)`, finite only for
/// `ν > ½`), so the search stays strictly above it.
pub(super) const NU_MIN: f64 = 0.55;
/// The shape's upper bound: `ν = 200` is a box to within a part in 10⁵.
pub(super) const NU_MAX: f64 = 200.0;
/// The start's shape: the normal's.
const NU_START: f64 = 2.0;
/// `χ²₁`'s 0.95 quantile, the Wald test of the normal's `ν = 2`.
const WALD_95: f64 = 3.841_458_820_694_124;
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
    /// The Kish ratio `Σω²/W²` of every learned row (`start` has its
    /// recursion).
    kappa: f64,
    /// The fit, from the start on.
    fit: Option<GedState>,
    /// The start's buffered rows, until it is taken.
    start: Start,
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

impl GedState {
    fn trusted(&mut self) -> Trusted<'_, 3, 6> {
        Trusted {
            anchor: &mut self.anchor,
            g_t: &mut self.g_t,
            c_t: &mut self.c_t,
            w_t: &mut self.w_t,
        }
    }
}

type Mat = [[f64; 3]; 3];

/// `Σ`'s packed upper triangle as a symmetric matrix.
fn full(p: &[f64; 6]) -> Mat {
    trusted::full(p)
}

/// The expected information of `w` rows at `θ`, packed as [`full`] reads it.
/// The location's entry is `I(ν)/s²` (the standardized GED's, `s = 1`).
fn info_at(w: f64, theta: &[f64; 3]) -> [f64; 6] {
    let s2 = libm::exp(2.0 * theta[1]);
    let [i_mm, _, _, i_ss, i_sn, i_nn] = expected_info(theta[2]);
    [w * i_mm / s2, 0.0, 0.0, w * i_ss, w * i_sn, w * i_nn]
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
    let u = libm::log(z.abs());
    let o_mm = a * (a - 1.0) * t / (z * z * s * s);
    let o_ms = a * a * t / (z * s);
    let o_ma = -(t / z) * (1.0 + a * u) / s;
    let o_ss = a * a * t;
    let o_sa = -t * (1.0 + a * u);
    let o_aa = g * g + 2.0 * g * g * g * digamma(g) + (g * g) * (g * g) * trigamma(g) + t * u * u;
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

/// The GED's likelihood as its start fits it (`start`).
struct GedLikelihood;

impl Likelihood<3, 6> for GedLikelihood {
    fn ll_score(&self, y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        eval(y, theta)
    }

    fn info(&self, theta: &[f64; 3]) -> Option<[f64; 6]> {
        let i = info_at(1.0, theta);
        i.iter().all(|v| v.is_finite()).then_some(i)
    }

    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0, 0.0, NU_MIN], [0.0, 0.0, NU_MAX])
    }

    /// The normal's shape, `ν = 2`, at the guess's standard deviation.
    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        let th = [loc, libm::log(sd) + ln_scale_per_sigma(NU_START), NU_START];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        vec![[0.0, 1.0, 0.0]]
    }

    /// `ν = 200`, a box to a part in `10⁵`: the uniform limit of the family
    /// stands for it, and a few rows of a light tail can put their maximum
    /// there, from which the fit walked back toward `ν = 4` for longer than
    /// a stream of 4,000 rows.
    fn limit_edges(&self) -> Vec<(usize, bool, bool)> {
        vec![(2, false, true)]
    }

    /// The density's cusp at `z = 0` for `ν ≤ 1`, the row inside the step's
    /// span of the location: the step crosses it, as a row's update does
    /// where it holds its location (`learn`).
    fn cusp(&self, y: f64, theta: &[f64; 3], step_loc: f64) -> bool {
        theta[2] <= 1.0 && (y - theta[0]).abs() <= step_loc.abs()
    }
}

/// GED interval log-probability and score at `y` under lattice step `h`,
/// splitting at `loc` (where `ν ≤ 1` has a cusp in the continuous density).
fn eval_lattice(y: f64, theta: &[f64; 3], h: f64) -> Option<(f64, [f64; 3])> {
    let [loc, ln_s, nu] = *theta;
    let s = libm::exp(ln_s);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let half = 0.5 * h;
    lattice::interval_eval(
        y - half,
        y + half,
        &[loc],
        s,
        |x| super::cdf_sf((x - loc) / s, nu),
        |x| eval(x, theta),
    )
}

/// Phase-averaged lattice expected Fisher information of GED at `theta` and
/// step `h`, per unit weight.
fn info_lattice(theta: &[f64; 3], h: f64) -> Option<[f64; 6]> {
    let [loc, ln_s, nu] = *theta;
    let s = libm::exp(ln_s);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let cont = info_at(1.0, theta);
    lattice::phase_avg_info(
        loc,
        s,
        h,
        cont,
        |y| eval_lattice(y, theta, h),
        |x| super::cdf_sf((x - loc) / s, nu),
        |x| eval(x, theta).map(|(_, g)| g),
    )
}

struct GedLatticeLikelihood {
    h: f64,
}

impl Likelihood<3, 6> for GedLatticeLikelihood {
    fn ll_score(&self, y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        eval_lattice(y, theta, self.h)
    }

    fn info(&self, theta: &[f64; 3]) -> Option<[f64; 6]> {
        info_lattice(theta, self.h)
    }

    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0, 0.0, NU_MIN], [0.0, 0.0, NU_MAX])
    }

    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        if !(sd > 0.0 && sd.is_finite()) {
            return None;
        }
        let s = sd.max(0.25 * self.h);
        let th = [loc, libm::log(s) + ln_scale_per_sigma(NU_START), NU_START];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        vec![[0.0, 1.0, 0.0]]
    }

    fn limit_edges(&self) -> Vec<(usize, bool, bool)> {
        vec![(2, false, true)]
    }
}

impl GedFit {
    /// The start's buffer, whose rows the group's cap bounds
    /// ([`super::DistFitCfg::start_rows`]).
    pub(crate) fn start_mut(&mut self) -> &mut Start {
        &mut self.start
    }

    /// The rows the start's buffer holds.
    pub(crate) fn start_len(&self) -> usize {
        self.start.rows.len()
    }

    pub(in crate::dist_fit) fn new() -> Self {
        Self {
            kappa: 0.0,
            fit: None,
            start: Start::default(),
        }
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

    /// Every sum and every buffered weight ages by the row's decay `lam`;
    /// the fit does not move.
    pub(in crate::dist_fit) fn decay(&mut self, lam: f64) {
        if let Some(f) = &mut self.fit {
            f.trusted().decay(lam);
        }
        self.start.decay(lam);
    }

    /// A learned row of weight `w > 0` meets the weight `lw = λW` of the
    /// rows before it, before or after the start: the Kish ratio takes it.
    pub(in crate::dist_fit) fn count(&mut self, lw: f64, w: f64) {
        self.kappa = kappa_after(self.kappa, lw, w);
    }

    /// The start (`start`), tried on a learned row `y` of weight `w > 0`
    /// once it is buffered, at most `bound` rows held: whether it was
    /// taken.
    pub(in crate::dist_fit) fn try_start(
        &mut self,
        y: f64,
        w: f64,
        bound: usize,
        floc: Option<f64>,
    ) -> bool {
        self.start.push(y, w, bound);
        let Some((theta, _)) = self.start.fit(&GedLikelihood, floc) else {
            return false;
        };
        self.fit = Some(GedState {
            theta,
            anchor: theta,
            g_t: [0.0; 3],
            c_t: [0.0; 6],
            w_t: 0.0,
        });
        self.start = Start::default();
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
        // iteration bound; and the last step tried, whose location part
        // says how near a failed halving came to the row's value.
        let mut stationary = false;
        let mut last_loc_step = 0.0f64;
        // Whether the location was held at a cusp the step crossed (below).
        let mut cusp_held = false;
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2].map(|k| w * e.1[k] - hd[k]);
            let mut free = [!fixed_loc && !cusp_held, true, true];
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
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, NU_MIN],
                [f64::INFINITY, f64::INFINITY, NU_MAX],
            );
            let Some((step, _)) = step_in_box(&cur, &lo, &hi, free, |f| solve(&m, &gr, f)) else {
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
            last_loc_step = step[0];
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
                // A step across the cusp of the row's own density (`ν ≤ 1`),
                // which no halving finds an ascent along: the location's
                // expected information is a poor model of a cusp, and its
                // step can carry the location many scales off while the
                // scale's would gain. The location is held where it stands
                // and the rest taken to their maximum; the row's location
                // score is then its first-order condition's (below).
                if free[0] && cur[2] <= 1.0 && (y - cur[0]).abs() <= step[0].abs() {
                    cusp_held = true;
                    continue;
                }
                break;
            }
        }
        // The trusted sums take the row at the fit it was learned to: the
        // score, transported from the fit before the row by the curvature.
        let d = delta(&cur);
        // Where the row's update stopped short of its first-order condition
        // on the cusp of its own density at `z = 0` (a kink for `ν ≤ 1`,
        // where the location's score `ν|z|^(ν−1)/s` takes every value), no
        // ascent is left, yet the score there is as large as the halving got
        // close to the cusp, and no transport removes it. Its location score
        // is then the subgradient the first-order condition picks, the
        // prior's pull `[λW I(θ_{n−1}) d]_μ`; the scale's and the shape's are
        // smooth there. The row stands on the cusp where a failed halving's
        // smallest step would have crossed it. Anywhere else the density is
        // smooth in the location, and a row that stopped short keeps its own
        // score: the true term of the sum.
        let mut score = e.1;
        let on_cusp = cur[2] <= 1.0 && (y - cur[0]).abs() <= MIN_STEP * last_loc_step.abs();
        if (cusp_held || (!stationary && on_cusp)) && w > 0.0 {
            score[0] = first_order_location(&prior, &d, w);
        }
        // The trusted rows' curvature moves with the fit by its expectation
        // (`trusted` has the scheme).
        let moved = Some((info_at(st.w_t, &cur), info_at(st.w_t, &theta)));
        let row = Row {
            step: d,
            w,
            score,
            curvature: curvature_at(y, &cur),
            moved,
        };
        st.theta = cur;
        st.trusted().take(&row, &cur, &info_at(1.0, &cur));
    }

    /// The start under lattice `resolution = h`.
    pub(in crate::dist_fit) fn try_start_lattice(
        &mut self,
        y: f64,
        w: f64,
        bound: usize,
        floc: Option<f64>,
        h: f64,
    ) -> bool {
        self.start.push(y, w, bound);
        let lik = GedLatticeLikelihood { h };
        let Some((theta, _)) = self.start.fit(&lik, floc) else {
            return false;
        };
        self.fit = Some(GedState {
            theta,
            anchor: theta,
            g_t: [0.0; 3],
            c_t: [0.0; 6],
            w_t: 0.0,
        });
        self.start = Start::default();
        true
    }

    /// Learn `y` under lattice `resolution = h` by Fisher scoring.
    pub(in crate::dist_fit) fn learn_lattice(
        &mut self,
        y: f64,
        w: f64,
        w_before: f64,
        fixed_loc: bool,
        h: f64,
    ) {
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
        let delta = |c: &[f64; 3]| [0, 1, 2].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &[f64; 3]| {
            let d = delta(c);
            let hd = mat_vec(&prior, &d);
            w * ll - 0.5 * dot(&d, &hd)
        };
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2].map(|k| w * e.1[k] - hd[k]);
            let mut free = [!fixed_loc, true, true];
            if (cur[2] <= NU_MIN && gr[2] <= 0.0) || (cur[2] >= NU_MAX && gr[2] >= 0.0) {
                free[2] = false;
            }
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, NU_MIN],
                [f64::INFINITY, f64::INFINITY, NU_MAX],
            );
            let Some((step, _)) = step_in_box(&cur, &lo, &hi, free, |f| solve(&metric, &gr, f))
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
                let mut c = [0, 1, 2].map(|k| cur[k] + t * step[k]);
                c[2] = c[2].clamp(NU_MIN, NU_MAX);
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
    pub(in crate::dist_fit) fn status_lattice(
        &self,
        w_sum: f64,
        fixed_loc: bool,
        h: f64,
    ) -> GedStatus {
        let Some(st) = &self.fit else {
            return GedStatus::NotConverged;
        };
        let Some(info) = info_lattice(&st.theta, h) else {
            return GedStatus::NotConverged;
        };
        let nu = st.theta[2];
        let (l0, h0) = if fixed_loc {
            (st.theta[0], st.theta[0])
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let bounds = ([l0, f64::NEG_INFINITY, NU_MIN], [h0, f64::INFINITY, NU_MAX]);
        if !trusted::converged_in(
            &st.g_t, st.w_t, &info, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            return GedStatus::NotConverged;
        }
        let m = full(&info);
        let all = [!fixed_loc, true, true];
        let Some(col) = solve(&m, &[0.0, 0.0, 1.0], all) else {
            return GedStatus::ShapeUnidentified;
        };
        let var = col[2] * self.kappa;
        if var > 0.0 && (nu - 2.0) * (nu - 2.0) > WALD_95 * var {
            GedStatus::Identified
        } else {
            GedStatus::ShapeUnidentified
        }
    }

    /// The fit's standing, read against the target's weight `w_sum`: the
    /// trusted-share decrement, then the shape's Wald test.
    pub(in crate::dist_fit) fn status(&self, w_sum: f64, fixed_loc: bool) -> GedStatus {
        let Some(st) = &self.fit else {
            return GedStatus::NotConverged;
        };
        let nu = st.theta[2];
        let l0 = if fixed_loc {
            st.theta[0]
        } else {
            f64::NEG_INFINITY
        };
        let h0 = if fixed_loc {
            st.theta[0]
        } else {
            f64::INFINITY
        };
        let bounds = ([l0, f64::NEG_INFINITY, NU_MIN], [h0, f64::INFINITY, NU_MAX]);
        let info = info_at(1.0, &st.theta);
        if !trusted::converged_in(
            &st.g_t, st.w_t, &info, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            return GedStatus::NotConverged;
        }
        // The Wald test at the fit: `Var(ν) = [(W I)⁻¹]_νν Σω²/W`, read per
        // unit weight as `[I⁻¹]_νν κ`.
        let Some(inv) = inv3(&full(&info)) else {
            return GedStatus::ShapeUnidentified;
        };
        let var = inv[2][2] * self.kappa;
        if var > 0.0 && (nu - 2.0) * (nu - 2.0) > WALD_95 * var {
            GedStatus::Identified
        } else {
            GedStatus::ShapeUnidentified
        }
    }

    /// Whether the state's numbers are of a shape and kind a fit can hold:
    /// a restored file's check.
    pub(in crate::dist_fit) fn sound(&self) -> bool {
        (0.0..=1.0 + 1e-12).contains(&self.kappa)
            && self.start.sound(3)
            && self.fit.as_ref().is_none_or(|f| {
                (NU_MIN..=NU_MAX).contains(&f.theta[2])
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
mod am_tests;
