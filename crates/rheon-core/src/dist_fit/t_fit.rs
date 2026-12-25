//! One target's Student's t fit for `dist_fit`: the weighted maximum
//! likelihood of `θ = (loc, ln scale, η = 1/ν)` stepped one row at a time.
//!
//! **The start** is the maximum of the weighted likelihood of the rows
//! learned so far (`start` has the scheme and its reasons), from a guess at
//! their weighted median and median absolute deviation with the normal's
//! tail, taken on the first learned row at which that maximum's own
//! precision pins the scale: the standard error of `ln scale` with the tail
//! free, `√([I(θ̂)⁻¹]_{ln s} Σω²/W²)`, at most 1/4. That is a precision,
//! not a count: about 19 rows of equal weight at a normal tail, more under a
//! heavy one or unequal weights. Until then the rows are buffered. A start
//! from moments was replaced: the kurtosis of a heavy tail does not exist or
//! one wild row owns it, and from a start far from the maximum the row
//! recursion below does not arrive (on three Cauchy streams 0.7%, 6.4% and
//! 87% of rows were withheld as not converged, about 0.1% from the
//! maximum). The convergence check's anchor is the start, with no trusted
//! rows: the rows the start summarizes are not taken as converged there,
//! which is what the check is to find out.
//!
//! **Each learned row** of weight `w > 0` moves the fit to the maximum of
//! the quadratic the rows before it make, at their decayed weight `λW` and
//! the information at the fit, plus the row's own log density, exactly:
//!
//! ```text
//! θ_n = argmax_θ  w log f(y_n; θ) − ½ λW (θ − θ_{n−1})ᵀ I(θ_{n−1}) (θ − θ_{n−1}),   η ∈ [0, 1]
//! ```
//!
//! with `I` the expected (Fisher) information per unit weight, which for
//! the t depends on the scale and the tail alone, so it is read at the fit
//! as it stands rather than summed at the fits each row was learned at (a
//! sum that would freeze `loc` after an early scale far too small: `I_loc`
//! is `1/scale²`). A row the fit finds
//! surprising moves it only as far as its own density says, where a single
//! Fisher-scoring step would follow the score's `z⁴` in `η`. The maximum is
//! found by Newton's method on the row's observed information (the
//! expected information plus the observed's excess on the diagonal where
//! the observed is not positive definite), with step halving and the tail
//! held in its bounds; it stops on the decrement, when the gain a further
//! step promises is below `10⁻¹⁵ w`, or where halving finds no gain.
//!
//! **Convergence: the trusted-share decrement** (`trusted` has the scheme
//! and its reasons). The state keeps an anchor `θ_a` and three sums over the
//! rows learned since it: `G_T`, their score transported to the current fit,
//! `C_T`, their curvature (each row's observed information, which for the t
//! is bounded in the row), and `W_T`, their weight. After a row moves the
//! fit from `θ'` by `d` to `θ`:
//!
//! ```text
//! C'_T = C_T + W_T [I(θ) − I(θ')]
//! G_T ← G_T − ½ (C_T + C'_T) d + w g(y; θ),   C_T ← C'_T + w J(y; θ),   W_T ← W_T + w
//! ```
//!
//! Each row adds its own score at the fit it was learned to, a row whose
//! update stopped short included: the t's density is smooth in the
//! location, so that is the true term of the sum. When `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2` the anchor moves to `θ` and
//! the sums restart. The fit is converged iff `W_T ≥ W/2` and `(W/W_T²)
//! G_Tᵀ I(θ)⁻¹ G_T ≤ χ²_p(0.95) Σω²/W` over the coordinates not held at a
//! bound: the whole sample's Newton decrement, twice the log likelihood a
//! step to its maximum would gain (the maximum in the parameter box: a step
//! that would cross `η = 1` or `η = 0` is held there and the rest
//! re-solved, so a tail a hair under Cauchy's, its score pushing out, is a
//! hair from the maximum), read from the rows whose linearization
//! can still be trusted, against what sampling noise alone puts between the
//! truth and the maximum at 95% (`Σω²/W` the Kish correction for unequal
//! weights). It replaced a surrogate over every row learned, each row's
//! score carried by its curvature at the fit it was learned at: on a
//! Cauchy stream that called 9 checks of 1,428 converged where the exact
//! decrement was beyond three times the bound, and this none.
//!
//! **The tail.** `η = 0` is the normal, inside the parameter set at its
//! boundary, where the information is finite and positive definite, so the
//! Wald statistic `η² / Var(η)`, `Var(η) = [H⁻¹]_ηη Σω²/W`, has the
//! boundary law `½χ²₀ + ½χ²₁` (Self and Liang 1987); the tail is
//! identified while it exceeds that law's 95% quantile, 2.7055.
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use serde::{Deserialize, Serialize};

use super::lattice;
use super::start::{Likelihood, Start, kappa_after};
use super::student_t;
use super::trusted::{self, Row, Trusted, step_in_box};
#[cfg(test)]
use super::trusted::{CHI2_95, axpy};

/// The largest `η`, `ν = 1`: Cauchy's tail.
pub(super) const ETA_MAX: f64 = 1.0;
/// `½χ²₀ + ½χ²₁`'s 0.95 quantile, `χ²₁`'s 0.90 (`scipy.stats.chi2.ppf(0.9, 1)`).
const WALD_95: f64 = 2.705_543_454_095_404;
/// A safety bound on one row's Newton iterations: the decrement or a failed
/// halving stops it first (two or three iterations a row, in the tests).
const MAX_NEWTON: usize = 64;
/// The smallest step fraction halving tries.
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

/// Why a started fit reports less than all it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TStatus {
    /// Not started, or the decrement is above the noise.
    NotConverged,
    /// Converged, but the Wald test does not tell the tail from the normal.
    ShapeUnidentified,
    /// Everything reports.
    Identified,
}

/// One target's t fit. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TFit {
    /// The Kish ratio `Σω²/W²` of every learned row (`start` has its
    /// recursion).
    kappa: f64,
    /// The fit, from the start on.
    fit: Option<TState>,
    /// The start's buffered rows, until it is taken.
    start: Start,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct TState {
    /// `(loc, ln scale, η)`.
    theta: [f64; 3],
    /// The anchor, the fit the trusted sums are taken at.
    anchor: [f64; 3],
    /// The trusted score sum `G_T`.
    g_t: [f64; 3],
    /// The trusted curvature sum `C_T`, packed `[00, 01, 02, 11, 12, 22]`.
    c_t: [f64; 6],
    /// The trusted weight `W_T`.
    w_t: f64,
    /// Cached expected lattice Fisher information `I_h(θ)` per unit weight,
    /// packed `[00, 01, 02, 11, 12, 22]`, kept under `resolution = Some(h)`
    /// (`None` in continuous mode so continuous `t` states keep their exact bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    info: Option<[f64; 6]>,
}

impl TState {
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

fn full(p: &[f64; 6]) -> Mat {
    [[p[0], p[1], p[2]], [p[1], p[3], p[4]], [p[2], p[4], p[5]]]
}

/// `W I(θ)`, the expected information of the weight `w` at `θ`, packed.
fn info_at(w: f64, theta: &[f64; 3]) -> [f64; 6] {
    let [i0, i1, i2, i3] = student_t::expected_info(theta[2]);
    let s2 = libm::exp(2.0 * theta[1]);
    [w * i0 / s2, 0.0, 0.0, w * i1, w * i2, w * i3]
}

/// The parameter box `[lo, hi]` the sample's maximum is sought in: `η` in
/// `[0, 1]`, a fixed location held where it is.
pub(super) fn bounds(theta: &[f64; 3], fixed_loc: bool) -> ([f64; 3], [f64; 3]) {
    let (l0, h0) = if fixed_loc {
        (theta[0], theta[0])
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    ([l0, f64::NEG_INFINITY, 0.0], [h0, f64::INFINITY, ETA_MAX])
}

/// `[I⁻¹]_{ln s, ln s}` or `[I⁻¹]_ηη` from the `(ln s, η)` block of a
/// packed information (`loc` is orthogonal to both).
fn inv_diag(h: &[f64; 6], eta: bool) -> f64 {
    let det = h[3] * h[5] - h[4] * h[4];
    (if eta { h[3] } else { h[5] }) / det
}

fn mat_vec(m: &Mat, v: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// `m⁻¹ b` on the coordinates `free` names, 0 on the others; `None` where
/// that block is not positive definite.
fn chol_solve(m: &Mat, b: &[f64; 3], free: [bool; 3]) -> Option<[f64; 3]> {
    let idx: Vec<usize> = (0..3).filter(|&i| free[i]).collect();
    let n = idx.len();
    let mut l = [[0.0f64; 3]; 3];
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
    let mut y = [0.0f64; 3];
    for i in 0..n {
        let mut s = b[idx[i]];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut out = [0.0f64; 3];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= l[k][i] * out[idx[k]];
        }
        out[idx[i]] = s / l[i][i];
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// One row's log density, scores, observed and expected information at
/// `θ`, in `θ`'s own units; `None` where any is not finite (a value so far
/// out that its powers overflow), which the fit then does not learn.
struct Eval {
    ll: f64,
    g: [f64; 3],
    obs: [f64; 6],
    exp: [f64; 6],
}

#[cfg(test)]
impl TFit {
    pub(super) fn theta(&self) -> Option<[f64; 3]> {
        self.fit.as_ref().map(|f| f.theta)
    }

    /// The exact Newton decrement of the whole weighted log likelihood at
    /// the fit, `gᵀ (W I(θ))⁻¹ g` with `g = Σ ω g(y; θ)` over `rows` (value,
    /// decayed weight), its step held in the parameter box (twice the gain
    /// of the quadratic model's maximum there, `trusted::exact_box_decrement`),
    /// and the noise bound `χ²_p(0.95) Σω²/W` it is read against, over the
    /// coordinates that maximum leaves off a bound.
    pub(super) fn exact_decrement(
        &self,
        rows: &[(f64, f64)],
        fixed_loc: bool,
    ) -> Option<(f64, f64)> {
        let th = self.theta()?;
        let mut g = [0.0; 3];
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

fn eval(y: f64, theta: &[f64; 3]) -> Option<Eval> {
    let [loc, ln_s, eta] = *theta;
    let s = libm::exp(ln_s);
    let z = (y - loc) / s;
    let [g0, g1, g2] = student_t::scores(z, eta);
    let j = student_t::observed_info(z, eta);
    let [i0, i1, i2, i3] = student_t::expected_info(eta);
    let e = Eval {
        ll: student_t::log_density(z, eta) - ln_s,
        g: [g0 / s, g1, g2],
        obs: [j[0] / (s * s), j[1] / s, j[2] / s, j[3], j[4], j[5]],
        exp: [i0 / (s * s), 0.0, 0.0, i1, i2, i3],
    };
    let finite = e.ll.is_finite()
        && e.g.iter().all(|v| v.is_finite())
        && e.obs.iter().chain(&e.exp).all(|v| v.is_finite());
    finite.then_some(e)
}

/// The t's likelihood as its start fits it (`start`).
struct TLikelihood;

impl Likelihood<3, 6> for TLikelihood {
    fn ll_score(&self, y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        let [loc, ln_s, eta] = *theta;
        let s = libm::exp(ln_s);
        let z = (y - loc) / s;
        let ll = student_t::log_density(z, eta) - ln_s;
        let [g0, g1, g2] = student_t::scores(z, eta);
        let g = [g0 / s, g1, g2];
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }

    fn info(&self, theta: &[f64; 3]) -> Option<[f64; 6]> {
        let i = info_at(1.0, theta);
        i.iter().all(|v| v.is_finite()).then_some(i)
    }

    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0, 0.0, 0.0], [0.0, 0.0, ETA_MAX])
    }

    /// The normal's tail, `η = 0`, at the guess's scale.
    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        let th = [loc, libm::log(sd), 0.0];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        vec![[0.0, 1.0, 0.0]]
    }
}

/// Student's t interval log-probability and score at `y` under lattice step `h`.
fn eval_lattice(y: f64, theta: &[f64; 3], h: f64) -> Option<(f64, [f64; 3])> {
    let [loc, ln_s, eta] = *theta;
    let s = libm::exp(ln_s);
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let half = 0.5 * h;
    lattice::interval_eval(
        y - half,
        y + half,
        &[],
        s,
        |x| student_t::cdf_sf((x - loc) / s, eta),
        |x| {
            let z = (x - loc) / s;
            let ll = student_t::log_density(z, eta) - ln_s;
            let [g0, g1, g2] = student_t::scores(z, eta);
            Some((ll, [g0 / s, g1, g2]))
        },
    )
}

#[cfg(test)]
thread_local! {
    /// Count of `info_lattice` evaluations on the current thread, used by unit
    /// tests to prove the lattice information cache avoids recomputation.
    static INFO_LATTICE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Phase-averaged lattice expected Fisher information of Student's t at `theta`
/// and step `h`, per unit weight.
fn info_lattice(theta: &[f64; 3], h: f64) -> Option<[f64; 6]> {
    #[cfg(test)]
    INFO_LATTICE_CALLS.with(|c| c.set(c.get() + 1));
    let [loc, ln_s, eta] = *theta;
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
        |x| student_t::cdf_sf((x - loc) / s, eta),
        |x| {
            let z = (x - loc) / s;
            let [g0, g1, g2] = student_t::scores(z, eta);
            Some([g0 / s, g1, g2])
        },
    )
}

struct TLatticeLikelihood {
    h: f64,
}

impl Likelihood<3, 6> for TLatticeLikelihood {
    fn ll_score(&self, y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        eval_lattice(y, theta, self.h)
    }

    fn info(&self, theta: &[f64; 3]) -> Option<[f64; 6]> {
        info_lattice(theta, self.h)
    }

    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0, 0.0, 0.0], [0.0, 0.0, ETA_MAX])
    }

    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        if !(sd > 0.0 && sd.is_finite()) {
            return None;
        }
        let s = sd.max(0.25 * self.h);
        let th = [loc, libm::log(s), 0.0];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        vec![[0.0, 1.0, 0.0]]
    }
}

impl TFit {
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

    /// `(loc, scale, η)`, once started.
    pub(super) fn params(&self) -> Option<(f64, f64, f64)> {
        self.fit
            .as_ref()
            .map(|f| (f.theta[0], libm::exp(f.theta[1]), f.theta[2]))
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
        let Some((theta, _)) = self.start.fit(&TLikelihood, floc) else {
            return false;
        };
        self.fit = Some(TState {
            theta,
            anchor: theta,
            g_t: [0.0; 3],
            c_t: [0.0; 6],
            w_t: 0.0,
            info: None,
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
        let delta = |c: &[f64; 3]| [0, 1, 2].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &[f64; 3]| {
            let d = delta(c);
            let hd = mat_vec(&h, &d);
            w * ll - 0.5 * (d[0] * hd[0] + d[1] * hd[1] + d[2] * hd[2])
        };
        let mut val = value(e.ll, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&h, &delta(&cur));
            let gr = [0, 1, 2].map(|k| w * e.g[k] - hd[k]);
            let mut free = [!fixed_loc, true, true];
            if (cur[2] <= 0.0 && gr[2] <= 0.0) || (cur[2] >= ETA_MAX && gr[2] >= 0.0) {
                free[2] = false;
            }
            let mut m_obs = h;
            let mut m_fish = h;
            let (o, x) = (full(&e.obs), full(&e.exp));
            for i in 0..3 {
                for j in 0..3 {
                    m_obs[i][j] += w * o[i][j];
                    m_fish[i][j] += w * x[i][j];
                }
                // the observed's excess on the diagonal, where it is larger
                m_fish[i][i] += w * (o[i][i] - x[i][i]).max(0.0);
            }
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
                [f64::INFINITY, f64::INFINITY, ETA_MAX],
            );
            let Some((step, _)) = step_in_box(&cur, &lo, &hi, free, |f| {
                chol_solve(&m_obs, &gr, f).or_else(|| chol_solve(&m_fish, &gr, f))
            }) else {
                break;
            };
            let dec: f64 = (0..3).map(|k| step[k] * gr[k]).sum();
            if dec.is_nan() {
                break;
            }
            if 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2].map(|k| cur[k] + t * step[k]);
                c[2] = c[2].clamp(0.0, ETA_MAX);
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
        // The trusted sums (`trusted` has the scheme): the row's own score
        // at the fit it was learned to, and the rows' curvature moving with
        // the fit by its expectation. The t's density is smooth in the
        // location, so a row whose update stopped short (the iteration
        // bound, a candidate not finite) keeps its own score: that is the
        // true term of the sum, and the non-convergence it carries is what
        // the verdict is to see.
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
        let lik = TLatticeLikelihood { h };
        let Some((theta, info)) = self.start.fit(&lik, floc) else {
            return false;
        };
        self.fit = Some(TState {
            theta,
            anchor: theta,
            g_t: [0.0; 3],
            c_t: [0.0; 6],
            w_t: 0.0,
            info: Some(info),
        });
        self.start = Start::default();
        true
    }

    /// Learn `y` under lattice `resolution = h` by Fisher scoring on the
    /// proximal interval-likelihood objective.
    pub(super) fn learn_lattice(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool, h: f64) {
        let Some(st) = &mut self.fit else { return };
        let Some(mut e) = eval_lattice(y, &st.theta, h) else {
            return;
        };
        let Some(i_old) = st.info.or_else(|| info_lattice(&st.theta, h)) else {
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
            w * ll - 0.5 * (d[0] * hd[0] + d[1] * hd[1] + d[2] * hd[2])
        };
        let mut val = value(e.0, &cur);
        let mut any_moved = false;
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2].map(|k| w * e.1[k] - hd[k]);
            let mut free = [!fixed_loc, true, true];
            if (cur[2] <= 0.0 && gr[2] <= 0.0) || (cur[2] >= ETA_MAX && gr[2] >= 0.0) {
                free[2] = false;
            }
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
                [f64::INFINITY, f64::INFINITY, ETA_MAX],
            );
            let Some((step, _)) =
                step_in_box(&cur, &lo, &hi, free, |f| trusted::solve(&metric, &gr, f))
            else {
                break;
            };
            let dec: f64 = (0..3).map(|k| step[k] * gr[k]).sum();
            if dec.is_nan() || 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2].map(|k| cur[k] + t * step[k]);
                c[2] = c[2].clamp(0.0, ETA_MAX);
                if let Some(ec) = eval_lattice(y, &c, h) {
                    let v = value(ec.0, &c);
                    if v > val {
                        cur = c;
                        val = v;
                        e = ec;
                        moved = true;
                        any_moved = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if !moved {
                break;
            }
        }
        let (cur, i_new) = if !any_moved {
            (theta, i_old)
        } else {
            match info_lattice(&cur, h) {
                Some(i) => (cur, i),
                None => match eval_lattice(y, &theta, h) {
                    Some(e0) => {
                        e = e0;
                        (theta, i_old)
                    }
                    None => return,
                },
            }
        };
        let row = Row {
            step: delta(&cur),
            w,
            score: e.1,
            curvature: i_new,
            moved: Some((i_new.map(|v| v * st.w_t), i_old.map(|v| v * st.w_t))),
        };
        st.theta = cur;
        st.info = Some(i_new);
        st.trusted().take(&row, &cur, &i_new);
    }

    /// Standing under lattice `resolution = h`.
    pub(super) fn status_lattice(&self, w_sum: f64, fixed_loc: bool, h: f64) -> TStatus {
        let Some(st) = &self.fit else {
            return TStatus::NotConverged;
        };
        let Some(unit) = st.info.or_else(|| info_lattice(&st.theta, h)) else {
            return TStatus::NotConverged;
        };
        let bounds = bounds(&st.theta, fixed_loc);
        if !trusted::converged_in(
            &st.g_t, st.w_t, &unit, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            return TStatus::NotConverged;
        }
        let eta = st.theta[2];
        let m = full(&unit);
        let all = [!fixed_loc, true, true];
        let Some(col) = trusted::solve(&m, &[0.0, 0.0, 1.0], all) else {
            return TStatus::NotConverged;
        };
        let var = col[2] * self.kappa;
        if eta * eta > WALD_95 * var && var > 0.0 {
            TStatus::Identified
        } else {
            TStatus::ShapeUnidentified
        }
    }

    /// The fit's standing, read against the target's weight `w_sum`: the
    /// trusted-share decrement, then the tail's Wald test.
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
        self.shape_status(&st.theta)
    }

    /// The tail's Wald test at the fit `theta`, once converged: `Var(η) =
    /// [(W I)⁻¹]_ηη Σω²/W`, read per unit weight as `[I⁻¹]_ηη κ`.
    fn shape_status(&self, theta: &[f64; 3]) -> TStatus {
        let info = info_at(1.0, theta);
        let eta = theta[2];
        let var = inv_diag(&info, true) * self.kappa;
        if eta * eta > WALD_95 * var && var > 0.0 {
            TStatus::Identified
        } else {
            TStatus::ShapeUnidentified
        }
    }

    /// Whether the state's numbers are of a shape and kind a fit can hold:
    /// a restored file's check.
    pub(super) fn sound(&self, has_resolution: bool) -> bool {
        (0.0..=1.0 + 1e-12).contains(&self.kappa)
            && self.start.sound(3)
            && self.fit.as_ref().is_none_or(|f| {
                (0.0..=ETA_MAX).contains(&f.theta[2])
                    && f.w_t >= 0.0
                    && f.theta
                        .iter()
                        .chain(&f.anchor)
                        .chain(&f.g_t)
                        .chain(&f.c_t)
                        .chain([&f.w_t])
                        .all(|v| v.is_finite())
                    && match f.info {
                        None => true,
                        Some(info) => {
                            has_resolution
                                && info.iter().all(|v| v.is_finite())
                                && info[0] >= 0.0
                                && info[3] >= 0.0
                                && info[5] >= 0.0
                        }
                    }
            })
    }
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "t_fit/definition_tests.rs"]
mod definition_tests;
