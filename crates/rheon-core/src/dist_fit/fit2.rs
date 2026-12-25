//! One target's two-parameter recursive fit for `dist_fit`: Weibull
//! `(ln scale, ln c)` (continuous and lattice), and lattice-interval fits of
//! normal `(loc, ln scale)`, lognormal `(mu, ln s)`, and gamma
//! `(ln scale, ln a)`.
//!
//! Uses the shared maximum-likelihood start ([`super::start::Start`]) and
//! trusted-share convergence guard ([`super::trusted`]), keeping exact
//! expected Fisher information `I(θ)` cached beside `θ` so per-row status
//! checks run in O(1) without recomputing lattice bin sums.
//!
//! **Each learned row** of weight `w > 0` moves `θ` to the proximal maximum:
//!
//! ```text
//! θ_n = argmax_θ  w ℓ(y_n; θ) − ½ λW (θ − θ_{n−1})ᵀ I(θ_{n−1}) (θ − θ_{n−1})
//! ```
//!
//! inside the family's parameter box, using exact observed Newton (with
//! expected-Fisher fallback when the 2×2 observed Hessian is not positive
//! definite) where the family provides observed curvature (continuous Weibull),
//! or Fisher scoring in `(λW + w) I(θ_{n−1})` otherwise, with step halving.

use serde::{Deserialize, Serialize};

use super::start::{Likelihood, Start, kappa_after};
use super::t_fit::TStatus;
#[cfg(test)]
use super::trusted::CHI2_95;
use super::trusted::{self, Row, Trusted, dot, full, mat_vec, solve, step_in_box};

/// Safety bound on one row's Newton/Fisher iterations.
const MAX_NEWTON: usize = 64;
/// Smallest step fraction halving tries (`2⁻³⁰`).
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

pub(super) type Theta2 = [f64; 2];
/// Packed symmetric 2×2 upper triangle `[00, 01, 11]`.
pub(super) type Packed2 = [f64; 3];
type Mat2 = [[f64; 2]; 2];

/// What a two-parameter family supplies to [`Fit2`].
pub(super) trait Family2 {
    /// Parameter box `(lo, hi)` in the stepped coordinates.
    fn param_box(&self, floc: Option<f64>) -> (Theta2, Theta2);
    /// Log likelihood (density or interval probability) and score at `y, θ`.
    fn eval(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)>;
    /// Optional observed information `−∇²ℓ(y; θ)` packed `[00, 01, 11]`, for
    /// families with a closed-form observed Hessian (continuous Weibull).
    fn observed_info(&self, _y: f64, _theta: &Theta2) -> Option<Packed2> {
        None
    }
    /// Expected Fisher information per unit weight at `θ`, packed `[00, 01, 11]`.
    fn info(&self, theta: &Theta2) -> Option<Packed2>;
    /// Initial guess from the start buffer.
    fn initial_guess(&self, start: &Start, w: f64, kappa: f64, floc: Option<f64>)
    -> Option<Theta2>;
    /// Directions whose standard errors [`Start::fit`] holds to `0.25`.
    fn pinned(&self, theta: &Theta2) -> Vec<Theta2>;
    /// Whether `theta` lies inside the family's legal box (for state restore).
    fn theta_in_bounds(&self, theta: &Theta2, floc: Option<f64>) -> bool;
}

/// One target's two-parameter fit (`Weibull`, or lattice `Normal`/`Lognormal`/`Gamma`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Fit2 {
    /// Kish ratio `Σω²/W²` of every learned row.
    kappa: f64,
    /// The fit, from the start on.
    fit: Option<State2>,
    /// The start's buffered rows, until it is taken.
    start: Start,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct State2 {
    theta: Theta2,
    info: Packed2,
    anchor: Theta2,
    g_t: Theta2,
    c_t: Packed2,
    w_t: f64,
}

impl State2 {
    fn trusted(&mut self) -> Trusted<'_, 2, 3> {
        Trusted {
            anchor: &mut self.anchor,
            g_t: &mut self.g_t,
            c_t: &mut self.c_t,
            w_t: &mut self.w_t,
        }
    }
}

/// Scale-invariant 2×2 symmetric positive-definite solve on `free` coordinates;
/// `None` if not PD. Pivots on the larger diagonal via Schur complement so
/// scaling every weight by a power of two down to `2⁻⁶⁶⁴` never underflows.
fn chol2_solve(m: &Mat2, b: &Theta2, free: [bool; 2]) -> Option<Theta2> {
    match free {
        [true, true] => {
            let m00 = m[0][0];
            let m01 = m[0][1];
            let m11 = m[1][1];
            if !(m00 > 0.0 && m11 > 0.0 && m00.is_finite() && m01.is_finite() && m11.is_finite()) {
                return None;
            }
            let x = if m00 >= m11 {
                let r = m01 / m00;
                let schur = m11 - m01 * r;
                if !(schur > 0.0 && schur.is_finite()) {
                    return None;
                }
                let x1 = (b[1] - r * b[0]) / schur;
                let x0 = (b[0] - m01 * x1) / m00;
                [x0, x1]
            } else {
                let r = m01 / m11;
                let schur = m00 - m01 * r;
                if !(schur > 0.0 && schur.is_finite()) {
                    return None;
                }
                let x0 = (b[0] - r * b[1]) / schur;
                let x1 = (b[1] - m01 * x0) / m11;
                [x0, x1]
            };
            x.iter().all(|v| v.is_finite()).then_some(x)
        }
        [true, false] => {
            let m00 = m[0][0];
            if !(m00 > 0.0 && m00.is_finite()) {
                return None;
            }
            let x0 = b[0] / m00;
            x0.is_finite().then_some([x0, 0.0])
        }
        [false, true] => {
            let m11 = m[1][1];
            if !(m11 > 0.0 && m11.is_finite()) {
                return None;
            }
            let x1 = b[1] / m11;
            x1.is_finite().then_some([0.0, x1])
        }
        [false, false] => None,
    }
}

struct Likelihood2<'a, F: Family2>(&'a F);

impl<F: Family2> Likelihood<2, 3> for Likelihood2<'_, F> {
    fn ll_score(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
        self.0.eval(y, theta)
    }

    fn info(&self, theta: &Theta2) -> Option<Packed2> {
        self.0.info(theta)
    }

    fn shape_box(&self) -> (Theta2, Theta2) {
        self.0.param_box(None)
    }

    fn param_box(&self, floc: Option<f64>) -> (Theta2, Theta2) {
        self.0.param_box(floc)
    }

    fn guess(&self, _loc: f64, _sd: f64) -> Option<Theta2> {
        None
    }

    fn initial_guess(
        &self,
        start: &Start,
        w: f64,
        kappa: f64,
        floc: Option<f64>,
    ) -> Option<Theta2> {
        self.0.initial_guess(start, w, kappa, floc)
    }

    fn pinned(&self, theta: &Theta2) -> Vec<Theta2> {
        self.0.pinned(theta)
    }
}

impl Fit2 {
    pub(crate) fn start_mut(&mut self) -> &mut Start {
        &mut self.start
    }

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

    pub(super) fn theta(&self) -> Option<Theta2> {
        self.fit.as_ref().map(|f| f.theta)
    }

    pub(super) fn decay(&mut self, lam: f64) {
        if let Some(f) = &mut self.fit {
            f.trusted().decay(lam);
        }
        self.start.decay(lam);
    }

    pub(super) fn count(&mut self, lw: f64, w: f64) {
        self.kappa = kappa_after(self.kappa, lw, w);
    }

    pub(super) fn try_start<F: Family2>(
        &mut self,
        fam: &F,
        y: f64,
        w: f64,
        bound: usize,
        floc: Option<f64>,
    ) -> bool {
        self.start.push(y, w, bound);
        let lik = Likelihood2(fam);
        let Some((theta, info)) = self.start.fit(&lik, floc) else {
            return false;
        };
        self.fit = Some(State2 {
            theta,
            info,
            anchor: theta,
            g_t: [0.0; 2],
            c_t: [0.0; 3],
            w_t: 0.0,
        });
        self.start = Start::default();
        true
    }

    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn learn<F: Family2>(
        &mut self,
        fam: &F,
        y: f64,
        w: f64,
        w_before: f64,
        floc: Option<f64>,
    ) {
        let Some(st) = &mut self.fit else { return };
        let Some(mut e) = fam.eval(y, &st.theta) else {
            return;
        };
        let (lo, hi) = fam.param_box(floc);
        let theta = st.theta;
        let i_prev = full::<2, 3>(&st.info);
        let prior = i_prev.map(|r| r.map(|v| v * w_before));
        let metric_fish = i_prev.map(|r| r.map(|v| v * (w_before + w)));
        let delta = |c: &Theta2| [c[0] - theta[0], c[1] - theta[1]];
        let value = |ll: f64, c: &Theta2| {
            let d = delta(c);
            w * ll - 0.5 * dot(&d, &mat_vec(&prior, &d))
        };
        let mut cur = theta;
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [w * e.1[0] - hd[0], w * e.1[1] - hd[1]];
            let free: [bool; 2] = std::array::from_fn(|k| {
                lo[k] < hi[k]
                    && !((cur[k] <= lo[k] && gr[k] <= 0.0) || (cur[k] >= hi[k] && gr[k] >= 0.0))
            });
            let obs_mat = fam.observed_info(y, &cur).map(|o| {
                let of = full::<2, 3>(&o);
                let mut m_obs = prior;
                let mut m_fb = metric_fish;
                for i in 0..2 {
                    for j in 0..2 {
                        m_obs[i][j] += w * of[i][j];
                    }
                    m_fb[i][i] += w * (of[i][i] - i_prev[i][i]).max(0.0);
                }
                (m_obs, m_fb)
            });
            let Some((step, _)) = step_in_box(&cur, &lo, &hi, free, |f| match &obs_mat {
                Some((m_obs, m_fb)) => {
                    chol2_solve(m_obs, &gr, f).or_else(|| chol2_solve(m_fb, &gr, f))
                }
                None => solve(&metric_fish, &gr, f),
            }) else {
                break;
            };
            let dec = dot(&step, &gr);
            if dec.is_nan() || 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let c = [
                    (cur[0] + t * step[0]).clamp(lo[0], hi[0]),
                    (cur[1] + t * step[1]).clamp(lo[1], hi[1]),
                ];
                if let Some(ec) = fam.eval(y, &c) {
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
        let (cur, info) = match fam.info(&cur) {
            Some(i) => (cur, i),
            None => match fam.eval(y, &theta) {
                Some(e0) => {
                    e = e0;
                    (theta, st.info)
                }
                None => return,
            },
        };
        let moved = (info.map(|v| v * st.w_t), st.info.map(|v| v * st.w_t));
        let row = Row {
            step: delta(&cur),
            w,
            score: e.1,
            curvature: info,
            moved: Some(moved),
        };
        st.theta = cur;
        st.info = info;
        st.trusted().take(&row, &cur, &info);
    }

    pub(super) fn status<F: Family2>(&self, fam: &F, w_sum: f64, floc: Option<f64>) -> TStatus {
        let Some(st) = &self.fit else {
            return TStatus::NotConverged;
        };
        let bounds = fam.param_box(floc);
        if trusted::converged_in(
            &st.g_t, st.w_t, &st.info, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            TStatus::Identified
        } else {
            TStatus::NotConverged
        }
    }

    pub(super) fn sound<F: Family2>(&self, fam: &F, floc: Option<f64>) -> bool {
        (0.0..=1.0 + 1e-12).contains(&self.kappa)
            && self.start.sound(2)
            && self.fit.as_ref().is_none_or(|f| {
                fam.theta_in_bounds(&f.theta, floc)
                    && f.w_t >= 0.0
                    && f.theta
                        .iter()
                        .chain(&f.info)
                        .chain(&f.anchor)
                        .chain(&f.g_t)
                        .chain(&f.c_t)
                        .chain([&f.w_t])
                        .all(|v| v.is_finite())
            })
    }

    #[cfg(test)]
    pub(super) fn exact_decrement<F: Family2>(
        &self,
        fam: &F,
        rows: &[(f64, f64)],
        floc: Option<f64>,
    ) -> Option<(f64, f64)> {
        let th = self.theta()?;
        let mut g = [0.0; 2];
        let (mut w, mut w2) = (0.0, 0.0);
        for &(y, om) in rows {
            let (_, sc) = fam.eval(y, &th)?;
            g[0] += om * sc[0];
            g[1] += om * sc[1];
            w += om;
            w2 += om * om;
        }
        let info = fam.info(&th)?.map(|v| v * w);
        let (lo, hi) = fam.param_box(floc);
        let (dec, p) = trusted::exact_box_decrement(&g, &info, &th, &lo, &hi)?;
        Some((dec, CHI2_95[p - 1] * w2 / w))
    }
}

#[cfg(test)]
mod sweep_a_tests;

#[cfg(test)]
mod mutant_tests;
