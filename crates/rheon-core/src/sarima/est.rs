//! The estimator of one target's parameters in a [`super::Sarima`] whose
//! parameters are not given: the buffer before its start, the start's fit
//! and its gate, and the recursive prediction-error step after it.
//!
//! # The recursion
//!
//! With `z_t = w_t - xw_t' beta` (the differenced value less its
//! regressors' part) and the reduced polynomials `A(B) = phi(B) Phi(B^s)`,
//! `C(B) = theta(B) Theta(B^s)`, the conditional (zero pre-sample) form
//! predicts and takes its residual
//!
//! ```text
//! ẑ_t = - sum_{i>=1} A_i z_{t-i} + sum_{j>=1} C_j e_{t-j},     ŵ_t = xw_t' beta + ẑ_t
//! e_t = w_t - ŵ_t
//! ```
//!
//! and `psi_t = -de_t/dpar` comes from filtered signals at the current
//! parameters, each a ring (`x / C(B)` is `xf_t = x_t - sum_j C_j xf_{t-j}`):
//!
//! ```text
//! u = Phi(B^s) z / C(B)     psi_{phi_i}   = u_{t-i}
//! v = phi(B) z / C(B)       psi_{Phi_i}   = v_{t-s i}
//! r = Theta(B^s) e / C(B)   psi_{theta_j} = r_{t-j}
//! g = theta(B) e / C(B)     psi_{Theta_j} = g_{t-s j}
//! f = A(B) xw / C(B)        psi_{beta_m}  = f_{m,t}
//! ```
//!
//! At fixed parameters these are the exact derivatives of the conditional
//! sum of squares (`tests.rs` holds them to a central difference of it).
//! A slot not observed takes `z_t = ẑ_t` and `e_t = 0`, its expectation,
//! and its regressors' rings take `-dẑ_t/dbeta` and 0 in place of `xw_t`
//! and `f_t` (they hold `-dz/dbeta` and `-de/dbeta`), so `psi_{beta}` stays
//! the exact derivative and a slot's regressors, known or not, change
//! nothing when it is not observed: a null target and a skipped slot are
//! the same slot (hard rule 9). The other signals leave out what a filled
//! `z_t` owes the polynomials' coefficients (the start's fit carries it,
//! with a derivative ring a parameter). A slot whose regressor is not known
//! (one the differencing cannot form) is not observed.
//!
//! # The start, and its gate
//!
//! Each slot past the differencing's fill is buffered, observed or not, as
//! `(w_t, weight, xw_t)`, so a missing slot stays a gap (a run of slots
//! with nothing known is one entry, its length); a break is an entry too,
//! where the recursion's rings start again from zero. The buffer holds at
//! most its share of `max_state_bytes`, its oldest entries dropped past it:
//! a window of the newest slots is still a conditional likelihood. Nothing
//! is fitted until Kish's count of the observed slots, `(sum w)^2 / sum
//! w^2`, passes the structural minimum: the parameters (the regressors',
//! the four polynomials' and `sigma2`). Past it the buffer's
//! conditional Gaussian likelihood, `sigma2` concentrated out,
//!
//! ```text
//! l(par) = -W/2 ln(S/W),   S = sum w_t e_t^2,   W = sum w_t
//! ```
//!
//! is maximized in the unconstrained coordinates `SARIMAX` optimizes
//! through (its stationarity and invertibility transforms, `transform`),
//! by the projected Newton `garch` holds, from a small grid. The fit is
//! accepted only when all three hold, read in this order: it sits on no
//! bound (where a transform is on, every partial autocorrelation at most
//! `1 - 1e-3` in size; a fit drifting to a bound has no optimum inside the
//! region to converge to, so the bound is the reason it names; and every
//! moving-average factor is invertible whatever the transforms, its
//! partial autocorrelations read from its coefficients by the step-down
//! recursion where its transform is off, since the prediction runs the
//! filters `1 / C(B)`, which outside the region explode, and the curvature
//! they give there reads as a small standard error); it
//! converged (its Newton decrement at most `1e-6` at Kish's count of
//! rows); and its information is conditioned (each standard error of a
//! coefficient the prediction reads finite and at most the spec's
//! `max_se`, [`MAX_SE`] by default, in units free of the target's: a
//! polynomial's coefficient as it is, a regressor's and the level's as "What
//! a regressor is held for" below says, not `sigma2`'s, which is
//! concentrated out and enters neither the prediction nor the step), and
//! each factor pair (`phi_p` with `theta_q`, `Phi_P` with `Theta_Q`) is
//! supported: the likelihood-ratio statistic against the fit with the pair
//! removed, at Kish's count, at least χ²₂'s point at the try's share of the
//! level 0.001 spent over the start's tries, `0.001 / (j (j + 1))` at the
//! `j`-th, so retrying cannot make a pair the rows do not support pass in
//! the end (a cancelling pair
//! is a ridge whose curvature is not small everywhere, so the standard
//! errors alone pass a fit that lands near the unit circle). Last, a
//! factor of one coefficient has `|par| + 2 se < 1`, its standard error's
//! interval inside the region, since the curvature near the unit circle
//! understates the uncertainty (an IMA(1,1) opened at 19 rows at `theta`
//! near −1 and ended 0.3 from `SARIMAX.fit` 3,000 rows later); where it
//! does not, the start is withheld as on the bound, a unit root, which is
//! what a series with a level and no mean term reads as at `d = 0`
//! (difference it, or give it a constant feature). A regressor
//! whose every observed differenced value is 0 (a constant under `d >= 1`,
//! a seasonal dummy under `D >= 1`) carries no information: its coefficient
//! is held at 0 and not checked. The
//! regressors' standardized standard errors are held because identical or
//! near-collinear regressors leave the polynomials identified, passing the
//! ARMA check, with the split of their effect unidentified
//! (`est_tests.rs`, `near_identical_regressors_are_not_identified`).
//! Otherwise the target keeps buffering, naming the condition
//! that failed, and the fit is tried again once Kish's count has grown by
//! [`RETRY_GROWTH`], or, with the buffer at its cap, once that share of it
//! has turned over. On acceptance the buffer is replayed at the fit with
//! the parameters held, which builds the rings, `R` and the weight `V`,
//! and is dropped. Under a decay the same gate is read again before each
//! report, at the run as it stands ([`Run::gate`]).
//!
//! # What a regressor is held for
//!
//! With `n` Kish's count, `H` the information per unit weight times
//! `sigma2` (`R` in a run), `C = H^-1 / n` the covariance over `sigma2`, and
//! `m_i` and `r_i` the mean and root mean square of the differenced
//! regressor `i`, the reading in innovations is, for each regressor not
//! always 0 ([`regressor_se`]) and for the level `m' beta` ([`level_se`]),
//!
//! ```text
//! lambda^2 = m' C m                           the level's variance
//! v        = r_i^2 C_ii                       a move of i alone by its size
//! a        = r_i |(C m)_i| / lambda           its part along the level
//! Y^2      = max(0, v - a^2) + max(0, a - lambda)^2
//! l        = r_i^2 / (n H_ii)                 what i would leave alone
//! Q^2      = max(0, Y^2 - l) + min(l, 1 / n)                  <= max_se^2
//! level    = min(g lambda, 1 / sqrt(n)),  g = |A(1) / C(1)|   <= max_se
//! ```
//!
//! A row where regressor `i` alone moves by its own size is mispredicted by
//! `sqrt(v)`. The size is the root mean square: a regressor that has barely
//! moved has a small deviation whatever is known of its coefficient, and two
//! such regressors, read so, open and are hundreds of innovations off on the
//! row where one moves. Two parts of that error are not held at their full
//! size, since a one-step prediction does not read them so. One is the
//! level's own error, `lambda`, counted once: `Y` is the least deviation of
//! the move's error less `c` times the level's, `|c| <= 1`. The filter
//! passes `g` of the level to a prediction (0.2 at an AR(1) of 0.8), so it is
//! held as `g lambda`, which the fit bounds by `1 / sqrt(n)`: `H` holds `g^2
//! m m'` from the means, so `C` is largest where `g` is least. Under a decay
//! `R` still holds the gradients of older parameters where `g` is today's,
//! and the bound is held for the reading. The other is what the regressor's
//! own rows leave of its coefficient, `l`: read in the size the filter passes
//! of the regressor, `sqrt(H_ii)`, it is `1 / n` exactly. What is left, which
//! the other regressors add, is held in full.
//!
//! A fit that passes has `sqrt(v) <= lambda + 2 sqrt(l + max_se^2)` for
//! every regressor. No regressor is taken for "the constant": the reading
//! is continuous in the regressors' spreads and means, and free of their
//! scale and the target's.
//!
//! # The step
//!
//! Each observed row of weight `w` after the start (Ljung and Söderström's
//! recursive prediction error, Gauss-Newton) steps in the parameters' own
//! coordinates `par = (beta, phi, theta, Phi, Theta)`, with `f` the row's
//! decay factor (`1` without a decay, applied to `V` before the row):
//!
//! ```text
//! V' = f V + w,   a = w / V'
//! R' = R + a (psi psi' - R)
//! cand = par + a R'^{-1} psi e
//! sigma2' = sigma2 + a (e^2 - sigma2)
//! ```
//!
//! A candidate `cand` is taken only when finite and inside the stable region
//! ([`Shape::inside`]: every moving-average factor invertible, since the
//! filters `1 / C(B)` diverge outside, and every autoregressive factor
//! stationary where `enforce_stationarity` is on); otherwise `par` stays
//! while `V`, `R` and `sigma2` step (Ljung and Söderström's projection). A
//! run whose own parameters are outside (e.g. a legacy state saved before
//! the step was projected) goes back to its start ([`Run::outside`]). On
//! accepted undecayed steps, any moving-average (`q > 0`) or seasonal
//! moving-average (`Q > 0`) block of `R` is rescaled by the exact
//! Levinson–Szegő Fisher-metric congruence `R <- T R T'` (`T =
//! W(new)^{-1} W(old)`, scalar `sqrt((1 - old^2) / (1 - new^2))` for
//! `q = 1`), preserving symmetry, positive-definiteness and exact group
//! composition while preventing early near-boundary MA starts from
//! permanently over-damping undecayed averages; pure autoregressions are
//! untouched and match exact weighted least squares. Under a decay (`half_life`
//! or `lam`), `V2` (the decayed `sum w^2`) and each regressor's decayed mean
//! and mean square step beside them for the running gate ([`Run::gate`]).
//! The residual the rings keep is the a-posteriori one, at the new
//! parameters. `sigma2` is the conditional likelihood's (the mean square
//! of the innovations), not `SARIMAX`'s exact likelihood's parameter; the
//! two differ by the start's terms, which fade as `1/n`.
//!
//! **Math library.** The conditional Gaussian objective calls `libm::log` so
//! the start optimizer's stopping comparisons choose the same discrete fit on
//! every platform.

// Index loops over a matrix's rows and columns read plainest as indices.
#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::poly::{lag_poly_into, polymul_into};
use super::transform::{Constrain, constrain_into, partials, partials_of};
use crate::garch::linalg::{chol_solve_in, cholesky_into, forward_in_place, lu_solve};
use crate::garch::optim::{Eval, maximize};
use crate::tdigest_model::split;

/// A fit's Newton decrement at Kish's count of rows, in nats, at most
/// this: it is at its optimum (`garch`'s cut, six orders above the
/// rounding's decrement and five below a stop short of an optimum).
pub(crate) const SOUND_DECREMENT: f64 = 1e-6;

/// A partial autocorrelation at least `1 - BOUND_MARGIN` in size is on the
/// stationarity (invertibility) bound.
pub(crate) const BOUND_MARGIN: f64 = 1e-3;

/// The default largest standard error a start is accepted with (the
/// spec's `max_se`), in standardized units (a polynomial's coefficient
/// as it is, `sigma2`'s relative to itself). It decides how good a
/// start the recursion steps from, and so where it ends: measured over
/// five specs and eight seeds each, 10,000 rows, the worst coefficient's
/// gap at the last row from `SARIMAX`'s batch fit of the same rows, in its
/// standard errors, and the rows the gate opened at:
///
/// ```text
/// bound   (0,1,1)(0,1,1,7)   (1,0,1)(1,0,1,24)   (1,1,1)(1,1,0,24)   (1,1,1)(1,1,1,24)   (1,0,1)
/// 0.1     148-323, 0.23      548-822, 0.28       255-370, 0.24       6240-9348, 0.38     243-548, 0.20
/// 0.15    70-148, 0.26       243-548, 0.25       127-178, 1.24       1866-6240, 4.48     108-243, 0.29
/// 0.2     49-101, 0.25       162-365, 0.74       70-127, 1.17        267-4168, 8.16      48-108, 0.51
/// ```
///
/// The table was taken while the gate also held `sigma2`'s relative
/// standard error, which it no longer reads (no prediction reads
/// `sigma2`); that held the simple specs' openings to about 150 rows or
/// more.
///
/// At 0.1 every start lands within 0.4 standard errors; above it the
/// `(1,1,1)(1,1,1,24)` spec, whose seasonal factors nearly cancel
/// (`1 - 0.4 B^24` against `1 - 0.5 B^24`), starts from fits the recursion
/// does not recover from. Its wait is the price: 6,240 to 9,348 rows,
/// whose buffer is 18 bytes a slot without regressors.
pub(crate) const MAX_SE: f64 = 0.1;

/// Kish's count must grow by this factor between two fits of the start,
/// so a long wait costs a number of fits logarithmic in its length.
pub(crate) const RETRY_GROWTH: f64 = 1.5;

/// Why a target reports nothing: the stage it is at, in the order a
/// target passes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SarimaWait {
    /// The differencing's ring is not yet full: no differenced value.
    Filling,
    /// Kish's count of the buffer is not past the parameters and the
    /// differencing.
    Buffering,
    /// The start's fit did not reach its optimum.
    NotConverged,
    /// The start's fit sits on a stationarity or invertibility bound, or a
    /// factor of one coefficient is within two standard errors of it
    /// (`|par| + 2 se >= 1`): a unit root, as a series with a level and no
    /// mean term reads. Difference the series, or give it a constant
    /// feature.
    OnBound,
    /// The start's fit has a standard error past `max_se`, or a factor
    /// pair its rows do not support against the pair removed.
    NotIdentified,
    /// The buffer is at its share of `max_state_bytes` and Kish's count of
    /// what it holds is not past the structural minimum: its oldest slots
    /// are dropped as new ones come. Read, not stored: the stage a buffer
    /// at its cap is at.
    AtCap,
}

impl SarimaWait {
    /// The reason as a row names it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Filling => "filling the differencing: no differenced value yet",
            Self::Buffering => {
                "buffering: Kish's count not past the parameters and the differencing"
            }
            Self::NotConverged => "start not converged",
            Self::OnBound => {
                "start on or within two standard errors of a stationarity or invertibility \
                 bound (a unit root): difference the series, or give it a constant feature"
            }
            Self::NotIdentified => {
                "start not identified: standard errors past the bound, or a factor pair the \
                 rows do not support"
            }
            Self::AtCap => "buffer at its cap, its oldest slots dropped",
        }
    }
}

/// The orders, the season and the regressors: what fixes the layout of
/// the parameters, `(beta, phi, theta, Phi, Theta)` in that order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub k: usize,
    pub p: usize,
    pub q: usize,
    pub sp: usize,
    pub sq: usize,
    pub s: usize,
    pub stationary: bool,
    pub invertible: bool,
}

impl Shape {
    /// The parameters stepped: every one but `sigma2`.
    pub(crate) fn n(&self) -> usize {
        self.k + self.p + self.q + self.sp + self.sq
    }

    /// The rings' length: the largest lag any of them is read at.
    pub(crate) fn lags(&self) -> usize {
        (self.p + self.s * self.sp)
            .max(self.q + self.s * self.sq)
            .max(1)
    }

    /// Whether any polynomial factor uses an unconstrained transform on
    /// the start (`enforce_stationarity` with AR/SAR terms, or
    /// `enforce_invertibility` with MA/SMA terms).
    pub(crate) fn transforms(&self) -> bool {
        (self.stationary && self.p + self.sp > 0) || (self.invertible && self.q + self.sq > 0)
    }

    /// The parameters and their Jacobian `dpar/dx`, row-major `n x n`
    /// (block diagonal), from the unconstrained `x`.
    pub(crate) fn params(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut par, mut jac) = (Vec::new(), Vec::new());
        self.params_into(x, &mut par, &mut jac, &mut Constrain::default());
        (par, jac)
    }

    /// [`Shape::params`] written over `par` and `jac`, the transforms'
    /// working space `con`, so a row reuses its vectors.
    pub(crate) fn params_into(
        &self,
        x: &[f64],
        par: &mut Vec<f64>,
        jac: &mut Vec<f64>,
        con: &mut Constrain,
    ) {
        let n = self.n();
        par.clear();
        par.extend_from_slice(x);
        jac.clear();
        jac.resize(n * n, 0.0);
        let mut at = 0;
        let blocks = [
            (self.k, None),
            (self.p, self.stationary.then_some(true)),
            (self.q, self.invertible.then_some(false)),
            (self.sp, self.stationary.then_some(true)),
            (self.sq, self.invertible.then_some(false)),
        ];
        for (len, form) in blocks {
            match form {
                Some(ar) if len > 0 => {
                    constrain_into(&x[at..at + len], ar, con);
                    par[at..at + len].copy_from_slice(&con.y);
                    for i in 0..len {
                        for m in 0..len {
                            jac[(at + i) * n + at + m] = con.dy[i * len + m];
                        }
                    }
                }
                _ => {
                    for i in at..at + len {
                        jac[i * n + i] = 1.0;
                    }
                }
            }
            at += len;
        }
    }

    /// Each factor of `par` as `(coefficients, moving-average, enforced)`:
    /// `phi`, `theta`, `Phi`, `Theta`, each with whether its transform is
    /// on (`enforce_stationarity` for the autoregressive ones,
    /// `enforce_invertibility` for the moving-average ones).
    fn factors<'a>(&self, par: &'a [f64]) -> [(&'a [f64], bool, bool); 4] {
        let (k, p, q, sp) = (self.k, self.p, self.q, self.sp);
        [
            (&par[k..k + p], false, self.stationary),
            (&par[k + p..k + p + q], true, self.invertible),
            (&par[k + p + q..k + p + q + sp], false, self.stationary),
            (&par[k + p + q + sp..], true, self.invertible),
        ]
    }

    /// Whether the parameters `par` are inside the region a decayed run
    /// steps in: every moving-average factor invertible (the predictor's
    /// filters `1 / C(B)` diverge outside, whatever the settings), and every
    /// autoregressive one stationary where `enforce_stationarity` is on.
    /// `a` and `b` are working space.
    pub(crate) fn inside(&self, par: &[f64], a: &mut Vec<f64>, b: &mut Vec<f64>) -> bool {
        self.factors(par).iter().all(|&(c, ma, enforced)| {
            !(ma || enforced) || super::poly::largest_partial(c, ma, a, b) < 1.0
        })
    }

    /// Whether every moving-average factor of `v` is invertible (its
    /// largest partial autocorrelation under 1 in size), read from the
    /// parameters' layout. With the invertibility transform off the
    /// moving-average coordinates of `x` are the parameters themselves, so
    /// `v` may be either; the autoregressive factors are not read (with
    /// their transform on they are inside by construction, and off they
    /// are no filter's denominator).
    pub(crate) fn ma_inside(&self, v: &[f64], a: &mut Vec<f64>, b: &mut Vec<f64>) -> bool {
        self.factors(v)
            .iter()
            .all(|&(c, ma, _)| !ma || super::poly::largest_partial(c, ma, a, b) < 1.0)
    }

    /// Whether `par` puts a factor at its bound: a partial autocorrelation
    /// at least `1 - BOUND_MARGIN` in size (or none inside the unit
    /// interval), read in the parameters' own coordinates, for every
    /// moving-average factor whatever its transform and for an
    /// autoregressive one whose transform is on. The start reads the same:
    /// [`Shape::on_bound`] from the unconstrained coordinates, and
    /// [`Shape::ma_outside`] a moving-average factor no transform holds.
    pub(crate) fn par_on_bound(&self, par: &[f64], a: &mut Vec<f64>, b: &mut Vec<f64>) -> bool {
        self.factors(par).iter().any(|&(c, ma, enforced)| {
            (ma || enforced) && super::poly::largest_partial(c, ma, a, b) >= 1.0 - BOUND_MARGIN
        })
    }

    /// The factor pairs a pair test reads, `(phi_p, theta_q)` and `(Phi_P,
    /// Theta_Q)`, as indices into the parameters, where both orders are
    /// above 0.
    pub(crate) fn pairs(&self) -> [Option<(usize, usize)>; 2] {
        let (k, p, q, sp, sq) = (self.k, self.p, self.q, self.sp, self.sq);
        [
            (p > 0 && q > 0).then(|| (k + p - 1, k + p + q - 1)),
            (sp > 0 && sq > 0).then(|| (k + p + q + sp - 1, k + p + q + sp + sq - 1)),
        ]
    }

    /// Whether `x` puts a transformed polynomial on its bound.
    pub(crate) fn on_bound(&self, x: &[f64]) -> bool {
        let mut at = self.k;
        let mut hit = false;
        for (len, on) in [
            (self.p, self.stationary),
            (self.q, self.invertible),
            (self.sp, self.stationary),
            (self.sq, self.invertible),
        ] {
            if on && partials(&x[at..at + len]).any(|r| r.abs() >= 1.0 - BOUND_MARGIN) {
                hit = true;
            }
            at += len;
        }
        hit
    }

    /// Whether a moving-average factor held by no transform (`invertible`
    /// off) is not invertible at `par`, or within the bound's margin of it:
    /// a partial autocorrelation of its coefficients, by the step-down
    /// recursion, at least `1 - BOUND_MARGIN` in size, or none inside the
    /// unit interval. With the transform on, [`Shape::on_bound`] reads the
    /// same partials from `x`. The predictor's filters are `1 / C(B)`, so
    /// outside the region they explode whatever the setting, and the
    /// curvature they give reads as a small standard error.
    pub(crate) fn ma_outside(&self, par: &[f64]) -> bool {
        if self.invertible {
            return false;
        }
        let theta = self.k + self.p;
        let stheta = theta + self.q + self.sp;
        [(theta, self.q), (stheta, self.sq)]
            .into_iter()
            .any(|(at, len)| {
                partials_of(&par[at..at + len], false)
                    .is_none_or(|r| r.iter().any(|r| r.abs() >= 1.0 - BOUND_MARGIN))
            })
    }
}

/// The polynomials of a set of parameters: each factor and the two
/// products, coefficients from `B^0`.
#[derive(Debug, Clone, Default)]
pub(crate) struct Polys {
    beta: Vec<f64>,
    a: Vec<f64>,
    c: Vec<f64>,
    phi: Vec<f64>,
    sphi: Vec<f64>,
    theta: Vec<f64>,
    stheta: Vec<f64>,
}

impl Polys {
    pub(crate) fn new(shape: &Shape, par: &[f64]) -> Self {
        let mut pol = Self::default();
        pol.set(shape, par);
        pol
    }

    /// The polynomials of `par` written over these, so a row reuses their
    /// vectors.
    pub(crate) fn set(&mut self, shape: &Shape, par: &[f64]) {
        let Shape { k, p, q, sp, s, .. } = *shape;
        let s = s.max(1);
        self.beta.clear();
        self.beta.extend_from_slice(&par[..k]);
        lag_poly_into(&par[k..k + p], 1, -1.0, &mut self.phi);
        lag_poly_into(&par[k + p..k + p + q], 1, 1.0, &mut self.theta);
        lag_poly_into(&par[k + p + q..k + p + q + sp], s, -1.0, &mut self.sphi);
        lag_poly_into(&par[k + p + q + sp..], s, 1.0, &mut self.stheta);
        polymul_into(&self.phi, &self.sphi, &mut self.a);
        polymul_into(&self.theta, &self.stheta, &mut self.c);
    }
}

/// The value `lag` slots back in a ring of length `L` (`1 <= lag <= L`).
#[inline]
fn back(ring: &VecDeque<f64>, lag: usize) -> f64 {
    ring[ring.len() - lag]
}

/// `sum_{i>=0} poly_i x_{t-i}` with `x_t = now` and the rest from `ring`.
fn apply(poly: &[f64], ring: &VecDeque<f64>, now: f64) -> f64 {
    let mut acc = poly[0] * now;
    for (i, c) in poly.iter().enumerate().skip(1) {
        if *c != 0.0 {
            acc += c * back(ring, i);
        }
    }
    acc
}

/// `x_t - sum_{j>=1} C_j xf_{t-j}`: one step of the recursion `x / C(B)`.
fn over_c(c: &[f64], x: f64, ring: &VecDeque<f64>) -> f64 {
    let mut acc = x;
    for (j, cj) in c.iter().enumerate().skip(1) {
        if *cj != 0.0 {
            acc -= cj * back(ring, j);
        }
    }
    acc
}

fn push(ring: &mut VecDeque<f64>, v: f64) {
    ring.pop_front();
    ring.push_back(v);
}

/// The conditional recursion's past: each signal's last `L` values,
/// oldest first, zero before the first slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Rings {
    z: VecDeque<f64>,
    e: VecDeque<f64>,
    u: VecDeque<f64>,
    v: VecDeque<f64>,
    r: VecDeque<f64>,
    g: VecDeque<f64>,
    /// Per regressor, its differenced value and its filtered one.
    xw: Vec<VecDeque<f64>>,
    xf: Vec<VecDeque<f64>>,
}

#[cfg(test)]
impl Rings {
    /// Each signal's ring, `(z, e, u, v, r, g)`, oldest first: what a test
    /// starts its own recursion from.
    pub(crate) fn history(&self) -> [Vec<f64>; 6] {
        [&self.z, &self.e, &self.u, &self.v, &self.r, &self.g].map(|r| r.iter().copied().collect())
    }
}

/// One slot through the recursion: where the slot is observed, its
/// residual (`psi` is filled beside it, in the parameters' coordinates).
pub(crate) struct Pass {
    pub e: Option<f64>,
}

impl Rings {
    pub(crate) fn new(shape: &Shape) -> Self {
        let l = shape.lags();
        let zero = || VecDeque::from(vec![0.0; l]);
        Self {
            z: zero(),
            e: zero(),
            u: zero(),
            v: zero(),
            r: zero(),
            g: zero(),
            xw: (0..shape.k).map(|_| zero()).collect(),
            xf: (0..shape.k).map(|_| zero()).collect(),
        }
    }

    /// The doubles the rings hold.
    pub(crate) fn len(shape: &Shape) -> usize {
        shape.lags() * (6 + 2 * shape.k)
    }

    pub(crate) fn shaped(&self, shape: &Shape) -> bool {
        let l = shape.lags();
        [&self.z, &self.e, &self.u, &self.v, &self.r, &self.g]
            .iter()
            .all(|r| r.len() == l)
            && self.xw.len() == shape.k
            && self.xf.len() == shape.k
            && self.xw.iter().chain(&self.xf).all(|r| r.len() == l)
    }

    /// `ẑ_t`, from the rings.
    fn z_hat(&self, pol: &Polys) -> f64 {
        let mut acc = 0.0;
        for (i, ai) in pol.a.iter().enumerate().skip(1) {
            if *ai != 0.0 {
                acc -= ai * back(&self.z, i);
            }
        }
        for (j, cj) in pol.c.iter().enumerate().skip(1) {
            if *cj != 0.0 {
                acc += cj * back(&self.e, j);
            }
        }
        acc
    }

    /// `xw_t' beta`, NaN where `xw` is not known.
    fn exog(pol: &Polys, xw: Option<&[f64]>) -> f64 {
        match xw {
            Some(x) => x.iter().zip(&pol.beta).map(|(x, b)| x * b).sum(),
            None if pol.beta.is_empty() => 0.0,
            None => f64::NAN,
        }
    }

    /// The slot's prediction `ŵ_t` (NaN where its regressors are not
    /// known).
    pub(crate) fn w_hat(&self, pol: &Polys, xw: Option<&[f64]>) -> f64 {
        Self::exog(pol, xw) + self.z_hat(pol)
    }

    /// `f_{m,t}` for each regressor, its value `0` where not known.
    fn xf_now(&self, pol: &Polys, xw: Option<&[f64]>, out: &mut Vec<f64>) {
        out.clear();
        for m in 0..self.xw.len() {
            let x = xw.map_or(0.0, |x| x[m]);
            out.push(over_c(&pol.c, apply(&pol.a, &self.xw[m], x), &self.xf[m]));
        }
    }

    /// `psi_t`, the parameters' order, from the rings and `xf_t`.
    fn psi(&self, shape: &Shape, xf: &[f64], out: &mut Vec<f64>) {
        let s = shape.s.max(1);
        out.clear();
        out.extend_from_slice(xf);
        out.extend((1..=shape.p).map(|i| back(&self.u, i)));
        out.extend((1..=shape.q).map(|j| back(&self.r, j)));
        out.extend((1..=shape.sp).map(|i| back(&self.v, s * i)));
        out.extend((1..=shape.sq).map(|j| back(&self.g, s * j)));
    }

    /// The slot's values into the rings, at `pol`: `z_t`, `e_t` and the
    /// signals they make.
    fn keep(&mut self, pol: &Polys, z: f64, e: f64, xw: Option<&[f64]>, xf: &[f64]) {
        let u = over_c(&pol.c, apply(&pol.sphi, &self.z, z), &self.u);
        let v = over_c(&pol.c, apply(&pol.phi, &self.z, z), &self.v);
        let r = over_c(&pol.c, apply(&pol.stheta, &self.e, e), &self.r);
        let g = over_c(&pol.c, apply(&pol.theta, &self.e, e), &self.g);
        push(&mut self.z, z);
        push(&mut self.e, e);
        push(&mut self.u, u);
        push(&mut self.v, v);
        push(&mut self.r, r);
        push(&mut self.g, g);
        for m in 0..self.xw.len() {
            push(&mut self.xw[m], xw.map_or(0.0, |x| x[m]));
            push(&mut self.xf[m], xf[m]);
        }
    }

    /// One slot at fixed parameters: `w` the observed differenced value
    /// (`None` where not observed), `xw` its regressors (`None` where not
    /// known). Fills `psi` where the slot is observed.
    pub(crate) fn pass(
        &mut self,
        shape: &Shape,
        pol: &Polys,
        w: Option<f64>,
        xw: Option<&[f64]>,
        xf: &mut Vec<f64>,
        psi: &mut Vec<f64>,
    ) -> Pass {
        let z_hat = self.z_hat(pol);
        let w_hat = Self::exog(pol, xw) + z_hat;
        let e = w.filter(|_| w_hat.is_finite()).map(|w| w - w_hat);
        let Some(e) = e else {
            self.keep_unobserved(pol, z_hat, xf, psi);
            return Pass { e: None };
        };
        self.xf_now(pol, xw, xf);
        self.psi(shape, xf, psi);
        self.keep(pol, z_hat + e, e, xw, xf);
        Pass { e: Some(e) }
    }

    /// A slot not observed into the rings: `z_t = ẑ_t` and `e_t = 0`. The
    /// regressors' rings hold `-dz / d beta` and `-de / d beta` (an observed
    /// slot's are `xw_t` and `f_t`), so here `-dẑ_t / d beta`, which is
    /// `f_t` at `xw_t = 0`, and 0: what the slot owes a regressor's
    /// coefficient does not depend on its regressors, known or not, so a
    /// null target and a skipped slot are the same slot (hard rule 9).
    /// `tmp` is working space.
    fn keep_unobserved(&mut self, pol: &Polys, z_hat: f64, xf: &mut Vec<f64>, tmp: &mut Vec<f64>) {
        self.xf_now(pol, None, xf);
        tmp.clear();
        tmp.extend(xf.iter().map(|f| -f));
        for f in xf.iter_mut() {
            *f = 0.0;
        }
        self.keep(pol, z_hat, 0.0, Some(tmp), xf);
    }
}

/// The buffer's entries, `k` regressors each: a slot (`w` NaN where not
/// observed, `xw` NaN where not known, `weight` at or above 0); a run of
/// `n` slots with nothing observed and no regressor known, written once as
/// `weight = -n` (a clock that skips slots costs one entry, not one a
/// slot); or a break (`weight = -∞`), where the rows on either side are not
/// adjacent and the recursion's rings start again from zero, as the
/// conditional likelihood of separate segments is the sum of theirs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Buffer {
    pub w: VecDeque<f64>,
    pub weight: VecDeque<f64>,
    pub xw: VecDeque<f64>,
}

/// A slot's `(w, weight, xw)` as [`Buffer::slot`] reads it.
type SlotOf<'a> = (Option<f64>, f64, Option<&'a [f64]>);

/// One slot of a [`Buffer`] as [`Buffer::walk`] hands it: `(w, weight,
/// xw)`, `w` `None` where not observed or of weight 0 and `xw` `None`
/// where a regressor is not known; or a break.
pub(crate) enum Ev<'a> {
    Slot(Option<f64>, f64, Option<&'a [f64]>),
    Break,
}

impl Buffer {
    /// The entries held.
    pub(crate) fn len(&self) -> usize {
        self.w.len()
    }

    /// Every slot in order, a run's one at a time, and each break.
    pub(crate) fn walk(&self, k: usize, mut f: impl FnMut(Ev<'_>)) {
        let mut x = Vec::with_capacity(k);
        let none: &[f64] = &[];
        for t in 0..self.len() {
            let wt = self.weight[t];
            if wt == f64::NEG_INFINITY {
                f(Ev::Break);
                continue;
            }
            if wt < 0.0 {
                for _ in 0..(-wt) as usize {
                    f(Ev::Slot(None, 0.0, (k == 0).then_some(none)));
                }
                continue;
            }
            if let Some((w, wt, xw)) = self.slot(t, k, &mut x) {
                f(Ev::Slot(w, wt, xw));
            }
        }
    }

    /// Entry `t` as a slot, `(w, weight, xw)`, its regressors copied into
    /// `x`; `None` for a run or a break.
    fn slot<'a>(&self, t: usize, k: usize, x: &'a mut Vec<f64>) -> Option<SlotOf<'a>> {
        let wt = self.weight[t];
        if wt < 0.0 {
            return None;
        }
        let w = self.w[t];
        x.clear();
        x.extend(self.xw.range(t * k..(t + 1) * k));
        let xw = (!x.iter().any(|v| v.is_nan())).then_some(&x[..]);
        Some(((!w.is_nan() && wt > 0.0).then_some(w), wt, xw))
    }

    fn push(&mut self, w: f64, weight: f64, xw: Option<&[f64]>, k: usize) {
        self.w.push_back(w);
        self.weight.push_back(weight);
        match xw {
            Some(x) => self.xw.extend(x.iter().copied()),
            None => self.xw.extend((0..k).map(|_| f64::NAN)),
        }
    }

    /// A slot with nothing observed and no regressor known: one more slot
    /// in the run at the end, or a new run.
    fn push_unseen(&mut self, k: usize) {
        match self.weight.back_mut() {
            Some(wt) if *wt < 0.0 && *wt != f64::NEG_INFINITY => *wt -= 1.0,
            _ => self.push(f64::NAN, -1.0, None, k),
        }
    }

    /// A break, unless the buffer is empty or ends in one already.
    fn push_break(&mut self, k: usize) {
        if !self.weight.is_empty() && !self.ends_in_break() {
            self.push(f64::NAN, f64::NEG_INFINITY, None, k);
        }
    }

    /// Whether the newest entry is a break.
    pub(crate) fn ends_in_break(&self) -> bool {
        self.weight.back() == Some(&f64::NEG_INFINITY)
    }

    /// The oldest entry out; its weight where it was an observed slot.
    fn pop_front(&mut self, k: usize) -> Option<f64> {
        let w = self.w.pop_front()?;
        let wt = self.weight.pop_front().unwrap_or(0.0);
        self.xw.drain(..k.min(self.xw.len()));
        (!w.is_nan() && wt > 0.0).then_some(wt)
    }
}

/// The buffer's conditional likelihood at `par`: its sums, and the rings
/// it leaves.
pub(crate) struct Sums {
    /// `sum w e^2`.
    pub s: f64,
    /// `sum w`, `sum w^2`, over the observed slots.
    pub w: f64,
    pub w2: f64,
    /// `sum w e psi`.
    pub g: Vec<f64>,
    /// `sum w psi psi'`, row-major.
    pub h: Vec<f64>,
    rings: Rings,
}

/// The derivatives of the conditional recursion in each parameter, carried
/// forward exactly (forward-mode): `dz` and `de` a parameter, each a ring
/// like the recursion's. From `e_t = z_t + sum_i A_i z_{t-i} - sum_j C_j
/// e_{t-j}`, with `S = sum_i (A_i dz_{t-i} + dA_i z_{t-i}) - sum_j (C_j
/// de_{t-j} + dC_j e_{t-j})`: an observed slot has `dz_t = -xw_t` for a
/// regressor's coefficient (0 otherwise) and `de_t = dz_t + S`; a slot not
/// observed has `e_t = 0`, so `de_t = 0` and `dz_t = -S`. Where no slot is
/// missing, `-de_t` is the filtered signals' `psi_t`; with missing slots it
/// also carries what a filled `z_t` owes the parameters, which the signals
/// leave out, so the start's fit reads the exact gradient of its objective.
struct Sens {
    da: Vec<Vec<f64>>,
    dc: Vec<Vec<f64>>,
    dz: Vec<VecDeque<f64>>,
    de: Vec<VecDeque<f64>>,
}

impl Sens {
    fn new(shape: &Shape, pol: &Polys) -> Self {
        let (n, l, s) = (shape.n(), shape.lags(), shape.s.max(1));
        let shifted = |poly: &[f64], by: usize, sign: f64, len: usize| {
            let mut out = vec![0.0; len];
            for (i, c) in poly.iter().enumerate() {
                if i + by < len {
                    out[i + by] = sign * c;
                }
            }
            out
        };
        let (la, lc) = (pol.a.len(), pol.c.len());
        let mut da = vec![vec![0.0; la]; n];
        let mut dc = vec![vec![0.0; lc]; n];
        let mut at = shape.k;
        for i in 1..=shape.p {
            da[at] = shifted(&pol.sphi, i, -1.0, la);
            at += 1;
        }
        for j in 1..=shape.q {
            dc[at] = shifted(&pol.stheta, j, 1.0, lc);
            at += 1;
        }
        for i in 1..=shape.sp {
            da[at] = shifted(&pol.phi, s * i, -1.0, la);
            at += 1;
        }
        for j in 1..=shape.sq {
            dc[at] = shifted(&pol.theta, s * j, 1.0, lc);
            at += 1;
        }
        let zero = || VecDeque::from(vec![0.0; l]);
        Self {
            da,
            dc,
            dz: (0..n).map(|_| zero()).collect(),
            de: (0..n).map(|_| zero()).collect(),
        }
    }

    /// One slot, read before `rings` take it: `psi` filled where it is
    /// observed.
    fn step(
        &mut self,
        k: usize,
        pol: &Polys,
        rings: &Rings,
        observed: bool,
        xw: Option<&[f64]>,
        psi: &mut Vec<f64>,
    ) {
        psi.clear();
        for m in 0..self.dz.len() {
            let mut s = 0.0;
            for (i, ai) in pol.a.iter().enumerate().skip(1) {
                s += ai * back(&self.dz[m], i) + self.da[m][i] * back(&rings.z, i);
            }
            for (j, cj) in pol.c.iter().enumerate().skip(1) {
                s -= cj * back(&self.de[m], j) + self.dc[m][j] * back(&rings.e, j);
            }
            let (dz, de) = if observed {
                let dz = match xw {
                    Some(x) if m < k => -x[m],
                    _ => 0.0,
                };
                (dz, dz + s)
            } else {
                (-s, 0.0)
            };
            if observed {
                psi.push(-de);
            }
            push(&mut self.dz[m], dz);
            push(&mut self.de[m], de);
        }
    }
}

/// The buffer's conditional likelihood's sums at `par`, with the exact
/// gradient's where `grad`, and the rings it leaves.
pub(crate) fn run(shape: &Shape, buf: &Buffer, par: &[f64], grad: bool) -> Sums {
    let n = shape.n();
    let pol = Polys::new(shape, par);
    let mut rings = Rings::new(shape);
    let mut sens = grad.then(|| Sens::new(shape, &pol));
    let (mut xf, mut psi, mut unused) = (
        Vec::with_capacity(shape.k),
        Vec::with_capacity(n),
        Vec::new(),
    );
    let mut out = Sums {
        s: 0.0,
        w: 0.0,
        w2: 0.0,
        g: vec![0.0; n],
        h: vec![0.0; n * n],
        rings: Rings::new(shape),
    };
    buf.walk(shape.k, |ev| {
        let Ev::Slot(w, wt, xw) = ev else {
            // A break: the segment after it starts from the zero
            // pre-sample, as the stream's first slot does.
            rings = Rings::new(shape);
            if grad {
                sens = Some(Sens::new(shape, &pol));
            }
            return;
        };
        if let Some(sens) = sens.as_mut() {
            let observed = w.is_some() && rings.w_hat(&pol, xw).is_finite();
            sens.step(shape.k, &pol, &rings, observed, xw, &mut psi);
        }
        let pass = rings.pass(shape, &pol, w, xw, &mut xf, &mut unused);
        let Some(e) = pass.e else { return };
        out.s += wt * e * e;
        out.w += wt;
        out.w2 += wt * wt;
        if grad {
            for i in 0..n {
                out.g[i] += wt * e * psi[i];
                for j in 0..n {
                    out.h[i * n + j] += wt * psi[i] * psi[j];
                }
            }
        }
    });
    out.rings = rings;
    out
}

/// `J' M J` for a row-major `n x n` `M` and `J`.
fn congruent(m: &[f64], j: &[f64], n: usize) -> Vec<f64> {
    let mut mj = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            mj[a * n + b] = (0..n).map(|c| m[a * n + c] * j[c * n + b]).sum();
        }
    }
    let mut out = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            out[a * n + b] = (0..n).map(|c| j[c * n + a] * mj[c * n + b]).sum();
        }
    }
    out
}

/// `J' v`.
fn transposed(j: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    transposed_into(j, v, n, &mut out);
    out
}

/// [`transposed`] written over `out`.
fn transposed_into(j: &[f64], v: &[f64], n: usize, out: &mut Vec<f64>) {
    out.clear();
    out.extend((0..n).map(|a| (0..n).map(|c| j[c * n + a] * v[c]).sum::<f64>()));
}

/// The concentrated conditional log-likelihood at the unconstrained `x`,
/// its gradient and Gauss-Newton matrix in `x`. A regressor in `dead` has
/// no observed value other than 0 in the buffer, so its column of the
/// information is 0 and its gradient is 0 at any `x`: its diagonal is set
/// to 1, so a Newton step leaves its coefficient where the start put it,
/// at 0, and solves for the others.
fn objective(shape: &Shape, buf: &Buffer, x: &[f64], grad: bool, dead: &[bool]) -> Eval {
    let n = shape.n();
    let (par, jac) = shape.params(x);
    let sums = run(shape, buf, &par, grad);
    if !(sums.s.is_finite() && sums.s > 0.0 && sums.w > 0.0) {
        return Eval::bad(n);
    }
    let sigma2 = sums.s / sums.w;
    // The `libm` crate's `ln`, the same bits on every platform: the
    // optimizer's line search compares `f` at its rounding, so a platform's
    // last bit could choose its path (as `garch`'s start found).
    let f = -0.5 * sums.w * libm::log(sigma2);
    if !grad {
        return Eval {
            f,
            g: vec![0.0; n],
            h: vec![0.0; n * n],
        };
    }
    let g: Vec<f64> = sums.g.iter().map(|v| v / sigma2).collect();
    let h: Vec<f64> = sums.h.iter().map(|v| v / sigma2).collect();
    let (g, mut h) = (transposed(&jac, &g, n), congruent(&h, &jac, n));
    for (m, _) in dead.iter().enumerate().filter(|(_, d)| **d) {
        h[m * n + m] = 1.0;
    }
    if !g.iter().chain(&h).all(|v| v.is_finite()) {
        return Eval::bad(n);
    }
    Eval { f, g, h }
}

/// The start the gate accepted: the parameters, `sigma2`, and what the
/// replay built: `sum w` and `sum w^2`, `R` in the parameters' own
/// coordinates, each regressor's weighted mean and mean square, and the rings.
pub(crate) struct Accepted {
    pub par: Vec<f64>,
    pub sigma2: f64,
    pub v: f64,
    pub w2: f64,
    pub rp: Vec<f64>,
    pub moments: Vec<f64>,
    pub rings: Rings,
}

/// Over the buffer's observed slots with known regressors: each
/// regressor's standard deviation, its root mean square, whether every one
/// of its values is 0 (a regressor that differences to 0, such as a
/// constant under `d >= 1` or a seasonal dummy of the season under `D >=
/// 1`), the standard deviation of the observed `w`, and each regressor's
/// weighted mean and mean square, in pairs (a decayed run carries them on).
///
/// `m2 / W - (m1 / W)^2` of a constant is the rounding of its two sums, above
/// 0 for most constants (6.7e-9 as a deviation, for 0.1 over 100 rows), so a
/// constant is known by its squares about its mean ([`is_constant`]): its
/// deviation is then 0, and its mean and mean square are `c` and `c^2`, which
/// a decayed run's steps leave where they are for as long as the regressor
/// stays at `c`.
type Spreads = (Vec<f64>, Vec<f64>, Vec<bool>, f64, Vec<f64>);

/// Whether a regressor of weighted squares `m2 = sum w x^2`, `about = sum w
/// (x - mean)^2` of them about its mean, is one constant: where they are at
/// most `2^-53` of `m2`, which rounds away beside it. The information's sums
/// are squares too, so beside a constant such a regressor is a second one. A
/// trend's step under `d = 1` is one while the trend's values are under
/// about 1e8 of its steps; past that their rounding is a spread, and the
/// step is read as any regressor is.
fn is_constant(about: f64, m2: f64) -> bool {
    about <= 0.5 * f64::EPSILON * m2
}

/// What a one-step prediction reads of the level, `|A(1) / C(1)|`: the share
/// of a shift of every past value alike that the filter `A(B) / C(B)` leaves
/// in the prediction's error.
fn level_gain(shape: &Shape, par: &[f64]) -> f64 {
    let sums = |at: usize, len: usize| par[at..at + len].iter().sum::<f64>();
    let theta = shape.k + shape.p;
    let phi_s = theta + shape.q;
    let theta_s = phi_s + shape.sp;
    let a = (1.0 - sums(shape.k, shape.p)) * (1.0 - sums(phi_s, shape.sp));
    let c = (1.0 + sums(theta, shape.q)) * (1.0 + sums(theta_s, shape.sq));
    (a / c).abs()
}

/// The level's standard error as a one-step prediction reads it, in
/// innovations: `gain` ([`level_gain`]) of `lambda`, the level's own, at most
/// the `1 / sqrt(kish)` it cannot pass at the fit ("What a regressor is held
/// for" in the module docs). Infinite where the reading is not finite.
fn level_se(gain: f64, lambda: f64, kish: f64) -> f64 {
    let read = gain * lambda;
    if gain >= 0.0 && lambda >= 0.0 && kish > 0.0 && kish.is_finite() && read.is_finite() {
        read.min((1.0 / kish).sqrt())
    } else {
        f64::INFINITY
    }
}

/// The standard error a regressor's coefficient is held at, in innovations
/// ("What a regressor is held for" in the module docs): `v` the variance of
/// the error of a move of the regressor by its root mean square, `a` the
/// part of its deviation along the level's error, `lambda` the level's
/// standard error, `own` the variance the regressor would leave alone.
/// Infinite where an input is negative, invalid, or overflows: `max` and
/// `min` drop a NaN and would otherwise clamp negative or overflowing terms.
fn regressor_se(v: f64, a: f64, lambda: f64, own: f64, kish: f64) -> f64 {
    if !(v >= 0.0
        && a >= 0.0
        && lambda >= 0.0
        && own >= 0.0
        && kish > 0.0
        && v.is_finite()
        && (a * a).is_finite()
        && lambda.is_finite()
        && own.is_finite()
        && kish.is_finite())
    {
        return f64::INFINITY;
    }
    let past_the_level = (a - lambda).max(0.0);
    let y = (v - a * a).max(0.0) + past_the_level * past_the_level;
    ((y - own).max(0.0) + own.min(1.0 / kish)).sqrt()
}

/// The part of a regressor's error along the level's, `rms |cov| / lambda`,
/// `cov` its coefficient's covariance with the level: 0 with no level, where
/// every regressor's mean is 0.
fn along_level(rms: f64, cov: f64, lambda: f64) -> f64 {
    if lambda == 0.0 {
        0.0
    } else {
        rms * cov.abs() / lambda
    }
}

fn spreads(shape: &Shape, buf: &Buffer) -> Spreads {
    let k = shape.k;
    let (mut sw, mut m1, mut m2) = (0.0, vec![0.0; k + 1], vec![0.0; k + 1]);
    let mut dead = vec![true; k];
    buf.walk(k, |ev| {
        let Ev::Slot(Some(w), wt, Some(xw)) = ev else {
            return;
        };
        sw += wt;
        for (i, v) in xw.iter().chain(std::iter::once(&w)).enumerate() {
            m1[i] += wt * v;
            m2[i] += wt * v * v;
        }
        for (d, v) in dead.iter_mut().zip(xw) {
            *d &= *v == 0.0;
        }
    });
    let mut sd: Vec<f64> = (0..=k)
        .map(|i| {
            if sw > 0.0 {
                let m = m1[i] / sw;
                (m2[i] / sw - m * m).max(0.0).sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let mut rms: Vec<f64> = (0..k)
        .map(|i| if sw > 0.0 { (m2[i] / sw).sqrt() } else { 0.0 })
        .collect();
    let mut moments: Vec<f64> = (0..k)
        .flat_map(|i| {
            if sw > 0.0 {
                [m1[i] / sw, m2[i] / sw]
            } else {
                [0.0, 0.0]
            }
        })
        .collect();
    if sw > 0.0 {
        // `sum w (x - mean)` and its squares: the first is what rounding
        // left of the mean, which it puts right (a constant's to the bit).
        let (mut left, mut about) = (vec![0.0; k], vec![0.0; k]);
        buf.walk(k, |ev| {
            let Ev::Slot(Some(_), wt, Some(xw)) = ev else {
                return;
            };
            for (i, v) in xw.iter().enumerate() {
                let d = v - moments[2 * i];
                left[i] += wt * d;
                about[i] += wt * d * d;
            }
        });
        for i in (0..k).filter(|&i| is_constant(about[i], m2[i])) {
            let c = moments[2 * i] + left[i] / sw;
            sd[i] = 0.0;
            rms[i] = c.abs();
            (moments[2 * i], moments[2 * i + 1]) = (c, c * c);
        }
    }
    (sd[..k].to_vec(), rms, dead, sd[k], moments)
}

/// The regressors' coefficients by weighted least squares of `w` on `xw`:
/// the grid's start for them (0 for a regressor in `dead`, and for all
/// where the normal equations are singular).
fn ols(shape: &Shape, buf: &Buffer, dead: &[bool]) -> Vec<f64> {
    let k = shape.k;
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    buf.walk(k, |ev| {
        let Ev::Slot(Some(w), wt, Some(xw)) = ev else {
            return;
        };
        for i in 0..k {
            b[i] += wt * xw[i] * w;
            for j in 0..k {
                a[i * k + j] += wt * xw[i] * xw[j];
            }
        }
    });
    for (m, _) in dead.iter().enumerate().filter(|(_, d)| **d) {
        a[m * k + m] = 1.0;
    }
    lu_solve(&a, k, &b).unwrap_or_else(|| vec![0.0; k])
}

/// The grid of unconstrained starts: each polynomial coefficient at `-g`,
/// 0 and `g` (every combination up to four of them, else 0 and each one
/// alone at `±g`), the regressors' at their least squares.
fn grid(shape: &Shape, beta: &[f64]) -> Vec<Vec<f64>> {
    const G: f64 = 0.55;
    let m = shape.n() - shape.k;
    let mut out = Vec::new();
    let with = |arma: Vec<f64>| {
        let mut x = beta.to_vec();
        x.extend(arma);
        x
    };
    if m <= 4 {
        let total = 3usize.pow(m as u32);
        for code in 0..total {
            let mut c = code;
            let arma: Vec<f64> = (0..m)
                .map(|_| {
                    let v = [0.0, -G, G][c % 3];
                    c /= 3;
                    v
                })
                .collect();
            out.push(with(arma));
        }
    } else {
        out.push(with(vec![0.0; m]));
        for i in 0..m {
            for v in [-G, G] {
                let mut arma = vec![0.0; m];
                arma[i] = v;
                out.push(with(arma));
            }
        }
    }
    out
}

/// Whether parameter `i` is the one coefficient of a polynomial (`p`, `q`,
/// `P` or `Q` of 1), and whether that polynomial's transform is on; `None`
/// for a regressor's coefficient or a polynomial of more.
fn one_coefficient_factor(shape: &Shape, i: usize) -> Option<bool> {
    let mut at = shape.k;
    for (len, on) in [
        (shape.p, shape.stationary),
        (shape.q, shape.invertible),
        (shape.sp, shape.stationary),
        (shape.sq, shape.invertible),
    ] {
        if (at..at + len).contains(&i) {
            return (len == 1).then_some(on);
        }
        at += len;
    }
    None
}

/// The level a factor pair's likelihood-ratio test holds over all the
/// start's tries: a start opens once, so the level is spent over its tries
/// ([`crate::special::spent_level`]), as `garch`'s start spends its own.
pub(crate) const PAIR_LEVEL: f64 = 1e-3;

/// The likelihood-ratio cut a factor pair must pass to be kept at the
/// `j`-th try of the start (from 1): χ² of two restrictions at `0.001 / (j
/// (j + 1))`, `−2 ln` of it: 15.2 at the first try, 23.2 at the tenth.
pub(crate) fn pair_lr_cut(j: u32) -> f64 {
    crate::special::chi2_isf(crate::special::spent_level(PAIR_LEVEL, j), 2.0)
}

/// The concentrated log-likelihood the best fit of `shape` reaches on
/// `buf`, from its own grid: what a pair's likelihood-ratio test compares
/// with. `None` where no fit is found.
fn best_loglik(
    shape: &Shape,
    buf: &Buffer,
    units: &[f64],
    beta: &[f64],
    dead: &[bool],
) -> Option<f64> {
    if shape.n() == 0 {
        let f = objective(shape, buf, &[], false, dead).f;
        return f.is_finite().then_some(f);
    }
    let obj = |x: &[f64], g: bool| objective(shape, buf, x, g, dead);
    let id = |x: &[f64]| x.to_vec();
    maximize(&obj, &id, &grid(shape, beta), units, None).map(|f| f.f)
}

/// The start's fit of `buf` and its gate: `Ok` with the accepted start, or
/// `Err` with the condition it failed. `bound` is the largest standard
/// error accepted: an ARMA coefficient's as it is, a regressor's and the
/// level's as "What a regressor is held for" in the module docs says. A
/// regressor whose every observed value is 0 has its
/// coefficient held at 0 and is not checked: it carries no information.
/// `j` is the try's place among the start's tries, from 1, which sets the
/// share of the level its pair test is read at ([`pair_lr_cut`]).
pub(crate) fn fit(shape: &Shape, buf: &Buffer, bound: f64, j: u32) -> Result<Accepted, SarimaWait> {
    let n = shape.n();
    let (sd_x, rms_x, dead, sd_w, moments) = spreads(shape, buf);
    let beta = ols(shape, buf, &dead);
    let mut units = vec![1.0; n];
    for m in 0..shape.k {
        if sd_x[m] > 0.0 && sd_w > 0.0 {
            units[m] = sd_w / sd_x[m];
        }
    }
    let obj = |x: &[f64], g: bool| objective(shape, buf, x, g, &dead);
    let id = |x: &[f64]| x.to_vec();
    let found =
        maximize(&obj, &id, &grid(shape, &beta), &units, None).ok_or(SarimaWait::NotConverged)?;
    let x = found.theta;
    let (par, _) = shape.params(&x);
    let sums = run(shape, buf, &par, true);
    let kish = sums.w * sums.w / sums.w2;
    let scale = kish / sums.w;
    // A fit drifting to a bound has no optimum inside the region to
    // converge to: the bound is the reason it names. A moving-average
    // factor no transform holds is read from its coefficients: a fit
    // outside the invertible region explodes the filters `1 / C(B)` the
    // prediction runs, whatever the setting (PLAN 785).
    if shape.on_bound(&x) || shape.ma_outside(&par) {
        return Err(SarimaWait::OnBound);
    }
    let sound = found.decrement * scale <= SOUND_DECREMENT;
    if !sound {
        return Err(SarimaWait::NotConverged);
    }
    let sigma2 = sums.s / sums.w;
    // The information per unit weight in the parameters, `sum w psi psi' /
    // W / sigma2`; a parameter's variance at Kish's count of rows is its
    // inverse's diagonal over that count. A dead regressor's row and column
    // are 0: its diagonal set to 1 keeps the others' block exact.
    let mut info: Vec<f64> = sums.h.iter().map(|v| v / sums.w / sigma2).collect();
    for (m, _) in dead.iter().enumerate().filter(|(_, d)| **d) {
        info[m * n + m] = 1.0;
    }
    // Only the coefficients the prediction reads are gated: `sigma2` is
    // concentrated out of the fit and enters neither the prediction nor
    // the step, so its own standard error is no condition on them (its
    // relative one, `sqrt((kurt - 1) / n)`, held every start to Kish's count
    // past `100 (kurt - 1)`, 200 rows at Gaussian tails, and never passed
    // on a buffer with one wild value).
    if !(sigma2.is_finite() && sigma2 > 0.0 && cholesky_into(&info, n, &mut Vec::new())) {
        return Err(SarimaWait::NotIdentified);
    }
    let mut se_ok = true;
    let mut near_bound = false;
    // The regressors' means, `C m` and the level's standard error `sqrt(m' C
    // m)`, in the target's units.
    let sigma = sigma2.sqrt();
    let mut mean = vec![0.0; n];
    for (i, m) in mean[..shape.k].iter_mut().enumerate() {
        *m = moments[2 * i];
    }
    let with_level: Vec<f64> = lu_solve(&info, n, &mean).map_or_else(
        || vec![f64::INFINITY; n],
        |c| c.iter().map(|v| v / kish).collect(),
    );
    let level = with_level
        .iter()
        .zip(&mean)
        .map(|(c, m)| c * m)
        .sum::<f64>()
        .sqrt();
    for i in 0..n {
        if i < shape.k && dead[i] {
            continue;
        }
        let mut e = vec![0.0; n];
        e[i] = 1.0;
        let col = lu_solve(&info, n, &e);
        let var = col.map_or(f64::INFINITY, |c| c[i] / kish);
        let se = if i < shape.k {
            let size = rms_x[i] / sigma;
            let along = along_level(size, with_level[i], level);
            let own = size * size / (kish * info[i * n + i]);
            regressor_se(size * size * var, along, level / sigma, own, kish)
        } else {
            var.sqrt()
        };
        if !(se.is_finite() && se <= bound) {
            se_ok = false;
        }
        // A factor of one coefficient whose transform is on: the standard
        // error is the curvature at the fit, which is a valid measure of
        // its uncertainty only where the interval it gives stays inside the
        // region; near the unit circle the curvature understates it (for an
        // MA(1), `var(theta) = (1 - theta²)/n` falls under any bound as
        // `|theta|` nears 1). Where `|par| + 2 se` reaches 1 the start is
        // withheld as on the bound, since its interval reaches it: a series
        // with a level and no mean term reads so (an autoregression near 1,
        // a unit root), and its remedy is the bound's: difference it, or
        // give it a constant feature.
        if let Some(on) = one_coefficient_factor(shape, i)
            && on
            && par[i].abs() + 2.0 * var.sqrt() >= 1.0
        {
            near_bound = true;
        }
    }
    if shape.k > 0 {
        let se = level_se(level_gain(shape, &par), level / sigma, kish);
        if !(se.is_finite() && se <= bound) {
            se_ok = false;
        }
    }
    if !se_ok {
        return Err(SarimaWait::NotIdentified);
    }
    if near_bound {
        return Err(SarimaWait::OnBound);
    }
    // A factor pair the rows do not support: non-identification by
    // cancellation is a ridge, and the curvature at a point of it is not
    // small everywhere (for ARMA(1,1), `var(phi)` falls under any bound as
    // `|phi|` nears 1), so the standard errors pass where the fit lands
    // near the unit circle. Whether the rows support the pair is the
    // comparison of the two models: the likelihood-ratio statistic of the
    // fitted orders against the pair removed, at Kish's count of rows.
    let pairs = [
        (shape.p > 0 && shape.q > 0).then_some(Shape {
            p: shape.p.saturating_sub(1),
            q: shape.q.saturating_sub(1),
            ..*shape
        }),
        (shape.sp > 0 && shape.sq > 0).then_some(Shape {
            sp: shape.sp.saturating_sub(1),
            sq: shape.sq.saturating_sub(1),
            ..*shape
        }),
    ];
    for reduced in pairs.into_iter().flatten() {
        let mut units_r = units[..shape.k].to_vec();
        units_r.resize(reduced.n(), 1.0);
        let lr = best_loglik(&reduced, buf, &units_r, &beta, &dead)
            .map_or(f64::INFINITY, |f0| 2.0 * (found.f - f0) * scale);
        if lr.is_nan() || lr < pair_lr_cut(j) {
            return Err(SarimaWait::NotIdentified);
        }
    }
    // `R` in the parameters' own coordinates, which both undecayed and
    // decayed runs step in (no Jacobian).
    let mut rp: Vec<f64> = sums.h.iter().map(|v| v / sums.w).collect();
    for (m, _) in dead.iter().enumerate().filter(|(_, d)| **d) {
        rp[m * n + m] = 1.0;
    }
    Ok(Accepted {
        par,
        sigma2,
        v: sums.w,
        w2: sums.w2,
        rp,
        moments,
        rings: sums.rings,
    })
}

/// Working scratch for [`rescale_ma_block`] (`q >= 2`), kept inside [`Work`]
/// so steady-state slots perform zero heap allocations at any MA/SMA order.
#[derive(Debug, Default)]
pub(super) struct MaWork {
    w_old: Vec<f64>,
    w_new: Vec<f64>,
    polys: Vec<f64>,
    rs: Vec<f64>,
    t: Vec<f64>,
    tmp: Vec<f64>,
}

/// Lower-triangular Levinson–Szegő whitening factor `W` (`q × q`, row-major)
/// of the MA(`q`) filter `1 / (1 + theta_1 B + ... + theta_q B^q)`: satisfies
/// `W Gamma_q(theta) W^T = I_q` identically where `Gamma_q(theta)` is the exact
/// Toeplitz autocovariance matrix of `1 / theta(B)`. Returns `false` if any
/// partial autocorrelation reaches `1.0` in magnitude or is non-finite.
pub(super) fn levinson_whitener_into(
    theta: &[f64],
    a: &mut Vec<f64>,
    next: &mut Vec<f64>,
    polys: &mut Vec<f64>,
    rs: &mut Vec<f64>,
    w_out: &mut Vec<f64>,
) -> bool {
    let q = theta.len();
    w_out.clear();
    if q == 0 {
        return true;
    }
    w_out.resize(q * q, 0.0);
    if q == 1 {
        let d = 1.0 - theta[0] * theta[0];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        w_out[0] = d.sqrt();
        return true;
    }
    // Run Schur–Cohn step-down once, saving order-m polynomials `a^(m)` (for
    // `1 <= m < q`) and partial autocorrelations `r_1..=r_q`.
    a.clear();
    a.extend(theta.iter().map(|v| -*v));
    polys.clear();
    polys.resize(q * q, 0.0);
    rs.clear();
    rs.resize(q + 1, 0.0);
    for m in (1..=q).rev() {
        let r = a[m - 1];
        let d = 1.0 - r * r;
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        rs[m] = r;
        if m < q {
            polys[m * q..m * q + m].copy_from_slice(&a[..m]);
        }
        if m > 1 {
            next.clear();
            next.extend((0..m - 1).map(|k| (a[k] + r * a[m - 2 - k]) / d));
            std::mem::swap(a, next);
        }
    }
    for m in 0..q {
        let mut inv_vm = 1.0;
        for &rj in &rs[m + 1..=q] {
            inv_vm *= 1.0 - rj * rj;
        }
        if !inv_vm.is_finite() || inv_vm <= 0.0 {
            return false;
        }
        let scale = inv_vm.sqrt();
        w_out[m * q + m] = scale;
        if m > 0 {
            for k in 1..=m {
                w_out[m * q + (m - k)] = -polys[m * q + (k - 1)] * scale;
            }
        }
    }
    true
}

/// Apply the exact Levinson–Szegő Fisher-metric congruence `R <- T R T^T` on a
/// single MA or SMA block `[off..off + q]` when its coefficients move from
/// `old_c` to `new_c`, where `T = W(new_c)^{-1} W(old_c)` (`q × q` lower
/// triangular). Preserves symmetry, positive-definiteness, and exact group
/// composition `T(c2 <- c1) T(c1 <- c0) = T(c2 <- c0)` (zero drift under
/// oscillations), while preventing stale high-curvature early MA starts near
/// the unit circle from over-damping undecayed parameter-coordinate RPEM.
#[allow(clippy::too_many_arguments)]
pub(super) fn rescale_ma_block(
    rm: &mut [f64],
    n: usize,
    off: usize,
    old_c: &[f64],
    new_c: &[f64],
    pa: &mut Vec<f64>,
    pb: &mut Vec<f64>,
    ma: &mut MaWork,
) {
    let q = old_c.len();
    if q == 0 {
        return;
    }
    if q == 1 {
        let d_old = 1.0 - old_c[0] * old_c[0];
        let d_new = 1.0 - new_c[0] * new_c[0];
        if !(d_old > 0.0 && d_new > 0.0 && d_old.is_finite() && d_new.is_finite()) {
            return;
        }
        let s = (d_old / d_new).sqrt();
        if !s.is_finite() || s == 1.0 {
            return;
        }
        for i in 0..n {
            rm[i * n + off] *= s;
        }
        for j in 0..n {
            rm[off * n + j] *= s;
        }
        return;
    }
    if !levinson_whitener_into(old_c, pa, pb, &mut ma.polys, &mut ma.rs, &mut ma.w_old)
        || !levinson_whitener_into(new_c, pa, pb, &mut ma.polys, &mut ma.rs, &mut ma.w_new)
    {
        return;
    }
    // Solve lower-triangular `W_new * T = W_old` for `T` (`q × q`, lower triangular).
    ma.t.clear();
    ma.t.resize(q * q, 0.0);
    for col in 0..q {
        for row in col..q {
            let mut sum = ma.w_old[row * q + col];
            for k in col..row {
                sum -= ma.w_new[row * q + k] * ma.t[k * q + col];
            }
            ma.t[row * q + col] = sum / ma.w_new[row * q + row];
        }
    }
    if !ma.t.iter().all(|v| v.is_finite()) {
        return;
    }
    // Left-multiply rows `[off..off+q]` of `rm` by `T`: `tmp = T * rm[off..off+q, :]`.
    ma.tmp.clear();
    ma.tmp.resize(q * n, 0.0);
    for r in 0..q {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..=r {
                s += ma.t[r * q + k] * rm[(off + k) * n + j];
            }
            ma.tmp[r * n + j] = s;
        }
    }
    for r in 0..q {
        rm[(off + r) * n..(off + r + 1) * n].copy_from_slice(&ma.tmp[r * n..(r + 1) * n]);
    }
    // Right-multiply cols `[off..off+q]` of `rm` by `T^T`.
    for i in 0..n {
        for c in 0..q {
            let mut s = 0.0;
            for k in 0..=c {
                s += rm[i * n + (off + k)] * ma.t[c * q + k];
            }
            ma.tmp[i * q + c] = s;
        }
    }
    for i in 0..n {
        for c in 0..q {
            rm[i * n + (off + c)] = ma.tmp[i * q + c];
        }
    }
    // Keep exact symmetry on the modified block & cross-rows/cols.
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (rm[i * n + j] + rm[j * n + i]);
            rm[i * n + j] = v;
            rm[j * n + i] = v;
        }
    }
}

/// A started target's working space for a slot, shared by every target of
/// a model: the polynomials, the signals, the step's right-hand side and its
/// Cholesky factor, the candidate step, the step-down's stages, the inverse
/// of the factor, the regressors held and MA congruence scratch, each written
/// over on every slot, so a row allocates nothing. Not state, so a clone
/// starts empty and two are always equal.
#[derive(Debug, Default)]
pub(crate) struct Work {
    pol: Polys,
    xf: Vec<f64>,
    psi: Vec<f64>,
    step: Vec<f64>,
    l: Vec<f64>,
    cand: Vec<f64>,
    pa: Vec<f64>,
    pb: Vec<f64>,
    zi: Vec<f64>,
    held: Vec<bool>,
    ma: MaWork,
    /// The pair test's cut at the first try ([`pair_lr_cut`]), 0 until
    /// first read.
    pair_cut: f64,
}

impl Clone for Work {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for Work {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A started target's estimator: the parameters, `sigma2`, the weight `V`,
/// `R` (row-major) and the rings. Both undecayed and decayed runs step in
/// the parameters' own coordinates (`x` the parameters, `R` the running mean
/// of `psi psi'`); under a decay (`v2` set) the run also holds what its
/// running gate reads: `v2`, the decayed `sum w^2`, and each regressor's
/// decayed mean and mean square, in pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Run {
    pub x: Vec<f64>,
    pub sigma2: f64,
    pub v: f64,
    pub rm: Vec<f64>,
    pub rings: Rings,
    /// Under a decay, `V2 = sum w^2` decayed as `V` is, at the square of
    /// each factor: Kish's count of the run is `V^2 / V2`. `None` without
    /// a decay, and not written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2: Option<f64>,
    /// Under a decay, each regressor's decayed mean and mean square over
    /// the learned rows, `(m_1, s_1, m_2, s_2, ...)`; empty without one,
    /// and not written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub xm: Vec<f64>,
}

impl Run {
    /// The run of an accepted start whose buffer's weights carry the
    /// forward scale `forward` (1 without a decay). Both undecayed and
    /// decayed runs step in the parameters' own coordinates: `x` the
    /// parameters, `R` the replay's `sum w psi psi' / W` with no Jacobian.
    pub(crate) fn of(a: Accepted, forward: f64, decays: bool) -> Self {
        if !decays {
            return Self {
                x: a.par,
                sigma2: a.sigma2,
                v: a.v,
                rm: a.rp,
                rings: a.rings,
                v2: None,
                xm: Vec::new(),
            };
        }
        Self {
            x: a.par,
            sigma2: a.sigma2,
            v: a.v / forward,
            rm: a.rp,
            rings: a.rings,
            v2: Some(a.w2 / (forward * forward)),
            xm: a.moments,
        }
    }

    /// Whether the run steps under a decay.
    pub(crate) fn decayed(&self) -> bool {
        self.v2.is_some()
    }

    /// Convert an undecayed run saved before schema 76 from unconstrained
    /// transform coordinates `(u, R_u)` into parameter coordinates
    /// `(par, R_p)` via `par = shape.params(u).0` and
    /// `R_p = sym(J^{-T} R_u J^{-1})`. Returns `false` if any input or
    /// output is non-finite, any transformed factor rounds onto or outside
    /// the unit circle (`largest_partial >= 1.0`), `J` is singular, or any
    /// diagonal entry of `R_p` is negative.
    pub(crate) fn pull_back_unconstrained(&mut self, shape: &Shape) -> bool {
        let n = shape.n();
        if self.x.len() != n
            || self.rm.len() != n * n
            || !self.x.iter().all(|v| v.is_finite())
            || !self.rm.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let (par, jac) = shape.params(&self.x);
        if !par.iter().all(|v| v.is_finite()) || !jac.iter().all(|v| v.is_finite()) {
            return false;
        }
        let (mut pa, mut pb) = (Vec::new(), Vec::new());
        for (c, ma, enforced) in shape.factors(&par) {
            if enforced && !c.is_empty() {
                let lp = super::poly::largest_partial(c, ma, &mut pa, &mut pb);
                if !lp.is_finite() || lp >= 1.0 {
                    return false;
                }
            }
        }
        // Solve J^T M = R_u column-by-column, then J^T X = M^T column-by-column
        // (giving X = J^{-T} R_u^T J^{-1}), and symmetrize R_p = 0.5 * (X + X^T).
        let mut jt = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                jt[i * n + j] = jac[j * n + i];
            }
        }
        let mut m = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        for col in 0..n {
            for i in 0..n {
                rhs[i] = self.rm[i * n + col];
            }
            let Some(sol) = lu_solve(&jt, n, &rhs) else {
                return false;
            };
            for i in 0..n {
                m[i * n + col] = sol[i];
            }
        }
        let mut x = vec![0.0; n * n];
        for col in 0..n {
            for i in 0..n {
                rhs[i] = m[col * n + i];
            }
            let Some(sol) = lu_solve(&jt, n, &rhs) else {
                return false;
            };
            for i in 0..n {
                x[i * n + col] = sol[i];
            }
        }
        let mut r_par = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = 0.5 * (x[i * n + j] + x[j * n + i]);
                r_par[i * n + j] = v;
                r_par[j * n + i] = v;
            }
        }
        if !r_par.iter().all(|v| v.is_finite()) || (0..n).any(|i| r_par[i * n + i] < 0.0) {
            return false;
        }
        self.x = par;
        self.rm = r_par;
        true
    }

    /// The doubles a run holds without a decay.
    pub(crate) fn len(shape: &Shape) -> usize {
        let n = shape.n();
        n + 2 + n * n + Rings::len(shape)
    }

    pub(crate) fn shaped(&self, shape: &Shape) -> bool {
        let n = shape.n();
        let xm = if self.decayed() { 2 * shape.k } else { 0 };
        self.x.len() == n
            && self.rm.len() == n * n
            && self.rings.shaped(shape)
            && self.xm.len() == xm
    }

    /// The run's decay by the row's factor `f`: `V` by `f`, `V2` by `f^2`.
    pub(crate) fn decay(&mut self, f: f64) {
        self.v *= f;
        if let Some(v2) = self.v2.as_mut() {
            *v2 *= f * f;
        }
    }

    /// One slot: the prediction `ŵ_t`, and where `w` is observed with a
    /// weight above 0, Ljung and Söderström's RPEM step in the parameters'
    /// own coordinates, projected into the region ([`Shape::inside`]), with
    /// the residual kept at the new parameters. With `a = w / V'`,
    /// `R' = R + a (psi psi' - R)` and the candidate `par + a R'^{-1} psi e`,
    /// taken only where it is finite and inside the region; `sigma2` (and
    /// under a decay `V2` and the regressors' moments) step either way. A
    /// regressor whose `psi` is 0 and whose row of `R` is 0 off the diagonal
    /// (one that differences to 0 since the start) keeps its diagonal.
    /// `xw` is what the prediction reads; `kept`, what the rings keep: the
    /// same on a learned row, `None` on a row of weight 0, which keeps
    /// nothing of its own. `work` is the slot's working space.
    pub(crate) fn slot(
        &mut self,
        shape: &Shape,
        w: Option<f64>,
        weight: f64,
        xw: Option<&[f64]>,
        kept: Option<&[f64]>,
        work: &mut Work,
    ) -> f64 {
        let n = shape.n();
        let Work {
            pol,
            xf,
            psi,
            step,
            l,
            cand,
            pa,
            pb,
            held,
            ma,
            ..
        } = work;
        pol.set(shape, &self.x);
        let w_hat = self.rings.w_hat(pol, xw);
        let learn = w.filter(|_| weight > 0.0 && w_hat.is_finite());
        let Some(w) = learn else {
            self.rings.pass(shape, pol, None, kept, xf, psi);
            return w_hat;
        };
        let e = w - w_hat;
        self.rings.xf_now(pol, xw, xf);
        self.rings.psi(shape, xf, psi);
        held.clear();
        held.extend(
            (0..shape.k)
                .map(|m| psi[m] == 0.0 && (0..n).all(|j| j == m || self.rm[m * n + j] == 0.0)),
        );
        let decayed = self.decayed();
        self.v += weight;
        if let Some(v2) = self.v2.as_mut() {
            *v2 += weight * weight;
        }
        let a = weight / self.v;
        for i in 0..n {
            for j in 0..n {
                if i == j && i < shape.k && held[i] {
                    continue;
                }
                let m = &mut self.rm[i * n + j];
                *m += a * (psi[i] * psi[j] - *m);
            }
        }
        if decayed && let Some(x) = xw {
            for (m, v) in x.iter().enumerate() {
                let (mean, sq) = (2 * m, 2 * m + 1);
                self.xm[mean] += a * (v - self.xm[mean]);
                self.xm[sq] += a * (v * v - self.xm[sq]);
            }
        }
        step.clear();
        step.extend(psi.iter().map(|v| v * e));
        let mut moved = false;
        if chol_solve_in(&self.rm, n, step, l) {
            cand.clear();
            cand.extend(self.x.iter().zip(step.iter()).map(|(x, d)| x + a * d));
            // Ljung and Söderström's projection into the region: a step that
            // leaves it is not taken. The test-only `UNPROJECTED` override is
            // gated strictly on undecayed runs.
            let take = cand.iter().all(|v| v.is_finite())
                && ((!decayed && !projected()) || shape.inside(cand, pa, pb));
            if take {
                if !decayed {
                    let q_off = shape.k + shape.p;
                    if shape.q > 0 {
                        rescale_ma_block(
                            &mut self.rm,
                            n,
                            q_off,
                            &self.x[q_off..q_off + shape.q],
                            &cand[q_off..q_off + shape.q],
                            pa,
                            pb,
                            ma,
                        );
                    }
                    let sq_off = q_off + shape.q + shape.sp;
                    if shape.sq > 0 {
                        rescale_ma_block(
                            &mut self.rm,
                            n,
                            sq_off,
                            &self.x[sq_off..sq_off + shape.sq],
                            &cand[sq_off..sq_off + shape.sq],
                            pa,
                            pb,
                            ma,
                        );
                    }
                }
                self.x.copy_from_slice(cand);
                moved = true;
            }
        }
        self.sigma2 += a * (e * e - self.sigma2);
        // The residual kept is the a-posteriori one, at the new parameters.
        if moved {
            pol.set(shape, &self.x);
        }
        let z_hat = self.rings.z_hat(pol);
        let exog = Rings::exog(pol, xw);
        let z = w - exog;
        let e_post = z - z_hat;
        self.rings.xf_now(pol, xw, xf);
        self.rings.keep(pol, z, e_post, xw, xf);
        w_hat
    }

    /// The running gate of a decayed run: the start's gate read at the
    /// run's `(par, R, sigma2, n)`, `n = V^2 / V2` Kish's count of the
    /// decayed weights, in the start's order; `None` where the fit may be
    /// reported, else the condition it fails. Without a decay, `None`: the
    /// evidence only grows, so the start's reading stands.
    ///
    /// 1. `OnBound`: a moving-average factor, or an autoregressive one
    ///    whose transform is on, has a partial autocorrelation at least
    ///    `1 - 1e-3` in size.
    /// 2. `NotIdentified`: `R` is not positive definite, or a coefficient
    ///    the prediction reads has a standard error past `bound` or not
    ///    finite: `sqrt(sigma2 (R^-1)_ii / n)` for a polynomial's
    ///    coefficient, [`regressor_se`] for a regressor's, from its decayed
    ///    mean and mean square (one whose mean square is 0 is not read); or
    ///    the level at the regressors' means has ([`level_se`]).
    /// 3. `NotIdentified`: a factor pair `b` (`phi_p` with `theta_q`, `Phi_P`
    ///    with `Theta_Q`) has `n b' [(R^-1)_bb]^-1 b / sigma2` under the pair
    ///    test's cut at the first try (15.2): the Wald form of the start's
    ///    likelihood-ratio test against the pair removed, which one pass
    ///    affords.
    ///
    /// The start's check of a one-coefficient factor within two standard
    /// errors of its bound is not read again: the start keeps it, against
    /// an undecayed start's curvature understating the uncertainty near the
    /// circle; a run is kept inside the region by the step's projection,
    /// forgets a bad stretch in a few half-lives, and goes back through the
    /// start's gate when it returns to its start.
    pub(crate) fn gate(&self, shape: &Shape, bound: f64, work: &mut Work) -> Option<SarimaWait> {
        let v2 = self.v2?;
        let n = shape.n();
        if n == 0 {
            return None;
        }
        let Work {
            l,
            pa,
            pb,
            zi,
            pair_cut,
            ..
        } = work;
        let par = &self.x;
        if shape.par_on_bound(par, pa, pb) {
            return Some(SarimaWait::OnBound);
        }
        let kish = if v2 > 0.0 {
            self.v * (self.v / v2)
        } else {
            0.0
        };
        let sigma2 = self.sigma2;
        if !(kish > 0.0 && kish.is_finite() && sigma2 > 0.0 && sigma2.is_finite())
            || !cholesky_into(&self.rm, n, l)
        {
            return Some(SarimaWait::NotIdentified);
        }
        // `L^-1`, column by column: `(R^-1)_ij` is column `i` of it dotted
        // with column `j`.
        zi.clear();
        zi.resize(n * n, 0.0);
        for c in 0..n {
            pa.clear();
            pa.resize(n, 0.0);
            pa[c] = 1.0;
            forward_in_place(l, n, pa);
            for r in 0..n {
                zi[r * n + c] = pa[r];
            }
        }
        let inv =
            |i: usize, j: usize| -> f64 { (0..n).map(|r| zi[r * n + i] * zi[r * n + j]).sum() };
        let mut se_ok = true;
        // The level's error in the factor's coordinates, `L^-1 m`: its
        // square over `n` is the level's variance, and a column of `L^-1`
        // dotted with it a coefficient's covariance with the level.
        pb.clear();
        pb.extend(
            (0..n).map(|r| -> f64 { (0..shape.k).map(|c| zi[r * n + c] * self.xm[2 * c]).sum() }),
        );
        let level = (pb.iter().map(|v| v * v).sum::<f64>() / kish).sqrt();
        for i in 0..n {
            let se = if i < shape.k {
                let square = self.xm[2 * i + 1];
                if square == 0.0 {
                    continue;
                }
                let cov = (0..n).map(|r| zi[r * n + i] * pb[r]).sum::<f64>() / kish;
                let along = along_level(square.sqrt(), cov, level);
                let own = square / (kish * self.rm[i * n + i]);
                regressor_se(square * inv(i, i) / kish, along, level, own, kish)
            } else {
                (sigma2 * inv(i, i) / kish).sqrt()
            };
            if !(se.is_finite() && se <= bound) {
                se_ok = false;
            }
        }
        if shape.k > 0 {
            let se = level_se(level_gain(shape, par), level, kish);
            if !(se.is_finite() && se <= bound) {
                se_ok = false;
            }
        }
        if !se_ok {
            return Some(SarimaWait::NotIdentified);
        }
        if *pair_cut == 0.0 {
            *pair_cut = pair_lr_cut(1);
        }
        for (i, j) in shape.pairs().into_iter().flatten() {
            let (bii, bij, bjj) = (inv(i, i), inv(i, j), inv(j, j));
            let det = bii * bjj - bij * bij;
            let (b0, b1) = (par[i], par[j]);
            let wald =
                kish * (b0 * (bjj * b0 - bij * b1) + b1 * (bii * b1 - bij * b0)) / det / sigma2;
            if wald.is_nan() || wald < *pair_cut {
                return Some(SarimaWait::NotIdentified);
            }
        }
        None
    }

    /// The parameters, `(beta, phi, theta, Phi, Theta)`.
    pub(crate) fn params(&self) -> Vec<f64> {
        self.x.clone()
    }

    /// Whether a row of weight `w` is learned only by going back to the
    /// start, under a decay: the weight the run would hold after it, `V +
    /// w` (`V` decayed by the row's factor already), is worth fewer rows
    /// like this one than the step has coordinates, `V + w < n w` (the gain
    /// `w / V'` past `1 / n`), so `R`, a weighted mean of `psi psi'`, is
    /// underdetermined by the evidence left and its inverse steps the
    /// parameters by the newest rows' noise. Never for `n = 0`.
    pub(crate) fn restarts(&self, n: usize, w: f64) -> bool {
        self.v + w < n as f64 * w
    }

    /// Whether the run's own parameters are outside the invertible region: a
    /// moving-average factor with a root on or inside the unit circle
    /// ([`Shape::ma_inside`]), where the predictor's filters `1 / C(B)`
    /// diverge. Such a run holds no fit, and its target goes back to its
    /// start (PLAN 787).
    pub(crate) fn outside(&self, shape: &Shape, work: &mut Work) -> bool {
        if shape.q + shape.sq == 0 {
            return false;
        }
        !shape.ma_inside(&self.x, &mut work.pa, &mut work.pb)
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: the undecayed step without its projection, as 2.2.0
    /// took it, to hold the projected step to it where it never binds.
    pub(crate) static UNPROJECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the undecayed step is projected: always, but in a test that
/// asks for 2.2.0's step.
fn projected() -> bool {
    #[cfg(test)]
    {
        !UNPROJECTED.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// What a buffered slot is checked against: the structural minimum Kish's
/// count must pass, the largest standard error, the buffer's cap in
/// entries, and whether the model decays.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gate {
    pub floor: f64,
    pub bound: f64,
    pub cap: usize,
    pub decays: bool,
}

/// A target's estimator: its buffer until the start is accepted, then its
/// run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Est {
    pub buf: Buffer,
    /// `sum w` and `sum w^2` over the buffer's observed slots.
    pub sw: f64,
    pub sw2: f64,
    /// Kish's count at which the next fit is tried.
    pub next_try: f64,
    pub wait: SarimaWait,
    pub run: Option<Run>,
    /// Observed slots buffered since the last fit was tried: with the
    /// buffer at its cap, where Kish's count no longer grows, a fit is tried
    /// again once the buffer has turned over by the retry's growth.
    #[serde(default)]
    pub since: u64,
    /// The fits tried that were not accepted: the next is the `tries + 1`-th,
    /// which reads its pair test at that try's share of the level.
    #[serde(default)]
    pub tries: u32,
    /// Under a decay, the forward scale `g` of this target's buffer: the
    /// weight a buffered slot of weight 1 enters it with, `1 / prod f` over
    /// the rows' steps since its first entry or its last rescaling. 1 while
    /// the buffer is empty, so each target's start is its own whatever the
    /// others do, and not written then.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub forward: f64,
}

fn one() -> f64 {
    1.0
}

fn is_one(g: &f64) -> bool {
    *g == 1.0
}

impl Est {
    pub(crate) fn new() -> Self {
        Self {
            buf: Buffer::default(),
            sw: 0.0,
            sw2: 0.0,
            next_try: 0.0,
            wait: SarimaWait::Filling,
            run: None,
            since: 0,
            tries: 0,
            forward: 1.0,
        }
    }

    /// Kish's count of the buffer.
    pub(crate) fn kish(&self) -> f64 {
        if self.sw2 > 0.0 {
            self.sw * self.sw / self.sw2
        } else {
            0.0
        }
    }

    /// Back to the start, every row's weight gone (a decay factor of 0, or
    /// a run whose decayed weight no longer determines its step,
    /// [`Run::restarts`]): the run or the buffer dropped, the sums and the
    /// tries' schedule with them. The differencing's ring is the series',
    /// so a target past its fill buffers its next slot at once.
    pub(crate) fn forget(&mut self) {
        let filling = self.run.is_none() && self.wait == SarimaWait::Filling;
        *self = Self::new();
        if !filling {
            self.wait = SarimaWait::Buffering;
        }
    }

    /// Whether the buffer holds an entry.
    pub(crate) fn buffering(&self) -> bool {
        self.run.is_none() && self.buf.len() > 0
    }

    /// The row's decay by its factor `f`, before anything is learned from
    /// it: a started run's `V` and `V2`; while the buffer holds an entry,
    /// the forward scale grows by `1 / f`, every buffered weight and the
    /// scale brought back down by the same power of two where it would pass
    /// the ceiling (exact, so every ratio the start reads is kept). With no
    /// entry buffered the scale is 1: an empty buffer's weights can start
    /// from any scale. A factor of exactly 0 leaves no weight of any row:
    /// the target goes back to its start.
    pub(crate) fn decay(&mut self, f: f64) {
        if f == 0.0 {
            self.forget();
            return;
        }
        if let Some(run) = self.run.as_mut() {
            run.decay(f);
        }
        if !self.buffering() {
            self.forward = 1.0;
            return;
        }
        let g = self.forward / f;
        if g < super::forward_ceiling() {
            self.forward = g;
            return;
        }
        // `g = (m_g / m_f) 2^(e_g - e_f)` with each mantissa in [1, 2): the
        // weights times `2^-(e_g - e_f)`, the scale what remains, the bits
        // `g`'s own would be had the exponent no ceiling.
        let (m_g, e_g) = split(self.forward);
        let (m_f, e_f) = split(f);
        let k = e_g - e_f;
        debug_assert!(k > 0);
        self.scale_down(k.max(0) as u32);
        self.forward = m_g / m_f;
    }

    /// Every buffered weight and `sum w` times `2^-k`, `sum w^2` times
    /// `2^-2k`: exact, so every ratio the start reads is kept, but where a
    /// weight leaves the normal range. A weight that would reach 0 stops at
    /// the least subnormal: a slot more than about 1,075 half-lives old
    /// carries no evidence, but its value stays a lag of the recursion the
    /// slots after it read (a weight of 0 is a slot not observed). Runs and
    /// breaks are not weights.
    pub(crate) fn scale_down(&mut self, k: u32) {
        let least = f64::from_bits(1);
        let mut left = k;
        while left > 0 {
            // In steps a double holds: `2^-k` itself is 0 past `k = 1074`.
            let step = left.min(500);
            let by = f64::from_bits((1023 - u64::from(step)) << 52);
            for w in self.buf.weight.iter_mut().filter(|w| **w > 0.0) {
                *w = (*w * by).max(least);
            }
            self.sw *= by;
            self.sw2 *= by * by;
            left -= step;
        }
    }

    /// A break: the rows on either side are not adjacent. A started run
    /// keeps its parameters, `R`, `V` and `sigma2` (they describe the
    /// process, not the adjacency) and its rings go back to zero, the
    /// pre-sample the conditional recursion starts from; a buffer marks the
    /// break, where the start's likelihood starts its rings again.
    pub(crate) fn brk(&mut self, shape: &Shape) {
        match self.run.as_mut() {
            Some(run) => run.rings = Rings::new(shape),
            None => self.buf.push_break(shape.k),
        }
    }

    /// A slot into the buffer at `weight` times the buffer's forward scale
    /// (1 without a decay), the oldest entries dropped past `at.cap`
    /// entries (a window of the newest slots is still a conditional
    /// likelihood); then, past the structural minimum `at.floor` and the
    /// retry's count, the start's fit and its gate at `at.bound`.
    pub(crate) fn buffer(
        &mut self,
        shape: &Shape,
        w: Option<f64>,
        weight: f64,
        xw: Option<&[f64]>,
        at: &Gate,
    ) {
        let Gate {
            floor,
            bound,
            cap,
            decays,
        } = *at;
        let k = shape.k;
        let weight = weight * self.forward;
        let seen = w.filter(|_| weight > 0.0 && (k == 0 || xw.is_some()));
        match seen {
            Some(v) => self.buf.push(v, weight, xw, k),
            None if k == 0 || xw.is_none() => self.buf.push_unseen(k),
            None => self.buf.push(f64::NAN, 0.0, xw, k),
        }
        while self.buf.len() > cap {
            if let Some(wt) = self.buf.pop_front(k) {
                self.sw = (self.sw - wt).max(0.0);
                self.sw2 = (self.sw2 - wt * wt).max(0.0);
            }
        }
        if self.wait == SarimaWait::Filling {
            self.wait = SarimaWait::Buffering;
        }
        if seen.is_none() {
            return;
        }
        self.sw += weight;
        self.sw2 += weight * weight;
        self.since += 1;
        let kish = self.kish();
        // Under a decay Kish's count settles (near `2.885 h` under a
        // half-life of `h` rows) and need never grow by the retry's factor
        // again: the fit is tried again once that share of the buffer has
        // turned over, as at the cap, so the tries cost a bounded multiple
        // of the rows.
        let turned = (self.buf.len() >= cap
            && (self.since as f64) >= (RETRY_GROWTH - 1.0) * cap as f64)
            || (decays && (self.since as f64) >= (RETRY_GROWTH - 1.0) * self.buf.len() as f64);
        if !(kish > floor && (kish >= self.next_try || turned)) {
            return;
        }
        self.since = 0;
        match fit(shape, &self.buf, bound, self.tries.saturating_add(1)) {
            Ok(a) => {
                // The buffer's weights are forward-scaled under a decay:
                // `V` is their sum now, divided by the scale.
                self.run = Some(Run::of(a, self.forward, decays));
                self.buf = Buffer::default();
                self.forward = 1.0;
            }
            Err(why) => {
                self.wait = why;
                self.next_try = kish * RETRY_GROWTH;
                self.tries = self.tries.saturating_add(1);
            }
        }
    }
}
#[cfg(test)]
#[path = "constant_tests.rs"]
mod constant_tests;
#[cfg(test)]
#[path = "est_layout_tests.rs"]
mod est_layout_tests;
#[cfg(test)]
#[path = "unit_tests.rs"]
mod unit_tests;

#[cfg(test)]
#[path = "est/dg_tests.rs"]
mod dg_tests;
