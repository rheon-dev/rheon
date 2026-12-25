//! Primal active-set quadratic program (QP) solver for box bounds and an
//! optional single linear equality constraint:
//!
//! ```text
//! min_{x in R^d}  0.5 * x^T H x - c^T x
//! subject to      lo_i <= x_i <= hi_i   (i = 0..d)
//!                 [ a^T x = rhs ]       (optional)
//! ```
//!
//! Used by [`crate::EwRidge`] and `rheon.gram.solve` when slope bounds
//! (`coef_min`, `coef_max`) and/or a fixed slope sum (`coef_sum`) are active.
//!
//! ## Algorithm
//!
//! 1. **Diagonal equilibration**: scale coordinate `i` by `e_i = sqrt(H_ii)`
//!    when `H_ii > 0` (else `1.0`) so every non-zero diagonal entry of the
//!    working Hessian is `1.0`, making pivoting independent of feature
//!    units. Normalize any equality vector `a` to unit Euclidean norm.
//! 2. **Feasible warm start**: project the caller's previous fit (or zeros)
//!    onto the constraint set via [`crate::Constraint::project`], initializing
//!    tight bounds into the working set.
//! 3. **Active-set iterations** (Nocedal & Wright §16.5):
//!    - On the free set `F`, attempt strict Cholesky factorization of `H_FF`
//!      (no jitter). When `H_FF` is SPD (the common case), solve directly for
//!      the equality-constrained subspace minimizer `y_F^*` via Schur
//!      complement; if no bound blocks the step (`alpha = 1`), the iterate
//!      takes `y_F^*` directly so the final bits depend only on the optimal
//!      working set and not on the warm-start trajectory. Where the
//!      unconstrained solution is far larger than the box, `y_F^*` is a
//!      small difference of large numbers, and what its rounding leaves of
//!      the sum is taken out along the same direction again.
//!    - When `H_FF` is rank-deficient / positive semi-definite (e.g.,
//!      `ridge = 0` with collinear or constant features), eliminate any
//!      equality constraint on `F` by a Householder reflection `Z` and solve
//!      the reduced subproblem `Z^T H_FF Z` by strict Cholesky if SPD, or by
//!      cyclic Jacobi symmetric eigendecomposition (pure arithmetic + `sqrt`,
//!      no platform `libm`), taking either a zero-curvature descent ray or the
//!      minimum-norm pseudoinverse step.
//!    - When all equality-coupled coordinates are pinned at bounds, check the
//!      feasible multiplier interval `[mu_lo, mu_hi]` and drop a violating
//!      pair `(i_lo, i_hi)` simultaneously so the equality stays feasible.
//!    - Switch from Dantzig's most-negative multiplier rule to Bland's
//!      smallest-index rule after consecutive zero-length steps, and hold a
//!      bound that blocks again as soon as it is dropped until something
//!      moves, so that a degenerate vertex ends; an iteration cap ends the
//!      rest.
//!    - A minimum on `F` that is not stationary to the tolerance below is
//!      refined from where it is, by the singular block's step, for as long
//!      as each step halves what is left.
//!
//! ## What `Converged` means, and what each tolerance is relative to
//!
//! Rescaling a feature, `x_i -> x_i / s`, takes `H_ij`, `c_i`, `a_i` and the
//! gradient `g_i = (H x)_i - c_i` to `s` times their own and leaves the
//! others alone. A test that compares one coordinate's number with
//! another's, or a coordinate with a gradient, therefore gives an answer
//! that depends on the features' units, and one that no coordinate's
//! arithmetic justifies: a box `3e-3` wide beside a linear term of `1e15` is
//! not a point, though it is narrower than `1e-12` of the larger. So each
//! condition is relative to the terms its own number was summed from, whose
//! rounding is what it cannot see past. Every one of them scales with its
//! coordinate, and with the target:
//!
//! - **The box** holds exactly in the working coordinates, by a clamp, and
//!   to the rounding of the bound itself in the caller's.
//! - **The sum**: `|a'x - rhs| <= 4 (d + 2) ε (|rhs| + Σ_i |a_i x_i|)`,
//!   what `d` products, their sum and the coordinates' own last bits round
//!   to. Where the box cannot reach `rhs` by no more than the slack
//!   [`Constraint::validate`] accepts, `rhs` is the end it can reach.
//! - **The gradient**: `τ_i = 4e-11 (|c_i| + Σ_j |H_ij x_j|)` is what `g_i`
//!   is held to. One `μ` must exist with `|g_i - μ a_i| <= τ_i` where `x_i`
//!   is inside its box, `g_i - μ a_i >= -τ_i` on a lower bound and `<= τ_i`
//!   on an upper one. Each condition is an interval for `μ`, `g_i / a_i`
//!   widened by `τ_i / |a_i|`, and the point is optimal where they all meet.
//!   No one estimate of `μ` is trusted: read off a coordinate whose
//!   gradient is large, it carries that one's rounding, which another's
//!   tolerance may not cover. A bound held by a sign that is right only
//!   within `τ_i` is still dropped once, to see.
//!
//! These are checked on the point returned whichever way the iterations
//! ended, and `Converged` is said where they hold and nowhere else. The
//! rounding of the steps is taken off first (`settle`): a coordinate that
//! came to its bound, or to 0, from 1 is left `1e-16` beside it, and a
//! gradient summed from such terms alone is all rounding.
//!
//! ## Directions the Hessian does not curve
//!
//! Along a null direction `v` (collinear columns, no ridge) the objective is
//! a slope, `v'g`. A slope that is real runs to a bound, or says the problem
//! has no minimum. One that is the rounding of the moments does neither, and
//! nothing in the numbers tells the two apart but their size, relative to
//! `Σ_i |v_i| (|c_i| + Σ_j |H_ij x_j|)`:
//!
//! - at most `4e-11`, it is 0;
//! - past `4e-9`, it is real: where nothing ends it once every other
//!   direction is at its minimum, the solve is `Failed`;
//! - between, it is followed to the bound that ends it. Where none does, or
//!   one does before it starts, the point stays where it is along `v` and
//!   the other directions are solved.
//!
//! A rounding is taken off the slope first, for it is not its own: a computed
//! eigenvector is off by `ε λ_max / λ_k` toward each other one, and carries
//! that much of the slope along it.
//!
//! The reflection that takes the sum out takes from each entry of `g` its
//! share of the multiplier, `μ a_i`. About the coordinate of the largest
//! `|a_i|` that share is rounded to its own size, and is nothing for a
//! coordinate out of the sum. About one of a small `|a_i|` it is a difference
//! of far larger numbers, so the reflection is about the first coordinate
//! unless that leaves some entry a rounding past its tolerance, and about the
//! largest then.
//!
//! A flat direction may still curve: a coordinate with no moments of its own,
//! tied by a sum to one that has them at `1e8` times its coefficient, curves
//! by `1e-16`, which is every digit of a single term and not the rounding of
//! larger ones. The descent then ends at its lowest point, or at a bound
//! before it. The rounding that the reflection leaves on the coordinates a
//! ray does not move is no part of its curvature: squared, it would end a
//! slope under `1e-34` where it starts.
//!
//! ## Where a solve starts
//!
//! The answer is to be a function of the problem, and the start is no part
//! of it. The gradient is held to `4e-11` of the terms it is summed from, so
//! along a direction of curvature `λ`, in the working units, the answer is
//! known to about `4e-11 / λ` of the terms' size, and what is not known the
//! start may decide. Where the smallest curvature `λ_min` is at
//! `sqrt(4e-11) = 6.3e-6` the answer holds half the digits the gradient does
//! there, and fewer below. An earlier fit is the start only above that. Under
//! it, a fit kept the split between two equal columns that some earlier rows
//! had given it.
//!
//! `λ_min` is the smallest eigenvalue of the Hessian scaled to a unit
//! diagonal, so the condition is that `H - 6.3e-6 diag(H)` is positive
//! definite, which the pivots of its elimination decide
//! ([`forgets_its_start`]). The free coordinates' own system has a smallest
//! curvature at least the whole's, with a sum or without, so the condition
//! holds for whatever bounds the answer is on.
//!
//! Elsewhere the start is the centre of the penalty: the point the ridge and
//! the priors pull to, or zero with neither. Along a direction the rows say
//! nothing of, that is where the minimum is.

use crate::constraint::{Constraint, Scratch as ProjScratch};

/// The tolerance on a gradient entry, relative to the terms it is summed
/// from (`QpWork::g_abs`).
const GRAD_TOL: f64 = 4e-11;

/// The slope, relative to the terms it is summed from, that says a problem
/// whose descent nothing ends is unbounded. Between this and [`GRAD_TOL`] it
/// may be the rounding of the moments, and is no evidence.
const STEEP: f64 = 100.0 * GRAD_TOL;

/// The least curvature, in the working units, at which a solve may start from
/// an earlier fit: `sqrt(GRAD_TOL)` (the module docs, "Where a solve
/// starts").
const START_CURVATURE: f64 = 6.324_555_320_336_759e-6;

/// The least slope a ray is measured in, `2^-500`: its square is still a
/// double, with room for the terms it is multiplied by.
const LEAST_SLOPE: f64 = 3.054_936_363_499_605e-151;

/// The rounding of a bound taken through a scale and back, relative to it.
const BOUND_ROUNDING: f64 = 4.0 * f64::EPSILON;

/// Active-set status of a single variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundState {
    Free,
    Lower,
    Upper,
    /// `lo_i == hi_i`: permanently fixed, never released.
    Fixed,
}

/// Reusable scratch buffers for [`solve_qp`] and [`solve_ridge_qp`] (the
/// singular subproblem's path allocates its own a call), avoiding
/// per-solve heap allocations on the streaming path.
#[derive(Debug, Clone, Default)]
pub struct QpWork {
    e: Vec<f64>,
    h: Vec<f64>,
    c: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    a: Vec<f64>,
    y: Vec<f64>,
    g: Vec<f64>,
    /// Each gradient entry's own size, `|c_i| + sum_j |H_ij y_j|`.
    g_abs: Vec<f64>,
    p: Vec<f64>,
    /// The largest size each coordinate has had in this solve, or was the
    /// difference of.
    y_max: Vec<f64>,
    y_target: Vec<f64>,
    state: Vec<BoundState>,
    free: Vec<usize>,
    h_ff: Vec<f64>,
    l_ff: Vec<f64>,
    rhs_f: Vec<f64>,
    v_f: Vec<f64>,
    w_f: Vec<f64>,
    a_f: Vec<f64>,
    /// Bounds not to drop again before the point moves.
    held: Vec<bool>,
    /// Bounds dropped once for a multiplier within the tolerance.
    tried: Vec<bool>,
    g_f: Vec<f64>,
    /// Working matrices for the ridge-QP wrapper (standardized / unstandardized).
    mat: Vec<f64>,
    lin: Vec<f64>,
    scales: Vec<f64>,
    lo_s: Vec<f64>,
    hi_s: Vec<f64>,
    a_s: Vec<f64>,
    init: Vec<f64>,
    proj: ProjScratch,
    /// Whether the last [`solve_ridge_qp`] met a singular Hessian (at
    /// `ridge = 0`, collinear columns) and so solved from the projection of
    /// zero rather than its warm start: its answer is then one of several
    /// minimizers, the same one from every start (review 584, M10-6).
    pub singular: bool,
}

impl QpWork {
    /// Every number list to its length in NaN, every index list in
    /// `usize::MAX` (`ewridge`'s poisoned solves, review 584, M9-13).
    #[cfg(test)]
    pub(crate) fn poison(&mut self) {
        for v in [
            &mut self.e,
            &mut self.h,
            &mut self.c,
            &mut self.lo,
            &mut self.hi,
            &mut self.a,
            &mut self.y,
            &mut self.g,
            &mut self.g_abs,
            &mut self.p,
            &mut self.y_max,
            &mut self.y_target,
            &mut self.h_ff,
            &mut self.l_ff,
            &mut self.rhs_f,
            &mut self.v_f,
            &mut self.w_f,
            &mut self.a_f,
            &mut self.g_f,
            &mut self.mat,
            &mut self.lin,
            &mut self.scales,
            &mut self.lo_s,
            &mut self.hi_s,
            &mut self.a_s,
            &mut self.init,
        ] {
            v.fill(f64::NAN);
        }
        self.free.fill(usize::MAX);
    }

    /// Drop buffers that grew past `max_entries` (for thread-local reuse).
    pub(crate) fn trim(&mut self, max_entries: usize) {
        for v in [
            &mut self.e,
            &mut self.h,
            &mut self.c,
            &mut self.lo,
            &mut self.hi,
            &mut self.a,
            &mut self.y,
            &mut self.g,
            &mut self.g_abs,
            &mut self.p,
            &mut self.y_max,
            &mut self.y_target,
            &mut self.h_ff,
            &mut self.l_ff,
            &mut self.rhs_f,
            &mut self.v_f,
            &mut self.w_f,
            &mut self.a_f,
            &mut self.g_f,
            &mut self.mat,
            &mut self.lin,
            &mut self.scales,
            &mut self.lo_s,
            &mut self.hi_s,
            &mut self.a_s,
            &mut self.init,
        ] {
            if v.capacity() > max_entries {
                *v = Vec::new();
            }
        }
        if self.state.capacity() > max_entries {
            self.state = Vec::new();
        }
        if self.free.capacity() > max_entries {
            self.free = Vec::new();
        }
        if self.held.capacity() > max_entries {
            self.held = Vec::new();
            self.tried = Vec::new();
        }
    }
}

/// Termination status of [`solve_qp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QpStatus {
    /// The point is in its box, on the sum and meets the optimality
    /// conditions, each to its own coordinate's rounding (the module docs).
    Converged,
    /// The point is in its box, on the sum, and as low as the steps could
    /// take it, but does not meet every optimality condition: the
    /// iterations reached their cap, or a direction the Hessian does not
    /// curve has a slope past the tolerance and no end. `sol` holds it.
    MaxIter,
    /// There is no fit to serve: the objective is unbounded below on the
    /// feasible set, or its lowest point lies so far out that the sum cannot
    /// be held there; the box cannot meet the sum; no step was taken from a
    /// start that is not optimal; or inputs contained non-finite or strongly
    /// indefinite values.
    Failed,
}

/// Output of [`solve_qp`] / [`solve_ridge_qp`].
#[derive(Debug, Clone, PartialEq)]
pub struct QpOutcome {
    pub status: QpStatus,
    pub iters: usize,
}

/// Measured KKT optimality residuals for a candidate solution `x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KktResiduals {
    /// Maximum bound violation `max(0, lo_i - x_i, x_i - hi_i)`.
    pub bound_err: f64,
    /// Absolute equality violation `|a^T x - rhs|` (`0.0` if no equality).
    pub eq_err: f64,
    /// Maximum stationarity violation on strictly interior variables
    /// `|g_i - mu * a_i|`.
    pub stationarity_err: f64,
    /// Maximum dual-sign violation on active bounds.
    pub dual_err: f64,
}

impl KktResiduals {
    /// Largest of all four KKT residual components.
    pub fn max_err(&self) -> f64 {
        self.bound_err
            .max(self.eq_err)
            .max(self.stationarity_err)
            .max(self.dual_err)
    }
}

/// Whether `x` is on each of its bounds, to the rounding of a bound taken
/// through a scale and back. A width of its own would take a box narrower
/// than that for a point, and an inside coordinate for one its bound holds.
fn at_bounds(x: f64, lo: f64, hi: f64) -> (bool, bool) {
    let on = |b: f64| b.is_finite() && (x - b).abs() <= BOUND_ROUNDING * b.abs();
    (x < lo || on(lo), x > hi || on(hi))
}

/// Compute the exact KKT optimality residuals of `x` for
/// `min 0.5 x^T H x - c^T x` s.t. `lo <= x <= hi`, optional `a^T x = rhs`.
pub fn kkt_residuals(
    h: &[f64],
    c: &[f64],
    d: usize,
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    x: &[f64],
) -> KktResiduals {
    debug_assert_eq!(h.len(), d * d);
    debug_assert_eq!(c.len(), d);
    debug_assert_eq!(lo.len(), d);
    debug_assert_eq!(hi.len(), d);
    debug_assert_eq!(x.len(), d);
    if d == 0 {
        return KktResiduals {
            bound_err: 0.0,
            eq_err: 0.0,
            stationarity_err: 0.0,
            dual_err: 0.0,
        };
    }
    let mut g = vec![0.0; d];
    let mut bound_err = 0.0f64;
    for i in 0..d {
        let mut s = -c[i];
        for j in 0..d {
            let hij = if i >= j { h[i * d + j] } else { h[j * d + i] };
            s += hij * x[j];
        }
        g[i] = s;
        if lo[i].is_finite() {
            bound_err = bound_err.max(lo[i] - x[i]);
        }
        if hi[i].is_finite() {
            bound_err = bound_err.max(x[i] - hi[i]);
        }
    }
    let (eq_err, mu) = match eq {
        None => (0.0, 0.0),
        Some((a, rhs)) => {
            let dot: f64 = a.iter().zip(x.iter()).map(|(ai, xi)| ai * xi).sum();
            let err = (dot - rhs).abs();
            // Estimate `mu` from interior variables with `a_i != 0` by least
            // squares `min_mu sum_{i in free} (g_i - mu a_i)^2`, or from the
            // midpoint of the feasible interval `[mu_lo, mu_hi]` when all
            // equality-coupled variables sit at bounds.
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..d {
                let (at_lo, at_hi) = at_bounds(x[i], lo[i], hi[i]);
                if !at_lo && !at_hi && a[i] != 0.0 {
                    num += a[i] * g[i];
                    den += a[i] * a[i];
                }
            }
            let mu = if den > 0.0 {
                num / den
            } else {
                let mut mu_lo = f64::NEG_INFINITY;
                let mut mu_hi = f64::INFINITY;
                for i in 0..d {
                    if a[i] == 0.0 || lo[i] == hi[i] {
                        continue;
                    }
                    let (at_lo, at_hi) = at_bounds(x[i], lo[i], hi[i]);
                    let q = g[i] / a[i];
                    if (at_lo && a[i] > 0.0) || (at_hi && a[i] < 0.0) {
                        mu_hi = mu_hi.min(q);
                    }
                    if (at_hi && a[i] > 0.0) || (at_lo && a[i] < 0.0) {
                        mu_lo = mu_lo.max(q);
                    }
                }
                if mu_lo.is_finite() && mu_hi.is_finite() {
                    0.5 * (mu_lo + mu_hi)
                } else if mu_lo.is_finite() {
                    mu_lo
                } else if mu_hi.is_finite() {
                    mu_hi
                } else {
                    0.0
                }
            };
            (err, mu)
        }
    };
    let mut stationarity_err = 0.0f64;
    let mut dual_err = 0.0f64;
    for i in 0..d {
        if lo[i] == hi[i] {
            continue;
        }
        let ai = eq.map_or(0.0, |(a, _)| a[i]);
        let r = g[i] - mu * ai;
        let (at_lo, at_hi) = at_bounds(x[i], lo[i], hi[i]);
        if at_lo {
            dual_err = dual_err.max(-r);
        } else if at_hi {
            dual_err = dual_err.max(r);
        } else {
            stationarity_err = stationarity_err.max(r.abs());
        }
    }
    KktResiduals {
        bound_err,
        eq_err,
        stationarity_err,
        dual_err,
    }
}

/// Solve a ridge-regression QP over `k` slope features (shared by
/// [`crate::EwRidge`] and `rheon.gram.solve` for bit-identical results).
///
/// `a_mat` is row-major `k × k` (only the lower triangle `i >= j` is read),
/// `rhs` has length `k` (either centered cross-moments `c_j` or raw `E[x y]`).
/// When `standardize` is `true`, each feature with usable variance is scaled by
/// `s_i = sqrt(A_ii)` and `ridge` is added on the correlation diagonal;
/// `raw_diag` supplies `E[x_i^2]` for [`crate::variance_is_usable`] in the
/// centered solve (`None` checks `A_ii > 0`, matching the origin solve).
///
/// `out` is overwritten with the `k` slope coefficients in the features'
/// original units.
#[allow(clippy::too_many_arguments)]
pub fn solve_ridge_qp(
    a_mat: &[f64],
    rhs: &[f64],
    k: usize,
    ridge: f64,
    standardize: bool,
    raw_diag: Option<&[f64]>,
    coef_prior: Option<&[f64]>,
    constraint: &Constraint,
    warm_start: Option<&[f64]>,
    work: &mut QpWork,
    out: &mut [f64],
) -> QpOutcome {
    solve_ridge_qp_of(
        &mut Gram::default(),
        a_mat,
        rhs,
        k,
        ridge,
        standardize,
        raw_diag,
        coef_prior,
        constraint,
        warm_start,
        work,
        out,
    )
}

/// What is known of a matrix that several solves share, the targets' of one
/// Gram at one ridge.
#[derive(Debug, Default)]
pub(crate) struct Gram {
    /// Whether it is a sum of outer products, as the moments of rows are and
    /// a window's, one such sum less another, may not be.
    pub(crate) of_rows: bool,
    /// Whether its solves may start from an earlier fit, once one has asked.
    forgets: Option<bool>,
}

impl Gram {
    pub(crate) fn new(of_rows: bool) -> Self {
        Self {
            of_rows,
            forgets: None,
        }
    }

    /// [`forgets_its_start`], asked once. A sum of outer products with
    /// `shift(i)` added to its diagonal has a smallest curvature of at least
    /// the least share of a diagonal entry that is its shift, which settles
    /// most fits with a ridge or a prior: twice the bound, so that the
    /// rounding of the moments does not decide it.
    pub(crate) fn forgets_its_start(
        &mut self,
        a: &[f64],
        k: usize,
        work: &mut QpWork,
        shift: impl Fn(usize) -> f64,
    ) -> bool {
        let of_rows = self.of_rows;
        *self.forgets.get_or_insert_with(|| {
            let shares = (0..k).map(|i| (shift(i), a[i * k + i] + shift(i)));
            of_rows && shifts_forget(shares) || forgets_its_start(a, k, work, &shift)
        })
    }

    /// [`Self::forgets_its_start`] of a matrix whose diagonal has the shifts
    /// in it.
    pub(crate) fn shifted_forgets_its_start(
        &mut self,
        a: &[f64],
        k: usize,
        work: &mut QpWork,
        shift: impl Fn(usize) -> f64,
    ) -> bool {
        let of_rows = self.of_rows;
        *self.forgets.get_or_insert_with(|| {
            let shares = (0..k).map(|i| (shift(i), a[i * k + i]));
            of_rows && shifts_forget(shares) || forgets_its_start(a, k, work, |_| 0.0)
        })
    }
}

/// Whether every one of `shifts` is above `2 START_CURVATURE` of the
/// diagonal entry `whole` it is part of ([`Gram::forgets_its_start`]). No
/// shift says nothing, whatever the entry: a sum of squares is never below 0,
/// and one read from a state file may be.
fn shifts_forget(shifts: impl IntoIterator<Item = (f64, f64)>) -> bool {
    shifts
        .into_iter()
        .all(|(shift, whole)| shift > 0.0 && shift > 2.0 * START_CURVATURE * whole)
}

/// [`solve_ridge_qp`] with what is known of its matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_ridge_qp_of(
    gram: &mut Gram,
    a_mat: &[f64],
    rhs: &[f64],
    k: usize,
    ridge: f64,
    standardize: bool,
    raw_diag: Option<&[f64]>,
    coef_prior: Option<&[f64]>,
    constraint: &Constraint,
    warm_start: Option<&[f64]>,
    work: &mut QpWork,
    out: &mut [f64],
) -> QpOutcome {
    debug_assert_eq!(a_mat.len(), k * k);
    debug_assert_eq!(rhs.len(), k);
    debug_assert_eq!(out.len(), k);
    work.singular = false;
    if k == 0 {
        return QpOutcome {
            status: QpStatus::Converged,
            iters: 0,
        };
    }
    if let Some(outcome) = solve_with_fixed_columns(
        a_mat,
        rhs,
        k,
        ridge,
        standardize,
        raw_diag,
        coef_prior,
        constraint,
        warm_start,
        work,
        out,
    ) {
        return outcome;
    }

    // Feasible starting point in original units via exact Euclidean
    // projection: the warm start's, unless the Hessian is singular, where
    // the minimizers form a set and the active-set steps keep the start's
    // component in its null space, so two starts gave two answers (952 of
    // 3,000 singular problems; review 584, M10-6). There the start is the
    // projection of zero, as a cold solve's is, so `rheon.gram.solve` and
    // the model agree on every Gram.
    // A nearly singular one keeps as much of its start, within the
    // tolerance (the module docs, "Where a solve starts").
    // Asked only where the answer chooses anything: a solve from nothing with
    // no prior starts from zero either way.
    let asked = warm_start.is_some() || (ridge > 0.0 && coef_prior.is_some());
    let forgets = asked
        && gram.forgets_its_start(a_mat, k, work, |i| {
            if standardize {
                ridge * a_mat[i * k + i]
            } else {
                ridge
            }
        });
    work.singular = ridge == 0.0 && !forgets && !lower_is_definite(a_mat, k);
    work.init.clear();
    match (warm_start, coef_prior) {
        (Some(w), _) if forgets && w.len() == k && w.iter().all(|v| v.is_finite()) => {
            work.init.extend_from_slice(w);
        }
        (_, Some(c0)) if !forgets && ridge > 0.0 => work.init.extend_from_slice(c0),
        _ => work.init.resize(k, 0.0),
    }
    constraint.project(&mut work.init, None, &mut work.proj);

    if !standardize {
        work.mat.clear();
        work.mat.resize(k * k, 0.0);
        for i in 0..k {
            for j in 0..=i {
                let v = a_mat[i * k + j];
                work.mat[i * k + j] = v;
                work.mat[j * k + i] = v;
            }
            work.mat[i * k + i] += ridge;
        }
        work.lin.clear();
        work.lin.resize(k, 0.0);
        for i in 0..k {
            let mut b = rhs[i];
            if let Some(c0) = coef_prior {
                b += ridge * c0[i];
            }
            work.lin[i] = b;
        }
        let has_sum = constraint.sum.is_some();
        if has_sum {
            work.a_s.clear();
            work.a_s.resize(k, 1.0);
        }
        // Take the prepared buffers out cleanly so `solve_qp` can borrow `work`.
        let mat = std::mem::take(&mut work.mat);
        let lin = std::mem::take(&mut work.lin);
        let init = std::mem::take(&mut work.init);
        let a_s = std::mem::take(&mut work.a_s);
        let eq = constraint.sum.map(|s| (a_s.as_slice(), s));
        let outcome = solve_qp(
            &mat,
            &lin,
            k,
            &constraint.lo,
            &constraint.hi,
            eq,
            &init,
            work,
            out,
        );
        work.mat = mat;
        work.lin = lin;
        work.init = init;
        work.a_s = a_s;
        return outcome;
    }

    // Standardized solve: work in `u_i = d_i * beta_i` where `d_i = sqrt(A_ii)`
    // for usable columns and `d_i = 1.0` (with zero row/col in H and zero in c)
    // for constant / zero-variance columns.
    work.scales.clear();
    work.scales.resize(k, 0.0);
    for i in 0..k {
        let var = a_mat[i * k + i];
        let usable = match raw_diag {
            Some(rd) => crate::variance_is_usable(var, rd[i]),
            None => var > 0.0 && var.is_finite(),
        };
        work.scales[i] = if usable { var.max(0.0).sqrt() } else { 0.0 };
    }

    work.mat.clear();
    work.mat.resize(k * k, 0.0);
    for i in 0..k {
        let si = work.scales[i];
        if si == 0.0 {
            continue;
        }
        for j in 0..=i {
            let sj = work.scales[j];
            if sj == 0.0 {
                continue;
            }
            let v = a_mat[i * k + j] / (si * sj);
            work.mat[i * k + j] = v;
            work.mat[j * k + i] = v;
        }
        work.mat[i * k + i] += ridge;
    }
    work.lin.clear();
    work.lin.resize(k, 0.0);
    for i in 0..k {
        let si = work.scales[i];
        if si > 0.0 {
            let mut b = rhs[i] / si;
            if let Some(c0) = coef_prior {
                b += ridge * c0[i] * si;
            }
            work.lin[i] = b;
        }
    }
    work.lo_s.clear();
    work.hi_s.clear();
    work.a_s.clear();
    for i in 0..k {
        let di = if work.scales[i] > 0.0 {
            work.scales[i]
        } else {
            1.0
        };
        let lo = constraint.lo[i];
        let hi = constraint.hi[i];
        work.lo_s.push(if lo.is_finite() { lo * di } else { lo });
        work.hi_s.push(if hi.is_finite() { hi * di } else { hi });
        work.init[i] *= di;
        if constraint.sum.is_some() {
            work.a_s.push(1.0 / di);
        }
    }

    // Guard against overflow/underflow in `lo * di` or `1 / di` at extreme scales.
    let scales_safe = work.lo_s.iter().all(|v| !v.is_nan())
        && work.hi_s.iter().all(|v| !v.is_nan())
        && work.init.iter().all(|v| v.is_finite())
        && work.a_s.iter().all(|v| v.is_finite() && *v > 0.0);
    if !scales_safe {
        out.fill(f64::NAN);
        return QpOutcome {
            status: QpStatus::Failed,
            iters: 0,
        };
    }

    let mat = std::mem::take(&mut work.mat);
    let lin = std::mem::take(&mut work.lin);
    let lo_s = std::mem::take(&mut work.lo_s);
    let hi_s = std::mem::take(&mut work.hi_s);
    let a_s = std::mem::take(&mut work.a_s);
    let init = std::mem::take(&mut work.init);
    let scales = std::mem::take(&mut work.scales);

    let eq = constraint.sum.map(|s| (a_s.as_slice(), s));
    let outcome = solve_qp(&mat, &lin, k, &lo_s, &hi_s, eq, &init, work, out);

    if outcome.status != QpStatus::Failed {
        for i in 0..k {
            let di = if scales[i] > 0.0 { scales[i] } else { 1.0 };
            out[i] = (out[i] / di).clamp(constraint.lo[i], constraint.hi[i]);
        }
    }

    work.mat = mat;
    work.lin = lin;
    work.lo_s = lo_s;
    work.hi_s = hi_s;
    work.a_s = a_s;
    work.init = init;
    work.scales = scales;
    outcome
}

/// Whether a solve of the `k × k` Hessian `H` whose lower triangle is in
/// `a`, with `shift(i)` added to its diagonal, may start from an earlier
/// fit: its smallest curvature, each coordinate scaled to a diagonal of 1,
/// is above [`START_CURVATURE`] (the module docs, "Where a solve starts").
/// Scaling by a positive diagonal keeps a matrix definite or not, so that is
/// whether `H - START_CURVATURE diag(H)` is, by the pivots of its
/// elimination, which needs neither the scales nor a root. It is worked in
/// `work.l_ff`, which the solve writes over.
pub(crate) fn forgets_its_start(
    a: &[f64],
    k: usize,
    work: &mut QpWork,
    shift: impl Fn(usize) -> f64,
) -> bool {
    #[cfg(test)]
    ELIMINATIONS.set(ELIMINATIONS.get() + 1);
    let u = &mut work.l_ff;
    u.clear();
    u.resize(k * k, 0.0);
    for i in 0..k {
        for j in 0..i {
            u[j * k + i] = a[i * k + j];
        }
        u[i * k + i] = (a[i * k + i] + shift(i)) * (1.0 - START_CURVATURE);
    }
    for p in 0..k {
        let (done, rest) = u.split_at_mut((p + 1) * k);
        let row = &done[p * k..];
        let pivot = row[p];
        if !(pivot > 0.0 && pivot.is_finite()) {
            return false;
        }
        for (i, below) in rest.chunks_exact_mut(k).enumerate() {
            let i = p + 1 + i;
            let f = row[i] / pivot;
            for (b, r) in below[i..].iter_mut().zip(&row[i..]) {
                *b -= f * r;
            }
        }
    }
    true
}

/// Whether the symmetric `k × k` matrix whose lower triangle is in `a`
/// (row-major) is positive definite: a Cholesky factor with every pivot a
/// finite number above the rounding of its own diagonal, `64 ε a_ii` (a
/// duplicated column's pivot is that rounding, of either sign).
pub(crate) fn lower_is_definite(a: &[f64], k: usize) -> bool {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut v = a[i * k + j];
            for m in 0..j {
                v -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                if !(v > 64.0 * f64::EPSILON * a[i * k + i].abs() && v.is_finite()) {
                    return false;
                }
                l[i * k + i] = v.sqrt();
            } else {
                l[i * k + j] = v / l[j * k + j];
            }
        }
    }
    true
}

/// [`solve_ridge_qp`] where a column has no usable variance (a centred
/// system's constant column, standardized or not): no row estimates its
/// coefficient, so it is not the optimizer's
/// to choose, nor the place for a constraint's slack (review 584, M10-6).
/// It is fixed at the point of its box nearest its `coef_prior` (0 where
/// none is given), and the rest are solved with the sum reduced by it, as
/// the linear constraints drop such a column. On the build before, two
/// forecasts under `coef_min = 0, coef_sum = 1`, one constant since the
/// first row, read `(0.7, 0.3)`: 0.7 on the forecast no row had seen move.
/// `None` where every column is usable, or where the rest cannot meet the
/// reduced sum inside their boxes (the fixed columns then move with the
/// rest, as before).
#[allow(clippy::too_many_arguments)]
fn solve_with_fixed_columns(
    a_mat: &[f64],
    rhs: &[f64],
    k: usize,
    ridge: f64,
    standardize: bool,
    raw_diag: Option<&[f64]>,
    coef_prior: Option<&[f64]>,
    constraint: &Constraint,
    warm_start: Option<&[f64]>,
    work: &mut QpWork,
    out: &mut [f64],
) -> Option<QpOutcome> {
    let usable = |i: usize| {
        let var = a_mat[i * k + i];
        match raw_diag {
            Some(rd) => crate::variance_is_usable(var, rd[i]),
            None => var > 0.0 && var.is_finite(),
        }
    };
    if (0..k).all(usable) {
        return None;
    }
    let keep: Vec<usize> = (0..k).filter(|&i| usable(i)).collect();
    let fixed = |i: usize| {
        coef_prior
            .map_or(0.0, |c| c[i])
            .clamp(constraint.lo[i], constraint.hi[i])
    };
    let held: f64 = (0..k).filter(|&i| !usable(i)).map(fixed).sum();
    let sum = constraint.sum.map(|s| s - held);
    if let Some(s) = sum {
        let lo: f64 = keep.iter().map(|&i| constraint.lo[i]).sum();
        let hi: f64 = keep.iter().map(|&i| constraint.hi[i]).sum();
        let slack = 1e-12 * (1.0 + s.abs());
        if keep.is_empty() {
            if s.abs() > slack {
                return None;
            }
        } else if !(lo <= s + slack && s - slack <= hi) {
            return None;
        }
    }
    for (i, o) in out.iter_mut().enumerate().take(k) {
        if !usable(i) {
            *o = fixed(i);
        }
    }
    if keep.is_empty() {
        return Some(QpOutcome {
            status: QpStatus::Converged,
            iters: 0,
        });
    }
    let kr = keep.len();
    let a_r: Vec<f64> = keep
        .iter()
        .flat_map(|&i| keep.iter().map(move |&j| a_mat[i * k + j]))
        .collect();
    let pick = |v: &[f64]| keep.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let rhs_r = pick(rhs);
    let diag_r = raw_diag.map(pick);
    let prior_r = coef_prior.map(pick);
    let warm_r = warm_start.filter(|w| w.len() == k).map(pick);
    let con_r = Constraint {
        lo: pick(&constraint.lo),
        hi: pick(&constraint.hi),
        sum,
    };
    let mut out_r = vec![0.0; kr];
    let outcome = solve_ridge_qp(
        &a_r,
        &rhs_r,
        kr,
        ridge,
        standardize,
        diag_r.as_deref(),
        prior_r.as_deref(),
        &con_r,
        warm_r.as_deref(),
        work,
        &mut out_r,
    );
    for (r, &i) in keep.iter().enumerate() {
        out[i] = out_r[r];
    }
    Some(outcome)
}

#[cfg(test)]
thread_local! {
    /// A lower iteration limit for [`solve_qp`] on this thread, for the tests
    /// of what a caller does with [`QpStatus::MaxIter`]: no input is known to
    /// reach the real one.
    pub(crate) static MAX_ITER_CAP: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// The eliminations [`forgets_its_start`] made on this thread: the fit
    /// does not show one made for nothing.
    pub(crate) static ELIMINATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Solve `min_{x in R^d} 0.5 x^T H x - c^T x` subject to `lo <= x <= hi`
/// and optional `a^T x = rhs`, starting from a primal-feasible `x_init`.
///
/// Only the lower triangle (`i >= j`) of `h` needs to be populated; symmetry is
/// enforced internally. `out` receives the solution vector of length `d`
/// (`NaN` on [`QpStatus::Failed`]).
#[allow(clippy::too_many_arguments)]
pub fn solve_qp(
    h_in: &[f64],
    c_in: &[f64],
    d: usize,
    lo_in: &[f64],
    hi_in: &[f64],
    eq_in: Option<(&[f64], f64)>,
    x_init: &[f64],
    work: &mut QpWork,
    out: &mut [f64],
) -> QpOutcome {
    debug_assert_eq!(h_in.len(), d * d);
    debug_assert_eq!(c_in.len(), d);
    debug_assert_eq!(lo_in.len(), d);
    debug_assert_eq!(hi_in.len(), d);
    debug_assert_eq!(x_init.len(), d);
    debug_assert_eq!(out.len(), d);

    if d == 0 {
        return QpOutcome {
            status: QpStatus::Converged,
            iters: 0,
        };
    }

    // Validate finite inputs (infinite bounds are allowed: -inf on lo, +inf on hi).
    for i in 0..d {
        if !c_in[i].is_finite() || !x_init[i].is_finite() || lo_in[i].is_nan() || hi_in[i].is_nan()
        {
            out.fill(f64::NAN);
            return QpOutcome {
                status: QpStatus::Failed,
                iters: 0,
            };
        }
        for j in 0..=i {
            if !h_in[i * d + j].is_finite() {
                out.fill(f64::NAN);
                return QpOutcome {
                    status: QpStatus::Failed,
                    iters: 0,
                };
            }
        }
    }
    if let Some((a, rhs)) = eq_in
        && (!rhs.is_finite() || a.len() != d || !a.iter().all(|v| v.is_finite()))
    {
        out.fill(f64::NAN);
        return QpOutcome {
            status: QpStatus::Failed,
            iters: 0,
        };
    }

    // 1. Diagonal equilibration: `y_i = e_i * x_i`, `H_hat = E^-1 H E^-1`.
    work.e.clear();
    work.e.resize(d, 1.0);
    let mut use_equil = true;
    for i in 0..d {
        let diag = h_in[i * d + i];
        if diag > 0.0 {
            let s = diag.sqrt();
            if s.is_finite() && s > 0.0 {
                work.e[i] = s;
            }
        }
    }
    // Check that equilibration won't overflow finite bounds, `c`, `x_init`, or `a`.
    for i in 0..d {
        let ei = work.e[i];
        let ok = (c_in[i] / ei).is_finite()
            && (x_init[i] * ei).is_finite()
            && (!lo_in[i].is_finite() || (lo_in[i] * ei).is_finite())
            && (!hi_in[i].is_finite() || (hi_in[i] * ei).is_finite())
            && eq_in.is_none_or(|(a, _)| (a[i] / ei).is_finite());
        if !ok {
            use_equil = false;
            break;
        }
    }
    if !use_equil {
        work.e.fill(1.0);
    }

    work.h.clear();
    work.h.resize(d * d, 0.0);
    for i in 0..d {
        let ei = work.e[i];
        for j in 0..=i {
            let ej = work.e[j];
            let v = if i == j && h_in[i * d + i] > 0.0 && use_equil {
                1.0
            } else {
                h_in[i * d + j] / (ei * ej)
            };
            if !v.is_finite() {
                out.fill(f64::NAN);
                return QpOutcome {
                    status: QpStatus::Failed,
                    iters: 0,
                };
            }
            work.h[i * d + j] = v;
            work.h[j * d + i] = v;
        }
    }
    work.c.clear();
    work.lo.clear();
    work.hi.clear();
    work.y.clear();
    for i in 0..d {
        let ei = work.e[i];
        work.c.push(c_in[i] / ei);
        let lo = if lo_in[i].is_finite() {
            lo_in[i] * ei
        } else {
            lo_in[i]
        };
        let hi = if hi_in[i].is_finite() {
            hi_in[i] * ei
        } else {
            hi_in[i]
        };
        work.lo.push(lo);
        work.hi.push(hi);
        work.y.push((x_init[i] * ei).clamp(lo, hi));
    }

    // Normalize optional equality constraint `a_hat^T y = rhs_hat` to `||a_hat||_2 = 1`.
    work.a.clear();
    let (has_eq, rhs_eq) = match eq_in {
        None => (false, 0.0),
        Some((a_orig, rhs_orig)) => {
            work.a.reserve(d);
            let mut max_abs = 0.0f64;
            for (&ai, &ei) in a_orig.iter().zip(work.e.iter()) {
                let v = ai / ei;
                max_abs = max_abs.max(v.abs());
                work.a.push(v);
            }
            if max_abs == 0.0 {
                // Degenerate zero equality row.
                if rhs_orig.abs() > 1e-12 {
                    out.fill(f64::NAN);
                    return QpOutcome {
                        status: QpStatus::Failed,
                        iters: 0,
                    };
                }
                (false, 0.0)
            } else {
                // Scaled norm avoids overflow/underflow when squaring.
                let mut sum_sq = 0.0;
                for v in &work.a {
                    let q = *v / max_abs;
                    sum_sq += q * q;
                }
                let norm = max_abs * sum_sq.sqrt();
                for v in &mut work.a {
                    *v /= norm;
                }
                (true, reachable_sum(work, rhs_orig, norm))
            }
        }
    };

    // 2. Initialize working set from feasible `y`. The start is a
    // projection onto the sum, which moves every term `a_i y_i` by one step
    // and so leaves each the rounding of the largest: one within that of a
    // bound is put on it, or it would cost an iteration to return there.
    // This guesses at the working set and claims nothing about the answer: a
    // bound guessed wrongly is released by its multiplier, or by the sum.
    let terms = work.a.iter().zip(&work.y).map(|(a, y)| (a * y).abs());
    let rounding = sum_rounding(d, terms.fold(0.0f64, f64::max));
    work.state.clear();
    work.state.resize(d, BoundState::Free);
    for i in 0..d {
        let lo = work.lo[i];
        let hi = work.hi[i];
        let near = match work.a.get(i) {
            Some(a) if *a != 0.0 => rounding / a.abs(),
            _ => 0.0,
        };
        if lo == hi {
            work.y[i] = lo;
            work.state[i] = BoundState::Fixed;
        } else if lo.is_finite() && work.y[i] <= lo + near.max(BOUND_ROUNDING * lo.abs()) {
            work.y[i] = lo;
            work.state[i] = BoundState::Lower;
        } else if hi.is_finite() && work.y[i] >= hi - near.max(BOUND_ROUNDING * hi.abs()) {
            work.y[i] = hi;
            work.state[i] = BoundState::Upper;
        }
    }

    work.y_max.clear();
    work.y_max.extend(work.y.iter().map(|v| v.abs()));
    work.g.resize(d, 0.0);
    work.g_abs.resize(d, 0.0);
    work.p.resize(d, 0.0);
    work.y_target.resize(d, 0.0);
    work.held.clear();
    work.held.resize(d, false);
    work.tried.clear();
    work.tried.resize(d, false);

    let max_iter = (10 * d).max(200);
    #[cfg(test)]
    let max_iter = MAX_ITER_CAP.get().map_or(max_iter, |cap| cap.min(max_iter));
    let mut zero_steps = 0usize;
    let mut last_dropped = [None; 2];
    // How far the last full step left the free set from stationary, where it
    // did: the next step is then a refinement, and one that does not halve
    // this has reached what the arithmetic can do.
    let mut refining: Option<f64> = None;
    let mut iters = 0usize;
    // Whether `g` is the gradient at `y`: a solved target needs none until
    // it is reached.
    let mut fresh = false;
    let mut met = false;
    // Whether a singular block is stepped though it reads as stationary.
    let mut pressed = false;
    // The slope, relative to its terms, under which a direction the Hessian
    // does not curve is left where it is. A slope is spread over several
    // entries, and where one of them alone is past its own tolerance this is
    // cut to a quarter; where nothing ends the descent and the slope is too
    // slight to say the problem is unbounded, it is raised to `STEEP`.
    let mut slight = GRAD_TOL;
    // Whether a steeper one that nothing ends has been asked again.
    let mut rejudged = false;
    // Whether a step was taken, or the start is itself as low as one gets.
    let mut improved = false;

    for iter in 0..max_iter {
        iters = iter + 1;
        let bland = zero_steps >= 3 || iter >= 4 * d;

        // Collect free indices.
        work.free.clear();
        let mut n_eq_free = 0usize;
        for i in 0..d {
            if work.state[i] == BoundState::Free {
                work.free.push(i);
                if has_eq && work.a[i] != 0.0 {
                    n_eq_free += 1;
                }
            }
        }
        // Where the sum's every coordinate is pinned the free ones, if any,
        // are out of it, and its multiplier is any in the pins' range.
        let pinned = has_eq && n_eq_free == 0;
        if pinned && !on_sum(work, rhs_eq) {
            // The steps' rounding left the vertex off the sum: free the
            // coordinate with the most room to bring it back.
            let Some(i) = room_for_sum(work, d, rhs_eq) else {
                break;
            };
            work.state[i] = BoundState::Free;
            last_dropped = [None; 2];
            refining = None;
            continue;
        }
        let eq_free = has_eq && !pinned;

        if !fresh && (pinned || work.free.is_empty()) {
            recompute_grad(work, d);
            fresh = true;
        }
        let mut mu = 0.0;
        let mut at_minimum = work.free.is_empty() || (pinned && is_stationary(work, false, 0.0));
        if !at_minimum {
            let sub = solve_subproblem(work, d, eq_free, rhs_eq, refining.is_some(), slight);
            let SubResult::Step {
                mu: mu_new,
                direct_target,
                ray,
            } = sub
            else {
                return failed(out, iters);
            };
            mu = mu_new;
            if !direct_target && ray.is_none() && !pressed {
                // A singular block's step is a difference from the point it
                // starts at, so the point is asked first: on a nearly
                // singular reduced Hessian the pseudoinverse step divides
                // the gradient's rounding by an eigenvalue just above its
                // cut, and would never read as zero at the optimum.
                at_minimum = is_stationary(work, eq_free, rhs_eq);
            }
            let (mut alpha, mut blocker) = (0.0, None);
            if !at_minimum {
                (alpha, blocker) = line_search(work, direct_target, ray.is_some(), bland);
                if let Some(r) = ray
                    && r.end < alpha
                {
                    (alpha, blocker) = (r.end, None);
                }
                let slight_ray = ray.is_some_and(|r| !r.clear);
                if slight_ray && !(alpha > 0.0 && alpha.is_finite()) {
                    // Nothing ends this descent, or a bound does before it
                    // starts, and its slope is within what the moments may
                    // have rounded to. That is no evidence that the problem
                    // is unbounded, or that the bound belongs in the working
                    // set: the point stays where it is along it while the
                    // other directions are solved.
                    slight = STEEP;
                    improved = true;
                    continue;
                }
                if !alpha.is_finite() {
                    // Unbounded below along a zero-curvature descent ray, if
                    // it still is with the other directions at their minimum,
                    // where the terms the slope is summed from are whole.
                    if rejudged {
                        return failed(out, iters);
                    }
                    slight = f64::INFINITY;
                    rejudged = true;
                    improved = true;
                    continue;
                }
            }
            if !at_minimum {
                let moved = take_step(work, alpha, blocker, direct_target);
                if eq_free && !direct_target {
                    close_sum(work, rhs_eq);
                }
                fresh = false;
                improved |= moved;
                if moved {
                    zero_steps = 0;
                    work.held.fill(false);
                } else {
                    zero_steps += 1;
                }
                if let Some((b_idx, _)) = blocker {
                    // A bound just dropped that blocks again before anything
                    // moved: its multiplier's sign was rounding. It is held
                    // until something moves, and the last check reads it.
                    work.held[b_idx] = !moved && last_dropped.contains(&Some(b_idx));
                    last_dropped = [None; 2];
                    refining = None;
                    slight = GRAD_TOL;
                    rejudged = false;
                    continue;
                }
                last_dropped = [None; 2];
                recompute_grad(work, d);
                fresh = true;
                if !is_stationary(work, eq_free, rhs_eq) || !direct_target {
                    // Refine from here, unless the last step gained nothing.
                    let left = distance(work, eq_free, rhs_eq, mu);
                    if refining.is_none_or(|w| left < w && left <= 0.5 * w) {
                        refining = Some(left);
                        continue;
                    }
                    if slight == f64::INFINITY {
                        slight = GRAD_TOL;
                        refining = None;
                        continue;
                    }
                    if slight == GRAD_TOL && !is_stationary(work, eq_free, rhs_eq) {
                        slight = 0.25 * GRAD_TOL;
                        refining = Some(left);
                        continue;
                    }
                }
            }
        }
        refining = None;

        // The free set is at its minimum: release a bound whose multiplier
        // has the wrong sign, or stop. Where every sign is right to
        // `GRAD_TOL`, one wrong by more than its rounding is still tried,
        // each bound once: two moments that agree to eleven figures hold a
        // vertex by a multiplier that small, and part it by the rest.
        let rounding = sum_rounding(d, 1.0);
        if is_optimal(work, d, has_eq, rounding) {
            met = !has_eq || on_sum(work, rhs_eq);
            break;
        }
        let fine = is_optimal(work, d, has_eq, GRAD_TOL);
        let tol = if fine { rounding } else { GRAD_TOL };
        let mut dropped = [None; 2];
        if !pinned {
            dropped[0] = pick_drop(work, d, Some(mu), tol, bland);
        }
        if has_eq && dropped[0].is_none() {
            // Two coordinates ask for multipliers the sum cannot give both.
            // Where all it names are pinned the two are dropped together, so
            // that it still holds; else the pinned one of them is, whose sign
            // was right at the one estimate `mu` alone.
            let r = multipliers(work, 0..d, tol);
            if r.lo > r.hi {
                let pin = |i: Option<usize>| {
                    i.filter(|&i| work.state[i] != BoundState::Free && !work.held[i])
                };
                dropped = [pin(r.lo_at), pin(r.hi_at)];
            } else {
                dropped[0] = pick_drop(work, d, None, tol, bland);
            }
        }
        if dropped == [None; 2] {
            if pressed || pinned {
                break;
            }
            // A bound still asks for release, and each that could be has
            // just blocked again. A nearly flat block can be stationary to
            // the tolerance and its minimum far off: go there, and ask then.
            pressed = true;
            work.held.fill(false);
            continue;
        }
        if fine {
            if dropped.iter().flatten().all(|&i| work.tried[i]) {
                break;
            }
            for i in dropped.into_iter().flatten() {
                work.tried[i] = true;
            }
        }
        for i in dropped.into_iter().flatten() {
            work.state[i] = BoundState::Free;
        }
        last_dropped = dropped;
        slight = GRAD_TOL;
        rejudged = false;
    }
    // Every way out of the loop is judged by the same conditions, the ones
    // the status promises (the module docs).
    if !fresh {
        recompute_grad(work, d);
    }
    let status = if settle(work, d, has_eq, rhs_eq, met) {
        QpStatus::Converged
    } else if improved && (!has_eq || on_sum(work, rhs_eq)) {
        QpStatus::MaxIter
    } else {
        // Off the sum, or the start itself: no fit to serve.
        return failed(out, iters);
    };

    // Unscale back to original coordinates and clamp tiny rounding excursions.
    for i in 0..d {
        let v = work.y[i] / work.e[i];
        if !v.is_finite() {
            out.fill(f64::NAN);
            return QpOutcome {
                status: QpStatus::Failed,
                iters,
            };
        }
        out[i] = v.clamp(lo_in[i], hi_in[i]);
    }
    QpOutcome { status, iters }
}

fn failed(out: &mut [f64], iters: usize) -> QpOutcome {
    out.fill(f64::NAN);
    QpOutcome {
        status: QpStatus::Failed,
        iters,
    }
}

/// The right-hand side of the scaled equality: `rhs / norm`, or the nearer
/// end of what the box can reach where `rhs` is past it by no more than the
/// slack [`Constraint::validate`] accepts (bounds of 0.1, 0.2 and 0.3 sum
/// to `0.6000000000000001`, and meet a sum of 0.6).
fn reachable_sum(work: &QpWork, rhs: f64, norm: f64) -> f64 {
    let (mut low, mut high) = (0.0, 0.0);
    for ((&a, &lo), &hi) in work.a.iter().zip(&work.lo).zip(&work.hi) {
        if a > 0.0 {
            low += a * lo;
            high += a * hi;
        } else if a < 0.0 {
            low += a * hi;
            high += a * lo;
        }
    }
    let scaled = rhs / norm;
    let end = if scaled < low {
        low
    } else if scaled > high {
        high
    } else {
        return scaled;
    };
    let slack = 1e-12 * (1.0 + rhs.abs().max((end * norm).abs()));
    if (end - scaled).abs() * norm <= slack {
        end
    } else {
        scaled
    }
}

/// `g = H y - c`, and beside each entry the size of the terms it is summed
/// from, which its rounding is relative to.
fn recompute_grad(work: &mut QpWork, d: usize) {
    for i in 0..d {
        let mut acc = -work.c[i];
        let mut abs = acc.abs();
        let row = &work.h[i * d..(i + 1) * d];
        for (&hij, &yj) in row.iter().zip(work.y.iter()) {
            let t = hij * yj;
            acc += t;
            abs += t.abs();
        }
        work.g[i] = acc;
        work.g_abs[i] = abs;
    }
}

/// Whether the point meets every condition, once what its steps rounded to
/// is taken off. A coordinate that came to a bound from `s` away is left
/// some `ε s` beside it, and is put on it where the conditions still hold.
/// One that came to 0 is left at `ε s`, and an entry of the gradient summed
/// from such terms alone is all rounding: where the conditions fail as the
/// point stands, it is put at 0 and they are asked again, first by each
/// coordinate's own size and then by the largest, which an eigenvector's
/// step rounds them all to. What is left of a second rounding is 0 at once.
fn settle(work: &mut QpWork, d: usize, has_eq: bool, rhs_eq: f64, met: bool) -> bool {
    let meets =
        |work: &QpWork| (!has_eq || on_sum(work, rhs_eq)) && is_optimal(work, d, has_eq, GRAD_TOL);
    let met = met || meets(work);
    let largest = work.y_max.iter().copied().fold(0.0f64, f64::max);
    for shared in [false, true] {
        let mut put: Vec<(usize, f64, BoundState)> = Vec::new();
        for i in (0..d).filter(|&i| work.state[i] == BoundState::Free) {
            let rounding = sum_rounding(d, if shared { largest } else { work.y_max[i] });
            let near = |at: f64| (work.y[i] - at).abs() <= rounding;
            let to = if near(work.lo[i]) {
                (i, work.lo[i], BoundState::Lower)
            } else if near(work.hi[i]) {
                (i, work.hi[i], BoundState::Upper)
            } else if (!met && near(0.0)) || work.y[i].abs() <= f64::EPSILON * rounding {
                (i, 0.0, BoundState::Free)
            } else {
                continue;
            };
            put.push(to);
        }
        if !put.is_empty() {
            let was = (work.y.clone(), work.state.clone());
            for (i, at, state) in put {
                work.y[i] = at;
                work.state[i] = state;
            }
            recompute_grad(work, d);
            if meets(work) {
                return true;
            }
            (work.y, work.state) = was;
            recompute_grad(work, d);
        }
        if met {
            return true;
        }
    }
    false
}

/// What is left of the equality, `rhs - a'y`, and the rounding of that sum.
fn sum_left(work: &QpWork, rhs_eq: f64) -> (f64, f64) {
    let (mut left, mut size) = (rhs_eq, rhs_eq.abs());
    for (&a, &y) in work.a.iter().zip(&work.y) {
        let t = a * y;
        left -= t;
        size += t.abs();
    }
    // A product under `1e-308` rounds to a multiple of the least double,
    // however small it is itself.
    let least = 4.0 * (work.a.len() + 2) as f64 * f64::from_bits(1);
    (left, sum_rounding(work.a.len(), size) + least)
}

/// The rounding of a sum of `d` products, whose terms' sizes sum to `size`:
/// each product, each partial sum and each coordinate rounds once.
fn sum_rounding(d: usize, size: f64) -> f64 {
    4.0 * (d + 2) as f64 * f64::EPSILON * size
}

fn on_sum(work: &QpWork, rhs_eq: f64) -> bool {
    let (left, rounding) = sum_left(work, rhs_eq);
    left.abs() <= rounding
}

/// The reflection `I - beta u u'` that takes `a / norm` to `+-e_0`.
fn reflection(a: &[f64], norm: f64) -> (Vec<f64>, f64) {
    let mut u: Vec<f64> = a.iter().map(|&x| x / norm).collect();
    let sigma = if u[0] >= 0.0 { 1.0 } else { -1.0 };
    u[0] += sigma;
    let v_norm2: f64 = u.iter().map(|x| x * x).sum();
    (u, 2.0 / v_norm2)
}

/// Put the free coordinate of the largest `|a_i|` first, for the reflection
/// to be about, where about the one that is first it would leave some
/// coordinate a rounding past its tolerance: its own, and what the largest's
/// lets the multiplier differ by.
fn reflect_about_the_largest(work: &mut QpWork, norm: f64) {
    let nf = work.free.len();
    let steeper = |at: usize, r: usize| {
        if work.a_f[r].abs() > work.a_f[at].abs() {
            r
        } else {
            at
        }
    };
    let at = (0..nf).fold(0, steeper);
    if at == 0 {
        return;
    }
    // The reflection takes `beta u_r Σ u_i g_i` from each `g_r`.
    let (u, beta) = reflection(&work.a_f, norm);
    let terms = u.iter().zip(&work.g_f).map(|(u, g)| (u * g).abs());
    let shared = sum_rounding(nf, beta * terms.sum::<f64>());
    let slack = work.g_abs[work.free[at]] / work.a_f[at].abs();
    let kept = |r: usize| {
        let size = work.g_abs[work.free[r]] + work.a_f[r].abs() * slack;
        u[r].abs() * shared <= GRAD_TOL * size
    };
    if (0..nf).all(kept) {
        return;
    }
    work.free.swap(0, at);
    work.a_f.swap(0, at);
    work.g_f.swap(0, at);
    for c in 0..nf {
        work.h_ff.swap(c, at * nf + c);
    }
    for row in work.h_ff.chunks_exact_mut(nf) {
        row.swap(0, at);
    }
}

/// A ray `z` reflected back through `I - beta u u'`, with each entry that is
/// within the reflection's own rounding read as the 0 it stands for: the
/// ray's curvature is a sum of its entries' products, and one of rounding
/// alone has none.
fn reflected_ray(u: &[f64], beta: f64, z: &[f64]) -> Vec<f64> {
    let terms = u.iter().zip(z).map(|(u, z)| (u * z).abs());
    let shared = beta * terms.sum::<f64>();
    let nf = z.len();
    let mut p = z.to_vec();
    apply_householder_vec(u, beta, &mut p);
    for ((p, z), u) in p.iter_mut().zip(z).zip(u) {
        if p.abs() <= sum_rounding(nf, z.abs() + u.abs() * shared) {
            *p = 0.0;
        }
    }
    p
}

/// The step along the ray `p` to its lowest point, or infinity where it does
/// not curve: where `p'Hp` is at most `flat` of the terms it is summed from.
/// A direction the eigenvalues call flat has `p'Hp <= flat |p|^2`, and terms
/// of at least `|p|^2` where each of its coordinates has a diagonal of 1, so
/// only one along a coordinate without moments can curve.
fn lowest_along(work: &QpWork, p: &[f64], flat: f64) -> f64 {
    let (mut curvature, mut size, mut slope) = (0.0, 0.0, 0.0);
    for ((pr, gr), row) in p.iter().zip(&work.g_f).zip(work.h_ff.chunks_exact(p.len())) {
        slope -= pr * gr;
        for (h, pc) in row.iter().zip(p) {
            let t = pr * h * pc;
            curvature += t;
            size += t.abs();
        }
    }
    if curvature > flat * size && slope > 0.0 {
        slope / curvature
    } else {
        f64::INFINITY
    }
}

/// The bound to free so that a vertex off the sum returns to it: the one
/// with the most room, in the sum's units, on the side the sum needs.
fn room_for_sum(work: &QpWork, d: usize, rhs_eq: f64) -> Option<usize> {
    let (left, _) = sum_left(work, rhs_eq);
    let mut best = None;
    let mut most = 0.0;
    for i in 0..d {
        let raises = match work.state[i] {
            BoundState::Lower => work.a[i] > 0.0,
            BoundState::Upper => work.a[i] < 0.0,
            BoundState::Free | BoundState::Fixed => continue,
        };
        let room = (work.hi[i] - work.lo[i]) * work.a[i].abs();
        if raises == (left > 0.0) && room > most {
            most = room;
            best = Some(i);
        }
    }
    best
}

/// The multipliers `mu` of the sum that a set of coordinates allows, each
/// asking for `g_i - mu a_i` of the sign its state needs to within its own
/// tolerance, and who asks for each end. Empty where `lo > hi`.
struct MuRange {
    lo: f64,
    lo_at: Option<usize>,
    hi: f64,
    hi_at: Option<usize>,
}

impl MuRange {
    const ANY: MuRange = MuRange {
        lo: f64::NEG_INFINITY,
        lo_at: None,
        hi: f64::INFINITY,
        hi_at: None,
    };
}

fn multipliers(work: &QpWork, over: impl Iterator<Item = usize>, tol: f64) -> MuRange {
    let mut r = MuRange::ANY;
    for i in over {
        let a = work.a[i];
        if a == 0.0 {
            continue;
        }
        let (from_below, from_above) = match work.state[i] {
            BoundState::Fixed => continue,
            BoundState::Free => (true, true),
            BoundState::Lower => (a < 0.0, a > 0.0),
            BoundState::Upper => (a > 0.0, a < 0.0),
        };
        let q = work.g[i] / a;
        let slack = tol * work.g_abs[i] / a.abs();
        if from_below && q - slack > r.lo {
            r.lo = q - slack;
            r.lo_at = Some(i);
        }
        if from_above && q + slack < r.hi {
            r.hi = q + slack;
            r.hi_at = Some(i);
        }
    }
    r
}

/// By how much bound `i`'s multiplier has the wrong sign, `mu` the sum's.
fn wrong_sign(work: &QpWork, i: usize, mu: f64) -> f64 {
    let r = work.g[i] - mu * work.a.get(i).copied().unwrap_or(0.0);
    match work.state[i] {
        BoundState::Lower => -r,
        BoundState::Upper => r,
        BoundState::Free => r.abs(),
        BoundState::Fixed => 0.0,
    }
}

/// Whether the free coordinates are at their minimum on the sum: one `mu`
/// meets `g_i = mu a_i` for all of them, each to its own tolerance.
fn is_stationary(work: &QpWork, has_eq: bool, rhs_eq: f64) -> bool {
    let own = |i: usize| work.g[i].abs() <= GRAD_TOL * work.g_abs[i];
    if !has_eq {
        return work.free.iter().all(|&i| own(i));
    }
    let r = multipliers(work, work.free.iter().copied(), GRAD_TOL);
    r.lo <= r.hi && work.free.iter().all(|&i| work.a[i] != 0.0 || own(i)) && on_sum(work, rhs_eq)
}

/// How far the free coordinates are from that, in tolerances, at `mu`: what
/// a refinement must reduce.
fn distance(work: &QpWork, has_eq: bool, rhs_eq: f64, mu: f64) -> f64 {
    let mut worst = 0.0f64;
    for &i in &work.free {
        let r = wrong_sign(work, i, if has_eq { mu } else { 0.0 });
        if r > 0.0 {
            worst = worst.max(r / (GRAD_TOL * work.g_abs[i]));
        }
    }
    if has_eq {
        let (left, rounding) = sum_left(work, rhs_eq);
        if left != 0.0 {
            worst = worst.max(left.abs() / rounding);
        }
    }
    worst
}

/// Whether the point meets every condition on its gradient: one `mu` for
/// all the coordinates in the sum, and the right sign on each one out of it.
fn is_optimal(work: &QpWork, d: usize, has_eq: bool, tol: f64) -> bool {
    let outside = (0..d)
        .filter(|&i| !has_eq || work.a[i] == 0.0)
        .all(|i| wrong_sign(work, i, 0.0) <= tol * work.g_abs[i]);
    if !(outside && has_eq) {
        return outside;
    }
    let r = multipliers(work, 0..d, tol);
    r.lo <= r.hi
}

/// Take `alpha` of the step on the free set, or the solved target itself at
/// a whole step, and pin the blocking bound. Whether anything moved.
fn take_step(
    work: &mut QpWork,
    alpha: f64,
    blocker: Option<(usize, BoundState)>,
    direct_target: bool,
) -> bool {
    let whole = direct_target && blocker.is_none();
    let mut moved = false;
    for &i in &work.free {
        let to = if whole {
            work.y_target[i]
        } else {
            work.y[i] + alpha * work.p[i]
        };
        let to = match blocker {
            Some((b, BoundState::Lower)) if b == i => work.lo[i],
            Some((b, BoundState::Upper)) if b == i => work.hi[i],
            _ => to.clamp(work.lo[i], work.hi[i]),
        };
        moved |= to != work.y[i];
        work.y[i] = to;
        work.y_max[i] = work.y_max[i].max(to.abs());
    }
    if let Some((b, side)) = blocker {
        work.state[b] = side;
    }
    moved
}

/// Take what a singular block's step left of the sum out of the free
/// coordinate that moves least for it, the one of the largest `|a_i|`: the
/// step's entries carry the rounding of its largest one, which on a
/// coordinate far smaller can be more than the sum's own.
fn close_sum(work: &mut QpWork, rhs_eq: f64) {
    let (left, rounding) = sum_left(work, rhs_eq);
    if left.abs() <= rounding {
        return;
    }
    let steepest = |i: &usize, j: &usize| work.a[*i].abs().total_cmp(&work.a[*j].abs());
    let free = work.free.iter().copied();
    let Some(i) = free
        .filter(|&i| work.state[i] == BoundState::Free && work.a[i] != 0.0)
        .max_by(steepest)
    else {
        return;
    };
    work.y[i] = (work.y[i] + left / work.a[i]).clamp(work.lo[i], work.hi[i]);
}

/// Ratio test along `work.p` on `work.free`. Returns `(alpha, blocker)`;
/// `alpha` is infinite on a ray that no bound ends.
fn line_search(
    work: &QpWork,
    direct_target: bool,
    is_ray: bool,
    bland: bool,
) -> (f64, Option<(usize, BoundState)>) {
    // A singular block's step is rotated out of its eigenvectors, so each of
    // its entries has the rounding of the largest. A solved target has not:
    // a coordinate whose target is past its bound is blocked by it.
    let noise = if direct_target {
        0.0
    } else {
        let p_max = work.free.iter().map(|&i| work.p[i].abs());
        1e-14 * p_max.fold(0.0f64, f64::max)
    };
    let mut best_alpha = if is_ray { f64::INFINITY } else { 1.0 };
    let mut blocker: Option<(usize, BoundState)> = None;
    for &i in &work.free {
        let pi = work.p[i];
        let (bound, side) = if pi < -noise {
            (work.lo[i], BoundState::Lower)
        } else if pi > noise {
            (work.hi[i], BoundState::Upper)
        } else {
            continue;
        };
        if !bound.is_finite() {
            continue;
        }
        // Past it by the bound's own rounding is on it.
        if direct_target && (work.y_target[i] - bound).abs() <= BOUND_ROUNDING * bound.abs() {
            continue;
        }
        let a = ((bound - work.y[i]) / pi).max(0.0);
        let take = match blocker {
            None => a <= best_alpha,
            Some((prev, _)) => {
                a < best_alpha - 1e-15 * best_alpha
                    || ((a - best_alpha).abs() <= 1e-15 * best_alpha && bland && i < prev)
            }
        };
        if take {
            best_alpha = a;
            blocker = Some((i, side));
        }
    }
    (best_alpha, blocker)
}

/// The active bound to drop: the most negative multiplier (Dantzig), or the
/// first (Bland) when `bland`. With `mu` the sum's multiplier, or, where it
/// has none, among the coordinates out of the sum only.
fn pick_drop(work: &QpWork, d: usize, mu: Option<f64>, tol: f64, bland: bool) -> Option<usize> {
    let mut best = None;
    let mut most = 0.0;
    for i in 0..d {
        if matches!(work.state[i], BoundState::Free | BoundState::Fixed)
            || work.held[i]
            || (mu.is_none() && work.a.get(i).is_some_and(|&a| a != 0.0))
        {
            continue;
        }
        let wrong = wrong_sign(work, i, mu.unwrap_or(0.0));
        if wrong > tol * work.g_abs[i] {
            if bland {
                return Some(i);
            }
            if wrong > most {
                most = wrong;
                best = Some(i);
            }
        }
    }
    best
}

/// A descent direction the Hessian does not curve, to its rounding.
#[derive(Clone, Copy)]
struct Ray {
    /// Whether its slope is well past the tolerance that made it a ray, so
    /// that where nothing ends it the problem has no minimum.
    clear: bool,
    /// The step to its lowest point ([`lowest_along`]).
    end: f64,
}

enum SubResult {
    Step {
        mu: f64,
        direct_target: bool,
        ray: Option<Ray>,
    },
    Failed,
}

/// Solve the equality-constrained quadratic subproblem on `work.free`.
fn solve_subproblem(
    work: &mut QpWork,
    d: usize,
    has_eq: bool,
    rhs_eq: f64,
    refine: bool,
    slight: f64,
) -> SubResult {
    let nf = work.free.len();
    work.p.fill(0.0);

    // Gather `H_FF` (lower triangle + full) and `rhs_F = c_F - H_FA y_A`.
    work.h_ff.clear();
    work.h_ff.resize(nf * nf, 0.0);
    work.rhs_f.clear();
    work.rhs_f.resize(nf, 0.0);
    for (r, &i) in work.free.iter().enumerate() {
        let row = &work.h[i * d..(i + 1) * d];
        for (c, &j) in work.free.iter().enumerate() {
            work.h_ff[r * nf + c] = row[j];
        }
        let mut rhs_i = work.c[i];
        for ((&hij, &st), &yj) in row.iter().zip(work.state.iter()).zip(work.y.iter()) {
            if st != BoundState::Free {
                rhs_i -= hij * yj;
            }
        }
        work.rhs_f[r] = rhs_i;
    }

    let mut eq_rhs_f = 0.0;
    let mut eq_norm2 = 0.0;
    let mut eq_size = 0.0;
    if has_eq {
        work.a_f.clear();
        work.a_f.resize(nf, 0.0);
        eq_rhs_f = rhs_eq;
        eq_size = rhs_eq.abs();
        for j in 0..d {
            if work.state[j] != BoundState::Free {
                let t = work.a[j] * work.y[j];
                eq_rhs_f -= t;
                eq_size += t.abs();
            }
        }
        for (r, &i) in work.free.iter().enumerate() {
            let ai = work.a[i];
            work.a_f[r] = ai;
            eq_norm2 += ai * ai;
        }
    }

    // Fast path: strict Cholesky on `H_FF` (no jitter).
    if !refine && cholesky_strict(&work.h_ff, nf, &mut work.l_ff) {
        work.v_f.resize(nf, 0.0);
        chol_solve(&work.l_ff, nf, &work.rhs_f, &mut work.v_f);
        let mu = if has_eq && eq_norm2 > 0.0 {
            work.w_f.resize(nf, 0.0);
            chol_solve(&work.l_ff, nf, &work.a_f, &mut work.w_f);
            let aw: f64 = work
                .a_f
                .iter()
                .zip(work.w_f.iter())
                .map(|(a, w)| a * w)
                .sum();
            let av: f64 = work
                .a_f
                .iter()
                .zip(work.v_f.iter())
                .map(|(a, v)| a * v)
                .sum();
            if !(aw > 0.0 && aw.is_finite()) {
                return SubResult::Failed;
            }
            let mut mu = (eq_rhs_f - av) / aw;
            if !mu.is_finite() {
                return SubResult::Failed;
            }
            for r in 0..nf {
                // What the difference is taken from is what it rounds to.
                let i = work.free[r];
                work.y_max[i] = work.y_max[i].max(work.v_f[r].abs());
                work.v_f[r] += mu * work.w_f[r];
            }
            // Where the unconstrained solution is far larger than the box,
            // `v + mu w` cancels and keeps the rounding of the larger: what
            // it leaves of the sum is taken out along `w` again, while that
            // helps.
            let mut last = f64::INFINITY;
            loop {
                let (mut left, mut size) = (eq_rhs_f, eq_size);
                for (a, v) in work.a_f.iter().zip(&work.v_f) {
                    let t = a * v;
                    left -= t;
                    size += t.abs();
                }
                let helped = left.abs() <= 0.5 * last;
                if left.abs() <= sum_rounding(d, size) || !helped {
                    break;
                }
                last = left.abs();
                let more = left / aw;
                for (v, w) in work.v_f.iter_mut().zip(&work.w_f) {
                    *v += more * w;
                }
                mu += more;
            }
            mu
        } else {
            0.0
        };
        if !work.v_f.iter().all(|v| v.is_finite()) {
            return SubResult::Failed;
        }
        for (r, &i) in work.free.iter().enumerate() {
            work.y_target[i] = work.v_f[r];
            work.p[i] = work.v_f[r] - work.y[i];
        }
        return SubResult::Step {
            mu,
            direct_target: true,
            ray: None,
        };
    }

    // PSD / singular fallback: solve in step form `p_F` via Householder
    // null-space elimination (if equality is active) + strict Cholesky or
    // cyclic Jacobi symmetric eigendecomposition.
    recompute_grad(work, d);
    work.g_f.clear();
    work.g_f.extend(work.free.iter().map(|&i| work.g[i]));
    solve_subproblem_psd(work, has_eq && eq_norm2 > 0.0, rhs_eq, eq_norm2, slight)
}

/// PSD / rank-deficient subproblem solver for `min 0.5 p^T H_FF p + g_F^T p`
/// subject to `[a_F^T p = r_eq]`.
fn solve_subproblem_psd(
    work: &mut QpWork,
    has_eq: bool,
    rhs_eq: f64,
    eq_norm2: f64,
    slight: f64,
) -> SubResult {
    let nf = work.free.len();
    let r_eq = if has_eq {
        let dot: f64 = work
            .a
            .iter()
            .zip(work.y.iter())
            .map(|(ai, yi)| ai * yi)
            .sum();
        rhs_eq - dot
    } else {
        0.0
    };

    if has_eq && nf == 1 {
        // Only 1 free equality-coupled variable: `p_0 = r_eq / a_0`, 0 DoF.
        let i0 = work.free[0];
        let a0 = work.a_f[0];
        let p0 = r_eq / a0;
        if !p0.is_finite() {
            return SubResult::Failed;
        }
        work.p[i0] = p0;
        let g_new = work.g_f[0] + work.h_ff[0] * p0;
        let mu = g_new / a0;
        return if mu.is_finite() {
            SubResult::Step {
                mu,
                direct_target: false,
                ray: None,
            }
        } else {
            SubResult::Failed
        };
    }

    // Build reduced problem `(H_Z, g_Z)` of order `nz`:
    // - without equality: `nz = nf`, `H_Z = H_FF`, `g_Z = g_F`, `p_0 = 0`;
    // - with equality: Householder `Q` maps `a_F / ||a_F||` to `+- e_0`,
    //   `Z = Q[:, 1..nf]`, `nz = nf - 1`, `p_0 = (r_eq / ||a_F||^2) a_F`.
    let (nz, p0, hh_v, hh_beta, h_z, g_z) = if has_eq {
        let norm = eq_norm2.sqrt();
        reflect_about_the_largest(work, norm);
        let (u, beta) = reflection(&work.a_f, norm);

        // `p_0 = (r_eq / eq_norm2) * a_F`
        let scale0 = r_eq / eq_norm2;
        let p0: Vec<f64> = work.a_f.iter().map(|&ai| scale0 * ai).collect();
        // `g_shifted = g_F + H_FF p_0`
        let mut g_sh = vec![0.0; nf];
        for (r, out_r) in g_sh.iter_mut().enumerate() {
            let mut s = work.g_f[r];
            for (&hrc, &p0c) in work.h_ff[r * nf..(r + 1) * nf].iter().zip(p0.iter()) {
                s += hrc * p0c;
            }
            *out_r = s;
        }
        // `Q g_shifted`, then slice `[1..nf]`.
        apply_householder_vec(&u, beta, &mut g_sh);
        let g_z = g_sh[1..].to_vec();

        // `M = Q H_FF Q`, then take bottom-right `(nf - 1) x (nf - 1)` block.
        let mut m = work.h_ff.clone();
        // Left-multiply every column `c` by `Q`.
        let mut col = vec![0.0; nf];
        for c in 0..nf {
            for r in 0..nf {
                col[r] = m[r * nf + c];
            }
            apply_householder_vec(&u, beta, &mut col);
            for r in 0..nf {
                m[r * nf + c] = col[r];
            }
        }
        // Right-multiply every row `r` by `Q`.
        for r in 0..nf {
            apply_householder_vec(&u, beta, &mut m[r * nf..(r + 1) * nf]);
        }
        let nz = nf - 1;
        let mut h_z = vec![0.0; nz * nz];
        for r in 0..nz {
            for c in 0..=r {
                let sym = 0.5 * (m[(r + 1) * nf + (c + 1)] + m[(c + 1) * nf + (r + 1)]);
                h_z[r * nz + c] = sym;
                h_z[c * nz + r] = sym;
            }
        }
        (nz, p0, u, beta, h_z, g_z)
    } else {
        (
            nf,
            vec![0.0; nf],
            Vec::new(),
            0.0,
            work.h_ff.clone(),
            work.g_f.clone(),
        )
    };

    // Try strict Cholesky on `H_Z` first (handles e.g. constant feature + sum
    // constraint where `H_FF` is singular but `H_Z` is SPD!).
    let mut l_z = Vec::new();
    let (q, ray) = if cholesky_strict(&h_z, nz, &mut l_z) {
        let neg_g: Vec<f64> = g_z.iter().map(|v| -v).collect();
        let mut q = vec![0.0; nz];
        chol_solve(&l_z, nz, &neg_g, &mut q);
        (q, None)
    } else {
        // Cyclic Jacobi eigendecomposition `H_Z = V diag(lam) V^T`.
        let (evals, evecs) = jacobi_eigh(&h_z, nz);
        let max_eig = evals.iter().copied().fold(0.0f64, f64::max);
        let min_eig = evals.iter().copied().fold(f64::INFINITY, f64::min);
        if !max_eig.is_finite() || !min_eig.is_finite() || min_eig < -1e-6 * max_eig.max(1.0) {
            return SubResult::Failed;
        }
        let eig_tol = (1e-12 * max_eig).max(1e-14);

        // Project `g_Z` onto eigenvectors.
        let mut proj = vec![0.0; nz];
        for j in 0..nz {
            let mut dot = 0.0;
            for r in 0..nz {
                dot += evecs[r * nz + j] * g_z[r];
            }
            proj[j] = dot;
        }

        // Each eigenvector over the free coordinates, and the size of the
        // terms the slope along it is summed from.
        let size = |j: usize| -> f64 {
            let mut dir = vec![0.0; nf];
            for (r, v) in dir[nf - nz..].iter_mut().enumerate() {
                *v = evecs[r * nz + j];
            }
            if has_eq {
                apply_householder_vec(&hh_v, hh_beta, &mut dir);
            }
            let terms = dir.iter().zip(&work.free);
            terms.map(|(v, &i)| v.abs() * work.g_abs[i]).sum()
        };
        // The null-space component of `-g_Z`, of each direction along which
        // the slope is more than the tolerance on the entries it sums. A
        // null eigenvector is itself known to a rounding, by first-order
        // perturbation `ε max_eig / λ_k` toward each of the others, and so
        // picks up that much of the slope along them, which is not its own.
        let curved = |j: &usize| evals[*j] > eig_tol;
        let leaks = (0..nz)
            .filter(curved)
            .map(|k| proj[k].abs() * sum_rounding(nz, max_eig / evals[k]));
        let leaked: f64 = leaks.sum();
        let mut down = Vec::new();
        let mut clear = false;
        for j in (0..nz).filter(|j| !curved(j)) {
            let (slope, size) = (proj[j].abs(), size(j));
            if slight.is_infinite() || slope <= slight * size + leaked {
                continue;
            }
            clear |= slope > STEEP * size + leaked;
            down.push(j);
        }
        if !down.is_empty() {
            // The ray's length is free: a slope too slight for its square, or
            // for the step to a bound, to be a double is read in larger units.
            let steepest = down.iter().fold(0.0f64, |m, &j| m.max(proj[j].abs()));
            let mut unit = 1.0;
            while steepest * unit < LEAST_SLOPE {
                unit /= LEAST_SLOPE;
            }
            let mut d_null = vec![0.0; nz];
            for j in down {
                let coeff = -proj[j] * unit;
                for r in 0..nz {
                    d_null[r] += coeff * evecs[r * nz + j];
                }
            }
            (d_null, Some((clear, eig_tol)))
        } else {
            // Minimum-norm pseudoinverse step in range of `H_Z`.
            let mut q = vec![0.0; nz];
            for j in 0..nz {
                if evals[j] > eig_tol {
                    let coeff = -proj[j] / evals[j];
                    for r in 0..nz {
                        q[r] += coeff * evecs[r * nz + j];
                    }
                }
            }
            (q, None)
        }
    };

    // Map `q` back to `p_F = p_0 + Z q` (or `Z q` for a zero-curvature ray).
    let mut along = Vec::new();
    let p_f = if has_eq {
        let mut zq = vec![0.0; nf];
        zq[1..].copy_from_slice(&q);
        if ray.is_some() {
            along = reflected_ray(&hh_v, hh_beta, &zq);
        }
        apply_householder_vec(&hh_v, hh_beta, &mut zq);
        if ray.is_some() {
            zq
        } else {
            (0..nf).map(|r| p0[r] + zq[r]).collect()
        }
    } else {
        q
    };

    if !p_f.iter().all(|v| v.is_finite()) {
        return SubResult::Failed;
    }
    for (r, &i) in work.free.iter().enumerate() {
        work.p[i] = p_f[r];
    }

    let ray = ray.map(|(clear, flat)| Ray {
        clear,
        end: lowest_along(work, if has_eq { &along } else { &p_f }, flat),
    });

    // Equality multiplier `mu = a_F^T (g_F + H_FF p_F) / ||a_F||^2`.
    let mu = if has_eq {
        let mut num = 0.0;
        for r in 0..nf {
            let mut gn = work.g_f[r];
            for (&hrc, &pfc) in work.h_ff[r * nf..(r + 1) * nf].iter().zip(p_f.iter()) {
                gn += hrc * pfc;
            }
            num += work.a_f[r] * gn;
        }
        let m = num / eq_norm2;
        if !m.is_finite() {
            return SubResult::Failed;
        }
        m
    } else {
        0.0
    };

    SubResult::Step {
        mu,
        direct_target: false,
        ray,
    }
}

/// Apply Householder reflection `x <- (I - beta v v^T) x` in place.
#[inline]
fn apply_householder_vec(v: &[f64], beta: f64, x: &mut [f64]) {
    let dot: f64 = v.iter().zip(x.iter()).map(|(vi, xi)| vi * xi).sum();
    let s = beta * dot;
    for (xi, &vi) in x.iter_mut().zip(v.iter()) {
        *xi -= s * vi;
    }
}

/// Strict lower-triangular Cholesky `L L^T = A` (row-major `n × n`), with no
/// jitter. Returns `false` if any pivot drops below `1e-13 * max(1, A_jj)`.
fn cholesky_strict(a: &[f64], n: usize, l: &mut Vec<f64>) -> bool {
    l.clear();
    l.resize(n * n, 0.0);
    for j in 0..n {
        let diag = a[j * n + j];
        let mut s = diag;
        let row_j = j * n;
        for t in 0..j {
            let ljt = l[row_j + t];
            s -= ljt * ljt;
        }
        let tol = 1e-13 * diag.abs().max(1.0);
        if !(s > tol && s.is_finite()) {
            return false;
        }
        let ljj = s.sqrt();
        l[row_j + j] = ljj;
        let inv = 1.0 / ljj;
        for i in (j + 1)..n {
            let row_i = i * n;
            let mut sum = a[row_i + j];
            for t in 0..j {
                sum -= l[row_i + t] * l[row_j + t];
            }
            l[row_i + j] = sum * inv;
        }
    }
    true
}

/// Solve `L L^T x = b` given lower-triangular `L` (row-major `n × n`).
fn chol_solve(l: &[f64], n: usize, b: &[f64], x: &mut [f64]) {
    // Forward substitution `L y = b`.
    for i in 0..n {
        let row_i = i * n;
        let mut s = b[i];
        for j in 0..i {
            s -= l[row_i + j] * x[j];
        }
        x[i] = s / l[row_i + i];
    }
    // Back substitution `L^T x = y`.
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
}

/// Cyclic Jacobi symmetric eigendecomposition `A = V diag(evals) V^T` using
/// pure IEEE-754 arithmetic + `sqrt` (zero `libm` calls).
///
/// Returns `(evals, evecs)` where column `j` of row-major `evecs` (`n × n`)
/// is the unit eigenvector for `evals[j]`.
fn jacobi_eigh(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let evals = if n == 1 { vec![a[0]] } else { Vec::new() };
        return (evals, v);
    }

    let frob_scale = a.iter().map(|x| x.abs()).fold(0.0f64, f64::max).max(1e-300);

    for _sweep in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off <= 1e-15 * frob_scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-16 * frob_scale {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau.abs() > 1e150 {
                    0.5 / tau
                } else if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let np = c * arp - s * arq;
                    let nq = s * arp + c * arq;
                    a[r * n + p] = np;
                    a[p * n + r] = np;
                    a[r * n + q] = nq;
                    a[q * n + r] = nq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

#[cfg(test)]
#[path = "qp_mutant_tests.rs"]
mod mutant_tests;
#[cfg(test)]
#[path = "qp_ray_end_tests.rs"]
mod ray_end_tests;
#[cfg(test)]
#[path = "qp_start_choice_tests.rs"]
mod start_choice_tests;
#[cfg(test)]
#[path = "qp_start_tests.rs"]
mod start_tests;
#[cfg(test)]
#[path = "qp_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "qp_optimality_tests.rs"]
mod optimality_tests;

#[cfg(test)]
#[path = "qp/second_linalg_tests.rs"]
mod second_linalg_tests;
// Named to run first of this module's tests: a mutant of the refinement that
// stops early also loops on an exact sum, and the test that fails it must run
// before the tests it hangs.
#[cfg(test)]
#[path = "qp/second_subproblem_tests.rs"]
mod bordered_tests;
#[cfg(test)]
mod parts_tests;

#[cfg(test)]
mod solve_tests;
