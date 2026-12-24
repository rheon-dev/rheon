//! The descent's exact step: the minimiser over the coefficients that are
//! not 0, their signs held.
//!
//! While no coefficient changes sign the lasso is a quadratic over the `n`
//! nonzero ones, `A`, whose minimiser solves
//!
//! ```text
//! (C_AA + l2 I) z = d_A - l1 sign(b_A)
//! ```
//!
//! Cyclic descent closes on `z` at a rate the conditioning of `C_AA` sets:
//! on features that share a factor a sweep takes off a hundredth of the
//! distance or less, and no fixed number of sweeps reaches it. The system
//! costs a known number of operations whatever its conditioning.
//!
//! **It only ever helps.** The objective is convex along the line from `b`
//! to `z` and least at `z`, so going there lowers it, and where a
//! coefficient would cross 0 on the way the step stops there and leaves it
//! at exactly 0 (the objective changes form past it). A sweep lowers the
//! objective too, so sweeps and steps in any order are still a descent.
//! The step decides nothing: the sweep after it moves each coefficient by
//! what is left of its own optimality condition, zero or not, and that is
//! the stopping rule as before.
//!
//! **When.** Where sweeping on would cost more ([`due`]), read from the rate
//! the last two sweeps' moves fell at.

use crate::solve::{Solves, solve_definite_in};

/// The step's buffers, one set a thread: a few squares of the support's
/// order, lent to each step, so a model holds none of them.
#[derive(Default)]
struct Bufs {
    at: Vec<usize>,
    a: Vec<f64>,
    rhs: Vec<f64>,
    z: Vec<f64>,
    solves: Solves,
}

thread_local! {
    static BUFS: std::cell::Cell<Option<Box<Bufs>>> = const { std::cell::Cell::new(None) };
}

/// The widest support whose buffers a thread keeps: past it they are made
/// for the step and dropped after ([`crate::solve::KEPT_ORDER`] likewise).
const KEEP: usize = crate::solve::KEPT_ORDER;

/// Whether the step at `b` costs less than sweeping on: it costs what `m`
/// sweeps over the `k` features do, two operations an entry of `c` a sweep
/// against the factor's `n³ / 3` and `3 n²` to lay the system out and solve
/// it twice by a triangle, and the descent, whose last two sweeps' largest
/// moves were `before` and `delta`, would at that rate still not be under
/// `limit` after `m` more. After a step the sweeps `since` it must have cost
/// as much as one again, so the steps never cost more than the sweeps and
/// one step. No step where as many coefficients were `refused` one on this
/// matrix ([`step`]): they outnumber what its rows tell apart, and sweeps
/// alone take a support down to that.
pub(super) fn due(
    since: Option<u32>,
    refused: Option<usize>,
    k: usize,
    b: &[f64],
    (before, delta): (f64, f64),
    limit: f64,
) -> bool {
    let n = b.iter().filter(|v| **v != 0.0).count();
    if refused.is_some_and(|r| n >= r) {
        return false;
    }
    let (n, k) = (n as f64, k as f64);
    let m = (n * n * (n / 3.0 + 3.0) / (2.0 * k * k)).ceil();
    if since.is_some_and(|s| f64::from(s) < m) {
        return false;
    }
    // By products, not `powi`, whose last bits are the platform's: this
    // decides which way the descent goes.
    let rate = delta / before;
    (0..m as u32).fold(delta, |move_, _| move_ * rate) >= limit
}

/// Move `b` to the minimiser over its nonzero coefficients, or as far
/// towards it as none of them crosses 0. Nothing moves where a pivot is
/// under `√ε` of its diagonal, which is left to the sweeps, and the
/// system's order is returned, that no wider one is tried. The matrix is
/// known to about `ε`, so the solution's error along the direction such a
/// pivot belongs to is more than `ε / √ε`: it holds under half its digits,
/// and none where the rows are fewer than the coefficients and the pivot is
/// rounding alone. There the minimum is flat but for that rounding, which
/// would choose where on it the step landed; where the sweeps stop is a
/// continuous function of the rows.
#[cold]
#[inline(never)]
pub(super) fn step(
    c: &[f64],
    k: usize,
    d: &[f64],
    (l1, l2): (f64, f64),
    positive: bool,
    b: &mut [f64],
) -> Option<usize> {
    crate::scratch::lend(&BUFS, |bufs| {
        let Bufs {
            at,
            a,
            rhs,
            z,
            solves,
        } = bufs;
        at.clear();
        at.extend((0..k).filter(|&i| b[i] != 0.0));
        let n = at.len();
        if n == 0 {
            return None;
        }
        a.clear();
        rhs.clear();
        for (p, &i) in at.iter().enumerate() {
            a.extend(at.iter().map(|&j| c[i * k + j]));
            a[p * n + p] += l2;
            rhs.push(d[i] - l1.copysign(b[i]));
        }
        let floor = f64::EPSILON.sqrt();
        let solved =
            solve_definite_in(solves, a, rhs, n, 1, floor, z) && z.iter().all(|v| v.is_finite());
        if solved {
            towards(at, z, l1 > 0.0 || positive, b);
        }
        if n > KEEP {
            *a = Vec::new();
        }
        (!solved).then_some(n)
    })
}

/// `b` at `at` moved to `z`, or, where `kinked` (the objective changes form
/// at 0), to the first point on the way where a coefficient reaches 0.
fn towards(at: &[usize], z: &[f64], kinked: bool, b: &mut [f64]) {
    // The share of the way at which each coefficient reaches 0: 1 or more
    // where it keeps its sign.
    let reach = |i: usize, z: f64, b: &[f64]| {
        if kinked && z * b[i].signum() <= 0.0 {
            b[i] / (b[i] - z)
        } else {
            f64::INFINITY
        }
    };
    let share = at
        .iter()
        .zip(z)
        .fold(1.0f64, |t, (&i, &z)| t.min(reach(i, z, b)));
    for (&i, &z) in at.iter().zip(z) {
        b[i] = if reach(i, z, b) <= share {
            0.0
        } else if share < 1.0 {
            b[i] + share * (z - b[i])
        } else {
            z
        };
    }
}

#[cfg(test)]
#[path = "face_tests.rs"]
mod tests;
